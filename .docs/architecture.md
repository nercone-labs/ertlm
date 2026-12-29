# Architecture

How ErtLM is put together and why. Read this before changing the engine; a change
that contradicts a decision here should change the decision here first, with the
reason.

## What ErtLM is for

ErtLM runs large language models (tens of billions to more than a trillion
parameters) on consumer hardware: one graphics card with 8–24 GiB, 32–128 GiB of
RAM and an SSD. Its reference machine is an AMD Ryzen 9 5900XT (Zen 3, AVX2),
64 GiB DDR4, an AMD Radeon RX 9060 XT (gfx1200, 16 GiB) and an NVMe SSD.

The models it must run well are:

| Model | Shape | Where the bytes go on the reference machine |
|---|---|---|
| Qwen3.6-27B, Qwen3.8-27B | dense, 64 layers, 3 Gated DeltaNet : 1 gated attention | all in VRAM at ≤ 3.5 bits; dense layers split VRAM/RAM above that |
| Qwen4-35B-A3B | MoE 256×top-8, GDN + QSA, hyper-connections, n-gram table | trunk in VRAM, experts VRAM+RAM, n-gram table in RAM |
| Qwen3.8-Flash-Next | MoE 512×top-10, same family as Qwen4, 125B | trunk in VRAM, experts RAM (+VRAM cache), n-gram table RAM/SSD |
| DeepSeek-V4.1-Flash-1214 | MoE 384×top-6, compressed latent attention, mHC, Engram | trunk in VRAM, experts RAM + SSD, Engram SSD |
| DeepSeek-V4-Pro-0813 | MoE 384×top-6, 1.6T total / 49B active | trunk in VRAM, experts mostly SSD |

The last row cannot be fast on 80 GiB of memory: about 6 GB of experts are
touched per token at ~2 bits, and most of them are not in RAM. ErtLM makes it
*run*, and as fast as the SSD allows; it does not pretend otherwise.

## The prior art and what is different

ErtLM draws on Strata's placement and speculative decoding, InferSSD's
phase-specific expert scheduling, and Basalt's batched verification of
drafts. GPU prefill benefits from reusing the weights of each expert across
many tokens. Decode benefits from keeping the experts it repeatedly needs
resident and reducing the number of target-model passes. PDScope analyzes
the different limits of the two phases. [Strata](https://github.com/Niko1221/Strata)
[InferSSD](https://github.com/wici-ai/inferssd) [Basalt](https://github.com/jesdga95/basalt)
[PDScope](https://arxiv.org/abs/2610.39216)

Taken from Strata:

- Three memory tiers (VRAM, RAM, SSD) with every tensor placed by how often it is
  read, not by layer.
- Routed experts as single contiguous blobs (gate, up and down of one expert
  together), so moving an expert is one copy.
- Experts that miss the VRAM cache are computed by the CPU from RAM instead of
  being copied over PCIe; copying only pays when the GPU is idle anyway.
- Prefill streams each layer's experts to the GPU while the previous layer
  computes.
- Recurrent (GDN) state checkpoints for prompt reuse.
- The model's own MTP layer as the speculative drafter.

Changed:

| Strata | ErtLM | Why |
|---|---|---|
| Model shape compiled into the engine (`-DSTRATA_GEOMETRY`); one engine per family | One engine; every shape read from GGUF metadata at load time | Strata needs a build per model and ~700K lines of duplicated engines. Kernels in ErtLM take shapes as arguments and are specialised only on head dimensions that are powers of two (64–512). |
| Missing metadata keys silently take Flash-Next values | A missing or unknown key is an error | "Do not guess the version". |
| Offline conversion (trunk GGUF, MTP runtime directories, `.strata` packs) | GGUF read in place; merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`) are views | No second copy of a 100 GB file, no format to keep compatible. |
| Python HTTP server talking to the engine through a pipe | Server in the same process (Rust, soyokaze) | No tokenization round trip, no second process to supervise, true cancellation. |
| ~2,650 `STRATA_*` environment variables, per-card defaults | A typed `EngineConfig`; defaults derived from measured hardware properties | Behaviour must be predictable and every value configurable in one place. |
| Static expert-frequency profile file plus adaptation | Online frequency counting from the first token; no saved profile | Works for any model and any workload without a preparation step. |
| CPU expert kernels decode a weight block once *per token* | Decode a block once, apply it to every token that picked the expert | Verify windows and prefill put several tokens on one expert; Strata loses half its CPU throughput there on AVX2. |
| Decode reaches 35–40% of the bandwidth bound (many small kernels) | Fused kernels per sub-layer, submitted in batches | Launch latency, not bandwidth, is what limits a 3B-active model. |

## Workspace

```
crates/
  ertlm-gguf/        GGUF files: read (mmap) and write
  ertlm-quant/       tensor element types: block layouts and codecs
  ertlm-tokenizer/   byte-level BPE tokenizers
  ertlm-chat/        chat messages: prompt formats and output parsers
  ertlm-device/      kernels written with Mibri, and the memory and queues of a device
  ertlm-kernels/     those kernels, compiled together with the program
  ertlm-compute/     the arithmetic of models on a device: `Backend`, and where every weight lies
  ertlm/             the engine: model files, architectures, sampling, generation
  ertlm-server/      HTTP API: ErtLM REST, OpenAI-compatible, Anthropic-compatible
  ertlm-cli/         the `ertlm` command
```

The layers from the bottom, each of which knows only those before it:

1. `ertlm-quant` knows nothing of GGUF; `ertlm-gguf` knows nothing of models (it
   uses `ertlm-quant` only for the element types, so that a tensor's type and
   row size are checked once, at parse time). `ertlm-tokenizer` and
   `ertlm-chat` know nothing of the engine.
2. `ertlm-device` holds every kernel that is written with Mibri, and a safe
   interface to them: buffers, copies, products, attention, experts. It knows
   nothing of model files. The shapes that describe an operation
   (`AttentionShape`, `DeltaNetShape`, `HeadLayout`, `Gating`, ...) are defined
   here once, and every implementation takes the same ones.
   `ertlm-kernels` compiles these kernels ahead: a table of code for a device to look into, nothing else.
3. `ertlm-compute` has `Backend`, the operations that models are made of, on one
   device of `ertlm-device`. Everything that decides where a weight lies and
   who computes what is here.
4. `ertlm` holds what is about models: reading their metadata, the
   architectures, the sampler and the engine. No module of it asks what device
   it runs on, except for the defaults of `Engine::load`.

A GGUF writer exists next to the reader because tests build small model
files with it, and because a reader without a writer is half a codec.

#### One implementation for every device

The processor is a device like the others: Mibri compiles the same kernels for it, and
`--device cpu` opens it. What a card has no room for is computed by the processor,
too, with the same kernels on a second `Device` (`Backend::processor`), which is
opened when it is first needed.

Before, there was a second backend for the processor: about 5000 lines of
kernels with intrinsics for AVX2 and NEON, calls of Accelerate, a trait that every
architecture was generic over, and architectures of which half ran on the host
only, because their operations existed there first. Everything had to be written,
tested and explained twice, and the two gave different results.

It was kept once more when Mibri 0.3 came, as its processor backend was 16 times slower at prompts.
What made the difference was not that the code was written for the processor, but four things
that kernels can say, and some that Mibri had to learn (see "Kernels on the processor").
Speeds before and after are in [testing.md](testing.md#without-a-backend-for-the-processor-2026-12-26).

`DeviceOptions::in_place` set to false makes a device that shares the host's
memory copy and move weights as a card does: the expert caches, copies ahead
and moves run in every test run that way, also on machines without a card.

## The engine

### Model description

The engine's interface is two traits. A `Model` is the shared, immutable
weights of one architecture; a `Sequence` is one conversation's state (KV
caches, recurrent states) and has one operation, `forward(tokens) -> logits`.
`Architectures::load` picks the implementation by `general.architecture` and
refuses any architecture it does not list: a file is never run by an
implementation of a *similar* architecture.

Each architecture module reads its metadata keys into a config struct (a
missing key is an error, never a guessed default) and checks every tensor's
shape when it maps it. The arithmetic lives in shared pieces (`ertlm-device`,
`Ops`, `Rope`), so an architecture module is a description plus the order in
which shared operations run.

Tensors stay in the memory-mapped file (`Matrix` is a view, not a copy); only
small tensors (norm weights, biases, convolution taps) are decoded to `f32` at
load. A merged GGUF tensor (`attn_qkv_gate`) is split by row views, without
copying.

The design the components are meant to converge to, which does not exist yet:
a `ModelSpec` built from GGUF metadata by an architecture module, which would
do exactly two things: read the metadata keys of its architecture into the
`ModelSpec`, and map tensor names to the weights of each component. It would
contain no arithmetic.

A model is a stack of layers; each layer is a **mixer** and a **feed-forward**,
joined by a **residual**:

| Component | Variants |
|---|---|
| Mixer | `Attention` (GQA; optional q/k norm, output gate, partial RoPE, sparse indexer), `GatedDeltaNet`, `LatentAttention` (DeepSeek V4: latent KV, sliding window, compressed KV, indexer, KV sharing) |
| Feed-forward | `Dense` (SwiGLU), `MoE` (router variants: softmax, sigmoid, sqrt-softplus, token hash; shared expert with optional gate) |
| Residual | `Plain` (pre-norm), `GatedHyperConnection` (Qwen4), `ManifoldHyperConnection` (DeepSeek mHC) |
| Extras | `NgramEmbedding` (Qwen4 n-gram/PLE table, DeepSeek Engram), `MTP` heads |

The components would be written once and shared. A new architecture would be a
new mapping, not a new engine.

A model is refused if its file holds a tensor that nothing read (`Weights::check_unread`, which
llama.cpp does by counting them). `Weights` remembers every tensor it hands out. A file with biases
this implementation does not know, with more layers than its metadata says, or without the key that
tells the prediction layers from the others used to load, and answered as another
model would. An architecture names what it does without, each with the reason why that changes no answer:

- The blocks of the prediction layers, which only guess tokens that the model then checks.
- `exp_probs_b.bias` where DeepSeek V4 routes by token, as there is no choice for it to change;
  V4's table for that in a file of V4.1, which does not route so; and the scores of V4.1's blocks of one
  position, whose softmax is 1.

Tables of rope frequencies are not among them: they stand for a scaling of the rope, and a rope without it
is wrong. Considered and set aside: a warning, which nobody sees who
calls the library or reads the answers of a server.

A value of the metadata must be finite as the `f32` it is computed with, and so must the biases by which experts
are chosen, the clamps, the scales and the constants of hyper-connections (`Weights::positive`, `Routing::validate`,
`Manifold::validate`). An epsilon of 1e300 made every logit equal, and a bias that is no number chose
experts by chance: both gave answers. Whatever loads must also run, so sizes that
a kernel refuses are refused at load.

The tokenizer must have as many tokens as the embedding has rows. The model chose tokens without
a text otherwise, which were missing in the answer (an end token among them would never end one).

### Placement

`Backend` decides where each weight lives. Every weight has a *read rate*:
the expected bytes read per generated token.

- Dense weights are read once per token: rate = size.
- A routed expert is read with the probability that it is chosen, which starts at
  `top_k / n_experts` and is then counted.
- Embedding-like tables (token embeddings, n-gram tables, Engram) are read a few
  rows per token: rate ≈ 0. They stay memory-mapped and are never copied to VRAM.

Weights are placed in order of rate per byte: VRAM first (after reserving the KV
cache and the work buffers), then locked RAM, then the file itself
(memory-mapped, read from SSD). Experts in VRAM form a cache that is re-ranked
while the model runs.

#### Threads and copies: what is easy to get wrong

- A step of the engine may wait for a copy of experts that a thread is still
  making. So whoever makes a copy must wait for nothing that a step holds. The
  threads of `Workers` start with a piece of work and end with it: nobody can
  come to wait for others in the middle of it. In a pool of threads with parallel
  iterators, one that waited for the others of its loop took the next
  step meanwhile and ran it on top of its own wait: the step waited for the
  copy, the copy for the step, and the server stood still for good.
- A layer whose missing experts were copied ahead gives none of the others up
  until its call (`ExpertCache::ahead`): they would be neither in a slot nor in
  the copy, and the call would route on the host after all.
- The limit of a device's memory is checked and taken in one step
  (`Account::reserve`), as several threads and models allocate. Dropped memory counts until a
  wait that began after the drop is over; counters that only grow keep two threads
  that wait together from giving it back twice.
- Work beside the main queue fails by itself. Some drivers signal its end as
  that of any other, so `Device::check_copies` looks at every such copy, and reports a failure to
  every thread, not only to the one that found it. It also waits for copies that are over: only
  that lets go of the memory they used (`Fence::is_done` just asks).
- Not too much work is handed over at once (`Device::spend`, `Device::HEAVY`): systems end work of a
  card that takes some seconds, and the device is lost then, for good. The operations say how many
  multiplications they take, which is right to a small factor on every card.
- Nor is one dispatch too much (`Device::portions`), as nothing else can end it sooner: one attention of 24 heads of 256
  values, of 576 tokens over 256K positions, took an M5 3.7 s, and two are the most with AMD's driver on Linux. What
  grows with tokens times positions or experts is divided for several dispatches, each counted by itself:
  - Products and experts by rows of the matrices, in the rows that a workgroup takes.
  - Attention by tokens, in those of a workgroup, and each portion as an attention of its own: with fewer tokens it
    divides the positions into more parts, as many as fill the device (`Splits`). Dividing the positions alone was
    considered: their parts need room for a result of each token and head at the same time, which is hundreds of
    megabytes in the case above. The tokens of one workgroup stay together. Over a million positions they take one and a
    half times as much as intended.
  - The scores of keys by tokens, which were in parts already for want of memory.
  - Not the Gated DeltaNet: 18000 tokens, more than any pass has, take a third of what is allowed
    with the largest state of a supported model.
  What is small enough stays one dispatch of the same kernel. On an M5 nothing got slower by it: the attention above took 3.57 s
  in twelve parts for 3.59 in one.

#### The reserve

What stays free of weights has to hold the caches and the temporaries of the
longest pass. The two kinds of models need different amounts, and pay
differently for them:

- With routed experts: 2.5 GiB (`DeviceOptions::DEFAULT_RESERVE`) and passes of 4096 tokens. A
  pass copies the experts that are not on the device, so long passes cost
  less per token.
- Without: 1.25 GiB (`DeviceOptions::DENSE_RESERVE`) and passes of 1024. Nothing but a few
  rows is copied for a pass, so long ones gain nothing, while every byte the
  reserve keeps out of the device's memory is read by the host for every
  token. Qwen3.6 27B Q4_K_M (15.7 GB on a 16 GB card, 32K context, tokens per second, prompt /
  generation):

  | Prompt | 2.5 GiB, passes of 4096 | 1.25 GiB, passes of 1024 |
  |---|---|---|
  | 4096 | 619 / 8.7 | 628 / 11.8 |
  | 8192 | 586 / 8.1 | 597 / 10.5 |
  | 16384 | 527 / 7.1 | 539 / 8.6 |

  Models that fit whole read prompts as fast in passes of 1024 (0.8B, 8192 tokens:
  10209 against 10141 tok/s).

Key/value pages keep to host memory while less than `--gpu-kv-floor` (1.5 GiB)
is free, which is always the case for a dense model that fills the card. A floor
of 0.5 GiB measured the same at 4K and 16K (11.7 and 8.6 tok/s), and one of 0.25
left too little for passes of 1024, so the default stays.

A device that uses the host's memory has no other for pages. They took it all the same
once, past the floor: one long sequence left not 4 KiB for the work of any other. Now a page is
refused there, once nobody has pages or experts left to give up (`Device::reclaim_for`), and that sequence alone runs out of memory. The floor is lower there, half of
`Device::margin` (256 MiB, beyond the margin's own 512): passes have 512 tokens, and a floor for the long passes of cards
would refuse small models on machines with 8 or 16 GiB that they run on.

These are estimates, and other programs take memory too. A pass that finds none
is no failed request (`Engine::prefill`): its sequence is dropped and the prompt
starts again, first without the prefix cache's sequences, then in passes half as
long, down to 64 tokens. Later prompts begin with the length that worked, and
each successful one tries an eighth more: a limit that only fell let one short
moment slow every later prompt down, and one learned from the failure of a
short prompt was far below what fits. Before, the same 27B with a reserve of 0.8 GiB
answered every prompt of 2048 tokens with an error; now it runs (449 / 12.6).
`ComputeError::OutOfMemory` is an error of its own for this: no other failure is worth a
second try. The server answers what remains of them with 503, not 500.

A pass that finds no memory while an answer is written does not end it either (`Generation::recover`). The
sequence is dropped with the cached ones, and made again from the tokens it was given, as a prompt is, with the last one
that was to run. The sampler and the text are not touched, so the answer is the same. Such an answer
guesses no more: a pass over guesses takes more memory than one over a token, and guesses may never cost an
answer. It happens three times for an answer at most: each time everything is computed again, and
memory that is short that often will not suffice. The tokens are kept for this whether or not something else
needs them (four bytes each).

What exists today:

- `Backend::weight` puts a matrix in VRAM if it fits beyond the reserve
  (`DeviceOptions::reserve`, `--gpu-reserve`; see "The reserve" below) and the
  kernels know its type. Otherwise it stays memory-mapped (`DeviceWeight::Host`).
  Weights can reuse the smallest suitable 256-byte-aligned tail of any
  persistent allocation. Counting an entire new chunk against the remaining
  budget and shortening it near the reserve prevents a small last matrix
  from spending 256 MiB. An allocation rejected for lack of memory leaves
  that matrix on the host. Other errors propagate.
- Qwen3.5-family dense decoders first plan the projections together,
  omitting the lookup-only embedding table and any unused trailing layers.
  A tied embedding counts once. Placing the output first reduces the risk
  of needing a large contiguous allocation after all other weights.
  When the estimated spill exceeds 2% and is at most a third of the large
  Q4_K, Q5_K and Q6_K matrices, their rows are split. The split leaves the
  reserve intact. The first rows stay on the device. The backend reads the
  shared input back, launches the resident rows together, hands them to
  the device (`Device::start`: work is submitted in batches, and an unfinished
  batch would leave the GPU idle meanwhile), then computes the remaining
  rows on the CPU. From `--gpu-copy-tokens` on they are copied to the
  device instead. Setting `--gpu-copy-tokens 1` disables this row split. No
  placement state is shared across model loads.
- For a product of fewer than `DeviceOptions::DEFAULT_COPY_TOKENS` (16) tokens the CPU
  multiplies it, reading the activations back for it: it reads the matrix
  from RAM faster than the bus copies it. For more tokens the matrix is
  copied to the GPU for the call and multiplied there: the CPU computes far
  more slowly than the bus copies. Qwen3.6 27B Q4_K_M (2.2 GB of it left in
  RAM with the default reserve) read a 2048-token prompt at 52.7 tok/s with
  every product of those matrices on the CPU, and at 199.5 with them copied.
  The copies come from the model file's memory pinned in place (when
  pinning is allowed, as for the experts: `--gpu-pin-experts`), or, for the
  matrices the GPU stores compacted (16-bit floats as Q8_0), from a compacted
  copy in pinned memory made at load; otherwise through staging memory. Each
  copy waits for the work queued before it (its buffer may be memory that
  work frees) and the product waits for the copy; overlapping the copies
  with the layers' work is still to do. When the GPU has no memory for the
  copy, the CPU computes the product, as before. The threshold is
  `DeviceOptions::copy_tokens` (`--gpu-copy-tokens`). The pinned bytes are
  counted against the same RAM rule as the experts' and given back when
  the matrix is dropped; `HostMatrix` holds its pinning before the matrix,
  so that the memory is unpinned before the file's mapping can go. An architecture loads every dense
  weight before any expert, so dense weights take VRAM first.
  `DeviceOptions::keep_bytes` exempts small 16-bit matrices from Q8_0
  compaction by original byte count. The pinned copy, stream layout and
  slot allocation use the same policy. A background move follows the
  format recorded in its destination slot. A block with NaN in it gets NaN
  for its scale (`GGMLType::quantize`): the codes have none, and as code 0
  a damaged weight was a plain zero on the GPU and NaN everywhere else.
- `Backend::experts` receives the experts of every layer at once and gives
  each layer the same number of VRAM slots (each layer routes the same number
  of experts per token, so none needs the room more). Which experts start in
  VRAM is arbitrary; every call counts each token's choices (decayed by
  0.995 per call). During the first 24 calls of a layer, a decode pass
  may rebalance on every call. After that the interval is four calls.
  `device/experts/ranking.rs` selects only the strongest candidates and weakest
  occupied slots needed for up to four moves in flight. It sorts this
  shortlist by count and index, preserving ties. A replacement needs
  a count over 1.25 times the incumbent's. Empty slots can be filled
  immediately. The plan excludes pending copies. Completion events
  still govern when an expert becomes visible to the router.
  Considered and set aside: a saved per-model frequency profile (Strata's),
  which needs a preparation step and does not follow the workload.
- Experts of a type the kernels do not handle are not pinned and stay the
  CPU's. Pinned memory is what the GPU copies experts from to compute them,
  and a pinned expert was sent there by its cost alone: every call of such
  a layer failed. The experts of a layer are pinned as one range only where
  they lie one after another in one file's mapping (the experts of a merged
  tensor do).
- In a mixture-of-experts call the GPU's experts are queued first; the CPU
  computes the others meanwhile, from RAM, on the token rows read back once.
  Each expert's output goes to the token's slot, and the slots of a token are
  added in the order of its route (`moe_combine`), so where an expert ran
  changes the result only by floating-point rounding (the CPU's 8-bit
  activations, the GPU's f32 ones).
- Locked RAM and reading experts from SSD on demand are not done: the file
  stays memory-mapped and the operating system pages it.
- For long windows (prompts), two host costs came to light only once the
  experts' copies overlapped the layers' work. On Qwen4 35B, 8192 tokens per
  pass:
  - Reading every layer's input back for the CPU's experts took 10% of the
    prompt, although with the experts copied ahead the CPU computes none.
    The input is now read back with the router's logits only up to
    `EAGER_INPUT_VALUES`, which keeps decoding at one wait per layer, and
    otherwise only when the CPU computes some expert.
  - Routing on one core took another 10%. `Routing::routes` now works in
    parallel from 128 tokens, with the same result.

  Together these took the prompt from 760 to 1060 tok/s (8192-token passes).
  With 2048-token passes it went from 830 to 970 tok/s: those copy the
  experts that are not in VRAM four times instead of once, at about 25 GB/s.

### Backends

`Backend` (in `ertlm-compute`) has the operations that the architectures need,
each over `n` tokens at once: matrix products (several sharing one input),
norms, residual add, SwiGLU, per-head norm and RoPE, attention over one or
several caches (with a gate, with sinks, over a window or a selection of
rows), a whole Gated DeltaNet step, hyper-connections, a mixture of experts, the
choice of rows by an indexer, compression of blocks of positions, and n-gram
embeddings. Its tensors hold f32 activations; weights stay in their file's element
type.

The operations are deliberately coarse (a Gated DeltaNet step is one
operation, not ten): a GPU then runs a few kernels per layer instead of
dozens. They are also general enough to be shared: the Gated DeltaNet's gate
activation and its number of updates for each token are parameters (Qwen3.5
uses SiLU, Qwen4 a sigmoid, NemoChonk three updates and a norm after the gate), and
one attention serves the gated one of Qwen, the windows and compressed rows of DeepSeek, and
the chosen positions of NemoChonk (`AttentionSource`).

Every interface of Mibri is a feature (`vulkan`, `cuda`, `hip` and `metal`, all on
by default); the processor is always there.

`crates/ertlm-compute/src/` is made of these parts:

| Module | What it holds |
|---|---|
| `backend.rs` | opening a device, and the operations that are one kernel |
| `operands.rs` | what operations take besides tensors |
| `options.rs` | `DeviceOptions`: every value a user can set, and the defaults with their measurements |
| `weights.rs`, `dense.rs` | where a matrix lies, how it is stored, products of those left to the processor, splitting by rows |
| `caches.rs` | the plan for the caches of keys and values and their page pools |
| `recurrent.rs`, `compress.rs` | states of Gated DeltaNets and of block compression |
| `experts.rs` | placing the experts of every layer, counting and moving them |
| `experts/cache.rs`, `ranking.rs` | a layer's slots, giving their memory up, which experts to move |
| `experts/copies.rs` | the one way experts get to the device (`ExpertCopy`), the threads that do it, the copy ring, copies ahead |
| `experts/mixture.rs` | a mixture-of-experts call, routed on the device or on the host |
| `routing.rs`, `ops.rs`, `workers.rs` | what the host does without kernels: routes, scalar functions, threads |

A matrix in a buffer of the device is described by one type (`Placement`:
offset, element type, rows, columns, row size), wherever the buffer comes
from. Copies ahead of a layer and moves of single experts take the same path
(`ExpertCopy::run`): from pinned memory where every matrix has a place there,
else through staging memory. A thread that copies lets go of the device before it reports that
the copy is queued: otherwise it could be the last one to hold the device while the
program ends, and drivers crash when they are closed then.

Considered and set aside: an operation-level graph (ggml's approach), which
is more general but needs a graph compiler to be fast; and one engine per
device (Strata's), which duplicates every architecture.

### NemoChonk Preview

The canonical `nemochonk` layout carries wide residual coefficients with
the converter's transforms folded in. Attention is either three-update
Gated DeltaProduct with causal convolution or sparse multi-query attention
without RoPE. Both Nano's score-space and Flash's logit-space router
corrections select the top experts. Their mixture weights come from the
uncorrected sigmoid probabilities. The feed-forward path uses
soft-clamped squared ReLU (`relu(16 × tanh(x / 16))²`), including the shared
expert and optional dense FFN.

Everything runs on the device: Gated DeltaProduct is the kernel of Gated DeltaNets
with three updates for each token, the sparse attention takes the positions that `PagedKeys` chose, and
the routed experts are experts without a gate (`ExpertGate::ClampedSquare`). A failed
forward invalidates the sequence to prevent reuse of a partially updated cache. The
loader accepts trailing size-one axes in GGUF tensor descriptors. It checks all
significant dimensions, including the actual layer schedule and each expert's geometry.

The conversion contract is defined by
[llama.cpp's NemoChonk implementation](https://github.com/ggml-org/llama.cpp/blob/de66854b32405bd7a174e32a4b7f6782cc960ed9/src/models/nemochonk.cpp)
and the [Mistral reference runtime](https://github.com/mistral/Mistral5-NemoChonk-Preview).
The text implementation skips a trailing embedded MTP layer.

### Kernels on the processor

The kernels of `ertlm-device` ask in a few places how lanes should divide their
work (`ProductPlan`). On the processor:

- **Lanes read neighbours.** `Share::Runs`, what a graphics card likes, gives each
  lane 32 neighbouring values, so that a vector of lanes collects values from
  eight places. With `Share::Values` the lanes hold neighbouring values, and a vector
  is one load. This alone was a factor of five to ten.
- **No barriers.** A workgroup is one subgroup. Barriers cut a kernel into pieces that
  Mibri runs one after the other for all subgroups, with everything in between in memory.
- **Few tokens multiply integers** (`Share::Words`), except for plain floats and FP4. Inputs are rounded to signed bytes
  (`CodedInputs`, a unit for each 32 values) and multiplied with the codes of the
  weights by `dot4_signed`. `DeviceOptions::exact` (`--exact`) turns that off. A
  NaN or an infinity among the inputs becomes the unit of its run, and so reaches every result.
- **Many tokens use tiles** (`Mul<Tile>`), Mibri's kernels for AVX2, AVX-512, NEON and
  Accelerate. The weights are unpacked to f32 once for up to 16 tiles of tokens.
- **What belongs to whole runs is computed for eight at a time** (`CodedRuns`). A K-quant
  block has eight or sixteen scales, packed in six bits. Computed for each run by itself they
  took more than half of all instructions. Now each of eight lanes has the scale of one
  run, and a run takes its own from there with `Subgroup::shuffle`. This holds for every type:
  what is not written out for a type comes from decoding the run whose number is the lane's.
- **Words are loaded from where they are** (`Bytes::shared`). Graphics cards read words at multiples of four only, so a word
  is made of two. Processors need not do that, and it kept their compilers from vectors.
- **The entries of IQ4 are signed bytes, too** (`Codes::entries`). Looking them up takes more than the
  product does, but less than half of what products of floats took.

  2048 x 2048, one token, on a Ryzen 9 5900XT, microseconds:

  | | Q4_1 | Q5_0 | Q5_1 | Q2_K | Q3_K | IQ4_NL | IQ4_XS | Q4_K |
  |---|---|---|---|---|---|---|---|---|
  | Before | 47 | 181 | 216 | 49 | 57 | 120 | 125 | 33 |
  | Now | 33 | 36 | 41 | 31 | 42 | 75 | 72 | 33 |
- **Long sums are several short ones** (`HeldRows::sum` of Gated DeltaNets). Each addition waits for the one before, four cycles on most processors.
  With four sums side by side the recurrence takes an eighth less on the Ryzen and about a fifth less on an M5. `Language::any_order`, which leaves that to the compiler,
  gave 1 to 6% there: the lanes are vectors already, and it does not divide their sums further.
- **Experts are divided by their number of tokens** (`Device::halves`). A card computes
  tiles of up to four tokens as if all had four, which costs it nothing. A
  processor would multiply by tokens that are not there.
- The plan never asks for a processor's name. All of this follows from the kind of
  device and from the tiles Mibri says it has.

What Mibri learnt for it, for everyone who uses it: threads that stay awake for a moment and are asked for by how
long the kernel took last time; whoever waits for a result runs the work itself; one thread for each core;
products of bytes with `pmaddubsw` where the numbers allow it; tiles for the shapes that
kernels ask for, and Accelerate's; `MemoryLocation::DeviceWrite`. Its documentation says why.

Set aside:

- More or fewer than 16 tiles of tokens for each unpacking of weights (`ProductPlan::TOKEN_TILES`). Prompts of 1024 tokens of Qwen3.5 0.8B on the Ryzen:
  616 to 622 tok/s with 4, 620 to 633 with 8, 654 to 682 with 16, 548 to 562 with 32, 471 to 476 with 64, whose inputs leave the second cache.
- A type of its own for halves, as inputs of the tiles: the processor would only convert them.
- Packing the inputs of many tokens in the order of the tiles: 10% faster at 16 tokens, nothing
  from 64 on, for a second layout that everything that reads them must know.
- Unpacked weights kept for the next call: they are eight times as large as the
  weights, and RAM is what models lack.
- A second backend beside this one, for processors. It would be 15 to 40% faster on Apple's
  processors, whose GPU is faster than both, and hardly on x86-64.

### Device kernels

`crates/ertlm-device` holds every kernel, written once in Rust with
[Mibri](https://github.com/nercone-dev/mibri), and a safe interface to them.
Mibri compiles a kernel for the device when the program first runs it:
SPIR-V for Vulkan, PTX for CUDA, a code object for HIP, MSL for Metal, machine code for the processor. No SDK
is needed to build, one binary serves every GPU, and Vulkan brings Android,
FreeBSD and Intel GPUs.

Before, the kernels were three sources: one for HIP and CUDA, one for Metal,
and for Metal a second path through Metal 4's tensors, about 14000 lines with
their bridges. Every architecture had fused Metal paths of its own in the
engine, since Metal ran only matrix products beside the CPU. Now one backend
runs every operation on every device.

| Module | What it holds |
|---|---|
| `device.rs` | the device, the queue of work, batches |
| `shapes.rs` | the shapes that describe operations |
| `memory.rs` | buffers, the pool of temporaries, the arena of weights, imports, copies |
| `blocks.rs` | decoding of ggml's block formats |
| `products.rs` | matrix products |
| `experts.rs` | routing and routed experts |
| `kv.rs`, `attention.rs` | paged caches and attention over one or several of them |
| `index.rs` | pages of indexer keys, and the choice of the best |
| `compress.rs` | compression of blocks of positions to a row (DeepSeek) |
| `delta.rs` | Gated DeltaNet and DeltaProduct, n-gram embedding |
| `tensors.rs`, `rows.rs` | elementwise operations, norms, streams, heads |

The interface is safe: every operation checks the sizes, offsets and owners
of its buffers before a kernel sees them. Inside, kernels reach weights by
address, which Mibri cannot check, so those checks are what keeps them in
bounds. Kernels that read much run without Mibri's own bounds checks
(`Language::unchecked`): an index that depends on data
must be limited in the kernel, and rows, tokens or heads that do not exist
must not be read, not even to throw the value away.

Mibri 2.0 leaves most checks out by itself, but not all. Set aside: having them as a second line of defence. On the RX 9060 XT through Vulkan, and an M5:

| | Without checks | With checks |
|---|---|---|
| Product of 4096 x 2048 with one token, Q4_K | 13.2 us | 21.4 us |
| with 2048 tokens | 727 us | 743 us |
| Attention, one token over 1024 positions | 46 us | 73 us |
| 4096 tokens over 8192 | 16.31 ms | 16.37 ms |
| 512 tokens over 2048 (M5) | 5.6 ms | 6.5 ms |
| Gated DeltaNet, 512 tokens | 447 us | 611 us |
| Routed experts, 64 tokens | 2.2 ms | 2.5 ms |

They would not cover the weights and the pages of caches either, which kernels reach by address. So what is checked on the host, and
limited in the kernel where a device made it, has to be right with or without them.

#### Kernels compiled with the program

`ertlm-kernels` compiles the kernels for processors ahead. Its build script goes through the operations of
`ertlm-device` on a device of Mibri's that computes nothing and notes the kernels it is asked for (`rehearsal.rs`), and
Mibri writes them as Rust, or as what the driver of a GPU takes.

The reason is systems that let programs make no code: programs with the hardened runtime on macOS, `MemoryDenyWriteExecute` of
systemd, SELinux. Mibri goes through kernels step by step there. The results were right, so this
was taken for a matter of rare systems for a while, without a measurement of the speed. A synthetic model of 8 layers (`benches/model.rs`, Q8_0),
prompt and generation in tok/s, code forbidden by the system itself:

| | Compiled ahead | M5: Q8_0 | Q4_0 | Ryzen 9 5900XT: Q8_0 | Q4_0 |
|---|---|---|---|---|---|
| Code allowed | no | 2852, 518 | 2856, 256 | 1917, 285 | 2454, 241 |
| Code allowed | yes | 2918, 565 | 2926, 557 | 1860, 310 | 2250, 510 |
| No code | no | 162, 4 | | 218, 5.6 | |
| No code | yes | 2914, 552 | 2923, 551 | 2032, 312 | 1936, 509 |

- **Rust's compiler makes better products of bytes** than Cranelift, which writes code while the program runs. A product of a 4096 x 2048
  matrix with one token took 47 instead of 89 us for Q8_0 on the Ryzen, 66 instead of 199 for Q4_0. With few tokens
  bytes beat floats for every type then (`examples/engines.rs` of `ertlm-kernels` compares them). With Cranelift alone, as in builds without
  the feature `precompiled`, floats would be twice as fast for Q4_0 and Q4_1. That was not worth a rule of its own.
- **Codes lie at any address.** Products of bytes read them as words, which start at multiples of four only by chance. Before Mibri 1.0.1 only
  Cranelift made code that may do so. Mibri's interpreter and what it wrote as Rust took them for aligned words: undefined behaviour, although the results were
  right.
- **Not every kernel.** Each type, number of tokens and size of heads is a kernel of its own. There are about 630 now: those
  for the types of nearly all published files, experts with up to 128
  tokens each on average, and the heads, experts and indexers that the `config.json` of the supported models name. A guess is not enough there: the
  first list had indexers of 16 heads, where the models have 4, 32 and 64, and nothing says so but the time it
  takes. `nemochonk` is missing: its streams, attention and experts take kernels of their own.
  Constants of kernels that only depend on the model, and gain nothing, are better arguments (`heads` of `normalize_queries_and_keys` was one).
- **IQ1_S to IQ3_S belong to them**, although few files have them: they are what experts of the largest models are stored in, and those are what
  processors compute. Compiled ahead a product with one token takes a third of the time (2048 x 2048 on the Ryzen: 50 instead of 153 us for
  IQ1_S, 70 instead of 221 for IQ2_XXS, 70 instead of 226 for IQ3_XXS). They make the build of this crate take 103 instead of 68 seconds there, and the
  program 6 MB larger. The interpreter's hundredth of the speed would be too slow for such models altogether.
- **Rust's compiler needs more than 8 GB of memory for this crate** (7.8 to 8.6 on an M5, 5.4 before the types from IQ1_S to IQ3_S). The kernels are 800,000 lines of
  Rust, and most of it is taken before any code is made: by the types and the borrow checker, for all kernels at once. So more
  `codegen-units` change nothing (7.8, 7.5 and 7.6 GB with 16, 64 and 256). Several crates would not either, since Cargo compiles them at the
  same time. Fewer types do (`ERTLM_KERNEL_TYPES`). The library has no test harness (`test = false` in its `Cargo.toml`): `--all-targets` compiled
  every kernel a second time for it, at the same time, and 14 GB were too much for GitHub's ARM runners with 16. They stop then without a
  message of the compiler. Keep tests of this crate in `tests/`.
- With 16 `codegen-units`. (Each kernel has a file, and `precompiled!(static KERNELS)` a module for each. With all of them in one value, as in the
  first version of Mibri that could do this, the build took more than ten minutes.)
- **Only AVX2 on x86-64.** Older processors would double the time of the build for everybody.
- Without optimization the kernels are slower than interpreted ones, and for size (`s`, `z`) 15 times slower than those
  of the compiler at run time, so the build script makes them for `opt-level` 2 and 3 only, and the workspace
  sets 3 for this crate in every profile. A program that depends on ErtLM should do the same for its own debug builds.
- The crate is apart from `ertlm-device` because its build script needs that one, and because its profile is another one.

Kernels for GPUs compute equally fast either way, so they are compiled ahead only if the build is told to
(`ERTLM_KERNEL_DEVICES`). The first prompt of the same model and eight tokens took:

| | When it is needed | Ahead |
|---|---|---|
| HIP (RX 9060 XT), each start | 6.0 s | 0.03 s |
| Metal (M5), only the first start: macOS keeps the result | 1.7 to 3.7 s | 0.9 s |
| Vulkan (RADV), without and with the driver's own cache | 0.22 s, 0.03 s | |

- HIP is not compiled ahead by itself because the code is for one architecture (11 MB for all types), and needs ROCm and four more minutes at the build.
  `--gpu-cache` does as much from the second start on, for every card. Metal's libraries are 15 MB, for a gain at one start.
- Set aside: Vulkan and CUDA. What could be made ahead is SPIR-V and PTX, which the driver compiles as before. Mibri
  writes them in some milliseconds. A profile for Vulkan also has to be read from a real device of each kind.
- Set aside: leaving the compiler at run time out (Mibri without `jit`): every kernel that is not in the table would be interpreted.
- Set aside: fewer sizes of tiles for processors (1, 4 and 16 instead of 1, 2, 4, 8 and 16), for fewer kernels: prompts of 40 tokens
  took a third longer, and those of 130 to 256 tokens 15%.

`Device::open` asks for subgroups of eight lanes for interpreted kernels too, because the 32
that Mibri would take do not fit the runs of the block formats.

#### Fusing small kernels

Tried and set aside: one kernel for a residual's addition and the norm after it, and one for a
feed-forward network's gate and up products with their activation, which take
three waits per layer away. Generation of Qwen3.5 0.8B went from 258.6 to 262.2 tok/s on an RX
9060 XT (1.4%) and was the same within noise on an M5. Larger models gain less,
as the same few microseconds stand beside larger products. Two more kernels to keep
right cost more than that.

#### Which device

`DeviceChoice::Auto`, the default, opens the first device of the list that opens. The processor was the default
before: whoever did not read the documentation got a tenth of the speed. An interface that is
named is asked alone (`Device::list_of`), because looking for all devices loads every driver, which takes 66 ms and 78 MB on a
machine with ROCm.

`Device::list` lists what Mibri finds, the processor last, without software renderers
(llvmpipe), which are slower than the processor as a device of its own. The same card appears once
for each interface that reaches it, Vulkan before HIP and CUDA: on the
RX 9060 XT prompts run faster through Vulkan, and its driver compiles a
kernel in 1 to 10 ms where HIP takes 0.2 to 1.5 s. `--device hip` and so on
name an interface, and `--gpu-cache` keeps what HIP compiled.

Two things favour HIP on that card, and are not in ErtLM's hands. Its
firmware raises the clocks sooner: work that comes and goes, as while the CPU
computes the layers that do not fit, ran at 1.8 GHz through Vulkan and at
3.3 through HIP. And one operation with waiting for it takes 25
microseconds, against 45 through Vulkan (15 of them to submit), which counts
where the CPU and the GPU take turns for every token.

#### The queue

Handing work to a device costs more than most operations take, so
operations are collected and submitted together (`Device::BATCH`), sooner when
the device has nothing to do (`Device::EAGER`). Whoever computes on the host
beside the GPU must call `Device::start` first: without it the last few
operations wait until something reads a result, and host and GPU work in
turn. Copies that run beside the kernels go to a second queue; work that
uses what they write waits for their fence.

Set aside, each measured with Qwen3.5 0.8B on the RX 9060 XT, where a token takes 432 commands and hardly any time to compute:

- **A `Plan` of Mibri's for a token**, which records its commands once and submits them again for every token. Replayed with nothing for the
  host to do, those commands take 3.70 ms through Vulkan, and 4.7 through HIP. Generation takes 3.85 and 5.4: the host records while
  the card computes. So 4% (12% with HIP) is all there is to gain with the smallest model, and less with
  any other. For that every position would have to come from a buffer instead of an argument, all temporaries of a token
  would stay allocated, and a plan would end with every new page of a cache.
- **`Commands::finish` for each batch**, which moves independent commands together: 2% slower (259 against 264 tok/s). The operations are
  in a good order already.
- **Asking for the end of work instead of waiting for it**: an operation and the copy of its result take 49 instead of 60 microseconds
  through Vulkan, and the same through HIP, for a core that is busy all the time.
- Other limits than 48 and 6 commands (`Device::BATCH`, `Device::EAGER`): 241 to 258 tok/s against 255.

#### Matrix products

- Up to 4 tokens (8 without matrix units): lanes of a subgroup share a row
  of weights, a run of 32 values each, and every token's values are
  multiplied with the unpacked run. 5 to 8 tokens this way spill registers,
  so matrix units take over at 5.
- More tokens: a workgroup unpacks 32 rows of weights into shared memory
  once and multiplies them by up to 128 tokens (64 on Apple's smaller units).
  Large units take 64 rows from 65 tokens on. On an RX 9060 XT, 5120 x 5120
  Q4_K by 2048 tokens: 36 TFLOPS with 32 rows, 45 with 64.
- Unpacked rows lie a few values further apart than they are long
  (`Lines::apart`). Shared memory is made of banks that serve one lane at a
  time, and with rows of a power of two all lanes ask the same bank: 20 instead
  of 34 TFLOPS on that card, and a sixth less on an M5.
- What is long and rarely needed must not be unrolled: the second computation
  of overflowed elements, copied 64 times, made the kernel take 18 ms to build
  instead of 4.
- Matrix units take f16. A row of activations is divided by a power of two
  that brings its largest magnitude into [2^13, 2^14), and weights are
  multiplied by 64: nothing of either overflows in practice, and the
  precision of small values is kept. A weight that does overflow gives an
  infinite or undefined sum. That is seen, and the element is computed again
  in f32.
- F32 matrices (routers, the queries and keys of sparse selection) never go
  through f16: a rounding could change which experts or blocks are chosen.
- A block format is decoded by loading only words that hold some of its
  bytes. A 34-byte Q8_0 block read as nine words touches the word after it
  where the block starts two bytes past a word. That is easy to get wrong
  and mostly harmless, until the last block of a buffer ends where the
  device's mapping ends: Vulkan then loses the device. The test
  `decoding_reads_nothing_beyond_the_last_block` places blocks before a page
  that must not be read.

Set aside: 8-bit matrix units, which Mibri has. The blocks of 32 values have
a scale each, so sums could only be taken over two or four steps of the units
before they must leave them to be scaled. The former HIP kernels did so with the
layout of the tiles in the registers, which is only known there, and were 8%
slower for dense products than halves with the scales multiplied in. Metal 4's
tensors are not in Mibri.

#### Attention

Both kernels keep a running softmax, so that nothing grows with the context,
in powers of two (`exp2` is one instruction on most devices). The positions are split between
workgroups when there are too few for the device, and `join_splits` merges
them.

- Few tokens: each subgroup takes every so-many-th position and reads a whole
  key and value for all query heads that share it. Subgroups are merged in a
  fixed order. An atomic sum made outputs differ between runs, which broke
  exact snapshots. Weights are relative to the first score, which is replaced
  only by one 2^64 times as likely: following the highest score took two
  `exp2` and a rescaling of all sums for each position, more than half of the
  time.
- 16 tokens and more, with matrix units: a workgroup takes up to 128 query
  rows of one key/value head, as many as its shared memory allows, since all
  of them share what is read. The rows must be a multiple of the query heads
  per key/value head (24 heads over 4 take 96): with 64 rows for every
  shape, Qwen3.6 27B fell back to the first kernel, five times slower.
  The sums of values stay in the matrix units, where they cannot be scaled.
  So probabilities are taken relative to the row's first highest score, and
  only when a score rises far above it are the sums put away in memory and
  begun again.
- With matrix units keys, values and queries pass through f16. Values beyond
  65504 become infinite there, as they do in an f16 cache, and an infinite
  value makes the sums of all tokens of its pass NaN, also of those before it.
  Only broken inputs have such values.
- 32 positions at a time instead of 16 halve the barriers, but were a quarter
  slower.
- A sparse selection with less than a quarter of the positions goes through
  the list of blocks that any token of the workgroup chose.

#### Gated DeltaNet

Few tokens run one after another with the state in registers. From 32 on,
chunks of tokens are solved together (the chunkwise form of Yang et al.,
"Gated Delta Networks", 2024), in two kernels:

- `prepare_chunks` computes what depends on the tokens alone, the small
  triangular systems, for all chunks at once.
- `delta_by_chunk` carries the state through them. Its chunks must follow each
  other and few workgroups have work, so what counts is how long one takes. A
  workgroup is a single subgroup that holds half as many columns as it has
  lanes, each lane some rows of all of them. Sums over the rows go through the
  lanes by halves (`ChunkPlan::sums`): each lane ends up with the sum it needs,
  for a fifth of what giving all sums to all lanes costs. There is no shared
  memory and no barrier.

4096 tokens of 16 heads on the RX 9060 XT: 4.2 ms, against 7.8 with shared memory
and one kernel, and 6.3 with the former one on matrix units. Two thirds of the gain
came from reading without bounds checks, each of which made the next read wait. Chunks
have 8 tokens, on Apple's GPUs 2: longer ones need more registers than an M5 has.

#### Memory

- Temporaries are pooled by size class; weights are cut from chunks of
  256 MiB; experts lie in blocks that can be given up.
- What is free on a card is what its driver says (`Device::memory`), which knows
  about other programs. `Device::MARGIN` stays free. Past the card's memory
  nothing fails: the driver moves buffers to the host, and kernels that read
  them slow down several times. A limit (`--gpu-memory`) counts what every
  `GPU` on the device allocated, dropped buffers until the work that uses them
  is over.
- Where the device uses the host's memory, both count too. With the limit alone (what Metal recommends, or all
  memory for the processor) 25 GiB of 32 were free while other programs left 17: caches could grow until
  Linux ended the process, and the prefix cache never made room before. Weights that are read in place in
  the model file are treated apart, as the system takes such pages back when it needs them. What it says about them
  (measured on an M5 with a file of 6 GiB) differs:
  - Pages that the processor has read count as available, before and after.
  - Pages that a Metal kernel has read are fixed, count as taken, and stay so for more than two seconds after the last
    use. So the bytes used in place are added to what the driver says (`Device::free`). While the pages are not fixed that is
    too much, and the limit is what holds.
  - Whether weights may be read in place depends on the limit alone (`Device::unclaimed`), so that a model
    larger than what is free now stays in place.
- An allocation that does not fit first gives the pooled temporaries back, then the memory that uploads go through (up to
  192 MiB of a card's own with Vulkan), and only then asks for caches and experts (`Device::set_reclaim`). It asks
  nobody if it is larger than the limit: a pass that was much too long took all experts from the device once,
  and failed all the same.
- With Vulkan, Mibri takes 64 MiB (`Device::BLOCK`) from the driver at a time for
  buffers of up to half of that, and a block goes back only when all of it is
  free. So blocks of experts that are smaller are sized to fill one, and are
  allocated in the opposite order of being given up.
- Where the GPU uses the processor's memory, weights are read from the mapped
  model file (`Device::register`). Tensors that share a page are each imported
  whole. Where the driver cannot import files, they are copied.
- On cards, drivers may refuse to pin the pages of a file (Mesa's RADV takes
  only anonymous memory). Experts are then copied ahead by a thread through
  a few buffers of host memory (`Device::stream_behind`), while the GPU works
  on the layer before: as fast as from pinned pages (2048-token prompts on
  Qwen4 35B: 1330 tok/s; 709 with staging memory meant for reading back,
  which the host writes at a third of the speed). These buffers are
  `MemoryLocation::DeviceWrite`, the card's own memory that the host writes to
  directly. Out of the host's memory the card would have to fetch them
  while it computes, which slowed every kernel beside the copies down two times
  (512-token prompts: 241 instead of 414 tok/s).
- Memory from the pool may still be used by queued work of the buffer that had
  it before. The main queue orders that by itself; a copy on the second queue
  waits for it (`DeviceBuffer::since`), whatever event the caller gives.
- What this program holds of a device counts for every `GPU` opened on it, so a
  target model leaves room for its draft.
- Work that was handed to the device and failed is lost, and what depended on it
  is not known: every later operation reports the failure.
- A buffer dropped while a copy on the second queue still writes it goes
  back to the pool, but the main queue waits for that copy first.

#### Where the CPU's and the GPU's results differ

An expert may run on the CPU in one call and on the GPU in the next. Both
round differently (8-bit activations on the CPU by default for a few tokens), so close
decisions can depend on where experts were. The former kernels repeated the
CPU's AVX2 order of additions for short Q8_0 products to avoid this. One
source for every device cannot, and the guarantee held only for some sizes
and types. `--exact` makes the CPU's side f32.

#### Measurements behind the placement of experts

These were made before the kernels were written with Mibri, on the RX 9060 XT
through HIP (the code at commit 8a6f984, whose kernels the names in them
refer to). What they decided is the engine's and still holds: what is
copied when, what gives way to what, and how long passes are. The absolute
speeds are those of the kernels of that time.

Generation, and how to measure it. `ertlm bench` prompts with a fixed
pseudo-random token sequence and decodes greedily; what it generates then
repeats a lot, which the prediction block guesses well, so its generation
speeds flatter guessing: 128 tokens after a 2048-token prompt ran at 40,
52, 60 and 61 tok/s with 0, 1, 2 and 3 guessed tokens per step (58 with 3
at 64K). An ordinary request (`ertlm run`, a 49-token question, 300 to 400
tokens) ran at 36, 40, 33 and 28 tok/s (temperature 0; 36, 31 and 28 at
0.7 for 1 to 3), so one guessed token stays the default and generation is
measured with real text. There it is bound by the experts the GPU does not
hold (each token reads about 6 of them per layer from RAM or across the
bus, the CPU and the bus sharing them by their costs): a smaller reserve
(`--gpu-reserve 1.5`, more experts in VRAM) gave 39.4 to 39.7 tok/s, and a
context of 8192 (less key/value room set aside) 41.3: the experts' use is
spread too evenly for a few more slots to matter much. The experts in VRAM
start arbitrary and follow the counts: the same request ran at 38.0 tok/s
over 400 tokens and 43.6 over 1600. Counting a prompt's tokens fully
(instead of the call as one token) to start from the request's experts
measured within noise (39.6 and 45.3 against 40.6 and 41.1). The CPU's
experts (`cargo run --release --example experts`, one token, their pages
mapped) read their weights at about 35 GB/s, near what the RAM gives, so
they are not what to speed up either.

Generation's experts (measured on Qwen4 35B, two tokens a call, ordinary
text at about 39 tok/s): 73.5% of the experts a layer uses are on the GPU;
the rest, about 3.4 a layer (11.7 MB), are shared by share_misses between
the CPU (2.3) and copies over PCIe (1.3). Both read the same DDR4 (about 40
GB/s in practice), so the 0.33 ms a layer they take is the RAM's bandwidth,
not either side's. Guessing the next layer's experts from its router over
this layer's input and copying them while the next layer's mixer runs
(when the RAM is idle; as in Pre-gated MoE and AdapMoE) was tried and set
aside: with the whole top 8 guessed, 37% of what was copied was used and
the copies were not done in time (33.9 tok/s); with each token's top 2,
58% (38.6 tok/s); with its top 1, 37.1. The guess must come to the host
(one more wait for the GPU a layer), and what it copies wrongly takes RAM
bandwidth from the misses that follow, which together cost what the
right guesses save. Guessing the experts the previous step's layer used
(the same layer, one token before) covers only 26% of the misses.

Long prompt passes with memory the experts give up. Passes longer than
4096 tokens ran faster on Qwen4 35B (with a reserve large enough for
them: 8192 tokens and 4 GiB, 16384 and 6.5 GiB: 8K 2272 and 2270 tok/s,
32K 2252 and 2368, 64K 2217 and 2282, against 1997, 2069, 2010 in passes
of 4096), as each expert copied to the GPU serves more tokens, but a
reserve that large stays reserved while the answer is generated (fewer
experts on the GPU: 60 to 55 tok/s at 8K with 6.5 GiB, 36 with 11). So
placement leaves room for passes of 4096 (Backend::PLACED_PASS_TOKENS)
and longer passes take the rest from the experts while they run:
- A layer's expert slots are cut from a few blocks of their own
  (ExpertCache; four a layer), not from the weights' arena, so that a
  block can be freed whole. An allocation that does not fit calls a
  reclaimer (Device::set_reclaim), which gives up blocks, one from each
  layer in turn (ExpertCaches::give_up), plus
  2 GiB, since a pass that runs short again waits for the GPU at each
  allocation. Whole layers given up first ran at 1193 tok/s at 64K: a
  layer with no expert on the GPU copies all of them for each pass.
- A layer with a copy still running is not given up: the copy's stream
  would write the memory after the main stream's frees.
- At the start of each layer of a long pass, the experts give up enough
  for the pass's temporaries (384 KiB a token) and for copying this layer's
  and the next layer's experts that are not on the GPU
  (make_room_for_pass): without that room the pass copied them a few at a
  time and computed many on the CPU (8K: 1172 tok/s).
- Calls of up to 8 tokens (generation) take a given-up block again when
  there is room for it, after giving back what the passes left (the copy
  ring's buffers, large pooled temporaries; without that, 135 of 171
  blocks came back and generation stayed at 52 tok/s instead of 59), one
  block a call and layer, and fill all its slots at once (the counts choose the experts) rather than a
  few per rebalancing.
- The length of each pass is the model's (Sequence::pass_tokens) unless
  `--prefill-chunk` is set: Qwen4 asks the backend for up to 16384 tokens
  (Backend::pass_tokens: the free memory and the experts', less two
  layers' experts and 1 GiB, at 384 KiB a token, in steps of 4096); the
  other models keep 4096. At 256K, where the key/value cache takes much of
  the GPU, passes of 16384 throughout ran out of memory.
Measured (prompt tok/s, generation tok/s over 200 tokens): 2K 1506 / 58,
8K 2045 / 56, 32K 2283 / 53, 64K 2232 / 46, 128K 2091 / 46, 256K 1815 /
36, 1M (q8 cache) 1008 / 18.0 over 64 tokens, against 1500, 2003, 2069,
2015, 1890, 1470, 576 before. An audit found, and these numbers are with
the fixes: pass_tokens locked the caches while holding their list,
which a reclaim in a step on another thread takes the other way round (a
deadlock between concurrent requests; it now lists them first and passes
over a cache in use); calls routed on the GPU count with no routes, which
took given-up blocks back in the middle of long passes (the refill now
needs a short call's routes; a 1M prompt had run out of memory); a refill
could make other layers give theirs up with a reserve under the
allocation margin (it now keeps the margin too); a move that failed part
way counted as done.

Routing the experts on the GPU, for prompt passes (from
`PREFETCH_TOKENS`) when every expert of the layer is on the GPU (resident or
in its copy ahead): `moe_route_kernel` (softmax or other gating, top-k,
weights, as `Routing::route`), `expert_lists_kernel` (the slots sorted by
expert, the tiles, and their number, on the GPU), and the tiled expert
kernels taking the tiles in turn from a fixed grid, reading their number on
the GPU (`ExpertList`; tiles, rows and targets out of bounds are skipped,
since the host never sees these lists). The host queues a layer without
waiting for its router. A first version was slower (1826 against 1884
tok/s at 8K) and was set aside: its grid was sized for the most tiles (most
blocks did nothing), the resident and the copied experts took two launches
(the activations quantized twice), and every copy ahead waited for all the
work queued before it (its memory might be memory that work frees), so
with the host no longer waiting the copies started only when the GPU
reached their layer, and the GPU then waited for them (0.73 s of a 2K
prompt). What made it pay:
- The copies go to a ring of two slots (`CopyRing`, a layer's copy and the
  next layer's copied ahead): a copy into a slot waits only for the end of
  the work that last read it, recorded when its `Prefetch` is dropped, so
  the bus copies alongside the layers' work however far ahead the host is.
  A third slot took memory the long contexts' key/value pages needed.
- One launch per matrix for every expert, after routing and lists (which
  need no expert) are queued and then the copy is waited for.
- The next layer is copied ahead in passes of every size (it needs no
  memory beyond the ring): before only up to 2304 tokens.
- The host stays at most two calls ahead (`CALLS_AHEAD`; 3 and 4 measured
  the same).
Qwen4 35B (tok/s, before against after): 2K 1482 / 1480, 4K 2076 / 2173, 8K
1977 / 2094, 16K 2070 / 2090, 64K 1913 / 2007, 256K 1525 / 1599. 2K stays
bound by the copies (a pass copies every expert the GPU does not hold,
about 22 GB, at about 25 GB/s).

Dense f32 projections stay in f32. A half conversion of two similar
scores can change which routes or sparse blocks are selected. The
DeepSeek 4.1 regression fixture covers that effect over 140 tokens.

Pinned host memory (`Device::register`): matrices and experts that share a page
at their ends each pin it. HIP reported success for a range that shares
pages with one pinned already, then unpinned the shared pages with the
first, after which copies from the second failed ("invalid argument"; seen
when a test pinned every matrix of a small model). So the GPU keeps the
ranges it pinned with a count of the registrations using each: a
registration pins only the pages no other one has, pages are unpinned with
their last user, and a copy from a registration is split where its source
crosses from one pinned range to the next (HIP refused a source spanning
two). Dropping a registration still waits for the copies from it, and the driver lets go of its pages
with the list of ranges locked: whoever registers them at that moment must find them either in use or free. Refusing
overlapping ranges instead (the first fix) left the experts' tensors, which
meet at shared pages, without their pinned memory.

### Execution

A forward pass runs a **window**: a short list of tokens for one sequence. Decode
is a window of 1 (or 1 + drafted tokens when speculative decoding is on); prefill
is a window of up to `prefill_chunk` tokens. The same code runs both; the backend
picks matrix–vector or matrix–matrix kernels by window length.

`Sequence::advance` consumes intermediate prompt windows without projecting
the vocabulary. Built-in architectures use `LogitRows` to select zero,
one or all rows. Even a skipped projection ends at a backend completion
boundary, so a failed GPU pass cannot be parked as a valid prefix.
Custom sequences inherit a fallback that runs `forward` and drops its
output. CPU single-row output transfers ownership to the sampler.

MoE in a window: the router picks experts per token, tokens are grouped by expert,
experts resident in VRAM run on the GPU, the others run on the CPU from RAM (or
are read from the file first), and the results are added in a fixed order so the
output does not depend on where an expert ran beyond floating-point rounding.

### `qwen4exp` (Qwen4)

The model is `qwen35`'s layers with a hyper-connected residual, block-sparse
attention, experts and an n-gram embedding; the reference is llama.cpp's
`src/models/qwen4exp.cpp` (the Hugging Face code is not public).

- The residual is `hyper_connection.count` streams. A block's input is the
  mean of the streams after each is RMS-normalized and gated by a rank-`low_rank`
  projection of all of them (`hyper_mix`); its output is added to each stream
  times `2 * sigmoid` of a per-stream weight (`hyper_combine`). There is no
  output norm: a last mix without weights takes its place.
- A fusion spares the GPU a pass over the streams (4 x 2048 f32 a token):
  the addition of a block's output and the RMS norm of the mix after it are
  one pass (`hyper_combine_norm`), within a layer and from one layer to the
  next unless an n-gram embedding changes the residual between.

Checked against llama.cpp on Qwen4 35B A3B (UD-Q8_K_XL): over 32 positions of
a chat prompt and at every 300th of a 3000-token text (past the 2048 where
QSA starts selecting), the top token agrees almost everywhere and the KL
divergence is mostly 1e-3 to 5e-2, on the CPU and the GPU alike. That is
larger than for `qwen35` because llama.cpp rounds the activations of bf16
products to bf16 and the model amplifies small differences (routing flips);
layer by layer the residuals agree to about 1e-3 relative and the difference
does not grow with depth, and ErtLM's own 8-bit and f32 activation modes
differ from each other by as much.

### `deepseek4` (DeepSeek V4)

The reference is llama.cpp's `src/models/deepseek4.cpp` with its cache,
`src/llama-kv-cache-dsv4.cpp` (no real DeepSeek V4 model was at hand; the
test builds a small random one and stores llama.cpp's logits for it).

- The residual is `hyper_connection.count` streams joined by mHC
  (`crate::manifold`): per token, a projection of the RMS-normalized streams
  gives `pre`, `post` and a Sinkhorn-normalized `comb`. These are a few dozen
  numbers per token, so the host computes them from the projection (the GPU
  reads it back) and the backends only apply them (`stream_mix`,
  `stream_post`). The order of the Sinkhorn steps and the `[dst, src]`
  layout are easy to get wrong: the softmax runs over `dst` for each `src`,
  then the columns are normalized first.
- Attention (`architectures/latent.rs`) keeps the keys of the last `sliding_window`
  positions, and for layers with a compression ratio one compressed key per
  complete block. Block `b` is positions `b*r .. (b+1)*r`, visible from its
  last position on, rotated to position `b*r`; at `r = 4` it reads the first
  half of the previous block's projections too (the first block has none),
  at `r = 128` only its own. The score projections get a learnt bias per
  place in the block (`ape`), also in the saved rows. At `r = 4` the indexer
  keeps `indexer.top_k` blocks by `sum_h w_h * relu(q_h · k)` (the weights can
  be negative). Keys are kept in f16, as llama.cpp's caches keep them.
- All of that runs on the device: `Device::compress` makes the rows of the blocks
  that new tokens complete and keeps the projections of the others, the rows go to
  caches whose keys are their values (`PagedKV::is_tied`), and one
  `Device::attention` reads the window, the compressed rows and the sinks together: a softmax
  over all of them. The window's cache forgets pages that nobody sees any more.
- Rope rotates the last `rope.dimension_count` values in adjacent pairs
  (`Rope::interleaved`). Compressed layers use `compress_rope_freq_base` and
  YaRN; YaRN's magnitude factor is cancelled by llama.cpp's attention factor
  for DeepSeek V4, so it is a pure change of frequencies (`Rope::with_yarn`),
  and undoing the rotation of the output is exact.
- Ties of the indexer's scores are broken towards earlier blocks; llama.cpp
  uses `std::partial_sort`, which orders ties as its implementation happens
  to, and the reference's `torch.topk` does not specify an order either. A
  block scores exactly 0 when every head's product is negative, so with few
  indexer heads ties at the edge of the kept blocks happen and the outputs
  then differ.
- Experts: `sqrt(softplus)` scores, the bias only for the choice, weights
  normalized (clamped below at 2^-14) and scaled; the first
  `hash_layer_count` layers take each token's experts from
  `ffn_gate_tid2eid`. SwiGLUs of experts and shared experts are clamped
  (`silu(min(g, l)) * clamp(u, -l, l)`).

Checked against llama.cpp on DeepSeek V4 Flash (unsloth UD-Q2_K_XL, 97 GB,
larger than the reference machine's RAM, so it is read from the SSD): over
24 positions of a prompt the top token agrees at 22, the KL divergence is
about 1e-2 (at most 0.16); at every 300th of a 3000-token text, past the
2048 positions where the indexer starts choosing, on the GPU, the top token
agrees at all ten and the KL is at most 0.12 (at most 0.017 past 2048).
(These runs were made while the attention still ran on the host.) Speed there was
1.6 tokens/s of prompt and 0.5 of generation, most experts read from the SSD.

### `deepseek41` (DeepSeek V4.1)

The reference is llama.cpp's `src/models/deepseek41.cpp`. It shares
DeepSeek V4's metadata reading (`DeepSeek4Config::read`) and mHC, and
differs where the module documentation says. Easy to get wrong:

- The hyper-connections lag: a sublayer reads the streams with the previous
  sublayer's `pre` (the first attention reads stream 0; the head, which has
  no projection of its own, the last feed-forward's `pre`), while `post` and
  `comb` are the sublayer's own.
- A compressed row has a key and an index key: the index key is projected from the
  normalized, not yet rotated key. Rows are made only by key/value source
  layers and chosen only by index source layers; the others reuse the latest
  source at or before them. The candidate source keeps blocks by their best
  row and always the block of the newest row (llama.cpp adds 1e30 to it);
  later index sources choose among those blocks' rows only.
- Engram's hash differs from Qwen4's n-gram hash: tokens go through a map,
  the token itself can be "dead", and dead places read the pad's id
  (`EngramHash`). Its gate's sign of 0 is +1.
- llama.cpp skips prompt tokens that cannot reach the requested outputs.
  Computing every token, as ErtLM does, gives the same last logits; llama.cpp
  notes its own results can depend on batch sizes there.

The compressed rows, choices, Engram and attention run on the device, with the
operations of DeepSeek V4's (`KeyGroups` for the candidate blocks).

Checked against llama.cpp on DeepSeek V4.1 Flash 1214 (unsloth UD-IQ1_S,
233 GB, the smallest published). At this quantization the model is very
sensitive to rounding: llama.cpp disagrees with itself between running the
24 prompt tokens at once and one at a time (top token different at 4
positions, KL up to 0.97, 0.46 at the first position). ErtLM against
llama.cpp one token at a time: KL at most 0.43 on the CPU and 0.61 on the
GPU, the top token different at the positions where llama.cpp's two runs
disagree too. That is within the model's own spread; the exact check is the
random model of `tests/deepseek41.rs` (2e-3).

### Rope scaling and metadata overrides

`Weights::yarn` reads `<arch>.rope.scaling.*` as llama.cpp does, and every
architecture with a rope uses it.
- The rotation frequencies follow ggml's `rope_yarn_corr_dims`.
- The rotated values (of queries and keys alike) are scaled by YaRN's
  attention factor, `0.1 ln(factor) + 1` (divided by the same with
  `yarn_log_multiplier` in place of 1, when given), times `attn_factor`.
  Hugging Face multiplies cos and sin by it; llama.cpp reaches the same
  value through its internal `yarn_attn_factor`. With `yarn_ext_factor` 0
  (no extrapolation), llama.cpp takes the stored `yarn_attn_factor` instead
  of the computed factor, and so does ErtLM.
- DeepSeek V4 cancels the factor (llama.cpp's `dsv4_rope_attn_factor`), so
  its configuration sets the magnitude back to 1.
- The magnitude travels with the `Rope` to every implementation: the CPU
  rotation, `Device::heads` and the GPU indexer keys. The inverse rotation
  divides by it.

`Engine::exceeded_context` tells of a context longer than the one trained for (or than the scaling makes of it),
which is allowed, as in llama.cpp, but makes answers worse: whoever loads a model can warn.

Qwen3.5 files do not turn YaRN on, although Qwen documents it for contexts
past 262,144 tokens (factor 4 for 1M). It changes short-context output, so
Qwen asks to enable it only when needed. Rather than add a YaRN option of
its own, the engine takes metadata overrides (`MetadataOverride`, the CLI's
`--override-kv`, llama.cpp's syntax). They replace values read through
`Weights::get`, so the same mechanism fixes any key a converter got wrong.
Only the architecture's own keys can be overridden: other keys (`general.*`,
the tokenizer's) are read elsewhere, so an override of them would silently
do nothing, and it is an error instead. The tests compare against a
transcription of Hugging Face's `_compute_yarn_parameters`, with YaRN from
the file and from overrides.

### Sampling

`Sampler::sample` draws a token from logits after the penalties, in the
order temperature, top-k, min-p, top-p, each truncation working on what the
one before left (as llama.cpp's and transformers' default chains do). A
vocabulary has a quarter of a million entries, and a sort of it per token
cost more than the model's last layer:

- With top-k, the k best are found in one pass (`Sampler::most_likely`;
  ties by the lower id, 0.0 and -0.0 being one logit): candidates go into
  a buffer of twice k, and a full buffer is cut to its best k
  (`select_nth_unstable`), which raises the bar a logit must pass to
  enter. The pass takes time in proportion to the vocabulary whatever the
  order of the logits and whatever k. Up to k = 256 the kept tokens are
  sorted and the rest of the chain runs on them; beyond, the others are
  masked and the draw is the one without top-k.
- Set aside: keeping exactly k candidates and looking for the least likely
  at each replacement (the first version of this pass). It is the fastest
  for logits in no particular order and a small k, and takes k steps per
  replacement otherwise: with logits in ascending order 4.4 ms per draw at
  k = 40, and 196 ms at k = 10,000 in any order. Measured now (150,000
  logits, top-p 0.95, Apple M5, microseconds per draw, logits scattered /
  ascending): k = 40: 56 / 404; k = 1000: 355 / 570; k = 10,000: 945 / 585;
  without top-k: 599 / 740.
- Without, the weights `e^((l - max) / T)` are computed in one vectorized
  pass (`Ops::exp`) and min-p is a threshold on them. Top-p needs the
  smallest set of most likely tokens whose mass reaches p: the weights are
  counted into 512 buckets of an eighth of a unit of logit, the bucket in
  which the mass is reached is found from the top, and only that bucket is
  sorted. Tokens of equal weight are kept by id.
- Measured over 248,320 logits (ms per draw, Apple M5; the old code on a
  Ryzen 9 5900XT took 2.77 for temperature alone, 6.46 with top-p or min-p
  and 0.58 with top-k 40): temperature 0.45-0.66 (0.82 before), top-p 0.95
  0.82-0.87 (3.6), min-p 0.34-0.38 (3.3), top-k 40 0.15.
- `top_p` is taken from 0 to 1 inclusive, as the OpenAI and Anthropic APIs
  define it; 0 keeps the most likely token alone.
- Logits that are all NaN or minus infinity have no token to draw:
  `try_sample` returns `None`, and the engine reports the request as failed
  instead of emitting token 0. A logit of plus infinity is drawn.

### Chat render budgets

`JinjaFormat` checks the 256 KiB source limit before parsing and gives
each render 2,097,152 units of [MiniJinja fuel](https://github.com/mitsuhiko/minijinja/blob/3.1.0/minijinja/src/environment.rs#L547).
The custom `tojson` filter charges for items and string bytes as it
iterates, ignores iterator capacity hints, and bounds its own output
before returning to the VM. The JSON conversion and message escaping
allow up to 128 levels below the root. A bounded writer caps the final
render at 64 MiB before placeholder decoding, and splitting that text
into segments has its own limit of 1,048,576. A failed render discards
its partial output. These budgets cover the render and selected
intermediate values. They do not bound all allocations in dependencies
or provide isolation for untrusted templates: a value that holds another
twice, forty times over, costs little fuel and is compared or turned into a
string in 2^40 steps, and a namespace put into itself is compared without end.

MiniJinja also walks nested values (to print, compare, hash and drop them) and
nested expressions (to parse, compile and drop them) by recursion, and bounds
neither depth. On the 2 MiB stack of a server's thread, 40,000 lists in each
other ended the process when they were dropped, and 10,000 when they were
printed. A template is therefore compiled and rendered on a thread with a
stack of its own (`limits::on_deep_stack`), large enough for all that the fuel
and the source allow to be nested:

| Bytes of stack a level | AArch64, development | release | x86-64, development | release |
|---|---|---|---|---|
| list printed (1.5 fuel a level) | 450 | 402 | 418 | 386 |
| list compared (1.5, for both) | 386 | 402 | 370 | 402 |
| list hashed, dropped | 306, 96 | 193, 129 | 289, 113 | 177, 129 |
| map printed, compared (3) | 531 | 498, 563 | 482, 515 | 466, 547 |
| lazy filters over each other (7.5) | 880 | 672 | | |
| `-` or `not` before an expression (1 byte of source at least) | 432 | 432 | 416 | 384 |

(What is blank was not measured.)

The worst is 300 bytes for a unit of fuel, 600 MiB for all of it, and 440 for
a byte of source, 110 MiB. The stack has 768 MiB, reserved as address space
only, which is 384 a unit. A test nests as deep as a quarter more fuel allows.
The fuel was twice as much, and the stack for it would have been 1.5 GiB; what
is left renders 16,000 messages (1.3 million units with the templates of Qwen)
or 4 MB of text in one message (1.9 million). The source was 4 MiB; real
templates have some ten thousand bytes, and compiling a nested expression
takes time with the square of its length. A thread for each render costs 40
microseconds. One that cannot be made is an error for want of memory (503),
not the client's. Set aside: a bound on the depth of values (MiniJinja has no
place to put it: lists are built by its own instructions), rendering in a
process of its own (a second program to ship and to talk to, for templates
that are said to be trusted) and MiniJinja's `stacker` feature (it covers
calls of macros and blocks, not values).

### Prompts and control tokens

A chat prompt mixes the template's own text with text from messages, and
only the former may become control tokens. `JinjaFormat::render` returns
segments marked `Scaffold` or `Data`, and `Tokenizer::encode_segments` finds
special tokens only inside runs of scaffold:

- Message text reaches the template with every character that occurs in a
  special token's text, and a few reserved ones, replaced one for one by a
  placeholder from a private-use plane (white space, control characters,
  quotes and backslashes stay, so that a template's `trim`, `split` and
  `tojson` see what they would have seen and lengths do not change). After
  rendering, placeholders become their characters again, as data. Tool
  definitions and the caller's extra variables are only guarded where a
  whole special text appears in them.
- Data cannot complete a special text together with the template's text:
  the tokenizer joins the segments, but looks for special tokens in
  scaffold runs only and encodes everything else as ordinary text across
  the segment boundaries. Before, each segment was encoded alone, which
  kept data from becoming a token but split ordinary words at every
  boundary, and text marked as data only where a whole special text stood
  could still build one from two messages' halves.
- Considered and set aside: sentinels around each data string (a
  template's `trim` or `split` then works on other text than transformers
  gives it, and the Qwen template trims); making harmless only the ends of
  data that could complete a special text (templates slice and split data,
  which makes new ends after the check); rendering twice, plainly and
  marked, and comparing (where the two differ there is no safe choice);
  following each character's origin inside minijinja (its string
  operations do not carry one).
- What this costs, and does not cover. A template that compares message
  text with a literal (a tool call's name with `'python'`, say) no longer
  finds them equal where the literal's characters occur in special texts:
  it takes the other branch, where transformers would not. The same holds
  for what works on single characters of message text (`upper`, `replace`,
  `count`, `sort`, `dictsort`): it sees placeholders. Roles, the `type` of
  content parts, tool definitions and the caller's variables are not
  replaced, so the documented switches of templates keep working. A
  special text made only of white space, quotes, backslashes or control
  characters could still be written by data; no supported vocabulary has
  one. What a template computes from message text is the template's own
  text (the digits of a number or a length, letters whose case it
  changed): a template that wrote the rest of a special text around those
  would make a token of them, and none does. Tool definitions are guarded
  for whole special texts only: one that becomes special once the template
  has cut or joined it is not kept out (they are the application's own).
- The memory it takes: a placeholder is four bytes where an ASCII character
  was one, so a message's text takes three to four times its size while it
  is rendered (a 32 MiB body, the largest the server takes by default:
  about 0.9 GB at the peak, against 0.3 GB when only whole special texts
  were replaced). Set aside: placeholders from the three-byte private-use
  area (a quarter less, for characters that fonts and applications use far
  more than those of plane 15, each of which then needs a placeholder of
  its own); one placeholder for a whole text, put back after rendering (a
  template's trim, split and JSON escaping would then not reach the text).
- An assistant message that holds its reasoning in its text
  (`<think>…</think>` before the answer, as a client that kept an earlier
  answer whole sends it back) is taken apart before rendering
  (`OutputSyntax::reasoning_apart`, for the Qwen syntax), by the rule the
  templates of Qwen 3 and Qwen 3.6 apply: they look for `</think>` in the
  text, which they cannot find in opaque text, and the reasoning of every
  earlier turn then stayed in the prompt as text where the template drops
  it or writes it as reasoning. Qwen 3.8's template does not take it apart
  itself; it is given what a client that sends the reasoning apart gives
  it, since the tags left in the text would be text here, not the tokens
  the model wrote. A user message that is a tool response by its text
  (`<tool_response>…`), which those templates also look for, stays a user
  message: tool results are `tool` messages here.
- `tojson` follows Python's `json.dumps` as transformers calls it (`indent`,
  `ensure_ascii`, `separators`, `sort_keys`), because templates are written
  against that output, and it knows the placeholders
  (`PythonJSON::alphabet`): keys are sorted, and characters escaped under
  `ensure_ascii`, as what their placeholders stand for, and the letters of
  an escape (`\n`, `\u00e9`) are written as the text around them in their
  string is, as placeholders in message text and plainly elsewhere.
  (Written plainly everywhere, the `n` of every line break in a message
  was the template's text between two stretches of data: a 32 MiB argument
  of short lines made 22 million segments and took 1.4 GB. Written as
  placeholders everywhere, the same happened to a tool's description of
  short lines, which is not message text: 33 million segments.) A
  private-use character of a message, whose placeholder only its render
  knows, is sorted by that placeholder and not escaped under
  `ensure_ascii`.
- Floats are written as Python's `repr` writes them: the shortest digits
  that give the float back, of several such forms the nearest, of two as
  near the one that ends in an even digit (Rust's formatting takes the
  other), in exponent notation outside 1e-4 to 1e16. The tie is found by
  rounding the float to as many digits as its shortest form has, and that
  rounding is used only where it gives the float back: just above a power
  of two it need not (floats lie twice as close below one), and 2^-24
  came out as the float below it. JSON is read with serde_json's
  `float_roundtrip`: without it about one float in eight came back one
  unit in the last place off, so a tool call's argument
  (`0.09331286246343909`) went into the next prompt changed. Not covered:
  an integer beyond 64 bits and `-0` are floats to the JSON reader and are
  written as floats, where Python keeps them integers.
- `{% generation %}` and `{% endgeneration %}` (transformers' marker of
  assistant tokens) become `{% if true %}` and `{% endif %}`. Deleted from
  the source, as before, they left the white space around them, which
  Jinja removes with a block tag that stands alone on its line.
- A template written with private-use characters of planes 15 and 16 is
  refused when it is loaded: its own text would be read as message text.
  An error a template raises about message text is reported with the
  message's characters, not their placeholders.
- A `developer` message is rendered as `system` unless the template itself
  mentions the role: templates written before the role existed raise or
  drop it.
- Output is read back by the syntax of the model family (`OutputSyntax`,
  from `tokenizer.ggml.pre`). Qwen's parser takes a tool call in either
  form the family writes inside `<tool_call>`: `<function=…>` with
  `<parameter=…>` values (Qwen 3.5 and later, Qwen4) or a JSON object with
  `name` and `arguments` (Qwen 2.5 and Qwen 3, whose calls came back as
  text before). What stands between the tags and is not written as a call
  (text beside the parameters, a parameter without its end) is passed on
  as the text it is, with the white space around it. So is a call that
  the output ends in the middle of: a client runs the calls it is given,
  and a call cut by a length limit was returned as a whole one with what
  there was of its arguments (`rm -rf /` of a longer path, or without the
  parameter that was still to come), as valid JSON that only the finish
  reason told apart. A call is one once its function has ended, or its
  JSON object is whole. A call that gives a parameter twice is none
  either, in the XML form or as JSON (`ExactJSON`): `/tmp/a` and then `/` for one path was a call with the last. Text that may still become a tag is held back; the white
  space held back before a possible tool call, and the newlines before a
  possible end of reasoning, are not read again with each new piece (a
  model that wrote only white space cost time with the square of it: 27 s
  for 80,000 pieces of 16 spaces), and what follows a tag is not copied
  at each tag (one piece of 4 MB of tags took 51 s).
- An end tag inside a value belongs to the value (`CallEnd`): a call that
  writes a file with `</tool_call>` in it was text. So that a value the model
  forgot to end does not take what follows for its own, the tag was the end
  after all if a JSON string runs over its line, if what ends as an object is no JSON
  (a quote in later text closes the string, too), if `<tool_call>` comes before
  that, or if the output ends. The price is that a value with two
  examples of calls in it is still no call. Each byte is read once.
- Values are read by the type the schema gives, looked for in `anyOf`, `oneOf`,
  `allOf`, `enum`, `const` and `$ref` too: Pydantic writes an optional string
  as `anyOf` of a string and null, for which no type was found, so that `1.10`
  became `1.1` and the hash `1234567e10` a number. The search reads each of at
  most 256 schemas once, since schemas can refer to each other in circles.
  `ExactJSON` reads JSON without changing a number: serde_json turns an integer
  of more than 64 bits into the nearest float (an id of 23 digits into another
  one), so those become strings of their digits. Set aside: serde_json's
  `arbitrary_precision`, which keeps them numbers but changes `Number` for
  every crate of the build, and most clients read them as floats again.
- Mistral's parser looked for each marker through all the rest at every
  marker, and went through what an unfinished call held once for each call
  inside it (16,000 beginnings of calls took 2.5 s at the end of the output,
  and time grew with the square). It reads the text once now, and what stood
  in the arguments of a call that is none is text as a whole.
- End-of-generation tokens are also found by their text among the control
  tokens (`<|im_end|>`, `<|endoftext|>`, `</s>` and DeepSeek's), as
  llama.cpp does: a file whose metadata names one of them does not stop at
  the other otherwise.
- The pre-tokenizers' patterns end as GPT-2's does, in `\s+(?!\S)|\s+`: a
  run of white space is a piece, without its last character where text
  follows. For that look-ahead a backtracking engine keeps a note per
  character of the run and gives up past a million of them, and the rest
  of the text was then one piece. `SplitPattern` compiles a pattern
  without this tail, which leaves an expression that needs no backtracking
  (linear time, constant memory), and `SplitMatches` finds the runs of
  white space itself and merges them with the pattern's matches as an
  ordered alternation would (the leftmost first; the pattern's where both
  begin). The pieces are the same (tested against the look-ahead form on
  random text of every family) and come 1.6 times as fast (101 against 62
  MB/s on this document, Apple M5). Patterns with other look-arounds still
  run under a bound on backtracking steps. Set aside: the tail as a
  capture group of the same expression (the group must be asked for at
  every match, which made the split slower than before, 28 MB/s).
- `PreTokenizer::visit` passes pieces directly to BPE. With several
  isolated split rules, the stack holds one iterator per rule. Qwen's
  two built-in patterns coincide on ASCII, where a byte scanner follows
  their alternatives in order. Custom patterns take that path only on
  an exact pattern match. A quick NFC check avoids copying text already
  known to be normalized.
- The first merge for each byte pair occupies an eight-byte entry in
  a 512 KiB table. Short pieces (up to 32 bytes) use stack arrays and
  update the two newly adjacent pairs after each merge. Longer pieces
  keep the pending rank and result on the left symbol and queue only
  the rank and position. A popped entry with a stale rank is ignored.
  Each position keeps its original order as the tie breaker. Above
  1 MiB (`Tokenizer::MAX_PIECE`), the existing UTF-8 boundary cuts
  still bound the queue and can change merges across cuts.
- A local table reuses token IDs for repeated pieces by copying a
  range of earlier output after a complete byte comparison. It holds
  at most 2,048 entries and borrows one plain span, so it retains no
  text across requests. The bounded encoders can stop on a full
  context and discard partial IDs. The lower bound for a long piece
  uses its normalized size and the longest ordinary token in the model.
- Special-token search is one pass over the text (a table of first bytes
  in front of the trie).

### Model files

`GGUFFile` reads a header it does not trust: every count, string and array
is bounded (`GGUFLimits`), and all the values together by
`max_header_memory` (1 GiB by default). Shards share this budget.
It counts logical bytes in metadata, strings, dimensions and directory
indexes. Mappings, spare capacity and allocator bookkeeping are separate.
The reader reserves space fallibly after checking the limits and the
available input bytes. A single file reuses its own name index. A split
keeps a sorted table of shard and tensor numbers, checks for duplicate
names, and still iterates tensors in file order. The loader checks the
combined size once while opening the files.
Shapes follow ggml's reader,
checked against its source: a tensor without dimensions has one element,
one with a zero dimension none, and the element count must not overflow.
Every tensor must begin where the one before ends, at the next multiple of
the alignment, which ggml's reader asks for as well: any other offset inside
the file was accepted, and a tensor with a damaged one had the weights of its
neighbours without a word.
The writer still refuses a tensor without dimensions. The loaders refuse
empty matrices and vectors, so a zero-sized tensor never reaches a kernel.
A file that is one shard of a split (by its `split.count`) under a name
that is not a shard's is refused unless opened alone (`--single-file`):
loaded as a whole model, most of its tensors would be missing with errors
that do not say why. Errors from reading a file name the file.

The mapping shows what is written to the file, and a read past the end of a
file that was cut short is a signal that ends the process (`cp` over a model
does both). No system lets a program forbid that, so users are told to replace
a model by renaming (`docs/cli.md`), which leaves the mapped file as it was.
`GGUFSplit::check_unchanged` compares the length and the time of the last
change with those at opening. The engine asks it before each request
(`Engine::check_files`): from then on every request fails, and
`/api/v1/health` says so. Only the file with the same device and inode number is
compared: another file at the path is a replacement. Set aside: keeping the
files open to ask them (a descriptor for each of hundreds of shards, where
macOS allows 256 by default), reading weights into memory of our own (a second
copy of a model that may be larger than the RAM) and advisory locks (`cp` does
not ask for them).

### Tokenizer metadata

A key that is there but makes no sense (token types that are no list of them, an
id outside the vocabulary, a beginning token that is to be added and is not
named) is an error when the model is loaded. Taken for missing, as they were,
answers ran on past the end the file had named, and prompts went without
their beginning. A file without token types does not say which tokens are
control tokens: it is refused if it has a chat template, whose
`<|im_start|>` would be a dozen tokens of plain text. A `tokenizer.json` with
options that this tokenizer has none of (a prefix space, dropout, added tokens
that take the white space beside them) is refused as well.

### Caches

A `Sequence` holds, per attention layer, keys and values (f16 or q8); per Gated
DeltaNet layer, the convolution history and recurrent state in f32; and
whatever else its architecture keeps (indexer keys, compressed rows, a
window, recent tokens for n-gram hashes).

`Sequence::snapshot` copies a sequence: a checkpoint to continue from later.
Key/value caches are in pages of 256 positions behind `Arc`s. A copy shares the pages, and a shared page is copied only
when it is written (the last, partly filled one). The recurrent states,
which have a fixed size, are copied whole.
Recurrent states cannot be rolled back, which is why checkpoints are copies
taken ahead of time rather than truncations.

CPU key/value caches and raw sparse indexer keys use the same paged
append operation. A fork shares the raw key pages and copies the smaller
block summaries. Writes to a shared partial page copy only its live prefix.
A failed append preserves the old length and the page table for that prefix.
A retry can overwrite any unused tail without exposing it to attention.
Selection reuses score scratch across tokens within each worker.

On a GPU (`ertlm_device::PagedKV`) the pages come from a `PagePool` per page
size, which allocates 32 MiB chunks and keeps freed pages for reuse.
- A chunk goes to device memory while more than the floor stays free
  (`--gpu-kv-floor`, 1.5 GiB by default, for work buffers). After that it
  goes to pinned host memory, which the attention kernels read across the
  bus. (Not where that is the device's own: see "The reserve".)
- A context the GPU cannot hold therefore gets slower rather than failing.
  The reference machine reads pinned memory at about 26 GB/s against
  318 GB/s from device memory (measured with a zero-copy kernel), so this
  is a fallback, not a plan.
- Weights must not take the room first. Before loading weights, an
  architecture names the widths of its caches (`Backend::plan_kv_cache`).
  The GPU then leaves room for the cache of `DeviceOptions::kv_positions`
  positions when placing routed experts. That is the context length by
  default, capped at half of the memory the experts could take.
  - Dense weights do not give way: each is read for every token. When the
    plan applied to them, Qwen3.6 27B (15.7 GB on a 16 GB card) lost dense
    weights to the CPU at a 64K context and fell from 103 to 20 tok/s of
    prompt.
  - Without the plan, Qwen4 35B's experts filled the GPU down to the
    reserve. A 64K-token prompt's cache then went to pinned memory, where
    attention took 60 s of a 140 s prompt (469 tok/s).
  - With the plan it takes 10 s, and the prompt runs at 932 tok/s. The
    experts that make room run from RAM instead.
  - Considered: evicting experts when cache pages need room. That needs the
    expert cache to shrink while it is in use, and decides worse with less
    information than the context length gives at load time.
  - The room left is each pool's budget (`PagePool::set_budget`): within
    it a chunk goes to device memory whatever the floor says, past it the
    floor rule applies. The floor measures free memory at the moment a page
    is taken, which in the middle of a pass is mostly held by that pass's
    temporaries and expert copies. Without the budget, the cache of an
    8320-position context (a plan just its size) had 352 of its 396 pages
    in host memory and an 8192-token prompt ran at 1640 tok/s against
    1893 with the default context's larger plan; with it, all its pages
    are in device memory and it runs at 1825.
  - Plans count whole pages per cache, and the indexer's caches too
    (`Backend::plan_indexer_cache`): Qwen4's indexer pages (1024 keys of
    128 f32) are the size of its key/value pages (256 positions of 2 x 2 x
    256 f16) and share their pool, and were missing from the plan.
  - What is left of the gap (1825 against 1893 tok/s) is working memory,
    not the cache: a larger default context leaves room the short prompt
    does not use, which the expert copies of each layer then take whole
    (`stream_budget`). A reserve of 3.0 GiB instead of 2.5 closes it at
    that context (1890) but at the default context made 2K and 8K prompts
    1% slower and 64K decode 5% slower (fewer experts resident), so the
    default stays.
- The attention kernels read a table of page addresses, which is uploaded
  again only when a page changes. The chunks that they reach through it are named to Mibri with every
  dispatch, from a list that is kept for the same reason (`ChunkList`): at 256K positions it is made of a thousand pages.
- Keys and values are stored as int8 with an f16 scale per 32
  values (ggml's Q8_0 rounding), about half the bytes of f16, which `--kv-cache f16` asks for. F16 was the default
  until it was measured what it is good for: nothing (see "Defaults" in [testing.md](testing.md#defaults-2026-12-28)). Caches whose width
  is no multiple of 32 are f16 (`CachePages::type_for`).
- Chunks of which no page is in use go back to the driver when an allocation finds no memory (`PagePool::trim`), before
  experts have to go. They were kept for ever before, and dropping the prefix cache made room for
  other caches only. They are not given back at once, because the next request takes them again.

Qwen4's block selection runs on the GPU too (`PagedIndexer`):
- Block keys (the mean of a block's keys, normalized and rotated) live in
  pages of 1024 blocks.
- Scores are `sum_h relu(q_h . k_b)`, and the top blocks are found by a
  four-pass radix select.
  - The scores are a tiled f32 product: up to 64 query rows (64 / heads
    tokens) by 64 block keys per workgroup.
  - Matrix units in f16 were set aside: the selection compares scores, and
    near ties would flip. Ties go to the earlier block, and
    the selection is listed in ascending order.
- Doing this on the host cost 21% of an 8K prefill (copying keys and scores
  across the bus). On the GPU, Qwen4 35B prompts at 8K went from 750 to
  913 tok/s, and decoding at 8K from 28 to 44 tok/s.
- Long prompts: a token's scores cover every visible block (blocks of 4,
  so 65536 at 256K), and a prompt's selection grows with the square of its
  length. The selection (`keep_best`) reads a long row once where it can: a
  sample of it gives a floor, and the blocks at or above it go to shared
  memory in order. If at least `top` blocks and not too many reach the
  floor, every kept block is among them; else the whole row is searched. The
  kept blocks are the same either way.

Entries of the prefix cache belong to a scope (`GenerationRequest::cache_scope`), and requests only find those of their
own. The server gives each API key one: how long an answer takes tells whether its prompt was there
before. That made it possible to turn the cache on by default for the server, too. Without it every
message of a conversation read all of it again: the second question about a text of 9500 tokens was answered after
16.4 s with Qwen3.6 27B and 5.6 with Qwen4 35B, now after 0.50 and 0.34. Clients can still push each other's entries
out, which costs time and tells nothing.

An attempt at a prompt that finds no memory may have filled the cache itself. So the cache is emptied once for a
prompt and not at every shortage (`Engine::prefill`): emptied again and again, the same passes failed for ever.

The prefix cache (`EngineConfig::prefix_cache`, default 4) holds a
bounded list of token sequences and their snapshots. Each request gets
a private copy of the longest compatible prefix. A snapshot contains the
state of all the tokens in the key, including the recurrent layers. A
failed copy leaves the request free to compute the prompt again.

For prompts shorter than 32 tokens, the engine saves the state just
before the last token. That checkpoint handles a changed last token as
well as a retry. For longer prompts, it processes the last token in the
same pass and stores the full state and the first prediction. A full hit
can avoid any new target prefill. A greedy id can be used only by another
greedy request without penalties. A score row is duplicated before
sampling. No random state or generated response is shared. The sequence
after generation is also eligible for reuse on later turns.

With room for at least three entries, one checkpoint inside a prompt (`Kind::Shared`) can
cover repeated questions that branch from a long common prefix. A second
ChatML message gives a possible branch point. For other inputs the
engine can learn a shared prefix from previous token ids. It rounds the
point down to a multiple of 64 and requires at least 128 more tokens than
are already cached. A partial match only suggests where to save the
new computation. Reuse always requires an exact id match up to a stored
checkpoint. When the oldest entry is a shared root of the incoming
branch, the next oldest entry goes first. An unrelated request can evict
any root. At this scale a linear scan is enough.

A second checkpoint (`Kind::Turn`) can stand where the last message of a ChatML prompt begins, the header of the answer.
The templates of Qwen3.5 and 3.6 open the model's reasoning there (`<think>`, or an empty one), and leave
it out of the earlier answers. So the next prompt of a chat repeats the last one up to
that header and no further: neither the state after the prompt nor that after the answer fits it, and
every turn read the whole chat again but for its first message. Measured with Qwen3.5 0.8B on an M5, turns of
600 tokens and answers of 200, prompt time of each turn:

| Turn | Prompt | Reused before | Reused now | Time before | Time now |
|---|---|---|---|---|---|
| 4 | 3319 | 256 | 2496 | 1.50 s | 0.49 s |
| 6 | 4927 | 256 | 4096 | 2.54 s | 0.59 s |
| 8 | 6535 | 256 | 5696 | 3.64 s | 0.66 s |

With Qwen3.6 27B Q4_K_M on the RX 9060 XT the first text of a fourth turn (3691 tokens) comes after 1.84 instead of 11.55 s.

- **Only where templates do that** (`PrefixCache::learn`). Qwen4's repeats all of the last prompt, whose own end is the better place then. A checkpoint there
  also made its prompts slower: the pass over the few tokens after it takes nearly as many experts to the card as a long one (first text of
  turns of 900 tokens after 1.5 to 2.3 s instead of 1.3). What a template does shows when the second prompt of a chat comes: either
  the state after the first fits it, or only what is before its header. The engine remembers which of them the last chat did. So the second
  turn of the first chat reads all again, and nothing after it. Set aside: asking the template when the model is loaded, as it depends on what a request
  says of reasoning.
- The checkpoint costs a pass of its own over what follows it (5 to 25 ms there, 1 to 5% of a prompt) and a
  snapshot. It is made only where it is at least 512 tokens after what the cache holds, a quarter of a second of
  reading there. Shorter prompts run as before, and a chat of short turns gets one after some of them.
- A prompt that ends less than 128 tokens after such a checkpoint keeps no state of its own end, from which
  only the same prompt would go on, and which is a short pass away. So a request still adds three entries at most, and as many
  chats fit as before. If the same prompt comes again, its end is kept then.
- Its place is found by `<|im_start|>`. Prompts of other formats learn where they part from the prompt before
  (above), one turn later.

### Serving

`Engine::generate` serves any number of requests at once (the server admits
`--max-pending`). Each request has its own sequence and runs it one step at a
time (a prompt chunk, or one token); a lock granted in order of arrival
(`FairLock`) lets the waiting requests step in turn, so a long generation
does not stall the others and every request's output is what it would be
alone. A long prompt does hold them up, by one pass for each of their tokens. So Qwen4's passes of up to 16384 tokens,
seven seconds on the reference machine, are for a request that is alone (`Engine::running`), and those of the
default 4096 for all others: long passes read a prompt 8% faster, and no more. The requests are
counted because the lock cannot tell: whoever has just had a token does not wait for the next
one yet when the prompt takes its turn. Passes shorter than the default would copy the experts
that are not on the GPU more often than they are worth. The steps (with the guesses and the copies of a step) run one at a
time: the backends' work (the GPU's stream,
the CPU's worker pool) is not shared well by two forward passes at once.
A step takes the lock once: the rewind a failed guess owes, the guess and
the pass run in one turn (they used to take a turn each, and another
request's step could run between a rewind and the pass that needed it).
With caching disabled the last token is part of the regular prompt
passes.
A cache hit supplies the length of the matching prefix along with its
snapshot. Failing to allocate the history of tokens disables prefix caching, suffix lookup, drafting and recovery
for that request. A sequence that cannot rewind or take a snapshot falls back to a
plain pass.

SSE generation writes to a bounded 64 KiB buffer. Dropping the body
shares a cancellation signal with the generation loop, which checks it
after acquiring the fair step lock and before running inference.

Times are told so that they mean the same on a busy server as on an idle one: what a request waits
for (turns of others, and whoever takes its text) is `Usage::waiting_seconds` and no part of the time of
its prompt or answer. The last text goes out before the sequence of an answer is kept, which waits for
a turn. The call returns only then, and so the last event of a stream comes up to one pass of another request late: a
client that sends the next message as soon as it has it must find the sequence. (Telling the end first was
considered: a next message that comes before the sequence is kept reads the whole conversation again, which
costs far more than the wait. Holding a turn while telling it would let a client that does not read stop all others.)

A client that leaves must stop its generation, and the HTTP library does
not say when one does: soyokaze 2.0.0 awaits the handler without watching
the connection (`relay`), and a response body is dropped only
when a write to the connection fails. So a response with nothing to send
sends a byte that changes nothing, every `ServerOptions::heartbeat` (2 s;
`--heartbeat`, 0 for none):

- An event stream sends a comment (`: keep-alive`), which clients of
  server-sent events ignore, and only between events. Without it, a
  stream whose prompt was still being processed wrote nothing, and its
  client could leave unnoticed until the first token.
- An answer that is not streamed and takes longer than a heartbeat is sent
  as it is made: status 200, then a space per heartbeat, then the JSON
  (white space before a JSON text is insignificant, RFC 8259). An answer
  that is there within the first heartbeat is sent whole, as before, with
  its status. Measured with Qwen3.5 0.8B and a client that gave up after 3
  s of a 3000-token answer: the place among the admitted requests was free
  again after 6.3 s, against 37.1 s without heartbeats (the generation ran
  to its end for nobody, and eight such clients filled `--max-pending`).
- The cost: once the 200 is sent, a later failure can no longer change the
  status; the body is cut short instead (an unfinished chunked body, or a
  reset stream), which a client sees as a failed transfer. A 200 with an
  error object in it would be read as an answer.
- Considered and set aside: informational responses (`103`) as the probe
  (clients limit how many they take, Go's five); polling the socket (the
  library does not give it out); a timeout on generations (kills the long
  answers that are wanted).

When the server closes, a stopped generation receives a 503 or, for
an open stream, an error event. A generation that panics also produces
an error event. A final event being written can still finish. Writers
waiting on a full pipe get the same 10 s deadline as connections, measured
from the first shutdown request. A write keeps its progress while that
deadline is installed. If the pipe stays blocked, the worker releases
its admission and the body reports an incomplete response after the
buffered bytes. The deadline applies only during shutdown.

`ertlm serve` stops
on SIGINT and SIGTERM, stops the running generations first
(`Generations`), gives connections 10 s to finish and then the step a
generation is in 5 s more (it is not waited for beyond that: the runtime
used to wait for it without a limit), and ends at once on a second
signal, with the status of a process that signal ended (130 or 143).

An answer over HTTP/1.0 is never sent as it is made: that version ends a
body of unknown length by closing the connection, so a client could not
tell an answer that failed after its 200 from a whole one. It waits whole,
as with a heartbeat of 0.

`EngineConfig::draft_tokens` (`--draft`) bounds the number of proposals
after the current token. By default `Sequence::draft` asks the target's
prediction layers. The target runs the window in one pass. It samples once
per position using verified history and keeps each matching token up to the
first rejection. Greedy verification can return token IDs directly from
the device. Batched arithmetic can change a near tie even with a fixed seed.

For sequences without rewind support, the engine takes a snapshot before
verification. Qwen3.5 and Qwen4 truncate attention caches and restore only
the recurrent state that needs repair. For a two-token pass the backend
can save the state after the first token. Longer windows retain the initial
state and projected inputs and replay the accepted prefix on rejection.

`Engine::with_draft_model` takes a second engine. Loading checks token
bytes, kinds and end markers for every ID. Each request gets a private
proposal sequence. Its prompt pass counts towards prompt time, including
on target cache hits. The first input to each proposal step is already
verified. Additional guesses use a branch whose entire input must be
verified before it can replace that sequence. Following a rejection or a
suffix proposal the draft catches up from the verified history. Only the
target uses the request sampler and saves entries in the prefix cache.

The separate model starts with one proposal per step. The request tracks
two counts, initialized to two matches in three checks. Each step discounts
both by 0.92 and counts the accepted tokens plus the first rejection, if
any. Above 78% the next limit is two, above 87% it is three. A fully
accepted step above 94% grows the limit by two. Available context,
remaining output and `--draft` always cap the actual window. These
thresholds are a throughput heuristic. The target verifies every guess.

`EngineConfig::lookup_draft_tokens` selects a fixed proposal window.
`None`, the default, enables greedy Qwen4 requests with
model drafting to start with two suffix guesses, grow up to seven after
complete acceptance, and shrink to the accepted length (at least one)
on a miss. The state belongs to one request. The last 4096 tokens are
searched for the longest matching suffix of 4 to 32 tokens, newest
first on ties. An overlapping match can repeat its period. Every guess
still passes through target verification. Model drafting handles misses.

Qwen4's multi-token-prediction block (`qwen4exp`, the last of
`block_count`) is the drafter: fed, for every token the main model runs, the
pair (residual of the position before, the token), with its own caches; a
guess chains the block's own residual. The first position pairs with a
residual of zeros (not checked against llama.cpp). A sequence feeds the
block only when the engine guesses (`Sequence::enable_drafts`). While
following known tokens the block reuses the trunk embeddings, updates
its KV state and skips the feed-forward network. A layer with a sparse
indexer also advances that indexer through the attention path. Guesses
still run the full block. Its caches are truncated back after guessing.
Rollback failure invalidates the sequence. A model whose guesses fail once, its own block's or a separate one's, is not
asked again for that answer: it would fail at every token, and take the time of a guess each time. Measured on Qwen4 35B A3B (UD-Q8_K_XL) on the reference GPU, 200
greedy tokens (runs vary by about 10%): no guesses 8.2 to 8.6 tokens/s; one
guess per step 8.5 to 9.4 (95 of 105 right); with two and three (measured
before the block stopped running without guesses) more guesses were right
in all but slower: a pass over two tokens costs almost twice one here (the
experts of each token are largely different, and many run on the CPU), and
each step copies the sequence. Those figures are older than the speeds
the engine reaches now; measured again on the same machine (128 tokens
after an 8192-token prompt, `ertlm bench`, whose repetitive text guesses
better than ordinary text does): 42.1 tok/s without guesses, 57.4 with one
and 61.9 with two. One guess is the default
(`EngineConfig::DEFAULT_DRAFT_TOKENS`, `--draft 1`), as measured fastest
for ordinary text.

Batching the steps of several sequences into one forward pass (their rows of
every matrix product together) is the next step for throughput; it needs a
forward over several sequences in every architecture, and is not done yet.

The HTTP layer decides a few things the APIs leave open:

- `timings` (`statistics.rs`) has the same fields in every API, because one part of a client can then read
  them all. It is a field of its own beside `usage`, whose fields the APIs define. A rate that there is nothing to measure of is `null`, not 0.
- Only HTTP/1.1 is spoken. The library also takes HTTP/2 without TLS, but has no time limit there for a client that
  stops reading one of its streams, and eight of them would hold every place for hours. Browsers do not speak it without TLS.
- The library's own limit for bodies is far above the server's, because it closes the connection with an
  empty answer, which a client that still sends does not even see.
- Two conversations at most are turned into prompts at once (`APIServer::RENDERING`), as that takes up to thirty times the
  memory of a request.
- Ids of tool calls begin with an id of the answer. They were `call_0`, `call_1` in every answer before, and
  a conversation with several held each of them more than once.
- A client that wants a single tool call (`parallel_tool_calls: false`) gets an answer that is stopped after the first.
- `strict` of a tool and the effort of Anthropic's API are not refused although nothing enforces them: common clients
  always send them, and the answer is as good as the model's without them. What promises a form
  of the answer is refused.
- A client that takes nothing of its answer for `ServerOptions::write_timeout` (30 s, `--write-timeout`) is let go. The library
  always had this limit. It is an option because a client that pauses in the middle of a stream is cut off by it, and one that
  never reads on would hold its place without it.
- Consecutive messages of one role are one turn in the Anthropic API, as its reference says. It does not say how their texts are
  joined. An empty line keeps the last word of one and the first of the next apart.
- A challenge names an error (`invalid_token`) only if a bearer token was sent. RFC 6750 section 3.1 wants none for a request without
  one, which `x-api-key` is to it.
- `/api/v1/health` is a 503 once the device failed. It does not come back, and whoever watches the server has to know.
- `GET /v1/models` exists in both the OpenAI and the Anthropic API with
  different shapes. A request with an `anthropic-version` header gets the
  Anthropic shape (Anthropic's SDKs always send it; OpenAI's never do).
- The Anthropic Messages API does not think unless `thinking` asks for it, so
  a request without `thinking` turns the model's reasoning off. The OpenAI API
  has no such switch, so there the model's own default applies.
- Text from users and tools is always tokenized as data: special-token texts in
  it stay text. Only the chat template's own scaffolding produces control
  tokens. Raw prompts (`/v1/completions`, `/api/v1/generate`) are the
  client's own scaffolding, so special texts in them are recognised.
- The server listens on 127.0.0.1 unless told otherwise; API keys are optional
  and compared in constant time, and a key in either field
  (`Authorization: Bearer`, `x-api-key`) is enough. A 401 says how to
  authenticate (`WWW-Authenticate`) and a 405 what the path takes
  (`Allow`), as RFC 9110 requires.
- Without API keys, any web page could make a browser send requests to a
  server on the user's machine, and a page that points its own name at
  127.0.0.1 afterwards (DNS rebinding) could read the answers. Such
  requests carry the page's name: a request whose `Host` is not an address,
  `localhost` or a name given with `--allowed-host` gets 403, and so does
  one whose `Origin` is not the server's own or given with
  `--allowed-origin`. Every `Host` and `Origin` field of a request is
  read, and one that is not text refuses the request: a second field, or
  an unreadable one, is no way past the first. The server's own origin is
  any whose host and port are the request's `Host`, under either scheme:
  behind a proxy that speaks TLS for it the server's own pages are `https`
  ones, and no other server answers under that host and port. Allowed
  hosts and origins that could never match (a host with a scheme or a
  path, an origin without a scheme) are refused when the server starts.
  With API keys nothing of this is checked: no page knows the key. Considered and set aside: answering CORS preflights (the
  server sends no CORS fields, so pages of other origins could not read
  answers before either; only their requests ran).
- A place among the admitted requests is taken before the request's body is
  read (the library hands the handler a body as a stream, unless all of it came with the
  head), so what is refused for lack of a place costs no memory; and a
  body may hold at most `ServerOptions::max_body_values` JSON values (four
  per token of the context, at least 65536), counted in one pass before
  parsing: each parsed value takes tens of bytes however small it is
  written (`[[],[],...]` about ten times its length). The OpenAI API gives
  a tool call's arguments as JSON in a string, which that count does not
  see into: what those strings hold together is counted against the same
  bound when they are parsed. Tokenizing and counting requests have places
  of their own, as many as generations, and an answer of theirs keeps its
  place until it is sent (the tokens of a text are several times its
  size, and a client that asks and does not read left them in memory).
- During blocking preparation the worker owns the admission slot.
  Dropping the request future cannot free it while the worker is still
  running. A successful task returns the slot with the prepared result.
  Detokenization checks the sum of token byte lengths against
  `max_body_bytes` before allocating its output. Both token APIs
  serialize directly to the response string on the blocking thread.
- JSON is read there too, by the task that holds the place: 31 MiB took 40 to 80 ms, in which a thread of the runtime
  would have sent no event of any stream. A conversation is read only when its turn to be rendered has come: what waits is
  smaller as it was sent than as messages.
- A body has `ServerOptions::body_timeout` (60 s, `--body-timeout`) to
  arrive once the server turns to it; one that takes longer is answered
  408 and gives its place back. The library's own floor is 500 bytes a
  second: at that rate a body of the largest size held a place for hours. (With a limit
  the floor and the library's 30 s for a pause are off, or they would end a body before it.)
  The library reads bodies of up to `inline_body_size` before it calls the handler, and closes the connection without an
  answer when one does not come. So that size is 0. This costs small requests nothing that could be measured (20 to 25 µs
  for a round trip on loopback, 25 to 44 µs before), but the same number says which writes are gathered: an event of a stream takes 15 to 19 µs
  instead of 7 to 9, in three writes instead of one. That is less than a hundredth of the time of a token. Set aside:
  deriving the library's time limits from the option, which ends the connection in time, but without the 408.
  Set aside: reading bodies under places of their own and taking the
  generation's place afterwards (the slow body then holds a place of the
  other kind, and the limit in time is needed all the same).
- A request answered on its head (no key, no such path, no place, or a `GET`) while its
  client still sends a body: the server takes what the client sends and
  lets it go, for as long as a body has to arrive, before it answers. The
  library closes a connection whose body was not read, and a connection
  closed on what the client wrote meanwhile is reset, which can lose the
  answer on the client's side (RFC 9112 section 9.6). A client that waits
  to be told to send (`Expect: 100-continue`) is answered at once. What
  is let go of is held in no memory and needs no place. The proper fix is
  in the library (close the write side, then read until the client closes).
- What takes `GET` takes `HEAD` (RFC 9110 section 9.3.2).
- Parameters that would change what is generated and are not implemented
  are refused rather than ignored (`response_format` other than text,
  `logit_bias`, like `n` and `logprobs` before): an answer in free text
  where JSON was asked for is worse than an error. A chat request to a
  model without a chat template is the client's error (400), not a 500.
- A request names the model it wants; a name other than the served one is a
  404, not silently answered by the wrong model.

### Defaults

`DeviceOptions`, `EngineConfig` and `ServerOptions` hold every default beside what it was measured with. What a default has to do is
to be right for somebody who changes nothing, so it follows the machine and the model where they differ:

- The device, as above.
- Sampling follows the model file (`SamplerConfig::of_model`). Its makers know what it was tuned
  for, and sampling from every token, as before, let one of a quarter of a million unlikely ones through now and then. A
  small top-k is also ten times as fast to draw from. The configuration without truncation stays what `SamplerConfig::default` gives,
  for programs that build one field by field.
- Eight-bit caches, and the prefix cache of the server, as above.

Looked at and left as they were: the reserve and the floor of dense models (less of either made answers a third slower
on a full card, more changed nothing), the length of passes on processors (2048 tokens instead of 512 read 9% faster, but every
other request, and a client that leaves, then waits four times as long), one guess for a step, guesses from the text for
models without layers for it (none in 96 tokens of prose), one thread for a core.
`--gpu-cache` stays off: nothing is written to disk that nobody asked for.

### Web interface

`crates/ertlm-server/ui` is what a browser gets, as it is: no framework, no build step and no package, so
that `cargo build` stays all there is to building, and nothing has to be updated for a hole in a dependency. It looks and
works as the one of [llama.app](https://llama.app/docs/webui) does: a narrow bar of pictures, tabs, a greeting
with the message box in the middle, numbers and tools below each message.

- It uses ErtLM's own API, which tells how far a prompt is and counts tokens as they come.
- **Output of a model is never HTML.** `markdown.js` makes every element itself. The page's policy allows no script, style or
  request but those of the server, so that a mistake there has a second wall behind it. Pictures are links, because loading one
  tells its server what is being read.
- Pages that a model wrote are shown by `preview.html`, whose own policy puts it into a sandbox without an origin. (A frame with `srcdoc` would
  inherit the page's policy, and no script of it would run.)
- The files are served without a key, as they say nothing of the model, and a browser cannot send one for a page.
- Chats are trees: a message knows the one before it, and `leaf` is the end of the branch that is shown. They are kept in the browser.
  Several pages may have the same chat open, so each write takes in what is kept already, and deleted
  messages are remembered (`removed`): else they would come back from the other page.
- A message has a `revision`, and so have the title and system message of a chat together. Every change sets it (`revise`), and of two copies the
  higher one stays. An answer grows for minutes and is kept meanwhile: without revisions a page that had
  seen half of it wrote that half over the whole. A revision is the time, or one more than the last if the clock says less, so that
  two pages do not give the same number to two changes. Only the page that asked for an answer changes
  it. Chats of earlier versions have no revisions, which counts as 0.
- An answer is written again every 5 s, or after a hundred times what the last write took, up to a minute: a write
  holds the whole chat with its files.
- Markdown takes time in proportion to its length, whatever is written: a model that repeats itself without end would
  otherwise stop the page, again each time the chat is opened. So nothing is searched for twice from
  the same place on (`find`, `nextSolid`), no expression goes over the same white space again and again, and cells that a table's line leaves out are one.
- While an answer is written only the blocks of Markdown that changed are made anew, once for each picture of the
  screen, and code is coloured when it is whole.
- Not there, because the engine lacks them: pictures and sound, other models, MCP servers, a given form of answers.
  Formulas are shown as they are written: a library for them would be larger than all the rest.

### The command

- Text goes out through `Console` alone (clippy refuses the printing macros in the crate). They end the program when
  nobody reads what they print: a server whose log reader had gone ended in a panic when it was asked to stop, instead of finishing its answers.
- In a terminal control characters are written out, one by one. Recognising whole sequences would need state between
  the pieces of an answer, and a list of what is harmless. To a file or a pipe the text goes as it is, as other programs expect the model's bytes.
  Names from model files are escaped everywhere, line breaks too: they stand in lines of ErtLM's own.

## Decisions set aside

- **Port llama.cpp/ggml through FFI.** Fast to start, but ErtLM's value is in
  what ggml does not do (tiered experts, CPU/GPU expert split, fused decode), and
  ggml's graph is the wrong unit for it. The quantization *formats* are ggml's
  and are reproduced exactly, so every GGUF works.
- **safetensors as the primary input.** The target models are published in
  BF16/FP8/FP4, far too large for the reference machine; every practical
  quantization is GGUF.
- **One kernel per model shape (Strata's approach).** Specialising on shape gains
  a few percent in a kernel and costs a build per model. Specialising on the
  power-of-two head dimension is kept, as it is where the gain is.
- **Kernels in each vendor's language.** Hand-written HIP, CUDA and Metal
  kernels reached every special unit of a device (8-bit matrix units, Metal
  4's tensors) and were up to 1.8 times as fast on prompts. They were three
  sources to keep equal, needed each vendor's compiler to build and one build
  per vendor, and left out every other GPU and system.
- **Metal beside the CPU.** Only matrix products on the GPU, the rest on the
  CPU in shared memory, waits for the GPU at every layer. With the whole graph
  on the GPU an M5 generates about twice as fast as before (Qwen3.6 27B 5.9
  against 2.4 tok/s, Qwen3.5 0.8B 100 to 118 against 50 to 104).
- **Kernels for processors beside those for GPUs.** See "One implementation for
  every device".
