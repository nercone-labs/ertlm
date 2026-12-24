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
| Static expert-frequency profile file plus adaptation | Online frequency counting from the first token; optional saved profile only when asked | Works for any model and any workload without a preparation step. |
| CPU expert kernels decode a weight block once *per token* | Decode a block once, apply it to every token that picked the expert | Verify windows and prefill put several tokens on one expert; Strata loses half its CPU throughput there on AVX2. |
| Decode reaches 35–40% of the bandwidth bound (many small kernels) | Fused kernels per sub-layer and a captured graph per window size | Launch latency, not bandwidth, is what limits a 3B-active model. |

## Workspace

```
crates/
  ertlm-gguf/        GGUF files: read (mmap) and write
  ertlm-quant/       tensor element types: block codecs, CPU dot products
  ertlm-tokenizer/   byte-level BPE tokenizers
  ertlm-chat/        chat messages: prompt formats and output parsers
  ertlm/             the engine library
  ertlm-gpu/         GPU kernels for HIP and CUDA (one source) and their runtime
  ertlm-server/      HTTP API: ErtLM REST, OpenAI-compatible, Anthropic-compatible
  ertlm-cli/         the `ertlm` command
```

Each crate stands alone. `ertlm-quant` knows nothing of GGUF; `ertlm-gguf`
knows nothing of models (it uses `ertlm-quant` only for the element types, so
that a tensor's type and row size are checked once, at parse time);
`ertlm-tokenizer` and `ertlm-chat` know nothing of the engine. A GGUF writer exists next to the reader because tests build small model
files with it, and because a reader without a writer is half a codec.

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
shape when it maps it. The arithmetic lives in shared pieces (`CPUKernels`,
`Ops`, `Rope`), so an architecture module is a description plus the order in
which shared operations run.

Tensors stay in the memory-mapped file (`Matrix` is a view, not a copy); only
small tensors (norm weights, biases, convolution taps) are decoded to `f32` at
load. A merged GGUF tensor (`attn_qkv_gate`) is split by row views, without
copying.

The design the components converge to as architectures are added:
`ModelSpec` is built from GGUF metadata by an architecture module
(`ertlm::architectures::{qwen35, qwen4exp, deepseek4}`). An architecture module
does exactly two things: it reads the metadata keys of its architecture into a
`ModelSpec`, and it maps tensor names to the weights of each component. It
contains no arithmetic.

A model is a stack of layers; each layer is a **mixer** and a **feed-forward**,
joined by a **residual**:

| Component | Variants |
|---|---|
| Mixer | `Attention` (GQA; optional q/k norm, output gate, partial RoPE, sparse indexer), `GatedDeltaNet`, `LatentAttention` (DeepSeek V4: latent KV, sliding window, compressed KV, indexer, KV sharing) |
| Feed-forward | `Dense` (SwiGLU), `MoE` (router variants: softmax, sigmoid, sqrt-softplus, token hash; shared expert with optional gate) |
| Residual | `Plain` (pre-norm), `GatedHyperConnection` (Qwen4), `ManifoldHyperConnection` (DeepSeek mHC) |
| Extras | `NgramEmbedding` (Qwen4 n-gram/PLE table, DeepSeek Engram), `MTP` heads |

The components are written once and shared. A new architecture is a new mapping,
not a new engine.

### Placement

`Placement` decides where each weight lives. Every weight has a *read rate*:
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

What exists today (`GPUBackend`):

- `Backend::weight` puts a matrix in VRAM if it fits beyond the reserve
  (`EngineConfig::gpu_reserve`, `--gpu-reserve`, 2.5 GiB by default) and the
  kernels know its type. Otherwise it stays memory-mapped (`GPUWeight::Host`).
  Weights can reuse the smallest suitable 256-byte-aligned tail of any
  persistent allocation. Counting an entire new chunk against the remaining
  budget and shortening it near the reserve prevents a small last matrix
  from spending 256 MiB. An allocation rejected for lack of memory leaves
  that matrix on the host. Other errors propagate.
- Qwen3.5-family dense decoders first plan the projections together,
  omitting the lookup-only embedding table and any unused trailing layers.
  A tied embedding counts once. Placing the output first reduces the risk
  of needing a large contiguous allocation after all other weights.
  When the estimated spill exceeds 2% and is at most 20% of the large
  Q4_K, Q5_K and Q6_K matrices, a matrix-core device can split their rows.
  The split leaves the reserve intact. The first rows stay on the device.
  During one-token generation the backend reads back one shared input,
  launches the resident products together, then computes the remaining
  rows on CPU while the GPU is busy. The output already has the correct
  stride for a single token. Batches of 2 to 63 use two partial outputs
  and copy columns. From 64 tokens the matrix kernel can read both
  allocations in place. Failure to acquire scratch falls back to the
  complete memory-mapped matrix. Setting `--gpu-copy-tokens 1` disables
  this row split. No placement state is shared across model loads.
- For a product of fewer than `GPUBackend::COPY_TOKENS` (16) tokens the CPU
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
  `GPUOptions::copy_tokens` (`--gpu-copy-tokens`). The pinned bytes are
  counted against the same RAM rule as the experts' and given back when
  the matrix is dropped; `HostMatrix` holds its pinning before the matrix,
  so that the memory is unpinned before the file's mapping can go. An architecture loads every dense
  weight before any expert, so dense weights take VRAM first.
  `GPUOptions::keep_bytes` exempts small 16-bit matrices from Q8_0
  compaction by original byte count. The pinned copy, stream layout and
  slot allocation use the same policy. A background move follows the
  format recorded in its destination slot.
- `Backend::experts` receives the experts of every layer at once and gives
  each layer the same number of VRAM slots (each layer routes the same number
  of experts per token, so none needs the room more). Which experts start in
  VRAM is arbitrary; every call counts each token's choices (decayed by
  0.995 per call). During the first 24 calls of a layer, a decode pass
  may rebalance on every call. After that the interval is four calls.
  `gpu/placement.rs` selects only the strongest candidates and weakest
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
    parallel from 64 tokens, on the CPU kernels' thread pool, with the same
    result.

  Together these took the prompt from 760 to 1060 tok/s (8192-token passes).
  With 2048-token passes it went from 830 to 970 tok/s: those copy the
  experts that are not in VRAM four times instead of once, at about 25 GB/s.

### Backends

`Backend` (in `ertlm::backend`) is the interface every device implements. Its
associated types are the device's tensor (f32 activations), weight (a matrix in
its file's element type), KV cache and recurrent state; its operations are the
ones the architectures need, each over `n` tokens at once: matrix products
(several sharing one input), RMSNorm, residual add, SwiGLU, per-head norm and
RoPE, gated attention (optionally over a selection of positions), a whole
Gated DeltaNet step, the two halves of a hyper-connection (`hyper_mix`,
`hyper_combine`), a mixture of experts, block selection for sparse attention
and an n-gram embedding. An architecture is
written once, generic over the backend (`Qwen35Model<B: Backend>`), and
`Architectures::load` picks the backend from a `Device` chosen at run time.

The operations are deliberately coarse (a Gated DeltaNet step is one
operation, not ten): a GPU then runs a few kernels per layer instead of
dozens, and each backend can fuse inside an operation as it likes. They are
also general enough to be shared: the Gated DeltaNet's gate activation is a
parameter (Qwen3.5 uses SiLU, Qwen4 a sigmoid).

The engine provides these execution paths:

- `cpu`: weights stay memory-mapped; see "CPU kernels" below.
- `gpu` (features `hip` or `cuda`): `crates/ertlm-gpu`, see "GPU kernels" below.
- Metal (feature `metal`): GPU projections share the host backend's tensors,
  attention and recurrent state on Apple Silicon.

Considered and set aside: an operation-level graph (ggml's approach), which
is more general but needs a graph compiler to be fast; and one engine per
device (Strata's), which duplicates every architecture.

### Metal projections

Apple Silicon can read the GGUF map directly through shared Metal buffers.
Registration rounds each view to the operating system's page boundaries and
holds the mapping's owner until Metal releases the buffer. The sum of
registered bytes is bounded by Metal's recommended working set with the
user's reserve subtracted. A matrix that cannot be registered (no room left,
or Metal refuses) stays on the CPU and is not asked for again.
On macOS 15 and newer, each successful mapping can own a Metal residency
set. The mapping asks for residency at registration. During inference,
including CPU decoding, the engine renews hints at most once every 400 ms. Releasing the mapping ends
the request before releasing the buffer. An unsupported or refused hint
does not affect execution. See [Metal residency sets](https://developer.apple.com/documentation/Metal/simplifying-gpu-resource-management-with-residency-sets)
and [InferSSD's Metal device](https://github.com/wici-ai/inferssd/blob/main/engine/ggml/src/ggml-metal/ggml-metal-device.m).

A single-token kernel reduces each output row in one SIMD group. Prompt
matrix products share decoded weights over tiles of inputs. On Apple family
10 and newer the default Metal 4 path uses inline f32 tensors with Metal Performance
Primitives. For Q8_0, a lane reads four adjacent values, their common
block scale and four aligned inputs. Q8_0 widths are whole 32-value
blocks. The SIMD-group matrix path also runs on earlier Apple Silicon
and is used when the Metal 4 source cannot compile. Both submit products with
the same activation in one command buffer. A dense SwiGLU block can encode
all three projections and the activation in the same buffer, with its
intermediate values kept on the GPU. CPU consumers wait once for the batch.
GGML block layouts and decoders are shared with HIP and CUDA.

For Q8_0, Q4_K, Q5_K and Q6_K, large Metal 4 products read the
activations from device memory, stage only the decoded weights and
store each output tile directly in its final location. A full tile
covers 32 weight rows and 128 tokens at depth 128. Each lane decodes
16 values at a time. For Q4_K and Q5_K it reads both groups that share
a byte. The 128-token Q8_0 and Q6_K half-input kernels use two SIMD
groups, the other 128-token kernels use four. All accumulate in f32.

The input and output views of a partial tile expose only the remaining
tokens. MPP bounds the last load and store, including when the next
projection immediately follows this one. Reuse the 128-token kernel
above 64 remaining tokens with f16 inputs or 96 with f32 inputs.
Otherwise try 64-token tiles and a final 32-token tile. Q8_0 projections
of up to 192 tokens can use a deeper 64-token tile with only 16 rows.
A depth is eligible only if it divides the column count. See the
[Metal Performance Primitives programming guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf).

The f16 path narrows each activation once for all the projections in a
submission. A barrier separates the readers of the first input from the
conversion of the activated gate for a fused down projection. This bounds
the extra space to two bytes per element of the larger input. A smaller
kernel covers irregular shapes, strides beyond MPP's signed index range,
unsupported pipelines and the case where the temporary allocation is
unavailable. Each product binds its own input and offset, including any
tail.

An atomic flag is reset before each eligible half-input submission.
A lane sets it if an input cannot be represented within the finite half
range. The queue checks the flag after completion, before publishing any
results, and can repeat the batch once with half inputs disabled. This covers
all the products sharing the input, including the intermediate of a SwiGLU.
An unavailable half pipeline leaves the f32 path usable.

A committed Gated DeltaNet prompt with 128-wide heads and four convolution
taps can share one submission across all five projections. The usual
dispatch thresholds apply, including the default floor of 16 tokens.
When all eight projections fit, the submission also computes the two
RMS normalizations, both residual additions and the feed-forward block. The convolution reads the three previous rows followed
by the projected inputs. Each group of eight lanes holds a pair of
value columns across the entire token loop. Decay, gate, state and
normalization use f32 even when projections use half inputs.

After the first projections, the now unused input buffer holds the
recurrence output. The final projection can reuse the temporary QKV
buffer. The queue copies neither history nor state back until the final
projection and range checks succeed. A retry always starts from the
original CPU state, even after overflow only at the last down projection.
One- and two-token batches retain the untouched tail of the old history.
The gate's norm vector is float4-aligned even for odd head counts. Tentative windows use separate projections so that
rewind retains the inputs to replay.

Up to three consecutive Qwen3.5 recurrent blocks with the same dimensions
can share one Metal submission. A barrier makes each residual available
to the next block. Sliding the QKV write range left by three rows for
each block leaves both the previous outputs and the next convolution
histories intact, even for a batch shorter than three. Each extra block
gets a separate parameter and state buffer capped at 32 MiB. A group
outside the budget falls back to individual blocks. The host publishes
the final output and all states together after the last block succeeds.
Any half-range failure replays the entire group in f32.

For a committed Qwen3.5 attention block on Metal 4, seven projections,
RMS normalizations, rotation, grouped attention and the residual adds
share one submission. This covers heads of 256 channels with a 64-channel
NEOX rotation. The host supplies the same trigonometric coefficients it
uses for any other block, including YaRN. Each threadgroup visits the
visible KV prefix of sixteen queries in tiles of 128 positions. Both
products use MPP with f32 queries, probabilities and accumulators and
f16 keys and values. A running maximum and sum implement the causal
softmax. The gate reads the original projection. There is no full
sequence-by-sequence score matrix. See [FlashAttention](https://arxiv.org/abs/2205.14135)
and [BaseRT](https://arxiv.org/html/2607.19438v1).

The shared CPU pages remain authoritative. A submission copies only their
visible prefix and zeroes padding beyond the incoming rows. The new half
bits return after the last projection succeeds. On overflow, the whole
layer can retry from the original prefix. A non-finite key or value after
retry rejects the result, since multiplying a masked value by zero would
still propagate a NaN. The KV staging buffer is limited to 64 MiB per
queue. Larger contexts, unsupported shapes, missing projections and
tentative windows use the ordinary attention path.

Which products go to the GPU. A batch is one command buffer that the CPU
waits for, and the wait costs 0.2 to 0.3 ms whatever the work: for a single
token that is ten times the CPU's own product. Measured on an Apple M5 (10
threads) with the Q8_0 matrices of Qwen3.5 0.8B, microseconds per product
(median), CPU against Metal:

| Matrix | 1 token | 4 | 12 | 16 | 32 | 64 | 256 |
|---|---|---|---|---|---|---|---|
| 0.56 MB | 25 / 249 | 49 / 211 | 63 / 242 | 69 / 255 | 105 / 270 | 223 / 275 | 622 / 352 |
| 3.9 MB | 29 / 298 | 192 / 332 | 277 / 582 | 310 / 347 | 486 / 390 | 832 / 470 | 2724 / 1334 |
| 6.7 MB | 39 / 330 | 316 / 413 | 460 / 896 | 512 / 427 | 803 / 446 | 1329 / 771 | 4591 / 2499 |
| 270 MB | 2040 / 2575 | 9479 / 8864 | 15130 / 26112 | 17656 / 9017 | 28587 / 10372 | 52163 / 20250 | 182474 / 77849 |

- Below 16 tokens the GPU's kernels (one SIMD group per row) lose at every
  size; from 16 (tiles of 32 tokens) the GPU wins from about 70 MB of matrix
  times tokens. So a batch goes to the GPU when it has at least
  `GPUOptions::metal_tokens` tokens (16) and its matrices' bytes times its
  tokens are at least `GPUOptions::metal_work` (64 MiB); the CPU computes
  the rest (`--metal-tokens`, `--metal-work`). Matrices are registered only
  for a batch that qualifies, so a model's small matrices never are.
- Before this rule every registered matrix of 64 KiB or more went to the GPU
  for any number of tokens, and generation ran at half the CPU's speed: with
  a 2048-token prompt and 96 generated tokens, 41 tok/s against the CPU's
  80; with the rule 84, and the prompt unchanged (590 tok/s against the
  CPU's 395 before the attention kernels below changed, 722 against 440
  after).
- Considered and set aside: one rule by work alone (a 270 MB matrix at 2 to
  4 tokens is the one case where the GPU's slow kernels still win, by 7 to
  24%, and only because the CPU's product of a few tokens was slow then);
  calibrating the thresholds at start (a slower, less predictable start for
  a rule that the two options already let a user move); and submitting
  without waiting (every product's result is read by CPU code next).
- The CPU's products of a batch (matrices not registered) run after the GPU's
  lock is released, not under it.
- A larger prompt chunk helps the GPU: 4096-token prompts ran at 444 tok/s
  with the default chunk of 256, 466 with 512 and 488 with 1024 (before the
  attention change). The starting chunk on Metal is 1024 for `qwen35`
  with up to 2 GiB of tensor data and 256 elsewhere. With Metal tensor
  support and half inputs enabled, `qwen35` doubles that chunk through
  16 GiB if the initial allowance covers the tensor bytes plus 4 GiB.
  On an M5 with 32 GiB, doubling the chunk for a 1024-token Qwen3.6
  27B Q4_K_M prompt improved throughput from 170 to 178 tokens/s and
  increased the process peak footprint by about 135 MB (time -l).
  An explicit chunk always takes precedence.
- On Apple Silicon the CPU backend uses Accelerate for dense grouped
  attention with at least 32 queries and 128 cached positions. At most
  64 positions share one 256-position KV page per tile. Each row tracks
  its own running maximum and softmax sum. Masking precedes the value
  product. Any non-finite output triggers a full rerun with causal reads
  so that invalid future values cannot contaminate earlier tokens.
  Selected attention, exact mode and unsupported dimensions use the
  original path. The fast path also works without Metal.

What the GPU fails to compute, the CPU computes: a failed batch (a pipeline
that cannot be made, no memory for the activations, a command that fails)
writes nothing to its outputs, the CPU's kernels run the same products, and
a warning goes to the standard error the first time. After three failures
in a row the GPU is left unused. Before, such a failure ended the request.

The bridge (`kernels/ertlm_metal.mm`) is compiled for the deployment target
the Rust crate is linked for, as rustc reports it
(`rustc --print deployment-target`: `MACOSX_DEPLOYMENT_TARGET`, raised to
the oldest system the target has, or rustc's default), with unguarded uses
of newer system interfaces as errors. clang's default target is the SDK's
version, and compiled for that, every `@available` check is removed: the
object called `setMathMode:` (macOS 15) without asking, and on an older
system the exception would have ended the process. (Given the variable as
it is, clang compiled for a system older than Apple silicon has, 10.13
say, where rustc does not, and the build failed on interfaces newer than
that.) `@available` calls into clang's runtime library, which rustc does
not link by itself. A build without link-time optimisation links without
it; the release build does not (`___isPlatformVersionAtLeast` undefined),
so the build script adds the library where clang names one. An exception
while commands are written ends the encoder before it is let go of: Metal
ends the process for an encoder released without `endEncoding`. The kernels need Metal Shading Language
3.0, so the device is refused with a message before macOS 13. Every entry
point catches Objective-C exceptions and returns them as errors: one that
unwinds into Rust ends the process. Results are copied from the shared
output buffer straight into the callers' slices, only after the whole batch
has run.

[BaseRT's M5 study](https://arxiv.org/abs/2607.19438) motivates distinct
prefill and decode kernels. The measurements in [Testing](testing.md)
record end-to-end throughput, including the host operations.

### NemoChonk Preview

The canonical `nemochonk` layout carries wide residual coefficients with
the converter's transforms folded in. Attention is either three-update
Gated DeltaProduct with causal convolution or sparse multi-query attention
without RoPE. Both Nano's score-space and Flash's logit-space router
corrections select the top experts. Their mixture weights come from the
uncorrected sigmoid probabilities. The feed-forward path uses
soft-clamped squared ReLU (`relu(16 × tanh(x / 16))²`), including the shared
expert and optional dense FFN.

Gated DeltaProduct and sparse attention state share buffers across
checkpoints and copy on write. The indexer and routed experts use the CPU
worker pool. A failed forward invalidates the sequence to prevent reuse of
a partially updated cache. The loader accepts trailing size-one axes in
GGUF tensor descriptors. It checks all significant dimensions, including
the actual layer schedule and each expert's geometry.

The conversion contract is defined by
[llama.cpp's NemoChonk implementation](https://github.com/ggml-org/llama.cpp/blob/de66854b32405bd7a174e32a4b7f6782cc960ed9/src/models/nemochonk.cpp)
and the [Mistral reference runtime](https://github.com/mistral/Mistral5-NemoChonk-Preview).
The text implementation skips a trailing embedded MTP layer.

### CPU kernels

Matrix products with a weight type that has an integer form (Q4_0 to Q8_0,
Q2_K to Q6_K, IQ4_NL, IQ4_XS) quantize the activations to 8 bits once per
input (blocks of 32 with an f32 scale, and the sum of every 16) and *unpack*
each weight row to 8-bit integers with a scale and an offset per 16 values.
The product is then AVX2 `maddubs`/`madd` per 32 values plus one fused
multiply-add, and the offsets contribute `Σ min · Σ a` per group. Types
without an integer form use exact f32 dot products. `EngineConfig::exact`
(`--exact`) uses f32 activations for every CPU product.

`EngineConfig::cpu_q16` (`--cpu-q16`) keeps CPU inputs of 16 or more
tokens in f32. For 1 to 15 tokens the integer product processes up to
four vectors per weight block. It rounds each group of 32 values to signed words
with a scale of max(abs(x)) / 32639. The symmetric endpoints allow an
exact representation as 256 times a signed high byte plus a signed low
byte. AArch64 combines two SDOT results before scaling. AVX2 uses signed
16-bit multiply-adds. Q4_K, Q5_K, Q6_K and Q8_0 share their unpacking
with the byte kernels. The largest absolute integer sum over 32 terms is
at most 32 × 128 × 32639, within i32. A portable row kernel covers the
other integer formats. This affects the CPU part of hybrid inference too.
Accelerator kernels keep their own precision settings.

Short CPU verification also follows the reduction order of the scalar
token path for float matrices. A small change in a decay factor can
otherwise change an activation code downstream. Grouped attention uses
the visible prefix of each token for both dispatch and partitioning,
even if the cache already holds the rest of the speculative window.
Other kernels and larger windows can still round differently.

Decisions, with what was measured (Ryzen 9 5900XT, 16 threads):

- Activation scales are per 32 values, finer than llama.cpp's per 256 for
  K-quants, so the 8-bit rounding is the only approximation and is smaller.
- Weights unpacked to unsigned integers where the type allows (every type but
  Q8_0 and the IQ4 types): `maddubs` multiplies unsigned by signed directly,
  saving two `sign` instructions per 32 values.
- Unpacking functions of the 256-value types are not inlined into the type
  dispatch. Inlined into one large function, the compiler stopped vectorizing
  their loops: Q4_K unpacked at 1.1 GB/s instead of 9 GB/s.
- Over many tokens, rows are unpacked once and multiplied four at a time with
  each token's activations (`IntegerDot::dot4`), which reads the activations a
  quarter as often. Tiling 32 rows to keep them in L2 was slower: an unpacked
  row with its scales takes about 12 KB at 5120 columns, so a useful tile does
  not fit.

Measured against llama.cpp (CPU build, 16 threads), tokens per second:

| Model | ErtLM prompt | llama.cpp prompt | ErtLM generation | llama.cpp generation |
|---|---|---|---|---|
| Qwen3.5 0.8B Q8_0 | 156 (512 tokens) | 706 | 24 | 46 |
| Qwen3.6 27B Q4_K_M | 8.9 (64 tokens) | 37 | 2.0 | 2.5 |

The prompt gap in that measurement was the matrix–matrix product: llama.cpp
repacks weights into interleaved layouts for a register-blocked GEMM.
Generation of large models is already close to memory-bound on that machine.

#### Cache- and register-aware CPU kernels

On AArch64 with the dot-product extension, the integer kernels use SDOT
over groups of 16 values. Four rows and two input vectors can share loads
and accumulate in vector registers. The Q8_0, Q4_0, Q4_1, IQ4_NL, IQ4_XS,
Q4_K, Q5_K and Q6_K single-vector products read packed GGUF blocks.
For two to four vectors Q8_0, Q4_K, Q5_K and Q6_K reuse each block and
preserve the single-vector reduction order. Other types use the same
unpackers and the SIMD dot product. Older CPUs continue to
use the portable implementation. Floating-point products use NEON on
AArch64 when available.

The dot-product intrinsic only stabilized in Rust 1.98; the one architectural
SDOT instruction is expressed using register-only inline assembly to retain
Rust 1.95 compatibility. It is dispatched only with the detected CPU feature.
The AVX2 path likewise intersects requested features with actual CPU support.
The AVX2/FMA projection kernel packs groups of six tokens in panels of
256 columns for Q8_0, Q4_K, Q5_K and Q6_K prompts of 16 to 1024 tokens.
Workers take pairs of adjacent 16-row blocks. Each worker transposes
eight compressed rows as 32-bit words, expands their codes and scales
in registers and writes a single 16 KiB panel. The expert path reuses
this dispatch whenever a projection in a batch qualifies.
The inner loop accumulates in the original column order in f32. The last
token group is padded only on input. Only the real output rows are written.
An input shared between projections can keep its packed panels for the
duration of that batch. Exact mode keeps its own arithmetic.

Two to four Q4_K, Q5_K or Q6_K inputs share packed weight blocks
on AVX2. The single-token and short kernels use the same order for the
integer reductions, scales and minima. Other short integer batches can
process four unpacked rows and two token vectors at a time. The Q8_0
path on AVX2 uses f32 activations and decodes the signed weights in
registers.

For single-token K-quants the AArch64 dot-product and AVX2 kernels
reduce integer products before multiplying by the activation and weight
scales. For Q4_K and Q5_K the minimum correction uses two scaled sums per
32 activations. Q6_K has a separate signed scale for each 16-code half.
AArch64 with FP16 and dot-product instructions also processes four Q8_0
blocks together when the row width is a multiple of 128.

The single-vector AVX2 products of Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL,
IQ4_XS, Q4_K, Q5_K and Q6_K read packed blocks directly. The AVX2 and
NEON activation packers reduce magnitude bits, round ties to even and
accumulate both signed sums per block for 8- and 16-bit activations.
A nonfinite input or a nonzero peak whose scale underflows causes the
scalar path to overwrite the entire result. This retains the same
treatment of NaNs, infinities and tiny blocks.

Full floating-point decodes of K-quants operate on groups of fixed
size. Q4_K and Q5_K share the loop over pairs of 32 codes. For finite
scales the product of an 11-bit half significand, a 6-bit scale and a
5-bit code is exact in f32. AArch64 can fuse the minimum subtraction
without changing the result. Q6_K applies its two sets of scales to
groups of 16 codes. On x86-64, row dispatch checks for AVX2, FMA and
F16C before using the wider decoder.

On Apple Silicon short integer products split into up to 16 tiles per
worker through 2,048 columns and 24 above that. Each tile targets at
least 65,536 or 32,768 weight-token products respectively. This lets
a faster core steal the remaining rows from a slower one while leaving
small products on the caller.

Rows of several tokens are unpacked first, and the unpacking was most of a
product of few tokens: block by block through the type dispatch, a row of
1024 values of a type with blocks of 32 took 200 to 400 ns, against 40 ns
for a row of Q4_K (four blocks of 256, each unpacked by its own function)
and 25 ns for the product that follows. Rows of Q8_0, Q4_0 and Q4_1 now
have loops of their own over the whole row, with the row's scales widened
together (Apple M5, one thread, ns per row of 1024 values):

| Type | Unpack before | Unpack now | Product of an unpacked row |
|---|---|---|---|
| Q8_0 | 202 | 54 | 25 |
| Q4_0 | 405 | 153 | 48 |
| Q4_1 | 338 | 158 | 53 |

A product of a 3584 x 1024 Q8_0 matrix by 2 tokens went from 0.83 to 0.32
ms on one thread, by 16 tokens from 1.45 to 1.07 ms. Not done: IQ4_NL and
IQ4_XS, whose values come from a table of 16 (about 195 ns per row, which a
table instruction as in their packed kernels would shorten), and Q5_0/Q5_1.

Small products do not enter the worker pool: below
`CPUKernels::SERIAL_WORK` (2^17 multiply-adds; equal from 2^16 to 2^19 on
the M5, 15% slower at 2^21) the calling thread computes alone, since waking
the pool costs more than such a product (a 16 x 1024 product: 0.8 us alone,
15 to 18 us through the pool). The activations are quantized to 8 bits only
when a product reads them. Generation on the CPU went from 74-76 to 83-86
tok/s with Qwen3.5 0.8B on the M5.

A block of activations that holds a NaN keeps it: its scale becomes NaN, so
every product that reads the block is NaN. Before, the block's maximum
skipped the NaN and its 8-bit value was 0: a residual stream that had
become NaN gave logits of exactly zero, and the failure could not be seen.
The sampler refuses logits without a finite value
(`Sampler::try_sample`), and the engine reports them as an error.

Element-wise activations go through `Ops::exp`, a polynomial `e^x` within
2e-7 of the value that the compiler turns into vector instructions inside a
loop (the C library's is called once per value): SwiGLU over a prompt pass
and the attention weights of a tile use it (prompt +2.5% for the former).

[T-MAC (EuroSys 2025)](https://arxiv.org/abs/2407.00088) emphasizes direct
low-bit products, and [RegLUT (December 2026)](https://arxiv.org/abs/2612.08817)
explores register-resident accumulation and reuse when batching ternary
products. ErtLM uses these principles with its existing 8-bit activation
arithmetic, not the papers' lookup-table algorithms or their weight formats.
The direct path avoids the extra memory and conversion cost of repacking
weights at load time. The matrix product transposes each completed row tile
to its disjoint columns in the output, rather than allocating and then
transposing an entire second output matrix. A worker needs only one row
tile of scratch, reused for its tasks.

The CPU expert scheduler partitions rows according to the token counts of
the experts. Otherwise equally sized matrices with very different numbers
of routed tokens leave workers idle at the pass boundaries. Activation
quantization across experts runs on the worker pool for larger batches.
The pass barrier is abortable if a worker panics. The
[CPU–GPU adaptive expert assignment study (October 2026)](https://arxiv.org/abs/2610.23006)
also highlights the importance of expert token load. ErtLM uses it here to
balance CPU work; changing GPU cache admission and transfer policies needs
measurements on discrete GPUs.

#### Apple Silicon prompt processing

On multithreaded Apple Silicon CPUs, Accelerate SGEMM writes each
panel into columns of the final tensor using the full row stride.
The CPU backend accepts 128 to 32768 inputs and 128 to 1048576
outputs, including products left on the host by Metal.

- For Q8_0, Q4_K, Q5_K and Q6_K, each worker decodes and consumes
  a panel of up to 4096 input columns using at most 2 MiB of reusable
  storage. The first product overwrites its output columns and subsequent
  K panels accumulate in order. This path handles 16 to 512 tokens up to
  4096 input columns, and 32 to 256 tokens for wider layers.
- Other eligible products of 128 to 8192 tokens split decoding across
  workers for a panel of at most 4194304 decoded f32 weights at a time.

Exact and single-threaded products keep their existing paths. If a
panel cannot be allocated, the backend recomputes the entire product
using the regular CPU kernels.

On Apple Silicon with 128-wide keys and values, each worker processes
one value head at a time in chunks of up to 64 rows. Let `g` be the decay,
`b` the update gate and `S` the incoming state. With
`r(t,j) = product(g[j+1..=t])`, the row updates solve

```text
U[t] + b[t] sum(j<t) r(t,j) dot(K[t], K[j]) U[j]
  = b[t] (V[t] - r(t,-1) K[t] S).
```

Form suffix products directly to allow zero decay. The unit lower
triangular solve shares the same coefficients across all value channels.
Query scores include the diagonal. The final state adds the updates to
the decayed incoming state with each key weighted by its remaining decay.
The worker commits the state only if both the state and the output are
finite. Otherwise the original recurrence overwrites the candidate output.
Short passes and exact mode use the sequential recurrence.

#### CPU attention

Gated, latent and NemoChonk attention use the same tiled f16-cache attention
operation. Each tile reads at most 64 key/value rows and tracks the running
softmax maximum, denominator and weighted value sum; when the maximum
changes, the earlier sum is rescaled. This computes the same attention
without a score or position array proportional to the visible context
for each head. The learned latent-attention sink contributes only to the
denominator. Cache conversion uses half's vectorized slice operations;
queries and accumulators remain f32. RoPE sine and cosine coefficients
are evaluated once per token and reused across all its heads.

The keys and values are widened as they are multiplied (`Dot::f32_f16`,
`Dot::axpy_f16`: `fcvtl` on AArch64 with half-precision conversion, F16C
with AVX2), not converted into a buffer first: `half`'s slice conversion
calls a function for every four values (its conversion is chosen at run
time), which with the buffer's zeroing was two thirds of the kernel. Per
cache row, heads of 64, 128 and 256 values: 46, 55 and 66 ns before, 13,
16 and 27 ns now (Apple M5, one thread). With Qwen3.5 0.8B the CPU's
prompt went from 395 to 440 tok/s at 2048 tokens and from 316 to 403 at
4096; through Metal from 607 to 722 and from 444 to 620. A CPU without
either instruction converts through the buffer as before.

During dense gated attention, groups of four or six query heads can
share each widened half-precision key and value. This applies on AVX2
with FMA and F16C or Apple Silicon, for head widths 128 and 256, up to
128 heads and visible prefixes of at least 384 positions. The reduction
splits on half pages through 1024 positions and full pages above that,
with at most 32 parts. Each head needs at most 32 × (256 + 2) temporary
floats across those parts. A short verification window derives every
split from the visible length of that individual token. Worker scheduling
and later keys in the window therefore leave the reduction order unchanged.
Sparse selections and exact runs retain the per-head implementation.

[FlashAttention](https://arxiv.org/abs/2205.14135) introduced IO-aware tiled
attention; [CACPU (October 2026)](https://arxiv.org/abs/2610.38809) studies
cache-aware blocking and scheduling specifically for CPU prefill. The
implementation here uses bounded tiles and an online softmax, not CACPU's
full multi-query scheduling scheme. Sparse indexers decode a cached
half-precision key once for all scoring heads and use the CPU dot kernels.
DeepSeek V4.1's restricted index sources score the candidate rows directly,
without a full-context score vector filled mostly with negative infinities.
The CPU backend rejects selection entries beyond their own query position
before changing the cache.

### GPU kernels

The dense placement plan can keep Q8_0 in 16-row tiles on RDNA 4
and SM80+ with matrix instructions. This requires whole 64-row and
256-column groups. Each tile holds biased codes in groups of eight
and then the original block scales raised by ten binary exponents.
The power-of-two factor normalizes even the smallest half subnormal.
A magnitude at or above 0.5 would risk overflow on a code of -128.
Any such scale, infinity or NaN restores the entire matrix in GGUF
order. Packing uses at most 32 MiB of host scratch. Device storage
has the same size in either layout. Host matrices, copies and routed
expert slots keep GGUF order.

Up to eight tokens use the original f32 partial sums and reduction order.
Longer products normalize each input row by a power of two, pack it
into native half fragments and accumulate in f32. The output scale
undoes both factors. A launch covers 32 to 128 tokens per group on
RDNA 4 and 8 to 64 with CUDA MMA, depending on the product dimensions.
If the input scratch is unavailable, groups of up to eight tokens
use the vector kernel. Untiled Q8_0 retains the original dispatch.
See [AMD's RDNA 4 WMMA layout](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/)
and [NVIDIA's PTX instruction set](https://docs.nvidia.com/cuda/archive/12.9.1/hopper-tuning-guide/pdf/ptx_isa_8.8.pdf#page=496).

For four hyper-connection streams with Q8_0 weights and 160 to 256
columns, HIP and CUDA can compute up to four tokens per launch. A warp
uses eight lanes for each stream, shares the existing short matrix-vector
reduction, then gathers all four gates for the same hidden coordinate.
This saves the gate tensor and a second kernel launch. Larger prompt
batches still use the tiled kernel when supported.

`crates/ertlm-gpu/kernels/ertlm_gpu.cu` is one source for HIP and CUDA; a
dozen macros map the runtime calls and warp shuffles. `build.rs` compiles it
with hipcc or nvcc for `ERTLM_HIP_ARCH` / `ERTLM_CUDA_ARCH` (default: the
GPUs of the building machine, falling back to a list of common architectures
where there is none; nvcc builds for one default architecture instead of
failing when it finds no GPU, so for CUDA the presence of a GPU is checked
with `nvidia-smi` first).
The Rust side (`ertlm_gpu::GPU`, `DeviceBuffer`) owns device memory and checks
every buffer before a launch: its size, and that it belongs to the context
the operation runs on (a buffer of another GPU, or of another context of the
same GPU whose stream does not order it, is refused; routes and the expert
lists made of them are buffers too). Sizes that the kernels hold in an `int`
are checked to fit one, the products the C side derives from the arguments
included (the channels and grids of the n-gram and Gated DeltaNet calls),
and a size that no memory holds is refused by every kind of allocation
(`alloc_persistent` rounded a size near the largest up to zero and returned
a buffer said to hold it).

The host launches the kernels of the matrix instructions only if the code
the device runs has them. Their bodies are compiled for the architectures
with the instructions alone (`ERTLM_MMA_SM80`, `ERTLM_WMMA_GFX12`), while a
device also runs code built for an older one: a build for `sm_75` loaded on
an 8.x card, a stale object after the card was changed. A kernel without
its body does nothing and reports nothing, so its output stayed
uninitialized. `ertlm_gpu_create` runs a one-thread kernel that writes 1
under the same conditions and clears `mma`/`wmma` unless it reads the 1
back. `build.rs` takes a variable set to nothing as not set (passed on,
nvcc compiled for its own default architecture) and emits PTX for the
newest architecture of a list wherever it stands in it.

- Matrix–vector (up to 8 tokens): one warp per row; lanes take runs of eight
  consecutive values, so neighbouring lanes read neighbouring bytes; each type
  has a `decode8` that reads its block's scales once per run.
- Matrix–matrix (more tokens): 128 × 128 output tiles, weights decoded into
  shared memory 32 columns at a time, 8 × 8 results per thread, f32
  arithmetic. hipBLAS/cuBLAS were set aside for now: they need the weights
  dequantized to f16 first and add a dependency (hipBLAS headers are not even
  installed on the reference machine).
  On RDNA 4, products run on the matrix cores in 128-row × 64-token tiles.
  - Untiled Q8_0 weights (including matrices compacted to Q8_0) use
    int8 WMMA, as llama.cpp's MMQ does.
    - The activations are quantized once per product (`quantize_rows_kernel`:
      int8 with an f32 scale per 32 values, the CPU's default 8-bit
      activations).
    - The weights' int8 values go to shared memory as they are, and each 32
      columns' int32 products are scaled by both scales.
    - Products of one input with several matrices (`ertlm_gpu_matmuls`) run
      in one launch over all their row tiles, with the input quantized once.
      Qwen4's hyper-connection mixing (matrices of 256 and 4 rows over 8192
      columns) went from 2.4 to 1.2 ms per 2048 tokens. Before, it was 40%
      of all product time: the 4-row matrix cost a whole 128-row tile and a
      quantization of its own.
    - Splitting the columns of such few-row products into parts added up
      afterwards (split-K) was measured no faster at any shape tried, and
      slower for small ones, so it was removed.
  - Other types decode to f16 in shared memory.

  Measured on the reference machine, Q8_0 4096 × 2048 by 8192 tokens:
  - 20 TFLOPS with int8. Quantizing the activations once instead of in
    every tile gave the last 15%.
  - 17 TFLOPS with f16 decoding.

  The int8 kernel is limited by scaling the products: per 32 columns, a
  16 × 16 tile takes 2 WMMAs and 24 vector instructions. Larger tiles and
  double buffering are the next step.
  Two attempts were set aside:
  - Loading the next step into registers while computing (f16) was no
    faster.
  - Rounding the activations once per row instead of per 32 values would
    halve the scaling work, but LLM activations have outlier dimensions.

  On Qwen4 35B, the prompt's KL divergence from llama.cpp (worst 7.0e-2 over
  75 positions, the top token agreeing at 71) is no larger than that of the
  decode path, which keeps f32 activations (8.4e-2, also 71).
- Attention reads keys and values from paged caches (see Caches) and has two
  kernels. Both keep an online softmax in the log2 domain (`exp2`, with
  scores pre-multiplied by `log2 e / sqrt(D)`), so no score buffer grows with
  the context. Both also split the positions across blocks when there are too
  few blocks for the GPU (4 per compute unit): each split writes `(o, max,
  sum)` partials, which a combine kernel merges (flash-decoding).
  - Few tokens (decoding, drafts), or no matrix cores: one block per (split,
    key/value head with up to 8 of its query heads, token). Each warp takes
    every eighth position and reads the whole key and value row in one
    16-byte load per lane; all the query heads of the key/value head share
    that row. At the end the warps merge their softmax states in a fixed
    order. An `atomicAdd` merge made outputs differ between runs in the last
    bits, which broke the exact snapshot tests.
    256K positions of 4 key/value heads of 256 (f16) take 4.9 ms, about
    220 GB/s of the cache. The first version (a warp per position, one thread
    per query head doing the softmax) reached 105 GB/s.
  - Many tokens on RDNA 4 (WMMA, head sizes 128 and 256): a block takes
    `128 / group` consecutive tokens and every query head of one key/value
    head, 128 rows in all. Each 16-position tile of keys and values is staged
    in shared memory as f16 (values transposed) and serves all 128 rows.
    Scores are computed transposed (`S' = K Q'`), so the probabilities are
    already the second operand of `O' += V' P'`.
    For D = 256 two waves share a row group, each holding half the
    dimensions, and add their partial scores in shared memory. With one wave
    holding all 256, queries and outputs took 192 registers and spilled (256
    VGPRs, 128 bytes of scratch per lane), and the kernel ran at under
    2 TFLOPS. It now runs at about 11 TFLOPS: 2048 tokens over 10K positions
    of 16/2 heads of 256 take 28.7 ms.
    With a block selection, the selected blocks become a bit mask per token,
    and a tile that no token of the block needs is skipped.
  - A sparse selection goes to the first kernel even for many tokens, which
    reads only each token's own blocks. The switch is made when the selected
    positions are under a quarter of those visible. Qwen4 keeps 512 blocks of
    4 positions per token. A 16-position tile then spans four blocks, and
    across the block's 16 tokens nearly every tile is needed, so the matrix
    kernel does the work of dense attention.
    Measured (16/2 heads of 256, 2048 tokens):
    - The first kernel takes 36 ms at any context.
    - The matrix kernel takes 33 ms at 8K positions and 204 ms at 256K.

    Considered: a block-gathering matrix kernel, which would need the
    selections of a block's tokens to overlap far more than they do.
    The kernel and its dispatch must not sit inside the device-only
    `ERTLM_WMMA_GFX12` macro: hipcc also compiles the file for the host,
    where that macro is undefined, so a guarded dispatch silently never runs
    (this happened, and prefill ran the decode kernel). Kernels guard only
    their bodies; the host picks a path by `c->wmma`.
- Gated DeltaNet: the recurrence runs one block per value head, the head's
  state in registers (four threads per state column), tokens in sequence.
- Memory is allocated plainly (`hipMalloc`/`cudaMalloc`). ROCm 7.2's
  stream-ordered allocator was seen to crash, rather than fail, when memory
  ran out. Frees wait in a list until the host has waited for the main
  stream, which gives them the stream order.
  - The kernels' own temporaries (`temporary_alloc`) are kept by size class
    and reused, up to 1 GiB (`CACHE_BYTES`); the Rust side pools its
    temporaries the same way. A freed temporary is kept for the next one of
    its size at once (`ertlm_gpu_free`): its users were queued on the main
    stream before the free, and the next one's will be queued after, so the
    stream's order keeps them apart with no wait by the host. They used to
    be kept only at the host's next wait for the stream, and a pass that
    reads nothing back (experts routed on the GPU) made a new allocation
    for every temporary, none coming back before its end.
  - The frees that wait for the driver are taken from the list before the
    host waits for the stream and freed after (`WaitingFrees`). Taken after
    the wait, the list could hold a block that another thread freed during
    it, whose work the wait did not cover. The kept blocks go the same way
    when memory is given back.
  - A buffer that a copy alongside the main stream writes
    (`upload_behind`, `copy_behind`, `copy_registered_behind`) is outside
    that order: dropped before the copy ran, its memory went to the next
    allocation of its size and the copy then wrote over that buffer's
    contents (reproduced on the reference GPU: the first try of
    `memory_dropped_under_a_copy_alongside_is_not_written_by_it_later`).
    When such a buffer is dropped, the main stream is now made to wait for
    the copies queued so far (an event recorded on the copy stream), so the
    work that gets the memory runs after them. (The event is recorded
    without the lock that guards the copy stream's staging memory: an
    upload holds that lock while it waits for a staging half to be free,
    and a drop on another thread waited with it.) Waiting on the host instead
    cost 3% of Qwen4 35B's generation (52.3 against 53.9 tok/s): the
    buffers of experts copied for one call are dropped at every step.
    Pinned host memory that a copy reads is freed only after the copies.
  - Kept blocks do not count as free memory: they serve their own size
    class only. Counting them let cache pages and margin checks see memory
    that a different size could not get. On amdgpu, which moves memory to
    the host rather than failing, nothing would then have given it back.
  - A failed allocation, or one that does not fit the margin, gives the
    kept blocks back first.

  Without the cache, every C-side temporary (quantized activations,
  attention partials, indexer scores) cost a driver allocation. Qwen4's
  hyper-connection products took 1.9 ms per 2048 tokens instead of 0.9 ms,
  and with `--gpu-profile`, which synchronizes around every operation,
  12 ms.

Measured on the reference machine (RX 9060 XT, 16 GB), tokens per second:

| Model | Prompt (512 tokens) | Generation |
|---|---|---|
| Qwen3.5 0.8B Q8_0 | 1765 (now 4439) | 109 to 117 (now 191) |
| Qwen3.6 27B Q4_K_M | 103 | 12.5 |

27B generation reads its 15.6 GB of weights at about 195 GB/s, about 60% of
the card's bandwidth. That was measured with every weight on the GPU. With
the default reserve (2.5 GiB), about 2.2 GB of the 27B's dense weights stay
in RAM: a 2048-token prompt now runs at 283 tok/s (61, then 52.7, with the
CPU multiplying them; 199.5 with them copied to the GPU and the decoding
f16 kernel; 283 with the f16 products below), generation at 6.5 tokens/s.
`--gpu-reserve 1.5` leaves less in RAM: 276 and 7.8 tokens/s; 1.0 runs out
of memory in the prompt. CPU products during generation were the
bottleneck in this measurement. The newer row
placement described above overlaps these products without reducing the
configured reserve.

Qwen4 35B A3B UD-Q8_K_XL (58 GiB, defaults; the context is the prompt plus
the generated tokens; generation with one guessed token per step, whose
speed varies with what is generated):

| Prompt | Prompt tok/s | Generation tok/s |
|---|---|---|
| 2K | 1480 | 52 |
| 4K | 2173 | 51 |
| 8K | 2094 | 50 |
| 64K | 2007 | 39 |
| 128K | 1663 | |
| 256K | 1599 | 28 |
| 1M (`--kv-cache q8`) | 512 (2047 s) | 17.5 |

Prompts of up to 2048 tokens copy every expert they use that is not in VRAM
(about 165 of 256 per layer, 22 GB per pass) at about 25 GB/s over PCIe, so
they are bound by the bus. Longer passes copy the same per pass, which is
why the default pass grew from 2048 to 4096 tokens (8192-token prompts went
from 1250 to 1560 tok/s, and 64K from 930 to 1275).
- The routed experts leave room for the longer pass's extra temporaries
  (`GPUOptions::prefill_tokens`): the chunk plus a merged tail, at most the
  context.
- The original prefetch experiment limited next-layer copies to passes
  of up to 2304 tokens. The copy ring now permits any eligible pass.
  The next layer can start copying once the current layer's copy is
  complete: the rest of it would otherwise queue behind the next layer's
  copy on the side stream (FIFO). 2048-token prompts went from 1192 to
  1385 tok/s. For 4096-token passes it measured slower (1490 against
  1636), though every copy was complete and none emptied the pools; the
  cause was not found.
- Rejected: two prefetch buffers kept and used in turn, so that a copy
  waits only for the call that last read its buffer instead of all the
  work queued (memory from the pool waits for that). 2048-token prompts
  gained 2% (1420 tok/s), 4096-token ones lost 11% (1460 against 1632),
  again with no pool emptied. Overlapping more copy with the computation
  of long passes slows them; the cause needs a timeline profiler
  (Fedora 45 packages no rocprofv3).
  - Not the copies' interference: the MoE kernel for 4096 tokens took
    11.58 ms alone and 12.20 ms beside a 300 MiB copy on the side stream
    (`ERTLM_COPY_MIB` in `examples/moe.rs`). A 583 MiB copy alone takes
    21.6 ms (28.3 GB/s).
  - Not the host: it waits for the GPU about 80% of a prompt either way,
    and starting the copies takes 0.08 s; with copies ahead at 4096
    tokens, the waits grew by 0.7 s, so the GPU's main stream itself was
    slower.
  - Not the clocks: 3060 MHz with copies ahead or without, at 128 to
    140 W under a 182 W limit.
- Sparse block selections (Qwen4's QSA beyond about 32K positions) run on
  the matrix kernel in list mode: `group_blocks_kernel` lists, for each
  group of 16 tokens, the union of the blocks they chose (and their own
  incomplete blocks), and the kernel goes through that list, 16 / block
  blocks per tile, with each token's own mask. On a 40K prompt (rocprofv3
  kernel times): attention 5.9 s against 9.0 s with the per-token split
  kernel; all kernels 26.3 s against 29.6 s; 1296 against 1237 tok/s.
  Neighbouring tokens choose different enough blocks that a group's union
  is about five times one token's selection, so attention is still 22% of
  the GPU's time there. With unrelated selections per token (the
  `attention` example's hash), list mode is slower than the split kernel
  (176 ms against about 66 ms per 4096 tokens at 64K): it pays off only
  through the overlap real selections have.
  - Neither the size of the group nor reading ahead changes much: 128,
    64 and 32 rows per block took 5.42, 5.24 and 6.22 s on that prompt,
    and reading the next tile's keys and values into registers while a
    tile computes 6.04 s against 5.94.
  - Nor the work around each tile: one wave per row group for head size
    256 (no exchange of partial scores, one barrier less) took 6.10 s,
    and that with 32 keys per step (half the barriers per key, twice the
    reads in flight) 6.50 s. What bounds the list mode is not known yet;
    rocprofv3's instruction and cache counters read 0 on this card
    (only wave counts and GPU-busy work), so they cannot tell.
  - A block per row group of 2 tokens (Strata's layout on gfx12: keys
    straight into the matrix operands, values transposed by
    `global_load_tr_b128`, so no shared memory for them;
    `wmma_list_attention_kernel`) does 4.2 times fewer matrix products than
    the 16-token union (2 tokens' union is 840 blocks at 40K, 1.6 times one
    token's 512; 16 tokens' 3947) but reads 420 blocks of keys and values
    per token against 250. It first measured slower (attention 6.4 to 7.0 s
    against 5.4 on a 40K prompt). Measured again later on whole prompts,
    after the barriers and loads around it changed, it is as fast at 8K and
    faster from 32K on (Qwen4 35B, tok/s, 16 against 2 tokens per block):
    8K 1805 / 1808, 32K 1675 / 1841, 64K 1544 / 1761, 128K 1326 / 1641,
    256K 1179 / 1357. The 16-token union grows with the context (each
    token's 512 blocks spread over more), so the list mode now takes 2
    tokens per block wherever a token's heads tile the 16 rows. A q8 cache
    did not help either kernel at 40K (its conversion cost more than the
    bytes it saved).
- The indexer's block scores run on the matrix cores in split f16
  (x = high + low, three products per pair: close to f32, which the
  selection needs; f16 alone picks other blocks where two scores are
  close): 1214 to 596 ms on a 40K prompt; 64K prompts 1421 to 1501
  tok/s, 256K 1119 to 1229.
- The expert mover thread is joined when the GPU backend is dropped.
  Before, it could free the GPU's context after `main` returned, while
  the HIP runtime was being torn down: every run with a long prompt
  (40K and more, where experts move) ended with SIGSEGV in `hipFree`
  after printing its results.
- Weights are read a whole Q8_0 block per thread (`QBlock`: eight 4-byte
  words and a funnel shift, the same instructions for blocks that start
  on a multiple of 4 or 2 past one), where that measured faster: the dense
  products and the experts' gate/up (gate/up 276 to 192 ms per 4096-token
  prompt). The experts' down matrices, whose rows are short, got slower
  with it in a real pass (263 to 424 ms, not in the micro-benchmark:
  each load instruction of a wave then covers 16 rows instead of 4), so
  they keep runs of 8 values (`BLOCKS` in `mmq_tile`).
- The prompt's embedding and n-gram rows are looked up on the CPU in
  parallel, and the embedding crosses to the GPU once and is copied into
  the streams there: 0.26 s of a 4096-token prompt before the first
  layer (0.18 s of it the n-gram rows, looked up one token at a time)
  became a few tens of milliseconds; 4096-token prompts went from 1660
  to 1945 tok/s.
- Each MoE layer still waits for the host: the router's logits come to
  the CPU, which picks the routes and queues the experts. On an 8192-token
  prompt that leaves the GPU idle 3.7 ms per layer (301 ms in all): 0.4 ms
  copying the logits out, 1.35 ms of routing on the CPU, the rest until
  the queued work starts. Routing on the GPU would remove it when every
  expert of the layer is on the GPU (all resident or copied ahead).
- A read under a condition (`if (in) value = load(...)`) is compiled as a
  branch around the load followed by a wait for every read in flight
  (`s_wait_loadcnt 0`), seen in the machine code: `QBlock::read`'s last two
  bytes, read only for blocks 2 bytes past a multiple of 4, cost the dense
  products and the experts 9% (1.81 to 1.64 ms for 4096 x 2048 by 4096
  tokens, 6.3 to 5.8 ms for 2048 tokens of experts); they are now read
  always (they are inside the block) and the value selected. Making the
  remaining conditional reads of `mmq_tile` unconditional (a row of the
  tile in place of rows past the end) was slower (1.72 ms): more reads.
- Measured limits of the matrix cores on the reference card (a kernel of
  independent matrix instructions on registers): 186 TOPS int8, 90 TFLOPS
  f16 and bf16. hipBLASLt reaches 125 TOPS int8 and 58 TFLOPS f16 on a
  4096 x 4096 x 2048 product (no block scales). `mmq_tile` is at 42 TOPS
  for the same work: Q8_0's scale per 32 values costs three vector
  instructions per result and block, which share the issue slots with the
  matrix instructions; without them and the shared-memory reads its loop
  runs at 100 TOPS.
  - Set aside: the weights as f16 in shared memory (each block's values
    times its scale, converted once per tile for all its tokens; the
    activations as f16 rows with a power-of-2 scale per row so that none
    overflows) and f16 matrix instructions. Without per-result scaling it
    was 1.51 ms against 1.64 for the int8 kernel: 8%, for a second set of
    kernels and a second quantization of the activations. Reading more
    steps ahead, wider tiles per wave (64 x 32) and more tokens per block
    were all slower.
- Dropping `mmq_tile`'s per-block scaling alone (a wrong result, for
  timing only) left a 4096 x 2048 by 2048 product at 1.33 ms against
  1.28; dropping it together with the shared-memory reads more than
  halves the time (above): the two together hold the matrix unit up. Reading the next step's
  weights and activations into registers while a step computes (AHEAD)
  took it to 1.12 ms (30.7 TFLOPS); the MoE kernels, the gate/up one
  holding two matrices, got slower with it (6.95 to 7.7 ms for 2048
  tokens), so they read straight into shared memory as before.
- Profiling: rocprofv3 is not packaged for Fedora 45; it runs from AMD's
  TheRock pip packages (ROCm 7.14) in a venv against the system's 7.2
  runtime (`rocprofv3 --kernel-trace --stats -- ertlm bench ...`), with
  about 10% overhead. A 4096-token Qwen4 prompt: 2.10 s of kernels in
  2.45 s, so the GPU computes nearly all the time; dense products 25%
  (about 30 TFLOPS on int8, some 15% of the matrix cores' peak), MoE
  products 26%, the delta rule 12%, hyper-connections and norms 13%,
  attention 6%, activation quantization 5%.
- Downloads of up to 4 MiB (the router's logits) are written into the
  pinned staging memory by a kernel (`copy_kernel`) where the platform
  gives a device address for it, instead of by the copy engine, where they
  waited for the expert uploads queued before them.
- On HIP no copy goes through the copy engines (SDMA): every copy to or
  from pinned memory is made by `copy_kernel` with 12 blocks (copy_pinned).
  ROCm 7.2.1's ROCr (and its development branch, read on 2026-12-21)
  reads one element past the end of a vector when HIP asks it for a free
  SDMA engine while an engine's read pointer is in the last 7 bytes of its
  8 MiB ring: `BlitSdma::PendingBytes` indexes `bytes_written_` with the
  offset rounded up to 8 bytes, and the vector has one element per 8
  bytes. HIP asks whenever a stream's copies have drained
  (`DmaBlitManager::rocrCopyBuffer`), and no setting skips it. Fedora
  builds ROCm with `_GLIBCXX_ASSERTIONS`, where the read aborts the
  process: it did three times in one day of long prompts, each in an
  expert copy of a prompt pass (`hipMemcpyAsync` from `prepare_experts`);
  elsewhere it reads a stray word, which only steers the choice of engine.
  Kernel copies were as fast as the copy engine at 12 blocks (prompt tok/s
  against 1487 at 2K, 1958 at 8K, 2005 at 64K: 1494, 1941, 1966); more
  blocks took the GPU from the products (64: 1263 and 1658), and four
  reads in flight a thread were slower (1160, 1730). CUDA keeps the copy
  engine, which has no such fault. Since kernels now read and write the
  staging memory, which the host refills, HIP allocates it coherent
  (`hipHostMallocCoherent`): memory HIP allocates by default may stay in
  the GPU's caches between dispatches. No speed was lost (2K, 8K, 64K:
  1500, 2003, 2015 tok/s). Only the staging memory: when all pinned memory was
  allocated so, generation after a 1M prompt fell from 17.5 to 1.46 tok/s,
  the GPU reading the indexer's keys (kept in pinned memory at that length)
  uncached over PCIe on every step. A copy whose ends are equally misaligned copies
  bytes to a 16-byte boundary, then 16 at a time, instead of byte by byte.
- Pinned expert prefetch validates all source and destination ranges before
  submission. One side-stream wait and one completion event cover the
  entire layer's batch. A file slice crossing host registration boundaries
  is still issued as separate transfers in address order. This amortizes
  runtime calls and events while keeping the dependency on the last reader
  of the copy slot.
- The key/value floor stays as it was. Adding the extra temporaries to it
  as well put more of a 64K cache in host memory (913 instead of 1274
  tok/s), and passes of 4096 tokens ran at 64K and 256K without it.

Strata (engine 0.1.83, its installed Qwen4 profile: the same UD-Q8_K_XL
file, int8 key/value cache, 32768 cache cells kept in VRAM, a 512 MiB
reserve, passes of 4096, two to three guessed tokens per step), measured
on the same machine through its server (prompt lengths are Strata's
token counts, chat template included):

| Prompt | Prompt tok/s | Generation tok/s |
|---|---|---|
| 4.8K | 1634 to 1923 | 44 to 54 |
| 9.5K | 2413 to 2530 | 54 to 59 |
| 19K | 2692 to 2752 | 52 to 57 |
| 65K | 2748 | 46 |
| 248K | 2431 | 45 |

So Strata reads prompts 1.2 to 2.2 times as fast; generation is about
level at short contexts and faster at long ones. Strata's own log shows
how it gets there:
- Per 4096-token pass and layer, about 37 ms against ErtLM's 61.
- Its prompt speed rises with length (more passes over the same copied
  experts), where ErtLM's stays flat from 4K: ErtLM is bound by its
  computation, not the copies.
The gap is in the per-layer work of long passes. A kernel trace of an 8192-
token prompt (4.03 s of kernels): the int8 products (dense and experts)
44%, element-wise kernels (quantization, hyper-connection mixing and
combining, norms) 25%, attention 13%, the delta rule 13%; at 64K, attention
26% of 39 s. The element-wise kernels already run at 245 to 280 GB/s, near
the card's bandwidth: only fusing them (a residual combined, normalized and
quantized in one pass) would cut their traffic, by about a third, which
needs a "prepared input" type in the Backend trait. The routed experts run
at about 17 TOPS against the dense products' 37, partly because their
tiles of 64 tokens are part-filled (4096 tokens x 8 / 256 experts: 128 per
expert on average).

None of these ran out of memory. Before the changes recorded under Caches
and Attention, the same 256K prompt ran at 213 tok/s. The model file fills
most of the RAM, so the first run after another model reads experts from the
SSD and is slower (623 instead of 930 tok/s at 64K).

CUDA builds share the source. They have not run on NVIDIA hardware; they
run on the reference card through ZLUDA (v7-preview.25), which takes CUDA
programs to HIP, and every test passes there. How:
- ZLUDA ran CUDA 12.9's runtime; with 13.5's, `cudaGetDeviceCount` crashed.
  NVIDIA's redistributable archives (`cuda_nvcc`, `cuda_cudart`,
  `cuda_cccl`) unpacked into one directory need no installer.
- nvcc 12.9 refuses host compilers newer than gcc 14 or clang 19; a
  conda-forge gcc 14 served (`NVCC_APPEND_FLAGS="-ccbin .../g++"`).
- `CUDA_PATH=<that directory> ERTLM_CUDA_ARCH=sm_86 cargo build --features
  cuda`, run with `LD_LIBRARY_PATH=<zluda>:<cuda>/lib`. ZLUDA compiles the
  PTX (sm_86 also embeds compute_86 PTX); it cannot run NVIDIA machine code.
- Two faults that only CUDA builds have came to light: `delta_chunk_kernel`
  declared 61 KB of shared memory, past the 48 KB CUDA allows statically
  (HIP allows 64), and is now dynamic shared memory with the attribute
  raised; two static helpers declared with C++ linkage were defined inside
  the C interface's block, which gcc (nvcc's host compiler) refuses and
  clang accepted.
- The Q8_0 products (dense, and the experts' tiled kernels) have a CUDA
  form of `mmq_tile` on the int8 matrix instructions (`mma.sync`
  m16n8k32, compute capability 8.0 and later; `c->mma`), with the RDNA 4
  form's tile, shared-memory layout, loading code and scaling. ZLUDA
  translates that instruction, so the tests check it on the reference
  card. Whether experts take the tiled kernels is asked per type
  (`ertlm_gpu_tiled_experts`): on CUDA only Q8_0 has them.
- The f16 products of many tokens (`mmh_gemm_kernel`, other weight types
  than Q8_0) have a CUDA form on `mma.sync` m16n8k16 with the same tile,
  loading and scaling: Qwen3.6 27B Q4_K_M through ZLUDA, 2048-token
  prompt 79 to 174 tok/s.
- List-mode attention (sparse selections, 2 tokens per block when a
  token's heads fill 16 rows) has a CUDA form,
  `mma_list_attention_kernel` (m16n8k16: the scores' result fragments are
  P's first-operand fragments as they are; keys and values through shared
  memory): Qwen4 35B through ZLUDA, 32K prompt 979 to 1021 tok/s. The test
  of paged attention now also runs 8 query heads per key head, the case
  list mode takes per row group (on HIP and CUDA), which it did not cover
  before. The indexer's split-f16 scores have a CUDA form too,
  `mma_index_scores_kernel` (m16n8k16; the same tiles, halves and order of
  the three products as on gfx12): with it and the hyper-connection norm
  fused into the combine, Qwen4 35B through ZLUDA, 8K prompt 1077 tok/s,
  32K 1127 (from 1021). The 16-token kernel's dense mode (positions in
  order, the selection covering every block, as up to 2048 positions) runs
  on CUDA through the same `mma_list_attention_kernel` without a list, 16
  rows a block instead of 128 (a CUDA kernel of 128 rows was not written):
  2K prompt 828 to 972 tok/s, 8K 1053, 32K 1123.
- Speeds through ZLUDA (not those of NVIDIA hardware): Qwen3.5 0.8B Q8_0,
  512-token prompt 947 tok/s with the plain kernels, 1322 with the int8
  ones, generation 208 (HIP: 4439 and 191); Qwen4 35B, 2048-token prompt
  263, then 698 with the dense int8 products and 828 with the experts'
  too, generation 35 (HIP: 1482 and 43).
- One run of the whole test suite through ZLUDA ended with a segmentation
  fault in the Qwen4 tests; eight runs since (three of the whole suite,
  five of those tests) passed. Not explained.
- A build for an architecture without the matrix instructions
  (`ERTLM_CUDA_ARCH=sm_75`) run on the same card, which reports a
  capability of 8 or more through ZLUDA: the probe of `ertlm_gpu_create`
  turns the matrix kernels off and every kernel test passes. Before the
  probe, 7 of the 17 kernel tests failed there with wrong results (dense
  products, the hyper-connection mix, routed experts, paged attention and
  the indexer): the launched kernels had no bodies.
- The setup, for the next time it is needed (2026-12-23: nvcc 12.9.86
  from `redistrib_12.9.1.json`, ZLUDA v7-preview.25, conda-forge
  `gxx_linux-64` 14): unpack the three archives over one directory, then
  `CUDA_PATH=<dir> NVCC_APPEND_FLAGS="-ccbin <gcc14>/bin/x86_64-conda-linux-gnu-g++"
  ERTLM_CUDA_ARCH=sm_86 cargo test --features ertlm/cuda`, with
  `LD_LIBRARY_PATH=<zluda>:<dir>/lib` for running.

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

Passes of 8192 prompt tokens instead of 4096 now fit in the default
reserve: a 16K prompt ran at 1659 against 1527 tok/s, but a 64K one at
1367 against 1561, so the default stays 4096.

The chunked delta rule (`delta_chunk_kernel`, 12% of an 8K prompt's GPU
time, 1 TFLOPS) is bound by its serial path from chunk to chunk, one block
per value head (32 blocks): splitting each head's state columns between
blocks (each recomputing the chunk's small matrices) took it from 506 to
1394 ms; computing the parts that do not depend on the state for all
chunks at once beforehand (as the chunked gated delta rule of the
flash-linear-attention kernels does) to 494. What remains serial is the
state's products (K S, Q S, the update), as scalar multiply-adds over
shared memory. `delta_chunk_wmma_kernel` (gfx12, 128 x 128 heads) puts them
on the matrix cores: each of 8 waves holds 16 columns of the state in the
matrix result's layout, which on gfx12 is also the second operand's, so
K S, Q S, d = tb (V - exp(g) K S), o = exp(g) Q S + p d and the update
are all products within a wave, each with split f16 operands (three
products, close to f32, as the state carries its rounding from chunk to
chunk). 506 to 252 ms on an 8K prompt, 4.06 to 2.03 s on a 64K one; the
test against the token-by-token kernel holds.

That saving shows in the GPU's time (64K: 39.0 s of kernels before the
2-token attention and this, 32.4 s after) more than in the prompts' (64K:
1761 to about 1755 tok/s, 37.3 s): the GPU waits about 5 s of them. Not
for the experts' copies (copying the next layer's ahead also for passes of
4096 tokens, with its memory always there: 8K 1976 to 2000 tok/s, 64K 1912
to 1856, so `AHEAD_TOKENS` stays 2304), and the
host's work after each layer's routing wait is about 1.6 ms (routes 1.1 to
1.7 ms for 4096 tokens, the rest 0.4), about 1 s in all. rocprofv3's trace
inflates every wait for the host (9.5 ms per layer at 64K under it), so
it cannot tell where the rest goes. HIP's own log (`AMD_LOG_LEVEL=3`)
could: a 64K prompt made 4945 `hipMalloc` and 4945 `hipFree` calls. The C
side keeps freed temporaries for reuse up to `CACHE_BYTES`, at that time
256 MiB, which a 4096-token pass's temporaries of tens of megabytes each
outgrew:
they were freed and allocated again in every layer, and a free waits for
the device while the host queues nothing. With 1 GiB (4 GiB measured the
same): 4K 1938 to 2076 tok/s, 8K 1837 to 1977, 64K 1755 to 1913, 256K
1357 to 1525; 2K unchanged (bound by copying the experts over the bus). At
2K, leaving the experts the GPU does not hold to the cost-based share
between the CPU and copies (no copy ahead below 4096 tokens) took 1482 to
460 tok/s; a context of 4096 (less key/value room set aside, more
experts in VRAM) 1489 to 1522; a reserve of 1.5 GiB 1033 (the pass's
temporaries then push the experts' copies out).

Dense prompt attention (`wmma_attention_kernel` without a mask, below the
sparse selection's lengths) is 13% of an 8K prompt's GPU time at about 1
TFLOPS: its thread trace shows barrier waits 29%, waits for global reads
34%, for shared memory 12%, the matrix instructions 2.4%. Reading the next
tile into registers while a tile computes, with barriers that order shared
memory only, took it from 521 to 505 ms: a tile of 16 keys gives each wave
16 matrix instructions between barriers, plus the exchange of the two
waves' partial scores and the values' transposition into shared memory
one f16 at a time. A kernel with more keys per tile (as flash-attention
kernels take 64 or more) is what it needs. (Below about 4 times the
selection's positions, Qwen4's attention is this kernel with the
selection's mask, skipping the tiles no token of the block selected: at
8K, with 2048 of 8192 positions selected per token, most of them.)
- A first such kernel, set aside: 32 keys per step, two waves per row
  group (each with all 256 query dimensions and half of the outputs', so
  no partial scores to exchange; all of the outputs did not fit the 256
  registers), keys and transposed values in shared memory, P through
  shared memory into the first operand's layout. It was slower: 1182 ms
  against 514 on an 8K prompt without skipping, 1607 with the same
  skipping as the kernel above (whose check, per 32 positions for the
  rows' 8 tokens, cost more than it saved). Its registers were at the
  limit (256, some spilled), and the values' transposition and P's trip
  through shared memory are per element.

With the attention of 2 tokens per block (above), an 8-bit key/value
cache: 128K 1677 against 1641 tok/s, 256K 1531 against 1357, generation
8 to 12% faster.

An 8-bit key/value cache (`--kv-cache q8`) on the same model: at 64K no
faster (1575 against 1561 tok/s, generation 44 against 45), at 256K 4%
faster (1298 against 1243) and generation 12% faster (47.0 against 42.1):
attention there reads its keys and values at about 123 GB/s, from memory
rather than the caches. The default stays f16, which keeps the keys and
values as the model computes them; q8 is the user's choice of speed over
that.

#### Keeping short expert jobs consistent across the host and GPU

An expert can switch between a cache slot, a streamed copy and host
memory on successive calls. For short Q8_0 products of whole blocks,
in groups of 16 output rows, the GPU assigns eight lanes to a row.
It follows the AVX2 reduction and x86 activation polynomial. Each product
in the polynomial rounds before the next addition, including on HIP.
The gate, up and down projections remain in router order when the
CPU contributes only some rows. One upload contains the weights, a
one-based index for each host result and the host rows. Zero denotes a
device row. The additional staging is limited to a quarter of the stream
budget and at most 64 MiB. Larger batches retain the per-token host sum.

With matrix cores and AVX2, up to eight short misses of at most four
tokens each can run directly on the CPU. For longer jobs beyond the
short kernel or compacted floating-point weights, pinned copies that
fit a stream slot use the GPU representation. This removes two sources
of cache-dependent variation. Different weight representations, fallback
paths, architectures and long tiled products can still round differently.

#### Earlier measurements of expert placement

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

Where the int8 product kernel waits (ATT thread trace of mmq_gemm_kernel,
12288 x 2048 by 4096 tokens): 57% of its cycles in waits for memory reads,
22% at barriers, the matrix instructions under 2%. Dropping the scales'
multiplications (wrong results, to time them) made it slower (5.04 to
6.87 ms): the conversions and scales are not what bounds it. The weights
read ahead were waited for as soon as they were read, to join the block's
unaligned words (v_alignbit) inside a branch around a conditional read;
reading the raw words without a branch (blocks outside the matrix read
from a valid one and zeroed) and joining them when stored moved the wait
to the widening of the 16-bit scale and tail reads, at the same speed
(5.07 ms). Reading those as 32-bit words would read 2 bytes past a
matrix's last block, so it was left there.

Blocks of 128 tokens for the dense int8 products of at least 1024 rows
(mmq_gemm_kernel; 64 before, and still for fewer rows and for the
experts' tiles): llama.cpp's int8 kernel, built for gfx1200, ran 4096 x
14336 by 512 tokens at 46 TFLOPS against this kernel's 33.5 in blocks of
64, and its blocks take up to 128 tokens. In blocks of 128: 12288 x 2048
by 4096 tokens 5.04 to 4.55 ms, 8192 x 2048 3.43 to 3.10, 2048 x 4096
1.99 to 1.77, 4096 x 2048 1.85 to 1.66, 4096 x 14336 by 512 1.80 to 1.57;
260 x 8192 1.26 to 1.63 (three row tiles and half the token blocks leave
the GPU idle), hence 64 for fewer rows. Prompts: 8K 2045 to 2065 tok/s,
32K 2283 to 2342, 64K 2232 to 2290, 256K 1815 to 1850. (Measured with
the page cache settled: with the 58 GiB model in 64 GiB of RAM, a build
beforehand left kswapd re-reading it, and runs varied from 1599 to 2063 at
8K.) A long pass waits for the expert copies only when it must give memory
up: waiting at every layer's start made 8K 1985.

The experts' tiles in 128 tokens too (set aside): the experts' example
(256 Q8_0 experts of 2048 -> 512, top 8) at 4096 tokens 9.31 to 10.56
ms, at 16384 35.8 to 34.5 (22 to 24 TFLOPS either way, half the dense
products'): an expert of a pass has a few hundred tokens, and the larger
tiles are mostly empty.

The experts' int8 kernels read ahead (set aside): a thread trace of
mmq_moe_gate_up_kernel put 57% of its time in waits for memory reads and
11% at barriers; reading the next step ahead (AHEAD) left the example at
9.20 ms for gate and up (from 9.31) and 9.19 with the down products too,
16384 tokens 36.2 and 34.6 (from 35.8): no clear gain. (Gate and up read
ahead since the rework below, where it gained 3%.)

Two sets of the int8 kernel's shared memory used in turn (one barrier a
step instead of two; set aside): 12288 x 2048 by 4096 tokens 5.04 to 5.46
ms, 4096 x 2048 1.85 to 2.01 (twice the shared memory, fewer blocks on a
compute unit).

The int8 products' launch order (set aside): with the token tiles first
(each row tile's weights reused by consecutive blocks, the activations
read again per row tile) instead of the row tiles first, 12288 x 2048 by
4096 tokens went from 5.04 to 6.71 ms, 260 x 8192 from 1.26 to 1.76 ms
(weights cold, a new copy each call). The f16 path (mmh_gemm_kernel with
its per-call conversion) ran the same shapes at 18.7 to 21.8 TFLOPS,
against 35 to 41 for the int8 kernel.

The experts' int8 kernels, reworked. A 16384-token prompt spent 1.9 s of
its 8.4 in mmq_moe_gate_up_kernel and mmq_moe_down_kernel, and the down
products, half the gate and up products' work, took the longer (about 5
TFLOPS in the model). Thread traces put 80% of the down kernel's time in
waits for memory reads and at barriers, the matrix instructions at 2%.
Four changes, measured on the experts' example (256 Q8_0 experts of 2048
-> 512, top 8; at 16384 tokens gate and up 15.3 ms, down 18.65 before):
- The results go to `store` through shared memory, 16 tokens at a time
  (MMQShared: the bytes of the steps' weights and activations, free after
  the last step, so no more shared memory): each wave used to store one
  value per thread, 32 tokens' rows apart, a cache line per thread; now
  neighbouring threads store neighbouring rows of one token. Down 18.65
  to 13.73 ms; every mmq_tile kernel stores this way (dense 12288 x 2048
  by 4096 4.55 to 4.48 ms).
- The down products read their weights a whole Q8_0 block per item, as
  the others do: 13.73 to 12.74 ms. (Runs of 8 values had measured faster
  while the stores were scattered.)
- The experts' grids put the row tiles first: the blocks of one tile of
  tokens run together and read its activations from the cache, where
  each row tile's blocks read them from memory again (16 times for the
  down products' 2048 rows). Down 12.74 to 8.79 ms, gate and up
  unchanged. (The dense products keep the token tiles second; see the
  launch order below: there, each row tile's weights are the larger
  input.) The tiles are taken in turn along the grid's second dimension,
  so a list longer than GRID_Y_MAX still runs whole.
- The compiler is held to registers that leave room for 8 waves a SIMD
  for gate and up, 12 for down (MMQ_WAVES; AMD only): left to itself it
  took 240 and 142 registers, 6 and 10 waves, and needed 126 and 95 with
  nothing spilled. Gate and up 15.2 to 13.4 ms, down 8.94 to 7.99. Gate
  and up then read the next step ahead (AHEAD): 13.4 to 13.0 ms.
In all, 16384 tokens 35.6 to 22.9 ms (23 to 36 TFLOPS), 4096 9.24 to
6.8, 2048 5.79 to 4.61, 1024 4.31 to 3.95. In the model, the two kernels
took 1.15 s of a 16384-token prompt instead of 1.9, and prompts (page
cache settled) ran at 8K 2223 tok/s (from 2065), 32K 2533 (from 2342),
64K 2455 (from 2290); generation unchanged (2K, 200 tokens: 57.4). The
README's table, measured again afterwards (one run each, prompt / 200
tokens): 2K 1483 / 57, 8K 2225 / 59, 32K 2518 / 55, 64K 2460 / 41, 128K
2045 / 45, 256K 1959 / 36, 1M (q8) 1021 / 15.5 over 64 tokens. The
generation figures at 64K and 1M lie within the spread seen before these
changes (1M 15.9 to 18.0), which touched only the prompts' kernels.
Tried with these and set aside:
- Steps of 128 columns for gate and up (twice the shared memory, fewer
  blocks at once): 13.4 to 18.0 ms.
- Reading ahead in the down products: no change (8.02 against 7.99 ms).
- The same register bound for the dense products (10 and 14 waves): they
  spilled, and 12288 x 2048 by 4096 went from 4.48 to 6.15 ms.
- The hyper-connection mix (mmq_up_mix_kernel with 4 streams) is held to
  4 waves by its 50 KB of shared memory, not by registers: left as is.

Long prompt passes with memory the experts give up. Passes longer than
4096 tokens ran faster on Qwen4 35B (with a reserve large enough for
them: 8192 tokens and 4 GiB, 16384 and 6.5 GiB: 8K 2272 and 2270 tok/s,
32K 2252 and 2368, 64K 2217 and 2282, against 1997, 2069, 2010 in passes
of 4096), as each expert copied to the GPU serves more tokens, but a
reserve that large stays reserved while the answer is generated (fewer
experts on the GPU: 60 to 55 tok/s at 8K with 6.5 GiB, 36 with 11). So
placement leaves room for passes of 4096 (GPUBackend::PLACED_PASS_TOKENS)
and longer passes take the rest from the experts while they run:
- A layer's expert slots are cut from a few blocks of their own
  (ExpertCache; four a layer), not from the weights' arena, so that a
  block can be freed whole. An allocation that does not fit calls a
  reclaimer (GPU::set_reclaim), which gives up blocks, one from each
  layer in turn, the least used layers first (GPUExperts::give_up), plus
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
  blocks came back and generation stayed at 52 tok/s instead of 59), and
  fill all its slots at once (the counts choose the experts) rather than a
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

Compared with Strata through the same OpenAI-compatible API on the same
machine (Strata 0.1.83 with the user's preset for this file: int8 cache,
32768 cache positions in VRAM, a 512 MiB reserve, three guessed tokens;
ErtLM with `--kv-cache q8 --gpu-kv-positions 32768` and its defaults
otherwise; a 43-token request for a long essay, 512 tokens at temperature
0, then 14.6K and 60K-token summaries):
- Strata: essay 48.0 and 51.9 tok/s; prompts 2506 and 2650 tok/s, then
  37 and 42 tok/s for the short answers.
- ErtLM: essay 41.8 to 48.1; prompts 1986 to 2118 and 2150 to 2177; then
  31 to 35. With ErtLM's default cache (f16, all 256K positions planned in
  VRAM) the essay ran at 35 to 39, the experts having less room.
- The short answers after a long prompt ran at 18 to 20 tok/s while a
  given-up block came back one per call; taking every block back at the
  first call of the answer and filling its slots at once made it 27 to
  35. Then a long prompt right after such an answer found the layers busy
  with those copies and could not take their memory (out of memory with a
  1.5 GiB reserve): a long pass now waits for the copies asked for
  (finish_moves, at most 10 s) before giving memory up.
- Guessing more tokens with a probability gate (stop guessing at a guess
  the prediction block gives less than 0.5, as Strata's `--spec-min-p`;
  set aside): the essay at 42.9 to 46.9 tok/s with one guess, 39.3 to 44.9
  with two, 37.8 to 41.9 with three. Each guess reads the output matrix
  (540 MB) once, so a second guess costs about as much as it saves even
  when it is kept. Over 600 tokens
at 64K, generation ran at 56.3 tok/s against 59.1 with passes of 4096
(the experts come back as the answer goes), and prompt and answer
together took 40.4 s against 42.6.

hipBLASLt on bf16 weights kept as they are (`--gpu-full-weights`, set
aside): with the weights cold (a new copy each call, as in a pass over 41
layers) and the activations rounded to bf16, 12288 x 2048 by 4096 tokens
took 4.20 ms against the int8 kernel's 5.04, but 2048 x 4096 2.69 against
1.99, 260 x 8192 1.72 against 1.26, 8192 x 256 0.85 against 0.82 (twice
the bytes of Q8_0 to read; the 57 to 64 TFLOPS below were measured on one
matrix the caches held). Prompts with it: 826, 1611, 1822 tok/s at 2K,
8K, 64K, against 1500, 2003, 2015 with the default Q8_0 weights (the
bf16 weights also leave less room for experts).

hipBLASLt for the dense products (set aside): on the reference card
(ROCm 7.2's hipBLASLt, f16 or bf16 operands, f32 sums) Qwen4 35B's dense
shapes by 4096 tokens ran at 57 to 64 TFLOPS against the int8 kernel's 33
to 41, and 28 to 30 against 14 to 18 on the narrow ones (260 x 8192, 8192 x
256); its per-row alpha (a vector on the device) works on gfx1200 at the
same speed. Used as Strata does, each weight decoded into f16 rows (a power
of 2 per row) right before its product and the activations into f16 (one
power of 2, from their largest magnitude), it lost: 12288 x 2048 took 4.5
ms against 5.0 for the int8 kernel and 3.6 for hipBLASLt alone, 260 x 8192
2.17 against 1.27 (reading 4096 x 8192 f32 activations twice, for their
largest value and to convert them, writing them as f16), and prompts went
from 1480 to 837 tok/s at 2K and 2094 to 1612 at 8K. The operands would
have to be f16 already (the activations made so by the kernel that writes
them, the weights kept as f16, twice Q8_0's memory) for its speed to show.

Dense f32 projections stay in f32. A half conversion of two similar
scores can change which routes or sparse blocks are selected. The
DeepSeek 4.1 regression fixture covers that effect over 140 tokens.

Products of many tokens for weight types other than Q8_0 and f32 (`mmh_gemm_kernel`):
- Before, they ran on `wmma_tile`, which decodes each tile's weights to f16
  in shared memory, once per tile of 64 tokens (32 times for 2048 tokens),
  and converts the activations to f16 there. Qwen3.6 27B's Q4_K/Q5_K/Q6_K
  products ran at about 12 TFLOPS, and f16 weights at 15 (4096 x 2048 by
  4096 tokens).
- The general path decodes the weights and activations once per call
  into temporary f16 rows (`half_rows_kernel`), each row
  divided by a power of 2 that brings its largest magnitude into
  [2^13, 2^14): no value overflows f16, and large and small rows alike keep
  f16's precision (the scale is multiplied back into the f32 result).
  Scaling only rows above 2^14 was the first version: a test with
  activations of 1e-6 found it 120% off (f16 subnormals), now within 1e-3.
  A row below about 2^-114 would need a factor past f32's range; it is
  scaled as far as f32 goes (`half_exponent`).
- On RDNA 4, Q4_K, Q5_K and Q6_K use just the scales from this first
  pass over weights. Starting at 16 tokens the product kernel expands
  eight codes at a time directly into its shared tile, reusing the
  activation rows. A 17408 by 5120 projection saves 170 MiB of
  temporary f16 storage. The tile spans 32 or 64 tokens for shorter
  prompts and usually 128 after that. Whole 256-token tiles amortize the unpacking
  across more values on Q4_K and long Q6_K batches.
- On CUDA the packed K-quant path uses 64-token tiles for short
  prompts. From 96 tokens a warp can compute a 64 by 32 output tile
  using prearranged m16n8k16 fragments. The input interleaves pairs of
  columns eight apart. Each weight band needs at most 192 MiB before
  allocator rounding. Each product consumes the band on the same stream
  before the next one reuses its space. A failed allocation selects the
  direct packed product before launching any kernel. A runtime probe
  checks the compiled matrix instructions on both backends before
  enabling split rows.
- Each immutable K-quant matrix can keep its row scales in the remaining
  space of a persistent device allocation. This also works when each
  prompt copies the same trailing rows from the host. The first successful
  packed call initializes the scales on the compute stream. Subsequent
  calls read them on that stream, skipping the weight scan. A mutex
  serializes the host decision and enqueue, including the first use from
  different threads. Without room in the arena, the scale pass still
  works with temporary storage. Both CUDA layouts share the same scales.
  The cache never allocates a new slab.
- The general path starts at 256 tokens on RDNA 4 and at 64 with the
  compiled SM80 instructions. An out-of-memory result on either
  temporary selects a smaller kernel. Other errors are reported.
  Each step reads 64 columns on HIP (32 for the largest Q4_K tile)
  and 16 on CUDA. Blocks visit the token tiles of four adjacent weight
  tiles before moving on so that most of those reads reuse cache lines.
  A shorter final group has its actual width. The order of additions
  within each result stays the same.
- `wmma_tile` converted the activations to f16 without any scale (values
  past 65504 infinite, tiny ones in f16's subnormals). The dense products
  now compute each row's power of 2 first (`row_scale_kernel`) and apply it
  as they convert. The experts' kernels of other types than Q8_0 still
  convert unscaled.
- When the temporary memory for the f16 weights cannot be had, the product
  takes `wmma_tile`, which needs none.
- The general tile is 128 rows by 128 tokens (f16 weights are twice Q8_0's bytes,
  read once per tile of tokens): 4096 x 2048 by 4096 tokens took 2.99 ms
  of the product kernel with tiles of 64 tokens, about 2.05 with 128 (29
  TFLOPS with the conversions, 25 to 29 on the 27B's shapes); 256 gained
  nothing more. 27B prompts: 199.5 to 283 tok/s.
- Untiled Q8_0 stays on the int8 kernel (38 TFLOPS on the same shape).

Pinned host memory (`GPU::register`): matrices and experts that share a page
at their ends each pin it. HIP reported success for a range that shares
pages with one pinned already, then unpinned the shared pages with the
first, after which copies from the second failed ("invalid argument"; seen
when a test pinned every matrix of a small model). So the GPU keeps the
ranges it pinned with a count of the registrations using each: a
registration pins only the pages no other one has, pages are unpinned with
their last user, and a copy from a registration is split where its source
crosses from one pinned range to the next (HIP refused a source spanning
two). Dropping a registration still waits for the copies from it. Refusing
overlapping ranges instead (the first fix) left the experts' tensors, which
meet at shared pages, without their pinned memory.

Profiling the matrix kernels' instructions: hardware counters other than
waves and busy cycles read 0 on RDNA 4 with rocprofv3 (a known limitation
of the current ROCm releases, not a privilege one). Its thread trace works
without root: `rocprofv3 --att --att-library-path DIR` with DIR holding
`librocprof-trace-decoder.so` (TheRock's `_rocm_sdk_core/lib` ships it
versioned only, so a link of that name is needed; without it rocprofv3
aborts with "Error loading decoder: 37" and then hangs in its signal
handler, so run it under `timeout -k`). It gives every instruction's issue
time and stall cycles per wave. `mmq_gemm_kernel` (4096 x 2048 by 4096):
barrier waits 21%, waits for global reads 21%, for shared memory 18%, the
matrix instructions themselves 3%. Tried on that evidence, all no faster
and reverted:
- Steps of 128 columns instead of 64 (half the barriers): 1.78 to 1.76 ms,
  experts 5.77 to 5.66 ms (within noise for the dense products).
- Decoding each Q8_0 block only when stored to shared memory, after the
  step's computation (the funnel shift on a value just read made the code
  wait for the read there): the read words held as an array went to
  scratch memory (2.8 ms); held as vectors, 1.80 ms.
- Barriers that order only shared memory (`__syncthreads` also waits for
  global reads, which ends reading ahead): no change, because the prefetched
  values are copied between registers at the loop's back edge, which waits
  for them anyway.
- Reading the rows past the last in place of a branch: 1.78 ms, experts
  6.07 ms (more reads).
- Tiles of 256 rows (64 per wave, 154 registers, none spilled): 2.53 ms.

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
- The host stays at most two calls ahead (`MOE_AHEAD`; 3 and 4 measured
  the same).
Qwen4 35B (tok/s, before against after): 2K 1482 / 1480, 4K 2076 / 2173, 8K
1977 / 2094, 16K 2070 / 2090, 64K 1913 / 2007, 256K 1525 / 1599. 2K stays
bound by the copies (a pass copies every expert the GPU does not hold,
about 22 GB, at about 25 GB/s). Generation through `ertlm bench` at 64K
measured 39 tok/s after against 45 earlier; neither the ring's slots nor
the C side's temporaries cache changed it, and its speed follows what the
greedy output repeats (above), so it is not settled whether this is a
change. Tests: routes against the rule computed in f64, and experts
through lists made on the GPU against the same routes through host lists,
bit for bit.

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
- Two fusions spare the GPU passes over the streams (4 x 2048 f32 a token):
  the addition of a block's output and the RMS norm of the mix after it
  are one pass (`hyper_combine_norm`), within a layer and from one layer to
  the next unless an n-gram embedding changes the residual between; and the
  mix's up product (8192 rows of 256) is made with the mix
  (`hyper_up_mix`): its four streams' row blocks are four matrices of one
  `mmq_tile`, whose store has every stream of a (token, value), so the
  gate (32 KiB a token) is never written and read back. Measured on Qwen4
  35B (prompt tok/s at 2K, 8K, 64K): 1494, 1941, 1966 before; 1507, 1967,
  1984 with the norm fused within a layer; 1508, 1976, 1990 across layers
  too; 1503, 1997, 2019 with the up product. CUDA mixes two streams so
  (four take 50.6 KB of static shared memory, past its 48 KB) and others
  as before. Short Q8_0 rows (at most 512 values, as the mix's down
  product's 256 rows of 8192 are not but its up product's 8192 of 256 are)
  for a few tokens take `matvec_q8_short_kernel`: 8192 x 256 by 2 tokens
  went from 25.2 to 22.4 us.
- QSA attention groups positions in blocks of `compress_ratios[layer]` (4).
  A block's key is the mean of its members' raw indexer keys, normalized and
  rotated to the block's first position; each token keeps the
  `indexer.top_k / block` blocks with the best `sum_h relu(q_h · k)` and its own
  incomplete block. A token that keeps every visible block attends to every
  earlier position, which is the case up to `indexer.top_k` positions (2048);
  `select_blocks` then returns no selection and the attention is the dense
  one. The selection runs on the host on both backends: a block key is 128
  values per 4 positions, and the scores are a small part of the attention.
  Ties are broken towards earlier blocks (llama.cpp leaves the order to
  `ggml_top_k`; ties of f32 sums are rare).
- The n-gram embedding (`ple.*`) hashes the last `ngram_size` tokens of the
  sequence (`crate::ngram`), so a sequence keeps its last tokens; the table
  (20 GB at Q8_0 for Qwen4 35B) stays memory-mapped and only the rows of the
  new tokens are decoded. Its depthwise convolution is dilated by the n-gram
  size and keeps `(conv_kernel - 1) * ngram_size` rows of history.
- The multi-token-prediction block (the last of `block_count`) is not loaded.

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
- Attention (`crate::latent`) keeps the keys of the last `sliding_window`
  positions, and for layers with a compression ratio one compressed key per
  complete block. Block `b` is positions `b*r .. (b+1)*r`, visible from its
  last position on, rotated to position `b*r`; at `r = 4` it reads the first
  half of the previous block's projections too (the first block has none),
  at `r = 128` only its own. The score projections get a learnt bias per
  place in the block (`ape`), also in the saved rows. At `r = 4` the indexer
  keeps `indexer.top_k` blocks by `sum_h w_h * relu(q_h · k)` (the weights can
  be negative). Keys are kept in f16, as llama.cpp's caches keep them.
  The state and the attention run on the host on both backends for now; the
  GPU reads the queries and projections back. This is simple and correct;
  GPU kernels for it are the next step for speed.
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
Speed there: 1.6 tokens/s of prompt and 0.5 of generation, the attention on
the host and most experts read from the SSD.

### `deepseek41` (DeepSeek V4.1)

The reference is llama.cpp's `src/models/deepseek41.cpp`. It shares
DeepSeek V4's metadata reading (`DeepSeek4Config::read`) and mHC, and
differs where the module documentation says. Easy to get wrong:

- The hyper-connections lag: a sublayer reads the streams with the previous
  sublayer's `pre` (the first attention reads stream 0; the head, which has
  no projection of its own, the last feed-forward's `pre`), while `post` and
  `comb` are the sublayer's own.
- A compressed row is `[key | index key]`: the index key is projected from the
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

The compressed rows, choices, Engram and attention run on the host on both
backends (the GPU reads its inputs back), like DeepSeek V4's.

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

`Yarn::read` reads `<arch>.rope.scaling.*` as llama.cpp does, and every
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
  rotation, `ertlm_gpu_heads` and the GPU indexer keys. The inverse rotation
  divides by it.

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

`JinjaFormat` checks the 4 MiB source limit before parsing and gives
each render 4,194,304 units of [MiniJinja fuel](https://github.com/mitsuhiko/minijinja/blob/3.1.0/minijinja/src/environment.rs#L547).
The custom `tojson` filter charges for items and string bytes as it
iterates, ignores iterator capacity hints, and bounds its own output
before returning to the VM. The JSON conversion and message escaping
allow up to 128 levels below the root. A bounded writer caps the final
render at 64 MiB before placeholder decoding, and splitting that text
into segments has its own limit of 1,048,576. A failed render discards
its partial output. These budgets cover the render and selected
intermediate values. They do not bound all allocations in dependencies
or provide isolation for untrusted templates.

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
  JSON object is whole. Text that may still become a tag is held back; the white
  space held back before a possible tool call, and the newlines before a
  possible end of reasoning, are not read again with each new piece (a
  model that wrote only white space cost time with the square of it: 27 s
  for 80,000 pieces of 16 spaces), and what follows a tag is not copied
  at each tag (one piece of 4 MB of tags took 51 s).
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
The writer still refuses a tensor without dimensions. The loaders refuse
empty matrices and vectors, so a zero-sized tensor never reaches a kernel.
A file that is one shard of a split (by its `split.count`) under a name
that is not a shard's is refused unless opened alone (`--single-file`):
loaded as a whole model, most of its tensors would be missing with errors
that do not say why. Errors from reading a file name the file.

### Caches

A `Sequence` holds, per attention layer, keys and values (f16, or q8 on a GPU); per Gated
DeltaNet layer, the convolution history and recurrent state in f32; and
whatever else its architecture keeps (indexer keys, compressed rows, a
window, recent tokens for n-gram hashes).

`Sequence::snapshot` copies a sequence: a checkpoint to continue from later.
Key/value caches are in pages of 256 positions behind `Arc`s, on the CPU and
on a GPU alike. A copy shares the pages, and a shared page is copied only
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

On a GPU (`ertlm_gpu::PagedKV`) the pages come from a `PagePool` per page
size, which allocates 32 MiB chunks and keeps freed pages for reuse.
- A chunk goes to device memory while more than the floor stays free
  (`--gpu-kv-floor`, 1.5 GiB by default, for work buffers). After that it
  goes to pinned host memory, which the attention kernels read across the
  bus.
- A context the GPU cannot hold therefore gets slower rather than failing.
  The reference machine reads pinned memory at about 26 GB/s against
  318 GB/s from device memory (measured with a zero-copy kernel), so this
  is a fallback, not a plan.
- Weights must not take the room first. Before loading weights, an
  architecture names the widths of its caches (`Backend::plan_kv_cache`).
  The GPU then leaves room for the cache of `GPUOptions::kv_positions`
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
  again only when a page changes.
- `--kv-cache q8` stores keys and values as int8 with an f16 scale per 32
  values (ggml's Q8_0 rounding), about half the bytes. Strata keeps int8 by
  default with a scale per 64 values. Here f16 stays the default: q8 changes
  the output, and only long contexts need it.

Qwen4's block selection runs on the GPU too (`PagedIndexer`):
- Block keys (the mean of a block's keys, normalized and rotated) live in
  pages of 1024 blocks.
- Scores are `sum_h relu(q_h . k_b)`, and the top blocks are found by a
  four-pass radix select.
  - The scores are a tiled f32 product: 64 query rows (64 / heads tokens)
    by 64 block keys per block of threads, 4 x 4 per thread.
  - The first version took a warp per block key and reduced every dot
    product across the lanes: 60 ms per 2048 tokens at a 64K context, now
    16 ms.
  - f16 matrix cores were set aside: the selection compares scores, and
    near ties would flip. Ties go to the earlier block, as on the host, and
  the selection is listed in ascending order.
- Doing this on the host cost 21% of an 8K prefill (copying keys and scores
  across the bus). On the GPU, Qwen4 35B prompts at 8K went from 750 to
  913 tok/s, and decoding at 8K from 28 to 44 tok/s.
- Long prompts: a token's scores cover every visible block (blocks of 4,
  so 65536 at 256K), and a prompt's selection grows with the square of its
  length. At 256K (f16 cache) the scores took 13.0 s of 127 s of kernels
  and the selection 7.8 s, against 0.80 and 0.49 s at 64K. Since then:
  - The selection (`index_top_kernel`) reads a row once where it can. A
    row of at most 2048 blocks goes to shared memory whole; a longer one is
    sampled first (runs of 32 blocks, one in 1024 or more: a thirty-second
    of the reads; Strata's prompt selection samples too), the sample's key
    at twice the top's expected rank becomes a floor, and the blocks at or
    above it go to shared memory in order. If at least `top` blocks reach
    the floor, every kept block is among them; else, or if more than 2048
    reach it (all scores equal, say), the selection runs on the whole row
    as before. The kept blocks are the same either way. Each radix pass
    finds its digit by a scan of the 256 counts, where one thread used to
    walk them. 64K: 486 to 289 ms (424 with the scan alone; the first
    version, 4096 candidates and the walking thread, 738: twice the shared
    memory left fewer blocks on a compute unit).
  - The scores (`wmma_index_scores_kernel`, keys of up to 128 dimensions)
    take 8 key tiles a block, each wave's queries read and split once into
    registers, and each step's keys read while the step before computes: a
    thread trace of one key tile a block showed most of the time in reads
    and in starting blocks. 64K: 798 to 564 ms (16 key tiles: no better).
    CUDA's `mma_index_scores_kernel` is unchanged.
  - With both, 256K prompts went from 1959 to 2084 tok/s (f16 cache), and
    from 2131 to 2269 with `--kv-cache q8 --gpu-kv-positions 32768`
    (Strata's settings; Strata 2431).
  - The list-mode attention (`wmma_list_attention_kernel`) is the largest
    kernel of long prompts (27 s at 256K): a thread trace put 65% of its
    time in waits for reads, the matrix instructions at 1%. Its speed
    follows the cache's bytes: the attention example (16/2 heads of 256,
    2048 tokens after 256K positions, 512 blocks of 4) runs in 28.0 ms
    with f16 and 15.9 with q8. Set aside: the list and each entry's
    selection bits staged in shared memory, 256 entries at a time, so that
    a tile's reads wait on no read of the list or the mask (28.7 and 15.4
    ms); 10 or 12 waves a SIMD instead of 8 (registers spilled: 31.7 and
    36.1 ms).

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

With room for at least three entries, one checkpoint inside a prompt can
cover repeated questions that branch from a long common prefix. A second
ChatML message gives a possible branch point. For other inputs the
engine can learn a shared prefix from previous token ids. It rounds the
point down to a multiple of 64 and requires at least 128 more tokens than
are already cached. A partial match only suggests where to save the
new computation. Reuse always requires an exact id match up to a stored
checkpoint. When the oldest entry is a shared root of the incoming
branch, the next oldest entry goes first. An unrelated request can evict
any root. At this scale a linear scan is enough.

### Serving

`Engine::generate` serves any number of requests at once (the server admits
`--max-pending`). Each request has its own sequence and runs it one step at a
time (a prompt chunk, or one token); a lock granted in order of arrival
(`FairLock`) lets the waiting requests step in turn, so a long generation
does not stall the others and every request's output is what it would be
alone. The steps (with the guesses and the copies of a step) run one at a
time: the backends' work (the GPU's stream,
the CPU's worker pool) is not shared well by two forward passes at once.
A step takes the lock once: the rewind a failed guess owes, the guess and
the pass run in one turn (they used to take a turn each, and another
request's step could run between a rewind and the pass that needed it).
With caching disabled the last token is part of the regular prompt
passes. Only prefix caching and suffix lookup need a private token history.
A cache hit supplies the length of the matching prefix along with its
snapshot. History allocation failure disables both optimisations for that
request. A sequence that cannot rewind or take a snapshot falls back to a
plain pass.

SSE generation writes to a bounded 64 KiB buffer. Dropping the body
shares a cancellation signal with the generation loop, which checks it
after acquiring the fair step lock and before running inference. The
CLI disables cross-request prefix caching by default when serving.

A client that leaves must stop its generation, and the HTTP library does
not say when one does: soyokaze 1.1.0 awaits the handler without watching
the connection (`Exchange::relay`), and a response body is dropped only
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

`EngineConfig::lookup_draft_tokens` selects a fixed proposal window (zero
by default). The CLI opts into `Engine::with_adaptive_lookup` when
`--lookup-draft` is absent. This enables greedy Qwen4 requests with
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
Rollback failure invalidates the sequence. Measured on Qwen4 35B A3B (UD-Q8_K_XL) on the reference GPU, 200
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
  read (the library hands the handler a body of more than 64 KiB as a
  stream), so what is refused for lack of a place costs no memory; and a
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
- A body has `ServerOptions::body_timeout` (60 s, `--body-timeout`) to
  arrive once the server turns to it; one that takes longer is answered
  408 and gives its place back. The library's own floor is 500 bytes a
  second: at that rate a body of the largest size held a place for hours.
  Set aside: reading bodies under places of their own and taking the
  generation's place afterwards (the slow body then holds a place of the
  other kind, and the limit in time is needed all the same).
- A request refused on its head (no key, no such path, no place) while its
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
