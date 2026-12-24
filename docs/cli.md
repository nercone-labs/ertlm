# Command line

```
ertlm info  MODEL [--tensors] [--single-file]
ertlm run   MODEL [-p PROMPT] [--raw] [options]
ertlm chat  MODEL [--system TEXT] [options]
ertlm serve MODEL [--host ADDR] [--port N] [--model-id NAME] [--api-key KEY]... [--max-pending N]
                  [--allowed-host NAME]... [--allowed-origin ORIGIN]... [--heartbeat SECONDS]
                  [--body-timeout SECONDS] [options]
ertlm bench MODEL [--prompt-tokens N | --prompt-file FILE | --tokens-file FILE]
                  [--generate N] [--warmup N] [--repetitions N] [--json] [model options]
```

`MODEL` is a GGUF file. For a split model (`name-00001-of-00003.gguf`), give
any shard: the others are found beside it. `--single-file` opens only the file
given.

## Benchmarks

`bench` runs greedy generation with a fixed output length. The default is a
512-token synthetic prompt followed by 128 generated tokens. `--prompt-file`
reads a raw UTF-8 prompt with the same tokenization as `run --raw`.
`--tokens-file` reads whitespace-separated token IDs as-is, which lets two
runtimes start from the same token sequence. Set `--context` to cover both
the prompt and all generated tokens.

```bash
ertlm bench MODEL --tokens-file prompt.ids --generate 128 --context 16384 \
  --device gpu --draft 0 --warmup 1 --repetitions 5 --json
```

Each repetition uses the same loaded model. `--warmup` runs the workload
before measurement so model pages and device caches can warm up. Prefix
reuse defaults to off for `bench`. If enabled with `--prefix-cache`, the
prefill rate counts only newly processed tokens. The decode rate counts
transitions after the first token, whose logits come from prefill. JSON
output includes the elapsed times and the cached, drafted and accepted token
counts for every measured run.

With prefix caching enabled, a repeated prompt of 32 tokens or more
can reuse even the first prediction. A full hit reports zero new prompt
tokens. Use elapsed time to measure it. The engine samples again using
the current settings. A cached greedy id alone cannot serve a request
that needs the full scores.

With at least three entries, the engine may also keep one checkpoint
inside a long prompt. This can save work when several questions share
the same system message. The extra snapshot takes memory and may add
time on the first request. Changing pass boundaries can also change
floating-point rounding and the tokens selected in a close decision.
Use `--prefix-cache 0` to isolate requests and benchmark uncached work.

## Model options

| Option | Default | Meaning |
|---|---|---|
| `--threads N` | one per physical core with limits for small Qwen3.5 models (see below) | CPU worker threads. A positive value overrides automatic selection. |
| `--context N` | the model's limit, at most 32768 | longest sequence, prompt and output together; caches grow with use, so a large value costs nothing until it is used |
| `--override-kv KEY=TYPE:VALUE` | none | replace a metadata value of the model file (repeatable); TYPE is `int`, `float`, `bool` or `str`, and only keys of the model's architecture (`qwen35.…`) can be replaced. See [Longer contexts](#longer-contexts) |
| `--prefill-chunk N` | 256 on CPU and Metal. For Qwen3.5 up to 2 GiB, 1024 on Metal and 512 on multithreaded Apple Silicon CPUs without `--exact`. With `--metal-f16` on Metal 4 and enough headroom, 2048 up to 2 GiB and 512 above 2 through 16 GiB for Qwen3.5. 4096 on HIP/CUDA (Qwen4 up to 16384) | prompt tokens run through the model at once. Unset on a GPU, Qwen4 runs passes of up to 16384 tokens as the GPU's memory allows: routed experts in GPU memory give theirs up while the prompt runs and take it again while the answer is generated (the first answer tokens after a long prompt are a little slower). Set, every pass has this many tokens; over 4096 may need a larger `--gpu-reserve` |
| `--chat-template FILE` | the model's | a Jinja chat template to use instead |
| `--device D` | `cpu` | where to run: `cpu`, `gpu` (the first GPU), `gpu:N` or `metal` |
| `--exact` | off | CPU products with f32 activations (slower) |
| `--cpu-q16` | off | Use 16-bit activations for integer CPU products up to 15 tokens. Larger CPU products use f32 activations. This also applies to work done on the host with a GPU backend. Device kernels retain their own precision. Mutually exclusive with `--exact`. |
| `--draft N` | `1` | Verify up to N guesses in one step (0 to 64). Qwen4 uses its prediction block unless a separate model is given. |
| `--draft-model GGUF` | off | Use a separate model with compatible token IDs for proposals. Requires `--draft` above zero. |
| `--draft-device DEVICE` | `cpu` | Run the separate model on `cpu`, `metal`, `gpu` or `gpu:N`. Requires `--draft-model`. |
| `--lookup-draft N` | adaptive for greedy Qwen4 with `--draft` above zero, off otherwise | Verify up to N guesses from this request's last 4096 tokens (0 disables lookup, maximum 64). A matching suffix takes priority over model drafts. The automatic window starts at 2 and shrinks on a miss or grows up to 7 on success. |
| `--prefix-cache N` | `4` for `run` and `chat`, `0` for `serve` and `bench` | sequences kept to continue later prompts that start the same way (each holds its caches; `0` keeps none) |
| `--gpu-reserve G` | `2.5` | GiB of GPU memory kept free for caches and work buffers; the weights that do not fit stay in RAM and the CPU computes them |
| `--gpu-keep-mib M` | `0` | Keep each F16 or BF16 matrix of at most M MiB in its original format on HIP/CUDA. The threshold includes expert matrices and applies per matrix, before compaction. Larger values can reduce rounding error but consume more memory and reduce throughput. Mutually exclusive with `--gpu-full-weights`. |
| `--gpu-full-weights` | off | keep matrices of 16-bit floats (bf16, f16) as they are on the GPU; by default eligible matrices use Q8_0. Qwen4 residual-stream up-projections of rank ≤ 256 retain their source precision |
| `--kv-cache T` | `f16` | how key/value caches store keys and values: `f16`, or `q8` (8 bits with an f16 scale per 32 values: about half the memory; GPU only) |
| `--gpu-kv-floor G` | `1.5` | GiB of GPU memory that key/value caches leave free for work buffers; cache pages beyond it go to pinned RAM, which the GPU reads across the bus (slower, but no crash) |
| `--gpu-kv-positions N` | context length | positions of key/value cache that routed experts leave GPU memory for, at most half of the memory they could take (see below) |
| `--gpu-copy-tokens N` | `16` | tokens from which a product of a matrix left in RAM (no room on the GPU) runs on the GPU, the matrix copied there for it; fewer run on the CPU, which reads the matrix from RAM faster than the bus copies it but computes far more slowly |
| `--gpu-pin-experts W` | `auto` | pin the experts, and the matrices the GPU has no room for, in RAM for the GPU's copies: `always`, `never`, or `auto` (when at least 16 GiB and a quarter of the RAM stay unpinned). Without it they are copied through staging memory, more slowly |
| `--gpu-profile` | off | time every GPU operation (which slows it down) and print a table to standard error at the end |
| `--metal-tokens N` | `16` | Metal: tokens from which matrix products may run on the GPU; fewer run on the CPU (see below) |
| `--metal-f16` | off | Allow f16 input tiles with f32 accumulation for Q8_0, Q4_K, Q5_K and Q6_K on Metal 4. May change token choices. Incompatible with `--exact`. |
| `--metal-work M` | `64` | Metal: MiB of matrices times tokens from which a batch of products runs on the GPU; less runs on the CPU |

### Chat template limits

Use templates from trusted sources. ErtLM accepts up to 4 MiB of template
source, including a template embedded in a GGUF. Each render has its own
work budget and can produce up to 64 MiB of internal UTF-8 text and
1,048,576 segments. The internal representation protects special tokens
and can be larger than the message text. A render that exceeds a limit
fails before inference. Reduce the conversation or tool descriptions
or simplify the template.

## Using a smaller draft model

```sh
ertlm run target.gguf --device gpu --draft-model small.gguf --draft-device cpu --draft 2 -p 'Explain how a heat pump works.'
```

The target and draft must assign the same bytes, type and end markers to
every token ID. The draft makes greedy proposals. The target verifies them
and controls sampling, repetition penalties, stop strings and the returned
text. Rounding in a multi-token pass can change a close decision even with
the same seed. A matching suffix from `--lookup-draft` takes priority.

Both models remain loaded. The draft loads first, receives the same prompt
IDs and keeps its own state for this request. Prompt timing includes its
prefill even on a target prefix-cache hit. The target can continue alone
when the draft runs out of context or cannot make a proposal. Putting both
models on one GPU may leave less memory for the target. Compare generation
and overall time on representative prompts with and without the draft.
With a separate model, each request starts at one guess. Repeated
acceptances grow the window up to `--draft`. A rejection ends the window.
The next window shrinks if the recent acceptance rate is low. Try
`--draft 4` on predictable work such as tabular extraction. Use
`--draft 1` to avoid allocating a draft branch.

## Automatic CPU threads

For Qwen3.5 with up to 1 GiB of tensor data and `--exact` off, automatic
selection limits the CPU worker count on two types of machines.

- Apple Silicon uses at most twice the performance core count for CPU and
  Metal execution.
- For CPU execution on Linux, a 16-core AMD CPU with AVX2, FMA and F16C
  but without AVX-512F uses 12 workers. On a Ryzen 9 5900XT this improved
  prompt throughput for Qwen3.5-0.8B Q8_0.

Set `--threads` to a positive number to override the automatic choice.

## Prompt processing on x86-64

On CPUs with AVX2, FMA and F16C, Q8_0 projections multiply the packed
weights by f32 activations, including on single tokens with `--cpu-q16`.
Batches of 16 to 1024 tokens can use a panel kernel for Q8_0, Q4_K,
Q5_K and Q6_K. Eligible matrices have 256 to 32768 columns in
multiples of 256 and at least 256 rows in multiples
of 16. Projections can share the packed input. Temporary storage includes
up to 1026 padded token rows of f32 values, plus one 16 KiB panel per
worker for all four types. Rounding can change token choices.

Dense gated attention shares key and value conversions across query heads
during long prompts and single-token decoding. The CPU uses the reference
path for sparse selections. Use `--exact` to keep the reference CPU
products and attention at every prompt length.

## Prompt processing on Apple Silicon

The CPU uses Accelerate for large prompt products and for 128-wide Gated
DeltaNet heads starting at 64 tokens. Eligible multithreaded projections
use f32 activations. The CPU can decode weights into a panel of up to
2 MiB per worker or a shared panel of up to 16 MiB. This can change
rounding and token choices. `--exact` keeps the
reference CPU products and the sequential recurrence. For small Qwen3.5
models, use `--prefill-chunk 256` to reduce the temporary activation storage
and shorten the interval between cancellation checks.

## Dense models on HIP and CUDA

A Qwen3.5-family model may slightly exceed the memory available after
`--gpu-reserve`. On a device with matrix cores, ErtLM can split large
Q4_K, Q5_K and Q6_K projections by row. During single-token generation
the CPU handles the rows in RAM while the GPU works on its own rows.
This applies when the estimated shortfall exceeds 2% and is at most 20%
of the eligible weights. Set `--gpu-copy-tokens 1` to disable splitting
and try copying host matrices even for a single token.

## Metal on Apple Silicon

Build with `cargo install ertlm-cli --features metal` and select
`--device metal`. In a Metal build, `--device gpu:0` also selects Metal when
HIP and CUDA are absent. Metal runs dense matrix products from the
memory-mapped GGUF in unified memory. For compatible Gated DeltaNet
layers with 128-wide heads and four convolution taps, Metal can also
run the mixer, both normalizations, residual additions and feed-forward
network in one submission if the weights fit. The usual dispatch
thresholds apply. Metal 4 can also run full Qwen3.5 attention
layers with 256-wide heads and a 64-channel rotary embedding. This
requires at least 16 prompt tokens. The temporary KV copy is capped
at 64 MiB, after which the CPU processes the attention from its pages.
The CPU handles other recurrent steps, routed experts, small projections
and quantization types without a Metal kernel. `--gpu-reserve` sets the
headroom for mapped weights in the recommended Metal working set. The KV cache uses `f16`. The CUDA and HIP
options for pinning, copying, compaction, cache placement and kernel
profiling apply to those backends.

The larger automatic chunks with `--metal-f16` require tensor support
and at least 4 GiB of headroom in the recommended working set after
subtracting the reserve and model tensor bytes. Use `--prefill-chunk`
to cap the time between cancellation checks or reduce temporary memory.
On macOS 15 and newer, ErtLM requests residency for mapped weights
while processing batches. Metal can evict them at any time.

Metal needs macOS 13 or later. By default, single-token generation stays
on the CPU to avoid paying for a GPU submission and a wait at each step.
A batch is eligible for Metal when it has at least `--metal-tokens`
tokens and the matrix size in MiB times the token count reaches
`--metal-work`. The defaults were measured on an M5. On a machine with
few CPU cores and a large GPU, try lower thresholds for short prompts. A larger `--prefill-chunk`
can improve throughput for long prompts and increase the time other
requests wait between steps. Set it to 256 to reduce the pass size on
small Qwen3.5 models. If Metal fails while
a model runs, the CPU computes instead and a warning is printed.

On Apple GPU family 10 or newer with Metal 4, try `--device metal
--metal-f16` for prompts using Q8_0, Q4_K, Q5_K or Q6_K. This includes
mixed files such as Q4_K_M. The GPU rounds the decoded weights and
activations to f16 for tensor products of at least 16 tokens, accumulates
in f32 and returns f32. If a tile input falls outside the finite f16 range,
the whole batch runs again in f32 before the CPU reads any output. This also
covers the intermediate activation of a fused SwiGLU. The option leaves
other matrix formats, short products and older devices unchanged.

## Mistral 5 Nano and Flash Preview

Use a text GGUF with `general.architecture = nemochonk`, the common layout
used by current llama.cpp. The engine supports text generation and the V15
chat template's reasoning and tool calls. The template accepts reasoning
effort `low`, `high` (the default) and `max`. The inference path uses the
model's text trunk. Pixtral image input and embedded MTP drafting are
unavailable. Keep model shards together and leave the files unchanged
while the model is loaded.

## Longer contexts

A model's own limit is its metadata's `context_length`. Qwen4 (`qwen4exp`)
attends to a chosen subset of blocks and is trained for 1M tokens. Qwen3.5
and 3.6 (`qwen35`) are trained for 262,144 tokens; past that, Qwen
recommends YaRN rope scaling, which the file does not turn on. Turn it on
with metadata overrides, e.g. for 1M tokens:

```
ertlm run MODEL --device gpu --context 1048576 --kv-cache q8 \
  --override-kv qwen35.rope.scaling.type=str:yarn \
  --override-kv qwen35.rope.scaling.factor=float:4 \
  --override-kv qwen35.rope.scaling.original_context_length=int:262144
```

YaRN changes the model's output for short texts slightly too, so turn it
on only when needed. The keys and their defaults are llama.cpp's
(`rope.scaling.yarn_beta_fast` 32, `yarn_beta_slow` 1, `yarn_ext_factor` 1,
`attn_factor` 1).

On HIP and CUDA, key/value caches take memory page by page as a sequence grows
(256 positions a page). Pages go to GPU memory while more than
`--gpu-kv-floor` stays free, and to pinned RAM after that, so a long context
does not fail for lack of GPU memory. Attention over pages in RAM is limited
by the bus (about 25 GB/s on PCIe 4.0 x16 instead of 320 GB/s), so keep the
cache on the GPU where possible. When a mixture-of-experts model does not fit
in GPU memory, its routed experts leave room for the cache of
`--gpu-kv-positions` positions (the context length by default), at most half
of what the experts could take: on Qwen4 35B, a 64K-token prompt then runs
about twice as fast as with its cache in RAM, while the experts that make
room run from RAM instead. Dense weights do not give way, since each is
read for every token.
`--kv-cache q8` halves the cache.

## Sampling options

`--temperature`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`,
`--frequency-penalty`, `--repetition-penalty` and `--seed`. They apply in this
order: penalties, temperature, top-k, min-p, top-p, each truncation to what
the one before left. A temperature of 0 always picks the most likely token.
`--top-p` is between 0 and 1: 1 keeps every token, 0 only the most likely.
Defaults: temperature 1, no truncation, no penalties, a random seed. For
`serve` these are the defaults of requests that do not set them.

## Chat options (`run`, `chat`)

| Option | Meaning |
|---|---|
| `--max-tokens N` | the most tokens per answer (default: up to the end of the context) |
| `--no-think` | ask the model not to think first |
| `--show-thinking` | print the model's reasoning to standard error |

`run` sends the prompt as a user message when the model has a chat template.
With `--raw`, or for a model without a template, the prompt is continued as
plain text, and special-token texts in it (`<|im_start|>`) are recognised.

## Serving

`ertlm serve` listens on 127.0.0.1:8080 unless `--host` and `--port` say
otherwise (`--port 0` takes any free port and prints it). Use `--host ::` to
accept connections from other machines, and set API keys when you do
(`--api-key`, repeatable, or `ERTLM_API_KEYS` as a comma-separated list).
With keys set, every endpoint except `/api/v1/health` requires one. A key
that is empty, or `ERTLM_API_KEYS` set to nothing, is refused at start: a
variable that is set never means "no keys". `--max-pending N` (default 8)
limits the generations accepted at once. See [the API reference](api.md).

Without API keys, the server answers only requests that a web page cannot
have caused. A page in a browser on the same machine can send requests to
`http://127.0.0.1:8080` and, by pointing its own host name at that address,
read the answers. Such requests name the page:

- A request whose `Host` is a name other than `localhost` gets 403. Requests
  to an address (`127.0.0.1:8080`, `192.168.1.5:8080`, `[::1]:8080`) are
  taken. To reach the server by a name (`llm.example`, a reverse proxy's, a
  machine name on the network), allow it: `--allowed-host llm.example`
  (repeatable; `--allowed-host '*'` allows any name).
- A request with an `Origin` other than the server's own gets 403. To let a
  browser extension or a page of another origin send requests, allow its
  origin as the browser writes it: `--allowed-origin http://localhost:3000`,
  `--allowed-origin chrome-extension://ID` (repeatable; `'*'` allows any).
  This lets the request run; whether a page may read the answer is the
  browser's rule, and the server sends no CORS fields. The server's own
  origin is the request's `Host` under either scheme, so the pages of a
  proxy that speaks TLS for the server on the same host and port need no
  option.

A host is given as a name or an address and an origin as
`scheme://host[:port]` (or `null`): what could never match (a host with a
scheme or a path, an origin without a scheme) is refused when the server
starts. With API keys set, none of this is checked: no page knows the key.

A client that leaves stops its generation. The server learns that a client
has left when a write to it fails, so a response that has nothing to send
sends a byte every `--heartbeat` seconds (2 by default; 0 sends none, and a
client that leaves is then not noticed until something is written; a value
between 0 and a millisecond is refused): a comment line in an event stream,
a space in front of a JSON answer (see
[the API reference](api.md#long-answers)).

A request's body has `--body-timeout` seconds (60 by default; 0 sets no
limit) to arrive. One that takes longer is answered 408 and gives up the
place it held among the `--max-pending` requests, which a body trickling in
would otherwise hold for as long as it liked. Positive values below one
nanosecond use a one-nanosecond deadline. The actual wakeup depends on the
timer resolution and the server load. An interval beyond the range of the
system clock has no reachable deadline.

`ertlm serve` stops on Ctrl-C or a termination signal: it stops the
generations that are running, answers what it can within 10 seconds, waits
up to 5 more for a generation that is in the middle of a step, and exits
with status 0. A second signal exits at once, with the status of a process
that signal ended (130 for an interrupt, 143 for a termination).
