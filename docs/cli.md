# Command line

```
ertlm info  MODEL [--tensors] [--single-file]
ertlm run   MODEL [-p PROMPT] [--raw] [options]
ertlm chat  MODEL [--system TEXT] [options]
ertlm serve MODEL [--host ADDR] [--port N] [--model-id NAME] [--api-key KEY]... [--max-pending N]
                  [--allowed-host NAME]... [--allowed-origin ORIGIN]... [--heartbeat SECONDS]
                  [--body-timeout SECONDS] [--no-ui] [options]
ertlm bench MODEL [--prompt-tokens N | --prompt-file FILE | --tokens-file FILE]
                  [--generate N] [--warmup N] [--repetitions N] [--json] [options]
```

`MODEL` is a GGUF file. For a split model (`name-00001-of-00003.gguf`), give
any shard: the others are found beside it. `--single-file` opens only the file
given.

A model file is read while the model runs, so it must not be written to. To
put another model in its place, write that under another name and rename it
(`cp new.gguf model.gguf.new && mv model.gguf.new model.gguf`): a program that
runs goes on with the old one, and the next start reads the new one. Copying
over the file (`cp new.gguf model.gguf`) changes the running model, and ends
the program where the file was cut short.

## Benchmarks

`bench` generates a fixed number of tokens, the most likely ones unless `--temperature` or
another [sampling option](#sampling-options) says otherwise. The default is a
512-token synthetic prompt followed by 128 generated tokens. `--prompt-file`
reads a raw UTF-8 prompt with the same tokenization as `run --raw`.
`--tokens-file` reads whitespace-separated token IDs as-is, which lets two
runtimes start from the same token sequence. Set `--context` to cover both
the prompt and all generated tokens.

```bash
ertlm bench MODEL --tokens-file prompt.ids --generate 128 --context 16384 \
  --draft 0 --warmup 1 --repetitions 5 --json
```

Each repetition uses the same loaded model. `--warmup` runs the workload
before measurement so model pages and device caches can warm up. Prefix
reuse defaults to off for `bench`. If enabled with `--prefix-cache`, the
prefill rate counts only newly processed tokens. The decode rate counts
transitions after the first token, whose logits come from prefill. JSON
output includes the elapsed times and the cached, drafted and accepted token
counts for every measured run. (Every guess that was checked counts as drafted, also those after
the first wrong one.)

With prefix caching enabled, a repeated prompt of 32 tokens or more
can reuse even the first prediction (one that ends in a long chat, when it
comes for the third time). A full hit reports zero new prompt
tokens. Use elapsed time to measure it. The engine samples again using
the current settings. A cached greedy id alone cannot serve a request
that needs the full scores.

With at least three entries, the engine may also keep checkpoints
inside a long prompt: one where prompts are likely to part, which saves
work when several questions share the same system message, and one where
the last message of a chat begins, from which its next turn goes on. Each
snapshot takes memory and may add a little time to the request that makes it. Changing pass boundaries can also change
floating-point rounding and the tokens selected in a close decision.
Use `--prefix-cache 0` to isolate requests and benchmark uncached work.

## Model options

| Option | Default | Meaning |
|---|---|---|
| `--threads N` | one per physical core | CPU threads. A second thread per core mostly takes from the first, so more are rarely faster. |
| `--context N` | the model's limit, at most 32768 | longest sequence, prompt and output together; caches grow with use, so a large value costs nothing until it is used |
| `--override-kv KEY=TYPE:VALUE` | none | replace a metadata value of the model file (repeatable); TYPE is `int`, `float`, `bool` or `str`, and only keys of the model's architecture (`qwen35.…`) can be replaced. See [Longer contexts](#longer-contexts) |
| `--prefill-chunk N` | 512 on the CPU and on GPUs that share its memory. On other GPUs 1024 for models without experts, 4096 for those with (Qwen4 up to 16384) | prompt tokens run through the model at once. Where memory does not suffice for a pass, ErtLM starts the prompt again in shorter ones by itself. Unset on a GPU, Qwen4 runs passes of up to 16384 tokens as the GPU's memory allows: routed experts in GPU memory give theirs up while the prompt runs and take it again while the answer is generated (the first answer tokens after a long prompt are a little slower). While other requests are answered it keeps to 4096, so that they wait less for each of their tokens. Set, every pass has this many tokens; longer ones than the default may need a larger `--gpu-reserve` |
| `--chat-template FILE` | the model's | a Jinja chat template to use instead |
| `--device D` | `auto` | where to run: `auto` (the best GPU that opens, or the CPU if there is none), `cpu`, `gpu` (the best GPU) or `vulkan`, `cuda`, `hip`, `metal`, each but the first two with `:N` for number N, counted from 0. See [Choosing a device](#choosing-a-device) |
| `--exact` | off | products of a few tokens on the CPU with f32 activations instead of 8-bit ones (slower). Also applies to what the CPU computes beside a GPU |
| `--draft N` | `1` | Verify up to N guesses in one step (0 to 64). Qwen4 uses its prediction block unless a separate model is given. |
| `--draft-model GGUF` | off | Use a separate model with compatible token IDs for proposals. Requires `--draft` above zero. |
| `--draft-device DEVICE` | `cpu` | Run the separate model on another device, given as for `--device`. (Not on the target's GPU by itself: it would take memory from the target.) Requires `--draft-model`. |
| `--lookup-draft N` | adaptive for greedy Qwen4 with `--draft` above zero, off otherwise | Verify up to N guesses from this request's last 4096 tokens (0 disables lookup, maximum 64). A matching suffix takes priority over model drafts. The automatic window starts at 2 and shrinks on a miss or grows up to 7 on success. |
| `--prefix-cache N` | `4`, and `0` for `bench` | sequences kept to continue later prompts that start the same way, as those of a conversation do (each holds its caches; `0` keeps none). Clients of a server with different API keys share none |
| `--gpu-reserve G` | `1.25` for models without experts in passes of up to 1024 tokens, else `2.5` | GiB of GPU memory kept free for caches and work buffers; the weights that do not fit stay in RAM and the CPU computes them |
| `--gpu-memory G` | what is free, or what Metal recommends | the most GiB of GPU memory to use. Lower it when other programs will need more later: what they hold already is left to them |
| `--gpu-cache DIR` | off | keep the kernels compiled for HIP in this directory, so that later starts need not compile them again. The GPU runs what is in it: choose one that only you can write to. It can be deleted at any time. Vulkan and Metal do not need it |
| `--gpu-keep-mib M` | `0` | Keep each F16 or BF16 matrix of at most M MiB in its original format on the GPU. The threshold includes expert matrices and applies per matrix, before compaction. Larger values can reduce rounding error but consume more memory and reduce throughput. Mutually exclusive with `--gpu-full-weights`. |
| `--gpu-full-weights` | off | keep matrices of 16-bit floats (bf16, f16) as they are on the GPU; by default eligible matrices use Q8_0. Qwen4 residual-stream up-projections of rank ≤ 256 retain their source precision |
| `--kv-cache T` | `q8` | how key/value caches store keys and values: `q8` (8 bits with an f16 scale per 32 values), or `f16` (twice the memory; no better in [our measurements](../.docs/testing.md#defaults-2026-12-28)) |
| `--gpu-kv-floor G` | `1.5` | GiB of GPU memory that key/value caches leave free for work buffers; cache pages beyond it go to pinned RAM, which the GPU reads across the bus (slower, but no crash). Where the GPU uses the RAM itself there is no such memory: 768 MiB stay free, or less where `--gpu-memory` allows little, and a cache that needs them is refused |
| `--gpu-kv-positions N` | context length | positions of key/value cache that routed experts leave GPU memory for, at most half of the memory they could take (see below) |
| `--gpu-copy-tokens N` | `16` | tokens from which a product of a matrix left in RAM (no room on the GPU) runs on the GPU, the matrix copied there for it; fewer run on the CPU, which reads the matrix from RAM faster than the bus copies it but computes far more slowly |
| `--gpu-pin-experts W` | `auto` | pin the experts, and the matrices the GPU has no room for, in RAM for the GPU's copies: `always`, `never`, or `auto` (when at least 16 GiB and a quarter of the RAM stay unpinned; never on Apple's systems). Without it they are copied through staging memory, more slowly |
| `--gpu-profile` | off | time every GPU operation (which slows it down) and print a table to standard error at the end |

### Chat template limits

Use templates from trusted sources. ErtLM accepts up to 256 KiB of template
source, including a template embedded in a GGUF. Each render has its own
work budget and can produce up to 64 MiB of internal UTF-8 text and
1,048,576 segments. The internal representation protects special tokens
and can be larger than the message text. A render that exceeds a limit
fails before inference. Reduce the conversation or tool descriptions
or simplify the template. The templates of Qwen render about 4 MB of
messages, or 16,000 of them, within the budget.

The limits are against mistakes, not against a template written to do harm:
one can still take the processor or the memory for as long as it likes.

A template is run on a stack of 768 MiB of address space, of which memory is
taken only for what it touches. Where the system refuses that (a limit on
address space, no overcommitted memory), chat requests fail with HTTP 503.

## Using a smaller draft model

```sh
ertlm run target.gguf --draft-model small.gguf --draft-device cpu --draft 2 -p 'Explain how a heat pump works.'
```

The target and draft must assign the same bytes, type and end markers to
every token ID. The draft makes greedy proposals. The target verifies them
and controls sampling, repetition penalties, stop strings and the returned
text. Rounding in a multi-token pass can change a close decision even with
the same seed. A matching suffix from `--lookup-draft` takes priority.

Both models remain loaded. The draft loads first, receives the same prompt
IDs and keeps its own state for this request. Prompt timing includes its
prefill even on a target prefix-cache hit. The target can continue alone
when the draft runs out of context, cannot make a proposal or fails. Putting both
models on one GPU may leave less memory for the target. Compare generation
and overall time on representative prompts with and without the draft.
With a separate model, each request starts at one guess. Repeated
acceptances grow the window up to `--draft`. A rejection ends the window.
The next window shrinks if the recent acceptance rate is low. Try
`--draft 4` on predictable work such as tabular extraction. Use
`--draft 1` to avoid allocating a draft branch.

## On the CPU

The CPU runs the same kernels as GPUs. For AArch64 and for x86-64 with AVX2 most of them were compiled together
with ErtLM. What is missing, and everything for older x86-64 processors with SSE4.2, is compiled when it is first used. Products of up to
four tokens round their inputs to 8 bits, as llama.cpp does, which can change close decisions (not with plain floats, MXFP4 and NVFP4);
`--exact` turns that off.

Some systems let programs make no code while they run: macOS for programs with the hardened runtime
and without the entitlement `com.apple.security.cs.allow-jit`, systemd with `MemoryDenyWriteExecute=yes`, and SELinux and
other sandboxes that are set up so. ErtLM runs there at about full speed with the kernels it was compiled with. A
kernel that is missing gives the same results, but is gone through step by step, about a hundred times
slower. Above all these are missing:

- weights of other types than F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q2_K to Q6_K, and IQ1_S to IQ4_XS,
- `--exact`, Mistral 5 (`nemochonk`), and `--kv-cache f16` with DeepSeek's models,
- x86-64 processors without AVX2,
- builds without the feature `precompiled`.

## Choosing a device

By itself (`--device auto`) ErtLM takes the best GPU that opens, and the CPU if there is none; `--device gpu`
is an error without a GPU. What was taken is printed when the model is loaded, and why a better one was not. The same card can be reached
through several interfaces, and `gpu:N` counts it once for each. To choose
one, name it: `--device vulkan`, `cuda`, `hip` or `metal`, with `:N` for GPU
number N, counted from 0 (`vulkan:1` is the second). A device that is not there is refused with a list of
those that are.

| Interface | GPUs | Systems |
|---|---|---|
| Vulkan 1.3 | AMD, NVIDIA, Intel and others | Linux, FreeBSD, Android |
| CUDA | NVIDIA | Linux |
| HIP | AMD (ROCm 6 or later) | Linux |
| Metal | Apple Silicon and others Metal supports | macOS |

Kernels are compiled for the GPU when they first run. Through Vulkan and
Metal that is hardly noticed. HIP takes a second or so for each kernel, so the
first answers of each start are slow, unless `--gpu-cache DIR` keeps them or ErtLM was
[built with the kernels for the card](README.md#kernels-that-are-compiled-with-the-program). On the
AMD card we measure with, Vulkan was the faster one for prompts, and `gpu` prefers it.
When part of a dense model runs on the CPU, answers came about a quarter faster
through HIP (`--device hip --gpu-cache DIR`), prompts a third slower.

All models run on the GPU as a whole, as far as their weights fit. On a GPU that
shares the processor's memory (Apple Silicon), weights are read from the
model file in place, without a copy.

GPUs with matrix units (recent AMD cards through Vulkan or HIP, NVIDIA's from
the RTX 30 series on, Apple's)
compute prompts in 16-bit floats with 32-bit sums. This can change close
decisions compared with the CPU, as can an expert that runs on the CPU in one
step and on the GPU in the next.

## When a dense model does not quite fit

A Qwen3.5-family model may exceed the memory available after `--gpu-reserve`.
ErtLM can then split large Q4_K, Q5_K and Q6_K matrices by row. During
single-token generation the CPU computes the rows in RAM while the GPU works on
its own. This applies when the estimated shortfall exceeds 2% and is at most a
third of the eligible weights. Set `--gpu-copy-tokens 1` to disable splitting
and copy host matrices even for a single token.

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
ertlm run MODEL --context 1048576 \
  --override-kv qwen35.rope.scaling.type=str:yarn \
  --override-kv qwen35.rope.scaling.factor=float:4 \
  --override-kv qwen35.rope.scaling.original_context_length=int:262144
```

YaRN changes the model's output for short texts slightly too, so turn it
on only when needed. The keys and their defaults are llama.cpp's
(`rope.scaling.yarn_beta_fast` 32, `yarn_beta_slow` 1, `yarn_ext_factor` 1,
`attn_factor` 1).

On a GPU, key/value caches take memory page by page as a sequence grows
(256 positions a page). Pages go to GPU memory while more than
`--gpu-kv-floor` stays free, and to pinned RAM after that, so a long context
does not fail for lack of GPU memory. (On a device that uses the RAM itself, as Apple's do, it
fails when the RAM is full.) Attention over pages in RAM is limited
by the bus (about 25 GB/s on PCIe 4.0 x16 instead of 320 GB/s), so keep the
cache on the GPU where possible. When a mixture-of-experts model does not fit
in GPU memory, its routed experts leave room for the cache of
`--gpu-kv-positions` positions (the context length by default), at most half
of what the experts could take: on Qwen4 35B, a 64K-token prompt then runs
about twice as fast as with its cache in RAM, while the experts that make
room run from RAM instead. Dense weights do not give way, since each is
read for every token.

## Sampling options

`--temperature`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`,
`--frequency-penalty`, `--repetition-penalty` and `--seed`. They apply in this
order: penalties, temperature, top-k, min-p, top-p, each truncation to what
the one before left. A temperature of 0 always picks the most likely token.
`--top-p` is between 0 and 1: 1 keeps every token, 0 only the most likely.

What is not given is as the model file recommends (`general.sampling.*`, as llama.cpp reads it; `ertlm info`
shows it): 20 for top-k and 0.95 for top-p with Qwen3.6 and Qwen4, for example. A file that
recommends nothing gets temperature 1, top-k 40, top-p 0.95 and min-p 0.05, which leaves out the
unlikely tokens that quantized models misjudge the most. `--top-k 0 --top-p 1 --min-p 0` samples from
every token. There are no penalties, and the seed is random. For `serve` these are the defaults of requests
that do not set them; `GET /api/v1/model` tells them.

## Chat options (`run`, `chat`)

| Option | Meaning |
|---|---|
| `--max-tokens N` | the most tokens per answer (default: up to the end of the context) |
| `--no-think` | ask the model not to think first |
| `--show-thinking` | print the model's reasoning to standard error |

They do not go together with `--raw`.

`chat` goes on after a message that cannot be answered, such as one that is longer than what is left of the
context: it says why, and the conversation continues as if the message had not been sent.

What a model writes is shown in a terminal with its control characters written out (`\u{1b}`), except line
breaks and tabs. A terminal would obey them: change its title or the clipboard, or hide what it showed. Output to a
file or to another program stays as the model wrote it. Names from model files are always shown that way.

`run` sends the prompt as a user message when the model has a chat template.
With `--raw`, or for a model without a template, the prompt is continued as
plain text, and special-token texts in it (`<|im_start|>`) are recognised.

## Serving

`ertlm serve` listens on 127.0.0.1:8080 unless `--host` and `--port` say
otherwise (`--port 0` takes any free port and prints it). Use `--host ::` to
accept connections from other machines, and set API keys when you do
(`ERTLM_API_KEYS` as a comma-separated list, or `--api-key`, repeatable).
Prefer the variable: on most systems every user of the machine can see the arguments of a running program
(`ps`), and shells keep them in their history.
With keys set, every endpoint except `/api/v1/health` requires one. A key
that is empty, or `ERTLM_API_KEYS` set to nothing, is refused at start: a
variable that is set never means "no keys". `--max-pending N` (default 8)
limits the generations accepted at once. See [the API reference](api.md).

The [web interface](web-ui.md) is at `/`, unless `--no-ui` leaves it out.

A server keeps the state of recent prompts and answers (`--prefix-cache`, 4 by default), so that the next
message of a conversation is not read again from its beginning. How long an answer takes tells whether its
prompt began like a recent one. So clients with different API keys share nothing. Those with the same
key, and all clients of a server without keys, do: use a key for each person, or `--prefix-cache 0`.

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
would otherwise hold for as long as it liked. With 0 a body only has to keep
coming: at least 500 bytes a second, and no pause of 30 seconds. Positive values below one
nanosecond use a one-nanosecond deadline. The actual wakeup depends on the
timer resolution and the server load. An interval beyond the range of the
system clock has no reachable deadline.

A client has `--write-timeout` seconds (30 by default; 0 sets no limit) to take each piece of an
answer that waits for it, of up to 64 KiB. One that stops reading, or reads less than some 2 KB a second, counts as one that
left: its connection is closed and its generation stops, which frees the place. Raise it for clients that
pause in the middle of a stream; without a limit a client that never reads on holds its place for good.

`ertlm serve` stops on Ctrl-C or a termination signal: it stops the
generations that are running, answers what it can within 10 seconds, waits
up to 5 more for a generation that is in the middle of a step, and exits
with status 0. A second signal exits at once, at any time, with the status of a process
that signal ended (130 for an interrupt, 143 for a termination).
