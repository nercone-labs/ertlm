# Testing

Every test checks behaviour against an outside reference or a specification,
never against what the code did before. Where the reference is a program
(ggml, Hugging Face, transformers, llama.cpp), its output is stored as test
data with the tool that made it in `tools/`, so the tests need neither the
program nor the network.

| Crate | Test | Reference |
|---|---|---|
| `ertlm-quant` | `ggml_reference.rs`: every type decodes bit for bit like ggml; a block with NaN or an infinity in it is not read back as numbers | ggml's `to_float` (`tools/ggml_dequant_reference.c`), the definition |
| `ertlm-gguf` | `format.rs`: round trips, every truncation refused, limits (each value's and all values' together), tensors without elements or dimensions read as ggml reads them, a shard under another name refused, tensors anywhere but one after another refused, a file written to while it is open found and one replaced by renaming left alone, errors that name the file | the GGUF specification, ggml's `gguf.cpp` |
| `ertlm-tokenizer` | `reference.rs`: token ids equal Hugging Face's (Qwen3.6, DeepSeek V4.1) | `tokenizers` (`tools/tokenizer_reference.py`); needs `ERTLM_TOKENIZER_DIR`, skips without |
| `ertlm-tokenizer` | `trie.rs`: special-token search, leftmost then longest, in linear time | its definition |
| `ertlm-tokenizer` | `segments.rs`: special tokens are found in scaffold only; data cannot complete one with the scaffold's text; ordinary text is encoded as one text across segments | the definition of `Segment` |
| `ertlm-tokenizer` | `tokens.rs`: end-of-generation tokens found by their text; stream decoding of invalid bytes; the `qwen2` pre-tokenizer; a long stretch without a match stays bounded; a run of white space of any length (millions of characters) is split as the pattern says, for every family; the split equals what the patterns give an engine that looks ahead, on random text; the white space of a run is the regex engine's `\s`, for every character; a piece of any length is merged in bounded parts without cutting a character; vocabulary ids are bounded; tokenizer metadata that makes no sense, token types missing beside a chat template, and options of a `tokenizer.json` that would change tokens refused | the GGUF specification, llama.cpp's `llama-vocab.cpp`, Hugging Face's `tokenizers`, the patterns' own definition (`\s+(?!\S)`), the definitions |
| `ertlm-chat` | `templates.rs`: rendered prompts equal transformers'; special text in messages stays data, and data cannot complete a special text with the template's (the special tokens of every reference prompt, counted by a tokenizer, are the template's); message text keeps its white space, quotes and length for the template; `tojson` takes transformers' arguments, sorts keys and escapes characters of message text as Python does, and keeps a text of line breaks one stretch of data; floats are written as Python writes them (60 values with their `repr`, among them floats midway between two shortest forms) and read back unchanged; `{% generation %}` tags behave as any block tag; a template written with placeholder characters is refused; reasoning inside an earlier answer renders as reasoning given apart; a `developer` message for templates without the role; errors name message text in its own characters; conversations of 4 MB or 16,000 messages are within the limits. Unit tests of `jinja.rs`: values and expressions nested as deep as the limits allow, and values a quarter deeper, fit the stack | transformers' `apply_chat_template` (`tools/chat_template_reference.py`), Python's `json.dumps` and `repr` (CPython 3), Jinja's white-space rules for block tags, Qwen's templates |
| `ertlm-chat` | `parsers.rs`: reasoning, content and tool calls (the XML form and the JSON form), streamed in pieces of every size; random text of tags, parts of tags and white space read whole and in pieces to the same events; white space without end is read in time proportional to it; without tools a call is text; the same for Mistral's syntax; types of arguments wherever a schema gives them; no number given as another; end tags inside values; a broken call takes nothing of what follows. Unit tests of `json.rs`: which numbers a JSON value holds | the Qwen output formats (Qwen 3.5 and later; Qwen 2.5 and 3), Mistral's, JSON Schema, RFC 8259 |
| `ertlm` | `qwen35.rs`: logits of a random model equal a direct transcription of Hugging Face's `modeling_qwen3_5.py` (f64), converted as llama.cpp converts; a file whose metadata gives no numbers (a negative epsilon, a rope base of 0, sizes of 0 or beyond any model) or that holds a weight of no elements (each tensor, each dimension) is refused; a Gated DeltaNet takes only shapes its state can hold | Hugging Face's model code, the layers' formulas |
| `ertlm` | `qwen4exp.rs`: logits of a random model (hyper-connections, QSA with more blocks than kept, n-gram embedding with end-of-text tokens, experts) equal a direct f64 transcription of llama.cpp's `qwen4exp.cpp`; merged and separate tensors; Q8_0 against the same rounded weights; bad metadata refused; on the GPU with every weight in VRAM, two experts per layer in VRAM, and none | llama.cpp's model code |
| `ertlm` | `deepseek4.rs`: logits of a small random model (window, ratio-4 and ratio-128 compression, indexer keeping fewer blocks than visible, hash routing, clamps, YaRN) at all 140 positions and in chunks equal llama.cpp's within 2e-3; on the GPU with experts on it and on the CPU | llama.cpp (`tests/data/deepseek4.logits.bin`, `tools/llama_logits.cpp`) |
| `ertlm` | `deepseek41.rs`: the same for DeepSeek V4.1 (ratios 1 and 2, shared rows and choices, candidate blocks, two Engram modules with unmapped tokens) | llama.cpp (`tests/data/deepseek41.logits.bin`) |
| `ertlm` | `nemochonk.rs`: logits of synthetic Nano- and Flash-style models | llama.cpp |
| `ertlm` | `engine.rs`: a prompt that continues an earlier one reuses its state (and a prompt sharing only an earlier prompt its checkpoint) and answers as on a fresh engine; requests at the same time answer as alone | the definition |
| `ertlm` | every architecture's test: a snapshot continues exactly as a fresh sequence, whatever the original does; `forward_all` gives the logits of running token by token. `qwen4exp.rs` also: the prediction block's guesses equal the f64 reference's, generating with guesses gives the same text as without (greedy and sampled with a seed), and an answer kept in the prefix cache after guesses (of every length, ended by its length or by a stop text at each of its characters) continues as one computed afresh | the definitions |
| `ertlm` | `sampler.rs`: draws follow the softmax, over a large vocabulary too; each truncation keeps what it defines, of what the one before left; the most likely tokens are found whatever the order of the logits (scattered, ascending, descending, tied, with values that are no numbers) and whatever the top-k, a large top-k keeps what a small one would, and a draw takes time in proportion to the vocabulary; equally likely tokens are kept by id, zeros of either sign being equal; `top_p` of 0 and 1; logits that are not numbers are never chosen, and infinity always | the definitions |
| `ertlm` | `qwen35.rs`, `qwen4exp.rs`, `deepseek4.rs`, `deepseek41.rs` on devices: the logits equal the same references, with weights read in place and copied | as above |
| `ertlm` | `limits.rs`: where memory suffices for short passes, a prompt that asks for long ones gets the same answer | the answer without a limit |
| `ertlm` | every architecture's test: a file with any value of its metadata replaced or missing, or any tensor missing, turned, emptied or filled with values that are no numbers, is refused, or its model runs (`common/files.rs`); a tensor nobody reads is refused by name, except for those the architecture names; sequences that are copied, rewound, asked for guesses and refused bad tokens in random order predict what a new one does that is given their tokens at once (`common/sequences.rs`) | the interface's documentation |
| `ertlm` | `engine.rs` with a model whose passes fail on demand: a shortage of memory shortens passes for a while only, the prefix cache gives way first and only once (a prompt that never finds memory ends with an error), and a complete answer does not fail afterwards; an answer goes on after a shortage, at a token or over guesses, with the same text, and ends with an error where memory stays short; guesses that fail are not asked for again; long passes are for a request that is alone | the definitions |
| `ertlm` | `engine.rs`: the next turn of a chat reuses all before the last answer though its template leaves the reasoning out, and answers as a fresh engine; a tokenizer of another vocabulary is refused; no answers from a file that was written to; a context beyond the trained one is told, with and without YaRN | the templates of Qwen3.5 and 3.6, the documentation |
| `ertlm` | `engine.rs`: requests of different scopes find nothing of each other in the prefix cache; the events of a request and the counts, times and speeds of its usage fit together, with waiting apart | the documentation of `Usage` |
| `ertlm` | `sampler.rs`: the sampling a model file recommends is the default, and nonsense in it is refused | llama.cpp's `general.sampling.*` keys |
| `ertlm-compute` | unit tests: a failed or panicking copy of experts is reported once and does not stop later ones; calls of several threads equal each other's wherever experts are, while they are copied, moved and given up; the plan for caches; which experts move | the definitions |
| `ertlm-compute` | `placement.rs`: products equal the exact ones wherever a matrix lies, on the device, on the processor, split by rows or copied for the call | f64 sums |
| `ertlm-device` | `products.rs`: decoding equals `ertlm-quant`'s and reads nothing beyond the last block; products against the exact sum for every type and number of tokens, with very large and very small activations, odd addresses, padded rows and sentinels around the output; a product so large that it is divided equals those of its parts | `ertlm-quant`, f64 sums |
| `ertlm-device` | `attention.rs`: paged attention against the softmax in f64, dense and with selections, with pages on the device and on the host, and with scores that rise and fall steeply; over so many positions that it is divided, a token gets what it gets among fewer; forks are independent; the block indexer keeps the blocks its rule keeps | the definitions |
| `ertlm-device` | `compressed.rs`: compressed rows, their attention with windows and sinks, and choices by keys with weights and candidate groups; selections with incomplete blocks, or of rows given up, refused | the definitions in f64 |
| `ertlm-device` | `experts.rs`: routed experts against the exact SwiGLU; routes on the GPU follow the rule; lists made on the GPU and on the host give the same; so many tokens that they are divided get what fewer get; bad offsets, tables and indices refused | the definitions |
| `ertlm-device` | `delta.rs`: Gated DeltaNet in chunks equals token by token; Gated DeltaProduct with several updates; the state after the first of two tokens | the recurrence |
| `ertlm-device` | `tensors.rs`: elementwise operations, norms, heads, streams, the n-gram embedding and greedy choices | the definitions in f64 |
| `ertlm-device` | `device.rs`: a memory limit counts what is in use, holds for threads that allocate together, and is given back once; chunks of pages that no cache uses go back when asked; what other programs hold of the host's memory is not free; pages leave what the floor keeps; caches are asked for memory last, and not for what never fits | the interface's documentation |
| `ertlm-device` | `engines.rs`: products of every type by each way of running kernels alone | f64 sums |
| `ertlm-kernels` | `coverage.rs`: a real device finds every kernel that the build script went through; products of every compiled type; without the compiler at run time other types are right too | f64 sums |
| `ertlm-device` | `memory.rs`: bad sizes and buffers of another device refused; copies beside the main queue keep their order, fill what they should and never write memory given to another buffer; files read in place | the interface's documentation |
| `ertlm-server` | `api.rs`: status codes, shapes, stream framing and errors of the three APIs; the fields a 401 and a 405 must carry; 501 for unknown methods; `HEAD` answered as `GET` without content; requests a page could have caused refused without keys (hosts, origins, every field of either, over a connection too) and taken with them; the bound on JSON values, those inside tool calls' argument strings included; a place taken before a body is read, given back by a body that does not arrive, a small one too (408), and by a client that takes nothing of its answer, and kept by an answer until it is sent; a refusal read by a client that is still sending; an answer over HTTP/1.0 whole; a stream that ends with its last event or an error, when the server begins to close at the end and when the generation panics; unsupported OpenAI parameters refused; model ids percent-encoded; timings that fit the usage in whole answers and streams of every API, and their sums; progress events; prompts of one API key unknown to another; the files of the web interface, their policies and `--no-ui`; a body that is too large answered over a connection to a client that is still sending; HTTP/2 not spoken; answers that end after their first tool call; consecutive messages of one role as one turn in the Anthropic API; answers and streams of a closing server, including an unread response that must release the generation slot and report a short body; options that could never work refused | the OpenAI and Anthropic API references, RFC 6750, RFC 9110, RFC 9112, RFC 3986, RFC 6454 |
| `ertlm-server` | `bodies.rs`: the bodies of responses that wait, on a paused clock: a comment at each heartbeat and only between events, white space only before the JSON, a failure ends the body in an error, dropping a body cancels. The writer tests in `runner.rs` use a one-byte pipe and a paused clock to verify the shared shutdown deadline and exact bytes after a partial write | the HTML standard's server-sent events, RFC 8259 |
| `ertlm-cli` | `cli.rs`: API keys that the environment names are never quietly none; with the small model of the engine's tests, that a server stops with status 0 and an answer is given though nobody reads the messages, and that a chat goes on after a message that is refused; names in a model file shown without control characters. In `main.rs`: every control character written out for a terminal, in pieces as in one | the documented behaviour (`docs/cli.md`), ISO/IEC 6429 |

The kernels' tests (`crates/ertlm-device/tests`) run on every GPU of the machine,
once for each interface that reaches it, and on the processor, through Mibri's CPU
backend. That finds what a GPU hides: a read past a mapping ends the process there. Set
`MIBRI_BACKEND=vulkan` (`cuda`, `hip`, `metal`, `cpu`) to run on one only, and
`ERTLM_REQUIRE_GPU=1` to fail where no GPU is found instead of testing the processor alone. Run
them on a GPU and on the processor, on Apple's and on x86-64: they take different kernels.

The architectures' tests (`crates/ertlm/tests/common`) run on the best GPU and on the
processor. On a device that shares the host's memory each runs twice, the second time with
`DeviceOptions::in_place` off, which places, copies and moves weights as on a
card. `cargo test --workspace` on a Mac or in CI therefore runs the code
for cards too; the timing of real copies still needs a card.

`device.rs` of `ertlm-device` counts a card's free memory and fails if another program,
or another test binary at the same time, takes some. `limits.rs` is a binary of its own because
memory of the host is counted for the whole process.

CUDA was tested on an AMD card through ZLUDA (v7-preview.29), with its
directory in `LD_LIBRARY_PATH`. Run one program at a time through HIP and CUDA on such a card, with
`GPU_MAX_HW_QUEUES=1`: AMD's scheduler can leave one of several without its turn for ever (see
[docs/platforms.md of Mibri](https://github.com/nercone-dev/mibri/blob/main/docs/platforms.md)).

The programs of the tests do not depend on each other. Building once (`cargo test --no-run`) and running them side by
side takes a third of the time of `cargo test --workspace`, except for `device.rs`, which has to run alone.

`DeviceSettings::engines` limits how kernels may run. With `Engines::only(Engine::Precompiled)` a kernel that
is not compiled with the program is an error that names it. To see a system that lets programs make no code, forbid it to a real
process, because then nothing can be missed:

```bash
systemd-run --user --wait --pipe -p MemoryDenyWriteExecute=yes target/release/ertlm bench MODEL.gguf --device cpu
```

On macOS sign a copy of the program with the hardened runtime (`codesign -f -s - -o runtime COPY`).

The tests of `ertlm-kernels` run on the devices that `ERTLM_KERNEL_DEVICES` named when they were built, so
`ERTLM_KERNEL_DEVICES=cpu,metal cargo test -p ertlm-kernels` tests the code for Apple's GPUs, and `cpu,hip:gfx1200` that for a card.
CI tests the processor's.

The web interface has no tests of its own in this repository, which would need a browser. It was checked by hand in one: chats
that are edited, answered again, stopped and deleted while they are answered, two pages with the same chat, dark
and small screens, and Markdown made to break it (HTML, scripts, links with `javascript:`, nesting and repetition without end).
To check pages against each other an answer has to take long. A server on this machine that hands on the page's files and sends an event every
200 ms does that: then rename the chat, or delete the question, in a second page while the first one is answered. `markdown.js` runs in Node with a
`document.createElement` of a few lines, which is enough to compare two versions of it on random text and to time text of 50,000 and 200,000 characters:
four times the text may take four times as long.

Two runs that divide a prompt differently give logits that differ in the last bits,
on the processor as on a GPU. Tests compare them within a tolerance. By default few tokens are
also multiplied with inputs rounded to eight bits: tests that compare them with many tokens at once
open the device with `DeviceOptions::exact`.

The external draft tests exercise identical and different proposal models,
greedy and seeded sampling, interruption, suffix lookup, shorter draft
contexts and mismatched token IDs. Rewind tests for Qwen3.5 and Qwen4
check every retained length in short and longer windows and compare the
next prediction with a fresh run. For real-model comparisons collect both
accepted and attempted token counts, wall time including prompt work and
output differences from a run without drafting.

Tests of timing do not depend on the machine's speed: `bodies.rs` runs on
tokio's paused clock, and the end-to-end tests with heartbeats check only
what a response may contain, not how much of it there is.

The tokenizer unit tests check the ASCII path against the general
patterns, compare both merge loops with a full rescan after each merge,
and cover duplicate rules, equal ranks at several positions, piece-cache
collisions, normalization and early termination at every token boundary.
The server tests also hold a blocking worker across cancellation and
check prompt, token-count and detokenization limits separately.

The tokenizer's reference test needs the models' own `tokenizer.json`
(`ERTLM_TOKENIZER_DIR`, as `<name>.tokenizer.json`; the files are
`tokenizer.json` of the Hugging Face repositories Qwen/Qwen3.6-27B and
deepseek-ai/DeepSeek-V4.1-Flash-1214). It was run with them on 2026-12-24,
after the pre-tokenizer stopped using a look-ahead: the ids equal Hugging
Face's. With the same two vocabularies, the token ids of this repository's
own files (124 files, 2.3 MB, each whole and line by line) equal those the
code before that change gives.

## Real models

`crates/ertlm/examples/logits.rs` compares ErtLM's logits for a prompt with
llama.cpp's, written by `tools/llama_logits.cpp` (built against a llama.cpp
checkout; see its header). It reports, per position, whether the most likely
token agrees, the largest difference, and the KL divergence. The summary
gives the count of matches, mean and worst KL separately for prompt and
decode. A malformed reference or non-finite vector fails the comparison.

The comparator reads one reference row at a time. By default it processes
the entire prompt in one pass, retaining the output for every position.
Set `ERTLM_LOGITS_CHUNK=256` to retain at most 256 output rows and exercise
the KV cache across passes. This uses fixed chunks and a final remainder,
so a short tail may run separately even when the CLI would merge it.
To isolate the effects of activation quantization, write a second reference
from the CPU with full-precision activations. Use exactly the same `ids.txt`
and GGUF for the run under test. `--write` requires a new filename and uses
the current device and chunk size. The comparator rejects incomplete files.
Use the external reference as well, since implementations sharing code can
share an error.

```sh
ERTLM_DEVICE=cpu ERTLM_EXACT=1 logits --write model.gguf exact.bin
ERTLM_DEVICE=gpu ERTLM_PREFILL_ONLY=1 logits model.gguf exact.bin
```

For saved runs, `--compare` streams both files one row at a time.
Keep the same token IDs and their order. The header checks counts and
vocabulary width and cannot detect a change to a same-length prompt.
Use chunks of one to measure single-token CPU activation rounding.

```sh
ERTLM_DEVICE=cpu ERTLM_LOGITS_CHUNK=1 logits --write model.gguf rounded.bin
logits --compare exact.bin rounded.bin
```

Next-token accuracy and mean negative log likelihood use the actual ID
following each input position. The last prediction has no target. The
perplexity is the exponential of mean negative log likelihood in nats.
These scores compare predictions with the text, while top-1 agreement
and KL compare the two engines over every position. A smaller KL does
not imply better task accuracy.

Omit `ERTLM_PREFILL_ONLY` to compare decode as well.
Use `ERTLM_LOGITS_THREADS` to select the CPU worker count explicitly.

`ERTLM_KV_CACHE` (`f16`, `q8`) says what key/value caches store.
Use `ERTLM_GPU_KEEP_MIB=16` to compare the CLI's `--gpu-keep-mib 16`
policy or `ERTLM_GPU_FULL=1` to keep every 16-bit matrix. Measured with
Qwen3.5 0.8B (BF16, Q8_0) and Qwen3.6 27B (Q4_K_M), CPU and GPU: the top token
agrees at every position, and the KL divergence stays below 1e-2. The
remaining difference is probably mostly the rounding of activations, which
both do differently (llama.cpp per 256 values for K-quants, ErtLM per 32);
with BF16 weights, where neither rounds weights, it is below 1e-3.

Measured again on 2026-12-23, after the kernels changed (AVX2 on a Ryzen 9
5900XT, HIP, and CUDA through ZLUDA), with the code before and after against
one reference (llama.cpp at `6e57182`), 50 positions of plain text, token
by token and as one prompt; the worst KL divergence over the positions:

| Model | Device | Before | After |
|---|---|---|---|
| Qwen3.5 0.8B Q8_0 | CPU | 2.5e-3, 4.2e-3 | 2.8e-3, 3.7e-3 |
| | CPU, `--exact` | 2.4e-3, 2.4e-3 | 2.4e-3, 2.4e-3 |
| | HIP | 2.4e-3, 2.4e-3 | 2.4e-3, 2.4e-3 |
| | CUDA (ZLUDA) | | 2.4e-3, 2.4e-3 |
| Qwen3.6 27B Q4_K_M | CPU | 4.6e-3, 5.0e-3 | 4.5e-3, 4.5e-3 |
| | CPU, `--exact` | 3.6e-3, 3.6e-3 | 3.6e-3, 3.6e-3 |
| | HIP | 4.2e-3, 3.6e-3 | 4.5e-3, 3.6e-3 |
| | CUDA (ZLUDA) | | 4.6e-3, 3.6e-3 |

With the 27B model the top token agrees at every position; with the small
one a single position, a near tie (KL 1e-3 to 2e-3), has another top token
in some of the configurations, before and after alike.

A position can be much less stable than that, which is worth knowing
before reading a difference as a fault. In a prompt in chat format, at the
token `assistant` after `<|im_start|>`, the small model's two candidates
(a line break and `<think>`) are close: ErtLM with f32 activations (the
exact CPU kernels and both GPUs) differs from llama.cpp by a KL of 0.19
there and names the other token, and with 8-bit activations by 2.5e-3 to
7e-2 depending on the pass. llama.cpp rounds the activations of a product
with Q8_0 weights to 8 bits per 32 values, as ErtLM's CPU does, so those two
agree best. The code before the changes gives the same figures.

## Problems found in llama.cpp

Problems of the reference itself, met while making test data. The test
models are shaped around them; keep that in mind before changing a test
model's sizes.

### The cache constructor hangs when a model's head size equals its indexer key size

- Seen with llama.cpp at commit `6e57182` (2026-12-19), DeepSeek V4 and V4.1
  (`deepseek4`, `deepseek41`, which use the DSV4 cache), on the CPU.
- Symptom: `llama_init_from_model` never returns; the process runs at 100%
  of one core after logging `llama_kv_cache: size = 0.00 MiB (256 cells,
  0 layers, ...)` for the non-window cache.
- Cause, in `llama_kv_cache::llama_kv_cache` (`src/llama-kv-cache.cpp`, near
  line 318): when `model.lid_k_hdmd()` and `hparams.n_embd_head_k_full ==
  hparams.indexer_head_size`, the key rotation is enabled with `n_rot_k = 64`
  and grown by `while (n_embd_head_k_all % (2*n_rot_k) == 0) n_rot_k *= 2;`.
  For the DSV4 cache's non-window part every layer is filtered out, so
  `n_embd_head_k_all` stays 0; `0 % x == 0` always holds, the loop doubles
  `n_rot_k` until the `int` overflows (undefined behaviour) and in practice
  never ends. The other branch of the same setup requires
  `n_embd_head_k_all > 0`; this one does not.
- Real models are not affected: DeepSeek V4 Flash has heads of 512 values
  and indexer keys of 128.
- How the tests avoid it: the small models of `crates/ertlm/tests/deepseek4.rs`
  and `deepseek41.rs` have heads of 32 values (`Shape::HEAD_DIM`) and indexer
  keys of 64 (`Shape::INDEXER_DIM`), so the condition is false. Any sizes
  that differ avoid it; equal sizes make making the reference
  (`tools/llama_logits.cpp`) hang. ErtLM itself has no such constraint.

### Ties in top-k choices

Not a bug, but a difference to know: llama.cpp's `ggml_top_k` orders equal
scores as `std::partial_sort` happens to, and ErtLM keeps the earlier
blocks. DeepSeek V4's indexer weights can be negative, so blocks can score
exactly 0; with few indexer heads such ties at the edge of the kept blocks
are frequent. The DeepSeek test models use 16 indexer heads
(`Shape::INDEXER_HEADS`) so that a block scores 0 only when all 16 products
are negative, which makes these ties rare enough not to occur in the tests.

## Benchmarks

`cargo bench -p ertlm` runs `tokenizer` (encoding and decoding on a
synthetic vocabulary) and `model` (prompt and generation of a synthetic
`qwen35` model). The harness (`benches/support`) has no dependencies and is
set by environment variables:

| Variable | Default | |
|---|---|---|
| `ERTLM_BENCH_TIME` | `1` | Seconds each case is measured for |
| `ERTLM_BENCH_FORMAT` | `table` | `table`, or `json` (one object per line) |
| `ERTLM_BENCH_ONLY` | | Only the cases whose `group/case` contains this |
| `ERTLM_BENCH_DEVICE` | `cpu` | The device of the model benchmarks |

`crates/ertlm/examples/matmul.rs` measures products with a
real model's tensors instead, and `ertlm bench MODEL` a whole model.

### CPU kernel measurements (2026-12-22)

(Of kernels written for the processor, which are gone.)

The original commit (`933c9f5`) and the optimized build were benchmarked
separately on the same macOS AArch64 environment, Rust 1.100.1, ten CPU
threads. Both use the synthetic 8-layer, hidden-size-1024 model of
`benches/model.rs`. Each benchmark used `ERTLM_BENCH_TIME=1` and reports
the median after warm-up.

| Quantization | Workload | Original (tok/s) | Optimized (tok/s) | Speedup |
|---|---|---:|---:|---:|
| Q8_0 | 128-token prompt | 245.43 | 1962.40 | 8.00x |
| Q8_0 | Generation | 127.39 | 325.22 | 2.55x |
| Q4_0 | 128-token prompt | 247.18 | 1739.96 | 7.04x |
| Q4_0 | Generation | 91.14 | 368.31 | 4.04x |

For the uneven eight-expert workload (120 routed expert-token pairs),
the unweighted scheduler in the already SIMD-optimized build took
23.359 ms, and the final weighted scheduler took 11.051 ms (2.11x).
For 32,768 visible positions with head dimension 128, the materialized
attention reference took 2.636 ms and the tiled kernel 1.277 ms (2.06x).
The latter uses a fixed 64-row tile per head rather than a score vector of
32,768 floats, not counting the cache itself. Neither timing is an
end-to-end model token rate.

The IQ4_XS packed kernel processed 32.77 billion weight elements per
second, compared to 4.68 billion for unpacking and then using the
optimized dot product (a 4096-column row, one thread).

These are synthetic CPU results, not measurements of real GGUF models,
discrete GPUs, power consumption or process-wide peak RSS. CPU kernels
also serve the host side of GPU inference, but its performance must be
measured on the actual device. The Metal feature compiled in this
environment; the hardware-required test could not run because no Metal
device was accessible. The x86-64 target was compile-checked, not timed.

`cargo run --release -p ertlm-device --example operations` measures the GPU's
operations at the sizes of common models, and `--example products` matrix
products by type and size, on each GPU. Many GPUs raise their clocks only
after some time under load (an RX 9060 XT ran the same attention in 41 and in
18 ms), so both work for up to a second before they measure.

### With the kernels written in Mibri (2026-12-25)

`ertlm bench` (fixed pseudo-random prompt, greedy), release builds, tokens
per second, prompt / generation. "Before" is commit 8a6f984 with its
hand-written kernels, on the same machine and day.

RX 9060 XT (16 GB) with a Ryzen 9 5900XT, Vulkan now, HIP before, the lower of two
runs each:

| Model | Prompt | Before | Now |
|---|---|---|---|
| Qwen3.5 0.8B Q8_0 | 512 | 11620 / 214 | 9636 / 231 |
| | 8192 | 13147 / 209 | 10241 / 226 |
| | 65536 | 6312 / 143 | 5262 / 110 |
| Qwen3.6 27B Q4_K_M | 2048 | 637 / 12.2 | 632 / 9.1 |
| Qwen4 35B UD-Q8_K_XL | 2048 | 1084 / 114 | 1461 / 91 |
| | 8192 | 1762 / 111 | 2009 / 91 |

Apple M5 (32 GB), Metal both times, with other programs running (the better of two
runs for the small model, one for the large):

| Model | Prompt | Before | Now |
|---|---|---|---|
| Qwen3.5 0.8B Q8_0 | 4096 | 2782 / 93 | 2111 / 110 |
| Qwen3.6 27B Q4_K_M | 256 | 33 / 5.1 | 55 / 5.4 |

What is behind the losses on the AMD card: generation with the CPU's help runs at
lower clocks through Vulkan, and each wait for the GPU takes longer (see "Which
device" in architecture.md). The same kernels through HIP, compiled before, gave
11.4 tok/s with the 27B model. Prompts of the small model take less than the second the
card needs to raise its clocks (the second run with 8192 tokens gave 12635). With 65536
tokens the attention is slower than the former kernel, which kept sums in the matrix
units' registers.

Logits against llama.cpp (the references of the tables above): the same as
the CPU's and the former kernels' within their spread. Worst KL divergence
over 50 positions of plain text as one prompt: 3.6e-3 with the 27B model (3.6e-3
before) and 2.4e-3 with the 0.8B one.

### End-to-end measurements (2026-12-24)

GPU figures from here on are those of the hand-written HIP, CUDA and Metal
kernels that the Mibri ones replaced.

`ertlm bench` (a fixed pseudo-random prompt, greedy generation), release
builds, the code at `93a0d64` against the code after the changes to the
kernels, the sampler, the engine's steps and the GPU's memory handling,
built and run on the same machine in alternating rounds. Each figure is
the range of two rounds; tokens per second, prompt and generation.

Apple M5, Qwen3.5 0.8B Q8_0, `--context 8192`:

| Device | Prompt tokens | Prompt before | Prompt after | Generation before | Generation after |
|---|---:|---:|---:|---:|---:|
| CPU | 512 | 451-453 | 490-500 | 71.6-74.2 | 90.7-91.2 |
| CPU | 2048 | 386-391 | 452-458 | 68.5-69.2 | 84.9-85.6 |
| Metal | 512 | 732-746 | 821-825 | 40.3-40.4 | 90.5-90.6 |
| Metal | 2048 | 587-589 | 744-746 | 38.6-38.8 | 84.7-85.7 |
| Metal | 4096 | 441-443 | 622-628 | 36.8-36.9 | 70.2-80.5 |

(With Metal, generation was slower than on the CPU before: every product
of a single token went to the GPU and back. Batches of fewer than 16
tokens now stay on the CPU.)

Ryzen 9 5900XT and Radeon RX 9060 XT 16 GB (HIP, ROCm 7.2; CUDA through
ZLUDA v7-preview.25 on the same card):

| Model | Device | Prompt tokens | Prompt before | Prompt after | Generation before | Generation after |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5 0.8B Q8_0 | CPU | 512 | 225-234 | 298 | 35.3-35.4 | 40.6-41.3 |
| | CPU | 2048 | 218-219 | 274-277 | 30.7 | 37.6-37.9 |
| | HIP | 512 | 7798-7890 | 7785-7841 | 186-199 | 202-204 |
| | HIP | 8192 | 11922-11939 | 11807-11823 | 193.4-193.6 | 196.4-197.1 |
| | CUDA (ZLUDA) | 512 | 1114-1146 | 4088-4106 | 204.7-204.8 | 207.4-208.0 |
| Qwen3.6 27B Q4_K_M | CPU | 64 | 7.9-8.4 | 10.2-10.5 | 2.05 | 2.39-2.43 |
| | HIP | 2048 | 229-241 | 298-299 | 5.66-5.67 | 5.93-5.95 |
| | CUDA (ZLUDA) | 2048 | 145-146 | 202 | 5.65-5.70 | 5.91-5.98 |
| Qwen4 35B A3B (UD-Q8_K_XL) | HIP | 8192 | 2021 | 2150-2165 | 52.6-53.7 | 56.7-57.1 |
| | CUDA (ZLUDA) | 8192 | 932-986 | 1060-1061 | 54.1-54.3 | 57.7-58.1 |

Read with these in mind:

- The one figure that went down: the small model's prompt on HIP, by 1%
  at 8192 tokens. A step now runs on a worker thread of the CPU pool
  (which is what makes single-token steps faster), and the first use of
  that thread's allocator costs page faults in the copy of the recurrent
  states at the end of the prompt (0.55 instead of 0.33 ms per call, 36
  calls, by `--gpu-profile`). It is a cost of the first request of a
  process.
- The first run of a large model after another large one reads the file
  from disk again (the two do not fit the page cache together), and its
  prompt time measures the disk: Qwen4's first round before the change
  gave 554 tokens per second for that reason and is left out.
- The 27B model does not fit the GPU's memory whole (16.8 GB of weights,
  16 GB of memory): the matrices left in RAM are multiplied on the CPU in
  both builds, which bounds its speed on the GPU.

### Prefill and decode evaluation (2026-12-24)

Release builds of `fe36f9f` and the working tree, Rust 1.100.1. Each figure
is the median of three alternating processes per build. The OS page cache
was allowed to warm naturally. Each ErtLM run used the same synthetic
token sequence, greedy selection, `--prefix-cache 0 --draft 0`, and the
default prefill chunk. Decode counts transitions after the first token.

| Model and device | Prompt / output tokens | Prefill before → after | Decode before → after |
|---|---:|---:|---:|
| Qwen3.5 0.8B Q8_0, Apple M5 CPU | 512 / 96 | 487.9 → 499.7 | 85.99 → 88.41 |
| Qwen3.5 0.8B Q8_0, Apple M5 CPU | 2048 / 96 | 435.7 → 473.8 | 84.59 → 87.15 |
| Qwen3.5 0.8B Q8_0, Apple M5 Metal | 512 / 96 | 838.8 → 914.4 | 89.09 → 91.43 |
| Qwen3.5 0.8B Q8_0, Apple M5 Metal | 2048 / 96 | 734.2 → 821.5 | 82.46 → 86.45 |
| Qwen4 35B UD-Q8_K_XL, RX 9060 XT HIP | 2048 / 128 | 1567.6 → 1915.7 | 41.91 → 42.08 |
| Qwen4 35B UD-Q8_K_XL, RX 9060 XT HIP | 8192 / 128 | 2343.7 → 2382.8 | 41.15 → 41.56 |

Rates are tokens per second. The Mac used a 4096-token context. The HIP
workstation used a Ryzen 9 5900XT, 64 GB RAM, a 16 GB RX 9060 XT, and a
16384-token context. The 2048-token HIP prefill ranges were 1530.7–1572.1
and 1902.7–1921.6 tok/s. At 8192 tokens the first baseline run measured
1959.7 tok/s. The next two and all three candidate runs were within 2% of
2344 tok/s. The candidate immediately before batching pinned transfers
measured 1582.7 and 2344.8 tok/s at the two prompt lengths. Batching one
layer's DMA copies into a single submission accounted for most of the
2048-token improvement.

On the desktop, Qwen3.5 0.8B Q8_0 with 2048 prompt tokens on the x86-64
CPU improved from 276.6 to 297.3 tok/s prefill and 37.82 to 38.00 tok/s
decode. With 512 prompt tokens and CUDA through ZLUDA, the same model
measured 4442.3 to 4450.6 tok/s prefill and 206.86 to 207.14 tok/s decode.
These figures are medians of three invocations per build, with 96 output
tokens and a 4096-token context. The CUDA build also ran Qwen4 35B on ZLUDA
at 1179.7 tok/s prefill and 79.47 tok/s decode on the synthetic 2048-token
prompt with `--draft 0 --lookup-draft 3`, accepting all 89 checked guesses
in that run.

The Mac CPU profile placed the quantized dot product and Gated DeltaNet
among the hottest frames. The CPU changes preserve the order of the
recurrence's arithmetic and remove copies and separate passes over its
state. An AArch64 i8mm experiment passed the quantized arithmetic tests
but fell from 444.7 to 423.1 tok/s at 2048 tokens and was discarded. A
64-token Metal tensor tile also passed the reference tests and was
slower than the existing 32-token tile. The measured chunk sweep on
Metal gave 820, 830, 900 and 836 tok/s for 256, 512, 1024 and 2048 tokens
per chunk, with one warmup and three measured runs per setting.

On this Mac, InferSSD 261222.730 processed the same Qwen3.5 checkpoint
and 512/2048-token sequences at 2602/2628 tok/s and decoded at 104/106
tok/s after adjusting the denominator to the same 95 decode transitions.
Its Metal backend used full layer offload and flash attention. Its server
reported zero cached prompt tokens in every measured sample. In that
comparison ErtLM ran the recurrence and attention on the CPU. Current
[InferSSD release](https://github.com/wici-ai/inferssd/releases/tag/261222.730)

The Strata 0.2.40 update feed selects engine 0.1.89 for the Qwen4 GGUF
and gfx1200 combination, and 0.1.91 for the Flash-Next geometry. The
Qwen4 engine used a trunk pack derived from the same GGUF, the same PLE
shard, the stock expert profile, its default `fp16` KV, and `--spec 2`
with its built-in suffix lookup. Its packer rounded 222 dense tensors to
BF16. Median prefill/decode rates across three processes were 1111/62.0
tok/s at 2048 tokens and 1416/62.1 tok/s at 8192 tokens, as reported by
Strata. Strata counts one fewer prompt token in prefill and reports all
128 output tokens in its decode rate. This compares the available precision
and cache policies of both engines on the same machine. Basalt 0.11.0
requires Blackwell for its NVFP4 kernels, so neither test machine can
supply a corresponding result.
[Strata 0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40)
[Basalt 0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0)

The Qwen4 HIP sweep crossed MTP limits of 0 and 1 with prompt lookup
limits of 0, 1, 3 and 7. Every configuration ran twice on a loaded model
with prefix reuse off. The first and second runs can have different expert
residency. Both ran for 128 output tokens.

| `--draft` | `--lookup-draft` | Synthetic 2048-token prompt, decode tok/s | 131-token prose prompt, decode tok/s |
|---:|---:|---:|---:|
| 0 | 0 | 41.8 / 47.2 | 36.1 / 41.0 |
| 0 | 1 | 63.1 / 78.6 | 40.6 / 40.7 |
| 0 | 3 | 80.2 / 111.5 | 40.3 / 41.5 |
| 0 | 7 | 94.5 / 135.4 | 49.5 / 36.9 |
| 1 | 0 | 58.2 / 71.9 | 40.1 / 42.8 |
| 1 | 1 | 62.3 / 79.0 | 44.4 / 45.9 |
| 1 | 3 | 80.7 / 114.2 | 42.9 / 35.7 |
| 1 | 7 | 93.5 / 135.6 | 48.0 / 44.4 |

The synthetic completion had long runs of the same token. With lookup up
to seven tokens and MTP disabled, both runs accepted all 103 candidates.
On the prose case with the same settings, the first run accepted 67
candidates and the second accepted zero. Lookup was opt-in then (it is adaptive now for
greedy Qwen4 with drafting). The
separate synthetic fixture test compares generated output with and without
lookup under greedy selection and seeded sampling.

At 8192 prompt tokens, three repetitions with `--draft 0 --lookup-draft 7`
on one loaded Qwen4 HIP model measured 2336/96.6, 2762/118.7 and
2777/123.0 tok/s for prefill/decode. Each verified all 104 candidates.
With a 65536-token context, a 32768-token prompt and 32 output tokens
completed on both KV formats. Single runs measured 2294/27.7 tok/s for
f16 and 2646/31.5 tok/s for Q8 KV, with drafting disabled in both.

The 50-position Qwen3.5 0.8B Q8_0 plain-text reference from llama.cpp
`6e57182` gave identical reports for the before and after ErtLM builds on
Apple M5. The largest KL divergence versus the reference was 0.00232 on
CPU and 0.00235 on Metal. CPU agreed on 49 of 50 top tokens for both passes.
Metal agreed on 49 of 50 in decode and 50 of 50 in prefill. The changed
Gated DeltaNet path also passed the direct f64 architecture tests and the
tests for continuing from a snapshot or rewinding a speculative pass.
On eight short English and Japanese chat prompts covering arithmetic,
lookup and comparison, the same model generated identical text before
and after on Metal. A strict answer-prefix check passed five cases in
both builds. One other response gave the correct fact in a full sentence.

A separate 30-position Qwen4 35B UD-Q8_K_XL prompt, scored against the
same llama.cpp revision, produced identical reports before and after on
HIP with default weight placement. Disabling GPU weight compaction with
`--gpu-full-weights` reduced the logit divergence on this prompt. It also
changed the top token at additional decode positions.

| Qwen4 configuration | Decode median / max KL | Prefill median / max KL | Top-1 match, decode / prefill |
|---|---:|---:|---:|
| HIP default, before and after | 0.0301 / 0.193 | 0.0333 / 0.162 | 27 / 29 of 30 |
| HIP full weights | 0.0100 / 0.0588 | 0.00859 / 0.0785 | 25 / 29 of 30 |
| CUDA through ZLUDA, default | 0.0334 / 0.190 | 0.0315 / 0.138 | 28 / 28 of 30 |

The full-weight configuration ran the synthetic 2048-token test at
1546/33.1 tok/s prefill/decode. Preserving 16-bit matrices of up to 1, 2
and 8 Mi elements produced 1462/39.0, 1635/38.6 and 1592/35.6 tok/s,
respectively, in single runs after a weight reload. The 2 and 8 Mi element
thresholds lowered max decode KL to 0.0829 and 0.0684 on the reference
prompt. All three thresholds gave up prefill and decode speed compared
with default compaction, so the default placement policy is retained.

These logits and the short chat checks measure numeric agreement and
limited output parity. A comparison of task accuracy across runtimes
requires a broader prompt set and controlled model conversions.

## Audits

Besides the tests, changes are audited by reading: candidate problems are
collected, numbered, and each verified (by tracing the code, running it, or
the specifications) before it is fixed, and the fixes come with tests
of what was wrong.

### An earlier Apple Silicon and ROCm comparison

With the former kernels.

The release build used Qwen3.5-0.8B Q8_0, a 512-token prompt, a 512-token
prefill chunk, 128 generated tokens, and a 1024-token context. Prefix
caching and speculative decoding were disabled. The values include the
first prompt's pipeline setup and all host operations.

| Device | Prompt (tok/s) | Generation (tok/s) |
|---|---:|---:|
| Apple M5, CPU | 56.7 | 23.65 |
| Apple M5, Metal | 419.9 | 36.13 |
| Radeon RX 9060 XT, ROCm | 10330.5 | 207.60 |

The Metal path used synchronous submissions around CPU attention and
recurrent state. ROCm kept those operations and their tensors on the GPU
for this model. These figures describe end-to-end performance on two
different machines. CUDA was built and linked for SM80 without an NVIDIA
GPU available for timing.

With an independent llama.cpp CPU reference for Qwen3.5-0.8B Q8_0, Metal
matched the top token at all 33 positions both when fed one token at a time
and when run as a single prompt. Its worst KL divergence was 0.0135, and
the exact ErtLM CPU run's was 0.0136.

The NemoChonk tests compare synthetic Nano- and Flash-style logits with
llama.cpp. The published Nano and Flash GGUF headers also supplied their
actual Tekken vocabularies for a direct token-ID comparison. The cases
included right-aligned numeric groups, Unicode and bracketed control text.

### With Mibri 0.3.0 and the crates rearranged (2026-12-26)

RX 9060 XT (16 GB) with a Ryzen 9 5900XT, Vulkan, `ertlm bench` with defaults,
alternating runs of commit 9f05bfe ("before") and the code after it, two each,
tokens per second, prompt / generation:

| Model | Prompt | Before | After |
|---|---|---|---|
| Qwen4 35B UD-Q8_K_XL | 2048 | 1372, 1478 / 91, 96 | 1505, 1504 / 94, 97 |
| | 8192 | 1980, 2033 / 92, 91 | 2038, 2036 / 97, 96 |
| Qwen3.6 27B Q4_K_M | 2048 | 539, 631 / 9.8, 10.0 | 633, 633 / 12.7, 12.8 |
| Qwen3.5 0.8B Q8_0 | 8192 | 10305, 10254 / 227, 227 | 10214, 10193 / 227, 229 |

The 27B's gain is the smaller reserve and shorter passes of dense models (see
"The reserve" in [architecture.md](architecture.md)). The logits against llama.cpp are the same as before
to every digit printed (0.8B on the CPU and through Vulkan, 27B through Vulkan; worst KL 2.35e-3,
2.38e-3 and 3.56e-3, the top token right at all 50 positions).

### Without a backend for the processor (2026-12-26)

Commit a1541ab ("before", with `HostBackend` and Mibri 0.3.0) and the code after it with Mibri
0.5.0, release builds, `ertlm bench`, tokens per second, prompt / generation:

| Device | Model | Prompt | Before | After |
|---|---|---|---|---|
| Ryzen 9 5900XT | Qwen3.5 0.8B Q8_0 | 512 | 527 / 45 | 589 / 41 |
| | Qwen3.6 27B Q4_K_M | 64 | 17 / 2.5 | 13 / 2.5 |
| | Qwen4 35B UD-Q8_K_XL | 128 | 18 / 11.3 | 35 / 10.5 |
| Apple M5, processor | Qwen3.5 0.8B Q8_0 | 512 | 923 to 1361 / 117 | 572 to 717 / 91 |
| Apple M5, Metal | Qwen3.5 0.8B Q8_0 | 512 | 2633 / 127 | 2614 / 123 |
| RX 9060 XT, Vulkan | Qwen3.5 0.8B Q8_0 | 512 | 11549 / 243 | 11509 / 244 |
| | Qwen3.6 27B Q4_K_M, 6% of it in RAM | 256 | 388 / 13.3 | 382 / 12.8 |
| | Qwen4 35B, a question of 34 tokens | 34 | 92 / 53 | 63 / 51 |
| RX 9060 XT, HIP | Qwen3.5 0.8B Q8_0 | 512 | 8780 / 201 | 8389 / 188 |

What is slower: short prompts of some dozen tokens that the processor computes, and
Apple's processor, whose dot products (`sdot`) Cranelift does not know.

The logits against llama.cpp (50 positions, on the processor, Vulkan and HIP): the top token is right at all
positions but one (0.8B on the processor, one token at a time), the worst KL is 2.4e-3 for 0.8B and 4.8e-3 for 27B
(5.6e-3 for 0.8B on the processor, one token at a time).

What held it back when it was first run on Mibri 0.4.0 as it was, on the
processor: 50 / 12 with 0.8B on the M5. And, on the card, 241 instead of 434 at prompts of 512
tokens with Qwen4, because buffers for streaming had moved from the card's memory
to the host's (see "Memory" in [architecture.md](architecture.md)).

### Defaults (2026-12-28)

With Mibri 1.0.0, release builds. RX 9060 XT (16 GB) with a Ryzen 9 5900XT through Vulkan unless said otherwise.

Mibri 1.0.0 against 0.5.0 (commit b06f841), the same settings, medians of alternating runs, tokens per second, prompt / generation:

| Device | Model | Prompt | 0.5.0 | 1.0.0 |
|---|---|---|---|---|
| Vulkan | Qwen3.5 0.8B Q8_0 | 8192 | 10107 / 229 | 10087 / 228 |
| | Qwen3.6 27B Q4_K_M | 2048 | 599 / 12.0 | 617 / 11.7 |
| Ryzen 9 5900XT | Qwen3.5 0.8B Q8_0 | 512 | 567 / 40.8 | 577 / 40.6 |
| Apple M5, Metal | Qwen3.5 0.8B Q8_0 | 2048 | 2355 / 115 | 2216 / 113 |
| Apple M5, processor | Qwen3.5 0.8B Q8_0 | 512 | 643 / 81.5 | 667 / 84.1 |

What caches store, over 1798 tokens of `docs/api.md` (`examples/logits.rs`, passes of 512). The last column compares f16 with itself in
passes of 384, which shows how much of a difference is chance:

| Model | Perplexity f16 / q8 | Mean KL of q8 to f16 | Mean KL of f16 in other passes |
|---|---|---|---|
| Qwen3.5 0.8B Q8_0 | 21.494 / 21.498 | 7.1e-5 | 6.7e-7 |
| Qwen3.6 27B Q4_K_M | 8.116 / 8.109 | 7.7e-5 | 0 |
| Qwen4 35B UD-Q8_K_XL | 5.983 / 5.971 | 1.1e-2 | 4.3e-3 |

After 25,000 tokens of text the 27B model answered at 8.5 instead of 7.1 tok/s and read them at 456 instead of 475. Qwen4 read and
answered as fast either way (1718 against 1746 and 41 against 42, whose single runs spread from 37 to 58 with
the guesses that were right).

Three questions in one conversation of 9500 tokens over HTTP, seconds to the first text of each answer, commit
b06f841 with `--device vulkan` against now without any option:

| Model | Before | Now |
|---|---|---|
| Qwen3.6 27B Q4_K_M | 16.6, 16.4, 16.5 | 17.9, 0.50, 0.54 |
| Qwen4 35B UD-Q8_K_XL | 5.4, 5.6, 5.4 | 5.3, 0.34, 0.26 |

Settings that were looked at and stay (tokens per second, prompt / generation):

| | | |
|---|---|---|
| 27B, prompt of 4096 | default (reserve 1.25 GiB, floor 1.5) | 641 / 11.3 |
| | reserve 1.0 | 632 / 7.0 |
| | reserve 1.5 (q8) | 589 / 11.5 |
| | floor 0.5 | 630 / 6.5 |
| | `--gpu-copy-tokens 8` | 636 / 11.3 |
| Qwen4, 4500 tokens of text | default (one guess, lookup) | 1945 / 43.6 |
| | no guesses | 1986 / 34.7 |
| | two guesses | 1885 / 41.2 |
| M5, Metal, prompt of 4096 | passes of 512, 1024, 2048 | 2074, 2145, 2133 |
| Ryzen, prompt of 2048 | passes of 512, 1024, 2048 | 427, 436, 465 |
| M5, processor, prompt of 512 | 4, 6, 8, 10 threads | 383, 539, 664, 701 |

### With Mibri 2.0.0 (2026-12-29)

Commit 3f40a5d with Mibri 1.0.1 ("before") and the code after it with Mibri 2.0.0, release builds in alternating
runs, one untimed run first, medians, tokens per second, prompt / generation. RX 9060 XT (16 GB) with a Ryzen 9 5900XT, and an Apple M5:

| Device | Model | Prompt | Before | After |
|---|---|---|---|---|
| Vulkan | Qwen3.5 0.8B Q8_0 | 8192 | 14743 / 234.6 | 14749 / 235.5 |
| | Qwen3.6 27B Q4_K_M | 2048 | 616 / 12.5 | 625 / 12.5 |
| | Qwen4 35B UD-Q8_K_XL | 4096 | 1866 / 146 | 1873 / 149 |
| HIP | Qwen3.5 0.8B Q8_0 | 512 | 12907 / 204.4 | 12712 / 204.3 |
| CUDA (ZLUDA v7-preview.29) | | 512 | 6264 / 192.2 | 6272 / 191.6 |
| Metal | | 2048 | 2291 / 120.6 | 2293 / 120.9 |
| Ryzen 9 5900XT | | 512 | 599 / 41.4 | 678 / 42.9 |
| Apple M5, processor | | 512 | 718 / 97.9 | 742 / 102.1 |

Products with one token on processors (`examples/engines.rs` of `ertlm-kernels`, 2048 x 2048, microseconds). Q8_0 as this model has it is bound by the
memory on the Ryzen. Most of the gain on the M5 is Mibri's, which knows its products of bytes now; that of the types
that are not Q8_0, Q4_0 or Q4_K is that of `CodedRuns` (see "Kernels on the processor" in [architecture.md](architecture.md)):

| | F16 | Q8_0 | Q4_0 | Q4_1 | Q2_K | Q3_K | Q4_K | Q6_K | IQ4_XS | IQ1_S | IQ2_XXS | IQ3_XXS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M5, before | 179 | 56 | 54 | 106 | 83 | 91 | 61 | 66 | 379 | 310 | 582 | 674 |
| M5, after | 52 | 34 | 36 | 46 | 48 | 63 | 38 | 57 | 248 | 114 | 159 | 159 |
| Ryzen, before | 31 | 28 | 36 | 47 | 47 | 54 | 34 | 37 | 153 | 184 | 250 | 261 |
| Ryzen, after | 22 | 28 | 33 | 34 | 32 | 42 | 33 | 35 | 73 | 51 | 71 | 81 |

The logits of 206 positions (`examples/logits.rs`, the text of `docs/cli.md` as one prompt) equal those of the code before to the last
bit through Vulkan, for all three models. On the processor the top token is the same at all positions, and the worst KL divergence 1.9e-4 (0.8B).
