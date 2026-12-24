# ErtLM
Run Large-scale LLMs on Consumer Hardware 

## Overview

A runtime for large language models in GGUF files, written in Rust, aimed at
running big open-weight models on consumer hardware.

- A library (`ertlm`), a command (`ertlm`) and an HTTP server with three APIs:
  ErtLM's own REST API, an OpenAI-compatible API (chat completions,
  completions, models) and an Anthropic-compatible API (messages, token
  counting), with streaming, tool calls and reasoning.
- Runs on the CPU and on GPUs: AMD through HIP and NVIDIA through CUDA, from
  one kernel source, and Apple Silicon through Metal. An architecture is
  written against a shared backend interface. The device is chosen at load time.
- Reads every ggml quantization type, decoding them bit for bit like ggml.
  Short CPU products can use integer SIMD with 8-bit or 16-bit activations.
  Larger batches can share f32 panels across projections on x86-64 and use
  Accelerate on Apple Silicon. GPU kernels decode common formats (Q4_0 to
  Q8_0, Q2_K to Q6_K, IQ4_NL, IQ4_XS) as they run.
- A [separate draft model](docs/cli.md#using-a-smaller-draft-model) can
  propose tokens for the target to verify. The target controls sampling.
  The [prefix cache](docs/cli.md#benchmarks) can also reuse prompt state
  across requests.
- Tokenizers and chat templates are read from the model file and checked
  against Hugging Face's: token ids and rendered prompts match exactly. Text
  from users and tools can never produce control tokens.
- Model files are memory-mapped and checked before use: every shape is
  verified against the architecture, an unknown architecture or a missing key
  is refused, never guessed.
- HTTP through [soyokaze](https://github.com/nercone-dev/soyokaze); the server
  listens on 127.0.0.1 unless told otherwise, with optional API keys.

## Supported models

| `general.architecture` | Models | Status |
|---|---|---|
| `qwen35` | Qwen3.5, Qwen3.6 27B, Qwen3.8 27B | CPU and GPU; output checked against llama.cpp |
| `qwen4exp` | Qwen3.8 Flash Next, Qwen4 35B A3B | CPU and GPU (experts that do not fit in VRAM run on the CPU); output checked against llama.cpp |
| `deepseek4` | DeepSeek V4 Pro, DeepSeek V4 Flash | CPU and GPU (attention on the CPU); output checked against llama.cpp (V4 Flash) |
| `deepseek41` | DeepSeek V4.1 Flash | CPU and GPU (attention on the CPU); output checked against llama.cpp (V4.1 Flash 1214) |
| `nemochonk` | Mistral 5 Nano and Flash Preview (canonical llama.cpp GGUF) | Text and tools. Dense projections use the selected device. Synthetic logits checked against llama.cpp |

## Performance

The earlier long-context measurements below used a Ryzen 9 5900XT
(64 GB DDR4-3200) with an RX 9060 XT (16 GB).
Qwen4 35B A3B UD-Q8_K_XL (58 GiB, most experts in RAM), on the GPU, defaults
unless noted, tokens per second:

| Prompt length | Prompt | Generation (200 tokens) |
|---|---|---|
| 2K | 1483 | 57 |
| 8K | 2225 | 59 |
| 32K | 2518 | 55 |
| 64K | 2460 | 41 |
| 128K | 2045 | 45 |
| 256K | 2084 | 36 |
| 1M (`--kv-cache q8`) | 1021 | 15.5 (64 tokens) |

The synthetic prompt yielded repetitive text with a high acceptance rate
for draft tokens. Ordinary prose in that run reached about 40 tokens per
second, or 44 over 1600 tokens. Throughput also depends on which experts
are already in VRAM and whether the first steps pay for compilation and
allocation. Use `bench --tokens-file` for a fixed workload of your own.

See [.docs/architecture.md](.docs/architecture.md) for the method and more.

## Requirements

- Linux / macOS (x86_64, AArch64)
- Rust 1.95+
- AMD GPUs use ROCm (`hipcc`). NVIDIA GPUs use the CUDA toolkit (`nvcc`).
- Apple Silicon uses macOS and Xcode or the Command Line Tools for building
  the Metal bridge. The kernels are compiled by the Metal driver at run time.

## Installation

```bash
cargo install ertlm-cli
```

With a GPU backend:

```bash
cargo install ertlm-cli --features hip
```

```bash
cargo install ertlm-cli --features cuda
```

```bash
cargo install ertlm-cli --features metal
```

Select Metal with `--device metal`. See [Metal options](docs/cli.md#metal-on-apple-silicon)
and [NemoChonk GGUF support](docs/cli.md#mistral-5-nano-and-flash-preview).

## Usage

```bash
ertlm chat Qwen3.6-27B-Q4_K_M.gguf --device gpu
```

```bash
ertlm serve Qwen3.6-27B-Q4_K_M.gguf --device gpu --port 8080
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

As a library:

```rust
use ertlm::chat::{Conversation, Message, Role};
use ertlm::{Engine, EngineConfig, GenerationRequest, SamplerConfig};

let engine = Engine::load(&EngineConfig::new("Qwen3.6-27B-Q4_K_M.gguf".into()))?;
let conversation = Conversation::new(vec![Message::text(Role::User, "Hello!")]);
let (prompt, mut parser) = engine.chat_prompt(&conversation, "call_")?;
let request = GenerationRequest::new(prompt, 256, SamplerConfig::default());
engine.generate(&request, &mut |text| {
    for event in parser.push(text) {
        println!("{event:?}");
    }
    true
})?;
```

([crates/ertlm/examples/chat.rs](crates/ertlm/examples/chat.rs) is this as a
complete program.) See [the command line](docs/cli.md) and
[the HTTP APIs](docs/api.md) for every option.

## Links
- [docs/](docs/README.md): Documentation for Users
- [.docs/](.docs/README.md): Documentation for Developers/Contributors
- [crates.io](https://crates.io/crates/ertlm/) - Rust crate
- [docs.rs](https://docs.rs/ertlm/) - API reference
