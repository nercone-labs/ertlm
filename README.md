# ErtLM
Run Large-scale LLMs on Consumer Hardware 

## Overview

A runtime for large language models in GGUF files, written in Rust, aimed at
running big open-weight models on consumer hardware.

- A library (`ertlm`), a command (`ertlm`) and an HTTP server with three APIs:
  ErtLM's own REST API, an OpenAI-compatible API (chat completions,
  completions, models) and an Anthropic-compatible API (messages, token
  counting), with streaming, tool calls and reasoning. Every answer tells its
  speeds, cache hit rate and waiting time.
- A [web interface](docs/web-ui.md) at the server's address to chat with the model.
  It is a part of the program and loads nothing from anywhere else.
- Runs on the CPU and on GPUs, through Vulkan, CUDA, HIP (ROCm) or Metal. The
  kernels are one source for all of them, written in Rust with
  [Mibri](https://github.com/nercone-dev/mibri); one binary serves every
  device and needs no SDK to build. The device is chosen at load time. Those for
  the CPU are compiled with the program, so that it is fast where a system lets programs make no code.
- Reads every ggml quantization type, decoding them bit for bit like ggml.
  Kernels decode every format as they run.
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
| `deepseek4` | DeepSeek V4 Pro, DeepSeek V4 Flash | CPU and GPU (experts that do not fit in VRAM run on the CPU); output checked against llama.cpp (V4 Flash) |
| `deepseek41` | DeepSeek V4.1 Flash | CPU and GPU (experts that do not fit in VRAM run on the CPU); output checked against llama.cpp (V4.1 Flash 1214) |
| `nemochonk` | Mistral 5 Nano and Flash Preview (canonical llama.cpp GGUF) | CPU and GPU; text and tools. Synthetic logits checked against llama.cpp |

## Performance

Measured on a Ryzen 9 5900XT (64 GB DDR4-3200) with an RX 9060 XT (16 GB)
through Vulkan. Qwen4 35B A3B UD-Q8_K_XL (58 GiB, most experts in RAM),
defaults, tokens per second:

| Prompt length | Prompt | Generation (200 tokens) |
|---|---|---|
| 2K | 1282 | 93 |
| 8K | 1280 | 84 |
| 32K | 1351 | 84 |
| 64K | 1489 | 69 |
| 128K | 1240 | 45 |
| 256K | 1229 | 33 |

The synthetic prompt yields repetitive text with a high acceptance rate for
draft tokens, so ordinary prose is slower. Throughput also depends on which experts
are already in VRAM and whether the first steps pay for compilation and
allocation. Use `bench --tokens-file` for a fixed workload of your own.

See [.docs/testing.md](.docs/testing.md#benchmarks) for the method and more.

## Requirements

- Linux, macOS, FreeBSD or Android (x86_64, AArch64)
- Rust 1.98+
- For a GPU, only its driver: Vulkan 1.3, CUDA, ROCm 6 or later (HIP), or
  macOS (Metal). FreeBSD and Android use Vulkan. For these two, only the build
  is checked so far.

## Installation

```bash
cargo install ertlm-cli
```

GPU support is included and looks for drivers when the program runs. For a
build without it:

```bash
cargo install ertlm-cli --no-default-features --features precompiled
```

The best GPU is used if there is one, and the processor otherwise. See
[Choosing a device](docs/cli.md#choosing-a-device)
and [NemoChonk GGUF support](docs/cli.md#mistral-5-nano-and-flash-preview).

## Usage

```bash
ertlm chat Qwen3.6-27B-Q4_K_M.gguf
```

```bash
ertlm serve Qwen3.6-27B-Q4_K_M.gguf --port 8080
```

Then open <http://127.0.0.1:8080/> to chat, or ask one of the APIs:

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
