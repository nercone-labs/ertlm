# ErtLM

ErtLM runs large language models stored as GGUF files. It is a Rust library
(`ertlm`), a command (`ertlm`) and an HTTP server with three APIs: ErtLM's own
REST API, an OpenAI-compatible API and an Anthropic-compatible API.

- [Command line](cli.md)
- [HTTP APIs](api.md)
- [Web interface](web-ui.md)
- [Security policy](../SECURITY.md)

## Supported models

| `general.architecture` | Models | Status |
|---|---|---|
| `qwen35` | Qwen3.5, Qwen3.6 27B, Qwen3.8 27B (dense) | runs on the CPU and on GPUs |
| `qwen4exp` | Qwen3.8 Flash Next, Qwen4 35B A3B | runs on the CPU and on GPUs; experts that do not fit in GPU memory run on the CPU |
| `deepseek4` | DeepSeek V4 Pro, DeepSeek V4 Flash | runs on the CPU and on GPUs; experts that do not fit in GPU memory run on the CPU |
| `deepseek41` | DeepSeek V4.1 Flash | runs on the CPU and on GPUs; experts that do not fit in GPU memory run on the CPU |
| `nemochonk` | Mistral 5 Nano and Flash Preview | text and tools; runs on the CPU and on GPUs; experts that do not fit in GPU memory run on the CPU |

On a GPU, weights are placed in its memory as far as they fit, keeping
`--gpu-reserve` free (1.25 GiB for models without experts, 2.5 GiB for those with, by
default) for caches and work buffers; the rest
stay in RAM (memory-mapped from the file) and the CPU computes them. For a
mixture-of-experts model the dense weights go first; the experts share what is
left, and the ones used most are moved into GPU memory as the model runs.

A file of any other architecture is refused with an error naming the
supported ones. ErtLM never runs a model with the implementation of a
similar architecture.

Every ggml quantization type (Q4_0 … Q8_K, the K-quants, the IQ types, TQ,
MXFP4, NVFP4) is read; their decoding matches ggml bit for bit.

## Building

```bash
cargo build --release
```

The command is `target/release/ertlm`. It needs Rust 1.98 or later and no GPU
SDK.

### With a GPU

Nothing needs to be said: the best GPU is used if there is one. The kernels are part of the
program and are compiled for the GPU by its driver when they first run, so one build serves every GPU
that Vulkan 1.3, CUDA, HIP (ROCm) or Metal reaches. See
[Choosing a device](cli.md#choosing-a-device).

To leave interfaces out, name the ones to keep:

```bash
cargo build --release -p ertlm-cli --no-default-features --features vulkan
```

Every weight type runs on every device. CUDA has been tested on an AMD card through ZLUDA, not
yet on NVIDIA hardware. On FreeBSD and Android (Vulkan) only the build is
checked.

On the CPU, products of a few tokens are computed with activations rounded to 8 bits (as
llama.cpp does); `--exact` uses f32 activations instead.
