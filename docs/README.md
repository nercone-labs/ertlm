# ErtLM

ErtLM runs large language models stored as GGUF files. It is a Rust library
(`ertlm`), a command (`ertlm`) and an HTTP server with three APIs: ErtLM's own
REST API, an OpenAI-compatible API and an Anthropic-compatible API.

- [Command line](cli.md)
- [HTTP APIs](api.md)
- [Security policy](../SECURITY.md)

## Supported models

| `general.architecture` | Models | Status |
|---|---|---|
| `qwen35` | Qwen3.5, Qwen3.6 27B, Qwen3.8 27B (dense) | runs on the CPU and on GPUs |
| `qwen4exp` | Qwen3.8 Flash Next, Qwen4 35B A3B | runs on the CPU and on GPUs; experts that do not fit in GPU memory run on the CPU |
| `deepseek4` | DeepSeek V4 Pro, DeepSeek V4 Flash | runs on the CPU and on GPUs (its attention runs on the CPU either way, so it is slow for now) |
| `deepseek41` | DeepSeek V4.1 Flash | runs on the CPU and on GPUs (its attention runs on the CPU either way, so it is slow for now) |

On a GPU, weights are placed in its memory as far as they fit, keeping
`--gpu-reserve` free (2 GiB by default) for caches and work buffers; the rest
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

The command is `target/release/ertlm`. It runs models on the CPU.

### With a GPU

For AMD GPUs (HIP, needs ROCm's `hipcc`):

```bash
cargo build --release --features ertlm-cli/hip
```

For NVIDIA GPUs (CUDA, needs `nvcc`):

```bash
cargo build --release --features ertlm-cli/cuda
```

Then run with `--device gpu` (or `gpu:1` for the second GPU). The kernels are
compiled for the GPUs of the building machine; to build for others, set
`ERTLM_HIP_ARCH` (for example `gfx1100,gfx1200`) or `ERTLM_CUDA_ARCH` (for
example `sm_89,sm_90`). The GPU
backend handles the weight types F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K to Q6_K, IQ4_NL and IQ4_XS; a model with other types is refused on the
GPU. The whole model must fit in GPU memory. CUDA builds have not yet been
tested on NVIDIA hardware.

On the CPU, products are computed with activations rounded to 8 bits (as
llama.cpp does); `--exact` uses f32 activations instead.
