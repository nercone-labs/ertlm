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
cargo build --release -p ertlm-cli --no-default-features --features precompiled,vulkan
```

### Kernels that are compiled with the program

The kernels for the CPU are compiled together with ErtLM (feature `precompiled`, on by default). This takes about a
minute of the build. They are up to twice as fast as those that are compiled when the program runs, and
the only fast ones [where a system lets programs make no code](cli.md#on-the-cpu).

GPUs run kernels equally fast either way, but start sooner with those of the program. Which are compiled is
said by two variables when ErtLM is built:

| Variable | Default | |
|---|---|---|
| `ERTLM_KERNEL_DEVICES` | `cpu` | a list of `cpu`, `metal` and `hip:ARCHITECTURE`, such as `cpu,hip:gfx1200` |
| `ERTLM_KERNEL_TYPES` | F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q2_K to Q6_K, IQ1_S to IQ4_XS | a list of weight types, such as `f32,q8_0,q4_k` |

- `hip:ARCHITECTURE` needs ROCm where ErtLM is built, but no card. (Without it the kernels are compiled at run time as
  before. `cargo build` warns then, `cargo install` does not.) The code runs on cards of that architecture only
  (`rocminfo` names it). The first answer of a small model came at once instead of after 6 seconds, at each start. The code is
  about 11 MB large, and takes some minutes to build.
- `metal` needs Xcode's Metal Toolchain. The first answer came after 0.9 instead of 1.7 to 3.7 seconds, but only once: macOS
  keeps what it compiled. The code is 15 MB large.
- Vulkan and CUDA are not on the list: their drivers compile all kernels themselves, and keep them.

What is not compiled with the program is compiled when it is needed. A list of the types that you use
makes the build faster and the program smaller, and lets it do with less memory: Rust's compiler takes 8.6 GB for the types
above, but 2.1 GB for those of this example. On a computer with 8 GB name the types, or leave out the feature `precompiled`.

```bash
ERTLM_KERNEL_DEVICES=cpu,hip:gfx1200 ERTLM_KERNEL_TYPES=f32,q8_0,q4_k cargo build --release
```

Every weight type runs on every device. CUDA has been tested on an AMD card through ZLUDA, not
yet on NVIDIA hardware. On FreeBSD and Android (Vulkan) only the build is
checked.

On the CPU, products of a few tokens are computed with activations rounded to 8 bits for most types (as
llama.cpp does); `--exact` uses f32 activations instead.
