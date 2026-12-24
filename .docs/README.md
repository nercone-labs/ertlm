# Developer documentation

For people (and tools) who change ErtLM. If you only want to use it, read
[docs/](../docs/README.md).

These pages record how the code is arranged and *why*, so a change can keep
the reasons and not just the shape. Where a decision looked wrong at first
sight and a rejected alternative is worth knowing, it is written down.

| Page | About |
|---|---|
| [architecture.md](architecture.md) | Crates, the engine, backends, CPU and GPU kernels, serving; decisions and measurements |
| [testing.md](testing.md) | What the tests check and against what reference; the reference tools; benchmarks |
| [ci.md](ci.md) | Workflows, the GPU builds, releases |

## Getting a working tree

Requirements: Rust 1.95+ (edition 2024). For the GPU backends, ROCm's `hipcc`
(AMD), the CUDA toolkit's `nvcc` (NVIDIA), or Apple Silicon with Xcode
or the Command Line Tools (Metal).

```bash
cargo build                                   # CPU only
cargo test --workspace                        # every test; GPU tests skip without a GPU build
cargo clippy --workspace --all-targets        # CI runs this with -D warnings
cargo fmt --all --check                       # CI runs this
cargo test --workspace --features ertlm-cli/hip    # with the HIP backend (cuda for CUDA)
cargo test --workspace --features ertlm-cli/metal  # on Apple Silicon
cargo bench -p ertlm                          # the benchmarks (see testing.md)
```

On Apple Silicon the x86-64 kernels can be tested too (see
[testing.md](testing.md#x86-64-on-apple-silicon)):

```bash
ROSETTA_ADVERTISE_AVX=1 cargo test --workspace --target x86_64-apple-darwin
```

`--all-features` does not work: `hip` and `cuda` exclude each other.

## Repository layout

```
crates/
  ertlm-quant/      ggml element types: exact decoders, integer and f32 dot products
  ertlm-gguf/       GGUF reader (memory-mapped, bounds-checked) and writer
  ertlm-tokenizer/  byte-level BPE tokenizers from GGUF or tokenizer.json
  ertlm-chat/       chat templates (Jinja), messages, output parsers
  ertlm/            the engine: backends, architectures, sampler, Engine
  ertlm-gpu/        HIP, CUDA and Metal kernels (kernels/) and their safe Rust interface
  ertlm-server/     the HTTP APIs
  ertlm-cli/        the ertlm command
tools/              generators of the reference data the tests compare against
.github/            workflows (callers of nercone-dev/workflows)
docs/               documentation for users
.docs/              this directory
```

## Writing documentation

- User-facing behavior goes in `docs/`, and the reasoning behind it in
  `.docs/`; a decision that changes what a user experiences is written in
  both places.
- Public Rust items carry doc comments that say what the item does and what
  it refuses.
- Describe the code as it is; do not record work phases here.
- A note of the form "X is easy to get wrong" is welcome; it is the most
  useful kind.
