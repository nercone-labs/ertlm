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
| [ci.md](ci.md) | Workflows, checks for other systems, releases |

## Getting a working tree

Requirements: Rust 1.98+ (edition 2024). The GPU kernels need no SDK.

```bash
cargo build
cargo test --workspace                        # every test; GPU tests run on the GPUs there are
cargo test --workspace --all-features         # the same, and the device kernels on the processor too
cargo clippy --workspace --all-targets        # CI runs this with -D warnings
cargo fmt --all --check                       # CI runs this
cargo bench -p ertlm -p ertlm-compute         # the benchmarks (see testing.md)
```

On Apple Silicon the x86-64 kernels can be tested too (see
[testing.md](testing.md#x86-64-on-apple-silicon)):

```bash
ROSETTA_ADVERTISE_AVX=1 cargo test --workspace --target x86_64-apple-darwin
```

## Repository layout

```
crates/
  ertlm-quant/      ggml element types: exact decoders, integer and f32 dot products
  ertlm-gguf/       GGUF reader (memory-mapped, bounds-checked) and writer
  ertlm-tokenizer/  byte-level BPE tokenizers from GGUF or tokenizer.json
  ertlm-chat/       chat templates (Jinja), messages, output parsers
  ertlm-device/     kernels written with Mibri, device memory and queues, a safe interface
  ertlm-compute/    the Backend interface, on the host and on a device
  ertlm/            the engine: architectures, sampler, Engine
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
