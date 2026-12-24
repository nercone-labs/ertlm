# CI and releases

The workflows in `.github/workflows/` call the shared workflows of
[nercone-dev/workflows](https://github.com/nercone-dev/workflows) (always the
latest `main`). What each shared job does, and every input, is in that
repository's `docs/`; this file records how ErtLM uses them.

| Workflow | Runs on | Purpose |
|---|---|---|
| `test.yml` | push to `main`, pull requests, manual, and from `release.yml` | Formatting, clippy, tests, MSRV, cargo-deny, CodeQL; and the GPU builds |
| `bench.yml` | manual | The benchmarks of `crates/ertlm/benches` |
| `release.yml` | a pushed `vX.Y.Z` tag, or a published GitHub release | `test.yml` in the release profile, then the shared `release.yml` |

## `test.yml`

Job `test` (Linux x86_64 and AArch64, macOS AArch64): `cargo fmt --check`,
`cargo clippy -D warnings`, `cargo test`, the MSRV check, cargo-deny
(`deny.toml`: licenses, advisories, crates.io only) and CodeQL for Rust.

`rust-features` is empty rather than the shared default `--all-features`, and
the MSRV check is given its arguments for the same reason: `hip` and `cuda`
exclude each other, so a build with every feature fails by design.

Job `gpu` (Linux x86_64): builds and tests with `--features ertlm-cli/hip`,
then with `--features ertlm-cli/cuda`, using Ubuntu's `hipcc` and
`nvidia-cuda-toolkit`. The runners have no GPU, so the GPU tests skip
themselves; what this checks is that the kernels compile with both
compilers and that everything links. Ubuntu's ROCm is older than the
reference machine's and does not know gfx12, so the architectures are given
through the shared workflows' `environment-variables`
(`ERTLM_HIP_ARCH=gfx1100`, `ERTLM_CUDA_ARCH=sm_80`). That input was added to
nercone-dev/workflows for this: a caller's `env` does not reach a reusable
workflow.

Job `metal` builds and tests `--features ertlm-cli/metal` on macOS AArch64.
The kernel correctness test runs when Metal is available, and can require
hardware with `ERTLM_REQUIRE_METAL=1`.

GPU code is also tested on the RX 9060 XT and Apple M5. CUDA is checked
at build and link time where NVIDIA hardware is unavailable.

## Releases

Push a tag `vX.Y.Z` on the tip of `main`. `release.yml` then:

1. runs `test.yml` in the release profile;
2. writes `X.Y.Z` into `Cargo.toml` (the workspace version and the versions of
   the path dependencies) and commits "Release vX.Y.Z";
3. builds the `ertlm` command on Linux and macOS (x86_64, AArch64), CPU
   backend only: GPU builds depend on the user's ROCm or CUDA, and are built
   from source (`cargo install ertlm-cli --features hip`);
4. builds the API documentation;
5. publishes every crate to crates.io (`cargo publish --workspace`, in
   dependency order), with the secret `CRATES_IO_API_TOKEN`;
6. attaches to the GitHub release one archive per platform (`bin/ertlm`,
   `docs/`, `README.md`, `LICENSE.md`) and `SHA256SUMS`;
7. runs the benchmarks.

## Dependabot

`.github/dependabot.yml` checks Cargo and GitHub Actions daily; minor and
patch updates come as one pull request per ecosystem.
