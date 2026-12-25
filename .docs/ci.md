# CI and releases

The workflows in `.github/workflows/` call the shared workflows of
[nercone-dev/workflows](https://github.com/nercone-dev/workflows) (always the
latest `main`). What each shared job does, and every input, is in that
repository's `docs/`; this file records how ErtLM uses them.

| Workflow | Runs on | Purpose |
|---|---|---|
| `test.yml` | push to `main`, pull requests, manual, and from `release.yml` | Formatting, clippy, tests, MSRV, cargo-deny, CodeQL; checks for Android and FreeBSD; feature sets |
| `bench.yml` | manual | The benchmarks of `crates/ertlm/benches` |
| `release.yml` | a pushed `vX.Y.Z` tag, or a published GitHub release | `test.yml` in the release profile, then the shared `release.yml` |

## The Build

The shared `test.yml`, `bench.yml` and `release.yml` do not build for
themselves: they unpack the artifact `build-rust-PLATFORM` that the shared
`build.yml` made in the same run, and fail with "no artifact
build-rust-... in this run" without it. So each workflow here starts with a
job `build`, and the jobs that use it need it. Its `platforms` must include
every platform of those jobs, and its first profile must be theirs.

`release.yml` has its own `build`, in the release profile and with macOS
x86_64 added, and calls `test.yml` with `build: false`: one run builds once,
and two Builds would upload artifacts of the same name.

The Build has every feature, the shared default. The kernels of
`ertlm-gpu` are Rust and compile for a GPU when the program runs, so no job
needs a GPU SDK.

## `test.yml`

Job `test` (Linux x86_64 and AArch64, macOS AArch64): `cargo fmt --check`,
`cargo clippy -D warnings`, `cargo test`, the MSRV check, cargo-deny
(`deny.toml`: licenses, advisories, sources: crates.io only) and CodeQL for Rust.

It builds with `--all-features`: every GPU interface, and the feature `cpu` of
`ertlm-gpu`, with which the kernels' tests run on the processor. The runners
have no GPU, so this is where every kernel is executed in CI, without matrix
units. The engine's GPU tests skip themselves there: the engine opens GPUs
only.

`rust-target-checks` runs clippy for `aarch64-linux-android` and
`x86_64-unknown-freebsd`. Nothing is run on these systems.

Job `features` (Linux x86_64) builds and tests without the GPU backend and
with Vulkan alone.

What CI cannot see is tested by hand on real devices: an RX 9060 XT through
Vulkan, HIP and CUDA (ZLUDA), and an Apple M5 (see [testing.md](testing.md)).

Set aside: jobs with a software Vulkan driver (llvmpipe), which would compile
the SPIR-V too, but run the tests for many minutes.

## Releases

Push a tag `vX.Y.Z` on the tip of `main`. `release.yml` then:

1. builds once for every platform, then runs `test.yml` in the release profile;
2. writes `X.Y.Z` into `Cargo.toml` (the workspace version and the versions of
   the path dependencies) and commits "Release vX.Y.Z";
3. builds the `ertlm` command on Linux and macOS (x86_64, AArch64) with its
   default features, so with the GPU backends;
4. builds the API documentation;
5. publishes every crate to crates.io (`cargo publish --workspace`, in
   dependency order), with the secret `CRATES_IO_API_TOKEN`;
6. attaches to the GitHub release one archive per platform (`bin/ertlm`,
   `docs/`, `README.md`, `LICENSE.md`) and `SHA256SUMS`;
7. runs the benchmarks.

ErtLM uses parts of Mibri that come with its version 0.2.0. Until that is on
crates.io, `[patch.crates-io]` in `Cargo.toml` names a checkout beside this
repository (`../../nercone-dev/mibri`), which the jobs do not have, and nothing can
be released. Then remove that block, ask for `mibri` 0.2.0, and update `Cargo.lock`
(the jobs use `--locked`).

## Dependabot

`.github/dependabot.yml` checks Cargo and GitHub Actions daily; minor and
patch updates come as one pull request per ecosystem.
