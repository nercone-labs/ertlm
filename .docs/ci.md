# CI and releases

The workflows in `.github/workflows/` call the shared workflows of
[nercone-dev/workflows](https://github.com/nercone-dev/workflows) (always the
latest `main`). What each shared job does, and every input, is in that
repository's `docs/`; this file records how ErtLM uses them.

| Workflow | Runs on | Purpose |
|---|---|---|
| `test.yml` | push to `main`, pull requests, manual, and from `release.yml` | Formatting, clippy, tests, documentation, MSRV, cargo-deny, Miri (`ertlm-quant`), CodeQL; checks for Android and FreeBSD; feature sets |
| `bench.yml` | manual, and from `release.yml` | The benchmarks of `ertlm` |
| `release.yml` | a pushed `vX.Y.Z` tag, or a published GitHub release | The Build, `test.yml` in the release profile, the shared `release.yml`, then `bench.yml` |

## The Build

The shared `test.yml`, `bench.yml` and `release.yml` do not build for
themselves: they unpack the artifact `build-rust-PLATFORM` that the shared
`build.yml` made in the same run, and fail without it. So each workflow here starts with a
job `build`, and the jobs that use it need it. Its `platforms` must include
every platform of those jobs, and its `rust-profile` must be theirs.

`release.yml` has its own `build`, in the release profile and with macOS
x86_64 added. When it calls `test.yml` and `bench.yml`, theirs is skipped
(`prebuilt`, `true` by default under `workflow_call`): one run builds once.

The Build has every feature, the shared default. The kernels of
`ertlm-device` are Rust and compile for a GPU when the program runs, so no job
needs a GPU SDK. Those for the processor are compiled with the program (`ertlm-kernels`), which
adds about two minutes of processor time to each build that starts from nothing.

## `test.yml`

Job `test` (Linux x86_64 and AArch64, macOS AArch64): `cargo fmt --check`,
`cargo clippy -D warnings`, `cargo test`, the MSRV check and cargo-deny
(`deny.toml`: licenses, advisories, sources: crates.io only).

It builds with `--all-features`: every GPU interface. The runners have no GPU, so this is where
every kernel, and the whole backend under each architecture, is
executed in CI, on the processor, with weights in place and with weights
copied as on a card.

`rust-target-checks` runs clippy for `aarch64-linux-android` and
`x86_64-unknown-freebsd`. Nothing is run on these systems.

`test-rust-features` (Linux x86_64) builds and tests without any GPU interface and
with Vulkan alone.

Job `codeql`: CodeQL for the workflows and for Rust, with `ERTLM_KERNEL_DEVICES` empty, so that no kernels are compiled with the
program. CodeQL runs `cargo check` and reads what build scripts write. With the
65 MB of Rust of the kernels the runner stopped, without a message, as it does when its memory (16 GB) runs out: `cargo check`
alone takes 6.8 GB with them, and 0.9 without (on an M5). Nothing is lost: CodeQL reports on the files of the repository only,
and what writes the kernels is among them. The variable holds for every job of a call, and the tests need the kernels, so this
is a call of its own.

What CI cannot see is tested by hand on real devices: an RX 9060 XT through
Vulkan, HIP and CUDA (ZLUDA), and an Apple M5 (see [testing.md](testing.md)).

Set aside: jobs with a software Vulkan driver (llvmpipe), which would compile
the SPIR-V too, but run the tests for many minutes.

## Releases

Push a tag `vX.Y.Z` on the tip of `main`. `release.yml` then:

1. writes `X.Y.Z` into `Cargo.toml` (the workspace version and the versions of
   the path dependencies), without committing it, and builds from that once for
   every platform: the tests in the release profile; the `ertlm` command on Linux
   and macOS (x86_64, AArch64) with its default features, so with the GPU
   backends; the API documentation; and the crates from their packages
   (`cargo publish --dry-run`);
2. runs `test.yml` in the release profile on that Build;
3. commits "Release vX.Y.Z" and moves the tag onto that commit;
4. publishes every crate to crates.io (`cargo publish --workspace`, in
   dependency order), with the secret `CRATES_IO_API_TOKEN`;
5. attaches to the GitHub release one archive per platform (`bin/ertlm`,
   `docs/`, `README.md`, `LICENSE.md`), the documentation and `SHA256SUMS`;
6. runs `bench.yml`.

## Dependabot

`.github/dependabot.yml` checks Cargo and GitHub Actions daily; minor and
patch updates come as one pull request per ecosystem.
