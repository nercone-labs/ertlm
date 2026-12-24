//! Compiles `kernels/ertlm_gpu.cu` with hipcc (feature `hip`) or nvcc
//! (feature `cuda`) into a static library and links the platform runtime.
//! With `metal`, build the macOS bridge. Metal shaders are compiled on the device.
//!
//! Environment:
//! - `ERTLM_HIP_ARCH`: HIP target architectures, comma-separated
//!   (`gfx1200,gfx1100`). Unset: the GPUs of the building machine (`native`),
//!   or [`Build::HIP_DEFAULT`] where hipcc finds none.
//! - `ERTLM_CUDA_ARCH`: CUDA target architectures, comma-separated
//!   (`sm_89,sm_90`), or one of nvcc's `native`, `all`, `all-major`. Unset:
//!   `native` when `nvidia-smi` lists a GPU, else [`Build::CUDA_DEFAULT`].
//!   (nvcc does not fail on `native` without a GPU, so it cannot be tried.)
//! - `HIPCC`, `ROCM_PATH`: the HIP compiler, or the ROCm root holding it
//!   (default: `hipcc` on `PATH`).
//! - `NVCC`, `CUDA_PATH`: the CUDA compiler, or the CUDA root.
//! - `MACOSX_DEPLOYMENT_TARGET`: the oldest macOS the crate is built for,
//!   as rustc reads it (a version older than the target's oldest is that
//!   one); the Metal bridge is compiled for the same.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Build;

impl Build {
    /// Recent AMD consumer and data-centre architectures.
    const HIP_DEFAULT: &'static str = "gfx1030,gfx1100,gfx1101,gfx1102,gfx1200,gfx1201,gfx90a,gfx942";
    /// Every major NVIDIA architecture the toolkit supports.
    const CUDA_DEFAULT: &'static str = "all-major";

    /// Compile with `archs`; returns whether it succeeded.
    fn compile(hip: bool, archs: &str, source: &str, object: &Path) -> bool {
        let mut command: Command = if hip {
            let mut c: Command = Command::new(Build::compiler("HIPCC", "ROCM_PATH", "hipcc"));
            c.args(["-x", "hip", "-DERTLM_HIP", "-O3", "-fPIC", "-std=c++17"]);
            for arch in Build::architectures(archs) {
                c.arg(format!("--offload-arch={arch}"));
            }
            c
        } else {
            let mut c: Command = Command::new(Build::compiler("NVCC", "CUDA_PATH", "nvcc"));
            c.args(["-x", "cu", "-DERTLM_CUDA", "-O3", "-std=c++17", "-Xcompiler", "-fPIC"]);
            // nvcc keeps only the last -arch; several architectures need one
            // -gencode each (machine code, plus PTX for the newest).
            let list: Vec<&str> = Build::architectures(archs);
            match list.as_slice() {
                [single] if !single.starts_with("sm_") => {
                    c.arg(format!("-arch={single}"));
                }
                _ => {
                    for arch in &list {
                        let number: &str =
                            arch.strip_prefix("sm_").unwrap_or_else(|| panic!("unknown CUDA architecture {arch}"));
                        c.arg("-gencode").arg(format!("arch=compute_{number},code=sm_{number}"));
                    }
                    // (The newest by its number, wherever it stands in the list.)
                    let newest: Option<&str> = list
                        .iter()
                        .filter_map(|a| a.strip_prefix("sm_"))
                        .max_by_key(|number| number.parse::<u32>().unwrap_or(0));
                    if let Some(newest) = newest {
                        c.arg("-gencode").arg(format!("arch=compute_{newest},code=compute_{newest}"));
                    }
                }
            }
            c
        };
        command.arg("-c").arg(source).arg("-o").arg(object);
        command.status().unwrap_or_else(|e| panic!("cannot run {command:?}: {e}")).success()
    }

    fn compiler(variable: &str, root_variable: &str, name: &str) -> PathBuf {
        if let Ok(path) = env::var(variable) {
            return PathBuf::from(path);
        }
        if let Ok(root) = env::var(root_variable) {
            return Path::new(&root).join("bin").join(name);
        }
        PathBuf::from(name)
    }

    /// Whether `nvidia-smi -L` lists a GPU.
    fn nvidia_gpu_present() -> bool {
        Command::new("nvidia-smi")
            .arg("-L")
            .output()
            .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("GPU"))
    }

    fn run(command: &mut Command) {
        let status = command.status().unwrap_or_else(|e| panic!("cannot run {command:?}: {e}"));
        assert!(status.success(), "{command:?} failed with {status}");
    }

    /// The oldest macOS the crate is built for, as rustc has it: what
    /// `MACOSX_DEPLOYMENT_TARGET` says, but no older than the oldest
    /// system of the target (11.0 on Apple silicon), or rustc's default
    /// without the variable. The Metal bridge has to be compiled for the
    /// same one. Clang's own default is the version of the SDK, and
    /// compiled for that, every `@available` check of an older system is
    /// taken as true and removed; given the variable as it is, clang
    /// compiles for a system older than the target has, where rustc does
    /// not, and what such a system lacks is then used unguarded.
    fn deployment_target() -> String {
        let rustc: String = env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
        let target: String = env::var("TARGET").expect("cargo sets TARGET");
        let output = Command::new(&rustc)
            .args(["--print", "deployment-target", "--target", &target])
            .output()
            .unwrap_or_else(|e| panic!("cannot run {rustc}: {e}"));
        // (`MACOSX_DEPLOYMENT_TARGET=11.0`.)
        let printed: String = String::from_utf8_lossy(&output.stdout).into_owned();
        let version: Option<&str> = printed.trim().split_once('=').map(|(_, version)| version);
        match version {
            Some(version) if output.status.success() && !version.is_empty() => version.to_string(),
            _ => panic!("{rustc} did not print a deployment target for {target}: {printed:?}"),
        }
    }

    /// The directory of clang's runtime library for macOS, if clang names
    /// one. An `@available` check calls into it (`__isPlatformVersionAtLeast`),
    /// and rustc, unlike clang, does not link it. A build without
    /// link-time optimisation finds the function elsewhere and links
    /// without the library; the release build of the CLI, which has it on,
    /// does not ("Undefined symbols: ___isPlatformVersionAtLeast").
    fn clang_runtime_directory() -> Option<PathBuf> {
        let name: &str = "libclang_rt.osx.a";
        let mut command: Command = Command::new("xcrun");
        command.args(["--sdk", "macosx", "clang", &format!("--print-file-name={name}")]);
        let output = command.output().ok().filter(|output| output.status.success())?;
        // (clang prints the bare name back when it has no such file.)
        let path: PathBuf = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
        if !(path.is_absolute() && path.is_file()) {
            return None;
        }
        path.parent().map(Path::to_path_buf)
    }

    /// The architectures a list names: its entries between commas, without
    /// the white space around them, and without those that are empty.
    fn architectures(list: &str) -> Vec<&str> {
        list.split(',').map(str::trim).filter(|arch| !arch.is_empty()).collect()
    }

    fn library_directories(root_variable: &str, defaults: &[&str]) {
        if let Ok(root) = env::var(root_variable) {
            for sub in ["lib", "lib64"] {
                println!("cargo:rustc-link-search=native={}", Path::new(&root).join(sub).display());
            }
        }
        for directory in defaults {
            if Path::new(directory).is_dir() {
                println!("cargo:rustc-link-search=native={directory}");
            }
        }
    }
}

fn main() {
    if env::var_os("CARGO_FEATURE_METAL").is_some()
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
    {
        let out: PathBuf = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        let object: PathBuf = out.join("ertlm_metal.o");
        let archive: PathBuf = out.join("libertlm_metal.a");
        println!("cargo:rerun-if-changed=kernels/ertlm_metal.mm");
        println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
        Build::run(
            Command::new("xcrun")
                .args(["--sdk", "macosx", "clang++", "-arch", "arm64", "-std=c++17", "-fobjc-arc", "-O3"])
                .arg(format!("-mmacosx-version-min={}", Build::deployment_target()))
                // What a system older than the newest lacks must be asked
                // for before it is used: an unguarded use does not compile.
                .args(["-Wall", "-Wextra", "-Werror=unguarded-availability-new"])
                .args(["-c", "kernels/ertlm_metal.mm", "-o"])
                .arg(&object),
        );
        Build::run(Command::new("ar").arg("crs").arg(&archive).arg(&object));
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=ertlm_metal");
        match Build::clang_runtime_directory() {
            Some(directory) => {
                println!("cargo:rustc-link-search=native={}", directory.display());
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
            None => println!(
                "cargo:warning=clang names no libclang_rt.osx.a; a build with link-time optimisation may not link"
            ),
        }
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=dylib=c++");
    }

    let hip: bool = env::var_os("CARGO_FEATURE_HIP").is_some();
    let cuda: bool = env::var_os("CARGO_FEATURE_CUDA").is_some();
    assert!(!(hip && cuda), "ertlm-gpu takes one of the features `hip` and `cuda`, not both");
    if !hip && !cuda {
        // Without a platform the crate is empty (so the workspace builds anywhere).
        return;
    }
    let out: PathBuf = PathBuf::from(env::var("OUT_DIR").unwrap());
    let source: &str = "kernels/ertlm_gpu.cu";
    let object: PathBuf = out.join("ertlm_gpu.o");
    println!("cargo:rerun-if-changed=kernels/ertlm_gpu.cu");
    println!("cargo:rerun-if-changed=kernels/ertlm_q8_tiles.cuh");
    println!("cargo:rerun-if-changed=kernels/ertlm_k_tiles.cuh");
    println!("cargo:rerun-if-changed=kernels/ertlm_q8_experts.cuh");
    println!("cargo:rerun-if-changed=kernels/ertlm_gpu.h");
    println!("cargo:rerun-if-changed=kernels/ertlm_blocks.h");
    for variable in ["ERTLM_HIP_ARCH", "ERTLM_CUDA_ARCH", "HIPCC", "ROCM_PATH", "NVCC", "CUDA_PATH", "AR"] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    let variable: &str = if hip { "ERTLM_HIP_ARCH" } else { "ERTLM_CUDA_ARCH" };
    // (A variable that names no architecture, set to nothing or to commas
    // and spaces, is as if it were not set. Passed on, the CUDA compiler
    // would take its own default, an architecture older than the kernels
    // of the matrix instructions.)
    match env::var(variable).ok().filter(|archs| !Build::architectures(archs).is_empty()) {
        Some(archs) => {
            assert!(Build::compile(hip, &archs, source, &object), "compiling the kernels for {archs} failed")
        }
        None if hip => {
            if !Build::compile(true, "native", source, &object) {
                println!("cargo:warning=no GPU to compile for here; compiling the kernels for {}", Build::HIP_DEFAULT);
                assert!(Build::compile(true, Build::HIP_DEFAULT, source, &object), "compiling the kernels failed");
            }
        }
        None => {
            let archs: &str = if Build::nvidia_gpu_present() { "native" } else { Build::CUDA_DEFAULT };
            assert!(Build::compile(false, archs, source, &object), "compiling the kernels for {archs} failed");
        }
    }
    if hip {
        Build::library_directories("ROCM_PATH", &["/opt/rocm/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu"]);
        println!("cargo:rustc-link-lib=dylib=amdhip64");
    } else {
        Build::library_directories("CUDA_PATH", &["/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"]);
        println!("cargo:rustc-link-lib=dylib=cudart");
    }
    let archive: PathBuf = out.join("libertlm_gpu_kernels.a");
    let ar: String = env::var("AR").unwrap_or_else(|_| "ar".into());
    let _ = std::fs::remove_file(&archive);
    Build::run(Command::new(ar).arg("crs").arg(&archive).arg(&object));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=ertlm_gpu_kernels");
    // The kernels are C++: the platform compilers' objects need its runtime.
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
