//! ErtLM's kernels, compiled together with the program.
//!
//! [`KERNELS`] are for `DeviceSettings::precompiled` of `ertlm-device`. A device that has
//! them needs not compile them when they are first used, and a processor also runs them at
//! full speed where the system lets programs make no code. Kernels that are not among them
//! run as they would without this crate.
//!
//! Two variables of the environment say what the build compiles:
//!
//! | Variable | Default | |
//! |---|---|---|
//! | `ERTLM_KERNEL_DEVICES` | `cpu` | A list of `cpu`, `metal` and `hip:ARCHITECTURE` (such as `hip:gfx1200`) |
//! | `ERTLM_KERNEL_TYPES` | those that published files are made of | The element types of weights, by ggml's names (`q8_0,q4_k`) |
//!
//! Kernels for the processor need `opt-level` 2 or more, and are left out below that.

mibri::precompiled!(
    /// The kernels that the build script found.
    pub static KERNELS
);
