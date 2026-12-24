//! ErtLM's GPU kernels for HIP (AMD), CUDA (NVIDIA) and Metal (Apple Silicon).
//!
//! HIP and CUDA use the same compiled kernel source and the safe `GPU`
//! interface. Metal provides a command queue for shared-memory projections.
//! The backends share GGML weight block decoders.

#[cfg(any(feature = "hip", feature = "cuda"))]
mod kv;
#[cfg(any(feature = "hip", feature = "cuda"))]
mod platform;

#[cfg(any(feature = "hip", feature = "cuda"))]
pub use kv::{AttentionShape, BlockSelection, IndexRope, KVType, Page, PagePool, PagedIndexer, PagedKV};
#[cfg(any(feature = "hip", feature = "cuda"))]
pub use platform::{
    DeltaNetArguments, DeviceBuffer, DeviceRoutes, ExpertGating, ExpertJob, ExpertLists, ExpertRouting, ExpertShape,
    ExpertWeights, GPU, GPUError, GPUEvent, HeadsLayout, HeadsNorm, HeadsRope, NgramArguments, PinnedBuffer,
    PinnedSource, Reclaim, Registration, RowIndices, RowScales,
};

/// Metal compute kernels for Apple Silicon.
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
