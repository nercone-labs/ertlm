//! ErtLM's GPU kernels and a safe interface to them.
//!
//! The kernels are written once, in Rust, with [Mibri](https://github.com/nercone-dev/mibri),
//! which compiles them for the device when the program runs: through Vulkan,
//! CUDA, HIP (ROCm) or Metal. [`GPU`] queues operations on one device; it
//! checks every size before a kernel sees it.

mod attention;
mod blocks;
mod delta;
mod error;
mod experts;
mod gpu;
mod index;
mod kv;
mod memory;
mod products;
mod rows;
mod tensors;

pub use attention::AttentionShape;
pub use blocks::BlockFormat;
pub use delta::{DeltaNetArguments, NgramArguments};
pub use error::GPUError;
pub use experts::{
    DeviceRoutes, ExpertGating, ExpertJob, ExpertLists, ExpertRouting, ExpertShape, ExpertWeights, RowIndices,
};
pub use gpu::{GPU, GPUSettings};
pub use index::{BlockSelection, PagedIndexer};
pub use kv::{KVType, Page, PagePool, PagedKV};
pub use memory::{DeviceBuffer, GPUEvent, PinnedBuffer, PinnedSource, Reclaim, Registration, SharedBuffer};
pub use mibri::{BackendKind, DeviceInfo, DeviceKind, MemoryStatus};
pub use products::Product;
pub use tensors::{Activation, HeadsLayout, HeadsNorm, Rotation};
