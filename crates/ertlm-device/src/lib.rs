//! ErtLM's kernels, and a safe interface to them.
//!
//! The kernels are written once, in Rust, with [Mibri](https://github.com/nercone-dev/mibri),
//! which compiles them for the device when the program runs: through Vulkan,
//! CUDA, HIP (ROCm) or Metal, or for the processor. [`Device`] queues operations on one device; it
//! checks every size before a kernel sees it.

mod attention;
mod blocks;
mod compress;
mod delta;
mod device;
mod error;
mod experts;
mod index;
mod kv;
mod memory;
mod products;
mod rows;
mod shapes;
mod tensors;

pub use attention::AttentionSource;
pub use compress::Compression;
pub use delta::DeltaNetArguments;
pub use device::{Device, DeviceSettings};
pub use error::DeviceError;
pub use experts::{DeviceRoutes, ExpertJob, ExpertLists, ExpertRouting, ExpertShape, ExpertWeights, RowIndices};
pub use index::{BlockSelection, KeyGroups, KeyQuery, PagedIndexer, PagedKeys};
pub use kv::{KVType, Page, PagePool, PagedKV};
pub use memory::{DeviceBuffer, DeviceEvent, PinnedBuffer, PinnedSource, Reclaim, Registration, SharedBuffer};
pub use mibri::{BackendKind, DeviceInfo, DeviceKind, Engine, Engines, MemoryStatus, Precompiled};
pub use products::Product;
pub use shapes::{
    Activation, AttentionShape, DeltaNetShape, ExpertGate, GateActivation, Gating, HeadLayout, NgramShape,
};
pub use tensors::{HeadNorm, Rotation, Turn};
