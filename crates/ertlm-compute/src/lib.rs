//! The arithmetic of models on whatever computes it.
//!
//! [`Backend`] has the operations that model architectures are made of. It runs
//! them on one device that Mibri reaches, a graphics card or the processor, with the
//! kernels of `ertlm-device`, and decides where every weight lies. What a card
//! has no room for is computed by the processor, with the same kernels.

pub mod backend;
mod caches;
pub mod choice;
pub mod compress;
mod dense;
pub mod error;
pub mod experts;
mod lock;
pub mod matrix;
pub mod operands;
pub mod ops;
pub mod options;
mod profile;
pub mod recurrent;
pub mod rope;
pub mod routing;
pub mod values;
pub mod weights;
pub mod workers;

pub use backend::{Backend, Tensor};
pub use choice::DeviceChoice;
pub use compress::Compressor;
pub use error::ComputeError;
pub use experts::Experts;
pub use matrix::Matrix;
pub use operands::SharedExpert;
pub use ops::Ops;
pub use options::DeviceOptions;
pub use recurrent::RecurrentState;
pub use rope::{Rope, Yarn};
pub use routing::{ExpertBatches, ExpertMatrices, Route, Routing};
pub use values::HostValues;
pub use weights::Weight;
pub use workers::Workers;

pub use ertlm_device::{
    Activation, AttentionShape, AttentionSource, BackendKind, BlockSelection, Compression, DeltaNetShape, Device,
    DeviceInfo, ExpertGate, GateActivation, Gating, HeadLayout, KVType, KeyGroups, NgramShape, PagedIndexer, PagedKV,
    PagedKeys,
};
