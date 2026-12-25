//! The arithmetic of models on whatever computes it.
//!
//! [`Backend`] is the interface: the operations that model architectures are
//! made of. Two implementations share it:
//!
//! - [`HostBackend`], kernels written for the processor;
//! - [`DeviceBackend`], a GPU or any other device that Mibri reaches (the
//!   kernels are in `ertlm-device`), with the processor beside it for what
//!   does not fit.
//!
//! [`AnyBackend`] holds the one chosen when a program runs.

pub mod backend;
pub mod choice;
pub mod device;
pub mod error;
pub mod host;
mod lock;
pub mod matrix;
pub mod operands;
pub mod rope;
pub mod routing;

pub use backend::{Backend, SharedExpert};
pub use choice::{AnyBackend, DeviceChoice};
pub use device::{DeviceBackend, DeviceOptions};
pub use error::ComputeError;
pub use host::HostBackend;
pub use host::kernels::{HostKernels, MatmulInput, SwiGLUJob};
pub use host::ops::Ops;
pub use host::values::HostValues;
pub use matrix::Matrix;
pub use rope::{Rope, Yarn};
pub use routing::{ExpertBatches, ExpertMatrices, Route, Routing};

pub use ertlm_device::{
    Activation, AttentionShape, BackendKind, DeltaNetShape, Device, DeviceInfo, GateActivation, Gating, HeadLayout,
    KVType, NgramShape,
};
