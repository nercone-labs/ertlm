//! ErtLM: an efficient runtime for large language models on consumer hardware.
//!
//! [`Engine`] is the entry point: it loads a GGUF model with its tokenizer and
//! chat format and generates text. The pieces it is built from (the
//! architectures, the kernels, the sampler) are public and usable alone.

pub mod architectures;
pub mod backend;
pub mod cpu;
pub mod engine;
pub mod errors;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod kernels;
pub mod latent;
pub mod manifold;
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod metal;
pub mod model;
pub mod moe;
pub mod ngram;
mod pages;
pub mod sampler;
pub mod sparse;
pub mod weights;

pub use architectures::Architectures;
pub use backend::{Backend, Device, DeviceChoice, GPUOptions, KVCacheType};
pub use cpu::CPUBackend;
pub use engine::{Engine, EngineConfig, FinishReason, GenerationRequest, GenerationResult, StopMatcher, Usage};
pub use errors::EngineError;
#[cfg(feature = "gpu")]
pub use gpu::GPUBackend;
pub use kernels::{CPUKernels, Ops, Rope, SwiGLUJob};
pub use model::{Model, ModelInfo, Sequence};
pub use sampler::{Random, Sampler, SamplerConfig};
pub use weights::{Matrix, MetadataOverride, Weights};

pub use ertlm_chat as chat;
pub use ertlm_gguf as gguf;
pub use ertlm_quant as quant;
pub use ertlm_tokenizer as tokenizer;
