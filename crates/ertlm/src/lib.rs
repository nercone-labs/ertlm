//! ErtLM: an efficient runtime for large language models on consumer hardware.
//!
//! [`Engine`] is the entry point: it loads a GGUF model with its tokenizer and
//! chat format and generates text. The pieces it is built from (the
//! architectures, the sampler and, in [`compute`], the arithmetic) are public and usable alone.

pub mod architectures;
pub mod engine;
pub mod errors;
pub mod manifold;
pub mod model;
pub mod ngram;
pub mod sampler;
pub mod weights;

pub use architectures::Architectures;
pub use engine::{Engine, EngineConfig, FinishReason, GenerationRequest, GenerationResult, StopMatcher, Usage};
pub use errors::EngineError;
pub use model::{Model, ModelInfo, Sequence};
pub use sampler::{Random, Sampler, SamplerConfig};
pub use weights::{MetadataOverride, Weights};

pub use ertlm_chat as chat;
pub use ertlm_compute as compute;
pub use ertlm_compute::{
    AnyBackend, Backend, DeviceBackend, DeviceChoice, DeviceOptions, HostBackend, HostKernels, KVType, Matrix, Ops,
    Rope,
};
pub use ertlm_gguf as gguf;
pub use ertlm_quant as quant;
pub use ertlm_tokenizer as tokenizer;
