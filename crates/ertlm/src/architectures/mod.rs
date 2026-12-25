//! Model architectures, one module each, chosen by `general.architecture`.

pub mod deepseek4;
pub mod deepseek41;
mod delta;
pub mod nemochonk;
pub mod qwen35;
pub mod qwen4exp;

use std::sync::Arc;

use ertlm_compute::{AnyBackend, Backend};

use crate::errors::EngineError;
use crate::model::Model;
use crate::weights::Weights;

/// The architectures ErtLM can run.
pub struct Architectures;

impl Architectures {
    /// The `general.architecture` names this build supports.
    pub const SUPPORTED: &'static [&'static str] = &[
        qwen35::Qwen35Config::ARCHITECTURE,
        qwen4exp::Qwen4ExpConfig::ARCHITECTURE,
        deepseek4::DeepSeek4Config::ARCHITECTURE,
        deepseek41::DeepSeek41Config::ARCHITECTURE,
        nemochonk::ARCHITECTURE,
    ];

    /// Load the model in `weights` onto `backend` with the implementation of
    /// its architecture. An architecture not listed in
    /// [`Architectures::SUPPORTED`] is an error.
    pub fn load(weights: &Weights, backend: &AnyBackend) -> Result<Arc<dyn Model>, EngineError> {
        match backend {
            AnyBackend::Host(b) => Architectures::load_on(weights, Arc::clone(b)),
            AnyBackend::Device(b) => Architectures::load_on(weights, Arc::clone(b)),
        }
    }

    /// [`Architectures::load`] onto a backend of a known type.
    pub fn load_on<B: Backend>(weights: &Weights, backend: Arc<B>) -> Result<Arc<dyn Model>, EngineError> {
        Ok(match weights.architecture() {
            qwen35::Qwen35Config::ARCHITECTURE => Arc::new(qwen35::Qwen35Model::load(weights, backend)?),
            qwen4exp::Qwen4ExpConfig::ARCHITECTURE => Arc::new(qwen4exp::Qwen4ExpModel::load(weights, backend)?),
            deepseek4::DeepSeek4Config::ARCHITECTURE => Arc::new(deepseek4::DeepSeek4Model::load(weights, backend)?),
            deepseek41::DeepSeek41Config::ARCHITECTURE => {
                Arc::new(deepseek41::DeepSeek41Model::load(weights, backend)?)
            }
            nemochonk::ARCHITECTURE => Arc::new(nemochonk::NemoChonkModel::load(weights, backend)?),
            other => {
                return Err(EngineError::Unsupported(format!(
                    "architecture {other:?} (supported: {})",
                    Architectures::SUPPORTED.join(", ")
                )));
            }
        })
    }
}
