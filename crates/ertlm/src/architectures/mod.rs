//! Model architectures, one module each, chosen by `general.architecture`.

pub mod deepseek4;
pub mod deepseek41;
mod delta;
pub mod nemochonk;
pub mod qwen35;
pub mod qwen4exp;

use std::sync::Arc;

use crate::backend::Device;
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

    /// Load the model in `weights` onto `device` with the implementation of
    /// its architecture. An architecture not listed in
    /// [`Architectures::SUPPORTED`] is an error.
    pub fn load(weights: &Weights, device: &Device) -> Result<Arc<dyn Model>, EngineError> {
        match weights.architecture() {
            qwen35::Qwen35Config::ARCHITECTURE => match device {
                Device::CPU(b) => Ok(Arc::new(qwen35::Qwen35Model::load(weights, Arc::clone(b))?)),
                #[cfg(feature = "gpu")]
                Device::GPU(b) => Ok(Arc::new(qwen35::Qwen35Model::load(weights, Arc::clone(b))?)),
            },
            qwen4exp::Qwen4ExpConfig::ARCHITECTURE => match device {
                Device::CPU(b) => Ok(Arc::new(qwen4exp::Qwen4ExpModel::load(weights, Arc::clone(b))?)),
                #[cfg(feature = "gpu")]
                Device::GPU(b) => Ok(Arc::new(qwen4exp::Qwen4ExpModel::load(weights, Arc::clone(b))?)),
            },
            deepseek4::DeepSeek4Config::ARCHITECTURE => match device {
                Device::CPU(b) => Ok(Arc::new(deepseek4::DeepSeek4Model::load(weights, Arc::clone(b))?)),
                #[cfg(feature = "gpu")]
                Device::GPU(b) => Ok(Arc::new(deepseek4::DeepSeek4Model::load(weights, Arc::clone(b))?)),
            },
            deepseek41::DeepSeek41Config::ARCHITECTURE => match device {
                Device::CPU(b) => Ok(Arc::new(deepseek41::DeepSeek41Model::load(weights, Arc::clone(b))?)),
                #[cfg(feature = "gpu")]
                Device::GPU(b) => Ok(Arc::new(deepseek41::DeepSeek41Model::load(weights, Arc::clone(b))?)),
            },
            nemochonk::ARCHITECTURE => match device {
                Device::CPU(b) => Ok(Arc::new(nemochonk::NemoChonkModel::load(weights, Arc::clone(b))?)),
                #[cfg(feature = "gpu")]
                Device::GPU(b) => Ok(Arc::new(nemochonk::NemoChonkModel::load(weights, Arc::clone(b))?)),
            },
            other => Err(EngineError::Unsupported(format!(
                "architecture {other:?} (supported: {})",
                Architectures::SUPPORTED.join(", ")
            ))),
        }
    }
}
