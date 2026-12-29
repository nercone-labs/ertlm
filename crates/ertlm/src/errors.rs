use std::fmt;

use ertlm_chat::ChatError;
use ertlm_compute::ComputeError;
use ertlm_gguf::GGUFError;
use ertlm_tokenizer::TokenizerError;

/// Why loading a model or running it failed.
#[derive(Debug)]
pub enum EngineError {
    /// The model file could not be read.
    GGUF(GGUFError),
    /// The tokenizer stored in the model is broken or unsupported.
    Tokenizer(TokenizerError),
    /// The chat template failed.
    Chat(ChatError),
    /// The model file is readable but inconsistent (a missing or misshapen tensor or key).
    Invalid(String),
    /// The model uses something ErtLM does not implement.
    Unsupported(String),
    /// A request cannot be served (too long a prompt, a bad parameter).
    Request(String),
    /// The host or the device has no memory for it.
    OutOfMemory(String),
    /// The device the model runs on, or its driver, failed.
    Device(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::GGUF(e) => write!(f, "{e}"),
            EngineError::Tokenizer(e) => write!(f, "{e}"),
            EngineError::Chat(e) => write!(f, "{e}"),
            EngineError::Invalid(m) => write!(f, "invalid model: {m}"),
            EngineError::Unsupported(m) => write!(f, "unsupported: {m}"),
            EngineError::Request(m) => write!(f, "bad request: {m}"),
            EngineError::OutOfMemory(m) => write!(f, "{m}"),
            EngineError::Device(m) => write!(f, "device: {m}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<GGUFError> for EngineError {
    fn from(e: GGUFError) -> EngineError {
        EngineError::GGUF(e)
    }
}

impl From<TokenizerError> for EngineError {
    fn from(e: TokenizerError) -> EngineError {
        EngineError::Tokenizer(e)
    }
}

impl From<ChatError> for EngineError {
    fn from(e: ChatError) -> EngineError {
        match e {
            ChatError::OutOfMemory(m) => EngineError::OutOfMemory(m),
            e => EngineError::Chat(e),
        }
    }
}

impl From<ComputeError> for EngineError {
    fn from(e: ComputeError) -> EngineError {
        match e {
            ComputeError::Invalid(m) => EngineError::Invalid(m),
            ComputeError::Unsupported(m) => EngineError::Unsupported(m),
            ComputeError::OutOfMemory(m) => EngineError::OutOfMemory(m),
            ComputeError::Device(m) => EngineError::Device(m),
        }
    }
}
