use std::fmt;

/// Why a tokenizer could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    /// The vocabulary, merges or metadata are inconsistent or missing.
    Invalid(String),
    /// The tokenizer is of a kind this crate does not implement.
    Unsupported(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::Invalid(s) => write!(f, "invalid tokenizer: {s}"),
            TokenizerError::Unsupported(s) => write!(f, "unsupported tokenizer: {s}"),
        }
    }
}

impl std::error::Error for TokenizerError {}
