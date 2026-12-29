use std::fmt;

/// Why a conversation could not be turned into a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatError {
    /// The conversation is not valid for the format (the template refused it).
    Template(String),
    Invalid(String),
    Unsupported(String),
    /// The host has no memory to run the template in.
    OutOfMemory(String),
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChatError::Template(s) => write!(f, "chat template: {s}"),
            ChatError::Invalid(s) => write!(f, "invalid conversation: {s}"),
            ChatError::Unsupported(s) => write!(f, "unsupported: {s}"),
            ChatError::OutOfMemory(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for ChatError {}
