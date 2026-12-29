use std::fmt;
use std::path::PathBuf;

/// Why a GGUF file could not be read or written.
#[derive(Debug)]
pub enum GGUFError {
    IO(PathBuf, std::io::Error),
    /// The file ended inside the header.
    Truncated,
    /// The file breaks the format.
    Invalid(String),
    /// The file is valid but uses something this reader does not handle.
    Unsupported(String),
    /// The header asks for more than [`GGUFLimits`](crate::GGUFLimits) allows.
    Limit {
        what: &'static str,
        value: u64,
        limit: u64,
    },
    /// The file was written to while it was open.
    Changed(PathBuf),
    /// What is wrong with the file at this path (any of the above but those
    /// that name it themselves).
    File(PathBuf, Box<GGUFError>),
}

impl fmt::Display for GGUFError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GGUFError::IO(path, e) => write!(f, "{}: {e}", path.display()),
            GGUFError::Truncated => f.write_str("GGUF header is truncated"),
            GGUFError::Invalid(s) => write!(f, "invalid GGUF: {s}"),
            GGUFError::Unsupported(s) => write!(f, "unsupported GGUF: {s}"),
            GGUFError::Limit { what, value, limit } => write!(f, "GGUF {what} {value} exceeds the limit {limit}"),
            GGUFError::Changed(path) => write!(
                f,
                "{}: the file was written to while it was open (replace a model file by renaming another to it)",
                path.display()
            ),
            GGUFError::File(path, e) => write!(f, "{}: {e}", path.display()),
        }
    }
}

impl std::error::Error for GGUFError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GGUFError::IO(_, e) => Some(e),
            GGUFError::File(_, e) => Some(e),
            _ => None,
        }
    }
}
