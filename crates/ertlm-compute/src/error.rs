use std::fmt;

use ertlm_device::DeviceError;

/// Why an operation of a backend could not be done.
#[derive(Clone, Debug, PartialEq)]
pub enum ComputeError {
    /// The operands do not fit together, or are not what an operation takes.
    Invalid(String),
    /// Something this backend does not implement.
    Unsupported(String),
    /// The host or the device has no memory for it. A shorter pass may have.
    OutOfMemory(String),
    /// The device or its driver failed.
    Device(String),
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ComputeError::Invalid(message) => write!(f, "invalid operands: {message}"),
            ComputeError::Unsupported(message) => write!(f, "unsupported: {message}"),
            ComputeError::OutOfMemory(message) => write!(f, "{message}"),
            ComputeError::Device(message) => write!(f, "device: {message}"),
        }
    }
}

impl std::error::Error for ComputeError {}

impl From<DeviceError> for ComputeError {
    fn from(error: DeviceError) -> ComputeError {
        let message = error.to_string();
        match error {
            DeviceError::Argument(message) => ComputeError::Invalid(message),
            DeviceError::UnsupportedType(_) => ComputeError::Unsupported(message),
            DeviceError::OutOfMemory { .. } => ComputeError::OutOfMemory(message),
            DeviceError::Device(_) => ComputeError::Device(message),
        }
    }
}
