use std::fmt;

use ertlm_quant::GGMLType;

/// Why an operation on a [`Device`](crate::Device) could not be done.
#[derive(Clone, Debug, PartialEq)]
pub enum DeviceError {
    /// The arguments do not fit together. Nothing was queued.
    Argument(String),
    /// The device has no room for so many bytes. An operation of several
    /// kernels may have queued some of them: what it writes is undefined.
    OutOfMemory { bytes: usize },
    /// The kernels do not decode this ggml element type.
    UnsupportedType(GGMLType),
    /// The driver, or the compiler of the kernels, reported a failure. What the
    /// operation writes is undefined; after a failure of work that was handed
    /// to the device, every later operation of the device fails too.
    Device(mibri::Error),
}

impl DeviceError {
    pub(crate) fn argument(message: impl Into<String>) -> DeviceError {
        DeviceError::Argument(message.into())
    }

    pub fn is_out_of_memory(&self) -> bool {
        matches!(self, DeviceError::OutOfMemory { .. })
    }
}

impl From<mibri::Error> for DeviceError {
    fn from(error: mibri::Error) -> DeviceError {
        match error {
            mibri::Error::OutOfMemory { bytes } => {
                DeviceError::OutOfMemory { bytes: usize::try_from(bytes).unwrap_or(usize::MAX) }
            }
            error => DeviceError::Device(error),
        }
    }
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceError::Argument(message) => write!(f, "invalid argument: {message}"),
            DeviceError::OutOfMemory { bytes } => write!(f, "out of device memory: no room for {bytes} bytes"),
            DeviceError::UnsupportedType(t) => write!(f, "the kernels do not decode the element type {t}"),
            DeviceError::Device(error) => write!(f, "device: {error}"),
        }
    }
}

impl std::error::Error for DeviceError {}

/// Sizes that a caller's numbers must not overflow.
pub(crate) struct Size;

impl Size {
    pub fn product(factors: &[usize], what: &str) -> Result<usize, DeviceError> {
        factors
            .iter()
            .try_fold(1usize, |product, factor| product.checked_mul(*factor))
            .ok_or_else(|| DeviceError::argument(format!("{what}: size overflows")))
    }

    pub fn sum(terms: &[usize], what: &str) -> Result<usize, DeviceError> {
        terms
            .iter()
            .try_fold(0usize, |sum, term| sum.checked_add(*term))
            .ok_or_else(|| DeviceError::argument(format!("{what}: size overflows")))
    }

    /// `value` as the kernels hold it: below 2^31, so that sums of two fit.
    pub fn index(value: usize, what: &str) -> Result<u32, DeviceError> {
        i32::try_from(value)
            .map(i32::cast_unsigned)
            .map_err(|_| DeviceError::argument(format!("{what} = {value} is too large")))
    }
}
