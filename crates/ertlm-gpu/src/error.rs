use std::fmt;

/// Why an operation on a [`GPU`](crate::GPU) could not be done.
#[derive(Clone, Debug, PartialEq)]
pub enum GPUError {
    /// The arguments do not fit together. Nothing was queued.
    Argument(String),
    /// The device has no room for so many bytes. An operation of several
    /// kernels may have queued some of them: what it writes is undefined.
    OutOfMemory { bytes: usize },
    /// The kernels do not decode this ggml element type.
    UnsupportedType(u32),
    /// The driver, or the compiler of the kernels, reported a failure. What the
    /// operation writes is undefined; after a failure of work that was handed
    /// to the device, every later operation of the GPU fails too.
    Device(mibri::Error),
}

impl GPUError {
    pub(crate) fn argument(message: impl Into<String>) -> GPUError {
        GPUError::Argument(message.into())
    }

    pub fn is_out_of_memory(&self) -> bool {
        matches!(self, GPUError::OutOfMemory { .. })
    }
}

impl From<mibri::Error> for GPUError {
    fn from(error: mibri::Error) -> GPUError {
        match error {
            mibri::Error::OutOfMemory { bytes } => {
                GPUError::OutOfMemory { bytes: usize::try_from(bytes).unwrap_or(usize::MAX) }
            }
            error => GPUError::Device(error),
        }
    }
}

impl fmt::Display for GPUError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GPUError::Argument(message) => write!(f, "invalid argument: {message}"),
            GPUError::OutOfMemory { bytes } => write!(f, "out of GPU memory: no room for {bytes} bytes"),
            GPUError::UnsupportedType(id) => write!(f, "the GPU kernels do not decode ggml type {id}"),
            GPUError::Device(error) => write!(f, "GPU: {error}"),
        }
    }
}

impl std::error::Error for GPUError {}

/// Sizes that a caller's numbers must not overflow.
pub(crate) struct Size;

impl Size {
    pub fn product(factors: &[usize], what: &str) -> Result<usize, GPUError> {
        factors
            .iter()
            .try_fold(1usize, |product, factor| product.checked_mul(*factor))
            .ok_or_else(|| GPUError::argument(format!("{what}: size overflows")))
    }

    pub fn sum(terms: &[usize], what: &str) -> Result<usize, GPUError> {
        terms
            .iter()
            .try_fold(0usize, |sum, term| sum.checked_add(*term))
            .ok_or_else(|| GPUError::argument(format!("{what}: size overflows")))
    }

    /// `value` as the kernels hold it: below 2^31, so that sums of two fit.
    pub fn index(value: usize, what: &str) -> Result<u32, GPUError> {
        i32::try_from(value)
            .map(i32::cast_unsigned)
            .map_err(|_| GPUError::argument(format!("{what} = {value} is too large")))
    }
}
