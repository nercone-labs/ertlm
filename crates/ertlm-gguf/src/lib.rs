//! GGUF files: a bounds-checked, memory-mapped reader (including split
//! models) and a writer.
//!
//! The format is specified at
//! <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>.

pub mod errors;
pub mod file;
pub mod split;
pub mod value;
pub mod writer;

pub use errors::GGUFError;
pub use file::{GGUFFile, GGUFHeader, GGUFLimits, GGUFTensorInfo};
pub use split::{GGUFSplit, GGUFTensor};
pub use value::{GGUFArray, GGUFValue, GGUFValueType};
pub use writer::GGUFWriter;
