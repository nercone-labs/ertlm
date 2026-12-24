//! The tensor element types of the ggml family (as GGUF files use them): their
//! block layouts, exact decoders, the encoders ErtLM needs, and CPU dot
//! products over quantized rows.

pub mod codecs;
pub mod dot;
pub mod integer;
pub mod tables;
pub mod types;

pub use codecs::{CodecError, Scalars};
pub use dot::{CPUFeatures, Dot};
pub use integer::{IntegerDot, Q8Activations, Q8Vector, Q16Vector, Unpacked, UnpackedRow};
pub use tables::Tables;
pub use types::{BlockLayout, GGMLType};
