//! The shapes and choices that describe operations. They name no memory, so
//! that every implementation of an operation can take them.

use crate::error::DeviceError;

/// Where the heads of a tensor are: token `t`, head `h` is the `width` values
/// at `t * row + h * stride + offset`.
#[derive(Clone, Copy, Debug)]
pub struct HeadLayout {
    pub n: usize,
    pub heads: usize,
    /// Values per token.
    pub row: usize,
    /// From one head to the next.
    pub stride: usize,
    /// From the start of a token's row to its first head.
    pub offset: usize,
    /// Values of a head.
    pub width: usize,
}

/// The shape of an attention over cached keys and values.
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub n: usize,
    /// Position of the first new token.
    pub start: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl AttentionShape {
    /// Whether `keys` and `values` are the lengths of this shape's new
    /// tokens for a cache of `width` values per position that holds `start`.
    pub fn valid_kv(&self, start: usize, width: usize, keys: usize, values: usize) -> bool {
        width != 0
            && self.n > 0
            && self.start == start
            && self.start.checked_add(self.n).is_some()
            && self.kv_heads.checked_mul(self.head_dim) == Some(width)
            && self.n.checked_mul(width) == Some(keys)
            && values == keys
    }

    /// Whether `queries` (with their gates) and `out` are the lengths of
    /// this shape's tokens.
    pub fn valid_queries(&self, queries: usize, out: usize) -> bool {
        self.head_dim > 0
            && self.kv_heads > 0
            && self.heads > 0
            && self.heads.is_multiple_of(self.kv_heads)
            && self.n.checked_mul(self.heads).and_then(|n| n.checked_mul(self.head_dim)) == Some(out)
            && out.checked_mul(2) == Some(queries)
            && self.start.checked_add(self.n).is_some()
    }
}

/// An element-wise function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    SiLU,
    Sigmoid,
}

/// How router logits become expert weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gating {
    /// A softmax over every expert (Qwen).
    Softmax,
    /// A sigmoid of each logit.
    Sigmoid,
    /// `sqrt(softplus(logit))` (DeepSeek V4).
    SqrtSoftplus,
}

/// The sizes of an n-gram embedding's mix into a hyper-connected residual.
#[derive(Clone, Copy, Debug)]
pub struct NgramShape {
    pub streams: usize,
    pub width: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub eps: f32,
}

impl NgramShape {
    /// Channels of the convolution: `streams * width`.
    pub fn channels(&self) -> usize {
        self.streams.saturating_mul(self.width)
    }

    /// Rows of convolution history: `(conv_kernel - 1) * dilation`.
    pub fn history_rows(&self) -> usize {
        self.conv_kernel.saturating_sub(1).saturating_mul(self.dilation)
    }
}

/// How the gated RMSNorm of a Gated DeltaNet output gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateActivation {
    /// `silu(z)` (Qwen3.5).
    SiLU,
    /// `sigmoid(z)` (Qwen4).
    Sigmoid,
}

/// The shape of one Gated DeltaNet layer.
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetShape {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Taps of the causal convolution.
    pub conv_kernel: usize,
    pub eps: f32,
    pub gate: GateActivation,
}

impl DeltaNetShape {
    /// The most values of one layer's recurrent state (64 MiB of f32):
    /// sixteen times the largest of the models ErtLM runs. Every sequence
    /// and every checkpoint holds a state per recurrent layer, so a model
    /// file must not be able to ask for more than a model needs.
    pub const MAX_STATE_VALUES: usize = 1 << 24;

    /// Channels of the convolution: queries, keys, values.
    pub fn channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }

    /// Values of the recurrent state (`key_dim x value_dim` per value head),
    /// if that many can be counted.
    pub fn state_values(&self) -> Option<usize> {
        self.value_heads.checked_mul(self.key_dim)?.checked_mul(self.value_dim)
    }

    /// Whether a layer can have this shape: no size is 0, value heads are
    /// spread evenly over key heads, and the recurrent state and convolution
    /// weights each fit in [`DeltaNetShape::MAX_STATE_VALUES`] values.
    pub fn check(&self) -> Result<(), DeviceError> {
        let sizes: [usize; 5] = [self.key_heads, self.value_heads, self.key_dim, self.value_dim, self.conv_kernel];
        if sizes.contains(&0)
            || !self.value_heads.is_multiple_of(self.key_heads)
            || self.state_values().is_none_or(|values| values > DeltaNetShape::MAX_STATE_VALUES)
            || self
                .conv_kernel
                .checked_mul(self.channels())
                .is_none_or(|values| values > DeltaNetShape::MAX_STATE_VALUES)
        {
            return Err(DeviceError::Argument(format!(
                "a Gated DeltaNet of {} key heads of {}, {} value heads of {} and {} convolution taps \
                 (its state and convolution may each hold {} values)",
                self.key_heads,
                self.key_dim,
                self.value_heads,
                self.value_dim,
                self.conv_kernel,
                DeltaNetShape::MAX_STATE_VALUES
            )));
        }
        Ok(())
    }
}
