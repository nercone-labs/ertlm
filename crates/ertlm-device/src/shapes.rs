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
    /// `(16 max(tanh(x / 16), 0))^2`: a squared ReLU that stops growing
    /// (NemoChonk).
    ClampedSquare,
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

/// What an expert does between its matrices that widen and the one that
/// narrows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpertGate {
    /// `down(silu(gate x) * up x)`, with the limit of [`Device::swiglu`](crate::Device::swiglu).
    SwiGLU { limit: Option<f32> },
    /// `down(f(up x))` with [`Activation::ClampedSquare`]. There is no gate
    /// matrix.
    ClampedSquare,
}

impl ExpertGate {
    /// The limit as the kernels take it, 0 for none; checked.
    pub(crate) fn limit(self) -> Result<f32, DeviceError> {
        match self {
            ExpertGate::SwiGLU { limit: Some(limit) } if limit.is_nan() || limit <= 0.0 => {
                Err(DeviceError::argument("swiglu: a limit must be positive"))
            }
            ExpertGate::SwiGLU { limit } => Ok(limit.unwrap_or(0.0)),
            ExpertGate::ClampedSquare => Ok(0.0),
        }
    }

    pub(crate) fn is_gated(self) -> bool {
        self != ExpertGate::ClampedSquare
    }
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

/// How the output of a Gated DeltaNet is normalized and gated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateActivation {
    /// `norm(o) * silu(z)` (Qwen3.5).
    SiLU,
    /// `norm(o) * sigmoid(z)` (Qwen4).
    Sigmoid,
    /// `norm(o * silu(z))`, with weights of the norm for each head
    /// (NemoChonk).
    SiLUFirst,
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
    /// Updates of the state for each token (Gated DeltaProduct), each with
    /// keys, values and a weight of its own.
    pub updates: usize,
    /// The least logarithm of a token's decay, which then is 0 at most.
    pub decay_min: Option<f32>,
    pub eps: f32,
    pub gate: GateActivation,
}

impl DeltaNetShape {
    /// The most values of one layer's recurrent state (64 MiB of f32):
    /// sixteen times the largest of the models ErtLM runs. Every sequence
    /// and every checkpoint holds a state per recurrent layer, so a model
    /// file must not be able to ask for more than a model needs.
    pub const MAX_STATE_VALUES: usize = 1 << 24;

    /// The most taps of a convolution: each is a part of the kernel, which a
    /// model file must not be able to make endless. (Those of real models have four.)
    pub const MAX_TAPS: usize = 64;

    /// Channels of the convolution: queries, the keys of every update, their
    /// values.
    pub fn channels(&self) -> usize {
        (1 + self.updates) * self.key_heads * self.key_dim + self.updates * self.value_heads * self.value_dim
    }

    /// Values of the output norm's weight.
    pub fn norm_values(&self) -> usize {
        if self.gate == GateActivation::SiLUFirst { self.value_heads * self.value_dim } else { self.value_dim }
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
        let sizes = [self.key_heads, self.value_heads, self.key_dim, self.value_dim, self.conv_kernel, self.updates];
        // (Each below 2^20 and few updates: their products below fit.)
        if sizes.contains(&0)
            || sizes.iter().any(|size| *size > 1 << 20)
            || self.updates > 16
            || self.conv_kernel > DeltaNetShape::MAX_TAPS
            || self.decay_min.is_some_and(|least| least.is_nan() || least > 0.0)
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
