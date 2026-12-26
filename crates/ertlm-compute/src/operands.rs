//! What the operations of a [`Backend`] take besides its tensors.

use crate::backend::{Backend, Tensor};
use crate::error::ComputeError;
use crate::rope::Rope;
use crate::weights::Weight;
pub use ertlm_device::{
    Activation, AttentionShape, BlockSelection, DeltaNetShape, ExpertGate, GateActivation, Gating, HeadLayout, KVType,
    NgramShape,
};

/// The norm of [`Backend::heads`].
pub enum HeadNorm<'a> {
    None,
    /// `x / rms(x)`.
    Plain(f32),
    /// `x / rms(x) * weight` (`width` values).
    Weighted(&'a Tensor, f32),
}

/// The rotation of [`Backend::heads`].
#[derive(Clone, Copy)]
pub struct HeadRope<'a> {
    pub rope: &'a Rope,
    /// Position of the first token.
    pub start: usize,
    /// From the position of a token to that of the next.
    pub step: usize,
    /// Undo the rotation instead.
    pub inverse: bool,
}

impl<'a> HeadRope<'a> {
    /// The rotation of tokens that follow each other.
    pub fn from(rope: &'a Rope, start: usize) -> HeadRope<'a> {
        HeadRope { rope, start, step: 1, inverse: false }
    }

    pub fn undone(self) -> HeadRope<'a> {
        HeadRope { inverse: true, ..self }
    }
}

/// The inputs of [`Backend::gated_attention`] for `shape.n` tokens:
/// `out[t, h] = softmax(q · K / sqrt(d)) V * sigmoid(gate)`.
pub struct AttentionInput<'a> {
    pub shape: AttentionShape,
    /// Per token and head the query then the gate (`2 * head_dim`).
    pub query_gate: &'a Tensor,
    /// The new tokens' keys and values.
    pub keys: &'a Tensor,
    pub values: &'a Tensor,
    /// With a selection, token `t` attends only to the positions selected
    /// for it, instead of every position up to its own.
    pub selection: Option<&'a BlockSelection>,
}

/// What [`Backend::select`] looks for: for each of `n` tokens the `top` best keys
/// by `sum_h weights[h] relu(queries[h] · key)`.
#[derive(Clone, Copy)]
pub struct KeyChoice<'a> {
    /// `n` rows of `heads` queries.
    pub queries: &'a Tensor,
    /// `n` rows of `heads`; without them every head counts the same.
    pub weights: Option<&'a Tensor>,
    pub n: usize,
    /// Position of the first token.
    pub start: usize,
    pub heads: usize,
    /// Positions for each key, which a token sees once they are complete.
    pub per_key: usize,
    pub top: usize,
}

/// The shape of a [`Backend::select_blocks`] call.
#[derive(Clone, Copy, Debug)]
pub struct BlockSelectShape {
    pub n: usize,
    /// Position of the first new token.
    pub start: usize,
    /// Query heads of the indexer, and the size of a query and of a key.
    pub heads: usize,
    pub dim: usize,
    /// Positions per block.
    pub block: usize,
    /// Blocks kept per token.
    pub top_blocks: usize,
    pub eps: f32,
}

impl BlockSelectShape {
    /// Whether no token has more complete blocks than it keeps.
    pub(crate) fn keeps_everything(&self) -> bool {
        (self.start + self.n) / self.block <= self.top_blocks
    }

    /// Check both the inputs and the largest selection before appending any keys.
    pub(crate) fn valid_sizes(&self, queries: usize, keys: usize) -> bool {
        self.block > 0
            && self.top_blocks > 0
            && self.dim > 0
            && self.heads > 0
            && self.start.checked_add(self.n).is_some_and(|end| end <= i32::MAX as usize)
            && self.n.checked_mul(self.dim) == Some(keys)
            && keys.checked_mul(self.heads) == Some(queries)
            && self
                .top_blocks
                .checked_mul(self.block)
                .and_then(|n| n.checked_add(self.block))
                .and_then(|width| (width - 1).checked_mul(self.n))
                .is_some_and(|n| n <= isize::MAX as usize / size_of::<i32>())
    }
}

/// The inputs of [`Backend::ngram_mix`] for `n` tokens, which adds to a
/// hyper-connected residual `hidden` (`n` rows of `streams * width`):
///
/// ```text
/// k = norm(key, key_norm)        q = norm(hidden, query_norm)     (per stream)
/// g[t, s] = sigmoid(signed_sqrt(k[t, s] · q[t, s] / sqrt(width)))
/// gated[t, s] = value[t] * g[t, s]
/// c = silu(causal_conv(norm(gated, conv_norm)))                   (per channel)
/// hidden += gated + c
/// ```
///
/// `signed_sqrt(x) = sign(x) * sqrt(max(|x|, 1e-6))`; the convolution of
/// channel `c` is `sum_k conv[k, c] * x[t - (conv_kernel - 1 - k) * dilation, c]`.
pub struct NgramMixInput<'a> {
    pub n: usize,
    pub shape: NgramShape,
    /// `n` rows of `streams * width`.
    pub key: &'a Tensor,
    /// `n` rows of `width`.
    pub value: &'a Tensor,
    /// Each `streams * width`.
    pub key_norm: &'a Tensor,
    pub query_norm: &'a Tensor,
    pub conv_norm: &'a Tensor,
    /// Taps, tap-major (`conv_kernel` rows of `streams * width`).
    pub conv: &'a Tensor,
}

/// The inputs of [`Backend::delta_net`] for `n` tokens.
pub struct DeltaNetInput<'a> {
    pub n: usize,
    pub shape: DeltaNetShape,
    /// Queries, keys, values before the convolution (`n` rows of channels).
    pub qkv: &'a Tensor,
    /// The output gate (`n` rows of `value_heads * value_dim`).
    pub z: &'a Tensor,
    /// Decay and update inputs (`n` rows of `value_heads`, and as many for each
    /// update).
    pub alpha: &'a Tensor,
    pub beta: &'a Tensor,
    /// Convolution taps, tap-major (`conv_kernel` rows of channels).
    pub conv: &'a Tensor,
    /// `-exp(A_log)` and the time-step bias, per value head.
    pub a: &'a Tensor,
    pub dt_bias: &'a Tensor,
    /// The output norm's weight ([`DeltaNetShape::norm_values`]).
    pub norm: &'a Tensor,
}

/// The expert every token of a mixture of experts goes through:
/// `scale[t] * down(swiglu(gate x[t], up x[t], limit))`, where `scale[t]` is
/// `sigmoid(gate_logits[t])` (Qwen) or 1.
pub struct SharedExpert<'a> {
    pub gate: &'a Weight,
    pub up: &'a Weight,
    pub down: &'a Weight,
    /// Rows of gate and up.
    pub width: usize,
    pub limit: Option<f32>,
    /// One logit per token.
    pub gate_logits: Option<&'a Tensor>,
}

impl SharedExpert<'_> {
    /// `out += shared(x)` for `n` rows of `hidden`, with the backend's
    /// general operations.
    pub fn add_to(
        &self,
        b: &Backend,
        x: &Tensor,
        n: usize,
        hidden: usize,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        let mut y: Tensor = b.output(n * hidden)?;
        b.dense_swiglu(x, n, [self.gate, self.up, self.down], self.width, self.limit, &mut y)?;
        if let Some(logits) = self.gate_logits {
            let mut scale: Tensor = b.slice(logits, 0, n)?;
            b.activate(&mut scale, 1.0, Activation::Sigmoid)?;
            b.scale_rows(&mut y, &scale)?;
        }
        b.add(out, &y)
    }
}
