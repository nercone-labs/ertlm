//! What the operations of a [`Backend`] take besides its tensors.

use crate::backend::Backend;
use crate::rope::Rope;
pub use ertlm_device::{
    Activation, AttentionShape, DeltaNetShape, GateActivation, Gating, HeadLayout, KVType, NgramShape,
};

/// The norm of [`Backend::heads`].
pub enum HeadNorm<'a, B: Backend> {
    None,
    /// `x / rms(x)`.
    Plain(f32),
    /// `x / rms(x) * weight` (`width` values).
    Weighted(&'a B::Tensor, f32),
}

/// The rotation of [`Backend::heads`].
#[derive(Clone, Copy)]
pub struct HeadRope<'a> {
    pub rope: &'a Rope,
    /// Position of the first token.
    pub start: usize,
    /// Undo the rotation instead.
    pub inverse: bool,
}

/// The inputs of [`Backend::gated_attention`] for `shape.n` tokens:
/// `out[t, h] = softmax(q · K / sqrt(d)) V * sigmoid(gate)`.
pub struct AttentionInput<'a, B: Backend> {
    pub shape: AttentionShape,
    /// Per token and head the query then the gate (`2 * head_dim`).
    pub query_gate: &'a B::Tensor,
    /// The new tokens' keys and values.
    pub keys: &'a B::Tensor,
    pub values: &'a B::Tensor,
    /// With a selection, token `t` attends only to the positions selected
    /// for it, instead of every position up to its own.
    pub selection: Option<&'a B::Selection>,
}

/// The tensors of [`Backend::latent_attention`] (see [`crate::host::latent::LatentInputs`]).
pub struct LatentTensors<'a, B: Backend> {
    pub n: usize,
    pub start: usize,
    pub queries: &'a B::Tensor,
    pub keys: &'a B::Tensor,
    pub compress: Option<(&'a B::Tensor, &'a B::Tensor)>,
    /// The indexer's compressor projections, queries and head weights.
    pub index: Option<[&'a B::Tensor; 4]>,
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
pub struct NgramMixInput<'a, B: Backend> {
    pub n: usize,
    pub shape: NgramShape,
    /// `n` rows of `streams * width`.
    pub key: &'a B::Tensor,
    /// `n` rows of `width`.
    pub value: &'a B::Tensor,
    /// Each `streams * width`.
    pub key_norm: &'a B::Tensor,
    pub query_norm: &'a B::Tensor,
    pub conv_norm: &'a B::Tensor,
    /// Taps, tap-major (`conv_kernel` rows of `streams * width`).
    pub conv: &'a B::Tensor,
}

/// The inputs of [`Backend::delta_net`] for `n` tokens.
pub struct DeltaNetInput<'a, B: Backend> {
    pub n: usize,
    pub shape: DeltaNetShape,
    /// Queries, keys, values before the convolution (`n` rows of channels).
    pub qkv: &'a B::Tensor,
    /// The output gate (`n` rows of `value_heads * value_dim`).
    pub z: &'a B::Tensor,
    /// Decay and update inputs (`n` rows of `value_heads`).
    pub alpha: &'a B::Tensor,
    pub beta: &'a B::Tensor,
    /// Convolution taps, tap-major (`conv_kernel` rows of channels).
    pub conv: &'a B::Tensor,
    /// `-exp(A_log)` and the time-step bias, per value head.
    pub a: &'a B::Tensor,
    pub dt_bias: &'a B::Tensor,
    /// The output norm's weight (`value_dim`).
    pub norm: &'a B::Tensor,
}
