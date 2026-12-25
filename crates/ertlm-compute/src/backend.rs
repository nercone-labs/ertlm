use crate::error::ComputeError;
use crate::host::kernels::HostKernels;
use crate::host::latent::{LatentCache, LatentParams};
use crate::host::values::HostValues;
use crate::matrix::Matrix;
use crate::operands::{
    Activation, AttentionInput, AttentionShape, BlockSelectShape, DeltaNetInput, DeltaNetShape, HeadLayout, HeadNorm,
    HeadRope, LatentTensors, NgramMixInput,
};
use crate::rope::Rope;
use crate::routing::{ExpertMatrices, Routing};

/// Where a model's arithmetic runs: the CPU, or a GPU.
///
/// An architecture is written once against this trait. Every operation works
/// on `n` tokens at once (row-major, one row per token) and on the backend's
/// own memory, so a model whose weights and states live on a GPU never moves
/// them.
pub trait Backend: Send + Sync + 'static {
    /// f32 values in the backend's memory.
    type Tensor: Send + Sync;
    /// A weight matrix in the backend's memory, in its stored element type.
    type Weight: Send + Sync;
    /// The keys and values of one attention layer.
    type KVCache: Send;
    /// The convolution history and recurrent state of one Gated DeltaNet layer.
    type RecurrentState: Send;
    /// The routed experts of one mixture-of-experts layer.
    type Experts: Send + Sync;
    /// The indexer keys of one block-sparse attention layer.
    type IndexerCache: Send;
    /// Per token, the cached positions an attention reads (see
    /// [`Backend::select_blocks`]).
    type Selection: Send;

    /// A short name for messages ("cpu", "vulkan:0", …).
    fn name(&self) -> String;

    /// The CPU's workers, for the work every backend does on the host.
    fn host_kernels(&self) -> &HostKernels;

    /// Copy a weight matrix into the backend's memory (the CPU keeps the
    /// memory-mapped view).
    fn weight(&self, m: &Matrix) -> Result<Self::Weight, ComputeError>;
    /// Plan the placement of a set of dense weights before uploading any of
    /// them. The iterator excludes the embedding table when it is only used
    /// for lookups. The returned loader belongs to this model alone.
    fn dense_loader<'a>(
        &self,
        _tensors: impl Iterator<Item = &'a ertlm_gguf::GGUFTensorInfo>,
    ) -> Result<impl Fn(&Matrix) -> Result<Self::Weight, ComputeError>, ComputeError>
    where
        Self: Sized,
    {
        Ok(|m: &Matrix| self.weight(m))
    }

    fn tensor(&self, values: &[f32]) -> Result<Self::Tensor, ComputeError>;
    /// Transfer a host allocation into the backend. Host backends can
    /// reuse its storage, while accelerators copy the values as usual.
    fn tensor_owned(&self, values: Vec<f32>) -> Result<Self::Tensor, ComputeError> {
        self.tensor(&values)
    }
    fn zeros(&self, len: usize) -> Result<Self::Tensor, ComputeError>;
    /// `len` values for an operation to write in full: what it holds before
    /// is unspecified (a GPU skips setting it to zero).
    fn output(&self, len: usize) -> Result<Self::Tensor, ComputeError> {
        self.zeros(len)
    }
    fn read(&self, t: &Self::Tensor) -> Result<Vec<f32>, ComputeError>;
    /// Finish a pass without a readback, including any asynchronous errors.
    fn finish_pass(&self) -> Result<(), ComputeError> {
        Ok(())
    }

    /// Consume an output tensor. Host backends can return the storage itself.
    fn take_values(&self, tensor: Self::Tensor) -> Result<Vec<f32>, ComputeError> {
        self.read(&tensor)
    }

    /// First maximum per row of raw logits. Missing choices remain None
    /// until the caller actually needs that row for a committed token.
    fn greedy(&self, logits: Self::Tensor, width: usize, out: &mut [Option<u32>]) -> Result<(), ComputeError> {
        HostValues::greedy_rows(&self.take_values(logits)?, width, out)
    }

    /// A copy of `len` values of `t` from `start`.
    fn slice(&self, t: &Self::Tensor, start: usize, len: usize) -> Result<Self::Tensor, ComputeError>;

    /// For each `(w, out)`: `out[t] = w · x[t]` for the `n` rows of `x`.
    /// The products share their input, which is prepared once.
    fn matmuls(
        &self,
        x: &Self::Tensor,
        n: usize,
        products: &mut [(&Self::Weight, &mut Self::Tensor)],
    ) -> Result<(), ComputeError>;

    /// `out = x / rms(x) * weight` for each row of `weight.len()` values.
    fn rms_norm(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        eps: f32,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>;

    /// `out = x / rms(x) * weight` where each row of `weight.len()` values is
    /// normalized in groups of `group` values (`rms` taken over one group),
    /// and every group has its own part of `weight`.
    fn group_rms_norm(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        group: usize,
        eps: f32,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>;

    /// `x += y`.
    fn add(&self, x: &mut Self::Tensor, y: &Self::Tensor) -> Result<(), ComputeError>;

    /// `x = f(scale * x)` element by element.
    fn activate(&self, x: &mut Self::Tensor, scale: f32, f: Activation) -> Result<(), ComputeError>;

    /// `x[t] *= s[t]`: each of the `s.len()` rows of `x` scaled by its own value.
    fn scale_rows(&self, x: &mut Self::Tensor, s: &Self::Tensor) -> Result<(), ComputeError>;

    /// The input of a block in a hyper-connected residual of `streams`
    /// streams: `out[t] = mean_s(normed[t, s] * sigmoid(gate[t, s]))` for the
    /// `n` tokens. `normed` and `gate` hold per token `streams` rows of
    /// `out`'s width.
    fn hyper_mix(
        &self,
        normed: &Self::Tensor,
        gate: &Self::Tensor,
        n: usize,
        streams: usize,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>;

    /// [`Backend::hyper_mix`] of `gate = up x` (`x`: `n` rows; `up`:
    /// `streams * width` rows, `width` being `out`'s per token), without
    /// keeping the gate where a backend can.
    #[allow(clippy::too_many_arguments)]
    fn hyper_up_mix(
        &self,
        x: &Self::Tensor,
        up: &Self::Weight,
        normed: &Self::Tensor,
        n: usize,
        streams: usize,
        width: usize,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError> {
        let values = n
            .checked_mul(streams)
            .and_then(|r| r.checked_mul(width))
            .filter(|&len| len > 0)
            .ok_or_else(|| ComputeError::Invalid("invalid hyper-connection mix sizes".into()))?;
        let mut gate: Self::Tensor = self.output(values)?;
        self.matmuls(x, n, &mut [(up, &mut gate)])?;
        self.hyper_mix(normed, &gate, n, streams, out)
    }

    /// The output of a block added to a hyper-connected residual:
    /// `residual[t, s] += block[t] * 2 * sigmoid(weights[t, s])`.
    fn hyper_combine(
        &self,
        residual: &mut Self::Tensor,
        block: &Self::Tensor,
        weights: &Self::Tensor,
        streams: usize,
    ) -> Result<(), ComputeError>;

    /// [`Backend::hyper_combine`], then `normed` = [`Backend::group_rms_norm`]
    /// of the residual (`norm` in groups of `group` values): in one pass
    /// where a backend can.
    #[allow(clippy::too_many_arguments)]
    fn hyper_combine_norm(
        &self,
        residual: &mut Self::Tensor,
        block: &Self::Tensor,
        weights: &Self::Tensor,
        streams: usize,
        norm: &Self::Tensor,
        group: usize,
        eps: f32,
        normed: &mut Self::Tensor,
    ) -> Result<(), ComputeError> {
        self.hyper_combine(residual, block, weights, streams)?;
        self.group_rms_norm(residual, norm, group, eps, normed)
    }

    /// Add an n-gram embedding to a hyper-connected residual (see
    /// [`NgramMixInput`]). `history` holds the last
    /// `(conv_kernel - 1) * dilation` inputs of the convolution, time-major,
    /// and is updated.
    fn ngram_mix(
        &self,
        input: NgramMixInput<'_, Self>,
        history: &mut Self::Tensor,
        hidden: &mut Self::Tensor,
    ) -> Result<(), ComputeError>
    where
        Self: Sized;

    /// `gate = silu(gate) * up`; with a `limit`, the gate is first clamped
    /// to at most `limit` and `up` to `[-limit, limit]` (DeepSeek V4).
    fn swiglu(&self, gate: &mut Self::Tensor, up: &Self::Tensor, limit: Option<f32>) -> Result<(), ComputeError>;

    /// Apply gate and up projections, SwiGLU and the down projection.
    fn dense_swiglu(
        &self,
        x: &Self::Tensor,
        n: usize,
        [gate, up, down]: [&Self::Weight; 3],
        width: usize,
        limit: Option<f32>,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError> {
        let length: usize = n.checked_mul(width).ok_or_else(|| ComputeError::Invalid("SwiGLU output size".into()))?;
        let mut g: Self::Tensor = self.output(length)?;
        let mut u: Self::Tensor = self.output(length)?;
        self.matmuls(x, n, &mut [(gate, &mut g), (up, &mut u)])?;
        self.swiglu(&mut g, &u, limit)?;
        self.matmuls(&g, n, &mut [(down, out)])
    }

    /// `out[t] = sum_s weights[t, s] * x[t, s]`: `x` holds per token `streams`
    /// rows of `out`'s width (`n` tokens, `weights` `n` rows of `streams`).
    fn stream_mix(
        &self,
        x: &Self::Tensor,
        weights: &Self::Tensor,
        n: usize,
        streams: usize,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>;

    /// The streams of a manifold hyper-connection after a block:
    /// `out[t, d] = post[t, d] * block[t] + sum_s comb[t, d, s] * x[t, s]`.
    #[allow(clippy::too_many_arguments)]
    fn stream_post(
        &self,
        block: &Self::Tensor,
        x: &Self::Tensor,
        post: &Self::Tensor,
        comb: &Self::Tensor,
        n: usize,
        streams: usize,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>;

    /// Copy `width` values of each of `n` rows: `dst[t * dst_row + dst_at ..]
    /// = src[t * src_row + src_at ..]`.
    #[allow(clippy::too_many_arguments)]
    fn copy_columns(
        &self,
        src: &Self::Tensor,
        src_row: usize,
        src_at: usize,
        dst: &mut Self::Tensor,
        dst_row: usize,
        dst_at: usize,
        n: usize,
        width: usize,
    ) -> Result<(), ComputeError>;

    /// DeepSeek V4's attention (see [`crate::host::latent`]) of `input.n` tokens,
    /// whose keys are added to `cache`. `out` receives `n` rows of
    /// `heads * dim`, still rotated.
    fn latent_attention(
        &self,
        params: &LatentParams,
        input: LatentTensors<'_, Self>,
        cache: &mut LatentCache,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>
    where
        Self: Sized;

    /// Normalize and/or rotate the heads of `x` in place: token `t`, head
    /// `h` is the `layout.width` values at `x[t * row + h * stride + offset ..]`.
    /// The norm (if any) runs first, over the whole head; the rope (if any)
    /// rotates token `t` for position `start + t`, or undoes that rotation.
    fn heads(
        &self,
        x: &mut Self::Tensor,
        layout: HeadLayout,
        norm: HeadNorm<'_, Self>,
        rope: Option<HeadRope<'_>>,
    ) -> Result<(), ComputeError>
    where
        Self: Sized;

    /// RMS-normalize (with `weight`) and rotate the heads of `x` (see [`Backend::heads`]).
    fn head_norm_rope(
        &self,
        x: &mut Self::Tensor,
        layout: HeadLayout,
        weight: &Self::Tensor,
        eps: f32,
        rope: &Rope,
        start: usize,
    ) -> Result<(), ComputeError>
    where
        Self: Sized,
    {
        self.heads(x, layout, HeadNorm::Weighted(weight, eps), Some(HeadRope { rope, start, inverse: false }))
    }

    /// Say, before loading weights, the widths (values per position) of the
    /// model's key/value caches and the most positions the model takes, so
    /// that a backend placing weights in limited memory leaves room for
    /// them. Nothing by default.
    fn plan_kv_cache(&self, widths: &[usize], positions: usize) -> Result<(), ComputeError> {
        let _ = (widths, positions);
        Ok(())
    }

    /// As [`Backend::plan_kv_cache`], for the indexer caches of block-sparse
    /// attention: one `(dim, block)` per cache (the size of a block key and
    /// the positions per block). Nothing by default.
    fn plan_indexer_cache(&self, caches: &[(usize, usize)], positions: usize) -> Result<(), ComputeError> {
        let _ = (caches, positions);
        Ok(())
    }

    fn kv_cache(&self, width: usize) -> Result<Self::KVCache, ComputeError>;

    /// An independent copy of `cache` (pages may be shared until written; a
    /// backend may hold it where memory is cheaper until it is used).
    fn fork_kv_cache(&self, cache: &Self::KVCache) -> Result<Self::KVCache, ComputeError>;

    /// Keep the first `len` positions of `cache` (`len` at most what it holds).
    fn truncate_kv_cache(&self, cache: &mut Self::KVCache, len: usize) -> Result<(), ComputeError>;

    /// Keep the indexer keys of the first `len` positions (blocks of `block`).
    fn truncate_indexer_cache(
        &self,
        cache: &mut Self::IndexerCache,
        len: usize,
        block: usize,
    ) -> Result<(), ComputeError>;

    /// An independent copy of a Gated DeltaNet state.
    fn copy_recurrent_state(&self, state: &Self::RecurrentState) -> Result<Self::RecurrentState, ComputeError>;

    /// A copy of a Gated DeltaNet state to keep for a while (a checkpoint):
    /// as [`Backend::copy_recurrent_state`], but a backend may hold it where
    /// memory is cheaper and move it back when it is used.
    fn park_recurrent_state(&self, state: &Self::RecurrentState) -> Result<Self::RecurrentState, ComputeError> {
        self.copy_recurrent_state(state)
    }

    /// An independent copy of a block indexer's keys (for checkpoints; a
    /// backend may hold it where memory is cheaper).
    fn copy_indexer_cache(&self, cache: &Self::IndexerCache) -> Result<Self::IndexerCache, ComputeError>;

    /// Update only the KV state of a prediction layer. Backends without
    /// a separate store can run attention and discard its output.
    fn store_kv(
        &self,
        shape: AttentionShape,
        keys: &Self::Tensor,
        values: &Self::Tensor,
        cache: &mut Self::KVCache,
    ) -> Result<(), ComputeError>
    where
        Self: Sized,
    {
        let len = shape
            .n
            .checked_mul(shape.heads)
            .and_then(|n| n.checked_mul(shape.head_dim))
            .filter(|n| *n <= usize::MAX / 2)
            .ok_or_else(|| ComputeError::Invalid("attention shape overflow".into()))?;
        let query_gate = self.zeros(2 * len)?;
        let input = AttentionInput { shape, query_gate: &query_gate, keys, values, selection: None };
        self.gated_attention(input, cache, &mut self.output(len)?)
    }

    /// Causal softmax attention with an output gate (see [`AttentionInput`]);
    /// the new keys and values are appended to `cache`.
    fn gated_attention(
        &self,
        input: AttentionInput<'_, Self>,
        cache: &mut Self::KVCache,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>
    where
        Self: Sized;

    fn indexer_cache(&self, shape: &BlockSelectShape) -> Result<Self::IndexerCache, ComputeError>;

    /// Block-sparse attention's choice of positions (Qwen4's QSA). The
    /// positions are grouped in blocks of `shape.block`; block `b` is
    /// `b * block .. (b + 1) * block` and becomes visible once complete.
    ///
    /// `raw_keys` (one per new token, `shape.dim` values) are appended to
    /// `cache`. A block's key is the mean of its members' raw keys,
    /// RMS-normalized with `key_norm` and rotated to the position of its first
    /// member. Token `t` (at position `p`) scores every visible block as
    /// `sum_h relu(queries[t, h] · key) / sqrt(dim)`, keeps the
    /// `shape.top_blocks` best, and selects their positions together with its
    /// incomplete block (`p - (p + 1) % block + 1 ..= p`).
    ///
    /// `None` means no token has more visible blocks than it keeps: every
    /// token then selects every position up to its own.
    fn select_blocks(
        &self,
        queries: &Self::Tensor,
        raw_keys: &Self::Tensor,
        shape: BlockSelectShape,
        key_norm: &Self::Tensor,
        rope: &Rope,
        cache: &mut Self::IndexerCache,
    ) -> Result<Option<Self::Selection>, ComputeError>;

    /// Place the routed experts of every layer (`layers[i]` holds layer `i`'s)
    /// in the backend's memory, or, as far as they do not fit, where the
    /// backend can still compute them.
    fn experts(&self, layers: Vec<Vec<ExpertMatrices>>) -> Result<Vec<Self::Experts>, ComputeError>;

    /// The tokens of a prompt pass, from `chunk` to `most`: as many as the
    /// device has the memory for (routed experts giving theirs up for the
    /// pass where the backend can), in steps of `chunk`.
    fn pass_tokens(&self, chunk: usize, most: usize) -> usize {
        let _ = most;
        chunk
    }

    /// A hint that `experts` will soon run over `n` tokens: a backend may
    /// start moving experts it will need. `ahead` means they run after
    /// other work queued later (the next layer's, before this layer's
    /// experts run): the move must then not wait for memory that work
    /// holds. Changes no result. Returns whether the move under way covers
    /// every expert the backend would move for them, so that a move for
    /// later experts would not hold back the rest of these (false when
    /// there is no move and the call itself would have to make one).
    fn prepare_experts(&self, experts: &Self::Experts, n: usize, ahead: bool) -> Result<bool, ComputeError> {
        let _ = (experts, n, ahead);
        Ok(false)
    }

    /// A mixture of SwiGLU experts: route each of the `n` tokens by its
    /// `logits` (`n` rows of one value per expert), or take the experts
    /// `fixed` gives (`n` rows of `top_k`, weighted by the logits' scores), then
    /// `out[t] = sum_e weight[t, e] * down_e(swiglu(gate_e x[t], up_e x[t]))`
    /// over the chosen experts, plus the `shared` expert if there is one.
    #[allow(clippy::too_many_arguments)]
    fn moe(
        &self,
        x: &Self::Tensor,
        n: usize,
        logits: &Self::Tensor,
        fixed: Option<&[usize]>,
        experts: &Self::Experts,
        routing: &Routing,
        shared: Option<SharedExpert<'_, Self>>,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>
    where
        Self: Sized;

    fn recurrent_state(&self, shape: &DeltaNetShape) -> Result<Self::RecurrentState, ComputeError>;

    /// For a two-token verification pass, optionally run both tokens and
    /// return the recurrent state after just the first. Returning None
    /// leaves all buffers untouched so the caller can use normal replay.
    fn delta_net_pair(
        &self,
        _input: &DeltaNetInput<'_, Self>,
        _state: &mut Self::RecurrentState,
        _out: &mut Self::Tensor,
    ) -> Result<Option<Self::RecurrentState>, ComputeError>
    where
        Self: Sized,
    {
        Ok(None)
    }

    /// One Gated DeltaNet step over `n` tokens: causal convolution and SiLU
    /// of `qkv`, L2 normalization of the queries and keys (queries also
    /// scaled by `1 / sqrt(key_dim)`), the gated delta rule, and the gated
    /// RMSNorm of the output with `z`. Value head `h` reads query/key head
    /// `h % key_heads`.
    fn delta_net(
        &self,
        input: DeltaNetInput<'_, Self>,
        state: &mut Self::RecurrentState,
        out: &mut Self::Tensor,
    ) -> Result<(), ComputeError>
    where
        Self: Sized;
}

/// The expert every token of a mixture of experts goes through:
/// `scale[t] * down(swiglu(gate x[t], up x[t], limit))`, where `scale[t]` is
/// `sigmoid(gate_logits[t])` (Qwen) or 1.
pub struct SharedExpert<'a, B: Backend> {
    pub gate: &'a B::Weight,
    pub up: &'a B::Weight,
    pub down: &'a B::Weight,
    /// Rows of gate and up.
    pub width: usize,
    pub limit: Option<f32>,
    /// One logit per token.
    pub gate_logits: Option<&'a B::Tensor>,
}

impl<B: Backend> SharedExpert<'_, B> {
    /// `out += shared(x)` for `n` rows of `hidden`, with the backend's
    /// general operations.
    pub fn add_to(
        &self,
        b: &B,
        x: &B::Tensor,
        n: usize,
        hidden: usize,
        out: &mut B::Tensor,
    ) -> Result<(), ComputeError> {
        let mut y: B::Tensor = b.output(n * hidden)?;
        b.dense_swiglu(x, n, [self.gate, self.up, self.down], self.width, self.limit, &mut y)?;
        if let Some(logits) = self.gate_logits {
            let mut scale: B::Tensor = b.slice(logits, 0, n)?;
            b.activate(&mut scale, 1.0, Activation::Sigmoid)?;
            b.scale_rows(&mut y, &scale)?;
        }
        b.add(out, &y)
    }
}
