use std::sync::Arc;

use crate::cpu::CPUBackend;
use crate::errors::EngineError;
use crate::kernels::Rope;
use crate::latent::{LatentCache, LatentParams};
use crate::moe::{ExpertMatrices, Routing};
use crate::weights::Matrix;

/// Where a model's arithmetic runs: the CPU, or a GPU through HIP or CUDA.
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

    /// A short name for messages ("cpu", "hip:0", …).
    fn name(&self) -> String;

    /// The CPU's workers, for the work every backend does on the host.
    fn host_kernels(&self) -> &crate::kernels::CPUKernels;

    /// Copy a weight matrix into the backend's memory (the CPU keeps the
    /// memory-mapped view).
    fn weight(&self, m: &Matrix) -> Result<Self::Weight, EngineError>;
    /// Plan the placement of a set of dense weights before uploading any of
    /// them. The iterator excludes the embedding table when it is only used
    /// for lookups. The returned loader belongs to this model alone.
    fn dense_loader<'a>(
        &self,
        _tensors: impl Iterator<Item = &'a ertlm_gguf::GGUFTensorInfo>,
    ) -> Result<impl Fn(&Matrix) -> Result<Self::Weight, EngineError>, EngineError>
    where
        Self: Sized,
    {
        Ok(|m: &Matrix| self.weight(m))
    }

    fn tensor(&self, values: &[f32]) -> Result<Self::Tensor, EngineError>;
    /// Transfer a host allocation into the backend. Host backends can
    /// reuse its storage, while accelerators copy the values as usual.
    fn tensor_owned(&self, values: Vec<f32>) -> Result<Self::Tensor, EngineError> {
        self.tensor(&values)
    }
    fn zeros(&self, len: usize) -> Result<Self::Tensor, EngineError>;
    /// `len` values for an operation to write in full: what it holds before
    /// is unspecified (a GPU skips setting it to zero).
    fn output(&self, len: usize) -> Result<Self::Tensor, EngineError> {
        self.zeros(len)
    }
    fn read(&self, t: &Self::Tensor) -> Result<Vec<f32>, EngineError>;
    /// Finish a pass without a readback, including any asynchronous errors.
    fn finish_pass(&self) -> Result<(), EngineError> {
        Ok(())
    }

    /// Consume an output tensor. Host backends can return the storage itself.
    fn take_values(&self, tensor: Self::Tensor) -> Result<Vec<f32>, EngineError> {
        self.read(&tensor)
    }

    /// First maximum per row of raw logits. Missing choices remain None
    /// until the caller actually needs that row for a committed token.
    fn greedy(&self, logits: Self::Tensor, width: usize, out: &mut [Option<u32>]) -> Result<(), EngineError> {
        crate::model::greedy_rows(&self.take_values(logits)?, width, out)
    }

    /// A copy of `len` values of `t` from `start`.
    fn slice(&self, t: &Self::Tensor, start: usize, len: usize) -> Result<Self::Tensor, EngineError>;

    /// For each `(w, out)`: `out[t] = w · x[t]` for the `n` rows of `x`.
    /// The products share their input, which is prepared once.
    fn matmuls(
        &self,
        x: &Self::Tensor,
        n: usize,
        products: &mut [(&Self::Weight, &mut Self::Tensor)],
    ) -> Result<(), EngineError>;

    /// `out = x / rms(x) * weight` for each row of `weight.len()` values.
    fn rms_norm(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        eps: f32,
        out: &mut Self::Tensor,
    ) -> Result<(), EngineError>;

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
    ) -> Result<(), EngineError>;

    /// `x += y`.
    fn add(&self, x: &mut Self::Tensor, y: &Self::Tensor) -> Result<(), EngineError>;

    /// `x = f(scale * x)` element by element.
    fn activate(&self, x: &mut Self::Tensor, scale: f32, f: Activation) -> Result<(), EngineError>;

    /// `x[t] *= s[t]`: each of the `s.len()` rows of `x` scaled by its own value.
    fn scale_rows(&self, x: &mut Self::Tensor, s: &Self::Tensor) -> Result<(), EngineError>;

    /// Try the two projections before a hyper-connection mix, scaling both
    /// by the reciprocal of the stream count and applying SiLU to the first.
    /// Return false without touching either output when unavailable.
    fn try_hyper_down(
        &self,
        _normed: &Self::Tensor,
        _n: usize,
        _streams: usize,
        _products: [(&Self::Weight, &mut Self::Tensor); 2],
    ) -> Result<bool, EngineError> {
        Ok(false)
    }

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
    ) -> Result<(), EngineError>;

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
    ) -> Result<(), EngineError> {
        let values = n
            .checked_mul(streams)
            .and_then(|r| r.checked_mul(width))
            .filter(|&len| len > 0)
            .ok_or_else(|| EngineError::Invalid("invalid hyper-connection mix sizes".into()))?;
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
    ) -> Result<(), EngineError>;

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
    ) -> Result<(), EngineError> {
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
    ) -> Result<(), EngineError>
    where
        Self: Sized;

    /// `gate = silu(gate) * up`; with a `limit`, the gate is first clamped
    /// to at most `limit` and `up` to `[-limit, limit]` (DeepSeek V4).
    fn swiglu(&self, gate: &mut Self::Tensor, up: &Self::Tensor, limit: Option<f32>) -> Result<(), EngineError>;

    /// Apply gate and up projections, SwiGLU and the down projection.
    fn dense_swiglu(
        &self,
        x: &Self::Tensor,
        n: usize,
        [gate, up, down]: [&Self::Weight; 3],
        width: usize,
        limit: Option<f32>,
        out: &mut Self::Tensor,
    ) -> Result<(), EngineError> {
        let length: usize = n.checked_mul(width).ok_or_else(|| EngineError::Invalid("SwiGLU output size".into()))?;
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
    ) -> Result<(), EngineError>;

    /// The streams after a block (see [`crate::manifold`]):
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
    ) -> Result<(), EngineError>;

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
    ) -> Result<(), EngineError>;

    /// DeepSeek V4's attention (see [`crate::latent`]) of `input.n` tokens,
    /// whose keys are added to `cache`. `out` receives `n` rows of
    /// `heads * dim`, still rotated.
    fn latent_attention(
        &self,
        params: &LatentParams,
        input: LatentTensors<'_, Self>,
        cache: &mut LatentCache,
        out: &mut Self::Tensor,
    ) -> Result<(), EngineError>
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
    ) -> Result<(), EngineError>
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
    ) -> Result<(), EngineError>
    where
        Self: Sized,
    {
        self.heads(x, layout, HeadNorm::Weighted(weight, eps), Some(HeadRope { rope, start, inverse: false }))
    }

    /// Say, before loading weights, the widths (values per position) of the
    /// model's key/value caches and the most positions the model takes, so
    /// that a backend placing weights in limited memory leaves room for
    /// them. Nothing by default.
    fn plan_kv_cache(&self, widths: &[usize], positions: usize) -> Result<(), EngineError> {
        let _ = (widths, positions);
        Ok(())
    }

    /// As [`Backend::plan_kv_cache`], for the indexer caches of block-sparse
    /// attention: one `(dim, block)` per cache (the size of a block key and
    /// the positions per block). Nothing by default.
    fn plan_indexer_cache(&self, caches: &[(usize, usize)], positions: usize) -> Result<(), EngineError> {
        let _ = (caches, positions);
        Ok(())
    }

    fn kv_cache(&self, width: usize) -> Result<Self::KVCache, EngineError>;

    /// An independent copy of `cache` (pages may be shared until written; a
    /// backend may hold it where memory is cheaper until it is used).
    fn fork_kv_cache(&self, cache: &Self::KVCache) -> Result<Self::KVCache, EngineError>;

    /// Keep the first `len` positions of `cache` (`len` at most what it holds).
    fn truncate_kv_cache(&self, cache: &mut Self::KVCache, len: usize) -> Result<(), EngineError>;

    /// Keep the indexer keys of the first `len` positions (blocks of `block`).
    fn truncate_indexer_cache(
        &self,
        cache: &mut Self::IndexerCache,
        len: usize,
        block: usize,
    ) -> Result<(), EngineError>;

    /// An independent copy of a Gated DeltaNet state.
    fn copy_recurrent_state(&self, state: &Self::RecurrentState) -> Result<Self::RecurrentState, EngineError>;

    /// A copy of a Gated DeltaNet state to keep for a while (a checkpoint):
    /// as [`Backend::copy_recurrent_state`], but a backend may hold it where
    /// memory is cheaper and move it back when it is used.
    fn park_recurrent_state(&self, state: &Self::RecurrentState) -> Result<Self::RecurrentState, EngineError> {
        self.copy_recurrent_state(state)
    }

    /// An independent copy of a block indexer's keys (for checkpoints; a
    /// backend may hold it where memory is cheaper).
    fn copy_indexer_cache(&self, cache: &Self::IndexerCache) -> Result<Self::IndexerCache, EngineError>;

    /// Update only the KV state of a prediction layer. Backends without
    /// a separate store can run attention and discard its output.
    fn store_kv(
        &self,
        shape: AttentionShape,
        keys: &Self::Tensor,
        values: &Self::Tensor,
        cache: &mut Self::KVCache,
    ) -> Result<(), EngineError>
    where
        Self: Sized,
    {
        let len = shape
            .n
            .checked_mul(shape.heads)
            .and_then(|n| n.checked_mul(shape.head_dim))
            .filter(|n| *n <= usize::MAX / 2)
            .ok_or_else(|| EngineError::Invalid("attention shape overflow".into()))?;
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
    ) -> Result<(), EngineError>
    where
        Self: Sized;

    fn indexer_cache(&self, shape: &BlockSelectShape) -> Result<Self::IndexerCache, EngineError>;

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
    ) -> Result<Option<Self::Selection>, EngineError>;

    /// Place the routed experts of every layer (`layers[i]` holds layer `i`'s)
    /// in the backend's memory, or, as far as they do not fit, where the
    /// backend can still compute them.
    fn experts(&self, layers: Vec<Vec<ExpertMatrices>>) -> Result<Vec<Self::Experts>, EngineError>;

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
    fn prepare_experts(&self, experts: &Self::Experts, n: usize, ahead: bool) -> Result<bool, EngineError> {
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
    ) -> Result<(), EngineError>
    where
        Self: Sized;

    fn recurrent_state(&self, shape: &DeltaNetShape) -> Result<Self::RecurrentState, EngineError>;

    /// Try the complete gated attention block on a committed prompt.
    /// On false the cache and output are unchanged.
    fn try_attention_project(
        &self,
        _x: &Self::Tensor,
        _layer: AttentionBlock<'_, Self>,
        _cache: &mut Self::KVCache,
        _out: &mut Self::Tensor,
    ) -> Result<bool, EngineError>
    where
        Self: Sized,
    {
        Ok(false)
    }

    /// Optionally fuse the input projections, recurrent step, and output
    /// projection of a committed prompt. With a block, take the unnormalized
    /// input, apply both norms, dense SwiGLU and both residual additions
    /// using the same epsilon as the mixer. Return false with the history,
    /// state and output unchanged to use the individual operations.
    fn try_delta_project(
        &self,
        x: &Self::Tensor,
        n: usize,
        weights: &DeltaNetWeights<Self>,
        block: Option<DenseBlock<'_, Self>>,
        state: &mut Self::RecurrentState,
        out: &mut Self::Tensor,
    ) -> Result<bool, EngineError>
    where
        Self: Sized,
    {
        self.try_delta_group(x, n, &mut [DeltaPass { weights, block, state }], out)
    }

    /// Maximum number of consecutive recurrent layers worth submitting
    /// together in one pass over a committed prompt.
    fn delta_span(&self, _n: usize) -> usize {
        1
    }

    /// Run matching layers as one transaction. A refusal leaves every
    /// state untouched so that the caller can submit one layer at a time.
    fn try_delta_group(
        &self,
        _x: &Self::Tensor,
        _n: usize,
        _steps: &mut [DeltaPass<'_, Self>],
        _out: &mut Self::Tensor,
    ) -> Result<bool, EngineError>
    where
        Self: Sized,
    {
        Ok(false)
    }

    /// For a two-token verification pass, optionally run both tokens and
    /// return the recurrent state after just the first. Returning None
    /// leaves all buffers untouched so the caller can use normal replay.
    fn delta_net_pair(
        &self,
        _input: &DeltaNetInput<'_, Self>,
        _state: &mut Self::RecurrentState,
        _out: &mut Self::Tensor,
    ) -> Result<Option<Self::RecurrentState>, EngineError>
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
    ) -> Result<(), EngineError>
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
    ) -> Result<(), EngineError> {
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

/// A backend chosen at run time.
#[derive(Clone)]
pub enum Device {
    CPU(Arc<CPUBackend>),
    #[cfg(feature = "gpu")]
    GPU(Arc<crate::gpu::GPUBackend>),
}

/// How a GPU places and stores weights.
#[derive(Clone, Copy, Debug)]
pub struct GPUOptions {
    /// Bytes of GPU memory kept free for caches and work buffers when
    /// placing weights.
    pub reserve: usize,
    /// Store matrices of 16-bit floats (bf16, f16) as Q8_0 in GPU memory:
    /// roughly half the storage, with a shared quantization scale per block.
    /// Qwen4 residual-stream up-projections of rank <= 256 retain their source
    /// type. F32 and already quantized matrices also retain their source type.
    pub compact_weights: bool,
    /// Exempt each matrix up to this original size in bytes from compaction.
    /// Zero keeps the default memory budget. Applies to expert matrices too.
    pub keep_bytes: usize,
    /// Pin the routed experts' memory in the model file (page-locked RAM),
    /// so that the GPU copies them straight from it when they move into its
    /// memory or are computed there for a prompt: about 25 GB/s against the
    /// 15 GB/s of copying them through staging memory, and no CPU time.
    /// Pinned memory cannot be swapped or reclaimed while the model is
    /// loaded. `None` pins when what stays unpinned is at least 16 GiB and a
    /// quarter of the RAM (Linux only).
    pub pin_experts: Option<bool>,
    /// Tokens from which a product of a matrix left in RAM (no room on the
    /// GPU) is computed on the GPU, the matrix copied there for it; fewer
    /// are computed by the CPU, which reads the matrix from RAM faster than
    /// the bus copies it but computes far more slowly. The copies come
    /// from pinned memory under the same rule as the experts' (see
    /// `pin_experts`).
    pub copy_tokens: usize,
    /// Measure the time of every operation (each waits for the GPU before
    /// and after it, so the whole runs slower) and print a table to the
    /// standard error when the backend closes.
    pub profile: bool,
    /// How key/value caches store keys and values.
    pub kv_type: KVCacheType,
    /// Device memory that key/value cache pages leave free for work buffers:
    /// past it, pages go to pinned host memory, which the GPU reads across
    /// its bus (slower, but a long context does not run out of memory).
    pub kv_floor: usize,
    /// Positions of key/value cache that routed experts leave device memory
    /// for (see [`Backend::plan_kv_cache`]), at most half of the memory
    /// they could take: a long prompt reads its cache many times, from
    /// pinned host memory several times slower. Dense weights do not give
    /// way (each is read for every token). 0 leaves none.
    pub kv_positions: usize,
    /// Tokens of the longest pass (a prompt chunk). The reserve covers the
    /// temporaries of [`Device::RESERVE_TOKENS`]; routed experts also leave
    /// the memory of the temporaries beyond that (within the same half of
    /// their room as the key/value cache).
    pub prefill_tokens: usize,
    /// Metal: tokens from which a batch of matrix products may run on the
    /// GPU; batches of fewer run on the CPU. A batch is one submission that
    /// the CPU waits for, which takes about as long as the CPU's own
    /// product of a megabyte of weights by a few tokens, and the GPU's
    /// kernels for fewer than 16 tokens are slower than the CPU's.
    pub metal_tokens: usize,
    /// Enable f16 input tiles for Q8_0, Q4_K, Q5_K and Q6_K on Metal 4. Off by default.
    pub metal_f16: bool,
    /// Metal: the least work for which a batch runs on the GPU, as the
    /// bytes of its matrices times its tokens; batches of less run on the
    /// CPU.
    pub metal_work: usize,
}

/// How key/value caches store keys and values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KVCacheType {
    /// f16, as the model computes them (rounded to 16 bits).
    F16,
    /// 8-bit integers with an f16 scale per 32 values (ggml's Q8_0): half
    /// the memory and the reading of f16, with a relative rounding of about
    /// 2^-8. GPU only.
    Q8,
}

impl KVCacheType {
    pub fn parse(text: &str) -> Result<KVCacheType, String> {
        match text {
            "f16" => Ok(KVCacheType::F16),
            "q8" | "q8_0" => Ok(KVCacheType::Q8),
            _ => Err(format!("unknown cache type {text:?} (f16 or q8)")),
        }
    }
}

impl Default for GPUOptions {
    fn default() -> GPUOptions {
        GPUOptions {
            reserve: Device::DEFAULT_GPU_RESERVE,
            compact_weights: true,
            keep_bytes: 0,
            pin_experts: None,
            copy_tokens: Device::DEFAULT_COPY_TOKENS,
            profile: false,
            kv_type: KVCacheType::F16,
            kv_floor: Device::DEFAULT_KV_FLOOR,
            kv_positions: Device::DEFAULT_KV_POSITIONS,
            prefill_tokens: Device::RESERVE_TOKENS,
            metal_tokens: Device::DEFAULT_METAL_TOKENS,
            metal_f16: false,
            metal_work: Device::DEFAULT_METAL_WORK,
        }
    }
}

/// Which device to run on, as a user names it: `cpu`, `gpu` (the first GPU)
/// or `gpu:N`, or the default Apple Silicon device (`metal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
    CPU,
    GPU(usize),
    Metal,
}

impl DeviceChoice {
    pub fn parse(text: &str) -> Result<DeviceChoice, String> {
        match text {
            "cpu" => Ok(DeviceChoice::CPU),
            "metal" => Ok(DeviceChoice::Metal),
            "gpu" => Ok(DeviceChoice::GPU(0)),
            _ => match text.strip_prefix("gpu:").map(str::parse::<usize>) {
                Some(Ok(n)) => Ok(DeviceChoice::GPU(n)),
                _ => Err(format!("unknown device {text:?} (cpu, gpu, gpu:N or metal)")),
            },
        }
    }
}

impl std::fmt::Display for DeviceChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeviceChoice::CPU => write!(f, "cpu"),
            DeviceChoice::Metal => write!(f, "metal"),
            DeviceChoice::GPU(n) => write!(f, "gpu:{n}"),
        }
    }
}

impl Device {
    /// Open the chosen device; the CPU uses `kernels`.
    pub fn open(choice: DeviceChoice, kernels: crate::kernels::CPUKernels) -> Result<Device, EngineError> {
        Device::open_with(choice, kernels, GPUOptions::default())
    }

    /// Bytes of GPU memory kept free for caches and work buffers by default:
    /// what prompt passes of the default chunk (2048 tokens) need next to a
    /// model that fills the rest, with its prediction layer (measured with
    /// Qwen4 35B A3B on a 16 GB card: 2 GiB ran out of memory there).
    pub const DEFAULT_GPU_RESERVE: usize = 5 << 29;

    /// Tokens from which a product of a matrix left in RAM is computed on
    /// the GPU by default (see [`GPUOptions::copy_tokens`]): the CPU's
    /// products of one or a few tokens read the matrix at the RAM's speed,
    /// faster than the bus copies it; Qwen3.6 27B Q4_K_M (2.2 GB of it in
    /// RAM on a 16 GB card) read 2048-token prompts at 52.7 tok/s with
    /// every product of those matrices on the CPU, 199.5 with them copied.
    pub const DEFAULT_COPY_TOKENS: usize = 16;

    /// Tokens of the pass whose temporaries the default reserve was sized
    /// for (see [`GPUOptions::prefill_tokens`]).
    pub const RESERVE_TOKENS: usize = 2048;

    /// Device memory key/value caches leave free by default: what the work
    /// buffers of a prompt pass need. Measured on Qwen4 35B A3B (16 GB card):
    /// passes of 4096 tokens ran at 64K and 256K contexts with this floor;
    /// adding their extra temporaries to it (640 MiB) put more of a 64K
    /// cache in host memory and slowed the prompt from 1274 to 913 tok/s.
    pub const DEFAULT_KV_FLOOR: usize = 3 << 29;

    /// Positions of key/value cache planned in device memory by default
    /// (the engine plans its context length instead).
    pub const DEFAULT_KV_POSITIONS: usize = 32768;

    /// Tokens from which Metal computes a batch of products by default
    /// (see [`GPUOptions::metal_tokens`]): from 16 its kernels work on
    /// tiles of 32 tokens. Measured on an Apple M5 with Q8_0 matrices of
    /// Qwen3.5 0.8B: one token took the GPU 0.24-0.33 ms against the CPU's
    /// 0.02-0.04 ms (0.56-6.7 MB matrices), and 2 to 12 tokens 0.2-0.9 ms
    /// against 0.04-0.46 ms.
    pub const DEFAULT_METAL_TOKENS: usize = 16;

    /// The work from which Metal computes a batch by default (see
    /// [`GPUOptions::metal_work`]). Measured as above, from 16 tokens the
    /// GPU was the faster one from about 70 MB of matrix times tokens
    /// (2.2 MB by 32 tokens: 0.29 ms against 0.30 ms; 3.9 MB by 16: 0.35
    /// against 0.31; 6.7 MB by 16: 0.43 against 0.51; 0.56 MB by 256:
    /// 0.35 against 0.62).
    pub const DEFAULT_METAL_WORK: usize = 64 << 20;

    /// Open the chosen device; the CPU uses `kernels` (a GPU too, for the
    /// weights it does not hold), and a GPU places weights as `gpu` says.
    pub fn open_with(
        choice: DeviceChoice,
        kernels: crate::kernels::CPUKernels,
        gpu: GPUOptions,
    ) -> Result<Device, EngineError> {
        match choice {
            DeviceChoice::CPU => {
                if gpu.kv_type != KVCacheType::F16 {
                    return Err(EngineError::Unsupported("the CPU keeps key/value caches as f16 only".into()));
                }
                Ok(Device::CPU(Arc::new(CPUBackend::new(kernels))))
            }
            #[cfg(feature = "gpu")]
            DeviceChoice::GPU(n) => Ok(Device::GPU(Arc::new(
                crate::gpu::GPUBackend::open(n, kernels, gpu.reserve)?
                    .with_compact_weights(gpu.compact_weights)
                    .with_keep_bytes(gpu.keep_bytes)
                    .with_pinned_experts(gpu.pin_experts)
                    .with_copy_tokens(gpu.copy_tokens)
                    .with_profile(gpu.profile)
                    .with_kv_cache(
                        match gpu.kv_type {
                            KVCacheType::F16 => ertlm_gpu::KVType::F16,
                            KVCacheType::Q8 => ertlm_gpu::KVType::Q8,
                        },
                        gpu.kv_floor,
                    )
                    .with_kv_positions(gpu.kv_positions)
                    .with_prefill_tokens(gpu.prefill_tokens),
            ))),
            #[cfg(all(not(feature = "gpu"), feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            DeviceChoice::GPU(0) => Device::open_with(DeviceChoice::Metal, kernels, gpu),
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            DeviceChoice::Metal => {
                if gpu.kv_type != KVCacheType::F16 {
                    return Err(EngineError::Unsupported("Metal keeps key/value caches as f16 only".into()));
                }
                Ok(Device::CPU(Arc::new(
                    CPUBackend::new(kernels)
                        .with_metal_tiles(gpu.reserve, gpu.metal_f16)?
                        .with_metal_dispatch(gpu.metal_tokens, gpu.metal_work),
                )))
            }
            #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
            DeviceChoice::Metal => Err(EngineError::Unsupported(
                "Metal needs Apple Silicon macOS and a build with --features metal".into(),
            )),
            #[cfg(not(feature = "gpu"))]
            DeviceChoice::GPU(_) => Err(EngineError::Unsupported(
                "GPU unavailable (build with --features hip, cuda or metal and choose a valid device)".into(),
            )),
        }
    }

    /// The backend's name for messages.
    pub fn name(&self) -> String {
        match self {
            Device::CPU(b) => b.name(),
            #[cfg(feature = "gpu")]
            Device::GPU(b) => b.name(),
        }
    }

    /// The CPU's workers, which every backend uses for its work on the host.
    pub fn host_kernels(&self) -> &crate::kernels::CPUKernels {
        match self {
            Device::CPU(b) => b.host_kernels(),
            #[cfg(feature = "gpu")]
            Device::GPU(b) => b.host_kernels(),
        }
    }
}

/// Where the heads of a [`Backend::heads`] tensor are.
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
    pub(crate) fn valid_kv(&self, start: usize, width: usize, keys: usize, values: usize) -> bool {
        width != 0
            && self.n > 0
            && self.start == start
            && self.start.checked_add(self.n).is_some()
            && self.kv_heads.checked_mul(self.head_dim) == Some(width)
            && self.n.checked_mul(width) == Some(keys)
            && values == keys
    }

    pub(crate) fn valid_queries(&self, queries: usize, out: usize) -> bool {
        self.head_dim > 0
            && self.kv_heads > 0
            && self.heads > 0
            && self.heads.is_multiple_of(self.kv_heads)
            && self.n.checked_mul(self.heads).and_then(|n| n.checked_mul(self.head_dim)) == Some(out)
            && out.checked_mul(2) == Some(queries)
            && self.start.checked_add(self.n).is_some()
    }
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

/// The tensors of [`Backend::latent_attention`] (see [`crate::latent::LatentInputs`]).
pub struct LatentTensors<'a, B: Backend> {
    pub n: usize,
    pub start: usize,
    pub queries: &'a B::Tensor,
    pub keys: &'a B::Tensor,
    pub compress: Option<(&'a B::Tensor, &'a B::Tensor)>,
    /// The indexer's compressor projections, queries and head weights.
    pub index: Option<[&'a B::Tensor; 4]>,
}

/// An element-wise function (see [`Backend::activate`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    SiLU,
    Sigmoid,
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

/// The sizes of an [`NgramMixInput`].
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
        self.streams * self.width
    }

    /// Rows of convolution history: `(conv_kernel - 1) * dilation`.
    pub fn history_rows(&self) -> usize {
        (self.conv_kernel - 1) * self.dilation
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

#[derive(Clone, Copy, Debug)]
pub struct DeltaNetShape {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    pub eps: f32,
    pub gate: GateActivation,
}

/// Weights of one Gated DeltaNet mixer, including the output projection.
pub struct DeltaNetWeights<B: Backend> {
    pub shape: DeltaNetShape,
    pub hidden: usize,
    pub qkv: B::Weight,
    pub gate: B::Weight,
    pub alpha: B::Weight,
    pub beta: B::Weight,
    /// Negative exponential of the log decay, per value head.
    pub a: B::Tensor,
    pub dt_bias: B::Tensor,
    /// Tap-major, oldest first.
    pub conv: B::Tensor,
    pub norm: B::Tensor,
    pub output: B::Weight,
}

/// The two norms and feed-forward weights around a mixer.
pub struct DenseBlock<'a, B: Backend> {
    pub input_norm: &'a B::Tensor,
    pub post_norm: &'a B::Tensor,
    /// Gate, up and down. No clipping.
    pub ffn: [&'a B::Weight; 3],
}

/// A projected recurrent layer and the state whose update it owns.
pub struct DeltaPass<'a, B: Backend> {
    pub weights: &'a DeltaNetWeights<B>,
    pub block: Option<DenseBlock<'a, B>>,
    pub state: &'a mut B::RecurrentState,
}

/// The projections and normalization of a dense gated attention layer.
pub struct AttentionBlock<'a, B: Backend> {
    pub shape: AttentionShape,
    pub eps: f32,
    pub rope: &'a Rope,
    pub query_norm: &'a B::Tensor,
    pub key_norm: &'a B::Tensor,
    /// Query and gate, key, value, then the output projection.
    pub matrices: [&'a B::Weight; 4],
    pub block: DenseBlock<'a, B>,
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
    pub fn check(&self) -> Result<(), EngineError> {
        let sizes: [usize; 5] = [self.key_heads, self.value_heads, self.key_dim, self.value_dim, self.conv_kernel];
        if sizes.contains(&0)
            || !self.value_heads.is_multiple_of(self.key_heads)
            || self.state_values().is_none_or(|values| values > DeltaNetShape::MAX_STATE_VALUES)
            || self
                .conv_kernel
                .checked_mul(self.channels())
                .is_none_or(|values| values > DeltaNetShape::MAX_STATE_VALUES)
        {
            return Err(EngineError::Invalid(format!(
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
