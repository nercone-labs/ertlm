//! `deepseek4`: DeepSeek V4 (Pro, Flash).
//!
//! Every layer is attention then a mixture of experts, joined to a residual of
//! `hyper_connection.count` streams by manifold-constrained hyper-connections
//! ([`crate::manifold`]). The attention has low-rank
//! queries (`q_a`, normalized, `q_b`, every head RMS-normalized without a
//! weight), one shared key/value head, a sliding window, compressed keys at
//! the layer's `compress_ratios` (0, 4 or 128; at 4 an indexer chooses among
//! them), learnt sinks, and a grouped low-rank output: the output's rotation is
//! undone, then each group of heads has its own projection (`attn_output_a`)
//! before `attn_output_b`.
//!
//! A compressed key stands for a block of `r` positions:
//!
//! ```text
//! key_b[c] = sum_j softmax_j(score_j[c]) * kv_j[c]       (per channel, over the block's rows)
//! key_b    = rope(rms_norm(key_b) * norm, at the block's first position)
//! ```
//!
//! where `kv_j` and `score_j` are projections of the layer's input and
//! `score_j` also gets a learnt bias for the row's place in its block. With `r = 4`
//! a block also takes the first half of the previous block's rows (the first
//! block has no previous one). At `r = 128` a token attends to every complete
//! block's key. At `r = 4` it chooses `top_k` of them by index keys, which are
//! compressed the same way from their own projections: block `b` scores
//! `sum_h w[h] * relu(q[h] · key_b)`.
//!
//! Rope rotates the last `rope.dimension_count` values of a head in adjacent
//! pairs. Layers with compression rotate with
//! `attention.compress_rope_freq_base` and the file's YaRN scaling; the others
//! with `rope.freq_base`, unscaled. The first `hash_layer_count` layers route
//! each token to fixed experts (`ffn_gate_tid2eid`); the others by
//! `sqrt(softplus(logit))` plus a bias for the choice. Experts and the shared
//! experts clamp their SwiGLU (`swiglu_clamp_exp`, `swiglu_clamp_shexp`).
//!
//! The reference is llama.cpp's `src/models/deepseek4.cpp`. The
//! multi-token-prediction layers at the end of the file are not used here.

use std::sync::Arc;

use ertlm_compute::operands::{HeadLayout, HeadNorm, HeadRope, KeyChoice};
use ertlm_compute::{
    AttentionShape, AttentionSource, Backend, Compression, Compressor, ExpertGate, ExpertMatrices, Experts, Gating,
    KeyGroups, Matrix, PagedKV, PagedKeys, Rope, Routing, SharedExpert, Tensor, Weight, Yarn,
};
use ertlm_gguf::GGUFValue;

use super::latent::{Window, finish_blocks, project_groups, single_heads};
use crate::errors::EngineError;
use crate::manifold::Manifold;
use crate::model::{LogitRows, Model, ModelInfo, Sequence};
use crate::weights::Weights;

/// The shape of a `deepseek4` model, read from GGUF metadata.
#[derive(Clone, Debug)]
pub struct DeepSeek4Config {
    /// Layers of the main model, and the blocks of the file with the
    /// multi-token-prediction layers after them.
    pub layers: usize,
    pub blocks: usize,
    pub hidden: usize,
    pub vocabulary: usize,
    pub context_length: usize,
    pub eps: f32,
    pub heads: usize,
    pub head_dim: usize,
    pub rope_dimensions: usize,
    pub rope_base: f64,
    pub compress_rope_base: f64,
    pub yarn: Option<Yarn>,
    pub q_rank: usize,
    pub window: usize,
    pub output_groups: usize,
    pub output_rank: usize,
    /// Per layer: 0, 4 or 128.
    pub compress_ratios: Vec<usize>,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_top_k: usize,
    pub streams: usize,
    pub sinkhorn_iterations: usize,
    pub hyper_eps: f32,
    pub experts: usize,
    pub experts_used: usize,
    pub expert_feed_forward: Vec<usize>,
    pub shared_experts: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    /// Per layer; 0 means no limit.
    pub swiglu_limit: Vec<f32>,
    pub shared_swiglu_limit: Vec<f32>,
    pub hash_layers: usize,
}

struct HyperWeights {
    projection: Weight,
    manifold: Manifold,
}

/// What makes one row of the positions of a block.
struct CompressorWeights {
    shape: Compression,
    kv: Weight,
    gate: Weight,
    /// Added to the scores of a block's positions.
    bias: Tensor,
    norm: Tensor,
}

struct IndexerWeights {
    query: Weight,
    weights: Weight,
    compressor: CompressorWeights,
    rope: Rope,
}

struct AttentionWeights {
    norm: Tensor,
    q_a: Weight,
    q_a_norm: Tensor,
    q_b: Weight,
    kv: Weight,
    kv_norm: Tensor,
    /// One per output group.
    output_a: Vec<Weight>,
    output_b: Weight,
    /// One score for each head that belongs to no position.
    sinks: Tensor,
    compressor: Option<CompressorWeights>,
    indexer: Option<IndexerWeights>,
    rope: Rope,
}

/// What one layer keeps of a sequence.
struct LayerCache {
    window: Window,
    compressed: Option<(Compressor, PagedKV)>,
    /// The keys that compressed rows are chosen by.
    index: Option<(Compressor, PagedKeys)>,
}

struct FeedForwardWeights {
    norm: Tensor,
    router: Weight,
    /// For hash layers: per token, its experts (`experts_used` each).
    fixed: Option<Vec<usize>>,
    routing: Routing,
    experts: Option<Experts>,
    shared_gate: Weight,
    shared_up: Weight,
    shared_down: Weight,
    shared_limit: Option<f32>,
    /// Hidden size of the shared experts together.
    shared_width: usize,
}

struct Layer {
    attention_hyper: HyperWeights,
    attention: AttentionWeights,
    ffn_hyper: HyperWeights,
    ffn: FeedForwardWeights,
}

/// A block's input, and the `post` and `comb` weights of its hyper-connection
/// (none for the head).
type HyperInput = (Tensor, Option<(Tensor, Tensor)>);

/// A loaded `deepseek4` model on a backend.
pub struct DeepSeek4Model {
    config: DeepSeek4Config,
    info: ModelInfo,
    backend: Arc<Backend>,
    embedding: Matrix,
    layers: Vec<Layer>,
    head_hyper: HyperWeights,
    output_norm: Tensor,
    output: Weight,
    /// Ones, for the unweighted norm of the whole residual.
    ones: Tensor,
}

/// One token sequence run through a [`DeepSeek4Model`].
pub struct DeepSeek4Sequence {
    model: Arc<DeepSeek4Model>,
    caches: Vec<LayerCache>,
    length: usize,
    capacity: usize,
    broken: bool,
    states_touched: bool,
}

impl DeepSeek4Config {
    pub const ARCHITECTURE: &'static str = "deepseek4";

    /// The largest size of one dimension a model file may declare (see `qwen35`).
    pub const MAX_DIMENSION: usize = 1 << 20;

    /// `expert_gating_func` for `sqrt(softplus(x))` (llama.cpp's numbering).
    pub const SQRT_SOFTPLUS: usize = 4;

    pub fn from_weights(w: &Weights) -> Result<DeepSeek4Config, EngineError> {
        if w.architecture() != DeepSeek4Config::ARCHITECTURE {
            return Err(EngineError::Unsupported(format!("architecture {} is not deepseek4", w.architecture())));
        }
        DeepSeek4Config::read(w, &[0, 4, 128])
    }

    /// The keys DeepSeek V4 and V4.1 share, under `w`'s architecture, with
    /// the compression ratios the architecture knows.
    pub(crate) fn read(w: &Weights, ratios: &[usize]) -> Result<DeepSeek4Config, EngineError> {
        let invalid = |m: String| EngineError::Invalid(m);
        let blocks: usize = w.usize("block_count")?;
        let predict: usize = match w.get("nextn_predict_layers") {
            Some(_) => w.usize("nextn_predict_layers")?,
            None => 0,
        };
        // As llama.cpp: prediction layers count only if the file has them.
        let main: usize = blocks.saturating_sub(predict);
        let predict: usize = if w.has(&format!("blk.{main}.nextn.eh_proj.weight")) { predict } else { 0 };
        let layers: usize = blocks
            .checked_sub(predict)
            .filter(|l| *l > 0 && *l <= DeepSeek4Config::MAX_DIMENSION)
            .ok_or_else(|| invalid(format!("{predict} prediction layers of {blocks} blocks")))?;
        if w.usize("expert_gating_func")? != DeepSeek4Config::SQRT_SOFTPLUS {
            return Err(EngineError::Unsupported("expert gating other than sqrt(softplus)".into()));
        }
        let head_dim: usize = w.usize("attention.key_length")?;
        if w.usize("attention.value_length")? != head_dim {
            return Err(EngineError::Unsupported("attention value size differs from key size".into()));
        }
        let rope_dimensions: usize = w.usize("rope.dimension_count")?;
        let compress_ratios: Vec<usize> = w.per_layer("attention.compress_ratios", layers)?;
        if let Some(r) = compress_ratios.iter().find(|r| !ratios.contains(*r)) {
            return Err(EngineError::Unsupported(format!("compression ratio {r} (known: {ratios:?})")));
        }
        // DeepSeek cancels YaRN's attention factor (as llama.cpp's
        // dsv4_rope_attn_factor does), so the rotation keeps magnitudes.
        let yarn: Option<Yarn> = w.yarn()?.map(|y| Yarn { magnitude: 1.0, ..y });
        let swiglu_limit: Vec<f32> = w.per_layer_f32("swiglu_clamp_exp", layers)?;
        let shared_swiglu_limit: Vec<f32> = match w.get("swiglu_clamp_shexp") {
            Some(_) => w.per_layer_f32("swiglu_clamp_shexp", layers)?,
            None => swiglu_limit.clone(),
        };
        let embedding: &ertlm_gguf::GGUFTensorInfo =
            w.split().tensor("token_embd.weight").ok_or_else(|| invalid("missing token_embd.weight".into()))?.info;
        let scale: f64 = w.finite("expert_weights_scale")?;
        let config: DeepSeek4Config = DeepSeek4Config {
            layers,
            blocks,
            hidden: w.usize("embedding_length")?,
            vocabulary: embedding.rows() as usize,
            context_length: w.usize("context_length")?,
            eps: w.positive("attention.layer_norm_rms_epsilon", true)? as f32,
            heads: w.usize("attention.head_count")?,
            head_dim,
            rope_dimensions,
            rope_base: w.positive("rope.freq_base", false)?,
            compress_rope_base: w.positive("attention.compress_rope_freq_base", false)?,
            yarn,
            q_rank: w.usize("attention.q_lora_rank")?,
            window: w.usize("attention.sliding_window")?,
            output_groups: w.usize("attention.output_group_count")?,
            output_rank: w.usize("attention.output_lora_rank")?,
            compress_ratios,
            indexer_heads: w.usize("attention.indexer.head_count")?,
            indexer_dim: w.usize("attention.indexer.key_length")?,
            indexer_top_k: w.usize("attention.indexer.top_k")?,
            streams: w.usize("hyper_connection.count")?,
            sinkhorn_iterations: w.usize("hyper_connection.sinkhorn_iterations")?,
            hyper_eps: w.positive("hyper_connection.epsilon", true)? as f32,
            experts: w.usize("expert_count")?,
            experts_used: {
                let used: Vec<usize> = w.per_layer("expert_used_count", layers)?;
                if used.iter().any(|u| *u != used[0]) {
                    return Err(EngineError::Unsupported("a different number of experts per layer".into()));
                }
                used[0]
            },
            expert_feed_forward: w.per_layer("expert_feed_forward_length", layers)?,
            shared_experts: w.usize("expert_shared_count")?,
            expert_weights_scale: if scale == 0.0 { 1.0 } else { scale as f32 },
            expert_weights_norm: w
                .get("expert_weights_norm")
                .and_then(GGUFValue::as_bool)
                .ok_or_else(|| invalid(format!("missing or non-boolean {}.expert_weights_norm", w.architecture())))?,
            swiglu_limit,
            shared_swiglu_limit,
            hash_layers: w.usize("hash_layer_count")?,
        };
        config.check_sizes()?;
        Ok(config)
    }

    fn check_sizes(&self) -> Result<(), EngineError> {
        let mut sizes: Vec<(&str, usize)> = vec![
            ("hidden", self.hidden),
            ("vocabulary", self.vocabulary),
            ("heads", self.heads),
            ("head_dim", self.head_dim),
            ("q_rank", self.q_rank),
            ("window", self.window),
            ("output_groups", self.output_groups),
            ("output_rank", self.output_rank),
            ("streams", self.streams),
            ("sinkhorn_iterations", self.sinkhorn_iterations),
            ("experts", self.experts),
            ("experts_used", self.experts_used),
        ];
        sizes.extend(self.expert_feed_forward.iter().map(|f| ("expert_feed_forward", *f)));
        if self.compress_ratios.iter().any(|r| *r != 0 && *r != 128) {
            sizes.extend([
                ("indexer_heads", self.indexer_heads),
                ("indexer_dim", self.indexer_dim),
                ("indexer_top_k", self.indexer_top_k),
            ]);
        }
        for (name, size) in sizes {
            if size == 0 || size > DeepSeek4Config::MAX_DIMENSION {
                return Err(EngineError::Invalid(format!("{name} = {size} is out of range")));
            }
        }
        // Whether or not a layer uses them, sizes are added to these.
        for (name, size) in [("indexer_heads", self.indexer_heads), ("indexer_dim", self.indexer_dim)] {
            if size > DeepSeek4Config::MAX_DIMENSION {
                return Err(EngineError::Invalid(format!("{name} = {size} is out of range")));
            }
        }
        let invalid = |m: String| Err(EngineError::Invalid(m));
        if self.experts_used > self.experts || self.hash_layers > self.layers {
            return invalid(format!(
                "{} of {} experts, {} hash layers",
                self.experts_used, self.experts, self.hash_layers
            ));
        }
        if self.shared_experts > 64
            || self.streams > 64
            || self.sinkhorn_iterations > 1000
            || self.streams * self.hidden > DeepSeek4Config::MAX_DIMENSION
        {
            return invalid(format!("{} shared experts, {} streams", self.shared_experts, self.streams));
        }
        if self.rope_dimensions == 0
            || !self.rope_dimensions.is_multiple_of(2)
            || self.rope_dimensions > self.head_dim
            || (self.compress_ratios.iter().any(|r| *r != 0 && *r != 128) && self.rope_dimensions > self.indexer_dim)
        {
            return invalid(format!("rope over {} values of heads of {}", self.rope_dimensions, self.head_dim));
        }
        if !self.heads.is_multiple_of(self.output_groups) || self.heads * self.head_dim > DeepSeek4Config::MAX_DIMENSION
        {
            return invalid(format!("{} heads in {} output groups", self.heads, self.output_groups));
        }
        Ok(())
    }

    /// The rope of layer `i`'s queries and keys (and of its compressed keys).
    pub fn rope(&self, i: usize, dim: usize) -> Rope {
        let offset: usize = dim - self.rope_dimensions;
        if self.compress_ratios[i] == 0 {
            return Rope::interleaved(self.rope_dimensions, self.rope_base, offset);
        }
        let rope: Rope = Rope::interleaved(self.rope_dimensions, self.compress_rope_base, offset);
        match self.yarn {
            Some(y) => rope.with_yarn(y),
            None => rope,
        }
    }
}

impl DeepSeek4Model {
    /// Load the model's weights onto `backend`: dense weights first, then
    /// the routed experts (see `qwen4exp`).
    pub fn load(weights: &Weights, backend: Arc<Backend>) -> Result<DeepSeek4Model, EngineError> {
        let c: DeepSeek4Config = DeepSeek4Config::from_weights(weights)?;
        let b: &Backend = &backend;
        // (The windows of recent positions fit in what caches leave free.)
        let compressed: Vec<(usize, usize)> =
            c.compress_ratios.iter().filter(|r| **r > 0).map(|r| (c.head_dim, *r)).collect();
        let indexed: Vec<(usize, usize)> =
            c.compress_ratios.iter().filter(|r| **r == 4).map(|r| (c.indexer_dim, *r)).collect();
        b.plan_kv_cache(&[], c.context_length)?;
        b.plan_row_cache(&compressed, c.context_length)?;
        b.plan_indexer_cache(&indexed, c.context_length)?;
        let matrix = |name: &str, columns: usize, rows: usize| -> Result<Weight, EngineError> {
            Ok(b.weight(&weights.matrix(name, columns, rows)?)?)
        };
        let host = |name: &str, shape: &[usize]| weights.vector(name, shape);
        let vector =
            |name: &str, shape: &[usize]| -> Result<Tensor, EngineError> { Ok(b.tensor(&host(name, shape)?)?) };
        let (h, d, s) = (c.hidden, c.head_dim, c.streams);
        let hyper = |prefix: &str, head: bool| -> Result<HyperWeights, EngineError> {
            let mixes: usize = if head { s } else { (2 + s) * s };
            let manifold: Manifold = Manifold {
                streams: s,
                iterations: c.sinkhorn_iterations,
                eps: c.hyper_eps,
                scale: host(&format!("{prefix}_scale.weight"), &[if head { 1 } else { 3 }])?,
                base: host(&format!("{prefix}_base.weight"), &[mixes])?,
            };
            manifold.validate()?;
            Ok(HyperWeights { projection: matrix(&format!("{prefix}_fn.weight"), s * h, mixes)?, manifold })
        };
        let mut layers: Vec<Layer> = Vec::with_capacity(c.layers);
        let mut experts: Vec<Vec<ExpertMatrices>> = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            let name = |t: &str| format!("blk.{i}.{t}");
            let ratio: usize = c.compress_ratios[i];
            let group: usize = c.heads * d / c.output_groups;
            let output_a: Vec<Weight> = {
                let n: String = name("attn_output_a.weight");
                let parts: Vec<Matrix> = if weights.split().tensor(&n).is_some_and(|t| t.info.dimensions.len() == 3) {
                    weights.matrices(&n, group, c.output_rank, c.output_groups)?
                } else {
                    let m: Matrix = weights.matrix(&n, group, c.output_rank * c.output_groups)?;
                    (0..c.output_groups).map(|g| m.rows_view(g * c.output_rank..(g + 1) * c.output_rank)).collect()
                };
                parts.iter().map(|m| b.weight(m)).collect::<Result<_, _>>()?
            };
            let rope: Rope = c.rope(i, d);
            let compressor = |prefix: &str, dim: usize| -> Result<CompressorWeights, EngineError> {
                let shape = Compression { ratio, dim, overlaps: ratio == 4 };
                let width = shape.width();
                Ok(CompressorWeights {
                    shape,
                    kv: matrix(&name(&format!("{prefix}_kv.weight")), h, width)?,
                    gate: matrix(&name(&format!("{prefix}_gate.weight")), h, width)?,
                    bias: vector(&name(&format!("{prefix}_ape.weight")), &[width, ratio])?,
                    norm: vector(&name(&format!("{prefix}_norm.weight")), &[dim])?,
                })
            };
            let attention: AttentionWeights = AttentionWeights {
                norm: vector(&name("attn_norm.weight"), &[h])?,
                q_a: matrix(&name("attn_q_a.weight"), h, c.q_rank)?,
                q_a_norm: vector(&name("attn_q_a_norm.weight"), &[c.q_rank])?,
                q_b: matrix(&name("attn_q_b.weight"), c.q_rank, c.heads * d)?,
                kv: matrix(&name("attn_kv.weight"), h, d)?,
                kv_norm: vector(&name("attn_kv_a_norm.weight"), &[d])?,
                output_a,
                output_b: matrix(&name("attn_output_b.weight"), c.output_groups * c.output_rank, h)?,
                sinks: vector(&name("attn_sinks.weight"), &[c.heads])?,
                compressor: if ratio == 0 { None } else { Some(compressor("attn_compressor", d)?) },
                indexer: match ratio {
                    4 => Some(IndexerWeights {
                        query: matrix(&name("indexer.attn_q_b.weight"), c.q_rank, c.indexer_heads * c.indexer_dim)?,
                        weights: matrix(&name("indexer.proj.weight"), h, c.indexer_heads)?,
                        compressor: compressor("indexer_compressor", c.indexer_dim)?,
                        rope: c.rope(i, c.indexer_dim),
                    }),
                    _ => None,
                },
                rope,
            };
            let hash: bool = i < c.hash_layers;
            let fixed: Option<Vec<usize>> = if hash {
                let table: Vec<i64> =
                    weights.integer_table(&name("ffn_gate_tid2eid.weight"), c.experts_used, c.vocabulary)?;
                if table.iter().any(|e| *e < 0 || *e as usize >= c.experts) {
                    return Err(EngineError::Invalid(format!(
                        "{}: an expert out of range",
                        name("ffn_gate_tid2eid.weight")
                    )));
                }
                Some(table.into_iter().map(|e| e as usize).collect())
            } else {
                None
            };
            let limit = |l: f32| (l > 1e-6).then_some(l);
            let routing: Routing = Routing {
                experts: c.experts,
                top_k: c.experts_used,
                gating: Gating::SqrtSoftplus,
                normalize: c.expert_weights_norm,
                normalize_epsilon: None,
                scale: c.expert_weights_scale,
                bias: if hash { None } else { Some(host(&name("exp_probs_b.bias"), &[c.experts])?) },
                bias_on_logits: false,
                gate: ExpertGate::SwiGLU { limit: limit(c.swiglu_limit[i]) },
            };
            routing.validate()?;
            let ff: usize = c.expert_feed_forward[i];
            let shared: usize = ff * c.shared_experts;
            let ffn: FeedForwardWeights = FeedForwardWeights {
                norm: vector(&name("ffn_norm.weight"), &[h])?,
                router: matrix(&name("ffn_gate_inp.weight"), h, c.experts)?,
                fixed,
                routing,
                experts: None,
                shared_gate: matrix(&name("ffn_gate_shexp.weight"), h, shared)?,
                shared_up: matrix(&name("ffn_up_shexp.weight"), h, shared)?,
                shared_down: matrix(&name("ffn_down_shexp.weight"), shared, h)?,
                shared_limit: limit(c.shared_swiglu_limit[i]),
                shared_width: shared,
            };
            experts.push(weights.experts(&format!("blk.{i}.ffn"), h, ff, c.experts)?);
            layers.push(Layer {
                attention_hyper: hyper(&name("hc_attn"), false)?,
                attention,
                ffn_hyper: hyper(&name("hc_ffn"), false)?,
                ffn,
            });
        }
        let embedding: Matrix = weights.matrix("token_embd.weight", h, c.vocabulary)?;
        let output: Weight = matrix("output.weight", h, c.vocabulary)?;
        let head_hyper: HyperWeights = hyper("output_hc", true)?;
        let output_norm: Tensor = vector("output_norm.weight", &[h])?;
        for (layer, placed) in layers.iter_mut().zip(b.experts(experts)?) {
            layer.ffn.experts = Some(placed);
        }
        // (A layer that routes by token has no choice for a bias to change.)
        weights.check_unread(c.layers..c.blocks, |i, name| i < c.hash_layers && name.ends_with(".exp_probs_b.bias"))?;
        let info: ModelInfo = ModelInfo {
            architecture: DeepSeek4Config::ARCHITECTURE.into(),
            name: weights.split().get("general.name").and_then(GGUFValue::as_str).map(str::to_string),
            context_length: c.context_length,
            vocabulary_size: c.vocabulary,
            tensor_bytes: weights.split().tensor_bytes(),
        };
        Ok(DeepSeek4Model {
            ones: b.tensor(&vec![1.0; s * h])?,
            embedding,
            layers,
            head_hyper,
            output_norm,
            output,
            info,
            backend,
            config: c,
        })
    }

    pub fn config(&self) -> &DeepSeek4Config {
        &self.config
    }

    /// The hyper-connection weights of `n` tokens: the block's input (or the
    /// head's), and `post` and `comb` for [`Backend::stream_post`].
    fn hyper_pre(&self, w: &HyperWeights, residual: &Tensor, n: usize) -> Result<HyperInput, EngineError> {
        let c: &DeepSeek4Config = &self.config;
        let b: &Backend = &self.backend;
        let wide: usize = c.streams * c.hidden;
        let mut normed: Tensor = b.zeros(n * wide)?;
        b.group_rms_norm(residual, &self.ones, wide, c.eps, &mut normed)?;
        let mut mixes: Tensor = b.zeros(n * w.manifold.mixes())?;
        b.matmuls(&normed, n, &mut [(&w.projection, &mut mixes)])?;
        let (pre, post, comb) = w.manifold.all_weights(&b.read(&mixes)?, n);
        let mut x: Tensor = b.zeros(n * c.hidden)?;
        b.stream_mix(residual, &b.tensor(&pre)?, n, c.streams, &mut x)?;
        if w.manifold.is_head() {
            return Ok((x, None));
        }
        Ok((x, Some((b.tensor(&post)?, b.tensor(&comb)?))))
    }

    fn attention(
        &self,
        w: &AttentionWeights,
        x: &Tensor,
        n: usize,
        start: usize,
        cache: &mut LayerCache,
    ) -> Result<Tensor, EngineError> {
        let c: &DeepSeek4Config = &self.config;
        let b: &Backend = &self.backend;
        let (d, heads) = (c.head_dim, c.heads);
        let mut q_low: Tensor = b.output(n * c.q_rank)?;
        let mut keys: Tensor = b.output(n * d)?;
        b.matmuls(x, n, &mut [(&w.q_a, &mut q_low), (&w.kv, &mut keys)])?;
        let mut q_normed: Tensor = b.output(n * c.q_rank)?;
        b.rms_norm(&q_low, &w.q_a_norm, c.eps, &mut q_normed)?;
        let mut queries: Tensor = b.output(n * heads * d)?;
        b.matmuls(&q_normed, n, &mut [(&w.q_b, &mut queries)])?;
        let rope = HeadRope::from(&w.rope, start);
        let q_layout: HeadLayout = HeadLayout { n, heads, row: heads * d, stride: d, offset: 0, width: d };
        b.heads(&mut queries, q_layout, HeadNorm::Plain(c.eps), Some(rope))?;
        b.heads(&mut keys, single_heads(n, d), HeadNorm::Weighted(&w.kv_norm, c.eps), Some(rope))?;
        cache.window.append(b, &keys, n, c.window)?;
        if let (Some(weights), Some((state, rows))) = (&w.compressor, &mut cache.compressed)
            && let Some((new, count)) = self.compress(weights, &w.rope, x, n, start, state)?
        {
            b.append_rows(rows, &new, count)?;
        }
        let ratio = w.compressor.as_ref().map_or(1, |weights| weights.shape.ratio);
        let chosen = match (&w.indexer, &mut cache.index) {
            (Some(weights), Some((state, keys))) => {
                if let Some((new, count)) = self.compress(&weights.compressor, &weights.rope, x, n, start, state)? {
                    b.append_keys(keys, &new, count)?;
                }
                let (heads, dim) = (c.indexer_heads, c.indexer_dim);
                let mut queries: Tensor = b.output(n * heads * dim)?;
                b.matmuls(&q_normed, n, &mut [(&weights.query, &mut queries)])?;
                let layout = HeadLayout { n, heads, row: heads * dim, stride: dim, offset: 0, width: dim };
                b.heads(&mut queries, layout, HeadNorm::None, Some(HeadRope::from(&weights.rope, start)))?;
                let mut of_heads: Tensor = b.output(n * heads)?;
                b.matmuls(x, n, &mut [(&weights.weights, &mut of_heads)])?;
                let (queries, weights, top) = (&queries, Some(&of_heads), c.indexer_top_k);
                let choice = KeyChoice { queries, weights, n, start, heads, per_key: ratio, top };
                Some(b.select(keys, &choice, KeyGroups::None)?.0)
            }
            _ => None,
        };
        let window = c.window;
        let mut sources =
            vec![AttentionSource { cache: &mut cache.window.rows, per_row: 1, window, selection: None, tails: false }];
        if let Some((_, rows)) = &mut cache.compressed {
            let (window, selection) = (usize::MAX, chosen.as_ref());
            sources.push(AttentionSource { cache: rows, per_row: ratio, window, selection, tails: false });
        }
        let shape = AttentionShape { n, start, heads, kv_heads: 1, head_dim: d };
        let mut out: Tensor = b.output(n * heads * d)?;
        b.attention(&queries, Some(&w.sinks), shape, &mut sources, &mut out)?;
        b.heads(&mut out, q_layout, HeadNorm::None, Some(rope.undone()))?;
        project_groups(b, &out, n, &w.output_a, c.output_rank, (&w.output_b, c.hidden))
    }

    /// The rows of the blocks that `n` positions complete, and how many.
    fn compress(
        &self,
        w: &CompressorWeights,
        rope: &Rope,
        x: &Tensor,
        n: usize,
        start: usize,
        state: &mut Compressor,
    ) -> Result<Option<(Tensor, usize)>, EngineError> {
        let b: &Backend = &self.backend;
        let width = w.shape.width();
        let (mut kv, mut scores) = (b.output(n * width)?, b.output(n * width)?);
        b.matmuls(x, n, &mut [(&w.kv, &mut kv), (&w.gate, &mut scores)])?;
        let Some((mut rows, count)) = b.compress(state, &kv, Some(&scores), Some(&w.bias), n)? else {
            return Ok(None);
        };
        let ratio = w.shape.ratio;
        finish_blocks(b, &mut rows, count, (&w.norm, self.config.eps), rope, [start / ratio, ratio])?;
        Ok(Some((rows, count)))
    }

    fn new_cache(&self, layer: &Layer) -> Result<LayerCache, EngineError> {
        let (b, w) = (&self.backend, &layer.attention);
        let compressed = match &w.compressor {
            Some(own) => Some((Compressor::new(own.shape), b.row_cache(own.shape.dim)?)),
            None => None,
        };
        let index = match &w.indexer {
            Some(own) => Some((Compressor::new(own.compressor.shape), b.key_cache(own.compressor.shape.dim)?)),
            None => None,
        };
        Ok(LayerCache { window: Window::new(b, self.config.head_dim)?, compressed, index })
    }

    fn copy_cache(&self, cache: &LayerCache) -> Result<LayerCache, EngineError> {
        let b = &self.backend;
        let compressed = match &cache.compressed {
            Some((state, rows)) => Some((b.copy_compressor(state)?, rows.fork())),
            None => None,
        };
        let index = match &cache.index {
            Some((state, keys)) => Some((b.copy_compressor(state)?, keys.fork())),
            None => None,
        };
        Ok(LayerCache { window: cache.window.fork(), compressed, index })
    }

    fn feed_forward(
        &self,
        w: &FeedForwardWeights,
        x: &Tensor,
        n: usize,
        tokens: &[u32],
    ) -> Result<Tensor, EngineError> {
        let c: &DeepSeek4Config = &self.config;
        let b: &Backend = &self.backend;
        let mut logits: Tensor = b.zeros(n * c.experts)?;
        b.matmuls(x, n, &mut [(&w.router, &mut logits)])?;
        let fixed: Option<Vec<usize>> = w.fixed.as_ref().map(|table| {
            let k: usize = c.experts_used;
            tokens.iter().flat_map(|t| table[*t as usize * k..(*t as usize + 1) * k].iter().copied()).collect()
        });
        let mut y: Tensor = b.zeros(n * c.hidden)?;
        let experts: &Experts = w.experts.as_ref().expect("experts are placed at load");
        let shared: SharedExpert<'_> = SharedExpert {
            gate: &w.shared_gate,
            up: &w.shared_up,
            down: &w.shared_down,
            width: w.shared_width,
            limit: w.shared_limit,
            gate_logits: None,
        };
        b.moe(x, n, &logits, fixed.as_deref(), experts, &w.routing, Some(shared), &mut y)?;
        Ok(y)
    }
}

impl Model for DeepSeek4Model {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        let caches: Vec<LayerCache> = self.layers.iter().map(|l| self.new_cache(l)).collect::<Result<_, _>>()?;
        Ok(Box::new(DeepSeek4Sequence {
            model: self,
            caches,
            length: 0,
            capacity,
            broken: false,
            states_touched: false,
        }))
    }
}

impl Sequence for DeepSeek4Sequence {
    fn len(&self) -> usize {
        self.length
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn snapshot(&self) -> Result<Box<dyn Sequence>, EngineError> {
        if self.broken {
            return Err(EngineError::Invalid("the sequence failed earlier and cannot be copied".into()));
        }
        Ok(Box::new(DeepSeek4Sequence {
            model: Arc::clone(&self.model),
            caches: self.caches.iter().map(|cache| self.model.copy_cache(cache)).collect::<Result<_, _>>()?,
            length: self.length,
            capacity: self.capacity,
            broken: false,
            states_touched: false,
        }))
    }

    fn advance(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        self.consume(tokens, LogitRows::Skip).map(drop)
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        Ok(self.consume(tokens, LogitRows::Last)?.pop().expect("at least one token ran"))
    }

    fn forward_greedy(&mut self, tokens: &[u32]) -> Result<Option<u32>, EngineError> {
        let mut id = [None];
        self.consume(tokens, LogitRows::Greedy(&mut id))?;
        Ok(id[0])
    }

    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, EngineError> {
        self.consume(tokens, LogitRows::All)
    }
}

impl DeepSeek4Sequence {
    fn consume(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<Vec<f32>>, EngineError> {
        if self.broken {
            return Err(EngineError::Invalid("the sequence failed earlier and cannot continue".into()));
        }
        let result: Result<Vec<Vec<f32>>, EngineError> = self.run(tokens, output);
        if result.is_err() && self.states_touched {
            self.broken = true;
        }
        self.states_touched = false;
        result
    }
}

impl DeepSeek4Sequence {
    /// Consume the tokens and project just the requested rows.
    fn run(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<Vec<f32>>, EngineError> {
        let m: &DeepSeek4Model = &self.model;
        let c: &DeepSeek4Config = &m.config;
        let b: &Backend = &m.backend;
        let n = crate::model::check_batch(tokens, self.length, self.capacity, c.vocabulary)?;
        let (h, streams) = (c.hidden, c.streams);
        let mut residual = b.embeddings(&m.embedding, tokens, streams)?;
        self.states_touched = true;
        for (layer, cache) in m.layers.iter().zip(self.caches.iter_mut()) {
            let (x, weights) = m.hyper_pre(&layer.attention_hyper, &residual, n)?;
            let (post, comb) = weights.expect("a layer's hyper-connection has post and comb");
            let mut normed: Tensor = b.zeros(n * h)?;
            b.rms_norm(&x, &layer.attention.norm, c.eps, &mut normed)?;
            let a: Tensor = m.attention(&layer.attention, &normed, n, self.length, cache)?;
            let mut next: Tensor = b.zeros(n * streams * h)?;
            b.stream_post(&a, &residual, &post, &comb, n, streams, &mut next)?;
            residual = next;
            let (x, weights) = m.hyper_pre(&layer.ffn_hyper, &residual, n)?;
            let (post, comb) = weights.expect("a layer's hyper-connection has post and comb");
            b.rms_norm(&x, &layer.ffn.norm, c.eps, &mut normed)?;
            let f: Tensor = m.feed_forward(&layer.ffn, &normed, n, tokens)?;
            let mut next: Tensor = b.zeros(n * streams * h)?;
            b.stream_post(&f, &residual, &post, &comb, n, streams, &mut next)?;
            residual = next;
        }
        self.length += n;
        let rows = output.count(n);
        if rows == 0 {
            b.finish_pass()?;
            return Ok(Vec::new());
        }
        let first = n - rows;
        let last = if first == 0 { residual } else { b.slice(&residual, first * streams * h, rows * streams * h)? };
        let (x, _) = m.hyper_pre(&m.head_hyper, &last, rows)?;
        let mut normed: Tensor = b.zeros(rows * h)?;
        b.rms_norm(&x, &m.output_norm, c.eps, &mut normed)?;
        let mut logits: Tensor = b.zeros(rows * c.vocabulary)?;
        b.matmuls(&normed, rows, &mut [(&m.output, &mut logits)])?;
        output.finish(b, logits, c.vocabulary)
    }
}
