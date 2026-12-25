//! `deepseek41`: DeepSeek V4.1 (Flash).
//!
//! DeepSeek V4's layers ([`super::deepseek4`]) with these differences, after
//! llama.cpp's `src/models/deepseek41.cpp`:
//!
//! - Hyper-connections run in a single pass: a sublayer reads the streams
//!   with the `pre` weights of the previous sublayer's projection (the first
//!   attention reads stream 0, the head the last feed-forward's `pre`), and
//!   there is no head projection.
//! - Queries are not normalized per head.
//! - Compression ratios are 0, 1 or 2, without overlap or position biases.
//!   Only "key/value source" layers compress; a compressed row is the key and
//!   an indexer key made from it (`indexer.attn_k`, normalized, rotated), and
//!   later layers of the same ratio read the rows of the latest source at or
//!   before them. Likewise only "index source" layers score the rows; later
//!   layers take the latest source's choice. A "candidate source" layer
//!   first keeps the best blocks of `candidate_block_size` rows (by their
//!   best row; the block of the newest row always), and later index sources
//!   choose only among the rows of those blocks.
//! - Engram: before some layers, an embedding hashed from the last
//!   `ngram_size` tokens (mapped by `engram.token_map`, see
//!   [`crate::ngram::EngramHash`]) gives a key per stream and a value; each
//!   stream adds the value times a gate from its key and itself.
//! - Experts have no hash routing; their weights are normalized only when a
//!   token has more than one, dividing by the sum plus 1e-20.
//!
//! llama.cpp also skips prompt tokens that cannot reach the outputs; that is
//! an optimisation (with, as llama.cpp notes, batch-dependent results), and
//! not done here. Compressed rows and indexer choices run on the host on both
//! backends.

use std::sync::Arc;

use ertlm_compute::host::latent::{LatentCache, LatentParams};
use ertlm_compute::operands::{Activation, HeadLayout, HeadNorm, HeadRope};
use ertlm_compute::{Backend, ExpertMatrices, Gating, HostKernels, Matrix, Ops, Rope, Routing, SharedExpert};
use ertlm_gguf::GGUFValue;
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

use super::deepseek4::DeepSeek4Config;
use crate::errors::EngineError;
use crate::manifold::Manifold;
use crate::model::{LogitRows, Model, ModelInfo, Sequence};
use crate::ngram::EngramHash;
use crate::weights::Weights;

/// The shape of a `deepseek41` model.
#[derive(Clone, Debug)]
pub struct DeepSeek41Config {
    /// The keys DeepSeek V4 has too (hash routing, if declared, is unused).
    pub base: DeepSeek4Config,
    /// Per layer with compression: the layer whose compressed rows it reads,
    /// and the layer whose choice of rows it takes.
    pub kv_source: Vec<Option<usize>>,
    pub index_source: Vec<Option<usize>>,
    /// The candidate source layer, the blocks it keeps, and their size.
    pub candidates: Option<(usize, usize, usize)>,
    /// The Engram layers, hash and row size.
    pub engram: Option<(Vec<usize>, EngramHash, usize)>,
}

struct HyperWeights<B: Backend> {
    projection: B::Weight,
    manifold: Manifold,
}

/// An Engram layer's weights: its module of the hash, the projection to a
/// key per stream and a value, and the gate (`hidden` per stream).
struct EngramWeights<B: Backend> {
    module: usize,
    kv: B::Weight,
    gate: Vec<f32>,
}

/// A key/value source's weights; its compression runs on the host.
struct SourceWeights<B: Backend> {
    kv: B::Weight,
    gate: Option<B::Weight>,
    norm: Vec<f32>,
    index_key: Matrix,
    index_norm: Vec<f32>,
}

struct IndexWeights<B: Backend> {
    query: B::Weight,
    weights: B::Weight,
}

struct Layer<B: Backend> {
    attention_hyper: HyperWeights<B>,
    ffn_hyper: HyperWeights<B>,
    engram: Option<EngramWeights<B>>,
    norm: B::Tensor,
    q_a: B::Weight,
    q_a_norm: B::Tensor,
    q_b: B::Weight,
    kv: B::Weight,
    kv_norm: B::Tensor,
    output_a: Vec<B::Weight>,
    output_b: B::Weight,
    source: Option<SourceWeights<B>>,
    index: Option<IndexWeights<B>>,
    window: LatentParams,
    rope: Rope,
    index_rope: Rope,
    ffn_norm: B::Tensor,
    router: B::Weight,
    routing: Routing,
    experts: Option<B::Experts>,
    shared_gate: B::Weight,
    shared_up: B::Weight,
    shared_down: B::Weight,
    shared_limit: Option<f32>,
    shared_width: usize,
}

/// A loaded `deepseek41` model.
pub struct DeepSeek41Model<B: Backend> {
    config: DeepSeek41Config,
    info: ModelInfo,
    backend: Arc<B>,
    embedding: Matrix,
    engram_table: Option<Matrix>,
    layers: Vec<Layer<B>>,
    output_norm: B::Tensor,
    output: B::Weight,
    ones: B::Tensor,
}

/// One key/value source's compressed rows (`dim + index_dim` each, f16).
#[derive(Clone, Debug, Default)]
struct SourceRows {
    pending_kv: Vec<f32>,
    pending_score: Vec<f32>,
    rows: Vec<f16>,
}

/// One token sequence run through a [`DeepSeek41Model`].
pub struct DeepSeek41Sequence<B: Backend> {
    model: Arc<DeepSeek41Model<B>>,
    windows: Vec<LatentCache>,
    sources: Vec<SourceRows>,
    recent: Vec<u32>,
    length: usize,
    capacity: usize,
    broken: bool,
    states_touched: bool,
}

impl DeepSeek41Config {
    pub const ARCHITECTURE: &'static str = "deepseek41";

    pub fn from_weights(w: &Weights) -> Result<DeepSeek41Config, EngineError> {
        if w.architecture() != DeepSeek41Config::ARCHITECTURE {
            return Err(EngineError::Unsupported(format!("architecture {} is not deepseek41", w.architecture())));
        }
        let base: DeepSeek4Config = DeepSeek4Config::read(w, &[0, 1, 2])?;
        let invalid = |m: String| EngineError::Invalid(m);
        let layers: usize = base.layers;
        let list = |key: &str| -> Result<Vec<usize>, EngineError> {
            let v: Vec<u64> = w.unsigneds(key)?;
            if v.iter().any(|l| *l as usize >= layers) {
                return Err(invalid(format!("{key} names a layer out of range")));
            }
            Ok(v.iter().map(|l| *l as usize).collect())
        };
        let kv_layers: Vec<usize> = list("attention.kv_source_layers")?;
        let index_layers: Vec<usize> = list("attention.indexer.source_layers")?;
        let mut kv_source: Vec<Option<usize>> = vec![None; layers];
        let mut index_source: Vec<Option<usize>> = vec![None; layers];
        let (mut last_kv, mut last_index): (Option<usize>, Option<usize>) = (None, None);
        for i in 0..layers {
            let ratio: usize = base.compress_ratios[i];
            let (is_kv, is_index) = (kv_layers.contains(&i), index_layers.contains(&i));
            if (is_kv || is_index) && ratio == 0 {
                return Err(invalid(format!("source layer {i} has compression ratio 0")));
            }
            last_kv = if is_kv { Some(i) } else { last_kv };
            last_index = if is_index { Some(i) } else { last_index };
            if ratio == 0 {
                continue;
            }
            let (Some(kv), Some(index)) = (last_kv, last_index) else {
                return Err(invalid(format!("layer {i} compresses without a source before it")));
            };
            if index < kv || base.compress_ratios[kv] != ratio || base.compress_ratios[index] != ratio {
                return Err(invalid(format!("layer {i}: sources of another ratio or out of order")));
            }
            kv_source[i] = Some(kv);
            index_source[i] = Some(index);
        }
        let candidates: Option<(usize, usize, usize)> = match w.get("attention.indexer.candidate_source_layer") {
            None => None,
            Some(v) if v.as_f64().is_some_and(|x| x < 0.0) => None,
            Some(_) => {
                let source: usize = w.usize("attention.indexer.candidate_source_layer")?;
                let blocks: usize = w.usize("attention.indexer.candidate_top_k_blocks")?;
                let size: usize = w.usize("attention.indexer.candidate_block_size")?;
                if source >= layers || index_source[source] != Some(source) || blocks == 0 || size == 0 {
                    return Err(invalid("candidate selection without an index source, blocks or block size".into()));
                }
                for i in source + 1..layers {
                    if index_source[i] == Some(i) && base.compress_ratios[i] != base.compress_ratios[source] {
                        return Err(invalid("candidate consumers of another compression ratio".into()));
                    }
                }
                Some((source, blocks, size))
            }
        };
        let engram: Option<(Vec<usize>, EngramHash, usize)> = match w.get("ple.layers") {
            None => None,
            Some(_) => {
                let engram_layers: Vec<usize> = list("ple.layers")?;
                if engram_layers.is_empty() {
                    None
                } else {
                    if engram_layers.windows(2).any(|p| p[1] <= p[0]) {
                        return Err(invalid("Engram layers out of order".into()));
                    }
                    let map: Vec<i64> = w
                        .integers("engram.token_map")
                        .ok_or_else(|| invalid("missing or non-integer engram.token_map".into()))?;
                    let hash: EngramHash = EngramHash {
                        ngram: w.usize("ple.ngram_size")?,
                        heads_per_ngram: w.usize("ple.heads_per_ngram")?,
                        token_map: map,
                        pad: w.usize("engram.pad_token_id")?,
                        multipliers: w.unsigneds("ple.layer_multipliers")?,
                        offsets: w.unsigneds("ple.head_offsets")?,
                        sizes: w.unsigneds("ple.head_vocab_sizes")?,
                        modules: engram_layers.len(),
                    };
                    let dim: usize = w.usize("embedding_length_per_layer_input")?;
                    if dim == 0 || dim > DeepSeek4Config::MAX_DIMENSION {
                        return Err(invalid(format!("Engram rows of {dim}")));
                    }
                    Some((engram_layers, hash, dim))
                }
            }
        };
        Ok(DeepSeek41Config { base, kv_source, index_source, candidates, engram })
    }
}

impl<B: Backend> DeepSeek41Model<B> {
    pub fn load(weights: &Weights, backend: Arc<B>) -> Result<DeepSeek41Model<B>, EngineError> {
        let c: DeepSeek41Config = DeepSeek41Config::from_weights(weights)?;
        let base: &DeepSeek4Config = &c.base;
        let b: &B = &backend;
        let matrix = |name: &str, columns: usize, rows: usize| -> Result<B::Weight, EngineError> {
            Ok(b.weight(&weights.matrix(name, columns, rows)?)?)
        };
        let host = |name: &str, shape: &[usize]| weights.vector(name, shape);
        let vector =
            |name: &str, shape: &[usize]| -> Result<B::Tensor, EngineError> { Ok(b.tensor(&host(name, shape)?)?) };
        let (h, d, s) = (base.hidden, base.head_dim, base.streams);
        let (ih, id) = (base.indexer_heads, base.indexer_dim);
        let hyper = |prefix: &str| -> Result<HyperWeights<B>, EngineError> {
            let mixes: usize = (2 + s) * s;
            let manifold: Manifold = Manifold {
                streams: s,
                iterations: base.sinkhorn_iterations,
                eps: base.hyper_eps,
                scale: host(&format!("{prefix}_scale.weight"), &[3])?,
                base: host(&format!("{prefix}_base.weight"), &[mixes])?,
            };
            manifold.validate()?;
            Ok(HyperWeights { projection: matrix(&format!("{prefix}_fn.weight"), s * h, mixes)?, manifold })
        };
        let (engram_table, engram_rows): (Option<Matrix>, usize) = match &c.engram {
            None => (None, 0),
            Some((_, hash, dim)) => {
                let name: &str = "per_layer_token_embd.weight";
                let rows: u64 = weights
                    .split()
                    .tensor(name)
                    .ok_or_else(|| EngineError::Invalid(format!("missing tensor {name}")))?
                    .info
                    .rows();
                hash.validate(rows)?;
                (Some(weights.matrix(name, *dim, rows as usize)?), hash.heads() * dim)
            }
        };
        let mut layers: Vec<Layer<B>> = Vec::with_capacity(base.layers);
        let mut experts: Vec<Vec<ExpertMatrices>> = Vec::with_capacity(base.layers);
        for i in 0..base.layers {
            let name = |t: &str| format!("blk.{i}.{t}");
            let ratio: usize = base.compress_ratios[i];
            let group: usize = base.heads * d / base.output_groups;
            let output_a: Vec<B::Weight> = {
                let n: String = name("attn_output_a.weight");
                let parts: Vec<Matrix> = if weights.split().tensor(&n).is_some_and(|t| t.info.dimensions.len() == 3) {
                    weights.matrices(&n, group, base.output_rank, base.output_groups)?
                } else {
                    let m: Matrix = weights.matrix(&n, group, base.output_rank * base.output_groups)?;
                    (0..base.output_groups)
                        .map(|g| m.rows_view(g * base.output_rank..(g + 1) * base.output_rank))
                        .collect()
                };
                parts.iter().map(|m| b.weight(m)).collect::<Result<_, _>>()?
            };
            let source: Option<SourceWeights<B>> = if c.kv_source[i] == Some(i) {
                Some(SourceWeights {
                    kv: matrix(&name("attn_compressor_kv.weight"), h, d)?,
                    gate: if ratio > 1 { Some(matrix(&name("attn_compressor_gate.weight"), h, d)?) } else { None },
                    norm: host(&name("attn_compressor_norm.weight"), &[d])?,
                    index_key: weights.matrix(&name("indexer.attn_k.weight"), d, id)?,
                    index_norm: host(&name("indexer.k_norm.weight"), &[id])?,
                })
            } else {
                None
            };
            let index: Option<IndexWeights<B>> = if c.index_source[i] == Some(i) {
                Some(IndexWeights {
                    query: matrix(&name("indexer.attn_q_b.weight"), base.q_rank, ih * id)?,
                    weights: matrix(&name("indexer.proj.weight"), h, ih)?,
                })
            } else {
                None
            };
            let engram: Option<EngramWeights<B>> = match &c.engram {
                Some((engram_layers, _, _)) => match engram_layers.iter().position(|l| *l == i) {
                    Some(module) => Some(EngramWeights {
                        module,
                        kv: matrix(&name("engram_kv.weight"), engram_rows, h * (s + 1))?,
                        gate: weights.vector_of(&name("engram_gate.weight"), &[&[h, s], &[h * s]])?,
                    }),
                    None => None,
                },
                None => None,
            };
            let window: LatentParams = LatentParams {
                heads: base.heads,
                dim: d,
                window: base.window,
                sinks: host(&name("attn_sinks.weight"), &[base.heads])?,
                compressor: None,
                indexer: None,
            };
            window.validate()?;
            let limit = |l: f32| (l > 1e-6).then_some(l);
            let routing: Routing = Routing {
                experts: base.experts,
                top_k: base.experts_used,
                gating: Gating::SqrtSoftplus,
                normalize: base.expert_weights_norm && base.experts_used > 1,
                normalize_epsilon: Some(1e-20),
                scale: base.expert_weights_scale,
                bias: Some(host(&name("exp_probs_b.bias"), &[base.experts])?),
                swiglu_limit: limit(base.swiglu_limit[i]),
            };
            routing.validate()?;
            let ff: usize = base.expert_feed_forward[i];
            let shared: usize = ff * base.shared_experts;
            experts.push(weights.experts(&format!("blk.{i}.ffn"), h, ff, base.experts)?);
            layers.push(Layer {
                attention_hyper: hyper(&name("hc_attn"))?,
                ffn_hyper: hyper(&name("hc_ffn"))?,
                engram,
                norm: vector(&name("attn_norm.weight"), &[h])?,
                q_a: matrix(&name("attn_q_a.weight"), h, base.q_rank)?,
                q_a_norm: vector(&name("attn_q_a_norm.weight"), &[base.q_rank])?,
                q_b: matrix(&name("attn_q_b.weight"), base.q_rank, base.heads * d)?,
                kv: matrix(&name("attn_kv.weight"), h, d)?,
                kv_norm: vector(&name("attn_kv_a_norm.weight"), &[d])?,
                output_a,
                output_b: matrix(&name("attn_output_b.weight"), base.output_groups * base.output_rank, h)?,
                source,
                index,
                window,
                rope: base.rope(i, d),
                index_rope: base.rope(i, id.max(base.rope_dimensions)),
                ffn_norm: vector(&name("ffn_norm.weight"), &[h])?,
                router: matrix(&name("ffn_gate_inp.weight"), h, base.experts)?,
                routing,
                experts: None,
                shared_gate: matrix(&name("ffn_gate_shexp.weight"), h, shared)?,
                shared_up: matrix(&name("ffn_up_shexp.weight"), h, shared)?,
                shared_down: matrix(&name("ffn_down_shexp.weight"), shared, h)?,
                shared_limit: limit(base.shared_swiglu_limit[i]),
                shared_width: shared,
            });
        }
        let embedding: Matrix = weights.matrix("token_embd.weight", h, base.vocabulary)?;
        let output: B::Weight = matrix("output.weight", h, base.vocabulary)?;
        let output_norm: B::Tensor = vector("output_norm.weight", &[h])?;
        for (layer, placed) in layers.iter_mut().zip(b.experts(experts)?) {
            layer.experts = Some(placed);
        }
        let info: ModelInfo = ModelInfo {
            architecture: DeepSeek41Config::ARCHITECTURE.into(),
            name: weights.split().get("general.name").and_then(GGUFValue::as_str).map(str::to_string),
            context_length: base.context_length,
            vocabulary_size: base.vocabulary,
            tensor_bytes: weights.split().tensor_bytes(),
        };
        Ok(DeepSeek41Model {
            ones: b.tensor(&vec![1.0; s * h])?,
            embedding,
            engram_table,
            layers,
            output_norm,
            output,
            info,
            backend,
            config: c,
        })
    }

    pub fn config(&self) -> &DeepSeek41Config {
        &self.config
    }

    /// A hyper-connection's `pre`, `post` and `comb` for `n` tokens (host
    /// values, see [`Manifold::all_weights`]).
    fn mixes(&self, w: &HyperWeights<B>, residual: &B::Tensor, n: usize) -> Result<HyperWeightsHost, EngineError> {
        let base: &DeepSeek4Config = &self.config.base;
        let b: &B = &self.backend;
        let wide: usize = base.streams * base.hidden;
        let mut normed: B::Tensor = b.zeros(n * wide)?;
        b.group_rms_norm(residual, &self.ones, wide, base.eps, &mut normed)?;
        let mut mixes: B::Tensor = b.zeros(n * w.manifold.mixes())?;
        b.matmuls(&normed, n, &mut [(&w.projection, &mut mixes)])?;
        Ok(w.manifold.all_weights(&b.read(&mixes)?, n))
    }

    /// The streams read with `pre` (or stream 0 without it).
    fn read_streams(&self, residual: &B::Tensor, pre: Option<&[f32]>, n: usize) -> Result<B::Tensor, EngineError> {
        let base: &DeepSeek4Config = &self.config.base;
        let b: &B = &self.backend;
        let (h, s) = (base.hidden, base.streams);
        let mut x: B::Tensor = b.zeros(n * h)?;
        match pre {
            Some(pre) => b.stream_mix(residual, &b.tensor(pre)?, n, s, &mut x)?,
            None => b.copy_columns(residual, s * h, 0, &mut x, h, 0, n, h)?,
        }
        Ok(x)
    }

    /// Add layer `layer`'s Engram embedding of `tokens` to the residual.
    fn engram(
        &self,
        w: &EngramWeights<B>,
        residual: &mut B::Tensor,
        tokens: &[u32],
        recent: &[u32],
    ) -> Result<(), EngineError> {
        let (Some((_, hash, dim)), Some(table)) = (&self.config.engram, &self.engram_table) else {
            unreachable!("only layers of a model with Engram have Engram weights");
        };
        let base: &DeepSeek4Config = &self.config.base;
        let b: &B = &self.backend;
        let (n, h, s) = (tokens.len(), base.hidden, base.streams);
        let (module, kv_weight, gate) = (&w.module, &w.kv, &w.gate);
        let width: usize = hash.heads() * dim;
        let mut rows: Vec<f32> = vec![0.0; n * width];
        let mut history: Vec<u32> = recent.to_vec();
        for (t, token) in tokens.iter().enumerate() {
            for (k, row) in hash.rows(*module, *token, &history).into_iter().enumerate() {
                table.decode_row(row as usize, &mut rows[t * width + k * dim..t * width + (k + 1) * dim]);
            }
            history.push(*token);
        }
        let mut kv: B::Tensor = b.zeros(n * (s + 1) * h)?;
        b.matmuls(&b.tensor(&rows)?, n, &mut [(kv_weight, &mut kv)])?;
        let kv: Vec<f32> = b.read(&kv)?;
        let mut streams: Vec<f32> = b.read(residual)?;
        for t in 0..n {
            let value: &[f32] = &kv[(t * (s + 1) + s) * h..(t * (s + 1) + s + 1) * h];
            for st in 0..s {
                let key: &[f32] = &kv[(t * (s + 1) + st) * h..][..h];
                let x: &mut [f32] = &mut streams[(t * s + st) * h..][..h];
                let (kx, kk) = (Ops::rms_scale(x, base.eps), Ops::rms_scale(key, base.eps));
                let dot: f32 = x
                    .iter()
                    .zip(key)
                    .zip(&gate[st * h..(st + 1) * h])
                    .map(|((a, k), g)| a * kx * k * kk * g)
                    .sum::<f32>()
                    / (h as f32).sqrt();
                // copysign: sign(0) = +1 here (llama.cpp's step of -dot).
                let signed: f32 = if dot < 0.0 { -1.0 } else { 1.0 } * dot.abs().max(1e-6).sqrt();
                let g: f32 = Ops::sigmoid(signed);
                Ops::axpy(x, g, value);
            }
        }
        *residual = b.tensor(&streams)?;
        Ok(())
    }

    fn feed_forward(&self, layer: &Layer<B>, x: &B::Tensor, n: usize) -> Result<B::Tensor, EngineError> {
        let base: &DeepSeek4Config = &self.config.base;
        let b: &B = &self.backend;
        let mut logits: B::Tensor = b.zeros(n * base.experts)?;
        b.matmuls(x, n, &mut [(&layer.router, &mut logits)])?;
        let mut y: B::Tensor = b.zeros(n * base.hidden)?;
        let experts: &B::Experts = layer.experts.as_ref().expect("experts are placed at load");
        let shared: SharedExpert<'_, B> = SharedExpert {
            gate: &layer.shared_gate,
            up: &layer.shared_up,
            down: &layer.shared_down,
            width: layer.shared_width,
            limit: layer.shared_limit,
            gate_logits: None,
        };
        b.moe(x, n, &logits, None, experts, &layer.routing, Some(shared), &mut y)?;
        Ok(y)
    }
}

impl SourceRows {
    /// Add one token's compressor projections (at `position`); compress a
    /// complete block into a row `[key | index key]`.
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        kv: &[f32],
        score: Option<&[f32]>,
        position: usize,
        ratio: usize,
        w: &SourceWeightsHost<'_>,
        kernels: &HostKernels,
    ) {
        let d: usize = kv.len();
        self.pending_kv.extend_from_slice(kv);
        match score {
            Some(s) => self.pending_score.extend_from_slice(s),
            None => self.pending_score.extend(std::iter::repeat_n(0.0, d)),
        }
        if !(position + 1).is_multiple_of(ratio) {
            return;
        }
        let mut key: Vec<f32> = (0..d)
            .map(|c| {
                let max: f32 = (0..ratio).map(|j| self.pending_score[j * d + c]).fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = (0..ratio).map(|j| (self.pending_score[j * d + c] - max).exp()).collect();
                let total: f32 = weights.iter().sum();
                (0..ratio).map(|j| self.pending_kv[j * d + c] * weights[j]).sum::<f32>() / total
            })
            .collect();
        self.pending_kv.clear();
        self.pending_score.clear();
        Ops::rms_norm_in_place(&mut key, w.norm, w.eps);
        let mut index: Vec<f32> = vec![0.0; w.index_key.rows];
        kernels.matmul(w.index_key, &key, 1, &mut index);
        Ops::rms_norm_in_place(&mut index, w.index_norm, w.eps);
        let first: usize = position + 1 - ratio;
        w.index_rope.apply(&mut index, first);
        w.rope.apply(&mut key, first);
        self.rows.extend(key.iter().chain(&index).map(|v| f16::from_f32(*v)));
    }
}

/// What [`SourceRows::push`] needs of a source's weights.
struct SourceWeightsHost<'a> {
    norm: &'a [f32],
    index_key: &'a Matrix,
    index_norm: &'a [f32],
    eps: f32,
    rope: &'a Rope,
    index_rope: &'a Rope,
}

impl<B: Backend> Model for DeepSeek41Model<B> {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        let windows: Vec<LatentCache> =
            self.layers.iter().map(|l| LatentCache::new(&l.window, capacity)).collect::<Result<_, _>>()?;
        let sources: Vec<SourceRows> = vec![SourceRows::default(); self.layers.len()];
        Ok(Box::new(DeepSeek41Sequence {
            model: self,
            windows,
            sources,
            recent: Vec::new(),
            length: 0,
            capacity,
            broken: false,
            states_touched: false,
        }))
    }
}

impl<B: Backend> Sequence for DeepSeek41Sequence<B> {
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
        Ok(Box::new(DeepSeek41Sequence {
            model: Arc::clone(&self.model),
            windows: self.windows.clone(),
            sources: self.sources.clone(),
            recent: self.recent.clone(),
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

impl<B: Backend> DeepSeek41Sequence<B> {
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

/// `pre`, `post` and `comb` of `n` tokens (host values).
type HyperWeightsHost = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Per token, the compressed rows a layer chose (indices into its source's rows).
type Choices = Vec<Vec<usize>>;

impl<B: Backend> DeepSeek41Sequence<B> {
    /// Consume the tokens and project just the requested rows.
    fn run(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<Vec<f32>>, EngineError> {
        let m: Arc<DeepSeek41Model<B>> = Arc::clone(&self.model);
        let c: &DeepSeek41Config = &m.config;
        let base: &DeepSeek4Config = &c.base;
        let b: &B = &m.backend;
        let n = crate::model::check_batch(tokens, self.length, self.capacity, base.vocabulary)?;
        let (h, s) = (base.hidden, base.streams);
        let wide = crate::model::embeddings(b.host_kernels(), &m.embedding, tokens, s)?;
        let mut residual = b.tensor_owned(wide)?;
        self.states_touched = true;
        let start: usize = self.length;
        let mut pre_previous: Option<Vec<f32>> = None;
        let mut choices: Vec<Option<Choices>> = vec![None; m.layers.len()];
        let mut candidates: Option<Vec<Vec<usize>>> = None;
        for (i, layer) in m.layers.iter().enumerate() {
            if let Some(e) = &layer.engram {
                m.engram(e, &mut residual, tokens, &self.recent)?;
            }
            let (attention_pre, post, comb) = m.mixes(&layer.attention_hyper, &residual, n)?;
            let x: B::Tensor = m.read_streams(&residual, pre_previous.as_deref(), n)?;
            let mut normed: B::Tensor = b.zeros(n * h)?;
            b.rms_norm(&x, &layer.norm, base.eps, &mut normed)?;
            let a: B::Tensor = self.attention(&m, i, &normed, n, start, &mut choices, &mut candidates)?;
            let mut next: B::Tensor = b.zeros(n * s * h)?;
            b.stream_post(&a, &residual, &b.tensor(&post)?, &b.tensor(&comb)?, n, s, &mut next)?;
            residual = next;
            let (ffn_pre, post, comb) = m.mixes(&layer.ffn_hyper, &residual, n)?;
            let x: B::Tensor = m.read_streams(&residual, Some(&attention_pre), n)?;
            b.rms_norm(&x, &layer.ffn_norm, base.eps, &mut normed)?;
            let f: B::Tensor = m.feed_forward(layer, &normed, n)?;
            let mut next: B::Tensor = b.zeros(n * s * h)?;
            b.stream_post(&f, &residual, &b.tensor(&post)?, &b.tensor(&comb)?, n, s, &mut next)?;
            residual = next;
            pre_previous = Some(ffn_pre);
        }
        self.length += n;
        let keep: usize = c.engram.as_ref().map(|(_, hash, _)| hash.ngram - 1).unwrap_or(0);
        self.recent.extend_from_slice(tokens);
        let drop: usize = self.recent.len().saturating_sub(keep);
        self.recent.drain(..drop);
        let rows = output.count(n);
        if rows == 0 {
            b.finish_pass()?;
            return Ok(Vec::new());
        }
        let first = n - rows;
        let last = if first == 0 { residual } else { b.slice(&residual, first * s * h, rows * s * h)? };
        let pre: Vec<f32> = pre_previous.expect("a model has layers")[first * s..n * s].to_vec();
        let x: B::Tensor = m.read_streams(&last, Some(&pre), rows)?;
        let mut normed: B::Tensor = b.zeros(rows * h)?;
        b.rms_norm(&x, &m.output_norm, base.eps, &mut normed)?;
        let mut logits: B::Tensor = b.zeros(rows * base.vocabulary)?;
        b.matmuls(&normed, rows, &mut [(&m.output, &mut logits)])?;
        output.finish(b, logits, base.vocabulary)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        m: &DeepSeek41Model<B>,
        i: usize,
        x: &B::Tensor,
        n: usize,
        start: usize,
        choices: &mut [Option<Choices>],
        candidates: &mut Option<Vec<Vec<usize>>>,
    ) -> Result<B::Tensor, EngineError> {
        let c: &DeepSeek41Config = &m.config;
        let base: &DeepSeek4Config = &c.base;
        let b: &B = &m.backend;
        let layer: &Layer<B> = &m.layers[i];
        let kernels: &HostKernels = b.host_kernels();
        let (h, d, heads) = (base.hidden, base.head_dim, base.heads);
        let ratio: usize = base.compress_ratios[i];
        let mut q_low: B::Tensor = b.zeros(n * base.q_rank)?;
        let mut keys: B::Tensor = b.zeros(n * d)?;
        b.matmuls(x, n, &mut [(&layer.q_a, &mut q_low), (&layer.kv, &mut keys)])?;
        let mut q_normed: B::Tensor = b.zeros(n * base.q_rank)?;
        b.rms_norm(&q_low, &layer.q_a_norm, base.eps, &mut q_normed)?;
        let mut queries: B::Tensor = b.zeros(n * heads * d)?;
        b.matmuls(&q_normed, n, &mut [(&layer.q_b, &mut queries)])?;
        let rope = |inverse: bool| Some(HeadRope { rope: &layer.rope, start, inverse });
        let q_layout: HeadLayout = HeadLayout { n, heads, row: heads * d, stride: d, offset: 0, width: d };
        b.heads(&mut queries, q_layout, HeadNorm::None, rope(false))?;
        let k_layout: HeadLayout = HeadLayout { n, heads: 1, row: d, stride: d, offset: 0, width: d };
        b.heads(&mut keys, k_layout, HeadNorm::Weighted(&layer.kv_norm, base.eps), rope(false))?;
        // A source compresses this call's tokens first.
        if let Some(sw) = &layer.source {
            let mut kv: B::Tensor = b.zeros(n * d)?;
            let mut gate: B::Tensor = b.zeros(n * d)?;
            match &sw.gate {
                Some(g) => b.matmuls(x, n, &mut [(&sw.kv, &mut kv), (g, &mut gate)])?,
                None => b.matmuls(x, n, &mut [(&sw.kv, &mut kv)])?,
            }
            let kv: Vec<f32> = b.read(&kv)?;
            let gate: Option<Vec<f32>> = if sw.gate.is_some() { Some(b.read(&gate)?) } else { None };
            let host: SourceWeightsHost<'_> = SourceWeightsHost {
                norm: &sw.norm,
                index_key: &sw.index_key,
                index_norm: &sw.index_norm,
                eps: base.eps,
                rope: &layer.rope,
                index_rope: &layer.index_rope,
            };
            for t in 0..n {
                let score: Option<&[f32]> = gate.as_ref().map(|g| &g[t * d..(t + 1) * d]);
                self.sources[i].push(&kv[t * d..(t + 1) * d], score, start + t, ratio, &host, kernels);
            }
        }
        // An index source chooses rows for itself and the layers after it.
        if let Some(iw) = &layer.index {
            let (ih, id) = (base.indexer_heads, base.indexer_dim);
            let mut iq: B::Tensor = b.zeros(n * ih * id)?;
            b.matmuls(&q_normed, n, &mut [(&iw.query, &mut iq)])?;
            let layout: HeadLayout = HeadLayout { n, heads: ih, row: ih * id, stride: id, offset: 0, width: id };
            b.heads(
                &mut iq,
                layout,
                HeadNorm::None,
                Some(HeadRope { rope: &layer.index_rope, start, inverse: false }),
            )?;
            let mut weights: B::Tensor = b.zeros(n * ih)?;
            b.matmuls(x, n, &mut [(&iw.weights, &mut weights)])?;
            b.activate(&mut weights, 1.0 / ((id * ih) as f32).sqrt(), Activation::Identity)?;
            let (iq, weights) = (b.read(&iq)?, b.read(&weights)?);
            let source: usize = c.kv_source[i].expect("an index source compresses");
            let rows: &[f16] = &self.sources[source].rows;
            let stride: usize = d + id;
            let restrict: Option<(&[Vec<usize>], usize)> = match c.candidates {
                Some((cs, _, size)) if cs < i => {
                    Some((candidates.as_deref().expect("the candidate source ran before"), size))
                }
                _ => None,
            };
            let pick: Option<(usize, usize)> = match c.candidates {
                Some((cs, top_blocks, size)) if cs == i => Some((top_blocks, size)),
                _ => None,
            };
            // Each token's choice on its own: in parallel.
            let chosen: Vec<(Vec<usize>, Vec<usize>)> = kernels.install(|| {
                (0..n)
                    .into_par_iter()
                    .map_init(
                        || vec![0.0; id],
                        |decoded, t| {
                            let visible: usize = (start + t + 1) / ratio;
                            let q: &[f32] = &iq[t * ih * id..(t + 1) * ih * id];
                            let w: &[f32] = &weights[t * ih..(t + 1) * ih];
                            let mut score = |r: usize| {
                                let key: &[f16] = &rows[r * stride + d..(r + 1) * stride];
                                key.convert_to_f32_slice(decoded);
                                q.chunks_exact(id)
                                    .zip(w)
                                    .map(|(qh, wh)| kernels.dot().f32(qh, decoded).max(0.0) * wh)
                                    .sum::<f32>()
                            };
                            if let Some((blocks, size)) = restrict {
                                // Later index sources score only the candidate
                                // blocks, not every row of the entire context.
                                let scores = blocks[t]
                                    .iter()
                                    .flat_map(|b| b * size..((b + 1) * size).min(visible))
                                    .map(|r| (r, score(r)));
                                return (Top::best_indexed(scores, base.indexer_top_k), Vec::new());
                            }
                            let scores: Vec<f32> = (0..visible).map(score).collect();
                            let blocks: Vec<usize> = match pick {
                                Some((top_blocks, size)) => {
                                    let count: usize = visible.div_ceil(size);
                                    let mut best: Vec<f32> = (0..count)
                                        .map(|k| {
                                            scores[k * size..((k + 1) * size).min(visible)]
                                                .iter()
                                                .copied()
                                                .fold(f32::NEG_INFINITY, f32::max)
                                        })
                                        .collect();
                                    if visible > 0 {
                                        best[(visible - 1) / size] += 1e30;
                                    }
                                    Top::best(&best, top_blocks)
                                }
                                None => Vec::new(),
                            };
                            (Top::best(&scores, base.indexer_top_k), blocks)
                        },
                    )
                    .collect()
            });
            let (lists, kept_blocks): (Choices, Vec<Vec<usize>>) = chosen.into_iter().unzip();
            if pick.is_some() {
                *candidates = Some(kept_blocks);
            }
            choices[i] = Some(lists);
        }
        let queries: Vec<f32> = b.read(&queries)?;
        let keys: Vec<f32> = b.read(&keys)?;
        let source_rows: Option<&[f16]> = c.kv_source[i].map(|s| self.sources[s].rows.as_slice());
        let lists: Option<&Choices> = c.index_source[i].and_then(|s| choices[s].as_ref());
        let stride: usize = d + base.indexer_dim;
        let extra = |t: usize| -> Vec<&[f16]> {
            match (source_rows, lists) {
                (Some(rows), Some(lists)) => lists[t].iter().map(|r| &rows[r * stride..r * stride + d]).collect(),
                _ => Vec::new(),
            }
        };
        let out: Vec<f32> = self.windows[i].forward_with(&layer.window, start, &queries, &keys, &extra, kernels)?;
        let mut out: B::Tensor = b.tensor(&out)?;
        b.heads(&mut out, q_layout, HeadNorm::None, rope(true))?;
        let group: usize = heads * d / base.output_groups;
        let rank: usize = base.output_rank;
        let mut low: B::Tensor = b.zeros(n * base.output_groups * rank)?;
        let mut part: B::Tensor = b.zeros(n * group)?;
        let mut projected: B::Tensor = b.zeros(n * rank)?;
        for (g, weight) in layer.output_a.iter().enumerate() {
            b.copy_columns(&out, heads * d, g * group, &mut part, group, 0, n, group)?;
            b.matmuls(&part, n, &mut [(weight, &mut projected)])?;
            b.copy_columns(&projected, rank, 0, &mut low, base.output_groups * rank, g * rank, n, rank)?;
        }
        let mut y: B::Tensor = b.zeros(n * h)?;
        b.matmuls(&low, n, &mut [(&layer.output_b, &mut y)])?;
        Ok(y)
    }
}

/// Choosing the best entries.
struct Top;

impl Top {
    /// Like best, when the score space contains only an explicit subset of
    /// indices. The result is independent of the enumeration order.
    fn best_indexed(scores: impl Iterator<Item = (usize, f32)>, k: usize) -> Vec<usize> {
        if k == 0 {
            return Vec::new();
        }
        let mut order: Vec<(usize, f32)> = scores.filter(|(_, score)| *score > f32::NEG_INFINITY).collect();
        if order.len() > k {
            order.select_nth_unstable_by(k - 1, |(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
            order.truncate(k);
        }
        let mut indices: Vec<usize> = order.into_iter().map(|(i, _)| i).collect();
        indices.sort_unstable();
        indices
    }

    /// The indices of at most `k` finite scores, best first broken by lower
    /// index, returned in increasing order.
    fn best(scores: &[f32], k: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..scores.len()).filter(|i| scores[*i] > f32::NEG_INFINITY).collect();
        if k == 0 {
            return Vec::new();
        }
        if order.len() > k {
            order.select_nth_unstable_by(k - 1, |a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
            order.truncate(k);
        }
        order.sort_unstable();
        order
    }
}
