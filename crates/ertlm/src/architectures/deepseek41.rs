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
//! not done here.

use std::sync::Arc;

use ertlm_compute::operands::{HeadLayout, HeadNorm, HeadRope, KeyChoice};
use ertlm_compute::{
    AttentionShape, AttentionSource, Backend, BlockSelection, Compression, Compressor, ExpertGate, ExpertMatrices,
    Experts, Gating, KeyGroups, Matrix, PagedKV, PagedKeys, Rope, Routing, SharedExpert, Tensor, Weight,
};
use ertlm_gguf::GGUFValue;

use super::deepseek4::DeepSeek4Config;
use super::latent::{Window, project_groups, single_heads};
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

struct HyperWeights {
    projection: Weight,
    manifold: Manifold,
}

/// An Engram layer's weights: its module of the hash, the projection to a
/// key per stream and a value, and the gate (`hidden` per stream).
struct EngramWeights {
    module: usize,
    kv: Weight,
    gate: Tensor,
}

/// A key/value source's weights.
struct SourceWeights {
    kv: Weight,
    gate: Option<Weight>,
    norm: Tensor,
    index_key: Weight,
    index_norm: Tensor,
}

struct IndexWeights {
    query: Weight,
    weights: Weight,
}

struct Layer {
    attention_hyper: HyperWeights,
    ffn_hyper: HyperWeights,
    engram: Option<EngramWeights>,
    norm: Tensor,
    q_a: Weight,
    q_a_norm: Tensor,
    q_b: Weight,
    kv: Weight,
    kv_norm: Tensor,
    output_a: Vec<Weight>,
    output_b: Weight,
    source: Option<SourceWeights>,
    index: Option<IndexWeights>,
    /// One score for each head that belongs to no position.
    sinks: Tensor,
    rope: Rope,
    index_rope: Rope,
    ffn_norm: Tensor,
    router: Weight,
    routing: Routing,
    experts: Option<Experts>,
    shared_gate: Weight,
    shared_up: Weight,
    shared_down: Weight,
    shared_limit: Option<f32>,
    shared_width: usize,
}

/// A loaded `deepseek41` model.
pub struct DeepSeek41Model {
    config: DeepSeek41Config,
    info: ModelInfo,
    backend: Arc<Backend>,
    embedding: Matrix,
    engram_table: Option<Matrix>,
    layers: Vec<Layer>,
    output_norm: Tensor,
    output: Weight,
    ones: Tensor,
}

/// One key/value source's compressed rows, and the keys they are chosen by.
struct SourceRows {
    state: Compressor,
    rows: PagedKV,
    keys: PagedKeys,
}

/// One token sequence run through a [`DeepSeek41Model`].
pub struct DeepSeek41Sequence {
    model: Arc<DeepSeek41Model>,
    windows: Vec<Window>,
    /// For each layer that is a source.
    sources: Vec<Option<SourceRows>>,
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
        // (The lists may name a layer any number of times.)
        let named = |list: &[usize]| -> Vec<bool> {
            let mut named: Vec<bool> = vec![false; layers];
            list.iter().for_each(|layer| named[*layer] = true);
            named
        };
        let (kv_named, index_named) = (named(&kv_layers), named(&index_layers));
        let mut kv_source: Vec<Option<usize>> = vec![None; layers];
        let mut index_source: Vec<Option<usize>> = vec![None; layers];
        let (mut last_kv, mut last_index): (Option<usize>, Option<usize>) = (None, None);
        for i in 0..layers {
            let ratio: usize = base.compress_ratios[i];
            let (is_kv, is_index) = (kv_named[i], index_named[i]);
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
                if source >= layers
                    || index_source[source] != Some(source)
                    || blocks == 0
                    || !(1..=DeepSeek4Config::MAX_DIMENSION).contains(&size)
                {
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

impl DeepSeek41Model {
    pub fn load(weights: &Weights, backend: Arc<Backend>) -> Result<DeepSeek41Model, EngineError> {
        let c: DeepSeek41Config = DeepSeek41Config::from_weights(weights)?;
        let base: &DeepSeek4Config = &c.base;
        let b: &Backend = &backend;
        // Rows and keys of the layers that are sources.
        // (The windows of recent positions fit in what caches leave free.)
        let sources = || (0..base.layers).filter(|i| c.kv_source[*i] == Some(*i)).map(|i| base.compress_ratios[i]);
        b.plan_kv_cache(&[], base.context_length)?;
        b.plan_row_cache(&sources().map(|ratio| (base.head_dim, ratio)).collect::<Vec<_>>(), base.context_length)?;
        b.plan_indexer_cache(
            &sources().map(|ratio| (base.indexer_dim, ratio)).collect::<Vec<_>>(),
            base.context_length,
        )?;
        let matrix = |name: &str, columns: usize, rows: usize| -> Result<Weight, EngineError> {
            Ok(b.weight(&weights.matrix(name, columns, rows)?)?)
        };
        let host = |name: &str, shape: &[usize]| weights.vector(name, shape);
        let vector =
            |name: &str, shape: &[usize]| -> Result<Tensor, EngineError> { Ok(b.tensor(&host(name, shape)?)?) };
        let (h, d, s) = (base.hidden, base.head_dim, base.streams);
        let (ih, id) = (base.indexer_heads, base.indexer_dim);
        let hyper = |prefix: &str| -> Result<HyperWeights, EngineError> {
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
        let mut layers: Vec<Layer> = Vec::with_capacity(base.layers);
        let mut experts: Vec<Vec<ExpertMatrices>> = Vec::with_capacity(base.layers);
        for i in 0..base.layers {
            let name = |t: &str| format!("blk.{i}.{t}");
            let ratio: usize = base.compress_ratios[i];
            let group: usize = base.heads * d / base.output_groups;
            let output_a: Vec<Weight> = {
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
            let source: Option<SourceWeights> = if c.kv_source[i] == Some(i) {
                Some(SourceWeights {
                    kv: matrix(&name("attn_compressor_kv.weight"), h, d)?,
                    gate: if ratio > 1 { Some(matrix(&name("attn_compressor_gate.weight"), h, d)?) } else { None },
                    norm: vector(&name("attn_compressor_norm.weight"), &[d])?,
                    index_key: matrix(&name("indexer.attn_k.weight"), d, id)?,
                    index_norm: vector(&name("indexer.k_norm.weight"), &[id])?,
                })
            } else {
                None
            };
            let index: Option<IndexWeights> = if c.index_source[i] == Some(i) {
                Some(IndexWeights {
                    query: matrix(&name("indexer.attn_q_b.weight"), base.q_rank, ih * id)?,
                    weights: matrix(&name("indexer.proj.weight"), h, ih)?,
                })
            } else {
                None
            };
            let engram: Option<EngramWeights> = match &c.engram {
                Some((engram_layers, _, _)) => match engram_layers.iter().position(|l| *l == i) {
                    Some(module) => Some(EngramWeights {
                        module,
                        kv: matrix(&name("engram_kv.weight"), engram_rows, h * (s + 1))?,
                        gate: b.tensor(&weights.vector_of(&name("engram_gate.weight"), &[&[h, s], &[h * s]])?)?,
                    }),
                    None => None,
                },
                None => None,
            };
            let limit = |l: f32| (l > 1e-6).then_some(l);
            let routing: Routing = Routing {
                experts: base.experts,
                top_k: base.experts_used,
                gating: Gating::SqrtSoftplus,
                normalize: base.expert_weights_norm && base.experts_used > 1,
                normalize_epsilon: Some(1e-20),
                scale: base.expert_weights_scale,
                bias: Some(host(&name("exp_probs_b.bias"), &[base.experts])?),
                bias_on_logits: false,
                gate: ExpertGate::SwiGLU { limit: limit(base.swiglu_limit[i]) },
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
                sinks: vector(&name("attn_sinks.weight"), &[base.heads])?,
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
        let output: Weight = matrix("output.weight", h, base.vocabulary)?;
        let output_norm: Tensor = vector("output_norm.weight", &[h])?;
        for (layer, placed) in layers.iter_mut().zip(b.experts(experts)?) {
            layer.experts = Some(placed);
        }
        weights.check_unread(base.layers..base.blocks, |i, name| {
            // V4's table for routing by token, which V4.1 does not do.
            let table = i < base.hash_layers && name.ends_with(".ffn_gate_tid2eid.weight");
            // The softmax of the only score of a block of one row is 1.
            let single = base.compress_ratios.get(i) == Some(&1) && name.ends_with(".attn_compressor_gate.weight");
            table || single
        })?;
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
    fn mixes(&self, w: &HyperWeights, residual: &Tensor, n: usize) -> Result<HyperWeightsHost, EngineError> {
        let base: &DeepSeek4Config = &self.config.base;
        let b: &Backend = &self.backend;
        let wide: usize = base.streams * base.hidden;
        let mut normed: Tensor = b.zeros(n * wide)?;
        b.group_rms_norm(residual, &self.ones, wide, base.eps, &mut normed)?;
        let mut mixes: Tensor = b.zeros(n * w.manifold.mixes())?;
        b.matmuls(&normed, n, &mut [(&w.projection, &mut mixes)])?;
        Ok(w.manifold.all_weights(&b.read(&mixes)?, n))
    }

    /// The streams read with `pre` (or stream 0 without it).
    fn read_streams(&self, residual: &Tensor, pre: Option<&[f32]>, n: usize) -> Result<Tensor, EngineError> {
        let base: &DeepSeek4Config = &self.config.base;
        let b: &Backend = &self.backend;
        let (h, s) = (base.hidden, base.streams);
        let mut x: Tensor = b.zeros(n * h)?;
        match pre {
            Some(pre) => b.stream_mix(residual, &b.tensor(pre)?, n, s, &mut x)?,
            None => b.copy_columns(residual, s * h, 0, &mut x, h, 0, n, h)?,
        }
        Ok(x)
    }

    /// Add layer `layer`'s Engram embedding of `tokens` to the residual.
    fn engram(
        &self,
        w: &EngramWeights,
        residual: &mut Tensor,
        tokens: &[u32],
        recent: &[u32],
    ) -> Result<(), EngineError> {
        let (Some((_, hash, dim)), Some(table)) = (&self.config.engram, &self.engram_table) else {
            unreachable!("only layers of a model with Engram have Engram weights");
        };
        let base: &DeepSeek4Config = &self.config.base;
        let b: &Backend = &self.backend;
        let (n, h, s) = (tokens.len(), base.hidden, base.streams);
        let mut history: Vec<u32> = recent.to_vec();
        let mut rows: Vec<u32> = Vec::with_capacity(n * hash.heads());
        for token in tokens {
            for row in hash.rows(w.module, *token, &history) {
                rows.push(u32::try_from(row).map_err(|_| EngineError::Invalid("Engram table row".into()))?);
            }
            history.push(*token);
        }
        // (The rows of a token's heads together are what is projected.)
        debug_assert_eq!(*dim, table.columns);
        let rows = b.embeddings(table, &rows, 1)?;
        // For each token a key for every stream, then the value.
        let mut kv: Tensor = b.output(n * (s + 1) * h)?;
        b.matmuls(&rows, n, &mut [(&w.kv, &mut kv)])?;
        let (mut key, mut value) = (b.output(n * s * h)?, b.output(n * h)?);
        b.copy_columns(&kv, (s + 1) * h, 0, &mut key, s * h, 0, n, s * h)?;
        b.copy_columns(&kv, (s + 1) * h, s * h, &mut value, h, 0, n, h)?;
        Ok(b.add_gated(residual, [&key, &value, &w.gate], [n, s, h], base.eps)?)
    }

    fn feed_forward(&self, layer: &Layer, x: &Tensor, n: usize) -> Result<Tensor, EngineError> {
        let base: &DeepSeek4Config = &self.config.base;
        let b: &Backend = &self.backend;
        let mut logits: Tensor = b.zeros(n * base.experts)?;
        b.matmuls(x, n, &mut [(&layer.router, &mut logits)])?;
        let mut y: Tensor = b.zeros(n * base.hidden)?;
        let experts: &Experts = layer.experts.as_ref().expect("experts are placed at load");
        let shared: SharedExpert<'_> = SharedExpert {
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
    /// Add the compressor projections of `n` tokens from `start` on, and make the
    /// rows and keys of the blocks they complete.
    fn append(
        &mut self,
        m: &DeepSeek41Model,
        layer: &Layer,
        w: &SourceWeights,
        x: &Tensor,
        [n, start, ratio]: [usize; 3],
    ) -> Result<(), EngineError> {
        let (b, base) = (&m.backend, &m.config.base);
        let (d, id) = (base.head_dim, base.indexer_dim);
        let mut kv: Tensor = b.output(n * d)?;
        let mut scores: Option<Tensor> = w.gate.as_ref().map(|_| b.output(n * d)).transpose()?;
        let mut products = vec![(&w.kv, &mut kv)];
        products.extend(w.gate.as_ref().zip(scores.as_mut()));
        b.matmuls(x, n, &mut products)?;
        let Some((mut rows, count)) = b.compress(&mut self.state, &kv, scores.as_ref(), None, n)? else {
            return Ok(());
        };
        // Both rotate to the first position of the block, the key for the index
        // before it is rotated itself.
        let turn = |rope| Some(HeadRope { step: ratio, ..HeadRope::from(rope, start / ratio * ratio) });
        b.heads(&mut rows, single_heads(count, d), HeadNorm::Weighted(&w.norm, base.eps), None)?;
        let mut keys: Tensor = b.output(count * id)?;
        b.matmuls(&rows, count, &mut [(&w.index_key, &mut keys)])?;
        let norm = HeadNorm::Weighted(&w.index_norm, base.eps);
        b.heads(&mut keys, single_heads(count, id), norm, turn(&layer.index_rope))?;
        b.heads(&mut rows, single_heads(count, d), HeadNorm::None, turn(&layer.rope))?;
        b.append_rows(&mut self.rows, &rows, count)?;
        Ok(b.append_keys(&mut self.keys, &keys, count)?)
    }
}

impl Model for DeepSeek41Model {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        let (b, base) = (&self.backend, &self.config.base);
        let (d, id) = (base.head_dim, base.indexer_dim);
        let windows: Vec<Window> = self.layers.iter().map(|_| Window::new(b, d)).collect::<Result<_, _>>()?;
        let source = |(layer, ratio): (&Layer, &usize)| -> Result<Option<SourceRows>, EngineError> {
            if layer.source.is_none() {
                return Ok(None);
            }
            let state = Compressor::new(Compression { ratio: *ratio, dim: d, overlaps: false });
            Ok(Some(SourceRows { state, rows: b.row_cache(d)?, keys: b.key_cache(id)? }))
        };
        let sources = self.layers.iter().zip(&base.compress_ratios).map(source).collect::<Result<_, _>>()?;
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

impl Sequence for DeepSeek41Sequence {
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
            windows: self.windows.iter().map(Window::fork).collect(),
            sources: self
                .sources
                .iter()
                .map(|source| -> Result<Option<SourceRows>, EngineError> {
                    let Some(SourceRows { state, rows, keys }) = source else { return Ok(None) };
                    let state = self.model.backend.copy_compressor(state)?;
                    Ok(Some(SourceRows { state, rows: rows.fork(), keys: keys.fork() }))
                })
                .collect::<Result<_, _>>()?,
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

impl DeepSeek41Sequence {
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

impl DeepSeek41Sequence {
    /// Consume the tokens and project just the requested rows.
    fn run(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<Vec<f32>>, EngineError> {
        let m: Arc<DeepSeek41Model> = Arc::clone(&self.model);
        let c: &DeepSeek41Config = &m.config;
        let base: &DeepSeek4Config = &c.base;
        let b: &Backend = &m.backend;
        let n = crate::model::check_batch(tokens, self.length, self.capacity, base.vocabulary)?;
        let (h, s) = (base.hidden, base.streams);
        let mut residual = b.embeddings(&m.embedding, tokens, s)?;
        self.states_touched = true;
        let start: usize = self.length;
        let mut pre_previous: Option<Vec<f32>> = None;
        // The rows that each index source chose, and the blocks of rows that later
        // ones choose from.
        let mut choices: Vec<Option<BlockSelection>> = m.layers.iter().map(|_| None).collect();
        let mut candidates: Option<BlockSelection> = None;
        for (i, layer) in m.layers.iter().enumerate() {
            if let Some(e) = &layer.engram {
                m.engram(e, &mut residual, tokens, &self.recent)?;
            }
            let (attention_pre, post, comb) = m.mixes(&layer.attention_hyper, &residual, n)?;
            let x: Tensor = m.read_streams(&residual, pre_previous.as_deref(), n)?;
            let mut normed: Tensor = b.zeros(n * h)?;
            b.rms_norm(&x, &layer.norm, base.eps, &mut normed)?;
            let a: Tensor = self.attention(&m, i, &normed, n, start, &mut choices, &mut candidates)?;
            let mut next: Tensor = b.zeros(n * s * h)?;
            b.stream_post(&a, &residual, &b.tensor(&post)?, &b.tensor(&comb)?, n, s, &mut next)?;
            residual = next;
            let (ffn_pre, post, comb) = m.mixes(&layer.ffn_hyper, &residual, n)?;
            let x: Tensor = m.read_streams(&residual, Some(&attention_pre), n)?;
            b.rms_norm(&x, &layer.ffn_norm, base.eps, &mut normed)?;
            let f: Tensor = m.feed_forward(layer, &normed, n)?;
            let mut next: Tensor = b.zeros(n * s * h)?;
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
        let x: Tensor = m.read_streams(&last, Some(&pre), rows)?;
        let mut normed: Tensor = b.zeros(rows * h)?;
        b.rms_norm(&x, &m.output_norm, base.eps, &mut normed)?;
        let mut logits: Tensor = b.zeros(rows * base.vocabulary)?;
        b.matmuls(&normed, rows, &mut [(&m.output, &mut logits)])?;
        output.finish(b, logits, base.vocabulary)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        m: &DeepSeek41Model,
        i: usize,
        x: &Tensor,
        n: usize,
        start: usize,
        choices: &mut [Option<BlockSelection>],
        candidates: &mut Option<BlockSelection>,
    ) -> Result<Tensor, EngineError> {
        let c: &DeepSeek41Config = &m.config;
        let base: &DeepSeek4Config = &c.base;
        let b: &Backend = &m.backend;
        let layer: &Layer = &m.layers[i];
        let (d, heads) = (base.head_dim, base.heads);
        let ratio: usize = base.compress_ratios[i];
        let mut q_low: Tensor = b.zeros(n * base.q_rank)?;
        let mut keys: Tensor = b.zeros(n * d)?;
        b.matmuls(x, n, &mut [(&layer.q_a, &mut q_low), (&layer.kv, &mut keys)])?;
        let mut q_normed: Tensor = b.zeros(n * base.q_rank)?;
        b.rms_norm(&q_low, &layer.q_a_norm, base.eps, &mut q_normed)?;
        let mut queries: Tensor = b.zeros(n * heads * d)?;
        b.matmuls(&q_normed, n, &mut [(&layer.q_b, &mut queries)])?;
        let rope = HeadRope::from(&layer.rope, start);
        let q_layout: HeadLayout = HeadLayout { n, heads, row: heads * d, stride: d, offset: 0, width: d };
        b.heads(&mut queries, q_layout, HeadNorm::None, Some(rope))?;
        b.heads(&mut keys, single_heads(n, d), HeadNorm::Weighted(&layer.kv_norm, base.eps), Some(rope))?;
        self.windows[i].append(b, &keys, n, base.window)?;
        // A source compresses this call's tokens first.
        if let (Some(weights), Some(source)) = (&layer.source, &mut self.sources[i]) {
            source.append(m, layer, weights, x, [n, start, ratio])?;
        }
        // An index source chooses rows for itself and the layers after it.
        if let Some(weights) = &layer.index {
            let (heads, dim) = (base.indexer_heads, base.indexer_dim);
            let mut queries: Tensor = b.output(n * heads * dim)?;
            b.matmuls(&q_normed, n, &mut [(&weights.query, &mut queries)])?;
            let layout = HeadLayout { n, heads, row: heads * dim, stride: dim, offset: 0, width: dim };
            b.heads(&mut queries, layout, HeadNorm::None, Some(HeadRope::from(&layer.index_rope, start)))?;
            let mut of_heads: Tensor = b.output(n * heads)?;
            b.matmuls(x, n, &mut [(&weights.weights, &mut of_heads)])?;
            let source = c.kv_source[i].and_then(|source| self.sources[source].as_mut());
            let keys = &mut source.expect("an index source compresses").keys;
            // Later index sources choose among the candidate blocks only.
            let groups = match c.candidates {
                Some((source, top, size)) if source == i => KeyGroups::Choose { size, top },
                Some((source, _, size)) if source < i => {
                    KeyGroups::Among { size, groups: candidates.as_ref().expect("the candidate source ran before") }
                }
                _ => KeyGroups::None,
            };
            let (queries, weights, top) = (&queries, Some(&of_heads), base.indexer_top_k);
            let choice = KeyChoice { queries, weights, n, start, heads, per_key: ratio, top };
            let (chosen, blocks) = b.select(keys, &choice, groups)?;
            choices[i] = Some(chosen);
            if blocks.is_some() {
                *candidates = blocks;
            }
        }
        let window = base.window;
        let recent = &mut self.windows[i].rows;
        let mut sources = vec![AttentionSource { cache: recent, per_row: 1, window, selection: None, tails: false }];
        let source = c.kv_source[i].and_then(|source| self.sources[source].as_mut());
        let selection = c.index_source[i].and_then(|source| choices[source].as_ref());
        if let (Some(source), Some(_)) = (source, selection) {
            let (cache, window) = (&mut source.rows, usize::MAX);
            sources.push(AttentionSource { cache, per_row: ratio, window, selection, tails: false });
        }
        let shape = AttentionShape { n, start, heads, kv_heads: 1, head_dim: d };
        let mut out: Tensor = b.output(n * heads * d)?;
        b.attention(&queries, Some(&layer.sinks), shape, &mut sources, &mut out)?;
        b.heads(&mut out, q_layout, HeadNorm::None, Some(rope.undone()))?;
        project_groups(b, &out, n, &layer.output_a, base.output_rank, (&layer.output_b, base.hidden))
    }
}
