//! `qwen4exp`: Qwen4 35B A3B, Qwen3.8 Flash Next.
//!
//! The layers of [`super::qwen35`] (Gated DeltaNet and gated attention, 3 : 1),
//! with four changes:
//!
//! - The residual is hyper-connected: `streams` copies of the hidden state.
//!   Before each block, the streams are RMS-normalized one by one, gated by a
//!   low-rank projection of themselves and averaged into the block's input;
//!   the block's output is added back to each stream with a weight of its own
//!   (`2 * sigmoid`, so a zero weight is a plain residual). The model has no
//!   output norm: a last mix of the streams takes its place.
//! - Attention is block-sparse (QSA): an indexer scores blocks of positions
//!   and each token attends to the best blocks and its own incomplete block
//!   (see [`ertlm_compute::Backend::select_blocks`]).
//! - The feed-forward block is a mixture of experts with a gated shared expert.
//! - One layer adds a hashed n-gram embedding (see [`crate::ngram`]).
//!
//! The Gated DeltaNet output gate is a sigmoid (Qwen3.5: SiLU). The tensor
//! layout is llama.cpp's GGUF conversion (`src/models/qwen4exp.cpp`), with the
//! same conventions as `qwen35`: norm weights stored with their `+1`,
//! `ssm_a` as `-exp(A_log)`, Gated DeltaNet value heads tiled. The
//! optional prediction block supplies drafts verified by the trunk.

mod config;

use std::sync::Arc;

use ertlm_compute::operands::{
    Activation, AttentionInput, AttentionShape, BlockSelectShape, DeltaNetShape, HeadLayout, NgramMixInput, NgramShape,
};
use ertlm_compute::{Backend, ExpertMatrices, Gating, Matrix, Rope, Routing, SharedExpert};
use ertlm_gguf::GGUFValue;
use rayon::prelude::*;

pub use self::config::{NgramConfig, Qwen4ExpConfig};
use super::delta::{DeltaNetWeights, DeltaUndo};
use crate::errors::EngineError;
use crate::model::{LogitRows, Model, ModelInfo, Sequence};
use crate::weights::Weights;

struct HyperWeights<B: Backend> {
    norm: B::Tensor,
    down: B::Weight,
    up: B::Weight,
    /// The per-stream weights of the block's output (none for the final mix).
    inject: Option<B::Weight>,
}

struct IndexerWeights<B: Backend> {
    query: B::Weight,
    key: B::Weight,
    query_norm: B::Tensor,
    key_norm: B::Tensor,
    block: usize,
}

struct AttentionWeights<B: Backend> {
    /// Per head: the query, then the output gate (`2 * head_dim` rows).
    query_gate: B::Weight,
    key: B::Weight,
    value: B::Weight,
    output: B::Weight,
    query_norm: B::Tensor,
    key_norm: B::Tensor,
    indexer: Option<IndexerWeights<B>>,
}

struct NgramWeights<B: Backend> {
    key: B::Weight,
    value: B::Weight,
    key_norm: B::Tensor,
    query_norm: B::Tensor,
    conv_norm: B::Tensor,
    /// Tap-major: tap `k` of every channel, then tap `k + 1`.
    conv: B::Tensor,
}

struct SharedWeights<B: Backend> {
    gate: B::Weight,
    up: B::Weight,
    down: B::Weight,
    /// One row: the logit of the shared expert's sigmoid gate.
    router: B::Weight,
}

enum FeedForward<B: Backend> {
    Dense {
        gate: B::Weight,
        up: B::Weight,
        down: B::Weight,
    },
    MoE {
        router: B::Weight,
        experts: B::Experts,
        shared: SharedWeights<B>,
    },
    /// Only while loading: experts not yet placed.
    Pending,
}

enum Mixer<B: Backend> {
    Attention(AttentionWeights<B>),
    DeltaNet(DeltaNetWeights<B>),
}

struct Layer<B: Backend> {
    ngram: Option<NgramWeights<B>>,
    mixer_hyper: HyperWeights<B>,
    mixer: Mixer<B>,
    ffn_hyper: HyperWeights<B>,
    ffn: FeedForward<B>,
}

/// The multi-token-prediction block: a layer like the others, fed per
/// stream with `eh_proj([norm(embedding of x_p) ; norm(h_{p-1})_s])`, where
/// `h_{p-1}` is the main model's residual at the previous position (one RMS
/// norm over all its streams), with its own head mix and the shared output.
struct MTPWeights<B: Backend> {
    layer: Layer<B>,
    eh_proj: B::Weight,
    enorm: B::Tensor,
    hnorm: B::Tensor,
    head: HyperWeights<B>,
}

/// A loaded `qwen4exp` model on a backend.
pub struct Qwen4ExpModel<B: Backend> {
    config: Qwen4ExpConfig,
    info: ModelInfo,
    backend: Arc<B>,
    /// The embedding tables stay in the model file: a forward pass decodes
    /// only the rows of its tokens.
    embedding: Matrix,
    ngram_table: Option<(Matrix, f32)>,
    layers: Vec<Layer<B>>,
    /// The multi-token-prediction block, if used.
    mtp: Option<MTPWeights<B>>,
    head_hyper: HyperWeights<B>,
    output: B::Weight,
    routing: Routing,
    rope: Rope,
}

enum LayerState<B: Backend> {
    Attention { cache: B::KVCache, indexer: Option<B::IndexerCache> },
    DeltaNet(B::RecurrentState),
}

/// The prediction block's state: its caches over the positions fed so far,
/// and the main model's last residual row (`h` of the next pair).
struct MTPState<B: Backend> {
    state: LayerState<B>,
    previous: B::Tensor,
}

/// What [`Sequence::rewind`] needs after a tentative pass of `tokens` from
/// position `start`: the recurrent states before the pass and the layers'
/// inputs during it (to run the recurrences again over the tokens kept), and
/// the same for the n-gram convolution; attention caches are truncated.
type NgramUndo<B> = (<B as Backend>::Tensor, <B as Backend>::Tensor, <B as Backend>::Tensor, <B as Backend>::Tensor);

struct Undo<B: Backend> {
    start: usize,
    tokens: Vec<u32>,
    recent: Vec<u32>,
    /// One entry per layer. Attention layers need only a truncation.
    delta_nets: Vec<Option<DeltaUndo<B>>>,
    /// The n-gram convolution's history before, and its inputs: key, value
    /// and the residual it was added to.
    ngram: Option<NgramUndo<B>>,
    /// The final residual of every token (for the prediction block's `h`).
    residual: Option<B::Tensor>,
}

/// One token sequence run through a [`Qwen4ExpModel`].
pub struct Qwen4ExpSequence<B: Backend> {
    model: Arc<Qwen4ExpModel<B>>,
    states: Vec<LayerState<B>>,
    mtp: Option<MTPState<B>>,
    /// Whether the prediction block follows the tokens (see `enable_drafts`).
    drafting: bool,
    /// The convolution history of the n-gram embedding.
    ngram_history: Option<B::Tensor>,
    /// The last tokens, which the n-gram hash of the next ones reads.
    recent: Vec<u32>,
    length: usize,
    capacity: usize,
    /// Set when a forward pass failed part-way (see `qwen35`).
    broken: bool,
    states_touched: bool,
    /// After a tentative pass, what rewinding it needs.
    undo: Option<Undo<B>>,
}

/// A merged tensor of two matrices that read the same input, or the two on
/// their own: `(first, second)` with `rows_first` and `rows_second` rows.
struct Merged;

impl Merged {
    fn load(
        w: &Weights,
        merged: &str,
        first: &str,
        second: &str,
        columns: usize,
        rows_first: usize,
        rows_second: usize,
    ) -> Result<(Matrix, Matrix), EngineError> {
        if w.has(merged) {
            let m: Matrix = w.matrix(merged, columns, rows_first + rows_second)?;
            return Ok((m.rows_view(0..rows_first), m.rows_view(rows_first..rows_first + rows_second)));
        }
        Ok((w.matrix(first, columns, rows_first)?, w.matrix(second, columns, rows_second)?))
    }
}

impl<B: Backend> Qwen4ExpModel<B> {
    /// Load the model's weights onto `backend`: every dense weight first,
    /// then the routed experts, so that a backend which runs out of memory
    /// places experts, not dense weights, elsewhere.
    pub fn load(weights: &Weights, backend: Arc<B>) -> Result<Qwen4ExpModel<B>, EngineError> {
        let c: Qwen4ExpConfig = Qwen4ExpConfig::from_weights(weights)?;
        let b: &B = &backend;
        // Every attention layer (the prediction block's too) keeps a cache.
        let attention: usize = c.recurrent.iter().filter(|r| !**r).count();
        b.plan_kv_cache(&vec![c.kv_heads * c.head_dim; attention], c.context_length)?;
        let indexers: Vec<(usize, usize)> = c
            .recurrent
            .iter()
            .zip(&c.blocks)
            .filter(|(r, block)| !**r && **block > 0)
            .map(|(_, block)| (c.indexer_dim, *block))
            .collect();
        b.plan_indexer_cache(&indexers, c.context_length)?;
        let matrix = |name: &str, columns: usize, rows: usize| -> Result<B::Weight, EngineError> {
            Ok(b.weight(&weights.matrix(name, columns, rows)?)?)
        };
        let vector = |name: &str, shape: &[usize]| -> Result<B::Tensor, EngineError> {
            Ok(b.tensor(&weights.vector(name, shape)?)?)
        };
        let (h, hc) = (c.hidden, c.residual_width());
        // A per-stream weight, stored flat or as [hidden, streams].
        let stream_vector = |name: &str| -> Result<B::Tensor, EngineError> {
            Ok(b.tensor(&weights.vector_of(name, &[&[hc], &[h, c.streams]])?)?)
        };
        // These updates feed the residual streams in every block. Retain
        // narrow up-projections in their trained format during GPU placement.
        let hyper_up = |name: &str| -> Result<B::Weight, EngineError> {
            let mut w = weights.matrix(name, c.low_rank, hc)?;
            w.preserve_type = c.low_rank <= 256;
            Ok(b.weight(&w)?)
        };
        let hyper = |prefix: &str, inject: bool| -> Result<HyperWeights<B>, EngineError> {
            let norm: B::Tensor = stream_vector(&format!("{prefix}_norm.weight"))?;
            let up: B::Weight = hyper_up(&format!("{prefix}_up.weight"))?;
            if !inject {
                let down: B::Weight = matrix(&format!("{prefix}_down.weight"), hc, c.low_rank)?;
                return Ok(HyperWeights { norm, down, up, inject: None });
            }
            let (down, inject) = Merged::load(
                weights,
                &format!("{prefix}_down_inject.weight"),
                &format!("{prefix}_down.weight"),
                &format!("{prefix}_inject.weight"),
                hc,
                c.low_rank,
                c.streams,
            )?;
            Ok(HyperWeights { norm, down: b.weight(&down)?, up, inject: Some(b.weight(&inject)?) })
        };
        // Every dense weight first; the experts of each layer are placed after.
        let mut pending: Vec<(Layer<B>, Option<Vec<ExpertMatrices>>)> = Vec::with_capacity(c.layers);
        let mut moe_parts: Vec<Option<(B::Weight, SharedWeights<B>)>> = Vec::with_capacity(c.layers);
        for i in 0..c.layers + usize::from(c.mtp) {
            let name = |s: &str| format!("blk.{i}.{s}");
            let mixer: Mixer<B> = if c.recurrent[i] {
                let inner: usize = c.value_heads * c.state_dim;
                let (qkv, gate) = Merged::load(
                    weights,
                    &name("attn_qkv_gate.weight"),
                    &name("attn_qkv.weight"),
                    &name("attn_gate.weight"),
                    h,
                    c.conv_channels(),
                    inner,
                )?;
                let (beta, alpha) = Merged::load(
                    weights,
                    &name("ssm_beta_alpha.weight"),
                    &name("ssm_beta.weight"),
                    &name("ssm_alpha.weight"),
                    h,
                    c.value_heads,
                    c.value_heads,
                )?;
                let channels: usize = c.conv_channels();
                let stored: Vec<f32> = weights.vector(&name("ssm_conv1d.weight"), &[c.conv_kernel, channels])?;
                let conv: Vec<f32> = (0..c.conv_kernel * channels)
                    .map(|i| stored[(i % channels) * c.conv_kernel + i / channels])
                    .collect();
                Mixer::DeltaNet(DeltaNetWeights {
                    shape: c.delta_net_shape(),
                    hidden: h,
                    qkv: b.weight(&qkv)?,
                    gate: b.weight(&gate)?,
                    alpha: b.weight(&alpha)?,
                    beta: b.weight(&beta)?,
                    a: vector(&name("ssm_a"), &[c.value_heads])?,
                    dt_bias: vector(&name("ssm_dt.bias"), &[c.value_heads])?,
                    conv: b.tensor(&conv)?,
                    norm: vector(&name("ssm_norm.weight"), &[c.state_dim])?,
                    output: matrix(&name("ssm_out.weight"), inner, h)?,
                })
            } else {
                let (q, kv) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
                for bias in ["attn_qkv.bias", "attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                    if weights.has(&name(bias)) {
                        return Err(EngineError::Unsupported(format!("{} (attention biases)", name(bias))));
                    }
                }
                let (query_gate, key, value) = if weights.has(&name("attn_qkv.weight")) {
                    let m: Matrix = weights.matrix(&name("attn_qkv.weight"), h, 2 * q + 2 * kv)?;
                    (m.rows_view(0..2 * q), m.rows_view(2 * q..2 * q + kv), m.rows_view(2 * q + kv..2 * q + 2 * kv))
                } else {
                    (
                        weights.matrix(&name("attn_q.weight"), h, 2 * q)?,
                        weights.matrix(&name("attn_k.weight"), h, kv)?,
                        weights.matrix(&name("attn_v.weight"), h, kv)?,
                    )
                };
                let indexer: Option<IndexerWeights<B>> = match c.blocks[i] {
                    0 => None,
                    block => Some(IndexerWeights {
                        query: matrix(&name("indexer.q_proj.weight"), h, c.indexer_heads * c.indexer_dim)?,
                        key: matrix(&name("indexer.k_proj.weight"), h, c.indexer_dim)?,
                        query_norm: vector(&name("indexer.q_norm.weight"), &[c.indexer_dim])?,
                        key_norm: vector(&name("indexer.k_norm.weight"), &[c.indexer_dim])?,
                        block,
                    }),
                };
                Mixer::Attention(AttentionWeights {
                    query_gate: b.weight(&query_gate)?,
                    key: b.weight(&key)?,
                    value: b.weight(&value)?,
                    output: matrix(&name("attn_output.weight"), q, h)?,
                    query_norm: vector(&name("attn_q_norm.weight"), &[c.head_dim])?,
                    key_norm: vector(&name("attn_k_norm.weight"), &[c.head_dim])?,
                    indexer,
                })
            };
            let ngram: Option<NgramWeights<B>> = match &c.ngram {
                Some((layer, n)) if *layer == i => {
                    let stored: Vec<f32> = weights
                        .vector_of(&name("ple_conv1d.weight"), &[&[n.conv_kernel, 1, hc], &[n.conv_kernel, hc]])?;
                    let conv: Vec<f32> =
                        (0..n.conv_kernel * hc).map(|i| stored[(i % hc) * n.conv_kernel + i / hc]).collect();
                    Some(NgramWeights {
                        key: matrix(&name("ple_key.weight"), h, hc)?,
                        value: matrix(&name("ple_value.weight"), h, h)?,
                        key_norm: stream_vector(&name("ple_norm_key.weight"))?,
                        query_norm: stream_vector(&name("ple_norm_query.weight"))?,
                        conv_norm: stream_vector(&name("ple_norm_conv.weight"))?,
                        conv: b.tensor(&conv)?,
                    })
                }
                _ => None,
            };
            let ff: usize = c.feed_forward[i];
            let (ffn, experts): (Option<FeedForward<B>>, Option<Vec<ExpertMatrices>>) = if c.experts == 0 {
                moe_parts.push(None);
                let dense = FeedForward::Dense {
                    gate: matrix(&name("ffn_gate.weight"), h, ff)?,
                    up: matrix(&name("ffn_up.weight"), h, ff)?,
                    down: matrix(&name("ffn_down.weight"), ff, h)?,
                };
                (Some(dense), None)
            } else {
                let sf: usize = c.shared_feed_forward;
                let shared: SharedWeights<B> = SharedWeights {
                    gate: matrix(&name("ffn_gate_shexp.weight"), h, sf)?,
                    up: matrix(&name("ffn_up_shexp.weight"), h, sf)?,
                    down: matrix(&name("ffn_down_shexp.weight"), sf, h)?,
                    router: matrix(&name("ffn_gate_inp_shexp.weight"), h, 1)?,
                };
                moe_parts.push(Some((matrix(&name("ffn_gate_inp.weight"), h, c.experts)?, shared)));
                (None, Some(weights.experts(&format!("blk.{i}.ffn"), h, ff, c.experts)?))
            };
            pending.push((
                Layer {
                    ngram,
                    mixer_hyper: hyper(&name("hc_attn"), true)?,
                    mixer,
                    ffn_hyper: hyper(&name("hc_ffn"), true)?,
                    ffn: ffn.unwrap_or(FeedForward::Pending),
                },
                experts,
            ));
        }
        let embedding: Matrix = weights.matrix("token_embd.weight", h, c.vocabulary)?;
        let output: B::Weight = if weights.has("output.weight") {
            matrix("output.weight", h, c.vocabulary)?
        } else {
            b.weight(&embedding)?
        };
        let head_hyper: HyperWeights<B> = hyper("output_hc", false)?;
        let ngram_table: Option<(Matrix, f32)> = match &c.ngram {
            None => None,
            Some((_, n)) => {
                let name: &str = "per_layer_token_embd.weight";
                let rows: u64 = weights
                    .split()
                    .tensor(name)
                    .ok_or_else(|| EngineError::Invalid(format!("missing tensor {name}")))?
                    .info
                    .rows();
                n.hash.validate(rows)?;
                let table: Matrix = weights.matrix(name, n.dim, rows as usize)?;
                let scale: f32 = if weights.has("per_layer_token_embd.scale") {
                    weights.vector("per_layer_token_embd.scale", &[1])?[0]
                } else {
                    1.0
                };
                Some((table, scale))
            }
        };
        // The prediction block's own dense weights before any expert, like
        // every dense weight (they would otherwise find no GPU memory left).
        #[allow(clippy::type_complexity)]
        let mtp_parts: Option<(B::Weight, B::Tensor, B::Tensor, HyperWeights<B>)> = match c.mtp {
            false => None,
            true => {
                let l: usize = c.layers;
                let name = |t: &str| format!("blk.{l}.nextn.{t}");
                let head: HyperWeights<B> = HyperWeights {
                    norm: stream_vector(&name("hc_head_norm.weight"))?,
                    down: matrix(&name("hc_head_down.weight"), hc, c.low_rank)?,
                    up: hyper_up(&name("hc_head_up.weight"))?,
                    inject: None,
                };
                Some((
                    matrix(&name("eh_proj.weight"), 2 * h, h)?,
                    vector(&name("enorm.weight"), &[h])?,
                    vector(&name("hnorm.weight"), &[hc])?,
                    head,
                ))
            }
        };
        // Now the experts of every layer at once, so the backend can share
        // what memory is left between the layers.
        let (pending, experts): (Vec<Layer<B>>, Vec<Option<Vec<ExpertMatrices>>>) = pending.into_iter().unzip();
        let mut placed = b.experts(experts.into_iter().flatten().collect())?.into_iter();
        let mut layers: Vec<Layer<B>> = Vec::with_capacity(c.layers);
        for (mut layer, parts) in pending.into_iter().zip(moe_parts) {
            if let Some((router, shared)) = parts {
                let experts: B::Experts = placed.next().expect("one set of experts per mixture-of-experts layer");
                layer.ffn = FeedForward::MoE { router, experts, shared };
            }
            layers.push(layer);
        }
        let mtp: Option<MTPWeights<B>> = match mtp_parts {
            None => None,
            Some((eh_proj, enorm, hnorm, head)) => Some(MTPWeights {
                layer: layers.pop().expect("the prediction layer was loaded last"),
                eh_proj,
                enorm,
                hnorm,
                head,
            }),
        };
        let routing: Routing = Routing {
            experts: c.experts.max(1),
            top_k: c.experts_used.max(1),
            gating: Gating::Softmax,
            normalize: true,
            normalize_epsilon: None,
            scale: 1.0,
            bias: None,
            swiglu_limit: None,
        };
        if c.experts > 0 {
            routing.validate()?;
        }
        let info: ModelInfo = ModelInfo {
            architecture: Qwen4ExpConfig::ARCHITECTURE.into(),
            name: weights.split().get("general.name").and_then(GGUFValue::as_str).map(str::to_string),
            context_length: c.context_length,
            vocabulary_size: c.vocabulary,
            tensor_bytes: weights.split().tensor_bytes(),
        };
        Ok(Qwen4ExpModel {
            rope: match c.yarn {
                Some(y) => Rope::new(c.rope_dimensions, c.rope_base).with_yarn(y),
                None => Rope::new(c.rope_dimensions, c.rope_base),
            },
            mtp,
            embedding,
            ngram_table,
            layers,
            head_hyper,
            output,
            routing,
            info,
            backend,
            config: c,
        })
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.config
    }

    /// The input of a block from the residual, and the weights of its output
    /// per stream (`n` rows of `streams`), if the mix has them.
    fn hyper_mix(
        &self,
        w: &HyperWeights<B>,
        residual: &B::Tensor,
        n: usize,
    ) -> Result<(B::Tensor, Option<B::Tensor>), EngineError> {
        let c: &Qwen4ExpConfig = &self.config;
        let b: &B = &self.backend;
        let mut normed: B::Tensor = b.output(n * c.residual_width())?;
        b.group_rms_norm(residual, &w.norm, c.hidden, c.eps, &mut normed)?;
        self.hyper_mix_normed(w, &normed, n)
    }

    /// [`Qwen4Exp::hyper_mix`] of a residual already normalized by `w.norm`.
    fn hyper_mix_normed(
        &self,
        w: &HyperWeights<B>,
        normed: &B::Tensor,
        n: usize,
    ) -> Result<(B::Tensor, Option<B::Tensor>), EngineError> {
        let c: &Qwen4ExpConfig = &self.config;
        let b: &B = &self.backend;
        let streams: usize = c.streams;
        let scale: f32 = 1.0 / streams as f32;
        let mut low: B::Tensor = b.output(n * c.low_rank)?;
        let mut inject: Option<B::Tensor> = None;
        match &w.inject {
            Some(weight) => {
                let mut weights: B::Tensor = b.output(n * streams)?;
                b.matmuls(normed, n, &mut [(&w.down, &mut low), (weight, &mut weights)])?;
                b.activate(&mut weights, scale, Activation::Identity)?;
                inject = Some(weights);
            }
            None => b.matmuls(normed, n, &mut [(&w.down, &mut low)])?,
        }
        b.activate(&mut low, scale, Activation::SiLU)?;
        let mut mixed: B::Tensor = b.output(n * c.hidden)?;
        b.hyper_up_mix(&low, &w.up, normed, n, streams, c.hidden, &mut mixed)?;
        Ok((mixed, inject))
    }

    fn attention(
        &self,
        w: &AttentionWeights<B>,
        x: &B::Tensor,
        n: usize,
        start: usize,
        cache: &mut B::KVCache,
        indexer: Option<&mut B::IndexerCache>,
    ) -> Result<B::Tensor, EngineError> {
        let c: &Qwen4ExpConfig = &self.config;
        let b: &B = &self.backend;
        let (hd, heads, kv_heads) = (c.head_dim, c.heads, c.kv_heads);
        let mut query_gate: B::Tensor = b.output(n * 2 * heads * hd)?;
        let mut keys: B::Tensor = b.output(n * kv_heads * hd)?;
        let mut values: B::Tensor = b.output(n * kv_heads * hd)?;
        let selection: Option<B::Selection> = match (&w.indexer, indexer) {
            (Some(iw), Some(icache)) => {
                let (ih, id) = (c.indexer_heads, c.indexer_dim);
                let mut queries: B::Tensor = b.output(n * ih * id)?;
                let mut raw_keys: B::Tensor = b.output(n * id)?;
                b.matmuls(
                    x,
                    n,
                    &mut [
                        (&w.query_gate, &mut query_gate),
                        (&w.key, &mut keys),
                        (&w.value, &mut values),
                        (&iw.query, &mut queries),
                        (&iw.key, &mut raw_keys),
                    ],
                )?;
                let layout: HeadLayout = HeadLayout { n, heads: ih, row: ih * id, stride: id, offset: 0, width: id };
                b.head_norm_rope(&mut queries, layout, &iw.query_norm, c.eps, &self.rope, start)?;
                let shape: BlockSelectShape = BlockSelectShape {
                    n,
                    start,
                    heads: ih,
                    dim: id,
                    block: iw.block,
                    top_blocks: c.indexer_top_k / iw.block,
                    eps: c.eps,
                };
                b.select_blocks(&queries, &raw_keys, shape, &iw.key_norm, &self.rope, icache)?
            }
            (None, None) => {
                b.matmuls(x, n, &mut [(&w.query_gate, &mut query_gate), (&w.key, &mut keys), (&w.value, &mut values)])?;
                None
            }
            _ => unreachable!("an indexer cache exists exactly for the layers with an indexer"),
        };
        let queries: HeadLayout = HeadLayout { n, heads, row: 2 * heads * hd, stride: 2 * hd, offset: 0, width: hd };
        b.head_norm_rope(&mut query_gate, queries, &w.query_norm, c.eps, &self.rope, start)?;
        let key_heads: HeadLayout =
            HeadLayout { n, heads: kv_heads, row: kv_heads * hd, stride: hd, offset: 0, width: hd };
        b.head_norm_rope(&mut keys, key_heads, &w.key_norm, c.eps, &self.rope, start)?;
        let mut out: B::Tensor = b.output(n * heads * hd)?;
        let shape: AttentionShape = AttentionShape { n, start, heads, kv_heads, head_dim: hd };
        let input: AttentionInput<'_, B> = AttentionInput {
            shape,
            query_gate: &query_gate,
            keys: &keys,
            values: &values,
            selection: selection.as_ref(),
        };
        b.gated_attention(input, cache, &mut out)?;
        let mut y: B::Tensor = b.output(n * c.hidden)?;
        b.matmuls(&out, n, &mut [(&w.output, &mut y)])?;
        Ok(y)
    }

    fn delta_net_shape(&self) -> DeltaNetShape {
        self.config.delta_net_shape()
    }

    fn swiglu(
        &self,
        x: &B::Tensor,
        n: usize,
        gate: &B::Weight,
        up: &B::Weight,
        down: &B::Weight,
        ff: usize,
    ) -> Result<B::Tensor, EngineError> {
        let b: &B = &self.backend;
        let mut g: B::Tensor = b.output(n * ff)?;
        let mut u: B::Tensor = b.output(n * ff)?;
        b.matmuls(x, n, &mut [(gate, &mut g), (up, &mut u)])?;
        b.swiglu(&mut g, &u, None)?;
        let mut y: B::Tensor = b.output(n * self.config.hidden)?;
        b.matmuls(&g, n, &mut [(down, &mut y)])?;
        Ok(y)
    }

    fn feed_forward(
        &self,
        ffn: &FeedForward<B>,
        x: &B::Tensor,
        n: usize,
        layer: usize,
    ) -> Result<B::Tensor, EngineError> {
        let c: &Qwen4ExpConfig = &self.config;
        let b: &B = &self.backend;
        match ffn {
            FeedForward::Dense { gate, up, down } => self.swiglu(x, n, gate, up, down, c.feed_forward[layer]),
            FeedForward::MoE { router, experts, shared } => {
                let mut logits: B::Tensor = b.output(n * c.experts)?;
                let mut shared_logit: B::Tensor = b.output(n)?;
                b.matmuls(x, n, &mut [(router, &mut logits), (&shared.router, &mut shared_logit)])?;
                let mut y: B::Tensor = b.output(n * c.hidden)?;
                let shared: SharedExpert<'_, B> = SharedExpert {
                    gate: &shared.gate,
                    up: &shared.up,
                    down: &shared.down,
                    width: c.shared_feed_forward,
                    limit: None,
                    gate_logits: Some(&shared_logit),
                };
                b.moe(x, n, &logits, None, experts, &self.routing, Some(shared), &mut y)?;
                Ok(y)
            }
            FeedForward::Pending => unreachable!("every feed-forward block is placed at load"),
        }
    }

    /// The n-gram embedding rows of `tokens`, after `recent`.
    fn ngram_embedding(&self, tokens: &[u32], recent: &[u32]) -> Result<Vec<f32>, EngineError> {
        let (Some((_, n)), Some((table, scale))) = (&self.config.ngram, &self.ngram_table) else {
            unreachable!("only called for a model with an n-gram embedding");
        };
        // A token's rows depend only on the tokens before it, so the tokens
        // are looked up in parallel (the table's rows are scattered over a
        // large mapping: one at a time, 4096 tokens took 0.18 s).
        let history: Vec<u32> = recent.iter().chain(tokens).copied().collect();
        let mut out: Vec<f32> = vec![0.0; tokens.len() * self.config.hidden];
        // (On the backend's workers: outside them, a parallel iterator would
        // start rayon's own pool, a thread per CPU whatever was configured.)
        self.backend.host_kernels().install(|| {
            out.par_chunks_mut(self.config.hidden).zip(tokens.par_iter()).enumerate().for_each(|(t, (row, token))| {
                for (h, index) in n.hash.rows(*token, &history[..recent.len() + t]).into_iter().enumerate() {
                    table.decode_row(index as usize, &mut row[h * n.dim..(h + 1) * n.dim]);
                }
            });
        });
        if *scale != 1.0 {
            out.iter_mut().for_each(|v| *v *= scale);
        }
        Ok(out)
    }

    fn new_state(&self, layer: &Layer<B>) -> Result<LayerState<B>, EngineError> {
        let c: &Qwen4ExpConfig = &self.config;
        let b: &B = &self.backend;
        Ok(match &layer.mixer {
            Mixer::Attention(w) => LayerState::Attention {
                cache: b.kv_cache(c.kv_heads * c.head_dim)?,
                indexer: match &w.indexer {
                    Some(iw) => Some(b.indexer_cache(&BlockSelectShape {
                        n: 0,
                        start: 0,
                        heads: c.indexer_heads,
                        dim: c.indexer_dim,
                        block: iw.block,
                        top_blocks: c.indexer_top_k / iw.block,
                        eps: c.eps,
                    })?),
                    None => None,
                },
            },
            Mixer::DeltaNet(_) => LayerState::DeltaNet(b.recurrent_state(&self.delta_net_shape())?),
        })
    }

    fn copy_state(b: &B, s: &LayerState<B>) -> Result<LayerState<B>, EngineError> {
        Ok(match s {
            LayerState::Attention { cache, indexer } => LayerState::Attention {
                cache: b.fork_kv_cache(cache)?,
                indexer: match indexer {
                    Some(i) => Some(b.copy_indexer_cache(i)?),
                    None => None,
                },
            },
            LayerState::DeltaNet(r) => LayerState::DeltaNet(b.park_recurrent_state(r)?),
        })
    }

    /// One layer (`layer` is its index for its sizes) over the residual.
    /// `normed`: the residual already normalized by the layer's mixer mix
    /// (see the return value). With `next_norm` (the norm of the mix that
    /// follows, if nothing changes the residual before it), returns the
    /// residual normalized by it, made in the pass that adds the
    /// feed-forward block's output.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        layer: &Layer<B>,
        index: usize,
        residual: &mut B::Tensor,
        n: usize,
        start: usize,
        state: &mut LayerState<B>,
        keep: Option<&mut Option<DeltaUndo<B>>>,
        normed: Option<B::Tensor>,
        next_norm: Option<&B::Tensor>,
    ) -> Result<Option<B::Tensor>, EngineError> {
        let b: &B = &self.backend;
        let streams: usize = self.config.streams;
        if let FeedForward::MoE { experts, .. } = &layer.ffn {
            let _complete: bool = b.prepare_experts(experts, n, false)?;
        }
        let (x, inject) = match normed {
            Some(normed) => self.hyper_mix_normed(&layer.mixer_hyper, &normed, n)?,
            None => self.hyper_mix(&layer.mixer_hyper, residual, n)?,
        };
        let mixed: B::Tensor = match (&layer.mixer, state) {
            (Mixer::Attention(w), LayerState::Attention { cache, indexer }) => {
                self.attention(w, &x, n, start, cache, indexer.as_mut())?
            }
            (Mixer::DeltaNet(w), LayerState::DeltaNet(state)) => {
                let mut out = b.output(n * w.hidden)?;
                w.project(b, &x, n, state, keep, &mut out)?;
                out
            }
            _ => unreachable!("every layer's state matches its mixer"),
        };
        // The mixer's output is added and the residual normalized for the
        // feed-forward block's mix in one pass (the normalized copy freed
        // before the block runs).
        let (x, inject) = {
            let c: &Qwen4ExpConfig = &self.config;
            let mut normed: B::Tensor = b.output(n * c.residual_width())?;
            let combine: B::Tensor = inject.expect("a layer's mix has weights");
            b.hyper_combine_norm(
                residual,
                &mixed,
                &combine,
                streams,
                &layer.ffn_hyper.norm,
                c.hidden,
                c.eps,
                &mut normed,
            )?;
            drop(mixed);
            self.hyper_mix_normed(&layer.ffn_hyper, &normed, n)?
        };
        let ffn: B::Tensor = self.feed_forward(&layer.ffn, &x, n, index)?;
        drop(x);
        let combine: B::Tensor = inject.expect("a layer's mix has weights");
        match next_norm {
            Some(norm) => {
                let c: &Qwen4ExpConfig = &self.config;
                let mut next: B::Tensor = b.output(n * c.residual_width())?;
                b.hyper_combine_norm(residual, &ffn, &combine, streams, norm, c.hidden, c.eps, &mut next)?;
                Ok(Some(next))
            }
            None => {
                b.hyper_combine(residual, &ffn, &combine, streams)?;
                Ok(None)
            }
        }
    }

    /// Project the embedding and the preceding residual for the MTP layer.
    /// When following the trunk, reuse its already uploaded embeddings.
    fn mtp_input(
        &self,
        w: &MTPWeights<B>,
        h: &B::Tensor,
        embedded: &B::Tensor,
        n: usize,
    ) -> Result<B::Tensor, EngineError> {
        let c = &self.config;
        let b: &B = &self.backend;
        let (d, s) = (c.hidden, c.streams);
        let mut e: B::Tensor = b.output(n * d)?;
        b.rms_norm(embedded, &w.enorm, c.eps, &mut e)?;
        let mut hn: B::Tensor = b.output(n * s * d)?;
        b.rms_norm(h, &w.hnorm, c.eps, &mut hn)?;
        // Per token and stream: [embedding ; that stream of h].
        let mut pairs: B::Tensor = b.output(n * s * 2 * d)?;
        for st in 0..s {
            b.copy_columns(&e, d, 0, &mut pairs, s * 2 * d, st * 2 * d, n, d)?;
            b.copy_columns(&hn, s * d, st * d, &mut pairs, s * 2 * d, st * 2 * d + d, n, d)?;
        }
        let mut residual: B::Tensor = b.output(n * s * d)?;
        b.matmuls(&pairs, n * s, &mut [(&w.eh_proj, &mut residual)])?;
        Ok(residual)
    }

    /// Following known tokens only changes the MTP layer's caches. Its
    /// output and feed-forward network are needed only when making a guess.
    fn follow_mtp(
        &self,
        w: &MTPWeights<B>,
        residual: &B::Tensor,
        n: usize,
        start: usize,
        state: &mut LayerState<B>,
    ) -> Result<(), EngineError> {
        let (Mixer::Attention(attn), LayerState::Attention { cache, indexer }) = (&w.layer.mixer, state) else {
            return Err(EngineError::Invalid("the prediction block needs an attention cache".into()));
        };
        let (x, _) = self.hyper_mix(&w.layer.mixer_hyper, residual, n)?;
        if attn.indexer.is_some() {
            // Also advance the raw keys of the sparse indexer.
            self.attention(attn, &x, n, start, cache, indexer.as_mut())?;
            return Ok(());
        }
        let c = &self.config;
        let b = &self.backend;
        let (hd, heads, kv_heads) = (c.head_dim, c.heads, c.kv_heads);
        let mut keys = b.output(n * kv_heads * hd)?;
        let mut values = b.output(n * kv_heads * hd)?;
        b.matmuls(&x, n, &mut [(&attn.key, &mut keys), (&attn.value, &mut values)])?;
        let layout = HeadLayout { n, heads: kv_heads, row: kv_heads * hd, stride: hd, offset: 0, width: hd };
        b.head_norm_rope(&mut keys, layout, &attn.key_norm, c.eps, &self.rope, start)?;
        let shape = AttentionShape { n, start, heads, kv_heads, head_dim: hd };
        Ok(b.store_kv(shape, &keys, &values, cache)?)
    }

    /// Keep the first `len` positions of an attention layer's caches.
    fn truncate_attention(
        b: &B,
        w: &AttentionWeights<B>,
        cache: &mut B::KVCache,
        indexer: Option<&mut B::IndexerCache>,
        len: usize,
    ) -> Result<(), EngineError> {
        b.truncate_kv_cache(cache, len)?;
        if let (Some(i), Some(iw)) = (indexer, &w.indexer) {
            b.truncate_indexer_cache(i, len, iw.block)?;
        }
        Ok(())
    }

    fn ngram_shape(&self) -> Option<NgramShape> {
        let c: &Qwen4ExpConfig = &self.config;
        c.ngram.as_ref().map(|(_, n)| NgramShape {
            streams: c.streams,
            width: c.hidden,
            conv_kernel: n.conv_kernel,
            dilation: n.hash.ngram,
            eps: c.eps,
        })
    }
}

impl<B: Backend> Model for Qwen4ExpModel<B> {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        let states: Vec<LayerState<B>> = self.layers.iter().map(|l| self.new_state(l)).collect::<Result<_, _>>()?;
        let ngram_history: Option<B::Tensor> = match self.ngram_shape() {
            Some(s) => Some(self.backend.zeros(s.history_rows() * s.channels())?),
            None => None,
        };
        let mtp: Option<MTPState<B>> = match &self.mtp {
            Some(w) => Some(MTPState {
                state: self.new_state(&w.layer)?,
                previous: self.backend.zeros(self.config.residual_width())?,
            }),
            None => None,
        };
        Ok(Box::new(Qwen4ExpSequence {
            model: self,
            states,
            mtp,
            drafting: false,
            ngram_history,
            recent: Vec::new(),
            length: 0,
            capacity,
            broken: false,
            states_touched: false,
            undo: None,
        }))
    }
}

impl<B: Backend> Sequence for Qwen4ExpSequence<B> {
    fn len(&self) -> usize {
        self.length
    }

    fn pass_tokens(&self, chunk: usize) -> usize {
        self.model.backend.pass_tokens(chunk, Qwen4ExpSequence::<B>::LONGEST_PASS)
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn snapshot(&self) -> Result<Box<dyn Sequence>, EngineError> {
        if self.broken {
            return Err(EngineError::Invalid("the sequence failed earlier and cannot be copied".into()));
        }
        let b: &B = &self.model.backend;
        let states: Vec<LayerState<B>> =
            self.states.iter().map(|s| Qwen4ExpModel::copy_state(b, s)).collect::<Result<_, _>>()?;
        let ngram_history: Option<B::Tensor> = match (&self.ngram_history, self.model.ngram_shape()) {
            (Some(h), Some(s)) => Some(b.slice(h, 0, s.history_rows() * s.channels())?),
            _ => None,
        };
        let mtp: Option<MTPState<B>> = match &self.mtp {
            Some(m) => Some(MTPState {
                state: Qwen4ExpModel::copy_state(b, &m.state)?,
                previous: b.slice(&m.previous, 0, self.model.config.residual_width())?,
            }),
            None => None,
        };
        Ok(Box::new(Qwen4ExpSequence {
            model: Arc::clone(&self.model),
            states,
            mtp,
            drafting: self.drafting,
            ngram_history,
            recent: self.recent.clone(),
            length: self.length,
            capacity: self.capacity,
            broken: false,
            states_touched: false,
            undo: None,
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

    fn forward_tentative(&mut self, tokens: &[u32]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        self.tentative(tokens, LogitRows::All)
    }

    fn forward_tentative_greedy(&mut self, tokens: &[u32]) -> Result<Option<Vec<Option<u32>>>, EngineError> {
        crate::model::check_batch(tokens, self.length, self.capacity, self.model.config.vocabulary)?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(tokens.len())
            .map_err(|_| EngineError::OutOfMemory("cannot allocate greedy ids".into()))?;
        ids.resize(tokens.len(), None);
        let ran = self.tentative(tokens, LogitRows::Greedy(&mut ids))?;
        Ok(ran.map(|_| ids))
    }

    fn rewind(&mut self, kept: usize) -> Result<(), EngineError> {
        if self.broken {
            return Err(EngineError::Invalid("the sequence failed earlier and cannot continue".into()));
        }
        // Arguments are checked before anything changes: a refused call
        // leaves the pass as it was, to be rewound properly.
        let n: usize = match &self.undo {
            Some(u) => u.tokens.len(),
            None => return Err(EngineError::Invalid("no tentative pass to rewind".into())),
        };
        if kept == 0 || kept > n {
            return Err(EngineError::Invalid(format!("cannot keep {kept} of {n} tokens")));
        }
        let result: Result<(), EngineError> = self.undo(kept);
        if result.is_err() {
            self.broken = true;
        }
        result
    }

    fn enable_drafts(&mut self, on: bool) {
        if self.length == 0 {
            self.drafting = on;
        }
    }

    fn draft(&mut self, next: u32, count: usize) -> Result<Vec<u32>, EngineError> {
        if !self.drafting {
            return Ok(Vec::new());
        }
        let m: Arc<Qwen4ExpModel<B>> = Arc::clone(&self.model);
        let (Some(w), Some(mtp)) = (&m.mtp, self.mtp.as_mut()) else { return Ok(Vec::new()) };
        if self.broken || count == 0 {
            return Ok(Vec::new());
        }
        let b: &B = &m.backend;
        let c: &Qwen4ExpConfig = &m.config;
        let start: usize = self.length;
        let count = count.min(self.capacity.saturating_sub(start).saturating_sub(1));
        if count == 0 {
            return Ok(Vec::new());
        }
        if next as usize >= c.vocabulary {
            return Err(EngineError::Request(format!("token {next} is outside the vocabulary")));
        }
        let mut drafts = Vec::new();
        let mut embedded = vec![0.0; c.hidden];
        let mut previous = None;
        let mut token: u32 = next;
        let result: Result<(), EngineError> = (|| {
            for k in 0..count {
                m.embedding.decode_row(token as usize, &mut embedded);
                let h = previous.as_ref().unwrap_or(&mtp.previous);
                let mut residual = m.mtp_input(w, h, &b.tensor(&embedded)?, 1)?;
                m.layer(&w.layer, c.layers, &mut residual, 1, start + k, &mut mtp.state, None, None, None)?;
                let (x, _) = m.hyper_mix(&w.head, &residual, 1)?;
                let mut logits: B::Tensor = b.output(c.vocabulary)?;
                b.matmuls(&x, 1, &mut [(&m.output, &mut logits)])?;
                let mut candidate = [None];
                b.greedy(logits, c.vocabulary, &mut candidate)?;
                let Some(best) = candidate[0] else { break };
                token = best;
                drafts.push(token);
                previous = Some(residual);
            }
            Ok(())
        })();
        // The guesses leave nothing behind in the prediction block's caches.
        if let (LayerState::Attention { cache, indexer }, Mixer::Attention(aw)) = (&mut mtp.state, &w.layer.mixer)
            && let Err(error) = Qwen4ExpModel::truncate_attention(b, aw, cache, indexer.as_mut(), start)
        {
            // A failed rollback is different from a missed prediction.
            // Never reuse a sequence whose draft cache is out of sync.
            self.broken = true;
            return Err(error);
        }
        result.map(|_| drafts)
    }
}

impl<B: Backend> Qwen4ExpSequence<B> {
    /// The longest prompt pass (where the GPU has the memory; see
    /// Sequence::pass_tokens). Measured on Qwen4 35B (16 GB card) in passes
    /// of 4096, 8192 and 16384 tokens: 32K prompt 2069, 2163, 2237 tok/s;
    /// 64K 2034, 2129, 2198; 128K 1890, -, 2070.
    pub const LONGEST_PASS: usize = 16384;

    fn tentative(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if self.broken {
            return Err(EngineError::Invalid("the sequence failed earlier and cannot continue".into()));
        }
        // The prediction block can only rewind an attention layer.
        if self.drafting && !matches!(self.mtp.as_ref().map(|m| &m.state), None | Some(LayerState::Attention { .. })) {
            return Ok(None);
        }
        let result: Result<Vec<Vec<f32>>, EngineError> = self.run(tokens, output, true);
        if result.is_err() && self.states_touched {
            self.broken = true;
        }
        self.states_touched = false;
        result.map(Some)
    }

    fn consume(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<Vec<f32>>, EngineError> {
        if self.broken {
            return Err(EngineError::Invalid("the sequence failed earlier and cannot continue".into()));
        }
        let result: Result<Vec<Vec<f32>>, EngineError> = self.run(tokens, output, false);
        if result.is_err() && self.states_touched {
            self.broken = true;
        }
        self.states_touched = false;
        result
    }
}

impl<B: Backend> Qwen4ExpSequence<B> {
    /// Consume the tokens and project just the requested rows.
    /// With `record`, keep what rewinding the pass needs in `self.undo`.
    fn run(&mut self, tokens: &[u32], output: LogitRows<'_>, record: bool) -> Result<Vec<Vec<f32>>, EngineError> {
        let m: &Qwen4ExpModel<B> = &self.model;
        let c: &Qwen4ExpConfig = &m.config;
        let b: &B = &m.backend;
        let n = crate::model::check_batch(tokens, self.length, self.capacity, c.vocabulary)?;
        let (h, streams) = (c.hidden, c.streams);
        // Copy the streams on the backend so just one crosses to it.
        let embedded = crate::model::embeddings(b.host_kernels(), &m.embedding, tokens, 1)?;
        let ngram: Option<B::Tensor> = match &c.ngram {
            Some(_) => Some(b.tensor_owned(m.ngram_embedding(tokens, &self.recent)?)?),
            None => None,
        };
        let embedded = b.tensor_owned(embedded)?;
        let mut residual: B::Tensor = b.output(n * streams * h)?;
        for st in 0..streams {
            b.copy_columns(&embedded, h, 0, &mut residual, streams * h, st * h, n, h)?;
        }
        // An argument or embedding failure leaves the previous undo usable.
        self.undo = None;
        let mut undo: Option<Undo<B>> = record.then(|| Undo {
            start: self.length,
            tokens: tokens.to_vec(),
            recent: self.recent.clone(),
            delta_nets: Vec::new(),
            ngram: None,
            residual: None,
        });
        self.states_touched = true;
        let mut normed: Option<B::Tensor> = None;
        for (i, (layer, state)) in m.layers.iter().zip(self.states.iter_mut()).enumerate() {
            // The next layer's experts are copied while this layer runs, so
            // the bus does not wait for this layer's work; only when this
            // layer's own copy is complete, as the rest of it would queue
            // behind the next layer's.
            if let (FeedForward::MoE { experts, .. }, Some(FeedForward::MoE { experts: next, .. })) =
                (&layer.ffn, m.layers.get(i + 1).map(|l| &l.ffn))
                && b.prepare_experts(experts, n, false)?
            {
                b.prepare_experts(next, n, true)?;
            }
            if let (Some(w), Some(embedding), Some(history), Some(shape)) =
                (&layer.ngram, &ngram, self.ngram_history.as_mut(), m.ngram_shape())
            {
                let before: Option<(B::Tensor, B::Tensor)> = match &undo {
                    Some(_) => Some((
                        b.slice(history, 0, shape.history_rows() * shape.channels())?,
                        b.slice(&residual, 0, n * c.residual_width())?,
                    )),
                    None => None,
                };
                let mut key: B::Tensor = b.output(n * c.residual_width())?;
                let mut value: B::Tensor = b.output(n * h)?;
                b.matmuls(embedding, n, &mut [(&w.key, &mut key), (&w.value, &mut value)])?;
                let input: NgramMixInput<'_, B> = NgramMixInput {
                    n,
                    shape,
                    key: &key,
                    value: &value,
                    key_norm: &w.key_norm,
                    query_norm: &w.query_norm,
                    conv_norm: &w.conv_norm,
                    conv: &w.conv,
                };
                b.ngram_mix(input, history, &mut residual)?;
                if let (Some(u), Some((history, hidden))) = (undo.as_mut(), before) {
                    u.ngram = Some((history, key, value, hidden));
                }
            }
            // The next layer's mix is normalized while this layer's output is
            // added, unless an n-gram embedding changes the residual between.
            let next_norm: Option<&B::Tensor> =
                m.layers.get(i + 1).filter(|l| l.ngram.is_none()).map(|l| &l.mixer_hyper.norm);
            match undo.as_mut() {
                Some(u) => {
                    let mut saved = None;
                    normed = m.layer(
                        layer,
                        i,
                        &mut residual,
                        n,
                        self.length,
                        state,
                        Some(&mut saved),
                        normed.take(),
                        next_norm,
                    )?;
                    u.delta_nets.push(saved);
                }
                None => {
                    normed = m.layer(layer, i, &mut residual, n, self.length, state, None, normed.take(), next_norm)?
                }
            }
        }
        // The prediction block learns these tokens, each with the residual
        // of the position before it.
        if let Some(mtp) = self.mtp.as_mut().filter(|_| self.drafting) {
            let wide: usize = c.residual_width();
            let mut h: B::Tensor = b.output(n * wide)?;
            b.copy_columns(&mtp.previous, wide, 0, &mut h, n * wide, 0, 1, wide)?;
            if n > 1 {
                b.copy_columns(&residual, n * wide, 0, &mut h, n * wide, wide, 1, (n - 1) * wide)?;
            }
            let w = m.mtp.as_ref().expect("a prediction block has weights");
            let pairs = m.mtp_input(w, &h, &embedded, n)?;
            m.follow_mtp(w, &pairs, n, self.length, &mut mtp.state)?;
            mtp.previous = b.slice(&residual, (n - 1) * wide, wide)?;
        }
        self.length += n;
        let keep: usize = c.ngram.as_ref().map(|(_, g)| g.hash.ngram - 1).unwrap_or(0);
        self.recent.extend_from_slice(tokens);
        let drop: usize = self.recent.len().saturating_sub(keep);
        self.recent.drain(..drop);
        let rows = output.count(n);
        if rows == 0 {
            b.finish_pass()?;
            return Ok(Vec::new());
        }
        let first = n - rows;
        let last = if first == 0 {
            residual
        } else {
            b.slice(&residual, first * c.residual_width(), rows * c.residual_width())?
        };
        let (final_norm, _) = m.hyper_mix(&m.head_hyper, &last, rows)?;
        if self.drafting
            && self.mtp.is_some()
            && let Some(u) = undo.as_mut()
        {
            debug_assert_eq!(rows, n);
            u.residual = Some(last);
        }
        let mut logits: B::Tensor = b.output(rows * c.vocabulary)?;
        b.matmuls(&final_norm, rows, &mut [(&m.output, &mut logits)])?;
        let logits = output.finish(b, logits, c.vocabulary)?;
        self.undo = undo;
        Ok(logits)
    }

    /// Keep the first `kept` tokens of the last tentative pass (see [`Undo`]).
    fn undo(&mut self, kept: usize) -> Result<(), EngineError> {
        let Some(u) = self.undo.take() else {
            return Err(EngineError::Invalid("no tentative pass to rewind".into()));
        };
        let n: usize = u.tokens.len();
        if kept == 0 || kept > n {
            return Err(EngineError::Invalid(format!("cannot keep {kept} of {n} tokens")));
        }
        if kept == n {
            return Ok(());
        }
        let m: Arc<Qwen4ExpModel<B>> = Arc::clone(&self.model);
        let (c, b): (&Qwen4ExpConfig, &B) = (&m.config, &m.backend);
        let end: usize = u.start + kept;
        let first_rows = |t: &B::Tensor, width: usize| b.slice(t, 0, kept * width);
        for ((layer, state), saved) in m.layers.iter().zip(self.states.iter_mut()).zip(u.delta_nets) {
            match (state, saved, &layer.mixer) {
                (LayerState::DeltaNet(r), Some(saved), Mixer::DeltaNet(w)) => w.restore(b, r, saved, kept)?,
                (LayerState::Attention { cache, indexer }, None, Mixer::Attention(w)) => {
                    Qwen4ExpModel::truncate_attention(b, w, cache, indexer.as_mut(), end)?;
                }
                _ => return Err(EngineError::Invalid("a layer's saved state does not match it".into())),
            }
        }
        if let (Some((history, key, value, hidden)), Some(own), Some(shape), Some(w)) =
            (u.ngram, self.ngram_history.as_mut(), m.ngram_shape(), m.layers.iter().find_map(|l| l.ngram.as_ref()))
        {
            *own = history;
            let input: NgramMixInput<'_, B> = NgramMixInput {
                n: kept,
                shape,
                key: &first_rows(&key, c.residual_width())?,
                value: &first_rows(&value, c.hidden)?,
                key_norm: &w.key_norm,
                query_norm: &w.query_norm,
                conv_norm: &w.conv_norm,
                conv: &w.conv,
            };
            let mut scratch: B::Tensor = first_rows(&hidden, c.residual_width())?;
            b.ngram_mix(input, own, &mut scratch)?;
        }
        if let Some(mtp) = self.mtp.as_mut().filter(|_| self.drafting) {
            let (LayerState::Attention { cache, indexer }, Some(Mixer::Attention(w)), Some(residual)) =
                (&mut mtp.state, m.mtp.as_ref().map(|p| &p.layer.mixer), u.residual)
            else {
                return Err(EngineError::Invalid("the prediction block cannot rewind".into()));
            };
            Qwen4ExpModel::truncate_attention(b, w, cache, indexer.as_mut(), end)?;
            let wide: usize = c.residual_width();
            mtp.previous = b.slice(&residual, (kept - 1) * wide, wide)?;
        }
        self.length = end;
        let keep: usize = c.ngram.as_ref().map(|(_, g)| g.hash.ngram - 1).unwrap_or(0);
        self.recent = u.recent;
        self.recent.extend_from_slice(&u.tokens[..kept]);
        let drop: usize = self.recent.len().saturating_sub(keep);
        self.recent.drain(..drop);
        Ok(())
    }
}
