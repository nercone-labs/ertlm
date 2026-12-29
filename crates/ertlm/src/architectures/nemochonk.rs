//! Text inference for the NemoChonk Preview trunk in llama.cpp's `nemochonk` GGUF layout.
//! The converter folds the wide-residual coefficients and groups GDP projections by update.

mod attention;
mod gdp;
mod moe;

use std::sync::Arc;

use ertlm_compute::{Activation, Backend, ExpertMatrices, Matrix, PagedKV, PagedKeys, RecurrentState, Tensor, Weight};
use ertlm_gguf::{GGUFTensorInfo, GGUFValue};

use self::attention::{Attention, AttentionConfig};
use self::gdp::{DeltaProduct, DeltaProductConfig};
use self::moe::{Shortcut, ShortcutConfig};
use crate::errors::EngineError;
use crate::model::{LogitRows, Model, ModelInfo, Sequence};
use crate::weights::Weights;

/// Canonical GGUF architecture identifier.
pub const ARCHITECTURE: &str = "nemochonk";

/// The NemoChonk Preview text model.
pub struct NemoChonkModel {
    info: ModelInfo,
    backend: Arc<Backend>,
    hidden: usize,
    eps: f32,
    layers: Vec<Layer>,
    embedding: Matrix,
    output_read: StreamRead,
    output: Linear,
}

struct Config {
    hidden: usize,
    context: usize,
    eps: f32,
    attention: AttentionConfig,
    gdp: DeltaProductConfig,
    shortcut: ShortcutConfig,
    layers: Vec<LayerConfig>,
    /// Draft blocks after the layers (0 or 1).
    draft: usize,
}

struct LayerConfig {
    recurrent: bool,
    dense: usize,
    expert: usize,
}

struct Layer {
    mixer_read: StreamRead,
    mixer_post: StreamPost,
    mixer: Mixer,
    feed_forward: Option<FeedForward>,
}

enum Mixer {
    DeltaProduct(Box<DeltaProduct>),
    Attention(Box<Attention>),
}

enum MixerState {
    DeltaProduct(RecurrentState),
    Attention(Box<AttentionState>),
}

/// The keys and values of an attention layer, and the keys of its indexer.
struct AttentionState {
    rows: PagedKV,
    index: PagedKeys,
}

struct FeedForward {
    read: StreamRead,
    post: StreamPost,
    block: FeedForwardBlock,
}

enum FeedForwardBlock {
    Dense(Box<DenseBlock>),
    Shortcut(Box<Shortcut>),
}

struct StreamRead {
    coeffs: Vec<f32>,
    norm: Tensor,
}

struct StreamPost {
    update: Vec<f32>,
    mix: Vec<f32>,
}

struct Linear {
    rows: usize,
    weight: Weight,
}

struct DenseBlock {
    up: Linear,
    down: Linear,
}

struct NemoChonkSequence {
    model: Arc<NemoChonkModel>,
    mixer: Vec<MixerState>,
    length: usize,
    capacity: usize,
    failed: bool,
}

impl Config {
    const STREAMS: usize = 3;

    fn load(w: &Weights) -> Result<Config, EngineError> {
        let blocks: usize = Self::dimension(w, "block_count", 256)?;
        // A text GGUF can carry one additional speculative draft block. The
        // trunk has exactly the same weights and outputs when run without it.
        let draft: usize = match w.get("nextn_predict_layers") {
            Some(_) => w.usize("nextn_predict_layers")?,
            None => 0,
        };
        if draft > 1 || draft >= blocks {
            return Err(EngineError::Unsupported("NemoChonk draft block layout".into()));
        }

        let hidden: usize = Self::dimension(w, "embedding_length", 16_384)?;
        let context: usize = Self::dimension(w, "context_length", 1_048_576)?;
        let eps: f32 = Self::positive_float(w, "attention.layer_norm_rms_epsilon")?;
        if w.usize("hyper_connection.count")? != Self::STREAMS {
            return Err(EngineError::Unsupported("NemoChonk requires three residual streams".into()));
        }
        let attention: AttentionConfig = AttentionConfig::load(w)?;
        let gdp: DeltaProductConfig = DeltaProductConfig::load(w)?;
        let shortcut: ShortcutConfig = ShortcutConfig::load(w)?;

        let kv: Vec<usize> = Self::per_block(w, "attention.head_count_kv", blocks, 1)?;
        let dense: Vec<usize> = Self::per_block(w, "feed_forward_length", blocks, 65_536)?;
        let expert: Vec<usize> = Self::per_block(w, "expert_feed_forward_length", blocks, 65_536)?;
        let mut layers: Vec<LayerConfig> = Vec::with_capacity(blocks - draft);
        for i in 0..blocks - draft {
            if dense[i] != 0 && expert[i] != 0 {
                return Err(EngineError::Invalid(format!("NemoChonk block {i} has both dense and expert FFNs")));
            }
            layers.push(LayerConfig { recurrent: kv[i] == 0, dense: dense[i], expert: expert[i] });
        }
        Ok(Config { hidden, context, eps, attention, gdp, shortcut, layers, draft })
    }

    fn dimension(w: &Weights, key: &str, limit: usize) -> Result<usize, EngineError> {
        let value: usize = w.usize(key)?;
        if value == 0 || value > limit {
            return Err(EngineError::Invalid(format!("nemochonk.{key} is outside 1..={limit}")));
        }
        Ok(value)
    }

    fn per_block(w: &Weights, key: &str, count: usize, limit: usize) -> Result<Vec<usize>, EngineError> {
        let values: Vec<usize> = if matches!(w.get(key), Some(GGUFValue::Array(_))) {
            let values: Vec<u64> = w.unsigneds(key)?;
            if values.len() != count || values.iter().any(|&value| value > limit as u64) {
                return Err(EngineError::Invalid(format!("invalid nemochonk.{key} for {count} blocks")));
            }
            values.into_iter().map(|value| value as usize).collect()
        } else {
            let value: usize = w.usize(key)?;
            if value > limit {
                return Err(EngineError::Invalid(format!("nemochonk.{key} exceeds {limit}")));
            }
            vec![value; count]
        };
        Ok(values)
    }

    fn positive_float(w: &Weights, key: &str) -> Result<f32, EngineError> {
        let value: f32 = w.f64(key)? as f32;
        if !value.is_finite() || value <= 0.0 {
            return Err(EngineError::Invalid(format!("nemochonk.{key} must be positive and finite")));
        }
        Ok(value)
    }
}

impl Linear {
    fn load(w: &Weights, backend: &Backend, name: &str, columns: usize, rows: usize) -> Result<Linear, EngineError> {
        let matrix: Matrix = w.matrix(name, columns, rows)?;
        Ok(Linear { rows, weight: backend.weight(&matrix)? })
    }

    fn project(&self, backend: &Backend, input: &Tensor, n: usize) -> Result<Tensor, EngineError> {
        Self::project_many(backend, input, n, [self]).map(|[out]| out)
    }

    fn project_many<const N: usize>(
        backend: &Backend,
        input: &Tensor,
        n: usize,
        projections: [&Linear; N],
    ) -> Result<[Tensor; N], EngineError> {
        let mut outputs: Vec<Tensor> =
            projections.iter().map(|p| backend.output(n * p.rows)).collect::<Result<_, _>>()?;
        let mut products: Vec<(&Weight, &mut Tensor)> =
            projections.iter().zip(&mut outputs).map(|(p, out)| (&p.weight, out)).collect();
        backend.matmuls(input, n, &mut products)?;
        outputs.try_into().map_err(|_| EngineError::Invalid("NemoChonk projection count".into()))
    }
}

impl DenseBlock {
    fn load(
        w: &Weights,
        backend: &Backend,
        path: &str,
        suffix: &str,
        hidden: usize,
        width: usize,
    ) -> Result<DenseBlock, EngineError> {
        Ok(DenseBlock {
            up: Linear::load(w, backend, &format!("{path}.ffn_up{suffix}.weight"), hidden, width)?,
            down: Linear::load(w, backend, &format!("{path}.ffn_down{suffix}.weight"), width, hidden)?,
        })
    }

    fn run(&self, backend: &Backend, x: &Tensor, n: usize) -> Result<Tensor, EngineError> {
        let mut up: Tensor = self.up.project(backend, x, n)?;
        backend.activate(&mut up, 1.0, Activation::ClampedSquare)?;
        self.down.project(backend, &up, n)
    }
}

impl StreamRead {
    fn load(w: &Weights, b: &Backend, read: &str, norm: &str, hidden: usize) -> Result<StreamRead, EngineError> {
        Ok(StreamRead { coeffs: w.vector(read, &[Config::STREAMS])?, norm: b.tensor(&w.vector(norm, &[hidden])?)? })
    }

    fn run(&self, b: &Backend, residual: &Tensor, n: usize, eps: f32) -> Result<Tensor, EngineError> {
        let mut mixed: Tensor = b.output(n * self.norm.len())?;
        b.stream_mix(residual, &b.tensor(&self.coeffs.repeat(n))?, n, Config::STREAMS, &mut mixed)?;
        let mut output: Tensor = b.output(mixed.len())?;
        b.rms_norm(&mixed, &self.norm, eps, &mut output)?;
        Ok(output)
    }
}

impl StreamPost {
    fn load(w: &Weights, path: &str) -> Result<StreamPost, EngineError> {
        Ok(StreamPost {
            update: w.vector(&format!("{path}_write.weight"), &[Config::STREAMS])?,
            mix: w.vector(&format!("{path}_mix.weight"), &[Config::STREAMS, Config::STREAMS])?,
        })
    }

    fn run(&self, b: &Backend, residual: &mut Tensor, block: &Tensor, n: usize) -> Result<(), EngineError> {
        let (post, mix) = (b.tensor(&self.update.repeat(n))?, b.tensor(&self.mix.repeat(n))?);
        let mut next: Tensor = b.output(residual.len())?;
        b.stream_post(block, residual, &post, &mix, n, Config::STREAMS, &mut next)?;
        *residual = next;
        Ok(())
    }
}

impl NemoChonkModel {
    /// Load the model's text trunk. An embedded draft, if present, is skipped.
    pub fn load(weights: &Weights, backend: Arc<Backend>) -> Result<NemoChonkModel, EngineError> {
        if weights.architecture() != ARCHITECTURE {
            return Err(EngineError::Unsupported(format!("expected the {} architecture", ARCHITECTURE)));
        }
        let c: Config = Config::load(weights)?;
        let h: usize = c.hidden;
        let w: &Weights = weights;
        let b: &Backend = &backend;
        let info: &GGUFTensorInfo = w
            .split()
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Invalid("missing token_embd.weight".into()))?
            .info;
        let vocab: usize = usize::try_from(info.rows())
            .ok()
            .filter(|&rows| rows > 0 && rows <= 262_144)
            .ok_or_else(|| EngineError::Invalid("invalid NemoChonk vocabulary size".into()))?;
        // The rows are a key and a value each; every position has an index key.
        let attention: usize = c.layers.iter().filter(|layer| !layer.recurrent).count();
        b.plan_kv_cache(&vec![c.attention.dim(); attention], c.context)?;
        b.plan_indexer_cache(&vec![(c.attention.index_dim(), 1); attention], c.context)?;
        let embedding: Matrix = w.matrix("token_embd.weight", h, vocab)?;
        let output: Linear = Linear::load(w, b, "output.weight", h, vocab)?;
        let output_read: StreamRead = StreamRead::load(w, b, "hc_head_read.weight", "output_norm.weight", h)?;
        let mut layers: Vec<Layer> = Vec::with_capacity(c.layers.len());
        let mut experts: Vec<Vec<ExpertMatrices>> = Vec::new();
        for (i, shape) in c.layers.iter().enumerate() {
            let path: String = format!("blk.{i}");
            let mixer_read: StreamRead =
                StreamRead::load(w, b, &format!("{path}.hc_attn_read.weight"), &format!("{path}.attn_norm.weight"), h)?;
            let mixer_post: StreamPost = StreamPost::load(w, &format!("{path}.hc_attn"))?;
            let mixer: Mixer = if shape.recurrent {
                Mixer::DeltaProduct(Box::new(DeltaProduct::load(w, b, &path, h, c.gdp.shape(c.eps))?))
            } else {
                Mixer::Attention(Box::new(Attention::load(w, b, &path, h, c.attention)?))
            };
            let block: Option<FeedForwardBlock> = if shape.dense != 0 {
                Some(FeedForwardBlock::Dense(Box::new(DenseBlock::load(w, b, &path, "", h, shape.dense)?)))
            } else if shape.expert != 0 {
                let (shortcut, matrices) = Shortcut::load(w, b, &path, h, shape.expert, &c.shortcut)?;
                experts.push(matrices);
                Some(FeedForwardBlock::Shortcut(Box::new(shortcut)))
            } else {
                None
            };
            let feed_forward: Option<FeedForward> = match block {
                Some(block) => Some(FeedForward {
                    read: StreamRead::load(
                        w,
                        b,
                        &format!("{path}.hc_ffn_read.weight"),
                        &format!("{path}.ffn_norm.weight"),
                        h,
                    )?,
                    post: StreamPost::load(w, &format!("{path}.hc_ffn"))?,
                    block,
                }),
                None => None,
            };
            layers.push(Layer { mixer_read, mixer_post, mixer, feed_forward });
        }
        let shortcuts = layers.iter_mut().filter_map(|layer| match &mut layer.feed_forward.as_mut()?.block {
            FeedForwardBlock::Shortcut(shortcut) => Some(shortcut),
            FeedForwardBlock::Dense(_) => None,
        });
        for (shortcut, placed) in shortcuts.zip(b.experts(experts)?) {
            shortcut.experts = Some(placed);
        }
        w.check_unread(c.layers.len()..c.layers.len() + c.draft, |_, _| false)?;
        let info: ModelInfo = ModelInfo {
            architecture: ARCHITECTURE.to_string(),
            name: w.split().get("general.name").and_then(GGUFValue::as_str).map(str::to_string),
            context_length: c.context,
            vocabulary_size: vocab,
            tensor_bytes: w.split().tensor_bytes(),
        };
        Ok(NemoChonkModel { info, backend, hidden: h, eps: c.eps, layers, embedding, output_read, output })
    }
}

impl Model for NemoChonkModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        if capacity == 0 || capacity > self.info.context_length {
            return Err(EngineError::Request(format!(
                "NemoChonk sequence capacity {capacity} is outside the model context"
            )));
        }
        let b: &Backend = &self.backend;
        let mixer: Vec<MixerState> = self
            .layers
            .iter()
            .map(|layer| -> Result<MixerState, EngineError> {
                Ok(match &layer.mixer {
                    Mixer::DeltaProduct(gdp) => MixerState::DeltaProduct(b.recurrent_state(&gdp.shape)?),
                    Mixer::Attention(attention) => MixerState::Attention(Box::new(AttentionState {
                        rows: b.kv_cache(attention.c.dim())?,
                        index: b.key_cache(attention.c.index_dim())?,
                    })),
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Box::new(NemoChonkSequence { model: self, mixer, length: 0, capacity, failed: false }))
    }
}

impl NemoChonkSequence {
    fn run(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<Vec<f32>>, EngineError> {
        let m: &NemoChonkModel = &self.model;
        let b: &Backend = &m.backend;
        let n: usize = tokens.len();
        let h: usize = m.hidden;
        let mut residual: Tensor = b.embeddings(&m.embedding, tokens, Config::STREAMS)?;

        for (layer, cache) in m.layers.iter().zip(&mut self.mixer) {
            let shortcut: Option<Tensor> = match layer.feed_forward.as_ref().map(|f| &f.block) {
                Some(FeedForwardBlock::Shortcut(experts)) => Some(experts.read.run(b, &residual, n, m.eps)?),
                _ => None,
            };
            let input: Tensor = layer.mixer_read.run(b, &residual, n, m.eps)?;
            let update: Tensor = match (&layer.mixer, cache) {
                (Mixer::DeltaProduct(gdp), MixerState::DeltaProduct(state)) => gdp.run(b, &input, n, state)?,
                (Mixer::Attention(attn), MixerState::Attention(state)) => {
                    attn.run(b, &input, n, self.length, &mut state.rows, &mut state.index)?
                }
                _ => return Err(EngineError::Invalid("NemoChonk mixer state mismatch".into())),
            };
            layer.mixer_post.run(b, &mut residual, &update, n)?;
            if let Some(ffn) = &layer.feed_forward {
                let input: Tensor = ffn.read.run(b, &residual, n, m.eps)?;
                let update: Tensor = match (&ffn.block, shortcut) {
                    (FeedForwardBlock::Dense(mlp), _) => mlp.run(b, &input, n)?,
                    (FeedForwardBlock::Shortcut(experts), Some(shortcut)) => {
                        experts.run(b, &input, &shortcut, n, m.eps)?
                    }
                    _ => return Err(EngineError::Invalid("NemoChonk MoE shortcut missing".into())),
                };
                ffn.post.run(b, &mut residual, &update, n)?;
            }
        }

        let rows = output.count(n);
        if rows == 0 {
            b.finish_pass()?;
            return Ok(Vec::new());
        }
        let row: usize = Config::STREAMS * h;
        let last: Tensor = b.slice(&residual, (n - rows) * row, rows * row)?;
        let logits: Tensor = m.output.project(b, &m.output_read.run(b, &last, rows, m.eps)?, rows)?;
        output.finish(b, logits, m.info.vocabulary_size)
    }

    fn consume(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<Vec<f32>>, EngineError> {
        if self.failed {
            return Err(EngineError::Invalid("NemoChonk sequence failed part-way through inference".into()));
        }
        if tokens.is_empty() || tokens.len() > self.capacity - self.length {
            return Err(EngineError::Request("NemoChonk token batch is empty or exceeds sequence capacity".into()));
        }
        if tokens.iter().any(|&token| token as usize >= self.model.info.vocabulary_size) {
            return Err(EngineError::Request("token outside the NemoChonk vocabulary".into()));
        }
        let result: Result<Vec<Vec<f32>>, EngineError> = self.run(tokens, output);
        if result.is_ok() {
            self.length += tokens.len();
        } else {
            self.failed = true;
        }
        result
    }
}

impl Sequence for NemoChonkSequence {
    fn len(&self) -> usize {
        self.length
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn advance(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        self.consume(tokens, LogitRows::Skip).map(drop)
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        Ok(self.consume(tokens, LogitRows::Last)?.remove(0))
    }

    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, EngineError> {
        self.consume(tokens, LogitRows::All)
    }

    fn snapshot(&self) -> Result<Box<dyn Sequence>, EngineError> {
        if self.failed {
            return Err(EngineError::Invalid("cannot snapshot a failed NemoChonk sequence".into()));
        }
        let b: &Backend = &self.model.backend;
        let mixer: Vec<MixerState> = self
            .mixer
            .iter()
            .map(|state| -> Result<MixerState, EngineError> {
                Ok(match state {
                    MixerState::DeltaProduct(state) => MixerState::DeltaProduct(b.park_recurrent_state(state)?),
                    MixerState::Attention(state) => {
                        let AttentionState { rows, index } = &**state;
                        MixerState::Attention(Box::new(AttentionState { rows: rows.fork(), index: index.fork() }))
                    }
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Box::new(NemoChonkSequence {
            model: Arc::clone(&self.model),
            mixer,
            length: self.length,
            capacity: self.capacity,
            failed: false,
        }))
    }
}
