//! Text inference for the NemoChonk Preview trunk in llama.cpp's `nemochonk` GGUF layout.
//! The converter folds the wide-residual coefficients and groups GDP projections by update.
//! Dense projections use the selected backend. GDP, the DSA indexer and routed experts run on the host.

mod attention;
mod gdp;
mod moe;

use std::sync::Arc;

use ertlm_gguf::{GGUFTensorInfo, GGUFValue};

use self::attention::{Attention, AttentionConfig, AttentionState};
use self::gdp::{DeltaProduct, DeltaProductConfig, DeltaProductState};
use self::moe::{Shortcut, ShortcutConfig};
use crate::backend::Backend;
use crate::errors::EngineError;
use crate::kernels::Ops;
use crate::model::{LogitRows, Model, ModelInfo, Sequence};
use crate::weights::{Matrix, Weights};

/// Canonical GGUF architecture identifier.
pub const ARCHITECTURE: &str = "nemochonk";

/// The NemoChonk Preview text model.
pub struct NemoChonkModel<B: Backend> {
    info: ModelInfo,
    backend: Arc<B>,
    hidden: usize,
    eps: f32,
    layers: Vec<Layer<B>>,
    embedding: Matrix,
    output_read: StreamRead,
    output: Linear<B>,
}

struct Config {
    hidden: usize,
    context: usize,
    eps: f32,
    attention: AttentionConfig,
    gdp: DeltaProductConfig,
    shortcut: ShortcutConfig,
    layers: Vec<LayerConfig>,
}

struct LayerConfig {
    recurrent: bool,
    dense: usize,
    expert: usize,
}

struct Layer<B: Backend> {
    mixer_read: StreamRead,
    mixer_post: StreamPost,
    mixer: Mixer<B>,
    feed_forward: Option<FeedForward<B>>,
}

enum Mixer<B: Backend> {
    DeltaProduct(Box<DeltaProduct<B>>),
    Attention(Box<Attention<B>>),
}

#[derive(Clone)]
enum MixerState {
    DeltaProduct(DeltaProductState),
    Attention(AttentionState),
}

struct FeedForward<B: Backend> {
    read: StreamRead,
    post: StreamPost,
    block: FeedForwardBlock<B>,
}

enum FeedForwardBlock<B: Backend> {
    Dense(DenseBlock<B>),
    Shortcut(Box<Shortcut<B>>),
}

struct StreamRead {
    coeffs: Vec<f32>,
    norm: Vec<f32>,
}

struct StreamPost {
    update: Vec<f32>,
    mix: Vec<f32>,
}

struct Linear<B: Backend> {
    rows: usize,
    weight: B::Weight,
}

struct DenseBlock<B: Backend> {
    up: Linear<B>,
    down: Linear<B>,
}

struct NemoChonkSequence<B: Backend> {
    model: Arc<NemoChonkModel<B>>,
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
        Ok(Config { hidden, context, eps, attention, gdp, shortcut, layers })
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

impl<B: Backend> Linear<B> {
    fn load(w: &Weights, backend: &B, name: &str, columns: usize, rows: usize) -> Result<Linear<B>, EngineError> {
        let matrix: Matrix = w.matrix(name, columns, rows)?;
        Ok(Linear { rows, weight: backend.weight(&matrix)? })
    }

    fn project(&self, backend: &B, input: &[f32], n: usize) -> Result<Vec<f32>, EngineError> {
        let input: B::Tensor = backend.tensor(input)?;
        Self::project_many(backend, &input, n, [self]).map(|[out]| out)
    }

    fn project_many<const N: usize>(
        backend: &B,
        input: &B::Tensor,
        n: usize,
        projections: [&Linear<B>; N],
    ) -> Result<[Vec<f32>; N], EngineError> {
        let mut outputs: Vec<B::Tensor> =
            projections.iter().map(|p| backend.output(n * p.rows)).collect::<Result<_, _>>()?;
        let mut products: Vec<(&B::Weight, &mut B::Tensor)> =
            projections.iter().zip(&mut outputs).map(|(p, out)| (&p.weight, out)).collect();
        backend.matmuls(input, n, &mut products)?;
        let result: Vec<Vec<f32>> = outputs.iter().map(|out| backend.read(out)).collect::<Result<_, _>>()?;
        result.try_into().map_err(|_| EngineError::Invalid("NemoChonk projection count".into()))
    }
}

impl<B: Backend> DenseBlock<B> {
    fn load(
        w: &Weights,
        backend: &B,
        path: &str,
        suffix: &str,
        hidden: usize,
        width: usize,
    ) -> Result<DenseBlock<B>, EngineError> {
        Ok(DenseBlock {
            up: Linear::load(w, backend, &format!("{path}.ffn_up{suffix}.weight"), hidden, width)?,
            down: Linear::load(w, backend, &format!("{path}.ffn_down{suffix}.weight"), width, hidden)?,
        })
    }

    fn activate(values: &mut [f32]) {
        for value in values {
            let clamped: f32 = 16.0 * (*value / 16.0).tanh().max(0.0);
            *value = clamped * clamped;
        }
    }

    fn run(&self, backend: &B, x: &[f32], n: usize) -> Result<Vec<f32>, EngineError> {
        let mut up: Vec<f32> = self.up.project(backend, x, n)?;
        Self::activate(&mut up);
        self.down.project(backend, &up, n)
    }
}

impl StreamRead {
    fn load(w: &Weights, read: &str, norm: &str, hidden: usize) -> Result<StreamRead, EngineError> {
        Ok(StreamRead { coeffs: w.vector(read, &[Config::STREAMS])?, norm: w.vector(norm, &[hidden])? })
    }

    fn run(&self, residual: &[f32], eps: f32) -> Vec<f32> {
        let hidden: usize = self.norm.len();
        let n: usize = residual.len() / (Config::STREAMS * hidden);
        let mut output: Vec<f32> = vec![0.0; n * hidden];
        for (x, out) in residual.chunks_exact(Config::STREAMS * hidden).zip(output.chunks_exact_mut(hidden)) {
            for (stream, &coeff) in x.chunks_exact(hidden).zip(&self.coeffs) {
                Ops::axpy(out, coeff, stream);
            }
            Ops::rms_norm_in_place(out, &self.norm, eps);
        }
        output
    }
}

impl StreamPost {
    fn load(w: &Weights, path: &str) -> Result<StreamPost, EngineError> {
        Ok(StreamPost {
            update: w.vector(&format!("{path}_write.weight"), &[Config::STREAMS])?,
            mix: w.vector(&format!("{path}_mix.weight"), &[Config::STREAMS, Config::STREAMS])?,
        })
    }

    fn run(&self, residual: &mut [f32], block: &[f32], hidden: usize) {
        let mut old: Vec<f32> = vec![0.0; Config::STREAMS * hidden];
        for (row, update) in residual.chunks_exact_mut(old.len()).zip(block.chunks_exact(hidden)) {
            old.copy_from_slice(row);
            for (d, out) in row.chunks_exact_mut(hidden).enumerate() {
                for (value, &u) in out.iter_mut().zip(update) {
                    *value = self.update[d] * u;
                }
                let mix: &[f32] = &self.mix[d * Config::STREAMS..(d + 1) * Config::STREAMS];
                for (stream, &coeff) in old.chunks_exact(hidden).zip(mix) {
                    Ops::axpy(out, coeff, stream);
                }
            }
        }
    }
}

impl<B: Backend> NemoChonkModel<B> {
    /// Load the model's text trunk. An embedded draft, if present, is skipped.
    pub fn load(weights: &Weights, backend: Arc<B>) -> Result<NemoChonkModel<B>, EngineError> {
        if weights.architecture() != ARCHITECTURE {
            return Err(EngineError::Unsupported(format!("expected the {} architecture", ARCHITECTURE)));
        }
        let c: Config = Config::load(weights)?;
        let h: usize = c.hidden;
        let w: &Weights = weights;
        let b: &B = &backend;
        let info: &GGUFTensorInfo = w
            .split()
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Invalid("missing token_embd.weight".into()))?
            .info;
        let vocab: usize = usize::try_from(info.rows())
            .ok()
            .filter(|&rows| rows > 0 && rows <= 262_144)
            .ok_or_else(|| EngineError::Invalid("invalid NemoChonk vocabulary size".into()))?;
        let embedding: Matrix = w.matrix("token_embd.weight", h, vocab)?;
        let output: Linear<B> = Linear::load(w, b, "output.weight", h, vocab)?;
        let output_read: StreamRead = StreamRead::load(w, "hc_head_read.weight", "output_norm.weight", h)?;
        let mut layers: Vec<Layer<B>> = Vec::with_capacity(c.layers.len());
        for (i, shape) in c.layers.iter().enumerate() {
            let path: String = format!("blk.{i}");
            let mixer_read: StreamRead =
                StreamRead::load(w, &format!("{path}.hc_attn_read.weight"), &format!("{path}.attn_norm.weight"), h)?;
            let mixer_post: StreamPost = StreamPost::load(w, &format!("{path}.hc_attn"))?;
            let mixer: Mixer<B> = if shape.recurrent {
                Mixer::DeltaProduct(Box::new(DeltaProduct::load(w, b, &path, h, c.gdp)?))
            } else {
                Mixer::Attention(Box::new(Attention::load(w, b, &path, h, c.attention)?))
            };
            let block: Option<FeedForwardBlock<B>> = if shape.dense != 0 {
                Some(FeedForwardBlock::Dense(DenseBlock::load(w, b, &path, "", h, shape.dense)?))
            } else if shape.expert != 0 {
                Some(FeedForwardBlock::Shortcut(Box::new(Shortcut::load(w, b, &path, h, shape.expert, &c.shortcut)?)))
            } else {
                None
            };
            let feed_forward: Option<FeedForward<B>> = match block {
                Some(block) => Some(FeedForward {
                    read: StreamRead::load(
                        w,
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

impl<B: Backend> Model for NemoChonkModel<B> {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        if capacity == 0 || capacity > self.info.context_length {
            return Err(EngineError::Request(format!(
                "NemoChonk sequence capacity {capacity} is outside the model context"
            )));
        }
        let mixer: Vec<MixerState> = self
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::DeltaProduct(gdp) => MixerState::DeltaProduct(gdp.new_state()),
                Mixer::Attention(_) => MixerState::Attention(AttentionState::default()),
            })
            .collect();
        Ok(Box::new(NemoChonkSequence { model: self, mixer, length: 0, capacity, failed: false }))
    }
}

impl<B: Backend> NemoChonkSequence<B> {
    fn run(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<f32>, EngineError> {
        let m: &NemoChonkModel<B> = &self.model;
        let b: &B = &m.backend;
        let n: usize = tokens.len();
        let h: usize = m.hidden;
        let mut residual = crate::model::embeddings(b.host_kernels(), &m.embedding, tokens, Config::STREAMS)?;

        for (layer, cache) in m.layers.iter().zip(&mut self.mixer) {
            let shortcut: Option<Vec<f32>> = match layer.feed_forward.as_ref().map(|f| &f.block) {
                Some(FeedForwardBlock::Shortcut(experts)) => Some(experts.read.run(&residual, m.eps)),
                _ => None,
            };
            let input: Vec<f32> = layer.mixer_read.run(&residual, m.eps);
            let update: Vec<f32> = match (&layer.mixer, cache) {
                (Mixer::DeltaProduct(gdp), MixerState::DeltaProduct(state)) => gdp.run(b, &input, n, m.eps, state)?,
                (Mixer::Attention(attn), MixerState::Attention(state)) => attn.run(b, &input, n, self.length, state)?,
                _ => return Err(EngineError::Invalid("NemoChonk mixer state mismatch".into())),
            };
            layer.mixer_post.run(&mut residual, &update, h);
            if let Some(ffn) = &layer.feed_forward {
                let input: Vec<f32> = ffn.read.run(&residual, m.eps);
                let update: Vec<f32> = match (&ffn.block, shortcut) {
                    (FeedForwardBlock::Dense(mlp), _) => mlp.run(b, &input, n)?,
                    (FeedForwardBlock::Shortcut(experts), Some(shortcut)) => {
                        experts.run(b, &input, &shortcut, n, m.eps)?
                    }
                    _ => return Err(EngineError::Invalid("NemoChonk MoE shortcut missing".into())),
                };
                ffn.post.run(&mut residual, &update, h);
            }
        }

        let rows = output.count(n);
        if rows == 0 {
            b.finish_pass()?;
            return Ok(Vec::new());
        }
        let out_input: Vec<f32> = m.output_read.run(&residual[(n - rows) * Config::STREAMS * h..], m.eps);
        m.output.project(b, &out_input, rows)
    }

    fn consume(&mut self, tokens: &[u32], output: LogitRows<'_>) -> Result<Vec<f32>, EngineError> {
        if self.failed {
            return Err(EngineError::Invalid("NemoChonk sequence failed part-way through inference".into()));
        }
        if tokens.is_empty() || tokens.len() > self.capacity - self.length {
            return Err(EngineError::Request("NemoChonk token batch is empty or exceeds sequence capacity".into()));
        }
        if tokens.iter().any(|&token| token as usize >= self.model.info.vocabulary_size) {
            return Err(EngineError::Request("token outside the NemoChonk vocabulary".into()));
        }
        let result: Result<Vec<f32>, EngineError> = self.run(tokens, output);
        if result.is_ok() {
            self.length += tokens.len();
        } else {
            self.failed = true;
        }
        result
    }
}

impl<B: Backend> Sequence for NemoChonkSequence<B> {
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
        self.consume(tokens, LogitRows::Last)
    }

    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, EngineError> {
        let logits: Vec<f32> = self.consume(tokens, LogitRows::All)?;
        crate::model::logit_rows(logits, self.model.info.vocabulary_size)
    }

    fn snapshot(&self) -> Result<Box<dyn Sequence>, EngineError> {
        if self.failed {
            return Err(EngineError::Invalid("cannot snapshot a failed NemoChonk sequence".into()));
        }
        Ok(Box::new(NemoChonkSequence {
            model: Arc::clone(&self.model),
            mixer: self.mixer.clone(),
            length: self.length,
            capacity: self.capacity,
            failed: false,
        }))
    }
}
