//! `qwen35`: Qwen3.5 / Qwen3.6 / Qwen3.8 dense models.
//!
//! Each layer mixes tokens with either gated softmax attention or a Gated
//! DeltaNet (a linear-attention recurrence), then applies a SwiGLU
//! feed-forward block. The maths follows Hugging Face's
//! `modeling_qwen3_5.py`; the tensor layout is llama.cpp's GGUF conversion,
//! which differs from the Hugging Face checkpoint in two ways:
//!
//! - RMSNorm weights are stored with the `+1` of the zero-centred norm already
//!   added (the Gated DeltaNet output norm, which is not zero-centred, is
//!   stored as is), and `ssm_a` holds `-exp(A_log)`.
//! - The value heads of the Gated DeltaNet are reordered so that value head
//!   `h` reads query/key head `h % key_heads` (Hugging Face: `h / ratio`).

use std::sync::Arc;

use ertlm_compute::operands::{AttentionInput, AttentionShape, DeltaNetShape, GateActivation, HeadLayout};
use ertlm_compute::{Backend, ComputeError, Matrix, PagedKV, RecurrentState, Rope, Tensor, Weight, Yarn};

use super::delta::{DeltaNetWeights, DeltaUndo};
use crate::errors::EngineError;
use crate::model::{LogitRows, Model, ModelInfo, Sequence};
use crate::weights::Weights;

/// The shape of a `qwen35` model, read from GGUF metadata.
#[derive(Clone, Debug)]
pub struct Qwen35Config {
    /// Layers of the main model, and the blocks of the file with the
    /// multi-token-prediction layers after them.
    pub layers: usize,
    pub blocks: usize,
    pub hidden: usize,
    pub feed_forward: usize,
    pub vocabulary: usize,
    pub context_length: usize,
    pub eps: f32,
    /// Attention: query heads, key/value heads and their size.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dimensions: usize,
    pub rope_base: f64,
    /// The rope's scaling for contexts longer than trained, if any.
    pub yarn: Option<Yarn>,
    /// Gated DeltaNet: convolution width, query/key heads, value heads, and
    /// the key and value sizes of a head.
    pub conv_kernel: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Whether layer `i` is a Gated DeltaNet layer (else attention).
    pub recurrent: Vec<bool>,
}

struct AttentionWeights {
    /// Per head: the query, then the output gate (`2 * head_dim` rows).
    query_gate: Weight,
    key: Weight,
    value: Weight,
    output: Weight,
    query_norm: Tensor,
    key_norm: Tensor,
}

enum Mixer {
    Attention(Box<AttentionWeights>),
    DeltaNet(Box<DeltaNetWeights>),
}

struct Layer {
    input_norm: Tensor,
    mixer: Mixer,
    post_norm: Tensor,
    ffn_gate: Weight,
    ffn_up: Weight,
    ffn_down: Weight,
}

/// A loaded `qwen35` model on a backend.
pub struct Qwen35Model {
    config: Qwen35Config,
    info: ModelInfo,
    backend: Arc<Backend>,
    /// The embedding table stays in the model file: a forward pass decodes
    /// only the rows of its tokens.
    embedding: Matrix,
    layers: Vec<Layer>,
    output_norm: Tensor,
    output: Weight,
    rope: Rope,
}

enum LayerState {
    Attention(PagedKV),
    DeltaNet(RecurrentState),
}

struct Undo {
    start: usize,
    layers: Vec<Option<DeltaUndo>>,
}

/// One token sequence run through a [`Qwen35Model`].
pub struct Qwen35Sequence {
    model: Arc<Qwen35Model>,
    states: Vec<LayerState>,
    length: usize,
    capacity: usize,
    /// Set when a forward pass failed part-way: some layers' states then
    /// hold tokens the others do not, and the sequence cannot continue.
    broken: bool,
    /// Whether the running forward pass has begun changing states.
    states_touched: bool,
    undo: Option<Undo>,
}

impl Qwen35Config {
    pub const ARCHITECTURE: &'static str = "qwen35";

    pub fn from_weights(w: &Weights) -> Result<Qwen35Config, EngineError> {
        if w.architecture() != Qwen35Config::ARCHITECTURE {
            return Err(EngineError::Unsupported(format!("architecture {} is not qwen35", w.architecture())));
        }
        let blocks: usize = w.usize("block_count")?;
        let predict: usize = match w.get("nextn_predict_layers") {
            Some(_) => w.usize("nextn_predict_layers")?,
            None => 0,
        };
        let layers: usize = blocks
            .checked_sub(predict)
            .filter(|l| *l > 0)
            .ok_or_else(|| EngineError::Invalid(format!("{predict} prediction layers of {blocks} blocks")))?;
        // Before anything is sized by it.
        if layers > Qwen35Config::MAX_DIMENSION {
            return Err(EngineError::Invalid(format!("layers = {layers} is out of range")));
        }
        let recurrent: Vec<bool> = match w.integers("attention.recurrent_layers") {
            Some(list) if list.len() >= layers => list[..layers].iter().map(|v| *v != 0).collect(),
            Some(list) => return Err(EngineError::Invalid(format!("recurrent_layers has {} entries", list.len()))),
            // Present, but not a list of integers: not a key to guess past.
            None if w.get("attention.recurrent_layers").is_some() => {
                return Err(EngineError::Invalid("attention.recurrent_layers is not a list of integers".into()));
            }
            None => {
                let interval: usize = w.usize("full_attention_interval")?;
                if interval == 0 {
                    return Err(EngineError::Invalid("full_attention_interval is 0".into()));
                }
                (0..layers).map(|i| (i + 1) % interval != 0).collect()
            }
        };
        let heads: usize = w.usize("attention.head_count")?;
        let kv_heads: usize = w.usize("attention.head_count_kv")?;
        let head_dim: usize = w.usize("attention.key_length")?;
        if w.usize("attention.value_length")? != head_dim {
            return Err(EngineError::Unsupported("attention value size differs from key size".into()));
        }
        let key_heads: usize = w.usize("ssm.group_count")?;
        let value_heads: usize = w.usize("ssm.time_step_rank")?;
        let inner: usize = w.usize("ssm.inner_size")?;
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(EngineError::Invalid(format!("{heads} heads over {kv_heads} key/value heads")));
        }
        if key_heads == 0
            || value_heads == 0
            || !value_heads.is_multiple_of(key_heads)
            || !inner.is_multiple_of(value_heads)
        {
            return Err(EngineError::Invalid(format!(
                "Gated DeltaNet with {key_heads} key heads, {value_heads} value heads, inner size {inner}"
            )));
        }
        let rope_dimensions: usize = w.usize("rope.dimension_count")?;
        if rope_dimensions > head_dim || !rope_dimensions.is_multiple_of(2) {
            return Err(EngineError::Invalid(format!("rope over {rope_dimensions} of {head_dim} dimensions")));
        }
        let embedding: &ertlm_gguf::GGUFTensorInfo = w
            .split()
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Invalid("missing token_embd.weight".into()))?
            .info;
        let config: Qwen35Config = Qwen35Config {
            layers,
            blocks,
            hidden: w.usize("embedding_length")?,
            feed_forward: w.usize("feed_forward_length")?,
            vocabulary: embedding.rows() as usize,
            context_length: w.usize("context_length")?,
            eps: w.positive("attention.layer_norm_rms_epsilon", true)? as f32,
            heads,
            kv_heads,
            head_dim,
            rope_dimensions,
            rope_base: w.positive("rope.freq_base", false)?,
            yarn: w.yarn()?,
            conv_kernel: w.usize("ssm.conv_kernel")?,
            key_heads,
            value_heads,
            key_dim: w.usize("ssm.state_size")?,
            value_dim: inner / value_heads,
            recurrent,
        };
        config.check_sizes()?;
        Ok(config)
    }

    /// The largest size of one dimension a model file may declare. Real models
    /// are far below it; the bound keeps every product of sizes from
    /// overflowing, whatever a (possibly malicious) file says.
    pub const MAX_DIMENSION: usize = 1 << 20;

    fn check_sizes(&self) -> Result<(), EngineError> {
        let sizes: [(&str, usize); 13] = [
            ("layers", self.layers),
            ("hidden", self.hidden),
            ("feed_forward", self.feed_forward),
            ("vocabulary", self.vocabulary),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("conv_kernel", self.conv_kernel),
            ("key_heads", self.key_heads),
            ("value_heads", self.value_heads),
            ("key_dim", self.key_dim),
            ("value_dim", self.value_dim),
            ("rope_dimensions", self.rope_dimensions),
        ];
        for (name, size) in sizes {
            if size == 0 && name != "rope_dimensions" || size > Qwen35Config::MAX_DIMENSION {
                return Err(EngineError::Invalid(format!("{name} = {size} is out of range")));
            }
        }
        Ok(self.delta_net_shape().check().map_err(ComputeError::from)?)
    }

    fn delta_net_shape(&self) -> DeltaNetShape {
        DeltaNetShape {
            updates: 1,
            decay_min: None,
            key_heads: self.key_heads,
            value_heads: self.value_heads,
            key_dim: self.key_dim,
            value_dim: self.value_dim,
            conv_kernel: self.conv_kernel,
            eps: self.eps,
            gate: GateActivation::SiLU,
        }
    }

    /// Channels of the Gated DeltaNet convolution: queries, keys, values.
    pub fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }
}

impl Qwen35Model {
    /// Load the model's weights onto `backend`.
    pub fn load(weights: &Weights, backend: Arc<Backend>) -> Result<Qwen35Model, EngineError> {
        let vector = |name: &str, shape: &[usize]| -> Result<Tensor, EngineError> {
            Ok(backend.tensor(&weights.vector(name, shape)?)?)
        };
        let c: Qwen35Config = Qwen35Config::from_weights(weights)?;
        let attention: usize = c.recurrent.iter().take(c.layers).filter(|r| !**r).count();
        backend.plan_kv_cache(&vec![c.kv_heads * c.head_dim; attention], c.context_length)?;
        let h: usize = c.hidden;
        let embedding: Matrix = weights.matrix("token_embd.weight", h, c.vocabulary)?;
        let separate = weights.has("output.weight");
        let used = |name: &str| match name {
            "token_embd.weight" => !separate,
            "output.weight" | "output_norm.weight" => true,
            _ => Weights::block_of(name).is_some_and(|i| i < c.layers),
        };
        let load = backend.dense_loader(weights.split().tensors().map(|t| t.info).filter(|t| used(&t.name)))?;
        let matrix = |name: &str, columns: usize, rows: usize| -> Result<Weight, EngineError> {
            Ok(load(&weights.matrix(name, columns, rows)?)?)
        };
        // Place the largest projection while a contiguous allocation remains.
        let output = if separate { matrix("output.weight", h, c.vocabulary)? } else { load(&embedding)? };
        let mut layers: Vec<Layer> = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            let name = |s: &str| format!("blk.{i}.{s}");
            let mixer: Mixer = if c.recurrent[i] {
                let inner: usize = c.value_heads * c.value_dim;
                Mixer::DeltaNet(Box::new(DeltaNetWeights {
                    shape: c.delta_net_shape(),
                    hidden: h,
                    qkv: matrix(&name("attn_qkv.weight"), h, c.conv_channels())?,
                    gate: matrix(&name("attn_gate.weight"), h, inner)?,
                    alpha: matrix(&name("ssm_alpha.weight"), h, c.value_heads)?,
                    beta: matrix(&name("ssm_beta.weight"), h, c.value_heads)?,
                    a: vector(&name("ssm_a"), &[c.value_heads])?,
                    dt_bias: vector(&name("ssm_dt.bias"), &[c.value_heads])?,
                    conv: backend.tensor(&{
                        // Stored channel-major (taps innermost); kept tap-major.
                        let stored: Vec<f32> =
                            weights.vector(&name("ssm_conv1d.weight"), &[c.conv_kernel, c.conv_channels()])?;
                        let channels: usize = c.conv_channels();
                        (0..c.conv_kernel * channels)
                            .map(|i| stored[(i % channels) * c.conv_kernel + i / channels])
                            .collect::<Vec<f32>>()
                    })?,
                    norm: vector(&name("ssm_norm.weight"), &[c.value_dim])?,
                    output: matrix(&name("ssm_out.weight"), inner, h)?,
                }))
            } else {
                Mixer::Attention(Box::new(AttentionWeights {
                    query_gate: matrix(&name("attn_q.weight"), h, 2 * c.heads * c.head_dim)?,
                    key: matrix(&name("attn_k.weight"), h, c.kv_heads * c.head_dim)?,
                    value: matrix(&name("attn_v.weight"), h, c.kv_heads * c.head_dim)?,
                    output: matrix(&name("attn_output.weight"), c.heads * c.head_dim, h)?,
                    query_norm: vector(&name("attn_q_norm.weight"), &[c.head_dim])?,
                    key_norm: vector(&name("attn_k_norm.weight"), &[c.head_dim])?,
                }))
            };
            layers.push(Layer {
                input_norm: vector(&name("attn_norm.weight"), &[h])?,
                mixer,
                post_norm: vector(&name("post_attention_norm.weight"), &[h])?,
                ffn_gate: matrix(&name("ffn_gate.weight"), h, c.feed_forward)?,
                ffn_up: matrix(&name("ffn_up.weight"), h, c.feed_forward)?,
                ffn_down: matrix(&name("ffn_down.weight"), c.feed_forward, h)?,
            });
        }
        drop(load);
        let info: ModelInfo = ModelInfo {
            architecture: Qwen35Config::ARCHITECTURE.into(),
            name: weights.split().get("general.name").and_then(ertlm_gguf::GGUFValue::as_str).map(str::to_string),
            context_length: c.context_length,
            vocabulary_size: c.vocabulary,
            tensor_bytes: weights.split().tensor_bytes(),
        };
        let output_norm: Tensor = vector("output_norm.weight", &[h])?;
        weights.check_unread(c.layers..c.blocks, |_, _| false)?;
        Ok(Qwen35Model {
            rope: match c.yarn {
                Some(y) => Rope::new(c.rope_dimensions, c.rope_base).with_yarn(y),
                None => Rope::new(c.rope_dimensions, c.rope_base),
            },
            output_norm,
            embedding,
            output,
            layers,
            info,
            backend,
            config: c,
        })
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    fn delta_net_shape(&self) -> DeltaNetShape {
        self.config.delta_net_shape()
    }

    fn attention(
        &self,
        w: &AttentionWeights,
        x: &Tensor,
        n: usize,
        start: usize,
        cache: &mut PagedKV,
        y: &mut Tensor,
    ) -> Result<(), EngineError> {
        let c: &Qwen35Config = &self.config;
        let b: &Backend = &self.backend;
        let (hd, heads, kv_heads) = (c.head_dim, c.heads, c.kv_heads);
        let mut query_gate: Tensor = b.output(n * 2 * heads * hd)?;
        let mut keys: Tensor = b.output(n * kv_heads * hd)?;
        let mut values: Tensor = b.output(n * kv_heads * hd)?;
        b.matmuls(x, n, &mut [(&w.query_gate, &mut query_gate), (&w.key, &mut keys), (&w.value, &mut values)])?;
        let queries: HeadLayout = HeadLayout { n, heads, row: 2 * heads * hd, stride: 2 * hd, offset: 0, width: hd };
        b.head_norm_rope(&mut query_gate, queries, &w.query_norm, c.eps, &self.rope, start)?;
        let key_heads: HeadLayout =
            HeadLayout { n, heads: kv_heads, row: kv_heads * hd, stride: hd, offset: 0, width: hd };
        b.head_norm_rope(&mut keys, key_heads, &w.key_norm, c.eps, &self.rope, start)?;
        let mut out: Tensor = b.output(n * heads * hd)?;
        let shape: AttentionShape = AttentionShape { n, start, heads, kv_heads, head_dim: hd };
        let input: AttentionInput<'_> =
            AttentionInput { shape, query_gate: &query_gate, keys: &keys, values: &values, selection: None };
        b.gated_attention(input, cache, &mut out)?;
        Ok(b.matmuls(&out, n, &mut [(&w.output, y)])?)
    }

    fn new_state(&self, layer: &Layer) -> Result<LayerState, EngineError> {
        let c: &Qwen35Config = &self.config;
        Ok(match layer.mixer {
            Mixer::Attention(_) => LayerState::Attention(self.backend.kv_cache(c.kv_heads * c.head_dim)?),
            Mixer::DeltaNet(_) => LayerState::DeltaNet(self.backend.recurrent_state(&self.delta_net_shape())?),
        })
    }
}

impl Model for Qwen35Model {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        if self.config.conv_kernel == 0 {
            return Err(EngineError::Invalid("convolution kernel of size 0".into()));
        }
        let states: Vec<LayerState> = self.layers.iter().map(|l| self.new_state(l)).collect::<Result<_, _>>()?;
        Ok(Box::new(Qwen35Sequence {
            model: self,
            states,
            length: 0,
            capacity,
            broken: false,
            states_touched: false,
            undo: None,
        }))
    }
}

impl Sequence for Qwen35Sequence {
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
        let b: &Backend = &self.model.backend;
        let states: Vec<LayerState> = self
            .states
            .iter()
            .map(|s| -> Result<LayerState, EngineError> {
                Ok(match s {
                    LayerState::Attention(c) => LayerState::Attention(b.fork_kv_cache(c)?),
                    LayerState::DeltaNet(r) => LayerState::DeltaNet(b.park_recurrent_state(r)?),
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Box::new(Qwen35Sequence {
            model: Arc::clone(&self.model),
            states,
            length: self.length,
            capacity: self.capacity,
            broken: false,
            states_touched: false,
            undo: None,
        }))
    }

    fn advance(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        self.consume(tokens, LogitRows::Skip, false).map(drop)
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        Ok(self.consume(tokens, LogitRows::Last, false)?.pop().expect("at least one token ran"))
    }

    fn forward_greedy(&mut self, tokens: &[u32]) -> Result<Option<u32>, EngineError> {
        let mut id = [None];
        self.consume(tokens, LogitRows::Greedy(&mut id), false)?;
        Ok(id[0])
    }

    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, EngineError> {
        self.consume(tokens, LogitRows::All, false)
    }

    fn forward_tentative(&mut self, tokens: &[u32]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        self.consume(tokens, LogitRows::All, true).map(Some)
    }

    fn forward_tentative_greedy(&mut self, tokens: &[u32]) -> Result<Option<Vec<Option<u32>>>, EngineError> {
        crate::model::check_batch(tokens, self.length, self.capacity, self.model.config.vocabulary)?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(tokens.len())
            .map_err(|_| EngineError::OutOfMemory("cannot allocate greedy ids".into()))?;
        ids.resize(tokens.len(), None);
        self.consume(tokens, LogitRows::Greedy(&mut ids), true)?;
        Ok(Some(ids))
    }

    fn rewind(&mut self, kept: usize) -> Result<(), EngineError> {
        if self.broken {
            return Err(EngineError::Invalid("the sequence failed earlier and cannot continue".into()));
        }
        let Some(saved) = &self.undo else {
            return Err(EngineError::Invalid("no tentative pass to rewind".into()));
        };
        let n = self.length - saved.start;
        if kept == 0 || kept > n {
            return Err(EngineError::Invalid(format!("cannot keep {kept} of {n} tokens")));
        }
        let undo = self.undo.take().expect("checked above");
        if kept < n {
            // A partially applied restore cannot be consumed or copied.
            self.broken = true;
            let end = undo.start + kept;
            let b: &Backend = &self.model.backend;
            for ((layer, state), saved) in self.model.layers.iter().zip(&mut self.states).zip(undo.layers) {
                match (&layer.mixer, state, saved) {
                    (Mixer::DeltaNet(w), LayerState::DeltaNet(r), Some(saved)) => w.restore(b, r, saved, kept)?,
                    (Mixer::Attention(_), LayerState::Attention(cache), None) => b.truncate_kv_cache(cache, end)?,
                    _ => return Err(EngineError::Invalid("a saved state does not match its layer".into())),
                }
            }
            self.length = end;
            self.broken = false;
        }
        Ok(())
    }
}

impl Qwen35Sequence {
    fn consume(&mut self, tokens: &[u32], output: LogitRows<'_>, record: bool) -> Result<Vec<Vec<f32>>, EngineError> {
        if self.broken {
            return Err(EngineError::Invalid("the sequence failed earlier and cannot continue".into()));
        }
        // Arguments are checked before any state changes; a failure after
        // that leaves the sequence unusable rather than inconsistent.
        let result: Result<Vec<Vec<f32>>, EngineError> = self.run(tokens, output, record);
        if result.is_err() && self.states_touched {
            self.broken = true;
        }
        self.states_touched = false;
        result
    }
}

impl Qwen35Sequence {
    /// Consume the tokens and project just the requested rows.
    fn run(&mut self, tokens: &[u32], output: LogitRows<'_>, record: bool) -> Result<Vec<Vec<f32>>, EngineError> {
        let m: &Qwen35Model = &self.model;
        let c: &Qwen35Config = &m.config;
        let b: &Backend = &m.backend;
        let n = crate::model::check_batch(tokens, self.length, self.capacity, c.vocabulary)?;
        let h = c.hidden;
        let mut x = b.embeddings(&m.embedding, tokens, 1)?;
        let mut undo = if record {
            let mut layers = Vec::new();
            layers
                .try_reserve_exact(m.layers.len())
                .map_err(|_| EngineError::OutOfMemory("cannot allocate layer checkpoints".into()))?;
            layers.resize_with(m.layers.len(), || None);
            Some(Undo { start: self.length, layers })
        } else {
            None
        };
        self.undo = None;
        self.states_touched = true;
        // Both sublayers overwrite every output row. Their residual adds
        // finish consuming those rows before the next projection writes.
        let mut normed = b.output(n * h)?;
        let mut projected = b.output(n * h)?;
        for (i, (layer, state)) in m.layers.iter().zip(&mut self.states).enumerate() {
            b.rms_norm(&x, &layer.input_norm, c.eps, &mut normed)?;
            match (&layer.mixer, state) {
                (Mixer::Attention(w), LayerState::Attention(cache)) => {
                    m.attention(w, &normed, n, self.length, cache, &mut projected)?
                }
                (Mixer::DeltaNet(w), LayerState::DeltaNet(state)) => {
                    w.project(b, &normed, n, state, undo.as_mut().map(|u| &mut u.layers[i]), &mut projected)?
                }
                _ => unreachable!("every layer's state matches its mixer"),
            }
            b.add(&mut x, &projected)?;
            b.rms_norm(&x, &layer.post_norm, c.eps, &mut normed)?;
            b.dense_swiglu(
                &normed,
                n,
                [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down],
                c.feed_forward,
                None,
                &mut projected,
            )?;
            b.add(&mut x, &projected)?;
        }
        drop(projected);
        self.length += n;
        let rows = output.count(n);
        if rows == 0 {
            b.finish_pass()?;
            return Ok(Vec::new());
        }
        let first = n - rows;
        let last = if first == 0 { x } else { b.slice(&x, first * h, rows * h)? };
        let mut final_norm = if rows == n {
            normed
        } else {
            drop(normed);
            b.output(rows * h)?
        };
        b.rms_norm(&last, &m.output_norm, c.eps, &mut final_norm)?;
        let mut logits: Tensor = b.output(rows * c.vocabulary)?;
        b.matmuls(&final_norm, rows, &mut [(&m.output, &mut logits)])?;
        let result = output.finish(b, logits, c.vocabulary)?;
        self.undo = undo;
        Ok(result)
    }
}
