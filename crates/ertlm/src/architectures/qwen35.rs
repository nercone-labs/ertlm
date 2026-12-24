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

use super::delta::DeltaUndo;
use crate::backend::{
    AttentionBlock, AttentionInput, AttentionShape, Backend, DeltaNetShape, DeltaNetWeights, DenseBlock,
    GateActivation, HeadLayout,
};
use crate::errors::EngineError;
use crate::kernels::{Rope, Yarn};
use crate::model::{LogitRows, Model, ModelInfo, Sequence};
use crate::weights::{Matrix, Weights};

/// The shape of a `qwen35` model, read from GGUF metadata.
#[derive(Clone, Debug)]
pub struct Qwen35Config {
    /// Layers of the main model (the multi-token-prediction layers excluded).
    pub layers: usize,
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

struct AttentionWeights<B: Backend> {
    /// Per head: the query, then the output gate (`2 * head_dim` rows).
    query_gate: B::Weight,
    key: B::Weight,
    value: B::Weight,
    output: B::Weight,
    query_norm: B::Tensor,
    key_norm: B::Tensor,
}

enum Mixer<B: Backend> {
    Attention(AttentionWeights<B>),
    DeltaNet(DeltaNetWeights<B>),
}

struct Layer<B: Backend> {
    input_norm: B::Tensor,
    mixer: Mixer<B>,
    post_norm: B::Tensor,
    ffn_gate: B::Weight,
    ffn_up: B::Weight,
    ffn_down: B::Weight,
}

impl<B: Backend> Layer<B> {
    fn block(&self) -> DenseBlock<'_, B> {
        DenseBlock {
            input_norm: &self.input_norm,
            post_norm: &self.post_norm,
            ffn: [&self.ffn_gate, &self.ffn_up, &self.ffn_down],
        }
    }
    fn recurrent<'a>(&'a self, state: &'a mut LayerState<B>) -> Option<crate::backend::DeltaPass<'a, B>> {
        let (Mixer::DeltaNet(weights), LayerState::DeltaNet(state)) = (&self.mixer, state) else {
            return None;
        };
        Some(crate::backend::DeltaPass { weights, state, block: Some(self.block()) })
    }
}

/// A loaded `qwen35` model on a backend.
pub struct Qwen35Model<B: Backend> {
    config: Qwen35Config,
    info: ModelInfo,
    backend: Arc<B>,
    /// The embedding table stays in the model file: a forward pass decodes
    /// only the rows of its tokens.
    embedding: Matrix,
    layers: Vec<Layer<B>>,
    output_norm: B::Tensor,
    output: B::Weight,
    rope: Rope,
}

enum LayerState<B: Backend> {
    Attention(B::KVCache),
    DeltaNet(B::RecurrentState),
}

struct Undo<B: Backend> {
    start: usize,
    layers: Vec<Option<DeltaUndo<B>>>,
}

/// One token sequence run through a [`Qwen35Model`].
pub struct Qwen35Sequence<B: Backend> {
    model: Arc<Qwen35Model<B>>,
    states: Vec<LayerState<B>>,
    length: usize,
    capacity: usize,
    /// Set when a forward pass failed part-way: some layers' states then
    /// hold tokens the others do not, and the sequence cannot continue.
    broken: bool,
    /// Whether the running forward pass has begun changing states.
    states_touched: bool,
    undo: Option<Undo<B>>,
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
            yarn: Yarn::read(w)?,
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
        self.delta_net_shape().check()
    }

    fn delta_net_shape(&self) -> DeltaNetShape {
        DeltaNetShape {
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

impl<B: Backend> Qwen35Model<B> {
    /// Load the model's weights onto `backend`.
    pub fn load(weights: &Weights, backend: Arc<B>) -> Result<Qwen35Model<B>, EngineError> {
        let vector = |name: &str, shape: &[usize]| -> Result<B::Tensor, EngineError> {
            backend.tensor(&weights.vector(name, shape)?)
        };
        let c: Qwen35Config = Qwen35Config::from_weights(weights)?;
        let attention: usize = c.recurrent.iter().take(c.layers).filter(|r| !**r).count();
        backend.plan_kv_cache(&vec![c.kv_heads * c.head_dim; attention], c.context_length)?;
        let h: usize = c.hidden;
        let embedding: Matrix = weights.matrix("token_embd.weight", h, c.vocabulary)?;
        let separate = weights.has("output.weight");
        let load = backend.dense_loader(weights.split().tensors().map(|t| t.info).filter(|t| {
            match t.name.as_str() {
                "token_embd.weight" => !separate,
                "output.weight" | "output_norm.weight" => true,
                name => name
                    .strip_prefix("blk.")
                    .and_then(|s| s.split_once('.'))
                    .and_then(|(layer, _)| layer.parse::<usize>().ok())
                    .is_some_and(|i| i < c.layers),
            }
        }))?;
        let matrix = |name: &str, columns: usize, rows: usize| load(&weights.matrix(name, columns, rows)?);
        // Place the largest projection while a contiguous allocation remains.
        let output = if separate { matrix("output.weight", h, c.vocabulary)? } else { load(&embedding)? };
        let mut layers: Vec<Layer<B>> = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            let name = |s: &str| format!("blk.{i}.{s}");
            let mixer: Mixer<B> = if c.recurrent[i] {
                let inner: usize = c.value_heads * c.value_dim;
                Mixer::DeltaNet(DeltaNetWeights {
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
                })
            } else {
                Mixer::Attention(AttentionWeights {
                    query_gate: matrix(&name("attn_q.weight"), h, 2 * c.heads * c.head_dim)?,
                    key: matrix(&name("attn_k.weight"), h, c.kv_heads * c.head_dim)?,
                    value: matrix(&name("attn_v.weight"), h, c.kv_heads * c.head_dim)?,
                    output: matrix(&name("attn_output.weight"), c.heads * c.head_dim, h)?,
                    query_norm: vector(&name("attn_q_norm.weight"), &[c.head_dim])?,
                    key_norm: vector(&name("attn_k_norm.weight"), &[c.head_dim])?,
                })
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
        Ok(Qwen35Model {
            rope: match c.yarn {
                Some(y) => Rope::new(c.rope_dimensions, c.rope_base).with_yarn(y),
                None => Rope::new(c.rope_dimensions, c.rope_base),
            },
            output_norm: vector("output_norm.weight", &[h])?,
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
        w: &AttentionWeights<B>,
        x: &B::Tensor,
        n: usize,
        start: usize,
        cache: &mut B::KVCache,
        y: &mut B::Tensor,
    ) -> Result<(), EngineError> {
        let c: &Qwen35Config = &self.config;
        let b: &B = &self.backend;
        let (hd, heads, kv_heads) = (c.head_dim, c.heads, c.kv_heads);
        let mut query_gate: B::Tensor = b.output(n * 2 * heads * hd)?;
        let mut keys: B::Tensor = b.output(n * kv_heads * hd)?;
        let mut values: B::Tensor = b.output(n * kv_heads * hd)?;
        b.matmuls(x, n, &mut [(&w.query_gate, &mut query_gate), (&w.key, &mut keys), (&w.value, &mut values)])?;
        let queries: HeadLayout = HeadLayout { n, heads, row: 2 * heads * hd, stride: 2 * hd, offset: 0, width: hd };
        b.head_norm_rope(&mut query_gate, queries, &w.query_norm, c.eps, &self.rope, start)?;
        let key_heads: HeadLayout =
            HeadLayout { n, heads: kv_heads, row: kv_heads * hd, stride: hd, offset: 0, width: hd };
        b.head_norm_rope(&mut keys, key_heads, &w.key_norm, c.eps, &self.rope, start)?;
        let mut out: B::Tensor = b.output(n * heads * hd)?;
        let shape: AttentionShape = AttentionShape { n, start, heads, kv_heads, head_dim: hd };
        let input: AttentionInput<'_, B> =
            AttentionInput { shape, query_gate: &query_gate, keys: &keys, values: &values, selection: None };
        b.gated_attention(input, cache, &mut out)?;
        b.matmuls(&out, n, &mut [(&w.output, y)])
    }

    fn new_state(&self, layer: &Layer<B>) -> Result<LayerState<B>, EngineError> {
        let c: &Qwen35Config = &self.config;
        Ok(match layer.mixer {
            Mixer::Attention(_) => LayerState::Attention(self.backend.kv_cache(c.kv_heads * c.head_dim)?),
            Mixer::DeltaNet(_) => LayerState::DeltaNet(self.backend.recurrent_state(&self.delta_net_shape())?),
        })
    }
}

impl<B: Backend> Model for Qwen35Model<B> {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        if self.config.conv_kernel == 0 {
            return Err(EngineError::Invalid("convolution kernel of size 0".into()));
        }
        let states: Vec<LayerState<B>> = self.layers.iter().map(|l| self.new_state(l)).collect::<Result<_, _>>()?;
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

impl<B: Backend> Sequence for Qwen35Sequence<B> {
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
        let b: &B = &self.model.backend;
        let states: Vec<LayerState<B>> = self
            .states
            .iter()
            .map(|s| -> Result<LayerState<B>, EngineError> {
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
        ids.try_reserve_exact(tokens.len()).map_err(|_| EngineError::Device("cannot allocate greedy ids".into()))?;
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
            let b: &B = &self.model.backend;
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

impl<B: Backend> Qwen35Sequence<B> {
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

impl<B: Backend> Qwen35Sequence<B> {
    /// Consume the tokens and project just the requested rows.
    fn run(&mut self, tokens: &[u32], output: LogitRows<'_>, record: bool) -> Result<Vec<Vec<f32>>, EngineError> {
        let m: &Qwen35Model<B> = &self.model;
        let c: &Qwen35Config = &m.config;
        let b: &B = &m.backend;
        let n = crate::model::check_batch(tokens, self.length, self.capacity, c.vocabulary)?;
        let h = c.hidden;
        let embedded = crate::model::embeddings(b.host_kernels(), &m.embedding, tokens, 1)?;
        let mut x = b.tensor_owned(embedded)?;
        let mut undo = if record {
            let mut layers = Vec::new();
            layers
                .try_reserve_exact(m.layers.len())
                .map_err(|_| EngineError::Device("cannot allocate layer checkpoints".into()))?;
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
        let span = if record { 1 } else { b.delta_span(n) };
        let mut next = 0;
        for (i, layer) in m.layers.iter().enumerate() {
            if i < next {
                continue;
            }
            if span > 1 && matches!(layer.mixer, Mixer::DeltaNet(_)) {
                let mut group: Vec<_> = m.layers[i..]
                    .iter()
                    .zip(&mut self.states[i..])
                    .take(span)
                    .map_while(|(l, s)| l.recurrent(s))
                    .collect();
                if group.len() > 1 && b.try_delta_group(&x, n, &mut group, &mut projected)? {
                    next = i + group.len();
                    std::mem::swap(&mut x, &mut projected);
                    continue;
                }
            }
            let state = &mut self.states[i];
            if undo.is_none() {
                let block = layer.block();
                let done = match (&layer.mixer, &mut *state) {
                    (Mixer::DeltaNet(w), LayerState::DeltaNet(recurrent)) => {
                        b.try_delta_project(&x, n, w, Some(block), recurrent, &mut projected)?
                    }
                    (Mixer::Attention(w), LayerState::Attention(cache)) => {
                        let shape = AttentionShape {
                            n,
                            start: self.length,
                            heads: c.heads,
                            kv_heads: c.kv_heads,
                            head_dim: c.head_dim,
                        };
                        let attention = AttentionBlock {
                            shape,
                            eps: c.eps,
                            rope: &m.rope,
                            query_norm: &w.query_norm,
                            key_norm: &w.key_norm,
                            matrices: [&w.query_gate, &w.key, &w.value, &w.output],
                            block,
                        };
                        b.try_attention_project(&x, attention, cache, &mut projected)?
                    }
                    _ => unreachable!("every layer's state matches its mixer"),
                };
                if done {
                    std::mem::swap(&mut x, &mut projected);
                    continue;
                }
            }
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
        let mut logits: B::Tensor = b.output(rows * c.vocabulary)?;
        b.matmuls(&final_norm, rows, &mut [(&m.output, &mut logits)])?;
        let result = output.finish(b, logits, c.vocabulary)?;
        self.undo = undo;
        Ok(result)
    }
}
