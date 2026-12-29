use ertlm_compute::operands::{DeltaNetShape, GateActivation};
use ertlm_compute::{ComputeError, Yarn};
use ertlm_gguf::GGUFValue;

use crate::errors::EngineError;
use crate::ngram::NgramHash;
use crate::weights::Weights;

/// The shape of a `qwen4exp` model, read from GGUF metadata.
#[derive(Clone, Debug)]
pub struct Qwen4ExpConfig {
    /// Layers of the main model, and the blocks of the file with the
    /// multi-token-prediction layers after them.
    pub layers: usize,
    pub blocks_total: usize,
    pub hidden: usize,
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
    /// the size of a head (keys and values alike).
    pub conv_kernel: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub state_dim: usize,
    /// Whether layer `i` is a Gated DeltaNet layer (else attention).
    pub recurrent: Vec<bool>,
    /// Hyper-connections: residual streams, and the rank of the gate.
    pub streams: usize,
    pub low_rank: usize,
    /// Block-sparse attention: per layer, positions per block (0: dense).
    pub blocks: Vec<usize>,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    /// Positions kept per token (a multiple of the block size).
    pub indexer_top_k: usize,
    /// Mixture of experts (0 experts: a dense SwiGLU block of `feed_forward`).
    pub experts: usize,
    pub experts_used: usize,
    /// Per layer, the hidden size of an expert (or of the dense block).
    pub feed_forward: Vec<usize>,
    pub shared_feed_forward: usize,
    /// The n-gram embedding and the layer it is added to.
    pub ngram: Option<(usize, NgramConfig)>,
    /// Whether the multi-token-prediction block (layer `layers`) is used; the
    /// per-layer lists then have an entry for it too.
    pub mtp: bool,
}

/// The n-gram embedding of a `qwen4exp` model.
#[derive(Clone, Debug)]
pub struct NgramConfig {
    pub hash: NgramHash,
    /// Values of a table row.
    pub dim: usize,
    pub conv_kernel: usize,
}

impl Qwen4ExpConfig {
    pub const ARCHITECTURE: &'static str = "qwen4exp";

    /// The largest size of one dimension a model file may declare (see `qwen35`).
    pub const MAX_DIMENSION: usize = 1 << 20;

    pub fn from_weights(w: &Weights) -> Result<Qwen4ExpConfig, EngineError> {
        if w.architecture() != Qwen4ExpConfig::ARCHITECTURE {
            return Err(EngineError::Unsupported(format!("architecture {} is not qwen4exp", w.architecture())));
        }
        let invalid = |m: String| EngineError::Invalid(m);
        let blocks_total: usize = w.usize("block_count")?;
        let predict: usize = match w.get("nextn_predict_layers") {
            Some(_) => w.usize("nextn_predict_layers")?,
            None => 0,
        };
        let layers: usize = blocks_total
            .checked_sub(predict)
            .filter(|l| *l > 0 && *l <= Qwen4ExpConfig::MAX_DIMENSION)
            .ok_or_else(|| invalid(format!("{predict} prediction layers of {blocks_total} blocks")))?;
        // One multi-token-prediction block, used when the file has it.
        let mtp: bool = predict == 1 && w.has(&format!("blk.{layers}.nextn.eh_proj.weight"));
        let count: usize = layers + usize::from(mtp);
        let listed: Option<Vec<i64>> = w.integers("attention.recurrent_layers");
        if listed.is_none() && w.get("attention.recurrent_layers").is_some() {
            return Err(invalid("attention.recurrent_layers is not a list of flags".into()));
        }
        let recurrent: Vec<bool> = match listed {
            Some(list) if list.len() >= count => list[..count].iter().map(|v| *v != 0).collect(),
            Some(list) => return Err(invalid(format!("recurrent_layers has {} entries", list.len()))),
            None => {
                let interval: usize = w.usize("full_attention_interval")?;
                if interval == 0 {
                    return Err(invalid("full_attention_interval is 0".into()));
                }
                (0..count).map(|i| i < layers && (i + 1) % interval != 0).collect()
            }
        };
        let heads: usize = w.usize("attention.head_count")?;
        let kv_heads: usize = w.usize("attention.head_count_kv")?;
        let head_dim: usize = w.usize("attention.key_length")?;
        if w.usize("attention.value_length")? != head_dim {
            return Err(EngineError::Unsupported("attention value size differs from key size".into()));
        }
        if w.get("attention.scale").and_then(GGUFValue::as_f64).is_some_and(|s| s != 0.0) {
            return Err(EngineError::Unsupported("an attention scale other than 1 / sqrt(head size)".into()));
        }
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(invalid(format!("{heads} heads over {kv_heads} key/value heads")));
        }
        let rope_dimensions: usize = w.usize("rope.dimension_count")?;
        if rope_dimensions > head_dim || !rope_dimensions.is_multiple_of(2) {
            return Err(invalid(format!("rope over {rope_dimensions} of {head_dim} dimensions")));
        }
        // Multi-axis rope: for text every axis holds the token's position, so
        // the sections only have to cover the rotated pairs.
        if w.get("rope.dimension_sections").is_some() {
            let sections: Vec<i64> = w
                .integers("rope.dimension_sections")
                .ok_or_else(|| invalid("rope.dimension_sections is not a list of integers".into()))?;
            // (A sum that does not fit is no number of pairs either.)
            let pairs: Option<i64> = sections.iter().try_fold(0i64, |sum, s| sum.checked_add(*s));
            if sections.iter().any(|s| *s < 0) || pairs != Some((rope_dimensions / 2) as i64) {
                return Err(invalid(format!("rope sections {sections:?} for {rope_dimensions} dimensions")));
            }
        }
        let key_heads: usize = w.usize("ssm.group_count")?;
        let value_heads: usize = w.usize("ssm.time_step_rank")?;
        let state_dim: usize = w.usize("ssm.state_size")?;
        if key_heads == 0 || value_heads == 0 || !value_heads.is_multiple_of(key_heads) {
            return Err(invalid(format!("Gated DeltaNet with {key_heads} key heads, {value_heads} value heads")));
        }
        if value_heads.checked_mul(state_dim) != Some(w.usize("ssm.inner_size")?) {
            return Err(invalid("ssm.inner_size is not value heads times state size".into()));
        }
        let streams: usize = w.usize("hyper_connection.count")?;
        if streams < 2 {
            return Err(invalid(format!("{streams} hyper-connection streams (at least 2)")));
        }
        let blocks: Vec<usize> = w.per_layer("attention.compress_ratios", count)?;
        if mtp && recurrent[layers] {
            return Err(invalid("a Gated DeltaNet prediction layer".into()));
        }
        for (i, b) in blocks.iter().enumerate() {
            if *b != 0 && recurrent[i] {
                return Err(invalid(format!("layer {i} is a Gated DeltaNet layer with an attention block size")));
            }
            if *b != 0 && blocks.iter().find(|o| **o != 0).is_some_and(|first| first != b) {
                return Err(invalid("sparse attention layers with different block sizes".into()));
            }
        }
        let indexer_top_k: usize = w.usize("attention.indexer.top_k")?;
        if let Some(b) = blocks.iter().find(|b| **b != 0)
            && (*b < 2 || indexer_top_k == 0 || !indexer_top_k.is_multiple_of(*b))
        {
            return Err(invalid(format!("blocks of {b} positions with {indexer_top_k} positions kept")));
        }
        let experts: usize = w.usize("expert_count")?;
        let (experts_used, feed_forward, shared_feed_forward) = if experts == 0 {
            (0, w.per_layer("feed_forward_length", count)?, 0)
        } else {
            let used: usize = w.usize("expert_used_count")?;
            if used == 0 || used > experts {
                return Err(invalid(format!("{used} of {experts} experts per token")));
            }
            (used, w.per_layer("expert_feed_forward_length", count)?, w.usize("expert_shared_feed_forward_length")?)
        };
        let ple_layers: Vec<u64> = match w.get("ple.layers") {
            None => Vec::new(),
            Some(_) => w.unsigneds("ple.layers")?,
        };
        let ngram: Option<(usize, NgramConfig)> = match ple_layers.len() {
            0 => None,
            _ => {
                let list: Vec<u64> = ple_layers;
                let [layer] = list[..] else {
                    return Err(EngineError::Unsupported(format!("n-gram embeddings in {} layers", list.len())));
                };
                let layer: usize = layer as usize;
                if layer >= layers || !recurrent[layer] {
                    return Err(invalid(format!(
                        "n-gram embedding in layer {layer}, which is not a Gated DeltaNet layer"
                    )));
                }
                let hash: NgramHash = NgramHash {
                    ngram: w.usize("ple.ngram_size")?,
                    heads_per_ngram: w.usize("ple.heads_per_ngram")?,
                    eos: u32::try_from(w.usize("ple.eos_token_id")?)
                        .map_err(|_| invalid("ple.eos_token_id is out of range".into()))?,
                    multipliers: w.unsigneds("ple.layer_multipliers")?,
                    offsets: w.unsigneds("ple.head_offsets")?,
                    sizes: w.unsigneds("ple.head_vocab_sizes")?,
                };
                hash.validate_shape()?;
                let conv_kernel: usize = w.usize("ple.conv_kernel")?;
                let dim: usize = w.usize("embedding_length_per_layer_input")?;
                Some((layer, NgramConfig { hash, dim, conv_kernel }))
            }
        };
        let embedding: &ertlm_gguf::GGUFTensorInfo =
            w.split().tensor("token_embd.weight").ok_or_else(|| invalid("missing token_embd.weight".into()))?.info;
        let config: Qwen4ExpConfig = Qwen4ExpConfig {
            layers,
            blocks_total,
            hidden: w.usize("embedding_length")?,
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
            state_dim,
            recurrent,
            streams,
            low_rank: w.usize("hyper_connection.low_rank")?,
            blocks,
            indexer_heads: w.usize("attention.indexer.head_count")?,
            indexer_dim: w.usize("attention.indexer.key_length")?,
            indexer_top_k,
            experts,
            experts_used,
            feed_forward,
            shared_feed_forward,
            ngram,
            mtp,
        };
        config.check_sizes()?;
        Ok(config)
    }

    pub(super) fn check_sizes(&self) -> Result<(), EngineError> {
        let mut sizes: Vec<(&str, usize)> = vec![
            ("hidden", self.hidden),
            ("vocabulary", self.vocabulary),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("conv_kernel", self.conv_kernel),
            ("key_heads", self.key_heads),
            ("value_heads", self.value_heads),
            ("state_dim", self.state_dim),
            ("streams", self.streams),
            ("low_rank", self.low_rank),
            ("indexer_heads", self.indexer_heads),
            ("indexer_dim", self.indexer_dim),
        ];
        if self.experts > 0 {
            sizes.extend([("experts", self.experts), ("shared_feed_forward", self.shared_feed_forward)]);
        }
        sizes.extend(self.feed_forward.iter().map(|f| ("feed_forward", *f)));
        if let Some((_, n)) = &self.ngram {
            sizes.extend([("ngram dim", n.dim), ("ngram conv_kernel", n.conv_kernel)]);
        }
        for (name, size) in sizes {
            if size == 0 || size > Qwen4ExpConfig::MAX_DIMENSION {
                return Err(EngineError::Invalid(format!("{name} = {size} is out of range")));
            }
        }
        if self.streams * self.hidden > Qwen4ExpConfig::MAX_DIMENSION {
            return Err(EngineError::Invalid(format!("{} streams of {}", self.streams, self.hidden)));
        }
        // (Each tap is a part of the kernel that computes the convolution.)
        if let Some((_, n)) = &self.ngram
            && n.conv_kernel > DeltaNetShape::MAX_TAPS
        {
            return Err(EngineError::Invalid(format!("an n-gram convolution of {} taps", n.conv_kernel)));
        }
        if self.indexer_top_k > Qwen4ExpConfig::MAX_DIMENSION || self.rope_dimensions > self.indexer_dim {
            return Err(EngineError::Invalid(format!(
                "indexer keeping {} positions with keys of {}",
                self.indexer_top_k, self.indexer_dim
            )));
        }
        if let Some((_, n)) = &self.ngram
            && n.hash.heads() * n.dim != self.hidden
        {
            return Err(EngineError::Invalid(format!(
                "{} n-gram heads of {} values for a hidden size of {}",
                n.hash.heads(),
                n.dim,
                self.hidden
            )));
        }
        Ok(self.delta_net_shape().check().map_err(ComputeError::from)?)
    }

    pub(super) fn delta_net_shape(&self) -> DeltaNetShape {
        DeltaNetShape {
            updates: 1,
            decay_min: None,
            key_heads: self.key_heads,
            value_heads: self.value_heads,
            key_dim: self.state_dim,
            value_dim: self.state_dim,
            conv_kernel: self.conv_kernel,
            eps: self.eps,
            gate: GateActivation::Sigmoid,
        }
    }

    /// Channels of the Gated DeltaNet convolution: queries, keys, values.
    pub fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.state_dim + self.value_heads * self.state_dim
    }

    /// The width of the hyper-connected residual.
    pub fn residual_width(&self) -> usize {
        self.streams * self.hidden
    }
}
