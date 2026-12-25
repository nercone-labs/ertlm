use std::path::PathBuf;

use ertlm_compute::{DeviceChoice, DeviceOptions};

use crate::weights::MetadataOverride;

/// How to load and run a model.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// The GGUF file (any shard of a split model).
    pub model: PathBuf,
    /// Open only `model`, even if it is a shard of a split.
    pub single_file: bool,
    /// CPU worker threads. Zero uses the physical core count. For Qwen3.5
    /// up to 1 GiB without exact activations, the limit is twice the
    /// performance core count on Apple Silicon or 12 on 16-core AMD CPUs
    /// with AVX2 but no AVX-512 on Linux (CPU execution only).
    pub threads: usize,
    /// Metadata values that replace the model file's (see
    /// [`crate::weights::MetadataOverride`]), e.g. to turn on YaRN.
    pub metadata_overrides: Vec<MetadataOverride>,
    /// The longest sequence (prompt and output) to serve; `None` means the
    /// smaller of the model's own limit and [`EngineConfig::DEFAULT_CONTEXT`].
    pub context_length: Option<usize>,
    /// Prompt tokens run through the model at once; `None` means
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_CPU`] on the CPU,
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_APPLE_SMALL`] on small Qwen3.5 on multithreaded Apple Silicon CPUs and
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_UNIFIED`] on a GPU that uses the processor's memory and
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_DENSE`] (without routed experts) or
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_GPU`] on others. Passes get
    /// shorter by themselves where memory does not suffice.
    pub prefill_chunk: Option<usize>,
    /// A Jinja chat template to use instead of the one in the model file.
    pub chat_template: Option<String>,
    /// Use reference CPU products with f32 activations and the sequential
    /// recurrence. This keeps the stored weights at their GGUF precision.
    pub exact: bool,
    /// Use 16-bit activations for integer CPU products up to 15 tokens
    /// and f32 for larger batches. Exact mode overrides this option.
    pub cpu_q16: bool,
    /// Where the model runs.
    pub device: DeviceChoice,
    /// How a GPU places and stores the model. Where its options leave it to
    /// an engine, they follow the context length and the longest pass.
    pub device_options: DeviceOptions,
    /// Sequences kept to continue later prompts that start the same way
    /// (each holds its caches; 0 keeps none).
    pub prefix_cache: usize,
    /// Maximum proposals per step from the target's prediction layers
    /// or a [separate draft model](crate::Engine::with_draft_model). Zero disables
    /// model proposals. Suffix lookup has a separate limit.
    pub draft_tokens: usize,
    /// Tokens to verify from a repeated suffix of the request (0: disabled).
    /// When a suffix matches, use its continuation before consulting the
    /// model's prediction layers.
    pub lookup_draft_tokens: usize,
}

impl EngineConfig {
    /// The context length used when none is given and the model allows more.
    pub const DEFAULT_CONTEXT: usize = 32768;

    /// Prompt tokens per pass on the CPU by default.
    pub const DEFAULT_PREFILL_CHUNK_CPU: usize = 256;
    /// Amortize panel decoding for compact Qwen3.5 models on Apple Silicon.
    pub const DEFAULT_PREFILL_CHUNK_APPLE_SMALL: usize = 512;
    /// Prompt tokens per pass on a GPU by default. Each pass copies the
    /// experts it uses that are not in GPU memory, and fills their tiles
    /// better, so longer passes cost less per token, but their temporaries
    /// take more GPU memory, which routed experts leave for them (see
    /// [`DeviceOptions::prefill_tokens`]). On Qwen4 35B A3B
    /// (16 GB card), 8192-token prompts ran at 1250 tok/s in passes of 2048
    /// and 1560 in passes of 4096, decoding 4% slower without guesses; 8192
    /// ran out of memory with the default reserve.
    pub const DEFAULT_PREFILL_CHUNK_GPU: usize = 4096;

    /// The same for models without routed experts: only the rows a GPU has
    /// no room for are copied for each pass, and shorter passes leave more
    /// room for weights. (Qwen3.6 27B Q4_K_M on a 16 GB card, 4096-token
    /// prompt: 628 tok/s and then 11.8 per answer in passes of 1024 with
    /// [`DeviceOptions::DENSE_RESERVE`], 619 and 8.7 in passes of 4096 with
    /// [`DeviceOptions::DEFAULT_RESERVE`]. A model that fits whole reads its
    /// prompt as fast either way.)
    pub const DEFAULT_PREFILL_CHUNK_DENSE: usize = 1024;

    /// The same where the GPU uses the processor's memory: nothing is copied
    /// there. (Qwen3.5 0.8B on an M5, 4096 tokens: 1961 tok/s in passes of
    /// 512, 1804 in passes of 4096, which take more memory.)
    pub const DEFAULT_PREFILL_CHUNK_UNIFIED: usize = 512;

    /// Tokens guessed ahead per step by default, by the models that have
    /// prediction layers: one, measured fastest on Qwen4 35B A3B on the
    /// reference machine (about 15% over none; two and three guess more
    /// right but check them at more cost).
    pub const DEFAULT_DRAFT_TOKENS: usize = 1;

    /// The most tokens guessed ahead per step: guesses this far ahead are
    /// almost never right, and a GPU's block indexers keep the keys to take
    /// back this many (ertlm-device's `PagedIndexer::RETAINED` is more).
    pub const MAX_DRAFT_TOKENS: usize = 64;

    /// Sequences kept by default for prompts that continue earlier ones.
    pub const DEFAULT_PREFIX_CACHE: usize = 4;

    pub fn new(model: PathBuf) -> EngineConfig {
        EngineConfig {
            model,
            single_file: false,
            threads: 0,
            metadata_overrides: Vec::new(),
            context_length: None,
            prefill_chunk: None,
            chat_template: None,
            exact: false,
            cpu_q16: false,
            device: DeviceChoice::CPU,
            device_options: DeviceOptions::default(),
            prefix_cache: EngineConfig::DEFAULT_PREFIX_CACHE,
            draft_tokens: EngineConfig::DEFAULT_DRAFT_TOKENS,
            lookup_draft_tokens: 0,
        }
    }
}
