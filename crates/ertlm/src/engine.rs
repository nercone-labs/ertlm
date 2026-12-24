mod draft;
mod lookup;
mod prefix;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use serde::Serialize;

use ertlm_chat::{ChatFormat, Conversation, JinjaFormat, OutputParser, OutputSyntax, Prompt};
use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFValue};
use ertlm_tokenizer::{StreamDecoder, Tokenizer};

use self::draft::DraftModel;
use self::lookup::Lookup;
use self::prefix::{PrefixCache, Ready};
use crate::architectures::Architectures;
use crate::backend::{Device, DeviceChoice, GPUOptions, KVCacheType};
use crate::errors::EngineError;
use crate::kernels::CPUKernels;
use crate::model::{Model, ModelInfo, Sequence, try_copy};
use crate::sampler::{Sampler, SamplerConfig};
use crate::weights::{MetadataOverride, Weights};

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
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_CPU`] on the CPU and most Metal models,
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_APPLE_SMALL`] on small Qwen3.5 on multithreaded Apple Silicon CPUs,
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_METAL_SMALL`] on small Qwen3.5 on Metal and
    /// [`EngineConfig::DEFAULT_PREFILL_CHUNK_GPU`] on a GPU.
    /// With half-input Metal tensors and at least 4 GiB to spare beyond
    /// the reserve and weights, Qwen3.5 doubles its default up to 16 GiB
    /// of model tensors.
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
    /// Bytes of GPU memory kept free (for caches and work buffers) when
    /// placing weights. Rows that stay in RAM can run on the CPU or be
    /// copied to the GPU for a batch. See [`Self::gpu_copy_tokens`].
    pub gpu_reserve: usize,
    /// Store 16-bit float matrices as Q8_0 on a GPU (see
    /// [`crate::backend::GPUOptions::compact_weights`]).
    pub gpu_compact_weights: bool,
    /// Keep float matrices up to this many bytes in their original precision on HIP/CUDA.
    pub gpu_keep_bytes: usize,
    /// Pin the experts' memory for the GPU (see
    /// [`crate::backend::GPUOptions::pin_experts`]; `None` decides by the RAM).
    pub gpu_pin_experts: Option<bool>,
    /// Tokens from which a product of a matrix the GPU has no room for is
    /// computed on the GPU, the matrix copied there for it (see
    /// [`crate::backend::GPUOptions::copy_tokens`]).
    pub gpu_copy_tokens: usize,
    /// Time every GPU operation and print a table at the end (see
    /// [`crate::backend::GPUOptions::profile`]).
    pub gpu_profile: bool,
    /// Metal: tokens from which a batch of matrix products may run on the
    /// GPU (see [`crate::backend::GPUOptions::metal_tokens`]).
    pub metal_tokens: usize,
    /// Enable f16 input tiles for Q8_0, Q4_K, Q5_K and Q6_K on Metal 4. Off by default.
    pub metal_f16: bool,
    /// Metal: bytes of matrices times tokens from which a batch runs on the
    /// GPU (see [`crate::backend::GPUOptions::metal_work`]).
    pub metal_work: usize,
    /// How key/value caches store keys and values.
    pub kv_type: KVCacheType,
    /// Device memory key/value caches leave free on a GPU (see
    /// [`crate::backend::GPUOptions::kv_floor`]).
    pub gpu_kv_floor: usize,
    /// Positions of key/value cache that routed experts leave GPU memory for (see
    /// [`crate::backend::GPUOptions::kv_positions`]; `None`: the context
    /// length).
    pub gpu_kv_positions: Option<usize>,
    /// Sequences kept to continue later prompts that start the same way
    /// (each holds its caches; 0 keeps none).
    pub prefix_cache: usize,
    /// Maximum proposals per step from the target's prediction layers
    /// or a [separate draft model](Engine::with_draft_model). Zero disables
    /// model proposals. Suffix lookup has a separate limit.
    pub draft_tokens: usize,
    /// Tokens to verify from a repeated suffix of the request (0: disabled).
    /// When a suffix matches, use its continuation before consulting the
    /// model's prediction layers.
    pub lookup_draft_tokens: usize,
}

/// One generation: a tokenized prompt and how to continue it.
#[derive(Clone, Debug)]
pub struct GenerationRequest {
    pub prompt: Vec<u32>,
    /// The most tokens to generate.
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    /// Generation ends before any of these texts would be emitted.
    pub stop: Vec<String>,
    /// Keep generating after an end-of-turn token (it is then emitted as text).
    pub ignore_end: bool,
    /// Set to stop the generation: it is checked between prompt chunks and
    /// before every token (a request waiting its turn takes that step first).
    pub cancel: Arc<AtomicBool>,
}

/// Why a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The model ended its turn.
    End,
    /// A stop text was reached.
    Stop,
    /// `max_tokens` or the context length was reached.
    Length,
    /// The caller asked to stop.
    Cancelled,
}

/// Token counts and timings of a generation.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    /// Prompt tokens whose state was reused from a recent request.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    /// Tokens guessed by prompt lookup or the model's prediction layers, and how many of them
    /// were right (each right guess saved a pass of the model).
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub prompt_seconds: f64,
    pub generation_seconds: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct GenerationResult {
    pub finish_reason: FinishReason,
    /// The stop text that ended generation, when `finish_reason` is `Stop`.
    pub stop: Option<String>,
    pub usage: Usage,
}

/// Holds back the end of streamed text while it may still turn into a stop text.
#[derive(Clone, Debug)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
    matched: Option<String>,
}

/// The text side of a generation: the tokens generated, their decoding and
/// the stop texts.
struct Output {
    counts: Option<HashMap<u32, usize>>,
    decoder: StreamDecoder,
    stops: StopMatcher,
}

impl Output {
    /// Take a generated token; the reason to finish, if it ends the generation.
    fn take(
        &mut self,
        token: u32,
        engine: &Engine,
        request: &GenerationRequest,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Option<FinishReason> {
        if let Some(counts) = &mut self.counts {
            *counts.entry(token).or_default() += 1;
        }
        if engine.tokenizer.is_end(token) && !request.ignore_end {
            return Some(FinishReason::End);
        }
        let (text, stopped) = self.stops.push(&self.decoder.push(engine.tokenizer.token_bytes(token)));
        if !text.is_empty() && !emit(&text) {
            request.cancel.store(true, Ordering::Relaxed);
            return Some(FinishReason::Cancelled);
        }
        stopped.then_some(FinishReason::Stop)
    }
}

/// Greedy decoding on an accelerator can reduce a vocabulary row before
/// downloading it. Never reduce a row used for penalties or random draws.
enum Prediction {
    Scores(Vec<f32>),
    Greedy(Option<u32>),
}

impl Prediction {
    fn forward(sequence: &mut dyn Sequence, tokens: &[u32], greedy: bool) -> Result<Self, EngineError> {
        if greedy {
            sequence.forward_greedy(tokens).map(Self::Greedy)
        } else {
            sequence.forward(tokens).map(Self::Scores)
        }
    }

    fn tentative(sequence: &mut dyn Sequence, tokens: &[u32], greedy: bool) -> Result<Option<Vec<Self>>, EngineError> {
        Ok(if greedy {
            sequence.forward_tentative_greedy(tokens)?.map(|rows| rows.into_iter().map(Self::Greedy).collect())
        } else {
            sequence.forward_tentative(tokens)?.map(|rows| rows.into_iter().map(Self::Scores).collect())
        })
    }

    fn fits(&self, vocabulary: usize) -> bool {
        match self {
            Self::Scores(row) => row.len() == vocabulary,
            Self::Greedy(id) => id.is_none_or(|id| (id as usize) < vocabulary),
        }
    }
}

/// What one step of a generation ran.
enum Step {
    /// One token: the logits after it.
    Plain(Prediction),
    /// The token and guesses of those after it: the logits after each, and,
    /// for a sequence that cannot rewind, its copy from before them.
    Guessed { window: Vec<u32>, rows: Vec<Prediction>, checkpoint: Option<Box<dyn Sequence>> },
}

/// A lock granted in the order it was asked for: the requests running at once
/// take one step each in turn.
struct FairLock {
    tickets: Mutex<(u64, u64)>,
    turn: Condvar,
}

struct FairGuard<'a> {
    lock: &'a FairLock,
}

/// A loaded model with its tokenizer and chat format, ready to generate.
///
/// Any number of requests can run at once; their steps (a prompt chunk, or
/// a token) take turns in the order they are asked for.
pub struct Engine {
    model: Arc<dyn Model>,
    tokenizer: Tokenizer,
    chat: Option<ChatFormat>,
    context_length: usize,
    prefill_chunk: usize,
    /// Whether the configuration set the chunk (else the model may run
    /// longer passes: Sequence::pass_tokens).
    chunk_set: bool,
    device: String,
    /// Where the model runs: its workers run every step.
    backend: Device,
    cache: Mutex<PrefixCache>,
    /// Whether the prefix cache keeps anything.
    caching: bool,
    steps: FairLock,
    draft_tokens: usize,
    lookup: Lookup,
    draft_model: Option<DraftModel>,
}

impl FairLock {
    fn new() -> FairLock {
        FairLock { tickets: Mutex::new((0, 0)), turn: Condvar::new() }
    }

    fn lock(&self) -> FairGuard<'_> {
        let mut t = self.tickets.lock().unwrap_or_else(|e| e.into_inner());
        let mine: u64 = t.0;
        t.0 = t.0.wrapping_add(1);
        while t.1 != mine {
            t = self.turn.wait(t).unwrap_or_else(|e| e.into_inner());
        }
        FairGuard { lock: self }
    }
}

impl Drop for FairGuard<'_> {
    fn drop(&mut self) {
        let mut t = self.lock.tickets.lock().unwrap_or_else(|e| e.into_inner());
        t.1 = t.1.wrapping_add(1);
        self.lock.turn.notify_all();
    }
}

impl EngineConfig {
    /// The context length used when none is given and the model allows more.
    pub const DEFAULT_CONTEXT: usize = 32768;

    /// Prompt tokens per pass on the CPU by default.
    pub const DEFAULT_PREFILL_CHUNK_CPU: usize = 256;
    /// Amortize panel decoding for compact Qwen3.5 models on Apple Silicon.
    pub const DEFAULT_PREFILL_CHUNK_APPLE_SMALL: usize = 512;
    /// A larger Metal batch amortizes command submission for small Qwen3.5 models.
    pub const DEFAULT_PREFILL_CHUNK_METAL_SMALL: usize = 1024;
    /// Prompt tokens per pass on a GPU by default. Each pass copies the
    /// experts it uses that are not in GPU memory, and fills their tiles
    /// better, so longer passes cost less per token, but their temporaries
    /// take more GPU memory, which routed experts leave for them (see
    /// [`crate::backend::GPUOptions::prefill_tokens`]). On Qwen4 35B A3B
    /// (16 GB card), 8192-token prompts ran at 1250 tok/s in passes of 2048
    /// and 1560 in passes of 4096, decoding 4% slower without guesses; 8192
    /// ran out of memory with the default reserve.
    pub const DEFAULT_PREFILL_CHUNK_GPU: usize = 4096;

    /// Tokens guessed ahead per step by default, by the models that have
    /// prediction layers: one, measured fastest on Qwen4 35B A3B on the
    /// reference machine (about 15% over none; two and three guess more
    /// right but check them at more cost).
    pub const DEFAULT_DRAFT_TOKENS: usize = 1;

    /// The most tokens guessed ahead per step: guesses this far ahead are
    /// almost never right, and a GPU's block indexers keep the keys to take
    /// back this many (ertlm-gpu's `PagedIndexer::RETAINED` is more).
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
            gpu_reserve: Device::DEFAULT_GPU_RESERVE,
            gpu_compact_weights: true,
            gpu_keep_bytes: 0,
            gpu_pin_experts: None,
            gpu_copy_tokens: Device::DEFAULT_COPY_TOKENS,
            gpu_profile: false,
            metal_tokens: Device::DEFAULT_METAL_TOKENS,
            metal_f16: false,
            metal_work: Device::DEFAULT_METAL_WORK,
            kv_type: KVCacheType::F16,
            gpu_kv_floor: Device::DEFAULT_KV_FLOOR,
            gpu_kv_positions: None,
            prefix_cache: EngineConfig::DEFAULT_PREFIX_CACHE,
            draft_tokens: EngineConfig::DEFAULT_DRAFT_TOKENS,
            lookup_draft_tokens: 0,
        }
    }
}

impl GenerationRequest {
    /// The most stop texts a request may give.
    pub const MAX_STOPS: usize = 16;
    /// The longest stop text, in bytes.
    pub const MAX_STOP_BYTES: usize = 256;

    pub fn new(prompt: Vec<u32>, max_tokens: usize, sampler: SamplerConfig) -> GenerationRequest {
        GenerationRequest {
            prompt,
            max_tokens,
            sampler,
            stop: Vec::new(),
            ignore_end: false,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Whether every field is in its valid range.
    pub fn validate(&self) -> Result<(), String> {
        self.sampler.validate()?;
        if self.prompt.is_empty() {
            return Err("the prompt is empty".into());
        }
        if self.max_tokens == 0 {
            return Err("max_tokens must be at least 1".into());
        }
        if self.stop.len() > GenerationRequest::MAX_STOPS {
            return Err(format!("at most {} stop texts are allowed", GenerationRequest::MAX_STOPS));
        }
        if let Some(long) = self.stop.iter().find(|s| s.len() > GenerationRequest::MAX_STOP_BYTES) {
            return Err(format!(
                "a stop text of {} bytes exceeds {} bytes",
                long.len(),
                GenerationRequest::MAX_STOP_BYTES
            ));
        }
        Ok(())
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> StopMatcher {
        StopMatcher { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), held: String::new(), matched: None }
    }

    /// Add streamed text. Returns the text that is safe to emit, and whether
    /// a stop text was reached (the text before it is emitted, it is not).
    pub fn push(&mut self, text: &str) -> (String, bool) {
        self.held.push_str(text);
        let first: Option<(usize, &String)> =
            self.stops.iter().filter_map(|s| self.held.find(s.as_str()).map(|at| (at, s))).min_by_key(|(at, _)| *at);
        if let Some((at, stop)) = first {
            self.matched = Some(stop.clone());
            let out: String = self.held[..at].to_string();
            self.held.clear();
            return (out, true);
        }
        // Keep the longest tail that is a prefix of some stop text.
        let mut keep: usize = 0;
        for stop in &self.stops {
            for (end, _) in stop.char_indices().skip(1) {
                if end > self.held.len() {
                    break;
                }
                if end > keep && self.held.ends_with(&stop[..end]) {
                    keep = end;
                }
            }
        }
        let split: usize = self.held.len() - keep;
        let out: String = self.held[..split].to_string();
        self.held.drain(..split);
        (out, false)
    }

    /// The stop text that was reached, if one was.
    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// End of generation: whatever is still held.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

impl Engine {
    pub fn load(config: &EngineConfig) -> Result<Engine, EngineError> {
        if config.draft_tokens.max(config.lookup_draft_tokens) > EngineConfig::MAX_DRAFT_TOKENS {
            return Err(EngineError::Request(format!(
                "at most {} draft tokens are allowed",
                EngineConfig::MAX_DRAFT_TOKENS
            )));
        }
        // What needs no model to refuse is refused before the model is read.
        if config.context_length == Some(0) || config.prefill_chunk == Some(0) {
            return Err(EngineError::Request("context length and prefill chunk must be positive".into()));
        }
        let split: GGUFSplit = if config.single_file {
            GGUFSplit::open_paths(std::slice::from_ref(&config.model), GGUFLimits::default())?
        } else {
            GGUFSplit::open(&config.model)?
        };
        let weights: Weights = Weights::new(Arc::new(split))?.with_overrides(&config.metadata_overrides)?;
        let tokenizer: Tokenizer = Tokenizer::from_gguf(weights.split())?;
        let threads = config.threads;
        #[cfg(any(
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "linux", target_arch = "x86_64")
        ))]
        let threads = if threads == 0
            && (cfg!(target_os = "macos") || config.device == DeviceChoice::CPU)
            && !config.exact
            && weights.architecture() == "qwen35"
            && weights.split().tensor_bytes() <= 1 << 30
        {
            CPUKernels::compact_threads()
        } else {
            threads
        };
        let kernels: CPUKernels = CPUKernels::build(threads)?.exact(config.exact).q16(config.cpu_q16);
        // By the device that opens: without HIP or CUDA, `gpu` is Metal,
        // whose passes are the CPU's.
        let prefill_chunk: usize = config.prefill_chunk.unwrap_or(match config.device {
            DeviceChoice::GPU(_) if cfg!(feature = "gpu") => EngineConfig::DEFAULT_PREFILL_CHUNK_GPU,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            DeviceChoice::CPU
                if !config.exact
                    && kernels.threads() > 1
                    && weights.architecture() == "qwen35"
                    && weights.split().tensor_bytes() <= 2 << 30 =>
            {
                EngineConfig::DEFAULT_PREFILL_CHUNK_APPLE_SMALL
            }
            DeviceChoice::Metal | DeviceChoice::GPU(_)
                if weights.architecture() == "qwen35" && weights.split().tensor_bytes() <= 2 << 30 =>
            {
                EngineConfig::DEFAULT_PREFILL_CHUNK_METAL_SMALL
            }
            _ => EngineConfig::DEFAULT_PREFILL_CHUNK_CPU,
        });
        // The longest pass: a chunk and a short tail merged into it (see
        // Engine::pass_length), no longer than the context.
        let longest: usize = prefill_chunk.saturating_add(prefill_chunk / 8);
        let longest: usize = config.context_length.map_or(longest, |c| longest.min(c));
        let device: Device = Device::open_with(
            config.device,
            kernels,
            GPUOptions {
                reserve: config.gpu_reserve,
                compact_weights: config.gpu_compact_weights,
                keep_bytes: config.gpu_keep_bytes,
                pin_experts: config.gpu_pin_experts,
                copy_tokens: config.gpu_copy_tokens,
                profile: config.gpu_profile,
                kv_type: config.kv_type,
                kv_floor: config.gpu_kv_floor,
                kv_positions: config
                    .gpu_kv_positions
                    .unwrap_or(config.context_length.unwrap_or(EngineConfig::DEFAULT_CONTEXT)),
                prefill_tokens: longest,
                metal_tokens: config.metal_tokens,
                metal_f16: config.metal_f16,
                metal_work: config.metal_work,
            },
        )?;
        // Metal uses host KV pages. Its pass size does not enter the
        // discrete GPU's reservation above. Respect an explicit chunk and
        // keep smaller batches where the extra scratch could displace weights.
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        let prefill_chunk = match &device {
            Device::CPU(cpu)
                if config.prefill_chunk.is_none()
                    && config.metal_f16
                    && !config.exact
                    && weights.architecture() == "qwen35"
                    && weights.split().tensor_bytes() <= 16 << 30
                    && cpu.metal_tensor_room() as u64 >= weights.split().tensor_bytes() + (4 << 30) =>
            {
                prefill_chunk * 2
            }
            _ => prefill_chunk,
        };
        let model: Arc<dyn Model> = Architectures::load(&weights, &device)?;
        let chat: Option<ChatFormat> = Engine::chat_format(&weights, &tokenizer, config.chat_template.as_deref())?;
        let context_length: usize =
            config.context_length.unwrap_or(model.info().context_length.min(EngineConfig::DEFAULT_CONTEXT));
        if context_length == 0 || prefill_chunk == 0 {
            return Err(EngineError::Request("context length and prefill chunk must be positive".into()));
        }
        Ok(Engine {
            model,
            tokenizer,
            chat,
            context_length,
            prefill_chunk,
            chunk_set: config.prefill_chunk.is_some(),
            device: device.name(),
            backend: device,
            cache: Mutex::new(PrefixCache::new(config.prefix_cache)),
            caching: config.prefix_cache > 0,
            steps: FairLock::new(),
            draft_tokens: config.draft_tokens,
            lookup: Lookup::Fixed(config.lookup_draft_tokens),
            draft_model: None,
        })
    }

    fn chat_format(w: &Weights, t: &Tokenizer, template: Option<&str>) -> Result<Option<ChatFormat>, EngineError> {
        let template: Option<&str> =
            template.or_else(|| w.split().get("tokenizer.chat_template").and_then(GGUFValue::as_str));
        let Some(template) = template else { return Ok(None) };
        let pre: &str = w.split().get("tokenizer.ggml.pre").and_then(GGUFValue::as_str).unwrap_or("");
        let text = |token: Option<u32>| -> String {
            token.map(|id| String::from_utf8_lossy(t.token_bytes(id)).into_owned()).unwrap_or_default()
        };
        let specials: Vec<String> = t.special_texts().map(str::to_string).collect();
        let jinja: JinjaFormat = JinjaFormat::new(template, specials, &text(t.bos), &text(t.eos))?;
        Ok(Some(ChatFormat::new(jinja, OutputSyntax::for_gguf_pre(pre))))
    }

    fn remember(history: &mut Option<Vec<u32>>, tokens: &[u32]) {
        if let Some(ids) = history {
            if ids.try_reserve(tokens.len()).is_ok() {
                ids.extend_from_slice(tokens);
            } else {
                *history = None;
            }
        }
    }

    /// Run a step of a sequence on the backend's workers. Their parallel
    /// loops then start from one of their own threads: handing each loop
    /// over from this thread and sleeping until it is done costs more than
    /// many of a single token's loops themselves.
    fn run<R: Send>(&self, step: impl FnOnce() -> R + Send) -> R {
        self.backend.host_kernels().install(step)
    }

    /// The tokens of the next pass over `left` prompt tokens in passes of
    /// `chunk`: a tail of at most an eighth of a chunk joins the pass before
    /// it rather than run alone (a pass costs a fixed part, copying the
    /// experts a GPU does not hold, besides its tokens, which a small last
    /// pass would pay again for little).
    fn pass_length(left: usize, chunk: usize) -> usize {
        let chunk: usize = chunk.max(1);
        if left <= chunk.saturating_add(chunk / 8) { left } else { chunk }
    }

    /// The next token from `logits`. A model whose output holds no number
    /// to choose from is broken (its weights, or its state): an error, not
    /// a token.
    fn sampled(
        sampler: &mut Sampler,
        logits: &mut Prediction,
        counts: Option<&HashMap<u32, usize>>,
    ) -> Result<u32, EngineError> {
        match logits {
            Prediction::Scores(row) => sampler.sample_counted(row, counts),
            Prediction::Greedy(id) => *id,
        }
        .ok_or_else(|| {
            EngineError::Invalid("the model computed no finite logit (its weights or its state are broken)".into())
        })
    }

    /// Use a second model for speculative generation. The target still
    /// samples and verifies every token. Both models must use identical
    /// token ids and end markers. Each may run on its own backend.
    /// The draft model's own prefix cache and drafting options are ignored.
    pub fn with_draft_model(mut self, draft: Engine) -> Result<Self, EngineError> {
        self.draft_model = Some(DraftModel::new(&self, draft)?);
        // Previously cached target sequences may have an MTP layer enabled.
        self.cache.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        Ok(self)
    }

    /// Enable adaptive suffix drafts on Qwen4 for greedy generation.
    /// Applies when model drafting is enabled and the configuration has no
    /// fixed lookup window. Other models may require a full state snapshot
    /// for each proposal, so they keep the configured policy.
    pub fn with_adaptive_lookup(mut self) -> Self {
        if self.draft_tokens > 0
            && matches!(self.lookup, Lookup::Fixed(0))
            && self.info().architecture == crate::architectures::qwen4exp::Qwen4ExpConfig::ARCHITECTURE
        {
            self.lookup = Lookup::Adaptive;
        }
        self
    }

    /// The backend the model runs on, for messages.
    pub fn device(&self) -> &str {
        &self.device
    }

    pub fn info(&self) -> &ModelInfo {
        self.model.info()
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn context_length(&self) -> usize {
        self.context_length
    }

    /// Whether the model has a chat format (a template).
    pub fn has_chat(&self) -> bool {
        self.chat.is_some()
    }

    /// Render a conversation to prompt tokens, with the parser for the reply.
    pub fn chat_prompt(
        &self,
        conversation: &Conversation,
        id_prefix: &str,
    ) -> Result<(Vec<u32>, Box<dyn OutputParser>), EngineError> {
        self.chat_prompt_bounded(conversation, id_prefix, usize::MAX)
    }

    /// Render a chat prompt, counting an optional BOS against the limit.
    /// A server can stop tokenizing once the context is full, while token
    /// counting endpoints can keep using [`Self::chat_prompt`].
    pub fn chat_prompt_bounded(
        &self,
        conversation: &Conversation,
        id_prefix: &str,
        limit: usize,
    ) -> Result<(Vec<u32>, Box<dyn OutputParser>), EngineError> {
        let chat: &ChatFormat =
            self.chat.as_ref().ok_or_else(|| EngineError::Unsupported("the model has no chat template".into()))?;
        let prompt: Prompt = chat.render(conversation)?;
        let mut tokens: Vec<u32> = Vec::new();
        if self.tokenizer.options().add_bos
            && let Some(bos) = self.tokenizer.bos
        {
            let starts_with_bos: bool = matches!(prompt.segments.first(),
                Some(ertlm_tokenizer::Segment::Scaffold(s)) if s.starts_with(&*String::from_utf8_lossy(self.tokenizer.token_bytes(bos))));
            if !starts_with_bos {
                tokens.push(bos);
            }
        }
        let ids = limit
            .checked_sub(tokens.len())
            .and_then(|room| self.tokenizer.encode_segments_bounded(&prompt.segments, room))
            .ok_or_else(|| EngineError::Request(format!("the chat prompt exceeds the limit of {limit} tokens")))?;
        if tokens.is_empty() {
            tokens = ids;
        } else {
            tokens.extend(ids);
        }
        Ok((tokens, chat.parser(&prompt, conversation, id_prefix)))
    }

    /// Run `request`, passing each piece of generated text to `emit`, which
    /// returns `false` to cancel.
    pub fn generate(
        &self,
        request: &GenerationRequest,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationResult, EngineError> {
        request.validate().map_err(EngineError::Request)?;
        if request.prompt.len() >= self.context_length {
            return Err(EngineError::Request(format!(
                "the prompt has {} tokens; the context length is {}",
                request.prompt.len(),
                self.context_length
            )));
        }
        // Reject a bad suffix before consuming or caching even the first chunk.
        if let Some(id) = request.prompt.iter().find(|&&id| id as usize >= self.info().vocabulary_size) {
            return Err(EngineError::Request(format!("token {id} is outside the vocabulary")));
        }
        let started: Instant = Instant::now();
        let mut usage: Usage = Usage { prompt_tokens: request.prompt.len(), ..Usage::default() };
        if request.cancelled() {
            usage.prompt_seconds = started.elapsed().as_secs_f64();
            return Ok(GenerationResult { finish_reason: FinishReason::Cancelled, stop: None, usage });
        }
        let greedy = !matches!(self.backend, Device::CPU(_))
            && request.sampler.temperature == 0.0
            && !request.sampler.uses_penalties();
        let Some(Ready { mut sequence, mut logits }) = self.prefill(request, greedy, &mut usage)? else {
            usage.prompt_seconds = started.elapsed().as_secs_f64();
            return Ok(GenerationResult { finish_reason: FinishReason::Cancelled, stop: None, usage });
        };
        // Charge the optional second prompt pass to prefill, including
        // on a target prefix hit. Draft state is private to this request.
        let mut draft = self.draft_model.as_ref().and_then(|m| m.start(self, request));
        usage.prompt_seconds = started.elapsed().as_secs_f64();
        let generating: Instant = Instant::now();
        let mut sampler: Sampler = Sampler::new(request.sampler.clone());
        let mut out: Output = Output {
            counts: request.sampler.uses_penalties().then(HashMap::new),
            decoder: StreamDecoder::new(),
            stops: StopMatcher::new(request.stop.clone()),
        };
        let mut proposer = self.lookup.start(request.sampler.temperature == 0.0);
        // Caching, suffix lookup and external drafting can be skipped if
        // their verified history does not fit.
        let mut history =
            if self.caching || proposer.enabled() || draft.is_some() { try_copy(&request.prompt).ok() } else { None };
        // A token sampled while checking guesses, not yet taken.
        let mut pending: Option<u32> = None;
        // After a pass over guesses: how many of its tokens stay. The
        // sequence returns to them at the start of its next step, or before
        // it is kept.
        let mut unwound: Option<usize> = None;
        let finish: FinishReason = loop {
            if request.cancelled() {
                break FinishReason::Cancelled;
            }
            if usage.completion_tokens >= request.max_tokens {
                break FinishReason::Length;
            }
            let token: u32 = match pending.take() {
                Some(t) => t,
                None => Engine::sampled(&mut sampler, &mut logits, out.counts.as_ref())?,
            };
            usage.completion_tokens += 1;
            if let Some(f) = out.take(token, self, request, emit) {
                break f;
            }
            // The last token of an answer is not run: nothing reads what
            // follows it, and a prompt that continues it runs it.
            let position = request.prompt.len() + usage.completion_tokens;
            if usage.completion_tokens >= request.max_tokens || position >= self.context_length {
                break FinishReason::Length;
            }
            // Guesses of the tokens after `token`, checked in one pass: of
            // all that the answer still takes but its last, which is
            // sampled from what the pass leaves and, as above, not run.
            let room: usize =
                (request.max_tokens - usage.completion_tokens - 1).min(self.context_length - position - 1);
            let lookup = history.as_deref().and_then(|tokens| proposer.window(tokens, token, room));
            let from_lookup = lookup.is_some();
            let model_drafts = self.draft_tokens.min(room);
            // One step, one turn: what the last guesses left to undo, the
            // guesses, and the pass over them (or over the token alone).
            let step: FairGuard<'_> = self.steps.lock();
            if request.cancelled() {
                break FinishReason::Cancelled;
            }
            let owed: Option<usize> = unwound.take();
            let ran: Step = self.run(|| -> Result<Step, EngineError> {
                if let Some(kept) = owed {
                    sequence.rewind(kept)?;
                }
                // Guessing is only an optimisation: a failed guess is no guess.
                let mut window: Vec<u32>;
                if let Some(proposal) = lookup {
                    window = proposal;
                } else if model_drafts > 0 {
                    window = if self.draft_model.is_some() {
                        if let (Some(d), Some(ids)) = (draft.as_mut(), history.as_deref()) {
                            match d.propose(ids, token, model_drafts, request) {
                                Ok(guesses) => guesses,
                                Err(_) => {
                                    draft = None;
                                    Vec::new()
                                }
                            }
                        } else {
                            Vec::new()
                        }
                    } else {
                        sequence.draft(token, model_drafts).unwrap_or_default()
                    };
                    window.truncate(model_drafts);
                    if window.is_empty() || window.try_reserve(1).is_err() {
                        return Ok(Step::Plain(Prediction::forward(sequence.as_mut(), &[token], greedy)?));
                    }
                    window.insert(0, token);
                } else {
                    return Ok(Step::Plain(Prediction::forward(sequence.as_mut(), &[token], greedy)?));
                }
                // A sequence that can rewind runs the window tentatively;
                // others are copied first and run the kept tokens again from
                // the copy. Without a copy (memory), no guess is checked.
                if let Some(rows) = Prediction::tentative(sequence.as_mut(), &window, greedy)? {
                    return Ok(Step::Guessed { window, rows, checkpoint: None });
                }
                match sequence.snapshot() {
                    Ok(checkpoint) => {
                        let rows = sequence.forward_all(&window)?.into_iter().map(Prediction::Scores).collect();
                        Ok(Step::Guessed { window, rows, checkpoint: Some(checkpoint) })
                    }
                    Err(_) => Ok(Step::Plain(Prediction::forward(sequence.as_mut(), &[token], greedy)?)),
                }
            })?;
            drop(step);
            let (window, mut rows, checkpoint) = match ran {
                Step::Plain(next) => {
                    logits = next;
                    Self::remember(&mut history, &[token]);
                    continue;
                }
                Step::Guessed { window, rows, checkpoint } => (window, rows, checkpoint),
            };
            if rows.len() != window.len() || rows.iter().any(|row| !row.fits(self.info().vocabulary_size)) {
                return Err(EngineError::Invalid("invalid logits shape for draft verification".into()));
            }
            // Each guess is kept while the token sampled from the real
            // logits before it is the guess; a token is sampled once per
            // place, as without guesses, so the output is the same.
            let mut fed: usize = 1;
            let mut stop: Option<FinishReason> = None;
            for (i, guess) in window[1..].iter().enumerate() {
                if request.cancelled() || usage.completion_tokens >= request.max_tokens {
                    break;
                }
                let sampled: u32 = Engine::sampled(&mut sampler, &mut rows[i], out.counts.as_ref())?;
                usage.drafted_tokens += 1;
                if sampled != *guess {
                    pending = Some(sampled);
                    break;
                }
                usage.accepted_tokens += 1;
                usage.completion_tokens += 1;
                if let Some(f) = out.take(sampled, self, request, emit) {
                    stop = Some(f);
                    break;
                }
                fed += 1;
            }
            if from_lookup {
                proposer.observe(window.len() - 1, fed - 1);
            } else if let (Some(d), Some(ids)) = (&mut draft, &history) {
                d.commit(ids.len() + fed, window.len() - 1, fed - 1);
            }
            match checkpoint {
                None => {
                    unwound = Some(fed);
                    rows.truncate(fed);
                    logits = rows.pop().expect("one row per token");
                }
                Some(_) if fed == window.len() => logits = rows.pop().expect("one row per token"),
                Some(checkpoint) => {
                    // Back to the checkpoint, then the tokens that stay.
                    let step: FairGuard<'_> = self.steps.lock();
                    sequence = checkpoint;
                    logits = self.run(|| Prediction::forward(sequence.as_mut(), &window[..fed], greedy))?;
                    drop(step);
                }
            }
            Self::remember(&mut history, &window[..fed]);
            if let Some(f) = stop {
                break f;
            }
        };
        // The guesses that did not stay are undone for a sequence that is
        // kept only: the answer is complete without it, so a sequence that
        // cannot return to its tokens is dropped, not an error.
        let whole: bool = match unwound.take() {
            None => true,
            Some(kept) => {
                self.caching && history.is_some() && {
                    let step: FairGuard<'_> = self.steps.lock();
                    let rewound: Result<(), EngineError> = self.run(|| sequence.rewind(kept));
                    drop(step);
                    rewound.is_ok()
                }
            }
        };
        let mut finish: FinishReason = finish;
        let (decoder, stops) = (&mut out.decoder, &mut out.stops);
        if matches!(finish, FinishReason::Length | FinishReason::End) {
            // The text still held back, unless it completes a stop text.
            let (rest, stopped) = stops.push(&decoder.finish());
            let rest: String = if stopped {
                finish = FinishReason::Stop;
                rest
            } else {
                rest + &stops.finish()
            };
            if !rest.is_empty() && !emit(&rest) {
                request.cancel.store(true, Ordering::Relaxed);
                finish = FinishReason::Cancelled;
            }
        }
        usage.generation_seconds = generating.elapsed().as_secs_f64();
        if whole
            && let Some(tokens) = history
            && (tokens.len() != request.prompt.len() || tokens.len() < prefix::ENDPOINT)
        {
            self.keep(tokens, sequence);
        }
        Ok(GenerationResult { finish_reason: finish, stop: stops.matched().map(str::to_string), usage })
    }
}
