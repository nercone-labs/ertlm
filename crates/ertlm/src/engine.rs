mod config;
mod draft;
mod generation;
mod lookup;
mod prediction;
mod prefix;
mod request;
mod turns;

use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use ertlm_chat::{ChatFormat, Conversation, JinjaFormat, OutputParser, OutputSyntax, Prompt};
use ertlm_compute::{Backend, DeviceOptions};
use ertlm_gguf::{GGUFError, GGUFLimits, GGUFSplit, GGUFValue};
use ertlm_tokenizer::Tokenizer;

pub use self::config::EngineConfig;
use self::draft::DraftModel;
use self::lookup::Lookup;
use self::prefix::PrefixCache;
pub use self::request::{FinishReason, GenerationEvent, GenerationRequest, GenerationResult, StopMatcher, Usage};
use self::turns::FairLock;
use crate::architectures::Architectures;
use crate::architectures::qwen4exp::Qwen4ExpConfig;
use crate::errors::EngineError;
use crate::model::{Model, ModelInfo};
use crate::sampler::SamplerConfig;
use crate::weights::Weights;

/// A loaded model with its tokenizer and chat format, ready to generate.
///
/// Any number of requests can run at once; their steps (a prompt chunk, or
/// a token) take turns in the order they are asked for.
pub struct Engine {
    model: Arc<dyn Model>,
    files: Arc<GGUFSplit>,
    backend: Arc<Backend>,
    tokenizer: Tokenizer,
    chat: Option<ChatFormat>,
    context_length: usize,
    prefill_chunk: usize,
    /// Whether the configuration set the chunk (else the model may run
    /// longer passes while nobody else waits: Sequence::pass_tokens).
    chunk_set: bool,
    /// The tokens a prompt's passes have at most to begin with: fewer after
    /// one ran out of memory (see Engine::prefill).
    pass_limit: AtomicUsize,
    device: String,
    cache: Mutex<PrefixCache>,
    /// Whether the prefix cache keeps anything.
    caching: bool,
    steps: FairLock,
    /// Requests being answered.
    running: AtomicUsize,
    draft_tokens: usize,
    lookup: Lookup,
    draft_model: Option<DraftModel>,
    sampling: SamplerConfig,
    /// See [`Engine::exceeded_context`].
    trained_context: usize,
}

impl Engine {
    pub fn load(config: &EngineConfig) -> Result<Engine, EngineError> {
        if config.draft_tokens.max(config.lookup_draft_tokens.unwrap_or(0)) > EngineConfig::MAX_DRAFT_TOKENS {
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
        // The model would choose tokens that have no text, or not know some of a prompt's.
        let (known, rows) = (tokenizer.vocabulary_size(), weights.split().tensor("token_embd.weight"));
        if let Some(rows) = rows.map(|t| t.info.rows()).filter(|rows| *rows != known as u64) {
            return Err(EngineError::Invalid(format!("a tokenizer of {known} tokens for a model of {rows}")));
        }
        let dense: bool = weights.get("expert_count").and_then(GGUFValue::as_u64).is_none_or(|experts| experts == 0);
        let default =
            if dense { EngineConfig::DEFAULT_PREFILL_CHUNK_DENSE } else { EngineConfig::DEFAULT_PREFILL_CHUNK_GPU };
        let prefill_chunk: usize = config.prefill_chunk.unwrap_or(default);
        // The longest pass: a chunk and a short tail merged into it (see
        // Engine::pass_length), no longer than the context.
        let longest: usize = prefill_chunk.saturating_add(prefill_chunk / 8);
        let longest: usize = config.context_length.map_or(longest, |c| longest.min(c));
        let mut options: DeviceOptions = config.device_options.clone();
        options.kv_positions.get_or_insert(config.context_length.unwrap_or(EngineConfig::DEFAULT_CONTEXT));
        options.prefill_tokens.get_or_insert(longest);
        if dense && longest <= DeviceOptions::DENSE_PASS_TOKENS {
            options.reserve.get_or_insert(DeviceOptions::DENSE_RESERVE);
        }
        let backend = Arc::new(Backend::open(config.device, options)?);
        let prefill_chunk: usize = if config.prefill_chunk.is_none() && backend.is_unified() {
            EngineConfig::DEFAULT_PREFILL_CHUNK_UNIFIED
        } else {
            prefill_chunk
        };
        let device = backend.name();
        let model: Arc<dyn Model> = Architectures::load(&weights, Arc::clone(&backend))?;
        let chat: Option<ChatFormat> = Engine::chat_format(&weights, &tokenizer, config.chat_template.as_deref())?;
        let context_length: usize =
            config.context_length.unwrap_or(model.info().context_length.min(EngineConfig::DEFAULT_CONTEXT));
        if context_length == 0 || prefill_chunk == 0 {
            return Err(EngineError::Request("context length and prefill chunk must be positive".into()));
        }
        // What a model refuses of the context is refused here, not at every request.
        drop(Arc::clone(&model).new_sequence(context_length)?);
        let guesses = model.info().architecture == Qwen4ExpConfig::ARCHITECTURE && config.draft_tokens > 0;
        let lookup = match config.lookup_draft_tokens {
            Some(tokens) => Lookup::Fixed(tokens),
            None if guesses => Lookup::Adaptive,
            None => Lookup::Fixed(0),
        };
        let sampling = SamplerConfig::of_model(weights.split())?;
        // (A scaling that cannot be read is none that this architecture uses.)
        let scaled = weights.yarn().ok().flatten().map_or(0, |y| (y.original_context as f64 * y.factor) as usize);
        let trained_context = model.info().context_length.max(scaled);
        Ok(Engine {
            model,
            files: Arc::clone(weights.split()),
            backend,
            tokenizer,
            chat,
            context_length,
            prefill_chunk,
            chunk_set: config.prefill_chunk.is_some(),
            pass_limit: AtomicUsize::new(usize::MAX),
            device,
            cache: Mutex::new(PrefixCache::new(config.prefix_cache)),
            caching: config.prefix_cache > 0,
            steps: FairLock::new(),
            running: AtomicUsize::new(0),
            draft_tokens: config.draft_tokens,
            lookup,
            sampling,
            trained_context,
            draft_model: None,
        })
    }

    fn chat_format(w: &Weights, t: &Tokenizer, template: Option<&str>) -> Result<Option<ChatFormat>, EngineError> {
        let of_file = w.split().get("tokenizer.chat_template");
        let template: &str = match (template, of_file) {
            (Some(template), _) => template,
            (None, Some(value)) => {
                value.as_str().ok_or_else(|| EngineError::Invalid("tokenizer.chat_template is not a string".into()))?
            }
            (None, None) => return Ok(None),
        };
        // (Of a file with a template of its own the tokenizer asks for them.)
        if w.split().get(Tokenizer::KINDS_KEY).is_none() {
            return Err(EngineError::Invalid(format!(
                "a chat template needs {}, which is missing",
                Tokenizer::KINDS_KEY
            )));
        }
        let pre: &str = w.split().get("tokenizer.ggml.pre").and_then(GGUFValue::as_str).unwrap_or("");
        let text = |token: Option<u32>| -> String {
            token.map(|id| String::from_utf8_lossy(t.token_bytes(id)).into_owned()).unwrap_or_default()
        };
        let specials: Vec<String> = t.special_texts().map(str::to_string).collect();
        let jinja: JinjaFormat = JinjaFormat::new(template, specials, &text(t.bos), &text(t.eos))?;
        Ok(Some(ChatFormat::new(jinja, OutputSyntax::for_gguf_pre(pre))))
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

    /// Run what `wrap` makes of the loaded model instead: a [`Model`] of the
    /// caller's, with the same vocabulary.
    pub fn with_model(mut self, wrap: impl FnOnce(Arc<dyn Model>) -> Arc<dyn Model>) -> Result<Self, EngineError> {
        let model = wrap(Arc::clone(&self.model));
        if model.info().vocabulary_size != self.model.info().vocabulary_size {
            return Err(EngineError::Invalid("a model of another vocabulary".into()));
        }
        self.model = model;
        // (The cached sequences are the former model's.)
        self.cache.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        Ok(self)
    }

    /// How to choose tokens if nobody says: as the model's makers recommend
    /// in its file ([`SamplerConfig::of_model`]).
    pub fn sampling(&self) -> &SamplerConfig {
        &self.sampling
    }

    /// Better devices than [`Engine::device`] that did not open, and why.
    pub fn skipped_devices(&self) -> &[String] {
        self.backend.skipped()
    }

    /// The longest context the model was trained for, or that its rope scaling
    /// makes of it, if [`Engine::context_length`] is longer: answers get worse
    /// beyond it.
    pub fn exceeded_context(&self) -> Option<usize> {
        (self.context_length > self.trained_context).then_some(self.trained_context)
    }

    /// Why the engine cannot answer any more, if its device failed or its model file was written to.
    pub fn failure(&self) -> Option<EngineError> {
        self.backend.failure().map(EngineError::from).or_else(|| self.check_files().err())
    }

    /// Weights are read from the file while the model runs. One that was written to holds
    /// others, and is no model any more.
    fn check_files(&self) -> Result<(), EngineError> {
        match self.files.check_unchanged() {
            Err(error @ GGUFError::Changed(_)) => Err(error.into()),
            // (A path that cannot be looked at says nothing of the open file.)
            _ => Ok(()),
        }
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

    /// Whether the tool calls of the model are found in its output.
    pub fn reads_tool_calls(&self) -> bool {
        self.chat.as_ref().is_some_and(|chat| chat.syntax().reads_tool_calls())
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
}
