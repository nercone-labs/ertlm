//! `ertlm`: run, chat with, serve and benchmark GGUF models.

// They end the program when nobody reads: see `Console`.
#![deny(clippy::print_stderr, clippy::print_stdout)]

mod bench;

use std::borrow::Cow;
use std::io::{BufRead, IsTerminal, Write};
use std::net::IpAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};

use ertlm::gguf::{GGUFLimits, GGUFSplit};
use ertlm::{DeviceChoice, DeviceOptions, Engine, EngineConfig, GenerationRequest, GenerationResult, SamplerConfig};
use ertlm_chat::{ChatEvent, Conversation, Message, OutputParser, Role};
use ertlm_server::{APIServer, Generations, ServerOptions};

#[derive(Parser)]
#[command(name = "ertlm", version, about = "ErtLM: an efficient runtime for large language models")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show a model file's metadata and tensors.
    Info {
        /// The GGUF file (any shard of a split model).
        model: PathBuf,
        /// List every tensor.
        #[arg(long)]
        tensors: bool,
        /// Open only this file, even if it is a shard of a split.
        #[arg(long)]
        single_file: bool,
    },
    /// Answer one prompt.
    Run {
        #[command(flatten)]
        model: ModelArgs,
        #[command(flatten)]
        sampling: SamplingArgs,
        #[command(flatten)]
        chat: ChatArgs,
        /// The prompt; read from standard input when absent.
        #[arg(short, long)]
        prompt: Option<String>,
        /// Continue the prompt as raw text instead of as a chat message.
        #[arg(long, conflicts_with_all = ["no_think", "show_thinking"])]
        raw: bool,
    },
    /// Talk with a model in the terminal.
    Chat {
        #[command(flatten)]
        model: ModelArgs,
        #[command(flatten)]
        sampling: SamplingArgs,
        #[command(flatten)]
        chat: ChatArgs,
        /// A system message for the conversation.
        #[arg(long)]
        system: Option<String>,
    },
    /// Serve the ErtLM, OpenAI-compatible and Anthropic-compatible HTTP APIs.
    Serve {
        #[command(flatten)]
        model: ModelArgs,
        #[command(flatten)]
        sampling: SamplingArgs,
        /// The address to listen on (`::` for every interface).
        #[arg(long, default_value = "127.0.0.1")]
        host: IpAddr,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// The model name clients see; the file name by default.
        #[arg(long)]
        model_id: Option<String>,
        /// An API key clients must send (repeatable). Better given comma-separated in ERTLM_API_KEYS: other users of the machine can read a program's arguments.
        #[arg(long = "api-key")]
        api_keys: Vec<String>,
        /// The most generations accepted at once, running or waiting; more get 429.
        #[arg(long, default_value_t = ServerOptions::DEFAULT_MAX_PENDING)]
        max_pending: usize,
        /// Without API keys: a host name, besides localhost and addresses, that requests may be sent to (repeatable; `*` for any).
        #[arg(long = "allowed-host", value_name = "NAME")]
        allowed_hosts: Vec<String>,
        /// Without API keys: an origin (`scheme://host[:port]`), besides the server's own, whose pages and browser extensions may send requests (repeatable; `*` for any).
        #[arg(long = "allowed-origin", value_name = "ORIGIN")]
        allowed_origins: Vec<String>,
        /// Seconds after which a response with nothing to send sends a byte, to notice a client that left (0: never).
        #[arg(long, default_value_t = ServerOptions::DEFAULT_HEARTBEAT)]
        heartbeat: f64,
        /// Seconds a request's body has to arrive; a slower one is answered 408 (0: no limit).
        #[arg(long, default_value_t = ServerOptions::DEFAULT_BODY_TIMEOUT)]
        body_timeout: f64,
        /// Seconds a client has to take each piece (up to 64 KiB) of an answer that waits for it; it then counts as gone (0: no limit).
        #[arg(long, default_value_t = ServerOptions::DEFAULT_WRITE_TIMEOUT)]
        write_timeout: f64,
        /// Do not serve the web interface at `/`.
        #[arg(long)]
        no_ui: bool,
    },
    /// Measure prompt processing and generation speed.
    Bench(bench::BenchArgs),
}

#[derive(Args)]
struct ModelArgs {
    /// The GGUF file (any shard of a split model).
    model: PathBuf,
    /// Open only this file, even if it is a shard of a split.
    #[arg(long)]
    single_file: bool,
    /// CPU threads. Zero uses one per physical core.
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Longest sequence to serve, prompt and output together.
    #[arg(long)]
    context: Option<usize>,
    /// Replace a metadata value of the model: KEY=TYPE:VALUE with TYPE int, float, bool or str (repeatable; e.g. qwen35.rope.scaling.type=str:yarn).
    #[arg(long, value_name = "KEY=TYPE:VALUE", value_parser = |s: &str| ertlm::MetadataOverride::parse(s).map_err(|e| e.to_string()))]
    override_kv: Vec<ertlm::MetadataOverride>,
    /// Prompt tokens per pass (default: 512 on the CPU and on GPUs that share its memory; on others 1024, for models
    /// with experts 4096, or up to 16384 for Qwen4 as its memory allows).
    #[arg(long)]
    prefill_chunk: Option<usize>,
    /// A Jinja chat template file to use instead of the model's.
    #[arg(long)]
    chat_template: Option<PathBuf>,
    /// Multiply few tokens with f32 activations instead of 8-bit ones on the CPU (slower, closer to the model's arithmetic).
    #[arg(long)]
    exact: bool,
    /// Maximum guesses per step, adaptive for a separate draft model (0 to 64).
    #[arg(long, default_value_t = ertlm::EngineConfig::DEFAULT_DRAFT_TOKENS)]
    draft: usize,
    /// Separate GGUF model for proposals. Token bytes, types and end markers must match.
    /// Requires a positive --draft. Both models are kept in memory.
    #[arg(long, value_name = "GGUF")]
    draft_model: Option<PathBuf>,
    /// Backend for the draft model (defaults to CPU).
    #[arg(long, requires = "draft_model", value_parser = DeviceChoice::parse)]
    draft_device: Option<DeviceChoice>,
    /// Verify N suffix guesses at most (0: off, omitted: adaptive for greedy Qwen4 with drafting).
    #[arg(long)]
    lookup_draft: Option<usize>,
    /// Prompt states kept for reuse (default: 4; 0 for bench). Requests with different API keys never share them.
    #[arg(long)]
    prefix_cache: Option<usize>,
    /// GiB of GPU memory to keep free for caches and work buffers; weights that do not fit stay in RAM
    /// (default: 1.25 for models without experts in passes of up to 1024 tokens, else 2.5).
    #[arg(long)]
    gpu_reserve: Option<f64>,
    /// Keep 16-bit float matrices as they are on the GPU instead of storing them as Q8_0 (more memory, slower).
    #[arg(long)]
    gpu_full_weights: bool,
    /// Keep F16/BF16 matrices up to this size in MiB at original precision on the GPU.
    #[arg(long, default_value_t = 0, conflicts_with = "gpu_full_weights")]
    gpu_keep_mib: usize,
    /// Pin the experts in RAM for the GPU: always, never, or auto (on Linux, when at least 16 GiB and a quarter of the RAM stay unpinned).
    #[arg(long, default_value = "auto", value_parser = ["auto", "always", "never"])]
    gpu_pin_experts: String,
    /// Tokens from which a product of a matrix left in RAM (no room on the GPU) runs on the GPU, the matrix copied there; fewer run on the CPU.
    #[arg(long, default_value_t = DeviceOptions::DEFAULT_COPY_TOKENS)]
    gpu_copy_tokens: usize,
    /// Time every GPU operation (slower) and print a table when done.
    #[arg(long)]
    gpu_profile: bool,
    /// GiB of the GPU's memory to use at most (default: what is free, or what Metal recommends).
    #[arg(long)]
    gpu_memory: Option<f64>,
    /// Directory to keep the kernels compiled for HIP in, which takes seconds each time without. Nothing is written if unset.
    #[arg(long, value_name = "DIR")]
    gpu_cache: Option<PathBuf>,
    /// How key/value caches store keys and values: q8 (8 bits), or f16 (twice the memory, no measurable gain).
    #[arg(long, default_value = "q8", value_parser = ertlm::KVType::parse)]
    kv_cache: ertlm::KVType,
    /// GiB of GPU memory that key/value caches leave free for work buffers; pages beyond go to pinned RAM.
    #[arg(long, default_value_t = DeviceOptions::DEFAULT_KV_FLOOR as f64 / (1u64 << 30) as f64)]
    gpu_kv_floor: f64,
    /// Positions of key/value cache that routed experts leave GPU memory for (default: the context length).
    #[arg(long)]
    gpu_kv_positions: Option<usize>,
    /// Where to run: auto (the best GPU, else the CPU), cpu, gpu (the best GPU), or vulkan, cuda, hip or metal; :N for number N, counted from 0 (gpu:1 is the second).
    #[arg(long, default_value = "auto", value_parser = DeviceChoice::parse)]
    device: DeviceChoice,
}

#[derive(Args)]
struct SamplingArgs {
    /// 0 always takes the most likely token. What is not given is as the model file recommends.
    #[arg(long)]
    temperature: Option<f32>,
    #[arg(long)]
    top_k: Option<usize>,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    min_p: Option<f32>,
    #[arg(long)]
    presence_penalty: Option<f32>,
    #[arg(long)]
    frequency_penalty: Option<f32>,
    #[arg(long)]
    repetition_penalty: Option<f32>,
    #[arg(long)]
    seed: Option<u64>,
}

#[derive(Args)]
struct ChatArgs {
    /// The most tokens to generate per answer.
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Ask the model not to think first.
    #[arg(long)]
    no_think: bool,
    /// Print the model's reasoning (to standard error).
    #[arg(long)]
    show_thinking: bool,
}

/// Text on the standard output and the standard error, which may close before
/// the text ends (`ertlm run … | head`).
///
/// Models and their files are not trusted to control a terminal (its title,
/// its clipboard, what it showed before): there control characters are shown
/// as what they are. Files and other programs get the text as it is.
struct Console;

impl Console {
    /// What of the control characters text is made of.
    const LAYOUT: &'static [char] = &['\n', '\t'];

    /// Whether the text arrived.
    fn show(text: &str) -> bool {
        Console::write(std::io::stdout().lock(), text).is_ok()
    }

    /// Text on the standard error, for whoever still reads it.
    fn note(text: &str) {
        let _ = Console::write(std::io::stderr().lock(), text);
    }

    fn write(mut out: impl Write + IsTerminal, text: &str) -> std::io::Result<()> {
        let text: Cow<'_, str> =
            if out.is_terminal() { Console::visible(text, Console::LAYOUT) } else { Cow::Borrowed(text) };
        out.write_all(text.as_bytes())?;
        out.flush()
    }

    /// `text` with its control characters (C0, DEL and C1) but those of `kept`
    /// written out, as `\u{1b}`. Each by itself, so that text may come in pieces.
    fn visible<'a>(text: &'a str, kept: &[char]) -> Cow<'a, str> {
        let hidden = |c: char| c.is_control() && !kept.contains(&c);
        if !text.contains(hidden) {
            return Cow::Borrowed(text);
        }
        let mut out: String = String::with_capacity(text.len() + 16);
        for c in text.chars() {
            if hidden(c) { out.extend(c.escape_default()) } else { out.push(c) }
        }
        Cow::Owned(out)
    }

    /// A name from a model file, on one line.
    fn name(text: &str) -> Cow<'_, str> {
        Console::visible(text, &[])
    }
}

/// What a failed command prints.
struct Failure(String);

impl<E: std::fmt::Display> From<E> for Failure {
    fn from(e: E) -> Failure {
        Failure(e.to_string())
    }
}

impl ModelArgs {
    /// `size` GiB in bytes.
    fn gib(option: &str, size: f64) -> Result<usize, Failure> {
        if !(0.0..1e6).contains(&size) {
            return Err(Failure(format!("{option} {size} is out of range")));
        }
        Ok((size * (1u64 << 30) as f64) as usize)
    }

    fn device_options(&self) -> Result<DeviceOptions, Failure> {
        let memory = self.gpu_memory.map(|size| ModelArgs::gib("--gpu-memory", size)).transpose()?;
        if memory == Some(0) {
            return Err(Failure("--gpu-memory must be more than 0".into()));
        }
        Ok(DeviceOptions {
            reserve: self.gpu_reserve.map(|size| ModelArgs::gib("--gpu-reserve", size)).transpose()?,
            compact_weights: !self.gpu_full_weights,
            keep_bytes: self
                .gpu_keep_mib
                .checked_mul(1 << 20)
                .ok_or_else(|| Failure("--gpu-keep-mib is out of range".into()))?,
            pin_experts: match self.gpu_pin_experts.as_str() {
                "always" => Some(true),
                "never" => Some(false),
                _ => None,
            },
            copy_tokens: self.gpu_copy_tokens,
            profile: self.gpu_profile,
            kv_type: self.kv_cache,
            kv_floor: ModelArgs::gib("--gpu-kv-floor", self.gpu_kv_floor)?,
            kv_positions: self.gpu_kv_positions,
            memory,
            cache: self.gpu_cache.clone(),
            threads: (self.threads > 0).then_some(self.threads),
            exact: self.exact,
            ..DeviceOptions::default()
        })
    }

    fn load(&self) -> Result<Engine, Failure> {
        let mut config: EngineConfig = EngineConfig::new(self.model.clone());
        config.single_file = self.single_file;
        config.context_length = self.context;
        config.metadata_overrides = self.override_kv.clone();
        config.prefill_chunk = self.prefill_chunk;
        config.device = self.device;
        config.prefix_cache = self.prefix_cache.unwrap_or(config.prefix_cache);
        config.draft_tokens = self.draft;
        config.lookup_draft_tokens = self.lookup_draft;
        config.device_options = self.device_options()?;
        if let Some(path) = &self.chat_template {
            use std::io::Read;
            let limit = ertlm_chat::JinjaFormat::MAX_SOURCE_BYTES;
            let mut template = String::new();
            std::fs::File::open(path)?.take(limit as u64 + 1).read_to_string(&mut template)?;
            if template.len() > limit {
                return Err(Failure(format!("--chat-template exceeds {limit} bytes")));
            }
            config.chat_template = Some(template);
        }
        let started: Instant = Instant::now();
        // Load the proposer first so target placement accounts for its
        // allocations when they share a discrete device.
        if self.draft.max(self.lookup_draft.unwrap_or(0)) > EngineConfig::MAX_DRAFT_TOKENS {
            return Err(Failure(format!("at most {} draft tokens are allowed", EngineConfig::MAX_DRAFT_TOKENS)));
        }
        let draft = if let Some(path) = &self.draft_model {
            if self.draft == 0 {
                return Err(Failure("--draft-model requires --draft greater than zero".into()));
            }
            let mut options = EngineConfig::new(path.clone());
            options.context_length = config.context_length;
            options.device = self.draft_device.unwrap_or(DeviceChoice::CPU);
            options.device_options = DeviceOptions {
                memory: config.device_options.memory,
                cache: config.device_options.cache.clone(),
                reserve: config.device_options.reserve,
                threads: config.device_options.threads,
                kv_type: config.device_options.kv_type,
                ..DeviceOptions::default()
            };
            options.prefix_cache = 0;
            options.draft_tokens = 0;
            let draft = Engine::load(&options)?;
            Console::note(&format!(
                "drafting with {} on {} (up to {} tokens)\n",
                Console::name(draft.info().name.as_deref().unwrap_or("model")),
                draft.device(),
                self.draft
            ));
            Some(draft)
        } else {
            None
        };
        let mut engine = Engine::load(&config)?;
        if let Some(draft) = draft {
            engine = engine.with_draft_model(draft)?;
        }
        for device in engine.skipped_devices() {
            Console::note(&format!("warning: did not open {device}\n"));
        }
        if let Some(trained) = engine.exceeded_context() {
            Console::note(&format!(
                "warning: the model was trained for {trained} tokens; answers get worse beyond them (docs/cli.md, Longer contexts)\n"
            ));
        }
        let info = engine.info();
        Console::note(&format!(
            "loaded {} ({}, {:.2} GiB) on {} in {:.1}s; context {}\n",
            Console::name(info.name.as_deref().unwrap_or("model")),
            info.architecture,
            info.tensor_bytes as f64 / (1u64 << 30) as f64,
            engine.device(),
            started.elapsed().as_secs_f64(),
            engine.context_length()
        ));
        Ok(engine)
    }
}

impl SamplingArgs {
    /// Refuse values that no model takes.
    fn check(&self) -> Result<(), Failure> {
        self.config(&SamplerConfig::default()).map(drop)
    }

    /// These values, and `usual` for those not given.
    fn config(&self, usual: &SamplerConfig) -> Result<SamplerConfig, Failure> {
        let mut c: SamplerConfig = usual.clone();
        let set = |target: &mut f32, value: Option<f32>| {
            if let Some(v) = value {
                *target = v;
            }
        };
        set(&mut c.temperature, self.temperature);
        set(&mut c.top_p, self.top_p);
        set(&mut c.min_p, self.min_p);
        set(&mut c.presence_penalty, self.presence_penalty);
        set(&mut c.frequency_penalty, self.frequency_penalty);
        set(&mut c.repetition_penalty, self.repetition_penalty);
        if let Some(k) = self.top_k {
            c.top_k = k;
        }
        c.seed = self.seed;
        c.validate().map_err(Failure)?;
        Ok(c)
    }
}

impl Cli {
    fn run(self) -> Result<(), Failure> {
        match self.command {
            Command::Info { model, tensors, single_file } => Cli::info(&model, tensors, single_file),
            Command::Run { model, sampling, chat, prompt, raw } => {
                let prompt: String = match prompt {
                    Some(p) => p,
                    None => std::io::read_to_string(std::io::stdin())?,
                };
                sampling.check()?;
                let engine: Engine = model.load()?;
                let sampler: SamplerConfig = sampling.config(engine.sampling())?;
                if raw || !engine.has_chat() {
                    let tokens: Vec<u32> = Cli::raw_tokens(&engine, &prompt);
                    let request: GenerationRequest = Cli::request(&engine, tokens, &chat, sampler)?;
                    let result: GenerationResult = engine.generate(&request, &mut Console::show)?;
                    Console::show("\n");
                    Cli::report(&result);
                } else {
                    let mut conversation: Conversation = Cli::conversation(&chat);
                    conversation.messages.push(Message::text(Role::User, &prompt));
                    Cli::answer(&engine, &conversation, &chat, &sampler)?;
                }
                Ok(())
            }
            Command::Chat { model, sampling, chat, system } => {
                sampling.check()?;
                let engine: Engine = model.load()?;
                if !engine.has_chat() {
                    return Err(Failure("the model has no chat template (give one with --chat-template)".into()));
                }
                let sampler: SamplerConfig = sampling.config(engine.sampling())?;
                let mut conversation: Conversation = Cli::conversation(&chat);
                if let Some(system) = system {
                    conversation.messages.push(Message::text(Role::System, &system));
                }
                Console::note("type a message; an empty line or end of input quits\n");
                let stdin = std::io::stdin();
                loop {
                    Console::note("> ");
                    let mut line: Vec<u8> = Vec::new();
                    stdin.lock().read_until(b'\n', &mut line)?;
                    let Ok(line) = String::from_utf8(line) else {
                        Console::note("error: the message is not valid UTF-8\n");
                        continue;
                    };
                    if line.trim().is_empty() {
                        return Ok(());
                    }
                    conversation.messages.push(Message::text(Role::User, line.trim_end()));
                    match Cli::answer(&engine, &conversation, &chat, &sampler) {
                        Ok(reply) => conversation.messages.push(reply),
                        // (Of a device that failed nothing more can be asked.)
                        Err(failure) if engine.failure().is_some() => return Err(failure),
                        // The conversation goes on without the message, which may be too long for it.
                        Err(Failure(message)) => {
                            Console::note(&format!("error: {message}\n"));
                            conversation.messages.pop();
                        }
                    }
                }
            }
            Command::Serve {
                model,
                sampling,
                host,
                port,
                model_id,
                mut api_keys,
                max_pending,
                allowed_hosts,
                allowed_origins,
                heartbeat,
                body_timeout,
                write_timeout,
                no_ui,
            } => {
                // A variable that is set names the keys: one that names
                // none, or an empty one, must not quietly mean "no keys".
                match std::env::var("ERTLM_API_KEYS") {
                    Ok(keys) => {
                        for key in keys.split(',').map(str::trim) {
                            if key.is_empty() {
                                return Err(Failure(
                                    "ERTLM_API_KEYS holds an empty key (unset it to serve without keys)".into(),
                                ));
                            }
                            api_keys.push(key.to_string());
                        }
                    }
                    Err(std::env::VarError::NotPresent) => {}
                    Err(std::env::VarError::NotUnicode(_)) => {
                        return Err(Failure("ERTLM_API_KEYS is not valid UTF-8".into()));
                    }
                }
                let id: String = model_id.unwrap_or_else(|| {
                    model.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into())
                });
                let mut options: ServerOptions = ServerOptions::new(id);
                sampling.check()?;
                options.api_keys = api_keys;
                options.address = host;
                options.max_pending = max_pending;
                options.allowed_hosts = allowed_hosts;
                options.allowed_origins = allowed_origins;
                options.heartbeat = heartbeat;
                options.body_timeout = body_timeout;
                options.write_timeout = write_timeout;
                options.web_ui = !no_ui;
                if !host.is_loopback() && options.api_keys.is_empty() {
                    Console::note(&format!(
                        "warning: serving on {host} without an API key; anyone who can reach it can use it\n"
                    ));
                }
                options.validate().map_err(Failure)?;
                APIServer::check_port(&options, port)?;
                let engine: Arc<Engine> = Arc::new(model.load()?);
                options.sampler = sampling.config(engine.sampling())?;
                let runtime: tokio::runtime::Runtime =
                    tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
                let served: Result<(), Failure> = runtime.block_on(async move {
                    let server: APIServer = APIServer::new(engine, options).map_err(Failure)?;
                    let (generations, pending) = (server.generations(), server.pending());
                    let handle = server.serve(&[soyokaze::Port::TCP(port)]).await?;
                    // The port that was bound (port 0 asks for any).
                    let bound: u16 = handle.address().map_or(port, |address| address.port());
                    Console::note(&format!(
                        "serving on http://{}:{bound}/\n",
                        if host.is_ipv6() { format!("[{host}]") } else { host.to_string() }
                    ));
                    Cli::stop_signal().await?;
                    Console::note("shutting down (a second signal stops at once)\n");
                    // Answers nobody will wait for are not generated.
                    generations.cancel();
                    // Generations stop between two steps; one in a step that takes longer
                    // than this is left to end with the process.
                    let last = async {
                        handle.close(Some(Generations::DRAIN_TIMEOUT.as_secs_f64())).await;
                        let end = tokio::time::Instant::now() + Duration::from_secs_f64(Cli::STEP_SECONDS);
                        while pending.load(Ordering::Acquire) > 0 && tokio::time::Instant::now() < end {
                            tokio::time::sleep(Duration::from_millis(20)).await;
                        }
                    };
                    tokio::select! {
                        () = last => {}
                        signal = Cli::stop_signal() => {
                            // As a process that the signal ended.
                            std::process::exit(128 + signal?);
                        }
                    }
                    Ok::<(), Failure>(())
                });
                runtime.shutdown_background();
                served
            }
            Command::Bench(args) => args.run(),
        }
    }

    /// Seconds a closed server then waits for the step a generation is in.
    const STEP_SECONDS: f64 = 5.0;
    /// The numbers of the signals that stop the server (POSIX's).
    const INTERRUPT: i32 = 2;
    const TERMINATE: i32 = 15;

    /// Wait for the signal that asks the server to stop, and give its
    /// number: an interrupt (Ctrl-C) or a termination request (what
    /// service managers and containers send).
    async fn stop_signal() -> std::io::Result<i32> {
        let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        tokio::select! {
            interrupted = tokio::signal::ctrl_c() => interrupted.map(|()| Cli::INTERRUPT),
            _ = terminate.recv() => Ok(Cli::TERMINATE),
        }
    }

    fn info(path: &PathBuf, tensors: bool, single_file: bool) -> Result<(), Failure> {
        let split: GGUFSplit = if single_file {
            GGUFSplit::open_paths(std::slice::from_ref(path), GGUFLimits::default())?
        } else {
            GGUFSplit::open(path)?
        };
        let written = Cli::write_info(&split, tensors, &mut std::io::stdout().lock());
        match written {
            // (Whoever read it has seen enough.)
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
            written => Ok(written?),
        }
    }

    fn write_info(split: &GGUFSplit, tensors: bool, out: &mut impl std::io::Write) -> std::io::Result<()> {
        for (key, value) in split.metadata() {
            let name: Cow<'_, str> = Console::name(key);
            if key.starts_with("tokenizer.ggml.") && value.as_array().is_some() {
                writeln!(out, "{name} = [{} entries]", value.as_array().map(|a| a.len()).unwrap_or(0))?;
            } else if key == "tokenizer.chat_template" {
                writeln!(out, "{name} = <{} bytes>", value.as_str().map(str::len).unwrap_or(0))?;
            } else {
                writeln!(out, "{name} = {value}")?;
            }
        }
        let count: usize = split.tensors().count();
        if tensors {
            for t in split.tensors() {
                writeln!(
                    out,
                    "{:48} {:8} {:?}",
                    Console::name(&t.info.name),
                    t.info.element_type.name(),
                    t.info.dimensions
                )?;
            }
        }
        writeln!(
            out,
            "{} file(s), {count} tensors, {:.2} GiB",
            split.files().len(),
            split.tensor_bytes() as f64 / (1u64 << 30) as f64
        )?;
        Ok(())
    }

    fn conversation(chat: &ChatArgs) -> Conversation {
        Conversation {
            messages: Vec::new(),
            tools: Vec::new(),
            thinking: if chat.no_think { Some(false) } else { None },
            reasoning_effort: None,
            preserve_thinking: None,
            add_generation_prompt: true,
            extra: Default::default(),
        }
    }

    fn raw_tokens(engine: &Engine, text: &str) -> Vec<u32> {
        let tokenizer = engine.tokenizer();
        let mut tokens: Vec<u32> = Vec::new();
        if tokenizer.options().add_bos
            && let Some(bos) = tokenizer.bos
        {
            tokens.push(bos);
        }
        tokens.extend(tokenizer.encode_with_specials(text));
        tokens
    }

    fn request(
        engine: &Engine,
        prompt: Vec<u32>,
        chat: &ChatArgs,
        sampler: SamplerConfig,
    ) -> Result<GenerationRequest, Failure> {
        let room: usize = engine.context_length().saturating_sub(prompt.len());
        if room == 0 {
            return Err(Failure(format!(
                "the prompt has {} tokens; the context is {}",
                prompt.len(),
                engine.context_length()
            )));
        }
        let request: GenerationRequest =
            GenerationRequest::new(prompt, chat.max_tokens.unwrap_or(room).min(room), sampler);
        request.validate().map_err(Failure)?;
        Ok(request)
    }

    /// Generate the assistant's next message, printing it as it streams.
    fn answer(
        engine: &Engine,
        conversation: &Conversation,
        chat: &ChatArgs,
        sampler: &SamplerConfig,
    ) -> Result<Message, Failure> {
        let (prompt, mut parser): (Vec<u32>, Box<dyn OutputParser>) = engine.chat_prompt(conversation, "call_")?;
        let request: GenerationRequest = Cli::request(engine, prompt, chat, sampler.clone())?;
        let mut reply: Message = Message::text(Role::Assistant, "");
        reply.content.clear();
        let mut content: String = String::new();
        // Whether somebody still reads the answer.
        let mut open: bool = true;
        let mut show = |event: ChatEvent, content: &mut String, reply: &mut Message| -> bool {
            match event {
                ChatEvent::Reasoning(t) => {
                    if chat.show_thinking {
                        Console::note(&t);
                    }
                    reply.reasoning.get_or_insert_with(String::new).push_str(&t);
                }
                ChatEvent::Content(t) => {
                    open &= Console::show(&t);
                    content.push_str(&t);
                }
                ChatEvent::ToolCall(c) => {
                    let arguments = serde_json::Value::Object(c.arguments.clone());
                    open &= Console::show(&format!("[tool call {}: {arguments}]\n", c.name));
                    reply.tool_calls.push(c);
                }
            }
            open
        };
        let result: GenerationResult = engine.generate(&request, &mut |text: &str| {
            parser.push(text).into_iter().fold(true, |_, event| show(event, &mut content, &mut reply))
        })?;
        for event in parser.finish() {
            show(event, &mut content, &mut reply);
        }
        Console::show("\n");
        Cli::report(&result);
        reply.content.push(ertlm_chat::ContentPart::Text(content));
        Ok(reply)
    }

    fn report(result: &GenerationResult) {
        let u = &result.usage;
        let speed = |speed: Option<f64>| speed.map_or(String::new(), |speed| format!(" at {speed:.1} tok/s"));
        Console::note(&format!(
            "[{:?}: prompt {} tokens ({} cached){}, {} tokens{}]\n",
            result.finish_reason,
            u.prompt_tokens,
            u.cached_tokens,
            speed(u.prompt_tokens_per_second()),
            u.completion_tokens,
            speed(u.generation_tokens_per_second())
        ));
    }
}

fn main() -> ExitCode {
    match Cli::parse().run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure(message)) => {
            Console::note(&format!("error: {message}\n"));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Console;

    #[test]
    fn a_terminal_is_shown_control_characters_as_text() {
        // ISO/IEC 6429: C0 (with ESC, which begins sequences), DEL, and C1 (with CSI and OSC as one character).
        for code in (0..0x20).chain(0x7f..0xa0) {
            let c: char = char::from_u32(code).unwrap();
            let text: String = format!("a{c}b");
            let shown = Console::visible(&text, Console::LAYOUT);
            if c == '\n' || c == '\t' {
                assert_eq!(shown, text);
            } else {
                assert!(shown.len() > 3 && !shown.contains(char::is_control), "{shown:?}");
            }
            // A name stays on its line, too.
            assert!(!Console::name(&text).contains(char::is_control));
        }
        for text in ["", "plain", "é 日本語 🙂", "a\u{a0}b", "C:\\x \"y\""] {
            assert_eq!(Console::name(text), text);
        }
        // In pieces as in one.
        let sequence: &str = "x\u{1b}]52;c;aGk=\u{7}y";
        let pieces: String =
            sequence.chars().map(|c| Console::visible(&c.to_string(), Console::LAYOUT).into_owned()).collect();
        assert_eq!(pieces, Console::visible(sequence, Console::LAYOUT));
    }
}
