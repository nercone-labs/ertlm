use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::Args;
use ertlm::{GenerationRequest, SamplerConfig, Usage};

use crate::{Cli, Failure, ModelArgs};

#[derive(Args)]
pub(crate) struct BenchArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Length of the fixed synthetic prompt (default: 512).
    #[arg(long, conflicts_with_all = ["prompt_file", "tokens_file"])]
    prompt_tokens: Option<NonZeroUsize>,
    /// Read a raw UTF-8 prompt, using the same tokenization as `run --raw`.
    #[arg(long, conflicts_with = "tokens_file")]
    prompt_file: Option<PathBuf>,
    /// Read pretokenized IDs separated by whitespace, with no BOS added.
    #[arg(long)]
    tokens_file: Option<PathBuf>,
    /// Tokens to generate in each run.
    #[arg(long, default_value = "128")]
    generate: NonZeroUsize,
    /// Complete untimed runs to warm model pages and device caches.
    #[arg(long, default_value_t = 0)]
    warmup: usize,
    /// Number of measured runs, reusing the loaded model.
    #[arg(long, default_value = "1")]
    repetitions: NonZeroUsize,
    /// Write one JSON object per measured run.
    #[arg(long)]
    json: bool,
}

impl BenchArgs {
    pub(crate) fn run(mut self) -> Result<(), Failure> {
        // Repetitions ordinarily measure a full prefill, even with the same prompt.
        self.model.prefix_cache.get_or_insert(0);
        let engine = self.model.load()?;
        let vocabulary = engine.tokenizer().vocabulary_size();
        let generate = self.generate.get();
        let room = engine.context_length().saturating_sub(generate);
        let prompt = if let Some(path) = &self.prompt_file {
            Cli::raw_tokens(&engine, &std::fs::read_to_string(path)?)
        } else if let Some(path) = &self.tokens_file {
            let contents = std::fs::read_to_string(path)?;
            let mut ids = Vec::new();
            for (index, value) in contents.split_whitespace().enumerate() {
                let id: u32 = value.parse().ok().filter(|&id| (id as usize) < vocabulary).ok_or_else(|| {
                    Failure(format!("{}: invalid token ID at position {}", path.display(), index + 1))
                })?;
                ids.push(id);
            }
            ids
        } else {
            let n = self.prompt_tokens.map_or(512, NonZeroUsize::get);
            Self::check_room(n, generate, room)?;
            // Reduce the position before multiplying so long contexts keep
            // the same sequence without overflowing a 32-bit product.
            let modulus = vocabulary.min(100_000) as u64;
            (0..n).map(|i| (((i as u64 % modulus) * 7919 + 13) % modulus) as u32).collect()
        };
        Self::check_room(prompt.len(), generate, room)?;
        let mut request = GenerationRequest::new(prompt, generate, SamplerConfig::greedy());
        request.ignore_end = true;
        for _ in 0..self.warmup {
            engine.generate(&request, &mut |_| true)?;
        }
        for run in 1..=self.repetitions.get() {
            let result = engine.generate(&request, &mut |_| true)?;
            if result.usage.completion_tokens != generate {
                return Err(Failure(format!(
                    "benchmark run {run} generated {} of {generate} tokens",
                    result.usage.completion_tokens
                )));
            }
            self.report(run, engine.device(), &result.usage);
        }
        Ok(())
    }

    fn check_room(prompt: usize, generate: usize, room: usize) -> Result<(), Failure> {
        if prompt > room {
            return Err(Failure(format!(
                "the context cannot hold {prompt} prompt tokens and {generate} generated tokens"
            )));
        }
        Ok(())
    }

    fn report(&self, run: usize, device: &str, usage: &Usage) {
        let fresh = usage.prompt_tokens - usage.cached_tokens;
        let prefill = fresh as f64 / usage.prompt_seconds.max(1e-9);
        let decode = usage.completion_tokens.saturating_sub(1) as f64 / usage.generation_seconds.max(1e-9);
        if self.json {
            println!(
                "{}",
                serde_json::json!({
                    "run": run,
                    "device": device,
                    "usage": usage,
                    "prefill_tokens_per_second": prefill,
                    "decode_tokens_per_second": decode,
                })
            );
        } else {
            if self.repetitions.get() > 1 {
                println!("run {run}");
            }
            println!("prompt: {fresh} tokens in {:.2}s ({prefill:.1} tok/s)", usage.prompt_seconds);
            if usage.cached_tokens > 0 {
                println!("cached: {} tokens", usage.cached_tokens);
            }
            println!(
                "generate: {} tokens in {:.2}s ({decode:.2} tok/s)",
                usage.completion_tokens, usage.generation_seconds
            );
        }
    }
}
