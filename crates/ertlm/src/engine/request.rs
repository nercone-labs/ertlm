use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;

use crate::sampler::SamplerConfig;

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
    /// Whose request it is, as far as the prefix cache goes: only requests of the
    /// same scope continue each other's sequences. How long an answer takes tells
    /// whether its prompt was there before, which strangers must not learn.
    pub cache_scope: u64,
}

/// What a generation tells while it runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GenerationEvent<'a> {
    /// A pass over the prompt is done: `processed` of its `total` tokens are,
    /// `cached` of which came from a recent request.
    Prompt { total: usize, cached: usize, processed: usize },
    /// The next piece of the answer, and the tokens generated so far.
    Text { text: &'a str, tokens: usize },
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
    /// Prompt tokens that were computed: the others, unless the request was cancelled
    /// before its answer began.
    pub processed_tokens: usize,
    pub completion_tokens: usize,
    /// Tokens guessed by prompt lookup, a draft model or the model's prediction layers, and how
    /// many of them were right (each right guess saved a pass of the model).
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    /// Seconds spent on the prompt and on the answer, without `waiting_seconds`.
    pub prompt_seconds: f64,
    pub generation_seconds: f64,
    /// Seconds the request waited: for the steps of other requests, and for
    /// whoever takes its text.
    pub waiting_seconds: f64,
    /// Seconds from the start to the first token, waiting included.
    pub first_token_seconds: Option<f64>,
}

impl Usage {
    /// The part of the prompt that was reused, from 0 to 1. (What a cancelled request never came
    /// to is no part of it.)
    pub fn cache_hit_rate(&self) -> f64 {
        self.cached_tokens as f64 / (self.cached_tokens + self.processed_tokens).max(1) as f64
    }

    /// Prompt tokens computed per second; `None` if there were none.
    pub fn prompt_tokens_per_second(&self) -> Option<f64> {
        Usage::rate(self.processed_tokens, self.prompt_seconds)
    }

    /// Tokens generated per second. The first one comes with the prompt and
    /// does not count; `None` if there was no other.
    pub fn generation_tokens_per_second(&self) -> Option<f64> {
        Usage::rate(self.completion_tokens.saturating_sub(1), self.generation_seconds)
    }

    /// The part of the guesses that was right, from 0 to 1; `None` without guesses.
    pub fn draft_acceptance_rate(&self) -> Option<f64> {
        (self.drafted_tokens > 0).then_some(self.accepted_tokens as f64 / self.drafted_tokens as f64)
    }

    fn rate(tokens: usize, seconds: f64) -> Option<f64> {
        (tokens > 0 && seconds > 0.0).then_some(tokens as f64 / seconds)
    }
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
            cache_scope: 0,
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
