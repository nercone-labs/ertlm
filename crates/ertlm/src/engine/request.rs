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
