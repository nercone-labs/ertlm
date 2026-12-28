//! What the APIs tell of a generation beside its answer, and what a server did so
//! far.

use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use serde_json::{Value, json};

use ertlm::{EngineError, FinishReason, GenerationResult, Usage};

/// The speeds and rates of one generation, in the same form in every API
/// (`timings`).
pub struct Timings;

impl Timings {
    /// Rates are from 0 to 1. What there was nothing to measure of is `null`.
    pub fn json(usage: &Usage) -> Value {
        json!({
            "cache_hit_rate": usage.cache_hit_rate(),
            "cached_tokens": usage.cached_tokens,
            "processed_prompt_tokens": usage.processed_tokens,
            "prompt_seconds": usage.prompt_seconds,
            "prompt_tokens_per_second": usage.prompt_tokens_per_second(),
            "generated_tokens": usage.completion_tokens,
            "generation_seconds": usage.generation_seconds,
            "generation_tokens_per_second": usage.generation_tokens_per_second(),
            "time_to_first_token_seconds": usage.first_token_seconds,
            "waiting_seconds": usage.waiting_seconds,
            "drafted_tokens": usage.drafted_tokens,
            "accepted_tokens": usage.accepted_tokens,
            "draft_acceptance_rate": usage.draft_acceptance_rate(),
        })
    }
}

/// The generations of a server since it started.
pub struct Statistics {
    started: Instant,
    totals: Mutex<Totals>,
}

#[derive(Clone, Default)]
struct Totals {
    completed: u64,
    cancelled: u64,
    failed: u64,
    /// The sums of every count and time.
    usage: Usage,
    /// Generated tokens without the first of each answer.
    steps: usize,
}

impl Default for Statistics {
    fn default() -> Statistics {
        Statistics { started: Instant::now(), totals: Mutex::default() }
    }
}

impl Statistics {
    /// Count a generation that is over.
    pub fn record(&self, result: &Result<GenerationResult, EngineError>) {
        let mut totals = self.totals.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(result) = result else {
            totals.failed += 1;
            return;
        };
        if result.finish_reason == FinishReason::Cancelled {
            totals.cancelled += 1;
        } else {
            totals.completed += 1;
        }
        let (sum, usage) = (&mut totals.usage, &result.usage);
        sum.cached_tokens += usage.cached_tokens;
        sum.processed_tokens += usage.processed_tokens;
        sum.completion_tokens += usage.completion_tokens;
        sum.drafted_tokens += usage.drafted_tokens;
        sum.accepted_tokens += usage.accepted_tokens;
        sum.prompt_seconds += usage.prompt_seconds;
        sum.generation_seconds += usage.generation_seconds;
        sum.waiting_seconds += usage.waiting_seconds;
        totals.steps += usage.completion_tokens.saturating_sub(1);
    }

    pub fn json(&self) -> Value {
        let totals = self.totals.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let usage = &totals.usage;
        let speed = (totals.steps > 0 && usage.generation_seconds > 0.0)
            .then_some(totals.steps as f64 / usage.generation_seconds);
        json!({
            "uptime_seconds": self.started.elapsed().as_secs_f64(),
            "requests": {
                "completed": totals.completed,
                "cancelled": totals.cancelled,
                "failed": totals.failed,
            },
            // (Not what cancelled requests never came to.)
            "prompt_tokens": usage.cached_tokens + usage.processed_tokens,
            "cached_tokens": usage.cached_tokens,
            "cache_hit_rate": (usage.cached_tokens + usage.processed_tokens > 0).then(|| usage.cache_hit_rate()),
            "generated_tokens": usage.completion_tokens,
            "prompt_seconds": usage.prompt_seconds,
            "generation_seconds": usage.generation_seconds,
            "waiting_seconds": usage.waiting_seconds,
            "prompt_tokens_per_second": usage.prompt_tokens_per_second(),
            "generation_tokens_per_second": speed,
            "drafted_tokens": usage.drafted_tokens,
            "accepted_tokens": usage.accepted_tokens,
            "draft_acceptance_rate": usage.draft_acceptance_rate(),
        })
    }
}
