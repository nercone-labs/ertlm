//! Reuse is by exact token id. A partial match can suggest a future
//! checkpoint, but it cannot recover recurrent state at the branch.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use ertlm_compute::HostValues;

use super::prediction::Prediction;
use super::{Engine, GenerationEvent, GenerationRequest, Usage};
use crate::errors::EngineError;
use crate::model::Sequence;

/// Keep the inexpensive last-token checkpoint on short prompts. For a
/// longer prompt keep the first prediction with the prompt state.
pub(super) const ENDPOINT: usize = 32;
const MIN_SHARED: usize = 128;
const ALIGN: usize = 64;

pub(super) struct PrefixCache {
    entries: Vec<Entry>,
    limit: usize,
}

enum Kind {
    /// A completed chunk, answer, or short prompt up to its last token.
    Prefix,
    /// A likely branch inside a long prompt.
    Shared,
    /// State just after the last prompt token, before any sampling.
    Prompt(Prediction),
}

struct Entry {
    /// See [`GenerationRequest::cache_scope`].
    scope: u64,
    tokens: Vec<u32>,
    state: Box<dyn Sequence>,
    kind: Kind,
}

pub(super) struct Ready {
    pub(super) sequence: Box<dyn Sequence>,
    pub(super) logits: Prediction,
}

#[derive(Default)]
struct Hit {
    state: Option<Box<dyn Sequence>>,
    next: Option<Prediction>,
    split: usize,
}

impl Prediction {
    fn duplicate(&self) -> Result<Self, EngineError> {
        Ok(match self {
            Self::Scores(row) => Self::Scores(HostValues::copy(row)?),
            Self::Greedy(token) => Self::Greedy(*token),
        })
    }

    fn reusable(&self, greedy: bool) -> bool {
        match self {
            Self::Greedy(id) => greedy && id.is_some(),
            Self::Scores(row) => row.iter().any(|x| x.is_finite()),
        }
    }
}

impl PrefixCache {
    pub(super) fn new(limit: usize) -> Self {
        Self { entries: Vec::new(), limit }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    fn lookup(&mut self, scope: u64, prompt: &[u32], greedy: bool, marker: Option<u32>) -> Result<Hit, EngineError> {
        let mut index = None;
        let mut best = 0;
        let mut common = 0;
        for (i, entry) in self.entries.iter().enumerate().filter(|(_, entry)| entry.scope == scope) {
            let n = entry.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
            if n < prompt.len() {
                common = common.max(n);
            }
            if n == entry.tokens.len()
                && n > best
                && (n < prompt.len() || matches!(&entry.kind, Kind::Prompt(p) if p.reusable(greedy)))
            {
                best = n;
                index = Some(i);
            }
        }
        let mut hit = Hit::default();
        if let Some(i) = index {
            let entry = &self.entries[i];
            if best == prompt.len()
                && let Kind::Prompt(p) = &entry.kind
            {
                // Penalties and sampling may change a row in place.
                hit.next = Some(p.duplicate()?);
            }
            hit.state = Some(entry.state.snapshot()?);
            // Only successful reads refresh the recency order.
            self.entries[i..].rotate_left(1);
        }
        if self.limit >= 3 && prompt.len() - best > MIN_SHARED {
            hit.split = Self::branch(prompt, best, common, marker);
        }
        Ok(hit)
    }

    /// Keep the shared state at most once per prompt. Round the boundary
    /// down to avoid a nearly empty last panel in the first pass.
    fn branch(prompt: &[u32], best: usize, common: usize, marker: Option<u32>) -> usize {
        let message = marker.and_then(|id| {
            let mut at = prompt.iter().enumerate().filter_map(|(i, &t)| (t == id).then_some(i));
            at.next().filter(|&i| i <= 1)?;
            at.next()
        });
        let split = message.filter(|&i| i >= MIN_SHARED).unwrap_or(common) / ALIGN * ALIGN;
        if split.saturating_sub(best) >= MIN_SHARED { split } else { 0 }
    }

    /// The oldest entry is first. When it is a shared root of this very
    /// branch, replace the next oldest entry instead. Unrelated prompts can
    /// evict any root. Nothing is pinned outside the limit.
    fn insert(&mut self, scope: u64, tokens: Vec<u32>, state: Box<dyn Sequence>, kind: Kind) {
        if self.limit == 0 || tokens.is_empty() || state.len() != tokens.len() {
            return;
        }
        if let Some(i) = self.entries.iter().position(|e| e.scope == scope && e.tokens == tokens) {
            if matches!(kind, Kind::Prefix) && !matches!(self.entries[i].kind, Kind::Prefix) {
                return;
            }
            self.entries.remove(i);
        } else if self.entries.len() == self.limit {
            let first = &self.entries[0];
            let shared = self.limit >= 3
                && matches!(first.kind, Kind::Shared)
                && !matches!(kind, Kind::Shared)
                && first.scope == scope
                && tokens.starts_with(&first.tokens);
            self.entries.remove(usize::from(shared));
        } else if self.entries.try_reserve(1).is_err() {
            return;
        }
        self.entries.push(Entry { scope, tokens, state, kind });
    }
}

impl Engine {
    /// The caller holds the turn for this sequence. A failed checkpoint
    /// only costs a future cache miss.
    fn checkpoint(&self, scope: u64, tokens: &[u32], sequence: &dyn Sequence, kind: Kind) {
        if let Ok(keys) = HostValues::copy(tokens)
            && let Ok(state) = sequence.snapshot()
        {
            self.cache.lock().unwrap_or_else(|e| e.into_inner()).insert(scope, keys, state, kind);
        }
    }

    /// Keep the sequence of an answer, in one turn. Release active device state before another
    /// step starts: a backend can park the copy in cheaper memory. `unwound` are the tokens that
    /// stay of the last pass, if some of its guesses do not: a sequence that cannot
    /// return to them is dropped, as the answer is complete without it.
    pub(super) fn keep(
        &self,
        scope: u64,
        tokens: Vec<u32>,
        mut sequence: Box<dyn Sequence>,
        unwound: Option<usize>,
        waited: &mut f64,
    ) {
        if !self.caching || tokens.is_empty() {
            return;
        }
        let _step = self.steps.lock_timed(waited);
        if unwound.is_some_and(|kept| sequence.rewind(kept).is_err()) {
            return;
        }
        let parked = sequence.snapshot();
        drop(sequence);
        if let Ok(parked) = parked {
            self.cache.lock().unwrap_or_else(|e| e.into_inner()).insert(scope, tokens, parked, Kind::Prefix);
        }
    }

    /// Passes are not made shorter than this for want of memory.
    const SMALLEST_PASS: usize = 64;

    /// Run the prompt. Returns None for cancellation.
    ///
    /// A pass that finds no memory leaves its sequence unusable: the prompt
    /// starts again, first without the cached sequences, which hold memory
    /// too, then in passes half as long each time.
    pub(super) fn prefill(
        &self,
        request: &GenerationRequest,
        greedy: bool,
        usage: &mut Usage,
        tell: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Result<Option<Ready>, EngineError> {
        let before = self.pass_limit.load(Ordering::Relaxed);
        let mut limit = before;
        let mut shortened = false;
        // Once: each attempt keeps sequences itself, and dropping those again
        // and again would never come to shorter passes.
        let mut forgot = false;
        // What an attempt computed itself is not reused, though a later one
        // may find it in the cache.
        let mut cached = usize::MAX;
        loop {
            let (mut pass, mut reached) = (0, 0);
            let result = self.prefill_once(request, greedy, limit, usage, [&mut pass, &mut reached], tell);
            cached = cached.min(usage.cached_tokens);
            usage.cached_tokens = cached;
            usage.processed_tokens = reached.saturating_sub(cached);
            match result {
                Err(EngineError::OutOfMemory(_)) if !forgot && self.forget_cached() => forgot = true,
                Err(EngineError::OutOfMemory(_)) if pass > Engine::SMALLEST_PASS => {
                    limit = (pass / 2).max(Engine::SMALLEST_PASS);
                    shortened = true;
                }
                Ok(Some(ready)) => {
                    // Later prompts begin with the length that worked, and
                    // each tries a little more: memory comes back.
                    if shortened {
                        self.pass_limit.store(limit, Ordering::Relaxed);
                    } else {
                        // (Unless another request learnt meanwhile that less fits.)
                        let more = before.saturating_add(before / 8);
                        let order = Ordering::Relaxed;
                        let _ = self.pass_limit.compare_exchange(before, more, order, order);
                    }
                    return Ok(Some(ready));
                }
                result => return result,
            }
        }
    }

    /// Drop every cached sequence. Whether there were any.
    fn forget_cached(&self) -> bool {
        let _turn = self.steps.lock();
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let any = !cache.entries.is_empty();
        cache.clear();
        any
    }

    /// Run the prompt in passes of at most `limit` tokens. `pass` is the
    /// length of the last one begun, and `reached` the tokens that are done. Never publishes an uncommitted chunk.
    fn prefill_once(
        &self,
        request: &GenerationRequest,
        greedy: bool,
        limit: usize,
        usage: &mut Usage,
        [pass, reached]: [&mut usize; 2],
        tell: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Result<Option<Ready>, EngineError> {
        let (prompt, scope) = (&request.prompt[..], request.cache_scope);
        let hit = if self.caching {
            let _turn = self.steps.lock_timed(&mut usage.waiting_seconds);
            if request.cancelled() {
                return Ok(None);
            }
            self.cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .lookup(scope, prompt, greedy, self.tokenizer.special("<|im_start|>"))
                .unwrap_or_default()
        } else {
            Hit::default()
        };
        let mut sequence = match hit.state {
            Some(copy) => copy,
            None => {
                let mut fresh = Arc::clone(&self.model).new_sequence(self.context_length)?;
                fresh.enable_drafts(self.draft_tokens > 0 && self.draft_model.is_none());
                fresh
            }
        };
        let mut pos = sequence.len();
        usage.cached_tokens = pos;
        *reached = pos;
        // What the prompt has come to, told between the turns: whoever is told may
        // take long.
        let mut told = |usage: &mut Usage, processed: usize| {
            let asked = Instant::now();
            let cached = usage.cached_tokens;
            if !tell(GenerationEvent::Prompt { total: prompt.len(), cached, processed }) {
                request.cancel.store(true, Ordering::Relaxed);
            }
            usage.waiting_seconds += asked.elapsed().as_secs_f64();
        };
        told(usage, pos);
        if let Some(logits) = hit.next {
            return Ok(Some(Ready { sequence, logits }));
        }

        let short = self.caching && prompt.len() < ENDPOINT;
        let body = prompt.len() - usize::from(short);
        loop {
            let turn = self.steps.lock_timed(&mut usage.waiting_seconds);
            if request.cancelled() {
                if self.caching && pos > usage.cached_tokens {
                    self.checkpoint(scope, &prompt[..pos], sequence.as_ref(), Kind::Prefix);
                }
                return Ok(None);
            }
            let end = if pos == body {
                // Short prompts still share all but their last token.
                if pos > usage.cached_tokens {
                    self.checkpoint(scope, &prompt[..pos], sequence.as_ref(), Kind::Prefix);
                }
                prompt.len()
            } else {
                let size = if self.chunk_set { self.prefill_chunk } else { sequence.pass_tokens(self.prefill_chunk) };
                let stop = if hit.split > pos { hit.split } else { body };
                pos + Self::pass_length(stop - pos, size).min(limit)
            };
            let chunk = &prompt[pos..end];
            *pass = chunk.len();
            if end == prompt.len() {
                let logits = Prediction::forward(sequence.as_mut(), chunk, greedy)?;
                if !logits.fits(self.info().vocabulary_size) {
                    return Err(EngineError::Invalid("the model returned an invalid prompt prediction".into()));
                }
                if self.caching
                    && !short
                    && logits.reusable(greedy)
                    && let Ok(row) = logits.duplicate()
                {
                    self.checkpoint(scope, prompt, sequence.as_ref(), Kind::Prompt(row));
                }
                drop(turn);
                *reached = prompt.len();
                told(usage, prompt.len());
                return Ok(Some(Ready { sequence, logits }));
            }
            sequence.advance(chunk)?;
            pos = end;
            *reached = pos;
            if pos == hit.split {
                self.checkpoint(scope, &prompt[..pos], sequence.as_ref(), Kind::Shared);
            }
            drop(turn);
            told(usage, pos);
        }
    }
}

#[test]
fn reduced_predictions_only_serve_compatible_requests() {
    assert!(Prediction::Greedy(Some(0)).reusable(true));
    assert!(!Prediction::Greedy(Some(0)).reusable(false));
    assert!(!Prediction::Greedy(None).reusable(true));
    assert!(!Prediction::Scores(vec![f32::NAN, f32::INFINITY]).reusable(false));
    let scores = Prediction::Scores(vec![f32::NAN, -2.]);
    assert!(scores.reusable(true) && scores.reusable(false));
    let Prediction::Scores(mut row) = scores.duplicate().unwrap() else { panic!() };
    row[1] = f32::NAN;
    assert!(scores.reusable(false));
}
