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
/// The fewest tokens that a checkpoint at the last message saves the next
/// turn of a chat: it costs a pass of its own, which is worth it where the
/// tokens would take the next turn much longer.
const MIN_TURN: usize = 512;
const ALIGN: usize = 64;

pub(super) struct PrefixCache {
    entries: Vec<Entry>,
    limit: usize,
    /// Whether the next prompt of a chat leaves out what the last one ended with, as the
    /// chats so far show.
    drops_headers: bool,
}

enum Kind {
    /// A completed chunk, answer, or short prompt up to its last token.
    Prefix,
    /// A likely branch inside a long prompt.
    Shared,
    /// Where the last message of a chat begins, whose text the model is to write.
    Turn,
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
    /// Where to keep a [`Kind::Shared`] and a [`Kind::Turn`] (0: nowhere).
    splits: [usize; 2],
}

/// What [`Engine::prefill`] runs.
pub(super) struct Prefill<'a> {
    pub(super) request: &'a GenerationRequest,
    pub(super) tokens: &'a [u32],
    /// See [`Prediction`].
    pub(super) greedy: bool,
    /// Whether to look into the prefix cache, and to fill it.
    pub(super) caching: bool,
}

/// How far the attempts at a prompt came.
struct Progress {
    /// The tokens of the last pass begun.
    pass: usize,
    /// The tokens the last attempt was done with.
    reached: usize,
    /// The tokens that were there before. What an attempt computed itself is
    /// not reused, though a later one may find it in the cache.
    cached: usize,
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
        Self { entries: Vec::new(), limit, drops_headers: false }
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
        self.learn(scope, prompt, best, marker);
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
        if self.limit >= 3 {
            let branch = Self::branch(prompt, best, common, marker);
            let turn = if self.drops_headers { Self::turn(prompt, best.max(branch), marker) } else { 0 };
            hit.splits = [branch, turn];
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

    /// Whether this prompt, whose first `best` tokens are kept, goes on from a chat's last one or
    /// leaves out its end, the header of the answer. Some templates open the model's reasoning
    /// there and leave it out of earlier answers.
    fn learn(&mut self, scope: u64, prompt: &[u32], best: usize, marker: Option<u32>) {
        let Some(last) = Self::last_message(prompt, marker) else { return };
        let ends = self.entries.iter().filter(|e| e.scope == scope && !matches!(e.kind, Kind::Shared | Kind::Turn));
        // The last header of the chat so far. (With no later message than that the prompt is the same again.)
        let headers = ends.filter_map(|entry| {
            let header = Self::last_message(&entry.tokens, marker).filter(|&at| at < last)?;
            prompt.starts_with(&entry.tokens[..=header]).then_some(header)
        });
        if let Some(header) = headers.max() {
            self.drops_headers = best <= header;
        }
    }

    fn last_message(tokens: &[u32], marker: Option<u32>) -> Option<usize> {
        marker.and_then(|id| tokens.iter().rposition(|&token| token == id))
    }

    /// The beginning of the last message. The next prompt of a chat repeats all that is before it.
    fn turn(prompt: &[u32], best: usize, marker: Option<u32>) -> usize {
        let split = Self::last_message(prompt, marker).unwrap_or(0) / ALIGN * ALIGN;
        if split.saturating_sub(best) >= MIN_TURN { split } else { 0 }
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
        prompt: &Prefill<'_>,
        usage: &mut Usage,
        tell: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Result<Option<Ready>, EngineError> {
        let before = self.pass_limit.load(Ordering::Relaxed);
        let mut limit = before;
        let mut shortened = false;
        // Once: each attempt keeps sequences itself, and dropping those again
        // and again would never come to shorter passes.
        let mut forgot = false;
        let mut progress = Progress { pass: 0, reached: 0, cached: usize::MAX };
        loop {
            (progress.pass, progress.reached) = (0, 0);
            let result = self.prefill_once(prompt, limit, usage, &mut progress, tell);
            let Progress { pass, reached, cached } = progress;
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
    pub(super) fn forget_cached(&self) -> bool {
        let _turn = self.steps.lock();
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let any = !cache.entries.is_empty();
        cache.clear();
        any
    }

    /// Run the prompt in passes of at most `limit` tokens. Never publishes an uncommitted chunk.
    fn prefill_once(
        &self,
        &Prefill { request, tokens: prompt, greedy, caching }: &Prefill<'_>,
        limit: usize,
        usage: &mut Usage,
        progress: &mut Progress,
        tell: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Result<Option<Ready>, EngineError> {
        let scope = request.cache_scope;
        let hit = if caching {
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
        let start = sequence.len();
        let mut pos = start;
        progress.reached = pos;
        progress.cached = progress.cached.min(pos);
        usage.cached_tokens = progress.cached;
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

        let [branch, turn_start] = hit.splits;
        let short = caching && prompt.len() < ENDPOINT;
        let body = prompt.len() - usize::from(short);
        loop {
            let turn = self.steps.lock_timed(&mut usage.waiting_seconds);
            if request.cancelled() {
                if caching && pos > start {
                    self.checkpoint(scope, &prompt[..pos], sequence.as_ref(), Kind::Prefix);
                }
                return Ok(None);
            }
            let end = if pos == body {
                // Short prompts still share all but their last token.
                if pos > start {
                    self.checkpoint(scope, &prompt[..pos], sequence.as_ref(), Kind::Prefix);
                }
                prompt.len()
            } else {
                // Long passes make other requests wait for each of their tokens.
                let alone = self.running.load(Ordering::Relaxed) <= 1;
                let size = if alone && !self.chunk_set {
                    sequence.pass_tokens(self.prefill_chunk)
                } else {
                    self.prefill_chunk
                };
                let stop = hit.splits.into_iter().find(|&split| split > pos).unwrap_or(body);
                pos + Self::pass_length(stop - pos, size).min(limit)
            };
            let chunk = &prompt[pos..end];
            progress.pass = chunk.len();
            if end == prompt.len() {
                let logits = Prediction::forward(sequence.as_mut(), chunk, greedy)?;
                if !logits.fits(self.info().vocabulary_size) {
                    return Err(EngineError::Invalid("the model returned an invalid prompt prediction".into()));
                }
                // (Whoever finds the beginning of the last message has little left to run.)
                let is_near = turn_start > 0 && prompt.len() - turn_start < MIN_SHARED;
                if caching
                    && !short
                    && !is_near
                    && logits.reusable(greedy)
                    && let Ok(row) = logits.duplicate()
                {
                    self.checkpoint(scope, prompt, sequence.as_ref(), Kind::Prompt(row));
                }
                drop(turn);
                progress.reached = prompt.len();
                told(usage, prompt.len());
                return Ok(Some(Ready { sequence, logits }));
            }
            sequence.advance(chunk)?;
            pos = end;
            progress.reached = pos;
            if pos == branch {
                self.checkpoint(scope, &prompt[..pos], sequence.as_ref(), Kind::Shared);
            } else if pos == turn_start {
                self.checkpoint(scope, &prompt[..pos], sequence.as_ref(), Kind::Turn);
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
