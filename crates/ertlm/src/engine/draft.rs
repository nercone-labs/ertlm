//! A separate, optional model proposes tokens. Its per-request sequence
//! never owns the sampler, the answer, or any entry in the target's cache.

use std::sync::Arc;

use ertlm_compute::AnyBackend;

use super::{Engine, GenerationRequest};
use crate::errors::EngineError;
use crate::model::{Model, Sequence};

pub(super) struct DraftModel {
    model: Arc<dyn Model>,
    backend: AnyBackend,
    context: usize,
    chunk: usize,
}

// Geometrically weighted counts of target decisions. A request starts
// with a conservative estimate. Only a verified guess or the first
// rejection supplies evidence about the next position.
struct Window {
    matched: f32,
    checked: f32,
    width: usize,
}

impl Window {
    fn new() -> Self {
        Self { matched: 2.0, checked: 3.0, width: 1 }
    }

    fn observe(&mut self, proposed: usize, accepted: usize) {
        debug_assert!(accepted <= proposed);
        let verified = accepted + usize::from(accepted < proposed);
        self.matched = self.matched * 0.92 + accepted as f32;
        self.checked = self.checked * 0.92 + verified as f32;
        let rate = self.matched / self.checked;
        // A longer window must pay for a branch, more draft steps, and
        // possible replay in the target. Raise the bar as the window grows.
        self.width = if rate > 0.94 && proposed == accepted {
            self.width.saturating_add(2).min(super::EngineConfig::MAX_DRAFT_TOKENS)
        } else if rate > 0.87 {
            3
        } else if rate > 0.78 {
            2
        } else {
            1
        };
    }
}

pub(super) struct Draft<'a> {
    model: &'a DraftModel,
    window: Window,
    sequence: Box<dyn Sequence>,
    // A speculative branch is promoted only when all its inputs
    // (the guesses except for the last one) have been verified.
    branch: Option<Box<dyn Sequence>>,
}

impl DraftModel {
    pub(super) fn new(target: &Engine, draft: Engine) -> Result<Self, EngineError> {
        if target.draft_tokens == 0 {
            return Err(EngineError::Request("a draft model requires a positive draft length".into()));
        }
        let (a, b) = (&target.tokenizer, &draft.tokenizer);
        let n = a.vocabulary_size();
        if n != b.vocabulary_size() || n != target.info().vocabulary_size || n != draft.info().vocabulary_size {
            return Err(EngineError::Invalid("incompatible draft vocabulary size".into()));
        }
        for i in 0..n {
            let id = u32::try_from(i).map_err(|_| EngineError::Invalid("draft vocabulary exceeds u32".into()))?;
            if a.token_bytes(id) != b.token_bytes(id) || a.kind(id) != b.kind(id) || a.is_end(id) != b.is_end(id) {
                return Err(EngineError::Invalid(format!("draft vocabulary differs at token {i}")));
            }
        }
        Ok(Self {
            model: draft.model,
            backend: draft.backend,
            context: draft.context_length.min(target.context_length),
            chunk: draft.prefill_chunk,
        })
    }

    pub(super) fn start(&self, engine: &Engine, request: &GenerationRequest) -> Option<Draft<'_>> {
        // Need one token to feed, a guess to verify and a final token.
        if request.max_tokens < 3 || request.prompt.len().saturating_add(2) >= self.context {
            return None;
        }
        let mut sequence = {
            let _step = engine.steps.lock();
            if request.cancelled() {
                return None;
            }
            Arc::clone(&self.model).new_sequence(self.context).ok()?
        };
        sequence.enable_drafts(false);
        for prompt in request.prompt.chunks(self.chunk) {
            let _step = engine.steps.lock();
            if request.cancelled() {
                return None;
            }
            self.backend.host_kernels().install(|| sequence.advance(prompt)).ok()?;
        }
        Some(Draft { model: self, sequence, branch: None, window: Window::new() })
    }
}

impl Draft<'_> {
    pub(super) fn propose(
        &mut self,
        history: &[u32],
        token: u32,
        limit: usize,
        request: &GenerationRequest,
    ) -> Result<Vec<u32>, EngineError> {
        self.branch = None;
        let limit = limit.min(self.window.width).min(self.model.context.saturating_sub(history.len()));
        if limit == 0 || request.cancelled() {
            return Ok(Vec::new());
        }
        let mut guesses = Vec::new();
        // Leave room for the current token in the target verification pass.
        guesses
            .try_reserve_exact(limit.saturating_add(1))
            .map_err(|_| EngineError::OutOfMemory("cannot allocate draft window".into()))?;
        self.model.backend.host_kernels().install(|| {
            // Catch up with any accepted suffix (including prompt lookup)
            // in batches, feeding only tokens committed by the target.
            let Some(mut gap) = history.get(self.sequence.len()..) else {
                return Err(EngineError::Invalid("draft ran past the verified prefix".into()));
            };
            while gap.len() >= self.model.chunk {
                let (batch, rest) = gap.split_at(self.model.chunk);
                self.sequence.advance(batch)?;
                if request.cancelled() {
                    return Ok(guesses);
                }
                gap = rest;
            }
            let mut seed = Vec::new();
            let input = if gap.is_empty() {
                std::slice::from_ref(&token)
            } else {
                seed.try_reserve_exact(gap.len().saturating_add(1))
                    .map_err(|_| EngineError::OutOfMemory("cannot allocate draft input".into()))?;
                seed.extend_from_slice(gap);
                seed.push(token);
                &seed
            };
            let Some(mut next) = self.sequence.forward_greedy(input)? else {
                return Ok(guesses);
            };
            guesses.push(next);
            if limit > 1
                && !request.cancelled()
                && let Ok(mut branch) = self.sequence.snapshot()
            {
                while guesses.len() < limit && !request.cancelled() {
                    let Some(id) = branch.forward_greedy(&[next])? else { break };
                    next = id;
                    guesses.push(next);
                }
                self.branch = Some(branch);
            }
            Ok(guesses)
        })
    }

    pub(super) fn commit(&mut self, end: usize, proposed: usize, accepted: usize) {
        self.window.observe(proposed, accepted);
        if let Some(branch) = self.branch.take()
            && branch.len() <= end
        {
            self.sequence = branch;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Window;

    #[test]
    fn width_uses_only_verified_positions_and_forgets_old_successes() {
        let mut a = Window::new();
        let mut b = Window::new();
        assert_eq!(a.width, 1);
        // A suffix after the first rejection is unobserved.
        a.observe(64, 1);
        b.observe(2, 1);
        assert_eq!((a.matched, a.checked), (b.matched, b.checked));
        for _ in 0..32 {
            a.observe(a.width, a.width);
        }
        assert!(a.width >= 5);
        assert!(a.width <= crate::EngineConfig::MAX_DRAFT_TOKENS);
        a.observe(a.width, 0);
        assert!(a.width <= 3);
        for _ in 0..64 {
            a.observe(a.width, 0);
        }
        assert_eq!(a.width, 1);
        assert_eq!(b.width, 1);
    }
}
