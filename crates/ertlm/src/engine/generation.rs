//! Generating the answer to one request.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::Instant;

use ertlm_compute::HostValues;
use ertlm_tokenizer::StreamDecoder;

use super::draft::Draft;
use super::lookup::Proposer;
use super::prediction::Prediction;
use super::prefix::{ENDPOINT, Ready};
use super::{Engine, FinishReason, GenerationEvent, GenerationRequest, GenerationResult, StopMatcher, Usage};
use crate::errors::EngineError;
use crate::model::Sequence;
use crate::sampler::Sampler;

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
        usage: &mut Usage,
        emit: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> Option<FinishReason> {
        if let Some(counts) = &mut self.counts {
            *counts.entry(token).or_default() += 1;
        }
        if engine.tokenizer.is_end(token) && !request.ignore_end {
            return Some(FinishReason::End);
        }
        let (text, stopped) = self.stops.push(&self.decoder.push(engine.tokenizer.token_bytes(token)));
        if !Output::pass_on(&text, request, usage, emit) {
            return Some(FinishReason::Cancelled);
        }
        stopped.then_some(FinishReason::Stop)
    }

    /// Give text to whoever takes it, who may take long. Whether they want more.
    fn pass_on(
        text: &str,
        request: &GenerationRequest,
        usage: &mut Usage,
        emit: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
    ) -> bool {
        if text.is_empty() {
            return true;
        }
        let asked = Instant::now();
        let more = emit(GenerationEvent::Text { text, tokens: usage.completion_tokens });
        usage.waiting_seconds += asked.elapsed().as_secs_f64();
        if !more {
            request.cancel.store(true, Ordering::Relaxed);
        }
        more
    }
}

/// What one step of a generation ran.
enum Step {
    /// One token: the logits after it.
    Plain(Prediction),
    /// The token and guesses of those after it.
    Guessed(Guesses),
}

struct Guesses {
    /// The token, then the guesses.
    window: Vec<u32>,
    /// The logits after each of them.
    rows: Vec<Prediction>,
    /// For a sequence that cannot rewind, its copy from before them.
    checkpoint: Option<Box<dyn Sequence>>,
    /// Whether the guesses came from the request's own history.
    from_lookup: bool,
}

/// The sequence of an answer, and what guesses its tokens. Its steps run on
/// the backend's workers.
struct Runner<'a> {
    engine: &'a Engine,
    request: &'a GenerationRequest,
    /// Whether the model may choose tokens by itself.
    greedy: bool,
    sequence: Box<dyn Sequence>,
    /// After a pass over guesses: how many of its tokens stay. The sequence
    /// returns to them at the start of its next step, or before it is kept.
    unwound: Option<usize>,
    /// The tokens the sequence was given. Caching, suffix lookup and drafting
    /// are skipped if they do not fit in memory.
    history: Option<Vec<u32>>,
    /// The draft model's sequence.
    draft: Option<Draft<'a>>,
}

/// An answer being generated.
struct Generation<'a> {
    engine: &'a Engine,
    request: &'a GenerationRequest,
    emit: &'a mut dyn FnMut(GenerationEvent<'_>) -> bool,
    started: Instant,
    usage: Usage,
    sampler: Sampler,
    out: Output,
    runner: Runner<'a>,
    proposer: Proposer,
    /// What follows the tokens the sequence was given.
    logits: Prediction,
    /// A token sampled while checking guesses, not yet taken.
    pending: Option<u32>,
}

impl Engine {
    /// Run `request`, passing each piece of generated text to `emit`, which
    /// returns `false` to cancel.
    pub fn generate(
        &self,
        request: &GenerationRequest,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationResult, EngineError> {
        self.generate_events(request, &mut |event| match event {
            GenerationEvent::Prompt { .. } => true,
            GenerationEvent::Text { text, .. } => emit(text),
        })
    }

    /// [`Engine::generate`] that also tells how far the prompt is.
    pub fn generate_events(
        &self,
        request: &GenerationRequest,
        emit: &mut dyn FnMut(GenerationEvent<'_>) -> bool,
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
        let started = Instant::now();
        let mut usage = Usage { prompt_tokens: request.prompt.len(), ..Usage::default() };
        let greedy = request.sampler.temperature == 0.0 && !request.sampler.uses_penalties();
        let ready = if request.cancelled() { None } else { self.prefill(request, greedy, &mut usage, emit)? };
        let Some(Ready { sequence, logits }) = ready else {
            usage.prompt_seconds = (started.elapsed().as_secs_f64() - usage.waiting_seconds).max(0.0);
            return Ok(GenerationResult { finish_reason: FinishReason::Cancelled, stop: None, usage });
        };
        // Charge the optional second prompt pass to prefill, including
        // on a target prefix hit. Draft state is private to this request.
        let draft = self.draft_model.as_ref().and_then(|model| model.start(self, request, &mut usage.waiting_seconds));
        usage.prompt_seconds = (started.elapsed().as_secs_f64() - usage.waiting_seconds).max(0.0);
        let proposer = self.lookup.start(request.sampler.temperature == 0.0);
        let keeps_history = self.caching || proposer.enabled() || draft.is_some();
        let generation = Generation {
            engine: self,
            request,
            emit,
            started,
            usage,
            sampler: Sampler::new(request.sampler.clone()),
            out: Output {
                counts: request.sampler.uses_penalties().then(HashMap::new),
                decoder: StreamDecoder::new(),
                stops: StopMatcher::new(request.stop.clone()),
            },
            runner: Runner {
                engine: self,
                request,
                greedy,
                sequence,
                unwound: None,
                history: if keeps_history { HostValues::copy(&request.prompt).ok() } else { None },
                draft,
            },
            proposer,
            logits,
            pending: None,
        };
        generation.run()
    }
}

impl Runner<'_> {
    fn remember(&mut self, tokens: &[u32]) {
        if let Some(ids) = &mut self.history {
            if ids.try_reserve(tokens.len()).is_ok() {
                ids.extend_from_slice(tokens);
            } else {
                self.history = None;
            }
        }
    }

    /// One step, one turn: what the last guesses left to undo, those of
    /// `lookup` or at most `room` of a model, and the pass over them (or over the token alone). `None` if
    /// the request was cancelled before its turn.
    fn step(
        &mut self,
        token: u32,
        lookup: Option<Vec<u32>>,
        room: usize,
        waited: &mut f64,
    ) -> Result<Option<Step>, EngineError> {
        let engine = self.engine;
        let _turn = engine.steps.lock_timed(waited);
        if self.request.cancelled() {
            return Ok(None);
        }
        if let Some(kept) = self.unwound.take() {
            self.sequence.rewind(kept)?;
        }
        let from_lookup = lookup.is_some();
        let step = match lookup.or_else(|| self.guess(token, engine.draft_tokens.min(room))) {
            Some(window) => self.check(token, window, from_lookup),
            None => self.plain(token),
        };
        step.map(Some)
    }

    fn plain(&mut self, token: u32) -> Result<Step, EngineError> {
        Ok(Step::Plain(Prediction::forward(self.sequence.as_mut(), &[token], self.greedy)?))
    }

    /// `token` and up to `count` guesses of a model. Guessing is only an
    /// optimisation: a failed guess is no guess.
    fn guess(&mut self, token: u32, count: usize) -> Option<Vec<u32>> {
        if count == 0 {
            return None;
        }
        let mut window = if self.engine.draft_model.is_none() {
            self.sequence.draft(token, count).ok()?
        } else {
            let guesses = self.draft.as_mut()?.propose(self.history.as_deref()?, token, count, self.request);
            if guesses.is_err() {
                self.draft = None;
            }
            guesses.ok()?
        };
        window.truncate(count);
        if window.is_empty() || window.try_reserve(1).is_err() {
            return None;
        }
        window.insert(0, token);
        Some(window)
    }

    /// Run the window. A sequence that can rewind runs it tentatively; others
    /// are copied first and run the kept tokens again from the copy. Without
    /// a copy (memory), no guess is checked.
    fn check(&mut self, token: u32, window: Vec<u32>, from_lookup: bool) -> Result<Step, EngineError> {
        if let Some(rows) = Prediction::tentative(self.sequence.as_mut(), &window, self.greedy)? {
            return Ok(Step::Guessed(Guesses { window, rows, checkpoint: None, from_lookup }));
        }
        let Ok(checkpoint) = self.sequence.snapshot() else { return self.plain(token) };
        let rows = self.sequence.forward_all(&window)?.into_iter().map(Prediction::Scores).collect();
        Ok(Step::Guessed(Guesses { window, rows, checkpoint: Some(checkpoint), from_lookup }))
    }
}

impl Generation<'_> {
    fn run(mut self) -> Result<GenerationResult, EngineError> {
        let (started, waited) = (Instant::now(), self.usage.waiting_seconds);
        let finish = loop {
            if let Some(finish) = self.advance()? {
                break finish;
            }
        };
        // The last text goes out before the sequence is kept, which waits for a turn. The call
        // returns after it, so that whoever goes on with the answer finds the sequence.
        let finish = self.flush(finish);
        let waited = self.usage.waiting_seconds - waited;
        self.usage.generation_seconds = (started.elapsed().as_secs_f64() - waited).max(0.0);
        if let Some(tokens) = self.runner.history
            && (tokens.len() != self.request.prompt.len() || tokens.len() < ENDPOINT)
        {
            let (scope, waited) = (self.request.cache_scope, &mut self.usage.waiting_seconds);
            self.engine.keep(scope, tokens, self.runner.sequence, self.runner.unwound, waited);
        }
        let stop = self.out.stops.matched().map(str::to_string);
        Ok(GenerationResult { finish_reason: finish, stop, usage: self.usage })
    }

    /// Take the next token and run it, with guesses of those after it. The
    /// reason to finish, if the answer ends here.
    fn advance(&mut self) -> Result<Option<FinishReason>, EngineError> {
        let request = self.request;
        if request.cancelled() {
            return Ok(Some(FinishReason::Cancelled));
        }
        if self.usage.completion_tokens >= request.max_tokens {
            return Ok(Some(FinishReason::Length));
        }
        let token = match self.pending.take() {
            Some(token) => token,
            None => self.logits.sample(&mut self.sampler, self.out.counts.as_ref())?,
        };
        if let Some(finish) = self.take(token) {
            return Ok(Some(finish));
        }
        // The last token of an answer is not run: nothing reads what
        // follows it, and a prompt that continues it runs it.
        let position = request.prompt.len() + self.usage.completion_tokens;
        if self.usage.completion_tokens >= request.max_tokens || position >= self.engine.context_length {
            return Ok(Some(FinishReason::Length));
        }
        // Guesses of the tokens after `token`, checked in one pass: of all
        // that the answer still takes but its last, which is sampled from
        // what the pass leaves and, as above, not run.
        let room =
            (request.max_tokens - self.usage.completion_tokens - 1).min(self.engine.context_length - position - 1);
        let lookup = self.runner.history.as_deref().and_then(|tokens| self.proposer.window(tokens, token, room));
        match self.runner.step(token, lookup, room, &mut self.usage.waiting_seconds)? {
            None => Ok(Some(FinishReason::Cancelled)),
            Some(Step::Plain(next)) => {
                self.logits = next;
                self.runner.remember(&[token]);
                Ok(None)
            }
            Some(Step::Guessed(guesses)) => self.verify(guesses),
        }
    }

    /// Count a token and pass its text on.
    fn take(&mut self, token: u32) -> Option<FinishReason> {
        self.usage.completion_tokens += 1;
        self.usage.first_token_seconds.get_or_insert_with(|| self.started.elapsed().as_secs_f64());
        self.out.take(token, self.engine, self.request, &mut self.usage, self.emit)
    }

    /// Keep each guess while the token sampled from the real logits before it
    /// is the guess. A token is sampled once per place, as without guesses, so
    /// the output is the same.
    fn verify(&mut self, guesses: Guesses) -> Result<Option<FinishReason>, EngineError> {
        let Guesses { window, mut rows, checkpoint, from_lookup } = guesses;
        let vocabulary = self.engine.info().vocabulary_size;
        if rows.len() != window.len() || rows.iter().any(|row| !row.fits(vocabulary)) {
            return Err(EngineError::Invalid("invalid logits shape for draft verification".into()));
        }
        self.usage.drafted_tokens += window.len() - 1;
        let mut fed = 1;
        let mut finish = None;
        for (row, guess) in rows.iter_mut().zip(&window[1..]) {
            if self.request.cancelled() || self.usage.completion_tokens >= self.request.max_tokens {
                break;
            }
            let sampled = row.sample(&mut self.sampler, self.out.counts.as_ref())?;
            if sampled != *guess {
                self.pending = Some(sampled);
                break;
            }
            self.usage.accepted_tokens += 1;
            finish = self.take(sampled);
            if finish.is_some() {
                break;
            }
            fed += 1;
        }
        let (proposed, accepted) = (window.len() - 1, fed - 1);
        if from_lookup {
            self.proposer.observe(proposed, accepted);
        } else if let (Some(draft), Some(ids)) = (&mut self.runner.draft, &self.runner.history) {
            draft.commit(ids.len() + fed, proposed, accepted);
        }
        let last = rows.swap_remove(fed - 1);
        self.logits = match checkpoint {
            None => {
                self.runner.unwound = Some(fed);
                last
            }
            Some(_) if fed == window.len() => last,
            Some(checkpoint) => {
                // Back to the checkpoint, then the tokens that stay. An answer
                // that is complete needs that only to be kept.
                if finish.is_some() && !(self.engine.caching && self.runner.history.is_some()) {
                    self.runner.history = None;
                    return Ok(finish);
                }
                let turn = self.engine.steps.lock_timed(&mut self.usage.waiting_seconds);
                self.runner.sequence = checkpoint;
                let (sequence, greedy) = (self.runner.sequence.as_mut(), self.runner.greedy);
                let replayed = Prediction::forward(sequence, &window[..fed], greedy);
                drop(turn);
                match replayed {
                    Ok(logits) => logits,
                    Err(_) if finish.is_some() => {
                        self.runner.history = None;
                        return Ok(finish);
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        self.runner.remember(&window[..fed]);
        Ok(finish)
    }

    /// Emit the text still held back, unless it completes a stop text.
    fn flush(&mut self, finish: FinishReason) -> FinishReason {
        if !matches!(finish, FinishReason::Length | FinishReason::End) {
            return finish;
        }
        let (mut rest, stopped) = self.out.stops.push(&self.out.decoder.finish());
        if !stopped {
            rest += &self.out.stops.finish();
        }
        if !Output::pass_on(&rest, self.request, &mut self.usage, self.emit) {
            return FinishReason::Cancelled;
        }
        if stopped { FinishReason::Stop } else { finish }
    }
}
