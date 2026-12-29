//! The engine's handling of requests: continuing earlier prompts from the
//! prefix cache, and running requests at the same time. Whatever the engine
//! reuses or interleaves, a request's output must be what it is alone, on a
//! fresh engine.

mod common;

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use common::engine::Fixture;
use common::files::ModelFile;
use ertlm::{
    DeviceChoice, Engine, EngineConfig, EngineError, FinishReason, GenerationEvent, GenerationRequest,
    MetadataOverride, Model, ModelInfo, SamplerConfig, Sequence,
};
use ertlm_gguf::{GGUFArray, GGUFValue};

const PROMPT: [u32; 23] =
    [72, 101, 108, 108, 111, 44, 32, 119, 111, 114, 108, 100, 33, 32, 84, 104, 105, 115, 32, 105, 115, 32, 97];

#[test]
fn a_continued_prompt_reuses_the_earlier_one_and_answers_the_same() {
    let path: PathBuf = Fixture::model();
    let cached: Engine = Fixture::engine(&path, 4);
    let fresh: Engine = Fixture::engine(&path, 0);
    std::fs::remove_file(&path).unwrap();
    let (first, result) = Fixture::run(&cached, &PROMPT[..12], 6);
    assert_eq!(result.usage.cached_tokens, 0);
    // The same prompt again (a regenerated answer) reuses all but its last token.
    let (regenerated, result) = Fixture::run(&cached, &PROMPT[..12], 6);
    assert_eq!(result.usage.cached_tokens, 11);
    assert_eq!(regenerated, first);
    // The next prompt extends the first prompt and (as text) its answer: at
    // least the checkpoint is reused (the answer's text may tokenize to other
    // ids than were generated).
    let mut next: Vec<u32> = PROMPT[..12].to_vec();
    next.extend(cached.tokenizer().encode(&first));
    next.extend_from_slice(&PROMPT[12..]);
    let (again, result) = Fixture::run(&cached, &next, 6);
    assert!(result.usage.cached_tokens >= 11, "{} tokens reused", result.usage.cached_tokens);
    let (alone, _) = Fixture::run(&fresh, &next, 6);
    assert_eq!(again, alone);
    // A prompt that shares the first prompt but not its last token reuses
    // the checkpoint before that token.
    let mut other: Vec<u32> = PROMPT[..11].to_vec();
    other.extend_from_slice(&PROMPT[15..]);
    let (third, result) = Fixture::run(&cached, &other, 6);
    assert_eq!(result.usage.cached_tokens, 11);
    assert_eq!(third, Fixture::run(&fresh, &other, 6).0);
}

#[test]
fn requests_at_the_same_time_answer_as_alone() {
    let path: PathBuf = Fixture::model();
    let shared: Arc<Engine> = Arc::new(Fixture::engine(&path, 2));
    let fresh: Engine = Fixture::engine(&path, 0);
    std::fs::remove_file(&path).unwrap();
    let prompts: Vec<Vec<u32>> = (0..4).map(|i| PROMPT[i..i + 15].to_vec()).collect();
    let expected: Vec<String> = prompts.iter().map(|p| Fixture::run(&fresh, p, 8).0).collect();
    let threads: Vec<std::thread::JoinHandle<(String, FinishReason)>> = prompts
        .into_iter()
        .map(|p| {
            let engine: Arc<Engine> = Arc::clone(&shared);
            std::thread::spawn(move || {
                let (text, result) = Fixture::run(&engine, &p, 8);
                (text, result.finish_reason)
            })
        })
        .collect();
    for (thread, expected) in threads.into_iter().zip(expected) {
        let (text, reason) = thread.join().unwrap();
        assert_eq!(text, expected);
        assert_eq!(reason, FinishReason::Length);
    }
}

#[test]
fn invalid_tail_is_rejected_before_prefill_or_streaming() {
    let path = Fixture::model();
    let engine = Fixture::engine(&path, 4);
    std::fs::remove_file(&path).unwrap();
    let mut ids = PROMPT.to_vec();
    ids.push(u32::MAX);
    let request = GenerationRequest::new(ids, 2, SamplerConfig::default());
    assert!(engine.generate(&request, &mut |_| panic!("invalid request emitted output")).is_err());
    assert_eq!(Fixture::run(&engine, &PROMPT, 1).1.usage.cached_tokens, 0);
}

#[test]
fn refusing_the_final_stop_prefix_cancels_the_stream() {
    let path = Fixture::model();
    let engine = Fixture::engine(&path, 0);
    std::fs::remove_file(&path).unwrap();
    let text = Fixture::run(&engine, &PROMPT, 3).0;
    assert!(!text.is_empty());
    let mut request =
        GenerationRequest::new(PROMPT.to_vec(), 3, SamplerConfig { temperature: 0.0, ..SamplerConfig::default() });
    request.ignore_end = true;
    request.stop = vec![format!("{text}more")];
    let mut seen = String::new();
    let result = engine
        .generate(&request, &mut |s| {
            seen.push_str(s);
            false
        })
        .unwrap();
    assert_eq!(seen, text);
    assert!(request.cancelled());
    assert_eq!(result.finish_reason, FinishReason::Cancelled);
}

#[test]
fn prefix_hits_refresh_the_least_recently_used_order() {
    let path = Fixture::model();
    let cached = Fixture::engine(&path, 3);
    std::fs::remove_file(&path).unwrap();
    let reused = |prompt: &[u32]| Fixture::run(&cached, prompt, 1).1.usage.cached_tokens;
    for id in 1..=3 {
        assert_eq!(reused(&[id]), 0);
    }
    // [1] is the oldest. Reading it before inserting [1, 4] evicts [2].
    assert_eq!(reused(&[1, 4]), 1);
    assert_eq!(reused(&[1, 5]), 1);
    assert_eq!(reused(&[2, 4]), 0);
}

#[test]
fn external_proposals_only_commit_verified_tokens() {
    let path = Fixture::model();
    let different = Fixture::variant(110, false);
    let fresh = Fixture::engine(&path, 0);
    let expected = Fixture::run(&fresh, &PROMPT, 32);
    for width in [1, 2, 5, 12] {
        let mut cfg = EngineConfig::new(path.clone());
        cfg.device = DeviceChoice::CPU;
        cfg.draft_tokens = width;
        cfg.device_options.threads = Some(2);
        cfg.prefix_cache = 2;
        cfg.prefill_chunk = Some(7);
        for proposer in [&path, &different] {
            let engine = Engine::load(&cfg).unwrap().with_draft_model(Fixture::engine(proposer, 0)).unwrap();
            for again in [false, true] {
                let (got, result) = Fixture::run(&engine, &PROMPT, 32);
                assert_eq!(got, expected.0);
                assert_eq!(result.usage.completion_tokens, 32);
                assert_eq!(result.usage.cached_tokens > 0, again);
                assert!(result.usage.drafted_tokens > 0);
                if proposer == &path {
                    assert_eq!(result.usage.accepted_tokens, result.usage.drafted_tokens);
                } else {
                    assert!(result.usage.accepted_tokens < result.usage.drafted_tokens);
                }
            }
            let with_sampling = |e: &Engine| {
                let config = SamplerConfig {
                    temperature: 0.55,
                    top_k: 17,
                    top_p: 0.9,
                    seed: Some(32),
                    repetition_penalty: 1.3,
                    frequency_penalty: 0.15,
                    ..SamplerConfig::default()
                };
                let mut request = GenerationRequest::new(PROMPT.to_vec(), 25, config);
                request.ignore_end = true;
                let mut text = String::new();
                let result = e
                    .generate(&request, &mut |t| {
                        text.push_str(t);
                        true
                    })
                    .unwrap();
                (text, result.usage.completion_tokens)
            };
            assert_eq!(with_sampling(&engine), with_sampling(&fresh));
        }
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(different).unwrap();
}

#[test]
fn draft_vocabulary_is_checked_and_short_context_can_fall_back() {
    let path = Fixture::model();
    let incompatible = Fixture::variant(7, true);
    let target = Fixture::engine(&path, 0);
    let draft = Fixture::engine(&incompatible, 0);
    let err = target.with_draft_model(draft).err().expect("permuted vocabulary");
    assert!(err.to_string().contains("token 17"));
    let mut cfg = EngineConfig::new(path.clone());
    cfg.device = DeviceChoice::CPU;
    cfg.context_length = Some(9);
    cfg.device_options.threads = Some(2);
    let target = Fixture::engine(&path, 0);
    let expected = Fixture::run(&target, &PROMPT, 15);
    let engine = target.with_draft_model(Engine::load(&cfg).unwrap()).unwrap();
    let (got, result) = Fixture::run(&engine, &PROMPT, 15);
    assert_eq!(got, expected.0);
    assert_eq!(result.usage.drafted_tokens, 0);
    cfg.draft_tokens = 0;
    assert!(Engine::load(&cfg).unwrap().with_draft_model(Fixture::engine(&path, 0)).is_err());
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(incompatible).unwrap();
}

#[test]
fn draft_and_history_lookups_can_share_a_request() {
    let path = Fixture::model();
    let mut cfg = EngineConfig::new(path.clone());
    cfg.device = DeviceChoice::CPU;
    cfg.draft_tokens = 3;
    cfg.lookup_draft_tokens = Some(5);
    cfg.device_options.threads = Some(2);
    let fresh = Fixture::engine(&path, 0);
    let engine = Engine::load(&cfg).unwrap().with_draft_model(Fixture::engine(&path, 0)).unwrap();
    let prompt = vec![72; 40];
    let (got, answer) = Fixture::run(&engine, &prompt, 50);
    assert_eq!(got, Fixture::run(&fresh, &prompt, 50).0);
    assert!(answer.usage.drafted_tokens > 0);
    let request = GenerationRequest::new(PROMPT.to_vec(), 60, SamplerConfig::greedy());
    let stopped = engine.generate(&request, &mut |_| false).unwrap();
    assert_eq!(stopped.finish_reason, FinishReason::Cancelled);
    assert_eq!(Fixture::run(&engine, &PROMPT, 20).0, Fixture::run(&fresh, &PROMPT, 20).0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn complete_hits_sample_fresh_rows_and_never_replay_text() {
    let path = Fixture::model();
    let cached = Fixture::engine(&path, 4);
    let fresh = Fixture::engine(&path, 0);
    std::fs::remove_file(path).unwrap();
    let prompt = PROMPT.repeat(3);
    // A one-token answer leaves the sequence at the prompt boundary.
    let (first, result) = Fixture::run(&cached, &prompt, 1);
    assert_eq!(result.usage.cached_tokens, 0);
    assert_eq!(first, Fixture::run(&fresh, &prompt, 1).0);
    let run = |engine: &Engine, seed: u64| {
        let config = SamplerConfig {
            temperature: 0.8,
            top_k: 41,
            top_p: 0.95,
            seed: Some(seed),
            frequency_penalty: 0.3,
            repetition_penalty: 1.25,
            presence_penalty: 0.7,
            ..SamplerConfig::default()
        };
        let mut req = GenerationRequest::new(prompt.clone(), 16, config);
        req.ignore_end = true;
        let mut text = String::new();
        let result = engine
            .generate(&req, &mut |s| {
                text.push_str(s);
                true
            })
            .unwrap();
        assert_eq!(result.usage.completion_tokens, 16);
        (text, result.usage.cached_tokens)
    };
    // (A greedy answer keeps no scores to sample from.)
    run(&cached, 0);
    for seed in [0, 1, 7, 1, 0, u64::MAX] {
        let (text, hit) = run(&cached, seed);
        assert_eq!(hit, prompt.len());
        assert_eq!(text, run(&fresh, seed).0);
    }
    let mut other = prompt.clone();
    other[20] ^= 1;
    assert_eq!(Fixture::run(&cached, &other, 1).1.usage.cached_tokens, 0);
}

#[test]
fn shared_message_root_is_bounded_and_requires_matching_ids() {
    let path = Fixture::model();
    let cached = Fixture::engine(&path, 3);
    let fresh = Fixture::engine(&path, 0);
    let tiny = Fixture::engine(&path, 2);
    std::fs::remove_file(path).unwrap();
    let marker = cached.tokenizer().special("<|im_start|>").unwrap();
    let mut prompt = vec![marker];
    prompt.extend(PROMPT.repeat(6));
    prompt.push(marker);
    prompt.extend(PROMPT);
    for i in 0..6 {
        let end = prompt.len() - 1;
        prompt[end] = i;
        let (again, result) = Fixture::run(&cached, &prompt, 7);
        assert_eq!(result.usage.cached_tokens, if i == 0 { 0 } else { 128 });
        assert_eq!(again, Fixture::run(&fresh, &prompt, 7).0);
        assert_eq!(Fixture::run(&tiny, &prompt, 7).1.usage.cached_tokens, 0);
    }
    // Match the root but change the tail before the second marker.
    prompt[128] ^= 1;
    let (out, result) = Fixture::run(&cached, &prompt, 4);
    assert_eq!(result.usage.cached_tokens, 128);
    assert_eq!(out, Fixture::run(&fresh, &prompt, 4).0);
    prompt[127] ^= 1;
    assert_eq!(Fixture::run(&cached, &prompt, 3).1.usage.cached_tokens, 0);
    // An unrelated branch may evict the old root.
    prompt[128] ^= 1;
    prompt[127] ^= 1;
    assert_eq!(Fixture::run(&cached, &prompt, 3).1.usage.cached_tokens, 0);
}

#[test]
fn a_partial_match_only_teaches_a_future_checkpoint() {
    let path = Fixture::model();
    let cached = Fixture::engine(&path, 4);
    let fresh = Fixture::engine(&path, 0);
    std::fs::remove_file(path).unwrap();
    let mut prompt = PROMPT.repeat(10);
    for (i, expected) in [0, 0, 192, 192].into_iter().enumerate() {
        prompt[195] = i as u32;
        let (text, result) = Fixture::run(&cached, &prompt, 2);
        assert_eq!(result.usage.cached_tokens, expected);
        assert_eq!(text, Fixture::run(&fresh, &prompt, 2).0);
    }
}

#[test]
fn complete_hit_uses_one_entry_and_cancellation_leaves_it_intact() {
    let path = Fixture::model();
    let cached = Fixture::engine(&path, 1);
    std::fs::remove_file(path).unwrap();
    let prompt = &PROMPT.repeat(2)[..32];
    let request = GenerationRequest::new(prompt.to_vec(), 1, SamplerConfig::greedy());
    let (expected, result) = Fixture::run(&cached, prompt, 1);
    assert_eq!(result.usage.cached_tokens, 0);
    request.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    let stopped = cached.generate(&request, &mut |_| panic!("cancelled")).unwrap();
    assert_eq!(stopped.finish_reason, FinishReason::Cancelled);
    let (actual, result) = Fixture::run(&cached, prompt, 1);
    assert_eq!(result.usage.cached_tokens, prompt.len());
    assert_eq!(actual, expected);
    let mut other = prompt.to_vec();
    other[0] ^= 1;
    assert_eq!(Fixture::run(&cached, &other, 1).1.usage.cached_tokens, 0);
    assert_eq!(Fixture::run(&cached, prompt, 1).1.usage.cached_tokens, 0);
}

/// A model whose passes fail when a test says so.
struct Faulty {
    model: Arc<dyn Model>,
    faults: Arc<Mutex<Faults>>,
}

#[derive(Default)]
struct Faults {
    /// Whether a pass of so many tokens over a sequence of a length fails.
    memory: Option<fn(passes: usize, length: usize, tokens: usize) -> bool>,
    /// `forward` fails once guesses were checked.
    replay: bool,
    checked: bool,
    /// Whether the model's own guesses fail, and how often it was asked for some.
    guess: bool,
    guesses: usize,
    /// The passes the model asks for where it may.
    long: Option<usize>,
    /// The tokens of every pass.
    passes: Vec<usize>,
}

struct FaultySequence {
    sequence: Box<dyn Sequence>,
    faults: Arc<Mutex<Faults>>,
}

impl Model for Faulty {
    fn info(&self) -> &ModelInfo {
        self.model.info()
    }

    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError> {
        let sequence = Arc::clone(&self.model).new_sequence(capacity)?;
        Ok(Box::new(FaultySequence { sequence, faults: Arc::clone(&self.faults) }))
    }
}

impl FaultySequence {
    fn pass(&self, tokens: &[u32]) -> Result<(), EngineError> {
        let mut faults = self.faults.lock().unwrap();
        let before = faults.passes.len();
        faults.passes.push(tokens.len());
        match faults.memory {
            Some(fails) if fails(before, self.sequence.len(), tokens.len()) => {
                Err(EngineError::OutOfMemory("injected".into()))
            }
            _ => Ok(()),
        }
    }
}

/// (It cannot rewind: guesses are checked on a copy.)
impl Sequence for FaultySequence {
    fn len(&self) -> usize {
        self.sequence.len()
    }

    fn capacity(&self) -> usize {
        self.sequence.capacity()
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.pass(tokens)?;
        let faults = self.faults.lock().unwrap();
        if faults.replay && faults.checked {
            return Err(EngineError::Device("injected".into()));
        }
        drop(faults);
        self.sequence.forward(tokens)
    }

    fn advance(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        self.pass(tokens)?;
        self.sequence.advance(tokens)
    }

    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, EngineError> {
        self.pass(tokens)?;
        self.faults.lock().unwrap().checked = true;
        self.sequence.forward_all(tokens)
    }

    fn pass_tokens(&self, chunk: usize) -> usize {
        self.faults.lock().unwrap().long.unwrap_or(chunk)
    }

    fn draft(&mut self, _: u32, _: usize) -> Result<Vec<u32>, EngineError> {
        let mut faults = self.faults.lock().unwrap();
        faults.guesses += 1;
        if faults.guess { Err(EngineError::Device("injected".into())) } else { Ok(Vec::new()) }
    }

    fn snapshot(&self) -> Result<Box<dyn Sequence>, EngineError> {
        let sequence = self.sequence.snapshot()?;
        Ok(Box::new(FaultySequence { sequence, faults: Arc::clone(&self.faults) }))
    }
}

impl Faulty {
    fn engine(prefix_cache: usize, chunk: usize, lookup: usize) -> (Engine, Arc<Mutex<Faults>>) {
        Faulty::with(|config| {
            config.prefix_cache = prefix_cache;
            config.prefill_chunk = Some(chunk);
            config.lookup_draft_tokens = Some(lookup);
            config.draft_tokens = 0;
        })
    }

    fn with(set: impl FnOnce(&mut EngineConfig)) -> (Engine, Arc<Mutex<Faults>>) {
        let path = Fixture::model();
        let mut config = EngineConfig::new(path.clone());
        config.device = DeviceChoice::CPU;
        config.device_options.threads = Some(2);
        set(&mut config);
        let faults = Arc::<Mutex<Faults>>::default();
        let shared = Arc::clone(&faults);
        let engine = Engine::load(&config).unwrap();
        std::fs::remove_file(path).unwrap();
        (engine.with_model(|model| Arc::new(Faulty { model, faults: shared })).unwrap(), faults)
    }

    fn prompt(tokens: u32) -> Vec<u32> {
        (0..tokens).map(|i| (i * 31 + 7) % 256).collect()
    }
}

/// Memory that was short for a moment does not slow later prompts down for
/// good, and a prompt that finds none is given up after a few attempts.
#[test]
fn a_shortage_of_memory_shortens_passes_for_a_while_only() {
    let (engine, faults) = Faulty::engine(0, 256, 0);
    let prompt = Faulty::prompt(400);
    let passes = || std::mem::take(&mut faults.lock().unwrap().passes);
    let (expected, _) = Fixture::run(&engine, &prompt, 1);
    assert_eq!(passes(), [256, 144]);
    faults.lock().unwrap().memory = Some(|_, _, tokens| tokens > 100);
    assert_eq!(Fixture::run(&engine, &prompt, 1).0, expected);
    assert_eq!(passes(), [256, 128, 64, 64, 64, 64, 64, 64, 16]);
    faults.lock().unwrap().memory = None;
    let mut prompts = 0;
    while Fixture::run(&engine, &prompt, 1).0 == expected && passes() != [256, 144] {
        prompts += 1;
        assert!(prompts < 20, "the passes stay short");
    }
    // A short prompt's failure says nothing of long passes.
    let (engine, faults) = Faulty::engine(0, 256, 0);
    faults.lock().unwrap().memory = Some(|_, _, _| true);
    let request = GenerationRequest::new(Faulty::prompt(20), 1, SamplerConfig::default());
    assert!(matches!(engine.generate(&request, &mut |_| true), Err(EngineError::OutOfMemory(_))));
    let request = GenerationRequest::new(prompt.clone(), 1, SamplerConfig::default());
    assert!(matches!(engine.generate(&request, &mut |_| true), Err(EngineError::OutOfMemory(_))));
    assert_eq!(faults.lock().unwrap().passes, [20, 256, 128, 64]);
    *faults.lock().unwrap() = Faults::default();
    Fixture::run(&engine, &prompt, 1);
    assert_eq!(faults.lock().unwrap().passes, [256, 144]);
}

/// The sequences of earlier requests give their memory up before passes get
/// shorter, and what a request computed twice does not count as reused.
#[test]
fn cached_sequences_make_room_and_a_second_attempt_reuses_nothing() {
    let (engine, faults) = Faulty::engine(4, 256, 0);
    let prompt = Faulty::prompt(400);
    Fixture::run(&engine, &prompt[..200], 1);
    faults.lock().unwrap().passes.clear();
    faults.lock().unwrap().memory = Some(|passes, _, _| passes == 0);
    let (_, result) = Fixture::run(&engine, &prompt, 1);
    assert_eq!(result.usage.cached_tokens, 0);
    assert_eq!(faults.lock().unwrap().passes, [200, 256, 144]);
}

/// An answer that ended within checked guesses is whole: what would only
/// restore the sequence is not run where nothing keeps it, and cannot fail
/// the request where something does.
#[test]
fn an_answer_that_is_complete_does_not_fail_afterwards() {
    let prompt = [1u32, 2, 3, 4].repeat(8);
    let (text, _) = Fixture::run(&Faulty::engine(0, 512, 7).0, &prompt, 120);
    let mut inside = 0;
    for (end, _) in text.char_indices().skip(1) {
        for cache in [0, 4] {
            let (engine, faults) = Faulty::engine(cache, 512, 7);
            let sampler = SamplerConfig { temperature: 0.0, ..SamplerConfig::default() };
            let mut request = GenerationRequest::new(prompt.clone(), 120, sampler);
            request.ignore_end = true;
            let shown = Mutex::new(String::new());
            // Whoever reads the answer has enough of it at `end`.
            let result = engine.generate(&request, &mut |piece| {
                let mut shown = shown.lock().unwrap();
                shown.push_str(piece);
                let more = shown.len() < end;
                if !more {
                    let mut faults = faults.lock().unwrap();
                    faults.replay = true;
                    inside += usize::from(faults.checked);
                }
                more
            });
            assert_eq!(result.unwrap().finish_reason, FinishReason::Cancelled, "{end}, cache {cache}");
            assert!(text.starts_with(&*shown.lock().unwrap()));
        }
    }
    assert!(inside > 0, "no answer ended after guesses were checked");
}

/// A prompt that finds no memory ends with an error also where the attempts
/// themselves fill the prefix cache: with a checkpoint at the second message of
/// a chat, and with the one before the last token of a short prompt.
#[test]
fn a_prompt_without_memory_ends_with_a_prefix_cache_too() {
    let mut chat = Faulty::prompt(212);
    (chat[0], chat[150]) = (257, 257);
    for (prompt, room) in [(chat, 130usize), (Faulty::prompt(8), 7)] {
        let (engine, faults) = Faulty::engine(4, 256, 0);
        static ROOM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        ROOM.store(room, std::sync::atomic::Ordering::Relaxed);
        faults.lock().unwrap().memory =
            Some(|_, length, tokens| length + tokens > ROOM.load(std::sync::atomic::Ordering::Relaxed));
        let request = GenerationRequest::new(prompt, 1, SamplerConfig::greedy());
        // (An endless loop would take the memory of the test with it: stop it.)
        let cancel = Arc::clone(&request.cancel);
        let done = std::sync::mpsc::channel::<()>();
        let watch = std::thread::spawn(move || {
            if done
                .1
                .recv_timeout(std::time::Duration::from_secs(20))
                .is_err_and(|e| e == std::sync::mpsc::RecvTimeoutError::Timeout)
            {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        let result = engine.generate(&request, &mut |_| true);
        drop(done.0);
        watch.join().unwrap();
        assert!(matches!(result, Err(EngineError::OutOfMemory(_))), "{result:?}");
        assert!(faults.lock().unwrap().passes.len() < 30);
    }
}

/// Requests of one scope never find what those of another left.
#[test]
fn the_prefix_cache_keeps_scopes_apart() {
    let path = Fixture::model();
    let engine = Fixture::engine(&path, 16);
    std::fs::remove_file(&path).unwrap();
    let prompt: Vec<u32> = (0..60).map(|i| (i * 7) % 200).collect();
    let cached = |scope: u64| {
        let mut request = GenerationRequest::new(prompt.clone(), 2, SamplerConfig::greedy());
        request.cache_scope = scope;
        engine.generate(&request, &mut |_| true).unwrap().usage.cached_tokens
    };
    assert_eq!([cached(1), cached(2), cached(0)], [0, 0, 0]);
    assert_eq!([cached(1), cached(2)], [60, 60]);
}

/// What a request is told of its prompt adds up, and so do its numbers.
#[test]
fn events_and_usage_describe_the_request() {
    let path = Fixture::model();
    let engine = Fixture::engine(&path, 4);
    std::fs::remove_file(&path).unwrap();
    let prompt: Vec<u32> = (0..48).map(|i| (i * 7) % 200).collect();
    let mut request = GenerationRequest::new(prompt[..40].to_vec(), 6, SamplerConfig::greedy());
    request.ignore_end = true;
    for (length, cached) in [(40, 0), (48, 40)] {
        request.prompt = prompt[..length].to_vec();
        let (mut steps, mut counts, mut text) = (Vec::new(), Vec::new(), String::new());
        let pause = std::time::Duration::from_millis(20);
        let result = engine
            .generate_events(&request, &mut |event| {
                match event {
                    GenerationEvent::Prompt { total, cached: reused, processed } => {
                        assert_eq!((total, reused), (length, cached));
                        steps.push(processed);
                    }
                    GenerationEvent::Text { text: piece, tokens } => {
                        counts.push(tokens);
                        text.push_str(piece);
                    }
                }
                std::thread::sleep(pause);
                true
            })
            .unwrap();
        // Passes of five tokens.
        assert_eq!(steps[0], cached);
        assert!(steps.is_sorted_by(|a, b| a < b && b - a <= 5) && steps.last() == Some(&length), "{steps:?}");
        assert!(counts.is_sorted() && counts.iter().all(|n| (1..=6).contains(n)), "{counts:?}");
        let usage = &result.usage;
        assert_eq!((usage.prompt_tokens, usage.cached_tokens, usage.completion_tokens), (length, cached, 6));
        assert_eq!(usage.processed_tokens, length - cached);
        assert_eq!(usage.cache_hit_rate(), cached as f64 / length as f64);
        let told = pause.as_secs_f64() * (steps.len() + counts.len()) as f64;
        assert!(usage.waiting_seconds >= told, "{usage:?}");
        assert!(usage.first_token_seconds.unwrap() >= usage.prompt_seconds);
        let speed = usage.generation_tokens_per_second().unwrap();
        assert!((speed * usage.generation_seconds - 5.0).abs() < 1e-6);
        assert_eq!(usage.draft_acceptance_rate(), None);
    }
    // Whoever is told of the prompt can stop the request there.
    let mut told = 0;
    let result =
        engine.generate_events(&GenerationRequest::new(vec![9; 60], 6, SamplerConfig::greedy()), &mut |event| {
            told += 1;
            !matches!(event, GenerationEvent::Prompt { processed: 1.., .. })
        });
    // What was not reached does not count.
    let result = result.unwrap();
    assert_eq!((result.finish_reason, told), (FinishReason::Cancelled, 2));
    assert_eq!((result.usage.prompt_tokens, result.usage.processed_tokens), (60, 5));
}

/// A shortage of memory while an answer is written costs time and no text, whether it meets a token or guesses.
#[test]
fn an_answer_goes_on_after_a_shortage_of_memory() {
    let prompt = [1u32, 2, 3, 4].repeat(20);
    let answer = |engine: &Engine, temperature: f32| {
        let sampler = SamplerConfig { temperature, frequency_penalty: 0.2, seed: Some(5), ..SamplerConfig::default() };
        let sampler = if temperature == 0.0 { SamplerConfig::greedy() } else { sampler };
        let mut request = GenerationRequest::new(prompt.clone(), 60, sampler);
        request.ignore_end = true;
        let mut text = String::new();
        let result = engine.generate(&request, &mut |piece| {
            text.push_str(piece);
            true
        });
        result.map(|result| (text, result.usage.completion_tokens))
    };
    for (temperature, lookup) in [(0.0, 0), (0.0, 7), (0.8, 0), (0.8, 7)] {
        let expected = answer(&Faulty::engine(0, 64, lookup).0, temperature).unwrap();
        assert_eq!(expected.1, 60);
        // At a token, and over every guess after the prompt.
        let at_token = |_: usize, length: usize, _: usize| length == 100;
        let at_guesses = |_: usize, length: usize, tokens: usize| length > 80 && (2..=8).contains(&tokens);
        for fails in [at_token as fn(usize, usize, usize) -> bool, at_guesses] {
            let (engine, faults) = Faulty::engine(4, 64, lookup);
            Fixture::run(&engine, &prompt[..40], 3);
            faults.lock().unwrap().memory = Some(fails);
            let got = answer(&engine, temperature).unwrap();
            assert_eq!(got, expected, "temperature {temperature}, lookup {lookup}");
        }
        // Memory that never comes back ends the request, and soon.
        let (engine, faults) = Faulty::engine(4, 64, lookup);
        faults.lock().unwrap().memory = Some(|_, length, _| length >= 100);
        assert!(matches!(answer(&engine, temperature), Err(EngineError::OutOfMemory(_))));
        assert!(faults.lock().unwrap().passes.len() < 100);
    }
}

/// Guessing is given up for an answer when it fails, and the answer is the same.
#[test]
fn guesses_that_fail_are_not_asked_for_again() {
    let (engine, faults) = Faulty::with(|config| (config.prefix_cache, config.draft_tokens) = (0, 2));
    let prompt = Faulty::prompt(20);
    let (expected, _) = Fixture::run(&engine, &prompt, 30);
    assert!(std::mem::take(&mut faults.lock().unwrap().guesses) > 20);
    faults.lock().unwrap().guess = true;
    assert_eq!(Fixture::run(&engine, &prompt, 30).0, expected);
    assert_eq!(faults.lock().unwrap().guesses, 1);
}

/// A model may ask for long passes, but not while others wait for their next token.
#[test]
fn a_prompt_runs_in_long_passes_only_while_it_is_alone() {
    let (engine, faults) = Faulty::with(|config| (config.context_length, config.prefix_cache) = (Some(4000), 0));
    faults.lock().unwrap().long = Some(2048);
    let long = Faulty::prompt(3000);
    let passes = || std::mem::take(&mut faults.lock().unwrap().passes);
    let (expected, _) = Fixture::run(&engine, &long, 1);
    assert_eq!(passes(), [2048, 952]);
    let mut during = None;
    let request = GenerationRequest::new(Faulty::prompt(10), 2, SamplerConfig::greedy());
    let answered = engine.generate_events(&request, &mut |event| {
        // (The first request is being answered as long as this has not returned.)
        if matches!(event, GenerationEvent::Prompt { processed: 10, .. }) {
            passes();
            during = Some((Fixture::run(&engine, &long, 1).0, passes()));
        }
        true
    });
    answered.unwrap();
    let (text, short) = during.unwrap();
    assert_eq!(text, expected);
    assert!(short.iter().all(|tokens| *tokens <= EngineConfig::DEFAULT_PREFILL_CHUNK_UNIFIED), "{short:?}");
    passes();
    Fixture::run(&engine, &long, 1);
    assert_eq!(passes(), [2048, 952]);
}

/// Templates of reasoning models open the reasoning at the end of a prompt, and leave it out of the
/// earlier answers: the next prompt of a chat repeats the last one only up to
/// where its last message begins. All before that is there already.
#[test]
fn a_chat_continues_from_where_the_last_answer_began() {
    let engine = |prefix_cache: usize| {
        Faulty::with(|config| (config.context_length, config.prefix_cache) = (Some(4000), prefix_cache)).0
    };
    let fresh = engine(0);
    let start = fresh.tokenizer().special("<|im_start|>").unwrap();
    let text = |seed: u32, length: u32| (0..length).map(move |i| (i * 31 + seed * 17) % 256);
    for (cache, system) in [(3, 0), (3, 200), (4, 0), (4, 200)] {
        let cached = engine(cache);
        let mut chat: Vec<u32> = Vec::new();
        if system > 0 {
            chat.push(start);
            chat.extend(text(99, system));
        }
        let mut before = 0;
        for turn in 0..5 {
            chat.push(start);
            chat.extend(text(turn, 600));
            let header = chat.len();
            let prompt: Vec<u32> = chat.iter().copied().chain([start, 9, 10, 11]).collect();
            let (answer, result) = Fixture::run(&cached, &prompt, 5);
            let reused = result.usage.cached_tokens;
            // (To a multiple of 64. The second prompt shows what the template leaves out.)
            if turn != 1 {
                assert!(reused <= before && reused + 64 > before, "cache {cache}, turn {turn}: {reused} of {before}");
            }
            assert_eq!(answer, Fixture::run(&fresh, &prompt, 5).0);
            before = header;
            chat.extend([start, 9]);
            chat.extend(text(turn + 50, 100));
        }
        // Another chat with the same system message finds that one still.
        let other: Vec<u32> = chat[..system as usize + usize::from(system > 0)]
            .iter()
            .copied()
            .chain([start])
            .chain(text(7, 300))
            .collect();
        let reused = Fixture::run(&cached, &other, 1).1.usage.cached_tokens;
        assert_eq!(reused, system as usize / 64 * 64, "cache {cache}");
    }
}

/// Where a template repeats all of the last prompt, its state goes on, and no pass is spent on another.
#[test]
fn a_chat_that_repeats_its_prompts_continues_from_their_ends() {
    let (engine, faults) = Faulty::with(|config| config.context_length = Some(4000));
    let start = engine.tokenizer().special("<|im_start|>").unwrap();
    let (mut chat, mut end) = (Vec::new(), 0);
    for turn in 0..4u32 {
        chat.push(start);
        chat.extend((0..600).map(|i| (i * 31 + turn * 17) % 256));
        chat.extend([start, 9, 10, 11]);
        faults.lock().unwrap().passes.clear();
        let reused = Fixture::run(&engine, &chat, 1).1.usage.cached_tokens;
        assert_eq!(reused, end, "turn {turn}");
        if turn > 0 {
            assert_eq!(faults.lock().unwrap().passes.iter().sum::<usize>(), chat.len() - end);
        }
        end = chat.len();
        chat.extend((0..100).map(|i| (i * 7 + turn) % 256));
    }
}

/// A prompt whose last message is long, as a client may write one itself, is not read again when it is repeated.
#[test]
fn a_long_last_message_is_reused_when_it_comes_again() {
    let (engine, _) = Faulty::with(|config| config.context_length = Some(4000));
    let mut prompt = Faulty::prompt(1200);
    (prompt[0], prompt[700]) = (257, 257);
    Fixture::run(&engine, &prompt, 1);
    assert_eq!(Fixture::run(&engine, &prompt, 1).1.usage.cached_tokens, prompt.len());
}

/// The tokens a model chooses must be those that the tokenizer has a text for.
#[test]
fn a_tokenizer_of_another_vocabulary_is_refused() {
    let path = Fixture::model();
    let file = ModelFile::read(&std::fs::read(&path).unwrap());
    let texts = |key: &str| file.metadata.iter().find(|(k, _)| k == key).unwrap().1.clone();
    let config = EngineConfig { device: DeviceChoice::CPU, ..EngineConfig::new(path.clone()) };
    for tokens in [257, 259, 260] {
        let GGUFValue::Array(GGUFArray::String(mut list)) = texts("tokenizer.ggml.tokens") else { panic!() };
        let GGUFValue::Array(GGUFArray::I32(mut kinds)) = texts("tokenizer.ggml.token_type") else { panic!() };
        list.resize(tokens, "<|more|>".into());
        kinds.resize(tokens, 3);
        let changed = file
            .with("tokenizer.ggml.tokens", Some(GGUFValue::Array(GGUFArray::String(list))))
            .with("tokenizer.ggml.token_type", Some(GGUFValue::Array(GGUFArray::I32(kinds))));
        std::fs::write(&path, changed.bytes()).unwrap();
        let loaded = Engine::load(&config);
        assert_eq!(loaded.is_ok(), tokens == 259, "{tokens} tokens: {:?}", loaded.err());
    }
    std::fs::remove_file(path).unwrap();
}

/// Weights are read from the file while the model runs: one that is written to is another model.
#[test]
fn a_model_file_that_is_written_to_ends_the_answers() {
    let path = Fixture::model();
    let (engine, moved) = (Fixture::engine(&path, 0), path.with_extension("moved"));
    let request = GenerationRequest::new(vec![5, 6, 7], 2, SamplerConfig::default());
    let answer = || engine.generate(&request, &mut |_| true);
    assert!(answer().is_ok() && engine.failure().is_none());
    // Another file in its place leaves the open one as it was.
    std::fs::rename(&path, &moved).unwrap();
    std::fs::write(&path, b"another model").unwrap();
    assert!(answer().is_ok() && engine.failure().is_none());
    std::fs::rename(&moved, &path).unwrap();
    std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(b"more").unwrap();
    assert!(matches!(answer(), Err(EngineError::GGUF(_))));
    assert!(engine.failure().is_some());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_context_beyond_the_trained_one_is_told() {
    let path = Fixture::model();
    // (The model was trained for 512.)
    let exceeded = |context: Option<usize>, overrides: &[&str]| {
        let mut config = EngineConfig { device: DeviceChoice::CPU, ..EngineConfig::new(path.clone()) };
        config.context_length = context;
        config.metadata_overrides = overrides.iter().map(|o| MetadataOverride::parse(o).unwrap()).collect();
        Engine::load(&config).unwrap().exceeded_context()
    };
    assert_eq!(exceeded(None, &[]), None);
    assert_eq!(exceeded(Some(512), &[]), None);
    assert_eq!(exceeded(Some(513), &[]), Some(512));
    let yarn = [
        "qwen35.rope.scaling.type=str:yarn",
        "qwen35.rope.scaling.factor=float:4",
        "qwen35.rope.scaling.original_context_length=int:512",
    ];
    assert_eq!(exceeded(Some(2048), &yarn), None);
    assert_eq!(exceeded(Some(2049), &yarn), Some(2048));
    std::fs::remove_file(path).unwrap();
}

/// What is told of a prompt while it runs is what its usage says in the end, also where a later
/// attempt finds what an earlier one of the same request computed.
#[test]
fn a_prompt_that_starts_again_does_not_count_as_reused() {
    let (engine, faults) = Faulty::engine(4, 256, 0);
    faults.lock().unwrap().memory = Some(|_, length, tokens| length > 0 && tokens > 64);
    let mut chat = Faulty::prompt(212);
    (chat[0], chat[130]) = (257, 257);
    let mut told = Vec::new();
    let result = engine.generate_events(&GenerationRequest::new(chat, 1, SamplerConfig::greedy()), &mut |event| {
        if let GenerationEvent::Prompt { cached, processed, .. } = event {
            told.push((cached, processed));
        }
        true
    });
    assert_eq!(result.unwrap().usage.cached_tokens, 0);
    assert!(told.iter().filter(|(_, processed)| *processed == 128).count() > 1, "{told:?}");
    assert!(told.iter().all(|(cached, _)| *cached == 0), "{told:?}");
}
