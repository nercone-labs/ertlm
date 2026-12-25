//! The engine's handling of requests: continuing earlier prompts from the
//! prefix cache, and running requests at the same time. Whatever the engine
//! reuses or interleaves, a request's output must be what it is alone, on a
//! fresh engine.

mod common;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use common::Devices;
use ertlm::{
    AnyBackend, Architectures, DeviceChoice, Engine, EngineConfig, EngineError, FinishReason, GenerationRequest,
    GenerationResult, HostKernels, Model, ModelInfo, SamplerConfig, Sequence, Weights,
};
use ertlm_gguf::{GGUFArray, GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;
use ertlm_tokenizer::ByteLevel;

struct Fixture;

impl Fixture {
    fn model() -> PathBuf {
        Self::variant(7, false)
    }

    fn variant(mut seed: u64, swap: bool) -> PathBuf {
        let mut random = |n: u64| -> Vec<u8> {
            (0..n)
                .flat_map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * 0.4).to_le_bytes()
                })
                .collect()
        };
        let ones = |n: u64| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
        let map: [char; 256] = ByteLevel::byte_to_char();
        let mut tokens: Vec<String> = map.iter().map(|c| c.to_string()).collect();
        if swap {
            tokens.swap(17, 49);
        }
        let mut kinds: Vec<i32> = vec![1; 256];
        for text in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] {
            tokens.push(text.to_string());
            kinds.push(3);
        }
        let vocabulary: u64 = tokens.len() as u64;
        let (h, f): (u64, u64) = (32, 48);
        let mut w: GGUFWriter = GGUFWriter::new();
        let u = |v: u64| GGUFValue::U32(v as u32);
        w.set("general.architecture", GGUFValue::String("qwen35".into()))
            .set("general.name", GGUFValue::String("fixture".into()))
            .set("qwen35.block_count", u(2))
            .set("qwen35.context_length", u(512))
            .set("qwen35.embedding_length", u(h))
            .set("qwen35.feed_forward_length", u(f))
            .set("qwen35.attention.head_count", u(4))
            .set("qwen35.attention.head_count_kv", u(2))
            .set("qwen35.attention.key_length", u(16))
            .set("qwen35.attention.value_length", u(16))
            .set("qwen35.attention.layer_norm_rms_epsilon", GGUFValue::F32(1e-6))
            .set("qwen35.rope.dimension_count", u(4))
            .set("qwen35.rope.freq_base", GGUFValue::F32(10000.0))
            .set("qwen35.ssm.conv_kernel", u(4))
            .set("qwen35.ssm.state_size", u(8))
            .set("qwen35.ssm.group_count", u(2))
            .set("qwen35.ssm.time_step_rank", u(4))
            .set("qwen35.ssm.inner_size", u(32))
            .set("qwen35.full_attention_interval", u(2))
            .set("tokenizer.ggml.model", GGUFValue::String("gpt2".into()))
            .set("tokenizer.ggml.pre", GGUFValue::String("qwen35".into()))
            .set("tokenizer.ggml.tokens", GGUFValue::Array(GGUFArray::String(tokens)))
            .set("tokenizer.ggml.token_type", GGUFValue::Array(GGUFArray::I32(kinds)))
            .set("tokenizer.ggml.merges", GGUFValue::Array(GGUFArray::String(Vec::new())))
            .set("tokenizer.ggml.eos_token_id", u(258));
        let mut put = |name: &str, dims: &[u64], data: Vec<u8>| {
            w.tensor(name, dims, GGMLType::F32, data).unwrap();
        };
        put("token_embd.weight", &[h, vocabulary], random(h * vocabulary));
        put("output_norm.weight", &[h], ones(h));
        for layer in 0..2 {
            let n = |s: &str| format!("blk.{layer}.{s}");
            put(&n("attn_norm.weight"), &[h], ones(h));
            put(&n("post_attention_norm.weight"), &[h], ones(h));
            put(&n("ffn_gate.weight"), &[h, f], random(h * f));
            put(&n("ffn_up.weight"), &[h, f], random(h * f));
            put(&n("ffn_down.weight"), &[f, h], random(h * f));
            if layer == 0 {
                put(&n("attn_qkv.weight"), &[h, 64], random(h * 64));
                put(&n("attn_gate.weight"), &[h, 32], random(h * 32));
                put(&n("ssm_alpha.weight"), &[h, 4], random(h * 4));
                put(&n("ssm_beta.weight"), &[h, 4], random(h * 4));
                put(&n("ssm_a"), &[4], (0..4).flat_map(|_| (-1.0f32).to_le_bytes()).collect());
                put(&n("ssm_dt.bias"), &[4], random(4));
                put(&n("ssm_conv1d.weight"), &[4, 64], random(4 * 64));
                put(&n("ssm_norm.weight"), &[8], ones(8));
                put(&n("ssm_out.weight"), &[32, h], random(32 * h));
            } else {
                put(&n("attn_q.weight"), &[h, 128], random(h * 128));
                put(&n("attn_k.weight"), &[h, 32], random(h * 32));
                put(&n("attn_v.weight"), &[h, 32], random(h * 32));
                put(&n("attn_output.weight"), &[64, h], random(64 * h));
                put(&n("attn_q_norm.weight"), &[16], ones(16));
                put(&n("attn_k_norm.weight"), &[16], ones(16));
            }
        }
        let mut bytes: Vec<u8> = Vec::new();
        w.write_to(&mut bytes).unwrap();
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-engine-test-{}-{n}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn engine(path: &Path, prefix_cache: usize) -> Engine {
        let mut config: EngineConfig = EngineConfig::new(path.to_path_buf());
        config.threads = 2;
        config.prefix_cache = prefix_cache;
        config.prefill_chunk = Some(5);
        Engine::load(&config).unwrap()
    }

    /// Greedy generation of `max` tokens: the text and the result.
    fn run(engine: &Engine, prompt: &[u32], max: usize) -> (String, GenerationResult) {
        let sampler: SamplerConfig = SamplerConfig { temperature: 0.0, ..SamplerConfig::default() };
        let mut request: GenerationRequest = GenerationRequest::new(prompt.to_vec(), max, sampler);
        request.ignore_end = true;
        let mut text: String = String::new();
        let result: GenerationResult = engine
            .generate(&request, &mut |t: &str| {
                text.push_str(t);
                true
            })
            .unwrap();
        (text, result)
    }
}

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
        cfg.draft_tokens = width;
        cfg.threads = 2;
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
    cfg.context_length = Some(9);
    cfg.threads = 2;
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
    cfg.draft_tokens = 3;
    cfg.lookup_draft_tokens = 5;
    cfg.threads = 2;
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

/// Where the memory of a device suffices for short passes only, a prompt that
/// asks for long ones is answered all the same.
#[test]
fn a_prompt_goes_on_in_shorter_passes_when_memory_runs_out() {
    let path = Fixture::model();
    let prompt: Vec<u32> = (0..400).map(|i| (i * 31 + 7) % 256).collect();
    for info in Devices::all() {
        let config = |chunk: usize, memory: usize| {
            let mut config = EngineConfig::new(path.clone());
            config.threads = 2;
            config.device = DeviceChoice::Interface(info.backend, 0);
            config.prefill_chunk = Some(chunk);
            config.draft_tokens = 0;
            // (With every weight left to the host, the limit is the passes' alone.)
            config.device_options.reserve = Some(usize::MAX);
            config.device_options.memory = Some(memory);
            config
        };
        let request =
            GenerationRequest::new(prompt.clone(), 4, SamplerConfig { temperature: 0.0, ..SamplerConfig::default() });
        let run = |config: &EngineConfig| {
            let mut text = String::new();
            let engine = Engine::load(config)?;
            engine.generate(&request, &mut |t| {
                text.push_str(t);
                true
            })?;
            Ok::<String, EngineError>(text)
        };
        let whole = run(&config(512, 1 << 30)).unwrap();
        let mut shortened = 0;
        // Where the device uses the host's memory, a chunk of cache pages counts
        // too: 32 MiB, and an eighth of the limit stays free.
        let base: usize = if info.unified_memory { 36 << 20 } else { 0 };
        for memory in (1..16).map(|i| base + (i << 18)) {
            // One pass over the prompt, without an engine to divide it.
            let one = AnyBackend::open(
                DeviceChoice::Interface(info.backend, 0),
                HostKernels::new(2),
                config(512, memory).device_options,
            )
            .map_err(EngineError::from)
            .and_then(|backend| {
                let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default())?;
                let model = Architectures::load(&Weights::new(Arc::new(split))?, &backend)?;
                model.new_sequence(512)?.forward(&prompt)
            });
            let short = run(&config(64, memory));
            let long = run(&config(512, memory));
            assert!(long.is_ok() || short.is_err(), "{}: {memory} bytes: {long:?}, {short:?}", info.name);
            if let Ok(text) = long {
                assert_eq!(text, whole, "{}: {memory} bytes", info.name);
                shortened += usize::from(matches!(one, Err(EngineError::OutOfMemory(_))));
            }
        }
        assert!(shortened > 0, "{}: no limit was too small for the whole prompt alone", info.name);
    }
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

    fn snapshot(&self) -> Result<Box<dyn Sequence>, EngineError> {
        let sequence = self.sequence.snapshot()?;
        Ok(Box::new(FaultySequence { sequence, faults: Arc::clone(&self.faults) }))
    }
}

impl Faulty {
    fn engine(prefix_cache: usize, chunk: usize, lookup: usize) -> (Engine, Arc<Mutex<Faults>>) {
        let mut config = EngineConfig::new(Fixture::model());
        config.threads = 2;
        config.prefix_cache = prefix_cache;
        config.prefill_chunk = Some(chunk);
        config.lookup_draft_tokens = lookup;
        config.draft_tokens = 0;
        let faults = Arc::<Mutex<Faults>>::default();
        let shared = Arc::clone(&faults);
        let engine = Engine::load(&config).unwrap();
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
