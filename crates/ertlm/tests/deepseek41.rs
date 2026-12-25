//! The `deepseek41` architecture against llama.cpp, on a small model with
//! random weights (see `deepseek4.rs`; the reference is
//! `tests/data/deepseek41.logits.bin`). The shape exercises: ratio 1 and 2
//! compression, a layer reading another's compressed rows, a layer taking
//! another's choice, a candidate source and a later index source restricted
//! to its blocks, two Engram modules (with unmapped tokens), the lagged
//! hyper-connections, a window shorter than the prompt, clamps and YaRN.

use std::path::PathBuf;
use std::sync::Arc;

use ertlm::{Architectures, CPUBackend, CPUKernels, Device, Model, Sequence, Weights};
use ertlm_gguf::{GGUFArray, GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

struct Shape;

impl Shape {
    const HIDDEN: usize = 64;
    const VOCAB: usize = 64;
    const LAYERS: usize = 6;
    const RATIOS: [u32; 6] = [0, 1, 2, 2, 2, 0];
    const KV_SOURCES: [u32; 2] = [1, 2];
    const INDEX_SOURCES: [u32; 3] = [1, 2, 4];
    const CANDIDATE_SOURCE: u32 = 2;
    const CANDIDATE_BLOCKS: u32 = 2;
    const CANDIDATE_SIZE: u32 = 4;
    const ENGRAM_LAYERS: [u32; 2] = [0, 3];
    const NGRAM: usize = 3;
    const PER_NGRAM: usize = 2;
    const ENGRAM_DIM: usize = 16;
    const ENGRAM_SIZES: [u64; 8] = [7, 11, 13, 5, 17, 3, 19, 23];
    const HEADS: usize = 4;
    /// Not equal to `INDEXER_DIM`: llama.cpp (the reference) hangs when they
    /// are equal (see "Problems found in llama.cpp" in `.docs/testing.md`).
    const HEAD_DIM: usize = 32;
    const ROPE: usize = 16;
    const Q_RANK: usize = 32;
    const WINDOW: usize = 8;
    const GROUPS: usize = 2;
    const OUT_RANK: usize = 16;
    const STREAMS: usize = 4;
    /// Many heads: a block scores exactly 0 only when every head's product is
    /// negative, and ties at the edge of the kept blocks are broken
    /// differently by llama.cpp (`std::partial_sort`) and ErtLM.
    const INDEXER_HEADS: usize = 16;
    /// Not equal to `HEAD_DIM` (see there).
    const INDEXER_DIM: usize = 64;
    const TOP_K: usize = 3;
    const EXPERTS: usize = 8;
    const USED: usize = 2;
    const FFN: usize = 32;
    const SHARED: usize = 1;
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32
    }

    fn values(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

struct Model4;

impl Model4 {
    /// The GGUF file of the test model (f32 weights).
    fn bytes() -> Vec<u8> {
        let r: &mut Random = &mut Random(7);
        let arch = |key: &str| format!("deepseek41.{key}");
        let (h, d, s) = (Shape::HIDDEN, Shape::HEAD_DIM, Shape::STREAMS);
        let mut w: GGUFWriter = GGUFWriter::new();
        let tokens: Vec<String> = (0..Shape::VOCAB).map(|i| format!("t{i}")).collect();
        let offsets: Vec<u64> =
            Shape::ENGRAM_SIZES.iter().scan(0, |at, s| Some(std::mem::replace(at, *at + s))).collect();
        let table_rows: usize = Shape::ENGRAM_SIZES.iter().sum::<u64>() as usize;
        // Tokens 40.. are unmapped (-1); token 2 pads.
        let token_map: Vec<i32> = (0..Shape::VOCAB as i32).map(|t| if t >= 40 { -1 } else { (t * 7) % 40 }).collect();
        let multipliers: Vec<u64> =
            (0..2 * Shape::NGRAM as u64).map(|i| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 3)).collect();
        w.set("general.architecture", GGUFValue::String("deepseek41".into()))
            .set("general.name", GGUFValue::String("ertlm-test".into()))
            .set("tokenizer.ggml.model", GGUFValue::String("gpt2".into()))
            .set("tokenizer.ggml.pre", GGUFValue::String("default".into()))
            .set("tokenizer.ggml.tokens", GGUFValue::Array(GGUFArray::String(tokens)))
            .set("tokenizer.ggml.token_type", GGUFValue::Array(GGUFArray::I32(vec![1; Shape::VOCAB])))
            .set("tokenizer.ggml.merges", GGUFValue::Array(GGUFArray::String(Vec::new())))
            .set("tokenizer.ggml.bos_token_id", GGUFValue::U32(0))
            .set("tokenizer.ggml.eos_token_id", GGUFValue::U32(1))
            .set(&arch("block_count"), GGUFValue::U32(Shape::LAYERS as u32))
            .set(&arch("context_length"), GGUFValue::U32(4096))
            .set(&arch("embedding_length"), GGUFValue::U32(h as u32))
            .set(&arch("feed_forward_length"), GGUFValue::U32(Shape::FFN as u32))
            .set(&arch("attention.head_count"), GGUFValue::U32(Shape::HEADS as u32))
            .set(&arch("attention.head_count_kv"), GGUFValue::U32(1))
            .set(&arch("attention.key_length"), GGUFValue::U32(d as u32))
            .set(&arch("attention.value_length"), GGUFValue::U32(d as u32))
            .set(&arch("attention.layer_norm_rms_epsilon"), GGUFValue::F32(1e-6))
            .set(&arch("attention.q_lora_rank"), GGUFValue::U32(Shape::Q_RANK as u32))
            .set(&arch("attention.sliding_window"), GGUFValue::U32(Shape::WINDOW as u32))
            .set(&arch("attention.output_group_count"), GGUFValue::U32(Shape::GROUPS as u32))
            .set(&arch("attention.output_lora_rank"), GGUFValue::U32(Shape::OUT_RANK as u32))
            .set(&arch("attention.compress_rope_freq_base"), GGUFValue::F32(160000.0))
            .set(&arch("attention.compress_ratios"), GGUFValue::Array(GGUFArray::U32(Shape::RATIOS.to_vec())))
            .set(&arch("attention.indexer.head_count"), GGUFValue::U32(Shape::INDEXER_HEADS as u32))
            .set(&arch("attention.indexer.key_length"), GGUFValue::U32(Shape::INDEXER_DIM as u32))
            .set(&arch("attention.indexer.top_k"), GGUFValue::U32(Shape::TOP_K as u32))
            .set(&arch("rope.dimension_count"), GGUFValue::U32(Shape::ROPE as u32))
            .set(&arch("rope.freq_base"), GGUFValue::F32(10000.0))
            .set(&arch("rope.scaling.type"), GGUFValue::String("yarn".into()))
            .set(&arch("rope.scaling.factor"), GGUFValue::F32(4.0))
            .set(&arch("rope.scaling.original_context_length"), GGUFValue::U32(64))
            .set(&arch("hyper_connection.count"), GGUFValue::U32(s as u32))
            .set(&arch("hyper_connection.sinkhorn_iterations"), GGUFValue::U32(3))
            .set(&arch("hyper_connection.epsilon"), GGUFValue::F32(1e-6))
            .set(&arch("hash_layer_count"), GGUFValue::U32(0))
            .set(&arch("attention.kv_source_layers"), GGUFValue::Array(GGUFArray::U32(Shape::KV_SOURCES.to_vec())))
            .set(
                &arch("attention.indexer.source_layers"),
                GGUFValue::Array(GGUFArray::U32(Shape::INDEX_SOURCES.to_vec())),
            )
            .set(&arch("attention.indexer.candidate_source_layer"), GGUFValue::I32(Shape::CANDIDATE_SOURCE as i32))
            .set(&arch("attention.indexer.candidate_top_k_blocks"), GGUFValue::U32(Shape::CANDIDATE_BLOCKS))
            .set(&arch("attention.indexer.candidate_block_size"), GGUFValue::U32(Shape::CANDIDATE_SIZE))
            .set(&arch("ple.layers"), GGUFValue::Array(GGUFArray::U32(Shape::ENGRAM_LAYERS.to_vec())))
            .set(&arch("ple.ngram_size"), GGUFValue::U32(Shape::NGRAM as u32))
            .set(&arch("ple.heads_per_ngram"), GGUFValue::U32(Shape::PER_NGRAM as u32))
            .set(&arch("embedding_length_per_layer_input"), GGUFValue::U32(Shape::ENGRAM_DIM as u32))
            .set(&arch("ple.layer_multipliers"), GGUFValue::Array(GGUFArray::U64(multipliers)))
            .set(&arch("ple.head_offsets"), GGUFValue::Array(GGUFArray::U64(offsets)))
            .set(&arch("ple.head_vocab_sizes"), GGUFValue::Array(GGUFArray::U64(Shape::ENGRAM_SIZES.to_vec())))
            .set(&arch("engram.pad_token_id"), GGUFValue::U32(2))
            .set(&arch("engram.token_map"), GGUFValue::Array(GGUFArray::I32(token_map)))
            .set(&arch("expert_count"), GGUFValue::U32(Shape::EXPERTS as u32))
            .set(&arch("expert_used_count"), GGUFValue::U32(Shape::USED as u32))
            .set(&arch("expert_feed_forward_length"), GGUFValue::U32(Shape::FFN as u32))
            .set(&arch("expert_shared_count"), GGUFValue::U32(Shape::SHARED as u32))
            .set(&arch("expert_weights_scale"), GGUFValue::F32(1.5))
            .set(&arch("expert_weights_norm"), GGUFValue::Bool(true))
            .set(&arch("expert_gating_func"), GGUFValue::U32(4))
            .set(&arch("swiglu_clamp_exp"), GGUFValue::F32(1.0))
            .set(&arch("swiglu_clamp_shexp"), GGUFValue::F32(1.5));
        let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let put = |w: &mut GGUFWriter, name: &str, dims: &[u64], scale: f32, r: &mut Random| {
            let count: u64 = dims.iter().product();
            w.tensor(name, dims, GGMLType::F32, f32s(&r.values(count as usize, scale))).unwrap();
        };
        let near_one = |w: &mut GGUFWriter, name: &str, n: usize, r: &mut Random| {
            let v: Vec<f32> = (0..n).map(|_| 1.0 + 0.2 * r.next()).collect();
            w.tensor(name, &[n as u64], GGMLType::F32, f32s(&v)).unwrap();
        };
        let lin = |columns: usize| 1.0 / (columns as f32).sqrt();
        let (h64, d64, s64) = (h as u64, d as u64, s as u64);
        let mix: u64 = ((2 + s) * s) as u64;
        put(&mut w, "token_embd.weight", &[h64, Shape::VOCAB as u64], 1.0, r);
        put(&mut w, "output.weight", &[h64, Shape::VOCAB as u64], lin(h), r);
        near_one(&mut w, "output_norm.weight", h, r);
        put(&mut w, "per_layer_token_embd.weight", &[Shape::ENGRAM_DIM as u64, table_rows as u64], 1.0, r);
        for i in 0..Shape::LAYERS {
            let n = |t: &str| format!("blk.{i}.{t}");
            near_one(&mut w, &n("attn_norm.weight"), h, r);
            put(&mut w, &n("attn_sinks.weight"), &[Shape::HEADS as u64], 1.0, r);
            put(&mut w, &n("attn_q_a.weight"), &[h64, Shape::Q_RANK as u64], lin(h), r);
            near_one(&mut w, &n("attn_q_a_norm.weight"), Shape::Q_RANK, r);
            put(
                &mut w,
                &n("attn_q_b.weight"),
                &[Shape::Q_RANK as u64, (Shape::HEADS * d) as u64],
                lin(Shape::Q_RANK),
                r,
            );
            put(&mut w, &n("attn_kv.weight"), &[h64, d64], lin(h), r);
            near_one(&mut w, &n("attn_kv_a_norm.weight"), d, r);
            let group: u64 = (Shape::HEADS * d / Shape::GROUPS) as u64;
            put(
                &mut w,
                &n("attn_output_a.weight"),
                &[group, (Shape::OUT_RANK * Shape::GROUPS) as u64],
                lin(group as usize),
                r,
            );
            put(
                &mut w,
                &n("attn_output_b.weight"),
                &[(Shape::GROUPS * Shape::OUT_RANK) as u64, h64],
                lin(Shape::GROUPS * Shape::OUT_RANK),
                r,
            );
            for part in ["hc_attn", "hc_ffn"] {
                put(&mut w, &n(&format!("{part}_fn.weight")), &[s64 * h64, mix], lin(s * h), r);
                put(&mut w, &n(&format!("{part}_base.weight")), &[mix], 0.5, r);
                put(&mut w, &n(&format!("{part}_scale.weight")), &[3], 1.0, r);
            }
            let ratio: u64 = Shape::RATIOS[i] as u64;
            let (ih, id) = (Shape::INDEXER_HEADS as u64, Shape::INDEXER_DIM as u64);
            if Shape::KV_SOURCES.contains(&(i as u32)) {
                put(&mut w, &n("attn_compressor_kv.weight"), &[h64, d64], lin(h), r);
                if ratio > 1 {
                    put(&mut w, &n("attn_compressor_gate.weight"), &[h64, d64], lin(h), r);
                }
                near_one(&mut w, &n("attn_compressor_norm.weight"), d, r);
                put(&mut w, &n("indexer.attn_k.weight"), &[d64, id], lin(d), r);
                near_one(&mut w, &n("indexer.k_norm.weight"), id as usize, r);
            }
            if Shape::INDEX_SOURCES.contains(&(i as u32)) {
                put(&mut w, &n("indexer.proj.weight"), &[h64, ih], lin(h), r);
                put(&mut w, &n("indexer.attn_q_b.weight"), &[Shape::Q_RANK as u64, ih * id], lin(Shape::Q_RANK), r);
            }
            if Shape::ENGRAM_LAYERS.contains(&(i as u32)) {
                let rows: u64 = ((Shape::NGRAM - 1) * Shape::PER_NGRAM * Shape::ENGRAM_DIM) as u64;
                put(&mut w, &n("engram_kv.weight"), &[rows, h64 * (s64 + 1)], lin(rows as usize), r);
                put(&mut w, &n("engram_gate.weight"), &[h64, s64], 1.0, r);
            }
            put(&mut w, &n("ffn_gate_inp.weight"), &[h64, Shape::EXPERTS as u64], lin(h), r);
            put(&mut w, &n("exp_probs_b.bias"), &[Shape::EXPERTS as u64], 0.3, r);
            near_one(&mut w, &n("ffn_norm.weight"), h, r);
            let (ff, e) = (Shape::FFN as u64, Shape::EXPERTS as u64);
            put(&mut w, &n("ffn_gate_exps.weight"), &[h64, ff, e], lin(h), r);
            put(&mut w, &n("ffn_up_exps.weight"), &[h64, ff, e], lin(h), r);
            put(&mut w, &n("ffn_down_exps.weight"), &[ff, h64, e], lin(Shape::FFN), r);
            let sf: u64 = ff * Shape::SHARED as u64;
            put(&mut w, &n("ffn_gate_shexp.weight"), &[h64, sf], lin(h), r);
            put(&mut w, &n("ffn_up_shexp.weight"), &[h64, sf], lin(h), r);
            put(&mut w, &n("ffn_down_shexp.weight"), &[sf, h64], lin(sf as usize), r);
        }
        let mut out: Vec<u8> = Vec::new();
        w.write_to(&mut out).unwrap();
        out
    }

    fn load(device: &Device) -> Arc<dyn Model> {
        // One file per call: the tests run in parallel.
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call: usize = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-{call}-dsv41.gguf", std::process::id()));
        std::fs::write(&path, Model4::bytes()).unwrap();
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        Architectures::load(&Weights::new(Arc::new(split)).unwrap(), device).unwrap()
    }

    /// llama.cpp's logits: positions x vocabulary.
    fn reference() -> Vec<f32> {
        let path: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/deepseek41.logits.bin");
        let bytes: Vec<u8> = std::fs::read(path).expect("tests/data/deepseek41.logits.bin");
        let positions: usize = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let vocabulary: usize = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        assert_eq!((positions, vocabulary), (TOKENS.len(), Shape::VOCAB));
        bytes[8..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }
}

/// 140 tokens: the ratio-2 layers see 70 rows of which the indexer keeps 3
/// (among 2 candidate blocks of 4), and the window is 8.
const TOKENS: [u32; 140] = {
    let mut t: [u32; 140] = [0; 140];
    let mut i: usize = 0;
    while i < 140 {
        t[i] = ((i * 37 + 11) % 64) as u32;
        i += 1;
    }
    t
};

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// Writes the test model to `ERTLM_DEEPSEEK41_GGUF` and its token ids next to
/// it, for regenerating the reference (`cargo test -- --ignored`).
#[test]
#[ignore]
fn write_model() {
    let path: String = std::env::var("ERTLM_DEEPSEEK41_GGUF").expect("ERTLM_DEEPSEEK41_GGUF");
    std::fs::write(&path, Model4::bytes()).unwrap();
    let ids: Vec<String> = TOKENS.iter().map(u32::to_string).collect();
    std::fs::write(format!("{path}.ids"), ids.join(" ")).unwrap();
}

#[test]
fn snapshots_continue_independently() {
    let device: Device = Device::CPU(Arc::new(CPUBackend::new(CPUKernels::new(2).exact(true))));
    snapshot_continues_independently(&Model4::load(&device), &TOKENS[..40], TOKENS.len());
}

#[test]
fn logits_match_llama_cpp() {
    let reference: Vec<f32> = Model4::reference();
    let v: usize = Shape::VOCAB;
    let device: Device = Device::CPU(Arc::new(CPUBackend::new(CPUKernels::new(2).exact(true))));
    let model: Arc<dyn Model> = Model4::load(&device);
    let mut one: Box<dyn Sequence> = Arc::clone(&model).new_sequence(TOKENS.len()).unwrap();
    for (p, token) in TOKENS.iter().enumerate() {
        let got: Vec<f32> = one.forward(&[*token]).unwrap();
        let difference: f32 = max_difference(&got, &reference[p * v..(p + 1) * v]);
        assert!(difference < 2e-3, "position {p}: logits differ by {difference}");
    }
    for split in [5, 64, TOKENS.len()] {
        let mut chunked: Box<dyn Sequence> = Arc::clone(&model).new_sequence(TOKENS.len()).unwrap();
        let mut got: Vec<f32> = Vec::new();
        for chunk in TOKENS.chunks(split) {
            got = chunked.forward(chunk).unwrap();
        }
        let difference: f32 = max_difference(&got, &reference[(TOKENS.len() - 1) * v..]);
        assert!(difference < 2e-3, "chunks of {split}: logits differ by {difference}");
    }
}

/// The same on the GPU, with every weight on it and with every expert on
/// the CPU, when this build has a GPU and the machine too.
#[cfg(feature = "gpu")]
#[test]
fn gpu_logits_match_llama_cpp() {
    let Some(info) = ertlm::GPUBackend::devices().into_iter().next() else {
        assert!(std::env::var_os("ERTLM_REQUIRE_GPU").is_none(), "a GPU was required but none was found");
        eprintln!("no GPU: skipping");
        return;
    };
    let reference: Vec<f32> = Model4::reference();
    let v: usize = Shape::VOCAB;
    for limit in [None, Some(0)] {
        let backend = ertlm::GPUBackend::open(
            &info,
            CPUKernels::new(2).exact(true),
            Device::DEFAULT_GPU_RESERVE,
            Default::default(),
        )
        .unwrap();
        let device: Device = Device::GPU(Arc::new(backend.with_expert_limit(limit)));
        let model: Arc<dyn Model> = Model4::load(&device);
        let mut one: Box<dyn Sequence> = Arc::clone(&model).new_sequence(TOKENS.len()).unwrap();
        for (p, token) in TOKENS.iter().enumerate() {
            let got: Vec<f32> = one.forward(&[*token]).unwrap();
            let difference: f32 = max_difference(&got, &reference[p * v..(p + 1) * v]);
            assert!(
                difference < 2e-3,
                "experts on the GPU at most {limit:?}, position {p}: logits differ by {difference}"
            );
        }
        let mut all: Box<dyn Sequence> = Arc::clone(&model).new_sequence(TOKENS.len()).unwrap();
        let got: Vec<f32> = all.forward(&TOKENS).unwrap();
        let difference: f32 = max_difference(&got, &reference[(TOKENS.len() - 1) * v..]);
        assert!(difference < 2e-3, "experts on the GPU at most {limit:?}, all at once: logits differ by {difference}");
    }
}

/// A snapshot continues exactly as the sequence it was taken from would have,
/// whatever happens to that sequence afterwards.
fn snapshot_continues_independently(model: &Arc<dyn Model>, tokens: &[u32], capacity: usize) {
    let (prefix, rest) = tokens.split_at(tokens.len() / 2);
    let mut original: Box<dyn Sequence> = Arc::clone(model).new_sequence(capacity).unwrap();
    original.advance(prefix).unwrap();
    let mut copy: Box<dyn Sequence> = original.snapshot().unwrap();
    assert_eq!(copy.len(), prefix.len());
    // The original goes elsewhere first.
    let elsewhere: Vec<u32> = rest.iter().rev().copied().collect();
    original.forward(&elsewhere).unwrap();
    let got: Vec<f32> = copy.forward(rest).unwrap();
    let mut fresh: Box<dyn Sequence> = Arc::clone(model).new_sequence(capacity).unwrap();
    fresh.forward(prefix).unwrap();
    let expected: Vec<f32> = fresh.forward(rest).unwrap();
    assert_eq!(got, expected, "the snapshot's continuation differs");
    // The logits after every token of a window are those of running it token by token.
    let mut window: Box<dyn Sequence> = Arc::clone(model).new_sequence(capacity).unwrap();
    window.forward(prefix).unwrap();
    let all: Vec<Vec<f32>> = window.forward_all(rest).unwrap();
    let mut single: Box<dyn Sequence> = Arc::clone(model).new_sequence(capacity).unwrap();
    single.forward(prefix).unwrap();
    assert_eq!(all.len(), rest.len());
    for (t, token) in rest.iter().enumerate() {
        let one: Vec<f32> = single.forward(&[*token]).unwrap();
        let difference: f32 = one.iter().zip(&all[t]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(difference < 1e-3, "window position {t}: logits differ by {difference}");
    }
}
