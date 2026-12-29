//! Text trunk against llama.cpp's `nemochonk` implementation on small deterministic GGUFs.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ertlm::{Architectures, Backend, DeviceOptions, Model, Weights};
use ertlm_gguf::{GGUFArray, GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

use common::Devices;
use common::files::ModelFile;
use common::sequences::Sequences;

const TOKENS: [u32; 19] = [2, 9, 4, 5, 16, 13, 2, 8, 0, 7, 4, 31, 5, 9, 7, 17, 1, 0, 28];

struct Shape;

impl Shape {
    const HIDDEN: u64 = 16;
    const VOCAB: u64 = 32;
    const HEADS: u64 = 2;
    const HEAD_DIM: u64 = 32;
    const INDEX_HEADS: u64 = 8;
    const INDEX_DIM: u64 = 64;
    const GDP_HEADS: u64 = 2;
    const GDP_KEY: u64 = 128;
    const GDP_VALUE: u64 = 64;
    const DENSE: u64 = 32;
    const EXPERTS: u64 = 4;
    const EXPERT: u64 = 12;
    const LATENT: u64 = 8;
}

struct TestWeights {
    writer: GGUFWriter,
    random: u64,
    pad_rank: bool,
}

impl TestWeights {
    fn new(logit_bias: bool, pad_rank: bool, invalid_heads: bool) -> TestWeights {
        use Shape as S;
        let mut writer: GGUFWriter = GGUFWriter::new();
        let tokens: Vec<String> = (0..S::VOCAB).map(|i| char::from(b'!' + i as u8).to_string()).collect();
        writer
            .set("general.architecture", GGUFValue::String("nemochonk".into()))
            .set("tokenizer.ggml.model", GGUFValue::String("gpt2".into()))
            .set("tokenizer.ggml.pre", GGUFValue::String("tekken-num3".into()))
            .set("tokenizer.ggml.tokens", GGUFValue::Array(GGUFArray::String(tokens)))
            .set("tokenizer.ggml.token_type", GGUFValue::Array(GGUFArray::I32(vec![1; S::VOCAB as usize])))
            .set("tokenizer.ggml.merges", GGUFValue::Array(GGUFArray::String(Vec::new())))
            .set("tokenizer.ggml.bos_token_id", GGUFValue::U32(0))
            .set("tokenizer.ggml.eos_token_id", GGUFValue::U32(1));
        for (key, value) in [
            ("block_count", 3),
            ("context_length", 4096),
            ("embedding_length", S::HIDDEN),
            ("attention.head_count", S::HEADS),
            ("attention.key_length", S::HEAD_DIM),
            ("attention.value_length", S::HEAD_DIM),
            ("attention.indexer.head_count", S::INDEX_HEADS),
            ("attention.indexer.key_length", S::INDEX_DIM),
            ("attention.indexer.top_k", 3),
            ("ssm.conv_kernel", 4),
            ("ssm.group_count", S::GDP_HEADS),
            ("ssm.state_size", S::GDP_KEY),
            ("ssm.time_step_rank", S::GDP_HEADS),
            ("ssm.inner_size", S::GDP_HEADS * S::GDP_VALUE),
            ("hyper_connection.count", 3),
            ("moe_latent_size", S::LATENT),
            ("expert_count", S::EXPERTS),
            ("expert_used_count", 2),
            ("expert_shared_count", 1),
            ("expert_gating_func", 2),
        ] {
            writer.set(&format!("nemochonk.{key}"), GGUFValue::U32(value as u32));
        }
        for (key, value) in [
            ("attention.head_count_kv", [0, if invalid_heads { 2 } else { 1 }, 0]),
            ("feed_forward_length", [S::DENSE as u32, 0, 0]),
            ("expert_feed_forward_length", [0, S::EXPERT as u32, 0]),
        ] {
            writer.set(&format!("nemochonk.{key}"), GGUFValue::Array(GGUFArray::U32(value.to_vec())));
        }
        writer
            .set("nemochonk.router_bias_space", GGUFValue::String(if logit_bias { "logit" } else { "score" }.into()))
            .set("nemochonk.expert_weights_norm", GGUFValue::Bool(true))
            .set("nemochonk.expert_weights_scale", GGUFValue::F32(3.16))
            .set("nemochonk.attention.layer_norm_rms_epsilon", GGUFValue::F32(1.0e-5))
            .set("nemochonk.attention.layer_norm_epsilon", GGUFValue::F32(1.0e-6));
        if logit_bias {
            writer.set("nemochonk.ssm.decay_min", GGUFValue::F32(-0.5));
        }
        let mut test: TestWeights = TestWeights { writer, random: 89123, pad_rank };
        test.random_tensor("token_embd.weight", &[S::HIDDEN, S::VOCAB], 0.0, 0.3);
        test.matrix("output.weight", S::HIDDEN, S::VOCAB);
        test.tensor("hc_head_read.weight", &[3], &[0.23, 0.6, 0.34]);
        test.norm("output_norm.weight", S::HIDDEN);

        for i in 0..3 {
            let path: String = format!("blk.{i}");
            test.streams(&path, "attn");
            if i == 1 {
                test.attention(&path);
                test.streams(&path, "ffn");
                test.moe(&path);
            } else {
                test.gdp(&path);
                if i == 0 {
                    test.streams(&path, "ffn");
                    test.matrix(&format!("{path}.ffn_up.weight"), S::HIDDEN, S::DENSE);
                    test.matrix(&format!("{path}.ffn_down.weight"), S::DENSE, S::HIDDEN);
                }
            }
        }
        test
    }

    fn tensor(&mut self, name: &str, dims: &[u64], values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut shape: Vec<u64> = dims.to_vec();
        if self.pad_rank {
            shape.resize(4, 1);
        }
        self.writer.tensor(name, &shape, GGMLType::F32, bytes).unwrap();
    }

    fn random_tensor(&mut self, name: &str, dims: &[u64], center: f32, magnitude: f32) {
        let count: u64 = dims.iter().product();
        let values: Vec<f32> = (0..count)
            .map(|_| {
                self.random = self.random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                center + magnitude * (2.0 * ((self.random >> 40) as f32 / (1 << 24) as f32) - 1.0)
            })
            .collect();
        self.tensor(name, dims, &values);
    }

    fn norm(&mut self, name: &str, width: u64) {
        self.random_tensor(name, &[width], 1.1, 0.3);
    }

    fn matrix(&mut self, name: &str, input: u64, output: u64) {
        self.random_tensor(name, &[input, output], 0.0, 1.0 / (input as f32).sqrt());
    }

    fn streams(&mut self, path: &str, block: &str) {
        self.norm(&format!("{path}.{block}_norm.weight"), Shape::HIDDEN);
        self.tensor(&format!("{path}.hc_{block}_read.weight"), &[3], &[0.17, 0.26, 0.85]);
        self.tensor(&format!("{path}.hc_{block}_write.weight"), &[3], &[0.12, 0.49, 0.78]);
        self.tensor(
            &format!("{path}.hc_{block}_mix.weight"),
            &[3, 3],
            &[0.91, 0.03, 0.01, 0.02, 0.89, 0.04, 0.05, 0.01, 0.98],
        );
    }

    fn gdp(&mut self, path: &str) {
        use Shape as S;
        let q: u64 = S::GDP_HEADS * S::GDP_KEY;
        let v: u64 = S::GDP_HEADS * S::GDP_VALUE;
        for (name, width) in [
            ("attn_q", q),
            ("attn_k", q * 3),
            ("attn_v", v * 3),
            ("attn_gate", v),
            ("ssm_alpha", S::GDP_HEADS),
            ("ssm_beta", S::GDP_HEADS * 3),
        ] {
            self.matrix(&format!("{path}.{name}.weight"), S::HIDDEN, width);
        }
        self.matrix(&format!("{path}.attn_output.weight"), v, S::HIDDEN);
        self.random_tensor(&format!("{path}.ssm_conv1d.weight"), &[4, q * 4 + v * 3], 0.08, 0.7);
        self.tensor(&format!("{path}.ssm_a.weight"), &[S::GDP_HEADS], &[-0.68, -0.74]);
        self.tensor(&format!("{path}.ssm_dt.bias"), &[S::GDP_HEADS], &[0.16, -0.4]);
        self.norm(&format!("{path}.ssm_norm.weight"), v);
    }

    fn attention(&mut self, path: &str) {
        use Shape as S;
        let q: u64 = S::HEADS * S::HEAD_DIM;
        for (name, width) in [
            ("attn_q", q),
            ("attn_k", S::HEAD_DIM),
            ("attn_v", S::HEAD_DIM),
            ("indexer.attn_q_b", S::INDEX_DIM * S::INDEX_HEADS),
            ("indexer.attn_k", S::INDEX_DIM),
            ("indexer.proj", S::INDEX_HEADS),
        ] {
            self.matrix(&format!("{path}.{name}.weight"), S::HIDDEN, width);
        }
        self.matrix(&format!("{path}.attn_output.weight"), q, S::HIDDEN);
        for (name, width) in [("q_norm", S::HIDDEN), ("k_norm", S::INDEX_DIM)] {
            self.norm(&format!("{path}.indexer.{name}.weight"), width);
            self.random_tensor(&format!("{path}.indexer.{name}.bias"), &[width], 0.0, 0.06);
        }
    }

    fn moe(&mut self, path: &str) {
        use Shape as S;
        self.tensor(&format!("{path}.hc_moe_read.weight"), &[3], &[0.69, 0.38, 0.13]);
        self.norm(&format!("{path}.ffn_pre_exp_norm.weight"), S::HIDDEN);
        self.norm(&format!("{path}.ffn_routed_norm.weight"), S::LATENT);
        self.tensor(&format!("{path}.exp_probs_b.bias"), &[S::EXPERTS], &[0.14, -0.1, 0.2, -0.07]);
        self.matrix(&format!("{path}.ffn_gate_inp.weight"), S::HIDDEN, S::EXPERTS);
        self.matrix(&format!("{path}.ffn_latent_down.weight"), S::HIDDEN, S::LATENT);
        self.matrix(&format!("{path}.ffn_latent_up.weight"), S::LATENT, S::HIDDEN);
        self.matrix(&format!("{path}.ffn_up_shexp.weight"), S::HIDDEN, S::EXPERT);
        self.matrix(&format!("{path}.ffn_down_shexp.weight"), S::EXPERT, S::HIDDEN);
        self.random_tensor(&format!("{path}.ffn_up_exps.weight"), &[S::LATENT, S::EXPERT, S::EXPERTS], 0.0, 0.35);
        self.random_tensor(&format!("{path}.ffn_down_exps.weight"), &[S::EXPERT, S::LATENT, S::EXPERTS], 0.0, 0.29);
    }

    fn write(self, path: &Path) {
        let mut file: std::fs::File = std::fs::File::create_new(path).unwrap();
        self.writer.write_to(&mut file).unwrap();
    }

    fn bytes(self) -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::new();
        self.writer.write_to(&mut bytes).unwrap();
        bytes
    }

    fn open(self) -> Weights {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let call: usize = CALLS.fetch_add(1, Ordering::Relaxed);
        let path: PathBuf =
            std::env::temp_dir().join(format!("ertlm-test-{}-{call}-nemochonk.gguf", std::process::id()));
        self.write(&path);
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(path).unwrap();
        Weights::new(Arc::new(split)).unwrap()
    }

    fn load(self, device: &Arc<Backend>) -> Result<Arc<dyn Model>, ertlm::EngineError> {
        let weights: Weights = self.open();
        Architectures::load(&weights, Arc::clone(device))
    }
}

#[test]
#[ignore = "writes synthetic GGUFs for regenerating the llama.cpp reference"]
fn export_reference_inputs() {
    let path: PathBuf = std::env::var_os("ERTLM_NEMOCHONK_REFERENCE").map(PathBuf::from).unwrap();
    TestWeights::new(false, false, false).write(&path.join("score.gguf"));
    TestWeights::new(true, false, false).write(&path.join("logit.gguf"));
    std::fs::write(path.join("ids"), TOKENS.map(|t| t.to_string()).join(" ")).unwrap();
}

#[test]
fn rejects_multiple_key_value_heads() {
    let result: Result<Arc<dyn Model>, ertlm::EngineError> =
        TestWeights::new(false, false, true).load(&Devices::cpu(true));
    assert!(matches!(result, Err(ertlm::EngineError::Invalid(_))));
}

fn compare(actual: &[f32], reference: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), reference.len());
    let error: f32 = actual
        .iter()
        .zip(reference)
        .map(|(&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0.0, f32::max);
    assert!(error < tolerance, "maximum absolute logit error: {error}");
}

#[test]
fn score_and_logit_bias_match_llama_cpp() {
    let fixtures: [(bool, bool, &[u8]); 2] = [
        (false, true, include_bytes!("data/nemochonk-score.logits.bin")),
        (true, false, include_bytes!("data/nemochonk-logit.logits.bin")),
    ];
    for (logit_bias, pad_rank, bytes) in fixtures {
        let positions: usize = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        let vocabulary: usize = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        assert_eq!((positions, vocabulary), (TOKENS.len(), Shape::VOCAB as usize));
        let reference: Vec<f32> = bytes[8..].as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)).collect();
        for limit in [None, Some(0)] {
            let options = DeviceOptions { expert_limit: limit, ..DeviceOptions::default() };
            Devices::each(&options, |_, device| {
                let model: Arc<dyn Model> = TestWeights::new(logit_bias, pad_rank, false).load(device).unwrap();
                let mut batch: Box<dyn ertlm::Sequence> = Arc::clone(&model).new_sequence(TOKENS.len()).unwrap();
                let all: Vec<f32> = batch.forward_all(&TOKENS).unwrap().into_iter().flatten().collect();
                compare(&all, &reference, 4.0e-4);

                let mut advanced = Arc::clone(&model).new_sequence(TOKENS.len()).unwrap();
                advanced.advance(&TOKENS[..6]).unwrap();
                compare(&advanced.forward(&TOKENS[6..]).unwrap(), &reference[(positions - 1) * vocabulary..], 4.0e-4);

                let mut chunked: Box<dyn ertlm::Sequence> = model.new_sequence(TOKENS.len()).unwrap();
                assert!(chunked.forward(&[Shape::VOCAB as u32]).is_err());
                assert_eq!(chunked.len(), 0);
                let prefix: Vec<f32> = chunked.forward(&TOKENS[..6]).unwrap();
                compare(&prefix, &reference[5 * vocabulary..6 * vocabulary], 4.0e-4);
                let mut snapshot: Box<dyn ertlm::Sequence> = chunked.snapshot().unwrap();
                for (i, token) in TOKENS.iter().enumerate().skip(6) {
                    let logits: Vec<f32> = chunked.forward(&[*token]).unwrap();
                    compare(&logits, &reference[i * vocabulary..(i + 1) * vocabulary], 4.0e-4);
                }
                let restored: Vec<f32> = snapshot.forward(&TOKENS[6..]).unwrap();
                compare(&restored, &reference[(positions - 1) * vocabulary..], 4.0e-4);
                assert!(chunked.forward(&[0]).is_err());
                assert_eq!(chunked.len(), TOKENS.len());
            });
        }
    }
}

#[test]
fn rank_padding_cannot_hide_non_unit_axes() {
    let weights: Weights = TestWeights::new(false, true, false).open();
    assert!(weights.vector("blk.0.hc_attn_mix.weight", &[3]).is_err());
    assert!(weights.matrix("blk.1.ffn_up_exps.weight", Shape::LATENT as usize, Shape::EXPERT as usize).is_err());
    assert!(weights.matrices("blk.1.ffn_up_exps.weight", Shape::EXPERT as usize, Shape::LATENT as usize, 4).is_err());
}

/// Past the pages of the caches (256 rows, 1024 keys of an indexer): however the
/// tokens are divided, and from a snapshot, the logits are the same.
#[test]
fn long_sequences_do_not_depend_on_their_division() {
    let tokens: Vec<u32> = (0..1300u32).map(|i| (i.wrapping_mul(i) * 7 + i * 37 + 11) % Shape::VOCAB as u32).collect();
    let model: Arc<dyn Model> = TestWeights::new(true, false, false).load(&Devices::cpu(true)).unwrap();
    let mut one: Box<dyn ertlm::Sequence> = Arc::clone(&model).new_sequence(tokens.len()).unwrap();
    let expected: Vec<Vec<f32>> = tokens.iter().map(|token| one.forward(&[*token]).unwrap()).collect();
    for split in [257, tokens.len()] {
        let mut chunked: Box<dyn ertlm::Sequence> = Arc::clone(&model).new_sequence(tokens.len()).unwrap();
        let mut got: Vec<Vec<f32>> = Vec::new();
        for chunk in tokens.chunks(split) {
            got.extend(chunked.forward_all(chunk).unwrap());
            chunked = chunked.snapshot().unwrap();
        }
        for (position, (got, expected)) in got.iter().zip(&expected).enumerate() {
            let difference: f32 = got.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(difference < 1e-3, "chunks of {split}, position {position}: logits differ by {difference}");
        }
    }
}

#[test]
fn a_changed_file_is_refused_or_runs() {
    ModelFile::is_refused_or_runs(&TestWeights::new(false, false, false).bytes());
}

#[test]
fn a_model_with_weights_nothing_reads_is_refused() {
    ModelFile::takes_only(&TestWeights::new(false, false, false).bytes(), &[], &["blk.0.attn_q.bias", "blk.9.x"]);
}

#[test]
fn sequences_used_in_any_order_equal_new_ones() {
    let model: Arc<dyn Model> = TestWeights::new(true, false, false).load(&Devices::cpu(true)).unwrap();
    Sequences::equal_new_ones(&model, 0..6);
}
