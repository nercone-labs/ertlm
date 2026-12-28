//! A small model for the engine's tests.

use std::path::{Path, PathBuf};

use ertlm::{DeviceChoice, Engine, EngineConfig, GenerationRequest, GenerationResult, SamplerConfig};
use ertlm_gguf::{GGUFArray, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;
use ertlm_tokenizer::ByteLevel;

pub struct Fixture;

impl Fixture {
    pub fn model() -> PathBuf {
        Self::variant(7, false)
    }

    pub fn variant(mut seed: u64, swap: bool) -> PathBuf {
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

    pub fn engine(path: &Path, prefix_cache: usize) -> Engine {
        let mut config: EngineConfig = EngineConfig::new(path.to_path_buf());
        config.device = DeviceChoice::CPU;
        config.device_options.threads = Some(2);
        config.prefix_cache = prefix_cache;
        config.prefill_chunk = Some(5);
        Engine::load(&config).unwrap()
    }

    /// Greedy generation of `max` tokens: the text and the result.
    pub fn run(engine: &Engine, prompt: &[u32], max: usize) -> (String, GenerationResult) {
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
