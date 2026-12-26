//! A whole model: prompt processing and generation of a synthetic `qwen35`
//! model (random weights, 8 layers, hidden size 1024) on the device of
//! `ERTLM_BENCH_DEVICE`, with Q8_0 and Q4_0 weights.

mod support;

use std::path::PathBuf;
use std::sync::Arc;

use ertlm::gguf::{GGUFArray, GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm::quant::GGMLType;
use ertlm::{Architectures, Backend, DeviceChoice, DeviceOptions, Model, Sequence, Weights};

use support::{Bench, Random, Work};

struct Synthetic;

impl Synthetic {
    const HIDDEN: u64 = 1024;
    const FFN: u64 = 3072;
    const LAYERS: u64 = 8;
    const VOCAB: u64 = 8192;
    const HEADS: u64 = 8;
    const KV_HEADS: u64 = 2;
    const HEAD_DIM: u64 = 128;
    const KEY_HEADS: u64 = 4;
    const VALUE_HEADS: u64 = 8;
    const STATE: u64 = 128;

    /// The model file, written to the temporary directory.
    fn write(matrix_type: GGMLType) -> PathBuf {
        let (h, f) = (Synthetic::HIDDEN, Synthetic::FFN);
        let channels: u64 = 2 * Synthetic::KEY_HEADS * Synthetic::STATE + Synthetic::VALUE_HEADS * Synthetic::STATE;
        let inner: u64 = Synthetic::VALUE_HEADS * Synthetic::STATE;
        let mut random: Random = Random(42);
        let mut w: GGUFWriter = GGUFWriter::new();
        let u = |v: u64| GGUFValue::U32(v as u32);
        w.set("general.architecture", GGUFValue::String("qwen35".into()))
            .set("qwen35.block_count", u(Synthetic::LAYERS))
            .set("qwen35.context_length", u(4096))
            .set("qwen35.embedding_length", u(h))
            .set("qwen35.feed_forward_length", u(f))
            .set("qwen35.attention.head_count", u(Synthetic::HEADS))
            .set("qwen35.attention.head_count_kv", u(Synthetic::KV_HEADS))
            .set("qwen35.attention.key_length", u(Synthetic::HEAD_DIM))
            .set("qwen35.attention.value_length", u(Synthetic::HEAD_DIM))
            .set("qwen35.attention.layer_norm_rms_epsilon", GGUFValue::F32(1e-6))
            .set("qwen35.rope.dimension_count", u(32))
            .set("qwen35.rope.freq_base", GGUFValue::F32(1e7))
            .set("qwen35.rope.dimension_sections", GGUFValue::Array(GGUFArray::I32(vec![11, 11, 10, 0])))
            .set("qwen35.ssm.conv_kernel", u(4))
            .set("qwen35.ssm.state_size", u(Synthetic::STATE))
            .set("qwen35.ssm.group_count", u(Synthetic::KEY_HEADS))
            .set("qwen35.ssm.time_step_rank", u(Synthetic::VALUE_HEADS))
            .set("qwen35.ssm.inner_size", u(inner))
            .set("qwen35.full_attention_interval", u(4));
        let mut matrix = |w: &mut GGUFWriter, name: &str, columns: u64, rows: u64| {
            let values: Vec<f32> = random.values((columns * rows) as usize, 1.0 / (columns as f32).sqrt());
            let mut data: Vec<u8> = vec![0; matrix_type.row_bytes(columns * rows).unwrap() as usize];
            matrix_type.quantize(&values, &mut data).unwrap();
            w.tensor(name, &[columns, rows], matrix_type, data).unwrap();
        };
        let f32s = |values: Vec<f32>| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let ones = |n: u64| f32s(vec![1.0; n as usize]);
        matrix(&mut w, "token_embd.weight", h, Synthetic::VOCAB);
        matrix(&mut w, "output.weight", h, Synthetic::VOCAB);
        w.tensor("output_norm.weight", &[h], GGMLType::F32, ones(h)).unwrap();
        for layer in 0..Synthetic::LAYERS {
            let n = |s: &str| format!("blk.{layer}.{s}");
            w.tensor(&n("attn_norm.weight"), &[h], GGMLType::F32, ones(h)).unwrap();
            w.tensor(&n("post_attention_norm.weight"), &[h], GGMLType::F32, ones(h)).unwrap();
            matrix(&mut w, &n("ffn_gate.weight"), h, f);
            matrix(&mut w, &n("ffn_up.weight"), h, f);
            matrix(&mut w, &n("ffn_down.weight"), f, h);
            if (layer + 1) % 4 != 0 {
                let hv: u64 = Synthetic::VALUE_HEADS;
                matrix(&mut w, &n("attn_qkv.weight"), h, channels);
                matrix(&mut w, &n("attn_gate.weight"), h, inner);
                matrix(&mut w, &n("ssm_alpha.weight"), h, hv);
                matrix(&mut w, &n("ssm_beta.weight"), h, hv);
                matrix(&mut w, &n("ssm_out.weight"), inner, h);
                w.tensor(&n("ssm_a"), &[hv], GGMLType::F32, f32s(vec![-1.0; hv as usize])).unwrap();
                w.tensor(&n("ssm_dt.bias"), &[hv], GGMLType::F32, f32s(vec![0.0; hv as usize])).unwrap();
                w.tensor(
                    &n("ssm_conv1d.weight"),
                    &[4, channels],
                    GGMLType::F32,
                    f32s(vec![0.25; 4 * channels as usize]),
                )
                .unwrap();
                w.tensor(&n("ssm_norm.weight"), &[Synthetic::STATE], GGMLType::F32, ones(Synthetic::STATE)).unwrap();
            } else {
                let (q, kv): (u64, u64) =
                    (Synthetic::HEADS * Synthetic::HEAD_DIM, Synthetic::KV_HEADS * Synthetic::HEAD_DIM);
                matrix(&mut w, &n("attn_q.weight"), h, 2 * q);
                matrix(&mut w, &n("attn_k.weight"), h, kv);
                matrix(&mut w, &n("attn_v.weight"), h, kv);
                matrix(&mut w, &n("attn_output.weight"), q, h);
                w.tensor(&n("attn_q_norm.weight"), &[Synthetic::HEAD_DIM], GGMLType::F32, ones(Synthetic::HEAD_DIM))
                    .unwrap();
                w.tensor(&n("attn_k_norm.weight"), &[Synthetic::HEAD_DIM], GGMLType::F32, ones(Synthetic::HEAD_DIM))
                    .unwrap();
            }
        }
        let path: PathBuf =
            std::env::temp_dir().join(format!("ertlm-bench-{}-{}.gguf", std::process::id(), matrix_type.name()));
        let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        w.write_to(&mut file).unwrap();
        path
    }

    fn device() -> Backend {
        let choice: DeviceChoice =
            DeviceChoice::parse(&std::env::var("ERTLM_BENCH_DEVICE").unwrap_or_else(|_| "cpu".into())).unwrap();
        Backend::open(choice, DeviceOptions::default()).unwrap()
    }
}

fn main() {
    let bench: Bench = Bench::new("model");
    let device: Arc<Backend> = Arc::new(Synthetic::device());
    let tokens: Vec<u32> = (0..128).map(|i| (i * 7919 % Synthetic::VOCAB) as u32).collect();
    for matrix_type in [GGMLType::Q8_0, GGMLType::Q4_0] {
        let name: &str = matrix_type.name();
        if !bench.wants(&format!("{name} ")) && !bench.wants(name) {
            continue;
        }
        let path: PathBuf = Synthetic::write(matrix_type);
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let model: Arc<dyn Model> =
            Architectures::load(&Weights::new(Arc::new(split)).unwrap(), Arc::clone(&device)).unwrap();
        bench.run(&format!("{name} prompt, 128 tokens ({})", device.name()), Work::Tokens(128), || {
            let mut sequence: Box<dyn Sequence> = Arc::clone(&model).new_sequence(4096).unwrap();
            sequence.forward(&tokens).unwrap()
        });
        let mut sequence: Box<dyn Sequence> = Arc::clone(&model).new_sequence(4096).unwrap();
        sequence.forward(&tokens[..64]).unwrap();
        bench.run(&format!("{name} generation, 16 tokens ({})", device.name()), Work::Tokens(16), || {
            if sequence.len() > 1024 {
                sequence = Arc::clone(&model).new_sequence(4096).unwrap();
                sequence.forward(&tokens[..64]).unwrap();
            }
            for token in &tokens[..16] {
                sequence.forward(&[*token]).unwrap();
            }
        });
    }
}
