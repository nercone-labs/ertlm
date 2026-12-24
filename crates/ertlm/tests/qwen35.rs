//! The `qwen35` architecture against a direct transcription of Hugging Face's
//! `modeling_qwen3_5.py` (in f64, one token at a time), on a small model with
//! random weights.
//!
//! The model is made in Hugging Face's parameterisation and converted the way
//! llama.cpp's converter does: zero-centred norm weights get `+1`, `A_log`
//! becomes `-exp(A_log)`, and the Gated DeltaNet value heads are reordered
//! from grouped (head `h` reads key head `h / ratio`) to tiled (`h % key_heads`).

use std::path::PathBuf;
use std::sync::Arc;

use ertlm::{Architectures, CPUBackend, CPUKernels, Device, MetadataOverride, Model, Sequence, Weights};
use ertlm_gguf::{GGUFArray, GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

#[derive(Clone, Copy)]
struct Shape;

impl Shape {
    const HIDDEN: usize = 64;
    const FFN: usize = 96;
    const VOCAB: usize = 50;
    const LAYERS: usize = 4;
    const INTERVAL: usize = 4;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 16;
    const ROPE_DIMS: usize = 4;
    const ROPE_BASE: f64 = 10000.0;
    const CONV: usize = 4;
    const KEY_HEADS: usize = 2;
    const VALUE_HEADS: usize = 4;
    const KEY_DIM: usize = 8;
    const VALUE_DIM: usize = 8;
    const EPS: f64 = 1e-6;

    fn recurrent(layer: usize) -> bool {
        !(layer + 1).is_multiple_of(Shape::INTERVAL)
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn values(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

/// A matrix `rows x columns`, row-major, `y = W x`.
#[derive(Clone)]
struct Linear {
    rows: usize,
    columns: usize,
    w: Vec<f64>,
}

impl Linear {
    fn random(r: &mut Random, rows: usize, columns: usize) -> Linear {
        Linear { rows, columns, w: r.values(rows * columns, 1.0 / (columns as f64).sqrt()) }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows).map(|i| (0..self.columns).map(|j| self.w[i * self.columns + j] * x[j]).sum()).collect()
    }

    /// The rows in the order `order` (row `i` of the result is row `order[i]`).
    fn permute_rows(&self, order: &[usize], block: usize) -> Linear {
        let mut w: Vec<f64> = Vec::with_capacity(self.w.len());
        for o in order {
            w.extend_from_slice(&self.w[o * block * self.columns..(o + 1) * block * self.columns]);
        }
        Linear { w, ..self.clone() }
    }

    fn permute_columns(&self, order: &[usize], block: usize) -> Linear {
        let mut w: Vec<f64> = vec![0.0; self.w.len()];
        for i in 0..self.rows {
            for (new, old) in order.iter().enumerate() {
                for k in 0..block {
                    w[i * self.columns + new * block + k] = self.w[i * self.columns + old * block + k];
                }
            }
        }
        Linear { w, ..self.clone() }
    }
}

/// Hugging Face parameters of one layer.
enum HFMixer {
    Attention {
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        q_norm: Vec<f64>,
        k_norm: Vec<f64>,
    },
    DeltaNet {
        in_proj_qkv: Linear,
        in_proj_z: Linear,
        in_proj_b: Linear,
        in_proj_a: Linear,
        conv: Vec<f64>,
        dt_bias: Vec<f64>,
        a_log: Vec<f64>,
        norm: Vec<f64>,
        out_proj: Linear,
    },
}

struct HFLayer {
    input_norm: Vec<f64>,
    mixer: HFMixer,
    post_norm: Vec<f64>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

struct HFModel {
    embed: Vec<f64>,
    layers: Vec<HFLayer>,
    norm: Vec<f64>,
    lm_head: Linear,
    /// `rope_scaling = {"rope_type": "yarn", "factor": .0,
    /// "original_max_position_embeddings": .1}`, if set.
    yarn: Option<(f64, usize)>,
}

enum HFState {
    Attention { keys: Vec<Vec<f64>>, values: Vec<Vec<f64>> },
    DeltaNet { conv: Vec<Vec<f64>>, state: Vec<f64> },
}

impl HFModel {
    fn random(seed: u64) -> HFModel {
        let r: &mut Random = &mut Random(seed);
        let h: usize = Shape::HIDDEN;
        let key: usize = Shape::KEY_HEADS * Shape::KEY_DIM;
        let value: usize = Shape::VALUE_HEADS * Shape::VALUE_DIM;
        let layers: Vec<HFLayer> = (0..Shape::LAYERS)
            .map(|i| HFLayer {
                input_norm: r.values(h, 0.3),
                mixer: if Shape::recurrent(i) {
                    HFMixer::DeltaNet {
                        in_proj_qkv: Linear::random(r, 2 * key + value, h),
                        in_proj_z: Linear::random(r, value, h),
                        in_proj_b: Linear::random(r, Shape::VALUE_HEADS, h),
                        in_proj_a: Linear::random(r, Shape::VALUE_HEADS, h),
                        conv: r.values((2 * key + value) * Shape::CONV, 0.5),
                        dt_bias: r.values(Shape::VALUE_HEADS, 1.0),
                        a_log: r.values(Shape::VALUE_HEADS, 1.0),
                        norm: r.values(Shape::VALUE_DIM, 0.3).iter().map(|v| 1.0 + v).collect(),
                        out_proj: Linear::random(r, h, value),
                    }
                } else {
                    HFMixer::Attention {
                        q_proj: Linear::random(r, 2 * Shape::HEADS * Shape::HEAD_DIM, h),
                        k_proj: Linear::random(r, Shape::KV_HEADS * Shape::HEAD_DIM, h),
                        v_proj: Linear::random(r, Shape::KV_HEADS * Shape::HEAD_DIM, h),
                        o_proj: Linear::random(r, h, Shape::HEADS * Shape::HEAD_DIM),
                        q_norm: r.values(Shape::HEAD_DIM, 0.3),
                        k_norm: r.values(Shape::HEAD_DIM, 0.3),
                    }
                },
                post_norm: r.values(h, 0.3),
                gate: Linear::random(r, Shape::FFN, h),
                up: Linear::random(r, Shape::FFN, h),
                down: Linear::random(r, h, Shape::FFN),
            })
            .collect();
        HFModel {
            embed: r.values(Shape::VOCAB * h, 1.0),
            layers,
            norm: r.values(h, 0.3),
            lm_head: Linear::random(r, Shape::VOCAB, h),
            yarn: None,
        }
    }

    /// `Qwen3_5RMSNorm`: zero-centred weight.
    fn rms_norm(x: &[f64], w: &[f64]) -> Vec<f64> {
        let scale: f64 = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + Shape::EPS).sqrt();
        x.iter().zip(w).map(|(v, g)| v * scale * (1.0 + g)).collect()
    }

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f64) -> f64 {
        x * HFModel::sigmoid(x)
    }

    /// The rotary frequencies and the factor on cos and sin: plain, or as
    /// Hugging Face's `_compute_yarn_parameters` (beta_fast 32, beta_slow 1,
    /// truncated correction range, attention factor `0.1 ln(factor) + 1`).
    fn rope_parameters(&self) -> (Vec<f64>, f64) {
        let dim: f64 = Shape::ROPE_DIMS as f64;
        let base: f64 = Shape::ROPE_BASE;
        let extrapolation: Vec<f64> = (0..Shape::ROPE_DIMS / 2).map(|i| base.powf(-((2 * i) as f64) / dim)).collect();
        let Some((factor, original)) = self.yarn else { return (extrapolation, 1.0) };
        let correction = |rotations: f64| -> f64 {
            dim * (original as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln())
        };
        let low: f64 = correction(32.0).floor().max(0.0);
        let mut high: f64 = correction(1.0).ceil().min(dim - 1.0);
        if low == high {
            high += 0.001;
        }
        let frequencies: Vec<f64> = extrapolation
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let ramp: f64 = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                let keep: f64 = 1.0 - ramp;
                e / factor * (1.0 - keep) + e * keep
            })
            .collect();
        let attention: f64 = if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 };
        (frequencies, attention)
    }

    /// `rotate_half` rotary embedding of the first `ROPE_DIMS` of a head.
    fn rope(&self, x: &mut [f64], position: usize) {
        let half: usize = Shape::ROPE_DIMS / 2;
        let (frequencies, attention) = self.rope_parameters();
        for (i, inv) in frequencies.iter().enumerate() {
            let (sin, cos) = (position as f64 * inv).sin_cos();
            let (sin, cos) = (sin * attention, cos * attention);
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * cos - b * sin;
            x[i + half] = b * cos + a * sin;
        }
    }

    fn new_state(&self) -> Vec<HFState> {
        let channels: usize = 2 * Shape::KEY_HEADS * Shape::KEY_DIM + Shape::VALUE_HEADS * Shape::VALUE_DIM;
        (0..Shape::LAYERS)
            .map(|i| {
                if Shape::recurrent(i) {
                    HFState::DeltaNet {
                        conv: vec![vec![0.0; Shape::CONV - 1]; channels],
                        state: vec![0.0; Shape::VALUE_HEADS * Shape::KEY_DIM * Shape::VALUE_DIM],
                    }
                } else {
                    HFState::Attention { keys: Vec::new(), values: Vec::new() }
                }
            })
            .collect()
    }

    /// Logits after `token` at `position`.
    fn step(&self, states: &mut [HFState], token: usize, position: usize) -> Vec<f64> {
        let h: usize = Shape::HIDDEN;
        let mut x: Vec<f64> = self.embed[token * h..(token + 1) * h].to_vec();
        for (layer, state) in self.layers.iter().zip(states.iter_mut()) {
            let normed: Vec<f64> = HFModel::rms_norm(&x, &layer.input_norm);
            let mixed: Vec<f64> = match (&layer.mixer, state) {
                (
                    HFMixer::Attention { q_proj, k_proj, v_proj, o_proj, q_norm, k_norm },
                    HFState::Attention { keys, values },
                ) => {
                    let d: usize = Shape::HEAD_DIM;
                    let qg: Vec<f64> = q_proj.apply(&normed);
                    let k: Vec<f64> = k_proj.apply(&normed);
                    let v: Vec<f64> = v_proj.apply(&normed);
                    let mut k_heads: Vec<f64> = Vec::new();
                    for head in k.chunks(d) {
                        let mut n: Vec<f64> = HFModel::rms_norm(head, k_norm);
                        self.rope(&mut n, position);
                        k_heads.extend(n);
                    }
                    keys.push(k_heads);
                    values.push(v);
                    let mut out: Vec<f64> = Vec::new();
                    for head in 0..Shape::HEADS {
                        let mut q: Vec<f64> = HFModel::rms_norm(&qg[head * 2 * d..head * 2 * d + d], q_norm);
                        self.rope(&mut q, position);
                        let gate: &[f64] = &qg[head * 2 * d + d..(head + 1) * 2 * d];
                        let kv: usize = head / (Shape::HEADS / Shape::KV_HEADS);
                        let scores: Vec<f64> = keys
                            .iter()
                            .map(|k| (0..d).map(|i| q[i] * k[kv * d + i]).sum::<f64>() / (d as f64).sqrt())
                            .collect();
                        let max: f64 = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let e: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                        let total: f64 = e.iter().sum();
                        for i in 0..d {
                            let o: f64 = e.iter().zip(values.iter()).map(|(p, v)| p / total * v[kv * d + i]).sum();
                            out.push(o * HFModel::sigmoid(gate[i]));
                        }
                    }
                    o_proj.apply(&out)
                }
                (
                    HFMixer::DeltaNet {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_b,
                        in_proj_a,
                        conv,
                        dt_bias,
                        a_log,
                        norm,
                        out_proj,
                    },
                    HFState::DeltaNet { conv: past, state },
                ) => {
                    let (dk, dv, hk, hv) = (Shape::KEY_DIM, Shape::VALUE_DIM, Shape::KEY_HEADS, Shape::VALUE_HEADS);
                    let raw: Vec<f64> = in_proj_qkv.apply(&normed);
                    let mut mixed: Vec<f64> = Vec::new();
                    for (c, input) in raw.iter().enumerate() {
                        let w: &[f64] = &conv[c * Shape::CONV..(c + 1) * Shape::CONV];
                        let mut sum: f64 = w[Shape::CONV - 1] * input;
                        for j in 0..Shape::CONV - 1 {
                            sum += w[j] * past[c][j];
                        }
                        past[c].remove(0);
                        past[c].push(*input);
                        mixed.push(HFModel::silu(sum));
                    }
                    let l2 = |v: &[f64]| -> Vec<f64> {
                        let s: f64 = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
                        v.iter().map(|x| x * s).collect()
                    };
                    let z: Vec<f64> = in_proj_z.apply(&normed);
                    let b: Vec<f64> = in_proj_b.apply(&normed);
                    let a: Vec<f64> = in_proj_a.apply(&normed);
                    let mut out: Vec<f64> = Vec::new();
                    for head in 0..hv {
                        let kh: usize = head / (hv / hk);
                        let q: Vec<f64> =
                            l2(&mixed[kh * dk..(kh + 1) * dk]).iter().map(|v| v / (dk as f64).sqrt()).collect();
                        let k: Vec<f64> = l2(&mixed[(hk + kh) * dk..(hk + kh + 1) * dk]);
                        let v: &[f64] = &mixed[2 * hk * dk + head * dv..2 * hk * dk + (head + 1) * dv];
                        let softplus: f64 = (a[head] + dt_bias[head]).exp().ln_1p();
                        let g: f64 = -a_log[head].exp() * softplus;
                        let beta: f64 = HFModel::sigmoid(b[head]);
                        let s: &mut [f64] = &mut state[head * dk * dv..(head + 1) * dk * dv];
                        for value in s.iter_mut() {
                            *value *= g.exp();
                        }
                        let memory: Vec<f64> = (0..dv).map(|j| (0..dk).map(|i| s[i * dv + j] * k[i]).sum()).collect();
                        let delta: Vec<f64> = (0..dv).map(|j| (v[j] - memory[j]) * beta).collect();
                        for i in 0..dk {
                            for j in 0..dv {
                                s[i * dv + j] += k[i] * delta[j];
                            }
                        }
                        let o: Vec<f64> = (0..dv).map(|j| (0..dk).map(|i| s[i * dv + j] * q[i]).sum()).collect();
                        // RMSNormGated: a plain weight, then silu(z).
                        let scale: f64 = 1.0 / (o.iter().map(|x| x * x).sum::<f64>() / dv as f64 + Shape::EPS).sqrt();
                        for j in 0..dv {
                            out.push(o[j] * scale * norm[j] * HFModel::silu(z[head * dv + j]));
                        }
                    }
                    out_proj.apply(&out)
                }
                _ => unreachable!(),
            };
            for (a, b) in x.iter_mut().zip(&mixed) {
                *a += b;
            }
            let normed: Vec<f64> = HFModel::rms_norm(&x, &layer.post_norm);
            let gate: Vec<f64> = layer.gate.apply(&normed);
            let up: Vec<f64> = layer.up.apply(&normed);
            let act: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| HFModel::silu(*g) * u).collect();
            for (a, b) in x.iter_mut().zip(layer.down.apply(&act)) {
                *a += b;
            }
        }
        self.lm_head.apply(&HFModel::rms_norm(&x, &self.norm))
    }

    /// The GGUF file llama.cpp's converter would write for this model.
    fn to_gguf(&self, matrix_type: GGMLType) -> Vec<u8> {
        let arch = |key: &str| format!("qwen35.{key}");
        let mut w: GGUFWriter = GGUFWriter::new();
        w.set("general.architecture", GGUFValue::String("qwen35".into()))
            .set(&arch("block_count"), GGUFValue::U32(Shape::LAYERS as u32))
            .set(&arch("context_length"), GGUFValue::U32(4096))
            .set(&arch("embedding_length"), GGUFValue::U32(Shape::HIDDEN as u32))
            .set(&arch("feed_forward_length"), GGUFValue::U32(Shape::FFN as u32))
            .set(&arch("attention.head_count"), GGUFValue::U32(Shape::HEADS as u32))
            .set(&arch("attention.head_count_kv"), GGUFValue::U32(Shape::KV_HEADS as u32))
            .set(&arch("attention.key_length"), GGUFValue::U32(Shape::HEAD_DIM as u32))
            .set(&arch("attention.value_length"), GGUFValue::U32(Shape::HEAD_DIM as u32))
            .set(&arch("attention.layer_norm_rms_epsilon"), GGUFValue::F32(Shape::EPS as f32))
            .set(&arch("rope.dimension_count"), GGUFValue::U32(Shape::ROPE_DIMS as u32))
            .set(&arch("rope.freq_base"), GGUFValue::F32(Shape::ROPE_BASE as f32))
            .set(&arch("rope.dimension_sections"), GGUFValue::Array(GGUFArray::I32(vec![1, 1, 0, 0])))
            .set(&arch("ssm.conv_kernel"), GGUFValue::U32(Shape::CONV as u32))
            .set(&arch("ssm.state_size"), GGUFValue::U32(Shape::KEY_DIM as u32))
            .set(&arch("ssm.group_count"), GGUFValue::U32(Shape::KEY_HEADS as u32))
            .set(&arch("ssm.time_step_rank"), GGUFValue::U32(Shape::VALUE_HEADS as u32))
            .set(&arch("ssm.inner_size"), GGUFValue::U32((Shape::VALUE_HEADS * Shape::VALUE_DIM) as u32))
            .set(&arch("full_attention_interval"), GGUFValue::U32(Shape::INTERVAL as u32));
        if let Some((factor, original)) = self.yarn {
            w.set(&arch("rope.scaling.type"), GGUFValue::String("yarn".into()))
                .set(&arch("rope.scaling.factor"), GGUFValue::F32(factor as f32))
                .set(&arch("rope.scaling.original_context_length"), GGUFValue::U32(original as u32));
        }
        let f32s = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect() };
        let plus_one = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| x + 1.0).collect() };
        let add = |w: &mut GGUFWriter, name: &str, dims: &[u64], data: Vec<u8>, t: GGMLType| {
            w.tensor(name, dims, t, data).unwrap();
        };
        let matrix = |m: &Linear| -> (Vec<u64>, Vec<u8>) {
            let values: Vec<f32> = m.w.iter().map(|v| *v as f32).collect();
            let mut out: Vec<u8> = vec![0; matrix_type.row_bytes(values.len() as u64).unwrap() as usize];
            matrix_type.quantize(&values, &mut out).unwrap();
            (vec![m.columns as u64, m.rows as u64], out)
        };
        // Tiled value head `t` is grouped head `(t % key_heads) * ratio + t / key_heads`.
        let ratio: usize = Shape::VALUE_HEADS / Shape::KEY_HEADS;
        let order: Vec<usize> =
            (0..Shape::VALUE_HEADS).map(|t| (t % Shape::KEY_HEADS) * ratio + t / Shape::KEY_HEADS).collect();
        let reorder = |v: &[f64], block: usize| -> Vec<f64> {
            order.iter().flat_map(|o| v[o * block..(o + 1) * block].to_vec()).collect()
        };
        let (e_dims, e) = matrix(&Linear { rows: Shape::VOCAB, columns: Shape::HIDDEN, w: self.embed.clone() });
        add(&mut w, "token_embd.weight", &e_dims, e, matrix_type);
        add(&mut w, "output_norm.weight", &[Shape::HIDDEN as u64], f32s(&plus_one(&self.norm)), GGMLType::F32);
        let (o_dims, o) = matrix(&self.lm_head);
        add(&mut w, "output.weight", &o_dims, o, matrix_type);
        for (i, layer) in self.layers.iter().enumerate() {
            let n = |s: &str| format!("blk.{i}.{s}");
            let put = |w: &mut GGUFWriter, name: &str, m: &Linear| {
                let (dims, data) = matrix(m);
                w.tensor(&n(name), &dims, matrix_type, data).unwrap();
            };
            match &layer.mixer {
                HFMixer::Attention { q_proj, k_proj, v_proj, o_proj, q_norm, k_norm } => {
                    put(&mut w, "attn_q.weight", q_proj);
                    put(&mut w, "attn_k.weight", k_proj);
                    put(&mut w, "attn_v.weight", v_proj);
                    put(&mut w, "attn_output.weight", o_proj);
                    let d: u64 = Shape::HEAD_DIM as u64;
                    w.tensor(&n("attn_q_norm.weight"), &[d], GGMLType::F32, f32s(&plus_one(q_norm))).unwrap();
                    w.tensor(&n("attn_k_norm.weight"), &[d], GGMLType::F32, f32s(&plus_one(k_norm))).unwrap();
                }
                HFMixer::DeltaNet {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    conv,
                    dt_bias,
                    a_log,
                    norm,
                    out_proj,
                } => {
                    let (dk, dv) = (Shape::KEY_DIM, Shape::VALUE_DIM);
                    let key_rows: usize = 2 * Shape::KEY_HEADS * dk;
                    // Rows of the value part, and conv channels, reordered per head.
                    let mut qkv_order: Vec<usize> = (0..key_rows).collect();
                    qkv_order.extend(order.iter().flat_map(|o| (0..dv).map(move |j| key_rows + o * dv + j)));
                    put(&mut w, "attn_qkv.weight", &in_proj_qkv.permute_rows(&qkv_order, 1));
                    put(&mut w, "attn_gate.weight", &in_proj_z.permute_rows(&order, dv));
                    put(&mut w, "ssm_beta.weight", &in_proj_b.permute_rows(&order, 1));
                    put(&mut w, "ssm_alpha.weight", &in_proj_a.permute_rows(&order, 1));
                    put(&mut w, "ssm_out.weight", &out_proj.permute_columns(&order, dv));
                    let conv: Vec<f64> =
                        qkv_order.iter().flat_map(|c| conv[c * Shape::CONV..(c + 1) * Shape::CONV].to_vec()).collect();
                    let channels: u64 = qkv_order.len() as u64;
                    let hv: u64 = Shape::VALUE_HEADS as u64;
                    w.tensor(&n("ssm_conv1d.weight"), &[Shape::CONV as u64, channels], GGMLType::F32, f32s(&conv))
                        .unwrap();
                    w.tensor(&n("ssm_dt.bias"), &[hv], GGMLType::F32, f32s(&reorder(dt_bias, 1))).unwrap();
                    let a: Vec<f64> = reorder(a_log, 1).iter().map(|v| -v.exp()).collect();
                    w.tensor(&n("ssm_a"), &[hv], GGMLType::F32, f32s(&a)).unwrap();
                    w.tensor(&n("ssm_norm.weight"), &[dv as u64], GGMLType::F32, f32s(norm)).unwrap();
                }
            }
            let h: u64 = Shape::HIDDEN as u64;
            w.tensor(&n("attn_norm.weight"), &[h], GGMLType::F32, f32s(&plus_one(&layer.input_norm))).unwrap();
            w.tensor(&n("post_attention_norm.weight"), &[h], GGMLType::F32, f32s(&plus_one(&layer.post_norm))).unwrap();
            put(&mut w, "ffn_gate.weight", &layer.gate);
            put(&mut w, "ffn_up.weight", &layer.up);
            put(&mut w, "ffn_down.weight", &layer.down);
        }
        let mut out: Vec<u8> = Vec::new();
        w.write_to(&mut out).unwrap();
        out
    }
}

struct Loaded;

impl Loaded {
    fn model(bytes: &[u8], name: &str) -> Arc<dyn Model> {
        Loaded::model_on(bytes, name, &Device::CPU(Arc::new(CPUBackend::new(CPUKernels::new(2)))))
    }

    fn model_on(bytes: &[u8], name: &str, device: &Device) -> Arc<dyn Model> {
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-{name}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let weights: Weights = Weights::new(Arc::new(split)).unwrap();
        Architectures::load(&weights, device).unwrap()
    }

    /// The model of `bytes` with `overrides` of its metadata.
    fn model_with(bytes: &[u8], name: &str, overrides: &[&str]) -> Arc<dyn Model> {
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-{name}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let overrides: Vec<MetadataOverride> = overrides.iter().map(|o| MetadataOverride::parse(o).unwrap()).collect();
        let weights: Weights = Weights::new(Arc::new(split)).unwrap().with_overrides(&overrides).unwrap();
        let device: Device = Device::CPU(Arc::new(CPUBackend::new(CPUKernels::new(2))));
        Architectures::load(&weights, &device).unwrap()
    }

    fn max_difference(a: &[f32], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
    }
}

const TOKENS: [u32; 12] = [3, 17, 42, 0, 9, 9, 31, 2, 48, 25, 11, 7];

#[test]
fn logits_match_the_reference_token_by_token() {
    let hf: HFModel = HFModel::random(1);
    let model: Arc<dyn Model> = Loaded::model(&hf.to_gguf(GGMLType::F32), "f32");
    let mut sequence: Box<dyn Sequence> = model.new_sequence(64).unwrap();
    let mut states: Vec<HFState> = hf.new_state();
    for (position, token) in TOKENS.iter().enumerate() {
        let expected: Vec<f64> = hf.step(&mut states, *token as usize, position);
        let got: Vec<f32> = sequence.forward(&[*token]).unwrap();
        let difference: f64 = Loaded::max_difference(&got, &expected);
        assert!(difference < 1e-3, "position {position}: logits differ by {difference}");
    }
    assert_eq!(sequence.len(), TOKENS.len());
}

/// Positions past the original context, with YaRN from the file and from
/// metadata overrides of a file without it.
#[test]
fn yarn_logits_match_the_reference() {
    let mut hf: HFModel = HFModel::random(7);
    hf.yarn = Some((4.0, 8));
    let from_file: Arc<dyn Model> = Loaded::model(&hf.to_gguf(GGMLType::F32), "yarn");
    let plain: Vec<u8> = HFModel { yarn: None, ..HFModel::random(7) }.to_gguf(GGMLType::F32);
    let overridden: Arc<dyn Model> = Loaded::model_with(
        &plain,
        "yarn-override",
        &[
            "qwen35.rope.scaling.type=str:yarn",
            "qwen35.rope.scaling.factor=float:4",
            "qwen35.rope.scaling.original_context_length=int:8",
        ],
    );
    let tokens: Vec<u32> = TOKENS.iter().cycle().take(30).copied().collect();
    for (name, model) in [("file", from_file), ("overrides", overridden)] {
        let mut sequence: Box<dyn Sequence> = model.new_sequence(64).unwrap();
        let mut states: Vec<HFState> = hf.new_state();
        for (position, token) in tokens.iter().enumerate() {
            let expected: Vec<f64> = hf.step(&mut states, *token as usize, position);
            let got: Vec<f32> = sequence.forward(&[*token]).unwrap();
            let difference: f64 = Loaded::max_difference(&got, &expected);
            assert!(difference < 1e-3, "{name}, position {position}: logits differ by {difference}");
        }
    }
}

#[test]
fn metadata_overrides_are_parsed_and_checked() {
    for bad in [
        "qwen35.x",
        "qwen35.x=int",
        "=int:1",
        "qwen35.x=int:1.5",
        "qwen35.x=float:nan",
        "qwen35.x=bool:1",
        "qwen35.x=u8:1",
    ] {
        assert!(MetadataOverride::parse(bad).is_err(), "{bad} was accepted");
    }
    assert_eq!(MetadataOverride::parse("a.b=int:-3").unwrap().value, GGUFValue::I64(-3));
    assert_eq!(MetadataOverride::parse("a.b=float:0.5").unwrap().value, GGUFValue::F64(0.5));
    assert_eq!(MetadataOverride::parse("a.b=bool:true").unwrap().value, GGUFValue::Bool(true));
    assert_eq!(MetadataOverride::parse("a.b=str:x=y:z").unwrap().value, GGUFValue::String("x=y:z".into()));
    // Keys outside the architecture are not read through Weights.
    let bytes: Vec<u8> = HFModel::random(8).to_gguf(GGMLType::F32);
    let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-override.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let weights: Weights = Weights::new(Arc::new(split)).unwrap();
    let other: MetadataOverride = MetadataOverride::parse("general.name=str:x").unwrap();
    assert!(weights.clone().with_overrides(&[other]).is_err());
    let own: MetadataOverride = MetadataOverride::parse("qwen35.context_length=int:99").unwrap();
    assert_eq!(weights.with_overrides(&[own]).unwrap().usize("context_length").unwrap(), 99);
}

#[test]
fn a_prompt_at_once_equals_token_by_token() {
    let hf: HFModel = HFModel::random(2);
    let model: Arc<dyn Model> = Loaded::model(&hf.to_gguf(GGMLType::F32), "batch");
    let mut states: Vec<HFState> = hf.new_state();
    let mut expected: Vec<f64> = Vec::new();
    for (position, token) in TOKENS.iter().enumerate() {
        expected = hf.step(&mut states, *token as usize, position);
    }
    for split in [1, 5, TOKENS.len()] {
        let mut sequence: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
        let mut got: Vec<f32> = Vec::new();
        for chunk in TOKENS.chunks(split) {
            got = sequence.forward(chunk).unwrap();
        }
        let difference: f64 = Loaded::max_difference(&got, &expected);
        assert!(difference < 1e-3, "chunks of {split}: logits differ by {difference}");
    }
}

#[test]
fn quantized_weights_stay_close() {
    let hf: HFModel = HFModel::random(3);
    let model: Arc<dyn Model> = Loaded::model(&hf.to_gguf(GGMLType::Q8_0), "q8");
    let mut sequence: Box<dyn Sequence> = model.new_sequence(64).unwrap();
    let got: Vec<f32> = sequence.forward(&TOKENS).unwrap();
    let mut states: Vec<HFState> = hf.new_state();
    let mut expected: Vec<f64> = Vec::new();
    for (position, token) in TOKENS.iter().enumerate() {
        expected = hf.step(&mut states, *token as usize, position);
    }
    let scale: f64 = expected.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let difference: f64 = Loaded::max_difference(&got, &expected);
    assert!(difference < 0.05 * scale.max(1.0), "Q8_0 logits differ by {difference} (scale {scale})");
}

#[test]
fn snapshots_continue_independently() {
    let hf: HFModel = HFModel::random(6);
    let model: Arc<dyn Model> = Loaded::model(&hf.to_gguf(GGMLType::F32), "snapshot");
    snapshot_continues_independently(&model, &TOKENS, 64);
}

fn verify_prefixes(model: &Arc<dyn Model>, tolerance: f32) {
    let prefix: Vec<_> = TOKENS.iter().copied().cycle().take(31).collect();
    let mut initial = Arc::clone(model).new_sequence(64).unwrap();
    initial.advance(&prefix).unwrap();
    for n in [2, 5] {
        let tokens = &TOKENS[..n];
        let rows = initial.snapshot().unwrap().forward_all(tokens).unwrap();
        let expected: Vec<_> = rows
            .iter()
            .map(|row| {
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                row.iter().position(|&v| v == top).map(|i| i as u32)
            })
            .collect();
        for kept in 1..=n {
            let mut seq = initial.snapshot().unwrap();
            assert!(seq.rewind(1).is_err());
            if kept % 2 == 1 {
                let ids = seq.forward_tentative_greedy(tokens).unwrap().unwrap();
                assert_eq!(ids, expected);
            } else {
                assert_eq!(seq.forward_tentative(tokens).unwrap().unwrap(), rows);
            }
            assert_eq!(seq.len(), prefix.len() + n);
            assert!(seq.rewind(0).is_err());
            assert!(seq.rewind(n + 1).is_err());
            assert!(seq.forward(&[Shape::VOCAB as u32]).is_err());
            seq.rewind(kept).unwrap();
            assert_eq!(seq.len(), prefix.len() + kept);
            assert!(seq.rewind(kept).is_err());
            let mut reference = initial.snapshot().unwrap();
            reference.advance(&tokens[..kept]).unwrap();
            let mut branch = seq.snapshot().unwrap();
            for tail in [&TOKENS[7..9], &TOKENS[9..10]] {
                let wanted = reference.forward(tail).unwrap();
                let got = seq.forward(tail).unwrap();
                assert_eq!(got, branch.forward(tail).unwrap());
                for (i, (actual, expected)) in got.iter().zip(&wanted).enumerate() {
                    assert!(
                        (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
                        "kept {kept}/{n}, index {i}, got {actual}, expected {expected}"
                    );
                }
            }
        }
    }
    // A subsequent successful pass accepts the whole window implicitly.
    initial.forward_tentative(&TOKENS[..2]).unwrap().unwrap();
    initial.advance(&TOKENS[2..3]).unwrap();
    assert!(initial.rewind(1).is_err());
}

#[test]
fn verified_prefixes_resume_without_repeating_projections() {
    let hf = HFModel::random(137);
    for ty in [GGMLType::F32, GGMLType::Q8_0] {
        let model = Loaded::model(&hf.to_gguf(ty), "rewind");
        verify_prefixes(&model, 1e-5);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_verified_prefixes_keep_the_causal_state() {
    let Some(device) = OnGPU::device() else { return };
    let model = Loaded::model_on(&HFModel::random(112).to_gguf(GGMLType::F32), "gpu-rewind", &device);
    verify_prefixes(&model, 2e-4);
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn metal_verified_prefixes_keep_the_causal_state() {
    let Some(device) = OnMetal::device(1, 0) else { return };
    let model = Loaded::model_on(&HFModel::random(113).to_gguf(GGMLType::F32), "metal-rewind", &device);
    verify_prefixes(&model, 2e-4);
}

#[test]
fn capacity_and_vocabulary_are_enforced() {
    let hf: HFModel = HFModel::random(4);
    let model: Arc<dyn Model> = Loaded::model(&hf.to_gguf(GGMLType::F32), "limits");
    let mut sequence: Box<dyn Sequence> = model.new_sequence(4).unwrap();
    assert!(sequence.forward(&[Shape::VOCAB as u32]).is_err());
    assert!(sequence.forward(&[1, 2, 3, 4, 5]).is_err());
    assert!(sequence.forward(&[]).is_err());
    assert!(sequence.forward(&[1, 2, 3, 4]).is_ok());
    assert!(sequence.forward(&[1]).is_err());
}

/// The same checks on the GPU, when this build has one and the machine too.
#[cfg(feature = "gpu")]
struct OnGPU;

#[cfg(feature = "gpu")]
impl OnGPU {
    fn device() -> Option<Device> {
        match ertlm::GPUBackend::devices() {
            Ok(d) if !d.is_empty() => Some(Device::GPU(Arc::new(
                ertlm::GPUBackend::open(0, CPUKernels::new(2), Device::DEFAULT_GPU_RESERVE).unwrap(),
            ))),
            _ => {
                assert!(std::env::var_os("ERTLM_REQUIRE_GPU").is_none(), "a GPU was required but could not be opened");
                eprintln!("no GPU: skipping");
                None
            }
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_logits_match_the_reference() {
    let Some(device) = OnGPU::device() else { return };
    for matrix_type in [GGMLType::F32, GGMLType::Q8_0] {
        let hf: HFModel = HFModel::random(5);
        let model: Arc<dyn Model> = Loaded::model_on(&hf.to_gguf(matrix_type), "gpu", &device);
        let mut states: Vec<HFState> = hf.new_state();
        let mut one: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
        let tolerance: f64 = if matrix_type == GGMLType::F32 { 1e-3 } else { 0.05 };
        let mut expected: Vec<f64> = Vec::new();
        for (position, token) in TOKENS.iter().enumerate() {
            expected = hf.step(&mut states, *token as usize, position);
            let got: Vec<f32> = one.forward(&[*token]).unwrap();
            let scale: f64 = expected.iter().map(|v| v.abs()).fold(1.0, f64::max);
            let difference: f64 = Loaded::max_difference(&got, &expected);
            assert!(
                difference < tolerance * scale,
                "{matrix_type}, position {position}: logits differ by {difference}"
            );
        }
        // The whole prompt at once (the GEMM and multi-token paths).
        let mut all: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
        let long: Vec<u32> = TOKENS.iter().cycle().take(40).copied().collect();
        let mut states: Vec<HFState> = hf.new_state();
        for (position, token) in long.iter().enumerate() {
            expected = hf.step(&mut states, *token as usize, position);
        }
        let got: Vec<f32> = all.forward(&long).unwrap();
        let scale: f64 = expected.iter().map(|v| v.abs()).fold(1.0, f64::max);
        let difference: f64 = Loaded::max_difference(&got, &expected);
        assert!(difference < tolerance * scale, "{matrix_type}, 40 tokens at once: logits differ by {difference}");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_yarn_logits_match_the_reference() {
    let Some(device) = OnGPU::device() else { return };
    let mut hf: HFModel = HFModel::random(7);
    hf.yarn = Some((4.0, 8));
    let model: Arc<dyn Model> = Loaded::model_on(&hf.to_gguf(GGMLType::F32), "gpu-yarn", &device);
    let tokens: Vec<u32> = TOKENS.iter().cycle().take(40).copied().collect();
    let mut states: Vec<HFState> = hf.new_state();
    let mut one: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
    let mut expected: Vec<f64> = Vec::new();
    for (position, token) in tokens.iter().enumerate() {
        expected = hf.step(&mut states, *token as usize, position);
        let got: Vec<f32> = one.forward(&[*token]).unwrap();
        let difference: f64 = Loaded::max_difference(&got, &expected);
        assert!(difference < 1e-3, "position {position}: logits differ by {difference}");
    }
    let got: Vec<f32> = Arc::clone(&model).new_sequence(64).unwrap().forward(&tokens).unwrap();
    let scale: f64 = expected.iter().map(|v| v.abs()).fold(1.0, f64::max);
    let difference: f64 = Loaded::max_difference(&got, &expected);
    assert!(difference < 1e-3 * scale, "40 tokens at once: logits differ by {difference}");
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

/// The same checks through Metal, when this build has it and the machine too.
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
struct OnMetal;

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
impl OnMetal {
    /// Metal taking the batches of at least `tokens` tokens and `work` bytes
    /// of matrix times tokens (see `GPUOptions::metal_tokens`), or `None`
    /// where there is no Metal (unless `ERTLM_REQUIRE_METAL` says there
    /// must be).
    fn device(tokens: usize, work: usize) -> Option<Device> {
        let options: ertlm::GPUOptions =
            ertlm::GPUOptions { metal_tokens: tokens, metal_work: work, ..ertlm::GPUOptions::default() };
        match Device::open_with(ertlm::DeviceChoice::Metal, CPUKernels::new(2), options) {
            Ok(device) => Some(device),
            Err(ertlm::EngineError::Device(error))
                if error.starts_with("Metal requires") && std::env::var_os("ERTLM_REQUIRE_METAL").is_none() =>
            {
                eprintln!("{error}; skipping");
                None
            }
            Err(error) => panic!("{error}"),
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn metal_logits_match_the_reference() {
    // Every product on the GPU, whatever its size.
    let Some(device) = OnMetal::device(1, 0) else { return };
    for matrix_type in [GGMLType::F32, GGMLType::Q8_0] {
        let hf: HFModel = HFModel::random(5);
        let model: Arc<dyn Model> = Loaded::model_on(&hf.to_gguf(matrix_type), "metal", &device);
        let tolerance: f64 = if matrix_type == GGMLType::F32 { 1e-3 } else { 0.05 };
        let long: Vec<u32> = TOKENS.iter().cycle().take(40).copied().collect();
        // One token at a time, a few at once, and many: each has its own
        // kernels on the GPU.
        for split in [1, 5, 40] {
            let mut sequence: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
            let mut states: Vec<HFState> = hf.new_state();
            let mut position: usize = 0;
            for chunk in long.chunks(split) {
                let mut expected: Vec<f64> = Vec::new();
                for token in chunk {
                    expected = hf.step(&mut states, *token as usize, position);
                    position += 1;
                }
                let got: Vec<f32> = sequence.forward(chunk).unwrap();
                let scale: f64 = expected.iter().map(|v| v.abs()).fold(1.0, f64::max);
                let difference: f64 = Loaded::max_difference(&got, &expected);
                assert!(
                    difference < tolerance * scale,
                    "{matrix_type}, {split} at once, position {position}: logits differ by {difference}"
                );
            }
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn metal_leaves_to_the_cpu_what_its_options_say() {
    let hf: HFModel = HFModel::random(8);
    let bytes: Vec<u8> = hf.to_gguf(GGMLType::Q8_0);
    let long: Vec<u32> = TOKENS.iter().cycle().take(40).copied().collect();
    let logits = |model: Arc<dyn Model>| -> Vec<f32> { model.new_sequence(64).unwrap().forward(&long).unwrap() };
    let cpu: Vec<f32> = logits(Loaded::model(&bytes, "metal-cpu"));
    // No batch has that many tokens, or that much work: every product is
    // the CPU's, and so is every bit of the result.
    for (tokens, work) in [(usize::MAX, 0), (1, usize::MAX), (41, 0)] {
        let Some(device) = OnMetal::device(tokens, work) else { return };
        assert_eq!(logits(Loaded::model_on(&bytes, "metal-none", &device)), cpu, "{tokens} tokens, {work} bytes");
    }
    // With the GPU computing, the same model within its arithmetic's
    // difference (f32 activations where the CPU rounds them to 8 bits).
    let Some(device) = OnMetal::device(1, 0) else { return };
    let gpu: Vec<f32> = logits(Loaded::model_on(&bytes, "metal-all", &device));
    assert_ne!(gpu, cpu, "the GPU computed nothing");
    let scale: f32 = cpu.iter().map(|v| v.abs()).fold(1.0, f32::max);
    let difference: f32 = gpu.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(difference < 0.05 * scale, "logits differ by {difference}");
}

/// What a model file can declare that no arithmetic can follow.
struct Broken;

impl Broken {
    /// Whether the model of `bytes` with `overrides` of its metadata loads.
    fn loads(bytes: &[u8], name: &str, overrides: &[&str]) -> bool {
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-{name}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let overrides: Vec<MetadataOverride> = overrides.iter().map(|o| MetadataOverride::parse(o).unwrap()).collect();
        let device: Device = Device::CPU(Arc::new(CPUBackend::new(CPUKernels::new(2))));
        Weights::new(Arc::new(split))
            .and_then(|w| w.with_overrides(&overrides))
            .and_then(|w| Architectures::load(&w, &device))
            .is_ok()
    }

    /// The file `bytes` with the tensor `name` given `dimensions` and no
    /// data (they hold no element).
    fn emptied(bytes: &[u8], name: &str, dimensions: &[u64]) -> Vec<u8> {
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-emptied.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut w: GGUFWriter = GGUFWriter::new();
        for (key, value) in split.metadata() {
            w.set(key, value.clone());
        }
        let mut found: bool = false;
        for file in split.files() {
            for info in file.header().tensors() {
                if info.name == name {
                    found = true;
                    w.tensor(name, dimensions, info.element_type, Vec::new()).unwrap();
                } else {
                    w.tensor(&info.name, &info.dimensions, info.element_type, file.tensor_data(info).to_vec()).unwrap();
                }
            }
        }
        assert!(found, "no tensor {name}");
        let mut out: Vec<u8> = Vec::new();
        w.write_to(&mut out).unwrap();
        out
    }
}

#[test]
fn a_model_whose_file_gives_no_numbers_is_refused() {
    let bytes: Vec<u8> = HFModel::random(8).to_gguf(GGMLType::F32);
    assert!(Broken::loads(&bytes, "sound", &[]));
    // x / sqrt(mean(x^2) + epsilon) is a number for every x only with an
    // epsilon that is one and is not negative; the rotation angles
    // position / base^(2i/d) only with a base above 0.
    for bad in [
        "qwen35.attention.layer_norm_rms_epsilon=float:-0.000001",
        "qwen35.attention.layer_norm_rms_epsilon=float:-1",
        "qwen35.rope.freq_base=float:0",
        "qwen35.rope.freq_base=float:-10000",
    ] {
        assert!(!Broken::loads(&bytes, "numbers", &[bad]), "{bad} was accepted");
    }
    for bad in ["qwen35.attention.layer_norm_rms_epsilon=float:inf", "qwen35.rope.freq_base=float:inf"] {
        // (Where the override itself is not refused as not a number.)
        if MetadataOverride::parse(bad).is_ok() {
            assert!(!Broken::loads(&bytes, "infinite", &[bad]), "{bad} was accepted");
        }
    }
    assert!(Broken::loads(&bytes, "exact", &["qwen35.attention.layer_norm_rms_epsilon=float:0"]));
    // Sizes no model has: refused before anything is sized by them (a
    // loader that takes memory for them first does not come back).
    for bad in [
        "qwen35.block_count=int:0",
        "qwen35.block_count=int:4000000000",
        "qwen35.block_count=int:9000000000000000000",
        "qwen35.embedding_length=int:0",
        "qwen35.embedding_length=int:9000000000000000000",
        "qwen35.attention.head_count=int:0",
        "qwen35.attention.head_count=int:9000000000000000000",
        "qwen35.feed_forward_length=int:9000000000000000000",
    ] {
        assert!(!Broken::loads(&bytes, "sizes", &[bad]), "{bad} was accepted");
    }
}

#[test]
fn a_model_with_a_weight_of_no_elements_is_refused() {
    let bytes: Vec<u8> = HFModel::random(8).to_gguf(GGMLType::F32);
    let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-names.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let tensors: Vec<(String, Vec<u64>)> =
        split.files()[0].header().tensors().iter().map(|t| (t.name.clone(), t.dimensions.clone())).collect();
    drop(split);
    assert!(tensors.len() > 10);
    // Each weight in turn with one of its dimensions at 0: a GGUF file may
    // hold such a tensor, and no layer can compute with it.
    for (name, dimensions) in &tensors {
        for axis in 0..dimensions.len() {
            let mut empty: Vec<u64> = dimensions.clone();
            empty[axis] = 0;
            let broken: Vec<u8> = Broken::emptied(&bytes, name, &empty);
            assert!(!Broken::loads(&broken, "empty", &[]), "{name} of {empty:?} was accepted");
        }
    }
}

#[test]
fn a_recurrent_layer_takes_only_shapes_it_can_hold() {
    use ertlm::backend::{DeltaNetShape, GateActivation};
    let shape =
        |key_heads: usize, value_heads: usize, key_dim: usize, value_dim: usize, conv_kernel: usize| DeltaNetShape {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_kernel,
            eps: 1e-6,
            gate: GateActivation::Sigmoid,
        };
    // Qwen3.5's own: 16 heads of 128 for keys and values, 4 taps.
    assert!(shape(16, 16, 128, 128, 4).check().is_ok());
    // Value heads in whole groups per key head.
    assert!(shape(4, 12, 32, 64, 4).check().is_ok());
    assert!(shape(4, 6, 32, 64, 4).check().is_err());
    // Nothing of size 0.
    for at in 0..5 {
        let mut sizes: [usize; 5] = [4, 4, 32, 32, 4];
        sizes[at] = 0;
        assert!(shape(sizes[0], sizes[1], sizes[2], sizes[3], sizes[4]).check().is_err(), "a size of 0 at {at}");
    }
    // A state (key x value per value head) of at most MAX_STATE_VALUES
    // values, and one whose size cannot even be counted.
    let side: usize = 1 << 10;
    assert_eq!(DeltaNetShape::MAX_STATE_VALUES, 16 * side * side);
    assert!(shape(16, 16, side, side, 4).check().is_ok());
    assert!(shape(16, 16, side, side + 1, 4).check().is_err());
    assert!(shape(16, 32, side, side, 4).check().is_err());
    assert!(shape(1, 1, usize::MAX, 2, 4).check().is_err());
    assert!(shape(1, usize::MAX, usize::MAX, usize::MAX, 4).check().is_err());
    assert!(shape(16, 16, 128, 128, DeltaNetShape::MAX_STATE_VALUES).check().is_err());
    assert!(shape(16, 16, 128, 128, usize::MAX).check().is_err());
}
