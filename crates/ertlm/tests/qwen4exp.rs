//! The `qwen4exp` architecture against a direct transcription of its
//! definition (llama.cpp's `src/models/qwen4exp.cpp`, in f64, one token at a
//! time) on a small model with random weights.
//!
//! The model is made in the GGUF parameterisation (norm weights with their
//! `+1`, `ssm_a = -exp(A_log)`, tiled Gated DeltaNet heads), so the
//! reference reads the same numbers the engine does. It exercises every
//! component: hyper-connections, the n-gram embedding with an end-of-text
//! token in the prompt, Gated DeltaNet, dense and block-sparse attention
//! (with more blocks than are kept), and experts with a shared expert.

use std::path::PathBuf;
use std::sync::Arc;

use ertlm::{Architectures, CPUBackend, CPUKernels, Device, Model, Sequence, Weights};
use ertlm_gguf::{GGUFArray, GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

struct Shape;

impl Shape {
    const HIDDEN: usize = 32;
    const STREAMS: usize = 3;
    const LOW_RANK: usize = 8;
    /// Every byte has a token, so that the engine's tokenizer loads.
    const VOCAB: usize = 260;
    const LAYERS: usize = 6;
    const INTERVAL: usize = 3;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    const ROPE_DIMS: usize = 4;
    const ROPE_BASE: f64 = 10000.0;
    const CONV: usize = 4;
    const KEY_HEADS: usize = 2;
    const VALUE_HEADS: usize = 4;
    const STATE: usize = 8;
    const EPS: f64 = 1e-6;
    const EXPERTS: usize = 6;
    const EXPERTS_USED: usize = 2;
    const EXPERT_FFN: usize = 8;
    const SHARED_FFN: usize = 12;
    const INDEXER_HEADS: usize = 2;
    const INDEXER_DIM: usize = 8;
    /// Layer 2 attends densely, layer 5 in blocks of 2, keeping 3 blocks.
    const BLOCKS: [usize; 6] = [0, 0, 0, 0, 0, 2];
    const TOP_K: usize = 6;
    const NGRAM_LAYER: usize = 1;
    const NGRAM: usize = 3;
    const HEADS_PER_NGRAM: usize = 2;
    const NGRAM_DIM: usize = 8;
    const NGRAM_CONV: usize = 3;
    const NGRAM_SIZES: [u64; 4] = [7, 11, 13, 5];
    const EOS: u32 = 5;

    fn recurrent(layer: usize) -> bool {
        !(layer + 1).is_multiple_of(Shape::INTERVAL)
    }

    fn offsets() -> Vec<u64> {
        Shape::NGRAM_SIZES.iter().scan(0, |at, s| Some(std::mem::replace(at, *at + s))).collect()
    }

    fn table_rows() -> usize {
        Shape::NGRAM_SIZES.iter().sum::<u64>() as usize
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

    /// Norm weights near 1.
    fn norm(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| 1.0 + 0.2 * self.next()).collect()
    }
}

/// `rows x columns`, row-major, `y = W x`.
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
        assert_eq!(x.len(), self.columns);
        (0..self.rows).map(|i| (0..self.columns).map(|j| self.w[i * self.columns + j] * x[j]).sum()).collect()
    }

    /// The weights as stored in `t` (rows that are not whole blocks stay f32).
    fn rounded(&self, t: GGMLType) -> Linear {
        if t.row_bytes(self.columns as u64).is_none() {
            return self.clone();
        }
        let values: Vec<f32> = self.w.iter().map(|v| *v as f32).collect();
        let mut bytes: Vec<u8> = vec![0; t.row_bytes(values.len() as u64).unwrap() as usize];
        t.quantize(&values, &mut bytes).unwrap();
        let mut back: Vec<f32> = vec![0.0; values.len()];
        t.dequantize(&bytes, &mut back).unwrap();
        Linear { w: back.iter().map(|v| *v as f64).collect(), ..self.clone() }
    }

    fn stack(a: &Linear, b: &Linear) -> Linear {
        assert_eq!(a.columns, b.columns);
        Linear { rows: a.rows + b.rows, columns: a.columns, w: [a.w.clone(), b.w.clone()].concat() }
    }
}

struct Hyper {
    norm: Vec<f64>,
    down: Linear,
    up: Linear,
    inject: Option<Linear>,
}

struct Indexer {
    q: Linear,
    k: Linear,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    block: usize,
}

enum Mixer {
    Attention {
        qg: Linear,
        k: Linear,
        v: Linear,
        o: Linear,
        q_norm: Vec<f64>,
        k_norm: Vec<f64>,
        indexer: Option<Indexer>,
    },
    DeltaNet {
        qkv: Linear,
        z: Linear,
        beta: Linear,
        alpha: Linear,
        conv: Vec<f64>,
        dt_bias: Vec<f64>,
        a: Vec<f64>,
        norm: Vec<f64>,
        out: Linear,
    },
}

struct Expert {
    gate: Linear,
    up: Linear,
    down: Linear,
}

struct Ngram {
    key: Linear,
    value: Linear,
    key_norm: Vec<f64>,
    query_norm: Vec<f64>,
    conv_norm: Vec<f64>,
    /// `conv[k * channels + c]`.
    conv: Vec<f64>,
}

struct Layer {
    ngram: Option<Ngram>,
    mixer_hyper: Hyper,
    mixer: Mixer,
    ffn_hyper: Hyper,
    router: Linear,
    experts: Vec<Expert>,
    shared: Expert,
    shared_router: Linear,
}

struct Reference {
    embed: Linear,
    table: Linear,
    multipliers: Vec<u64>,
    layers: Vec<Layer>,
    head: Hyper,
    output: Linear,
    mtp: Option<MTPRef>,
}

/// The prediction block: per stream `eh([norm(embed x) ; norm(h)_s])`, a
/// layer, and its own head mix.
struct MTPRef {
    layer: Layer,
    eh: Linear,
    enorm: Vec<f64>,
    hnorm: Vec<f64>,
    head: Hyper,
}

#[derive(Clone)]
enum State {
    Attention { keys: Vec<Vec<f64>>, values: Vec<Vec<f64>>, raw: Vec<Vec<f64>>, blocks: Vec<Vec<f64>> },
    DeltaNet { past: Vec<Vec<f64>>, state: Vec<f64> },
}

struct States {
    layers: Vec<State>,
    /// The prediction block's state, and the last position's residual.
    mtp: Option<State>,
    previous: Vec<f64>,
    tokens: Vec<u32>,
    /// Every input of the n-gram convolution so far.
    ngram_inputs: Vec<Vec<f64>>,
}

impl Reference {
    fn random(seed: u64) -> Reference {
        Reference::random_with(seed, false)
    }

    /// With a multi-token-prediction block.
    fn random_with(seed: u64, with_mtp: bool) -> Reference {
        let r: &mut Random = &mut Random(seed);
        let (h, hc, lr, s) = (Shape::HIDDEN, Shape::STREAMS * Shape::HIDDEN, Shape::LOW_RANK, Shape::STREAMS);
        let hyper = |r: &mut Random, inject: bool| Hyper {
            norm: r.norm(hc),
            down: Linear::random(r, lr, hc),
            up: Linear::random(r, hc, lr),
            inject: inject.then(|| Linear::random(r, s, hc)),
        };
        let channels: usize = (2 * Shape::KEY_HEADS + Shape::VALUE_HEADS) * Shape::STATE;
        let inner: usize = Shape::VALUE_HEADS * Shape::STATE;
        let make = |r: &mut Random, i: usize| Layer {
            ngram: (i == Shape::NGRAM_LAYER).then(|| Ngram {
                key: Linear::random(r, hc, h),
                value: Linear::random(r, h, h),
                key_norm: r.norm(hc),
                query_norm: r.norm(hc),
                conv_norm: r.norm(hc),
                conv: r.values(Shape::NGRAM_CONV * hc, 0.5),
            }),
            mixer_hyper: hyper(r, true),
            mixer: if Shape::recurrent(i) {
                Mixer::DeltaNet {
                    qkv: Linear::random(r, channels, h),
                    z: Linear::random(r, inner, h),
                    beta: Linear::random(r, Shape::VALUE_HEADS, h),
                    alpha: Linear::random(r, Shape::VALUE_HEADS, h),
                    conv: r.values(Shape::CONV * channels, 0.5),
                    dt_bias: r.values(Shape::VALUE_HEADS, 0.5),
                    a: r.values(Shape::VALUE_HEADS, 1.0).iter().map(|v| -(v * 0.5).exp()).collect(),
                    norm: r.norm(Shape::STATE),
                    out: Linear::random(r, h, inner),
                }
            } else {
                let (q, kv) = (Shape::HEADS * Shape::HEAD_DIM, Shape::KV_HEADS * Shape::HEAD_DIM);
                Mixer::Attention {
                    qg: Linear::random(r, 2 * q, h),
                    k: Linear::random(r, kv, h),
                    v: Linear::random(r, kv, h),
                    o: Linear::random(r, h, q),
                    q_norm: r.norm(Shape::HEAD_DIM),
                    k_norm: r.norm(Shape::HEAD_DIM),
                    indexer: (Shape::BLOCKS[i] > 0).then(|| Indexer {
                        q: Linear::random(r, Shape::INDEXER_HEADS * Shape::INDEXER_DIM, h),
                        k: Linear::random(r, Shape::INDEXER_DIM, h),
                        q_norm: r.norm(Shape::INDEXER_DIM),
                        k_norm: r.norm(Shape::INDEXER_DIM),
                        block: Shape::BLOCKS[i],
                    }),
                }
            },
            ffn_hyper: hyper(r, true),
            router: Linear::random(r, Shape::EXPERTS, h),
            experts: (0..Shape::EXPERTS)
                .map(|_| Expert {
                    gate: Linear::random(r, Shape::EXPERT_FFN, h),
                    up: Linear::random(r, Shape::EXPERT_FFN, h),
                    down: Linear::random(r, h, Shape::EXPERT_FFN),
                })
                .collect(),
            shared: Expert {
                gate: Linear::random(r, Shape::SHARED_FFN, h),
                up: Linear::random(r, Shape::SHARED_FFN, h),
                down: Linear::random(r, h, Shape::SHARED_FFN),
            },
            shared_router: Linear::random(r, 1, h),
        };
        let layers: Vec<Layer> = (0..Shape::LAYERS).map(|i| make(r, i)).collect();
        let multipliers: Vec<u64> =
            (0..Shape::NGRAM).map(|i| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 3)).collect();
        Reference {
            embed: Linear::random(r, Shape::VOCAB, h),
            table: Linear {
                rows: Shape::table_rows(),
                columns: Shape::NGRAM_DIM,
                w: r.values(Shape::table_rows() * Shape::NGRAM_DIM, 1.0),
            },
            multipliers,
            layers,
            head: hyper(r, false),
            output: Linear::random(r, Shape::VOCAB, h),
            // Last, so that models without it are the same with or without this code.
            mtp: with_mtp.then(|| MTPRef {
                // Built like the last (sparse attention) layer.
                layer: make(r, Shape::LAYERS - 1),
                eh: Linear::random(r, h, 2 * h),
                enorm: r.norm(h),
                hnorm: r.norm(hc),
                head: hyper(r, false),
            }),
        }
    }

    /// This model with its matrices as `to_gguf(t, _)` stores them (the
    /// routers stay f32).
    fn rounded(&self, t: GGMLType) -> Reference {
        let hyper = |x: &Hyper| Hyper {
            norm: x.norm.clone(),
            down: x.down.rounded(t),
            up: x.up.rounded(t),
            inject: x.inject.as_ref().map(|i| i.rounded(t)),
        };
        let expert = |e: &Expert| Expert { gate: e.gate.rounded(t), up: e.up.rounded(t), down: e.down.rounded(t) };
        let layers: Vec<Layer> = self
            .layers
            .iter()
            .map(|l| Layer {
                ngram: l.ngram.as_ref().map(|g| Ngram {
                    key: g.key.rounded(t),
                    value: g.value.rounded(t),
                    key_norm: g.key_norm.clone(),
                    query_norm: g.query_norm.clone(),
                    conv_norm: g.conv_norm.clone(),
                    conv: g.conv.clone(),
                }),
                mixer_hyper: hyper(&l.mixer_hyper),
                mixer: match &l.mixer {
                    Mixer::Attention { qg, k, v, o, q_norm, k_norm, indexer } => Mixer::Attention {
                        qg: qg.rounded(t),
                        k: k.rounded(t),
                        v: v.rounded(t),
                        o: o.rounded(t),
                        q_norm: q_norm.clone(),
                        k_norm: k_norm.clone(),
                        indexer: indexer.as_ref().map(|ix| Indexer {
                            q: ix.q.rounded(t),
                            k: ix.k.rounded(t),
                            q_norm: ix.q_norm.clone(),
                            k_norm: ix.k_norm.clone(),
                            block: ix.block,
                        }),
                    },
                    Mixer::DeltaNet { qkv, z, beta, alpha, conv, dt_bias, a, norm, out } => Mixer::DeltaNet {
                        qkv: qkv.rounded(t),
                        z: z.rounded(t),
                        beta: beta.rounded(t),
                        alpha: alpha.rounded(t),
                        conv: conv.clone(),
                        dt_bias: dt_bias.clone(),
                        a: a.clone(),
                        norm: norm.clone(),
                        out: out.rounded(t),
                    },
                },
                ffn_hyper: hyper(&l.ffn_hyper),
                router: l.router.clone(),
                experts: l.experts.iter().map(expert).collect(),
                shared: expert(&l.shared),
                shared_router: l.shared_router.clone(),
            })
            .collect();
        Reference {
            embed: self.embed.rounded(t),
            table: self.table.rounded(t),
            multipliers: self.multipliers.clone(),
            layers,
            head: hyper(&self.head),
            output: self.output.rounded(t),
            mtp: None,
        }
    }

    fn rms_norm(x: &[f64], w: &[f64]) -> Vec<f64> {
        let scale: f64 = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + Shape::EPS).sqrt();
        x.iter().zip(w).map(|(v, g)| v * scale * g).collect()
    }

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f64) -> f64 {
        x * Reference::sigmoid(x)
    }

    fn rope(x: &mut [f64], position: usize) {
        let half: usize = Shape::ROPE_DIMS / 2;
        for i in 0..half {
            let inv: f64 = Shape::ROPE_BASE.powf(-((2 * i) as f64) / Shape::ROPE_DIMS as f64);
            let (sin, cos) = (position as f64 * inv).sin_cos();
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * cos - b * sin;
            x[i + half] = b * cos + a * sin;
        }
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn new_states(&self) -> States {
        let channels: usize = (2 * Shape::KEY_HEADS + Shape::VALUE_HEADS) * Shape::STATE;
        States {
            layers: (0..Shape::LAYERS)
                .map(|i| {
                    if Shape::recurrent(i) {
                        State::DeltaNet {
                            past: vec![vec![0.0; channels]; Shape::CONV - 1],
                            state: vec![0.0; Shape::VALUE_HEADS * Shape::STATE * Shape::STATE],
                        }
                    } else {
                        State::Attention { keys: Vec::new(), values: Vec::new(), raw: Vec::new(), blocks: Vec::new() }
                    }
                })
                .collect(),
            tokens: Vec::new(),
            ngram_inputs: Vec::new(),
            mtp: self.mtp.as_ref().map(|_| State::Attention {
                keys: Vec::new(),
                values: Vec::new(),
                raw: Vec::new(),
                blocks: Vec::new(),
            }),
            previous: vec![0.0; Shape::STREAMS * Shape::HIDDEN],
        }
    }

    /// Streams of `HIDDEN` values each, as one vector.
    fn streams(v: &[f64]) -> std::slice::Iter<'_, [f64; Shape::HIDDEN]> {
        v.as_chunks::<{ Shape::HIDDEN }>().0.iter()
    }

    /// `(block input, stream weights)`.
    fn mix(w: &Hyper, residual: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
        let s: f64 = Shape::STREAMS as f64;
        let normed: Vec<f64> = Reference::streams(residual)
            .zip(Reference::streams(&w.norm))
            .flat_map(|(x, g)| Reference::rms_norm(x, g))
            .collect();
        let low: Vec<f64> = w.down.apply(&normed).iter().map(|v| Reference::silu(v / s)).collect();
        let gate: Vec<f64> = w.up.apply(&low);
        let mut mixed: Vec<f64> = vec![0.0; Shape::HIDDEN];
        for (i, (x, g)) in normed.iter().zip(&gate).enumerate() {
            mixed[i % Shape::HIDDEN] += x * Reference::sigmoid(*g) / s;
        }
        let inject: Option<Vec<f64>> = w.inject.as_ref().map(|m| m.apply(&normed).iter().map(|v| v / s).collect());
        (mixed, inject)
    }

    fn combine(residual: &mut [f64], block: &[f64], weights: &[f64]) {
        for (st, stream) in residual.as_chunks_mut::<{ Shape::HIDDEN }>().0.iter_mut().enumerate() {
            let w: f64 = 2.0 * Reference::sigmoid(weights[st]);
            for (r, b) in stream.iter_mut().zip(block) {
                *r += w * b;
            }
        }
    }

    fn ngram_rows(&self, tokens: &[u32]) -> Vec<usize> {
        let t: usize = tokens.len() - 1;
        let mut context: Vec<u64> = vec![tokens[t] as u64];
        let mut cut: bool = false;
        for back in 1..Shape::NGRAM {
            let before: Option<u32> = t.checked_sub(back).map(|i| tokens[i]);
            cut = cut || before.is_none_or(|b| b == Shape::EOS);
            context.push(if cut { Shape::EOS as u64 } else { before.unwrap() as u64 });
        }
        let offsets: Vec<u64> = Shape::offsets();
        let mut rows: Vec<usize> = Vec::new();
        for n in 2..=Shape::NGRAM {
            let mut mixed: u64 = 0;
            for (j, token) in context.iter().take(n).enumerate() {
                mixed ^= token.wrapping_mul(self.multipliers[j]);
            }
            for g in 0..Shape::HEADS_PER_NGRAM {
                let head: usize = (n - 2) * Shape::HEADS_PER_NGRAM + g;
                rows.push((mixed % Shape::NGRAM_SIZES[head] + offsets[head]) as usize);
            }
        }
        rows
    }

    fn attention(mixer: &Mixer, state: &mut State, x: &[f64], position: usize) -> Vec<f64> {
        let (Mixer::Attention { qg, k, v, o, q_norm, k_norm, indexer }, State::Attention { keys, values, raw, blocks }) =
            (mixer, state)
        else {
            unreachable!()
        };
        let d: usize = Shape::HEAD_DIM;
        let qg: Vec<f64> = qg.apply(x);
        let mut key: Vec<f64> = Vec::new();
        for head in k.apply(x).chunks(d) {
            let mut n: Vec<f64> = Reference::rms_norm(head, k_norm);
            Reference::rope(&mut n, position);
            key.extend(n);
        }
        keys.push(key);
        values.push(v.apply(x));
        // The positions this token attends to.
        let positions: Vec<usize> = match indexer {
            None => (0..=position).collect(),
            Some(ix) => {
                let (id, b) = (Shape::INDEXER_DIM, ix.block);
                raw.push(ix.k.apply(x));
                if raw.len().is_multiple_of(b) {
                    let first: usize = raw.len() - b;
                    let mean: Vec<f64> =
                        (0..id).map(|i| raw[first..].iter().map(|r| r[i]).sum::<f64>() / b as f64).collect();
                    let mut pooled: Vec<f64> = Reference::rms_norm(&mean, &ix.k_norm);
                    Reference::rope(&mut pooled, first);
                    blocks.push(pooled);
                }
                let visible: usize = (position + 1) / b;
                let keep: usize = Shape::TOP_K / b;
                let mut chosen: Vec<usize> = (0..visible).collect();
                if visible > keep {
                    let queries: Vec<Vec<f64>> =
                        ix.q.apply(x)
                            .chunks(id)
                            .map(|h| {
                                let mut n: Vec<f64> = Reference::rms_norm(h, &ix.q_norm);
                                Reference::rope(&mut n, position);
                                n
                            })
                            .collect();
                    let score = |block: usize| -> f64 {
                        queries.iter().map(|q| Reference::dot(q, &blocks[block]).max(0.0)).sum::<f64>()
                            / (id as f64).sqrt()
                    };
                    chosen.sort_by(|a, c| score(*c).total_cmp(&score(*a)).then(a.cmp(c)));
                    chosen.truncate(keep);
                }
                let mut positions: Vec<usize> = chosen.iter().flat_map(|c| c * b..(c + 1) * b).collect();
                positions.extend(visible * b..=position);
                positions
            }
        };
        let mut out: Vec<f64> = Vec::new();
        for head in 0..Shape::HEADS {
            let mut q: Vec<f64> = Reference::rms_norm(&qg[head * 2 * d..head * 2 * d + d], q_norm);
            Reference::rope(&mut q, position);
            let gate: &[f64] = &qg[head * 2 * d + d..(head + 1) * 2 * d];
            let kv: usize = head / (Shape::HEADS / Shape::KV_HEADS);
            let scores: Vec<f64> = positions
                .iter()
                .map(|p| Reference::dot(&q, &keys[*p][kv * d..(kv + 1) * d]) / (d as f64).sqrt())
                .collect();
            let max: f64 = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = e.iter().sum();
            for i in 0..d {
                let value: f64 = e.iter().zip(&positions).map(|(p, at)| p / total * values[*at][kv * d + i]).sum();
                out.push(value * Reference::sigmoid(gate[i]));
            }
        }
        o.apply(&out)
    }

    fn delta_net(mixer: &Mixer, state: &mut State, x: &[f64]) -> Vec<f64> {
        let (Mixer::DeltaNet { qkv, z, beta, alpha, conv, dt_bias, a, norm, out }, State::DeltaNet { past, state }) =
            (mixer, state)
        else {
            unreachable!()
        };
        let (d, hk, hv) = (Shape::STATE, Shape::KEY_HEADS, Shape::VALUE_HEADS);
        let raw: Vec<f64> = qkv.apply(x);
        let channels: usize = raw.len();
        // conv[c * CONV + j]: tap j (oldest first) of channel c.
        let mixed: Vec<f64> = (0..channels)
            .map(|c| {
                let mut sum: f64 = conv[c * Shape::CONV + Shape::CONV - 1] * raw[c];
                for j in 0..Shape::CONV - 1 {
                    sum += conv[c * Shape::CONV + j] * past[j][c];
                }
                Reference::silu(sum)
            })
            .collect();
        past.remove(0);
        past.push(raw);
        let l2 = |v: &[f64]| -> Vec<f64> {
            let s: f64 = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            v.iter().map(|x| x * s).collect()
        };
        let (z, b, al) = (z.apply(x), beta.apply(x), alpha.apply(x));
        let mut o: Vec<f64> = Vec::new();
        for head in 0..hv {
            let kh: usize = head % hk;
            let q: Vec<f64> = l2(&mixed[kh * d..(kh + 1) * d]).iter().map(|v| v / (d as f64).sqrt()).collect();
            let k: Vec<f64> = l2(&mixed[(hk + kh) * d..(hk + kh + 1) * d]);
            let v: &[f64] = &mixed[2 * hk * d + head * d..2 * hk * d + (head + 1) * d];
            let g: f64 = a[head] * (al[head] + dt_bias[head]).exp().ln_1p();
            let bt: f64 = Reference::sigmoid(b[head]);
            let s: &mut [f64] = &mut state[head * d * d..(head + 1) * d * d];
            s.iter_mut().for_each(|value| *value *= g.exp());
            let memory: Vec<f64> = (0..d).map(|j| (0..d).map(|i| s[i * d + j] * k[i]).sum()).collect();
            let delta: Vec<f64> = (0..d).map(|j| (v[j] - memory[j]) * bt).collect();
            for i in 0..d {
                for j in 0..d {
                    s[i * d + j] += k[i] * delta[j];
                }
            }
            let y: Vec<f64> = (0..d).map(|j| (0..d).map(|i| s[i * d + j] * q[i]).sum()).collect();
            let y: Vec<f64> = Reference::rms_norm(&y, norm);
            for j in 0..d {
                o.push(y[j] * Reference::sigmoid(z[head * d + j]));
            }
        }
        out.apply(&o)
    }

    fn swiglu(e: &Expert, x: &[f64]) -> Vec<f64> {
        let act: Vec<f64> = e.gate.apply(x).iter().zip(e.up.apply(x)).map(|(g, u)| Reference::silu(*g) * u).collect();
        e.down.apply(&act)
    }

    fn moe(layer: &Layer, x: &[f64]) -> Vec<f64> {
        let logits: Vec<f64> = layer.router.apply(x);
        let max: f64 = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = logits.iter().map(|l| (l - max).exp()).sum();
        let p: Vec<f64> = logits.iter().map(|l| (l - max).exp() / total).collect();
        let mut order: Vec<usize> = (0..Shape::EXPERTS).collect();
        order.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
        order.truncate(Shape::EXPERTS_USED);
        let sum: f64 = order.iter().map(|e| p[*e]).sum();
        let mut y: Vec<f64> = vec![0.0; Shape::HIDDEN];
        for e in order {
            for (o, v) in y.iter_mut().zip(Reference::swiglu(&layer.experts[e], x)) {
                *o += p[e] / sum * v;
            }
        }
        let gate: f64 = Reference::sigmoid(layer.shared_router.apply(x)[0]);
        for (o, v) in y.iter_mut().zip(Reference::swiglu(&layer.shared, x)) {
            *o += gate * v;
        }
        y
    }

    /// Logits after `token` at `position`.
    fn step(&self, states: &mut States, token: u32, position: usize) -> Vec<f64> {
        let (h, hc) = (Shape::HIDDEN, Shape::STREAMS * Shape::HIDDEN);
        states.tokens.push(token);
        let x: &[f64] = &self.embed.w[token as usize * h..(token as usize + 1) * h];
        let mut residual: Vec<f64> = (0..Shape::STREAMS).flat_map(|_| x.to_vec()).collect();
        let embedding: Vec<f64> = self
            .ngram_rows(&states.tokens)
            .iter()
            .flat_map(|row| self.table.w[row * Shape::NGRAM_DIM..(row + 1) * Shape::NGRAM_DIM].to_vec())
            .collect();
        for (layer, state) in self.layers.iter().zip(states.layers.iter_mut()) {
            if let Some(ng) = &layer.ngram {
                let key: Vec<f64> = ng.key.apply(&embedding);
                let value: Vec<f64> = ng.value.apply(&embedding);
                let mut gated: Vec<f64> = Vec::new();
                for st in 0..Shape::STREAMS {
                    let part = |v: &[f64]| v[st * h..(st + 1) * h].to_vec();
                    let k: Vec<f64> = Reference::rms_norm(&part(&key), &part(&ng.key_norm));
                    let q: Vec<f64> = Reference::rms_norm(&part(&residual), &part(&ng.query_norm));
                    let s: f64 = Reference::dot(&k, &q) / (h as f64).sqrt();
                    let signed: f64 = if s == 0.0 { 0.0 } else { s.signum() * s.abs().max(1e-6).sqrt() };
                    let g: f64 = Reference::sigmoid(signed);
                    gated.extend(value.iter().map(|v| v * g));
                }
                let normed: Vec<f64> = Reference::streams(&gated)
                    .zip(Reference::streams(&ng.conv_norm))
                    .flat_map(|(x, w)| Reference::rms_norm(x, w))
                    .collect();
                states.ngram_inputs.push(normed);
                let t: usize = states.ngram_inputs.len() - 1;
                for c in 0..hc {
                    let mut conv: f64 = 0.0;
                    for k in 0..Shape::NGRAM_CONV {
                        let back: usize = (Shape::NGRAM_CONV - 1 - k) * Shape::NGRAM;
                        if let Some(at) = t.checked_sub(back) {
                            conv += ng.conv[k * hc + c] * states.ngram_inputs[at][c];
                        }
                    }
                    residual[c] += gated[c] + Reference::silu(conv);
                }
            }
            Reference::layer_step(layer, state, &mut residual, position);
        }
        if let (Some(mtp), Some(state)) = (&self.mtp, states.mtp.as_mut()) {
            self.mtp_step(mtp, state, &states.previous, token, position);
        }
        states.previous = residual.clone();
        let (x, _) = Reference::mix(&self.head, &residual);
        self.output.apply(&x)
    }

    fn layer_step(layer: &Layer, state: &mut State, residual: &mut [f64], position: usize) {
        let (x, inject) = Reference::mix(&layer.mixer_hyper, residual);
        let mixed: Vec<f64> = match layer.mixer {
            Mixer::Attention { .. } => Reference::attention(&layer.mixer, state, &x, position),
            Mixer::DeltaNet { .. } => Reference::delta_net(&layer.mixer, state, &x),
        };
        Reference::combine(residual, &mixed, &inject.unwrap());
        let (x, inject) = Reference::mix(&layer.ffn_hyper, residual);
        Reference::combine(residual, &Reference::moe(layer, &x), &inject.unwrap());
    }

    /// The prediction block on `(h, token)` at `position`: its residual.
    fn mtp_step(&self, mtp: &MTPRef, state: &mut State, h: &[f64], token: u32, position: usize) -> Vec<f64> {
        let d: usize = Shape::HIDDEN;
        let e: Vec<f64> = Reference::rms_norm(&self.embed.w[token as usize * d..(token as usize + 1) * d], &mtp.enorm);
        let hn: Vec<f64> = Reference::rms_norm(h, &mtp.hnorm);
        let mut residual: Vec<f64> = Vec::new();
        for st in 0..Shape::STREAMS {
            let pair: Vec<f64> = e.iter().chain(&hn[st * d..(st + 1) * d]).copied().collect();
            residual.extend(mtp.eh.apply(&pair));
        }
        Reference::layer_step(&mtp.layer, state, &mut residual, position);
        residual
    }

    /// The prediction block's greedy guesses after `next` (at `position`).
    fn draft(&self, states: &States, next: u32, position: usize, count: usize) -> Vec<u32> {
        let mtp: &MTPRef = self.mtp.as_ref().unwrap();
        let mut state: State = states.mtp.clone().unwrap();
        let (mut h, mut token) = (states.previous.clone(), next);
        let mut drafts: Vec<u32> = Vec::new();
        for k in 0..count {
            let residual: Vec<f64> = self.mtp_step(mtp, &mut state, &h, token, position + k);
            let (x, _) = Reference::mix(&mtp.head, &residual);
            let logits: Vec<f64> = self.output.apply(&x);
            token = (0..logits.len()).max_by(|a, b| logits[*a].total_cmp(&logits[*b])).unwrap() as u32;
            drafts.push(token);
            h = residual;
        }
        drafts
    }

    /// The GGUF file of this model. With `merged`, the tensors that read the
    /// same input are stored merged, as the converter can write them.
    fn to_gguf(&self, matrix_type: GGMLType, merged: bool) -> Vec<u8> {
        let arch = |key: &str| format!("qwen4exp.{key}");
        let u32s = |v: &[usize]| GGUFValue::Array(GGUFArray::U32(v.iter().map(|x| *x as u32).collect()));
        let mut w: GGUFWriter = GGUFWriter::new();
        let extra: usize = usize::from(self.mtp.is_some());
        let mut recurrent: Vec<bool> = (0..Shape::LAYERS).map(Shape::recurrent).collect();
        let mut ratios: Vec<i32> = Shape::BLOCKS.iter().map(|b| *b as i32).collect();
        if extra > 0 {
            recurrent.push(false);
            ratios.push(Shape::BLOCKS[Shape::LAYERS - 1] as i32);
        }
        let bytes: [char; 256] = ertlm_tokenizer::ByteLevel::byte_to_char();
        let tokens: Vec<String> =
            (0..Shape::VOCAB).map(|i| if i < 256 { bytes[i].to_string() } else { format!("<|t{i}|>") }).collect();
        w.set("general.architecture", GGUFValue::String("qwen4exp".into()))
            .set(&arch("block_count"), GGUFValue::U32((Shape::LAYERS + extra) as u32))
            .set(&arch("nextn_predict_layers"), GGUFValue::U32(extra as u32))
            .set("tokenizer.ggml.model", GGUFValue::String("gpt2".into()))
            .set("tokenizer.ggml.pre", GGUFValue::String("qwen35".into()))
            .set("tokenizer.ggml.tokens", GGUFValue::Array(GGUFArray::String(tokens)))
            .set("tokenizer.ggml.token_type", GGUFValue::Array(GGUFArray::I32(vec![1; Shape::VOCAB])))
            .set("tokenizer.ggml.merges", GGUFValue::Array(GGUFArray::String(Vec::new())))
            .set("tokenizer.ggml.eos_token_id", GGUFValue::U32(Shape::EOS))
            .set(&arch("context_length"), GGUFValue::U32(4096))
            .set(&arch("embedding_length"), GGUFValue::U32(Shape::HIDDEN as u32))
            .set(&arch("attention.head_count"), GGUFValue::U32(Shape::HEADS as u32))
            .set(&arch("attention.head_count_kv"), GGUFValue::U32(Shape::KV_HEADS as u32))
            .set(&arch("attention.key_length"), GGUFValue::U32(Shape::HEAD_DIM as u32))
            .set(&arch("attention.value_length"), GGUFValue::U32(Shape::HEAD_DIM as u32))
            .set(&arch("attention.layer_norm_rms_epsilon"), GGUFValue::F32(Shape::EPS as f32))
            .set(&arch("rope.dimension_count"), GGUFValue::U32(Shape::ROPE_DIMS as u32))
            .set(&arch("rope.freq_base"), GGUFValue::F32(Shape::ROPE_BASE as f32))
            .set(&arch("rope.dimension_sections"), GGUFValue::Array(GGUFArray::I32(vec![1, 1, 0, 0])))
            .set(&arch("ssm.conv_kernel"), GGUFValue::U32(Shape::CONV as u32))
            .set(&arch("ssm.state_size"), GGUFValue::U32(Shape::STATE as u32))
            .set(&arch("ssm.group_count"), GGUFValue::U32(Shape::KEY_HEADS as u32))
            .set(&arch("ssm.time_step_rank"), GGUFValue::U32(Shape::VALUE_HEADS as u32))
            .set(&arch("ssm.inner_size"), GGUFValue::U32((Shape::VALUE_HEADS * Shape::STATE) as u32))
            .set(&arch("attention.recurrent_layers"), GGUFValue::Array(GGUFArray::Bool(recurrent)))
            .set(&arch("hyper_connection.count"), GGUFValue::U32(Shape::STREAMS as u32))
            .set(&arch("hyper_connection.low_rank"), GGUFValue::U32(Shape::LOW_RANK as u32))
            .set(&arch("attention.indexer.head_count"), GGUFValue::U32(Shape::INDEXER_HEADS as u32))
            .set(&arch("attention.indexer.key_length"), GGUFValue::U32(Shape::INDEXER_DIM as u32))
            .set(&arch("attention.indexer.top_k"), GGUFValue::U32(Shape::TOP_K as u32))
            .set(&arch("attention.compress_ratios"), GGUFValue::Array(GGUFArray::I32(ratios)))
            .set(&arch("expert_count"), GGUFValue::U32(Shape::EXPERTS as u32))
            .set(&arch("expert_used_count"), GGUFValue::U32(Shape::EXPERTS_USED as u32))
            .set(&arch("expert_feed_forward_length"), GGUFValue::U32(Shape::EXPERT_FFN as u32))
            .set(&arch("expert_shared_feed_forward_length"), GGUFValue::U32(Shape::SHARED_FFN as u32))
            .set(&arch("ple.layers"), u32s(&[Shape::NGRAM_LAYER]))
            .set(&arch("ple.ngram_size"), GGUFValue::U32(Shape::NGRAM as u32))
            .set(&arch("ple.heads_per_ngram"), GGUFValue::U32(Shape::HEADS_PER_NGRAM as u32))
            .set(&arch("ple.conv_kernel"), GGUFValue::U32(Shape::NGRAM_CONV as u32))
            .set(&arch("ple.eos_token_id"), GGUFValue::U32(Shape::EOS))
            .set(&arch("embedding_length_per_layer_input"), GGUFValue::U32(Shape::NGRAM_DIM as u32))
            .set(&arch("ple.layer_multipliers"), GGUFValue::Array(GGUFArray::U64(self.multipliers.clone())))
            .set(&arch("ple.head_offsets"), GGUFValue::Array(GGUFArray::U64(Shape::offsets())))
            .set(&arch("ple.head_vocab_sizes"), GGUFValue::Array(GGUFArray::U64(Shape::NGRAM_SIZES.to_vec())));
        let f32s = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect() };
        let encode = |m: &Linear, t: GGMLType| -> Vec<u8> {
            let values: Vec<f32> = m.w.iter().map(|v| *v as f32).collect();
            let mut out: Vec<u8> = vec![0; t.row_bytes(values.len() as u64).unwrap() as usize];
            t.quantize(&values, &mut out).unwrap();
            out
        };
        // Rows that are not whole blocks of the type stay f32, as converters keep them.
        let type_for = |columns: usize| -> GGMLType {
            if matrix_type.row_bytes(columns as u64).is_some() { matrix_type } else { GGMLType::F32 }
        };
        let put = |w: &mut GGUFWriter, name: &str, m: &Linear| {
            let t: GGMLType = type_for(m.columns);
            w.tensor(name, &[m.columns as u64, m.rows as u64], t, encode(m, t)).unwrap();
        };
        let put_f32 = |w: &mut GGUFWriter, name: &str, m: &Linear| {
            w.tensor(name, &[m.columns as u64, m.rows as u64], GGMLType::F32, encode(m, GGMLType::F32)).unwrap();
        };
        let vector = |w: &mut GGUFWriter, name: &str, v: &[f64]| {
            w.tensor(name, &[v.len() as u64], GGMLType::F32, f32s(v)).unwrap();
        };
        let (h, hc) = (Shape::HIDDEN as u64, (Shape::STREAMS * Shape::HIDDEN) as u64);
        let hyper = |w: &mut GGUFWriter, prefix: &str, x: &Hyper| {
            if merged {
                w.tensor(&format!("{prefix}_norm.weight"), &[h, Shape::STREAMS as u64], GGMLType::F32, f32s(&x.norm))
                    .unwrap();
            } else {
                vector(w, &format!("{prefix}_norm.weight"), &x.norm);
            }
            put(w, &format!("{prefix}_up.weight"), &x.up);
            match (&x.inject, merged) {
                (Some(inject), true) => {
                    put(w, &format!("{prefix}_down_inject.weight"), &Linear::stack(&x.down, inject))
                }
                (Some(inject), false) => {
                    put(w, &format!("{prefix}_down.weight"), &x.down);
                    put(w, &format!("{prefix}_inject.weight"), inject);
                }
                (None, _) => put(w, &format!("{prefix}_down.weight"), &x.down),
            }
        };
        put(&mut w, "token_embd.weight", &self.embed);
        put(&mut w, "output.weight", &self.output);
        put(&mut w, "per_layer_token_embd.weight", &self.table);
        hyper(&mut w, "output_hc", &self.head);
        if let Some(mtp) = &self.mtp {
            let n = |s: &str| format!("blk.{}.nextn.{s}", Shape::LAYERS);
            put(&mut w, &n("eh_proj.weight"), &mtp.eh);
            vector(&mut w, &n("enorm.weight"), &mtp.enorm);
            vector(&mut w, &n("hnorm.weight"), &mtp.hnorm);
            vector(&mut w, &n("hc_head_norm.weight"), &mtp.head.norm);
            put(&mut w, &n("hc_head_down.weight"), &mtp.head.down);
            put(&mut w, &n("hc_head_up.weight"), &mtp.head.up);
        }
        for (i, layer) in self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).enumerate() {
            let n = |s: &str| format!("blk.{i}.{s}");
            hyper(&mut w, &n("hc_attn"), &layer.mixer_hyper);
            hyper(&mut w, &n("hc_ffn"), &layer.ffn_hyper);
            match &layer.mixer {
                Mixer::Attention { qg, k, v, o, q_norm, k_norm, indexer } => {
                    put(&mut w, &n("attn_q.weight"), qg);
                    put(&mut w, &n("attn_k.weight"), k);
                    put(&mut w, &n("attn_v.weight"), v);
                    put(&mut w, &n("attn_output.weight"), o);
                    vector(&mut w, &n("attn_q_norm.weight"), q_norm);
                    vector(&mut w, &n("attn_k_norm.weight"), k_norm);
                    if let Some(ix) = indexer {
                        put(&mut w, &n("indexer.q_proj.weight"), &ix.q);
                        put(&mut w, &n("indexer.k_proj.weight"), &ix.k);
                        vector(&mut w, &n("indexer.q_norm.weight"), &ix.q_norm);
                        vector(&mut w, &n("indexer.k_norm.weight"), &ix.k_norm);
                    }
                }
                Mixer::DeltaNet { qkv, z, beta, alpha, conv, dt_bias, a, norm, out } => {
                    if merged {
                        put(&mut w, &n("attn_qkv_gate.weight"), &Linear::stack(qkv, z));
                        put(&mut w, &n("ssm_beta_alpha.weight"), &Linear::stack(beta, alpha));
                    } else {
                        put(&mut w, &n("attn_qkv.weight"), qkv);
                        put(&mut w, &n("attn_gate.weight"), z);
                        put(&mut w, &n("ssm_beta.weight"), beta);
                        put(&mut w, &n("ssm_alpha.weight"), alpha);
                    }
                    put(&mut w, &n("ssm_out.weight"), out);
                    let channels: u64 = qkv.rows as u64;
                    w.tensor(&n("ssm_conv1d.weight"), &[Shape::CONV as u64, channels], GGMLType::F32, f32s(conv))
                        .unwrap();
                    vector(&mut w, &n("ssm_dt.bias"), dt_bias);
                    vector(&mut w, &n("ssm_a"), a);
                    vector(&mut w, &n("ssm_norm.weight"), norm);
                }
            }
            if let Some(ng) = &layer.ngram {
                put(&mut w, &n("ple_key.weight"), &ng.key);
                put(&mut w, &n("ple_value.weight"), &ng.value);
                vector(&mut w, &n("ple_norm_key.weight"), &ng.key_norm);
                vector(&mut w, &n("ple_norm_query.weight"), &ng.query_norm);
                vector(&mut w, &n("ple_norm_conv.weight"), &ng.conv_norm);
                // Stored channel-major (taps innermost).
                let kernel: usize = Shape::NGRAM_CONV;
                let stored: Vec<f64> =
                    (0..kernel * hc as usize).map(|i| ng.conv[(i % kernel) * hc as usize + i / kernel]).collect();
                w.tensor(&n("ple_conv1d.weight"), &[kernel as u64, 1, hc], GGMLType::F32, f32s(&stored)).unwrap();
            }
            put_f32(&mut w, &n("ffn_gate_inp.weight"), &layer.router);
            let experts = |part: fn(&Expert) -> &Linear| -> (Vec<u64>, GGMLType, Vec<u8>) {
                let first: &Linear = part(&layer.experts[0]);
                let t: GGMLType = type_for(first.columns);
                let data: Vec<u8> = layer.experts.iter().flat_map(|e| encode(part(e), t)).collect();
                (vec![first.columns as u64, first.rows as u64, Shape::EXPERTS as u64], t, data)
            };
            for (name, part) in [
                ("ffn_gate_exps.weight", (|e: &Expert| &e.gate) as fn(&Expert) -> &Linear),
                ("ffn_up_exps.weight", |e: &Expert| &e.up),
                ("ffn_down_exps.weight", |e: &Expert| &e.down),
            ] {
                let (dims, t, data) = experts(part);
                w.tensor(&n(name), &dims, t, data).unwrap();
            }
            put(&mut w, &n("ffn_gate_shexp.weight"), &layer.shared.gate);
            put(&mut w, &n("ffn_up_shexp.weight"), &layer.shared.up);
            put(&mut w, &n("ffn_down_shexp.weight"), &layer.shared.down);
            vector(&mut w, &n("ffn_gate_inp_shexp.weight"), &layer.shared_router.w);
        }
        let mut out: Vec<u8> = Vec::new();
        w.write_to(&mut out).unwrap();
        out
    }
}

struct Loaded;

impl Loaded {
    fn model_on(bytes: &[u8], name: &str, device: &Device) -> Result<Arc<dyn Model>, ertlm::EngineError> {
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-q4-{name}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let weights: Weights = Weights::new(Arc::new(split)).unwrap();
        Architectures::load(&weights, device)
    }

    /// How far a GPU's logits over many tokens at once may be from the
    /// reference: its matrix-core products round their inputs to f16, or for
    /// Q8_0 weights quantize them to 8 bits per 32 values (as the CPU's
    /// default products do), which this random model's layers amplify to
    /// differences of up to 5e-2 in logits of about 0.8. On Qwen4 35B the
    /// prompt's KL divergence from llama.cpp is no larger than that of the
    /// decode path, which keeps f32 activations (see .docs/architecture.md).
    #[cfg(feature = "gpu")]
    const GPU_WINDOW_TOLERANCE: f32 = 8e-2;

    fn cpu() -> Device {
        Device::CPU(Arc::new(CPUBackend::new(CPUKernels::new(2).exact(true))))
    }

    fn max_difference(a: &[f32], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
    }
}

/// Long enough for the sparse layer to keep fewer blocks than it sees, with
/// end-of-text tokens (5) in the middle and repeated n-grams.
const TOKENS: [u32; 20] = [3, 17, 42, 5, 9, 9, 31, 2, 48, 25, 11, 7, 5, 5, 17, 42, 1, 0, 49, 9];

#[test]
fn logits_match_the_reference_token_by_token() {
    let reference: Reference = Reference::random(1);
    for merged in [false, true] {
        let model: Arc<dyn Model> =
            Loaded::model_on(&reference.to_gguf(GGMLType::F32, merged), "f32", &Loaded::cpu()).unwrap();
        let mut sequence: Box<dyn Sequence> = model.new_sequence(64).unwrap();
        let mut states: States = reference.new_states();
        for (position, token) in TOKENS.iter().enumerate() {
            let expected: Vec<f64> = reference.step(&mut states, *token, position);
            let got: Vec<f32> = sequence.forward(&[*token]).unwrap();
            let difference: f64 = Loaded::max_difference(&got, &expected);
            assert!(difference < 1e-3, "merged {merged}, position {position}: logits differ by {difference}");
        }
    }
}

#[test]
fn a_prompt_in_chunks_equals_token_by_token() {
    let reference: Reference = Reference::random(2);
    let model: Arc<dyn Model> =
        Loaded::model_on(&reference.to_gguf(GGMLType::F32, false), "chunks", &Loaded::cpu()).unwrap();
    let mut states: States = reference.new_states();
    let mut expected: Vec<f64> = Vec::new();
    for (position, token) in TOKENS.iter().enumerate() {
        expected = reference.step(&mut states, *token, position);
    }
    for split in [1, 3, 7, TOKENS.len()] {
        let mut sequence: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
        let mut got: Vec<f32> = Vec::new();
        for chunk in TOKENS.chunks(split) {
            got = sequence.forward(chunk).unwrap();
        }
        let difference: f64 = Loaded::max_difference(&got, &expected);
        assert!(difference < 1e-3, "chunks of {split}: logits differ by {difference}");
    }
}

/// Q8_0 weights, against the reference with the same weights: what remains
/// is the rounding of activations to 8 bits.
#[test]
fn quantized_weights_match_the_reference_with_the_same_weights() {
    let reference: Reference = Reference::random(3);
    let stored: Reference = reference.rounded(GGMLType::Q8_0);
    for exact in [true, false] {
        let device: Device = Device::CPU(Arc::new(CPUBackend::new(CPUKernels::new(2).exact(exact))));
        let model: Arc<dyn Model> = Loaded::model_on(&reference.to_gguf(GGMLType::Q8_0, false), "q8", &device).unwrap();
        let mut sequence: Box<dyn Sequence> = model.new_sequence(64).unwrap();
        let got: Vec<f32> = sequence.forward(&TOKENS).unwrap();
        let mut states: States = stored.new_states();
        let mut expected: Vec<f64> = Vec::new();
        for (position, token) in TOKENS.iter().enumerate() {
            expected = stored.step(&mut states, *token, position);
        }
        let difference: f64 = Loaded::max_difference(&got, &expected);
        // 8-bit activations round each product's input by up to 1/254 of its
        // block's largest value: relative to the logits' size.
        let scale: f64 = expected.iter().map(|v| v.abs()).fold(1.0, f64::max);
        let full = exact || ertlm_quant::CPUFeatures::detect().avx2_fma;
        let tolerance: f64 = if full { 1e-3 } else { 0.05 * scale };
        assert!(difference < tolerance, "exact {exact}: Q8_0 logits differ by {difference} (scale {scale})");
    }
}

#[test]
fn snapshots_continue_independently() {
    let reference: Reference = Reference::random(6);
    let model: Arc<dyn Model> =
        Loaded::model_on(&reference.to_gguf(GGMLType::F32, false), "snapshot", &Loaded::cpu()).unwrap();
    snapshot_continues_independently(&model, &TOKENS, 64, 1e-3);
}

#[test]
fn bad_metadata_is_refused() {
    let reference: Reference = Reference::random(4);
    let bytes: Vec<u8> = reference.to_gguf(GGMLType::F32, false);
    // One stream has nothing to mix.
    let rewrite = |key: &str, value: GGUFValue| -> Vec<u8> {
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-q4-rewrite.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let split: GGUFSplit = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut w: GGUFWriter = GGUFWriter::new();
        for (k, v) in split.metadata() {
            w.set(k, if k == key { value.clone() } else { v.clone() });
        }
        for t in split.tensors() {
            w.tensor(&t.info.name, &t.info.dimensions, t.info.element_type, t.data().to_vec()).unwrap();
        }
        let mut out: Vec<u8> = Vec::new();
        w.write_to(&mut out).unwrap();
        out
    };
    let cases: [(&str, GGUFValue); 8] = [
        // (ngram - 1) * heads_per_ngram overflows.
        ("qwen4exp.ple.heads_per_ngram", GGUFValue::U64((1 << 63) + 5)),
        ("qwen4exp.ple.ngram_size", GGUFValue::U32(0)),
        ("qwen4exp.attention.recurrent_layers", GGUFValue::U32(1)),
        ("qwen4exp.ssm.time_step_rank", GGUFValue::U64(u64::MAX)),
        ("qwen4exp.hyper_connection.count", GGUFValue::U32(1)),
        ("qwen4exp.attention.indexer.top_k", GGUFValue::U32(5)),
        ("qwen4exp.ple.head_vocab_sizes", GGUFValue::Array(GGUFArray::U64(vec![7, 11, 13, 500]))),
        ("qwen4exp.ple.layers", GGUFValue::Array(GGUFArray::U32(vec![2]))),
    ];
    for (key, value) in cases {
        let result = Loaded::model_on(&rewrite(key, value), "bad", &Loaded::cpu());
        assert!(result.is_err(), "{key} accepted");
    }
}

/// The same checks on the GPU, when this build has one and the machine too:
/// with every weight on the GPU, with two experts of each layer on it (and
/// the others computed by the CPU, and moved as they are used), and with
/// every weight left in host memory (computed by the CPU for a few tokens,
/// copied to the GPU for many), from the model file as it is or pinned.
#[cfg(feature = "gpu")]
#[test]
fn gpu_logits_match_the_reference() {
    match ertlm::GPUBackend::devices() {
        Ok(d) if !d.is_empty() => {}
        _ => {
            assert!(std::env::var_os("ERTLM_REQUIRE_GPU").is_none(), "a GPU was required but could not be opened");
            eprintln!("no GPU: skipping");
            return;
        }
    }
    let placements: [(&str, usize, Option<usize>, bool); 4] = [
        ("on the GPU", Device::DEFAULT_GPU_RESERVE, None, false),
        ("two experts per layer on the GPU", Device::DEFAULT_GPU_RESERVE, Some(2), false),
        ("in host memory", usize::MAX, None, false),
        ("in pinned host memory", usize::MAX, None, true),
    ];
    for (placement, reserve, limit, pin) in placements {
        for matrix_type in [GGMLType::F32, GGMLType::Q8_0] {
            let backend = ertlm::GPUBackend::open(0, CPUKernels::new(2).exact(true), reserve).unwrap();
            let backend = backend.with_expert_limit(limit).with_pinned_experts(Some(pin));
            let device: Device = Device::GPU(Arc::new(backend));
            let reference: Reference = Reference::random(5);
            let stored: Reference = reference.rounded(matrix_type);
            let model: Arc<dyn Model> =
                Loaded::model_on(&reference.to_gguf(matrix_type, true), "gpu", &device).unwrap();
            let mut states: States = stored.new_states();
            let mut one: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
            let mut expected: Vec<f64> = Vec::new();
            // Long enough for the experts to be rebalanced at least once.
            let tokens: Vec<u32> = TOKENS.iter().chain(TOKENS.iter()).copied().collect();
            for (position, token) in tokens.iter().enumerate() {
                expected = stored.step(&mut states, *token, position);
                let got: Vec<f32> = one.forward(&[*token]).unwrap();
                let difference: f64 = Loaded::max_difference(&got, &expected);
                assert!(
                    difference < 1e-3,
                    "{placement}, {matrix_type}, position {position}: logits differ by {difference}"
                );
            }
            // Products over many tokens round their inputs to f16 on GPUs
            // with matrix cores (see .docs/architecture.md, GPU kernels).
            snapshot_continues_independently(&model, &tokens, 64, Loaded::GPU_WINDOW_TOLERANCE);
            let mut all: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
            let got: Vec<f32> = all.forward(&tokens).unwrap();
            let difference: f64 = Loaded::max_difference(&got, &expected);
            assert!(
                difference < Loaded::GPU_WINDOW_TOLERANCE as f64,
                "{placement}, {matrix_type}, all at once: logits differ by {difference}"
            );
        }
    }
}

/// A snapshot continues exactly as the sequence it was taken from would have,
/// whatever happens to that sequence afterwards.
fn snapshot_continues_independently(model: &Arc<dyn Model>, tokens: &[u32], capacity: usize, tolerance: f32) {
    let (prefix, rest) = tokens.split_at(tokens.len() / 2);
    let mut original: Box<dyn Sequence> = Arc::clone(model).new_sequence(capacity).unwrap();
    original.forward(prefix).unwrap();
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
        assert!(difference < tolerance, "window position {t}: logits differ by {difference}");
    }
}

#[test]
fn the_prediction_block_guesses_as_the_reference() {
    let reference: Reference = Reference::random_with(8, true);
    let model: Arc<dyn Model> =
        Loaded::model_on(&reference.to_gguf(GGMLType::F32, false), "mtp", &Loaded::cpu()).unwrap();
    let mut sequence: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
    sequence.enable_drafts(true);
    let mut advanced = Arc::clone(&model).new_sequence(24).unwrap();
    advanced.enable_drafts(true);
    let mut states: States = reference.new_states();
    for (split, chunk) in [(0, 9), (9, 14), (14, 20)] {
        let tokens: &[u32] = &TOKENS[split..chunk];
        let mut expected: Vec<f64> = Vec::new();
        for (k, token) in tokens.iter().enumerate() {
            expected = reference.step(&mut states, *token, split + k);
        }
        let got: Vec<f32> = sequence.forward(tokens).unwrap();
        assert!(Loaded::max_difference(&got, &expected) < 1e-3, "logits before guessing at {chunk}");
        let next: u32 = TOKENS[(chunk + 3) % TOKENS.len()];
        let guesses: Vec<u32> = sequence.draft(next, 3).unwrap();
        advanced.advance(tokens).unwrap();
        assert_eq!(advanced.len(), chunk);
        assert!(advanced.draft(u32::MAX, 1).is_err());
        let count = if chunk == 20 { usize::MAX } else { 3 };
        assert_eq!(guesses, advanced.draft(next, count).unwrap());
        assert_eq!(guesses, reference.draft(&states, next, chunk, 3), "guesses at {chunk}");
    }
    // Guessing left the sequence as it was.
    let mut fresh: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
    fresh.forward(&TOKENS[..20]).unwrap();
    let mut again: Box<dyn Sequence> = sequence.snapshot().unwrap();
    assert_eq!(again.forward(&[7]).unwrap(), fresh.forward(&[7]).unwrap());
}

/// A tentative pass rewound to its first `k` tokens continues as a sequence
/// that was only given those tokens, for every `k`, with and without the
/// prediction block following.
#[test]
fn a_rewound_pass_continues_as_the_tokens_kept() {
    let reference: Reference = Reference::random_with(10, true);
    let model: Arc<dyn Model> =
        Loaded::model_on(&reference.to_gguf(GGMLType::F32, false), "rewind", &Loaded::cpu()).unwrap();
    let (prefix, window) = (&TOKENS[..9], &TOKENS[9..14]);
    for drafting in [false, true] {
        for kept in 1..=window.len() {
            let start = || {
                let mut s: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
                s.enable_drafts(drafting);
                s.forward(prefix).unwrap();
                s
            };
            let mut rewound: Box<dyn Sequence> = start();
            let all: Vec<Vec<f32>> = rewound.forward_tentative(window).unwrap().expect("this model can rewind");
            rewound.rewind(kept).unwrap();
            assert_eq!(rewound.len(), prefix.len() + kept);
            let mut plain: Box<dyn Sequence> = start();
            let expected: Vec<Vec<f32>> = plain.forward_all(&window[..kept]).unwrap();
            for (t, (a, b)) in all.iter().zip(&expected).enumerate() {
                let difference: f32 = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
                assert!(difference < 1e-3, "kept {kept}, position {t}: logits differ by {difference}");
            }
            let next: [u32; 2] = [TOKENS[2], TOKENS[5]];
            let got: Vec<f32> = rewound.forward(&next).unwrap();
            let want: Vec<f32> = plain.forward(&next).unwrap();
            let difference: f32 = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
            assert!(difference < 1e-3, "drafting {drafting}, kept {kept}: continuation differs by {difference}");
            if drafting {
                assert_eq!(rewound.draft(TOKENS[7], 3).unwrap(), plain.draft(TOKENS[7], 3).unwrap(), "kept {kept}");
            }
        }
    }
}

#[test]
fn guessing_ahead_changes_no_output() {
    use ertlm::{Engine, EngineConfig, GenerationRequest, SamplerConfig};
    let reference: Reference = Reference::random_with(9, true);
    let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-q4-engine.gguf", std::process::id()));
    std::fs::write(&path, reference.to_gguf(GGMLType::F32, false)).unwrap();
    let engine = |draft: usize, lookup: usize| -> Engine {
        let mut config: EngineConfig = EngineConfig::new(path.clone());
        config.threads = 2;
        config.draft_tokens = draft;
        config.lookup_draft_tokens = lookup;
        config.prefix_cache = 0;
        Engine::load(&config).unwrap()
    };
    let adaptive = engine(1, 0).with_adaptive_lookup();
    let (plain, guessing, lookup) = (engine(0, 0), engine(3, 0), engine(0, 4));
    std::fs::remove_file(&path).unwrap();
    for (temperature, frequency_penalty) in [(0.0, 0.0), (0.8, 0.0), (0.8, 0.45)] {
        let run = |e: &Engine, prompt: Vec<u32>| {
            let sampler: SamplerConfig =
                SamplerConfig { temperature, frequency_penalty, seed: Some(3), ..SamplerConfig::default() };
            let mut request: GenerationRequest = GenerationRequest::new(prompt, 24, sampler);
            request.ignore_end = true;
            let mut text: String = String::new();
            let result = e
                .generate(&request, &mut |t: &str| {
                    text.push_str(t);
                    true
                })
                .unwrap();
            (text, result)
        };
        let (a, ra) = run(&plain, TOKENS[..10].to_vec());
        let (b, rb) = run(&guessing, TOKENS[..10].to_vec());
        assert_eq!(a, b, "temperature {temperature}");
        assert_eq!(ra.usage.completion_tokens, rb.usage.completion_tokens);
        assert_eq!(ra.usage.drafted_tokens, 0);
        assert!(rb.usage.drafted_tokens > 0, "no guesses at temperature {temperature}");
        eprintln!(
            "temperature {temperature}: {} of {} guesses right",
            rb.usage.accepted_tokens, rb.usage.drafted_tokens
        );
        // Every possible first token has an earlier occurrence of the suffix.
        let [a, b, c] = [TOKENS[0], TOKENS[1], TOKENS[2]];
        let mut repeated: Vec<u32> = (0..Shape::VOCAB as u32).flat_map(|id| [a, b, c, id, TOKENS[3]]).collect();
        repeated.extend([a, b, c]);
        let (text, _) = run(&plain, repeated.clone());
        let (auto, _) = run(&adaptive, repeated.clone());
        assert_eq!(text, auto, "adaptive at temperature {temperature}");
        let (guessed, result) = run(&lookup, repeated);
        assert_eq!(text, guessed, "prompt lookup at temperature {temperature}");
        assert!(result.usage.drafted_tokens > 0);
    }
}

#[test]
fn an_answer_kept_after_guesses_continues_as_one_computed_afresh() {
    use ertlm::{Engine, EngineConfig, GenerationRequest, GenerationResult, Sampler, SamplerConfig};
    let reference: Reference = Reference::random_with(9, true);
    let gguf: Vec<u8> = reference.to_gguf(GGMLType::F32, false);
    let prompt: Vec<u32> = TOKENS[..10].to_vec();
    // The answer at temperature 0, from the model itself: the most likely
    // token at each place.
    let model: Arc<dyn Model> = Loaded::model_on(&gguf, "kept", &Loaded::cpu()).unwrap();
    let mut sequence: Box<dyn Sequence> = Arc::clone(&model).new_sequence(64).unwrap();
    let mut logits: Vec<f32> = sequence.forward(&prompt).unwrap();
    let mut greedy: Sampler = Sampler::new(SamplerConfig { temperature: 0.0, ..SamplerConfig::default() });
    let mut answer: Vec<u32> = Vec::new();
    for _ in 0..12 {
        answer.push(greedy.sample(&mut logits, &[]));
        logits = sequence.forward(&answer[answer.len() - 1..]).unwrap();
    }
    let path: PathBuf = std::env::temp_dir().join(format!("ertlm-test-{}-q4-kept.gguf", std::process::id()));
    std::fs::write(&path, &gguf).unwrap();
    let engine = |draft: usize, cache: usize| -> Engine {
        let mut config: EngineConfig = EngineConfig::new(path.clone());
        config.threads = 2;
        config.draft_tokens = draft;
        config.prefix_cache = cache;
        Engine::load(&config).unwrap()
    };
    let run = |e: &Engine, prompt: &[u32], max_tokens: usize, stop: Option<char>| -> (String, GenerationResult) {
        let sampler: SamplerConfig = SamplerConfig { temperature: 0.0, ..SamplerConfig::default() };
        let mut request: GenerationRequest = GenerationRequest::new(prompt.to_vec(), max_tokens, sampler);
        request.ignore_end = true;
        request.stop = stop.iter().map(|c| c.to_string()).collect();
        let mut text: String = String::new();
        let result: GenerationResult = e
            .generate(&request, &mut |t: &str| {
                text.push_str(t);
                true
            })
            .unwrap();
        (text, result)
    };
    let plain: Engine = engine(0, 0);
    // An answer ends at any place among the guesses of its last pass, at
    // its length or at a text that stops it: what the guesses leave must be
    // gone from what is kept. (A stop at each character of the answer; one
    // that is not there, for an answer that ends at its length.)
    let whole: String = run(&plain, &prompt, 12, None).0;
    let mut stops: Vec<Option<char>> = vec![None];
    for c in whole.chars() {
        if !stops.contains(&Some(c)) {
            stops.push(Some(c));
        }
    }
    assert!(stops.len() > 4, "an answer of few characters: {whole:?}");
    for length in 1..=12 {
        for draft in [1, 3, 5] {
            for stop in &stops {
                let case: String = format!("an answer of {length}, {draft} guesses, stop {stop:?}");
                let keeping: Engine = engine(draft, 4);
                let (first, kept) = run(&keeping, &prompt, length, *stop);
                let (expected, alone) = run(&plain, &prompt, length, *stop);
                assert_eq!(first, expected, "{case}");
                assert_eq!(kept.finish_reason, alone.finish_reason, "{case}");
                assert_eq!(kept.usage.completion_tokens, alone.usage.completion_tokens, "{case}");
                // The next turn: the prompt, the answer as far as it went,
                // and more. It continues from what was kept of the answer.
                let mut turn: Vec<u32> = prompt.clone();
                turn.extend_from_slice(&answer[..alone.usage.completion_tokens]);
                turn.extend_from_slice(&TOKENS[10..13]);
                let (second, result) = run(&keeping, &turn, 9, None);
                assert_eq!(second, run(&plain, &turn, 9, None).0, "after {case}");
                assert!(
                    result.usage.cached_tokens >= prompt.len(),
                    "after {case}: {} tokens from the cache",
                    result.usage.cached_tokens
                );
                // The same prompt again: the answer is the same.
                assert_eq!(run(&keeping, &turn, 9, None).0, second, "again after {case}");
            }
        }
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn greedy_reductions_keep_the_same_verified_prefix() {
    let reference = Reference::random_with(10, true);
    let bytes = reference.to_gguf(GGMLType::F32, true);
    let check = |device: &Device| {
        let model = Loaded::model_on(&bytes, "greedy", device).unwrap();
        for count in [2, 5] {
            let mut scores = Arc::clone(&model).new_sequence(64).unwrap();
            scores.enable_drafts(true);
            let mut ids = scores.snapshot().unwrap();
            let row = scores.forward(&TOKENS[..9]).unwrap();
            assert_eq!(ids.forward_greedy(&TOKENS[..9]).unwrap(), Some(ertlm::Sampler::argmax(&row)));
            assert!(ids.forward_tentative_greedy(&[u32::MAX]).is_err());
            assert_eq!(ids.len(), 9);
            let window = &TOKENS[9..9 + count];
            let expected = scores.forward_tentative(window).unwrap().unwrap();
            let actual = ids.forward_tentative_greedy(window).unwrap().unwrap();
            assert_eq!(expected.len(), actual.len());
            for (logits, got) in expected.iter().zip(&actual) {
                assert_eq!(*got, Some(ertlm::Sampler::argmax(logits)));
            }
            scores.rewind(1).unwrap();
            ids.rewind(1).unwrap();
            let input = &TOKENS[10..12];
            let next = ertlm::Sampler::argmax(&scores.forward(input).unwrap());
            assert_eq!(ids.forward_greedy(input).unwrap(), Some(next));
            assert_eq!(ids.draft(next, 2).unwrap(), scores.draft(next, 2).unwrap());
        }
    };
    check(&Loaded::cpu());
    #[cfg(feature = "gpu")]
    if ertlm::GPUBackend::devices().is_ok_and(|d| !d.is_empty()) {
        let gpu = ertlm::GPUBackend::open(0, CPUKernels::new(2).exact(true), Device::DEFAULT_GPU_RESERVE).unwrap();
        check(&Device::GPU(Arc::new(gpu)));
    }
}

/// A cache refill can move any one of these jobs to or from a CPU
/// worker. Both the row products and the gated nonlinearity must agree.
#[cfg(all(feature = "gpu", target_arch = "x86_64"))]
#[test]
fn short_q8_experts_match_the_avx2_host() {
    use ertlm_gpu::{ExpertJob, ExpertShape, GPU};
    let dot = ertlm_quant::Dot::default();
    if !dot.features().avx2_fma {
        return;
    }
    if !matches!(GPU::devices(), Ok(d) if !d.is_empty()) {
        assert!(std::env::var_os("ERTLM_REQUIRE_GPU").is_none(), "a GPU was required");
        return;
    }
    let gpu = GPU::open(0).unwrap();
    let q8 = GGMLType::Q8_0.id();
    let mut seed = 0x9955ba73u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for (hidden, ff) in [(96usize, 160usize), (512, 256)] {
        let shape = ExpertShape { hidden, ff, gate_type: q8, down_type: q8 };
        let [a, b, c] = std::array::from_fn(|_| {
            // The block format only guarantees two-byte alignment.
            let mut raw = vec![0; 2 + hidden * ff / 32 * 34];
            for block in raw[2..].as_chunks_mut::<34>().0 {
                block[..2].copy_from_slice(&half::f16::from_f32(0.00034 * ((next() % 7 + 1) as f32)).to_le_bytes());
                for v in &mut block[2..] {
                    *v = next() as u8;
                }
            }
            raw
        });
        let gate = gpu.upload(&a).unwrap();
        let up = gpu.upload(&b).unwrap();
        let down = gpu.upload(&c).unwrap();
        let features: Vec<f32> = (0..8 * hidden).map(|_| (next() as i32 as f32) * 2.0f32.powi(-30)).collect();
        let x = gpu.upload_f32(&features).unwrap();
        let product = |w: &[u8], row: &[f32]| -> Vec<f32> {
            w[2..]
                .chunks_exact(row.len() / 32 * 34)
                .map(|bytes| {
                    let mut result = [0.];
                    dot.q8_0_products(bytes, row, &mut result);
                    result[0]
                })
                .collect()
        };
        let rows = [6, 3, 0, 7, 5, 2, 4, 1];
        let slots = [5, 0, 7, 6, 2, 1, 3, 4];
        for limit in [None, Some(0.5f32)] {
            let reference: Vec<_> = rows
                .iter()
                .map(|t| {
                    let input = &features[t * hidden..][..hidden];
                    let mut g = product(&a, input);
                    let u = product(&b, input);
                    if let Some(l) = limit {
                        ertlm::Ops::swiglu_limited(&mut g, &u, l);
                    } else {
                        ertlm::Ops::swiglu(&mut g, &u);
                    }
                    product(&c, &g)
                })
                .collect();
            for n in [1, 2, 3, 4, 5, 8] {
                let job = ExpertJob {
                    gate: &gate,
                    up: &up,
                    down: &down,
                    offsets: [2; 3],
                    rows: &rows[..n],
                    targets: &slots[..n],
                };
                let mut out = gpu.upload_f32(&vec![f32::NAN; hidden * 8 + 1]).unwrap();
                gpu.moe_experts(shape, &[job], &x, 8, limit, &mut out, 8).unwrap();
                let result = out.download_f32(hidden * 8 + 1).unwrap();
                assert!(result[8 * hidden].is_nan());
                for (i, &slot) in slots.iter().enumerate() {
                    let row = &result[slot * hidden..][..hidden];
                    if i >= n {
                        assert!(row.iter().all(|v| v.is_nan()));
                        continue;
                    }
                    for (j, (v, r)) in row.iter().zip(&reference[i]).enumerate() {
                        assert_eq!(
                            v.to_bits(),
                            r.to_bits(),
                            "hidden={hidden} n={n} slot={slot} element={j}, {v} != {r}"
                        );
                    }
                }
            }
        }
    }
}
