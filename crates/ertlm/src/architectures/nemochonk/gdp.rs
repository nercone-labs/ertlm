use std::sync::Arc;

use rayon::prelude::*;

use super::{Config, Linear};
use crate::backend::Backend;
use crate::errors::EngineError;
use crate::kernels::{CPUKernels, Ops};
use crate::weights::Weights;

#[derive(Clone, Copy)]
pub(super) struct DeltaProductConfig {
    heads: usize,
    decay_min: Option<f32>,
}

pub(super) struct DeltaProduct<B: Backend> {
    c: DeltaProductConfig,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    gate: Linear<B>,
    alpha: Linear<B>,
    beta: Linear<B>,
    out: Linear<B>,
    convolution: Vec<f32>,
    a: Vec<f32>,
    bias: Vec<f32>,
    norm: Vec<f32>,
}

#[derive(Clone)]
pub(super) struct DeltaProductState {
    history: Arc<Vec<f32>>,
    memory: Arc<Vec<f32>>,
}

impl DeltaProductConfig {
    const KEY: usize = 128;
    const VALUE: usize = 64;
    const TAPS: usize = 4;
    const UPDATES: usize = 3;
    const CHANNELS: usize = Self::KEY + Self::UPDATES * (Self::KEY + Self::VALUE);

    pub(super) fn load(w: &Weights) -> Result<DeltaProductConfig, EngineError> {
        let heads: usize = Config::dimension(w, "ssm.group_count", 256)?;
        if w.usize("ssm.time_step_rank")? != heads
            || w.usize("ssm.state_size")? != Self::KEY
            || w.usize("ssm.inner_size")? != heads * Self::VALUE
            || w.usize("ssm.conv_kernel")? != Self::TAPS
        {
            return Err(EngineError::Unsupported("NemoChonk DeltaProduct geometry".into()));
        }
        let decay_min: Option<f32> = if w.get("ssm.decay_min").is_some() {
            let bound: f32 = w.f64("ssm.decay_min")? as f32;
            if !bound.is_finite() || bound >= 0.0 {
                return Err(EngineError::Invalid("nemochonk.ssm.decay_min must be negative and finite".into()));
            }
            Some(bound)
        } else {
            None
        };
        Ok(DeltaProductConfig { heads, decay_min })
    }
}

impl<B: Backend> DeltaProduct<B> {
    pub(super) fn load(
        w: &Weights,
        b: &B,
        path: &str,
        h: usize,
        c: DeltaProductConfig,
    ) -> Result<DeltaProduct<B>, EngineError> {
        use DeltaProductConfig as D;
        let q_width: usize = c.heads * D::KEY;
        let value_width: usize = c.heads * D::VALUE;
        let channels: usize = c.heads * D::CHANNELS;
        let raw: Vec<f32> = w.vector(&format!("{path}.ssm_conv1d.weight"), &[D::TAPS, channels])?;
        let convolution: Vec<f32> =
            (0..D::TAPS).flat_map(|tap| raw.as_chunks::<{ D::TAPS }>().0.iter().map(move |row| row[tap])).collect();
        Ok(DeltaProduct {
            c,
            q: Linear::load(w, b, &format!("{path}.attn_q.weight"), h, q_width)?,
            k: Linear::load(w, b, &format!("{path}.attn_k.weight"), h, q_width * D::UPDATES)?,
            v: Linear::load(w, b, &format!("{path}.attn_v.weight"), h, value_width * D::UPDATES)?,
            gate: Linear::load(w, b, &format!("{path}.attn_gate.weight"), h, value_width)?,
            alpha: Linear::load(w, b, &format!("{path}.ssm_alpha.weight"), h, c.heads)?,
            beta: Linear::load(w, b, &format!("{path}.ssm_beta.weight"), h, c.heads * D::UPDATES)?,
            out: Linear::load(w, b, &format!("{path}.attn_output.weight"), value_width, h)?,
            convolution,
            a: w.vector(&format!("{path}.ssm_a.weight"), &[c.heads])?,
            bias: w.vector(&format!("{path}.ssm_dt.bias"), &[c.heads])?,
            norm: w.vector(&format!("{path}.ssm_norm.weight"), &[value_width])?,
        })
    }

    pub(super) fn new_state(&self) -> DeltaProductState {
        use DeltaProductConfig as D;
        DeltaProductState {
            history: Arc::new(vec![0.0; (D::TAPS - 1) * self.c.heads * D::CHANNELS]),
            memory: Arc::new(vec![0.0; self.c.heads * D::KEY * D::VALUE]),
        }
    }

    pub(super) fn run(
        &self,
        b: &B,
        x: &[f32],
        n: usize,
        eps: f32,
        state: &mut DeltaProductState,
    ) -> Result<Vec<f32>, EngineError> {
        use DeltaProductConfig as D;
        let kernels: &CPUKernels = b.host_kernels();
        let input: B::Tensor = b.tensor(x)?;
        let [q, k, v, gate, alpha, beta] =
            Linear::project_many(b, &input, n, [&self.q, &self.k, &self.v, &self.gate, &self.alpha, &self.beta])?;
        let heads: usize = self.c.heads;
        let channels: usize = heads * D::CHANNELS;
        let q_width: usize = heads * D::KEY;
        let k_width: usize = q_width * D::UPDATES;
        let v_width: usize = heads * D::VALUE * D::UPDATES;
        let mut history: Vec<f32> = Vec::with_capacity(state.history.len() + n * channels);
        history.extend_from_slice(&state.history);
        for ((q, k), v) in q.chunks_exact(q_width).zip(k.chunks_exact(k_width)).zip(v.chunks_exact(v_width)) {
            history.extend_from_slice(q);
            history.extend_from_slice(k);
            history.extend_from_slice(v);
        }
        let mut convolved: Vec<f32> = vec![0.0; n * channels];
        kernels.install(|| {
            convolved.par_chunks_mut(channels).enumerate().for_each(|(t, row)| {
                let window: &[f32] = &history[t * channels..(t + D::TAPS) * channels];
                for (tap, weights) in window.chunks_exact(channels).zip(self.convolution.chunks_exact(channels)) {
                    for ((out, &x), &w) in row.iter_mut().zip(tap).zip(weights) {
                        *out += x * w;
                    }
                }
                for value in row.iter_mut() {
                    *value = Ops::silu(*value);
                }
                for head in row[..q_width + k_width].as_chunks_mut::<{ D::KEY }>().0 {
                    Ops::l2_normalize(head, 1.0e-6);
                }
            })
        });
        Arc::make_mut(&mut state.history).copy_from_slice(&history[n * channels..]);

        let mut outputs: Vec<f32> = vec![0.0; n * heads * D::VALUE];
        kernels.install(|| {
            Arc::make_mut(&mut state.memory)
                .par_chunks_mut(D::KEY * D::VALUE)
                .zip(outputs.par_chunks_mut(n * D::VALUE))
                .enumerate()
                .for_each(|(h, (memory, output))| {
                    for (t, out) in output.as_chunks_mut::<{ D::VALUE }>().0.iter_mut().enumerate() {
                        let row: &[f32] = &convolved[t * channels..(t + 1) * channels];
                        let log_decay: f32 = self.a[h] * Ops::softplus(alpha[t * heads + h] + self.bias[h]);
                        let decay: f32 = self.c.decay_min.map_or(log_decay, |min| log_decay.clamp(min, 0.0)).exp();
                        for value in memory.iter_mut() {
                            *value *= decay;
                        }
                        for p in 0..D::UPDATES {
                            let head: usize = p * heads + h;
                            let k: usize = q_width + head * D::KEY;
                            let v: usize = q_width + k_width + head * D::VALUE;
                            let strength: f32 = Ops::sigmoid(beta[t * heads * D::UPDATES + head]);
                            Self::update(memory, &row[k..k + D::KEY], &row[v..v + D::VALUE], strength);
                        }
                        let query: &[f32] = &row[h * D::KEY..(h + 1) * D::KEY];
                        for (&q, s) in query.iter().zip(memory.as_chunks::<{ D::VALUE }>().0) {
                            Ops::axpy(out, q / (D::KEY as f32).sqrt(), s);
                        }

                        // Mamba2 normalizes after multiplication by the SiLU gate.
                        let at: usize = (t * heads + h) * D::VALUE;
                        for (value, &z) in out.iter_mut().zip(&gate[at..at + D::VALUE]) {
                            *value *= Ops::silu(z);
                        }
                        Ops::rms_norm_in_place(out, &self.norm[h * D::VALUE..(h + 1) * D::VALUE], eps);
                    }
                });
        });

        let mut output: Vec<f32> = vec![0.0; outputs.len()];
        let inner: usize = heads * D::VALUE;
        for (h, values) in outputs.chunks_exact(n * D::VALUE).enumerate() {
            for (row, out) in values.as_chunks::<{ D::VALUE }>().0.iter().zip(output.chunks_exact_mut(inner)) {
                out[h * D::VALUE..(h + 1) * D::VALUE].copy_from_slice(row);
            }
        }
        self.out.project(b, &output, n)
    }

    fn update(memory: &mut [f32], key: &[f32], value: &[f32], strength: f32) {
        use DeltaProductConfig as D;
        let mut delta: [f32; D::VALUE] = [0.0; D::VALUE];
        for (&k, state) in key.iter().zip(memory.as_chunks::<{ D::VALUE }>().0) {
            Ops::axpy(&mut delta, k, state);
        }
        for (d, &v) in delta.iter_mut().zip(value) {
            *d = (v - *d) * strength;
        }
        for (&k, state) in key.iter().zip(memory.as_chunks_mut::<{ D::VALUE }>().0) {
            Ops::axpy(state, k, &delta);
        }
    }
}
