use ertlm_compute::operands::DeltaNetInput;
use ertlm_compute::{Backend, DeltaNetShape, GateActivation, RecurrentState, Tensor};

use super::{Config, Linear};
use crate::errors::EngineError;
use crate::weights::Weights;

#[derive(Clone, Copy)]
pub(super) struct DeltaProductConfig {
    heads: usize,
    decay_min: Option<f32>,
}

pub(super) struct DeltaProduct {
    pub(super) shape: DeltaNetShape,
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    alpha: Linear,
    beta: Linear,
    out: Linear,
    convolution: Tensor,
    a: Tensor,
    bias: Tensor,
    norm: Tensor,
}

impl DeltaProductConfig {
    const KEY: usize = 128;
    const VALUE: usize = 64;
    const TAPS: usize = 4;
    const UPDATES: usize = 3;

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

    pub(super) fn shape(self, eps: f32) -> DeltaNetShape {
        DeltaNetShape {
            key_heads: self.heads,
            value_heads: self.heads,
            key_dim: Self::KEY,
            value_dim: Self::VALUE,
            conv_kernel: Self::TAPS,
            updates: Self::UPDATES,
            decay_min: self.decay_min,
            eps,
            gate: GateActivation::SiLUFirst,
        }
    }
}

impl DeltaProduct {
    pub(super) fn load(
        w: &Weights,
        b: &Backend,
        path: &str,
        h: usize,
        shape: DeltaNetShape,
    ) -> Result<DeltaProduct, EngineError> {
        use DeltaProductConfig as D;
        let heads: usize = shape.value_heads;
        let q_width: usize = heads * D::KEY;
        let value_width: usize = heads * D::VALUE;
        let channels: usize = shape.channels();
        let raw: Vec<f32> = w.vector(&format!("{path}.ssm_conv1d.weight"), &[D::TAPS, channels])?;
        let convolution: Vec<f32> =
            (0..D::TAPS).flat_map(|tap| raw.as_chunks::<{ D::TAPS }>().0.iter().map(move |row| row[tap])).collect();
        Ok(DeltaProduct {
            shape,
            q: Linear::load(w, b, &format!("{path}.attn_q.weight"), h, q_width)?,
            k: Linear::load(w, b, &format!("{path}.attn_k.weight"), h, q_width * D::UPDATES)?,
            v: Linear::load(w, b, &format!("{path}.attn_v.weight"), h, value_width * D::UPDATES)?,
            gate: Linear::load(w, b, &format!("{path}.attn_gate.weight"), h, value_width)?,
            alpha: Linear::load(w, b, &format!("{path}.ssm_alpha.weight"), h, heads)?,
            beta: Linear::load(w, b, &format!("{path}.ssm_beta.weight"), h, heads * D::UPDATES)?,
            out: Linear::load(w, b, &format!("{path}.attn_output.weight"), value_width, h)?,
            convolution: b.tensor(&convolution)?,
            a: b.tensor(&w.vector(&format!("{path}.ssm_a.weight"), &[heads])?)?,
            bias: b.tensor(&w.vector(&format!("{path}.ssm_dt.bias"), &[heads])?)?,
            norm: b.tensor(&w.vector(&format!("{path}.ssm_norm.weight"), &[value_width])?)?,
        })
    }

    pub(super) fn run(
        &self,
        b: &Backend,
        x: &Tensor,
        n: usize,
        state: &mut RecurrentState,
    ) -> Result<Tensor, EngineError> {
        let [q, k, v, z, alpha, beta] =
            Linear::project_many(b, x, n, [&self.q, &self.k, &self.v, &self.gate, &self.alpha, &self.beta])?;
        let channels: usize = self.shape.channels();
        let mut qkv: Tensor = b.output(n * channels)?;
        let mut at: usize = 0;
        for (part, width) in [(&q, self.q.rows), (&k, self.k.rows), (&v, self.v.rows)] {
            b.copy_columns(part, width, 0, &mut qkv, channels, at, n, width)?;
            at += width;
        }
        let mut output: Tensor = b.output(z.len())?;
        let input = DeltaNetInput {
            n,
            shape: self.shape,
            qkv: &qkv,
            z: &z,
            alpha: &alpha,
            beta: &beta,
            conv: &self.convolution,
            a: &self.a,
            dt_bias: &self.bias,
            norm: &self.norm,
        };
        b.delta_net(input, state, &mut output)?;
        self.out.project(b, &output, n)
    }
}
