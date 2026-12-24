use std::sync::Arc;

use ertlm_quant::Dot;
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

use super::{Config, Linear};
use crate::backend::Backend;
use crate::errors::EngineError;
use crate::kernels::{CPUKernels, Ops};
use crate::weights::Weights;

#[derive(Clone, Copy)]
pub(super) struct AttentionConfig {
    heads: usize,
    dim: usize,
    index_heads: usize,
    index_dim: usize,
    top_k: usize,
    eps: f32,
}

pub(super) struct Attention<B: Backend> {
    c: AttentionConfig,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    out: Linear<B>,
    index_q: Linear<B>,
    index_k: Linear<B>,
    index_weights: Linear<B>,
    query_norm: LayerNorm,
    key_norm: LayerNorm,
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Clone, Default)]
pub(super) struct AttentionState {
    pages: Vec<Arc<Vec<f16>>>,
    length: usize,
}

impl AttentionConfig {
    const MAX_DIM: usize = 512;

    pub(super) fn load(w: &Weights) -> Result<AttentionConfig, EngineError> {
        let heads: usize = Config::dimension(w, "attention.head_count", 128)?;
        let dim: usize = Config::dimension(w, "attention.key_length", Self::MAX_DIM)?;
        let index_heads: usize = Config::dimension(w, "attention.indexer.head_count", 64)?;
        let index_dim: usize = Config::dimension(w, "attention.indexer.key_length", Self::MAX_DIM)?;
        let top_k: usize = Config::dimension(w, "attention.indexer.top_k", 1_048_576)?;
        let eps: f32 = Config::positive_float(w, "attention.layer_norm_epsilon")?;
        if w.usize("attention.value_length")? != dim {
            return Err(EngineError::Unsupported(
                "NemoChonk attention requires equal key and value head dimensions".into(),
            ));
        }
        Ok(AttentionConfig { heads, dim, index_heads, index_dim, top_k, eps })
    }

    fn record_width(self) -> usize {
        self.index_dim + 2 * self.dim
    }
}

impl LayerNorm {
    fn load(w: &Weights, path: &str, width: usize) -> Result<LayerNorm, EngineError> {
        Ok(LayerNorm {
            weight: w.vector(&format!("{path}.weight"), &[width])?,
            bias: w.vector(&format!("{path}.bias"), &[width])?,
        })
    }

    fn run(&self, x: &mut [f32], eps: f32) {
        for row in x.chunks_exact_mut(self.weight.len()) {
            let n: f64 = row.len() as f64;
            let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let variance: f64 = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
            let scale: f32 = (variance + f64::from(eps)).sqrt().recip() as f32;
            for ((value, &w), &b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *value = (*value - mean as f32) * scale * w + b;
            }
        }
    }
}

impl AttentionState {
    const PAGE: usize = 256;

    fn extend(&mut self, keys: &[f32], values: &[f32], index: &[f32], c: AttentionConfig) {
        for ((k, v), i) in keys.chunks_exact(c.dim).zip(values.chunks_exact(c.dim)).zip(index.chunks_exact(c.index_dim))
        {
            if self.length.is_multiple_of(Self::PAGE) {
                self.pages.push(Arc::new(Vec::with_capacity(Self::PAGE * c.record_width())));
            }
            let page: &mut Vec<f16> = Arc::make_mut(&mut self.pages[self.length / Self::PAGE]);
            let at: usize = page.len();
            page.resize(at + c.record_width(), f16::ZERO);
            page[at..at + c.index_dim].convert_from_f32_slice(i);
            page[at + c.index_dim..at + c.index_dim + c.dim].convert_from_f32_slice(k);
            page[at + c.index_dim + c.dim..].convert_from_f32_slice(v);
            self.length += 1;
        }
    }

    fn row(&self, position: usize, c: AttentionConfig) -> &[f16] {
        let width: usize = c.record_width();
        let offset: usize = (position % Self::PAGE) * width;
        &self.pages[position / Self::PAGE][offset..offset + width]
    }
}

impl<B: Backend> Attention<B> {
    pub(super) fn load(
        w: &Weights,
        b: &B,
        path: &str,
        h: usize,
        c: AttentionConfig,
    ) -> Result<Attention<B>, EngineError> {
        let q: usize = c.heads * c.dim;
        Ok(Attention {
            c,
            q: Linear::load(w, b, &format!("{path}.attn_q.weight"), h, q)?,
            k: Linear::load(w, b, &format!("{path}.attn_k.weight"), h, c.dim)?,
            v: Linear::load(w, b, &format!("{path}.attn_v.weight"), h, c.dim)?,
            out: Linear::load(w, b, &format!("{path}.attn_output.weight"), q, h)?,
            index_q: Linear::load(w, b, &format!("{path}.indexer.attn_q_b.weight"), h, c.index_dim * c.index_heads)?,
            index_k: Linear::load(w, b, &format!("{path}.indexer.attn_k.weight"), h, c.index_dim)?,
            index_weights: Linear::load(w, b, &format!("{path}.indexer.proj.weight"), h, c.index_heads)?,
            query_norm: LayerNorm::load(w, &format!("{path}.indexer.q_norm"), h)?,
            key_norm: LayerNorm::load(w, &format!("{path}.indexer.k_norm"), c.index_dim)?,
        })
    }

    pub(super) fn run(
        &self,
        b: &B,
        x: &[f32],
        n: usize,
        start: usize,
        state: &mut AttentionState,
    ) -> Result<Vec<f32>, EngineError> {
        if state.length != start {
            return Err(EngineError::Invalid("NemoChonk attention cache is out of step".into()));
        }
        let c: AttentionConfig = self.c;
        let kernels: &CPUKernels = b.host_kernels();
        let input: B::Tensor = b.tensor(x)?;
        let [queries, keys, values, mut index_keys] =
            Linear::project_many(b, &input, n, [&self.q, &self.k, &self.v, &self.index_k])?;
        self.key_norm.run(&mut index_keys, c.eps);
        state.extend(&keys, &values, &index_keys, c);

        let prefix: usize = c.top_k.saturating_sub(start).min(n);
        let selection: Vec<Vec<usize>> = if prefix < n {
            let targets: &[f32] = &x[prefix * self.query_norm.weight.len()..];
            let mut normalized: Vec<f32> = targets.to_vec();
            self.query_norm.run(&mut normalized, c.eps);
            let index_queries: Vec<f32> = self.index_q.project(b, &normalized, n - prefix)?;
            let index_weights: Vec<f32> = self.index_weights.project(b, targets, n - prefix)?;
            kernels.install(|| {
                index_queries
                    .par_chunks_exact(c.index_heads * c.index_dim)
                    .zip(index_weights.par_chunks_exact(c.index_heads))
                    .enumerate()
                    .map(|(t, (q, w))| Self::select(c, state, kernels.dot(), start + prefix + t + 1, q, w))
                    .collect()
            })
        } else {
            Vec::new()
        };

        let q_width: usize = c.heads * c.dim;
        let mut output: Vec<f32> = vec![0.0; n * q_width];
        kernels.install(|| {
            output.par_chunks_exact_mut(c.dim).zip(queries.par_chunks_exact(c.dim)).enumerate().for_each(
                |(head, (out, query))| {
                    let t: usize = head / c.heads;
                    if t < prefix {
                        Self::attend(c, state, kernels.dot(), query, 0..start + t + 1, out);
                    } else {
                        Self::attend(c, state, kernels.dot(), query, selection[t - prefix].iter().copied(), out);
                    }
                },
            )
        });
        self.out.project(b, &output, n)
    }

    fn select(
        c: AttentionConfig,
        state: &AttentionState,
        dot: &Dot,
        through: usize,
        q: &[f32],
        w: &[f32],
    ) -> Vec<usize> {
        let mut scores: Vec<(usize, f32)> = (0..through)
            .map(|p| {
                let key: &[f16] = &state.row(p, c)[..c.index_dim];
                let mut decoded: [f32; AttentionConfig::MAX_DIM] = [0.0; AttentionConfig::MAX_DIM];
                key.convert_to_f32_slice(&mut decoded[..c.index_dim]);
                // A common positive factor is immaterial for the choice.
                let score: f32 = q
                    .chunks_exact(c.index_dim)
                    .zip(w)
                    .map(|(head, &coeff)| coeff * dot.f32(head, &decoded[..c.index_dim]).max(0.0))
                    .sum();
                (p, score)
            })
            .collect();
        scores.select_nth_unstable_by(c.top_k - 1, |(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
        let mut positions: Vec<usize> = scores[..c.top_k].iter().map(|(position, _)| *position).collect();
        positions.sort_unstable();
        positions
    }

    fn attend(
        c: AttentionConfig,
        state: &AttentionState,
        dot: &Dot,
        q: &[f32],
        positions: impl Iterator<Item = usize> + Clone,
        out: &mut [f32],
    ) {
        let rows = positions.map(|p| state.row(p, c)[c.index_dim..].split_at(c.dim));
        Ops::attention_f16(dot, q, rows, None, out);
    }
}
