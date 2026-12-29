//! Manifold-constrained hyper-connections (DeepSeek V4's mHC).
//!
//! The residual is `streams` copies of the hidden state. Before a block, a
//! projection of the RMS-normalized streams gives per token `(2 + s) * s`
//! numbers (`s` streams): `pre` (how much of each stream the block reads),
//! `post` (how much of the block's output each stream receives) and `comb`
//! (an `s x s` mixing of the streams, made doubly stochastic by Sinkhorn
//! iterations):
//!
//! ```text
//! pre[i]         = sigmoid(m[i] * scale[0] + base[i]) + eps
//! post[i]        = 2 * sigmoid(m[s + i] * scale[1] + base[s + i])
//! comb[dst, src] = sinkhorn(m[2s + dst + s * src] * scale[2] + base[2s + dst + s * src])
//! block input    = sum_i pre[i] * stream[i]
//! new stream[dst] = post[dst] * output + sum_src comb[dst, src] * stream[src]
//! ```
//!
//! The Sinkhorn normalisation follows the reference: a softmax over `dst`
//! for each `src`, `+ eps`, the columns (sum over `src`) normalized, then
//! `iterations - 1` times the rows (sum over `dst`) and the columns again,
//! each sum `+ eps`. The model's head uses `pre` alone, with one scale.
//!
//! These are a few numbers per token: they are computed on the host from the
//! projection, and the backends only apply them ([`ertlm_compute::Backend::stream_mix`],
//! [`ertlm_compute::Backend::stream_post`]).

use ertlm_compute::Ops;

use crate::errors::EngineError;

/// The parameters of one hyper-connection.
#[derive(Clone, Debug)]
pub struct Manifold {
    pub streams: usize,
    pub iterations: usize,
    pub eps: f32,
    /// `pre`, `post`, `comb` (the head has only `pre`).
    pub scale: Vec<f32>,
    pub base: Vec<f32>,
}

/// The weights of one token's hyper-connection.
#[derive(Clone, Debug, PartialEq)]
pub struct ManifoldWeights {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    /// `comb[dst * streams + src]`.
    pub comb: Vec<f32>,
}

impl Manifold {
    /// Projections per token: `(2 + s) * s`, or `s` for the head.
    pub fn mixes(&self) -> usize {
        if self.is_head() { self.streams } else { (2 + self.streams) * self.streams }
    }

    pub fn is_head(&self) -> bool {
        self.scale.len() == 1
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        let s: usize = self.streams;
        if !self.scale.iter().chain(&self.base).chain([&self.eps]).all(|v| v.is_finite()) {
            return Err(EngineError::Invalid("a hyper-connection with values that are not finite".into()));
        }
        let shapes_ok: bool = match self.scale.len() {
            1 => self.base.len() == s,
            3 => self.base.len() == (2 + s) * s && self.iterations >= 1,
            _ => false,
        };
        if s == 0 || !shapes_ok {
            return Err(EngineError::Invalid(format!(
                "hyper-connection of {s} streams with {} scales and {} biases",
                self.scale.len(),
                self.base.len()
            )));
        }
        Ok(())
    }

    /// The weights from one token's projection (`self.mixes()` values).
    pub fn weights(&self, m: &[f32]) -> ManifoldWeights {
        let s: usize = self.streams;
        assert_eq!(m.len(), self.mixes());
        let pre: Vec<f32> = (0..s).map(|i| Ops::sigmoid(m[i] * self.scale[0] + self.base[i]) + self.eps).collect();
        if self.is_head() {
            return ManifoldWeights { pre, post: Vec::new(), comb: Vec::new() };
        }
        let post: Vec<f32> = (0..s).map(|i| 2.0 * Ops::sigmoid(m[s + i] * self.scale[1] + self.base[s + i])).collect();
        // c[src][dst] while normalizing, the layout of the reference's [dst, src] tensor.
        let mut c: Vec<f32> = (0..s * s).map(|k| m[2 * s + k] * self.scale[2] + self.base[2 * s + k]).collect();
        for row in c.chunks_exact_mut(s) {
            Ops::softmax(row);
            row.iter_mut().for_each(|v| *v += self.eps);
        }
        let columns = |c: &mut Vec<f32>| {
            for dst in 0..s {
                let sum: f32 = (0..s).map(|src| c[src * s + dst]).sum::<f32>() + self.eps;
                (0..s).for_each(|src| c[src * s + dst] /= sum);
            }
        };
        let rows = |c: &mut Vec<f32>| {
            for row in c.chunks_exact_mut(s) {
                let sum: f32 = row.iter().sum::<f32>() + self.eps;
                row.iter_mut().for_each(|v| *v /= sum);
            }
        };
        columns(&mut c);
        for _ in 1..self.iterations {
            rows(&mut c);
            columns(&mut c);
        }
        let comb: Vec<f32> = (0..s * s).map(|k| c[(k % s) * s + k / s]).collect();
        ManifoldWeights { pre, post, comb }
    }

    /// The weights of `n` tokens as three tensors' values: `pre` (`n x s`),
    /// `post` (`n x s`) and `comb` (`n x s x s`, `dst` major).
    pub fn all_weights(&self, mixes: &[f32], n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (mut pre, mut post, mut comb) = (Vec::new(), Vec::new(), Vec::new());
        for m in mixes.chunks_exact(self.mixes()).take(n) {
            let w: ManifoldWeights = self.weights(m);
            pre.extend(w.pre);
            post.extend(w.post);
            comb.extend(w.comb);
        }
        (pre, post, comb)
    }
}
