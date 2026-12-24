//! Mixtures of experts: routing tokens to experts, and the experts' weights.
//!
//! The routing is the same on every backend and runs on the host: its input
//! is one row of logits per token (a few hundred values), and its output
//! decides which weights are read, which the host has to know anyway to
//! place the work.

use rayon::prelude::*;

use crate::errors::EngineError;
use crate::kernels::Ops;
use crate::weights::{Matrix, Weights};

/// The weights of one SwiGLU expert: `down(silu(gate x) * up x)`.
#[derive(Clone)]
pub struct ExpertMatrices {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

/// How router logits become expert weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gating {
    /// A softmax over every expert (Qwen).
    Softmax,
    /// A sigmoid of each logit.
    Sigmoid,
    /// `sqrt(softplus(logit))` (DeepSeek V4).
    SqrtSoftplus,
}

/// The routing of a mixture-of-experts layer.
#[derive(Clone, Debug)]
pub struct Routing {
    pub experts: usize,
    /// Experts chosen per token.
    pub top_k: usize,
    pub gating: Gating,
    /// Divide the chosen experts' weights by their sum.
    pub normalize: bool,
    /// Added to the sum before dividing by it; `None` clamps the sum to at
    /// least 2^-14 instead (llama.cpp's choice when a model gives none).
    pub normalize_epsilon: Option<f32>,
    /// Multiplies the final weights.
    pub scale: f32,
    /// Added to the gated scores for the choice only (not to the weights).
    pub bias: Option<Vec<f32>>,
    /// The SwiGLU limit of the experts (see [`crate::backend::Backend::swiglu`]).
    pub swiglu_limit: Option<f32>,
}

/// The choice for one token: `(expert, weight)`, best first.
pub type Route = Vec<(usize, f32)>;

/// Tokens grouped by the expert they were routed to.
#[derive(Clone, Debug, Default)]
pub struct ExpertBatches {
    /// For each expert that was chosen at least once, in increasing order:
    /// the expert, and its `(token, slot)` pairs (`slot` is the rank of the
    /// expert in that token's route).
    pub batches: Vec<(usize, Vec<(usize, usize)>)>,
}

impl ExpertMatrices {
    /// The experts `0..count` of the merged tensors `<prefix>_{gate,up,down}_exps.weight`,
    /// which hold `count` matrices each (`[columns, rows, count]`).
    pub fn load(
        weights: &Weights,
        prefix: &str,
        hidden: usize,
        feed_forward: usize,
        count: usize,
    ) -> Result<Vec<ExpertMatrices>, EngineError> {
        if weights.has(&format!("{prefix}_gate_up_exps.weight")) {
            return Err(EngineError::Unsupported(format!("{prefix}_gate_up_exps.weight (merged expert gate and up)")));
        }
        let gate: Vec<Matrix> = weights.matrices(&format!("{prefix}_gate_exps.weight"), hidden, feed_forward, count)?;
        let up: Vec<Matrix> = weights.matrices(&format!("{prefix}_up_exps.weight"), hidden, feed_forward, count)?;
        let down: Vec<Matrix> = weights.matrices(&format!("{prefix}_down_exps.weight"), feed_forward, hidden, count)?;
        Ok(gate.into_iter().zip(up).zip(down).map(|((gate, up), down)| ExpertMatrices { gate, up, down }).collect())
    }

    /// Bytes of the three matrices.
    pub fn bytes(&self) -> usize {
        self.gate.bytes().len() + self.up.bytes().len() + self.down.bytes().len()
    }
}

impl Routing {
    /// Check the sizes against each other.
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.experts == 0 || self.top_k == 0 || self.top_k > self.experts {
            return Err(EngineError::Invalid(format!("{} of {} experts per token", self.top_k, self.experts)));
        }
        if let Some(bias) = &self.bias
            && bias.len() != self.experts
        {
            return Err(EngineError::Invalid(format!("{} expert biases for {} experts", bias.len(), self.experts)));
        }
        Ok(())
    }

    /// The gated scores of one token's logits.
    fn scores(&self, logits: &[f32]) -> Vec<f32> {
        let mut scores: Vec<f32> = logits.to_vec();
        match self.gating {
            Gating::Softmax => Ops::softmax(&mut scores),
            Gating::Sigmoid => scores.iter_mut().for_each(|v| *v = Ops::sigmoid(*v)),
            Gating::SqrtSoftplus => scores.iter_mut().for_each(|v| *v = Ops::softplus(*v).sqrt()),
        }
        scores
    }

    /// The route of one token from its row of logits.
    pub fn route(&self, logits: &[f32]) -> Route {
        assert_eq!(logits.len(), self.experts);
        let scores: Vec<f32> = self.scores(logits);
        let biased: Option<Vec<f32>> =
            self.bias.as_ref().map(|bias| scores.iter().zip(bias).map(|(s, b)| s + b).collect());
        let choice: &[f32] = biased.as_deref().unwrap_or(&scores);
        // Best first; equal scores in increasing expert order.
        let mut order: Vec<usize> = (0..self.experts).collect();
        order.select_nth_unstable_by(self.top_k - 1, |a, b| Routing::better(choice, *a, *b));
        order.truncate(self.top_k);
        order.sort_unstable_by(|a, b| Routing::better(choice, *a, *b));
        self.weigh(order.iter().map(|e| (*e, scores[*e])).collect())
    }

    /// The route of one token to given `experts`, weighted by its logits.
    pub fn fixed_route(&self, logits: &[f32], experts: &[usize]) -> Route {
        let route: Route = match self.gating {
            Gating::Softmax => {
                let scores: Vec<f32> = self.scores(logits);
                experts.iter().map(|e| (*e, scores[*e])).collect()
            }
            Gating::Sigmoid => experts.iter().map(|e| (*e, Ops::sigmoid(logits[*e]))).collect(),
            Gating::SqrtSoftplus => experts.iter().map(|e| (*e, Ops::softplus(logits[*e]).sqrt())).collect(),
        };
        self.weigh(route)
    }

    /// Normalize and scale the weights of a route.
    fn weigh(&self, mut route: Route) -> Route {
        if self.normalize {
            let sum: f32 = route.iter().map(|(_, w)| *w).sum();
            let sum: f32 = match self.normalize_epsilon {
                Some(eps) => sum + eps,
                None => sum.max(2f32.powi(-14)),
            };
            route.iter_mut().for_each(|(_, w)| *w /= sum);
        }
        if self.scale != 1.0 {
            route.iter_mut().for_each(|(_, w)| *w *= self.scale);
        }
        route
    }

    /// `a` before `b`: the higher score, then the lower index. NaN sorts last.
    fn better(choice: &[f32], a: usize, b: usize) -> std::cmp::Ordering {
        let (x, y) = (choice[a], choice[b]);
        match (x.is_nan(), y.is_nan()) {
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)),
        }
    }

    /// The routes of `n` tokens from `n` rows of logits, or to the `fixed`
    /// experts (`n` rows of `top_k`, each below `experts`). Tokens are
    /// routed in parallel (on the current rayon pool) from
    /// [`Routing::PARALLEL_TOKENS`] tokens; the result does not depend on it.
    pub fn routes(&self, logits: &[f32], n: usize, fixed: Option<&[usize]>) -> Result<Vec<Route>, EngineError> {
        self.validate()?;
        if n.checked_mul(self.experts) != Some(logits.len()) {
            return Err(EngineError::Invalid("router logits size".into()));
        }
        if let Some(f) = fixed
            && (n.checked_mul(self.top_k) != Some(f.len()) || f.iter().any(|e| *e >= self.experts))
        {
            return Err(EngineError::Invalid("fixed expert choice".into()));
        }
        let route = |t: usize| -> Route {
            let row: &[f32] = &logits[t * self.experts..(t + 1) * self.experts];
            match fixed {
                None => self.route(row),
                Some(f) => self.fixed_route(row, &f[t * self.top_k..(t + 1) * self.top_k]),
            }
        };
        if n >= Routing::PARALLEL_TOKENS {
            Ok((0..n).into_par_iter().map(route).collect())
        } else {
            Ok((0..n).map(route).collect())
        }
    }

    /// Tokens from which [`Routing::routes`] works in parallel: a token's
    /// route takes a few microseconds (a sort of its experts' scores), and
    /// 8192 tokens of 256 experts took 26 ms on one core.
    pub const PARALLEL_TOKENS: usize = 64;
}

impl ExpertBatches {
    /// Group the tokens of `routes` by expert.
    pub fn new(routes: &[Route], experts: usize) -> ExpertBatches {
        let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); experts];
        for (t, route) in routes.iter().enumerate() {
            for (slot, (e, _)) in route.iter().enumerate() {
                by_expert[*e].push((t, slot));
            }
        }
        ExpertBatches { batches: by_expert.into_iter().enumerate().filter(|(_, tokens)| !tokens.is_empty()).collect() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_reject_inconsistent_shapes_before_chunking() {
        let mut rule = Routing {
            experts: 2,
            top_k: 1,
            gating: Gating::Softmax,
            normalize: true,
            normalize_epsilon: None,
            scale: 1.0,
            bias: None,
            swiglu_limit: None,
        };
        assert!(rule.routes(&[], usize::MAX / 2 + 1, None).is_err());
        assert!(rule.routes(&[0.0; 2], 1, Some(&[2])).is_err());
        assert!(rule.routes(&[0.0; 2], 1, Some(&[])).is_err());
        assert!(rule.routes(&[], 0, None).unwrap().is_empty());
        rule.top_k = 0;
        assert!(rule.routes(&[0.0; 2], 1, None).is_err());
        rule.experts = 0;
        assert!(rule.routes(&[], 1, None).is_err());
    }
}
