//! Mixtures of experts: routing tokens to experts, and the experts' weights.
//!
//! Tokens are routed on the host where it has to know which weights are read, to
//! place the work: the input is one row of logits per token (a few hundred
//! values). Else the device routes them itself, by the same rule.

use ertlm_device::ExpertGate;

use crate::error::ComputeError;
use crate::matrix::Matrix;
use crate::operands::Gating;
use crate::ops::Ops;
use crate::workers::Workers;

/// The weights of one expert (see [`ExpertGate`]).
#[derive(Clone)]
pub struct ExpertMatrices {
    /// `None` for experts that have none.
    pub gate: Option<Matrix>,
    pub up: Matrix,
    pub down: Matrix,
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
    /// Whether the bias is added to the logits, by which the experts are then
    /// chosen.
    pub bias_on_logits: bool,
    /// What the experts do.
    pub gate: ExpertGate,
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
    /// The gate, up and down matrices: `up` in the place of a gate that does
    /// not exist.
    pub fn parts(&self) -> [&Matrix; 3] {
        [self.gate.as_ref().unwrap_or(&self.up), &self.up, &self.down]
    }

    /// Those of [`ExpertMatrices::parts`] that exist, with their places there.
    pub fn distinct(&self) -> impl Iterator<Item = (usize, &Matrix)> {
        self.parts().into_iter().enumerate().skip(usize::from(self.gate.is_none()))
    }

    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        self.distinct().map(|(_, m)| m)
    }

    /// Bytes of the matrices.
    pub fn bytes(&self) -> usize {
        self.matrices().map(|m| m.bytes().len()).sum()
    }
}

impl Routing {
    /// Check the sizes against each other, and that the values are numbers.
    pub fn validate(&self) -> Result<(), ComputeError> {
        if self.experts == 0 || self.top_k == 0 || self.top_k > self.experts {
            return Err(ComputeError::Invalid(format!("{} of {} experts per token", self.top_k, self.experts)));
        }
        if let Some(bias) = &self.bias
            && bias.len() != self.experts
        {
            return Err(ComputeError::Invalid(format!("{} expert biases for {} experts", bias.len(), self.experts)));
        }
        let limit = match self.gate {
            ExpertGate::SwiGLU { limit } => limit,
            ExpertGate::ClampedSquare => None,
        };
        let bias = self.bias.iter().flatten().copied();
        if !bias.chain(limit).chain(self.normalize_epsilon).chain([self.scale]).all(f32::is_finite) {
            return Err(ComputeError::Invalid("an expert bias, limit or scale that is not finite".into()));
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
        let given: &[f32] = if self.bias_on_logits { logits } else { &scores };
        let biased: Option<Vec<f32>> =
            self.bias.as_ref().map(|bias| given.iter().zip(bias).map(|(s, b)| s + b).collect());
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
    /// experts (`n` rows of `top_k`, each below `experts`).
    pub fn routes(
        &self,
        workers: &Workers,
        logits: &[f32],
        n: usize,
        fixed: Option<&[usize]>,
    ) -> Result<Vec<Route>, ComputeError> {
        self.validate()?;
        if n.checked_mul(self.experts) != Some(logits.len()) {
            return Err(ComputeError::Invalid("router logits size".into()));
        }
        if let Some(f) = fixed
            && (n.checked_mul(self.top_k) != Some(f.len()) || f.iter().any(|e| *e >= self.experts))
        {
            return Err(ComputeError::Invalid("fixed expert choice".into()));
        }
        let route = |t: usize| -> Route {
            let row: &[f32] = &logits[t * self.experts..(t + 1) * self.experts];
            match fixed {
                None => self.route(row),
                Some(f) => self.fixed_route(row, &f[t * self.top_k..(t + 1) * self.top_k]),
            }
        };
        if n < Routing::PARALLEL_TOKENS {
            return Ok((0..n).map(route).collect());
        }
        let mut routes = vec![Route::new(); n];
        let parts = routes.chunks_mut(Routing::PARALLEL_TOKENS).enumerate();
        workers.each(parts, |(part, routes)| {
            for (i, own) in routes.iter_mut().enumerate() {
                *own = route(part * Routing::PARALLEL_TOKENS + i);
            }
        });
        Ok(routes)
    }

    /// Tokens that a thread routes at once: a token takes a few microseconds (a
    /// sort of its experts' scores), and 8192 tokens of 256 experts took 26 ms on
    /// one core.
    const PARALLEL_TOKENS: usize = 128;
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
        let workers = Workers::new(Some(2));
        let mut rule = Routing {
            experts: 2,
            top_k: 1,
            gating: Gating::Softmax,
            normalize: true,
            normalize_epsilon: None,
            scale: 1.0,
            bias: None,
            bias_on_logits: false,
            gate: ExpertGate::SwiGLU { limit: None },
        };
        assert!(rule.routes(&workers, &[], usize::MAX / 2 + 1, None).is_err());
        assert!(rule.routes(&workers, &[0.0; 2], 1, Some(&[2])).is_err());
        assert!(rule.routes(&workers, &[0.0; 2], 1, Some(&[])).is_err());
        assert!(rule.routes(&workers, &[], 0, None).unwrap().is_empty());
        // A bias that is no number would choose experts by chance.
        for bad in [f32::NAN, f32::INFINITY] {
            rule.bias = Some(vec![0.0, bad]);
            assert!(rule.validate().is_err());
            (rule.bias, rule.scale) = (None, bad);
            assert!(rule.validate().is_err());
            (rule.scale, rule.gate) = (1.0, ExpertGate::SwiGLU { limit: Some(bad) });
            assert!(rule.validate().is_err());
            rule.gate = ExpertGate::SwiGLU { limit: None };
            assert!(rule.validate().is_ok());
        }
        rule.top_k = 0;
        assert!(rule.routes(&workers, &[0.0; 2], 1, None).is_err());
        rule.experts = 0;
        assert!(rule.routes(&workers, &[], 1, None).is_err());
    }
}
