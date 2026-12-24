use rayon::prelude::*;

use super::{Config, DenseBlock, Linear, StreamRead};
use crate::backend::Backend;
use crate::errors::EngineError;
use crate::kernels::{CPUKernels, Ops};
use crate::moe::{ExpertBatches, Gating, Route, Routing};
use crate::weights::{Matrix, Weights};

pub(super) struct ShortcutConfig {
    latent: usize,
    experts: usize,
    top_k: usize,
    scale: f32,
    normalize: bool,
    bias_space: BiasSpace,
}

#[derive(Clone, Copy)]
enum BiasSpace {
    Score,
    Logit,
}

pub(super) struct Shortcut<B: Backend> {
    pub(super) read: StreamRead,
    router: Linear<B>,
    latent_down: Linear<B>,
    latent_up: Linear<B>,
    norm: Vec<f32>,
    shared: DenseBlock<B>,
    experts: Vec<(Matrix, Matrix)>,
    routing: Routing,
    logit_bias: Option<Vec<f32>>,
}

impl ShortcutConfig {
    pub(super) fn load(w: &Weights) -> Result<ShortcutConfig, EngineError> {
        let experts: usize = Config::dimension(w, "expert_count", 2048)?;
        let top_k: usize = Config::dimension(w, "expert_used_count", experts)?;
        let latent: usize = Config::dimension(w, "moe_latent_size", 16_384)?;
        let scale: f32 = Config::positive_float(w, "expert_weights_scale")?;
        let normalize: bool = w
            .get("expert_weights_norm")
            .and_then(|value| value.as_bool())
            .ok_or_else(|| EngineError::Invalid("missing or non-boolean nemochonk.expert_weights_norm".into()))?;
        let bias_space: BiasSpace = match w.get("router_bias_space").and_then(|value| value.as_str()) {
            Some("score") => BiasSpace::Score,
            Some("logit") => BiasSpace::Logit,
            _ => return Err(EngineError::Unsupported("NemoChonk router bias space must be score or logit".into())),
        };
        if w.usize("expert_shared_count")? != 1 || w.usize("expert_gating_func")? != 2 {
            return Err(EngineError::Unsupported("NemoChonk requires sigmoid routing and one shared expert".into()));
        }
        Ok(ShortcutConfig { experts, top_k, latent, scale, normalize, bias_space })
    }
}

impl<B: Backend> Shortcut<B> {
    pub(super) fn load(
        w: &Weights,
        b: &B,
        path: &str,
        h: usize,
        width: usize,
        c: &ShortcutConfig,
    ) -> Result<Shortcut<B>, EngineError> {
        let up: Vec<Matrix> = w.matrices(&format!("{path}.ffn_up_exps.weight"), c.latent, width, c.experts)?;
        let down: Vec<Matrix> = w.matrices(&format!("{path}.ffn_down_exps.weight"), width, c.latent, c.experts)?;
        let bias: Vec<f32> = w.vector(&format!("{path}.exp_probs_b.bias"), &[c.experts])?;
        let (score_bias, logit_bias) = match c.bias_space {
            BiasSpace::Score => (Some(bias), None),
            BiasSpace::Logit => (None, Some(bias)),
        };
        let routing: Routing = Routing {
            experts: c.experts,
            top_k: c.top_k,
            gating: Gating::Sigmoid,
            normalize: c.normalize,
            normalize_epsilon: None,
            scale: c.scale,
            bias: score_bias,
            swiglu_limit: None,
        };
        Ok(Shortcut {
            read: StreamRead::load(
                w,
                &format!("{path}.hc_moe_read.weight"),
                &format!("{path}.ffn_pre_exp_norm.weight"),
                h,
            )?,
            router: Linear::load(w, b, &format!("{path}.ffn_gate_inp.weight"), h, c.experts)?,
            latent_down: Linear::load(w, b, &format!("{path}.ffn_latent_down.weight"), h, c.latent)?,
            latent_up: Linear::load(w, b, &format!("{path}.ffn_latent_up.weight"), c.latent, h)?,
            norm: w.vector(&format!("{path}.ffn_routed_norm.weight"), &[c.latent])?,
            shared: DenseBlock::load(w, b, path, "_shexp", h, width)?,
            experts: up.into_iter().zip(down).collect(),
            routing,
            logit_bias,
        })
    }

    pub(super) fn run(
        &self,
        b: &B,
        input: &[f32],
        shortcut: &[f32],
        n: usize,
        eps: f32,
    ) -> Result<Vec<f32>, EngineError> {
        let projected: B::Tensor = b.tensor(shortcut)?;
        let [logits, latent] = Linear::project_many(b, &projected, n, [&self.router, &self.latent_down])?;
        let kernels: &CPUKernels = b.host_kernels();
        let routes: Vec<Route> = kernels.install(|| {
            if let Some(bias) = &self.logit_bias {
                Ok(logits.par_chunks_exact(bias.len()).map(|row| Self::logit_route(&self.routing, row, bias)).collect())
            } else {
                self.routing.routes(&logits, n, None)
            }
        })?;
        let width: usize = self.norm.len();
        let batches: ExpertBatches = ExpertBatches::new(&routes, self.experts.len());
        let results: Vec<Vec<f32>> = kernels.install(|| {
            batches
                .batches
                .par_iter()
                .map(|(expert, tokens)| {
                    let (up, down) = &self.experts[*expert];
                    let n: usize = tokens.len();
                    let mut gathered: Vec<f32> = Vec::with_capacity(n * width);
                    for &(token, _) in tokens {
                        gathered.extend_from_slice(&latent[token * width..(token + 1) * width]);
                    }
                    let mut intermediate: Vec<f32> = vec![0.0; n * up.rows];
                    kernels.matmul(up, &gathered, n, &mut intermediate);
                    DenseBlock::<B>::activate(&mut intermediate);
                    let mut result: Vec<f32> = vec![0.0; n * width];
                    kernels.matmul(down, &intermediate, n, &mut result);
                    result
                })
                .collect()
        });

        let k: usize = self.routing.top_k;
        let mut by_slot: Vec<&[f32]> = vec![&[]; n * k];
        for ((_, tokens), result) in batches.batches.iter().zip(&results) {
            for (&(token, rank), values) in tokens.iter().zip(result.chunks_exact(width)) {
                by_slot[token * k + rank] = values;
            }
        }
        let mut combined: Vec<f32> = vec![0.0; n * width];
        kernels.install(|| {
            combined.par_chunks_exact_mut(width).zip(&routes).enumerate().for_each(|(token, (out, route))| {
                for (rank, &(_, weight)) in route.iter().enumerate() {
                    Ops::axpy(out, weight, by_slot[token * k + rank]);
                }
                Ops::rms_norm_in_place(out, &self.norm, eps);
            })
        });
        let mut routed: Vec<f32> = self.latent_up.project(b, &combined, n)?;
        let shared: Vec<f32> = self.shared.run(b, input, n)?;
        Ops::axpy(&mut routed, 1.0, &shared);
        Ok(routed)
    }

    fn logit_route(routing: &Routing, logits: &[f32], bias: &[f32]) -> Route {
        let mut choices: Vec<(usize, f32)> =
            logits.iter().zip(bias).enumerate().map(|(expert, (logit, bias))| (expert, logit + bias)).collect();
        let order = |(a, x): &(usize, f32), (b, y): &(usize, f32)| {
            let x: f32 = if x.is_nan() { f32::NEG_INFINITY } else { *x };
            let y: f32 = if y.is_nan() { f32::NEG_INFINITY } else { *y };
            y.total_cmp(&x).then(a.cmp(b))
        };
        choices.select_nth_unstable_by(routing.top_k - 1, order);
        choices.truncate(routing.top_k);
        choices.sort_unstable_by(order);
        let experts: Vec<usize> = choices.into_iter().map(|(expert, _)| expert).collect();
        routing.fixed_route(logits, &experts)
    }
}
