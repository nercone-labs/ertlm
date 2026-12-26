use ertlm_compute::{Backend, ExpertGate, ExpertMatrices, Experts, Gating, Matrix, Routing, Tensor};

use super::{Config, DenseBlock, Linear, StreamRead};
use crate::errors::EngineError;
use crate::weights::Weights;

pub(super) struct ShortcutConfig {
    latent: usize,
    experts: usize,
    top_k: usize,
    scale: f32,
    normalize: bool,
    bias_on_logits: bool,
}

pub(super) struct Shortcut {
    pub(super) read: StreamRead,
    router: Linear,
    latent_down: Linear,
    latent_up: Linear,
    norm: Tensor,
    shared: DenseBlock,
    /// Of the weights that [`Shortcut::load`] returns, once all layers' are placed.
    pub(super) experts: Option<Experts>,
    routing: Routing,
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
        let bias_on_logits: bool = match w.get("router_bias_space").and_then(|value| value.as_str()) {
            Some("score") => false,
            Some("logit") => true,
            _ => return Err(EngineError::Unsupported("NemoChonk router bias space must be score or logit".into())),
        };
        if w.usize("expert_shared_count")? != 1 || w.usize("expert_gating_func")? != 2 {
            return Err(EngineError::Unsupported("NemoChonk requires sigmoid routing and one shared expert".into()));
        }
        Ok(ShortcutConfig { experts, top_k, latent, scale, normalize, bias_on_logits })
    }
}

impl Shortcut {
    pub(super) fn load(
        w: &Weights,
        b: &Backend,
        path: &str,
        h: usize,
        width: usize,
        c: &ShortcutConfig,
    ) -> Result<(Shortcut, Vec<ExpertMatrices>), EngineError> {
        let up: Vec<Matrix> = w.matrices(&format!("{path}.ffn_up_exps.weight"), c.latent, width, c.experts)?;
        let down: Vec<Matrix> = w.matrices(&format!("{path}.ffn_down_exps.weight"), width, c.latent, c.experts)?;
        let bias: Vec<f32> = w.vector(&format!("{path}.exp_probs_b.bias"), &[c.experts])?;
        let routing: Routing = Routing {
            experts: c.experts,
            top_k: c.top_k,
            gating: Gating::Sigmoid,
            normalize: c.normalize,
            normalize_epsilon: None,
            scale: c.scale,
            bias: Some(bias),
            bias_on_logits: c.bias_on_logits,
            gate: ExpertGate::ClampedSquare,
        };
        routing.validate()?;
        let experts = up.into_iter().zip(down).map(|(up, down)| ExpertMatrices { gate: None, up, down }).collect();
        let shortcut = Shortcut {
            read: StreamRead::load(
                w,
                b,
                &format!("{path}.hc_moe_read.weight"),
                &format!("{path}.ffn_pre_exp_norm.weight"),
                h,
            )?,
            router: Linear::load(w, b, &format!("{path}.ffn_gate_inp.weight"), h, c.experts)?,
            latent_down: Linear::load(w, b, &format!("{path}.ffn_latent_down.weight"), h, c.latent)?,
            latent_up: Linear::load(w, b, &format!("{path}.ffn_latent_up.weight"), c.latent, h)?,
            norm: b.tensor(&w.vector(&format!("{path}.ffn_routed_norm.weight"), &[c.latent])?)?,
            shared: DenseBlock::load(w, b, path, "_shexp", h, width)?,
            experts: None,
            routing,
        };
        Ok((shortcut, experts))
    }

    pub(super) fn run(
        &self,
        b: &Backend,
        input: &Tensor,
        shortcut: &Tensor,
        n: usize,
        eps: f32,
    ) -> Result<Tensor, EngineError> {
        let [logits, latent] = Linear::project_many(b, shortcut, n, [&self.router, &self.latent_down])?;
        let experts =
            self.experts.as_ref().ok_or_else(|| EngineError::Invalid("NemoChonk experts not placed".into()))?;
        let mut combined: Tensor = b.output(latent.len())?;
        b.moe(&latent, n, &logits, None, experts, &self.routing, None, &mut combined)?;
        let mut normalized: Tensor = b.output(latent.len())?;
        b.rms_norm(&combined, &self.norm, eps, &mut normalized)?;
        let mut routed: Tensor = self.latent_up.project(b, &normalized, n)?;
        b.add(&mut routed, &self.shared.run(b, input, n)?)?;
        Ok(routed)
    }
}
