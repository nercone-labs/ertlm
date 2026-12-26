//! Shared projection and speculative state for the Gated DeltaNet mixers.
//! A rejected suffix never requires another pass through the large weight
//! matrices. Replay uses only the saved inputs of the recurrence.

use ertlm_compute::operands::{DeltaNetInput, DeltaNetShape};
use ertlm_compute::{Backend, RecurrentState, Tensor, Weight};

use crate::errors::EngineError;

/// Weights of one Gated DeltaNet mixer, including the output projection.
pub struct DeltaNetWeights {
    pub shape: DeltaNetShape,
    pub hidden: usize,
    pub qkv: Weight,
    pub gate: Weight,
    pub alpha: Weight,
    pub beta: Weight,
    /// Negative exponential of the log decay, per value head.
    pub a: Tensor,
    pub dt_bias: Tensor,
    /// Tap-major, oldest first.
    pub conv: Tensor,
    pub norm: Tensor,
    pub output: Weight,
}

struct Inputs {
    qkv: Tensor,
    z: Tensor,
    alpha: Tensor,
    beta: Tensor,
}

/// The only shorter prefix of two tokens is the first token. When
/// available its state is recorded by the forward kernel. Otherwise
/// save the state before the window and its projected inputs.
pub(super) struct DeltaUndo {
    state: RecurrentState,
    replay: Option<Inputs>,
}

impl DeltaNetWeights {
    fn inputs<'a>(&'a self, inputs: &'a Inputs, n: usize) -> DeltaNetInput<'a> {
        DeltaNetInput {
            n,
            shape: self.shape,
            qkv: &inputs.qkv,
            z: &inputs.z,
            alpha: &inputs.alpha,
            beta: &inputs.beta,
            conv: &self.conv,
            a: &self.a,
            dt_bias: &self.dt_bias,
            norm: &self.norm,
        }
    }

    pub(super) fn project(
        &self,
        b: &Backend,
        x: &Tensor,
        n: usize,
        state: &mut RecurrentState,
        keep: Option<&mut Option<DeltaUndo>>,
        y: &mut Tensor,
    ) -> Result<(), EngineError> {
        let inner = self.shape.value_heads * self.shape.value_dim;
        let mut inputs = Inputs {
            qkv: b.output(n * self.shape.channels())?,
            z: b.output(n * inner)?,
            alpha: b.output(n * self.shape.value_heads)?,
            beta: b.output(n * self.shape.value_heads * self.shape.updates)?,
        };
        let Inputs { qkv, z, alpha, beta } = &mut inputs;
        b.matmuls(x, n, &mut [(&self.qkv, qkv), (&self.gate, z), (&self.alpha, alpha), (&self.beta, beta)])?;
        let mut out = b.output(n * inner)?;
        let step = self.inputs(&inputs, n);
        if let Some(keep) = keep {
            *keep = Some(
                if n == 2
                    && let Some(first) = b.delta_net_pair(&step, state, &mut out)?
                {
                    DeltaUndo { state: first, replay: None }
                } else {
                    let before = b.copy_recurrent_state(state)?;
                    b.delta_net(step, state, &mut out)?;
                    DeltaUndo { state: before, replay: Some(inputs) }
                },
            );
        } else {
            b.delta_net(step, state, &mut out)?;
        }
        Ok(b.matmuls(&out, n, &mut [(&self.output, y)])?)
    }

    pub(super) fn restore(
        &self,
        b: &Backend,
        state: &mut RecurrentState,
        saved: DeltaUndo,
        kept: usize,
    ) -> Result<(), EngineError> {
        let mut before = saved.state;
        if let Some(inputs) = saved.replay {
            let inner = self.shape.value_heads * self.shape.value_dim;
            let first = |t: &Tensor, width: usize| b.slice(t, 0, kept * width);
            let inputs = Inputs {
                qkv: first(&inputs.qkv, self.shape.channels())?,
                z: first(&inputs.z, inner)?,
                alpha: first(&inputs.alpha, self.shape.value_heads)?,
                beta: first(&inputs.beta, self.shape.value_heads * self.shape.updates)?,
            };
            let mut out = b.output(kept * inner)?;
            b.delta_net(self.inputs(&inputs, kept), &mut before, &mut out)?;
        } else if kept != 1 {
            return Err(EngineError::Invalid("expected the first state of a two-token pass".into()));
        }
        *state = before;
        Ok(())
    }
}
