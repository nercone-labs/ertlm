use std::sync::Arc;

use ertlm_device::{DeltaNetArguments, DeviceBuffer};

use crate::backend::{Backend, Tensor};
use crate::error::ComputeError;
use crate::operands::{DeltaNetInput, DeltaNetShape};
use crate::values::HostValues;

/// The convolution history and recurrent state of a Gated DeltaNet layer: on
/// the device, or (a parked copy) in host memory until it is next used.
pub enum RecurrentState {
    Device {
        history: Box<DeviceBuffer>,
        state: Box<DeviceBuffer>,
    },
    /// (Never changed, so that copies share it.)
    Host {
        history: Arc<Vec<f32>>,
        state: Arc<Vec<f32>>,
    },
}

impl Backend {
    pub(crate) fn new_recurrent_state(&self, shape: &DeltaNetShape) -> Result<RecurrentState, ComputeError> {
        shape.check()?;
        let state = shape.state_values().ok_or_else(|| ComputeError::Invalid("recurrent state size".into()))?;
        Ok(RecurrentState::Device {
            history: self.device.zeros(shape.channels() * (shape.conv_kernel - 1) * 4)?.into(),
            state: self.device.zeros(state * 4)?.into(),
        })
    }

    /// An independent copy: where `state` is, or parked in host memory.
    pub(crate) fn copy_state(&self, state: &RecurrentState, park: bool) -> Result<RecurrentState, ComputeError> {
        Ok(match state {
            RecurrentState::Host { history, state } => {
                RecurrentState::Host { history: Arc::clone(history), state: Arc::clone(state) }
            }
            RecurrentState::Device { history, state } if park => {
                let mut h = HostValues::zeros(history.len_f32())?;
                let mut s = HostValues::zeros(state.len_f32())?;
                self.device.download_many(&mut [(history, &mut h), (state, &mut s)])?;
                RecurrentState::Host { history: Arc::new(h), state: Arc::new(s) }
            }
            RecurrentState::Device { history, state } => {
                RecurrentState::Device { history: history.duplicate()?.into(), state: state.duplicate()?.into() }
            }
        })
    }

    /// A Gated DeltaNet step. With `checkpoint` (two tokens only), returns
    /// the state after the first token.
    pub(crate) fn step_delta_net(
        &self,
        input: &DeltaNetInput<'_>,
        state: &mut RecurrentState,
        out: &mut Tensor,
        checkpoint: bool,
    ) -> Result<Option<RecurrentState>, ComputeError> {
        let arguments = DeltaNetArguments {
            n: input.n,
            shape: input.shape,
            qkv: &input.qkv.buffer,
            z: &input.z.buffer,
            alpha: &input.alpha.buffer,
            beta: &input.beta.buffer,
            conv: &input.conv.buffer,
            a: &input.a.buffer,
            dt_bias: &input.dt_bias.buffer,
            norm: &input.norm.buffer,
        };
        if let RecurrentState::Host { history, state: values } = state {
            // A parked state moves back to the device.
            let history = self.device.upload_f32(history)?.into();
            let values = self.device.upload_f32(values)?.into();
            *state = RecurrentState::Device { history, state: values };
        }
        let RecurrentState::Device { history, state } = state else { unreachable!("moved to the device above") };
        if !checkpoint {
            self.device.delta_net(arguments, history, state, &mut out.buffer, None)?;
            return Ok(None);
        }
        let mut h = self.device.alloc(history.bytes())?;
        let mut s = self.device.alloc(state.bytes())?;
        self.device.delta_net(arguments, history, state, &mut out.buffer, Some((&mut h, &mut s)))?;
        Ok(Some(RecurrentState::Device { history: h.into(), state: s.into() }))
    }
}
