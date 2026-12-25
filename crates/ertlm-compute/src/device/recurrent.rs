use ertlm_device::{DeltaNetArguments, DeviceBuffer};

use super::{DeviceBackend, DeviceTensor};
use crate::error::ComputeError;
use crate::host::values::HostValues;
use crate::operands::{DeltaNetInput, DeltaNetShape};

/// The convolution history and recurrent state of a Gated DeltaNet layer: on
/// the device, or (a parked copy) in host memory until it is next used.
pub enum DeviceRecurrentState {
    Device { history: Box<DeviceBuffer>, state: Box<DeviceBuffer> },
    Host { history: Vec<f32>, state: Vec<f32> },
}

impl DeviceBackend {
    pub(super) fn new_recurrent_state(&self, shape: &DeltaNetShape) -> Result<DeviceRecurrentState, ComputeError> {
        shape.check()?;
        let state = shape.state_values().ok_or_else(|| ComputeError::Invalid("recurrent state size".into()))?;
        Ok(DeviceRecurrentState::Device {
            history: self.device.zeros(shape.channels() * (shape.conv_kernel - 1) * 4)?.into(),
            state: self.device.zeros(state * 4)?.into(),
        })
    }

    /// An independent copy: where `state` is, or parked in host memory.
    pub(super) fn copy_state(
        &self,
        state: &DeviceRecurrentState,
        park: bool,
    ) -> Result<DeviceRecurrentState, ComputeError> {
        Ok(match state {
            DeviceRecurrentState::Host { history, state } => {
                DeviceRecurrentState::Host { history: HostValues::copy(history)?, state: HostValues::copy(state)? }
            }
            DeviceRecurrentState::Device { history, state } if park => {
                let mut h = HostValues::zeros(history.len_f32())?;
                let mut s = HostValues::zeros(state.len_f32())?;
                self.device.download_many(&mut [(history, &mut h), (state, &mut s)])?;
                DeviceRecurrentState::Host { history: h, state: s }
            }
            DeviceRecurrentState::Device { history, state } => {
                DeviceRecurrentState::Device { history: history.duplicate()?.into(), state: state.duplicate()?.into() }
            }
        })
    }

    /// A Gated DeltaNet step. With `checkpoint` (two tokens only), returns
    /// the state after the first token.
    pub(super) fn step_delta_net(
        &self,
        input: &DeltaNetInput<'_, DeviceBackend>,
        state: &mut DeviceRecurrentState,
        out: &mut DeviceTensor,
        checkpoint: bool,
    ) -> Result<Option<DeviceRecurrentState>, ComputeError> {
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
        if let DeviceRecurrentState::Host { history, state: values } = state {
            // A parked state moves back to the device.
            let history = self.device.upload_f32(history)?.into();
            let values = self.device.upload_f32(values)?.into();
            *state = DeviceRecurrentState::Device { history, state: values };
        }
        let DeviceRecurrentState::Device { history, state } = state else { unreachable!("moved to the device above") };
        if !checkpoint {
            self.device.delta_net(arguments, history, state, &mut out.buffer, None)?;
            return Ok(None);
        }
        let mut h = self.device.alloc(history.bytes())?;
        let mut s = self.device.alloc(state.bytes())?;
        self.device.delta_net(arguments, history, state, &mut out.buffer, Some((&mut h, &mut s)))?;
        Ok(Some(DeviceRecurrentState::Device { history: h.into(), state: s.into() }))
    }
}
