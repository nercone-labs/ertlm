//! What kernels that work on rows of values share.

use mibri::kernel::Expr;
use mibri::prelude::*;

use crate::blocks::Share;
use crate::device::Device;

/// Kernels in which one workgroup takes one row.
pub(crate) struct Rows;

impl Rows {
    /// The sum over the workgroup, in every invocation.
    pub fn sum(value: Expr<f32>) -> Expr<f32> {
        sum_of_group(value)
    }

    /// `1 / sqrt(mean of squares + eps)`, from each invocation's sum of the
    /// squares of its values.
    pub fn inverse_rms(squares: Expr<f32>, width: Expr<u32>, eps: Expr<f32>) -> Expr<f32> {
        (Rows::sum(squares) / width.cast::<f32>() + eps).recip_sqrt()
    }
}

#[function]
fn sum_of_group(value: f32) -> f32 {
    let of_subgroup = Subgroup::add(value);
    let subgroups = host!(Local::size()[0].div_ceil(Subgroup::size()));
    if subgroups == 1 {
        of_subgroup
    } else {
        let parts = Group::shared::<f32>(subgroups);
        if Subgroup::lane() == 0 {
            parts[Subgroup::id()] = of_subgroup;
        }
        Group::barrier();
        let mut total = 0.0f32;
        for i in 0..subgroups {
            total += parts[i];
        }
        total
    }
}

/// Activation functions as the models define them.
pub(crate) struct Activations;

impl Activations {
    pub fn sigmoid(x: Expr<f32>) -> Expr<f32> {
        1.0 / (1.0 + (-x).exp())
    }

    pub fn silu(x: Expr<f32>) -> Expr<f32> {
        x * Activations::sigmoid(x)
    }

    /// See [`Activation::ClampedSquare`](crate::Activation).
    pub fn clamped_square(x: Expr<f32>) -> Expr<f32> {
        let bounded = (x / 16.0).tanh() * 16.0;
        // (`max` would hide a NaN.)
        let positive = Language::lt(bounded, 0.0f32).select::<f32>(0.0, bounded);
        positive * positive
    }

    /// `ln(1 + e^x)`, PyTorch's softplus, as exact for very negative `x`, where
    /// experts' scores would become equal otherwise.
    pub fn softplus(x: Expr<f32>) -> Expr<f32> {
        // ln(1 + y) = 2 atanh(y / (2 + y)) for y = e^-|x|, at most 1: the
        // series needs no logarithm, which devices may round coarsely near 1.
        let y = (-x.abs()).exp();
        let t = y / (y + 2.0);
        let square = t * t;
        let series = (0..7u32).rev().fold(0.0f32.constant(), |sum, i| sum * square + 1.0 / (2 * i + 1) as f32);
        Language::gt(x, 0.0f32).select::<f32>(x, 0.0) + t * series * 2.0
    }

    /// `silu(gate) * up`; with a limit above 0 the gate is first clamped to
    /// at most `limit` and `up` to `-limit ..= limit`. NaN stays NaN, which
    /// `min` and `max` would hide.
    pub fn swiglu(gate: Expr<f32>, up: Expr<f32>, limit: Expr<f32>) -> Expr<f32> {
        let limited = Language::gt(limit, 0.0f32);
        let gate = (limited & Language::gt(gate, limit)).select::<f32>(limit, gate);
        let up = (limited & Language::gt(up, limit)).select::<f32>(limit, up);
        let up = (limited & Language::lt(up, -limit)).select::<f32>(-limit, up);
        Activations::silu(gate) * up
    }
}

impl Device {
    /// Invocations for a workgroup that works on `width` values: a power of
    /// two of whole subgroups, at most 256. On processors one subgroup, which
    /// needs no barriers.
    pub(crate) fn threads_for(&self, width: usize) -> u32 {
        let lanes = self.info().subgroup_size;
        if self.plan.share != Share::Runs {
            return lanes;
        }
        let most = self.info().max_workgroup_invocations.clamp(lanes, 256);
        (width.min(most as usize) as u32).next_power_of_two().clamp(lanes, most)
    }
}
