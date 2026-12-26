//! Element-wise operations, norms, rotations and the residual streams of
//! hyper-connections.

use mibri::prelude::*;

use crate::device::Device;
use crate::error::{DeviceError, Size};
use crate::memory::DeviceBuffer;
use crate::rows::{Activations, Rows};
use crate::shapes::{Activation, ExpertGate, HeadLayout};

/// The norm of [`Device::heads`], with its epsilon.
pub enum HeadNorm<'a> {
    None,
    /// `x / rms(x)`.
    Plain(f32),
    /// `x / rms(x) * weight`.
    Weighted(&'a DeviceBuffer, f32),
}

/// The rotation of [`Device::heads`] and of an indexer's keys.
#[derive(Clone, Copy)]
pub struct Rotation<'a> {
    /// One for each rotated pair of values.
    pub inverse_frequencies: &'a DeviceBuffer,
    pub pairs: usize,
    /// The first rotated value of a head.
    pub offset: usize,
    /// Pair `i` is values `2i` and `2i + 1`, else `i` and `i + pairs`.
    pub interleaved: bool,
    /// How much the rotation scales the rotated values (positive; YaRN's
    /// attention factor, else 1).
    pub magnitude: f32,
}

/// Which way, and how far, [`Device::heads`] rotates.
#[derive(Clone, Copy)]
pub struct Turn<'a> {
    pub rotation: Rotation<'a>,
    /// Position of the first token, and from each token to the next.
    pub start: usize,
    pub step: usize,
    /// Undo the rotation instead.
    pub inverse: bool,
}

/// A rotation by position, inside a kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
pub(crate) struct RotationShape {
    pub pairs: u32,
    pub offset: u32,
    pub interleaved: u32,
    pub magnitude: f32,
}

impl RotationShapeValue {
    /// Where the two values of pair `i` are in a head.
    pub fn places(self, i: mibri::kernel::Expr<u32>) -> [mibri::kernel::Expr<u32>; 2] {
        let interleaved = Language::ne(self.interleaved, 0u32);
        [
            self.offset + interleaved.select::<u32>(i * 2, i),
            self.offset + interleaved.select::<u32>(i * 2 + 1, i + self.pairs),
        ]
    }
}

impl Rotation<'_> {
    /// The rotation for heads of `width` values, checked.
    pub(crate) fn shape(&self, device: &Device, width: usize) -> Result<RotationShape, DeviceError> {
        device.check_f32(self.inverse_frequencies, self.pairs, "rotation frequencies")?;
        let end = Size::sum(&[self.offset, Size::product(&[2, self.pairs], "rotation")?], "rotation")?;
        if end > width {
            return Err(DeviceError::argument("rotation: beyond the head"));
        }
        if !(self.magnitude > 0.0 && self.magnitude.is_finite()) {
            return Err(DeviceError::argument("rotation: the magnitude must be positive"));
        }
        Ok(RotationShape {
            pairs: Size::index(self.pairs, "pairs")?,
            offset: Size::index(self.offset, "offset")?,
            interleaved: u32::from(self.interleaved),
            magnitude: self.magnitude,
        })
    }
}

#[kernel]
fn add_values(x: &mut [f32], y: &[f32]) {
    let i = Global::id().x;
    x[i] += y[i];
}

#[kernel]
fn activate_values(x: &mut [f32], scale: f32, #[constant] f: Activation) {
    let i = Global::id().x;
    let value = scale * x[i];
    x[i] = match f {
        Activation::Identity => value,
        Activation::SiLU => Activations::silu(value),
        Activation::Sigmoid => Activations::sigmoid(value),
        Activation::ClampedSquare => Activations::clamped_square(value),
    };
}

#[kernel]
fn scale_each_row(x: &mut [f32], scales: &[f32], width: u32) {
    let i = Global::id().x;
    x[i] *= scales[i / width];
}

#[kernel]
fn swiglu_values(gate: &mut [f32], up: &[f32], limit: f32) {
    let i = Global::id().x;
    gate[i] = Activations::swiglu(gate[i], up[i], limit);
}

#[kernel]
fn copy_values(from: &[f32], from_row: u32, from_at: u32, to: &mut [f32], to_row: u32, to_at: u32) {
    let (i, row) = (Global::id().x, Global::id().y);
    to[row * to_row + to_at + i] = from[row * from_row + from_at + i];
}

#[kernel(workgroup = threads)]
fn normalize_rows(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    width: u32,
    groups: u32,
    out: &mut [f32],
    #[constant] threads: u32,
) {
    let (row, me) = (Group::id().x, Local::index());
    let (start, weights) = (row * width, row % groups * width);
    let mut squares = 0.0f32;
    for i in (me..width).step_by(threads) {
        let value = x[start + i];
        squares += value * value;
    }
    let scale = Rows::inverse_rms(squares, width, eps);
    for i in (me..width).step_by(threads) {
        out[start + i] = x[start + i] * scale * weight[weights + i];
    }
}

/// `x = (x - mean(x)) / sqrt(variance(x) + eps) * weight + bias` for each row.
#[kernel(workgroup = threads)]
fn center_rows(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32, width: u32, #[constant] threads: u32) {
    let (start, me) = (Group::id().x * width, Local::index());
    let mut total = 0.0f32;
    for i in (me..width).step_by(threads) {
        total += x[start + i];
    }
    let mean = Rows::sum(total) / width as f32;
    Group::barrier();
    let mut squares = 0.0f32;
    for i in (me..width).step_by(threads) {
        let value = x[start + i] - mean;
        squares += value * value;
    }
    let scale = Rows::inverse_rms(squares, width, eps);
    for i in (me..width).step_by(threads) {
        x[start + i] = (x[start + i] - mean) * scale * weight[i] + bias[i];
    }
}

/// `out[t, i] = mean_s(normed[t, s, i] * sigmoid(gate[t, s, i]))`.
#[kernel]
fn mix_gated_streams(normed: &[f32], gate: &[f32], width: u32, out: &mut [f32], #[constant] streams: u32) {
    let (i, token) = (Global::id().x, Global::id().y);
    let mut sum = 0.0f32;
    #[unroll]
    for s in 0..streams {
        let at = (token * streams + s) * width + i;
        sum += normed[at] * Activations::sigmoid(gate[at]);
    }
    out[token * width + i] = sum / host!(streams as f32);
}

/// `residual[t, s] += block[t] * 2 * sigmoid(weights[t, s])`.
#[kernel]
fn combine_streams(residual: &mut [f32], block: &[f32], weights: &[f32], width: u32, streams: u32) {
    let (i, row) = (Global::id().x, Global::id().y);
    residual[row * width + i] += block[row / streams * width + i] * 2.0 * Activations::sigmoid(weights[row]);
}

/// [`combine_streams`], then the residual's rows normalized as
/// [`normalize_rows`] does, reading the residual once.
#[kernel(workgroup = threads)]
fn combine_and_normalize(
    residual: &mut [f32],
    block: &[f32],
    weights: &[f32],
    norm: &[f32],
    eps: f32,
    width: u32,
    streams: u32,
    out: &mut [f32],
    #[constant] threads: u32,
) {
    let (row, me) = (Group::id().x, Local::index());
    let (start, from, weight) = (row * width, row / streams * width, row % streams * width);
    let gain = 2.0 * Activations::sigmoid(weights[row]);
    let mut squares = 0.0f32;
    for i in (me..width).step_by(threads) {
        let value = residual[start + i] + block[from + i] * gain;
        residual[start + i] = value;
        squares += value * value;
    }
    let scale = Rows::inverse_rms(squares, width, eps);
    for i in (me..width).step_by(threads) {
        out[start + i] = residual[start + i] * scale * norm[weight + i];
    }
}

/// `out[t] = sum_s weights[t, s] * x[t, s]`.
#[kernel]
fn mix_streams(x: &[f32], weights: &[f32], width: u32, out: &mut [f32], #[constant] streams: u32) {
    let (i, token) = (Global::id().x, Global::id().y);
    let mut sum = 0.0f32;
    #[unroll]
    for s in 0..streams {
        sum += weights[token * streams + s] * x[(token * streams + s) * width + i];
    }
    out[token * width + i] = sum;
}

/// `out[t, d] = post[t, d] * block[t] + sum_s comb[t, d, s] * x[t, s]`.
#[kernel]
fn spread_streams(
    block: &[f32],
    x: &[f32],
    post: &[f32],
    comb: &[f32],
    width: u32,
    out: &mut [f32],
    #[constant] streams: u32,
) {
    let (i, row) = (Global::id().x, Global::id().y);
    let token = row / streams;
    let mut sum = post[row] * block[token * width + i];
    #[unroll]
    for s in 0..streams {
        sum += comb[row * streams + s] * x[(token * streams + s) * width + i];
    }
    out[row * width + i] = sum;
}

/// The sizes [`normalize_and_rotate`] works with.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
struct HeadsShape {
    heads: u32,
    row: u32,
    stride: u32,
    offset: u32,
    width: u32,
    /// The position of the first token, and from one token to the next.
    start: u32,
    step: u32,
    eps: f32,
    /// -1 to undo a rotation.
    sign: f32,
}

#[kernel(workgroup = threads)]
fn normalize_and_rotate(
    x: &mut [f32],
    shape: HeadsShape,
    weight: &[f32],
    frequencies: &[f32],
    rotation: RotationShape,
    #[constant] normalizes: bool,
    #[constant] weighted: bool,
    #[constant] threads: u32,
) {
    let me = Local::index();
    let (token, head) = (Group::id().x / shape.heads, Group::id().x % shape.heads);
    let start = token * shape.row + head * shape.stride + shape.offset;
    if normalizes {
        let mut squares = 0.0f32;
        for i in (me..shape.width).step_by(threads) {
            let value = x[start + i];
            squares += value * value;
        }
        let scale = Rows::inverse_rms(squares, shape.width, shape.eps);
        for i in (me..shape.width).step_by(threads) {
            let own = if weighted { weight[i] } else { 1.0f32.constant() };
            x[start + i] = x[start + i] * scale * own;
        }
        Group::barrier();
    }
    for i in (me..rotation.pairs).step_by(threads) {
        let angle = (shape.start + token * shape.step) as f32 * frequencies[i];
        let (sine, cosine) = (angle.sin() * shape.sign * rotation.magnitude, angle.cos() * rotation.magnitude);
        let [first, second] = rotation.places(i);
        let (a, b) = (x[start + first], x[start + second]);
        x[start + first] = a * cosine - b * sine;
        x[start + second] = a * sine + b * cosine;
    }
}

/// A number that orders scores as floats: greater scores have greater
/// numbers and the two zeros the same one. NaN and negative infinity give 0,
/// no choice at all.
#[function]
fn score_order(score: f32) -> u32 {
    let bits = score.bitcast::<u32>();
    let magnitude = bits & 0x7FFF_FFFFu32;
    let ordered = if magnitude != 0 && (bits >> 31u32) == 1 { !bits } else { magnitude | 0x8000_0000u32 };
    if magnitude > 0x7F80_0000u32 || bits == 0xFF80_0000u32 { 0u32 } else { ordered }
}

/// The first largest score of each part of a row (`parts` of them), then,
/// when `merges`, of the parts' results.
#[kernel(workgroup = 256)]
fn first_largest(
    logits: &[f32],
    columns: u32,
    parts: u32,
    found: &mut [UInt2],
    out: &mut [u32],
    #[constant] merges: bool,
) {
    let (part, row, me) = (Group::id().x, Group::id().y, Local::index());
    let mut best = 0u32;
    let mut index = u32::MAX.constant();
    if merges {
        if me < parts {
            best = found[row * parts + me].x;
            index = found[row * parts + me].y;
        }
    } else {
        for column in (part * 256 + me..columns).step_by(parts * 256) {
            let score = score_order(logits[row * columns + column]);
            if score > best {
                best = score;
                index = column;
            }
        }
    }
    // The greatest score of the subgroup, then the first with it.
    let of_subgroups = Group::shared::<UInt2>(64);
    let greatest = Subgroup::max(best);
    let first = Subgroup::min(if best == greatest { index } else { u32::MAX.constant() });
    if Subgroup::lane() == 0 {
        of_subgroups[Subgroup::id()] = uint2(greatest, first);
    }
    Group::barrier();
    if me == 0 {
        let mut whole = uint2(0u32, u32::MAX);
        for i in 0..Subgroup::count() {
            let other = of_subgroups[i];
            if other.x > whole.x || (other.x == whole.x && other.y < whole.y) {
                whole = other;
            }
        }
        if merges || parts == 1 {
            out[row] = if whole.x == 0 { u32::MAX.constant() } else { whole.y };
        } else {
            found[row * parts + part] = whole;
        }
    }
}

impl Device {
    /// `x += y`.
    pub fn add(&self, x: &mut DeviceBuffer, y: &DeviceBuffer, length: usize) -> Result<(), DeviceError> {
        self.check_f32(x, length, "add x")?;
        self.check_f32(y, length, "add y")?;
        if length == 0 {
            return Ok(());
        }
        let size = Size::index(length, "length")?;
        self.run(add_values(&x.typed(length)?, &y.typed(length)?), size.into())
    }

    /// `x = f(scale * x)`.
    pub fn activate(&self, x: &mut DeviceBuffer, length: usize, scale: f32, f: Activation) -> Result<(), DeviceError> {
        self.check_f32(x, length, "activate")?;
        if length == 0 {
            return Ok(());
        }
        self.run(activate_values(&x.typed(length)?, scale, f), Size::index(length, "length")?.into())
    }

    /// `x[r] *= s[r]` for `rows` rows of `width`.
    pub fn scale_rows(
        &self,
        x: &mut DeviceBuffer,
        s: &DeviceBuffer,
        rows: usize,
        width: usize,
    ) -> Result<(), DeviceError> {
        let length = Size::product(&[rows, width], "scale_rows")?;
        self.check_f32(x, length, "scale_rows x")?;
        self.check_f32(s, rows, "scale_rows s")?;
        if length == 0 {
            return Ok(());
        }
        let kernel = scale_each_row(&x.typed(length)?, &s.typed(rows)?, Size::index(width, "width")?);
        self.run(kernel, Size::index(length, "length")?.into())
    }

    /// `gate = silu(gate) * up`; with a limit, the gate is first clamped to
    /// at most `limit` and `up` to `-limit ..= limit`.
    pub fn swiglu(
        &self,
        gate: &mut DeviceBuffer,
        up: &DeviceBuffer,
        length: usize,
        limit: Option<f32>,
    ) -> Result<(), DeviceError> {
        self.check_f32(gate, length, "swiglu gate")?;
        self.check_f32(up, length, "swiglu up")?;
        let limit = ExpertGate::SwiGLU { limit }.limit()?;
        if length == 0 {
            return Ok(());
        }
        self.run(swiglu_values(&gate.typed(length)?, &up.typed(length)?, limit), Size::index(length, "length")?.into())
    }

    /// Copy `width` values of `n` rows between two buffers of rows:
    /// `(buffer, values of a row, first value)`.
    pub fn copy_columns(
        &self,
        (from, from_row, from_at): (&DeviceBuffer, usize, usize),
        (to, to_row, to_at): (&mut DeviceBuffer, usize, usize),
        n: usize,
        width: usize,
    ) -> Result<(), DeviceError> {
        if n == 0 || width == 0 {
            return Ok(());
        }
        let last = |row: usize, at: usize| -> Result<usize, DeviceError> {
            let end = Size::sum(&[at, width], "copy_columns")?;
            if end > row {
                return Err(DeviceError::argument("copy_columns: columns beyond the row"));
            }
            Size::sum(&[Size::product(&[n - 1, row], "copy_columns")?, end], "copy_columns")
        };
        let (from_length, to_length) = (last(from_row, from_at)?, last(to_row, to_at)?);
        self.check_f32(from, from_length, "copy_columns source")?;
        self.check_f32(to, to_length, "copy_columns destination")?;
        let index = |value: usize| Size::index(value, "copy_columns");
        index(from_length.max(to_length))?;
        let kernel = copy_values(
            &from.typed(from_length)?,
            index(from_row)?,
            index(from_at)?,
            &to.typed(to_length)?,
            index(to_row)?,
            index(to_at)?,
        );
        self.run(kernel, [index(width)?, index(n)?].into())
    }

    /// `rows` rows of `width` values, each `out = x / rms(x) * weight`. Row
    /// `r` has part `r % groups` of `weight`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
        rows: usize,
        width: usize,
        groups: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let values = Size::product(&[rows, width], "rms_norm")?;
        let weights = Size::product(&[groups, width], "rms_norm")?;
        if values == 0 || weights == 0 {
            return Err(DeviceError::argument("rms_norm: sizes"));
        }
        self.check_f32(x, values, "rms_norm input")?;
        self.check_f32(weight, weights, "rms_norm weight")?;
        self.check_f32(out, values, "rms_norm output")?;
        Size::index(values, "rms_norm")?;
        let kernel = normalize_rows(
            &x.typed(values)?,
            &weight.typed(weights)?,
            eps,
            Size::index(width, "width")?,
            Size::index(groups, "groups")?,
            &out.typed(values)?,
            self.threads_for(width),
        );
        self.run(kernel, Dispatch::Groups([Size::index(rows, "rows")?, 1, 1]))
    }

    /// Layer normalization in place: `rows` rows of `width` values, each
    /// `x = (x - mean) / sqrt(variance + eps) * weight + bias`.
    pub fn layer_norm(
        &self,
        x: &mut DeviceBuffer,
        weight: &DeviceBuffer,
        bias: &DeviceBuffer,
        eps: f32,
        rows: usize,
        width: usize,
    ) -> Result<(), DeviceError> {
        let values = Size::product(&[rows, width], "layer_norm")?;
        if values == 0 {
            return Err(DeviceError::argument("layer_norm: sizes"));
        }
        self.check_f32(x, values, "layer_norm input")?;
        self.check_f32(weight, width, "layer_norm weight")?;
        self.check_f32(bias, width, "layer_norm bias")?;
        Size::index(values, "layer_norm")?;
        let (weight, bias, threads) = (weight.typed(width)?, bias.typed(width)?, self.threads_for(width));
        let kernel = center_rows(&x.typed(values)?, &weight, &bias, eps, Size::index(width, "width")?, threads);
        self.run(kernel, Dispatch::Groups([Size::index(rows, "rows")?, 1, 1]))
    }

    /// The mean over a hyper-connection's streams:
    /// `out[t] = mean_s(normed[t, s] * sigmoid(gate[t, s]))`.
    pub fn hyper_mix(
        &self,
        normed: &DeviceBuffer,
        gate: &DeviceBuffer,
        n: usize,
        streams: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let [tokens, all] = Device::streams(n, streams, width)?;
        self.check_f32(normed, all, "hyper_mix normed")?;
        self.check_f32(gate, all, "hyper_mix gate")?;
        self.check_f32(out, tokens, "hyper_mix output")?;
        let (width, streams) = (Size::index(width, "width")?, Size::index(streams, "streams")?);
        let kernel = mix_gated_streams(&normed.typed(all)?, &gate.typed(all)?, width, &out.typed(tokens)?, streams);
        self.run(kernel, [width, Size::index(n, "n")?].into())
    }

    /// Streams of a hyper-connection at most.
    pub const MOST_STREAMS: usize = 64;

    /// Values of `n` tokens without and with their streams.
    fn streams(n: usize, streams: usize, width: usize) -> Result<[usize; 2], DeviceError> {
        let all = Size::product(&[n, streams, width], "streams")?;
        // (The kernels are compiled for the number of streams.)
        if all == 0 || streams > Device::MOST_STREAMS {
            return Err(DeviceError::argument("streams: sizes"));
        }
        Size::index(all, "values of all streams")?;
        Ok([n * width, all])
    }

    /// A block's output added to a hyper-connected residual:
    /// `residual[t, s] += block[t] * 2 * sigmoid(weights[t, s])`.
    pub fn hyper_combine(
        &self,
        residual: &mut DeviceBuffer,
        block: &DeviceBuffer,
        weights: &DeviceBuffer,
        n: usize,
        streams: usize,
        width: usize,
    ) -> Result<(), DeviceError> {
        let [tokens, all] = Device::streams(n, streams, width)?;
        self.check_f32(residual, all, "hyper_combine residual")?;
        self.check_f32(block, tokens, "hyper_combine block")?;
        self.check_f32(weights, n * streams, "hyper_combine weights")?;
        let (width, count) = (Size::index(width, "width")?, Size::index(streams, "streams")?);
        let weights = weights.typed(n * streams)?;
        let kernel = combine_streams(&residual.typed(all)?, &block.typed(tokens)?, &weights, width, count);
        self.run(kernel, [width, Size::index(n * streams, "rows")?].into())
    }

    /// [`Device::hyper_combine`], then `out` = the residual's rows of `width`
    /// normalized as [`Device::rms_norm`] with `streams` parts of `norm`, in
    /// one pass.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_norm(
        &self,
        residual: &mut DeviceBuffer,
        block: &DeviceBuffer,
        weights: &DeviceBuffer,
        n: usize,
        streams: usize,
        width: usize,
        norm: &DeviceBuffer,
        eps: f32,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let [tokens, all] = Device::streams(n, streams, width)?;
        self.check_f32(residual, all, "hyper_combine_norm residual")?;
        self.check_f32(block, tokens, "hyper_combine_norm block")?;
        self.check_f32(weights, n * streams, "hyper_combine_norm weights")?;
        self.check_f32(norm, streams * width, "hyper_combine_norm norm")?;
        self.check_f32(out, all, "hyper_combine_norm output")?;
        let kernel = combine_and_normalize(
            &residual.typed(all)?,
            &block.typed(tokens)?,
            &weights.typed(n * streams)?,
            &norm.typed(streams * width)?,
            eps,
            Size::index(width, "width")?,
            Size::index(streams, "streams")?,
            &out.typed(all)?,
            self.threads_for(width),
        );
        self.run(kernel, Dispatch::Groups([Size::index(n * streams, "rows")?, 1, 1]))
    }

    /// `out[t] = sum_s w[t, s] * x[t, s]` for `n` tokens of `streams` rows of `width`.
    pub fn stream_mix(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        n: usize,
        streams: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let [tokens, all] = Device::streams(n, streams, width)?;
        self.check_f32(x, all, "stream_mix x")?;
        self.check_f32(w, n * streams, "stream_mix weights")?;
        self.check_f32(out, tokens, "stream_mix output")?;
        let (width, count) = (Size::index(width, "width")?, Size::index(streams, "streams")?);
        let kernel = mix_streams(&x.typed(all)?, &w.typed(n * streams)?, width, &out.typed(tokens)?, count);
        self.run(kernel, [width, Size::index(n, "n")?].into())
    }

    /// `out[t, d] = post[t, d] * block[t] + sum_s comb[t, d, s] * x[t, s]`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_post(
        &self,
        block: &DeviceBuffer,
        x: &DeviceBuffer,
        post: &DeviceBuffer,
        comb: &DeviceBuffer,
        n: usize,
        streams: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let [tokens, all] = Device::streams(n, streams, width)?;
        let pairs = Size::product(&[n, streams, streams], "stream_post")?;
        self.check_f32(block, tokens, "stream_post block")?;
        self.check_f32(x, all, "stream_post x")?;
        self.check_f32(post, n * streams, "stream_post post")?;
        self.check_f32(comb, pairs, "stream_post comb")?;
        self.check_f32(out, all, "stream_post output")?;
        let (width, count) = (Size::index(width, "width")?, Size::index(streams, "streams")?);
        let (post, comb) = (post.typed(n * streams)?, comb.typed(pairs)?);
        let kernel =
            spread_streams(&block.typed(tokens)?, &x.typed(all)?, &post, &comb, width, &out.typed(all)?, count);
        self.run(kernel, [width, Size::index(n * streams, "rows")?].into())
    }

    /// Normalize the heads of `x` in place, then rotate token `t` for
    /// position `start + t * step`, or undo that rotation.
    pub fn heads(
        &self,
        x: &mut DeviceBuffer,
        layout: HeadLayout,
        norm: HeadNorm<'_>,
        turn: Option<Turn<'_>>,
    ) -> Result<(), DeviceError> {
        let l = layout;
        let count = Size::product(&[l.n, l.heads], "heads")?;
        if count == 0 || l.width == 0 {
            return Err(DeviceError::argument("heads: sizes"));
        }
        if l.stride < l.width && l.heads > 1 {
            return Err(DeviceError::argument("heads: heads overlap"));
        }
        // Tokens lie one after another, or each head's together.
        let across = Size::sum(&[Size::product(&[l.heads - 1, l.stride], "heads")?, l.width], "heads")?;
        let along = Size::sum(&[Size::product(&[l.n - 1, l.row], "heads")?, l.width], "heads")?;
        if l.n > 1 && l.row < across && (l.row < l.width || (l.heads > 1 && l.stride < along)) {
            return Err(DeviceError::argument("heads: tokens overlap"));
        }
        let rows = Size::product(&[l.n - 1, l.row], "heads")?;
        let last = Size::sum(&[rows, Size::product(&[l.heads - 1, l.stride], "heads")?, l.offset, l.width], "heads")?;
        self.check_f32(x, last, "heads input")?;
        Size::index(last, "heads")?;
        let values = x.typed::<f32>(last)?;
        let (weight, eps, normalizes) = match norm {
            HeadNorm::None => (None, 0.0, false),
            HeadNorm::Plain(eps) => (None, eps, true),
            HeadNorm::Weighted(weight, eps) => {
                self.check_f32(weight, l.width, "heads norm weight")?;
                (Some(weight.typed::<f32>(l.width)?), eps, true)
            }
        };
        let none = RotationShape { pairs: 0, offset: 0, interleaved: 0, magnitude: 1.0 };
        let (shape, frequencies) = match turn {
            Some(Turn { rotation, inverse, .. }) => {
                let mut shape = rotation.shape(self, l.width)?;
                if inverse {
                    shape.magnitude = 1.0 / shape.magnitude;
                }
                let some = shape.pairs > 0;
                (shape, some.then(|| rotation.inverse_frequencies.floats()).transpose()?)
            }
            None => (none, None),
        };
        let (start, step, inverse) = turn.map_or((0, 1, false), |turn| (turn.start, turn.step, turn.inverse));
        Size::index(Size::sum(&[start, Size::product(&[l.n, step], "heads")?], "heads")?, "position")?;
        let index = |value: usize| Size::index(value, "heads");
        let sizes = HeadsShape {
            heads: index(l.heads)?,
            row: index(l.row)?,
            stride: index(l.stride)?,
            offset: index(l.offset)?,
            width: index(l.width)?,
            start: index(start)?,
            step: index(step)?,
            eps,
            sign: if inverse { -1.0 } else { 1.0 },
        };
        // (Where there is nothing to read, any buffer stands in.)
        let unused = self.unused()?;
        let kernel = normalize_and_rotate(
            &values,
            sizes,
            weight.as_ref().unwrap_or(&unused),
            frequencies.as_ref().unwrap_or(&unused),
            shape,
            normalizes,
            weight.is_some(),
            self.threads_for(l.width),
        );
        self.run(kernel, Dispatch::Groups([index(count)?, 1, 1]))
    }

    /// The first largest logit of each row; NaN and negative infinity are
    /// never chosen, and a row without a choice gives `None`. Returns false
    /// without writing the output if there is no memory to work in.
    pub fn greedy(
        self: &std::sync::Arc<Device>,
        logits: &DeviceBuffer,
        columns: usize,
        output: &mut [Option<u32>],
    ) -> Result<bool, DeviceError> {
        let rows = output.len();
        if columns == 0 || rows == 0 {
            return Err(DeviceError::argument("greedy dimensions"));
        }
        let values = Size::product(&[rows, columns], "greedy size")?;
        self.check_f32(logits, values, "greedy logits")?;
        Size::index(values, "greedy size")?;
        let parts = columns.div_ceil(2048).min(256);
        let Some(ids) = self.try_alloc(rows * 4)? else { return Ok(false) };
        let Some(found) = self.try_alloc(Size::product(&[rows, parts, 8], "greedy")?)? else { return Ok(false) };
        let (width, count) = (Size::index(columns, "columns")?, parts as u32);
        let (logits, partial, out) = (logits.typed(values)?, found.typed(rows * parts)?, ids.words(rows)?);
        let rows = Size::index(rows, "rows")?;
        let first = first_largest(&logits, width, count, &partial, &out, false);
        self.run(first, Dispatch::Groups([count, rows, 1]))?;
        if parts > 1 {
            self.run(first_largest(&logits, width, count, &partial, &out, true), Dispatch::Groups([1, rows, 1]))?;
        }
        let mut tokens = vec![0u32; output.len()];
        ids.download_into(&mut tokens)?;
        for (slot, token) in output.iter_mut().zip(tokens) {
            *slot = (token != u32::MAX).then_some(token);
            if slot.is_some_and(|token| token as usize >= columns) {
                return Err(DeviceError::argument("greedy: a token out of range"));
            }
        }
        Ok(true)
    }
}
