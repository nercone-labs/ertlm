//! Mixtures of experts: routing, the routed experts, and their sum.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use ertlm_quant::GGMLType;
use mibri::kernel::{Expr, Float, Vector};
use mibri::prelude::*;
use mibri::{Access, Buffer, half};

use crate::blocks::{BlockFormat, Bytes, Share};
use crate::device::Device;
use crate::error::{DeviceError, Size};
use crate::memory::DeviceBuffer;
use crate::products::{FewProducts, FewRows, ProductPlan, ProductShape, products_of_tile};
use crate::rows::Activations;
use crate::shapes::{ExpertGate, Gating};

/// The sizes and element types shared by the experts of
/// [`Device::moe_experts`]: gate and up are `ff` rows of `hidden` values, down
/// `hidden` rows of `ff`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    pub hidden: usize,
    pub ff: usize,
    pub gate_type: GGMLType,
    pub down_type: GGMLType,
}

/// An expert's three matrices, which may share a buffer. Without a gate that
/// is the same as `up`.
#[derive(Clone, Copy)]
pub struct ExpertWeights<'a> {
    pub gate: &'a DeviceBuffer,
    pub up: &'a DeviceBuffer,
    pub down: &'a DeviceBuffer,
    /// Where each matrix starts in its buffer, in bytes: a multiple of 16
    /// for plain floats and of 2 for Q8_0.
    pub offsets: [usize; 3],
}

/// One routed expert applied to some tokens: token `i` reads input row
/// `rows[i]` and writes output row `targets[i]`.
pub struct ExpertJob<'a> {
    pub weights: ExpertWeights<'a>,
    pub rows: &'a [usize],
    pub targets: &'a [usize],
}

/// How [`Device::moe_route`] chooses and weighs a token's experts: the `top_k`
/// best of `experts` by gated score plus `bias` (ties to the lower expert,
/// NaN last), weighted by their scores, divided by their sum with
/// `normalize` (plus `normalize_epsilon`, or at least 2^-14 without it) and
/// times `scale`.
pub struct ExpertRouting<'a> {
    pub experts: usize,
    pub top_k: usize,
    pub gating: Gating,
    pub normalize: bool,
    pub normalize_epsilon: Option<f32>,
    pub scale: f32,
    /// `experts` values, or none.
    pub bias: Option<&'a DeviceBuffer>,
    /// Whether the bias is added to the logits, by which the experts are then
    /// chosen, instead of to the scores.
    pub bias_on_logits: bool,
}

/// Routes made on the device: per token `top_k` experts and their weights, best
/// first.
pub struct DeviceRoutes {
    ids: DeviceBuffer,
    weights: DeviceBuffer,
    n: usize,
    top_k: usize,
    experts: usize,
}

impl DeviceRoutes {
    /// n rows of top_k weights, then a shared expert's n if asked for (the
    /// layout of [`Device::moe_combine`]).
    pub fn weights(&self) -> &DeviceBuffer {
        &self.weights
    }

    /// The chosen experts: n rows of top_k u32.
    pub fn ids(&self) -> &DeviceBuffer {
        &self.ids
    }
}

/// The slots of [`DeviceRoutes`] sorted by expert on the device, and tiles of
/// them, whose number is only known there.
pub struct ExpertLists {
    rows: DeviceBuffer,
    targets: DeviceBuffer,
    tiles: DeviceBuffer,
    live: DeviceBuffer,
    max_tiles: usize,
    slots: usize,
    experts: usize,
    tokens: usize,
    /// Whose tiles the lists have.
    plan: ProductPlan,
}

/// Row indices on the device, each checked to be below `limit` when made.
pub struct RowIndices {
    buffer: DeviceBuffer,
    count: usize,
    limit: usize,
    distinct: bool,
}

/// Some tokens of one expert: sorted slots `first .. first + count`.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
struct ExpertTile {
    expert: u32,
    first: u32,
    count: u32,
}

/// What the kernels of tiles know of their lists. Contents made on the device,
/// which the host does not see, cannot take them outside of the buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
struct TileLimits {
    experts: u32,
    slots: u32,
    tiles: u32,
    out_rows: u32,
    /// Workgroups that other dispatches take of the matrices' rows before these.
    first_group: u32,
}

/// The formats and strides of experts of one shape.
struct ExpertLayout {
    gate: BlockFormat,
    down: BlockFormat,
    /// Bytes of a row of gate and up, and of down.
    row_bytes: [usize; 2],
    hidden: usize,
    ff: usize,
}

impl ExpertLayout {
    fn new(shape: ExpertShape) -> Result<ExpertLayout, DeviceError> {
        let (gate, down) = (BlockFormat::try_from(shape.gate_type)?, BlockFormat::try_from(shape.down_type)?);
        if !shape.hidden.is_multiple_of(32) || !shape.ff.is_multiple_of(32) {
            return Err(DeviceError::argument("experts: sizes that are not multiples of 32"));
        }
        let row_bytes = [gate.row_bytes(shape.hidden)?, down.row_bytes(shape.ff)?];
        Ok(ExpertLayout { gate, down, row_bytes, hidden: shape.hidden, ff: shape.ff })
    }

    fn grids(&self, device: &Device) -> Result<Vec<Buffer<u32>>, DeviceError> {
        [self.gate, self.down].into_iter().map(|format| device.grids(format).map(|(grids, _)| grids)).collect()
    }

    /// The addresses of an expert's matrices, checked.
    fn addresses(&self, device: &Device, e: &ExpertWeights<'_>) -> Result<[u64; 3], DeviceError> {
        let [gate_row, down_row] = self.row_bytes;
        let gate = Size::product(&[self.ff, gate_row], "expert")?;
        let down = Size::product(&[self.hidden, down_row], "expert")?;
        let mut out = [0u64; 3];
        let parts = [(e.gate, gate, self.gate), (e.up, gate, self.gate), (e.down, down, self.down)];
        for ((address, (buffer, bytes, format)), offset) in out.iter_mut().zip(parts).zip(e.offsets) {
            device.owns(buffer, "expert weights")?;
            if Size::sum(&[offset, bytes], "expert")? > buffer.bytes() {
                return Err(DeviceError::argument("an expert matrix is too small"));
            }
            *address = buffer.address(offset);
            // (Processors load words from any address.)
            if !device.is_processor() && !address.is_multiple_of(format.alignment() as u64) {
                return Err(DeviceError::argument("misaligned expert matrix"));
            }
        }
        Ok(out)
    }

    /// Whether kernels can number the values of `rows` input rows, and of
    /// `slots` rows of either width.
    fn index(&self, rows: usize, slots: usize) -> Result<(), DeviceError> {
        for (rows, width) in [(rows, self.hidden), (slots, self.hidden), (slots, self.ff)] {
            Size::index(Size::product(&[rows, width], "expert rows")?, "expert rows")?;
        }
        Ok(())
    }

    /// Gate and up, and down, as products.
    fn products(&self, device: &Device, tokens: usize) -> Result<[ProductShape; 2], DeviceError> {
        let [gate_row, down_row] = self.row_bytes;
        let shape = |format: BlockFormat, rows: usize, columns: usize, row_bytes: usize| -> Result<_, DeviceError> {
            Ok(ProductShape {
                rows: Size::index(rows, "expert rows")?,
                columns: Size::index(columns, "expert columns")?,
                row_bytes: Size::index(row_bytes, "expert row")?,
                tokens: Size::index(tokens, "expert tokens")?,
                out_at: 0,
                out_row: Size::index(rows, "expert rows")?,
                grids: device.grids(format)?.1,
            })
        };
        Ok([shape(self.gate, self.ff, self.hidden, gate_row)?, shape(self.down, self.hidden, self.ff, down_row)?])
    }
}

/// The buffers a kernel reaches through a table of addresses, each once.
#[derive(Default)]
struct Reached<'a> {
    known: HashSet<(u64, usize)>,
    buffers: Vec<&'a Buffer<u8>>,
    /// The codebooks the matrices' types need.
    grids: Vec<Buffer<u32>>,
}

impl<'a> Reached<'a> {
    fn add(&mut self, weights: &ExpertWeights<'a>) {
        for buffer in [weights.gate, weights.up, weights.down] {
            if self.known.insert((buffer.address(0), buffer.memory().len())) {
                self.buffers.push(buffer.memory());
            }
        }
    }

    fn name_to(&self, kernel: &mut Invocation) {
        for buffer in &self.buffers {
            kernel.uses(buffer, Access::Read);
        }
        for grids in &self.grids {
            kernel.uses(grids, Access::Read);
        }
    }
}

/// `scratch[slot] = swiglu(gate x[rows[slot]], up x[rows[slot]])` for the
/// tiles of at most `N` slots: one tile along y, groups of `lanes` lanes a
/// row of the matrices.
#[kernel(workgroup = 128)]
fn few_gate_up<const N: usize>(
    experts: &[u64],
    tiles: &[ExpertTile],
    rows: &[u32],
    x: &[f32],
    shape: ProductShape,
    limit: f32,
    scratch: &mut [f32],
    #[constant] gated: bool,
    #[constant] format: BlockFormat,
    #[constant] share: Share,
    #[constant] lanes: u32,
) {
    let (row, part) = host!(FewRows::of(lanes));
    let tile = tiles[Group::id().y];
    // SAFETY: the host made the tables of matrices that it checked.
    let weights: Vec<Bytes> = host!(u32::from(!gated)..2)
        .map(|matrix| {
            let start = experts.at(tile.expert * 3 + matrix).get();
            unsafe { Bytes::at(start + row.min(shape.rows - 1) as u64 * shape.row_bytes as u64, shape.grids) }
        })
        .collect();
    let products = FewProducts::<N>::new(format, shape.columns, share, lanes);
    // Tokens the tile does not have read its first again.
    let starts: [Expr<u32>; N] = std::array::from_fn(|t| {
        let slot =
            Language::lt(host!(t as u32).constant(), tile.count).select::<u32>(tile.first + t as u32, tile.first);
        rows.at(slot).get() * products.stride()
    });
    // SAFETY: as above.
    let sums =
        unsafe { Language::unchecked(|| host!(products.compute(&weights, x, starts, Language::lt(row, shape.rows)))) };
    // (Without a gate both are the same, and only one is used.)
    let (gates, ups) = host!((sums[0], sums[sums.len() - 1]));
    if part == 0 && row < shape.rows {
        #[unroll]
        for (t, (gate, up)) in (0u32..).zip(gates.0.into_iter().zip(ups.0)) {
            if t < tile.count {
                scratch[(tile.first + t) * shape.rows + row] =
                    if gated { Activations::swiglu(gate, up, limit) } else { Activations::clamped_square(up) };
            }
        }
    }
}

/// `out[targets[slot]] = down scratch[slot]`, as [`few_gate_up`].
#[kernel(workgroup = 128)]
fn few_down<const N: usize>(
    experts: &[u64],
    tiles: &[ExpertTile],
    targets: &[u32],
    scratch: &[f32],
    shape: ProductShape,
    out: &mut [f32],
    #[constant] format: BlockFormat,
    #[constant] share: Share,
    #[constant] lanes: u32,
    #[constant] together: u32,
) {
    let (first_row, part) = host!(FewRows::of(lanes));
    let first_row = first_row * together;
    let tile = tiles[Group::id().y];
    let start = experts[tile.expert * 3 + 2];
    // SAFETY: the host made the tables of matrices that it checked.
    let weights: Vec<Bytes> = (0..together)
        .map(|r| (first_row + r).min(shape.rows - 1))
        .map(|row| unsafe { Bytes::at(start + row as u64 * shape.row_bytes as u64, shape.grids) })
        .collect();
    let products = FewProducts::<N>::new(format, shape.columns, share, lanes);
    let starts: [Expr<u32>; N] = std::array::from_fn(|t| {
        let slot =
            Language::lt(host!(t as u32).constant(), tile.count).select::<u32>(tile.first + t as u32, tile.first);
        slot * products.stride()
    });
    // SAFETY: as above.
    let sums = unsafe {
        Language::unchecked(|| host!(products.compute(&weights, scratch, starts, Language::lt(first_row, shape.rows))))
    };
    #[unroll]
    for (r, sums) in (0u32..).zip(sums) {
        if part == 0 && first_row + r < shape.rows {
            #[unroll]
            for (t, sum) in (0u32..).zip(sums.0) {
                if t < tile.count {
                    out[targets[tile.first + t] * shape.rows + first_row + r] = sum;
                }
            }
        }
    }
}

/// Whether a tile names an expert and slots that exist.
#[function]
fn is_valid(tile: ExpertTile, limits: TileLimits) -> bool {
    tile.expert < limits.experts
        && tile.count > 0
        && tile.count <= limits.slots
        && tile.first <= limits.slots - tile.count
}

/// [`few_gate_up`] for experts with many tokens, from the packed input rows
/// of the sorted slots. Workgroups along y take the tiles in turn, so that a
/// dispatch need not know how many there are.
#[kernel(workgroup = plan.threads())]
fn many_gate_up<S: Float>(
    experts: &[u64],
    tiles: &[ExpertTile],
    live: &[u32],
    limits: TileLimits,
    input: &[S],
    scales: &[f32],
    shape: ProductShape,
    limit: f32,
    scratch: &mut [f32],
    #[constant] gated: bool,
    #[constant] format: BlockFormat,
    #[constant] plan: ProductPlan,
) {
    let count = live[0].min(limits.tiles);
    for index in (Group::id().y..count).step_by(Group::count().y) {
        let tile = tiles[index];
        if is_valid(tile, limits) {
            let gate = tile.expert * 3;
            let (gate, up) = (experts.at(gate).get(), experts.at(gate + 1).get());
            let first_row = (limits.first_group + Group::id().x) * plan.rows();
            // SAFETY: the table holds matrices the host checked, and the
            // input has rows for whole tiles after its last slot.
            unsafe {
                Language::unchecked(|| {
                    if gated {
                        products_of_tile::<S, 2>(
                            Vector([gate, up]),
                            shape,
                            first_row,
                            input,
                            scales,
                            tile.first,
                            tile.count,
                            format,
                            plan,
                            plan.depth(32, 2),
                            |t, row, [gate, up]| {
                                scratch[(tile.first + t) * shape.rows + row] = Activations::swiglu(gate, up, limit)
                            },
                        );
                    } else {
                        products_of_tile::<S, 1>(
                            Vector([up]),
                            shape,
                            first_row,
                            input,
                            scales,
                            tile.first,
                            tile.count,
                            format,
                            plan,
                            plan.depth(32, 1),
                            |t, row, [up]| {
                                scratch[(tile.first + t) * shape.rows + row] = Activations::clamped_square(up)
                            },
                        );
                    }
                });
            }
        }
    }
}

/// [`few_down`] for experts with many tokens.
#[kernel(workgroup = plan.threads())]
fn many_down<S: Float>(
    experts: &[u64],
    tiles: &[ExpertTile],
    live: &[u32],
    limits: TileLimits,
    targets: &[u32],
    input: &[S],
    scales: &[f32],
    shape: ProductShape,
    out: &mut [f32],
    #[constant] format: BlockFormat,
    #[constant] plan: ProductPlan,
    #[constant] depth: u32,
) {
    let count = live[0].min(limits.tiles);
    for index in (Group::id().y..count).step_by(Group::count().y) {
        let tile = tiles[index];
        if is_valid(tile, limits) {
            let weights = Vector([experts.at(tile.expert * 3 + 2).get()]);
            // SAFETY: as in `many_gate_up`; targets are compared to the
            // rows of the output.
            unsafe {
                Language::unchecked(|| {
                    products_of_tile::<S, 1>(
                        weights,
                        shape,
                        (limits.first_group + Group::id().x) * plan.rows(),
                        input,
                        scales,
                        tile.first,
                        tile.count,
                        format,
                        plan,
                        depth,
                        |t, row, [value]| {
                            let target = targets[tile.first + t];
                            if target < limits.out_rows {
                                out[target * shape.rows + row] = value;
                            }
                        },
                    );
                });
            }
        }
    }
}

/// How [`choose_experts`] weighs what it chose.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
struct RoutingRule {
    epsilon: f32,
    scale: f32,
}

/// What [`choose_experts`] is compiled for.
#[derive(Clone, Copy, Debug)]
struct RoutingKind {
    experts: u32,
    top_k: u32,
    gating: Gating,
    normalize: bool,
    has_epsilon: bool,
    has_bias: bool,
    bias_on_logits: bool,
    /// Weights of a shared expert follow: 1, or the sigmoid of its logits.
    shared: bool,
    shared_logits: bool,
}

/// A number that orders scores: greater ones have greater numbers, the two
/// zeros the same, and NaN the least. 0 is left for experts that are taken.
#[function]
fn choice_order(score: f32) -> u32 {
    let bits = score.bitcast::<u32>();
    let magnitude = bits & 0x7FFF_FFFFu32;
    let ordered = if magnitude != 0 && (bits >> 31u32) == 1 { !bits } else { magnitude | 0x8000_0000u32 };
    if magnitude > 0x7F80_0000u32 { 1u32 } else { ordered }
}

/// One subgroup for each token, whose lanes hold the scores of its experts.
#[kernel(workgroup = 128)]
fn choose_experts(
    logits: &[f32],
    bias: &[f32],
    shared_logits: &[f32],
    tokens: u32,
    rule: RoutingRule,
    ids: &mut [u32],
    weights: &mut [f32],
    #[constant] kind: RoutingKind,
) {
    let (lanes, lane) = (Subgroup::size(), Subgroup::lane());
    let token = (Group::id().x * 128 + Local::index()) / lanes;
    let per_lane = host!(kind.experts.div_ceil(lanes));
    let inside = token < tokens;
    let row = if inside { token * kind.experts } else { 0u32 };
    // Each lane's experts and the logits they have.
    let own: Vec<Expr<u32>> = (0..per_lane).map(|i| lane + i * lanes).collect();
    let exists: Vec<Expr<bool>> = own.iter().copied().map(|e| e < kind.experts).collect();
    let found: Vec<Expr<f32>> = own
        .iter()
        .copied()
        .zip(exists.iter())
        .map(|(e, exists)| exists.select::<f32>(logits.at(row + e).get(), f32::NEG_INFINITY))
        .collect();
    let scores: Vec<Expr<f32>> = host!(match kind.gating {
        Gating::Softmax => {
            let top = Subgroup::max(found.iter().fold(f32::NEG_INFINITY.constant(), |top, v| top.max(*v)));
            let powers: Vec<Expr<f32>> =
                found.iter().zip(&exists).map(|(v, e)| e.select::<f32>((*v - top).exp(), 0.0)).collect();
            let sum = Subgroup::add(powers.iter().fold(0.0f32.constant(), |sum, v| sum + *v));
            powers.iter().map(|v| *v / sum).collect()
        }
        Gating::Sigmoid => found.iter().map(|v| Activations::sigmoid(*v)).collect(),
        Gating::SqrtSoftplus => found.iter().map(|v| Activations::softplus(*v).sqrt()).collect(),
    });
    // The order of each open expert; 0 once it is taken.
    let orders: Vec<Place<u32>> = host!(
        own.iter()
            .zip(&exists)
            .zip(if kind.bias_on_logits { &found } else { &scores })
            .map(|((e, exists), score)| {
                let choice = if kind.has_bias { *score + exists.select::<f32>(bias.at(*e).get(), 0.0) } else { *score };
                Flow::variable(exists.select::<u32>(choice_order(choice), 0u32))
            })
            .collect()
    );
    let mut chosen = [0.0f32; kind.top_k];
    let mut sum = 0.0f32;
    for slot in 0..kind.top_k {
        // The greatest order, then the lowest expert that has it.
        let mut best = 0u32;
        #[unroll]
        for order in orders.iter() {
            best = best.max(order.get());
        }
        let best = Subgroup::max(best);
        let mut expert = u32::MAX.constant();
        #[unroll]
        for (order, e) in orders.iter().zip(own.iter().copied()) {
            expert = expert.min(Language::eq(order.get(), best).select::<u32>(e, u32::MAX));
        }
        let expert = Subgroup::min(expert);
        let mut score = 0.0f32;
        #[unroll]
        for ((order, e), own) in orders.iter().zip(own.iter().copied()).zip(scores.iter().copied()) {
            if e == expert {
                score = own;
                order.set(0u32);
            }
        }
        // (One lane has it; the others add nothing.)
        let score = Subgroup::add(score);
        chosen[slot] = score;
        sum += score;
        if lane == 0 && inside {
            ids[token * kind.top_k + slot] = expert;
        }
    }
    if lane == 0 && inside {
        let divisor = if !kind.normalize {
            1.0f32.constant()
        } else if kind.has_epsilon {
            sum + rule.epsilon
        } else {
            sum.max(host!(2f32.powi(-14)))
        };
        for slot in 0..kind.top_k {
            weights[token * kind.top_k + slot] = chosen[slot] / divisor * rule.scale;
        }
        if kind.shared {
            weights[tokens * kind.top_k + token] =
                if kind.shared_logits { Activations::sigmoid(shared_logits[token]) } else { 1.0f32.constant() };
        }
    }
}

/// One workgroup: the slots of `ids` (`items` of them, `top_k` for each
/// token) sorted by expert, and tiles of at most `tile` slots of one expert.
/// The slots of an expert are in no particular order. Slots that name no
/// expert are left out.
#[kernel(workgroup = threads)]
fn sort_by_expert(
    ids: &[u32],
    items: u32,
    top_k: u32,
    max_tiles: u32,
    rows: &mut [u32],
    targets: &mut [u32],
    tiles: &mut [ExpertTile],
    live: &mut [u32],
    #[constant] experts: u32,
    #[constant] tile: u32,
    #[constant] threads: u32,
) {
    let me = Local::index();
    let counts = Group::shared::<u32>(experts);
    // The next free sorted slot of each expert, and its first tile.
    let next = Group::shared::<u32>(experts);
    let first_tiles = Group::shared::<u32>(experts);
    for e in (me..experts).step_by(threads) {
        counts[e] = 0;
    }
    Group::barrier();
    for i in (me..items).step_by(threads) {
        let e = ids[i];
        if e < experts {
            counts[e].atomic_add(1);
        }
    }
    Group::barrier();
    if me == 0 {
        let mut slot = 0u32;
        let mut made = 0u32;
        for e in 0..experts {
            next[e] = slot;
            first_tiles[e] = made;
            slot += counts[e];
            made += counts[e].div_ceil(tile);
        }
        live[0] = made.min(max_tiles);
    }
    Group::barrier();
    for e in (me..experts).step_by(threads) {
        for j in 0..counts[e].div_ceil(tile) {
            // (Beyond the last tile nothing is written.)
            tiles[first_tiles[e] + j] =
                ExpertTile { expert: e, first: next[e] + j * tile, count: (counts[e] - j * tile).min(tile) };
        }
    }
    Group::barrier();
    for i in (me..items).step_by(threads) {
        let e = ids[i];
        if e < experts {
            let slot = next[e].atomic_add(1);
            rows[slot] = i / top_k;
            targets[slot] = i;
        }
    }
}

/// The slots of each token summed in the order of its route. With `mixed`,
/// `places` tells for each slot which row of `others` holds it instead,
/// counted from 1.
#[kernel]
fn sum_slots(
    slots: &[f32],
    weights: &[f32],
    places: &[u32],
    others: &[f32],
    tokens: u32,
    top_k: u32,
    width: u32,
    out: &mut [f32],
    #[constant] mixed: bool,
    #[constant] shared: bool,
    #[constant] extra: bool,
) {
    let (i, token) = (Global::id().x, Global::id().y);
    let mut sum = 0.0f32;
    for s in 0..top_k {
        let slot = token * top_k + s;
        let weight = weights[slot];
        // Slots of weight 0 need not have been written.
        if weight != 0.0 {
            let place = if mixed { places[slot] } else { 0u32.constant() };
            let value = if place == 0 { slots[slot * width + i] } else { others[(place - 1) * width + i] };
            sum += weight * value;
        }
    }
    let routed = tokens * top_k;
    if shared {
        sum += weights[routed + token] * slots[(routed + token) * width + i];
    }
    if extra {
        let first = if shared { routed + tokens } else { routed };
        sum += slots[(first + token) * width + i];
    }
    out[token * width + i] = sum;
}

#[kernel]
fn gather(x: &[f32], rows: &[u32], width: u32, out: &mut [f32]) {
    let (i, row) = (Global::id().x, Global::id().y);
    out[row * width + i] = x[rows[row] * width + i];
}

#[kernel]
fn scatter(y: &[f32], rows: &[u32], width: u32, out: &mut [f32]) {
    let (i, row) = (Global::id().x, Global::id().y);
    out[rows[row] * width + i] = y[row * width + i];
}

/// The experts of a dispatch, and where their tokens are.
struct Tiles<'a> {
    experts: &'a Buffer<u64>,
    reached: &'a Reached<'a>,
    tiles: &'a DeviceBuffer,
    live: &'a DeviceBuffer,
    rows: &'a DeviceBuffer,
    targets: &'a DeviceBuffer,
    limits: TileLimits,
    plan: ProductPlan,
}

impl Device {
    /// Experts, and chosen experts per token, that [`Device::moe_route`] takes.
    pub const ROUTE_EXPERTS: usize = 1024;
    pub const ROUTE_TOP_K: usize = 32;

    /// Whether the kernels take experts of `shape`.
    pub fn takes_experts(shape: ExpertShape) -> bool {
        ExpertLayout::new(shape).is_ok()
    }

    /// Routed experts: for each job and each of its tokens `i`,
    /// `out[targets[i]] = expert(x[rows[i]])` (see [`ExpertGate`]).
    /// `x` has `n` rows of `shape.hidden`, `out` has `out_rows`; no output
    /// row may be written twice.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_experts(
        self: &Arc<Device>,
        shape: ExpertShape,
        jobs: &[ExpertJob<'_>],
        x: &DeviceBuffer,
        n: usize,
        gate: ExpertGate,
        out: &mut DeviceBuffer,
        out_rows: usize,
    ) -> Result<(), DeviceError> {
        let layout = ExpertLayout::new(shape)?;
        self.check_f32(x, Size::product(&[n, shape.hidden], "moe_experts")?, "moe_experts input")?;
        self.check_f32(out, Size::product(&[out_rows, shape.hidden], "moe_experts")?, "moe_experts output")?;
        layout.index(n, out_rows)?;
        gate.limit()?;
        let mut written: Vec<bool> = vec![false; out_rows];
        let mut addresses: Vec<u64> = Vec::with_capacity(3 * jobs.len());
        let mut reached = Reached { grids: layout.grids(self)?, ..Reached::default() };
        for job in jobs {
            addresses.extend(layout.addresses(self, &job.weights)?);
            reached.add(&job.weights);
            if job.rows.len() != job.targets.len() || job.rows.is_empty() {
                return Err(DeviceError::argument("moe_experts: a job without rows, or whose rows and targets differ"));
            }
            for (row, target) in job.rows.iter().zip(job.targets) {
                if *row >= n || written.get(*target).is_none_or(|written| *written) {
                    return Err(DeviceError::argument("moe_experts: a row out of range or written twice"));
                }
                written[*target] = true;
            }
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let experts = self.upload_temporary(&addresses)?;
        // Experts with few tokens and with many take different kernels.
        let few = self.expert_tokens();
        for many in [false, true] {
            let (mut rows, mut targets, mut tiles) = (Vec::<u32>::new(), Vec::<u32>::new(), Vec::<ExpertTile>::new());
            let wanted = || jobs.iter().enumerate().filter(|(_, job)| (job.rows.len() > few) == many);
            let plan = self.expert_plan(wanted().map(|(_, job)| job.rows.len()).sum(), wanted().count());
            let tile = if many { plan.tokens() as usize } else { few };
            // A graphics card computes tiles of all sizes at once, as if they were
            // of the largest. The processor would only waste time on tokens that
            // are not there: it takes those of each size after the other.
            let sizes = if many || !self.is_processor() { vec![tile] } else { Device::halves(tile) };
            let mut starts = vec![0];
            for size in &sizes {
                for (e, job) in wanted() {
                    let count = job.rows.len();
                    let done = if *size == tile { 0 } else { count - count % (size * 2) };
                    let end = if sizes.len() == 1 { count } else { count - count % size };
                    let (some_rows, some_targets) = (&job.rows[done..end], &job.targets[done..end]);
                    for (some_rows, some_targets) in some_rows.chunks(*size).zip(some_targets.chunks(*size)) {
                        let first = Size::index(rows.len(), "slots")?;
                        let count = Size::index(some_rows.len(), "count")?;
                        tiles.push(ExpertTile { expert: Size::index(e, "expert")?, first, count });
                        for (row, target) in some_rows.iter().zip(some_targets) {
                            rows.push(Size::index(*row, "row")?);
                            targets.push(Size::index(*target, "target")?);
                        }
                    }
                }
                starts.push(tiles.len());
            }
            if tiles.is_empty() {
                continue;
            }
            let count = Size::index(tiles.len(), "tiles")?;
            let most = tiles.iter().map(|tile| tile.count as usize).max().unwrap_or(1);
            let limits = TileLimits {
                experts: Size::index(jobs.len(), "experts")?,
                slots: Size::index(rows.len(), "slots")?,
                tiles: count,
                out_rows: Size::index(out_rows, "output rows")?,
                first_group: 0,
            };
            let lists = Tiles {
                experts: &experts.typed(addresses.len())?,
                reached: &reached,
                tiles: &self.upload_temporary(&tiles)?,
                live: &self.upload_temporary(&[count])?,
                rows: &self.upload_temporary(&rows)?,
                targets: &self.upload_temporary(&targets)?,
                limits,
                plan,
            };
            if many {
                self.many_experts(&layout, &lists, x, gate, out, count)?;
            } else {
                let ranges = starts.windows(2).map(|range| range[0]..range[1]);
                let sizes: Vec<_> = sizes.iter().map(|size| *size.min(&most)).zip(ranges).collect();
                self.few_experts(&layout, &lists, (x, n), gate, out, &sizes)?;
            }
        }
        Ok(())
    }

    /// Tokens of one expert that share a read of its weights when they are
    /// few; experts with more go to the kernels of many tokens.
    pub fn expert_tokens(&self) -> usize {
        self.plan.few_tokens()
    }

    /// How the matrix units compute `slots` tokens of `experts` experts. The
    /// last tile of each is part empty: half the average is what counts.
    fn expert_plan(&self, slots: usize, experts: usize) -> ProductPlan {
        self.plan.for_tokens(slots / experts.max(1) / 2)
    }

    /// `size` (a power of two) and its halves down to 1.
    fn halves(size: usize) -> Vec<usize> {
        (0..=size.ilog2()).rev().map(|power| 1 << power).collect()
    }

    /// Tiles of a few tokens each (up to [`Device::expert_tokens`]): ranges of the
    /// tiles, with the most tokens of one.
    fn few_experts(
        self: &Arc<Device>,
        layout: &ExpertLayout,
        lists: &Tiles<'_>,
        (x, n): (&DeviceBuffer, usize),
        gate: ExpertGate,
        out: &mut DeviceBuffer,
        sizes: &[(usize, Range<usize>)],
    ) -> Result<(), DeviceError> {
        let slots = lists.limits.slots as usize;
        let [gate_up, down] = layout.products(self, slots)?;
        self.spend(&[3, layout.hidden, layout.ff, slots])?;
        let scratch = self.alloc(Size::product(&[slots, layout.ff, 4], "moe_experts scratch")?)?;
        let (tiles, output) = (lists.tiles.typed(lists.limits.tiles as usize)?, out.floats()?);
        let (rows, targets, middle) = (lists.rows.words(slots)?, lists.targets.words(slots)?, scratch.floats()?);
        const TOGETHER: u32 = 2;
        macro_rules! of {
            ($most:ident $kernel:ident $arguments:tt) => {
                of!(@ $most $kernel $arguments 1 2 4 8)
            };
            (@ $most:ident $kernel:ident $arguments:tt $($n:literal)*) => {
                match $most {
                    $(..=$n => $kernel::<$n> $arguments,)*
                    _ => return Err(DeviceError::argument("experts: too many tokens in a tile")),
                }
            };
        }
        let run = |mut kernel: Invocation, rows: u32, lanes: u32, tiles: usize| {
            lists.reached.name_to(&mut kernel);
            let groups = [(rows * lanes).div_ceil(128), tiles as u32, 1];
            self.run(kernel, Dispatch::Groups(groups))
        };
        let (share, lanes) = (self.plan.few_share(layout.gate), self.plan.lanes_for_row(layout.hidden));
        let input = self.few_inputs(x, n, layout.hidden, share)?;
        let input = input.floats()?;
        let (limit, gated) = (gate.limit()?, gate.is_gated());
        for (most, range) in sizes.iter().filter(|(_, range)| !range.is_empty()) {
            let (most, tiles) = (*most, tiles.slice(range.clone()));
            let kernel = of!(most few_gate_up(
                lists.experts,
                &tiles,
                &rows,
                &input,
                gate_up,
                limit,
                &middle,
                gated,
                layout.gate,
                share,
                lanes
            ));
            run(kernel, gate_up.rows, lanes, range.len())?;
        }
        let (share, lanes) = (self.plan.few_share(layout.down), self.plan.lanes_for_row(layout.ff));
        let input = self.few_inputs(&scratch, slots, layout.ff, share)?;
        let input = input.floats()?;
        for (most, range) in sizes.iter().filter(|(_, range)| !range.is_empty()) {
            let (most, tiles) = (*most, tiles.slice(range.clone()));
            let kernel = of!(most few_down(
                lists.experts,
                &tiles,
                &targets,
                &input,
                down,
                &output,
                layout.down,
                share,
                lanes,
                TOGETHER
            ));
            run(kernel, down.rows.div_ceil(TOGETHER), lanes, range.len())?;
        }
        Ok(())
    }

    /// Tiles of up to the plan's tokens, taken in turn by `across`
    /// workgroups for each part of the matrices' rows.
    fn many_experts(
        self: &Arc<Device>,
        layout: &ExpertLayout,
        lists: &Tiles<'_>,
        x: &DeviceBuffer,
        gate: ExpertGate,
        out: &mut DeviceBuffer,
        across: u32,
    ) -> Result<(), DeviceError> {
        let slots = lists.limits.slots as usize;
        let [gate_up, down] = layout.products(self, slots)?;
        let (experts, limits) = (lists.experts, lists.limits);
        let (tiles, live) = (lists.tiles.typed(limits.tiles as usize)?, lists.live.words(1)?);
        let rows = lists.rows.words(slots)?;
        let scratch = self.alloc(Size::product(&[slots, layout.ff, 4], "moe_experts scratch")?)?;

        let plan = lists.plan;
        let inputs = self.pack_inputs(x, Some(&rows), slots, layout.hidden, plan, plan.tokens() as usize)?;
        let (scales, middle) = (inputs.scales.floats()?, scratch.floats()?);
        let (limit, gated) = (gate.limit()?, gate.is_gated());
        let gate_up_of = |limits: TileLimits| {
            if inputs.halves {
                let values = inputs.values.typed::<half::f16>(inputs.values.bytes() / 2)?;
                Ok(many_gate_up(
                    experts,
                    &tiles,
                    &live,
                    limits,
                    &values,
                    &scales,
                    gate_up,
                    limit,
                    &middle,
                    gated,
                    layout.gate,
                    plan,
                ))
            } else {
                let values = inputs.values.floats()?;
                Ok(many_gate_up(
                    experts,
                    &tiles,
                    &live,
                    limits,
                    &values,
                    &scales,
                    gate_up,
                    limit,
                    &middle,
                    gated,
                    layout.gate,
                    plan,
                ))
            }
        };
        let matrices = if gated { 2 } else { 1 };
        self.run_by_rows(lists, layout.ff, &[matrices, layout.hidden, slots], across, gate_up_of)?;
        drop(inputs);

        let inputs = self.pack_inputs(&scratch, None, slots, layout.ff, plan, plan.tokens() as usize)?;
        let (scales, targets) = (inputs.scales.floats()?, lists.targets.words(slots)?);
        let (output, format, depth) = (out.floats()?, layout.down, plan.depth(layout.ff, 1));
        let down_of = |limits: TileLimits| {
            if inputs.halves {
                let values = inputs.values.typed::<half::f16>(inputs.values.bytes() / 2)?;
                Ok(many_down(
                    experts, &tiles, &live, limits, &targets, &values, &scales, down, &output, format, plan, depth,
                ))
            } else {
                let values = inputs.values.floats()?;
                Ok(many_down(
                    experts, &tiles, &live, limits, &targets, &values, &scales, down, &output, format, plan, depth,
                ))
            }
        };
        self.run_by_rows(lists, layout.hidden, &[layout.ff, slots], across, down_of)
    }

    /// Runs what `kernel` gives for the `rows` rows of matrices, each of which takes the product of
    /// `factors` multiplications: in several dispatches where one would take too long.
    fn run_by_rows(
        &self,
        lists: &Tiles<'_>,
        rows: usize,
        factors: &[usize],
        across: u32,
        kernel: impl Fn(TileLimits) -> Result<Invocation, DeviceError>,
    ) -> Result<(), DeviceError> {
        let of_group = lists.plan.rows() as usize;
        for part in Device::portions(rows, of_group, factors) {
            let first_group = Size::index(part.start / of_group, "expert rows")?;
            let mut kernel = kernel(TileLimits { first_group, ..lists.limits })?;
            lists.reached.name_to(&mut kernel);
            self.spend(&[&[part.len()], factors].concat())?;
            let groups = Size::index(part.len().div_ceil(of_group), "expert rows")?;
            self.run(kernel, Dispatch::Groups([groups, across, 1]))?;
        }
        Ok(())
    }

    /// The routes of `n` tokens from their router `logits` (n rows of
    /// `routing.experts`). With `shared`, the weights also hold a shared
    /// expert's per token: the sigmoid of its gate logit (`Some`: n values),
    /// or 1 (`None`), as [`Device::moe_combine`] reads them. The host waits for
    /// nothing.
    pub fn moe_route(
        self: &Arc<Device>,
        logits: &DeviceBuffer,
        n: usize,
        routing: &ExpertRouting<'_>,
        shared: Option<Option<&DeviceBuffer>>,
    ) -> Result<DeviceRoutes, DeviceError> {
        let (experts, k) = (routing.experts, routing.top_k);
        if n == 0 || experts == 0 || experts > Device::ROUTE_EXPERTS || k == 0 || k > experts || k > Device::ROUTE_TOP_K
        {
            return Err(DeviceError::argument("moe_route: unsupported tokens, experts or top_k"));
        }
        let values = Size::product(&[n, experts], "moe_route")?;
        self.check_f32(logits, values, "moe_route logits")?;
        Size::index(values, "moe_route logits")?;
        if let Some(bias) = routing.bias {
            self.check_f32(bias, experts, "moe_route bias")?;
        }
        if let Some(Some(gate)) = shared {
            self.check_f32(gate, n, "moe_route shared gate")?;
        }
        let slots = Size::product(&[n, k], "moe_route")?;
        let weighted = Size::sum(&[slots, if shared.is_some() { n } else { 0 }], "moe_route weights")?;
        let (ids, weights) = (self.alloc(slots * 4)?, self.alloc(weighted * 4)?);
        let kind = RoutingKind {
            experts: experts as u32,
            top_k: k as u32,
            gating: routing.gating,
            normalize: routing.normalize,
            has_epsilon: routing.normalize_epsilon.is_some(),
            has_bias: routing.bias.is_some(),
            bias_on_logits: routing.bias_on_logits,
            shared: shared.is_some(),
            shared_logits: shared.is_some_and(|logits| logits.is_some()),
        };
        let rule = RoutingRule { epsilon: routing.normalize_epsilon.unwrap_or(0.0), scale: routing.scale };
        let unused = self.unused()?;
        let bias = routing.bias.map(DeviceBuffer::floats).transpose()?;
        let gate = shared.flatten().map(DeviceBuffer::floats).transpose()?;
        let kernel = choose_experts(
            &logits.typed(values)?,
            bias.as_ref().unwrap_or(&unused),
            gate.as_ref().unwrap_or(&unused),
            Size::index(n, "n")?,
            rule,
            &ids.words(slots)?,
            &weights.typed(weighted)?,
            kind,
        );
        let groups = Size::index(n, "n")?.div_ceil(128 / self.info().subgroup_size);
        self.run(kernel, Dispatch::Groups([groups, 1, 1]))?;
        Ok(DeviceRoutes { ids, weights, n, top_k: k, experts })
    }

    /// The slots of `routes` sorted by expert, for
    /// [`Device::moe_experts_listed`]. The host waits for nothing.
    pub fn expert_lists(self: &Arc<Device>, routes: &DeviceRoutes) -> Result<ExpertLists, DeviceError> {
        self.owns(&routes.ids, "expert_lists routes")?;
        let (n, k, experts) = (routes.n, routes.top_k, routes.experts);
        let slots = Size::product(&[n, k], "expert_lists")?;
        let plan = self.expert_plan(slots, experts);
        let tile = plan.tokens();
        // An expert of c slots has at most c / tile + 1 tiles.
        let max_tiles = slots / tile as usize + experts.min(slots);
        let (rows, targets) = (self.alloc(slots * 4)?, self.alloc(slots * 4)?);
        let tiles = self.alloc(Size::product(&[max_tiles, size_of::<ExpertTile>()], "expert_lists")?)?;
        let live = self.alloc(4)?;
        let threads = self.info().max_workgroup_invocations.min(1024);
        let threads = threads / self.info().subgroup_size * self.info().subgroup_size;
        let kernel = sort_by_expert(
            &routes.ids.words(slots)?,
            Size::index(slots, "slots")?,
            Size::index(k, "k")?,
            Size::index(max_tiles, "tiles")?,
            &rows.words(slots)?,
            &targets.words(slots)?,
            &tiles.typed(max_tiles)?,
            &live.words(1)?,
            Size::index(experts, "experts")?,
            tile,
            threads,
        );
        self.run(kernel, Dispatch::Groups([1; 3]))?;
        Ok(ExpertLists { rows, targets, tiles, live, max_tiles, slots, experts, tokens: n, plan })
    }

    /// The routed experts of `lists` applied to their tokens of `x`, each
    /// slot's result written to its row of `out` (`out_rows` rows, at least
    /// the slots): `experts` holds every expert of the routes, in order, all
    /// of `shape`. The host waits for nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_experts_listed(
        self: &Arc<Device>,
        shape: ExpertShape,
        experts: &[ExpertWeights<'_>],
        lists: &ExpertLists,
        x: &DeviceBuffer,
        gate: ExpertGate,
        out: &mut DeviceBuffer,
        out_rows: usize,
    ) -> Result<(), DeviceError> {
        let layout = ExpertLayout::new(shape)?;
        if experts.len() != lists.experts || out_rows < lists.slots {
            return Err(DeviceError::argument("moe_experts_listed: experts or output rows do not match the lists"));
        }
        self.owns(&lists.rows, "moe_experts_listed lists")?;
        gate.limit()?;
        let hidden = shape.hidden;
        layout.index(lists.tokens, out_rows)?;
        self.check_f32(x, Size::product(&[lists.tokens, hidden], "moe_experts_listed")?, "moe_experts_listed input")?;
        self.check_f32(out, Size::product(&[out_rows, hidden], "moe_experts_listed")?, "moe_experts_listed output")?;
        let mut addresses: Vec<u64> = Vec::with_capacity(3 * experts.len());
        let mut reached = Reached { grids: layout.grids(self)?, ..Reached::default() };
        for expert in experts {
            addresses.extend(layout.addresses(self, expert)?);
            reached.add(expert);
        }
        let table = self.upload_temporary(&addresses)?;
        let limits = TileLimits {
            experts: Size::index(experts.len(), "experts")?,
            slots: Size::index(lists.slots, "slots")?,
            tiles: Size::index(lists.max_tiles, "tiles")?,
            out_rows: Size::index(out_rows, "output rows")?,
            first_group: 0,
        };
        let tiles = Tiles {
            experts: &table.typed(addresses.len())?,
            reached: &reached,
            tiles: &lists.tiles,
            live: &lists.live,
            rows: &lists.rows,
            targets: &lists.targets,
            limits,
            plan: lists.plan,
        };
        // Enough workgroups to fill the device, each taking tiles in turn.
        const ACROSS: usize = 64;
        self.many_experts(&layout, &tiles, x, gate, out, lists.max_tiles.min(ACROSS) as u32)
    }

    /// `out[t] = sum_s weights[t, s] * slots[t, s]` for `n` tokens of `k`
    /// slots (slots of weight 0 are skipped, so they need not be written);
    /// with `shared`, `+ weights[n * k + t] * slots[n * k + t]`; with
    /// `extra`, `+` one more row per token after those.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine(
        &self,
        slots: &DeviceBuffer,
        weights: &DeviceBuffer,
        shared: bool,
        extra: bool,
        n: usize,
        k: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.sum_slots(slots, weights, None, [shared, extra], [n, k, width], out)
    }

    /// [`Device::moe_combine`] of rows computed on the device and on the host,
    /// summed in the order of the route all the same: each present row of
    /// `host` (one entry for each routed slot) replaces the device's.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_rows(
        self: &Arc<Device>,
        slots: &DeviceBuffer,
        weights: &[f32],
        host: &[Option<&[f32]>],
        shared: bool,
        n: usize,
        k: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        if weights.len() != Size::sum(&[host.len(), if shared { n } else { 0 }], "moe_combine_rows")? {
            return Err(DeviceError::argument("moe_combine_rows: a weight for each slot"));
        }
        if host.len() != Size::product(&[n, k], "moe_combine_rows")? || host.is_empty() {
            return Err(DeviceError::argument("moe_combine_rows: invalid route shape"));
        }
        let mut places: Vec<u32> = Vec::with_capacity(host.len());
        let mut others: Vec<f32> = Vec::new();
        let mut next = 0u32;
        for row in host {
            places.push(match row {
                Some(row) if row.len() != width => {
                    return Err(DeviceError::argument("moe_combine_rows: invalid host row"));
                }
                Some(row) => {
                    others.extend_from_slice(row);
                    next += 1;
                    next
                }
                None => 0,
            });
        }
        let weights = self.upload_f32(weights)?;
        if others.is_empty() {
            return self.sum_slots(slots, &weights, None, [shared, false], [n, k, width], out);
        }
        let (places, others) = (self.upload_temporary(&places)?, self.upload_f32(&others)?);
        self.sum_slots(slots, &weights, Some((&places, &others)), [shared, false], [n, k, width], out)
    }

    fn sum_slots(
        &self,
        slots: &DeviceBuffer,
        weights: &DeviceBuffer,
        mixed: Option<(&DeviceBuffer, &DeviceBuffer)>,
        [shared, extra]: [bool; 2],
        [n, k, width]: [usize; 3],
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let routed = Size::product(&[n, k], "moe_combine")?;
        let weighted = Size::sum(&[routed, if shared { n } else { 0 }], "moe_combine")?;
        let rows = Size::sum(&[weighted, if extra { n } else { 0 }], "moe_combine")?;
        let (values, results) =
            (Size::product(&[rows, width], "moe_combine")?, Size::product(&[n, width], "moe_combine")?);
        if values == 0 || k == 0 {
            return Err(DeviceError::argument("moe_combine: sizes"));
        }
        self.check_f32(slots, values, "moe_combine slots")?;
        self.check_f32(weights, weighted, "moe_combine weights")?;
        self.check_f32(out, results, "moe_combine output")?;
        Size::index(values, "moe_combine slots")?;
        let unused = self.unused()?;
        let (places, others) = match mixed {
            Some((places, others)) => (places.words(routed)?, others.floats()?),
            None => (unused.cast()?, unused),
        };
        let (tokens, columns) = (Size::index(n, "n")?, Size::index(width, "width")?);
        let kernel = sum_slots(
            &slots.typed(values)?,
            &weights.typed(weighted)?,
            &places,
            &others,
            tokens,
            Size::index(k, "k")?,
            columns,
            &out.typed(results)?,
            mixed.is_some(),
            shared,
            extra,
        );
        self.run(kernel, [columns, tokens].into())
    }

    /// Row indices for [`Device::gather_rows`] and [`Device::scatter_rows`]: each
    /// must be below `limit`.
    pub fn upload_rows(self: &Arc<Device>, rows: &[usize], limit: usize) -> Result<RowIndices, DeviceError> {
        if let Some(bad) = rows.iter().find(|row| **row >= limit) {
            return Err(DeviceError::argument(format!("row {bad} of {limit}")));
        }
        let mut indices: Vec<u32> = rows.iter().map(|row| Size::index(*row, "row")).collect::<Result<_, _>>()?;
        let buffer = self.upload_temporary(&indices)?;
        indices.sort_unstable();
        let distinct = indices.windows(2).all(|pair| pair[0] != pair[1]);
        Ok(RowIndices { buffer, count: rows.len(), limit, distinct })
    }

    /// `out[i] = x[rows[i]]` for the rows of `width`; `x` has `rows.limit` rows.
    pub fn gather_rows(
        &self,
        x: &DeviceBuffer,
        rows: &RowIndices,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.move_rows((x, rows.limit), (out, rows.count), rows, width, gather)
    }

    /// `out[rows[i]] = y[i]` for the rows of `width`; `out` has `rows.limit`
    /// rows. No row may be written twice.
    pub fn scatter_rows(
        &self,
        y: &DeviceBuffer,
        rows: &RowIndices,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        if !rows.distinct {
            return Err(DeviceError::argument("scatter_rows: duplicate destination"));
        }
        self.move_rows((y, rows.count), (out, rows.limit), rows, width, scatter)
    }

    fn move_rows(
        &self,
        (from, from_rows): (&DeviceBuffer, usize),
        (to, to_rows): (&mut DeviceBuffer, usize),
        rows: &RowIndices,
        width: usize,
        kernel: fn(&Buffer<f32>, &Buffer<u32>, u32, &Buffer<f32>) -> Invocation,
    ) -> Result<(), DeviceError> {
        self.owns(&rows.buffer, "row indices")?;
        let (read, written) = (Size::product(&[from_rows, width], "rows")?, Size::product(&[to_rows, width], "rows")?);
        self.check_f32(from, read, "source rows")?;
        self.check_f32(to, written, "destination rows")?;
        if rows.count == 0 || width == 0 {
            return Ok(());
        }
        Size::index(read.max(written), "rows")?;
        let columns = Size::index(width, "width")?;
        let kernel = kernel(&from.typed(read)?, &rows.buffer.words(rows.count)?, columns, &to.typed(written)?);
        self.run(kernel, [columns, Size::index(rows.count, "rows")?].into())
    }
}
