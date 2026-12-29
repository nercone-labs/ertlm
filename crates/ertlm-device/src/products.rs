//! Products of weight matrices with activations.

use ertlm_quant::GGMLType;
use mibri::ir::{Scalar, TileShape};
use mibri::kernel::{Expr, Float, KernelRange, Tile, Vector, View};
use mibri::prelude::*;
use mibri::{Buffer, DeviceKind, half};

use crate::blocks::{BlockFormat, Bytes, CodedInputs, CodedRuns, Grids, Run, RunValues, Share};
use crate::device::Device;
use crate::error::{DeviceError, Size};
use crate::memory::DeviceBuffer;

/// How products of many tokens are divided into workgroups on a device. Each
/// workgroup unpacks some rows of weights once for all of its tokens.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProductPlan {
    /// The matrix units' shape, if the device has any the kernels can use.
    pub tile: Option<TileShape>,
    pub lanes: u32,
    /// How lanes that work together divide the values of weights.
    pub share: Share,
    /// Whether inputs may be rounded to eight bits where that is faster.
    codes_inputs: bool,
    /// Parts along the rows of weights and the tokens. A part is a
    /// subgroup's with matrix units, else an invocation's.
    row_parts: u32,
    token_parts: u32,
    /// Rows and tokens of a part.
    part_rows: u32,
    part_tokens: u32,
    /// The most invocations of a workgroup.
    invocations: u32,
}

impl ProductPlan {
    /// Rows, and at most as many tokens, that a subgroup computes with
    /// matrix units.
    const SLICE: u32 = 32;
    /// Rows and tokens that an invocation computes without.
    const MICRO: u32 = 4;
    /// Tiles of tokens that a thread of a processor computes with the rows it
    /// unpacked, at most.
    const TOKEN_TILES: u32 = 16;

    pub fn new(device: &mibri::Device, exact: bool) -> ProductPlan {
        let info = device.info();
        let lanes = info.subgroup_size;
        let general = ProductPlan::general(lanes, info.max_workgroup_invocations);
        let tiles = &device.backend().target().tiles;
        if info.kind == DeviceKind::CPU {
            // A workgroup is one subgroup, which needs no barriers. (Halves
            // would only be converted.)
            let whole = |shape: &&TileShape| {
                shape.a == Scalar::F32 && shape.b == Scalar::F32 && shape.inner.is_multiple_of(Run::LENGTH as u32)
            };
            let share = Share::Values(lanes);
            return match tiles.iter().find(whole).copied() {
                Some(tile) => ProductPlan {
                    tile: Some(tile),
                    share,
                    codes_inputs: !exact,
                    row_parts: 1,
                    token_parts: 1,
                    part_rows: tile.columns,
                    part_tokens: tile.rows * ProductPlan::TOKEN_TILES,
                    ..general
                },
                None => ProductPlan { share, codes_inputs: !exact, ..general },
            };
        }
        // Sums of 16 bits would lose too much: only units that add up in f32.
        let usable = |shape: &&TileShape| {
            shape.accumulator == Scalar::F32
                && shape.a == shape.b
                && (shape.a == Scalar::F32 || info.float16)
                && [shape.rows, shape.inner, shape.columns].iter().all(|n| [8, 16].contains(n))
        };
        let tile = tiles.iter().filter(usable).min_by_key(|shape| shape.a.size()).copied();
        if tile.is_some() && 8 * lanes <= info.max_workgroup_invocations {
            let part = ProductPlan::SLICE;
            return ProductPlan { tile, row_parts: 1, token_parts: 2, part_rows: part, part_tokens: part, ..general };
        }
        general
    }

    fn general(lanes: u32, invocations: u32) -> ProductPlan {
        let side: u32 = if invocations >= 256 { 16 } else { 8 };
        let part = ProductPlan::MICRO;
        ProductPlan {
            tile: None,
            lanes,
            share: Share::Runs,
            codes_inputs: false,
            row_parts: side,
            token_parts: side,
            part_rows: part,
            part_tokens: part,
            invocations,
        }
    }

    /// Rows of weights a workgroup computes.
    pub fn rows(&self) -> u32 {
        self.row_parts * self.part_rows
    }

    /// Tokens a workgroup computes.
    pub fn tokens(&self) -> u32 {
        self.token_parts * self.part_tokens
    }

    /// Invocations of a workgroup.
    pub fn threads(&self) -> u32 {
        self.row_parts * self.token_parts * if self.tile.is_some() { self.lanes } else { 1 }
    }

    /// The most tokens for which rows are unpacked by subgroups on their own.
    /// Matrix units are faster from there on (measured on an RX 9060 XT and
    /// an M5).
    pub fn few_tokens(&self) -> usize {
        if self.tile.is_some() { 4 } else { 8 }
    }

    /// The plan without matrix units.
    pub fn exact(self) -> ProductPlan {
        if self.takes_halves() { ProductPlan::general(self.lanes, self.invocations) } else { self }
    }

    /// Lanes that compute the products of a row of `columns` values together.
    pub fn lanes_for_row(&self, columns: usize) -> u32 {
        match self.share {
            // As many as the row has runs.
            Share::Runs => (columns / Run::LENGTH).next_power_of_two().min(self.lanes as usize) as u32,
            Share::Values(_) | Share::Words => self.lanes,
        }
    }

    /// Whether products with few tokens may round their inputs to eight bits.
    pub fn codes_inputs(&self) -> bool {
        self.codes_inputs
    }

    /// How lanes divide the rows of a type in products with few tokens. With
    /// [`Share::Words`] the inputs are [`Codes`](CodedInputs) too: processors
    /// multiply integers of eight bits several times as fast as floats.
    pub fn few_share(&self, format: BlockFormat) -> Share {
        match self.share {
            Share::Values(Share::WORDS) if self.codes_inputs && format.is_coded() => Share::Words,
            share => share,
        }
    }

    /// Rows of packed inputs are filled up with zeros to a multiple of this.
    fn padding(&self) -> u32 {
        let run = Run::LENGTH as u32;
        let least = if matches!(self.share, Share::Values(_)) { CodedRuns::VALUES } else { run };
        self.tile.map_or(run, |tile| tile.inner.max(least))
    }

    /// Runs of a row that an invocation unpacks at a time: those that eight
    /// lanes compute the scales of together.
    fn unpacked_runs(&self, format: BlockFormat) -> u32 {
        if self.share == Share::Values(8) && self.tile.is_some() && format.is_coded() { 8 } else { 1 }
    }

    /// From one row of packed inputs of `columns` values to the next.
    fn stride(&self, columns: Expr<u32>) -> Expr<u32> {
        match self.padding() {
            // (The columns are whole runs.)
            padding if padding == Run::LENGTH as u32 => columns,
            padding => columns.div_ceil(padding) * padding,
        }
    }

    /// The plan for `tokens` tokens in all: small workgroups where larger
    /// ones would compute mostly nothing, and larger ones, which use what
    /// they unpack for more tokens and what they read of these for more rows,
    /// where large matrix units gain by it (measured with 2048 tokens: 36 to
    /// 45 TFLOPS on an RX 9060 XT, while an M5 loses a tenth).
    pub fn for_tokens(self, tokens: usize) -> ProductPlan {
        let Some(tile) = self.tile else { return self };
        const SLICE: usize = ProductPlan::SLICE as usize;
        if self.share != Share::Runs {
            let tiles = tokens.div_ceil(tile.rows as usize).next_power_of_two().min(ProductPlan::TOKEN_TILES as usize);
            return ProductPlan { part_tokens: tile.rows * tiles as u32, ..self };
        }
        match tokens {
            ..17 => ProductPlan { token_parts: 1, part_tokens: 16, ..self },
            17..=SLICE => ProductPlan { token_parts: 1, ..self },
            _ if tokens > 2 * SLICE && tile.rows == 16 => {
                ProductPlan { token_parts: 4, part_rows: 2 * ProductPlan::SLICE, ..self }
            }
            _ => self,
        }
    }

    /// Whether the matrix units take their factors as `f16`.
    pub fn takes_halves(&self) -> bool {
        self.tile.is_some_and(|shape| shape.a == Scalar::F16)
    }

    /// Columns the kernels unpack at a time.
    pub fn depth(&self, columns: usize, matrices: u32) -> u32 {
        if self.share != Share::Runs && self.tile.is_some() {
            return self.padding();
        }
        // Halves take half the memory of a workgroup.
        if self.takes_halves() && matrices == 1 && columns.is_multiple_of(64) { 64 } else { 32 }
    }
}

/// How rows that the lanes of a subgroup read at the same time lie in shared
/// memory.
pub(crate) struct Lines;

impl Lines {
    /// From one row of `length` values to the next. The memory is made of
    /// banks that serve one lane at a time, and with rows of a power of two
    /// all lanes would ask the same bank. The gap is what a lane reads at
    /// once (measured with gaps of 0 to 24 values: 20 to 34 TFLOPS on an RX
    /// 9060 XT, 2.7 to 3.1 on an M5).
    pub const fn apart(length: u32) -> u32 {
        length + 8
    }
}

/// The sizes of a product.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
pub(crate) struct ProductShape {
    pub rows: u32,
    pub columns: u32,
    pub row_bytes: u32,
    pub tokens: u32,
    /// Where a token's results go: from this value of an output row of so many.
    pub out_at: u32,
    pub out_row: u32,
    /// The address of the codebooks some types need.
    pub grids: u64,
}

/// One matrix of a [`Device::products`]: `out[t, at + r] = weights[r] · x[t]`.
pub struct Product<'a> {
    pub weights: &'a DeviceBuffer,
    /// Where the matrix starts in `weights`, in bytes.
    pub offset: usize,
    pub rows: usize,
    pub out: &'a mut DeviceBuffer,
    /// The first value of each output row the matrix gives, and the values
    /// of an output row: for matrices whose rows lie in several places.
    pub out_at: usize,
    pub out_row: usize,
}

impl<'a> Product<'a> {
    /// A whole matrix, whose results fill the output rows.
    pub fn new(weights: &'a DeviceBuffer, rows: usize, out: &'a mut DeviceBuffer) -> Product<'a> {
        Product { weights, offset: 0, rows, out, out_at: 0, out_row: rows }
    }
}

/// Factors of the matrix units: weights are multiplied by
/// [`Factor::WEIGHTS`] when they become `f16`, which keeps the precision of
/// those from about 2^-20 to 2^10. Larger ones overflow, which is seen in
/// the result (see `products_of_tile`).
struct Factor;

impl Factor {
    const WEIGHTS: f32 = 64.0;
    /// The largest magnitude of a token's activations lies in [2^13, 2^14)
    /// once they are `f16`.
    const EXPONENT: i32 = 14;

    fn is_half<S: Float>() -> bool {
        S::SCALAR == Scalar::F16
    }

    /// What weights are multiplied by to become `S`.
    fn of<S: Float>() -> f32 {
        if Factor::is_half::<S>() { Factor::WEIGHTS } else { 1.0 }
    }

    /// 2 to the power of `exponent` (-126 to 127).
    fn power(exponent: Expr<i32>) -> Expr<f32> {
        ((exponent + 127) << 23i32).bitcast::<f32>()
    }

    /// The exponent of the power of two that a row of largest magnitude
    /// `most` is divided by. A row of zeros or with infinities stays as it is.
    fn exponent(most: Expr<f32>) -> Expr<i32> {
        let bits = (most.bitcast::<u32>() >> 23u32).cast::<i32>() & 255i32;
        let exponent = (bits - 126 - Factor::EXPONENT).max(-100);
        (Language::gt(most, 0.0f32) & Language::lt(most, f32::INFINITY)).select::<i32>(exponent, 0i32)
    }
}

/// Activations as the matrix units take them, one row for each token and
/// rows of zeros up to whole tiles.
pub(crate) struct PackedInputs {
    pub values: DeviceBuffer,
    /// What each row's results are multiplied by.
    pub scales: DeviceBuffer,
    /// Whether `values` are the `f16` of the matrix units.
    pub halves: bool,
}

/// The products of some rows of weights with `N` input rows, whose values
/// are read once for all of them. `together` lanes of a subgroup compute a
/// row, and all of them get the results, one vector for each row of weights.
pub(crate) struct FewProducts<const N: usize> {
    format: BlockFormat,
    columns: Expr<u32>,
    share: Share,
    together: u32,
}

impl<const N: usize> FewProducts<N> {
    pub fn new(format: BlockFormat, columns: Expr<u32>, share: Share, together: u32) -> FewProducts<N> {
        FewProducts { format, columns, share, together }
    }

    /// Values from one input row to the next.
    pub fn stride(&self) -> Expr<u32> {
        if self.share == Share::Words { CodedInputs::stride(self.columns) } else { self.columns }
    }

    /// The input rows are those of `x` that start at `starts`: with
    /// [`Share::Words`] as [`CodedInputs`] lays them out. Nothing is read
    /// unless `needed`.
    pub fn compute(
        &self,
        rows: &[Bytes],
        x: View<f32>,
        starts: [Expr<u32>; N],
        needed: Expr<bool>,
    ) -> Vec<Vector<Expr<f32>, N>> {
        let sums: Vec<_> = rows.iter().map(|_| Flow::variable(Vector::<f32, N>::splat(0.0).constant())).collect();
        let all = self.columns / Run::LENGTH as u32;
        let of_runs = |runs: KernelRange<u32>| {
            Flow::for_each(runs, |run: Expr<u32>| {
                let inputs = starts.map(|start| RunValues::load(self.share, x, start + run * Run::LENGTH as u32));
                for (sum, row) in sums.iter().zip(rows) {
                    let values = self.format.decode(*row, run, self.share);
                    let mut inputs = inputs.iter();
                    sum.set(sum.get().map(|sum| sum + values.dot(inputs.next().expect("one for each sum"))));
                }
            });
        };
        Flow::if_then(needed, || match self.share {
            Share::Runs => {
                of_runs(Flow::range::<u32>(Subgroup::lane() % self.together, all).step_by(self.together));
            }
            Share::Values(_) => of_runs(Flow::range::<u32>(0, all)),
            Share::Words => {
                let eights = Flow::range::<u32>(0, self.columns.div_ceil(CodedRuns::VALUES));
                Flow::for_each(eights, |eight: Expr<u32>| {
                    let inputs = starts.map(|start| CodedInputs { x, start, columns: self.columns, eight });
                    for (sum, row) in sums.iter().zip(rows) {
                        let runs = self.format.eight_runs(*row, eight, self.columns, self.share);
                        let mut inputs = inputs.iter();
                        sum.set(sum.get().map(|sum| runs.add_dot(sum, inputs.next().expect("one for each sum"))));
                    }
                });
            }
        });
        sums.iter().map(|sum| sum.get().map(|value| lanes_sum(value, self.together))).collect()
    }
}

/// The inputs of products with few tokens: as they are, or [`CodedInputs`].
pub(crate) enum FewInputs<'a> {
    Plain(&'a DeviceBuffer),
    Coded(DeviceBuffer),
}

impl FewInputs<'_> {
    pub fn floats(&self) -> Result<Buffer<f32>, DeviceError> {
        match self {
            FewInputs::Plain(buffer) => buffer.floats(),
            FewInputs::Coded(buffer) => buffer.floats(),
        }
    }
}

/// Rows of `x` as [`CodedInputs`]: a workgroup for eight runs. `codes` and `out` are
/// the same memory.
#[kernel(workgroup = 8)]
fn code_inputs(x: &[f32], columns: u32, codes: &mut [i8], out: &mut [f32]) {
    let (eight, row, lane) = (Group::id().x, Group::id().y, Local::index());
    let start = row * host!(CodedInputs::stride(columns));
    let runs = host!(CodedInputs::runs(columns));
    #[unroll]
    for i in 0u32..8 {
        let run = eight * 8 + i;
        let from = run * 32 + lane;
        let is_there = run < columns / 32;
        let values: [Expr<f32>; 4] =
            std::array::from_fn(|i| if is_there { x.at(row * columns + from + i as u32 * 8).get() } else { 0.0 });
        let most = Subgroup::max(host!(values.iter().fold(0.0f32.constant(), |most, value| most.max(value.abs()))));
        // (`max` would hide a NaN.)
        let sum = host!(values[0] + values[1] + values[2] + values[3]);
        let broken = Subgroup::any(sum != sum);
        let unit = if broken { f32::NAN.constant() } else { most / 127.0 };
        let inverse = if most > 0.0 { 127.0 / most } else { 0.0 };
        let coded: [Expr<i32>; 4] = values.map(|value| (value * inverse).round_ties_even() as i32);
        #[unroll]
        for (i, code) in (0u32..).zip(coded) {
            codes[start * 4 + from + i * 8] = code as i8;
        }
        let first = Subgroup::add(host!(coded[0] + coded[1])) as f32 * unit;
        let second = Subgroup::add(host!(coded[2] + coded[3])) as f32 * unit;
        if lane == 0 {
            let of_run = start + runs * 8 + run;
            out[of_run] = unit;
            out[of_run + runs] = first + second;
            out[of_run + runs * 2] = first;
            out[of_run + runs * 3] = second;
        }
    }
}

/// Few tokens: groups of `lanes` lanes each compute `together` rows.
#[kernel(workgroup = 128)]
fn few_tokens<const N: usize>(
    weights: u64,
    shape: ProductShape,
    x: &[f32],
    out: &mut [f32],
    #[constant] format: BlockFormat,
    #[constant] share: Share,
    #[constant] lanes: u32,
    #[constant] together: u32,
) {
    let (first_row, part) = host!(FewRows::of(lanes));
    let first_row = first_row * together;
    // Rows beyond the last read the last again.
    // SAFETY: the host checked the sizes of all buffers against the shape.
    let rows: Vec<Bytes> = (0..together)
        .map(|r| (first_row + r).min(shape.rows - 1))
        .map(|row| unsafe { Bytes::at(weights + row as u64 * shape.row_bytes as u64, shape.grids) })
        .collect();
    let products = FewProducts::<N>::new(format, shape.columns, share, lanes);
    let starts: [Expr<u32>; N] = std::array::from_fn(|t| host!(t as u32) * products.stride());
    // SAFETY: as above.
    let totals = unsafe {
        Language::unchecked(|| host!(products.compute(&rows, x, starts, Language::lt(first_row, shape.rows))))
    };
    #[unroll]
    for (r, totals) in (0u32..).zip(totals) {
        if part == 0 && first_row + r < shape.rows {
            #[unroll]
            for (token, total) in (0u32..).zip(totals.0) {
                out[token * shape.out_row + shape.out_at + first_row + r] = total;
            }
        }
    }
}

/// Which row a group of lanes computes in a workgroup of 128.
pub(crate) struct FewRows;

impl FewRows {
    /// The number of the group of `lanes` lanes, and the lane's in it.
    pub fn of(lanes: u32) -> (Expr<u32>, Expr<u32>) {
        let size = Subgroup::size();
        if lanes == size {
            // (Known to be the same in all lanes.)
            return (Group::id().x() * (128 / size) + Subgroup::id(), Subgroup::lane());
        }
        let position = Group::id().x() * 128u32 + Local::index();
        (position / lanes, position % lanes)
    }
}

/// The sum over each group of `share` neighbouring lanes, in all of them.
fn lanes_sum(value: Expr<f32>, share: u32) -> Expr<f32> {
    if share == Subgroup::size() {
        return Subgroup::add(value);
    }
    (0..share.ilog2()).fold(value, |sum, step| sum + Subgroup::shuffle(sum, Subgroup::lane() ^ (1u32 << step)))
}

/// Rows of values that are not whole runs of 32 (plain floats only).
#[kernel(workgroup = 64)]
fn short_rows(weights: u64, shape: ProductShape, x: &[f32], out: &mut [f32], #[constant] format: BlockFormat) {
    let (row, token) = (Global::id().x, Global::id().y);
    let mut sum = 0.0f32;
    let whole = shape.columns / Run::LENGTH as u32;
    // SAFETY: the host checked the sizes of all buffers against the shape.
    let bytes = unsafe { Bytes::at(weights + row as u64 * shape.row_bytes as u64, shape.grids) };
    for run in 0..whole {
        let input = RunValues::load(Share::Runs, x, token * shape.columns + run * Run::LENGTH as u32);
        sum += host!(format.decode(bytes, run, Share::Runs).dot(&input));
    }
    for column in whole * Run::LENGTH as u32..shape.columns {
        sum += format.decode_one(bytes, column) * x[token * shape.columns + column];
    }
    out[token * shape.out_row + shape.out_at + row] = sum;
}

/// Row `row` of the matrix at `weights` times one packed input row, computed
/// in `f32` throughout.
fn exact_product<S: Float>(
    format: BlockFormat,
    weights: Expr<u64>,
    shape: ProductShapeValue,
    row: Expr<u32>,
    input: View<S>,
    start: Expr<u32>,
) -> Expr<f32> {
    let sum = Flow::variable(0.0f32.constant());
    // SAFETY: called with rows below the shape's.
    let bytes = unsafe { Bytes::at(weights + row.cast::<u64>() * shape.row_bytes.cast::<u64>(), shape.grids) };
    Flow::for_each(Flow::range::<u32>(0, shape.columns / Run::LENGTH as u32), |run: Expr<u32>| {
        let values = format.decode(bytes, run, Share::Runs);
        let input = RunValues::load(Share::Runs, input, start + run * Run::LENGTH as u32);
        sum.set(sum.get() + values.dot(&input));
    });
    sum.get()
}

/// The products of `M` matrices of one shape for a workgroup's tile: rows
/// `first_row ..` of the weights by the input rows `first_token ..`, of
/// which `count` are wanted. `store` gets, for a token of the tile and a row
/// of the matrices, the `M` results.
///
/// # Safety
/// The matrices, and `plan.tokens()` input rows from `first_token` on, must
/// lie in their buffers.
#[function]
pub(crate) unsafe fn products_of_tile<S: Float, const M: usize>(
    weights: Vector<u64, M>,
    shape: ProductShape,
    first_row: u32,
    input: &[S],
    scales: &[f32],
    first_token: u32,
    count: u32,
    #[constant] format: BlockFormat,
    #[constant] plan: ProductPlan,
    #[constant] depth: u32,
    store: impl Fn(Expr<u32>, Expr<u32>, [Expr<f32>; M]),
) {
    let factor: f32 = host!(Factor::of::<S>());
    let matrices = host!(M as u32);
    // Unpacked weights of each matrix: the matrix units take rows whose
    // values are neighbours, invocations columns.
    let line = Lines::apart(depth);
    let area = line * plan.rows();
    let place_of = |matrix: Expr<u32>, row: Expr<u32>, column: Expr<u32>| match plan.tile {
        Some(_) => matrix * area + row * line + column,
        None => matrix * area + column * plan.rows() + row,
    };
    let unpacked = Group::shared::<S>(matrices * area);
    let me = Local::index();
    let runs = host!(depth / Run::LENGTH as u32);
    let stride = host!(plan.stride(shape.columns));
    // Runs that are unpacked together.
    let group = host!(plan.unpacked_runs(format));
    let unpack = |first_column: Expr<u32>| {
        let first_run = first_column / Run::LENGTH as u32;
        host!(Tiled::unpack(plan, matrices * plan.rows() * (runs / group), |item| {
            let groups = runs / group;
            let (matrix, rest) = (item / (plan.rows() * groups), item % (plan.rows() * groups));
            let (row, first) = (rest / groups, rest % groups * group);
            let store = |run: Expr<u32>, values: RunValues| {
                for (column, value) in values.0 {
                    let at = place_of(matrix, row, run * Run::LENGTH as u32 + column);
                    unpacked.at(at).set((value * factor).cast::<S>());
                }
            };
            let (real, runs) = (first_row + row, shape.columns / Run::LENGTH as u32);
            // SAFETY: the caller vouches for the matrices; only rows that exist are read.
            let bytes = || unsafe {
                let start = weights.component(matrix) + real.cast::<u64>() * shape.row_bytes.cast::<u64>();
                Bytes::at(start, shape.grids)
            };
            let alone = |run: Expr<u32>| {
                let position = first_run + run;
                let mut exists = Language::lt(real, shape.rows);
                if plan.padding() > Run::LENGTH as u32 {
                    exists = exists & Language::lt(position, runs);
                }
                let decode = || store(run, format.decode(bytes(), position, plan.share));
                Flow::if_else(exists, decode, || store(run, RunValues::zeros(plan.share)));
            };
            if group == 1 {
                return alone(first);
            }
            let position = first_run + first;
            let exist = Language::lt(real, shape.rows) & Language::le(position + group, runs);
            let together = || {
                let coded = format.eight_runs(bytes(), position / group, shape.columns, plan.share);
                for (i, values) in (0u32..).zip(coded.values()) {
                    store(first + i, values);
                }
            };
            Flow::if_else(exist, together, || {
                Flow::for_each(Flow::range::<u32>(0, group), |i: Expr<u32>| alone(first + i));
            });
        }));
    };
    let finish = |token: Expr<u32>, row: Expr<u32>, sums: [Expr<f32>; M]| {
        if token < count && row < shape.rows {
            let position = first_token + token;
            let results = Tiled::finished::<S, M>(format, weights, shape, row, input, stride, scales, position, sums);
            store(token, row, results);
        }
    };
    match plan.tile {
        Some(tile) => {
            let (across, along) = (plan.row_parts, plan.token_parts);
            let (row_tiles, token_tiles) = (plan.part_rows / tile.columns, plan.part_tokens / tile.rows);
            let slice = Subgroup::id();
            let (row_slice, token_slice) = (slice % across * plan.part_rows, slice / across % along * plan.part_tokens);
            // For each row tile, matrix and token tile.
            let sums: Vec<Vec<Vec<Tile<f32>>>> = Tiled::accumulators(tile, [row_tiles, matrices, token_tiles]);
            for step in 0..stride / depth {
                let first_column = step * depth;
                unpack(first_column);
                Group::barrier();
                #[unroll]
                for inner in (0..depth).step_by(tile.inner as usize) {
                    let left: Vec<Tile<S>> = (0..token_tiles)
                        .map(|t| {
                            let factor = Tile::a(tile);
                            let token = first_token + token_slice + t * tile.rows;
                            let at = token * stride + first_column + inner;
                            // SAFETY: the caller vouches for whole tiles of input rows.
                            unsafe { factor.load(input, at, stride) };
                            factor
                        })
                        .collect();
                    #[unroll]
                    for (r, sums) in (0u32..).zip(sums.iter()) {
                        #[unroll]
                        for (m, sums) in (0u32..).zip(sums.iter()) {
                            let right = Tile::<S>::b(tile);
                            let at = m * area + (row_slice + r * tile.columns) * line + inner;
                            // SAFETY: the tile lies in the unpacked weights of its matrix.
                            unsafe { right.load_transposed(unpacked, at, line) };
                            #[unroll]
                            for (sum, left) in sums.iter().zip(left.iter().copied()) {
                                sum.add_product(left, right);
                            }
                        }
                    }
                }
                Group::barrier();
            }
            // How a tile's values lie in the lanes is up to the device, so
            // the results go through shared memory, a tile at a time.
            let size = tile.rows * tile.columns;
            let results = Group::shared::<f32>(matrices * across * along * size);
            #[unroll]
            for (r, sums) in (0u32..).zip(sums.iter()) {
                #[unroll]
                for t in 0..token_tiles {
                    #[unroll]
                    for (m, sums) in (0u32..).zip(sums.iter()) {
                        #[unroll]
                        for sum in sums.iter().skip(t as usize).take(1) {
                            // SAFETY: each subgroup has room for a tile of each matrix.
                            unsafe { sum.store(results, (slice * matrices + m) * size, tile.columns) };
                        }
                    }
                    Group::barrier();
                    // (Not unrolled: `finish` is long.)
                    for turn in 0..size.div_ceil(plan.lanes) {
                        let element = Subgroup::lane() + turn * plan.lanes;
                        if element < size {
                            let (line, column) = host!(Tiled::place(plan.lanes, tile.columns, turn));
                            let token = token_slice + t * tile.rows + line;
                            let row = first_row + row_slice + r * tile.columns + column;
                            let found: [Expr<f32>; M] = std::array::from_fn(|m| {
                                results.at((slice * matrices + m as u32) * size + element).get()
                            });
                            finish(token, row, found);
                        }
                    }
                    Group::barrier();
                }
            }
        }
        None => {
            let side = plan.row_parts;
            let staged = Group::shared::<f32>(depth * plan.tokens());
            let (row_lane, token_lane) = (me % side, me / side);
            let micro = ProductPlan::MICRO;
            // For each row and matrix, a sum for each token.
            let sums: Vec<Vec<Vec<Place<f32>>>> = Tiled::sums([micro, matrices, micro]);
            for step in 0..stride / depth {
                let first_column = step * depth;
                unpack(first_column);
                #[unroll]
                for turn in 0..(depth * plan.tokens()).div_ceil(plan.threads()) {
                    let item = me + turn * plan.threads();
                    let (token, column) = (item / depth, item % depth);
                    staged[column * plan.tokens() + token] = if token < count {
                        input[(first_token + token) * stride + first_column + column] as f32
                    } else {
                        0.0
                    };
                }
                Group::barrier();
                for column in 0..depth {
                    let tokens: Vec<Expr<f32>> =
                        (0..micro).map(|t| staged.at(column * plan.tokens() + token_lane + t * side).get()).collect();
                    #[unroll]
                    for (r, sums) in (0u32..).zip(sums.iter()) {
                        #[unroll]
                        for (m, sums) in (0u32..).zip(sums.iter()) {
                            let weight = unpacked[column * plan.rows() + row_lane + (m * area + r * side)] as f32;
                            #[unroll]
                            for (sum, token) in sums.iter().zip(tokens.iter().copied()) {
                                sum.set(sum.get() + weight * token);
                            }
                        }
                    }
                }
                Group::barrier();
            }
            #[unroll]
            for (r, sums) in (0u32..).zip(sums.iter()) {
                #[unroll]
                for t in 0..micro {
                    let found: [Expr<f32>; M] = host!(std::array::from_fn(|m| sums[m][t as usize].get()));
                    finish(token_lane + t * side, first_row + row_lane + r * side, found);
                }
            }
        }
    }
}

/// What `products_of_tile` does with values of the host.
struct Tiled;

impl Tiled {
    /// Calls `f` in a loop with the numbers of the `items` runs that an
    /// invocation unpacks.
    fn unpack(plan: ProductPlan, items: u32, f: impl Fn(Expr<u32>)) {
        match plan.share {
            Share::Runs => {
                let (me, workers) = (Local::index(), plan.threads());
                for turn in 0..items.div_ceil(workers) {
                    let item = me + turn * workers;
                    Flow::if_then(Language::lt(item, items), || f(item));
                }
            }
            // The lanes unpack a run together. (Not unrolled: that would take
            // a processor longer to compile than to run.)
            Share::Values(_) | Share::Words => {
                let workers = plan.threads() / plan.lanes;
                let items = Flow::range::<u32>(Subgroup::id(), items).step_by(workers);
                Flow::for_each(items, f);
            }
        }
    }

    /// Row and column of the element of a tile that a lane has in round
    /// `turn`, written so that lanes with elements of one row know that.
    fn place(lanes: u32, columns: u32, turn: Expr<u32>) -> (Expr<u32>, Expr<u32>) {
        if columns.is_multiple_of(lanes) {
            let rounds = columns / lanes;
            return (turn / rounds, turn % rounds * lanes + Subgroup::lane());
        }
        let element = Subgroup::lane() + turn * lanes;
        (element / columns, element % columns)
    }

    fn accumulators(shape: TileShape, [a, b, c]: [u32; 3]) -> Vec<Vec<Vec<Tile<f32>>>> {
        let tiles = || (0..c).map(|_| Tile::accumulator(shape)).collect();
        (0..a).map(|_| (0..b).map(|_| tiles()).collect()).collect()
    }

    fn sums([a, b, c]: [u32; 3]) -> Vec<Vec<Vec<Place<f32>>>> {
        let sums = || (0..c).map(|_| Flow::variable(0.0f32.constant())).collect();
        (0..a).map(|_| (0..b).map(|_| sums()).collect()).collect()
    }

    /// The results of row `row` and the input row `position` from what the
    /// matrix units gave. A weight beyond the range of `f16` became infinite,
    /// and so did, or became NaN, every sum it is in: those are computed
    /// again in `f32`.
    #[allow(clippy::too_many_arguments)]
    fn finished<S: Float, const M: usize>(
        format: BlockFormat,
        weights: Vector<Expr<u64>, M>,
        shape: ProductShapeValue,
        row: Expr<u32>,
        input: View<S>,
        stride: Expr<u32>,
        scales: View<f32>,
        position: Expr<u32>,
        sums: [Expr<f32>; M],
    ) -> [Expr<f32>; M] {
        if !Factor::is_half::<S>() {
            return sums;
        }
        let scale = scales.at(position).get();
        std::array::from_fn(|m| {
            let finite = Language::lt(sums[m].abs(), f32::INFINITY);
            let again = || {
                let start = position * stride;
                exact_product(format, weights.0[m], shape, row, input, start) * Factor::WEIGHTS
            };
            Flow::if_else(finite, || sums[m], again) * scale
        })
    }
}

/// Many tokens (prompts).
#[kernel(workgroup = plan.threads())]
fn many_tokens<S: Float>(
    weights: Vector<u64, 1>,
    shape: ProductShape,
    input: &[S],
    scales: &[f32],
    out: &mut [f32],
    #[constant] format: BlockFormat,
    #[constant] plan: ProductPlan,
    #[constant] depth: u32,
) {
    let first_token = Group::id().y * plan.tokens();
    // SAFETY: the host checked the sizes of all buffers against the shape,
    // and the input has rows for whole tiles.
    unsafe {
        Language::unchecked(|| {
            products_of_tile::<S, 1>(
                weights,
                shape,
                Group::id().x * plan.rows(),
                input,
                scales,
                first_token,
                shape.tokens - first_token,
                format,
                plan,
                depth,
                |token, row, [value]| out[(first_token + token) * shape.out_row + shape.out_at + row] = value,
            );
        });
    }
}

/// Input row `rows[i]` (or `i`) of `x` as row `i` for the matrix units. As
/// `f16` it is divided by a power of two, so that no value overflows and the
/// large ones keep their precision however large or small the row.
#[kernel(workgroup = 128)]
fn pack_inputs<S: Float>(
    x: &[f32],
    rows: &[u32],
    columns: u32,
    stride: u32,
    tokens: u32,
    values: &mut [S],
    scales: &mut [f32],
    #[constant] gathers: bool,
) {
    let token = Group::id().x;
    let me = Local::index();
    let from = if gathers { rows[token] } else { token };
    let mut most = 0.0f32;
    let parts = Group::shared::<f32>(128);
    if token < tokens {
        for i in (me..columns).step_by(128) {
            most = most.max(x[from * columns + i].abs());
        }
    }
    parts[Subgroup::id()] = Subgroup::max(most);
    Group::barrier();
    let mut whole = 0.0f32;
    for i in 0..Subgroup::count() {
        whole = whole.max(parts[i]);
    }
    let exponent = if Factor::is_half::<S>() { Factor::exponent(whole) } else { 0i32.constant() };
    let inverse = Factor::power(-exponent);
    for i in (me..stride).step_by(128) {
        values[token * stride + i] = if token < tokens && i < columns {
            (x[from * columns + i] * inverse).cast::<S>()
        } else {
            S::from_f64(0.0).constant()
        };
    }
    if me == 0 {
        scales[token] = Factor::power(exponent) / Factor::of::<S>();
    }
}

/// Values of a plain float type, as `f32`. They need not fill runs.
#[kernel]
fn unpack_values(weights: u64, grids: u64, out: &mut [f32], #[constant] format: BlockFormat) {
    let index = Global::id().x;
    // SAFETY: the host checked the size of the weights.
    out[index] = Language::precise(|| format.decode_one(unsafe { Bytes::at(weights, grids) }, index));
}

/// Blocks of a type, as floats.
#[kernel]
fn unpack_blocks(weights: u64, grids: u64, out: &mut [f32], #[constant] format: BlockFormat) {
    let run = Global::id().x;
    // SAFETY: the host checked the size of the weights.
    let values = Language::precise(|| format.decode(unsafe { Bytes::at(weights, grids) }, run, Share::Runs));
    #[unroll]
    for (i, value) in values.0 {
        out[run * Run::LENGTH as u32 + i] = value;
    }
}

impl Device {
    /// Decode `blocks` blocks of `element_type` from `weights` into `out`.
    pub fn dequantize(
        &self,
        element_type: GGMLType,
        weights: &DeviceBuffer,
        blocks: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let format = BlockFormat::try_from(element_type)?;
        self.owns(weights, "dequantize input")?;
        if weights.bytes() < Size::product(&[blocks, format.bytes()], "dequantize input")? {
            return Err(DeviceError::argument("dequantize: weights smaller than the blocks"));
        }
        let values = Size::product(&[blocks, format.elements()], "dequantize output")?;
        self.check_f32(out, values, "dequantize output")?;
        if values == 0 {
            return Ok(());
        }
        // (The kernels count the bytes of a buffer in `u32`.)
        Size::index(Size::product(&[values, 4], "dequantize output")?, "dequantize output")?;
        let (weights, address, out) = (weights.memory(), weights.address(0), out.typed(values)?);
        let (tables, grids) = self.grids(format)?;
        let (mut kernel, count) = if format.elements() == 1 {
            (unpack_values(address, grids, &out, format), values)
        } else {
            (unpack_blocks(address, grids, &out, format), values / Run::LENGTH)
        };
        kernel.uses(weights, mibri::Access::Read);
        kernel.uses(&tables, mibri::Access::Read);
        self.run(kernel, Size::index(count, "runs")?.into())
    }

    /// The codebooks that `format` needs and their address; anything, and 0, if
    /// it needs none.
    pub(crate) fn grids(&self, format: BlockFormat) -> Result<(Buffer<u32>, u64), DeviceError> {
        if !format.needs_grids() {
            return Ok((self.unused()?.cast()?, 0));
        }
        let mut grids = Device::lock(&self.grids);
        let tables = match grids.take() {
            Some(tables) => tables,
            None => self.driver.buffer_from(&Grids::words())?,
        };
        *grids = Some(tables.clone());
        let address = tables.pointer().address();
        Ok((tables, address))
    }

    /// `x`, or its rows `rows`, for the kernels of many tokens, with `spare`
    /// more rows of zeros: for tiles that start anywhere.
    pub(crate) fn pack_inputs(
        &self,
        x: &DeviceBuffer,
        rows: Option<&Buffer<u32>>,
        tokens: usize,
        columns: usize,
        plan: ProductPlan,
        spare: usize,
    ) -> Result<PackedInputs, DeviceError> {
        let halves = plan.takes_halves();
        let padded = Size::sum(&[tokens.next_multiple_of(plan.tokens() as usize), spare], "packed inputs")?;
        let stride = columns.next_multiple_of(plan.padding() as usize);
        let count = Size::product(&[padded, stride], "packed inputs")?;
        Size::index(count, "packed inputs")?;
        let device = x.device();
        let values = device.alloc(Size::product(&[count, if halves { 2 } else { 4 }], "packed inputs")?)?;
        let scales = device.alloc(padded * 4)?;
        let (columns, tokens) = (Size::index(columns, "columns")?, Size::index(tokens, "tokens")?);
        let stride = Size::index(stride, "columns")?;
        let (from, factors) = (x.floats()?, scales.floats()?);
        let none = scales.words(1)?;
        let index = rows.unwrap_or(&none);
        let gathers = rows.is_some();
        let kernel = if halves {
            pack_inputs::<half::f16>(&from, index, columns, stride, tokens, &values.typed(count)?, &factors, gathers)
        } else {
            pack_inputs::<f32>(&from, index, columns, stride, tokens, &values.typed(count)?, &factors, gathers)
        };
        self.run(kernel, Dispatch::Groups([Size::index(padded, "tokens")?, 1, 1]))?;
        Ok(PackedInputs { values, scales, halves })
    }

    /// `out[t * rows + r] = weights[r] · x[t]` for `n` vectors `x` of
    /// `columns` values; each weight row is `row_bytes` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(
        &self,
        element_type: GGMLType,
        weights: &DeviceBuffer,
        rows: usize,
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.matmul_at(element_type, weights, 0, rows, columns, row_bytes, x, n, out)
    }

    /// [`Device::matmul`] of the matrix that starts `offset` bytes into `weights`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_at(
        &self,
        element_type: GGMLType,
        weights: &DeviceBuffer,
        offset: usize,
        rows: usize,
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let product = Product { offset, ..Product::new(weights, rows, out) };
        self.products(element_type, &mut [product], columns, row_bytes, x, n)
    }

    /// Several products of one input `x` (`n` rows of `columns`), of one
    /// element type and row size: the input is prepared once.
    pub fn products(
        &self,
        element_type: GGMLType,
        products: &mut [Product<'_>],
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let format = BlockFormat::try_from(element_type)?;
        if n == 0 || row_bytes < format.row_bytes(columns)? {
            return Err(DeviceError::argument("matmul: dimensions or stride"));
        }
        let inputs = Size::product(&[n, columns], "matmul input")?;
        self.check_f32(x, inputs, "matmul input")?;
        Size::index(inputs, "matmul input")?;
        for product in products.iter() {
            self.owns(product.weights, "matmul weights")?;
            let bytes = Size::product(&[product.rows, row_bytes], "matmul weights")?;
            if product.rows == 0 || product.weights.bytes() < Size::sum(&[product.offset, bytes], "matmul weights")? {
                return Err(DeviceError::argument("matmul: weights smaller than rows * row_bytes"));
            }
            if Size::sum(&[product.out_at, product.rows], "matmul output")? > product.out_row {
                return Err(DeviceError::argument("matmul: results beyond an output row"));
            }
            let values = Size::product(&[n, product.out_row], "matmul output")?;
            self.check_f32(product.out, values, "matmul output")?;
            Size::index(values, "matmul output")?;
        }
        // Routers and sparse indexers are f32: a rounding within the
        // tolerance of a product could change what they select.
        let plan = if format == BlockFormat::F32 && self.plan.takes_halves() { self.plan.exact() } else { self.plan };
        let plan = plan.for_tokens(n);
        let whole = columns.is_multiple_of(Run::LENGTH);
        let few = plan.few_tokens();
        let packed = if whole && n > few { Some(self.pack_inputs(x, None, n, columns, plan, 0)?) } else { None };
        let share = if whole && packed.is_none() { plan.few_share(format) } else { plan.share };
        let input = self.few_inputs(x, n, columns, share)?;
        let input = input.floats()?;
        let (tables, grids) = self.grids(format)?;
        // (The kernels compute a matrix's rows each by itself.)
        let parts = products.iter().flat_map(|product| {
            Device::portions(product.rows, plan.rows() as usize, &[columns, n]).map(move |rows| (product, rows))
        });
        for (product, rows) in parts {
            let shape = ProductShape {
                rows: Size::index(rows.len(), "rows")?,
                columns: Size::index(columns, "columns")?,
                row_bytes: Size::index(row_bytes, "row_bytes")?,
                tokens: Size::index(n, "n")?,
                out_at: Size::index(product.out_at + rows.start, "output")?,
                out_row: Size::index(product.out_row, "output")?,
                grids,
            };
            let address = product.weights.address(product.offset + rows.start * row_bytes);
            let out = product.out.typed::<f32>(n * product.out_row)?;
            let (mut kernel, size) = match &packed {
                Some(inputs) => {
                    let depth = plan.depth(columns, 1);
                    let (address, scales) = (Vector([address]), inputs.scales.floats()?);
                    let kernel = if inputs.halves {
                        let values = inputs.values.typed::<half::f16>(inputs.values.bytes() / 2)?;
                        many_tokens(address, shape, &values, &scales, &out, format, plan, depth)
                    } else {
                        many_tokens(address, shape, &inputs.values.floats()?, &scales, &out, format, plan, depth)
                    };
                    let groups = [shape.rows.div_ceil(plan.rows()), shape.tokens.div_ceil(plan.tokens()), 1];
                    (kernel, Dispatch::Groups(groups))
                }
                None if whole => {
                    let lanes = plan.lanes_for_row(columns);
                    let together = Device::rows_together(n, product.rows);
                    let kernel = Device::few_tokens(n, address, shape, &input, &out, format, share, lanes, together)?;
                    (kernel, Dispatch::Groups([(shape.rows.div_ceil(together) * lanes).div_ceil(128), 1, 1]))
                }
                None => {
                    let size = Dispatch::Invocations([shape.rows, shape.tokens, 1]);
                    (short_rows(address, shape, &input, &out, format), size)
                }
            };
            kernel.uses(product.weights.memory(), mibri::Access::Read);
            kernel.uses(&tables, mibri::Access::Read);
            self.spend(&[rows.len(), columns, n])?;
            self.run(kernel, size)?;
        }
        Ok(())
    }

    /// The first `rows` rows of `x`, as products with few tokens take them.
    pub(crate) fn few_inputs<'a>(
        &self,
        x: &'a DeviceBuffer,
        rows: usize,
        columns: usize,
        share: Share,
    ) -> Result<FewInputs<'a>, DeviceError> {
        if share != Share::Words {
            return Ok(FewInputs::Plain(x));
        }
        let eights = columns.div_ceil(CodedRuns::VALUES as usize);
        let values = Size::product(&[rows, eights * 8, CodedInputs::RUN], "coded inputs")?;
        let coded = x.device().alloc(Size::product(&[values, 4], "coded inputs")?)?;
        let codes = coded.typed::<i8>(values * 4)?;
        let kernel = code_inputs(&x.floats()?, Size::index(columns, "columns")?, &codes, &coded.floats()?);
        self.run(kernel, Dispatch::Groups([Size::index(eights, "columns")?, Size::index(rows, "rows")?, 1]))?;
        Ok(FewInputs::Coded(coded))
    }

    /// Rows that the kernel of few tokens computes together: several share
    /// the reading of the inputs, which for more than one token is most of
    /// it. With few rows that would leave most of the device idle.
    fn rows_together(tokens: usize, rows: usize) -> u32 {
        match (tokens, rows) {
            (_, ..1024) | (5.., _) => 1,
            (1, _) => 2,
            _ => 4,
        }
    }

    /// The kernel for exactly `n` tokens.
    #[allow(clippy::too_many_arguments)]
    fn few_tokens(
        n: usize,
        weights: u64,
        shape: ProductShape,
        x: &Buffer<f32>,
        out: &Buffer<f32>,
        format: BlockFormat,
        share: Share,
        lanes: u32,
        together: u32,
    ) -> Result<Invocation, DeviceError> {
        macro_rules! of {
            ($($n:literal)*) => {
                match n {
                    $($n => Ok(few_tokens::<$n>(weights, shape, x, out, format, share, lanes, together)),)*
                    _ => Err(DeviceError::argument("few_tokens: too many")),
                }
            };
        }
        of!(1 2 3 4 5 6 7 8)
    }
}
