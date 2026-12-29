//! Gated DeltaNet and the n-gram embedding: operations with state that goes
//! from token to token.

use std::ops::RangeInclusive;
use std::sync::Arc;

use mibri::kernel::{Expr, View};
use mibri::prelude::*;

use crate::blocks::Share;
use crate::device::Device;
use crate::error::{DeviceError, Size};
use crate::memory::DeviceBuffer;
use crate::products::Lines;
use crate::rows::{Activations, Rows};
use crate::shapes::{DeltaNetShape, GateActivation, NgramShape};

/// The shape and inputs of [`Device::delta_net`].
pub struct DeltaNetArguments<'a> {
    pub n: usize,
    pub shape: DeltaNetShape,
    /// Queries, keys and values before the convolution, `n` rows of
    /// channels: `2 * key_heads * key_dim + value_heads * value_dim`.
    pub qkv: &'a DeviceBuffer,
    /// `n` rows of `value_heads * value_dim`.
    pub z: &'a DeviceBuffer,
    /// Decay and update inputs, `n` rows of `value_heads`.
    pub alpha: &'a DeviceBuffer,
    /// (A value for each update of a head: those of the first update of
    /// every head, then of the second.)
    pub beta: &'a DeviceBuffer,
    /// `conv_kernel` rows of channels, the oldest first.
    pub conv: &'a DeviceBuffer,
    /// `-exp(A_log)` and the time step's bias, per value head.
    pub a: &'a DeviceBuffer,
    pub dt_bias: &'a DeviceBuffer,
    /// The output norm's weight ([`DeltaNetShape::norm_values`]).
    pub norm: &'a DeviceBuffer,
}

/// The sizes of a step, inside a kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
struct DeltaSizes {
    tokens: u32,
    channels: u32,
    key_heads: u32,
    value_heads: u32,
    value_dim: u32,
    /// The least logarithm of a decay, which then is 0 at most; or negative
    /// infinity.
    decay_min: f32,
}

/// `out[t, c] = silu(sum_j conv[j, c] * input(t + j)[c])`, where the inputs
/// are the rows of the history, then those of `x`.
#[kernel]
fn convolve(x: &[f32], history: &[f32], conv: &[f32], out: &mut [f32], channels: u32, #[constant] taps: u32) {
    let (c, token) = (Global::id().x, Global::id().y);
    let mut sum = 0.0f32;
    #[unroll]
    for j in 0..taps {
        let row = token + j;
        let held = host!(taps - 1);
        let input = if row < held { history[row * channels + c] } else { x[(row - held) * channels + c] };
        sum += conv[j * channels + c] * input;
    }
    out[token * channels + c] = Activations::silu(sum);
}

/// The last `taps - 1` inputs become the history. With `keeps_first`, `first`
/// gets the history as it is after the first token.
#[kernel]
fn update_history(
    x: &[f32],
    history: &mut [f32],
    first: &mut [f32],
    channels: u32,
    tokens: u32,
    #[constant] taps: u32,
    #[constant] keeps_first: bool,
) {
    let c = Global::id().x;
    let held = host!(taps - 1);
    // Every row above `i` still is the old history when row `i` is written.
    for i in 0..held {
        if keeps_first {
            first[i * channels + c] = if i + 1 < held { history[(i + 1) * channels + c] } else { x[c] };
        }
        let row = tokens + i;
        let value = if row < held { history[row * channels + c] } else { x[(row - held) * channels + c] };
        history[i * channels + c] = value;
    }
}

/// Queries and keys to length one, queries also times `1 / sqrt(key_dim)`:
/// one workgroup for each of the `heads` heads of a token, the first of which
/// are the queries.
#[kernel(workgroup = threads)]
fn normalize_queries_and_keys(x: &mut [f32], sizes: DeltaSizes, key_dim: u32, heads: u32, #[constant] threads: u32) {
    let me = Local::index();
    let (token, head) = (Group::id().x / heads, Group::id().x % heads);
    let start = token * sizes.channels + head * key_dim;
    let mut squares = 0.0f32;
    for i in (me..key_dim).step_by(threads) {
        let value = x[start + i];
        squares += value * value;
    }
    let length = (Rows::sum(squares) + 1e-6).recip_sqrt();
    let scale = if head < sizes.key_heads { length * (key_dim as f32).recip_sqrt() } else { length };
    for i in (me..key_dim).step_by(threads) {
        x[start + i] *= scale;
    }
}

/// How [`delta_by_token`] is divided.
#[derive(Clone, Copy, Debug)]
struct DeltaPlan {
    threads: u32,
    key_dim: u32,
    /// Neighbouring lanes that hold a column of a head's state, as many rows
    /// each.
    parts: u32,
    updates: u32,
    keeps_first: bool,
}

impl DeltaPlan {
    /// Columns of the state of a workgroup.
    fn columns(self) -> u32 {
        self.threads / self.parts
    }

    /// Rows of the state that a lane holds.
    fn rows(self) -> u32 {
        self.key_dim / self.parts
    }

    /// The sum over the lanes of a column.
    fn sum(self, value: Expr<f32>) -> Expr<f32> {
        (0..self.parts.ilog2()).fold(value, |sum, step| sum + Subgroup::shuffle(sum, Subgroup::lane() ^ (1u32 << step)))
    }

    /// The logarithm of a token's decay.
    fn decay(sizes: DeltaSizesValue, alpha: Expr<f32>, a: Expr<f32>, dt_bias: Expr<f32>) -> Expr<f32> {
        let decay = a * Activations::softplus(alpha + dt_bias);
        let bounded = Language::gt(sizes.decay_min, f32::NEG_INFINITY);
        // (`max` and `min` would hide a NaN.)
        let decay = Language::lt(decay, sizes.decay_min).select::<f32>(sizes.decay_min, decay);
        (bounded & Language::gt(decay, 0.0f32)).select::<f32>(0.0, decay)
    }
}

/// The recurrence of a value head, token by token:
///
/// ```text
/// S <- exp(g_t) S,  S <- S + k_t beta_t (v_t - S' k_t)',  o_t = S' q_t
/// ```
///
/// where the second step is done for each update of the token.
///
/// A workgroup holds some columns of the head's state in registers, each
/// spread over the lanes that reduce it together.
#[kernel(workgroup = plan.threads)]
fn delta_by_token(
    x: &[f32],
    alpha: &[f32],
    beta: &[f32],
    a: &[f32],
    dt_bias: &[f32],
    sizes: DeltaSizes,
    state: &mut [f32],
    out: &mut [f32],
    first_state: &mut [f32],
    #[constant] plan: DeltaPlan,
) {
    let (head, key_head) = (Group::id().y, Group::id().y % sizes.key_heads);
    let me = Local::index();
    let (part, column) = (me % plan.parts, Group::id().x * plan.columns() + me / plan.parts);
    let has_column = column < sizes.value_dim;
    let first = head * plan.key_dim * sizes.value_dim + column;
    let place = |row: Expr<u32>| first + (part * plan.rows() + row) * sizes.value_dim;
    let held = host!(HeldRows::new(plan));
    held.each(|row, held| held.set(has_column.select::<f32>(state.at(place(row)).get(), 0.0)));
    for token in 0..sizes.tokens {
        let start = token * sizes.channels;
        let of_head = token * sizes.value_heads + head;
        let decay =
            host!(DeltaPlan::decay(sizes, alpha.at(of_head).get(), a.at(head).get(), dt_bias.at(head).get())).exp();
        let query = start + key_head * plan.key_dim + part * plan.rows();
        #[unroll]
        for update in 0..plan.updates {
            let key = query + (update + 1) * sizes.key_heads * plan.key_dim;
            let memory = held.sum(|row, held| {
                let kept = if update == 0 { held.get() * decay } else { held.get() };
                held.set(kept);
                kept * x[key + row]
            });
            let values = start
                + (plan.updates + 1) * sizes.key_heads * plan.key_dim
                + (update * sizes.value_heads + head) * sizes.value_dim;
            let value = if has_column { x[values + column] } else { 0.0 };
            let weight = Activations::sigmoid(beta[(token * plan.updates + update) * sizes.value_heads + head]);
            let change = (value - plan.sum(memory)) * weight;
            held.each(|row, held| held.set(held.get() + x[key + row] * change));
        }
        let result = held.sum(|row, held| held.get() * x[query + row]);
        if plan.keeps_first && token == 0 && has_column {
            held.each(|row, held| first_state[place(row)] = held.get());
        }
        let result = plan.sum(result);
        if part == 0 && has_column {
            out[of_head * sizes.value_dim + column] = result;
        }
    }
    if has_column {
        held.each(|row, held| state[place(row)] = held.get());
    }
}

/// The rows of a state that an invocation of [`delta_by_token`] holds.
enum HeldRows {
    /// In registers, of which graphics cards have many.
    Registers(Vec<Place<f32>>),
    /// In memory of its own, which a processor has in its nearest cache.
    Memory(View<f32>, u32),
}

impl HeldRows {
    fn new(plan: DeltaPlan) -> HeldRows {
        if plan.parts == 1 {
            return HeldRows::Memory(Flow::array(0.0f32.constant(), plan.rows()), plan.rows());
        }
        HeldRows::Registers((0..plan.rows()).map(|_| Flow::variable(0.0f32.constant())).collect())
    }

    /// The sum of what `f` gives for each row. A processor adds up several sums side by
    /// side, as each addition waits for the one before.
    fn sum(&self, f: impl Fn(Expr<u32>, Place<f32>) -> Expr<f32>) -> Expr<f32> {
        const SUMS: u32 = 4;
        let zero = || Flow::variable(0.0f32.constant());
        match self {
            HeldRows::Registers(_) => {
                let sum = zero();
                self.each(|row, held| sum.set(sum.get() + f(row, held)));
                sum.get()
            }
            HeldRows::Memory(rows, count) => {
                let sums: Vec<Place<f32>> = (0..SUMS).map(|_| zero()).collect();
                Flow::for_each(Flow::range::<u32>(0, *count / SUMS), |four: Expr<u32>| {
                    for (i, sum) in (0u32..).zip(&sums) {
                        let row = four * SUMS + i;
                        sum.set(sum.get() + f(row, rows.at(row)));
                    }
                });
                Flow::for_each(Flow::range::<u32>(*count / SUMS * SUMS, *count), |row: Expr<u32>| {
                    sums[0].set(sums[0].get() + f(row, rows.at(row)));
                });
                sums.iter().map(|sum| sum.get()).reduce(|a, b| a + b).expect("several sums")
            }
        }
    }

    /// Calls `f` for each row, with its number.
    fn each(&self, mut f: impl FnMut(Expr<u32>, Place<f32>)) {
        match self {
            HeldRows::Registers(rows) => (0u32..).zip(rows).for_each(|(row, held)| f(row.constant(), *held)),
            HeldRows::Memory(rows, count) => {
                Flow::for_each(Flow::range::<u32>(0, *count), |row: Expr<u32>| f(row, rows.at(row)));
            }
        }
    }
}

/// How [`delta_by_chunk`] is divided. A workgroup is one subgroup, whose
/// lanes together hold some columns of a head's state: each lane some rows of
/// all of them.
#[derive(Clone, Copy, Debug)]
struct ChunkPlan {
    lanes: u32,
    key_dim: u32,
    /// Tokens taken together.
    chunk: u32,
}

impl ChunkPlan {
    /// Columns of the state of a workgroup.
    fn columns(self) -> u32 {
        self.lanes / 2
    }

    /// Rows of the state that a lane holds.
    fn rows(self) -> u32 {
        self.key_dim / self.lanes
    }

    /// Values that [`prepare_chunks`] gives for each chunk and head: the
    /// matrices of the updates and of the outputs, `exp(g_t)`, and
    /// `exp(g_C - g_t)`.
    fn prepared(self) -> u32 {
        2 * self.chunk * (self.chunk + 1)
    }

    fn total(values: impl Iterator<Item = Expr<f32>>) -> Expr<f32> {
        values.reduce(|sum, value| sum + value).unwrap_or(0.0f32.constant())
    }

    fn dot(factors: &[Expr<f32>], held: &[Place<f32>]) -> Expr<f32> {
        ChunkPlan::total(factors.iter().zip(held).map(|(factor, held)| *factor * held.get()))
    }

    /// Lane `i` gets the sum over all lanes of their `part(i)`: half of the
    /// values change lanes in each step, a quarter in the next, and so on.
    /// (All sums in all lanes would be five times the work.)
    fn sums(self, lane: Expr<u32>, part: &dyn Fn(u32) -> Expr<f32>) -> Expr<f32> {
        fn among(lane: Expr<u32>, first: u32, count: u32, part: &dyn Fn(u32) -> Expr<f32>) -> Expr<f32> {
            if count == 1 {
                return part(first);
            }
            let half = count / 2;
            let (low, high) = (among(lane, first, half, part), among(lane, first + half, half, part));
            let is_high = Language::ne(lane & half, 0u32);
            let (own, other) = (is_high.select::<f32>(high, low), is_high.select::<f32>(low, high));
            own + Subgroup::shuffle(other, lane ^ half)
        }
        among(lane, 0, self.lanes, part)
    }
}

/// What [`delta_by_chunk`] needs of the tokens alone, for all chunks at once:
/// a workgroup for each chunk and head.
#[kernel(workgroup = plan.chunk * plan.chunk)]
fn prepare_chunks(
    x: &[f32],
    alpha: &[f32],
    beta: &[f32],
    a: &[f32],
    dt_bias: &[f32],
    sizes: DeltaSizes,
    prepared: &mut [f32],
    #[constant] plan: ChunkPlan,
) {
    let body = || {
        let (head, key_head) = (Group::id().y, Group::id().y % sizes.key_heads);
        let (chunk, d, threads) = (plan.chunk, plan.key_dim, host!(plan.chunk * plan.chunk));
        let me = Local::index();
        let start = Group::id().x * chunk;
        let length = (sizes.tokens - start).min(chunk);
        let line = host!(Lines::apart(d));
        let queries = Group::shared::<f32>(chunk * line);
        let keys = Group::shared::<f32>(chunk * line);
        // The logarithms of the decays, and then their sums g; and beta.
        let logarithms = Group::shared::<f32>(chunk);
        let decays = Group::shared::<f32>(chunk);
        let weights = Group::shared::<f32>(chunk);
        // I + M.
        let system = Group::shared::<f32>(chunk * chunk);
        #[unroll]
        for turn in 0..host!((chunk * d).div_ceil(threads)) {
            let i = me + turn * threads;
            if i < chunk * d {
                let (t, c) = (i / d, i % d);
                let exists = t < length;
                let place = (start + t.min(length - 1)) * sizes.channels + key_head * d + c;
                let (query, key) = (x[place], x[place + sizes.key_heads * d]);
                queries[t * line + c] = exists.select::<f32>(query, 0.0);
                keys[t * line + c] = exists.select::<f32>(key, 0.0);
            }
        }
        if me < chunk {
            let exists = me < length;
            let of_head = (start + me.min(length - 1)) * sizes.value_heads + head;
            let decay =
                host!(DeltaPlan::decay(sizes, alpha.at(of_head).get(), a.at(head).get(), dt_bias.at(head).get()));
            let weight = Activations::sigmoid(beta[of_head]);
            logarithms[me] = if exists { decay } else { 0.0 };
            weights[me] = if exists { weight } else { 0.0 };
        }
        Group::barrier();
        // Every sum adds in the order of the tokens.
        if me < chunk {
            let mut sum = 0.0f32;
            #[unroll]
            for t in 0..chunk {
                if t <= me {
                    sum += logarithms[t];
                }
            }
            decays[me] = sum;
        }
        Group::barrier();
        let to = (Group::id().x * sizes.value_heads + head) * plan.prepared();
        let (t, s) = (me / chunk, me % chunk);
        let mut of_keys = 0.0f32;
        let mut of_query = 0.0f32;
        if s <= t {
            for first in (0..d).step_by(8) {
                #[unroll]
                for c in 0..8u32 {
                    let key = keys[s * line + first + c];
                    of_keys += keys[t * line + first + c] * key;
                    of_query += queries[t * line + first + c] * key;
                }
            }
            let ratio = (decays[t] - decays[s]).exp();
            of_keys *= ratio * weights[t];
            of_query *= ratio;
        }
        system[me] = of_keys;
        prepared[to + chunk * chunk + me] = of_query;
        if me < chunk {
            let end = decays[length - 1];
            let exists = me < length;
            prepared[to + 2 * chunk * chunk + me] = decays[me].exp();
            prepared[to + 2 * chunk * chunk + chunk + me] = if exists { (end - decays[me]).exp() } else { 0.0 };
        }
        Group::barrier();
        // (I + M)^-1 diag(beta) by forward substitution, a column for each
        // invocation.
        if me < chunk {
            let column: Vec<Place<f32>> = (0..chunk).map(|_| Flow::variable(0.0f32.constant())).collect();
            #[unroll]
            for (t, solved) in (0u32..).zip(column.iter()) {
                let mut value = if me == t { weights[me] } else { 0.0f32 };
                #[unroll]
                for (s, earlier) in (0u32..).zip(column.iter()).take(t as usize) {
                    value -= system[t * chunk + s] * earlier.get();
                }
                prepared[to + t * chunk + me] = value;
                solved.set(value);
            }
        }
    };
    // SAFETY: the host checked the sizes of all buffers against the shape, and
    // tokens and columns beyond the last are replaced by the last.
    unsafe { Language::unchecked(body) };
}

/// The recurrence over many tokens, a chunk at a time (the chunkwise form of
/// Yang et al., "Gated Delta Networks", 2024). Within a chunk, with `g_t` the
/// sum of the logarithms of the decays up to token `t`, `S` the state at its
/// start, and `M[t, s] = beta_t exp(g_t - g_s) k_t · k_s` for `s < t`:
///
/// ```text
/// d   = (I + M)^-1 diag(beta) (V - diag(exp g) K S)
/// o_t = exp(g_t) S' q_t + sum_{s <= t} exp(g_t - g_s) (q_t · k_s) d_s
/// S  <- exp(g_C) S + sum_s exp(g_C - g_s) k_s d_s'
/// ```
///
/// which equals [`delta_by_token`]. Decays enter only as exponentials of
/// differences, which cannot overflow.
///
/// Chunks follow each other, and few workgroups have work, so what counts is
/// how long a chunk takes: the lanes keep all in registers and hand each
/// other what they need, without shared memory or barriers.
#[kernel(workgroup = plan.lanes)]
fn delta_by_chunk(
    x: &[f32],
    prepared: &[f32],
    sizes: DeltaSizes,
    state: &mut [f32],
    out: &mut [f32],
    #[constant] plan: ChunkPlan,
) {
    let body = || {
        let (head, key_head) = (Group::id().y, Group::id().y % sizes.key_heads);
        let lane = Subgroup::lane();
        let (chunk, d, rows, columns) = (plan.chunk, plan.key_dim, plan.rows(), plan.columns());
        let first_column = Group::id().x * columns;
        let first_row = lane * rows;
        // Half of the lanes get what the state gives for the keys, the others for
        // the queries: each lane for one column.
        let is_query = lane >= columns;
        let column = first_column + lane % columns;
        let has_column = column < sizes.value_dim;
        // Where a row of a column of the state is. Beyond the last column the
        // last is read, and nothing written.
        let place = |row: u32, slot: u32| {
            (head * d + first_row + row) * sizes.value_dim + (first_column + slot).min(sizes.value_dim - 1)
        };
        let held: Vec<Vec<Place<f32>>> = (0..columns)
            .map(|slot| (0..rows).map(|row| Flow::variable(state.at(place(row, slot)).get())).collect())
            .collect();
        for start in (0..sizes.tokens).step_by(chunk) {
            let length = (sizes.tokens - start).min(chunk);
            let entry = (start / chunk * sizes.value_heads + head) * plan.prepared();
            let of_updates = |t: u32, s: u32| prepared.at(entry + (t * chunk + s)).get();
            let of_outputs = |t: u32, s: u32| prepared.at(entry + (chunk * chunk + t * chunk + s)).get();
            let decay = |t: u32| prepared.at(entry + (2 * chunk * chunk + t)).get();
            let rest = |t: u32| prepared.at(entry + (2 * chunk * chunk + chunk + t)).get();
            // Tokens beyond the last read the last again. (They get zeros from
            // `prepared`, and are not written.)
            let token = |t: u32| (start + (length - 1).min(t)) * sizes.channels;
            let read = |first: Expr<u32>| -> Vec<Vec<Expr<f32>>> {
                (0..chunk)
                    .map(|t| (0..rows).map(|row| x.at(token(t) + first + row).get()).collect::<Vec<_>>())
                    .collect()
            };
            let of_head = key_head * d + first_row;
            let queries: Vec<Vec<Expr<f32>>> = read(of_head);
            let keys: Vec<Vec<Expr<f32>>> = read(sizes.key_heads * d + of_head);
            let value_at = 2 * sizes.key_heads * d + head * sizes.value_dim + column.min(sizes.value_dim - 1);
            let values: Vec<Expr<f32>> = (0..chunk).map(|t| x.at(token(t) + value_at).get()).collect();
            let given: Vec<Expr<f32>> = host!(
                (0..chunk as usize)
                    .map(|t| {
                        let part = |i: u32| {
                            let factors = if i < columns { &keys[t] } else { &queries[t] };
                            ChunkPlan::dot(factors, &held[(i % columns) as usize])
                        };
                        plan.sums(lane, &part) * decay(t as u32)
                    })
                    .collect()
            );
            // The updates of the lane's column, in the lanes of the keys and then
            // in all.
            let missing: Vec<Expr<f32>> =
                values.into_iter().zip(given.iter().copied()).map(|(value, given)| value - given).collect();
            let updates: Vec<Expr<f32>> = (0..chunk)
                .map(|t| {
                    let sum = missing.iter().copied().zip(0..t + 1).map(|(missing, s)| of_updates(t, s) * missing);
                    Subgroup::shuffle(ChunkPlan::total(sum), lane % columns)
                })
                .collect();
            #[unroll]
            for (t, given) in (0u32..).zip(given.iter().copied()) {
                let own = updates.iter().copied().zip(0..t + 1).map(|(update, s)| of_outputs(t, s) * update);
                let sum = given + ChunkPlan::total(own);
                if is_query && has_column && t < length {
                    out[((start + t) * sizes.value_heads + head) * sizes.value_dim + column] = sum;
                }
            }
            let keep = host!(decay(chunk - 1));
            let weighted: Vec<Expr<f32>> =
                updates.iter().copied().zip(0..chunk).map(|(update, t)| update * rest(t)).collect();
            #[unroll]
            for (slot, held) in (0u32..).zip(held.iter()) {
                let updates: Vec<Expr<f32>> =
                    weighted.iter().map(|update| host!(Subgroup::shuffle(*update, slot.constant()))).collect();
                #[unroll]
                for (row, held) in held.iter().enumerate() {
                    let added = host!(keys.iter().zip(&updates).map(|(keys, update)| keys[row] * *update));
                    held.set(held.get() * keep + ChunkPlan::total(added));
                }
            }
        }
        #[unroll]
        for (slot, held) in (0u32..).zip(held.iter()) {
            if first_column + slot < sizes.value_dim {
                #[unroll]
                for (row, held) in (0u32..).zip(held.iter()) {
                    state[place(row, slot)] = held.get();
                }
            }
        }
    };
    // SAFETY: the host checked the sizes of all buffers against the shape, and
    // tokens and columns beyond the last are replaced by the last.
    unsafe { Language::unchecked(body) };
}

/// `out = norm(out) * f(z)`, or `norm(out * f(z))`: one workgroup for each of
/// the `heads` heads of a token.
#[kernel(workgroup = threads)]
fn gate_outputs(
    out: &mut [f32],
    z: &[f32],
    norm: &[f32],
    eps: f32,
    width: u32,
    heads: u32,
    #[constant] gate: GateActivation,
    #[constant] threads: u32,
) {
    let (me, start) = (Local::index(), Group::id().x * width);
    let gates_first = host!(gate == GateActivation::SiLUFirst);
    let gate_of = |i: Expr<u32>| {
        let value = z[start + i];
        if host!(gate == GateActivation::Sigmoid) { Activations::sigmoid(value) } else { Activations::silu(value) }
    };
    let mut squares = 0.0f32;
    for i in (me..width).step_by(threads) {
        if gates_first {
            out[start + i] *= gate_of(i);
        }
        let value = out[start + i];
        squares += value * value;
    }
    let scale = Rows::inverse_rms(squares, width, eps);
    let weights = if gates_first { Group::id().x % heads * width } else { 0u32.constant() };
    for i in (me..width).step_by(threads) {
        let normed = out[start + i] * scale * norm[weights + i];
        out[start + i] = if gates_first { normed } else { normed * gate_of(i) };
    }
}

/// The gate of a token's stream from its normalized key and query, and the
/// value times it.
#[kernel(workgroup = threads)]
fn gate_ngrams(
    key: &[f32],
    hidden: &[f32],
    value: &[f32],
    key_norm: &[f32],
    query_norm: &[f32],
    streams: u32,
    width: u32,
    eps: f32,
    gated: &mut [f32],
    #[constant] sees_zero: bool,
    #[constant] threads: u32,
) {
    let (row, me) = (Group::id().x, Local::index());
    let (start, norms, values) = (row * width, row % streams * width, row / streams * width);
    let mut keys = 0.0f32;
    let mut queries = 0.0f32;
    let mut products = 0.0f32;
    for i in (me..width).step_by(threads) {
        let (k, q) = (key[start + i], hidden[start + i]);
        keys += k * k;
        queries += q * q;
        products += k * key_norm[norms + i] * q * query_norm[norms + i];
    }
    let scales = Rows::inverse_rms(keys, width, eps) * Rows::inverse_rms(queries, width, eps);
    let dot = Rows::sum(products) * scales * (width as f32).recip_sqrt();
    // (`max` would hide a NaN.)
    let size = dot.abs();
    let root = Language::lt(size, 1e-6f32).select::<f32>(1e-6, size).sqrt();
    // (With `sees_zero` nothing in common is no common ground, else a little.)
    let signed = if sees_zero && dot == 0.0 {
        0.0
    } else if dot < 0.0 {
        -root
    } else {
        root
    };
    let gate = Activations::sigmoid(signed);
    for i in (me..width).step_by(threads) {
        gated[start + i] = value[values + i] * gate;
    }
}

/// `hidden += gated + silu(sum_k conv[k, c] * inputs[t + k * dilation, c])`.
#[kernel]
fn convolve_ngrams(
    inputs: &[f32],
    gated: &[f32],
    conv: &[f32],
    hidden: &mut [f32],
    channels: u32,
    dilation: u32,
    #[constant] taps: u32,
) {
    let (c, token) = (Global::id().x, Global::id().y);
    let mut sum = 0.0f32;
    #[unroll]
    for k in 0..taps {
        sum += conv[k * channels + c] * inputs[(token + k * dilation) * channels + c];
    }
    let at = token * channels + c;
    hidden[at] += gated[at] + Activations::silu(sum);
}

impl Device {
    /// Calls of at least this many tokens take them a chunk at a time.
    const DELTA_CHUNKED: usize = 32;
    /// The most values of a key: a lane holds a column of a head's state.
    const DELTA_KEYS: usize = 1024;
    /// The values of a key that chunks can have: [`prepare_chunks`] adds up eight at a time.
    const DELTA_CHUNKED_KEYS: RangeInclusive<u32> = 8..=128;

    /// One Gated DeltaNet step over `d.n` tokens. `history` holds
    /// `conv_kernel - 1` rows of channels, `state` `value_heads * key_dim *
    /// value_dim` values; both are updated. With `first` (two tokens only),
    /// a history and a state get what they are after the first token.
    pub fn delta_net(
        self: &Arc<Device>,
        d: DeltaNetArguments<'_>,
        history: &mut DeviceBuffer,
        state: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
        first: Option<(&mut DeviceBuffer, &mut DeviceBuffer)>,
    ) -> Result<(), DeviceError> {
        const WHAT: &str = "delta_net";
        let shape = d.shape;
        shape.check()?;
        let keys = Size::product(&[1 + shape.updates, shape.key_heads, shape.key_dim], WHAT)?;
        let inner = Size::product(&[shape.value_heads, shape.value_dim], WHAT)?;
        let channels = shape.channels();
        let total = Size::product(&[d.n, channels], WHAT)?;
        if d.n == 0
            || keys == 0
            || inner == 0
            || !shape.value_heads.is_multiple_of(shape.key_heads)
            || shape.conv_kernel == 0
            || shape.key_dim > Device::DELTA_KEYS
        {
            return Err(DeviceError::argument("delta_net: unsupported shape"));
        }
        let gates = d.n * shape.value_heads;
        let held = Size::product(&[shape.conv_kernel - 1, channels], WHAT)?;
        let states = Size::product(&[inner, shape.key_dim], WHAT)?;
        self.check_f32(d.qkv, total, "qkv")?;
        self.check_f32(d.z, Size::product(&[d.n, inner], WHAT)?, "z")?;
        self.check_f32(d.alpha, gates, "alpha")?;
        self.check_f32(d.beta, gates * shape.updates, "beta")?;
        self.check_f32(d.conv, Size::product(&[shape.conv_kernel, channels], WHAT)?, "conv")?;
        self.check_f32(d.a, shape.value_heads, "a")?;
        self.check_f32(d.dt_bias, shape.value_heads, "dt_bias")?;
        self.check_f32(d.norm, shape.norm_values(), "norm")?;
        self.check_f32(history, held, "history")?;
        self.check_f32(state, states, "state")?;
        self.check_f32(out, d.n * inner, "delta_net output")?;
        if let Some((first_history, first_state)) = &first {
            if d.n != 2 {
                return Err(DeviceError::argument("delta_net: a checkpoint requires two tokens"));
            }
            self.check_f32(first_history, held, "checkpoint history")?;
            self.check_f32(first_state, states, "checkpoint state")?;
        }
        Size::index(Size::sum(&[total, held], WHAT)?, WHAT)?;
        Size::index(states, WHAT)?;
        let index = |value: usize| Size::index(value, WHAT);
        let sizes = DeltaSizes {
            tokens: index(d.n)?,
            channels: index(channels)?,
            key_heads: index(shape.key_heads)?,
            value_heads: index(shape.value_heads)?,
            value_dim: index(shape.value_dim)?,
            decay_min: shape.decay_min.unwrap_or(f32::NEG_INFINITY),
        };
        let taps = index(shape.conv_kernel)?;
        let unused = self.unused()?;
        let (x, scratch) = (d.qkv.typed::<f32>(total)?, self.alloc(total * 4)?);
        let mixed = scratch.typed::<f32>(total)?;
        let past = if held > 0 { history.typed(held)? } else { unused.clone() };
        self.run(
            convolve(&x, &past, &d.conv.floats()?, &mixed, sizes.channels, taps),
            [sizes.channels, sizes.tokens].into(),
        )?;
        let (first_history, first_state) = match first {
            Some((history, state)) if held > 0 => (Some(history.typed::<f32>(held)?), Some(state.typed(states)?)),
            Some((_, state)) => (None, Some(state.typed::<f32>(states)?)),
            None => (None, None),
        };
        if held > 0 {
            let (kept, keeps) = (first_history.as_ref().unwrap_or(&unused), first_history.is_some());
            let kernel = update_history(&x, &past, kept, sizes.channels, sizes.tokens, taps, keeps);
            self.run(kernel, sizes.channels.into())?;
        }
        let key_dim = index(shape.key_dim)?;
        let heads = (1 + shape.updates) * shape.key_heads;
        let threads = self.threads_for(shape.key_dim);
        let kernel = normalize_queries_and_keys(&mixed, sizes, key_dim, index(heads)?, threads);
        self.run(kernel, Dispatch::Groups([index(d.n * heads)?, 1, 1]))?;
        let (alpha, beta) = (d.alpha.typed(gates)?, d.beta.typed(gates * shape.updates)?);
        let (a, dt_bias) = (d.a.typed(shape.value_heads)?, d.dt_bias.typed(shape.value_heads)?);
        let (states, results) = (state.typed(states)?, out.typed::<f32>(d.n * inner)?);
        // (A state is read twice for a token, and changed twice.)
        self.spend(&[4, d.n, inner, shape.key_dim])?;
        let lanes = self.info().subgroup_size;
        let processor = self.plan.share != Share::Runs;
        let chunked = !processor
            && shape.updates == 1
            && d.n >= Device::DELTA_CHUNKED
            && lanes >= 4
            && key_dim.is_power_of_two()
            && key_dim >= lanes
            && Device::DELTA_CHUNKED_KEYS.contains(&key_dim);
        let (kernel, columns) = if chunked {
            // Measured with 4096 tokens: long chunks spare an RX 9060 XT
            // waiting for memory, and take an M5 more registers than it has.
            let chunk = if self.info().backend == BackendKind::Metal { 2 } else { 8 };
            let plan = ChunkPlan { lanes, key_dim, chunk };
            let chunks = sizes.tokens.div_ceil(plan.chunk);
            let count = Size::product(&[chunks as usize, shape.value_heads, plan.prepared() as usize], WHAT)?;
            Size::index(count, WHAT)?;
            let scratch = self.alloc(count * 4)?;
            let prepared = scratch.typed::<f32>(count)?;
            let kernel = prepare_chunks(&mixed, &alpha, &beta, &a, &dt_bias, sizes, &prepared, plan);
            self.run(kernel, Dispatch::Groups([chunks, sizes.value_heads, 1]))?;
            (delta_by_chunk(&mixed, &prepared, sizes, &states, &results, plan), plan.columns())
        } else {
            // The lanes of a processor are neighbouring columns, which lie
            // together in the state.
            // Sums over lanes need keys of a power of two.
            let is_even = (8..=256).contains(&key_dim) && key_dim.is_power_of_two();
            let (threads, parts) = match (processor, is_even) {
                (true, _) => (lanes, 1),
                (false, true) => (256, 4),
                (false, false) => (256, 1),
            };
            let (kept, keeps_first) = (first_state.as_ref().unwrap_or(&unused), first_state.is_some());
            let plan = DeltaPlan { threads, key_dim, parts, updates: index(shape.updates)?, keeps_first };
            let kernel = delta_by_token(&mixed, &alpha, &beta, &a, &dt_bias, sizes, &states, &results, kept, plan);
            (kernel, plan.columns())
        };
        let groups = sizes.value_dim.div_ceil(columns);
        self.run(kernel, Dispatch::Groups([groups, sizes.value_heads, 1]))?;
        let kernel = gate_outputs(
            &results,
            &d.z.typed(d.n * inner)?,
            &d.norm.typed(shape.norm_values())?,
            shape.eps,
            sizes.value_dim,
            sizes.value_heads,
            shape.gate,
            self.threads_for(shape.value_dim),
        );
        self.run(kernel, Dispatch::Groups([index(gates)?, 1, 1]))
    }

    /// An embedding added to each stream of a hyper-connected residual `hidden`
    /// (`n` rows of `streams * width`) as far as the stream asks for it
    /// (DeepSeek's Engram):
    ///
    /// ```text
    /// g[t, s] = sigmoid(signed_sqrt(norm(key[t, s]) * weight[s] · norm(hidden[t, s]) / sqrt(width)))
    /// hidden[t, s] += value[t] * g[t, s]
    /// ```
    ///
    /// where `signed_sqrt(0)` is that of a small positive number.
    #[allow(clippy::too_many_arguments)]
    pub fn add_gated(
        self: &Arc<Device>,
        n: usize,
        [streams, width]: [usize; 2],
        key: &DeviceBuffer,
        value: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
        hidden: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        const WHAT: &str = "add_gated";
        let channels = Size::product(&[streams, width], WHAT)?;
        let all = Size::product(&[n, channels], WHAT)?;
        if all == 0 {
            return Err(DeviceError::argument("add_gated: sizes"));
        }
        self.check_f32(key, all, "gated key")?;
        self.check_f32(value, n * width, "gated value")?;
        self.check_f32(weight, channels, "gate weight")?;
        self.check_f32(hidden, all, "gated hidden")?;
        Size::index(all, WHAT)?;
        let (gated, ones) = (self.alloc(all * 4)?, self.upload_f32(&vec![1.0; channels])?);
        let kernel = gate_ngrams(
            &key.typed(all)?,
            &hidden.typed(all)?,
            &value.typed(n * width)?,
            &weight.typed(channels)?,
            &ones.typed(channels)?,
            Size::index(streams, WHAT)?,
            Size::index(width, WHAT)?,
            eps,
            &gated.typed(all)?,
            false,
            self.threads_for(width),
        );
        self.run(kernel, Dispatch::Groups([Size::index(n * streams, WHAT)?, 1, 1]))?;
        self.add(hidden, &gated, all)
    }

    /// An n-gram embedding added to a hyper-connected residual `hidden` (`n`
    /// rows of `streams * width`):
    ///
    /// ```text
    /// k = norm(key, key_norm)        q = norm(hidden, query_norm)     (per stream)
    /// g[t, s] = sigmoid(signed_sqrt(k[t, s] · q[t, s] / sqrt(width)))
    /// gated[t, s] = value[t] * g[t, s]
    /// hidden += gated + silu(causal_conv(norm(gated, conv_norm)))
    /// ```
    ///
    /// `norms` are those of keys, queries and the convolution's input;
    /// `history` holds the last `(conv_kernel - 1) * dilation` inputs of the
    /// convolution and is updated.
    #[allow(clippy::too_many_arguments)]
    pub fn ngram_mix(
        self: &Arc<Device>,
        n: usize,
        shape: NgramShape,
        key: &DeviceBuffer,
        value: &DeviceBuffer,
        norms: [&DeviceBuffer; 3],
        conv: &DeviceBuffer,
        history: &mut DeviceBuffer,
        hidden: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        const WHAT: &str = "ngram_mix";
        let channels = Size::product(&[shape.streams, shape.width], WHAT)?;
        let new = Size::product(&[n, channels], WHAT)?;
        if new == 0 || shape.conv_kernel == 0 || shape.conv_kernel > DeltaNetShape::MAX_TAPS || shape.dilation == 0 {
            return Err(DeviceError::argument("ngram_mix: sizes"));
        }
        let rows = Size::product(&[shape.conv_kernel - 1, shape.dilation], WHAT)?;
        let held = Size::product(&[rows, channels], WHAT)?;
        let taps = Size::product(&[shape.conv_kernel, channels], WHAT)?;
        self.check_f32(key, new, "ngram key")?;
        self.check_f32(value, Size::product(&[n, shape.width], WHAT)?, "ngram value")?;
        for norm in norms {
            self.check_f32(norm, channels, "ngram norm")?;
        }
        self.check_f32(conv, taps, "ngram conv")?;
        self.check_f32(history, held, "ngram history")?;
        self.check_f32(hidden, new, "ngram hidden")?;
        let all = Size::sum(&[held, new], WHAT)?;
        Size::index(all, WHAT)?;
        let index = |value: usize| Size::index(value, WHAT);
        let [key_norm, query_norm, conv_norm] = norms;
        let gated = self.alloc(new * 4)?;
        let mut inputs = self.alloc(Size::product(&[all, 4], WHAT)?)?;
        let mut normed = self.alloc(new * 4)?;
        let threads = self.threads_for(shape.width);
        let kernel = gate_ngrams(
            &key.typed(new)?,
            &hidden.typed(new)?,
            &value.floats()?,
            &key_norm.typed(channels)?,
            &query_norm.typed(channels)?,
            index(shape.streams)?,
            index(shape.width)?,
            shape.eps,
            &gated.typed(new)?,
            true,
            threads,
        );
        self.run(kernel, Dispatch::Groups([index(n * shape.streams)?, 1, 1]))?;
        self.rms_norm(&gated, conv_norm, shape.eps, n * shape.streams, shape.width, shape.streams, &mut normed)?;
        inputs.copy_f32(0, history, 0, held)?;
        inputs.copy_f32(held, &normed, 0, new)?;
        let kernel = convolve_ngrams(
            &inputs.typed(all)?,
            &gated.typed(new)?,
            &conv.typed(taps)?,
            &hidden.typed(new)?,
            index(channels)?,
            index(shape.dilation)?,
            index(shape.conv_kernel)?,
        );
        self.run(kernel, [index(channels)?, index(n)?].into())?;
        history.copy_f32(0, &inputs, new, held)
    }
}
