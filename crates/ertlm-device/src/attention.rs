//! Attention over paged caches.
//!
//! Every kernel computes in the log2 domain: queries are scaled by
//! `log2(e) / sqrt(head_dim)` and probabilities are powers of two of the
//! scores.

use std::ops::Range;
use std::sync::Arc;

use mibri::ir::TileShape;
use mibri::kernel::{Expr, Float, Tile};
use mibri::prelude::*;
use mibri::{Access, Buffer, half};

use crate::blocks::Share;
use crate::device::Device;
use crate::error::{DeviceError, Size};
use crate::index::BlockSelection;
use crate::kv::{CacheView, Half, KVType, PagedKV};
use crate::memory::DeviceBuffer;
use crate::products::Lines;
use crate::rows::Activations;
use crate::shapes::AttentionShape;

/// The sizes of an attention, inside a kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
struct Sizes {
    tokens: u32,
    /// Position of the first token.
    start: u32,
    heads: u32,
    kv_heads: u32,
    /// Tokens of the selection, and those of them before the first.
    chosen: u32,
    first_chosen: u32,
    /// Blocks listed for each token at most, and the positions of a block.
    listed: u32,
    block: u32,
    /// Parts the positions are divided into, of all sources together, and the
    /// first of this one's and how many it has.
    splits: u32,
    first_split: u32,
    own_splits: u32,
    /// Positions of tokens for each row of the cache: a token sees the rows
    /// that are complete with it, and of those the last `window`.
    per_row: u32,
    window: u32,
    /// Words of a token's mask of blocks, and entries of a group's list.
    words: u32,
    stride: u32,
}

/// What `(ln 2)^-1` makes of a softmax: powers of two instead of `e`.
struct Scores;

impl Scores {
    fn scale(head_dim: u32) -> f32 {
        std::f32::consts::LOG2_E / (head_dim as f32).sqrt()
    }

    /// `numerator / denominator`; 0 where nothing was seen. (Not where the
    /// denominator is NaN: a broken input must show.)
    fn mean(numerator: Expr<f32>, denominator: Expr<f32>) -> Expr<f32> {
        Language::eq(denominator, 0.0f32).select::<f32>(0.0, numerator / denominator)
    }

    /// 2 to the power of `difference`, where negative infinity (nothing
    /// seen yet) gives 0 and never NaN.
    fn weight(score: Expr<f32>, most: Expr<f32>) -> Expr<f32> {
        Language::eq(score, f32::NEG_INFINITY).select::<f32>(0.0, (score - most).exp2())
    }
}

/// How [`attend_few`] is compiled.
#[derive(Clone, Copy, Debug)]
struct FewPlan {
    head_dim: u32,
    /// Query heads of a workgroup, which share the reading of keys and values.
    group: u32,
    kv_type: KVType,
    /// Whether the cache's keys are its values too.
    tied: bool,
    /// Whether tokens attend to the blocks listed for them, and then whether
    /// also to their own incomplete one.
    selects: bool,
    tails: bool,
    /// Whether a gate follows each query.
    gated: bool,
    threads: u32,
    /// How the lanes divide a head's values.
    share: Share,
}

impl FewPlan {
    /// Query heads of a workgroup.
    fn group(head_dim: usize) -> usize {
        if head_dim <= 256 { 8 } else { 4 }
    }

    /// How far a score may lie above a head's reference before that rises:
    /// 2^64 leaves `f32` room for the sums.
    const RISE: f32 = 64.0;

    /// Values of a head that a lane holds, at most.
    fn each(self, lanes: u32) -> u32 {
        let each = self.head_dim.div_ceil(lanes);
        if self.share == Share::Runs { each.next_power_of_two() } else { each }
    }

    /// Values from one query to the next.
    fn line(self) -> u32 {
        if self.gated { 2 * self.head_dim } else { self.head_dim }
    }
}

/// Few tokens over many positions. A workgroup takes a split of a token's
/// positions, a key/value head and some of its query heads. Each subgroup
/// takes every so-many-th position and keeps its own running softmax, so
/// that subgroups wait for each other only at the end. A subgroup reads a
/// whole key and value for each position, spread over its lanes.
#[kernel(workgroup = plan.threads)]
fn attend_few(
    query_gate: &[f32],
    pages: &[u64],
    selection: &[u32],
    sizes: Sizes,
    parts: &mut [f32],
    #[constant] plan: FewPlan,
) {
    let body = || {
        let (lanes, d) = host!((Subgroup::size(), plan.head_dim));
        let subgroups = host!(plan.threads / lanes);
        // Values of a head in each lane.
        let each = host!(plan.each(lanes));
        let (split, token) = (Group::id().x, Group::id().z);
        let of_kv = sizes.heads / sizes.kv_heads;
        let chunks = of_kv.div_ceil(plan.group);
        let kv = Group::id().y / chunks;
        let first_head = kv * of_kv + Group::id().y % chunks * plan.group;
        // The rows complete with the token.
        let complete = (sizes.start + token + 1) / sizes.per_row;
        let (lane, subgroup) = (Subgroup::lane(), Subgroup::id());
        // Which values, and whether they exist. (Those that do not are the first
        // again.)
        let is_even = host!(each * lanes == d);
        let columns: Vec<(Expr<u32>, Expr<bool>)> = host!(plan.share.spread(each))
            .into_iter()
            .map(|c| {
                if is_even {
                    (c, true.constant())
                } else {
                    (Language::lt(c, d).select::<u32>(c, 0u32), Language::lt(c, d))
                }
            })
            .collect();
        let places: Vec<Expr<u32>> = columns.iter().copied().map(|(column, _)| column).collect();
        let cache = host!(CacheView { pages, width: sizes.kv_heads * d, kv_type: plan.kv_type, tied: plan.tied });
        let row = |g: u32| token * sizes.heads + first_head + g;
        let exists = |g: u32| first_head + g < (kv + 1) * of_kv;
        let queries: Vec<Vec<Expr<f32>>> = (0..plan.group)
            .map(|g| {
                columns
                    .iter()
                    .copied()
                    .map(|(column, has_value)| {
                        // (A head that does not exist reads the last again.)
                        let head = (first_head + g).min((kv + 1) * of_kv - 1);
                        let from = (token * sizes.heads + head) * plan.line() + column;
                        let value = query_gate.at(from).get() * host!(Scores::scale(d));
                        (exists(g) & has_value).select::<f32>(value, 0.0)
                    })
                    .collect()
            })
            .collect();
        let zero = || Flow::variable(0.0f32.constant());
        let sums: Vec<Vec<Place<f32>>> = (0..plan.group).map(|_| (0..each).map(|_| zero()).collect()).collect();
        // The score that each head's powers of two are relative to.
        let references: Vec<Place<f32>> =
            (0..plan.group).map(|_| Flow::variable(f32::NEG_INFINITY.constant())).collect();
        let total: Vec<Place<f32>> = (0..plan.group).map(|_| zero()).collect();
        // The rows the token attends to: the last of the complete ones, or its
        // listed blocks and then its own incomplete one.
        let tail = if !plan.selects {
            complete - complete.min(sizes.window)
        } else if plan.tails {
            complete / sizes.block * sizes.block
        } else {
            complete
        };
        let own_choice = sizes.first_chosen + token;
        let chosen = if plan.selects { selection[own_choice] * sizes.block } else { 0u32.constant() };
        let items = chosen + (complete - tail);
        let per = items.div_ceil(sizes.own_splits);
        let (begin, end) = ((split * per).min(items), (split * per + per).min(items));
        for item in (begin + subgroup..end).step_by(subgroups) {
            let place = if plan.selects {
                let listed =
                    selection[sizes.chosen + own_choice * sizes.listed + (item / sizes.block).min(sizes.listed - 1)];
                if item < chosen { listed * sizes.block + item % sizes.block } else { tail + (item - chosen) }
            } else {
                tail + item
            };
            // SAFETY: the cache holds every row up to the token's.
            let (key, value) = unsafe {
                (
                    cache.load_spread(place, Half::Keys, kv * d, places.as_slice(), plan.share, is_even),
                    cache.load_spread(place, Half::Values, kv * d, places.as_slice(), plan.share, is_even),
                )
            };
            #[unroll]
            for ((query, sums), (reference, total)) in
                queries.iter().zip(sums.iter()).zip(references.iter().zip(total.iter()))
            {
                let score =
                    Subgroup::add(host!(query.iter().zip(&key).fold(0.0f32.constant(), |s, (q, k)| s + *q * *k)));
                // Only the first score, and one far above the reference, become
                // the reference: rescaling the sums each time a score rises
                // would take more time than all the rest.
                let before = reference.get();
                if before == f32::NEG_INFINITY || score > before + FewPlan::RISE {
                    let correction = host!(Scores::weight(before, score));
                    reference.set(score);
                    total.set(total.get() * correction);
                    #[unroll]
                    for sum in sums.iter() {
                        sum.set(sum.get() * correction);
                    }
                }
                let weight = (score - reference.get()).exp2();
                total.set(total.get() + weight);
                #[unroll]
                for (sum, value) in sums.iter().zip(value.iter().copied()) {
                    sum.set(sum.get() + weight * value);
                }
            }
        }
        if subgroups == 1 {
            #[unroll]
            for (g, ((sums, reference), total)) in (0u32..).zip(sums.iter().zip(references.iter()).zip(total.iter())) {
                if exists(g) {
                    let to = (row(g) * sizes.splits + sizes.first_split + split) * (d + 2);
                    #[unroll]
                    for ((column, has_value), sum) in columns.iter().copied().zip(sums.iter()) {
                        if has_value {
                            parts[to + column] = sum.get();
                        }
                    }
                    if lane == 0 {
                        parts[to + d] = reference.get();
                        parts[to + d + 1] = total.get();
                    }
                }
            }
        } else {
            // The subgroups' results one after another, so that the sum is the same
            // on every run: rescaled to the highest reference of all.
            let highest = Group::shared::<f32>(subgroups * plan.group);
            let totals = Group::shared::<f32>(subgroups * plan.group);
            let merged = Group::shared::<f32>(plan.group * d);
            for i in (Local::index()..plan.group * d).step_by(plan.threads) {
                merged[i] = 0.0;
            }
            if lane == 0 {
                #[unroll]
                for (g, (reference, total)) in (0u32..).zip(references.iter().zip(total.iter())) {
                    highest[subgroup * plan.group + g] = reference.get();
                    totals[subgroup * plan.group + g] = total.get();
                }
            }
            Group::barrier();
            let of_all: Vec<Expr<f32>> = (0..plan.group)
                .map(|g| {
                    (0..subgroups)
                        .fold(f32::NEG_INFINITY.constant(), |m, s| m.max(highest.at(s * plan.group + g).get()))
                })
                .collect();
            #[unroll]
            for turn in 0..subgroups {
                if subgroup == turn {
                    #[unroll]
                    for (g, ((sums, reference), of_all)) in
                        (0u32..).zip(sums.iter().zip(references.iter()).zip(of_all.iter().copied()))
                    {
                        let scale = host!(Scores::weight(reference.get(), of_all));
                        #[unroll]
                        for ((column, has_value), sum) in columns.iter().copied().zip(sums.iter()) {
                            if has_value {
                                merged[g * d + column] += sum.get() * scale;
                            }
                        }
                    }
                }
                Group::barrier();
            }
            #[unroll]
            for (g, of_all) in (0u32..).zip(of_all.iter().copied()) {
                if exists(g) {
                    let to = (row(g) * sizes.splits + sizes.first_split + split) * (d + 2);
                    for i in (Local::index()..d).step_by(plan.threads) {
                        parts[to + i] = merged[g * d + i];
                    }
                    if Local::index() == 0 {
                        let mut sum = 0.0f32;
                        #[unroll]
                        for s in 0..subgroups {
                            sum += totals[s * plan.group + g]
                                * host!(Scores::weight(highest.at(s * plan.group + g).get(), of_all));
                        }
                        parts[to + d] = of_all;
                        parts[to + d + 1] = sum;
                    }
                }
            }
        }
    };
    // SAFETY: the host checked the sizes of all buffers against the shape, and
    // what does not exist is not read.
    unsafe { Language::unchecked(body) };
}

/// Joins the splits of each query head's positions and applies its gate, if
/// there is one. With `sunk`, a score that belongs to no position, one for
/// each head, takes a part of every softmax.
#[kernel(workgroup = 64)]
fn join_splits(
    parts: &[f32],
    query_gate: &[f32],
    sinks: &[f32],
    out: &mut [f32],
    splits: u32,
    heads: u32,
    #[constant] head_dim: u32,
    #[constant] gated: bool,
    #[constant] sunk: bool,
) {
    let body = || {
        let (i, row) = (Global::id().x, Global::id().y);
        let start = row * splits * (head_dim + 2);
        let sink =
            if sunk { sinks[row % heads] * host!(std::f32::consts::LOG2_E) } else { f32::NEG_INFINITY.constant() };
        let mut most = sink;
        for s in 0..splits {
            most = most.max(parts[start + s * (head_dim + 2) + head_dim]);
        }
        let mut numerator = 0.0f32;
        let mut denominator = host!(Scores::weight(sink, most.get()));
        for s in 0..splits {
            let part = start + s * (head_dim + 2);
            let weight = host!(Scores::weight(parts.at(part + head_dim).get(), most.get()));
            numerator += weight * parts[part + i];
            denominator += weight * parts[part + head_dim + 1];
        }
        let mean = host!(Scores::mean(numerator.get(), denominator.get()));
        out[row * head_dim + i] =
            if gated { mean * Activations::sigmoid(query_gate[row * (2 * head_dim) + head_dim + i]) } else { mean };
    };
    // SAFETY: the host checked the sizes of all buffers against the shape, and
    // what does not exist is not read.
    unsafe { Language::unchecked(body) };
}

/// The queries of each key/value head together, one row after another, for
/// the matrix units: row `kv * n * group + t * group + g`.
#[kernel]
fn pack_queries<S: Float>(query_gate: &[f32], sizes: Sizes, queries: &mut [S], #[constant] head_dim: u32) {
    let body = || {
        let (i, row) = (Global::id().x, Global::id().y);
        let group = sizes.heads / sizes.kv_heads;
        let (kv, rest) = (row / (sizes.tokens * group), row % (sizes.tokens * group));
        let (token, g) = (rest / group, rest % group);
        let from = (token * sizes.heads + kv * group + g) * (2 * head_dim) + i;
        // (Rows of zeros follow, up to whole workgroups.)
        queries[row * head_dim + i] = if row < sizes.tokens * sizes.heads {
            (query_gate[from] * host!(Scores::scale(head_dim))).cast::<S>()
        } else {
            S::from_f64(0.0).constant()
        };
    };
    // SAFETY: the host checked the sizes of all buffers against the shape, and
    // what does not exist is not read.
    unsafe { Language::unchecked(body) };
}

/// Bit `b` of a token's words is set when block `b` is listed for it.
#[kernel(workgroup = 64)]
fn mark_blocks(selection: &[u32], sizes: Sizes, mask: &mut [u32]) {
    let (token, me) = (Group::id().x, Local::index());
    for i in (me..sizes.words).step_by(64) {
        mask[token * sizes.words + i] = 0;
    }
    Group::barrier();
    let own_choice = sizes.first_chosen + token;
    for i in (me..selection[own_choice]).step_by(64) {
        let block = selection[sizes.chosen + own_choice * sizes.listed + i];
        mask[token * sizes.words + block / 32].atomic_or(1u32 << (block % 32));
    }
}

/// The blocks that any of `queries` consecutive tokens attends to, in order,
/// with the tokens' own incomplete blocks: entry 0 of a group's list is
/// their number.
#[kernel(workgroup = 128)]
fn list_blocks(mask: &[u32], sizes: Sizes, lists: &mut [u32], #[constant] queries: u32) {
    let (group, me) = (Group::id().x, Local::index());
    let first = group * queries;
    let last = (first + queries).min(sizes.tokens) - 1;
    let tail_first = (sizes.start + first + 1) / sizes.block;
    let tail_last = (sizes.start + last) / sizes.block;
    let bits = |word: Expr<u32>| {
        let of_tokens = (0..queries)
            .fold(0u32.constant(), |bits, t| bits | mask.at((first + t).min(last) * sizes.words + word).get());
        // Bits tail_first ..= tail_last, as far as they are in this word.
        let start = word * 32;
        let from = tail_first.max(start).min(start + 32) - start;
        let to = (tail_last + 1).max(start).min(start + 32) - start;
        let below = |n: Expr<u32>| Language::eq(n, 32u32).select::<u32>(u32::MAX, (1u32.constant() << n) - 1);
        of_tokens | (below(to) & !below(from.min(to)))
    };
    let per = sizes.words.div_ceil(128);
    let (begin, end) = ((me * per).min(sizes.words), (me * per + per).min(sizes.words));
    let mut own = 0u32;
    for word in begin..end {
        own += bits(word).count_ones();
    }
    let counts = Group::shared::<u32>(128);
    counts[me] = own;
    Group::barrier();
    let mut before = 0u32;
    for i in 0..me {
        before += counts[i];
    }
    let to = group * (sizes.stride + 1);
    if me == 127 {
        lists[to] = (before + own).min(sizes.stride);
    }
    for word in begin..end {
        let mut left = bits(word);
        while left != 0 {
            if before < sizes.stride {
                lists[to + 1 + before] = word * 32 + left.trailing_zeros();
            }
            before += 1;
            left &= left - 1;
        }
    }
}

/// How [`attend_many`] is compiled.
#[derive(Clone, Copy, Debug)]
struct ManyPlan {
    tile: TileShape,
    lanes: u32,
    head_dim: u32,
    /// Query rows of a workgroup: tokens by the heads of a key/value head.
    rows: u32,
    kv_type: KVType,
    selects: bool,
    /// The positions are those of lists of blocks, not all in order.
    lists: bool,
    /// Whether rows of positions lie apart as [`Lines`] says, which takes
    /// half as much memory again.
    spreads: bool,
}

impl ManyPlan {
    /// Positions computed at a time.
    const POSITIONS: u32 = 16;
    /// Query rows of a subgroup.
    const SLICE: u32 = 16;
    /// Dimensions of a head that a subgroup takes at most.
    const DIMENSIONS: u32 = 128;
    /// How far above the first the highest score of a row may rise before
    /// its sums are put away: 2^12 leaves `f16` room for the powers.
    const RISE: f32 = 12.0;

    /// Tokens of a workgroup.
    fn tokens(&self, s: AttentionShape) -> usize {
        self.rows as usize / (s.heads / s.kv_heads)
    }

    /// Dimensions of a head that a subgroup takes.
    fn dimensions(&self) -> u32 {
        self.head_dim.min(ManyPlan::DIMENSIONS)
    }

    /// Subgroups that share a head's dimensions.
    fn shares(&self) -> u32 {
        self.head_dim / self.dimensions()
    }

    fn threads(&self) -> u32 {
        self.rows / ManyPlan::SLICE * self.shares() * self.lanes
    }

    /// Values from one key to the next.
    fn key_line(&self) -> u32 {
        Lines::apart(self.head_dim)
    }

    /// Values from one row of positions to the next, of values and powers.
    fn position_line(&self) -> u32 {
        if self.spreads { Lines::apart(ManyPlan::POSITIONS) } else { ManyPlan::POSITIONS }
    }

    /// Room for some positions' keys, and then their values.
    fn staged(&self) -> u32 {
        (ManyPlan::POSITIONS * self.key_line()).max(self.head_dim * self.position_line())
    }

    /// Bytes that a workgroup shares.
    fn shared_memory(&self) -> u32 {
        let factor = self.tile.a.size();
        let staged = self.staged() * factor;
        let scores = self.shares() * self.rows * ManyPlan::POSITIONS * 4;
        let powers = self.rows * self.position_line() * factor;
        let tiles = self.threads() / self.lanes * self.tile.rows * self.tile.columns * 4;
        let factors = self.rows * 8;
        // (And one word, rounded up to what devices align to.)
        staged + scores + powers + tiles + factors + 16
    }
}

/// Many tokens (prompts), on matrix units. A workgroup takes consecutive
/// tokens and every query head of one key/value head, so that each key and
/// value serves all of them. The sums `P V` stay in the matrix units, where
/// they cannot be rescaled when a row's highest score rises: powers of two
/// are taken relative to the first highest score, and only when a row rises
/// far above it are the sums put away in memory and started again.
#[kernel(workgroup = plan.threads())]
fn attend_many<S: Float>(
    queries: &[S],
    pages: &[u64],
    mask: &[u32],
    lists: &[u32],
    sizes: Sizes,
    parts: &mut [f32],
    #[constant] plan: ManyPlan,
) {
    let body = || {
        let (d, tile) = (plan.head_dim, plan.tile);
        let (positions, slice_rows) = (ManyPlan::POSITIONS, ManyPlan::SLICE);
        let (dimensions, shares, threads) = host!((plan.dimensions(), plan.shares(), plan.threads()));
        let me = Local::index();
        let (lane, subgroup) = (Subgroup::lane(), Subgroup::id());
        let (share, slice) = (subgroup % shares, subgroup / shares);
        let first_dimension = share * dimensions;
        let group = sizes.heads / sizes.kv_heads;
        let kv = Group::id().y;
        let first_row = Group::id().x * plan.rows;
        // This lane's query row: `slice_rows` rows by the lanes of a subgroup.
        let row = slice * slice_rows + lane % slice_rows;
        let token = (first_row + row) / group;
        let is_query = token < sizes.tokens;
        let position = sizes.start + token;
        let last = sizes.start + ((first_row + plan.rows - 1) / group).min(sizes.tokens - 1);
        let first_query = kv * sizes.tokens * group + first_row;
        let cache = host!(CacheView { pages, width: sizes.kv_heads * d, kv_type: plan.kv_type, tied: false });

        let (key_line, line) = host!((plan.key_line(), plan.position_line()));
        let staged = Group::shared::<S>(plan.staged());
        let scores = Group::shared::<f32>(shares * plan.rows * positions);
        let powers = Group::shared::<S>(plan.rows * line);
        let rose = Group::shared::<u32>(1);
        let area = host!(tile.rows * tile.columns);
        let put = Group::shared::<f32>(host!(threads / plan.lanes) * area);

        let list = Group::id().x * (sizes.stride + 1);
        let listed = if plan.lists { lists[list] } else { 0u32.constant() };
        let steps = if plan.lists { (listed * sizes.block).div_ceil(positions) } else { last / positions + 1 };
        // Position `i` of a step; beyond `last` where there is none.
        let position_of = |step: Expr<u32>, i: Expr<u32>| {
            let index = step * positions + i;
            if plan.lists {
                let entry = index / sizes.block;
                let block = lists.at(list + 1 + entry.min(sizes.stride - 1)).get();
                Language::lt(entry, listed).select::<u32>(block * sizes.block + index % sizes.block, u32::MAX)
            } else {
                index
            }
        };
        // Whether this lane's row attends to a position.
        let sees = |place: Expr<u32>| {
            let seen = is_query & Language::le(place, position);
            if plan.selects {
                let block = place.min(last) / sizes.block;
                let marked =
                    (mask.at(token.min(sizes.tokens - 1) * sizes.words + block / 32).get() >> (block % 32)) & 1u32;
                let own = Language::ge(place, (position + 1) / sizes.block * sizes.block);
                seen & (own | Language::eq(marked, 1u32))
            } else {
                seen
            }
        };
        // Keys go to memory position by position, values dimension by dimension:
        // the columns of the right factors of the two products.
        let stage = |step: Expr<u32>, half: Half| {
            const RUN: u32 = 8;
            let items = host!(positions * d / RUN);
            #[unroll]
            for turn in 0..host!(items.div_ceil(threads)) {
                let item = me + turn * threads;
                if item < items {
                    let (i, run) = (item / host!(d / RUN), item % host!(d / RUN));
                    let place = position_of(step, i);
                    let is_there = place <= last;
                    // SAFETY: the cache holds every position up to `last`.
                    let values = unsafe { cache.load(place.min(last), half, kv * d + run * RUN, RUN) };
                    #[unroll]
                    for (j, value) in (0u32..).zip(values.iter().copied()) {
                        let to = match half {
                            Half::Keys => i * key_line + run * RUN + j,
                            Half::Values => (run * RUN + j) * line + i,
                        };
                        staged[to] = is_there.select::<f32>(value, 0.0).cast::<S>();
                    }
                }
            }
        };

        let (row_tiles, position_tiles, tiles) =
            host!((slice_rows / tile.rows, positions / tile.columns, dimensions / tile.columns));
        let sums: Vec<Vec<Tile<f32>>> =
            (0..row_tiles).map(|_| (0..tiles).map(|_| Tile::accumulator(tile)).collect()).collect();
        // The score powers of two are relative to, the highest and the sum of
        // the powers, since the sums were put away last; and the same of what
        // was put away.
        let mut reference = f32::NEG_INFINITY.constant();
        let mut total = 0.0f32;
        let mut put_reference = f32::NEG_INFINITY.constant();
        let mut put_total = 0.0f32;
        let split = Group::id().z;
        let output = |row: Expr<u32>| {
            let (token, g) = ((first_row + row) / group, (first_row + row) % group);
            ((token * sizes.heads + kv * group + g) * sizes.splits + sizes.first_split + split) * (d + 2)
        };
        let factors = Group::shared::<Float2>(plan.rows);
        let put_away = || {
            let joined = put_reference.max(reference);
            let old = host!(Scores::weight(put_reference.get(), joined));
            let new = host!(Scores::weight(reference.get(), joined));
            // Every lane of a row knows both factors; the values of a tile lie
            // in the lanes as the device likes, so they are looked up.
            if share == 0 && lane < slice_rows {
                factors[row] = float2(old, new);
            }
            Group::barrier();
            #[unroll]
            for (r, sums) in (0u32..).zip(sums.iter()) {
                #[unroll]
                for (c, sum) in (0u32..).zip(sums.iter()) {
                    // SAFETY: each subgroup has room for a tile.
                    unsafe { sum.store(put, subgroup * area, tile.columns) };
                    sum.clear();
                    Group::barrier();
                    #[unroll]
                    for turn in 0..host!(area.div_ceil(plan.lanes)) {
                        let element = lane + turn * plan.lanes;
                        if element < area {
                            let own_row = slice * slice_rows + r * tile.rows + element / tile.columns;
                            let factor = factors[own_row];
                            if (first_row + own_row) / group < sizes.tokens {
                                let to = output(own_row) + first_dimension + c * tile.columns + element % tile.columns;
                                let value = put[subgroup * area + element] * factor.y;
                                // (What was never written is not read.)
                                parts[to] = if factor.x > 0.0 { parts[to] * factor.x + value } else { value };
                            }
                        }
                    }
                    Group::barrier();
                }
            }
            put_total = put_total * old + total * new;
            put_reference = joined;
            total = 0.0;
        };

        let per = steps.div_ceil(sizes.own_splits);
        for step in split * per..(split * per + per).min(steps) {
            stage(step, Half::Keys);
            if me == 0 {
                rose[0] = 0;
            }
            Group::barrier();
            #[unroll]
            for r in 0..row_tiles {
                let products: Vec<Tile<f32>> = (0..position_tiles).map(|_| Tile::accumulator(tile)).collect();
                #[unroll]
                for c in (0..dimensions).step_by(tile.inner as usize) {
                    let left = Tile::<S>::a(tile);
                    let from = (first_query + slice * slice_rows + r * tile.rows) * d + first_dimension + c;
                    // SAFETY: the packed queries have rows for whole workgroups.
                    unsafe { left.load(queries, from, d) };
                    #[unroll]
                    for (p, product) in (0u32..).zip(products.iter()) {
                        let right = Tile::<S>::b(tile);
                        // SAFETY: the tile lies in the staged keys.
                        unsafe {
                            right.load_transposed(staged, p * tile.columns * key_line + first_dimension + c, key_line)
                        };
                        product.add_product(left, right);
                    }
                }
                #[unroll]
                for (p, product) in (0u32..).zip(products.iter()) {
                    let to = (share * plan.rows + slice * slice_rows + r * tile.rows) * positions + p * tile.columns;
                    // SAFETY: the tile lies in the scores of this share.
                    unsafe { product.store(scores, to, positions) };
                }
            }
            Group::barrier();
            stage(step, Half::Values);
            // This lane's positions of its row.
            let columns = host!(positions * slice_rows / plan.lanes);
            let first_column = lane / slice_rows * columns;
            let own: Vec<Expr<f32>> = (0..columns)
                .map(|c| {
                    let column = first_column + c;
                    let score = (0..shares).fold(0.0f32.constant(), |sum, s| {
                        sum + scores.at((row + s * plan.rows) * positions + column).get()
                    });
                    sees(position_of(step, column)).select::<f32>(score, f32::NEG_INFINITY)
                })
                .collect();
            let mut most = f32::NEG_INFINITY.constant();
            #[unroll]
            for score in own.iter().copied() {
                most = most.max(score);
            }
            #[unroll]
            for step in 0..host!((plan.lanes / slice_rows).ilog2()) {
                most = most.max(Subgroup::shuffle(most, lane ^ (slice_rows << step)));
            }
            let first = reference == f32::NEG_INFINITY;
            if !first && most > reference + ManyPlan::RISE {
                rose[0].atomic_or(1);
            }
            Group::barrier();
            if rose[0] != 0 {
                put_away();
                reference = reference.max(most);
                Group::barrier();
            }
            if first {
                reference = most;
            }
            let mut sum = 0.0f32;
            #[unroll]
            for (c, score) in (0u32..).zip(own.iter().copied()) {
                let power = host!(Scores::weight(score, reference.get()));
                sum += power;
                powers[row * line + first_column + c] = power.cast::<S>();
            }
            #[unroll]
            for step in 0..host!((plan.lanes / slice_rows).ilog2()) {
                sum += Subgroup::shuffle(sum, lane ^ (slice_rows << step));
            }
            total += sum;
            Group::barrier();
            #[unroll]
            for (r, sums) in (0u32..).zip(sums.iter()) {
                #[unroll]
                for p in (0..positions).step_by(tile.inner as usize) {
                    let left = Tile::<S>::a(tile);
                    // SAFETY: the tile lies in the powers of this slice.
                    unsafe { left.load(powers, (slice * slice_rows + r * tile.rows) * line + p, line) };
                    #[unroll]
                    for (c, sum) in (0u32..).zip(sums.iter()) {
                        let right = Tile::<S>::b(tile);
                        // SAFETY: the tile lies in the staged values.
                        unsafe { right.load_transposed(staged, (first_dimension + c * tile.columns) * line + p, line) };
                        sum.add_product(left, right);
                    }
                }
            }
            Group::barrier();
        }
        put_away();
        if share == 0 && lane < slice_rows && is_query {
            let to = output(row);
            parts[to + d] = put_reference;
            parts[to + d + 1] = put_total;
        }
    };
    // SAFETY: the host checked the sizes of all buffers against the shape, and
    // what does not exist is not read.
    unsafe { Language::unchecked(body) };
}

/// Rows of a cache that tokens attend to. A row holds the keys and values of a
/// position, or of several together.
pub struct AttentionSource<'a> {
    pub cache: &'a mut PagedKV,
    /// Positions of tokens for each row: a token at position `p` sees the
    /// first `(p + 1) / per_row`.
    pub per_row: usize,
    /// The most rows a token attends to, its last ones.
    pub window: usize,
    /// The rows that each token attends to instead, in blocks.
    pub selection: Option<&'a BlockSelection>,
    /// Whether tokens also attend to the rows after their last complete block.
    pub tails: bool,
}

impl<'a> AttentionSource<'a> {
    /// Every position up to the token's own, or those of its selected blocks and
    /// of its own incomplete one.
    pub fn positions(cache: &'a mut PagedKV, selection: Option<&'a BlockSelection>) -> AttentionSource<'a> {
        AttentionSource { cache, per_row: 1, window: usize::MAX, selection, tails: true }
    }

    fn is_whole(&self) -> bool {
        self.per_row == 1 && self.window == usize::MAX && self.tails && !self.cache.is_tied()
    }

    fn block(&self) -> usize {
        self.selection.map_or(1, BlockSelection::block)
    }

    /// Entries of the list of blocks that some neighbouring tokens attend to:
    /// every block, or all that are listed for each token and the tokens' own.
    fn list_stride(&self, tokens: usize, end: usize) -> usize {
        let (block, listed) = (self.block(), self.selection.map_or(1, BlockSelection::width));
        end.div_ceil(block).min(tokens * listed + tokens.div_ceil(block) + 1)
    }

    fn check(&self, device: &Device, s: AttentionShape, end: usize) -> Result<(), DeviceError> {
        let cache = &self.cache;
        // A selection may name any row, whatever the window.
        let window = if self.selection.is_some() { usize::MAX } else { self.window };
        if !std::ptr::eq(Arc::as_ptr(cache.pages.pool().device()), device)
            || s.kv_heads.checked_mul(s.head_dim) != Some(cache.width())
            || self.per_row == 0
            || self.window == 0
            || cache.len() < end / self.per_row
            || cache.kept_from() > ((s.start + 1) / self.per_row).saturating_sub(window)
        {
            return Err(DeviceError::argument("attention: shape does not match the cache"));
        }
        if let Some(chosen) = self.selection {
            chosen.check(device, s.n, s.start, self.per_row)?;
            if !chosen.is_complete() {
                return Err(DeviceError::argument("attention: the selection has blocks that are not complete"));
            }
        }
        Ok(())
    }
}

/// How the rows of a source are read.
struct SourcePlan {
    splits: usize,
    /// The rows that a token's scores are computed of, about.
    covered: usize,
    /// On matrix units.
    many: Option<ManyPlan>,
}

/// The parts of an attention's positions, for a device to have enough to do.
struct Splits;

impl Splits {
    /// Workgroups that fill a device: more than the compute units of
    /// consumer cards by a few times.
    const TARGET: usize = 160;

    fn count(groups: usize, most: usize) -> usize {
        Splits::TARGET.div_ceil(groups).min(most).max(1)
    }
}

impl Device {
    /// The least tokens for the matrix units.
    const MANY_QUERIES: usize = 16;

    /// Causal softmax attention of `shape.n` tokens over the rows of all
    /// `sources` together, whose scores are `q · K / sqrt(head_dim)`:
    ///
    /// ```text
    /// out[t, h] = softmax([scores, sink_h]) [V, 0] * sigmoid(gate[t, h])
    /// ```
    ///
    /// `queries` holds the query of each token and head, and after each one
    /// its gate if they are `gated`. `sinks`, one for each head, are scores that
    /// belong to no position.
    pub fn attention(
        self: &Arc<Device>,
        queries: &DeviceBuffer,
        gated: bool,
        sinks: Option<&DeviceBuffer>,
        shape: AttentionShape,
        sources: &mut [AttentionSource<'_>],
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        const WHAT: &str = "attention";
        let s = shape;
        if s.n == 0 || s.kv_heads == 0 || s.heads == 0 || !s.heads.is_multiple_of(s.kv_heads) || s.head_dim == 0 {
            return Err(DeviceError::argument("attention: sizes"));
        }
        // The lanes of a graphics card that hold a head's values have as many each.
        let each = s.head_dim.div_ceil(self.info().subgroup_size as usize).next_power_of_two();
        if self.plan.share == Share::Runs && !s.head_dim.is_multiple_of(each) {
            return Err(DeviceError::argument(format!("attention: heads of {} values", s.head_dim)));
        }
        let results = Size::product(&[s.n, s.heads, s.head_dim], WHAT)?;
        let given = Size::product(&[results, if gated { 2 } else { 1 }], WHAT)?;
        self.check_f32(queries, given, "queries")?;
        self.check_f32(out, results, "attention output")?;
        Size::index(2 * results, WHAT)?;
        if let Some(sinks) = sinks {
            self.check_f32(sinks, s.heads, "attention sinks")?;
        }
        let end = Size::sum(&[s.start, s.n], WHAT)?;
        for source in sources.iter() {
            source.check(self, s, end)?;
        }
        let plans = self.source_plans(gated, s, sources);
        let covered: usize = plans.iter().map(|plan| plan.covered).sum();
        let step = plans.iter().filter_map(|plan| plan.many).map(|many| many.tokens(s)).max().unwrap_or(1);
        for tokens in Device::portions(s.n, step, &[2, s.heads, s.head_dim, covered]) {
            self.spend(&[tokens.len(), 2, s.heads, s.head_dim, covered])?;
            self.attention_of(tokens, queries, gated, sinks, s, sources, out)?;
        }
        Ok(())
    }

    /// [`Device::attention`] of some of its tokens, checked: every source in parts, which are
    /// joined together.
    #[allow(clippy::too_many_arguments)]
    fn attention_of(
        self: &Arc<Device>,
        tokens: Range<usize>,
        queries: &DeviceBuffer,
        gated: bool,
        sinks: Option<&DeviceBuffer>,
        whole: AttentionShape,
        sources: &mut [AttentionSource<'_>],
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        const WHAT: &str = "attention";
        let s = AttentionShape { n: tokens.len(), start: whole.start + tokens.start, ..whole };
        let end = s.start + s.n;
        let index = |value: usize| Size::index(value, WHAT);
        // Those tokens' values, `line` for each head.
        let of_tokens = |buffer: &DeviceBuffer, line: usize| -> Result<Buffer<f32>, DeviceError> {
            let line = s.heads * line;
            Ok(buffer.typed(whole.n * line)?.slice(tokens.start * line..tokens.end * line))
        };
        let queries = of_tokens(queries, if gated { 2 * s.head_dim } else { s.head_dim })?;
        let plans = self.source_plans(gated, s, sources);
        let splits: usize = plans.iter().map(|plan| plan.splits).sum();
        let parts = self.attention_parts(s, splits)?;
        let mut first_split = 0;
        for (source, plan) in sources.iter_mut().zip(plans) {
            let (listed, block) = source.selection.map_or((1, 1), |chosen| (chosen.width(), chosen.block()));
            let mut sizes = Sizes {
                tokens: index(s.n)?,
                start: index(s.start)?,
                heads: index(s.heads)?,
                kv_heads: index(s.kv_heads)?,
                chosen: index(whole.n)?,
                first_chosen: index(tokens.start)?,
                listed: index(listed)?,
                block: index(block)?,
                splits: index(splits)?,
                first_split: index(first_split)?,
                own_splits: index(plan.splits)?,
                per_row: index(source.per_row)?,
                window: index(source.window.min(i32::MAX as usize))?,
                words: index(end.div_ceil(block).div_ceil(32))?,
                stride: 1,
            };
            match plan.many {
                Some(many) => self.attend_many(&queries, source, s, &mut sizes, many, &parts)?,
                None => self.attend_few(&queries, gated, source, s, &sizes, &parts)?,
            }
            first_split += plan.splits;
        }
        let unused = self.unused()?;
        let sinks = sinks.map(|sinks| sinks.typed::<f32>(s.heads)).transpose()?;
        let kernel = join_splits(
            &parts.floats()?,
            &queries,
            sinks.as_ref().unwrap_or(&unused),
            &of_tokens(out, s.head_dim)?,
            index(splits)?,
            index(s.heads)?,
            index(s.head_dim)?,
            gated,
            sinks.is_some(),
        );
        self.run(kernel, [index(s.head_dim)?, index(s.n * s.heads)?].into())
    }

    fn source_plans(&self, gated: bool, s: AttentionShape, sources: &[AttentionSource<'_>]) -> Vec<SourcePlan> {
        let plan = |source: &AttentionSource<'_>| {
            let whole = gated && source.is_whole();
            let plan = if whole { self.many_queries(s, source) } else { None };
            self.source_plan(s, source, plan)
        };
        sources.iter().map(plan).collect()
    }

    /// How many parts the rows of a source are divided into.
    fn source_plan(&self, s: AttentionShape, source: &AttentionSource<'_>, many: Option<ManyPlan>) -> SourcePlan {
        let end = s.start + s.n;
        if let Some(plan) = many {
            let queries = plan.tokens(s);
            let covered = if plan.lists { source.list_stride(queries, end) * source.block() } else { end };
            let groups = s.n.div_ceil(queries) * s.kv_heads;
            let splits = Splits::count(groups, covered.div_ceil(16 * ManyPlan::POSITIONS as usize)).min(64);
            return SourcePlan { splits, covered, many };
        }
        let rows = end / source.per_row;
        let items = source.selection.map_or(rows.min(source.window), |chosen| {
            (chosen.width() * chosen.block() + chosen.block()).min(rows + chosen.block())
        });
        let groups = (s.heads / s.kv_heads).div_ceil(FewPlan::group(s.head_dim)) * s.kv_heads * s.n;
        SourcePlan { splits: Splits::count(groups, items.div_ceil(256)), covered: items, many }
    }

    /// Whether, and how, the matrix units take an attention.
    fn many_queries(&self, s: AttentionShape, source: &AttentionSource<'_>) -> Option<ManyPlan> {
        let (kv_type, selects) = (source.cache.kv_type(), source.selection.is_some());
        // A selection of small blocks touches nearly every step of the
        // positions in order, which then costs as much as reading all: such
        // a sparse one goes through lists of the blocks its tokens chose.
        let sparse = source.selection.is_some_and(|chosen| 4 * chosen.block() * (chosen.width() + 1) < s.start + s.n);
        let (tile, lanes) = (self.plan.tile?, self.info().subgroup_size);
        let group = s.heads / s.kv_heads;
        // With lists, few tokens in a workgroup keep the blocks that any of
        // them chose few.
        let whole = (1..=group).find(|slices| (slices * ManyPlan::SLICE as usize).is_multiple_of(group))?;
        let takes = self.plan.share == Share::Runs
            && s.n >= Device::MANY_QUERIES
            && [64, 128, 256, 512].contains(&s.head_dim)
            && [16, 32, 64].contains(&lanes);
        if !takes {
            return None;
        }
        // Else as many rows as there is room for: they share what is read.
        const MOST: usize = 8;
        let most = if sparse { 1 } else { (MOST / whole).max(1) };
        (1..=most).rev().find_map(|times| {
            let rows = u32::try_from(times * whole).ok()? * ManyPlan::SLICE;
            let head_dim = s.head_dim as u32;
            let plan = |spreads| ManyPlan { tile, lanes, head_dim, rows, kv_type, selects, lists: sparse, spreads };
            let info = self.info();
            [true, false].map(plan).into_iter().find(|plan| {
                plan.threads() <= info.max_workgroup_invocations && plan.shared_memory() <= info.max_shared_memory
            })
        })
    }

    /// Room for the results of each split: a head's values, its highest
    /// score and the sum of its probabilities.
    fn attention_parts(self: &Arc<Device>, s: AttentionShape, splits: usize) -> Result<DeviceBuffer, DeviceError> {
        let values = Size::product(&[s.n, s.heads, splits, s.head_dim + 2], "attention parts")?;
        Size::index(values, "attention parts")?;
        self.alloc(Size::product(&[values, 4], "attention parts")?)
    }

    fn attend_few(
        self: &Arc<Device>,
        queries: &Buffer<f32>,
        gated: bool,
        source: &mut AttentionSource<'_>,
        s: AttentionShape,
        sizes: &Sizes,
        parts: &DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let group = FewPlan::group(s.head_dim);
        let chunks = (s.heads / s.kv_heads).div_ceil(group);
        let plan = FewPlan {
            head_dim: Size::index(s.head_dim, "head_dim")?,
            group: group as u32,
            kv_type: source.cache.kv_type(),
            tied: source.cache.is_tied(),
            selects: source.selection.is_some(),
            tails: source.tails,
            gated,
            threads: if self.plan.share == Share::Runs { 256 } else { self.info().subgroup_size },
            share: self.plan.share,
        };
        let pages = &mut source.cache.pages;
        let table = pages.table()?;
        let unused = self.unused()?.cast()?;
        let chosen: Option<Buffer<u32>> = source.selection.map(BlockSelection::words).transpose()?;
        let chosen = chosen.as_ref().unwrap_or(&unused);
        let mut kernel = attend_few(queries, &table, chosen, *sizes, &parts.floats()?, plan);
        pages.name_to(&mut kernel, 0, Access::Read);
        let groups = [sizes.own_splits, Size::index(s.kv_heads * chunks, "heads")?, sizes.tokens];
        self.run(kernel, Dispatch::Groups(groups))
    }

    /// The parts of a gated attention over every position.
    fn attend_many(
        self: &Arc<Device>,
        query_gate: &Buffer<f32>,
        source: &mut AttentionSource<'_>,
        s: AttentionShape,
        sizes: &mut Sizes,
        plan: ManyPlan,
        parts: &DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let queries = plan.tokens(s);
        let tokens = s.n.div_ceil(queries);
        let unused: Buffer<u32> = self.unused()?.cast()?;
        let index = |value: usize| Size::index(value, "attention");
        if plan.lists {
            sizes.stride = index(source.list_stride(queries, s.start + s.n))?;
        }
        let mask = match source.selection {
            Some(chosen) => {
                let words = Size::product(&[s.n, sizes.words as usize], "attention mask")?;
                let mask = self.alloc(Size::product(&[words, 4], "attention mask")?)?;
                let kernel = mark_blocks(&chosen.words()?, *sizes, &mask.words(words)?);
                self.run(kernel, Dispatch::Groups([sizes.tokens, 1, 1]))?;
                Some(mask)
            }
            None => None,
        };
        let marks = mask.as_ref().map(|mask| mask.words(mask.bytes() / 4)).transpose()?.unwrap_or(unused.clone());
        let lists = if plan.lists {
            let entries = Size::product(&[tokens, sizes.stride as usize + 1], "attention lists")?;
            let lists = self.alloc(Size::product(&[entries, 4], "attention lists")?)?;
            let kernel = list_blocks(&marks, *sizes, &lists.words(entries)?, index(queries)?);
            self.run(kernel, Dispatch::Groups([index(tokens)?, 1, 1]))?;
            Some(lists)
        } else {
            None
        };
        let entries = lists.as_ref().map(|lists| lists.words(lists.bytes() / 4)).transpose()?.unwrap_or(unused);
        // (Rows for the whole workgroups of the last key/value head too.)
        let rows = Size::sum(&[Size::product(&[s.n, s.heads], "queries")?, plan.rows as usize], "queries")?;
        let values = Size::product(&[rows, s.head_dim], "queries")?;
        let halves = self.plan.takes_halves();
        let packed = self.alloc(Size::product(&[values, if halves { 2 } else { 4 }], "queries")?)?;
        let pages = &mut source.cache.pages;
        let table = pages.table()?;
        let (pack, mut kernel) = if halves {
            let packed = packed.typed::<half::f16>(values)?;
            let kernel = attend_many(&packed, &table, &marks, &entries, *sizes, &parts.floats()?, plan);
            (pack_queries(query_gate, *sizes, &packed, plan.head_dim), kernel)
        } else {
            let packed = packed.typed::<f32>(values)?;
            let kernel = attend_many(&packed, &table, &marks, &entries, *sizes, &parts.floats()?, plan);
            (pack_queries(query_gate, *sizes, &packed, plan.head_dim), kernel)
        };
        self.run(pack, [plan.head_dim, index(rows)?].into())?;
        pages.name_to(&mut kernel, 0, Access::Read);
        self.run(kernel, Dispatch::Groups([index(tokens)?, sizes.kv_heads, sizes.own_splits]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mibri::ir::Scalar;

    fn gpus() -> impl Iterator<Item = Arc<Device>> {
        Device::list().into_iter().filter_map(|info| Device::open(&info, Default::default()).ok())
    }

    fn sizes(tokens: u32, heads: u32) -> Sizes {
        Sizes {
            tokens,
            start: 0,
            heads,
            kv_heads: heads,
            chosen: tokens,
            first_chosen: 0,
            listed: 1,
            block: 1,
            splits: 1,
            first_split: 0,
            own_splits: 1,
            per_row: 1,
            window: u32::MAX,
            words: 1,
            stride: 1,
        }
    }

    /// The rows beyond the queries are zeros, not what follows in memory.
    #[test]
    fn packing_reads_only_the_queries() {
        for device in gpus() {
            let (tokens, heads, d, more) = (16usize, 2usize, 64usize, 128usize);
            let length = tokens * heads * 2 * d;
            let mut data = vec![1.0f32; length + more * 2 * d];
            data[length..].fill(777.0);
            let data = device.upload_f32(&data).unwrap();
            let rows = tokens * heads + more;
            let out = device.alloc(rows * d * 4).unwrap();
            let queries = out.typed(rows * d).unwrap();
            let sizes = sizes(tokens as u32, heads as u32);
            let kernel = pack_queries::<f32>(&data.typed(length).unwrap(), sizes, &queries, d as u32);
            device.run(kernel, [d as u32, rows as u32].into()).unwrap();
            let found = out.download_f32(rows * d).unwrap();
            let expected = Scores::scale(d as u32);
            let (packed, padding) = found.split_at(tokens * heads * d);
            assert!(packed.iter().all(|value| (value - expected).abs() < 1e-6 * expected));
            assert!(padding.iter().all(|value| *value == 0.0));
        }
    }

    /// A plan that fits by its own count is one that devices accept.
    #[test]
    fn plans_know_the_memory_they_share() {
        let Some(device) = gpus().next() else { return };
        let buffer = device.zeros(256).unwrap();
        for (edge, factor) in [(8, Scalar::F16), (16, Scalar::F16), (8, Scalar::F32)] {
            let tile =
                TileShape { rows: edge, inner: edge, columns: edge, a: factor, b: factor, accumulator: Scalar::F32 };
            let mut target = device.driver.backend().target().clone();
            target.tiles = vec![tile];
            for (lanes, head_dim, rows, spreads) in
                [(16, 64, 16, true), (32, 256, 80, true), (32, 128, 128, false), (64, 512, 64, false)]
            {
                target.subgroup_size = lanes;
                let kv_type = KVType::F16;
                let plan = ManyPlan { tile, lanes, head_dim, rows, kv_type, selects: false, lists: false, spreads };
                let (words, pages) = (buffer.typed(64).unwrap(), buffer.typed(32).unwrap());
                let parts = buffer.typed(64).unwrap();
                let kernel = match factor {
                    Scalar::F16 => {
                        let queries = buffer.typed::<half::f16>(64).unwrap();
                        attend_many(&queries, &pages, &words, &words, sizes(16, 1), &parts, plan)
                    }
                    _ => {
                        let queries = buffer.typed::<f32>(64).unwrap();
                        attend_many(&queries, &pages, &words, &words, sizes(16, 1), &parts, plan)
                    }
                };
                let shared = kernel.build(&target).unwrap().shared_size();
                assert!(shared <= u64::from(plan.shared_memory()), "{plan:?}: {shared}");
            }
        }
    }
}
