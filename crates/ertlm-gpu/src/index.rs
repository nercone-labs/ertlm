//! Block-sparse attention's choice of blocks (Qwen4's QSA).

use std::sync::Arc;

use mibri::kernel::{Expr, PointerValue, View};
use mibri::prelude::*;
use mibri::{Access, Buffer};

use crate::error::{GPUError, Size};
use crate::gpu::GPU;
use crate::kv::{PageList, PagePool};
use crate::memory::DeviceBuffer;
use crate::rows::Rows;
use crate::tensors::{Rotation, RotationShape};

/// Per token, the blocks of positions an attention reads: `n` counts, then
/// `n` lists of `width` block numbers, in device memory. A token's blocks
/// are in order, and complete before it.
pub struct BlockSelection {
    buffer: DeviceBuffer,
    n: usize,
    width: usize,
    block: usize,
    /// Position of the first token.
    start: usize,
}

impl BlockSelection {
    /// A selection from the host for tokens at positions start, start + 1,
    /// ...: `counts[t]` blocks of `lists[t * width ..]` for token `t`,
    /// ascending, each complete before the token (below
    /// (start + t + 1) / block).
    pub fn upload(
        gpu: &Arc<GPU>,
        counts: &[usize],
        lists: &[u32],
        width: usize,
        block: usize,
        start: usize,
    ) -> Result<BlockSelection, GPUError> {
        let n = counts.len();
        if n == 0 || block == 0 || width == 0 || lists.len() != Size::product(&[n, width], "selection")? {
            return Err(GPUError::argument("selection: sizes"));
        }
        Size::sum(&[start, n], "selection")?;
        for (t, (count, list)) in counts.iter().zip(lists.chunks_exact(width)).enumerate() {
            let limit = (start + t + 1) / block;
            let Some(list) = list.get(..*count) else {
                return Err(GPUError::argument("selection: more blocks than listed"));
            };
            if list.iter().any(|b| *b as usize >= limit) || list.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(GPUError::argument("selection: a block out of range or out of order"));
            }
        }
        let mut words: Vec<u32> = counts.iter().map(|c| Size::index(*c, "count")).collect::<Result<_, _>>()?;
        words.extend_from_slice(lists);
        Ok(BlockSelection { buffer: gpu.upload_temporary(&words)?, n, width, block, start })
    }

    /// The counts and the lists, as [`BlockSelection::upload`] takes them. What
    /// lies beyond a token's count in its list means nothing.
    pub fn download(&self) -> Result<(Vec<usize>, Vec<u32>), GPUError> {
        let mut words = vec![0u32; self.n * (self.width + 1)];
        self.buffer.download_into(&mut words)?;
        let lists = words.split_off(self.n);
        Ok((words.into_iter().map(|count| count as usize).collect(), lists))
    }

    /// Whether it was made for these tokens on this GPU.
    pub(crate) fn check(&self, gpu: &GPU, n: usize, start: usize) -> Result<(), GPUError> {
        gpu.owns(&self.buffer, "selection")?;
        if self.n != n || self.start != start {
            return Err(GPUError::argument("attention: the selection is for other tokens"));
        }
        Ok(())
    }

    pub(crate) fn words(&self) -> Result<Buffer<u32>, GPUError> {
        self.buffer.words(self.n * (self.width + 1))
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn block(&self) -> usize {
        self.block
    }
}

/// The keys of blocks inside a kernel: pages of [`PagedIndexer::PAGE`] keys.
#[derive(Clone, Copy)]
struct Keys {
    pages: View<u64>,
    dim: Expr<u32>,
}

impl Keys {
    /// The page of block `block`, and where its key starts there.
    fn place(self, block: Expr<u32>) -> (View<f32>, Expr<u32>) {
        const PAGE: u32 = PagedIndexer::PAGE as u32;
        let page = self.pages.at(block / PAGE).get();
        // SAFETY: a page holds so many keys, and the kernels only look at
        // blocks whose pages the host made.
        let page = unsafe { PointerValue::<f32>::from_address(page).view(self.dim * PAGE) };
        (page, block % PAGE * self.dim)
    }
}

/// One workgroup for each new block: its key is the mean of the raw keys of
/// its positions (row `i` of `raw` is position `raw_from + i`), normalized
/// with `norm` and rotated to the block's first position.
#[kernel(workgroup = threads)]
fn make_keys(
    raw: &[f32],
    raw_from: u32,
    first_block: u32,
    dim: u32,
    block: u32,
    norm: &[f32],
    eps: f32,
    frequencies: &[f32],
    rotation: RotationShape,
    pages: &[u64],
    #[constant] threads: u32,
    #[constant] room: u32,
) {
    let me = Local::index();
    let own = first_block + Group::id().x;
    let first = own * block - raw_from;
    let key = Group::shared::<f32>(room);
    let mut squares = 0.0f32;
    for i in (me..dim).step_by(threads) {
        let mut sum = 0.0f32;
        for position in first..first + block {
            sum += raw[position * dim + i];
        }
        let mean = sum / block as f32;
        key[i] = mean;
        squares += mean * mean;
    }
    let scale = Rows::inverse_rms(squares, dim, eps);
    let (page, start) = host!(Keys { pages, dim }.place(own));
    for i in (me..dim).step_by(threads) {
        let value = key[i] * scale * norm[i];
        key[i] = value;
        page[start + i] = value;
    }
    Group::barrier();
    for i in (me..rotation.pairs).step_by(threads) {
        let angle = (own * block) as f32 * frequencies[i];
        let (sine, cosine) = (angle.sin() * rotation.magnitude, angle.cos() * rotation.magnitude);
        let [first, second] = rotation.places(i);
        let (a, b) = (key[first], key[second]);
        page[start + first] = a * cosine - b * sine;
        page[start + second] = a * sine + b * cosine;
    }
}

/// Query rows and keys of a workgroup of [`score_blocks`], and how many of
/// each an invocation takes.
struct ScorePlan;

impl ScorePlan {
    const TILE: u32 = 64;
    const SIDE: u32 = 16;
    const MICRO: u32 = 4;
    const DEPTH: u32 = 32;
}

/// `scores[t, b] = sum_h relu(queries[t, h] · key[b]) / sqrt(dim)` for the
/// blocks `b` that token `t` sees, those complete before it. A workgroup
/// takes `heads` heads (at most 64 at a time) of some tokens and 64 keys, in
/// `f32`: a rounding could change which blocks are chosen.
#[kernel(workgroup = 256)]
fn score_blocks(
    queries: &[f32],
    pages: &[u64],
    first: u32,
    count: u32,
    start: u32,
    dim: u32,
    block: u32,
    stride: u32,
    scores: &mut [f32],
    heads_of_token: u32,
    first_head: u32,
    #[constant] heads: u32,
    #[constant] adds: bool,
) {
    let (side, tile, depth) = (ScorePlan::SIDE, ScorePlan::TILE, ScorePlan::DEPTH);
    let micro = ScorePlan::MICRO;
    let me = Local::index();
    let per = host!(tile / heads);
    let token = first + Group::id().y * per;
    let tokens = (first + count - token).min(per);
    let rows = tokens * heads;
    let first_key = Group::id().x * tile;
    let visible = (start + token + tokens) / block;
    let keys = host!(Keys { pages, dim });
    let query_values = Group::shared::<f32>(depth * tile);
    let key_values = Group::shared::<f32>(depth * tile);
    let results = Group::shared::<f32>(tile * tile);
    let (row_lane, key_lane) = (me / side, me % side);
    let sums: Vec<Vec<Place<f32>>> =
        (0..micro).map(|_| (0..micro).map(|_| Flow::variable(0.0f32.constant())).collect()).collect();
    if first_key < visible {
        for step in 0..dim.div_ceil(depth) {
            #[unroll]
            for turn in 0..host!((depth * tile).div_ceil(256)) {
                let item = me + turn * 256;
                let (row, column) = (item / depth, item % depth);
                let at = step * depth + column;
                let inside = at < dim;
                query_values[column * tile + row] = if inside && row < rows {
                    queries[((token + row / heads) * heads_of_token + first_head + row % heads) * dim + at]
                } else {
                    0.0
                };
                let key = first_key + row;
                key_values[column * tile + row] = if inside && key < visible {
                    let (page, start) = host!(keys.place(key));
                    page[start + at]
                } else {
                    0.0
                };
            }
            Group::barrier();
            for column in 0..depth {
                let ks: Vec<Expr<f32>> =
                    (0..micro).map(|k| key_values.at(column * tile + key_lane + k * side).get()).collect();
                #[unroll]
                for (r, sums) in (0u32..).zip(sums.iter()) {
                    let query = query_values[column * tile + row_lane + r * side];
                    #[unroll]
                    for (sum, key) in sums.iter().zip(ks.iter().copied()) {
                        sum.set(sum.get() + query * key);
                    }
                }
            }
            Group::barrier();
        }
    }
    #[unroll]
    for (r, sums) in (0u32..).zip(sums.iter()) {
        #[unroll]
        for (k, sum) in (0u32..).zip(sums.iter()) {
            results[(row_lane + r * side) * tile + key_lane + k * side] = sum.get().max(0.0);
        }
    }
    Group::barrier();
    let scale = (dim as f32).recip_sqrt();
    for i in (me..tokens * tile).step_by(256) {
        let (t, key) = (i / tile, first_key + i % tile);
        if key < (start + token + t + 1) / block {
            let mut total = 0.0f32;
            #[unroll]
            for h in 0..heads {
                total += results[(t * heads + h) * tile + i % tile];
            }
            let to = (token - first + t) * stride + key;
            scores[to] = if adds { scores[to] + total * scale } else { total * scale };
        }
    }
}

/// Invocations of a workgroup of [`keep_best`], as many as a radix digit has values.
const DIGITS: u32 = 256;

/// The sum over all invocations of the workgroup before this one, and over
/// all of them.
fn scan(value: Expr<u32>) -> (Expr<u32>, Expr<u32>) {
    let subgroups = DIGITS / Subgroup::size();
    let parts = Group::shared::<u32>(subgroups);
    let before = Subgroup::exclusive_add(value);
    let own = Subgroup::add(value);
    Flow::if_then(Language::eq(Subgroup::lane(), 0u32), || parts.at(Subgroup::id()).set(own));
    Group::barrier();
    let of_part = |i: u32| parts.at(i).get();
    let all = (0..subgroups).fold(0u32.constant(), |sum, i| sum + of_part(i));
    let lower = (0..subgroups).fold(0u32.constant(), |sum, i| {
        sum + Language::lt(i.constant(), Subgroup::id()).select::<u32>(of_part(i), 0u32)
    });
    // (The memory may be written again by the next scan of a loop.)
    Group::barrier();
    (lower + before, all)
}

/// A number that orders floats as `total_cmp` does.
#[function]
fn total_order(value: f32) -> u32 {
    let bits = value.bitcast::<u32>();
    if (bits >> 31u32) == 1 { !bits } else { bits | 0x8000_0000u32 }
}

/// The threshold of the best `need` of `count` keys, and how many keys equal
/// to it are kept (the first ones): a radix selection, eight bits at a time.
#[function]
fn threshold_of(key: impl Fn(Expr<u32>) -> Expr<u32>, count: u32, need: u32) -> (u32, u32) {
    let me = Local::index();
    let histogram = Group::shared::<u32>(DIGITS);
    let found = Group::shared::<u32>(2);
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut left = need;
    #[unroll]
    for shift in [24u32, 16, 8, 0] {
        histogram[me] = 0;
        Group::barrier();
        for i in (me..count).step_by(DIGITS) {
            let own = key(i);
            if (own & mask) == prefix {
                histogram[(own >> shift) & 255u32].atomic_add(1);
            }
        }
        Group::barrier();
        // The greatest digits first: the one that reaches `left` is kept.
        let digit = 255 - me;
        let here = histogram[digit];
        let (above, _) = scan(here);
        if above < left && above + here >= left {
            found[0] = prefix | (digit << shift);
            found[1] = left - above;
        }
        Group::barrier();
        prefix = found[0];
        left = found[1];
        mask |= 255u32 << shift;
        Group::barrier();
    }
    (prefix, left)
}

/// Writes the place of each kept key, in order: those above the threshold
/// and the first `equal` that equal it.
#[function]
fn list_kept(
    key: impl Fn(Expr<u32>) -> Expr<u32>,
    count: u32,
    threshold: u32,
    equal: u32,
    write: impl Fn(Expr<u32>, Expr<u32>),
) -> u32 {
    let mut taken = 0u32;
    let mut equals = 0u32;
    for first in (0..count).step_by(DIGITS) {
        let i = first + Local::index();
        let inside = i < count;
        let own = if inside { key(i) } else { 0u32.constant() };
        let same = if inside && own == threshold { 1u32 } else { 0u32 };
        let (before, all) = scan(same);
        let keeps = inside && (own > threshold || (same == 1 && equals + before < equal));
        let (slot, kept) = scan(if keeps { 1u32 } else { 0u32 });
        if keeps {
            write(taken + slot, i);
        }
        taken += kept;
        equals += all;
    }
    taken
}

/// Candidates that [`keep_best`] holds in shared memory at most.
const HELD: u32 = 2048;

/// For each token its `top` best blocks by score, ties going to the earlier
/// block, in order; or every block it sees, when they are no more than
/// `top`. A row of scores that fits into shared memory is read once.
#[kernel(workgroup = DIGITS)]
fn keep_best(
    scores: &[f32],
    stride: u32,
    first: u32,
    start: u32,
    block: u32,
    top: u32,
    tokens: u32,
    selection: &mut [u32],
) {
    let me = Local::index();
    let token = first + Group::id().x;
    let visible = (start + token + 1) / block;
    let list = tokens + token * top;
    let row = Group::id().x * stride;
    let held = Group::shared::<u32>(HELD);
    if visible <= top {
        for i in (me..visible).step_by(DIGITS) {
            selection[list + i] = i;
        }
        if me == 0 {
            selection[token] = visible;
        }
    } else {
        let fits = visible <= HELD;
        let of_row = |i: Expr<u32>| total_order(scores.at(row + i).get());
        for i in (me..visible.min(HELD)).step_by(DIGITS) {
            held[i] = of_row(i);
        }
        Group::barrier();
        let key = |i: Expr<u32>| if fits { held[i] } else { of_row(i) };
        let (threshold, equal) = threshold_of(key, visible, top);
        let count = list_kept(key, visible, threshold, equal, |slot, i| selection[list + slot] = i);
        if me == 0 {
            selection[token] = count;
        }
    }
}

/// Block-sparse attention's indexer keys of one layer: the key of every
/// complete block of `block` positions, in pages, and the raw keys of the
/// recent positions, from the block where the last [`PagedIndexer::append`]
/// started or the block of the position `retained` before it, whichever is
/// earlier (what a truncation back into those appends needs).
pub struct PagedIndexer {
    pages: PageList,
    dim: usize,
    block: usize,
    retained: usize,
    /// Raw keys of positions raw_from .. length.
    raw: Option<DeviceBuffer>,
    raw_from: usize,
    length: usize,
}

impl PagedIndexer {
    /// Block keys per page.
    pub const PAGE: usize = 1024;

    /// Positions before an append that a truncation can return to by
    /// default: more than any number of guesses worth checking.
    pub const RETAINED: usize = 256;

    /// Bytes of a page of keys of `dim` values.
    pub fn page_bytes(dim: usize) -> usize {
        PagedIndexer::PAGE * dim * 4
    }

    pub fn new(pool: &Arc<PagePool>, dim: usize, block: usize) -> Result<PagedIndexer, GPUError> {
        if block == 0 || dim == 0 || dim > 1024 || pool.page_bytes() != PagedIndexer::page_bytes(dim) {
            return Err(GPUError::argument("indexer: sizes"));
        }
        Ok(PagedIndexer {
            pages: PageList::new(pool, PagedIndexer::PAGE),
            dim,
            block,
            retained: PagedIndexer::RETAINED,
            raw: None,
            raw_from: 0,
            length: 0,
        })
    }

    /// The same, able to truncate back to `positions` before an append
    /// (its raw keys take `dim` floats per position).
    pub fn with_retained(mut self, positions: usize) -> PagedIndexer {
        self.retained = positions;
        self
    }

    pub fn len(&self) -> usize {
        self.length
    }

    /// Values per raw key.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Positions per complete block.
    pub fn block(&self) -> usize {
        self.block
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// A copy that shares the block keys until either writes to them.
    pub fn fork(&self) -> Result<PagedIndexer, GPUError> {
        Ok(PagedIndexer {
            pages: self.pages.fork(),
            raw: self.raw.as_ref().map(DeviceBuffer::duplicate).transpose()?,
            ..*self
        })
    }

    /// Keep the first `len` positions: at least the first position of the
    /// block where the last append started, or of the block of the position
    /// `retained` before it, as far back as positions were appended.
    /// Truncating again without appending in between goes no further back.
    pub fn truncate(&mut self, len: usize) -> Result<(), GPUError> {
        if len > self.length || len / self.block * self.block < self.raw_from {
            return Err(GPUError::argument("indexer: truncation beyond the raw keys held"));
        }
        self.pages.truncate(len / self.block);
        self.length = len;
        Ok(())
    }

    /// Append the raw keys of `n` positions (`n` rows of `dim`) and make the
    /// keys of the blocks they complete.
    pub fn append(
        &mut self,
        raw_keys: &DeviceBuffer,
        n: usize,
        norm: &DeviceBuffer,
        eps: f32,
        rotation: Rotation<'_>,
    ) -> Result<(), GPUError> {
        let gpu = Arc::clone(self.pages.pool().gpu());
        let (dim, block) = (self.dim, self.block);
        gpu.check_f32(raw_keys, Size::product(&[n, dim], "indexer")?, "raw keys")?;
        gpu.check_f32(norm, dim, "key norm")?;
        let shape = rotation.shape(&gpu, dim)?;
        let end = Size::sum(&[self.length, n], "indexer")?;
        Size::index(end, "indexer length")?;
        // The raw keys from the block where this append starts, or of the
        // position `retained` before it, as far back as they are held.
        let from = (self.length.saturating_sub(self.retained) / block * block).max(self.raw_from);
        let values = Size::product(&[end - from, dim], "indexer")?;
        Size::index(values, "raw keys")?;
        let mut raw = gpu.alloc(Size::product(&[values.max(1), 4], "indexer")?)?;
        if self.length > from {
            let old = self.raw.as_ref().ok_or_else(|| GPUError::argument("indexer: raw keys missing"))?;
            raw.copy_f32(0, old, (from - self.raw_from) * dim, (self.length - from) * dim)?;
        }
        raw.copy_f32((self.length - from) * dim, raw_keys, 0, n * dim)?;
        let (first, last) = (self.length / block, end / block);
        if last > first {
            self.pages.prepare(first, last)?;
            let index = |value: usize| Size::index(value, "indexer");
            let threads = gpu.threads_for(dim);
            let mut kernel = make_keys(
                &raw.typed(values)?,
                index(from)?,
                index(first)?,
                index(dim)?,
                index(block)?,
                &norm.typed(dim)?,
                eps,
                &rotation.inverse_frequencies.floats()?,
                shape,
                &self.pages.table()?,
                threads,
                index(dim)?,
            );
            self.pages.name_to(&mut kernel, first, Access::ReadWrite);
            gpu.run(kernel, Dispatch::Groups([index(last - first)?, 1, 1]))?;
        }
        self.raw = Some(raw);
        self.raw_from = from;
        self.length = end;
        Ok(())
    }

    /// The blocks the last `n` positions attend to: `queries` holds `n` rows
    /// of `heads * dim` values. Token `t`, at position `p`, scores each
    /// complete block before it (`b < (p + 1) / block`) as
    /// `sum_h relu(q_h · key_b) / sqrt(dim)` and keeps the `top` best, ties
    /// going to the earlier block.
    pub fn select(
        &mut self,
        queries: &DeviceBuffer,
        n: usize,
        heads: usize,
        top: usize,
    ) -> Result<BlockSelection, GPUError> {
        /// Scores held at a time.
        const SCORES: usize = 16 << 20;
        let gpu = Arc::clone(self.pages.pool().gpu());
        let (dim, block) = (self.dim, self.block);
        if n == 0 || n > self.length || top == 0 || heads == 0 {
            return Err(GPUError::argument("indexer: selection sizes"));
        }
        let values = Size::product(&[n, heads, dim], "indexer")?;
        gpu.check_f32(queries, values, "indexer queries")?;
        Size::index(values, "indexer queries")?;
        let start = self.length - n;
        let words = Size::product(&[n, Size::sum(&[top, 1], "selection")?], "selection")?;
        Size::index(words, "selection")?;
        let selection = gpu.alloc(Size::product(&[words, 4], "selection")?)?;
        let index = |value: usize| Size::index(value, "indexer");
        let stride = (self.length / block).max(1);
        let per = (SCORES / stride).clamp(1, n);
        let table = self.pages.table()?;
        let (queries, out) = (queries.typed(values)?, selection.words(words)?);
        for first in (0..n).step_by(per) {
            let count = per.min(n - first);
            let visible = (start + first + count) / block;
            let scores = gpu.alloc(Size::product(&[count, stride, 4], "indexer scores")?)?;
            let row_scores = scores.typed::<f32>(count * stride)?;
            if visible > top {
                let tile = ScorePlan::TILE as usize;
                for first_head in (0..heads).step_by(tile) {
                    let some = tile.min(heads - first_head);
                    let mut kernel = score_blocks(
                        &queries,
                        &table,
                        index(first)?,
                        index(count)?,
                        index(start)?,
                        index(dim)?,
                        index(block)?,
                        index(stride)?,
                        &row_scores,
                        index(heads)?,
                        index(first_head)?,
                        index(some)?,
                        first_head > 0,
                    );
                    self.pages.name_to(&mut kernel, 0, Access::Read);
                    let groups = [index(visible.div_ceil(tile))?, index(count.div_ceil(tile / some))?, 1];
                    gpu.run(kernel, Dispatch::Groups(groups))?;
                }
            }
            let kernel = keep_best(
                &row_scores,
                index(stride)?,
                index(first)?,
                index(start)?,
                index(block)?,
                index(top)?,
                index(n)?,
                &out,
            );
            gpu.run(kernel, Dispatch::Groups([index(count)?, 1, 1]))?;
        }
        Ok(BlockSelection { buffer: selection, n, width: top, block, start })
    }
}
