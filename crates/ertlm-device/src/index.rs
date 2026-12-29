//! Block-sparse attention's choice of blocks (Qwen4's QSA).

use std::sync::Arc;

use mibri::kernel::{Expr, PointerValue, View};
use mibri::prelude::*;
use mibri::{Access, Buffer};

use crate::device::Device;
use crate::error::{DeviceError, Size};
use crate::kv::{PageList, PagePool};
use crate::memory::DeviceBuffer;
use crate::rows::Rows;
use crate::tensors::{Rotation, RotationShape};

/// Per token, the blocks of a cache's rows an attention reads: `n` counts,
/// then `n` lists of `width` block numbers, in device memory. A token's blocks
/// are in order, and complete before it.
pub struct BlockSelection {
    buffer: DeviceBuffer,
    n: usize,
    width: usize,
    /// Rows of the cache in a block, and positions for a row.
    block: usize,
    per_row: usize,
    /// Position of the first token.
    start: usize,
    /// Whether every block is complete before its token. Of groups of keys the
    /// last may not be: an attention would read rows that do not exist.
    complete: bool,
}

impl BlockSelection {
    /// A selection from the host for tokens at positions start, start + 1,
    /// ...: `counts[t]` blocks of `lists[t * width ..]` for token `t`,
    /// ascending, each complete before the token (below
    /// (start + t + 1) / block).
    pub fn upload(
        device: &Arc<Device>,
        counts: &[usize],
        lists: &[u32],
        width: usize,
        block: usize,
        start: usize,
    ) -> Result<BlockSelection, DeviceError> {
        let n = counts.len();
        if n == 0 || block == 0 || width == 0 || lists.len() != Size::product(&[n, width], "selection")? {
            return Err(DeviceError::argument("selection: sizes"));
        }
        Size::sum(&[start, n], "selection")?;
        for (t, (count, list)) in counts.iter().zip(lists.chunks_exact(width)).enumerate() {
            let limit = (start + t + 1) / block;
            let Some(list) = list.get(..*count) else {
                return Err(DeviceError::argument("selection: more blocks than listed"));
            };
            if list.iter().any(|b| *b as usize >= limit) || list.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(DeviceError::argument("selection: a block out of range or out of order"));
            }
        }
        let mut words: Vec<u32> = counts.iter().map(|c| Size::index(*c, "count")).collect::<Result<_, _>>()?;
        words.extend_from_slice(lists);
        Ok(BlockSelection {
            buffer: device.upload_temporary(&words)?,
            n,
            width,
            block,
            per_row: 1,
            start,
            complete: true,
        })
    }

    /// The counts and the lists, as [`BlockSelection::upload`] takes them. What
    /// lies beyond a token's count in its list means nothing.
    pub fn download(&self) -> Result<(Vec<usize>, Vec<u32>), DeviceError> {
        let mut words = vec![0u32; self.n * (self.width + 1)];
        self.buffer.download_into(&mut words)?;
        let lists = words.split_off(self.n);
        Ok((words.into_iter().map(|count| count as usize).collect(), lists))
    }

    /// Whether it was made for these tokens on this device.
    pub(crate) fn check(&self, device: &Device, n: usize, start: usize, per_row: usize) -> Result<(), DeviceError> {
        device.owns(&self.buffer, "selection")?;
        if self.n != n || self.start != start || self.per_row != per_row {
            return Err(DeviceError::argument("attention: the selection is for other tokens"));
        }
        Ok(())
    }

    /// Whether an attention may read all rows of its blocks.
    pub(crate) fn is_complete(&self) -> bool {
        self.complete
    }

    pub(crate) fn words(&self) -> Result<Buffer<u32>, DeviceError> {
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
        const PAGE: u32 = PagedKeys::PAGE as u32;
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

/// Copies rows of keys into the pages.
#[kernel]
fn store_keys(keys: &[f32], pages: &[u64], dim: u32, first: u32) {
    let (i, row) = (Global::id().x, Global::id().y);
    let (page, start) = host!(Keys { pages, dim }.place(first + row));
    page[start + i] = keys[row * dim + i];
}

/// `scores[t, b] = sum_h weights[t, h] relu(queries[t, h] · key[b]) / sqrt(dim)`
/// for the keys `b` that token `t` sees, those complete before it. (Without
/// `weighted` every head counts the same.) A workgroup
/// takes `heads` heads (at most 64 at a time) of some tokens and 64 keys, in
/// `f32`: a rounding could change which blocks are chosen.
#[kernel(workgroup = 256)]
fn score_blocks(
    queries: &[f32],
    weights: &[f32],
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
    #[constant] weighted: bool,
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
                let weight =
                    if weighted { weights[(token + t) * heads_of_token + first_head + h] } else { 1.0f32.constant() };
                total += results[(t * heads + h) * tile + i % tile] * weight;
            }
            let to = (token - first + t) * stride + key;
            scores[to] = if adds { scores[to] + total * scale } else { total * scale };
        }
    }
}

/// The score of each group of `size` keys that a token sees is that of the best
/// in it, and the group of the newest key comes before all others.
#[kernel]
fn score_groups(scores: &[f32], stride: u32, position: u32, per_key: u32, size: u32, groups: u32, out: &mut [f32]) {
    let (group, row) = (Global::id().x, Global::id().y);
    let visible = (position + row + 1) / per_key;
    let mut best = f32::NEG_INFINITY.constant();
    for key in group * size..(group * size + size).min(visible) {
        best = best.max(scores[row * stride + key]);
    }
    let is_newest = visible > 0 && group == (visible.max(1u32) - 1) / size;
    out[row * groups + group] = if is_newest { best + 1e30 } else { best };
}

/// The scores of the keys in the groups listed for each token; negative
/// infinity for the others.
#[kernel]
fn score_listed(
    scores: &[f32],
    stride: u32,
    position: u32,
    per_key: u32,
    size: u32,
    first: u32,
    listed: &[u32],
    tokens: u32,
    width: u32,
    out: &mut [f32],
) {
    let (key, row) = (Global::id().x, Global::id().y);
    let token = first + row;
    let visible = (position + row + 1) / per_key;
    let mut is_listed = false;
    for i in 0..listed[token] {
        if listed[tokens + token * width + i] == key / size {
            is_listed = true;
            break;
        }
    }
    out[row * stride + key] =
        if is_listed && key < visible { scores[row * stride + key] } else { f32::NEG_INFINITY.constant() };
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
    least: u32,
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
        let keeps = inside && own >= least && (own > threshold || (same == 1 && equals + before < equal));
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
/// `top`. A block is `size` keys, the last one maybe fewer. With `finite`,
/// blocks with a score of negative infinity are left out. A row of scores that
/// fits into shared memory is read once.
#[kernel(workgroup = DIGITS)]
fn keep_best(
    scores: &[f32],
    stride: u32,
    first: u32,
    start: u32,
    per_key: u32,
    size: u32,
    top: u32,
    tokens: u32,
    selection: &mut [u32],
    #[constant] finite: bool,
) {
    let me = Local::index();
    let token = first + Group::id().x;
    let visible = ((start + token + 1) / per_key).div_ceil(size);
    let list = tokens + token * top;
    let row = Group::id().x * stride;
    let held = Group::shared::<u32>(HELD);
    if visible <= if finite { 0u32.constant() } else { top } {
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
        let (threshold, equal) = threshold_of(key, visible, top.min(visible));
        // (What comes after negative infinity.)
        let least = if finite { 0x0080_0000u32 } else { 0 };
        let count = list_kept(key, visible, threshold, equal, least, |slot, i| selection[list + slot] = i);
        if me == 0 {
            selection[token] = count;
        }
    }
}

/// Keys that tokens choose rows of a cache by, in pages.
pub struct PagedKeys {
    pages: PageList,
    dim: usize,
    length: usize,
}

/// What tokens look for among [`PagedKeys`].
pub struct KeyQuery<'a> {
    /// `n` rows of `heads * dim`.
    pub queries: &'a DeviceBuffer,
    /// How much each head's scores count: `n` rows of `heads`.
    pub weights: Option<&'a DeviceBuffer>,
    pub n: usize,
    /// Position of the first token.
    pub start: usize,
    pub heads: usize,
    /// Positions for each key: a token at position `p` sees the first
    /// `(p + 1) / per_key`.
    pub per_key: usize,
    /// Rows of the cache that each key stands for.
    pub rows: usize,
    /// The most keys a token takes.
    pub top: usize,
}

/// Groups of so many neighbouring keys (see [`PagedKeys::select`]).
#[derive(Clone, Copy)]
pub enum KeyGroups<'a> {
    /// Choose from every key.
    None,
    /// Choose from every key, and choose the `top` groups with the best ones.
    Choose { size: usize, top: usize },
    /// Choose from the keys of groups that were chosen before.
    Among { size: usize, groups: &'a BlockSelection },
}

impl PagedKeys {
    /// Keys per page.
    pub const PAGE: usize = 1024;
    /// Values of a key at most.
    const MOST: usize = 1024;

    /// Bytes of a page of keys of `dim` values.
    pub fn page_bytes(dim: usize) -> usize {
        dim.saturating_mul(PagedKeys::PAGE * 4)
    }

    pub fn new(pool: &Arc<PagePool>, dim: usize) -> Result<PagedKeys, DeviceError> {
        if !(1..=PagedKeys::MOST).contains(&dim) || pool.page_bytes() != PagedKeys::page_bytes(dim) {
            return Err(DeviceError::argument("indexer: sizes"));
        }
        Ok(PagedKeys { pages: PageList::new(pool, PagedKeys::PAGE), dim, length: 0 })
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// A copy that shares the pages until either writes to them.
    pub fn fork(&self) -> PagedKeys {
        PagedKeys { pages: self.pages.fork(), ..*self }
    }

    /// Keep the first `length` keys.
    pub fn truncate(&mut self, length: usize) -> Result<(), DeviceError> {
        if length > self.length {
            return Err(DeviceError::argument("indexer: truncation beyond the length"));
        }
        self.pages.truncate(length);
        self.length = length;
        Ok(())
    }

    /// Append `n` keys.
    pub fn append(&mut self, keys: &DeviceBuffer, n: usize) -> Result<(), DeviceError> {
        let device = Arc::clone(self.pages.pool().device());
        let values = Size::product(&[n, self.dim], "indexer")?;
        device.check_f32(keys, values, "keys")?;
        let end = Size::index(Size::sum(&[self.length, n], "indexer")?, "indexer length")? as usize;
        Size::index(values, "keys")?;
        if n == 0 {
            return Ok(());
        }
        let first = self.length;
        self.pages.prepare(first, end)?;
        let (dim, count) = (Size::index(self.dim, "indexer")?, Size::index(n, "indexer")?);
        let mut kernel = store_keys(&keys.typed(values)?, &self.pages.table()?, dim, Size::index(first, "indexer")?);
        self.pages.name_to(&mut kernel, first, Access::ReadWrite);
        device.run(kernel, [dim, count].into())?;
        self.length = end;
        Ok(())
    }

    /// The keys each token of `q` takes: the `q.top` best by
    /// `sum_h weight_h relu(q_h · key)`, ties going to the earlier key. With
    /// [`KeyGroups::Choose`] also the groups chosen, the one of the token's
    /// newest key always among them.
    pub fn select(
        &mut self,
        q: &KeyQuery<'_>,
        groups: KeyGroups<'_>,
    ) -> Result<(BlockSelection, Option<BlockSelection>), DeviceError> {
        /// Scores held at a time at most.
        const SCORES: usize = 16 << 20;
        const WHAT: &str = "indexer";
        let device = Arc::clone(self.pages.pool().device());
        let (n, heads, dim, per_key) = (q.n, q.heads, self.dim, q.per_key);
        let end = Size::sum(&[q.start, n], WHAT)?;
        if n == 0 || q.top == 0 || heads == 0 || per_key == 0 || q.rows == 0 || !per_key.is_multiple_of(q.rows) {
            return Err(DeviceError::argument("indexer: selection sizes"));
        }
        if end / per_key > self.length {
            return Err(DeviceError::argument("indexer: keys missing"));
        }
        let values = Size::product(&[n, heads, dim], WHAT)?;
        device.check_f32(q.queries, values, "indexer queries")?;
        Size::index(values, "indexer queries")?;
        if let Some(weights) = q.weights {
            device.check_f32(weights, n * heads, "indexer weights")?;
        }
        let index = |value: usize| Size::index(value, WHAT);
        let stride = (end / per_key).max(1);
        // (Nobody can take more than there are.)
        let new = |top: usize, most: usize, block: usize, complete: bool| -> Result<BlockSelection, DeviceError> {
            let width = top.min(most);
            let words = Size::product(&[n, Size::sum(&[width, 1], "selection")?], "selection")?;
            Size::index(words, "selection")?;
            let buffer = device.alloc(Size::product(&[words, 4], "selection")?)?;
            Ok(BlockSelection { buffer, n, width, block, per_row: per_key / q.rows, start: q.start, complete })
        };
        let selection = new(q.top, stride, q.rows, true)?;
        let (size, chosen, among) = match groups {
            KeyGroups::None => (1, None, None),
            KeyGroups::Choose { size: 0, .. } | KeyGroups::Choose { top: 0, .. } | KeyGroups::Among { size: 0, .. } => {
                return Err(DeviceError::argument("indexer: groups of no keys"));
            }
            KeyGroups::Choose { size, top } => {
                (size, Some(new(top, stride.div_ceil(size), q.rows * size, false)?), None)
            }
            KeyGroups::Among { size, groups } => {
                groups.check(&device, n, q.start, per_key / q.rows)?;
                if groups.block != q.rows * size {
                    return Err(DeviceError::argument("indexer: groups of another size"));
                }
                (size, None, Some(groups))
            }
        };
        let tile = ScorePlan::TILE as usize;
        // (As many as a dispatch may compute, of the heads that it takes together.)
        let heavy = Device::HEAVY / (tile.min(heads) * dim) as u64;
        let scores = usize::try_from(heavy).unwrap_or(SCORES).min(SCORES);
        let per = (scores / stride).clamp(1, n);
        let table = self.pages.table()?;
        let unused = device.unused()?;
        let weights = q.weights.map(|weights| weights.typed::<f32>(n * heads)).transpose()?;
        let queries = q.queries.typed(values)?;
        for first in (0..n).step_by(per) {
            let count = per.min(n - first);
            let position = q.start + first;
            let visible = (position + count) / per_key;
            let scores = device.alloc(Size::product(&[count, stride, 4], "indexer scores")?)?;
            let mut row_scores = scores.typed::<f32>(count * stride)?;
            let needs_scores = visible > q.top || !matches!(groups, KeyGroups::None);
            if visible > 0 && needs_scores {
                for first_head in (0..heads).step_by(tile) {
                    let some = tile.min(heads - first_head);
                    let mut kernel = score_blocks(
                        &queries,
                        weights.as_ref().unwrap_or(&unused),
                        &table,
                        index(first)?,
                        index(count)?,
                        index(q.start)?,
                        index(dim)?,
                        index(per_key)?,
                        index(stride)?,
                        &row_scores,
                        index(heads)?,
                        index(first_head)?,
                        index(some)?,
                        first_head > 0,
                        weights.is_some(),
                    );
                    self.pages.name_to(&mut kernel, 0, Access::Read);
                    let groups = [index(visible.div_ceil(tile))?, index(count.div_ceil(tile / some))?, 1];
                    device.spend(&[count, visible, some, dim])?;
                    device.run(kernel, Dispatch::Groups(groups))?;
                }
            }
            let keep = |scores: &Buffer<f32>, stride: usize, size: usize, finite: bool, to: &BlockSelection| {
                let kernel = keep_best(
                    scores,
                    index(stride)?,
                    index(first)?,
                    index(q.start)?,
                    index(per_key)?,
                    index(size)?,
                    index(to.width)?,
                    index(n)?,
                    &to.words()?,
                    finite,
                );
                device.run(kernel, Dispatch::Groups([index(count)?, 1, 1]))
            };
            if let Some(chosen) = &chosen {
                let groups = stride.div_ceil(size);
                let of_groups = device.alloc(count * groups * 4)?;
                let group_scores = of_groups.typed::<f32>(count * groups)?;
                let kernel = score_groups(
                    &row_scores,
                    index(stride)?,
                    index(position)?,
                    index(per_key)?,
                    index(size)?,
                    index(groups)?,
                    &group_scores,
                );
                device.run(kernel, [index(groups)?, index(count)?].into())?;
                keep(&group_scores, groups, size, false, chosen)?;
            }
            let listed;
            if let Some(among) = among {
                listed = device.alloc(count * stride * 4)?;
                let of_listed = listed.typed::<f32>(count * stride)?;
                let kernel = score_listed(
                    &row_scores,
                    index(stride)?,
                    index(position)?,
                    index(per_key)?,
                    index(size)?,
                    index(first)?,
                    &among.words()?,
                    index(n)?,
                    index(among.width)?,
                    &of_listed,
                );
                device.run(kernel, [index(stride)?, index(count)?].into())?;
                row_scores = of_listed;
            }
            keep(&row_scores, stride, 1, among.is_some(), &selection)?;
        }
        Ok((selection, chosen))
    }
}

/// Block-sparse attention's indexer keys of one layer: the key of every
/// complete block of `block` positions, and the raw keys of the
/// recent positions, from the block where the last [`PagedIndexer::append`]
/// started or the block of the position `retained` before it, whichever is
/// earlier (what a truncation back into those appends needs).
pub struct PagedIndexer {
    keys: PagedKeys,
    block: usize,
    retained: usize,
    /// Raw keys of positions raw_from .. length.
    raw: Option<DeviceBuffer>,
    raw_from: usize,
    length: usize,
}

impl PagedIndexer {
    /// Positions before an append that a truncation can return to by
    /// default: more than any number of guesses worth checking.
    pub const RETAINED: usize = 256;

    pub fn new(pool: &Arc<PagePool>, dim: usize, block: usize) -> Result<PagedIndexer, DeviceError> {
        if block == 0 {
            return Err(DeviceError::argument("indexer: sizes"));
        }
        let retained = PagedIndexer::RETAINED;
        Ok(PagedIndexer { keys: PagedKeys::new(pool, dim)?, block, retained, raw: None, raw_from: 0, length: 0 })
    }

    pub fn len(&self) -> usize {
        self.length
    }

    /// Values per raw key.
    pub fn dim(&self) -> usize {
        self.keys.dim
    }

    /// Positions per complete block.
    pub fn block(&self) -> usize {
        self.block
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// A copy that shares the block keys until either writes to them.
    pub fn fork(&self) -> Result<PagedIndexer, DeviceError> {
        Ok(PagedIndexer {
            keys: self.keys.fork(),
            raw: self.raw.as_ref().map(DeviceBuffer::duplicate).transpose()?,
            ..*self
        })
    }

    /// Keep the first `len` positions: at least the first position of the
    /// block where the last append started, or of the block of the position
    /// `retained` before it, as far back as positions were appended.
    /// Truncating again without appending in between goes no further back.
    pub fn truncate(&mut self, len: usize) -> Result<(), DeviceError> {
        if len > self.length || len / self.block * self.block < self.raw_from {
            return Err(DeviceError::argument("indexer: truncation beyond the raw keys held"));
        }
        self.keys.truncate(len / self.block)?;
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
    ) -> Result<(), DeviceError> {
        let pages = &mut self.keys.pages;
        let device = Arc::clone(pages.pool().device());
        let (dim, block) = (self.keys.dim, self.block);
        device.check_f32(raw_keys, Size::product(&[n, dim], "indexer")?, "raw keys")?;
        device.check_f32(norm, dim, "key norm")?;
        let shape = rotation.shape(&device, dim)?;
        let end = Size::sum(&[self.length, n], "indexer")?;
        Size::index(end, "indexer length")?;
        // The raw keys from the block where this append starts, or of the
        // position `retained` before it, as far back as they are held.
        let from = (self.length.saturating_sub(self.retained) / block * block).max(self.raw_from);
        let values = Size::product(&[end - from, dim], "indexer")?;
        Size::index(values, "raw keys")?;
        let mut raw = device.alloc(Size::product(&[values.max(1), 4], "indexer")?)?;
        if self.length > from {
            let old = self.raw.as_ref().ok_or_else(|| DeviceError::argument("indexer: raw keys missing"))?;
            raw.copy_f32(0, old, (from - self.raw_from) * dim, (self.length - from) * dim)?;
        }
        raw.copy_f32((self.length - from) * dim, raw_keys, 0, n * dim)?;
        let (first, last) = (self.length / block, end / block);
        if last > first {
            pages.prepare(first, last)?;
            let index = |value: usize| Size::index(value, "indexer");
            let threads = device.threads_for(dim);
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
                &pages.table()?,
                threads,
                index(dim)?,
            );
            pages.name_to(&mut kernel, first, Access::ReadWrite);
            device.run(kernel, Dispatch::Groups([index(last - first)?, 1, 1]))?;
            self.keys.length = last;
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
    ) -> Result<BlockSelection, DeviceError> {
        let start = self.length.checked_sub(n).ok_or_else(|| DeviceError::argument("indexer: selection sizes"))?;
        let (per_key, rows) = (self.block, self.block);
        let query = KeyQuery { queries, weights: None, n, start, heads, per_key, rows, top };
        self.keys.select(&query, KeyGroups::None).map(|(selection, _)| selection)
    }
}
