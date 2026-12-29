//! Paged key/value caches.
//!
//! A cache is a list of pages of [`PagedKV::PAGE`] positions. Pages come
//! from a [`PagePool`]: device memory while the device has room above a floor
//! kept for work buffers, host memory after that, which the kernels read
//! across the bus (about a tenth of the speed of device memory, and no
//! copy). Where the device's memory is the host's, there are no more pages then.
//! A copy of a cache ([`PagedKV::fork`]) shares its pages; a shared
//! page is copied only when one of the caches writes to it.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use mibri::kernel::{Expr, PointerValue, View};
use mibri::prelude::*;
use mibri::{Access, Buffer};

use crate::attention::AttentionSource;
use crate::blocks::Share;
use crate::device::Device;
use crate::error::{DeviceError, Size};
use crate::index::BlockSelection;
use crate::memory::{DeviceBuffer, PinnedBuffer};
use crate::shapes::AttentionShape;

/// How a cache stores keys and values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KVType {
    /// f16.
    F16,
    /// int8 with an f16 scale per 32 values (ggml's Q8_0): half the memory
    /// and reading of f16.
    Q8,
}

impl KVType {
    /// A type by its name: `f16`, or `q8`.
    pub fn parse(text: &str) -> Result<KVType, String> {
        match text {
            "f16" => Ok(KVType::F16),
            "q8" | "q8_0" => Ok(KVType::Q8),
            _ => Err(format!("unknown cache type {text:?} (f16 or q8)")),
        }
    }

    /// Bytes of one page of a cache of `width` values per position, or
    /// `None` if the type cannot store that width (Q8: a multiple of 32).
    ///
    /// A page holds the keys of its positions, then the values, unless the
    /// keys are the values too (`tied`). For Q8 the scales follow in the same
    /// order.
    pub fn page_bytes(self, width: usize, tied: bool) -> Option<usize> {
        let values = PagedKV::PAGE.checked_mul(width)?.checked_mul(if tied { 1 } else { 2 })?;
        match self {
            _ if width == 0 => None,
            KVType::F16 => values.checked_mul(2),
            KVType::Q8 if !width.is_multiple_of(32) => None,
            KVType::Q8 => values.checked_add(values / 32 * 2),
        }
    }
}

/// Which half of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Half {
    Keys,
    Values,
}

/// A cache inside a kernel.
#[derive(Clone, Copy)]
pub(crate) struct CacheView {
    pub pages: View<u64>,
    pub width: Expr<u32>,
    pub kv_type: KVType,
    /// Whether the keys are the values too, and stored once.
    pub tied: bool,
}

impl CacheView {
    /// The page of `position`, and the place in it of value `column` of the
    /// position's keys or values, counted in values.
    fn place(self, position: Expr<u32>, half: Half, column: Expr<u32>) -> (Expr<u64>, Expr<u32>) {
        const PAGE: u32 = PagedKV::PAGE as u32;
        let page = self.pages.at(position / PAGE).get();
        let first = if half == Half::Keys || self.tied { 0 } else { PAGE };
        (page, (position % PAGE + first) * self.width + column)
    }

    /// Where the scales of a page start, counted in them.
    fn first_scale(self) -> Expr<u32> {
        // (Two bytes each, after as many bytes as there are values.)
        let halves = if self.tied { 1 } else { 2 };
        self.width * (PagedKV::PAGE as u32 * halves / 2)
    }

    /// `count` values from `column` on. Several at once must start at a
    /// multiple of their number, a power of two.
    ///
    /// # Safety
    /// The position must be in the cache.
    pub unsafe fn load(self, position: Expr<u32>, half: Half, column: Expr<u32>, count: u32) -> Vec<Expr<f32>> {
        let (page, at) = self.place(position, half, column);
        let of_half = |word: Expr<u32>, i: u32| {
            let bits = if i.is_multiple_of(2) { word & 0xFFFFu32 } else { word >> 16u32 };
            bits.cast::<u16>().bitcast::<f16>().cast::<f32>()
        };
        // SAFETY: the page holds two rows of `width` values for each of its
        // positions, and for Q8 their scales after them.
        unsafe {
            match self.kv_type {
                KVType::F16 if count == 1 => {
                    let values = PointerValue::<f16>::from_address(page).view(u32::MAX);
                    vec![values.at(at).get().cast::<f32>()]
                }
                KVType::F16 => {
                    let words = PointerValue::<u32>::from_address(page).view(u32::MAX);
                    let loaded: Vec<_> = (0..count / 2).map(|i| words.at(at / 2 + i).get()).collect();
                    (0..count).map(|i| of_half(loaded[(i / 2) as usize], i)).collect()
                }
                KVType::Q8 => {
                    let codes = PointerValue::<i8>::from_address(page).view(u32::MAX);
                    let scales = PointerValue::<f16>::from_address(page).view(u32::MAX);
                    let first_scale = self.first_scale();
                    let scale: Vec<_> = (0..count.div_ceil(32))
                        .map(|i| scales.at(first_scale + at / 32 + i).get().cast::<f32>())
                        .collect();
                    (0..count).map(|i| codes.at(at + i).get().cast::<f32>() * scale[(i / 32) as usize]).collect()
                }
            }
        }
    }
}

impl CacheView {
    /// The values `first + columns[i]`, which the lanes hold as
    /// [`Share::spread`] says; `is_even`: whether each lane has as many that
    /// exist.
    ///
    /// # Safety
    /// The position must be in the cache.
    pub unsafe fn load_spread(
        self,
        position: Expr<u32>,
        half: Half,
        first: Expr<u32>,
        columns: &[Expr<u32>],
        share: Share,
        is_even: bool,
    ) -> Vec<Expr<f32>> {
        if share == Share::Runs {
            // Each lane's lie together.
            // SAFETY: the caller vouches for the position.
            return unsafe { self.load(position, half, first + columns[0], columns.len() as u32) };
        }
        let (page, start) = self.place(position, half, first);
        // SAFETY: as in `load`.
        unsafe {
            match self.kv_type {
                KVType::F16 => {
                    let values = PointerValue::<f16>::from_address(page).view(u32::MAX);
                    columns.iter().map(|column| values.at(start + *column).get().cast::<f32>()).collect()
                }
                KVType::Q8 => {
                    let codes = PointerValue::<i8>::from_address(page).view(u32::MAX);
                    let scales = PointerValue::<f16>::from_address(page).view(u32::MAX);
                    let first_scale = self.first_scale();
                    let value = |(i, column): (usize, &Expr<u32>)| {
                        // (Of heads of whole vectors, those of all lanes lie within a
                        // group of 32.)
                        let first = if is_even { (i as u32 * Subgroup::size()).constant() } else { *column };
                        let group = (start + first) / 32;
                        let scale = scales.at(first_scale + group).get().cast::<f32>();
                        codes.at(start + *column).get().cast::<f32>() * scale
                    };
                    columns.iter().enumerate().map(value).collect()
                }
            }
        }
    }
}

/// Stores rows of keys and values as f16: one invocation for each value,
/// keys and values along z.
#[kernel]
fn store_halves(rows: &[f32], values: &[f32], pages: &[u64], width: u32, start: u32, #[constant] tied: bool) {
    let id = Global::id();
    let (column, row) = (id.x, id.y);
    let cache = host!(CacheView { pages, width, kv_type: KVType::F16, tied });
    #[unroll]
    for (half, from) in [(Half::Keys, rows), (Half::Values, values)].into_iter().take(host!(2 - usize::from(tied))) {
        let (page, at) = host!(cache.place(start + row, half, column));
        // SAFETY: the host made pages for every position it stores.
        let to = unsafe { PointerValue::<f16>::from_address(page).view(u32::MAX) };
        to[at] = from[row * width + column] as f16;
    }
}

/// Stores rows as int8 with a scale for each 32 values, one invocation for
/// each scale, as ggml's `quantize_row_q8_0_ref`.
#[kernel]
fn store_bytes(rows: &[f32], values: &[f32], pages: &[u64], width: u32, start: u32, #[constant] tied: bool) {
    let id = Global::id();
    let (group, row) = (id.x, id.y);
    let cache = host!(CacheView { pages, width, kv_type: KVType::Q8, tied });
    #[unroll]
    for (half, from) in [(Half::Keys, rows), (Half::Values, values)].into_iter().take(host!(2 - usize::from(tied))) {
        let mut most = 0.0f32;
        // Zero, or NaN if any value is: `max` passes over it, and a broken
        // input must show.
        let mut broken = 0.0f32;
        for i in 0..32 {
            let value = from[row * width + group * 32 + i];
            most = most.max(value.abs());
            broken = if value != value { value } else { broken };
        }
        let scale = most / 127.0;
        let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        let (page, at) = host!(cache.place(start + row, half, group * 32u32));
        // SAFETY: as above.
        let (codes, scales) = unsafe {
            (
                PointerValue::<i8>::from_address(page).view(u32::MAX),
                PointerValue::<f16>::from_address(page).view(u32::MAX),
            )
        };
        for i in 0..32 {
            let value = from[row * width + group * 32 + i] * inverse;
            // To the nearest, halves away from zero.
            let rounded = (value.abs() + 0.5).floor();
            codes[at + i] = (if value < 0.0 { -rounded } else { rounded }) as i8;
        }
        scales[host!(cache.first_scale()) + at / 32] = (scale + broken) as f16;
    }
}

/// Pages of one size for caches, cut from larger chunks.
pub struct PagePool {
    device: Arc<Device>,
    page_bytes: usize,
    /// Device memory left free for other work: pages beyond it are host memory,
    /// if that is another.
    floor: usize,
    state: Mutex<PoolState>,
}

#[derive(Default)]
struct PoolState {
    device_chunks: Vec<DeviceBuffer>,
    host_chunks: Vec<PinnedBuffer>,
    free_device: Vec<PageMemory>,
    free_host: Vec<PageMemory>,
    /// Device memory set aside for the pool (see [`PagePool::set_budget`]).
    budget: usize,
    /// Pages handed out and not yet returned.
    device_used: usize,
    host_used: usize,
}

/// A page's memory, and the chunk it was cut from.
#[derive(Clone)]
struct PageMemory {
    page: Buffer<u8>,
    chunk: Buffer<u8>,
}

/// One page of a [`PagePool`], returned to it when dropped.
pub struct Page {
    pool: Arc<PagePool>,
    memory: PageMemory,
    device: bool,
}

impl PagePool {
    /// Bytes of the chunks pages are cut from (at least one page).
    const CHUNK: usize = 32 << 20;

    /// A pool of pages of `page_bytes` that leaves `floor` bytes of device
    /// memory free.
    pub fn new(device: &Arc<Device>, page_bytes: usize, floor: usize) -> Result<Arc<PagePool>, DeviceError> {
        if page_bytes == 0 || !page_bytes.is_multiple_of(16) {
            return Err(DeviceError::argument("page pool: page size"));
        }
        Ok(Arc::new(PagePool { device: Arc::clone(device), page_bytes, floor, state: Mutex::default() }))
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub(crate) fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Pages in use in device memory and in host memory.
    pub fn used(&self) -> (usize, usize) {
        let state = Device::lock(&self.state);
        (state.device_used, state.host_used)
    }

    /// Give the chunks of which no page is in use back, and return the bytes of the
    /// device's memory among them. (Work that is queued keeps what it uses until it is over.)
    pub fn trim(&self) -> usize {
        let mut state = Device::lock(&self.state);
        let state = &mut *state;
        let pages = (PagePool::CHUNK / self.page_bytes).max(1);
        let unused = |free: &[PageMemory]| -> HashSet<u64> {
            let mut counts: HashMap<u64, usize> = HashMap::new();
            free.iter().for_each(|page| *counts.entry(page.chunk.pointer().address()).or_default() += 1);
            counts.into_iter().filter(|(_, count)| *count == pages).map(|(chunk, _)| chunk).collect()
        };
        let (device, host) = (unused(&state.free_device), unused(&state.free_host));
        state.free_device.retain(|page| !device.contains(&page.chunk.pointer().address()));
        state.free_host.retain(|page| !host.contains(&page.chunk.pointer().address()));
        state.device_chunks.retain(|chunk| !device.contains(&chunk.memory().pointer().address()));
        state.host_chunks.retain(|chunk| !host.contains(&chunk.memory().pointer().address()));
        device.len() * pages * self.page_bytes
    }

    /// Let the pool take `bytes` of device memory whatever the floor: memory
    /// its owner set aside for it, which other work does not count on.
    pub fn set_budget(&self, bytes: usize) {
        Device::lock(&self.state).budget = bytes;
    }

    fn cut(&self, chunk: &Buffer<u8>) -> Vec<PageMemory> {
        let pages = chunk.len() / self.page_bytes;
        (0..pages)
            .rev()
            .map(|i| PageMemory {
                page: chunk.slice(i * self.page_bytes..(i + 1) * self.page_bytes),
                chunk: chunk.clone(),
            })
            .collect()
    }

    /// A page: device memory if the pool has one free, is within its budget
    /// or the device has room for a chunk above the floor, else host memory. Out of
    /// memory where that is the device's own: it would take what the floor keeps free.
    pub fn page(self: &Arc<PagePool>) -> Result<Page, DeviceError> {
        let mut state = Device::lock(&self.state);
        let chunk = (PagePool::CHUNK / self.page_bytes).max(1) * self.page_bytes;
        if state.free_device.is_empty() {
            let within = (state.device_chunks.len() + 1).saturating_mul(chunk) <= state.budget;
            // Without the lock: an allocation may make others drop pages.
            drop(state);
            let wanted = self.floor.saturating_add(chunk);
            let mut room = within || self.device.available() >= wanted;
            if !room && self.device.info().unified_memory {
                // (No other memory: what others have and do not use goes first.)
                self.device.reclaim_for(wanted)?;
                room = self.device.available() >= wanted;
            }
            let buffer = match room.then(|| self.device.alloc_exact(chunk)) {
                Some(Err(error)) if !error.is_out_of_memory() => return Err(error),
                Some(Ok(buffer)) => Some(buffer),
                _ => None,
            };
            state = Device::lock(&self.state);
            if let Some(buffer) = buffer {
                let pages = self.cut(buffer.memory());
                state.free_device.extend(pages);
                state.device_chunks.push(buffer);
            }
        }
        if let Some(memory) = state.free_device.pop() {
            state.device_used += 1;
            return Ok(Page { pool: Arc::clone(self), memory, device: true });
        }
        if state.free_host.is_empty() {
            if self.device.info().unified_memory {
                return Err(DeviceError::OutOfMemory { bytes: chunk });
            }
            let pinned = self.device.pinned(chunk)?;
            state.free_host = self.cut(pinned.memory());
            state.host_chunks.push(pinned);
        }
        let memory = state.free_host.pop().ok_or_else(|| DeviceError::argument("page pool: no page"))?;
        state.host_used += 1;
        Ok(Page { pool: Arc::clone(self), memory, device: false })
    }
}

impl Page {
    /// Whether the page is in device memory (else host memory).
    pub fn on_device(&self) -> bool {
        self.device
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        let mut state = Device::lock(&self.pool.state);
        let memory = self.memory.clone();
        if self.device {
            state.device_used -= 1;
            state.free_device.push(memory);
        } else {
            state.host_used -= 1;
            state.free_host.push(memory);
        }
    }
}

/// Rows of a fixed size in pages of a [`PagePool`], `rows` per page, with
/// the table of their addresses that kernels read.
pub(crate) struct PageList {
    pool: Arc<PagePool>,
    rows: usize,
    /// `None` for those that were forgotten, the first ones.
    pages: Vec<Option<Arc<Page>>>,
    chunks: ChunkList,
    /// The pages' addresses on the device; the first `table_valid` are current.
    table: Option<Box<DeviceBuffer>>,
    table_valid: usize,
}

/// The chunks that the first pages of a list lie in, each once.
#[derive(Default)]
struct ChunkList {
    chunks: Vec<Buffer<u8>>,
    /// Their addresses.
    known: HashSet<u64>,
    /// How many pages were looked at.
    pages: usize,
}

impl ChunkList {
    /// Look at the pages after those that were, up to all of `pages`.
    fn follow(&mut self, pages: &[Option<Arc<Page>>]) {
        for page in pages[self.pages..].iter().flatten() {
            let chunk = &page.memory.chunk;
            if self.known.insert(chunk.pointer().address()) {
                self.chunks.push(chunk.clone());
            }
        }
        self.pages = pages.len();
    }
}

impl PageList {
    pub fn new(pool: &Arc<PagePool>, rows: usize) -> PageList {
        PageList {
            pool: Arc::clone(pool),
            rows,
            pages: Vec::new(),
            chunks: ChunkList::default(),
            table: None,
            table_valid: 0,
        }
    }

    pub fn pool(&self) -> &Arc<PagePool> {
        &self.pool
    }

    pub fn fork(&self) -> PageList {
        PageList { pages: self.pages.clone(), ..PageList::new(&self.pool, self.rows) }
    }

    /// Keep the pages of the first `rows` rows.
    pub fn truncate(&mut self, rows: usize) {
        self.pages.truncate(rows.div_ceil(self.rows));
        self.table_valid = self.table_valid.min(self.pages.len());
        if self.chunks.pages > self.pages.len() {
            self.chunks = ChunkList::default();
        }
    }

    /// Give up the pages that only hold rows before `row`.
    pub fn forget(&mut self, row: usize) {
        for page in self.pages.iter_mut().take(row / self.rows).filter(|page| page.is_some()) {
            *page = None;
            self.chunks = ChunkList::default();
        }
    }

    /// The first row that is still there.
    pub fn kept_from(&self) -> usize {
        self.pages.iter().take_while(|page| page.is_none()).count() * self.rows
    }

    /// Make rows `first .. end` writable: add the missing pages and copy the
    /// shared ones.
    pub fn prepare(&mut self, first: usize, end: usize) -> Result<(), DeviceError> {
        for i in first / self.rows..end.div_ceil(self.rows) {
            let Some(old) = self.pages.get(i) else {
                self.pages.push(Some(Arc::new(self.pool.page()?)));
                continue;
            };
            let old = old.as_ref().ok_or_else(|| DeviceError::argument("paged rows: a page that was given up"))?;
            if Arc::strong_count(old) > 1 {
                let page = self.pool.page()?;
                let (from, to) = (&old.memory.page, &page.memory.page);
                self.pool.device.record(|commands| commands.copy(from, to).map(|_| ()))?;
                self.pages[i] = Some(Arc::new(page));
                self.table_valid = self.table_valid.min(i);
                self.chunks = ChunkList::default();
            }
        }
        Ok(())
    }

    /// The table of addresses, up to date.
    pub fn table(&mut self) -> Result<Buffer<u64>, DeviceError> {
        let count = self.pages.len().max(1);
        if self.table.as_ref().is_none_or(|table| table.bytes() < count * 8) {
            self.table = Some(self.pool.device.alloc((count * 8).next_power_of_two())?.into());
            self.table_valid = 0;
        }
        let Some(table) = &self.table else { return Err(DeviceError::argument("page table: no memory")) };
        if self.table_valid < self.pages.len() {
            // (Kernels do not look at rows that were given up.)
            let address = |page: &Option<Arc<Page>>| page.as_ref().map_or(0, |p| p.memory.page.pointer().address());
            let addresses: Vec<u64> = self.pages[self.table_valid..].iter().map(address).collect();
            table.write_bytes_at(self.table_valid * 8, mibri::bytemuck::cast_slice(&addresses))?;
            self.table_valid = self.pages.len();
        }
        table.typed(count)
    }

    /// Tell a kernel which memory it reaches through the table: that of the
    /// rows from `first` on.
    pub fn name_to(&mut self, kernel: &mut Invocation, first: usize, access: Access) {
        let mut some = ChunkList::default();
        let chunks = if first < self.rows {
            // (Kept: every token's attention reads all.)
            self.chunks.follow(&self.pages);
            &self.chunks
        } else {
            some.follow(self.pages.get(first / self.rows..).unwrap_or_default());
            &some
        };
        chunks.chunks.iter().for_each(|chunk| kernel.uses(chunk, access));
    }

    /// Pages in device memory and in host memory.
    fn placement(&self) -> (usize, usize) {
        let held = || self.pages.iter().flatten();
        let device = held().filter(|page| page.on_device()).count();
        (device, held().count() - device)
    }
}

/// One attention layer's keys and values, in pages of a [`PagePool`].
pub struct PagedKV {
    pub(crate) pages: PageList,
    kv_type: KVType,
    width: usize,
    tied: bool,
    length: usize,
}

impl PagedKV {
    /// Positions per page.
    pub const PAGE: usize = 256;

    /// An empty cache of `width` values per position, whose pages come from
    /// `pool` (whose page size must be `kv_type`'s for `width`). With `tied`
    /// its keys are its values too.
    pub fn new(pool: &Arc<PagePool>, kv_type: KVType, width: usize, tied: bool) -> Result<PagedKV, DeviceError> {
        if kv_type.page_bytes(width, tied) != Some(pool.page_bytes) {
            return Err(DeviceError::argument("paged cache: the pool's pages are of another size"));
        }
        Ok(PagedKV { pages: PageList::new(pool, PagedKV::PAGE), kv_type, width, tied, length: 0 })
    }

    pub fn is_tied(&self) -> bool {
        self.tied
    }

    /// Give up what only positions before `position` need.
    pub fn forget(&mut self, position: usize) {
        self.pages.forget(position.min(self.length));
    }

    /// The first position that is still there.
    pub fn kept_from(&self) -> usize {
        self.pages.kept_from()
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn kv_type(&self) -> KVType {
        self.kv_type
    }

    /// Pages held in device memory and in host memory (shared ones too).
    pub fn pages(&self) -> (usize, usize) {
        self.pages.placement()
    }

    /// A copy that shares the pages until either writes to them.
    pub fn fork(&self) -> PagedKV {
        PagedKV { pages: self.pages.fork(), ..*self }
    }

    /// Keep the first `len` positions (at most what the cache holds).
    pub fn truncate(&mut self, len: usize) -> Result<(), DeviceError> {
        if len > self.length || len < self.pages.kept_from() {
            return Err(DeviceError::argument("paged cache: truncation beyond what is held"));
        }
        self.pages.truncate(len);
        self.length = len;
        Ok(())
    }

    /// Append `n` rows of keys and values (f32, `width` each). Of a cache whose
    /// keys are its values too only the keys are read.
    pub fn append(&mut self, keys: &DeviceBuffer, values: &DeviceBuffer, n: usize) -> Result<(), DeviceError> {
        let device = Arc::clone(self.pages.pool().device());
        let new = Size::product(&[n, self.width], "paged cache")?;
        device.check_f32(keys, new, "new keys")?;
        device.check_f32(values, new, "new values")?;
        let end = Size::sum(&[self.length, n], "paged cache")?;
        Size::index(end, "cache length")?;
        if new == 0 {
            return Ok(());
        }
        self.pages.prepare(self.length, end)?;
        let table = self.pages.table()?;
        let (width, start, rows) =
            (Size::index(self.width, "width")?, Size::index(self.length, "start")?, Size::index(n, "n")?);
        let (keys, values) = (keys.typed(new)?, values.typed(new)?);
        let (mut kernel, columns) = match self.kv_type {
            KVType::F16 => (store_halves(&keys, &values, &table, width, start, self.tied), width),
            KVType::Q8 => (store_bytes(&keys, &values, &table, width, start, self.tied), width / 32),
        };
        self.pages.name_to(&mut kernel, self.length, Access::ReadWrite);
        device.run(kernel, [columns, rows].into())?;
        self.length = end;
        Ok(())
    }

    /// Gated attention of `shape.n` tokens whose keys and values were the
    /// last appended: `out[t, h] = softmax(q K / sqrt(d)) V * sigmoid(gate)`,
    /// `query_gate` holding for each token and head the query, then the
    /// gate. With a selection, each token attends only to its blocks and its
    /// incomplete one. (See [`Device::attention`] for more kinds.)
    pub fn attention(
        &mut self,
        query_gate: &DeviceBuffer,
        shape: AttentionShape,
        selection: Option<&BlockSelection>,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        if Size::sum(&[shape.start, shape.n], "attention")? != self.length {
            return Err(DeviceError::argument("attention: shape does not match the cache"));
        }
        let device = Arc::clone(self.pages.pool().device());
        let source = AttentionSource::positions(self, selection);
        device.attention(query_gate, true, None, shape, &mut [source], out)
    }
}
