//! Paged key/value caches.
//!
//! A cache is a list of pages of [`PagedKV::PAGE`] positions. Pages come
//! from a [`PagePool`]: device memory while the device has room above a floor
//! kept for work buffers, host memory after that, which the kernels read
//! across the bus (about a tenth of the speed of device memory, and no
//! copy). A copy of a cache ([`PagedKV::fork`]) shares its pages; a shared
//! page is copied only when one of the caches writes to it.

use std::sync::{Arc, Mutex};

use mibri::kernel::{Expr, PointerValue, View};
use mibri::prelude::*;
use mibri::{Access, Buffer};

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
    /// A page holds the keys of its positions, then the values. For Q8 the
    /// scales of the keys follow, then those of the values.
    pub fn page_bytes(self, width: usize) -> Option<usize> {
        let values = PagedKV::PAGE.checked_mul(width)?.checked_mul(2)?;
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
}

impl CacheView {
    /// The page of `position`, and the place in it of value `column` of the
    /// position's keys or values, counted in values.
    fn place(self, position: Expr<u32>, half: Half, column: Expr<u32>) -> (Expr<u64>, Expr<u32>) {
        const PAGE: u32 = PagedKV::PAGE as u32;
        let page = self.pages.at(position / PAGE).get();
        let first = if half == Half::Keys { 0 } else { PAGE };
        (page, (position % PAGE + first) * self.width + column)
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
                    let first_scale = self.width * PagedKV::PAGE as u32;
                    let scale: Vec<_> = (0..count.div_ceil(32))
                        .map(|i| scales.at(first_scale + at / 32 + i).get().cast::<f32>())
                        .collect();
                    (0..count).map(|i| codes.at(at + i).get().cast::<f32>() * scale[(i / 32) as usize]).collect()
                }
            }
        }
    }
}

/// Stores rows of keys and values as f16: one invocation for each value,
/// keys and values along z.
#[kernel]
fn store_halves(rows: &[f32], values: &[f32], pages: &[u64], width: u32, start: u32) {
    let id = Global::id();
    let (column, row) = (id.x, id.y);
    let cache = host!(CacheView { pages, width, kv_type: KVType::F16 });
    #[unroll]
    for (half, from) in [(Half::Keys, rows), (Half::Values, values)] {
        let (page, at) = host!(cache.place(start + row, half, column));
        // SAFETY: the host made pages for every position it stores.
        let to = unsafe { PointerValue::<f16>::from_address(page).view(u32::MAX) };
        to[at] = from[row * width + column] as f16;
    }
}

/// Stores rows as int8 with a scale for each 32 values, one invocation for
/// each scale, as ggml's `quantize_row_q8_0_ref`.
#[kernel]
fn store_bytes(rows: &[f32], values: &[f32], pages: &[u64], width: u32, start: u32) {
    let id = Global::id();
    let (group, row) = (id.x, id.y);
    let cache = host!(CacheView { pages, width, kv_type: KVType::Q8 });
    #[unroll]
    for (half, from) in [(Half::Keys, rows), (Half::Values, values)] {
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
        scales[width * PagedKV::PAGE as u32 + at / 32] = (scale + broken) as f16;
    }
}

/// Pages of one size for caches, cut from larger chunks.
pub struct PagePool {
    device: Arc<Device>,
    page_bytes: usize,
    /// Device memory left free for other work: pages beyond it are host memory.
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
    /// or the device has room for a chunk above the floor, else host memory.
    pub fn page(self: &Arc<PagePool>) -> Result<Page, DeviceError> {
        let mut state = Device::lock(&self.state);
        let chunk = (PagePool::CHUNK / self.page_bytes).max(1) * self.page_bytes;
        if state.free_device.is_empty() {
            let within = (state.device_chunks.len() + 1).saturating_mul(chunk) <= state.budget;
            // Without the lock: an allocation may make others drop pages.
            drop(state);
            let room = within || self.device.available() >= self.floor.saturating_add(chunk);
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
    pages: Vec<Arc<Page>>,
    /// The pages' addresses on the device; the first `table_valid` are current.
    table: Option<DeviceBuffer>,
    table_valid: usize,
}

impl PageList {
    pub fn new(pool: &Arc<PagePool>, rows: usize) -> PageList {
        PageList { pool: Arc::clone(pool), rows, pages: Vec::new(), table: None, table_valid: 0 }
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
    }

    /// Make rows `first .. end` writable: add the missing pages and copy the
    /// shared ones.
    pub fn prepare(&mut self, first: usize, end: usize) -> Result<(), DeviceError> {
        for i in first / self.rows..end.div_ceil(self.rows) {
            if i >= self.pages.len() {
                self.pages.push(Arc::new(self.pool.page()?));
            } else if Arc::strong_count(&self.pages[i]) > 1 {
                let page = self.pool.page()?;
                let (from, to) = (&self.pages[i].memory.page, &page.memory.page);
                self.pool.device.record(|commands| commands.copy(from, to).map(|_| ()))?;
                self.pages[i] = Arc::new(page);
                self.table_valid = self.table_valid.min(i);
            }
        }
        Ok(())
    }

    /// The table of addresses, up to date.
    pub fn table(&mut self) -> Result<Buffer<u64>, DeviceError> {
        let count = self.pages.len().max(1);
        if self.table.as_ref().is_none_or(|table| table.bytes() < count * 8) {
            self.table = Some(self.pool.device.alloc((count * 8).next_power_of_two())?);
            self.table_valid = 0;
        }
        let Some(table) = &self.table else { return Err(DeviceError::argument("page table: no memory")) };
        if self.table_valid < self.pages.len() {
            let addresses: Vec<u64> =
                self.pages[self.table_valid..].iter().map(|page| page.memory.page.pointer().address()).collect();
            table.write_bytes_at(self.table_valid * 8, mibri::bytemuck::cast_slice(&addresses))?;
            self.table_valid = self.pages.len();
        }
        table.typed(count)
    }

    /// Tell a kernel which memory it reaches through the table: that of the
    /// rows from `first` on.
    pub fn name_to(&self, kernel: &mut Invocation, first: usize, access: Access) {
        let mut named: Vec<u64> = Vec::new();
        for page in self.pages.iter().skip(first / self.rows) {
            let chunk = &page.memory.chunk;
            let address = chunk.pointer().address();
            if !named.contains(&address) {
                named.push(address);
                kernel.uses(chunk, access);
            }
        }
    }

    /// Pages in device memory and in host memory.
    fn placement(&self) -> (usize, usize) {
        let device = self.pages.iter().filter(|page| page.on_device()).count();
        (device, self.pages.len() - device)
    }
}

/// One attention layer's keys and values, in pages of a [`PagePool`].
pub struct PagedKV {
    pub(crate) pages: PageList,
    kv_type: KVType,
    width: usize,
    length: usize,
}

impl PagedKV {
    /// Positions per page.
    pub const PAGE: usize = 256;

    /// An empty cache of `width` values per position, whose pages come from
    /// `pool` (whose page size must be `kv_type`'s for `width`).
    pub fn new(pool: &Arc<PagePool>, kv_type: KVType, width: usize) -> Result<PagedKV, DeviceError> {
        if kv_type.page_bytes(width) != Some(pool.page_bytes) {
            return Err(DeviceError::argument("paged cache: the pool's pages are of another size"));
        }
        Ok(PagedKV { pages: PageList::new(pool, PagedKV::PAGE), kv_type, width, length: 0 })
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
        PagedKV { pages: self.pages.fork(), kv_type: self.kv_type, width: self.width, length: self.length }
    }

    /// Keep the first `len` positions (at most what the cache holds).
    pub fn truncate(&mut self, len: usize) -> Result<(), DeviceError> {
        if len > self.length {
            return Err(DeviceError::argument("paged cache: truncation beyond the length"));
        }
        self.pages.truncate(len);
        self.length = len;
        Ok(())
    }

    /// Append `n` rows of keys and values (f32, `width` each).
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
            KVType::F16 => (store_halves(&keys, &values, &table, width, start), width),
            KVType::Q8 => (store_bytes(&keys, &values, &table, width, start), width / 32),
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
    /// incomplete one.
    pub fn attention(
        &mut self,
        query_gate: &DeviceBuffer,
        shape: AttentionShape,
        selection: Option<&BlockSelection>,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        if shape.kv_heads.checked_mul(shape.head_dim) != Some(self.width)
            || Size::sum(&[shape.start, shape.n], "attention")? != self.length
        {
            return Err(DeviceError::argument("attention: shape does not match the cache"));
        }
        let device = Arc::clone(self.pages.pool().device());
        device.attention(query_gate, self, shape, selection, out)
    }
}
