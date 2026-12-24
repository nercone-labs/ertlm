//! Paged key/value caches and the attention over them (see
//! `ertlm_gpu_paged_attention` in `kernels/ertlm_gpu.h`).
//!
//! A cache is a list of pages of [`PagedKV::PAGE`] positions. Pages come
//! from a [`PagePool`]: device memory while the GPU has room above a floor
//! kept for work buffers, pinned host memory after that, which the kernels
//! read across the bus (about a tenth of the speed of device memory, and
//! no copy). A copy of a cache ([`PagedKV::fork`]) shares its pages; a
//! shared page is copied only when one of the caches writes to it.

use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex};

use crate::platform::{DeviceBuffer, ErtlmGpu, GPU, GPUError, PinnedBuffer, Raw};

unsafe extern "C" {
    fn ertlm_gpu_kv_page_bytes(kv_type: c_int, width: c_int) -> usize;
    fn ertlm_gpu_kv_write(
        context: *mut ErtlmGpu,
        kv_type: c_int,
        width: c_int,
        pages: *const u64,
        start: c_int,
        n: c_int,
        keys: *const f32,
        values: *const f32,
    ) -> c_int;
    fn ertlm_gpu_copy_any(
        context: *mut ErtlmGpu,
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
    ) -> c_int;
    fn ertlm_gpu_index_blocks(
        context: *mut ErtlmGpu,
        raw: *const f32,
        raw_from: c_int,
        first_block: c_int,
        count: c_int,
        dim: c_int,
        block: c_int,
        norm: *const f32,
        eps: f32,
        inverse_frequencies: *const f32,
        rope_pairs: c_int,
        rope_offset: c_int,
        interleaved: c_int,
        magnitude: f32,
        pages: *const u64,
    ) -> c_int;
    fn ertlm_gpu_index_select(
        context: *mut ErtlmGpu,
        queries: *const f32,
        n: c_int,
        start: c_int,
        heads: c_int,
        dim: c_int,
        block: c_int,
        top: c_int,
        pages: *const u64,
        selection: *mut c_int,
    ) -> c_int;
    fn ertlm_gpu_paged_attention(
        context: *mut ErtlmGpu,
        query_gate: *const f32,
        kv_type: c_int,
        pages: *const u64,
        n: c_int,
        start: c_int,
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        counts: *const c_int,
        blocks: *const c_int,
        blocks_width: c_int,
        block: c_int,
        out: *mut f32,
    ) -> c_int;
}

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
    fn raw(self) -> c_int {
        match self {
            KVType::F16 => 0,
            KVType::Q8 => 1,
        }
    }

    /// Bytes of one page of a cache of `width` values per position, or
    /// `None` if the type cannot store that width (Q8: a multiple of 32).
    pub fn page_bytes(self, width: usize) -> Option<usize> {
        let width: c_int = c_int::try_from(width).ok()?;
        // SAFETY: a pure function of its arguments.
        let bytes: usize = unsafe { ertlm_gpu_kv_page_bytes(self.raw(), width) };
        (bytes > 0).then_some(bytes)
    }
}

/// Pages of one size for key/value caches, cut from larger chunks.
pub struct PagePool {
    gpu: Arc<GPU>,
    page_bytes: usize,
    /// Device memory left free for other work: pages beyond it are host memory.
    floor: usize,
    state: Mutex<PoolState>,
}

#[derive(Default)]
struct PoolState {
    device_chunks: Vec<DeviceBuffer>,
    host_chunks: Vec<PinnedBuffer>,
    free_device: Vec<usize>,
    free_host: Vec<usize>,
    /// Device memory set aside for the pool (see [`PagePool::set_budget`]).
    budget: usize,
    /// Pages handed out and not yet returned.
    device_used: usize,
    host_used: usize,
}

/// One page of a [`PagePool`], returned to it when dropped. Work queued on
/// the GPU's stream before the drop may still use it: a page given out again
/// is only written by work queued later, on the same stream.
pub struct Page {
    pool: Arc<PagePool>,
    address: usize,
    device: bool,
}

impl PagePool {
    /// Bytes of the chunks pages are cut from (at least one page).
    const CHUNK: usize = 32 << 20;

    /// A pool of pages of `page_bytes` that leaves `floor` bytes of device
    /// memory free.
    pub fn new(gpu: &Arc<GPU>, page_bytes: usize, floor: usize) -> Result<Arc<PagePool>, GPUError> {
        if page_bytes == 0 || !page_bytes.is_multiple_of(256) {
            return Err(GPUError::argument("page pool: page size"));
        }
        Ok(Arc::new(PagePool { gpu: Arc::clone(gpu), page_bytes, floor, state: Mutex::new(PoolState::default()) }))
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// Pages in use in device memory and in host memory.
    pub fn used(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.device_used, state.host_used)
    }

    fn per_chunk(&self) -> usize {
        (PagePool::CHUNK / self.page_bytes).max(1)
    }

    /// Let the pool take `bytes` of device memory whatever the floor: memory
    /// its owner set aside for it, which other work does not count on. The
    /// floor holds back what other work may need at the moment a page is
    /// taken, which in the middle of a pass can be most of it: without a
    /// budget, a cache planned for (Qwen4 35B A3B, 16 GB card, 8320
    /// positions) had 352 of its 396 pages in host memory and the prompt
    /// ran 13% slower than with a larger plan.
    pub fn set_budget(&self, bytes: usize) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).budget = bytes;
    }

    /// A page: device memory if the pool has one free, is within its budget
    /// or the GPU has room for a chunk above the floor, else host memory.
    pub fn page(self: &Arc<PagePool>) -> Result<Page, GPUError> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.free_device.is_empty() {
            let chunk: usize = self.per_chunk() * self.page_bytes;
            let within: bool = (state.device_chunks.len() + 1).saturating_mul(chunk) <= state.budget;
            if (within || self.gpu.available()? >= self.floor.saturating_add(chunk))
                && let Ok(buffer) = self.gpu.alloc_exact(chunk)
            {
                let base: usize = buffer.address();
                state.free_device.extend((0..self.per_chunk()).rev().map(|i| base + i * self.page_bytes));
                state.device_chunks.push(buffer);
            }
        }
        if let Some(address) = state.free_device.pop() {
            state.device_used += 1;
            return Ok(Page { pool: Arc::clone(self), address, device: true });
        }
        if state.free_host.is_empty() {
            let pinned: PinnedBuffer = self.gpu.pinned(self.per_chunk() * self.page_bytes)?;
            let base: usize = pinned.address();
            state.free_host.extend((0..self.per_chunk()).rev().map(|i| base + i * self.page_bytes));
            state.host_chunks.push(pinned);
        }
        let address: usize = state.free_host.pop().expect("a chunk was just added");
        state.host_used += 1;
        Ok(Page { pool: Arc::clone(self), address, device: false })
    }
}

impl Page {
    /// Whether the page is in device memory (else pinned host memory).
    pub fn on_device(&self) -> bool {
        self.device
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        let mut state = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.device {
            state.device_used -= 1;
            state.free_device.push(self.address);
        } else {
            state.host_used -= 1;
            state.free_host.push(self.address);
        }
    }
}

/// The shape of [`PagedKV::attention`].
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub n: usize,
    /// Position of the first new token.
    pub start: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

/// Per token, the blocks of positions an attention reads (see
/// `ertlm_gpu_paged_attention`): `n` counts, then `n` lists of `width`
/// block numbers, in device memory.
pub struct BlockSelection {
    buffer: DeviceBuffer,
    n: usize,
    width: usize,
    block: usize,
    /// Position of the first token: token t lists only blocks below
    /// (start + t + 1) / block, the complete ones before it.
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
        lists: &[i32],
        width: usize,
        block: usize,
        start: usize,
    ) -> Result<BlockSelection, GPUError> {
        let n: usize = counts.len();
        if block == 0 || width == 0 || lists.len() != Raw::product(&[n, width], "selection")? {
            return Err(GPUError::argument("selection: sizes"));
        }
        Raw::sum(&[start, n], "selection")?;
        for (t, count) in counts.iter().enumerate() {
            let list: &[i32] = &lists[t * width..][..width];
            let limit: usize = (start + t + 1) / block;
            if *count > width
                || list[..*count].iter().any(|b| *b < 0 || *b as usize >= limit)
                || list[..*count].windows(2).any(|w| w[0] >= w[1])
            {
                return Err(GPUError::argument("selection: a block out of range or out of order"));
            }
        }
        let mut ints: Vec<i32> = counts.iter().map(|c| Raw::int(*c, "count")).collect::<Result<_, _>>()?;
        ints.extend_from_slice(lists);
        Ok(BlockSelection { buffer: gpu.upload_i32(&ints)?, n, width, block, start })
    }

    /// The counts and the lists (`width` per token, as
    /// [`BlockSelection::upload`] takes them), after everything queued.
    pub fn download(&self) -> Result<(Vec<usize>, Vec<i32>), GPUError> {
        let bytes: Vec<u8> = self.buffer.download()?;
        let ints: Vec<i32> = bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
        let lists_from: usize = self.n;
        let lists_to: usize = Raw::sum(&[self.n, Raw::product(&[self.n, self.width], "selection")?], "selection")?;
        if ints.len() < lists_to {
            return Err(GPUError::argument("selection: buffer too small"));
        }
        let counts: Vec<usize> = ints[..lists_from].iter().map(|c| (*c).max(0) as usize).collect();
        Ok((counts, ints[lists_from..lists_to].to_vec()))
    }

    /// A selection that a kernel of this crate writes into `buffer` (`n`
    /// counts then `n` lists of `width`): the kernel guarantees what
    /// [`BlockSelection::upload`] checks.
    pub(crate) fn from_device(
        buffer: DeviceBuffer,
        n: usize,
        width: usize,
        block: usize,
        start: usize,
    ) -> BlockSelection {
        BlockSelection { buffer, n, width, block, start }
    }
}

/// Rows of a fixed size in pages of a [`PagePool`], `rows` per page, with
/// the table of their addresses that kernels read. Pages may be shared
/// with copies; [`PageList::prepare`] copies a shared page before a write.
struct PageList {
    pool: Arc<PagePool>,
    rows: usize,
    pages: Vec<Arc<Page>>,
    /// The pages' addresses on the GPU; the first `table_valid` are current.
    table: Option<DeviceBuffer>,
    table_valid: usize,
}

impl PageList {
    fn new(pool: &Arc<PagePool>, rows: usize) -> PageList {
        PageList { pool: Arc::clone(pool), rows, pages: Vec::new(), table: None, table_valid: 0 }
    }

    fn fork(&self) -> PageList {
        PageList {
            pool: Arc::clone(&self.pool),
            rows: self.rows,
            pages: self.pages.clone(),
            table: None,
            table_valid: 0,
        }
    }

    /// Keep the pages of the first `rows` rows.
    fn truncate(&mut self, rows: usize) {
        self.pages.truncate(rows.div_ceil(self.rows));
        self.table_valid = self.table_valid.min(self.pages.len());
    }

    /// Make rows `first .. end` writable: add the missing pages and copy the
    /// shared ones; then bring the table up to date.
    fn prepare(&mut self, first: usize, end: usize) -> Result<&DeviceBuffer, GPUError> {
        let gpu: &Arc<GPU> = &self.pool.gpu;
        let from: usize = if first < end { first / self.rows } else { end.div_ceil(self.rows) };
        for i in from..end.div_ceil(self.rows) {
            if i >= self.pages.len() {
                self.pages.push(Arc::new(self.pool.page()?));
            } else if Arc::strong_count(&self.pages[i]) > 1 {
                let page: Page = self.pool.page()?;
                // SAFETY: both pages hold page_bytes bytes, 256-aligned, readable and writable by the GPU.
                Raw::check(unsafe {
                    ertlm_gpu_copy_any(
                        gpu.raw(),
                        page.address as *mut c_void,
                        self.pages[i].address as *const c_void,
                        self.pool.page_bytes,
                    )
                })?;
                self.pages[i] = Arc::new(page);
                self.table_valid = self.table_valid.min(i);
            }
        }
        self.table()
    }

    /// The table, up to date.
    fn table(&mut self) -> Result<&DeviceBuffer, GPUError> {
        let bytes: usize = self.pages.len().max(1) * 8;
        if self.table.as_ref().is_none_or(|t| t.bytes() < bytes) {
            self.table = Some(self.pool.gpu.alloc(bytes.next_power_of_two())?);
            self.table_valid = 0;
        }
        if self.table_valid < self.pages.len() {
            let addresses: Vec<u8> =
                self.pages[self.table_valid..].iter().flat_map(|p| (p.address as u64).to_le_bytes()).collect();
            self.table.as_mut().expect("made above").write_bytes_at(self.table_valid * 8, &addresses)?;
            self.table_valid = self.pages.len();
        }
        Ok(self.table.as_ref().expect("made above"))
    }

    /// Pages in device memory and in host memory.
    fn placement(&self) -> (usize, usize) {
        let device: usize = self.pages.iter().filter(|p| p.on_device()).count();
        (device, self.pages.len() - device)
    }
}

/// One attention layer's keys and values, in pages of a [`PagePool`].
pub struct PagedKV {
    pages: PageList,
    kv_type: KVType,
    width: usize,
    length: usize,
}

impl PagedKV {
    /// Positions per page.
    pub const PAGE: usize = 256;

    /// An empty cache of `width` values per position, whose pages come from
    /// `pool` (whose page size must be `kv_type`'s for `width`).
    pub fn new(pool: &Arc<PagePool>, kv_type: KVType, width: usize) -> Result<PagedKV, GPUError> {
        if kv_type.page_bytes(width) != Some(pool.page_bytes) {
            return Err(GPUError::argument("paged cache: the pool's pages are of another size"));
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
    pub fn truncate(&mut self, len: usize) -> Result<(), GPUError> {
        if len > self.length {
            return Err(GPUError::argument("paged cache: truncation beyond the length"));
        }
        self.pages.truncate(len);
        self.length = len;
        Ok(())
    }

    /// Append `n` rows of keys and values (f32, `width` each).
    pub fn append(&mut self, keys: &DeviceBuffer, values: &DeviceBuffer, n: usize) -> Result<(), GPUError> {
        let gpu: Arc<GPU> = Arc::clone(&self.pages.pool.gpu);
        let new: usize = Raw::product(&[n, self.width], "paged cache")?;
        gpu.check_f32(keys, new, "new keys")?;
        gpu.check_f32(values, new, "new values")?;
        let end: usize = Raw::sum(&[self.length, n], "paged cache")?;
        Raw::int(end, "cache length")?;
        let (kv_type, width, start) =
            (self.kv_type.raw(), Raw::int(self.width, "width")?, Raw::int(self.length, "start")?);
        let table: &DeviceBuffer = self.pages.prepare(self.length, end)?;
        // SAFETY: the table holds the pages of every position below `end`;
        // the inputs hold n rows of width values.
        Raw::check(unsafe {
            ertlm_gpu_kv_write(
                gpu.raw(),
                kv_type,
                width,
                table.address() as *const u64,
                start,
                Raw::int(n, "n")?,
                keys.address() as *const f32,
                values.address() as *const f32,
            )
        })?;
        self.length = end;
        Ok(())
    }

    /// Gated attention of `shape.n` tokens whose keys and values were the
    /// last appended (see `ertlm_gpu_paged_attention`); with a selection,
    /// each token attends only to its blocks and its incomplete one.
    pub fn attention(
        &mut self,
        query_gate: &DeviceBuffer,
        shape: AttentionShape,
        selection: Option<&BlockSelection>,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let s: AttentionShape = shape;
        let gpu: Arc<GPU> = Arc::clone(&self.pages.pool.gpu);
        if s.n == 0
            || s.kv_heads == 0
            || !s.heads.is_multiple_of(s.kv_heads)
            || s.heads == 0
            || s.kv_heads.checked_mul(s.head_dim) != Some(self.width)
            || Raw::sum(&[s.start, s.n], "attention")? != self.length
        {
            return Err(GPUError::argument("attention: shape does not match the cache"));
        }
        gpu.check_f32(query_gate, Raw::product(&[s.n, s.heads, 2, s.head_dim], "attention")?, "query_gate")?;
        gpu.check_f32(out, Raw::product(&[s.n, s.heads, s.head_dim], "attention")?, "attention output")?;
        if let Some(sel) = selection {
            gpu.owns(&sel.buffer, "selection")?;
            if sel.n != s.n || sel.start != s.start {
                return Err(GPUError::argument("attention: selection does not fit"));
            }
        }
        let kv_type: c_int = self.kv_type.raw();
        let table: &DeviceBuffer = self.pages.table()?;
        let (counts, blocks): (*const c_int, *const c_int) = match selection {
            Some(sel) => {
                let base: *const c_int = sel.buffer.address() as *const c_int;
                // SAFETY: the buffer holds n counts then n lists.
                (base, unsafe { base.add(sel.n) })
            }
            None => (std::ptr::null(), std::ptr::null()),
        };
        // SAFETY: sizes checked above; the table covers every position.
        Raw::check(unsafe {
            ertlm_gpu_paged_attention(
                gpu.raw(),
                query_gate.address() as *const f32,
                kv_type,
                table.address() as *const u64,
                Raw::int(s.n, "n")?,
                Raw::int(s.start, "start")?,
                Raw::int(s.heads, "heads")?,
                Raw::int(s.kv_heads, "kv_heads")?,
                Raw::int(s.head_dim, "head_dim")?,
                counts,
                blocks,
                Raw::int(selection.map_or(0, |sel| sel.width), "selection width")?,
                Raw::int(selection.map_or(0, |sel| sel.block), "selection block")?,
                out.address() as *mut f32,
            )
        })
    }
}

/// The rotation of [`PagedIndexer`]'s block keys (as `ertlm_gpu_heads`'s).
pub struct IndexRope<'a> {
    pub inverse_frequencies: &'a DeviceBuffer,
    pub pairs: usize,
    pub offset: usize,
    pub interleaved: bool,
    /// How much the rotation scales the rotated values (positive).
    pub magnitude: f32,
}

/// Block-sparse attention's indexer keys of one layer: the key of every
/// complete block of `block` positions, in pages, and the raw keys of the
/// recent positions, from the block where the last [`PagedIndexer::append`]
/// started or the block of the position `retained` before it, whichever is
/// earlier (what a truncation back into those appends needs: one token's
/// guesses are appended one by one, then taken back together).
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

    /// The bytes of a page of keys of `dim` values.
    pub fn page_bytes(dim: usize) -> usize {
        PagedIndexer::PAGE * dim * 4
    }

    pub fn new(pool: &Arc<PagePool>, dim: usize, block: usize) -> Result<PagedIndexer, GPUError> {
        if block == 0 || dim == 0 || dim > 1024 || pool.page_bytes != PagedIndexer::page_bytes(dim) {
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

    /// Positions per complete index block.
    pub fn block(&self) -> usize {
        self.block
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// A copy that shares the block keys until either writes to them.
    pub fn fork(&self) -> Result<PagedIndexer, GPUError> {
        let raw: Option<DeviceBuffer> = match &self.raw {
            Some(r) => {
                let mut copy: DeviceBuffer = self.pages.pool.gpu.alloc(r.bytes())?;
                copy.copy_bytes_from(r, r.bytes())?;
                Some(copy)
            }
            None => None,
        };
        Ok(PagedIndexer {
            pages: self.pages.fork(),
            dim: self.dim,
            block: self.block,
            retained: self.retained,
            raw,
            raw_from: self.raw_from,
            length: self.length,
        })
    }

    /// Keep the first `len` positions: at least the first position of the
    /// block where the last append started, or of the block of the
    /// position `retained` before it (see [`PagedIndexer::with_retained`]),
    /// as far back as positions were appended.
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
        rope: IndexRope<'_>,
    ) -> Result<(), GPUError> {
        let gpu: Arc<GPU> = Arc::clone(&self.pages.pool.gpu);
        let (dim, block) = (self.dim, self.block);
        gpu.check_f32(raw_keys, Raw::product(&[n, dim], "indexer")?, "raw keys")?;
        gpu.check_f32(norm, dim, "key norm")?;
        gpu.check_f32(rope.inverse_frequencies, rope.pairs, "rope table")?;
        if Raw::sum(&[Raw::product(&[2, rope.pairs], "rope")?, rope.offset], "rope")? > dim {
            return Err(GPUError::argument("indexer: rope beyond the key"));
        }
        if !(rope.magnitude > 0.0 && rope.magnitude.is_finite()) {
            return Err(GPUError::argument("indexer: rope magnitude must be positive"));
        }
        let end: usize = Raw::sum(&[self.length, n], "indexer")?;
        Raw::int(end, "indexer length")?;
        // The raw keys from the block where this append starts, or of the
        // position `retained` before it, as far back as they are held.
        let from: usize = (self.length.saturating_sub(self.retained) / block * block).max(self.raw_from);
        let mut raw: DeviceBuffer = gpu.alloc(((end - from) * dim * 4).max(4))?;
        if self.length > from {
            let old: &DeviceBuffer =
                self.raw.as_ref().ok_or_else(|| GPUError::argument("indexer: raw keys missing"))?;
            raw.copy_f32(0, old, (from - self.raw_from) * dim, (self.length - from) * dim)?;
        }
        raw.copy_f32((self.length - from) * dim, raw_keys, 0, n * dim)?;
        let (first, last) = (self.length / block, end / block);
        let table: &DeviceBuffer = self.pages.prepare(first, last)?;
        // SAFETY: `raw` holds the rows of positions from .. end, the table
        // the pages of every block below `last`; sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_index_blocks(
                gpu.raw(),
                raw.address() as *const f32,
                Raw::int(from, "raw start")?,
                Raw::int(first, "first block")?,
                Raw::int(last - first, "blocks")?,
                Raw::int(dim, "dim")?,
                Raw::int(block, "block")?,
                norm.address() as *const f32,
                eps,
                rope.inverse_frequencies.address() as *const f32,
                Raw::int(rope.pairs, "rope pairs")?,
                Raw::int(rope.offset, "rope offset")?,
                rope.interleaved as c_int,
                rope.magnitude,
                table.address() as *const u64,
            )
        })?;
        self.raw = Some(raw);
        self.raw_from = from;
        self.length = end;
        Ok(())
    }

    /// The blocks the last `n` positions attend to (see
    /// `ertlm_gpu_index_select`): `queries` holds `n` rows of `heads * dim`.
    pub fn select(
        &mut self,
        queries: &DeviceBuffer,
        n: usize,
        heads: usize,
        top: usize,
    ) -> Result<BlockSelection, GPUError> {
        let gpu: Arc<GPU> = Arc::clone(&self.pages.pool.gpu);
        if n == 0 || n > self.length || top == 0 {
            return Err(GPUError::argument("indexer: selection sizes"));
        }
        gpu.check_f32(queries, Raw::product(&[n, heads, self.dim], "indexer")?, "indexer queries")?;
        let start: usize = self.length - n;
        let buffer: DeviceBuffer = gpu.alloc(Raw::product(&[n, Raw::sum(&[top, 1], "selection")?, 4], "selection")?)?;
        let (dim, block) = (self.dim, self.block);
        let table: &DeviceBuffer = self.pages.table()?;
        // SAFETY: the table holds every complete block's key; the selection
        // buffer n counts and n lists of `top`.
        Raw::check(unsafe {
            ertlm_gpu_index_select(
                gpu.raw(),
                queries.address() as *const f32,
                Raw::int(n, "n")?,
                Raw::int(start, "start")?,
                Raw::int(heads, "heads")?,
                Raw::int(dim, "dim")?,
                Raw::int(block, "block")?,
                Raw::int(top, "top")?,
                table.address() as *const u64,
                buffer.address() as *mut c_int,
            )
        })?;
        Ok(BlockSelection::from_device(buffer, n, top, block, start))
    }
}
