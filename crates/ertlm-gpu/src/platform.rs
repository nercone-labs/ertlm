use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The C interface of `kernels/ertlm_gpu.h`.
pub(crate) struct Raw;

#[repr(C)]
pub(crate) struct ErtlmGpu {
    _private: [u8; 0],
}

#[repr(C)]
struct PinnedTransfer {
    device: *mut c_void,
    pinned: *const c_void,
    bytes: usize,
}

#[cfg(unix)]
unsafe extern "C" {
    fn getpagesize() -> c_int;
}

unsafe extern "C" {
    fn ertlm_gpu_error_string(code: c_int) -> *const c_char;
    fn ertlm_gpu_platform() -> *const c_char;
    fn ertlm_gpu_device_count(count: *mut c_int) -> c_int;
    fn ertlm_gpu_device_name(device: c_int, name: *mut c_char, length: usize) -> c_int;
    fn ertlm_gpu_create(device: c_int, context: *mut *mut ErtlmGpu) -> c_int;
    fn ertlm_gpu_destroy(context: *mut ErtlmGpu);
    fn ertlm_gpu_memory(context: *mut ErtlmGpu, free: *mut usize, total: *mut usize) -> c_int;
    fn ertlm_gpu_alloc(context: *mut ErtlmGpu, bytes: usize, pointer: *mut *mut c_void) -> c_int;
    fn ertlm_gpu_free(context: *mut ErtlmGpu, pointer: *mut c_void) -> c_int;
    fn ertlm_gpu_upload(context: *mut ErtlmGpu, device: *mut c_void, host: *const c_void, bytes: usize) -> c_int;
    fn ertlm_gpu_download(context: *mut ErtlmGpu, host: *mut c_void, device: *const c_void, bytes: usize) -> c_int;
    fn ertlm_gpu_copy(context: *mut ErtlmGpu, destination: *mut c_void, source: *const c_void, bytes: usize) -> c_int;
    fn ertlm_gpu_zero(context: *mut ErtlmGpu, device: *mut c_void, bytes: usize) -> c_int;
    fn ertlm_gpu_synchronize(context: *mut ErtlmGpu) -> c_int;
    fn ertlm_gpu_release_pool(context: *mut ErtlmGpu) -> c_int;
    fn ertlm_gpu_supports_type(element_type: c_int) -> c_int;
    fn ertlm_gpu_type_layout(element_type: c_int, elements: *mut c_int, bytes: *mut c_int) -> c_int;
    fn ertlm_gpu_dequantize(
        context: *mut ErtlmGpu,
        element_type: c_int,
        weights: *const c_void,
        blocks: usize,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_greedy(
        context: *mut ErtlmGpu,
        logits: *const f32,
        rows: c_int,
        columns: c_int,
        groups: c_int,
        partial: *mut c_void,
        ids: *mut u32,
    ) -> c_int;
    fn ertlm_gpu_matmul(
        context: *mut ErtlmGpu,
        element_type: c_int,
        weights: *const c_void,
        rows: c_int,
        columns: c_int,
        row_bytes: usize,
        x: *const f32,
        n: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_q8_tiles(
        context: *mut ErtlmGpu,
        count: c_int,
        weights: *const *const c_void,
        rows: *const c_int,
        out: *const *mut f32,
        columns: c_int,
        x: *const f32,
        n: c_int,
    ) -> c_int;
    fn ertlm_gpu_split_matmul(
        context: *mut ErtlmGpu,
        element_type: c_int,
        front: *const c_void,
        first: c_int,
        back: *const c_void,
        rows: c_int,
        columns: c_int,
        row_bytes: usize,
        x: *const f32,
        n: c_int,
        out: *mut f32,
        scales: *const f32,
        save_scales: *mut f32,
        done: *mut c_int,
    ) -> c_int;
    fn ertlm_gpu_matmuls(
        context: *mut ErtlmGpu,
        element_type: c_int,
        count: c_int,
        weights: *const *const c_void,
        rows: *const c_int,
        out: *const *mut f32,
        columns: c_int,
        row_bytes: usize,
        x: *const f32,
        n: c_int,
    ) -> c_int;
    fn ertlm_gpu_rms_norm(
        context: *mut ErtlmGpu,
        x: *const f32,
        weight: *const f32,
        eps: f32,
        rows: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_group_rms_norm(
        context: *mut ErtlmGpu,
        x: *const f32,
        weight: *const f32,
        eps: f32,
        rows: c_int,
        width: c_int,
        groups: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_add(context: *mut ErtlmGpu, x: *mut f32, y: *const f32, length: usize) -> c_int;
    fn ertlm_gpu_activate(context: *mut ErtlmGpu, x: *mut f32, length: usize, scale: f32, f: c_int) -> c_int;
    fn ertlm_gpu_scale_rows(context: *mut ErtlmGpu, x: *mut f32, s: *const f32, rows: usize, width: usize) -> c_int;
    fn ertlm_gpu_hyper_mix(
        context: *mut ErtlmGpu,
        normed: *const f32,
        gate: *const f32,
        n: c_int,
        streams: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_hyper_combine(
        context: *mut ErtlmGpu,
        residual: *mut f32,
        block: *const f32,
        weights: *const f32,
        n: c_int,
        streams: c_int,
        width: c_int,
    ) -> c_int;
    fn ertlm_gpu_hyper_down_q8(
        context: *mut ErtlmGpu,
        x: *const f32,
        n: c_int,
        columns: c_int,
        row_bytes: usize,
        down: *const c_void,
        rank: c_int,
        low: *mut f32,
        inject: *const c_void,
        streams: c_int,
        weights: *mut f32,
        done: *mut c_int,
    ) -> c_int;
    fn ertlm_gpu_hyper_up_mix(
        context: *mut ErtlmGpu,
        element_type: c_int,
        up: *const c_void,
        width: c_int,
        columns: c_int,
        row_bytes: usize,
        x: *const f32,
        n: c_int,
        streams: c_int,
        normed: *const f32,
        out: *mut f32,
        done: *mut c_int,
    ) -> c_int;
    fn ertlm_gpu_hyper_combine_norm(
        context: *mut ErtlmGpu,
        residual: *mut f32,
        block: *const f32,
        weights: *const f32,
        n: c_int,
        streams: c_int,
        width: c_int,
        norm: *const f32,
        eps: f32,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_ngram_mix(
        context: *mut ErtlmGpu,
        n: c_int,
        streams: c_int,
        width: c_int,
        taps: c_int,
        dilation: c_int,
        eps: f32,
        key: *const f32,
        value: *const f32,
        key_norm: *const f32,
        query_norm: *const f32,
        conv_norm: *const f32,
        conv: *const f32,
        history: *mut f32,
        gated: *mut f32,
        inputs: *mut f32,
        hidden: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_gather_rows(
        context: *mut ErtlmGpu,
        x: *const f32,
        rows: *const c_int,
        count: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_scatter_rows(
        context: *mut ErtlmGpu,
        y: *const f32,
        rows: *const c_int,
        count: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_moe_combine(
        context: *mut ErtlmGpu,
        slots: *const f32,
        weights: *const f32,
        shared: c_int,
        host: c_int,
        n: c_int,
        k: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_moe_combine_rows(
        context: *mut ErtlmGpu,
        slots: *const f32,
        weights: *const f32,
        shared: c_int,
        n: c_int,
        k: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_swiglu(context: *mut ErtlmGpu, gate: *mut f32, up: *const f32, length: usize, limit: f32) -> c_int;
    fn ertlm_gpu_host_register(context: *mut ErtlmGpu, pointer: *mut c_void, bytes: usize) -> c_int;
    fn ertlm_gpu_host_unregister(context: *mut ErtlmGpu, pointer: *mut c_void) -> c_int;
    fn ertlm_gpu_synchronize_copies(context: *mut ErtlmGpu) -> c_int;
    fn ertlm_gpu_host_alloc(context: *mut ErtlmGpu, bytes: usize, pointer: *mut *mut c_void) -> c_int;
    fn ertlm_gpu_host_free(context: *mut ErtlmGpu, pointer: *mut c_void);
    fn ertlm_gpu_copy_pinned_batch(
        context: *mut ErtlmGpu,
        transfers: *const PinnedTransfer,
        count: usize,
        after: *mut c_void,
        done: *mut c_void,
    ) -> c_int;
    fn ertlm_gpu_wait_event(context: *mut ErtlmGpu, event: *mut c_void) -> c_int;
    fn ertlm_gpu_event_synchronize(context: *mut ErtlmGpu, event: *mut c_void) -> c_int;
    fn ertlm_gpu_event_create(context: *mut ErtlmGpu, event: *mut *mut c_void) -> c_int;
    fn ertlm_gpu_event_destroy(context: *mut ErtlmGpu, event: *mut c_void);
    fn ertlm_gpu_event_record(context: *mut ErtlmGpu, event: *mut c_void) -> c_int;
    fn ertlm_gpu_event_record_behind(context: *mut ErtlmGpu, event: *mut c_void) -> c_int;
    fn ertlm_gpu_event_query(context: *mut ErtlmGpu, event: *mut c_void, done: *mut c_int) -> c_int;
    fn ertlm_gpu_upload_behind(
        context: *mut ErtlmGpu,
        device: *mut c_void,
        host: *const c_void,
        bytes: usize,
        after: *mut c_void,
        done: *mut c_void,
    ) -> c_int;
    fn ertlm_gpu_matrix_cores(context: *mut ErtlmGpu, available: *mut c_int) -> c_int;
    fn ertlm_gpu_tiled_experts(
        context: *mut ErtlmGpu,
        gate_type: c_int,
        down_type: c_int,
        available: *mut c_int,
    ) -> c_int;
    fn ertlm_gpu_moe_experts_tiled(
        context: *mut ErtlmGpu,
        gate_type: c_int,
        down_type: c_int,
        experts: *const u64,
        expert_count: c_int,
        tiles: *const c_int,
        tile_count: c_int,
        live: *const c_int,
        rows: *const c_int,
        targets: *const c_int,
        x: *const f32,
        x_rows: c_int,
        hidden: c_int,
        ff: c_int,
        gate_row_bytes: usize,
        down_row_bytes: usize,
        limit: f32,
        scratch: *mut f32,
        scratch_rows: c_int,
        out: *mut f32,
        out_rows: c_int,
    ) -> c_int;
    fn ertlm_gpu_moe_route(
        context: *mut ErtlmGpu,
        logits: *const f32,
        n: c_int,
        experts: c_int,
        top_k: c_int,
        gating: c_int,
        normalize: c_int,
        epsilon: f32,
        has_epsilon: c_int,
        scale: f32,
        bias: *const f32,
        shared_logits: *const f32,
        shared: c_int,
        ids: *mut c_int,
        weights: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_expert_lists(
        context: *mut ErtlmGpu,
        ids: *const c_int,
        n: c_int,
        k: c_int,
        experts: c_int,
        max_tiles: c_int,
        rows: *mut c_int,
        targets: *mut c_int,
        tiles: *mut c_int,
        live: *mut c_int,
    ) -> c_int;
    fn ertlm_gpu_expert_lists_max(items: c_int, experts: c_int) -> c_int;
    fn ertlm_gpu_download_many(
        context: *mut ErtlmGpu,
        count: c_int,
        hosts: *const *mut c_void,
        devices: *const *const c_void,
        bytes: *const usize,
    ) -> c_int;
    fn ertlm_gpu_moe_experts(
        context: *mut ErtlmGpu,
        gate_type: c_int,
        down_type: c_int,
        jobs: *const ExpertJobRaw,
        count: c_int,
        max_count: c_int,
        x: *const f32,
        hidden: c_int,
        ff: c_int,
        gate_row_bytes: usize,
        down_row_bytes: usize,
        limit: f32,
        scratch: *mut f32,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_stream_mix(
        context: *mut ErtlmGpu,
        x: *const f32,
        w: *const f32,
        n: c_int,
        streams: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_stream_post(
        context: *mut ErtlmGpu,
        block: *const f32,
        x: *const f32,
        post: *const f32,
        comb: *const f32,
        n: c_int,
        streams: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    fn ertlm_gpu_copy_columns(
        context: *mut ErtlmGpu,
        src: *const f32,
        src_row: usize,
        src_at: usize,
        dst: *mut f32,
        dst_row: usize,
        dst_at: usize,
        n: c_int,
        width: c_int,
    ) -> c_int;
    fn ertlm_gpu_heads(
        context: *mut ErtlmGpu,
        x: *mut f32,
        n: c_int,
        heads: c_int,
        row: c_int,
        stride: c_int,
        offset: c_int,
        width: c_int,
        norm: c_int,
        weight: *const f32,
        eps: f32,
        inverse_frequencies: *const f32,
        rope_pairs: c_int,
        rope_offset: c_int,
        interleaved: c_int,
        magnitude: f32,
        inverse: c_int,
        start: c_int,
    ) -> c_int;
    fn ertlm_gpu_delta_net_checkpoint(
        context: *mut ErtlmGpu,
        n: c_int,
        key_heads: c_int,
        value_heads: c_int,
        key_dim: c_int,
        value_dim: c_int,
        conv_kernel: c_int,
        eps: f32,
        gate: c_int,
        qkv: *const f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        conv: *const f32,
        a: *const f32,
        dt_bias: *const f32,
        norm: *const f32,
        history: *mut f32,
        state: *mut f32,
        scratch: *mut f32,
        out: *mut f32,
        first_history: *mut f32,
        first_state: *mut f32,
    ) -> c_int;
}

/// A failure reported by the GPU platform or by the kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GPUError {
    pub code: i32,
    pub message: String,
}

/// One GPU and a stream on it. Operations are queued on the stream in the
/// order they are called; reading results back waits for them.
pub struct GPU {
    raw: *mut ErtlmGpu,
    device: usize,
    name: String,
    /// Freed temporaries kept for reuse (see [`BufferPool`]).
    pool: Mutex<BufferPool>,
    /// Memory of long-lived buffers (see [`Arena`]).
    arena: Mutex<Arena>,
    /// The page ranges pinned with the platform for [`GPU::register`], none
    /// overlapping another (see [`PinnedRange`]).
    registered: Mutex<Vec<PinnedRange>>,
    /// Called with the bytes missing when an allocation does not fit, to
    /// free memory its user can give up (see [`GPU::set_reclaim`]).
    reclaim: Mutex<Option<Reclaim>>,
}

/// See [`GPU::set_reclaim`].
pub type Reclaim = Box<dyn Fn(usize) + Send + Sync>;

/// Pages pinned with the platform, and how many registrations use them.
/// Registrations may share pages (matrices that share a page at their ends
/// each pin it), but the platform must not pin one page twice: HIP reported
/// success for a range sharing pages with one pinned already, then unpinned
/// the shared pages with the first, after which copies from the second
/// failed. So a registration pins only the pages no other one has, and
/// pages are unpinned when their last registration is dropped.
struct PinnedRange {
    start: usize,
    end: usize,
    users: usize,
}

/// Long-lived buffers (weights) cut from large allocations, which are freed
/// with the context: the platform's allocator rounds each allocation of a
/// megabyte or more up to whole 2 MB pages (measured with ROCm 7.2), which
/// for thousands of weight matrices of about 1.1 MB wastes almost half.
#[derive(Default)]
struct Arena {
    chunks: Vec<usize>,
    /// Unused tails (first free address, bytes left). A projection too
    /// large for one tail must not strand it for all later projections.
    tails: Vec<(usize, usize)>,
}

impl Arena {
    /// Bytes of one chunk.
    const CHUNK: usize = 256 << 20;
    /// Alignment of every buffer (the kernels' vector reads need 32 bytes).
    const ALIGN: usize = 256;

    fn size(bytes: usize) -> Result<usize, GPUError> {
        bytes
            .max(1)
            .checked_next_multiple_of(Self::ALIGN)
            .ok_or_else(|| GPUError::argument("alloc_persistent: size overflows"))
    }

    /// Leave the larger spans available for the next big matrix.
    fn take(&mut self, size: usize) -> Option<usize> {
        debug_assert!(size > 0 && size.is_multiple_of(Self::ALIGN));
        let (i, &(start, left)) =
            self.tails.iter().enumerate().filter(|(_, (_, left))| *left >= size).min_by_key(|(_, (_, left))| *left)?;
        if size == left {
            self.tails.swap_remove(i);
        } else {
            self.tails[i] = (start + size, left - size);
        }
        Some(start)
    }
}

/// Device memory of dropped temporaries, by size class, reused without
/// asking the platform's allocator again.
///
/// Every operation of a [`GPU`] runs on its one stream, in the order queued,
/// so memory dropped after queuing work that uses it can be given to work
/// queued later, as the platform's stream-ordered allocator does; this pool
/// only saves the calls into it, which cost several microseconds each and
/// add up over the hundreds of temporaries of one token.
#[derive(Default)]
struct BufferPool {
    free: HashMap<usize, Vec<usize>>,
    /// Bytes held in `free`.
    cached: usize,
}

impl BufferPool {
    /// Temporaries larger than this are allocated and freed each time.
    const LARGEST: usize = 2 << 30;
    /// The most bytes the pool holds; buffers dropped beyond it are freed.
    /// Freeing waits for the whole device (the side stream's copies too), so
    /// the pool keeps everything: what it holds is the largest set of
    /// temporaries one pass needed, which the next pass needs again; an
    /// allocation that finds no memory empties the pool first (GPU::alloc).
    const LIMIT: usize = usize::MAX;
    /// Above this size, classes are multiples of [`BufferPool::STEP`]
    /// instead of powers of two (which would waste up to half).
    const POWERS: usize = 64 << 20;
    const STEP: usize = 32 << 20;

    /// The size class of `bytes`: the next power of two (at least 256), or
    /// above [`BufferPool::POWERS`] the next multiple of [`BufferPool::STEP`].
    fn class(bytes: usize) -> Option<usize> {
        let class: usize = if bytes > BufferPool::POWERS {
            bytes.checked_next_multiple_of(BufferPool::STEP)?
        } else {
            bytes.max(256).checked_next_power_of_two()?
        };
        (class <= BufferPool::LARGEST).then_some(class)
    }
}

// SAFETY: the context is a device number and a stream; HIP and CUDA allow
// queuing work on one stream from any thread, and the context is only freed
// by Drop, when no other reference exists.
unsafe impl Send for GPU {}
// SAFETY: as above; no method mutates the context itself.
unsafe impl Sync for GPU {}

/// Memory on a GPU, freed when dropped.
pub struct DeviceBuffer {
    gpu: Arc<GPU>,
    pointer: *mut c_void,
    bytes: usize,
    /// The size class the memory came from, if it goes back to the pool.
    class: Option<usize>,
    /// A copy alongside the main stream was queued into it (see
    /// [`GPU::upload_behind`]). Such a copy is not in the main stream's
    /// order, the order that lets dropped memory be given to later work at
    /// once: when the buffer is dropped, the main stream is made to wait
    /// for those copies before the work queued after.
    behind: AtomicBool,
}

// SAFETY: the buffer is plain device memory, owned exclusively; access goes
// through &/&mut like any owned value.
unsafe impl Send for DeviceBuffer {}
// SAFETY: as above.
unsafe impl Sync for DeviceBuffer {}

/// Where the heads of a [`GPU::heads`] buffer are (see `ertlm_gpu_heads`).
#[derive(Clone, Copy, Debug)]
pub struct HeadsLayout {
    pub n: usize,
    pub heads: usize,
    pub row: usize,
    pub stride: usize,
    pub offset: usize,
    pub width: usize,
}

/// The norm of [`GPU::heads`].
pub enum HeadsNorm<'a> {
    None,
    Plain(f32),
    Weighted(&'a DeviceBuffer, f32),
}

/// The rotation of [`GPU::heads`].
pub struct HeadsRope<'a> {
    pub inverse_frequencies: &'a DeviceBuffer,
    pub pairs: usize,
    pub offset: usize,
    pub interleaved: bool,
    /// How much the rotation scales the rotated values (positive).
    pub magnitude: f32,
    pub inverse: bool,
    pub start: usize,
}

/// The sizes of [`GPU::ngram_mix`].
#[derive(Clone, Copy, Debug)]
pub struct NgramArguments {
    pub n: usize,
    pub streams: usize,
    pub width: usize,
    pub taps: usize,
    pub dilation: usize,
    pub eps: f32,
}

/// A point in a GPU's work: recorded after the work queued so far, it
/// completes once that work has run.
pub struct GPUEvent {
    gpu: Arc<GPU>,
    raw: *mut c_void,
}

// SAFETY: an event handle may be recorded, queried and waited on from any
// thread; it is destroyed once, by Drop.
unsafe impl Send for GPUEvent {}
// SAFETY: as above.
unsafe impl Sync for GPUEvent {}

/// Page-locked host memory of a GPU's context, which the GPU copies from
/// at full speed.
pub struct PinnedBuffer {
    gpu: Arc<GPU>,
    pointer: *mut u8,
    bytes: usize,
    /// A copy alongside the main stream was queued from it (see
    /// [`GPU::copy_behind`]): dropping it waits for those copies first.
    behind: AtomicBool,
}

/// Host data for a copy on the side stream.
pub enum PinnedSource<'a> {
    Registered(&'a Registration, &'a [u8]),
    Buffer(&'a PinnedBuffer, usize, usize),
}

// SAFETY: plain host memory owned by this value.
unsafe impl Send for PinnedBuffer {}
// SAFETY: as above; access goes through & and &mut.
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    /// The host address, which the GPU can read and write too.
    pub(crate) fn address(&self) -> usize {
        self.pointer as usize
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// The memory, to fill. The caller makes sure no copy from it is still
    /// running (see [`GPU::copy_behind`]).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the allocation holds `bytes` bytes and is owned by self.
        unsafe { std::slice::from_raw_parts_mut(self.pointer, self.bytes) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if *self.behind.get_mut() {
            // The copies that read it finish first.
            // SAFETY: the context is live; an error cannot be reported here.
            let _ = unsafe { ertlm_gpu_synchronize_copies(self.gpu.raw) };
        }
        // SAFETY: allocated by ertlm_gpu_host_alloc on this context, freed once.
        unsafe { ertlm_gpu_host_free(self.gpu.raw, self.pointer.cast()) };
    }
}

/// Host memory that a GPU's context has pinned in place (see
/// [`GPU::register`]); unpinned when dropped, after the copies from it.
pub struct Registration {
    gpu: Arc<GPU>,
    pointer: *mut c_void,
    bytes: usize,
    /// The pinned ranges it uses, in address order (see [`PinnedRange`]).
    ranges: Vec<(usize, usize)>,
}

// SAFETY: a handle to a registration, released once by Drop.
unsafe impl Send for Registration {}
// SAFETY: as above; it is never mutated.
unsafe impl Sync for Registration {}

impl Registration {
    /// Whether `data` lies inside the pinned memory.
    pub fn holds(&self, data: &[u8]) -> bool {
        let (start, end) = (self.pointer as usize, self.pointer as usize + self.bytes);
        let (first, last) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        start <= first && last <= end
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        // The copies from it finish first, whether or not its pages stay
        // pinned for another registration (the caller may unmap them next).
        // SAFETY: the context is live; an error cannot be reported here.
        let _ = unsafe { ertlm_gpu_synchronize_copies(self.gpu.raw) };
        let mut registered = self.gpu.registered.lock().unwrap_or_else(|e| e.into_inner());
        for (start, _) in &self.ranges {
            let Some(i) = registered.iter().position(|r| r.start == *start) else { continue };
            registered[i].users -= 1;
            if registered[i].users == 0 {
                registered.swap_remove(i);
                // SAFETY: pinned by ertlm_gpu_host_register on this context,
                // unpinned once, by its last user; an error cannot be
                // reported here.
                let _ = unsafe { ertlm_gpu_host_unregister(self.gpu.raw, *start as *mut c_void) };
            }
        }
    }
}

impl GPUEvent {
    /// Make the GPU's main stream wait for this event before the work queued after.
    pub fn wait_on_gpu(&self) -> Result<(), GPUError> {
        // SAFETY: the event belongs to this live context.
        Raw::check(unsafe { ertlm_gpu_wait_event(self.gpu.raw, self.raw) })
    }

    /// Wait on the host for the work before this event.
    pub fn synchronize(&self) -> Result<(), GPUError> {
        // SAFETY: the event belongs to this live context.
        Raw::check(unsafe { ertlm_gpu_event_synchronize(self.gpu.raw, self.raw) })
    }

    /// Whether the work before the event has run (an event never recorded counts as done).
    pub fn done(&self) -> Result<bool, GPUError> {
        let mut done: c_int = 0;
        // SAFETY: the event belongs to this live context.
        Raw::check(unsafe { ertlm_gpu_event_query(self.gpu.raw, self.raw, &mut done) })?;
        Ok(done != 0)
    }
}

impl Drop for GPUEvent {
    fn drop(&mut self) {
        // SAFETY: created by ertlm_gpu_event_create on this context, destroyed once.
        unsafe { ertlm_gpu_event_destroy(self.gpu.raw, self.raw) };
    }
}

/// `ErtlmGpuExpertJob` of the C interface.
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertJobRaw {
    gate: u64,
    up: u64,
    down: u64,
    count: i32,
    rows: [i32; GPU::EXPERT_TOKENS],
    targets: [i32; GPU::EXPERT_TOKENS],
    reserved: i32,
}

/// The sizes and element types shared by the experts of [`GPU::moe_experts`]:
/// gate and up are `ff` rows of `hidden` values, down `hidden` rows of `ff`.
#[derive(Clone, Copy, Debug)]
pub struct ExpertShape {
    pub hidden: usize,
    pub ff: usize,
    pub gate_type: u32,
    pub down_type: u32,
}

/// One routed expert applied to some tokens (see [`GPU::moe_experts`]):
/// token `i` reads input row `rows[i]` and writes output row `targets[i]`.
/// Its matrices may share a buffer. Q8_0 starts at a multiple of two
/// bytes, F16/BF16/F32 at a multiple of 16. Each row has whole groups
/// of eight values.
pub struct ExpertJob<'a> {
    pub gate: &'a DeviceBuffer,
    pub up: &'a DeviceBuffer,
    pub down: &'a DeviceBuffer,
    /// Where each matrix starts in its buffer, in bytes.
    pub offsets: [usize; 3],
    pub rows: &'a [usize],
    pub targets: &'a [usize],
}

/// An expert's three matrices on the GPU (see [`GPU::moe_experts_listed`]),
/// which may share a buffer. Offsets are in bytes, aligned as for [`ExpertJob`].
#[derive(Clone, Copy)]
pub struct ExpertWeights<'a> {
    pub gate: &'a DeviceBuffer,
    pub up: &'a DeviceBuffer,
    pub down: &'a DeviceBuffer,
    pub offsets: [usize; 3],
}

/// Compute shape and alignment once per group. Both the scalar and tiled
/// kernels need whole blocks and groups of eight elements.
struct ExpertLayout {
    gate_row: usize,
    down_row: usize,
    bytes: [usize; 3],
    alignment: [usize; 3],
}

impl ExpertLayout {
    fn new(shape: ExpertShape) -> Result<Self, GPUError> {
        let row = |ty, columns: usize| -> Result<_, GPUError> {
            let (elements, bytes) = GPU::type_layout(ty)?;
            if columns == 0 || !columns.is_multiple_of(8) || !columns.is_multiple_of(elements) {
                return Err(GPUError::argument("expert: expected whole blocks and groups of eight"));
            }
            let alignment = match (elements, bytes) {
                (1, _) => 16,  // float4 or uint4
                (32, 34) => 2, // Q8_0
                _ => 1,
            };
            Ok((Raw::product(&[columns / elements, bytes], "expert stride")?, alignment))
        };
        let (gate_row, gate_align) = row(shape.gate_type, shape.hidden)?;
        let (down_row, down_align) = row(shape.down_type, shape.ff)?;
        let gate = Raw::product(&[shape.ff, gate_row], "expert")?;
        let down = Raw::product(&[shape.hidden, down_row], "expert")?;
        Ok(Self { gate_row, down_row, bytes: [gate, gate, down], alignment: [gate_align, gate_align, down_align] })
    }

    fn pointers(&self, gpu: &GPU, e: &ExpertWeights<'_>) -> Result<[u64; 3], GPUError> {
        let mut ptrs = [0; 3];
        for (i, m) in [e.gate, e.up, e.down].into_iter().enumerate() {
            gpu.owns(m, "expert weights")?;
            let offset = e.offsets[i];
            if Raw::sum(&[offset, self.bytes[i]], "expert")? > m.bytes {
                return Err(GPUError::argument("an expert matrix is too small"));
            }
            let address = Raw::sum(&[m.pointer as usize, offset], "expert address")?;
            if !address.is_multiple_of(self.alignment[i]) {
                return Err(GPUError::argument("misaligned expert matrix"));
            }
            ptrs[i] = address as u64;
        }
        Ok(ptrs)
    }
}

impl<'a> ExpertJob<'a> {
    fn weights(&self) -> ExpertWeights<'a> {
        ExpertWeights { gate: self.gate, up: self.up, down: self.down, offsets: self.offsets }
    }
}

/// The gating of a router's logits (see [`ExpertRouting`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertGating {
    /// A softmax over every expert.
    Softmax,
    /// A sigmoid of each logit.
    Sigmoid,
    /// `sqrt(softplus(logit))`.
    SqrtSoftplus,
}

/// How [`GPU::moe_route`] chooses and weighs a token's experts: the
/// `top_k` best of `experts` by gated score plus `bias` (ties to the lower
/// expert, NaN last), weighted by their scores, divided by their sum with
/// `normalize` (plus `normalize_epsilon`, or at least 2^-14 without it) and
/// times `scale`.
pub struct ExpertRouting<'a> {
    pub experts: usize,
    pub top_k: usize,
    pub gating: ExpertGating,
    pub normalize: bool,
    pub normalize_epsilon: Option<f32>,
    pub scale: f32,
    /// `experts` values, or none.
    pub bias: Option<&'a DeviceBuffer>,
}

/// Routes made on the GPU by [`GPU::moe_route`]: per token `top_k` experts
/// and their weights, best first.
pub struct DeviceRoutes {
    ids: DeviceBuffer,
    weights: DeviceBuffer,
    n: usize,
    top_k: usize,
    experts: usize,
}

impl DeviceRoutes {
    /// The weights: n rows of top_k, then a shared expert's n if asked for
    /// (the layout of [`GPU::moe_combine`]).
    pub fn weights(&self) -> &DeviceBuffer {
        &self.weights
    }

    /// The chosen experts: n rows of top_k i32, best first.
    pub fn ids(&self) -> &DeviceBuffer {
        &self.ids
    }
}

/// The slots of [`DeviceRoutes`] sorted by expert on the GPU (see
/// [`GPU::expert_lists`]), and the number of their tiles, there too.
pub struct ExpertLists {
    rows: DeviceBuffer,
    targets: DeviceBuffer,
    tiles: DeviceBuffer,
    live: DeviceBuffer,
    max_tiles: usize,
    slots: usize,
    experts: usize,
    tokens: usize,
}

/// Row indices on the GPU, each checked to be below `limit` when made.
pub struct RowIndices {
    buffer: DeviceBuffer,
    count: usize,
    limit: usize,
    distinct: bool,
}

/// The shape and inputs of [`GPU::delta_net`].
pub struct DeltaNetArguments<'a> {
    pub n: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    pub eps: f32,
    /// `false`: silu(z) gates the output; `true`: sigmoid(z).
    pub sigmoid_gate: bool,
    pub qkv: &'a DeviceBuffer,
    pub z: &'a DeviceBuffer,
    pub alpha: &'a DeviceBuffer,
    pub beta: &'a DeviceBuffer,
    pub conv: &'a DeviceBuffer,
    pub a: &'a DeviceBuffer,
    pub dt_bias: &'a DeviceBuffer,
    pub norm: &'a DeviceBuffer,
}

impl Raw {
    pub(crate) fn check(code: c_int) -> Result<(), GPUError> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: the function returns a static, NUL-terminated string.
        let message: String = unsafe { CStr::from_ptr(ertlm_gpu_error_string(code)) }.to_string_lossy().into_owned();
        Err(GPUError { code, message })
    }

    /// The product of `factors`, or an error if it overflows.
    pub(crate) fn product(factors: &[usize], what: &str) -> Result<usize, GPUError> {
        factors
            .iter()
            .try_fold(1usize, |p, f| p.checked_mul(*f))
            .ok_or_else(|| GPUError::argument(&format!("{what}: size overflows")))
    }

    pub(crate) fn sum(terms: &[usize], what: &str) -> Result<usize, GPUError> {
        terms
            .iter()
            .try_fold(0usize, |p, f| p.checked_add(*f))
            .ok_or_else(|| GPUError::argument(&format!("{what}: size overflows")))
    }

    pub(crate) fn int(value: usize, what: &str) -> Result<c_int, GPUError> {
        c_int::try_from(value).map_err(|_| GPUError::argument(&format!("{what} = {value} is too large")))
    }
}

impl GPUError {
    /// The platform's code for running out of memory (HIP and CUDA alike).
    pub const OUT_OF_MEMORY: c_int = 2;

    pub(crate) fn argument(message: &str) -> GPUError {
        GPUError { code: -1, message: message.to_string() }
    }
}

impl fmt::Display for GPUError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (code {})", self.message, self.code)
    }
}

impl std::error::Error for GPUError {}

impl GPU {
    pub(crate) fn raw(&self) -> *mut ErtlmGpu {
        self.raw
    }

    /// `"hip"` or `"cuda"`.
    pub fn platform() -> &'static str {
        // SAFETY: the function returns a static, NUL-terminated string.
        unsafe { CStr::from_ptr(ertlm_gpu_platform()) }.to_str().unwrap_or("unknown")
    }

    /// The names of the GPUs present.
    pub fn devices() -> Result<Vec<String>, GPUError> {
        let mut count: c_int = 0;
        // SAFETY: count is a valid out-pointer.
        Raw::check(unsafe { ertlm_gpu_device_count(&mut count) })?;
        (0..count.max(0) as usize).map(GPU::device_name).collect()
    }

    fn device_name(device: usize) -> Result<String, GPUError> {
        let mut name: [c_char; 256] = [0; 256];
        // SAFETY: name has the length passed, and is NUL-terminated by the callee.
        Raw::check(unsafe { ertlm_gpu_device_name(Raw::int(device, "device")?, name.as_mut_ptr(), name.len()) })?;
        // SAFETY: as above.
        Ok(unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned())
    }

    /// Open GPU number `device`.
    pub fn open(device: usize) -> Result<Arc<GPU>, GPUError> {
        let name: String = GPU::device_name(device)?;
        let mut raw: *mut ErtlmGpu = std::ptr::null_mut();
        // SAFETY: raw is a valid out-pointer.
        Raw::check(unsafe { ertlm_gpu_create(Raw::int(device, "device")?, &mut raw) })?;
        Ok(Arc::new(GPU {
            raw,
            device,
            name,
            pool: Mutex::new(BufferPool::default()),
            arena: Mutex::new(Arena::default()),
            registered: Mutex::new(Vec::new()),
            reclaim: Mutex::new(None),
        }))
    }

    pub fn device(&self) -> usize {
        self.device
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Free and total device memory, in bytes (after returning the pooled
    /// temporaries).
    pub fn memory(&self) -> Result<(usize, usize), GPUError> {
        self.trim();
        let (mut free, mut total): (usize, usize) = (0, 0);
        // SAFETY: the context is live and the out-pointers valid.
        Raw::check(unsafe { ertlm_gpu_memory(self.raw, &mut free, &mut total) })?;
        Ok((free, total))
    }

    /// `bytes` of uninitialized device memory, for a temporary: taken from
    /// the pool of dropped temporaries when it has one of the size class.
    pub fn alloc(self: &Arc<GPU>, bytes: usize) -> Result<DeviceBuffer, GPUError> {
        let Some(class) = BufferPool::class(bytes) else {
            return self.alloc_exact(bytes);
        };
        let reused: Option<usize> = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            let pointer: Option<usize> = pool.free.get_mut(&class).and_then(Vec::pop);
            if pointer.is_some() {
                pool.cached -= class;
            }
            pointer
        };
        let pointer: *mut c_void = match reused {
            Some(p) => p as *mut c_void,
            None => self.raw_alloc(class)?,
        };
        Ok(self.buffer(pointer, bytes, Some(class)))
    }

    /// [`GPU::alloc`] that only takes a pooled buffer or memory that is free
    /// now: `None` where `alloc` would first give the pooled temporaries
    /// back (which waits for the device). For memory that only speeds work
    /// up.
    pub fn try_alloc(self: &Arc<GPU>, bytes: usize) -> Result<Option<DeviceBuffer>, GPUError> {
        let Some(class) = BufferPool::class(bytes) else {
            return Ok(None);
        };
        let reused: Option<usize> = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            let pointer: Option<usize> = pool.free.get_mut(&class).and_then(Vec::pop);
            if pointer.is_some() {
                pool.cached -= class;
            }
            pointer
        };
        let pointer: *mut c_void = match reused {
            Some(p) => p as *mut c_void,
            None if self.fits(class)? => {
                let mut pointer: *mut c_void = std::ptr::null_mut();
                // SAFETY: the context is live and pointer a valid out-pointer.
                Raw::check(unsafe { ertlm_gpu_alloc(self.raw, class, &mut pointer) })?;
                pointer
            }
            None => return Ok(None),
        };
        Ok(Some(self.buffer(pointer, bytes, Some(class))))
    }

    /// `bytes` of uninitialized device memory, of exactly that size and never
    /// pooled. (Freeing waits for the whole device, alongside streams too:
    /// buffers freed while the model runs should come from [`GPU::alloc`].)
    pub fn alloc_exact(self: &Arc<GPU>, bytes: usize) -> Result<DeviceBuffer, GPUError> {
        Ok(self.buffer(self.raw_alloc(bytes)?, bytes, None))
    }

    /// `bytes` of uninitialized device memory that lives as long as this
    /// GPU's context (dropping the buffer frees nothing): for weights. Cut
    /// from chunks of [`Arena::CHUNK`] (see [`Arena`]); larger buffers get
    /// an allocation of their own, freed with the context too.
    pub fn alloc_persistent(self: &Arc<GPU>, bytes: usize) -> Result<DeviceBuffer, GPUError> {
        self.persistent_within(bytes, usize::MAX)?.ok_or_else(|| GPUError::argument("persistent allocation size"))
    }

    /// Use only space already reserved in the persistent weight arena.
    /// This never reduces the remaining budget for KV pages and work buffers.
    pub fn try_persistent_tail(self: &Arc<Self>, bytes: usize) -> Result<Option<DeviceBuffer>, GPUError> {
        self.persistent_within(bytes, 0)
    }

    /// The largest unused contiguous part of a weight allocation.
    pub fn persistent_tail(&self) -> usize {
        self.arena.lock().unwrap_or_else(|e| e.into_inner()).tails.iter().map(|&(_, n)| n).max().unwrap_or(0)
    }

    /// An existing span costs no new memory. Otherwise any new chunk,
    /// including its unused tail, must fit the caller's remaining budget.
    fn persistent_within(self: &Arc<GPU>, bytes: usize, budget: usize) -> Result<Option<DeviceBuffer>, GPUError> {
        let size = Arena::size(bytes)?;
        let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(address) = arena.take(size) {
            return Ok(Some(self.buffer(address as *mut c_void, bytes, Some(GPU::PERSISTENT))));
        }
        if size > budget {
            return Ok(None);
        }
        let target =
            if size > Arena::CHUNK / 4 { size } else { Arena::CHUNK.min(budget) / Arena::ALIGN * Arena::ALIGN };
        let (pointer, total) = match self.raw_alloc(target) {
            Ok(p) => (p, target),
            Err(error) if target > size && error.code == GPUError::OUT_OF_MEMORY => (self.raw_alloc(size)?, size),
            Err(error) => return Err(error),
        };
        arena.chunks.push(pointer as usize);
        if total > size {
            arena.tails.push((pointer as usize + size, total - size));
        }
        Ok(Some(self.buffer(pointer, bytes, Some(GPU::PERSISTENT))))
    }

    /// The buffer of `bytes` at `pointer`, memory of this GPU of `class`.
    fn buffer(self: &Arc<GPU>, pointer: *mut c_void, bytes: usize, class: Option<usize>) -> DeviceBuffer {
        DeviceBuffer { gpu: Arc::clone(self), pointer, bytes, class, behind: AtomicBool::new(false) }
    }

    /// Device memory persistent allocations may take beyond their bytes:
    /// the rest of the arena's last chunk, which only later persistent
    /// buffers use (and the ends of earlier chunks, a few per cent of one).
    pub const PERSISTENT_SLACK: usize = Arena::CHUNK + (Arena::CHUNK >> 4);

    /// The `class` of a buffer of the arena (never freed on its own).
    const PERSISTENT: usize = usize::MAX;

    /// Device memory left free at least: a GPU whose memory is nearly full
    /// moves some of it to the host (amdgpu does, rather than refuse an
    /// allocation), and every read of it slows down many times over.
    pub const MARGIN: usize = 512 << 20;

    /// Bytes that can still be allocated: free device memory and the pooled
    /// temporaries (which allocations reuse), less [`GPU::MARGIN`].
    pub fn available(&self) -> Result<usize, GPUError> {
        let (mut free, mut total): (usize, usize) = (0, 0);
        // SAFETY: the context is live and the out-pointers valid.
        Raw::check(unsafe { ertlm_gpu_memory(self.raw, &mut free, &mut total) })?;
        let pooled: usize = self.pool.lock().unwrap_or_else(|e| e.into_inner()).cached;
        Ok((free + pooled).saturating_sub(GPU::MARGIN))
    }

    /// Whether `bytes` more leave [`GPU::MARGIN`] free.
    fn fits(&self, bytes: usize) -> Result<bool, GPUError> {
        let (mut free, mut total): (usize, usize) = (0, 0);
        // SAFETY: the context is live and the out-pointers valid.
        Raw::check(unsafe { ertlm_gpu_memory(self.raw, &mut free, &mut total) })?;
        Ok(free >= bytes.saturating_add(GPU::MARGIN))
    }

    /// Set what an allocation that does not fit calls with the bytes
    /// missing, before it fails: it may drop buffers its owner can do
    /// without (a cache's), which are then freed and the allocation tried
    /// again. It must not wait on locks the allocating code may hold.
    pub fn set_reclaim(&self, reclaim: Option<Reclaim>) {
        *self.reclaim.lock().unwrap_or_else(|e| e.into_inner()) = reclaim;
    }

    /// The bytes `bytes` more would take beyond leaving [`GPU::MARGIN`] free.
    fn missing(&self, bytes: usize) -> Result<usize, GPUError> {
        let (mut free, mut total): (usize, usize) = (0, 0);
        // SAFETY: the context is live and the out-pointers valid.
        Raw::check(unsafe { ertlm_gpu_memory(self.raw, &mut free, &mut total) })?;
        Ok(bytes.saturating_add(GPU::MARGIN).saturating_sub(free))
    }

    fn raw_alloc(&self, bytes: usize) -> Result<*mut c_void, GPUError> {
        if !self.fits(bytes)? {
            // The pooled temporaries, the frees waiting for the stream and the
            // blocks the kernels keep for their own temporaries may be what
            // is missing.
            self.trim();
            // SAFETY: the context is live.
            Raw::check(unsafe { ertlm_gpu_release_pool(self.raw) })?;
            // Then what the reclaimer gives up (freed once the stream has
            // run the work that may read it).
            let missing: usize = self.missing(bytes)?;
            if missing > 0 {
                let guard = self.reclaim.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(reclaim) = guard.as_ref() {
                    reclaim(missing);
                    drop(guard);
                    self.trim();
                    // SAFETY: the context is live.
                    Raw::check(unsafe { ertlm_gpu_release_pool(self.raw) })?;
                }
            }
            if !self.fits(bytes)? {
                return Err(GPUError {
                    code: GPUError::OUT_OF_MEMORY,
                    message: format!(
                        "out of memory: {bytes} bytes would leave less than {} MiB free",
                        GPU::MARGIN >> 20
                    ),
                });
            }
        }
        let mut pointer: *mut c_void = std::ptr::null_mut();
        // SAFETY: the context is live and pointer a valid out-pointer.
        Raw::check(unsafe { ertlm_gpu_alloc(self.raw, bytes, &mut pointer) })?;
        Ok(pointer)
    }

    /// Give the large freed temporaries back to the driver: this crate's
    /// pooled buffers above [`GPU::RELEASE_ABOVE`] bytes (waits for the GPU).
    /// The small ones stay, as the next pass would allocate them again.
    pub fn release_pools(&self) -> Result<(), GPUError> {
        let freed: Vec<usize> = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            let large: Vec<usize> = pool.free.keys().copied().filter(|c| *c > GPU::RELEASE_ABOVE).collect();
            let mut freed: Vec<usize> = Vec::new();
            for class in large {
                let pointers: Vec<usize> = pool.free.remove(&class).unwrap_or_default();
                pool.cached -= class * pointers.len();
                freed.extend(pointers);
            }
            freed
        };
        for pointer in freed {
            // SAFETY: pooled pointers came from ertlm_gpu_alloc on this
            // context and are owned by the pool alone.
            let _ = unsafe { ertlm_gpu_free(self.raw, pointer as *mut c_void) };
        }
        // SAFETY: the context is live.
        Raw::check(unsafe { ertlm_gpu_release_pool(self.raw) })
    }

    /// Pooled buffers larger than this go back to the driver in release_pools.
    pub const RELEASE_ABOVE: usize = 8 << 20;

    /// Give the pooled temporaries back to the platform.
    pub fn trim(&self) {
        let free: HashMap<usize, Vec<usize>> = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.cached = 0;
            std::mem::take(&mut pool.free)
        };
        for pointer in free.into_values().flatten() {
            // SAFETY: pooled pointers came from ertlm_gpu_alloc on this
            // context and are owned by the pool alone.
            let _ = unsafe { ertlm_gpu_free(self.raw, pointer as *mut c_void) };
        }
    }

    /// `bytes` of device memory set to zero.
    pub fn zeros(self: &Arc<GPU>, bytes: usize) -> Result<DeviceBuffer, GPUError> {
        let buffer: DeviceBuffer = self.alloc(bytes)?;
        // SAFETY: the buffer holds `bytes` bytes.
        Raw::check(unsafe { ertlm_gpu_zero(self.raw, buffer.pointer, bytes) })?;
        Ok(buffer)
    }

    /// A buffer holding a copy of `data`, living as long as this context
    /// (see [`GPU::alloc_persistent`]): for weights.
    pub fn upload(self: &Arc<GPU>, data: &[u8]) -> Result<DeviceBuffer, GPUError> {
        let buffer: DeviceBuffer = self.alloc_persistent(data.len())?;
        // SAFETY: both sides hold data.len() bytes.
        Raw::check(unsafe { ertlm_gpu_upload(self.raw, buffer.pointer, data.as_ptr().cast(), data.len()) })?;
        Ok(buffer)
    }

    /// Uninitialized persistent weight storage for incremental uploads.
    /// Any new allocation must fit the budget. Return None on device OOM.
    pub fn try_weight(self: &Arc<GPU>, bytes: usize, budget: usize) -> Result<Option<DeviceBuffer>, GPUError> {
        match self.persistent_within(bytes, budget) {
            Err(error) if error.code == GPUError::OUT_OF_MEMORY => Ok(None),
            result => result,
        }
    }

    /// Upload a weight, taking at most `budget` more bytes from the
    /// device allocator. Return `None` when it must stay in host memory.
    pub fn upload_weight(self: &Arc<GPU>, data: &[u8], budget: usize) -> Result<Option<DeviceBuffer>, GPUError> {
        let Some(buffer) = self.try_weight(data.len(), budget)? else { return Ok(None) };
        buffer.write_bytes_at(0, data)?;
        Ok(Some(buffer))
    }

    /// A temporary buffer holding a copy of `data`.
    pub fn upload_temporary(self: &Arc<GPU>, data: &[u8]) -> Result<DeviceBuffer, GPUError> {
        let buffer: DeviceBuffer = self.alloc(data.len())?;
        // SAFETY: both sides hold data.len() bytes.
        Raw::check(unsafe { ertlm_gpu_upload(self.raw, buffer.pointer, data.as_ptr().cast(), data.len()) })?;
        Ok(buffer)
    }

    pub fn upload_i32(self: &Arc<GPU>, data: &[i32]) -> Result<DeviceBuffer, GPUError> {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload_temporary(&bytes)
    }

    pub fn upload_f32(self: &Arc<GPU>, data: &[f32]) -> Result<DeviceBuffer, GPUError> {
        // SAFETY: an f32 slice viewed as its bytes.
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) };
        self.upload_temporary(bytes)
    }

    /// Wait for everything queued so far.
    pub fn synchronize(&self) -> Result<(), GPUError> {
        // SAFETY: the context is live.
        Raw::check(unsafe { ertlm_gpu_synchronize(self.raw) })
    }

    /// Wait on the host for the copies alongside the main stream and for the
    /// work queued on it.
    pub fn synchronize_copies(&self) -> Result<(), GPUError> {
        // SAFETY: the context is live.
        Raw::check(unsafe { ertlm_gpu_synchronize_copies(self.raw) })
    }

    /// An event recorded after everything queued so far.
    pub fn record(self: &Arc<GPU>) -> Result<GPUEvent, GPUError> {
        let event: GPUEvent = self.event()?;
        // SAFETY: the event belongs to this live context.
        Raw::check(unsafe { ertlm_gpu_event_record(self.raw, event.raw) })?;
        Ok(event)
    }

    /// An event recorded after the copies queued alongside the main stream
    /// so far ([`GPU::upload_behind`], [`GPU::copy_behind`]).
    pub fn record_behind(self: &Arc<GPU>) -> Result<GPUEvent, GPUError> {
        let event: GPUEvent = self.event()?;
        // SAFETY: the event belongs to this live context.
        Raw::check(unsafe { ertlm_gpu_event_record_behind(self.raw, event.raw) })?;
        Ok(event)
    }

    fn event(self: &Arc<GPU>) -> Result<GPUEvent, GPUError> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: the context is live and raw a valid out-pointer.
        Raw::check(unsafe { ertlm_gpu_event_create(self.raw, &mut raw) })?;
        Ok(GPUEvent { gpu: Arc::clone(self), raw })
    }

    /// Copy `data` into `target` at `offset` bytes without waiting for the
    /// work queued on the GPU: the copy starts once `after` has completed and
    /// runs alongside the other work. Returns an event that completes when
    /// the copy is done.
    ///
    /// The target is written through a shared reference: the caller makes
    /// sure no work reads it between `after` and the returned event (for
    /// weights moved into GPU memory while a model runs). When a target is
    /// dropped, the work queued on the main stream after that waits for the
    /// copy.
    pub fn upload_behind(
        self: &Arc<GPU>,
        target: &DeviceBuffer,
        offset: usize,
        data: &[u8],
        after: Option<&GPUEvent>,
    ) -> Result<GPUEvent, GPUError> {
        self.owns(target, "upload target")?;
        if Raw::sum(&[offset, data.len()], "upload_behind")? > target.bytes {
            return Err(GPUError::argument("upload_behind: the data does not fit the target"));
        }
        if let Some(e) = after
            && !std::ptr::eq(Arc::as_ptr(&e.gpu), Arc::as_ptr(self))
        {
            return Err(GPUError::argument("upload_behind: an event of another GPU"));
        }
        let done: GPUEvent = self.event()?;
        target.behind.store(true, Ordering::Relaxed);
        // SAFETY: the range was checked to lie inside the target, and the
        // events belong to this context.
        Raw::check(unsafe {
            ertlm_gpu_upload_behind(
                self.raw,
                target.pointer.cast::<u8>().add(offset).cast(),
                data.as_ptr().cast(),
                data.len(),
                after.map_or(std::ptr::null_mut(), |e| e.raw),
                done.raw,
            )
        })?;
        Ok(done)
    }

    /// `bytes` of pinned host memory.
    pub fn pinned(self: &Arc<GPU>, bytes: usize) -> Result<PinnedBuffer, GPUError> {
        let mut pointer: *mut c_void = std::ptr::null_mut();
        // SAFETY: the context is live and pointer a valid out-pointer.
        Raw::check(unsafe { ertlm_gpu_host_alloc(self.raw, bytes, &mut pointer) })?;
        Ok(PinnedBuffer { gpu: Arc::clone(self), pointer: pointer.cast(), bytes, behind: AtomicBool::new(false) })
    }

    /// Pin the pages that hold `data` in place, for copies straight from
    /// them ([`GPU::copy_registered_behind`]); widened to whole pages, which
    /// other registrations of this GPU may share (see [`PinnedRange`]).
    ///
    /// # Safety
    /// `data` must stay mapped until the returned registration is dropped
    /// (which waits for the copies from it first).
    pub unsafe fn register(self: &Arc<GPU>, data: &[u8]) -> Result<Registration, GPUError> {
        // (Ranges that share no page of this size share no page.)
        let page: usize = GPU::page_size();
        let start: usize = data.as_ptr() as usize / page * page;
        let end: usize = (data.as_ptr() as usize + data.len()).next_multiple_of(page);
        let mut registered = self.registered.lock().unwrap_or_else(|e| e.into_inner());
        // The ranges pinned already in [start, end), in order, and the gaps
        // between them, which this registration pins.
        let mut shared: Vec<(usize, usize)> =
            registered.iter().filter(|r| r.start < end && start < r.end).map(|r| (r.start, r.end)).collect();
        shared.sort_unstable();
        let mut gaps: Vec<(usize, usize)> = Vec::new();
        let mut at: usize = start;
        for (s, e) in &shared {
            if *s > at {
                gaps.push((at, *s));
            }
            at = at.max(*e);
        }
        if at < end {
            gaps.push((at, end));
        }
        let mut pinned: Vec<(usize, usize)> = Vec::with_capacity(gaps.len());
        for (s, e) in gaps {
            // SAFETY: the pages lie in the caller's mapping (rounded to whole
            // pages) and in no range pinned already.
            let result: Result<(), GPUError> =
                Raw::check(unsafe { ertlm_gpu_host_register(self.raw, s as *mut c_void, e - s) });
            if let Err(error) = result {
                for (s, _) in pinned {
                    // SAFETY: pinned just above on this context, unpinned once.
                    let _ = unsafe { ertlm_gpu_host_unregister(self.raw, s as *mut c_void) };
                }
                return Err(error);
            }
            pinned.push((s, e));
        }
        for r in registered.iter_mut().filter(|r| shared.contains(&(r.start, r.end))) {
            r.users += 1;
        }
        registered.extend(pinned.iter().map(|(s, e)| PinnedRange { start: *s, end: *e, users: 1 }));
        shared.extend(pinned);
        shared.sort_unstable();
        Ok(Registration { gpu: Arc::clone(self), pointer: start as *mut c_void, bytes: end - start, ranges: shared })
    }

    /// Bytes of a page of host memory, which the platform pins whole.
    pub fn page_size() -> usize {
        #[cfg(unix)]
        {
            // SAFETY: a call without arguments or preconditions.
            let size: c_int = unsafe { getpagesize() };
            usize::try_from(size).ok().filter(|size| size.is_power_of_two()).unwrap_or(4096)
        }
        #[cfg(not(unix))]
        {
            4096
        }
    }

    /// Copy `source`, which lies in `registration`, into `target` at `to`,
    /// as [`GPU::copy_behind`] does (alongside the main stream, after
    /// `after`); the returned event completes when the copy is done.
    pub fn copy_registered_behind(
        self: &Arc<GPU>,
        target: &DeviceBuffer,
        to: usize,
        registration: &Registration,
        source: &[u8],
        after: Option<&GPUEvent>,
    ) -> Result<GPUEvent, GPUError> {
        self.copy_pinned_batch(target, &[(PinnedSource::Registered(registration, source), to)], after)
    }

    /// Copy `bytes` of `source` from `from` into `target` at `to`, as
    /// [`GPU::upload_behind`] does (alongside the main stream, after
    /// `after`); the returned event completes when the copy is done, and
    /// `source` must not change before then.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_behind(
        self: &Arc<GPU>,
        target: &DeviceBuffer,
        to: usize,
        source: &PinnedBuffer,
        from: usize,
        bytes: usize,
        after: Option<&GPUEvent>,
    ) -> Result<GPUEvent, GPUError> {
        self.copy_pinned_batch(target, &[(PinnedSource::Buffer(source, from, bytes), to)], after)
    }

    /// Copy pinned ranges into `target` in order on the side stream. The
    /// batch waits for `after` and signals one completion event. Each tuple
    /// holds the host source and the byte offset in `target`. Buffer sources
    /// must stay unmodified until the event completes, as in [`GPU::copy_behind`].
    pub fn copy_pinned_batch(
        self: &Arc<GPU>,
        target: &DeviceBuffer,
        sources: &[(PinnedSource<'_>, usize)],
        after: Option<&GPUEvent>,
    ) -> Result<GPUEvent, GPUError> {
        const OP: &str = "copy_pinned_batch";
        self.owns(target, "copy target")?;
        if after.is_some_and(|e| !Arc::ptr_eq(&e.gpu, self)) {
            return Err(GPUError::argument("copy_pinned_batch: an event of another GPU"));
        }
        let mut transfers = Vec::with_capacity(sources.len());
        for (source, to) in sources {
            let bytes = match source {
                PinnedSource::Buffer(_, _, bytes) => *bytes,
                PinnedSource::Registered(_, data) => data.len(),
            };
            if Raw::sum(&[*to, bytes], OP)? > target.bytes {
                return Err(GPUError::argument("copy_pinned_batch: a range outside the target"));
            }
            let device = target.pointer.cast::<u8>().wrapping_add(*to);
            match source {
                PinnedSource::Buffer(buffer, from, _) => {
                    if !Arc::ptr_eq(&buffer.gpu, self) || Raw::sum(&[*from, bytes], OP)? > buffer.bytes {
                        return Err(GPUError::argument("copy_pinned_batch: invalid source buffer or range"));
                    }
                    buffer.behind.store(true, Ordering::Relaxed);
                    if bytes > 0 {
                        transfers.push(PinnedTransfer {
                            device: device.cast(),
                            pinned: buffer.pointer.wrapping_add(*from).cast(),
                            bytes,
                        });
                    }
                }
                PinnedSource::Registered(registration, data) => {
                    if !Arc::ptr_eq(&registration.gpu, self) || !registration.holds(data) {
                        return Err(GPUError::argument("copy_pinned_batch: source is outside its registration"));
                    }
                    // A single driver copy cannot cross host registration boundaries.
                    let first = data.as_ptr() as usize;
                    let last = first + bytes;
                    let mut copied = first;
                    for &(start, end) in &registration.ranges {
                        let (a, b) = (start.max(first), end.min(last));
                        if a < b {
                            if a != copied {
                                break;
                            }
                            transfers.push(PinnedTransfer {
                                device: device.wrapping_add(a - first).cast(),
                                pinned: a as *const c_void,
                                bytes: b - a,
                            });
                            copied = b;
                        }
                    }
                    if copied != last {
                        return Err(GPUError::argument("copy_pinned_batch: the source is not wholly pinned"));
                    }
                }
            }
        }
        let done: GPUEvent = self.event()?;
        target.behind.store(true, Ordering::Relaxed);
        // SAFETY: all ranges are within their buffers or registrations, which
        // are borrowed here and wait for the side stream before being freed.
        // Mark the target before submission in case only part of the batch queues.
        Raw::check(unsafe {
            ertlm_gpu_copy_pinned_batch(
                self.raw,
                transfers.as_ptr(),
                transfers.len(),
                after.map_or(std::ptr::null_mut(), |e| e.raw),
                done.raw,
            )
        })?;
        Ok(done)
    }

    /// The most downloads of one [`GPU::download_many`].
    pub const DOWNLOADS: usize = 16;

    /// Tokens of one expert that share a read of its weights in
    /// [`GPU::moe_experts`]; an expert with more tokens is read again per group.
    pub const EXPERT_TOKENS: usize = 8;

    /// Tokens of one expert per tile of the matrix-core expert kernels.
    const TILE_TOKENS: usize = 64;
    /// Experts and chosen experts per token [`GPU::moe_route`] handles at most.
    pub const ROUTE_EXPERTS: usize = 1024;
    pub const ROUTE_TOP_K: usize = 32;

    /// Read several buffers after everything queued, waiting for the GPU once:
    /// each `(buffer, values)` fills `values` with the buffer's first values.
    pub fn download_many(&self, items: &mut [(&DeviceBuffer, &mut [f32])]) -> Result<(), GPUError> {
        if items.len() > GPU::DOWNLOADS {
            return Err(GPUError::argument("download_many: too many buffers"));
        }
        let mut hosts: Vec<*mut c_void> = Vec::with_capacity(items.len());
        let mut devices: Vec<*const c_void> = Vec::with_capacity(items.len());
        let mut bytes: Vec<usize> = Vec::with_capacity(items.len());
        for (buffer, values) in items.iter_mut() {
            self.check_f32(buffer, values.len(), "download")?;
            hosts.push(values.as_mut_ptr().cast());
            devices.push(buffer.pointer.cast_const());
            bytes.push(Raw::product(&[values.len(), 4], "download")?);
        }
        // SAFETY: each host slice and device buffer holds its byte count (checked above).
        Raw::check(unsafe {
            ertlm_gpu_download_many(
                self.raw,
                Raw::int(items.len(), "downloads")?,
                hosts.as_ptr(),
                devices.as_ptr(),
                bytes.as_ptr(),
            )
        })
    }

    /// Routed SwiGLU experts: for each job and each of its tokens `i`,
    /// `out[targets[i]] = down(swiglu(gate x[rows[i]], up x[rows[i]], limit))`.
    /// `x` has `n` rows of `shape.hidden`, `out` has `out_rows`; no output row
    /// may be written twice.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_experts(
        self: &Arc<GPU>,
        shape: ExpertShape,
        jobs: &[ExpertJob<'_>],
        x: &DeviceBuffer,
        n: usize,
        limit: Option<f32>,
        out: &mut DeviceBuffer,
        out_rows: usize,
    ) -> Result<(), GPUError> {
        let (hidden, ff) = (shape.hidden, shape.ff);
        let layout = ExpertLayout::new(shape)?;
        self.check_f32(x, Raw::product(&[n, hidden], "moe_experts")?, "moe_experts input")?;
        self.check_f32(out, Raw::product(&[out_rows, hidden], "moe_experts")?, "moe_experts output")?;
        if limit.is_some_and(|l| l.is_nan() || l <= 0.0) {
            return Err(GPUError::argument("moe_experts: a limit must be positive"));
        }
        let mut written: Vec<bool> = vec![false; out_rows];
        let mut raw: Vec<ExpertJobRaw> = Vec::with_capacity(jobs.len());
        // Experts with many tokens go to the matrix cores, where there are some.
        let tiled: bool = self.tiled_experts(shape) && hidden.is_multiple_of(32) && ff.is_multiple_of(32);
        let mut big: Vec<&ExpertJob<'_>> = Vec::new();
        for job in jobs {
            if tiled && job.rows.len() > GPU::EXPERT_TOKENS {
                big.push(job);
                continue;
            }
            let [gate, up, down] = layout.pointers(self, &job.weights())?;
            if job.rows.len() != job.targets.len() || job.rows.is_empty() {
                return Err(GPUError::argument("moe_experts: a job's rows and targets differ"));
            }
            for (rows, targets) in job.rows.chunks(GPU::EXPERT_TOKENS).zip(job.targets.chunks(GPU::EXPERT_TOKENS)) {
                let mut r: ExpertJobRaw = ExpertJobRaw {
                    gate,
                    up,
                    down,
                    count: rows.len() as i32,
                    rows: [0; GPU::EXPERT_TOKENS],
                    targets: [0; GPU::EXPERT_TOKENS],
                    reserved: 0,
                };
                for (i, (row, target)) in rows.iter().zip(targets).enumerate() {
                    if *row >= n || *target >= out_rows || written[*target] {
                        return Err(GPUError::argument("moe_experts: a row out of range or written twice"));
                    }
                    written[*target] = true;
                    r.rows[i] = Raw::int(*row, "row")?;
                    r.targets[i] = Raw::int(*target, "target")?;
                }
                raw.push(r);
            }
        }
        if !big.is_empty() {
            self.moe_experts_tiled(shape, &layout, &big, x, n, limit, out, out_rows, &mut written)?;
        }
        if raw.is_empty() {
            return Ok(());
        }
        let max_count: usize = raw.iter().map(|r| r.count as usize).max().unwrap_or(1);
        // SAFETY: plain old data viewed as its bytes.
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(raw.as_ptr().cast(), std::mem::size_of_val(raw.as_slice())) };
        let table: DeviceBuffer = self.upload_temporary(bytes)?;
        let scratch: DeviceBuffer =
            self.alloc(Raw::product(&[raw.len(), GPU::EXPERT_TOKENS, ff, 4], "moe_experts scratch")?)?;
        // SAFETY: the table holds raw.len() jobs whose pointers are live buffers
        // of this GPU with the sizes checked above, and whose rows and targets
        // are inside x and out; scratch holds jobs * 8 * ff values.
        Raw::check(unsafe {
            ertlm_gpu_moe_experts(
                self.raw,
                Raw::int(shape.gate_type as usize, "type")?,
                Raw::int(shape.down_type as usize, "type")?,
                table.pointer.cast(),
                Raw::int(raw.len(), "jobs")?,
                Raw::int(max_count, "count")?,
                x.pointer.cast(),
                Raw::int(hidden, "hidden")?,
                Raw::int(ff, "ff")?,
                layout.gate_row,
                layout.down_row,
                limit.unwrap_or(0.0),
                scratch.pointer.cast(),
                out.pointer.cast(),
            )
        })?;
        drop(scratch);
        drop(table);
        Ok(())
    }

    /// Whether this GPU has the matrix instructions of the kernels for many
    /// tokens (otherwise they take slower general kernels).
    pub fn matrix_cores(&self) -> bool {
        let mut available: c_int = 0;
        // SAFETY: the context is live and the out-pointer valid.
        let _ = unsafe { ertlm_gpu_matrix_cores(self.raw, &mut available) };
        available != 0
    }

    /// Whether experts of `shape` with many tokens take the tiled kernels
    /// (matrix instructions) here; see `ertlm_gpu_tiled_experts`.
    pub fn tiled_experts(&self, shape: ExpertShape) -> bool {
        let (Ok(gate), Ok(down)) = (c_int::try_from(shape.gate_type), c_int::try_from(shape.down_type)) else {
            return false;
        };
        let mut available: c_int = 0;
        // SAFETY: the context is live and the out-pointer valid.
        let _ = unsafe { ertlm_gpu_tiled_experts(self.raw, gate, down, &mut available) };
        available != 0
    }

    /// The experts of [`GPU::moe_experts`] with many tokens, on matrix cores.
    /// The checks of moe_experts apply; `written` marks the output rows.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_tiled(
        self: &Arc<GPU>,
        shape: ExpertShape,
        layout: &ExpertLayout,
        jobs: &[&ExpertJob<'_>],
        x: &DeviceBuffer,
        n: usize,
        limit: Option<f32>,
        out: &mut DeviceBuffer,
        out_rows: usize,
        written: &mut [bool],
    ) -> Result<(), GPUError> {
        let (hidden, ff) = (shape.hidden, shape.ff);
        let mut pointers: Vec<u64> = Vec::with_capacity(3 * jobs.len());
        let (mut rows, mut targets, mut tiles): (Vec<i32>, Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new(), Vec::new());
        for (e, job) in jobs.iter().enumerate() {
            pointers.extend(layout.pointers(self, &job.weights())?);
            if job.rows.len() != job.targets.len() || job.rows.is_empty() {
                return Err(GPUError::argument("moe_experts: a job's rows and targets differ"));
            }
            for chunk in job.rows.chunks(GPU::TILE_TOKENS) {
                tiles.extend([Raw::int(e, "expert")?, Raw::int(rows.len(), "token")?, Raw::int(chunk.len(), "count")?]);
                for row in chunk {
                    if *row >= n {
                        return Err(GPUError::argument("moe_experts: a row out of range"));
                    }
                    rows.push(Raw::int(*row, "row")?);
                }
            }
            for target in job.targets.iter() {
                if *target >= out_rows || written[*target] {
                    return Err(GPUError::argument("moe_experts: a row out of range or written twice"));
                }
                written[*target] = true;
                targets.push(Raw::int(*target, "target")?);
            }
        }
        let bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let pointer_bytes: Vec<u8> = pointers.iter().flat_map(|p| p.to_le_bytes()).collect();
        let table: DeviceBuffer = self.upload_temporary(&pointer_bytes)?;
        let tile_buffer: DeviceBuffer = self.upload_temporary(&bytes(&tiles))?;
        let row_buffer: DeviceBuffer = self.upload_temporary(&bytes(&rows))?;
        let target_buffer: DeviceBuffer = self.upload_temporary(&bytes(&targets))?;
        let scratch: DeviceBuffer = self.alloc(Raw::product(&[rows.len(), ff, 4], "moe_experts scratch")?)?;
        // SAFETY: the pointers are live buffers of this GPU of the sizes
        // checked above; rows are below n, targets below out_rows; every
        // tile's tokens lie in the sorted lists; scratch holds a row per token.
        Raw::check(unsafe {
            ertlm_gpu_moe_experts_tiled(
                self.raw,
                Raw::int(shape.gate_type as usize, "type")?,
                Raw::int(shape.down_type as usize, "type")?,
                table.pointer.cast(),
                Raw::int(jobs.len(), "experts")?,
                tile_buffer.pointer.cast(),
                Raw::int(tiles.len() / 3, "tiles")?,
                std::ptr::null(),
                row_buffer.pointer.cast(),
                target_buffer.pointer.cast(),
                x.pointer.cast(),
                Raw::int(n, "x rows")?,
                Raw::int(hidden, "hidden")?,
                Raw::int(ff, "ff")?,
                layout.gate_row,
                layout.down_row,
                limit.unwrap_or(0.0),
                scratch.pointer.cast(),
                Raw::int(rows.len(), "scratch rows")?,
                out.pointer.cast(),
                Raw::int(out_rows, "out rows")?,
            )
        })
    }

    /// The routes of `n` tokens from their router `logits` (n rows of
    /// `routing.experts`) on the GPU, as the CPU's routing (see
    /// `ertlm_gpu_moe_route`): no wait for the GPU. With `shared`, the
    /// weights also hold a shared expert's per token: the sigmoid of its
    /// gate logit (`Some`: n values), or 1 (`None`), as
    /// [`GPU::moe_combine`] reads them.
    pub fn moe_route(
        self: &Arc<GPU>,
        logits: &DeviceBuffer,
        n: usize,
        routing: &ExpertRouting<'_>,
        shared: Option<Option<&DeviceBuffer>>,
    ) -> Result<DeviceRoutes, GPUError> {
        let (experts, k) = (routing.experts, routing.top_k);
        if experts == 0 || experts > GPU::ROUTE_EXPERTS || k == 0 || k > experts || k > GPU::ROUTE_TOP_K {
            return Err(GPUError::argument("moe_route: unsupported experts or top_k"));
        }
        self.check_f32(logits, Raw::product(&[n, experts], "moe_route")?, "moe_route logits")?;
        if let Some(bias) = routing.bias {
            self.check_f32(bias, experts, "moe_route bias")?;
        }
        if let Some(Some(gate)) = shared {
            self.check_f32(gate, n, "moe_route shared gate")?;
        }
        let slots: usize = Raw::product(&[n, k], "moe_route")?;
        let weighted = Raw::sum(&[slots, if shared.is_some() { n } else { 0 }], "moe_route weights")?;
        let ids: DeviceBuffer = self.alloc(Raw::product(&[slots.max(1), 4], "moe_route")?)?;
        let weights: DeviceBuffer = self.alloc(Raw::product(&[weighted.max(1), 4], "moe_route")?)?;
        let gating: c_int = match routing.gating {
            ExpertGating::Softmax => 0,
            ExpertGating::Sigmoid => 1,
            ExpertGating::SqrtSoftplus => 2,
        };
        let null: *const f32 = std::ptr::null();
        // SAFETY: logits hold n rows of `experts`, the bias `experts` values
        // and the shared gate n (checked above); ids and weights were made
        // for n * k values (and n more weights with a shared expert).
        Raw::check(unsafe {
            ertlm_gpu_moe_route(
                self.raw,
                logits.pointer.cast(),
                Raw::int(n, "n")?,
                Raw::int(experts, "experts")?,
                Raw::int(k, "top_k")?,
                gating,
                c_int::from(routing.normalize),
                routing.normalize_epsilon.unwrap_or(0.0),
                c_int::from(routing.normalize_epsilon.is_some()),
                routing.scale,
                routing.bias.map_or(null, |b| b.pointer.cast()),
                match shared {
                    Some(Some(gate)) => gate.pointer.cast(),
                    _ => null,
                },
                c_int::from(shared.is_some()),
                ids.pointer.cast(),
                weights.pointer.cast(),
            )
        })?;
        Ok(DeviceRoutes { ids, weights, n, top_k: k, experts })
    }

    /// The slots of `routes` sorted by expert into the lists the
    /// matrix-core expert kernels read (see [`GPU::moe_experts_listed`]):
    /// no wait for the GPU.
    pub fn expert_lists(self: &Arc<GPU>, routes: &DeviceRoutes) -> Result<ExpertLists, GPUError> {
        self.owns(&routes.ids, "expert_lists routes")?;
        let (n, k, experts) = (routes.n, routes.top_k, routes.experts);
        let slots: usize = Raw::product(&[n, k], "expert_lists")?;
        // SAFETY: a pure function of its arguments.
        let max_tiles: usize =
            unsafe { ertlm_gpu_expert_lists_max(Raw::int(slots, "slots")?, Raw::int(experts, "experts")?) } as usize;
        let rows: DeviceBuffer = self.alloc(Raw::product(&[slots.max(1), 4], "expert_lists")?)?;
        let targets: DeviceBuffer = self.alloc(Raw::product(&[slots.max(1), 4], "expert_lists")?)?;
        let tiles: DeviceBuffer = self.alloc(Raw::product(&[max_tiles.max(1), 3, 4], "expert_lists")?)?;
        let live: DeviceBuffer = self.alloc(4)?;
        // SAFETY: routes hold n * k ids; rows and targets were made for n * k
        // values, tiles for max_tiles triples and live for one int.
        Raw::check(unsafe {
            ertlm_gpu_expert_lists(
                self.raw,
                routes.ids.pointer.cast(),
                Raw::int(n, "n")?,
                Raw::int(k, "k")?,
                Raw::int(experts, "experts")?,
                Raw::int(max_tiles, "tiles")?,
                rows.pointer.cast(),
                targets.pointer.cast(),
                tiles.pointer.cast(),
                live.pointer.cast(),
            )
        })?;
        Ok(ExpertLists { rows, targets, tiles, live, max_tiles, slots, experts, tokens: n })
    }

    /// The routed experts of `lists` applied to their tokens of `x` (the
    /// `lists.tokens` rows the routes were made for), each slot's result
    /// written to its row of `out` (`out_rows` rows, at least the slots), on
    /// the matrix cores, in one launch per matrix: `experts` holds every
    /// expert of the routes, in order, all of `shape`. No wait for the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_experts_listed(
        self: &Arc<GPU>,
        shape: ExpertShape,
        experts: &[ExpertWeights<'_>],
        lists: &ExpertLists,
        x: &DeviceBuffer,
        limit: Option<f32>,
        out: &mut DeviceBuffer,
        out_rows: usize,
    ) -> Result<(), GPUError> {
        let (hidden, ff) = (shape.hidden, shape.ff);
        if !self.tiled_experts(shape) || !hidden.is_multiple_of(32) || !ff.is_multiple_of(32) {
            return Err(GPUError::argument("moe_experts_listed: needs matrix cores and whole blocks"));
        }
        if experts.len() != lists.experts || out_rows < lists.slots {
            return Err(GPUError::argument("moe_experts_listed: experts or output rows do not match the lists"));
        }
        for list in [&lists.rows, &lists.targets, &lists.tiles, &lists.live] {
            self.owns(list, "moe_experts_listed lists")?;
        }
        if limit.is_some_and(|l| l.is_nan() || l <= 0.0) {
            return Err(GPUError::argument("moe_experts_listed: a limit must be positive"));
        }
        self.check_f32(x, Raw::product(&[lists.tokens, hidden], "moe_experts_listed")?, "moe_experts_listed input")?;
        self.check_f32(out, Raw::product(&[out_rows, hidden], "moe_experts_listed")?, "moe_experts_listed output")?;
        let layout = ExpertLayout::new(shape)?;
        let mut pointers: Vec<u64> = Vec::with_capacity(3 * experts.len());
        for e in experts {
            pointers.extend(layout.pointers(self, e)?);
        }
        let pointer_bytes: Vec<u8> = pointers.iter().flat_map(|p| p.to_le_bytes()).collect();
        let table: DeviceBuffer = self.upload_temporary(&pointer_bytes)?;
        let scratch: DeviceBuffer =
            self.alloc(Raw::product(&[lists.slots.max(1), ff, 4], "moe_experts_listed scratch")?)?;
        // SAFETY: the pointers are live buffers of this GPU of the sizes
        // checked by ExpertLayout; the lists were made by expert_lists for
        // `lists.experts` experts, `lists.slots` slots and `lists.tokens`
        // rows, and the kernels skip any tile, row or target outside those
        // bounds and out_rows, and run at most max_tiles tiles (so contents
        // the host did not see stay inside the buffers); scratch holds a row
        // per slot.
        Raw::check(unsafe {
            ertlm_gpu_moe_experts_tiled(
                self.raw,
                Raw::int(shape.gate_type as usize, "type")?,
                Raw::int(shape.down_type as usize, "type")?,
                table.pointer.cast(),
                Raw::int(experts.len(), "experts")?,
                lists.tiles.pointer.cast(),
                Raw::int(lists.max_tiles, "tiles")?,
                lists.live.pointer.cast(),
                lists.rows.pointer.cast(),
                lists.targets.pointer.cast(),
                x.pointer.cast(),
                Raw::int(lists.tokens, "x rows")?,
                Raw::int(hidden, "hidden")?,
                Raw::int(ff, "ff")?,
                layout.gate_row,
                layout.down_row,
                limit.unwrap_or(0.0),
                scratch.pointer.cast(),
                Raw::int(lists.slots, "scratch rows")?,
                out.pointer.cast(),
                Raw::int(out_rows, "out rows")?,
            )
        })
    }

    /// Whether the kernels handle ggml type id `element_type`.
    pub fn supports_type(element_type: u32) -> bool {
        // SAFETY: a pure function of its argument.
        c_int::try_from(element_type).is_ok_and(|t| unsafe { ertlm_gpu_supports_type(t) } != 0)
    }

    /// Elements and bytes per block of a supported type.
    pub fn type_layout(element_type: u32) -> Result<(usize, usize), GPUError> {
        let (mut elements, mut bytes): (c_int, c_int) = (0, 0);
        let t: c_int = c_int::try_from(element_type).map_err(|_| GPUError::argument("type id"))?;
        // SAFETY: valid out-pointers.
        Raw::check(unsafe { ertlm_gpu_type_layout(t, &mut elements, &mut bytes) })?;
        Ok((elements as usize, bytes as usize))
    }

    /// Whether `buffer` is memory of this GPU: a pointer of another device
    /// handed to a kernel here would be read or written out of bounds.
    pub(crate) fn owns(&self, buffer: &DeviceBuffer, what: &str) -> Result<(), GPUError> {
        if !std::ptr::eq(Arc::as_ptr(&buffer.gpu), self) {
            return Err(GPUError::argument(&format!("{what}: a buffer of another GPU")));
        }
        Ok(())
    }

    /// `buffer` is this GPU's and holds at least `values` f32.
    pub(crate) fn check_f32(&self, buffer: &DeviceBuffer, values: usize, what: &str) -> Result<(), GPUError> {
        self.owns(buffer, what)?;
        if buffer.len_f32() < values {
            return Err(GPUError::argument(&format!("{what}: {} values for {values}", buffer.len_f32())));
        }
        Ok(())
    }

    /// Decode `blocks` blocks of `element_type` from `weights` into `out`.
    pub fn dequantize(
        &self,
        element_type: u32,
        weights: &DeviceBuffer,
        blocks: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let (elements, bytes) = GPU::type_layout(element_type)?;
        self.owns(weights, "dequantize input")?;
        if weights.bytes < Raw::product(&[blocks, bytes], "dequantize input")? {
            return Err(GPUError::argument("dequantize: weights smaller than the blocks"));
        }
        self.check_f32(out, Raw::product(&[blocks, elements], "dequantize output")?, "dequantize output")?;
        // SAFETY: both buffers checked against the type's layout.
        Raw::check(unsafe {
            ertlm_gpu_dequantize(self.raw, element_type as c_int, weights.pointer, blocks, out.pointer.cast())
        })
    }

    /// Select the first largest logit in each row. NaNs and negative
    /// infinity are excluded. A row with no choice yields None. Return
    /// false without writing the output if the temporary storage is full.
    pub fn greedy(
        self: &Arc<GPU>,
        logits: &DeviceBuffer,
        columns: usize,
        output: &mut [Option<u32>],
    ) -> Result<bool, GPUError> {
        let rows = output.len();
        if columns == 0 || rows == 0 || rows > 65535 {
            return Err(GPUError::argument("greedy dimensions"));
        }
        let width = Raw::int(columns, "greedy width")?;
        self.check_f32(logits, Raw::product(&[rows, columns], "greedy size")?, "greedy logits")?;
        let groups = columns.div_ceil(2048).min(256);
        let reserve = |bytes| match self.try_alloc(bytes) {
            Err(e) if e.code == GPUError::OUT_OF_MEMORY => Ok(None),
            other => other,
        };
        let Some(ids) = reserve(rows * 4)? else { return Ok(false) };
        let partial = if groups > 1 {
            let Some(partial) = reserve(rows * groups * 8)? else { return Ok(false) };
            Some(partial)
        } else {
            None
        };
        // SAFETY: the logits are complete rows on this device. Both work
        // buffers are private and sized for the bounded grid above.
        Raw::check(unsafe {
            ertlm_gpu_greedy(
                self.raw,
                logits.pointer.cast(),
                rows as c_int,
                width,
                groups as c_int,
                partial.as_ref().map_or(std::ptr::null_mut(), |p| p.pointer),
                ids.pointer.cast(),
            )
        })?;
        let bytes = ids.download()?;
        for (slot, &v) in output.iter_mut().zip(bytes.as_chunks::<4>().0) {
            let id = u32::from_le_bytes(v);
            *slot = if id == u32::MAX {
                None
            } else if (id as usize) < columns {
                Some(id)
            } else {
                return Err(GPUError::argument("greedy token out of range"));
            };
        }
        Ok(true)
    }

    /// `out[t * rows + r] = weights[r] · x[t]` for `n` vectors `x` of
    /// `columns` values; each weight row is `row_bytes` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(
        &self,
        element_type: u32,
        weights: &DeviceBuffer,
        rows: usize,
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        self.matmul_at(element_type, weights, 0, rows, columns, row_bytes, x, n, out)
    }

    /// [`GPU::matmul`] of the matrix that starts `offset` bytes into `weights`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_at(
        &self,
        element_type: u32,
        weights: &DeviceBuffer,
        offset: usize,
        rows: usize,
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let (elements, bytes) = GPU::type_layout(element_type)?;
        if !columns.is_multiple_of(elements) || row_bytes < Raw::product(&[columns / elements, bytes], "matmul stride")?
        {
            return Err(GPUError::argument("matmul: rows are not whole blocks of the type"));
        }
        self.owns(weights, "matmul weights")?;
        if weights.bytes < Raw::sum(&[offset, Raw::product(&[rows, row_bytes], "matmul weights")?], "matmul weights")? {
            return Err(GPUError::argument("matmul: weights smaller than rows * row_bytes"));
        }
        self.check_f32(x, Raw::product(&[n, columns], "matmul input")?, "matmul input")?;
        self.check_f32(out, Raw::product(&[n, rows], "matmul output")?, "matmul output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_matmul(
                self.raw,
                element_type as c_int,
                weights.pointer.cast::<u8>().add(offset).cast(),
                Raw::int(rows, "rows")?,
                Raw::int(columns, "columns")?,
                row_bytes,
                x.pointer.cast(),
                Raw::int(n, "n")?,
                out.pointer.cast(),
            )
        })
    }

    /// Product with the first and last rows in disjoint allocations. Both
    /// spans have the same format and stride. Returns false without writing
    /// the output if no direct kernel or too little workspace is available.
    #[allow(clippy::too_many_arguments)]
    pub fn split_matmul(
        &self,
        element_type: u32,
        parts: [(&DeviceBuffer, usize); 2],
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
        out: &mut DeviceBuffer,
    ) -> Result<bool, GPUError> {
        self.packed_matmul(element_type, parts[0], Some(parts[1]), columns, row_bytes, x, n, out, None)
    }

    /// Reorder sixteen contiguous Q8_0 rows into a matrix-core tile. The byte
    /// count stays unchanged. A scale outside the exact range of the
    /// power-of-two shift rejects the tile. Discard its contents on false.
    pub fn pack_q8_tile(columns: usize, src: &[u8], dst: &mut [u8]) -> bool {
        if columns == 0
            || !columns.is_multiple_of(256)
            || columns.checked_mul(17) != Some(src.len())
            || src.len() != dst.len()
        {
            return false;
        }
        let (codes, scales) = dst.split_at_mut(columns * 16);
        for (r, row) in src.chunks_exact(columns / 32 * 34).enumerate() {
            for (block, q) in row.as_chunks::<34>().0.iter().enumerate() {
                let bits = u16::from_le_bytes([q[0], q[1]]);
                let d = bits & 0x7fff;
                // 0.49975586 * 1024 * 128 == 65504, the largest finite
                // half. Raising the exponent brings every subnormal into
                // the normal range. Preserve zero and the sign exactly.
                if d > 0x37ff {
                    return false;
                }
                let shifted = if d == 0 {
                    0
                } else if d < 1024 {
                    let shift = d.leading_zeros() as u16 - 5;
                    ((11 - shift) << 10) | ((d << shift) & 1023)
                } else {
                    d + (10 << 10)
                };
                let offset = (16 * block + r) * 2;
                scales[offset..offset + 2].copy_from_slice(&(shifted | bits & 0x8000).to_le_bytes());
                for j in 0..4 {
                    let v = &q[2 + j * 8..];
                    let at = (block * 64 + j * 16 + r) * 8;
                    let run = [v[0], v[2], v[1], v[3], v[4], v[6], v[5], v[7]];
                    codes[at..at + 8].copy_from_slice(&run.map(|c| c ^ 128));
                }
            }
        }
        true
    }

    /// Multiply rows arranged by [`Self::pack_q8_tile`] on RDNA 4 or SM80+.
    pub fn q8_tiles(
        &self,
        products: &mut [(&DeviceBuffer, usize, &mut DeviceBuffer)],
        columns: usize,
        x: &DeviceBuffer,
        n: usize,
    ) -> Result<(), GPUError> {
        if !columns.is_multiple_of(256) || products.iter().any(|(_, rows, _)| !rows.is_multiple_of(64)) {
            return Err(GPUError::argument("tiled Q8 needs complete 64 by 256 tiles"));
        }
        let row_bytes = Raw::product(&[columns / 32, 34], "tiled Q8 stride")?;
        self.product_group(None, products, columns, row_bytes, x, n)
    }

    /// Packed K-quant product of an immutable matrix in one or two
    /// allocations. The optional scale buffer contains one f32 per row.
    /// Only a successful product initializes a requested scale output.
    /// The input and output dimensions are checked before any launch.
    #[allow(clippy::too_many_arguments)]
    pub fn packed_matmul(
        &self,
        element_type: u32,
        front: (&DeviceBuffer, usize),
        back: Option<(&DeviceBuffer, usize)>,
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
        out: &mut DeviceBuffer,
        scales: Option<RowScales<'_>>,
    ) -> Result<bool, GPUError> {
        let (elements, bytes) = GPU::type_layout(element_type)?;
        if columns == 0
            || n == 0
            || !columns.is_multiple_of(elements)
            || row_bytes < Raw::product(&[columns / elements, bytes], "split matmul stride")?
        {
            return Err(GPUError::argument("split matmul: dimensions or stride"));
        }
        for (weights, count) in std::iter::once(front).chain(back) {
            self.owns(weights, "split matmul weights")?;
            if count == 0 || weights.bytes < Raw::product(&[count, row_bytes], "split matmul weights")? {
                return Err(GPUError::argument("split matmul: missing rows"));
            }
        }
        let (front, first) = front;
        let rows = Raw::sum(&[first, back.map_or(0, |(_, count)| count)], "split matmul rows")?;
        let back = back.map_or(std::ptr::null(), |(buffer, _)| buffer.pointer.cast_const());
        let (saved, save) = match scales {
            Some(RowScales::Read(buffer)) => {
                self.check_f32(buffer, rows, "packed matmul scales")?;
                (buffer.pointer.cast_const().cast(), std::ptr::null_mut())
            }
            Some(RowScales::Write(buffer)) => {
                self.check_f32(buffer, rows, "packed matmul scales")?;
                (std::ptr::null(), buffer.pointer.cast())
            }
            None => (std::ptr::null(), std::ptr::null_mut()),
        };
        self.check_f32(x, Raw::product(&[n, columns], "split matmul input")?, "split matmul input")?;
        self.check_f32(out, Raw::product(&[n, rows], "split matmul output")?, "split matmul output")?;
        let mut done = 0;
        // SAFETY: every weight span, tensor and optional scale buffer is
        // checked on this device above. The tail can be null only when
        // all row indices are within the first allocation.
        Raw::check(unsafe {
            ertlm_gpu_split_matmul(
                self.raw,
                element_type as c_int,
                front.pointer,
                Raw::int(first, "split matmul first")?,
                back,
                Raw::int(rows, "split matmul rows")?,
                Raw::int(columns, "columns")?,
                row_bytes,
                x.pointer.cast(),
                Raw::int(n, "n")?,
                out.pointer.cast(),
                saved,
                save,
                &mut done,
            )
        })?;
        Ok(done != 0)
    }

    /// The most products of one [`GPU::matmuls`].
    pub const PRODUCTS: usize = 8;

    /// Several products of one input `x` (`n` rows of `columns`), as
    /// [`GPU::matmul`] each, of one element type and row size: each
    /// `(weights, rows, out)` gets `out[t] = weights · x[t]`. With few tokens
    /// they share one launch.
    pub fn matmuls(
        &self,
        element_type: u32,
        products: &mut [(&DeviceBuffer, usize, &mut DeviceBuffer)],
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
    ) -> Result<(), GPUError> {
        self.product_group(Some(element_type), products, columns, row_bytes, x, n)
    }

    fn product_group(
        &self,
        element_type: Option<u32>,
        products: &mut [(&DeviceBuffer, usize, &mut DeviceBuffer)],
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
    ) -> Result<(), GPUError> {
        let count = products.len();
        if count == 0 || count > GPU::PRODUCTS || n == 0 || columns == 0 {
            return Err(GPUError::argument("matmuls: dimensions or number of products"));
        }
        if let Some(t) = element_type {
            let (elements, bytes) = GPU::type_layout(t)?;
            if !columns.is_multiple_of(elements)
                || row_bytes < Raw::product(&[columns / elements, bytes], "matmul stride")?
            {
                return Err(GPUError::argument("matmuls: rows are not whole blocks of the type"));
            }
        }
        self.check_f32(x, Raw::product(&[n, columns], "matmuls input")?, "matmuls input")?;
        let mut weights = [std::ptr::null(); GPU::PRODUCTS];
        let mut rows = [0; GPU::PRODUCTS];
        let mut out = [std::ptr::null_mut(); GPU::PRODUCTS];
        let mut total: usize = 0;
        for (i, (w, r, o)) in products.iter_mut().enumerate() {
            self.owns(w, "matmuls weights")?;
            if *r == 0 || w.bytes < Raw::product(&[*r, row_bytes], "matmuls weights")? {
                return Err(GPUError::argument("matmuls: weights smaller than rows * row_bytes"));
            }
            self.check_f32(o, Raw::product(&[n, *r], "matmuls output")?, "matmuls output")?;
            total = Raw::sum(&[total, *r], "matmuls rows")?;
            weights[i] = w.pointer.cast_const();
            rows[i] = Raw::int(*r, "rows")?;
            out[i] = o.pointer.cast();
        }
        Raw::int(total, "rows")?;
        let d = Raw::int(columns, "columns")?;
        let n = Raw::int(n, "n")?;
        let count = Raw::int(count, "products")?;
        // SAFETY: all spans and the joint row count are checked. The C
        // entry points copy the pointer arrays before returning.
        Raw::check(unsafe {
            match element_type {
                Some(t) => ertlm_gpu_matmuls(
                    self.raw,
                    t as c_int,
                    count,
                    weights.as_ptr(),
                    rows.as_ptr(),
                    out.as_ptr(),
                    d,
                    row_bytes,
                    x.pointer.cast(),
                    n,
                ),
                None => ertlm_gpu_q8_tiles(
                    self.raw,
                    count,
                    weights.as_ptr(),
                    rows.as_ptr(),
                    out.as_ptr(),
                    d,
                    x.pointer.cast(),
                    n,
                ),
            }
        })
    }

    pub fn rms_norm(
        &self,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
        rows: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let values: usize = Raw::product(&[rows, width], "rms_norm")?;
        self.check_f32(x, values, "rms_norm input")?;
        self.check_f32(weight, width, "rms_norm weight")?;
        self.check_f32(out, values, "rms_norm output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_rms_norm(
                self.raw,
                x.pointer.cast(),
                weight.pointer.cast(),
                eps,
                Raw::int(rows, "rows")?,
                Raw::int(width, "width")?,
                out.pointer.cast(),
            )
        })
    }

    /// `rows` groups of `width`; group `g` of each row of `groups` reads
    /// `weight[g * width ..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn group_rms_norm(
        &self,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        eps: f32,
        rows: usize,
        width: usize,
        groups: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let values: usize = Raw::product(&[rows, width], "group_rms_norm")?;
        self.check_f32(x, values, "group_rms_norm input")?;
        self.check_f32(weight, Raw::product(&[groups, width], "group_rms_norm")?, "group_rms_norm weight")?;
        self.check_f32(out, values, "group_rms_norm output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_group_rms_norm(
                self.raw,
                x.pointer.cast(),
                weight.pointer.cast(),
                eps,
                Raw::int(rows, "rows")?,
                Raw::int(width, "width")?,
                Raw::int(groups, "groups")?,
                out.pointer.cast(),
            )
        })
    }

    /// `x = f(scale * x)`; `f`: 0 identity, 1 silu, 2 sigmoid.
    pub fn activate(&self, x: &mut DeviceBuffer, length: usize, scale: f32, f: u32) -> Result<(), GPUError> {
        self.check_f32(x, length, "activate")?;
        // SAFETY: size checked above; the kernel checks `f`.
        Raw::check(unsafe { ertlm_gpu_activate(self.raw, x.pointer.cast(), length, scale, f as c_int) })
    }

    /// `x[r] *= s[r]` for `rows` rows of `width`.
    pub fn scale_rows(
        &self,
        x: &mut DeviceBuffer,
        s: &DeviceBuffer,
        rows: usize,
        width: usize,
    ) -> Result<(), GPUError> {
        self.check_f32(x, Raw::product(&[rows, width], "scale_rows")?, "scale_rows x")?;
        self.check_f32(s, rows, "scale_rows s")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe { ertlm_gpu_scale_rows(self.raw, x.pointer.cast(), s.pointer.cast(), rows, width) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hyper_mix(
        &self,
        normed: &DeviceBuffer,
        gate: &DeviceBuffer,
        n: usize,
        streams: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let wide: usize = Raw::product(&[n, streams, width], "hyper_mix")?;
        self.check_f32(normed, wide, "hyper_mix normed")?;
        self.check_f32(gate, wide, "hyper_mix gate")?;
        self.check_f32(out, Raw::product(&[n, width], "hyper_mix")?, "hyper_mix output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_hyper_mix(
                self.raw,
                normed.pointer.cast(),
                gate.pointer.cast(),
                Raw::int(n, "n")?,
                Raw::int(streams, "streams")?,
                Raw::int(width, "width")?,
                out.pointer.cast(),
            )
        })
    }

    pub fn hyper_combine(
        &self,
        residual: &mut DeviceBuffer,
        block: &DeviceBuffer,
        weights: &DeviceBuffer,
        n: usize,
        streams: usize,
        width: usize,
    ) -> Result<(), GPUError> {
        self.check_f32(residual, Raw::product(&[n, streams, width], "hyper_combine")?, "hyper_combine residual")?;
        self.check_f32(block, Raw::product(&[n, width], "hyper_combine")?, "hyper_combine block")?;
        self.check_f32(weights, Raw::product(&[n, streams], "hyper_combine")?, "hyper_combine weights")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_hyper_combine(
                self.raw,
                residual.pointer.cast(),
                block.pointer.cast(),
                weights.pointer.cast(),
                Raw::int(n, "n")?,
                Raw::int(streams, "streams")?,
                Raw::int(width, "width")?,
            )
        })
    }

    /// Project one to four tokens through Q8_0 down and injection matrices.
    /// Scale both results by 1/streams, with SiLU on the down result.
    /// Unsupported shapes return false before either output is written.
    pub fn hyper_down_q8(
        &self,
        x: &DeviceBuffer,
        n: usize,
        columns: usize,
        row_bytes: usize,
        [(down, rank, low), (inject, streams, weights)]: [(&DeviceBuffer, usize, &mut DeviceBuffer); 2],
    ) -> Result<bool, GPUError> {
        let what = "hyper_down_q8";
        if n == 0
            || columns == 0
            || rank == 0
            || streams == 0
            || !columns.is_multiple_of(32)
            || row_bytes != Raw::product(&[columns / 32, 34], what)?
        {
            return Err(GPUError::argument(what));
        }
        self.check_f32(x, Raw::product(&[n, columns], what)?, what)?;
        for (w, r, o) in [(down, rank, &*low), (inject, streams, &*weights)] {
            self.owns(w, what)?;
            if w.bytes < Raw::product(&[r, row_bytes], what)? {
                return Err(GPUError::argument(what));
            }
            self.check_f32(o, Raw::product(&[n, r], what)?, what)?;
        }
        let mut done = 0;
        // SAFETY: the two packed matrices and all f32 extents and device
        // identities were checked. The outputs are exclusive.
        Raw::check(unsafe {
            ertlm_gpu_hyper_down_q8(
                self.raw,
                x.pointer.cast(),
                Raw::int(n, what)?,
                Raw::int(columns, what)?,
                row_bytes,
                down.pointer.cast_const(),
                Raw::int(rank, what)?,
                low.pointer.cast(),
                inject.pointer.cast_const(),
                Raw::int(streams, what)?,
                weights.pointer.cast(),
                &mut done,
            )
        })?;
        Ok(done != 0)
    }

    /// A hyper-connection's mix after its up product, without storing the
    /// gate: `out[t, h] = mean_s(normed[t, s, h] * sigmoid(gate[t, s, h]))`
    /// with `gate[t]` = `up` (`streams * width` rows of `columns`, ggml type
    /// `element_type`, `row_bytes` apart) times `x[t]`. Returns false, with
    /// nothing queued, where no kernel takes these arguments.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_up_mix(
        &self,
        element_type: u32,
        up: &DeviceBuffer,
        width: usize,
        columns: usize,
        row_bytes: usize,
        x: &DeviceBuffer,
        n: usize,
        streams: usize,
        normed: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<bool, GPUError> {
        let (elements, bytes) = GPU::type_layout(element_type)?;
        if !columns.is_multiple_of(elements) || row_bytes < Raw::product(&[columns / elements, bytes], "matmul stride")?
        {
            return Err(GPUError::argument("hyper_up_mix: rows are not whole blocks of the type"));
        }
        self.owns(up, "hyper_up_mix weights")?;
        if up.bytes < Raw::product(&[streams, width, row_bytes], "hyper_up_mix weights")? {
            return Err(GPUError::argument("hyper_up_mix: weights smaller than their rows"));
        }
        self.check_f32(x, Raw::product(&[n, columns], "hyper_up_mix")?, "hyper_up_mix input")?;
        self.check_f32(normed, Raw::product(&[n, streams, width], "hyper_up_mix")?, "hyper_up_mix normed")?;
        self.check_f32(out, Raw::product(&[n, width], "hyper_up_mix")?, "hyper_up_mix output")?;
        let mut done: c_int = 0;
        // SAFETY: sizes checked above; `done` is a valid out-pointer.
        Raw::check(unsafe {
            ertlm_gpu_hyper_up_mix(
                self.raw,
                c_int::try_from(element_type).map_err(|_| GPUError::argument("type id"))?,
                up.pointer.cast_const(),
                Raw::int(width, "width")?,
                Raw::int(columns, "columns")?,
                row_bytes,
                x.pointer.cast(),
                Raw::int(n, "n")?,
                Raw::int(streams, "streams")?,
                normed.pointer.cast(),
                out.pointer.cast(),
                &mut done,
            )
        })?;
        Ok(done != 0)
    }

    /// [`GPU::hyper_combine`], then `out` = the residual's rows of `width`
    /// RMS-normalized with their part of `norm` (`streams * width` values),
    /// in one pass.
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
    ) -> Result<(), GPUError> {
        let values: usize = Raw::product(&[n, streams, width], "hyper_combine_norm")?;
        self.check_f32(residual, values, "hyper_combine_norm residual")?;
        self.check_f32(block, Raw::product(&[n, width], "hyper_combine_norm")?, "hyper_combine_norm block")?;
        self.check_f32(weights, Raw::product(&[n, streams], "hyper_combine_norm")?, "hyper_combine_norm weights")?;
        self.check_f32(norm, Raw::product(&[streams, width], "hyper_combine_norm")?, "hyper_combine_norm norm")?;
        self.check_f32(out, values, "hyper_combine_norm output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_hyper_combine_norm(
                self.raw,
                residual.pointer.cast(),
                block.pointer.cast(),
                weights.pointer.cast(),
                Raw::int(n, "n")?,
                Raw::int(streams, "streams")?,
                Raw::int(width, "width")?,
                norm.pointer.cast(),
                eps,
                out.pointer.cast(),
            )
        })
    }

    /// See `ertlm_gpu_ngram_mix`: `inputs` and `scratch` are work buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ngram_mix(
        &self,
        a: NgramArguments,
        key: &DeviceBuffer,
        value: &DeviceBuffer,
        norms: [&DeviceBuffer; 3],
        conv: &DeviceBuffer,
        history: &mut DeviceBuffer,
        hidden: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let w: &str = "ngram_mix";
        let channels: usize = Raw::product(&[a.streams, a.width], w)?;
        let rows: usize = Raw::product(&[a.taps.saturating_sub(1), a.dilation], w)?;
        let new: usize = Raw::product(&[a.n, channels], w)?;
        // (What the kernels hold in an int, beside the arguments themselves.)
        Raw::int(channels, "ngram channels")?;
        Raw::int(rows, "ngram history rows")?;
        Raw::int(Raw::product(&[a.n, a.streams], w)?, "ngram rows")?;
        self.check_f32(key, new, "ngram key")?;
        self.check_f32(value, Raw::product(&[a.n, a.width], w)?, "ngram value")?;
        for norm in norms {
            self.check_f32(norm, channels, "ngram norm")?;
        }
        self.check_f32(conv, Raw::product(&[a.taps, channels], w)?, "ngram conv")?;
        self.check_f32(history, Raw::product(&[rows, channels], w)?, "ngram history")?;
        self.check_f32(hidden, new, "ngram hidden")?;
        let gpu: &Arc<GPU> = history.gpu();
        let gated: DeviceBuffer = gpu.alloc(Raw::product(&[new, 4], w)?)?;
        let inputs: DeviceBuffer = gpu.alloc(Raw::product(&[Raw::sum(&[rows, a.n], w)?, channels, 4], w)?)?;
        // SAFETY: sizes checked above; the work buffers were made to size.
        Raw::check(unsafe {
            ertlm_gpu_ngram_mix(
                self.raw,
                Raw::int(a.n, "n")?,
                Raw::int(a.streams, "streams")?,
                Raw::int(a.width, "width")?,
                Raw::int(a.taps, "taps")?,
                Raw::int(a.dilation, "dilation")?,
                a.eps,
                key.pointer.cast(),
                value.pointer.cast(),
                norms[0].pointer.cast(),
                norms[1].pointer.cast(),
                norms[2].pointer.cast(),
                conv.pointer.cast(),
                history.pointer.cast(),
                gated.pointer.cast(),
                inputs.pointer.cast(),
                hidden.pointer.cast(),
            )
        })
    }

    /// Row indices for [`GPU::gather_rows`] and [`GPU::scatter_rows`]: each
    /// must be below `limit`.
    pub fn upload_rows(self: &Arc<GPU>, rows: &[usize], limit: usize) -> Result<RowIndices, GPUError> {
        if let Some(bad) = rows.iter().find(|r| **r >= limit) {
            return Err(GPUError::argument(&format!("row {bad} of {limit}")));
        }
        Raw::int(rows.len(), "row count")?;
        let mut ints = Vec::new();
        ints.try_reserve_exact(rows.len()).map_err(|_| GPUError::argument("cannot stage row indices"))?;
        for &r in rows {
            ints.push(Raw::int(r, "row")?);
        }
        // The upload owns its copy in the original order. Reuse host
        // storage to detect even non-adjacent duplicate destinations.
        let buffer = self.upload_i32(&ints)?;
        if !ints.is_sorted() {
            ints.sort_unstable();
        }
        let distinct = ints.windows(2).all(|pair| pair[0] != pair[1]);
        Ok(RowIndices { buffer, count: rows.len(), limit, distinct })
    }

    /// `out[i] = x[rows[i]]` for the rows of `width`; `x` has `rows.limit` rows.
    pub fn gather_rows(
        &self,
        x: &DeviceBuffer,
        rows: &RowIndices,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let count: usize = rows.count;
        self.owns(&rows.buffer, "row indices")?;
        self.check_f32(x, Raw::product(&[rows.limit, width], "gather_rows")?, "gather_rows input")?;
        self.check_f32(out, Raw::product(&[count, width], "gather_rows")?, "gather_rows output")?;
        // SAFETY: sizes checked above, the indices when they were made.
        Raw::check(unsafe {
            ertlm_gpu_gather_rows(
                self.raw,
                x.pointer.cast(),
                rows.buffer.pointer.cast(),
                Raw::int(count, "count")?,
                Raw::int(width, "width")?,
                out.pointer.cast(),
            )
        })
    }

    /// `out[rows[i]] = y[i]` for the rows of `width`; `out` has `rows.limit` rows.
    /// Gather can repeat a source. Scatter requires distinct destinations.
    pub fn scatter_rows(
        &self,
        y: &DeviceBuffer,
        rows: &RowIndices,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let count: usize = rows.count;
        self.owns(&rows.buffer, "row indices")?;
        if !rows.distinct {
            return Err(GPUError::argument("scatter_rows: duplicate destination"));
        }
        self.check_f32(y, Raw::product(&[count, width], "scatter_rows")?, "scatter_rows input")?;
        self.check_f32(out, Raw::product(&[rows.limit, width], "scatter_rows")?, "scatter_rows output")?;
        // SAFETY: sizes checked above, the indices when they were made.
        Raw::check(unsafe {
            ertlm_gpu_scatter_rows(
                self.raw,
                y.pointer.cast(),
                rows.buffer.pointer.cast(),
                Raw::int(count, "count")?,
                Raw::int(width, "width")?,
                out.pointer.cast(),
            )
        })
    }

    /// Reduce CPU and GPU rows in exactly the order of the router.
    /// Each present row replaces the corresponding routed device row.
    /// The optional shared expert has its usual device row after the routes.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_rows(
        self: &Arc<Self>,
        slots: &DeviceBuffer,
        weights: &[f32],
        host: &[Option<&[f32]>],
        shared: bool,
        n: usize,
        k: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        const OP: &str = "moe_combine_rows";
        let routes = Raw::product(&[n, k], OP)?;
        let count = Raw::sum(&[routes, if shared { n } else { 0 }], OP)?;
        if weights.len() != count || host.len() != routes || n == 0 || k == 0 || width == 0 {
            return Err(GPUError::argument("moe_combine_rows: invalid route shape"));
        }
        let (tokens, top_k, columns) = (Raw::int(n, OP)?, Raw::int(k, OP)?, Raw::int(width, OP)?);
        self.check_f32(slots, Raw::product(&[count, width], OP)?, "moe_combine_rows slots")?;
        self.check_f32(out, Raw::product(&[n, width], OP)?, "moe_combine_rows output")?;
        let held = host.iter().flatten().count();
        Raw::int(held, OP)?;
        let len = Raw::sum(&[count, routes, Raw::product(&[held, width], OP)?], OP)?;
        // One transfer for the weights, one-based row indices as raw
        // 32-bit words (zero means device), and a dense tail of CPU rows.
        let mut packed = Vec::new();
        packed.try_reserve_exact(len).map_err(|_| GPUError::argument("cannot stage expert rows"))?;
        packed.extend_from_slice(weights);
        packed.resize(count + routes, 0.0);
        let mut next = 0;
        for (index, values) in host.iter().enumerate() {
            if let Some(row) = values {
                if row.len() != width {
                    return Err(GPUError::argument("moe_combine_rows: invalid CPU row"));
                }
                next += 1;
                packed[count + index] = f32::from_bits(next);
                packed.extend_from_slice(row);
            }
        }
        let data = self.upload_f32(&packed)?;
        // SAFETY: all device buffers belong to this context. The table
        // was built here, with a complete row for each nonzero index.
        Raw::check(unsafe {
            ertlm_gpu_moe_combine_rows(
                self.raw,
                slots.pointer.cast(),
                data.pointer.cast(),
                c_int::from(shared),
                tokens,
                top_k,
                columns,
                out.pointer.cast(),
            )
        })
    }

    /// `out[t] = sum_s weights[t, s] * slots[t, s]` for `n` tokens of `k`
    /// slots (slots of weight 0 are skipped, so they need not be written);
    /// with `shared`, `+ weights[n * k + t] * slots[n * k + t]`; with `host`,
    /// `+` one more row per token after those (a sum made elsewhere).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine(
        &self,
        slots: &DeviceBuffer,
        weights: &DeviceBuffer,
        shared: bool,
        host: bool,
        n: usize,
        k: usize,
        width: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        let routed = Raw::product(&[n, k], "moe_combine routes")?;
        let weighted = Raw::sum(&[routed, if shared { n } else { 0 }], "moe_combine weights")?;
        let rows = Raw::sum(&[weighted, if host { n } else { 0 }], "moe_combine rows")?;
        self.check_f32(slots, Raw::product(&[rows, width], "moe_combine")?, "moe_combine slots")?;
        self.check_f32(weights, weighted, "moe_combine weights")?;
        self.check_f32(out, Raw::product(&[n, width], "moe_combine")?, "moe_combine output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_moe_combine(
                self.raw,
                slots.pointer.cast(),
                weights.pointer.cast(),
                c_int::from(shared),
                c_int::from(host),
                Raw::int(n, "n")?,
                Raw::int(k, "k")?,
                Raw::int(width, "width")?,
                out.pointer.cast(),
            )
        })
    }

    pub fn add(&self, x: &mut DeviceBuffer, y: &DeviceBuffer, length: usize) -> Result<(), GPUError> {
        self.check_f32(x, length, "add x")?;
        self.check_f32(y, length, "add y")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe { ertlm_gpu_add(self.raw, x.pointer.cast(), y.pointer.cast(), length) })
    }

    /// `gate = silu(gate) * up`, with a limit clamping both first (see the header).
    pub fn swiglu(
        &self,
        gate: &mut DeviceBuffer,
        up: &DeviceBuffer,
        length: usize,
        limit: Option<f32>,
    ) -> Result<(), GPUError> {
        self.check_f32(gate, length, "swiglu gate")?;
        self.check_f32(up, length, "swiglu up")?;
        if limit.is_some_and(|l| l.is_nan() || l <= 0.0) {
            return Err(GPUError::argument("swiglu: a limit must be positive"));
        }
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_swiglu(self.raw, gate.pointer.cast(), up.pointer.cast(), length, limit.unwrap_or(0.0))
        })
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
    ) -> Result<(), GPUError> {
        self.check_f32(x, Raw::product(&[n, streams, width], "stream_mix")?, "stream_mix x")?;
        self.check_f32(w, Raw::product(&[n, streams], "stream_mix")?, "stream_mix weights")?;
        self.check_f32(out, Raw::product(&[n, width], "stream_mix")?, "stream_mix output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_stream_mix(
                self.raw,
                x.pointer.cast(),
                w.pointer.cast(),
                Raw::int(n, "n")?,
                Raw::int(streams, "streams")?,
                Raw::int(width, "width")?,
                out.pointer.cast(),
            )
        })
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
    ) -> Result<(), GPUError> {
        let w: &str = "stream_post";
        let wide: usize = Raw::product(&[n, streams, width], w)?;
        self.check_f32(block, Raw::product(&[n, width], w)?, "stream_post block")?;
        self.check_f32(x, wide, "stream_post x")?;
        self.check_f32(post, Raw::product(&[n, streams], w)?, "stream_post post")?;
        self.check_f32(comb, Raw::product(&[n, streams, streams], w)?, "stream_post comb")?;
        self.check_f32(out, wide, "stream_post output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_stream_post(
                self.raw,
                block.pointer.cast(),
                x.pointer.cast(),
                post.pointer.cast(),
                comb.pointer.cast(),
                Raw::int(n, "n")?,
                Raw::int(streams, "streams")?,
                Raw::int(width, "width")?,
                out.pointer.cast(),
            )
        })
    }

    /// Copy `width` values of `n` rows between two buffers of rows.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_columns(
        &self,
        src: &DeviceBuffer,
        src_row: usize,
        src_at: usize,
        dst: &mut DeviceBuffer,
        dst_row: usize,
        dst_at: usize,
        n: usize,
        width: usize,
    ) -> Result<(), GPUError> {
        let fits = |buffer: &DeviceBuffer, row: usize, at: usize, what: &str| -> Result<(), GPUError> {
            if n == 0 {
                return Ok(());
            }
            if Raw::sum(&[at, width], what)? > row {
                return Err(GPUError::argument(&format!("{what}: columns beyond the row")));
            }
            self.check_f32(buffer, Raw::sum(&[Raw::product(&[n - 1, row], what)?, at, width], what)?, what)
        };
        fits(src, src_row, src_at, "copy_columns source")?;
        fits(dst, dst_row, dst_at, "copy_columns destination")?;
        // SAFETY: ranges checked above.
        Raw::check(unsafe {
            ertlm_gpu_copy_columns(
                self.raw,
                src.pointer.cast(),
                src_row,
                src_at,
                dst.pointer.cast(),
                dst_row,
                dst_at,
                Raw::int(n, "n")?,
                Raw::int(width, "width")?,
            )
        })
    }

    /// See `ertlm_gpu_heads` in `kernels/ertlm_gpu.h`.
    pub fn heads(
        &self,
        x: &mut DeviceBuffer,
        layout: HeadsLayout,
        norm: HeadsNorm<'_>,
        rope: Option<HeadsRope<'_>>,
    ) -> Result<(), GPUError> {
        let l: HeadsLayout = layout;
        // The kernel runs one block per (token, head).
        Raw::int(Raw::product(&[l.n, l.heads], "heads")?, "heads of all tokens")?;
        if l.stride < l.width && l.heads > 1 {
            return Err(GPUError::argument("heads: heads overlap"));
        }
        if l.n > 0 && l.heads > 0 {
            let last: usize = Raw::sum(
                &[
                    Raw::product(&[l.n - 1, l.row], "heads")?,
                    Raw::product(&[l.heads - 1, l.stride], "heads")?,
                    l.offset,
                    l.width,
                ],
                "heads",
            )?;
            self.check_f32(x, last, "heads input")?;
        }
        let (code, weight, eps): (c_int, *const f32, f32) = match norm {
            HeadsNorm::None => (0, std::ptr::null(), 0.0),
            HeadsNorm::Plain(eps) => (1, std::ptr::null(), eps),
            HeadsNorm::Weighted(w, eps) => {
                self.check_f32(w, l.width, "heads norm weight")?;
                (2, w.pointer.cast(), eps)
            }
        };
        let (frequencies, pairs, rope_offset, interleaved, magnitude, inverse, start): (
            *const f32,
            usize,
            usize,
            bool,
            f32,
            bool,
            usize,
        ) = match &rope {
            Some(r) => {
                self.check_f32(r.inverse_frequencies, r.pairs, "rope frequencies")?;
                if Raw::sum(&[r.offset, Raw::product(&[2, r.pairs], "heads")?], "heads")? > l.width {
                    return Err(GPUError::argument("heads: rope beyond the head"));
                }
                if !(r.magnitude > 0.0 && r.magnitude.is_finite()) {
                    return Err(GPUError::argument("heads: rope magnitude must be positive"));
                }
                (
                    r.inverse_frequencies.pointer.cast(),
                    r.pairs,
                    r.offset,
                    r.interleaved,
                    r.magnitude,
                    r.inverse,
                    r.start,
                )
            }
            None => (std::ptr::null(), 0, 0, false, 1.0, false, 0),
        };
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_heads(
                self.raw,
                x.pointer.cast(),
                Raw::int(l.n, "n")?,
                Raw::int(l.heads, "heads")?,
                Raw::int(l.row, "row")?,
                Raw::int(l.stride, "stride")?,
                Raw::int(l.offset, "offset")?,
                Raw::int(l.width, "width")?,
                code,
                weight,
                eps,
                frequencies,
                Raw::int(pairs, "rope pairs")?,
                Raw::int(rope_offset, "rope offset")?,
                c_int::from(interleaved),
                magnitude,
                c_int::from(inverse),
                Raw::int(start, "start")?,
            )
        })
    }

    /// One Gated DeltaNet step; see `ertlm_gpu_delta_net`.
    pub fn delta_net(
        &self,
        d: DeltaNetArguments<'_>,
        history: &mut DeviceBuffer,
        state: &mut DeviceBuffer,
        scratch: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), GPUError> {
        self.delta_net_checkpoint(d, history, state, scratch, out, None)
    }

    /// As [`GPU::delta_net`], optionally keeping the history and state
    /// after the first token of a two-token verification window.
    pub fn delta_net_checkpoint(
        &self,
        d: DeltaNetArguments<'_>,
        history: &mut DeviceBuffer,
        state: &mut DeviceBuffer,
        scratch: &mut DeviceBuffer,
        out: &mut DeviceBuffer,
        first: Option<(&mut DeviceBuffer, &mut DeviceBuffer)>,
    ) -> Result<(), GPUError> {
        let w: &str = "delta_net";
        let channels: usize = Raw::sum(
            &[Raw::product(&[2, d.key_heads, d.key_dim], w)?, Raw::product(&[d.value_heads, d.value_dim], w)?],
            w,
        )?;
        let inner: usize = Raw::product(&[d.value_heads, d.value_dim], w)?;
        // (What the kernels hold in an int, beside the arguments themselves.)
        Raw::int(channels, "delta_net channels")?;
        Raw::int(Raw::product(&[d.n, 2, d.key_heads], w)?, "delta_net key rows")?;
        Raw::int(Raw::product(&[d.n, d.value_heads], w)?, "delta_net value rows")?;
        self.check_f32(d.qkv, Raw::product(&[d.n, channels], w)?, "qkv")?;
        self.check_f32(d.z, Raw::product(&[d.n, inner], w)?, "z")?;
        self.check_f32(d.alpha, Raw::product(&[d.n, d.value_heads], w)?, "alpha")?;
        self.check_f32(d.beta, Raw::product(&[d.n, d.value_heads], w)?, "beta")?;
        self.check_f32(d.conv, Raw::product(&[d.conv_kernel, channels], w)?, "conv")?;
        self.check_f32(d.a, d.value_heads, "a")?;
        self.check_f32(d.dt_bias, d.value_heads, "dt_bias")?;
        self.check_f32(d.norm, d.value_dim, "norm")?;
        let history_len = Raw::product(&[d.conv_kernel.saturating_sub(1), channels], w)?;
        let state_len = Raw::product(&[d.value_heads, d.key_dim, d.value_dim], w)?;
        self.check_f32(history, history_len, "history")?;
        self.check_f32(state, state_len, "state")?;
        let (first_history, first_state) = match first {
            Some((h, s)) => {
                if d.n != 2 {
                    return Err(GPUError::argument("delta_net: checkpoint requires two tokens"));
                }
                self.check_f32(h, history_len, "checkpoint history")?;
                self.check_f32(s, state_len, "checkpoint state")?;
                (h.pointer.cast(), s.pointer.cast())
            }
            None => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        self.check_f32(scratch, Raw::product(&[d.n, channels], w)?, "scratch")?;
        self.check_f32(out, Raw::product(&[d.n, inner], w)?, "delta_net output")?;
        // SAFETY: sizes checked above.
        Raw::check(unsafe {
            ertlm_gpu_delta_net_checkpoint(
                self.raw,
                Raw::int(d.n, "n")?,
                Raw::int(d.key_heads, "key_heads")?,
                Raw::int(d.value_heads, "value_heads")?,
                Raw::int(d.key_dim, "key_dim")?,
                Raw::int(d.value_dim, "value_dim")?,
                Raw::int(d.conv_kernel, "conv_kernel")?,
                d.eps,
                c_int::from(d.sigmoid_gate),
                d.qkv.pointer.cast(),
                d.z.pointer.cast(),
                d.alpha.pointer.cast(),
                d.beta.pointer.cast(),
                d.conv.pointer.cast(),
                d.a.pointer.cast(),
                d.dt_bias.pointer.cast(),
                d.norm.pointer.cast(),
                history.pointer.cast(),
                state.pointer.cast(),
                scratch.pointer.cast(),
                out.pointer.cast(),
                first_history,
                first_state,
            )
        })
    }
}

impl Drop for GPU {
    fn drop(&mut self) {
        self.trim();
        let chunks: Vec<usize> = std::mem::take(&mut self.arena.lock().unwrap_or_else(|e| e.into_inner()).chunks);
        for chunk in chunks {
            // SAFETY: allocated by ertlm_gpu_alloc on this context; no buffer
            // of the arena outlives the context (each holds it).
            let _ = unsafe { ertlm_gpu_free(self.raw, chunk as *mut c_void) };
        }
        // SAFETY: the context was created by ertlm_gpu_create and is dropped once.
        unsafe { ertlm_gpu_destroy(self.raw) };
    }
}

/// Per-row power-of-two scales for packed matrix-core products.
pub enum RowScales<'a> {
    /// Reuse values produced with the same weights, row order and layout.
    Read(&'a DeviceBuffer),
    /// Initialize one f32 per weight row during this product.
    Write(&'a mut DeviceBuffer),
}

impl DeviceBuffer {
    /// The device address, for tables of pointers that kernels read.
    pub(crate) fn address(&self) -> usize {
        self.pointer as usize
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn len_f32(&self) -> usize {
        self.bytes / 4
    }

    pub fn gpu(&self) -> &Arc<GPU> {
        &self.gpu
    }

    fn host_storage<T: Default + Clone>(count: usize) -> Result<Vec<T>, GPUError> {
        let mut host = Vec::new();
        host.try_reserve_exact(count).map_err(|_| GPUError {
            code: GPUError::OUT_OF_MEMORY,
            message: format!("cannot allocate host memory for {count} downloaded elements"),
        })?;
        host.resize(count, T::default());
        Ok(host)
    }

    /// The buffer's bytes, after everything queued on its GPU.
    pub fn download(&self) -> Result<Vec<u8>, GPUError> {
        let mut host: Vec<u8> = Self::host_storage(self.bytes)?;
        // SAFETY: both sides hold self.bytes bytes.
        Raw::check(unsafe { ertlm_gpu_download(self.gpu.raw, host.as_mut_ptr().cast(), self.pointer, self.bytes) })?;
        Ok(host)
    }

    /// The first `count` f32 values, after everything queued.
    pub fn download_f32(&self, count: usize) -> Result<Vec<f32>, GPUError> {
        self.gpu.check_f32(self, count, "download")?;
        let _ = Raw::product(&[count, 4], "download")?;
        let mut host: Vec<f32> = Self::host_storage(count)?;
        // SAFETY: both sides hold count * 4 bytes.
        Raw::check(unsafe { ertlm_gpu_download(self.gpu.raw, host.as_mut_ptr().cast(), self.pointer, count * 4) })?;
        Ok(host)
    }

    /// Overwrite the bytes from `at` with `data` (queued). It takes a shared
    /// reference: the bytes are device memory, which no host reference
    /// aliases, and a buffer shared by its holders (as a copy ring's slot) is
    /// written by the one that holds it for the purpose.
    pub fn write_bytes_at(&self, at: usize, data: &[u8]) -> Result<(), GPUError> {
        if Raw::sum(&[at, data.len()], "write")? > self.bytes {
            return Err(GPUError::argument("write: the data does not fit"));
        }
        // SAFETY: the range was checked to lie inside the buffer.
        Raw::check(unsafe {
            ertlm_gpu_upload(self.gpu.raw, self.pointer.cast::<u8>().add(at).cast(), data.as_ptr().cast(), data.len())
        })
    }

    /// Overwrite the values from `at` with `data`.
    pub fn write_f32_at(&mut self, at: usize, data: &[f32]) -> Result<(), GPUError> {
        self.gpu.check_f32(self, Raw::sum(&[at, data.len()], "write")?, "write")?;
        // SAFETY: the buffer holds at least at + data.len() values.
        Raw::check(unsafe {
            ertlm_gpu_upload(
                self.gpu.raw,
                self.pointer.cast::<f32>().add(at).cast(),
                data.as_ptr().cast(),
                data.len() * 4,
            )
        })
    }

    /// Overwrite the first values with `data`.
    pub fn write_f32(&mut self, data: &[f32]) -> Result<(), GPUError> {
        self.gpu.check_f32(self, data.len(), "write")?;
        // SAFETY: the buffer holds at least data.len() values.
        Raw::check(unsafe { ertlm_gpu_upload(self.gpu.raw, self.pointer, data.as_ptr().cast(), data.len() * 4) })
    }

    /// Copy `values` f32 from `source` at `from` to this buffer at `to`
    /// (queued on the GPU).
    pub fn copy_f32(&mut self, to: usize, source: &DeviceBuffer, from: usize, values: usize) -> Result<(), GPUError> {
        self.gpu.check_f32(self, Raw::sum(&[to, values], "copy")?, "copy destination")?;
        self.gpu.check_f32(source, Raw::sum(&[from, values], "copy")?, "copy source")?;
        // SAFETY: ranges checked above; the pointers stay inside their buffers.
        Raw::check(unsafe {
            ertlm_gpu_copy(
                self.gpu.raw,
                self.pointer.cast::<u8>().add(to * 4).cast(),
                source.pointer.cast::<u8>().add(from * 4).cast(),
                values * 4,
            )
        })
    }

    /// Copy the first `bytes` of `source` into this buffer (queued).
    pub fn copy_bytes_from(&mut self, source: &DeviceBuffer, bytes: usize) -> Result<(), GPUError> {
        self.gpu.owns(source, "copy source")?;
        if self.bytes < bytes || source.bytes < bytes {
            return Err(GPUError::argument("copy: buffer too small"));
        }
        // SAFETY: both buffers hold at least `bytes` bytes.
        Raw::check(unsafe { ertlm_gpu_copy(self.gpu.raw, self.pointer, source.pointer, bytes) })
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.class == Some(GPU::PERSISTENT) {
            return;
        }
        if *self.behind.get_mut() {
            // A copy alongside the main stream may still be writing it, and
            // the memory goes to later work of the main stream (through the
            // pool below, or after a free that waits for that stream). That
            // work is made to wait for the copies queued so far; the host
            // waits for nothing, unless that cannot be arranged.
            let ordered: bool = self.gpu.record_behind().and_then(|copies| copies.wait_on_gpu()).is_ok();
            if !ordered {
                // SAFETY: the context is live; an error cannot be reported here.
                let _ = unsafe { ertlm_gpu_synchronize_copies(self.gpu.raw) };
            }
        }
        if let Some(class) = self.class {
            let mut pool = self.gpu.pool.lock().unwrap_or_else(|e| e.into_inner());
            // (Written for any limit: with the pool's, there is always room.)
            if BufferPool::LIMIT.checked_sub(pool.cached).is_some_and(|room| class <= room) {
                pool.cached += class;
                pool.free.entry(class).or_default().push(self.pointer as usize);
                return;
            }
        }
        // SAFETY: the pointer came from ertlm_gpu_alloc on this context and is
        // freed once; an error here cannot be reported, and leaks at worst.
        let _ = unsafe { ertlm_gpu_free(self.gpu.raw, self.pointer) };
    }
}

#[cfg(test)]
mod arena_tests {
    use super::{Arena, DeviceBuffer, GPUError};

    #[test]
    fn small_projections_reuse_stranded_tails_without_overlap() {
        let u = Arena::ALIGN;
        let mut arena = Arena { chunks: Vec::new(), tails: vec![(u, 9 * u), (12 * u, 4 * u), (20 * u, 5 * u)] };
        assert_eq!(arena.take(10 * u), None);
        assert_eq!(arena.take(3 * u), Some(12 * u));
        assert_eq!(arena.take(9 * u), Some(u));
        assert_eq!(arena.take(u), Some(15 * u));
        assert_eq!(arena.take(5 * u), Some(20 * u));
        assert_eq!(arena.take(u), None);
        assert_eq!(Arena::size(0).unwrap(), u);
        assert_eq!(Arena::size(u + 1).unwrap(), 2 * u);
        assert!(Arena::size(usize::MAX).is_err());
    }

    #[test]
    fn oversized_host_download_is_an_error() {
        assert_eq!(DeviceBuffer::host_storage::<f32>(usize::MAX).unwrap_err().code, GPUError::OUT_OF_MEMORY);
    }
}
