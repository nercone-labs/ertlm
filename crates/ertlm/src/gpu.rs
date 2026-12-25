mod dense;
mod placement;

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak, mpsc};

use ertlm_gpu::{
    AttentionShape as PagedShape, BlockSelection, DeltaNetArguments, DeviceBuffer, DeviceInfo, DeviceRoutes,
    ExpertGating, ExpertJob, ExpertLists, ExpertRouting, ExpertShape, ExpertWeights, GPU, GPUError, GPUEvent,
    GPUSettings, HeadsLayout, HeadsNorm, KVType, MemoryStatus, NgramArguments, PagePool, PagedIndexer, PagedKV,
    PinnedBuffer, PinnedSource, Product, Registration, Rotation, RowIndices, SharedBuffer,
};
use rayon::prelude::*;

use crate::backend::{
    Activation, AttentionInput, Backend, BlockSelectShape, DeltaNetInput, DeltaNetShape, Device, GateActivation,
    HeadLayout, HeadNorm, HeadRope, LatentTensors, NgramMixInput, SharedExpert,
};
use crate::cpu::CPUBackend;
use crate::errors::EngineError;
use crate::kernels::{CPUKernels, Ops, Rope};
use crate::latent::{IndexInputs, LatentCache, LatentInputs, LatentParams};
use crate::moe::{ExpertBatches, ExpertMatrices, Gating, Route, Routing};
use crate::sparse::BlockIndexer;
use crate::weights::Matrix;
use ertlm_quant::GGMLType;

type MoveOutcome = Copying;
// The three (offset, type, row bytes) entries are gate, up and down.
type ExpertLayout = [(usize, GGMLType, usize); 3];
// Each (token, slot) pair identifies one route in this batch.
type ExpertBatch = (usize, Vec<(usize, usize)>);
type StreamExpert<'a> = (usize, &'a ExpertMatrices, &'a [(usize, usize)]);
type ResidentExpert<'a> = (DeviceExpertParts<'a>, &'a [(usize, usize)]);
type QueuedExpert<'a> = (ExpertShape, DeviceExpertParts<'a>, Vec<usize>, Vec<usize>, Option<f32>);

/// The shared expert writes the last slot of every token, after the routed results.
fn shared_expert_job(
    shape: ExpertShape,
    parts: DeviceExpertParts<'_>,
    n: usize,
    k: usize,
    limit: Option<f32>,
) -> QueuedExpert<'_> {
    (shape, parts, (0..n).collect(), (n * k..n * k + n).collect(), limit)
}

/// The GPU [`Backend`], on whatever device Mibri reaches: through Vulkan,
/// CUDA, HIP or Metal.
///
/// Where the GPU shares the processor's memory, weights stay in the model
/// file, which it reads in place. Else
/// weights go to the GPU's memory while it has room beyond a reserve kept
/// for caches and work buffers; the rest stay in the model file and are
/// computed by the CPU, which reads the activations back for them. The
/// routed experts of each mixture-of-experts layer share what memory is left
/// once the dense weights are placed, and the experts used most are moved
/// into it as the model runs (see [`GPUExperts`]).
pub struct GPUBackend {
    gpu: Arc<GPU>,
    /// Every layer's expert cache, for giving their memory up to passes
    /// that need it (see GPUExperts::give_up).
    expert_caches: Arc<Mutex<Vec<Weak<Mutex<ExpertCache>>>>>,
    /// Computes the weights the GPU does not hold.
    cpu: Arc<CPUBackend>,
    /// Bytes of GPU memory left free when placing weights.
    reserve: usize,
    /// The most experts of one layer to place on the GPU (`None`: as many as fit).
    expert_limit: Option<usize>,
    /// Store 16-bit float matrices as Q8_0 (see [`crate::backend::GPUOptions`]).
    compact_weights: bool,
    keep_bytes: usize,
    /// Pin the experts' memory: `None` decides by the size of the RAM.
    pin_experts: Option<bool>,
    /// Queues expert copies to the mover thread (started at the first move),
    /// and the thread, joined when the backend is dropped.
    mover: Mutex<Option<(mpsc::Sender<Move>, std::thread::JoinHandle<()>)>>,
    /// Rope frequency tables, uploaded once each.
    ropes: Mutex<HashMap<Vec<u32>, Arc<DeviceBuffer>>>,
    /// How key/value caches store keys and values.
    kv_type: KVType,
    /// Device memory that key/value pages leave free (see
    /// [`crate::backend::GPUOptions::kv_floor`]).
    kv_floor: usize,
    /// Positions of key/value cache to leave device memory for (see
    /// [`crate::backend::GPUOptions::kv_positions`]).
    kv_positions: usize,
    /// Bytes of key/value cache the experts leave device memory for
    /// (Backend::plan_kv_cache, before the cap at half the room).
    kv_planned: Mutex<usize>,
    /// The planned bytes of each page size (Backend::plan_kv_cache).
    kv_plans: Mutex<HashMap<usize, usize>>,
    /// Device memory the experts left for key/value caches (the plan after
    /// the cap; 0 before experts are placed), shared out to the page pools
    /// as their budgets (PagePool::set_budget).
    kv_set_aside: Mutex<usize>,
    /// Tokens of the longest pass (see
    /// [`crate::backend::GPUOptions::prefill_tokens`]).
    prefill_tokens: usize,
    /// Pages of key/value caches and indexers, by page size.
    pools: Mutex<HashMap<usize, Arc<PagePool>>>,
    /// See [`CopyRing`].
    ring: Mutex<CopyRing>,
    /// The ends of the latest mixture-of-experts calls routed on the GPU,
    /// oldest first (see [`GPUBackend::MOE_AHEAD`]).
    moe_queued: Mutex<VecDeque<GPUEvent>>,
    /// Bytes of pinned memory held by matrices left in host memory.
    host_pinned: Arc<AtomicUsize>,
    /// See [`crate::backend::GPUOptions::copy_tokens`].
    copy_tokens: usize,
    /// Per operation: calls and seconds (see [`crate::backend::GPUOptions::profile`]).
    profile: Option<Mutex<HashMap<&'static str, (u64, f64)>>>,
}

/// `len` f32 values on the GPU.
pub struct GPUTensor {
    buffer: DeviceBuffer,
    len: usize,
}

/// A weight matrix in its file's element type: on the GPU, or left in the
/// model file when the GPU has no room for it.
pub enum GPUWeight {
    Device(DeviceMatrix),
    Host(HostMatrix),
}

/// A matrix the GPU does not hold: the CPU computes its products for a few
/// tokens, and for more (see [`crate::backend::GPUOptions::copy_tokens`]) it is copied to
/// the GPU for the call, which takes the bus a fraction of the time the CPU
/// takes to compute them.
pub struct HostMatrix {
    /// How the GPU gets it (`None`: it cannot, and the CPU computes it).
    /// Before `matrix`, which holds the model file's mapping: fields drop in
    /// order, and the memory is unpinned before the mapping can go.
    copy: Option<HostCopy>,
    /// Its share of [`GPUBackend::host_pinned`], held only to be given back
    /// when dropped.
    #[allow(dead_code)]
    pinned: Option<PinnedShare>,
    matrix: Matrix,
    /// The rows before those of `matrix`, if the GPU holds them (see [`dense`]).
    front: Option<DeviceMatrix>,
}

/// Bytes counted in a shared total of pinned memory while held.
struct PinnedShare {
    total: Arc<AtomicUsize>,
    bytes: usize,
}

impl Drop for PinnedShare {
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// The source of a [`HostMatrix`]'s copies to the GPU.
enum HostCopy {
    /// Its bytes in the model file, pinned there (`None`: they could not
    /// be, and go through staging memory).
    File(Option<Arc<Registration>>),
    /// Its compacted (Q8_0) form in pinned memory (see GPUBackend::compacts).
    Compacted(PinnedBuffer),
}

/// A weight matrix on the GPU.
pub struct DeviceMatrix {
    buffer: SharedBuffer,
    element_type: u32,
    rows: usize,
    columns: usize,
    row_bytes: usize,
}

/// The convolution history and recurrent state of a Gated DeltaNet layer:
/// on the GPU, or (a parked copy) in host memory until it is next used.
pub enum GPURecurrentState {
    Device { history: Box<DeviceBuffer>, state: Box<DeviceBuffer> },
    Host { history: Vec<f32>, state: Vec<f32> },
}

/// The routed experts of one layer: every expert's weights in the model
/// file, and the ones in GPU memory.
///
/// The layer has a fixed number of slots on the GPU, each the memory of one
/// expert. Each call's choices are counted (as one token's, with a slow
/// decay, so the counts follow the answers being generated); every [`GPUExperts::REBALANCE`] calls the most used
/// experts that are not on the GPU replace the least used ones that are,
/// when they are used clearly more (by [`GPUExperts::MARGIN`]).
///
/// A move does not stop the model: the slot is taken out of use at once,
/// and a thread of the backend copies the new expert into it on a stream of
/// its own, after the work already queued that may read the slot (an event
/// marks it). The slot is used again once its copy is done.
pub struct GPUExperts {
    /// The experts' memory in the model file, pinned for copies straight
    /// from it (when the backend pins experts; see GPUOptions::pin_experts).
    /// Declared first so that it is dropped (unpinned) before the matrices,
    /// whose file mapping it lies in.
    pinned: Arc<PinnedExperts>,
    matrices: Vec<ExpertMatrices>,
    cache: Arc<Mutex<ExpertCache>>,
    /// Experts copied ahead for the next call (see Backend::prepare_experts).
    prefetch: Mutex<Option<Prefetch>>,
}

/// Where a layer's experts can be copied to the GPU from directly: the
/// model file's memory, pinned in place, for the matrices kept as they are;
/// and, for the matrices the GPU stores compacted (16-bit floats as Q8_0),
/// a compacted copy in pinned memory, made at load.
#[derive(Default)]
struct PinnedExperts {
    registrations: Vec<Arc<Registration>>,
    /// The compacted copy, and per expert the offsets of its gate, up and
    /// down in it (`usize::MAX` for a matrix kept as it is).
    compacted: Option<(PinnedBuffer, Vec<[usize; 3]>)>,
}

impl PinnedExperts {
    fn is_empty(&self) -> bool {
        self.registrations.is_empty() && self.compacted.is_none()
    }

    /// The pinned source of matrix `part` (0 gate, 1 up, 2 down) of expert
    /// `e`, `m`, of `bytes` as the GPU stores it, if it has one.
    fn source<'a>(&'a self, e: usize, part: usize, m: &'a Matrix, bytes: usize) -> Option<PinnedSource<'a>> {
        if let Some((buffer, offsets)) = &self.compacted
            && let Some(at) = offsets.get(e).map(|o| o[part]).filter(|at| *at != usize::MAX)
        {
            return Some(PinnedSource::Buffer(buffer, at, bytes));
        }
        let data: &[u8] = m.bytes();
        (data.len() == bytes).then_some(())?;
        self.registrations.iter().find(|r| r.holds(data)).map(|r| PinnedSource::Registered(r, data))
    }
}

/// Experts not held by the GPU, copied for one call ahead of it: their
/// indices, one buffer laid out as GPUBackend::stream_layout makes it, and
/// the event that completes with the copy.
struct Prefetch {
    /// Increasing expert IDs, parallel to the packed layouts.
    experts: Vec<usize>,
    layout: Vec<ExpertLayout>,
    memory: Arc<DeviceBuffer>,
    done: Copying,
    /// Whether `experts` are all the experts the GPU did not hold.
    complete: bool,
    /// The ring slot `memory` is, given back when the copy ahead is dropped
    /// (see CopyRing).
    slot: Option<(Arc<GPU>, Arc<SlotState>)>,
}

impl Drop for Prefetch {
    /// The slot is free for the next copy once the work queued so far (which
    /// read the experts) is done: that work's end is recorded now.
    fn drop(&mut self) {
        // Nothing writes to the memory after this.
        let _ = self.done.wait();
        if let Some((gpu, state)) = self.slot.take() {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            s.released = gpu.event().ok();
            s.busy = false;
        }
    }
}

/// GPU memory that the experts' copies ahead of prompt layers go to, one
/// slot per layer, reused from layer to layer. A copy into a slot waits for
/// the end of the work that last read it (recorded when its Prefetch was
/// dropped) and nothing else, so the copies run alongside the layers' work
/// however far ahead of the GPU the host has queued it; memory taken per copy
/// instead had to wait for all the work queued before it (it may be memory
/// that work frees), which held each layer's copy back until the GPU
/// reached the layer (see GPUBackend::RING_SLOTS).
#[derive(Default)]
struct CopyRing {
    slots: Vec<(Arc<DeviceBuffer>, Arc<SlotState>)>,
}

/// A ring slot's state: held by a Prefetch, and the end of the work that last
/// read it.
type SlotState = Mutex<SlotUse>;

#[derive(Default)]
struct SlotUse {
    busy: bool,
    released: Option<GPUEvent>,
}

/// The blocks of slots of a layer: `count` slots in blocks of `group`.
#[derive(Default)]
struct BlockPlan {
    layout: [SlotMatrix; 3],
    slot_bytes: usize,
    count: usize,
    group: usize,
}

/// The memory of one expert: its gate, up and down matrices' places in
/// blocks of its layer (see ExpertCache), each freed once no slot uses it.
struct DeviceExpert {
    blocks: [Arc<SharedBuffer>; 3],
    /// Gate, up and down.
    matrices: [SlotMatrix; 3],
}

/// Where one matrix of an expert lies in a slot, and its layout.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct SlotMatrix {
    offset: usize,
    element_type: u32,
    rows: usize,
    columns: usize,
    row_bytes: usize,
}

/// A matrix in GPU memory: its buffer, where it starts in it, and its layout.
#[derive(Clone, Copy)]
struct MatrixRef<'a> {
    buffer: &'a DeviceBuffer,
    offset: usize,
    element_type: u32,
    rows: usize,
    columns: usize,
    row_bytes: usize,
}

impl DeviceMatrix {
    fn view(&self) -> MatrixRef<'_> {
        MatrixRef {
            buffer: &self.buffer,
            offset: 0,
            element_type: self.element_type,
            rows: self.rows,
            columns: self.columns,
            row_bytes: self.row_bytes,
        }
    }
}

/// The matrices of an expert, wherever they are held.
#[derive(Clone, Copy)]
struct DeviceExpertParts<'a> {
    gate: MatrixRef<'a>,
    up: MatrixRef<'a>,
    down: MatrixRef<'a>,
}

impl DeviceExpertParts<'_> {
    /// The shape of an expert of these matrices, if they are laid out as the
    /// expert kernels read them (gate and up alike, rows of whole blocks).
    fn shape(&self) -> Option<ExpertShape> {
        let (hidden, ff) = (self.gate.columns, self.gate.rows);
        let shape = ExpertShape { hidden, ff, gate_type: self.gate.element_type, down_type: self.down.element_type };
        let dense = |m: &MatrixRef<'_>| {
            GPU::type_layout(m.element_type).is_ok_and(|(elements, bytes)| m.row_bytes == m.columns / elements * bytes)
        };
        let fits = GPU::takes_experts(shape)
            && (self.up.rows, self.up.columns, self.up.element_type) == (ff, hidden, self.gate.element_type)
            && (self.down.rows, self.down.columns) == (hidden, ff)
            && dense(&self.gate)
            && dense(&self.up)
            && dense(&self.down);
        fits.then_some(shape)
    }

    fn weights(&self) -> ExpertWeights<'_> {
        ExpertWeights {
            gate: self.gate.buffer,
            up: self.up.buffer,
            down: self.down.buffer,
            offsets: [self.gate.offset, self.up.offset, self.down.offset],
        }
    }
}

struct ExpertCache {
    slots: Vec<Slot>,
    /// For each expert, the slot holding it, once its copy is done.
    resident: Vec<Option<usize>>,
    counts: Vec<f64>,
    calls: u64,
    /// The slots' memory is blocks of `group` slots of `layout` (the last
    /// one fewer), `slot_bytes` apart; each given up whole (its slots'
    /// memory `None`) to passes that need the room, the last first, and
    /// taken again when there is room.
    layout: [SlotMatrix; 3],
    slot_bytes: usize,
    group: usize,
}

/// GPU memory for one expert (`None` while its layer's block is given up).
struct Slot {
    memory: Option<Arc<DeviceExpert>>,
    /// The expert it holds, ready to use.
    holds: Option<usize>,
    /// The expert being copied into it, and the copy's outcome once queued.
    moving: Option<(usize, MoveOutcome)>,
}

/// Experts on their way to the GPU: the copy's event, once it is queued.
type Copying = Arc<OnceLock<Result<GPUEvent, EngineError>>>;

/// Reports a panic of a copying thread to those who wait for the copy.
struct Report(Copying);

impl Drop for Report {
    fn drop(&mut self) {
        self.0.get_or_init(|| Err(EngineError::Device("copying experts to the GPU panicked".into())));
    }
}

/// Experts of the model file to be written to device memory through host
/// memory that the GPU copies from.
struct ExpertStream {
    gpu: Arc<GPU>,
    cpu: Arc<CPUBackend>,
    /// Rows of a matrix, whether they are stored as Q8_0, and their place.
    pieces: Vec<(Matrix, bool, Range<usize>)>,
    after: GPUEvent,
}

impl ExpertStream {
    /// Bytes of a piece at most (or one row): the threads take pieces in turn.
    const PIECE: usize = 1 << 20;

    fn copy(&self, memory: &DeviceBuffer) -> Result<GPUEvent, EngineError> {
        let places: Vec<Range<usize>> = self.pieces.iter().map(|(_, _, place)| place.clone()).collect();
        let done = self.gpu.stream_behind(memory, &places, Some(&self.after), |parts| {
            let write = |(piece, part): &mut (usize, &mut [u8])| match &self.pieces[*piece] {
                (rows, true, _) => GPUBackend::compact_into(rows, part, None),
                (rows, false, _) => Ops::copy_streaming(part, rows.bytes()),
            };
            // A single worker may be the one that waits for this copy.
            if self.cpu.kernels().threads() > 1 {
                self.cpu.kernels().install(|| parts.par_iter_mut().for_each(write));
            } else {
                parts.iter_mut().for_each(write);
            }
        })?;
        Ok(done)
    }

    /// Copy on a thread of its own, so that this one can queue work meanwhile.
    fn copy_ahead(self, memory: Arc<DeviceBuffer>) -> Result<Copying, EngineError> {
        let copying = Copying::default();
        let report = Report(Arc::clone(&copying));
        std::thread::Builder::new()
            .name("ertlm-experts".into())
            .spawn(move || {
                let done = self.copy(&memory);
                report.0.get_or_init(|| done);
            })
            .map_err(|e| EngineError::Device(format!("starting a thread to copy experts: {e}")))?;
        Ok(copying)
    }
}

/// A copy of an expert into a slot, for the backend's mover thread.
struct Move {
    /// Pinned memory the expert may lie in (dropped before the expert's mapping).
    pinned: Arc<PinnedExperts>,
    /// The expert's index in its layer.
    index: usize,
    expert: ExpertMatrices,
    slot: Arc<DeviceExpert>,
    /// Completes once the work that may read the slot's old expert has run.
    after: Arc<GPUEvent>,
    outcome: MoveOutcome,
}

impl From<GPUError> for EngineError {
    fn from(e: GPUError) -> EngineError {
        EngineError::Device(e.to_string())
    }
}

impl GPUBackend {
    /// The GPUs of this machine, the best first (see [`GPU::devices`]).
    pub fn devices() -> Vec<DeviceInfo> {
        GPU::devices()
    }

    /// Open a GPU, as `settings` say; `kernels` compute what does not fit on it, and `reserve`
    /// bytes are kept free for caches and work buffers.
    pub fn open(
        device: &DeviceInfo,
        kernels: CPUKernels,
        reserve: usize,
        settings: GPUSettings,
    ) -> Result<GPUBackend, EngineError> {
        let gpu: Arc<GPU> = GPU::open(device, settings)?;
        let expert_caches: Arc<Mutex<Vec<Weak<Mutex<ExpertCache>>>>> = Arc::new(Mutex::new(Vec::new()));
        let caches: Arc<Mutex<Vec<Weak<Mutex<ExpertCache>>>>> = Arc::clone(&expert_caches);
        // More than is missing: a pass that runs short again waits for the
        // GPU at every allocation that does not fit.
        gpu.set_reclaim(Some(Box::new(move |missing: usize| {
            GPUExperts::give_up(&caches, missing.saturating_add(GPUExperts::GIVE_UP_EXTRA))
        })));
        Ok(GPUBackend {
            gpu,
            expert_caches,
            cpu: Arc::new(CPUBackend::new(kernels)),
            reserve,
            expert_limit: None,
            compact_weights: false,
            keep_bytes: 0,
            pin_experts: Some(false),
            mover: Mutex::new(None),
            ropes: Mutex::new(HashMap::new()),
            kv_type: KVType::F16,
            kv_floor: Device::DEFAULT_KV_FLOOR,
            kv_positions: 0,
            kv_planned: Mutex::new(0),
            kv_plans: Mutex::new(HashMap::new()),
            kv_set_aside: Mutex::new(0),
            prefill_tokens: Device::RESERVE_TOKENS,
            pools: Mutex::new(HashMap::new()),
            ring: Mutex::new(CopyRing::default()),
            moe_queued: Mutex::new(VecDeque::new()),
            host_pinned: Arc::new(AtomicUsize::new(0)),
            copy_tokens: Device::DEFAULT_COPY_TOKENS,
            profile: None,
        })
    }

    /// Store key/value caches as `kv_type`, and give them device memory
    /// while more than `floor` bytes stay free (pinned host memory after).
    pub fn with_kv_cache(mut self, kv_type: KVType, floor: usize) -> GPUBackend {
        self.kv_type = kv_type;
        self.kv_floor = floor;
        self
    }

    /// Leave device memory for `positions` positions of key/value cache when
    /// placing weights (see [`crate::backend::GPUOptions::kv_positions`]).
    pub fn with_kv_positions(mut self, positions: usize) -> GPUBackend {
        self.kv_positions = positions;
        self
    }

    /// Leave experts' memory for the temporaries of passes of `tokens`
    /// beyond what the reserve covers (see
    /// [`crate::backend::GPUOptions::prefill_tokens`]).
    pub fn with_prefill_tokens(mut self, tokens: usize) -> GPUBackend {
        self.prefill_tokens = tokens;
        self
    }

    /// The pool of pages of `bytes`.
    fn page_pool(&self, bytes: usize) -> Result<Arc<PagePool>, EngineError> {
        let mut pools = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = pools.get(&bytes) {
            return Ok(Arc::clone(pool));
        }
        let pool: Arc<PagePool> = PagePool::new(&self.gpu, bytes, self.kv_floor)?;
        // The pool's share of what the experts left for caches.
        let planned: usize = *self.kv_planned.lock().unwrap_or_else(|e| e.into_inner());
        let own: usize = self.kv_plans.lock().unwrap_or_else(|e| e.into_inner()).get(&bytes).copied().unwrap_or(0);
        let set_aside: usize = *self.kv_set_aside.lock().unwrap_or_else(|e| e.into_inner());
        if planned > 0 {
            pool.set_budget(((set_aside as u128 * own as u128) / planned as u128) as usize);
        }
        pools.insert(bytes, Arc::clone(&pool));
        Ok(pool)
    }

    /// Time every operation (see [`crate::backend::GPUOptions::profile`]).
    pub fn with_profile(mut self, profile: bool) -> GPUBackend {
        self.profile = profile.then(|| Mutex::new(HashMap::new()));
        self
    }

    /// Run `f` as operation `name`: when profiling, wait for the GPU before
    /// and after and count the time.
    fn timed<T>(&self, name: &'static str, f: impl FnOnce() -> Result<T, EngineError>) -> Result<T, EngineError> {
        let Some(profile) = &self.profile else { return f() };
        self.gpu.synchronize()?;
        let started: std::time::Instant = std::time::Instant::now();
        let result: Result<T, EngineError> = f();
        self.gpu.synchronize()?;
        let seconds: f64 = started.elapsed().as_secs_f64();
        let mut table = profile.lock().unwrap_or_else(|e| e.into_inner());
        let entry: &mut (u64, f64) = table.entry(name).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += seconds;
        result
    }

    /// Place at most `limit` experts of each layer on the GPU, however many fit.
    pub fn with_expert_limit(mut self, limit: Option<usize>) -> GPUBackend {
        self.expert_limit = limit;
        self
    }

    /// Pin the experts' memory in the model file for copies straight from
    /// it: always, never, or (`None`) when the RAM is large enough.
    pub fn with_pinned_experts(mut self, pin: Option<bool>) -> GPUBackend {
        self.pin_experts = pin;
        self
    }

    /// Tokens from which a product of a matrix left in host memory runs on
    /// the GPU (see [`crate::backend::GPUOptions::copy_tokens`]).
    pub fn with_copy_tokens(mut self, tokens: usize) -> GPUBackend {
        self.copy_tokens = tokens;
        self
    }

    /// Store 16-bit float matrices as Q8_0 in GPU memory.
    pub fn with_compact_weights(mut self, compact: bool) -> GPUBackend {
        self.compact_weights = compact;
        self
    }

    pub(crate) fn with_keep_bytes(mut self, limit: usize) -> GPUBackend {
        self.keep_bytes = limit;
        self
    }

    pub fn gpu(&self) -> &Arc<GPU> {
        &self.gpu
    }

    /// Device memory weights may still take.
    fn room(&self) -> Result<usize, EngineError> {
        let (free, _) = self.gpu.memory();
        Ok(free.saturating_sub(self.reserve))
    }

    /// Device memory experts may take: the room, less the planned key/value
    /// cache and the temporaries of passes longer than the reserve covers
    /// (at most half of it together). Dense weights do not give way: they
    /// are read for every token, and one in host memory costs more than the
    /// memory it would make.
    fn expert_room(&self) -> Result<usize, EngineError> {
        let room: usize = self.room()?;
        let planned: usize = *self.kv_planned.lock().unwrap_or_else(|e| e.into_inner());
        let left: usize = planned.saturating_add(self.extra_work()).min(room / 2);
        *self.kv_set_aside.lock().unwrap_or_else(|e| e.into_inner()) =
            left.saturating_sub(self.extra_work()).min(planned);
        Ok(room - left)
    }

    /// Temporaries of the longest pass beyond what the reserve covers.
    /// Passes longer than [`GPUBackend::PLACED_PASS_TOKENS`] take the rest
    /// of their room from the experts when they run (GPUExperts::give_up),
    /// so that generation keeps those experts.
    fn extra_work(&self) -> usize {
        if self.is_unified() {
            return 0; // Passes are short there (see pass_tokens).
        }
        self.prefill_tokens
            .min(GPUBackend::PLACED_PASS_TOKENS)
            .saturating_sub(Device::RESERVE_TOKENS)
            .saturating_mul(GPUBackend::TEMPORARY_PER_TOKEN)
    }

    fn rope_table(&self, rope: &Rope) -> Result<Arc<DeviceBuffer>, EngineError> {
        let key: Vec<u32> = rope.inverse_frequencies().iter().map(|f| f.to_bits()).collect();
        let mut ropes = self.ropes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(table) = ropes.get(&key) {
            return Ok(Arc::clone(table));
        }
        let table: Arc<DeviceBuffer> = Arc::new(self.gpu.upload_f32(rope.inverse_frequencies())?);
        ropes.insert(key, Arc::clone(&table));
        Ok(table)
    }

    /// `rope` with its table of frequencies.
    fn rotation<'a>(rope: &Rope, table: &'a DeviceBuffer) -> Rotation<'a> {
        Rotation {
            inverse_frequencies: table,
            pairs: rope.dimensions / 2,
            offset: rope.offset,
            interleaved: rope.interleaved,
            magnitude: rope.magnitude(),
        }
    }

    /// Whether to pin the experts' memory (see GPUOptions::pin_experts):
    /// as configured, or, by default, when what stays unpinned is at least
    /// [`GPUBackend::UNPINNED_RAM`] and a quarter of the RAM (Linux, whose
    /// total memory is known; elsewhere not by default).
    fn pins(&self, layers: &[Vec<ExpertMatrices>]) -> bool {
        if let Some(pin) = self.pin_experts {
            return pin;
        }
        // Pinned: the file's memory, or the compacted copy, of every matrix,
        // besides the matrices left in host memory pinned already.
        let bytes: usize =
            layers.iter().flatten().flat_map(|e| [&e.gate, &e.up, &e.down]).map(|m| self.device_bytes(m)).sum();
        GPUBackend::ram_allows_pinning(bytes.saturating_add(self.host_pinned.load(Ordering::Relaxed)))
    }

    /// Pin the memory of one layer's experts (each merged tensor whole), for
    /// copies straight from it; for the matrices the GPU stores compacted,
    /// make their compacted copy in pinned memory. Pinning is only an
    /// optimisation: what cannot be pinned is copied through staging memory.
    fn register_experts(&self, experts: &[ExpertMatrices]) -> PinnedExperts {
        let Some(first) = experts.first() else { return PinnedExperts::default() };
        let mut pinned: PinnedExperts = PinnedExperts::default();
        let parts: [fn(&ExpertMatrices) -> &Matrix; 3] = [|e| &e.gate, |e| &e.up, |e| &e.down];
        for part in parts {
            if self.compacts(part(first)) {
                continue;
            }
            // The experts of one merged tensor lie one after another, and
            // are pinned as one range. (Matrices that do not are not pinned:
            // the range from the first to the last would hold memory that
            // is none of theirs.)
            let Some(data) = GPUBackend::contiguous(experts.iter().map(part)) else { continue };
            // SAFETY: the range lies in the model file's mapping, which the
            // registration keeps mapped and nothing writes to.
            if let Ok(r) = unsafe { self.gpu.register(data, Some(part(first).owner())) } {
                pinned.registrations.push(r);
            }
        }
        if experts.iter().any(|e| [&e.gate, &e.up, &e.down].iter().any(|m| self.compacts(m))) {
            pinned.compacted = self.compact_experts(experts).ok();
        }
        pinned
    }

    /// Every expert of a layer on the GPU without a copy, where it uses the
    /// processor's memory and has room to; none of them ever moves.
    fn experts_in_place(
        &self,
        experts: &[ExpertMatrices],
        room: usize,
    ) -> Result<Option<Arc<Mutex<ExpertCache>>>, EngineError> {
        let parts: [fn(&ExpertMatrices) -> &Matrix; 3] = [|e| &e.gate, |e| &e.up, |e| &e.down];
        let mut blocks: Vec<(Arc<SharedBuffer>, usize)> = Vec::with_capacity(3);
        for part in parts {
            let Some(data) = GPUBackend::contiguous(experts.iter().map(part)) else { return Ok(None) };
            let Some(buffer) = self.in_place(data, part(&experts[0]), room)? else { return Ok(None) };
            blocks.push((Arc::new(buffer), data.as_ptr() as usize));
        }
        let [(gate, g), (up, u), (down, d)] = &blocks[..] else { return Ok(None) };
        let place = |m: &Matrix, start: usize| SlotMatrix {
            offset: m.bytes().as_ptr() as usize - start,
            element_type: m.element_type.id(),
            rows: m.rows,
            columns: m.columns,
            row_bytes: m.row_bytes,
        };
        let slots: Vec<Slot> = experts
            .iter()
            .enumerate()
            .map(|(e, m)| {
                let blocks = [gate, up, down].map(Arc::clone);
                let matrices = [place(&m.gate, *g), place(&m.up, *u), place(&m.down, *d)];
                Slot { memory: Some(Arc::new(DeviceExpert { blocks, matrices })), holds: Some(e), moving: None }
            })
            .collect();
        let count: usize = experts.len();
        let layout: [SlotMatrix; 3] = [SlotMatrix { offset: 0, element_type: 0, rows: 0, columns: 0, row_bytes: 0 }; 3];
        // (Not listed among the caches that give memory up: it is the file's.)
        Ok(Some(Arc::new(Mutex::new(ExpertCache {
            slots,
            resident: (0..count).map(Some).collect(),
            counts: vec![0.0; count],
            calls: 0,
            layout,
            slot_bytes: 0,
            group: count,
        }))))
    }

    /// The memory of `matrices` as one slice, if each begins where the one
    /// before ends, in the same mapping.
    fn contiguous<'a>(mut matrices: impl Iterator<Item = &'a Matrix>) -> Option<&'a [u8]> {
        let (map, first) = matrices.next()?.mapped_range();
        let mut end: usize = first.end;
        for matrix in matrices {
            let (other, range) = matrix.mapped_range();
            if !std::ptr::eq(other, map) || range.start != end {
                return None;
            }
            end = range.end;
        }
        (end > first.start).then(|| &map[first.start..end])
    }

    /// The compacted (Q8_0) copy of the experts' 16-bit float matrices in
    /// pinned memory, and each matrix's offset in it (see PinnedExperts).
    fn compact_experts(&self, experts: &[ExpertMatrices]) -> Result<(PinnedBuffer, Vec<[usize; 3]>), EngineError> {
        let mut offsets: Vec<[usize; 3]> = Vec::with_capacity(experts.len());
        let mut bytes: usize = 0;
        for e in experts {
            let mut at: [usize; 3] = [usize::MAX; 3];
            for (o, m) in at.iter_mut().zip([&e.gate, &e.up, &e.down]) {
                if self.compacts(m) {
                    *o = bytes;
                    bytes += m.rows * GPUBackend::q8_row_bytes(m.columns);
                }
            }
            offsets.push(at);
        }
        let mut buffer: PinnedBuffer = self.gpu.pinned(bytes)?;
        let mut parts: Vec<(&Matrix, &mut [u8])> = Vec::new();
        // SAFETY: nothing was copied from the new buffer yet.
        let mut rest: &mut [u8] = unsafe { buffer.as_mut_slice() }?;
        for e in experts {
            for m in [&e.gate, &e.up, &e.down] {
                if self.compacts(m) {
                    let (part, tail) =
                        std::mem::take(&mut rest).split_at_mut(m.rows * GPUBackend::q8_row_bytes(m.columns));
                    parts.push((m, part));
                    rest = tail;
                }
            }
        }
        self.cpu.kernels().install(|| {
            parts.par_iter_mut().for_each(|(m, part)| {
                GPUBackend::compact_into(m, part, None);
            });
        });
        Ok((buffer, offsets))
    }

    /// Whether the GPU uses the processor's memory, and so the model file in
    /// place.
    pub fn is_unified(&self) -> bool {
        self.gpu.info().unified_memory
    }

    /// Whether `m` is stored as Q8_0 on the GPU (never where the file is
    /// used in place).
    fn compacts(&self, m: &Matrix) -> bool {
        self.compact_weights
            && !self.is_unified()
            && !m.preserve_type
            && GPUBackend::compactable(m)
            && m.bytes().len() > self.keep_bytes
    }

    /// Whether `m` is a matrix of 16-bit floats in whole Q8_0 blocks.
    fn compactable(m: &Matrix) -> bool {
        matches!(m.element_type, GGMLType::BF16 | GGMLType::F16)
            && m.columns.is_multiple_of(GGMLType::Q8_0.layout().elements)
    }

    /// Bytes `m` takes in GPU memory.
    fn device_bytes(&self, m: &Matrix) -> usize {
        if self.compacts(m) { m.rows * GPUBackend::q8_row_bytes(m.columns) } else { m.bytes().len() }
    }

    /// The layout of a slot holding any expert of `matrices` (gate, up and
    /// down as the GPU stores them, each 256-byte aligned) and its bytes;
    /// `None` when the experts differ.
    fn slot_layout(&self, matrices: &[ExpertMatrices]) -> Option<([SlotMatrix; 3], usize)> {
        let of = |e: &ExpertMatrices| -> ([SlotMatrix; 3], usize) {
            let mut at: usize = 0;
            let layout: [SlotMatrix; 3] = [&e.gate, &e.up, &e.down].map(|m| {
                let (element_type, row_bytes) = if self.compacts(m) {
                    (GGMLType::Q8_0, GPUBackend::q8_row_bytes(m.columns))
                } else {
                    (m.element_type, m.row_bytes)
                };
                let slot = SlotMatrix {
                    offset: at,
                    element_type: element_type.id(),
                    rows: m.rows,
                    columns: m.columns,
                    row_bytes,
                };
                at += (m.rows * row_bytes).next_multiple_of(256);
                slot
            });
            (layout, at)
        };
        let first = of(matrices.first()?);
        matrices.iter().all(|e| of(e) == first).then_some(first)
    }

    fn q8_row_bytes(columns: usize) -> usize {
        let layout = GGMLType::Q8_0.layout();
        columns / layout.elements * layout.bytes
    }

    /// The bytes of `m` as the GPU stores it, the rows quantized in
    /// parallel on `kernels` when `compact` (see [`GPUBackend::compacts`]).
    fn stored<'a>(compact: bool, m: &'a Matrix, kernels: Option<&CPUKernels>) -> (Cow<'a, [u8]>, GGMLType, usize) {
        if !compact {
            return (Cow::Borrowed(m.bytes()), m.element_type, m.row_bytes);
        }
        let row_bytes: usize = GPUBackend::q8_row_bytes(m.columns);
        let mut data: Vec<u8> = vec![0; m.rows * row_bytes];
        Self::compact_into(m, &mut data, kernels);
        (Cow::Owned(data), GGMLType::Q8_0, row_bytes)
    }

    /// Encode directly into the final host or pinned destination. Reuse a
    /// decoded row per worker even when the destination spans many rows.
    fn compact_into(m: &Matrix, data: &mut [u8], kernels: Option<&CPUKernels>) {
        let row_bytes = Self::q8_row_bytes(m.columns);
        assert_eq!(data.len(), m.rows * row_bytes);
        let quantize = |row: &mut Vec<f32>, (r, out): (usize, &mut [u8])| {
            m.decode_row(r, row);
            GGMLType::Q8_0.quantize(row, out).expect("whole blocks checked by compacts");
        };
        match kernels {
            Some(k) => k.install(|| {
                data.par_chunks_mut(row_bytes).enumerate().for_each_init(|| vec![0.0f32; m.columns], quantize)
            }),
            None => {
                let mut row: Vec<f32> = vec![0.0; m.columns];
                data.chunks_mut(row_bytes).enumerate().for_each(|item| quantize(&mut row, item));
            }
        }
    }

    /// How a matrix left in host memory gets to the GPU (see HostMatrix):
    /// its file's memory pinned, or its compacted copy in pinned memory,
    /// when pinning is allowed (by the experts' rule: always, never, or
    /// when the RAM leaves room, see GPUBackend::pins); else through
    /// staging memory, or for a compacted matrix not at all. With the share
    /// of pinned memory it holds (pages another registration pinned already
    /// are counted again: the total errs toward pinning less).
    fn host_copy(&self, m: &Matrix) -> (Option<HostCopy>, Option<PinnedShare>) {
        let bytes: usize = self.device_bytes(m);
        let pin: bool = match self.pin_experts {
            Some(pin) => pin,
            None => GPUBackend::ram_allows_pinning(self.host_pinned.load(Ordering::Relaxed).saturating_add(bytes)),
        };
        let copy: Option<HostCopy> = if self.compacts(m) {
            if !pin {
                return (None, None);
            }
            let Ok(mut buffer) = self.gpu.pinned(bytes) else { return (None, None) };
            // SAFETY: nothing was copied from the new buffer yet.
            let Ok(memory) = (unsafe { buffer.as_mut_slice() }) else { return (None, None) };
            Self::compact_into(m, memory, Some(self.cpu.kernels()));
            Some(HostCopy::Compacted(buffer))
        } else if pin {
            // SAFETY: the matrix's bytes lie in the model file's mapping,
            // which the registration keeps mapped and nothing writes to. A
            // range that cannot be registered goes through staging memory.
            Some(HostCopy::File(unsafe { self.gpu.register(m.bytes(), Some(m.owner())) }.ok()))
        } else {
            Some(HostCopy::File(None))
        };
        let pinned: Option<PinnedShare> = matches!(copy, Some(HostCopy::Compacted(_)) | Some(HostCopy::File(Some(_))))
            .then(|| {
                self.host_pinned.fetch_add(bytes, Ordering::Relaxed);
                PinnedShare { total: Arc::clone(&self.host_pinned), bytes }
            });
        (copy, pinned)
    }

    /// A matrix left in host memory, copied to the GPU for a call, with its
    /// element type and row size there; `None` when the GPU has no memory
    /// for it. The copy waits for the work queued before it (its buffer may
    /// be memory that work frees), and work queued after waits for the copy.
    fn copied_matrix(
        &self,
        m: &Matrix,
        copy: &HostCopy,
    ) -> Result<Option<(DeviceBuffer, GGMLType, usize)>, EngineError> {
        let (element_type, row_bytes): (GGMLType, usize) = match copy {
            HostCopy::File(_) => (m.element_type, m.row_bytes),
            HostCopy::Compacted(_) => (GGMLType::Q8_0, GPUBackend::q8_row_bytes(m.columns)),
        };
        let bytes: usize = m.rows * row_bytes;
        let buffer: DeviceBuffer = match self.gpu.alloc(bytes) {
            Ok(buffer) => buffer,
            Err(e) if e.is_out_of_memory() => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let source: PinnedSource<'_> = match copy {
            HostCopy::File(None) => {
                buffer.write_bytes_at(0, m.bytes())?;
                return Ok(Some((buffer, element_type, row_bytes)));
            }
            HostCopy::File(Some(registration)) => PinnedSource::Registered(registration, m.bytes()),
            HostCopy::Compacted(pinned) => PinnedSource::Buffer(pinned, 0, bytes),
        };
        let after: GPUEvent = self.gpu.event()?;
        self.gpu.copy_pinned_batch(&buffer, &[(source, 0)], Some(&after))?.wait_on_gpu()?;
        Ok(Some((buffer, element_type, row_bytes)))
    }

    /// Whether `bytes` of pinned memory leave at least
    /// [`GPUBackend::UNPINNED_RAM`] and a quarter of the RAM unpinned. Never
    /// where that is not known, nor on Apple's systems, whose GPUs read the
    /// RAM in place.
    fn ram_allows_pinning(bytes: usize) -> bool {
        let total = MemoryStatus::of_host().and_then(|status| usize::try_from(status.total).ok());
        cfg!(not(target_vendor = "apple"))
            && total.is_some_and(|total| total.saturating_sub(bytes) >= GPUBackend::UNPINNED_RAM.max(total / 4))
    }

    /// `m` in memory the GPU reads: its place in the model file where the GPU
    /// uses the processor's memory and its driver can read files, else a copy
    /// in its own; `None` when that would take more than `room` bytes.
    fn device_matrix(&self, m: &Matrix, room: usize) -> Result<Option<DeviceMatrix>, EngineError> {
        if self.is_unified()
            && let Some(buffer) = self.in_place(m.bytes(), m, room)?
        {
            return Ok(Some(DeviceMatrix {
                buffer,
                element_type: m.element_type.id(),
                rows: m.rows,
                columns: m.columns,
                row_bytes: m.row_bytes,
            }));
        }
        if self.device_bytes(m) > room.max(self.gpu.persistent_tail()) {
            return Ok(None);
        }
        let (data, element_type, row_bytes) = GPUBackend::stored(self.compacts(m), m, Some(self.cpu.kernels()));
        let Some(buffer) = self.gpu.upload_weight(&data, room)? else { return Ok(None) };
        Ok(Some(DeviceMatrix {
            buffer: buffer.into(),
            element_type: element_type.id(),
            rows: m.rows,
            columns: m.columns,
            row_bytes,
        }))
    }

    /// `data`, which lies in the mapping of `m`, for the GPU to read in place.
    fn in_place(&self, data: &[u8], m: &Matrix, room: usize) -> Result<Option<SharedBuffer>, EngineError> {
        if data.len() > room || !(data.as_ptr() as usize).is_multiple_of(GPUBackend::IN_PLACE_ALIGNMENT) {
            return Ok(None);
        }
        // SAFETY: the data lies in the model file's mapping, which the
        // registration keeps mapped and nothing writes to.
        let Ok(registration) = (unsafe { self.gpu.register(data, Some(m.owner())) }) else { return Ok(None) };
        Ok(registration.buffer(data)?)
    }

    /// Queue `job` to the mover thread, starting it if need be.
    fn queue_move(&self, job: Move) -> Result<(), EngineError> {
        let mut mover = self.mover.lock().unwrap_or_else(|e| e.into_inner());
        if mover.is_none() {
            let (send, receive) = mpsc::channel::<Move>();
            let gpu: Arc<GPU> = Arc::clone(&self.gpu);
            let thread: std::thread::JoinHandle<()> = std::thread::Builder::new()
                .name("ertlm-mover".into())
                .spawn(move || {
                    for job in receive {
                        let report = Report(Arc::clone(&job.outcome));
                        let moved = GPUBackend::move_expert(&gpu, &job);
                        report.0.get_or_init(|| moved);
                    }
                })
                .map_err(|e| EngineError::Device(format!("cannot start the expert mover: {e}")))?;
            *mover = Some((send, thread));
        }
        mover
            .as_ref()
            .expect("started above")
            .0
            .send(job)
            .map_err(|_| EngineError::Device("the expert mover stopped".into()))
    }

    /// Copy an expert into its slot (on the mover thread); the returned
    /// event completes when the copy is done.
    fn move_expert(gpu: &Arc<GPU>, job: &Move) -> Result<GPUEvent, EngineError> {
        let mut pinned = Vec::with_capacity(3);
        let mut last = None;
        // (The slots of a copied expert are parts of one block.)
        let [block, ..] = &job.slot.blocks;
        let [g, u, d] = &job.slot.matrices;
        let pairs = [(&job.expert.gate, g), (&job.expert.up, u), (&job.expert.down, d)];
        for (part, (m, target)) in pairs.into_iter().enumerate() {
            // The slot was sized using the same policy as the pinned copy.
            // Use that layout directly, including exceptions for small matrices.
            let compacts = target.element_type == GGMLType::Q8_0.id() && GPUBackend::compactable(m);
            // The type and sizes of the stored form, which take no making
            // of it (see GPUBackend::stored).
            let (element_type, row_bytes, bytes) = if compacts {
                let row_bytes: usize = GPUBackend::q8_row_bytes(m.columns);
                (GGMLType::Q8_0, row_bytes, m.rows * row_bytes)
            } else {
                (m.element_type, m.row_bytes, m.bytes().len())
            };
            if element_type.id() != target.element_type || row_bytes != target.row_bytes || m.rows != target.rows {
                return Err(EngineError::Invalid("an expert does not fit its slot".into()));
            }
            // From pinned memory straight, else through the staging copy
            // (for which alone a compacted matrix is quantized here: the
            // pinned copy holds it quantized already).
            if let Some(source) = job.pinned.source(job.index, part, m, bytes) {
                pinned.push((source, target.offset));
            } else {
                let (data, _, _) = GPUBackend::stored(compacts, m, None);
                last = Some(gpu.upload_behind(block, target.offset, &data, Some(&job.after))?);
            }
        }
        // The three destinations are disjoint. The final event on the same
        // copy stream covers both staged writes and the batch of pinned ranges.
        if pinned.is_empty() {
            Ok(last.expect("three staged matrices"))
        } else {
            Ok(gpu.copy_pinned_batch(block, &pinned, Some(&job.after))?)
        }
    }

    fn matrix_matmul(
        &self,
        w: &MatrixRef<'_>,
        x: &GPUTensor,
        n: usize,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        Ok(self.gpu.matmul_at(
            w.element_type,
            w.buffer,
            w.offset,
            w.rows,
            w.columns,
            w.row_bytes,
            &x.buffer,
            n,
            &mut out.buffer,
        )?)
    }

    /// The products of some rows of a matrix: values `first ..` of output
    /// rows of `rows` values.
    fn device_rows(
        &self,
        d: &DeviceMatrix,
        x: &GPUTensor,
        n: usize,
        first: usize,
        rows: usize,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        let product: Product<'_> =
            Product { out_at: first, out_row: rows, ..Product::new(&d.buffer, d.rows, &mut out.buffer) };
        Ok(self.gpu.products(d.element_type, &mut [product], d.columns, d.row_bytes, &x.buffer, n)?)
    }

    fn check(condition: bool, what: &str) -> Result<(), EngineError> {
        if condition { Ok(()) } else { Err(EngineError::Invalid(format!("{what} do not match"))) }
    }

    fn tensor_bytes(len: usize) -> Result<usize, EngineError> {
        len.checked_mul(size_of::<f32>())
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| EngineError::Invalid("tensor byte size overflow".into()))
    }

    fn alloc(&self, len: usize) -> Result<GPUTensor, EngineError> {
        Ok(GPUTensor { buffer: self.gpu.alloc(Self::tensor_bytes(len)?)?, len })
    }

    /// One expert on the GPU over the `rows` of `x`; its output rows go to
    /// `slots` at `targets`.
    #[allow(clippy::too_many_arguments)]
    fn device_expert(
        &self,
        e: &DeviceExpertParts<'_>,
        limit: Option<f32>,
        x: &GPUTensor,
        rows: &RowIndices,
        count: usize,
        targets: &RowIndices,
        slots: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        let (hidden, ff) = (e.gate.columns, e.gate.rows);
        let mut input: GPUTensor = self.alloc(count * hidden)?;
        self.gpu.gather_rows(&x.buffer, rows, hidden, &mut input.buffer)?;
        let mut gate: GPUTensor = self.alloc(count * ff)?;
        let mut up: GPUTensor = self.alloc(count * ff)?;
        self.matrix_matmul(&e.gate, &input, count, &mut gate)?;
        self.matrix_matmul(&e.up, &input, count, &mut up)?;
        self.gpu.swiglu(&mut gate.buffer, &up.buffer, count * ff, limit)?;
        let mut y: GPUTensor = self.alloc(count * hidden)?;
        self.matrix_matmul(&e.down, &gate, count, &mut y)?;
        self.gpu.scatter_rows(&y.buffer, targets, hidden, &mut slots.buffer)?;
        Ok(())
    }
}

impl DeviceExpert {
    fn parts(&self) -> DeviceExpertParts<'_> {
        let view = |i: usize| {
            let m: &SlotMatrix = &self.matrices[i];
            MatrixRef {
                buffer: &self.blocks[i],
                offset: m.offset,
                element_type: m.element_type,
                rows: m.rows,
                columns: m.columns,
                row_bytes: m.row_bytes,
            }
        };
        DeviceExpertParts { gate: view(0), up: view(1), down: view(2) }
    }

    /// The slots of a block of `count` slots of `layout`, `bytes` apart.
    fn carve(block: Arc<SharedBuffer>, layout: [SlotMatrix; 3], bytes: usize, count: usize) -> Vec<Arc<DeviceExpert>> {
        (0..count)
            .map(|i| {
                let matrices: [SlotMatrix; 3] = layout.map(|m| SlotMatrix { offset: i * bytes + m.offset, ..m });
                Arc::new(DeviceExpert { blocks: [(); 3].map(|()| Arc::clone(&block)), matrices })
            })
            .collect()
    }
}

impl GPUBackend {
    /// What every address of a matrix read in place must be a multiple of,
    /// for the kernels' loads of whole words and floats.
    const IN_PLACE_ALIGNMENT: usize = 16;

    /// Without pinned experts, calls of a mixture of experts with at least
    /// this many tokens compute every expert on the GPU, copying the ones it
    /// does not hold for the call: a prompt chunk routes most tokens' experts
    /// to most experts, and copying an expert over PCIe costs less than the
    /// CPU's product over its tokens. (With pinned experts, the copies are
    /// weighed against the CPU expert by expert: share_misses.)
    const STREAM_TOKENS: usize = 64;
    /// The most bytes of experts copied at a time for one call.
    const STREAM_BYTES: usize = 256 << 20;
    /// Groups of STREAM_BYTES whose copies run ahead of the products.
    const STREAM_AHEAD: usize = 3;
    /// Passes of at least this many tokens copy the experts the GPU does not
    /// hold before their layer runs: with 8 of 256 experts per token, an
    /// expert serves none of 256 tokens with a probability of 0.03%. (From
    /// 128, a pass of 166 tokens took 1.2 s against 0.9 s sharing its experts
    /// with the CPU; at 1024, one of 574 took 2.0 s against 1.4 s.)
    const PREFETCH_TOKENS: usize = 256;
    // All eligible passes may also copy the next layer's experts
    // while a layer runs (`ahead` in prepare_experts). Measured on Qwen4
    // 35B A3B (16 GB card, all of a layer's missing experts, 583 MB, fit
    // one copy): 2048-token prompts went from 1192 to 1385 tok/s, 4096-token
    // ones first from 1636 down to 1490, when each copy waited for all the
    // work queued before it. With the copy ring (each copy waits for its
    // slot's last reader only) every pass gains: 4K 2145 to 2173 tok/s, 8K
    // 2055 to 2094, 16K 2070 to 2090.

    /// The CPU's cost of an expert (measured on a Ryzen 9 5900XT, 16
    /// threads, Q8_0 experts of 3.3 MB read from RAM): about 90 µs, and
    /// about 10 µs more per token.
    const CPU_EXPERT_MICROS: f64 = 90.0;
    const CPU_TOKEN_MICROS: f64 = 10.0;
    /// Copies from pinned memory to the GPU: about 25 GB/s over PCIe 4.0
    /// x16 (measured), and some 20 µs to start one expert's copies.
    const PCIE_BYTES_PER_MICRO: f64 = 25_000.0;
    const PCIE_COPY_MICROS: f64 = 20.0;

    /// GPU memory a pass's temporaries take per token, at most (measured on
    /// Qwen4 35B A3B: about 200 KB, with a hidden size of 2048 in 4 streams).
    const TEMPORARY_PER_TOKEN: usize = 256 << 10;
    /// GPU memory a long pass takes per token, temporaries and all (measured
    /// on Qwen4 35B A3B: passes of 8192 tokens ran with 1.5 GiB more
    /// reserved than passes of 4096).
    const PASS_PER_TOKEN: usize = 384 << 10;
    /// The longest wait for expert copies before a long pass (finish_moves).
    const MOVES_WAIT: std::time::Duration = std::time::Duration::from_secs(10);
    /// Memory a long pass leaves free beyond its estimate (see pass_tokens).
    const PASS_SPARE: usize = 1 << 30;
    /// The longest pass placement leaves room for (a 4096-token chunk and
    /// the tail merged into it).
    const PLACED_PASS_TOKENS: usize = 4096 + 512;

    /// Inputs of at most this many values are fetched for the CPU's experts
    /// with the router's logits, before it is known whether the CPU computes
    /// any: one wait instead of two for decoding, where it usually does. Longer
    /// inputs (64 tokens of 2048 values and more) are fetched only when needed;
    /// fetching 8192 tokens' for every layer took 10% of a prompt on Qwen4.
    const EAGER_INPUT_VALUES: usize = 1 << 17;

    /// The least GPU memory for experts copied in one call (see stream_budget).
    const STREAM_FLOOR: usize = 64 << 20;

    /// GPU memory for the experts copied for one call (ahead of it and
    /// during it, together): a third of the reserve, which the passes'
    /// other temporaries share (more ran out of memory with 2048-token
    /// prompt chunks and the 2 GiB default reserve on a 16 GB card).
    fn stream_budget(&self) -> usize {
        (self.reserve / 3).max(GPUBackend::STREAM_FLOOR)
    }
    /// RAM left unpinned at least when experts are pinned by default.
    const UNPINNED_RAM: usize = 16 << 30;

    /// Split the experts the GPU does not hold between the CPU and copies to
    /// the GPU over PCIe (from pinned memory), which run at the same time:
    /// each expert, most tokens first, goes where the work queued so far
    /// ends sooner (by the costs of CPU_EXPERT_MICROS, CPU_TOKEN_MICROS and
    /// PCIE_BYTES_PER_MICRO). Without pinned memory, all go to the CPU.
    fn share_misses<'a>(
        &self,
        experts: &GPUExperts,
        misses: Vec<&'a ExpertBatch>,
    ) -> (Vec<&'a ExpertBatch>, Vec<&'a ExpertBatch>) {
        let copyable = |e: usize| {
            let m: &ExpertMatrices = &experts.matrices[e];
            [&m.gate, &m.up, &m.down]
                .iter()
                .enumerate()
                .all(|(part, x)| experts.pinned.source(e, part, x, self.device_bytes(x)).is_some())
        };
        if misses.is_empty() || experts.pinned.is_empty() {
            return (misses, Vec::new());
        }
        // On a short decoding step, sending a few multi-megabyte matrices
        // over PCIe costs more than computing those rows on the host.
        let quick = |batch: &&ExpertBatch| {
            let m = &experts.matrices[batch.0];
            batch.1.len() <= 4 && [&m.gate, &m.up, &m.down].iter().all(|w| w.element_type == GGMLType::Q8_0)
        };
        if misses.len() < 2 || (misses.len() <= 8 && misses.iter().all(quick)) {
            return (misses, Vec::new());
        }
        let mut order = misses;
        order.sort_by_key(|(e, tokens)| (std::cmp::Reverse(tokens.len()), *e));
        let (mut cpu, mut gpu): (Vec<_>, Vec<_>) = (Vec::new(), Vec::new());
        let (mut cpu_time, mut gpu_time): (f64, f64) = (0.0, 0.0);
        for batch in order {
            let (e, tokens) = batch;
            let on_cpu: f64 = GPUBackend::CPU_EXPERT_MICROS + GPUBackend::CPU_TOKEN_MICROS * tokens.len() as f64;
            let bytes: usize = experts.matrices[*e].bytes();
            let over_pcie: f64 = bytes as f64 / GPUBackend::PCIE_BYTES_PER_MICRO + GPUBackend::PCIE_COPY_MICROS;
            if copyable(*e) && gpu_time + over_pcie < cpu_time + on_cpu {
                gpu_time += over_pcie;
                gpu.push(batch);
            } else {
                cpu_time += on_cpu;
                cpu.push(batch);
            }
        }
        (cpu, gpu)
    }

    /// Compute `experts` (in the model file) on the GPU by copying them there
    /// for the call, a group of [`GPUBackend::STREAM_BYTES`] at a time; as
    /// [`GPUBackend::queue_experts`] otherwise. Experts in `pinned` memory
    /// are copied by the GPU straight from it; others, with matrix cores, by
    /// several threads into pinned staging memory and from there by the
    /// GPU, alongside the work of the group before.
    #[allow(clippy::too_many_arguments)]
    fn stream_experts(
        &self,
        experts: &[StreamExpert<'_>],
        pinned: &PinnedExperts,
        budget: usize,
        limit: Option<f32>,
        x: &GPUTensor,
        n: usize,
        k: usize,
        rows: usize,
        slots: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        // The groups: each matrix's offset, type and row size as the GPU
        // stores it, one after another, and the group's bytes.
        // Groups of at most a third of the budget, up to three copied ahead.
        let group_bytes: usize = (budget / GPUBackend::STREAM_AHEAD).clamp(1, GPUBackend::STREAM_BYTES);
        let mut groups: Vec<(usize, Vec<ExpertLayout>, usize)> = Vec::new();
        let mut first: usize = 0;
        while first < experts.len() {
            let all = experts[first..].iter().map(|(_, e, _)| *e);
            let (layout, bytes) = self.stream_layout(all, group_bytes);
            let count: usize = layout.len();
            groups.push((first, layout, bytes));
            first += count;
        }
        // Copies run ahead of the products by up to STREAM_AHEAD groups: a
        // group's copy starts when its memory is allocated (in the main
        // stream's order), and its products wait for the copy.
        let mut ahead: std::collections::VecDeque<(Arc<DeviceBuffer>, Copying)> = std::collections::VecDeque::new();
        let mut issued: usize = 0;
        for g in 0..groups.len() {
            while issued < groups.len() && issued < g + GPUBackend::STREAM_AHEAD {
                let (first, layout, bytes) = &groups[issued];
                let group: Vec<(usize, &ExpertMatrices)> =
                    experts[*first..*first + layout.len()].iter().map(|(i, e, _)| (*i, *e)).collect();
                let memory: Arc<DeviceBuffer> = Arc::new(self.gpu.alloc(*bytes)?);
                let done: Copying = self.copy_into(&group, layout, pinned, &memory, None, false)?;
                ahead.push_back((memory, done));
                issued += 1;
            }
            let (memory, done) = ahead.pop_front().expect("issued above");
            GPUBackend::wait_for_copy(&done)?;
            let (first, layout, _) = &groups[g];
            let group: &[StreamExpert<'_>] = &experts[*first..*first + layout.len()];
            let view = |(at, element_type, row_bytes): (usize, GGMLType, usize), m: &Matrix| MatrixRef {
                buffer: &memory,
                offset: at,
                element_type: element_type.id(),
                rows: m.rows,
                columns: m.columns,
                row_bytes,
            };
            let parts: Vec<ResidentExpert<'_>> = group
                .iter()
                .zip(layout)
                .map(|((_, e, tokens), [g, u, d])| {
                    (
                        DeviceExpertParts { gate: view(*g, &e.gate), up: view(*u, &e.up), down: view(*d, &e.down) },
                        *tokens,
                    )
                })
                .collect();
            self.queue_experts(&parts, None, limit, x, n, k, rows, slots)?;
        }
        Ok(())
    }

    /// The layout of experts copied into one buffer, in order, until `limit`
    /// bytes are reached: each matrix's offset (aligned for the kernels'
    /// vector reads), type and row size as the GPU stores it; and the bytes.
    fn stream_layout<'a>(
        &self,
        experts: impl Iterator<Item = &'a ExpertMatrices>,
        limit: usize,
    ) -> (Vec<ExpertLayout>, usize) {
        let mut layout: Vec<ExpertLayout> = Vec::new();
        let mut bytes: usize = 0;
        for e in experts {
            if bytes >= limit {
                break;
            }
            let mut parts: ExpertLayout = [(0, GGMLType::F32, 0); 3];
            for (part, m) in parts.iter_mut().zip([&e.gate, &e.up, &e.down]) {
                let (element_type, row_bytes) = if self.compacts(m) {
                    (GGMLType::Q8_0, GPUBackend::q8_row_bytes(m.columns))
                } else {
                    (m.element_type, m.row_bytes)
                };
                bytes = bytes.next_multiple_of(256);
                *part = (bytes, element_type, row_bytes);
                bytes += m.rows * row_bytes;
            }
            layout.push(parts);
        }
        (layout, bytes)
    }

    /// A free slot of the copy ring of at least `bytes`, with the end of the
    /// work that last read it (`None`: a new slot, after the work queued so
    /// far). A slot too small is replaced; with every slot held, a new one
    /// is made, up to RING_SLOTS; past that, or (for a copy `ahead`) without
    /// memory free now, none.
    #[allow(clippy::type_complexity)]
    fn ring_slot(
        &self,
        bytes: usize,
        ahead: bool,
    ) -> Result<Option<(Arc<DeviceBuffer>, Arc<SlotState>, Option<GPUEvent>)>, EngineError> {
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let free: Option<usize> =
            ring.slots.iter().position(|(_, state)| !state.lock().unwrap_or_else(|e| e.into_inner()).busy);
        let index: usize = match free {
            Some(i) => i,
            None if ring.slots.len() < GPUBackend::RING_SLOTS => {
                ring.slots.push((Arc::new(self.gpu.alloc(1)?), Arc::new(Mutex::new(SlotUse::default()))));
                ring.slots.len() - 1
            }
            None => return Ok(None),
        };
        let (buffer, state) = &mut ring.slots[index];
        let mut use_ = state.lock().unwrap_or_else(|e| e.into_inner());
        let mut after: Option<GPUEvent> = use_.released.take();
        if buffer.bytes() < bytes {
            let memory: Option<DeviceBuffer> = match ahead {
                true => self.gpu.try_alloc(bytes).ok().flatten(),
                false => self.gpu.alloc(bytes).ok(),
            };
            let Some(memory) = memory else {
                use_.released = after;
                return Ok(None);
            };
            // The old buffer goes back to the pool in the main stream's order;
            // the new one is memory of that order too.
            *buffer = Arc::new(memory);
            after = None;
        }
        use_.busy = true;
        drop(use_);
        Ok(Some((Arc::clone(buffer), Arc::clone(state), after)))
    }

    /// Wait until the expert copies asked for so far are done (at most
    /// [`GPUBackend::MOVES_WAIT`]): a layer with a copy under way cannot give
    /// its memory up, and an answer fills all of its given-up slots at once,
    /// so a long prompt right after one found little to take (and ran out
    /// of memory with a 1.5 GiB reserve).
    fn finish_moves(&self) -> Result<(), EngineError> {
        let caches: Vec<Arc<Mutex<ExpertCache>>> =
            self.expert_caches.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
        let mut pending: Vec<MoveOutcome> = Vec::new();
        for cache in &caches {
            let c = cache.lock().unwrap_or_else(|e| e.into_inner());
            pending.extend(c.slots.iter().filter_map(|s| s.moving.as_ref().map(|(_, outcome)| Arc::clone(outcome))));
        }
        if pending.is_empty() {
            return Ok(());
        }
        // The mover thread queues them in turn; then the copies run.
        let started: std::time::Instant = std::time::Instant::now();
        while pending.iter().any(|o| o.get().is_none()) && started.elapsed() < GPUBackend::MOVES_WAIT {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(self.gpu.synchronize_copies()?)
    }

    /// Free the memory long passes leave behind for generation's experts:
    /// the copy ring's idle buffers and the large pooled temporaries.
    fn shed_pass_memory(&self) -> Result<(), EngineError> {
        // A ring buffer given back early (on an error) may still be written
        // by its copy on the side stream.
        self.gpu.synchronize_copies()?;
        {
            let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            for (buffer, state) in &mut ring.slots {
                let idle: bool = !state.lock().unwrap_or_else(|e| e.into_inner()).busy;
                if idle && buffer.bytes() > 1 {
                    *buffer = Arc::new(self.gpu.alloc(1)?);
                }
            }
        }
        Ok(self.gpu.release_pools()?)
    }

    /// Give up experts' memory (GPUExperts::give_up) until a pass of `n`
    /// tokens, longer than placement left room for, has room for its
    /// temporaries and for copying the experts of this layer and the next
    /// that are not on the GPU: without that room the pass copies them a
    /// few at a time and computes many on the CPU (Qwen4 35B, 8K prompt in
    /// passes of 8192: 1172 tok/s against 2272 with the room reserved).
    fn make_room_for_pass(&self, experts: &GPUExperts, n: usize) -> Result<(), EngineError> {
        let outside: usize = {
            let cache = experts.lock();
            cache.resident.iter().filter(|r| r.is_none()).count() * cache.slot_bytes
        };
        let wanted: usize = n.saturating_mul(GPUBackend::PASS_PER_TOKEN).saturating_add(outside.saturating_mul(2));
        let available: usize = self.gpu.available();
        if available < wanted {
            // Only when memory must be given up: waiting at every layer
            // stalled the passes (8K 2045 to 1985 tok/s).
            self.finish_moves()?;
            GPUExperts::give_up(&self.expert_caches, wanted - available);
            self.gpu.release_pools()?;
        }
        Ok(())
    }

    /// Slots of the copy ring at most: a layer's copy and the next layer's,
    /// copied ahead (a layer's slot is given back when its call is queued,
    /// before the copy after next is started). A third slot took memory the
    /// key/value pages of long contexts needed: 64K generation 45 to 39
    /// tok/s.
    const RING_SLOTS: usize = 2;

    /// Start copying a group of experts into `memory` (laid out as `layout`
    /// says) alongside the main stream, once `after` is done: straight from
    /// pinned memory, or through staging memory, which with `ahead` a thread
    /// of its own fills.
    fn copy_into(
        &self,
        group: &[(usize, &ExpertMatrices)],
        layout: &[ExpertLayout],
        pinned: &PinnedExperts,
        memory: &Arc<DeviceBuffer>,
        after: Option<GPUEvent>,
        ahead: bool,
    ) -> Result<Copying, EngineError> {
        // Memory allocated in the main stream's order is free after the work
        // queued so far.
        let after: GPUEvent = after.map_or_else(|| self.gpu.event(), Ok)?;
        let matrices = || {
            group.iter().zip(layout).flat_map(|((e, x), parts)| {
                [&x.gate, &x.up, &x.down].into_iter().zip(parts).enumerate().map(move |(part, (m, p))| (*e, part, m, p))
            })
        };
        let direct: Option<Vec<(PinnedSource<'_>, usize)>> = matrices()
            .map(|(e, part, m, (at, _, row_bytes))| Some((pinned.source(e, part, m, m.rows * row_bytes)?, *at)))
            .collect();
        if let Some(direct) = direct {
            // Pinned: the GPU copies the experts itself.
            return Ok(Arc::new(OnceLock::from(Ok(self.gpu.copy_pinned_batch(memory, &direct, Some(&after))?))));
        }
        let mut pieces: Vec<(Matrix, bool, Range<usize>)> = Vec::new();
        for (_, _, m, (at, _, row_bytes)) in matrices() {
            let rows = (ExpertStream::PIECE / row_bytes).max(1);
            for first in (0..m.rows).step_by(rows) {
                let last = (first + rows).min(m.rows);
                let place = at + first * row_bytes..at + last * row_bytes;
                pieces.push((m.rows_view(first..last), self.compacts(m), place));
            }
        }
        let stream = ExpertStream { gpu: Arc::clone(&self.gpu), cpu: Arc::clone(&self.cpu), pieces, after };
        if ahead {
            stream.copy_ahead(Arc::clone(memory))
        } else {
            Ok(Arc::new(OnceLock::from(Ok(stream.copy(memory)?))))
        }
    }

    /// Make the work queued from now on wait for a copy; on the host, until
    /// the copy is queued.
    fn wait_for_copy(copying: &Copying) -> Result<(), EngineError> {
        match copying.wait() {
            Ok(event) => Ok(event.wait_on_gpu()?),
            Err(error) => Err(EngineError::Device(error.to_string())),
        }
    }

    /// Queue `experts`, each over its `(token, slot)` pairs, writing token
    /// `t`'s result for slot `s` to row `t * k + s` of `slots` (`rows`
    /// rows); and the shared expert's job, if given (its own rows and limit).
    /// A mixture-of-experts call routed on the GPU, when every expert of the
    /// layer is on it (resident, or in a complete copy ahead): the routes,
    /// the experts' token lists and the weights for the sum are made there,
    /// and the experts run in one launch per matrix whose kernels read the
    /// number of tiles on the GPU, so the host queues the call without
    /// waiting for the router's logits (which left the GPU idle while the
    /// CPU routed). Returns false, having done nothing, when it does not
    /// apply. The routes do not count toward the experts' placement (their
    /// counts stay on the GPU).
    #[allow(clippy::too_many_arguments)]
    fn moe_routed_on_device(
        &self,
        x: &GPUTensor,
        n: usize,
        logits: &GPUTensor,
        experts: &GPUExperts,
        routing: &Routing,
        shared: &Option<SharedExpert<'_, GPUBackend>>,
        fused: &Option<(ExpertShape, DeviceExpertParts<'_>)>,
        out: &mut GPUTensor,
    ) -> Result<bool, EngineError> {
        let k: usize = routing.top_k;
        let count: usize = routing.experts;
        if n < GPUBackend::PREFETCH_TOKENS || count == 0 || count > GPU::ROUTE_EXPERTS || k > GPU::ROUTE_TOP_K {
            return Ok(false);
        }
        let cache = experts.lock();
        let mut held = experts.prefetch.lock().unwrap_or_else(|e| e.into_inner());
        let copied = |e: usize| -> Option<DeviceExpertParts<'_>> {
            let p: &Prefetch = held.as_ref()?;
            let i: usize = p.experts.binary_search(&e).ok()?;
            let m: &ExpertMatrices = &experts.matrices[e];
            let view = |(at, element_type, row_bytes): (usize, GGMLType, usize), m: &Matrix| MatrixRef {
                buffer: &p.memory,
                offset: at,
                element_type: element_type.id(),
                rows: m.rows,
                columns: m.columns,
                row_bytes,
            };
            let [g, u, d] = p.layout[i];
            Some(DeviceExpertParts { gate: view(g, &m.gate), up: view(u, &m.up), down: view(d, &m.down) })
        };
        let mut parts: Vec<DeviceExpertParts<'_>> = Vec::with_capacity(count);
        for e in 0..count {
            match cache.resident[e] {
                Some(slot) => {
                    parts.push(cache.slots[slot].memory.as_ref().expect("a resident expert's slot has memory").parts())
                }
                None => match copied(e) {
                    Some(p) => parts.push(p),
                    None => return Ok(false),
                },
            }
        }
        // One dispatch takes experts of one shape.
        let Some(shape) = parts.first().and_then(DeviceExpertParts::shape) else { return Ok(false) };
        if parts.iter().any(|p| p.shape() != Some(shape)) {
            return Ok(false);
        }
        let hidden: usize = shape.hidden;
        let weights: Vec<ExpertWeights<'_>> = parts.iter().map(DeviceExpertParts::weights).collect();
        let bias: Option<GPUTensor> = routing.bias.as_deref().map(|b| self.tensor(b)).transpose()?;
        let gate_logits: Option<&GPUTensor> = shared.as_ref().and_then(|s| s.gate_logits).filter(|_| fused.is_some());
        if let Some(g) = gate_logits {
            GPUBackend::check(g.len >= n, "shared expert gate size")?;
        }
        let rule: ExpertRouting<'_> = ExpertRouting {
            experts: count,
            top_k: k,
            gating: match routing.gating {
                Gating::Softmax => ExpertGating::Softmax,
                Gating::Sigmoid => ExpertGating::Sigmoid,
                Gating::SqrtSoftplus => ExpertGating::SqrtSoftplus,
            },
            normalize: routing.normalize,
            normalize_epsilon: routing.normalize_epsilon,
            scale: routing.scale,
            bias: bias.as_ref().map(|b| &b.buffer),
        };
        let shared_gate: Option<Option<&DeviceBuffer>> = fused.as_ref().map(|_| gate_logits.map(|g| &g.buffer));
        // Routing and lists need no expert: queued before the wait for the copy.
        let routes: DeviceRoutes = self.gpu.moe_route(&logits.buffer, n, &rule, shared_gate)?;
        let lists: ExpertLists = self.gpu.expert_lists(&routes)?;
        let shared_rows: usize = if fused.is_some() { n } else { 0 };
        let rows: usize = n * k + shared_rows;
        let mut slots: GPUTensor = self.alloc(rows * hidden)?;
        let copied = held.as_ref().map_or(Ok(()), |p| GPUBackend::wait_for_copy(&p.done));
        if copied.is_err() {
            // The next pass copies the experts again.
            drop(weights);
            drop(parts);
            held.take();
            return copied.map(|()| false);
        }
        let limit: Option<f32> = routing.swiglu_limit;
        self.gpu.moe_experts_listed(shape, &weights, &lists, &x.buffer, limit, &mut slots.buffer, rows)?;
        // The copy ahead was used; its memory is freed after the queued work.
        drop(weights);
        drop(parts);
        held.take();
        drop(held);
        drop(cache);
        if let Some((shape, parts)) = fused {
            let limit: Option<f32> = shared.as_ref().and_then(|s| s.limit);
            let job = shared_expert_job(*shape, *parts, n, k, limit);
            self.queue_experts(&[], Some(job), routing.swiglu_limit, x, n, k, rows, &mut slots)?;
        }
        self.gpu.moe_combine(&slots.buffer, routes.weights(), fused.is_some(), false, n, k, hidden, &mut out.buffer)?;
        if let (Some(s), None) = (shared, fused) {
            s.add_to(self, x, n, hidden, out)?;
        }
        experts.count(self, &[])?;
        let end: GPUEvent = self.gpu.event()?;
        // Only the last MOE_AHEAD are ever waited for (pace_moe): the calls
        // before them have run once those have, so their events go now.
        // (Kept until pace_moe took them, the queue grew by an event per
        // layer and pass in models and passes that never pace.)
        let mut queued = self.moe_queued.lock().unwrap_or_else(|e| e.into_inner());
        queued.push_back(end);
        while queued.len() > GPUBackend::MOE_AHEAD {
            queued.pop_front();
        }
        drop(queued);
        Ok(true)
    }

    /// Mixture-of-experts calls routed on the GPU whose work may still be
    /// queued when a layer starts copying its experts: a call routed there
    /// does not wait for the GPU, so the CPU runs ahead, and the copies it
    /// starts then hold memory the queued work has not freed yet (on Qwen4
    /// 35B A3B, 8192-token prompts: free memory fell from 2.5 GB to 0.6 GB
    /// over 11 layers, then a copy's allocation waited 0.42 s for the GPU to
    /// finish, and the copy no longer overlapped any work). Waiting for the
    /// call this many before keeps each layer's copy running while the
    /// layer before computes.
    const MOE_AHEAD: usize = 2;

    /// Wait on the host until at most MOE_AHEAD - 1 calls routed on the GPU
    /// are still queued.
    fn pace_moe(&self) -> Result<(), EngineError> {
        loop {
            let oldest: Option<GPUEvent> = {
                let mut queued = self.moe_queued.lock().unwrap_or_else(|e| e.into_inner());
                if queued.len() < GPUBackend::MOE_AHEAD { None } else { queued.pop_front() }
            };
            match oldest {
                Some(event) => event.synchronize()?,
                None => return Ok(()),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_experts(
        &self,
        experts: &[ResidentExpert<'_>],
        shared: Option<QueuedExpert<'_>>,
        limit: Option<f32>,
        x: &GPUTensor,
        n: usize,
        k: usize,
        rows: usize,
        slots: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        let mut jobs: Vec<QueuedExpert<'_>> = Vec::new();
        for (d, tokens) in experts {
            let token_rows: Vec<usize> = tokens.iter().map(|(t, _)| *t).collect();
            let targets: Vec<usize> = tokens.iter().map(|(t, slot)| t * k + slot).collect();
            match d.shape() {
                Some(shape) => jobs.push((shape, *d, token_rows, targets, limit)),
                None => {
                    let token_rows: RowIndices = self.gpu.upload_rows(&token_rows, n)?;
                    let targets: RowIndices = self.gpu.upload_rows(&targets, rows)?;
                    self.device_expert(d, limit, x, &token_rows, tokens.len(), &targets, slots)?;
                }
            }
        }
        if let Some(job) = shared {
            jobs.push(job);
        }
        // Experts of one launch share their shape, types and limit.
        let mut groups: Vec<(ExpertShape, Option<f32>, Vec<ExpertJob<'_>>)> = Vec::new();
        for (shape, d, token_rows, targets, limit) in &jobs {
            let job: ExpertJob<'_> = ExpertJob { weights: d.weights(), rows: token_rows, targets };
            match groups.iter_mut().find(|(s, l, _)| s == shape && l == limit) {
                Some((_, _, members)) => members.push(job),
                None => groups.push((*shape, *limit, vec![job])),
            }
        }
        for (shape, limit, group) in &groups {
            self.gpu.moe_experts(*shape, group, &x.buffer, n, *limit, &mut slots.buffer, rows)?;
        }
        Ok(())
    }
}

impl GPUExperts {
    /// Calls between two rebalancings of a layer's experts.
    pub const REBALANCE: u64 = 4;
    /// Blocks of each layer's expert memory (see ExpertCache), about.
    pub const BLOCKS: usize = 4;
    /// Memory given up beyond what an allocation misses (see give_up).
    pub const GIVE_UP_EXTRA: usize = 2 << 30;
    /// Calls of at most this many tokens take a given-up block again.
    pub const REFILL_TOKENS: usize = 8;

    /// Slots of `slot_bytes` in a block of a layer that has `count`: about a
    /// `BLOCKS`th of them, as many as leave the least unused of what the GPU's
    /// memory is taken from the driver in.
    fn group(count: usize, slot_bytes: usize) -> usize {
        let wanted = count.div_ceil(GPUExperts::BLOCKS).max(1);
        let unused = |group: &usize| match group * slot_bytes {
            0 => 0,
            bytes if bytes > GPU::BLOCK / 2 => 0,
            bytes => GPU::BLOCK % bytes,
        };
        (wanted.div_ceil(2)..=2 * wanted).min_by_key(|group| (unused(group), group.abs_diff(wanted))).unwrap_or(wanted)
    }

    /// Give up expert memory, the last block of each layer in turn, until about `missing` bytes are freed (once the work queued that may
    /// read it has run): called by an allocation that does not fit (see
    /// GPU::set_reclaim). Layers whose cache is in use or that have a copy
    /// still running are left as they are: a copy's stream may write the
    /// memory after the frees the main stream orders.
    fn give_up(caches: &Mutex<Vec<Weak<Mutex<ExpertCache>>>>, missing: usize) {
        // A copy is over once its event has completed (it stays marked as
        // moving until the layer's next call).
        let copying = |c: &ExpertCache| {
            c.slots.iter().any(|s| match &s.moving {
                None => false,
                Some((_, outcome)) => match outcome.get() {
                    None => true,
                    Some(Ok(event)) => !event.done().unwrap_or(false),
                    // Parts of it may have been queued (count clears it).
                    Some(Err(_)) => true,
                },
            })
        };
        let caches: Vec<Arc<Mutex<ExpertCache>>> =
            caches.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
        let mut layers: Vec<&Arc<Mutex<ExpertCache>>> = Vec::new();
        for cache in &caches {
            let Ok(c) = cache.try_lock() else { continue };
            if c.slots.first().is_none_or(|s| s.memory.is_none()) || copying(&c) {
                continue;
            }
            layers.push(cache);
        }
        let wanted: usize = missing;
        let mut freed: usize = 0;
        // A block of each layer in turn (the last it has): every layer keeps
        // most of its experts, as a layer with none would copy all of them for
        // every pass. In the layers' order, as those of neighbours lie in the
        // same memory of the driver, which gets it back once all are gone.
        let mut progress: bool = true;
        while freed < wanted && progress {
            progress = false;
            for cache in &layers {
                if freed >= wanted {
                    break;
                }
                let Ok(mut c) = cache.try_lock() else { continue };
                if copying(&c) {
                    continue;
                }
                let c: &mut ExpertCache = &mut c;
                let group: usize = c.group.max(1);
                let Some(first) = (0..c.slots.len()).step_by(group).rev().find(|i| c.slots[*i].memory.is_some()) else {
                    continue;
                };
                let end: usize = (first + group).min(c.slots.len());
                for slot in &mut c.slots[first..end] {
                    if let Some(e) = slot.holds.take() {
                        c.resident[e] = None;
                    }
                    slot.moving = None;
                    slot.memory = None;
                }
                freed += (end - first) * c.slot_bytes;
                progress = true;
            }
        }
    }
    /// How much more an expert must be used to replace one on the GPU.
    pub const MARGIN: f64 = 1.25;
    /// Experts of one layer being moved at once, at most.
    pub const MOVES: usize = 4;
    /// The decay of the counts per call.
    pub const DECAY: f64 = 0.995;

    /// Experts of this layer on the GPU now (ready to use).
    pub fn on_device(&self) -> usize {
        self.lock().slots.iter().filter(|s| s.holds.is_some()).count()
    }

    fn lock(&self) -> MutexGuard<'_, ExpertCache> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Count the routes of a call, finish the moves whose copies are done,
    /// and every few calls start new ones. Moving is only an optimisation:
    /// a copy that fails leaves its slot empty.
    fn count(&self, backend: &GPUBackend, routes: &[Route]) -> Result<(), EngineError> {
        let mut cache = self.lock();
        cache.counts.iter_mut().for_each(|c| *c *= GPUExperts::DECAY);
        // A call counts as one token, however many it has: a prompt's
        // experts would otherwise crowd out the ones its answer uses.
        let share: f64 = 1.0 / routes.len().max(1) as f64;
        for route in routes {
            for (e, _) in route {
                cache.counts[*e] += share;
            }
        }
        cache.calls += 1;
        // A block given up for a long pass is taken again once calls are
        // short (generation's) and there is room for it; the counts then
        // fill its slots.
        // (Calls routed on the GPU, a long pass's, give no routes.) One a
        // call, so that the layers' blocks lie as they were made: see
        // give_up.
        if !routes.is_empty() && routes.len() <= GPUExperts::REFILL_TOKENS {
            let group: usize = cache.group.max(1);
            let missing = (0..cache.slots.len()).step_by(group).find(|first| cache.slots[*first].memory.is_none());
            if let Some(first) = missing {
                let count: usize = group.min(cache.slots.len() - first);
                // With the margin an allocation keeps free, so that taking
                // the block back never makes other layers give theirs up.
                let bytes: usize = count * cache.slot_bytes + backend.gpu.margin();
                // What the long passes left (the copy ring's buffers, pooled
                // temporaries) goes first.
                if backend.room()? < bytes {
                    backend.shed_pass_memory()?;
                }
                if backend.room()? >= bytes
                    && let Ok(block) = backend.gpu.alloc_exact(count * cache.slot_bytes)
                {
                    let memory = DeviceExpert::carve(Arc::new(block.into()), cache.layout, cache.slot_bytes, count);
                    for (slot, memory) in cache.slots[first..first + count].iter_mut().zip(memory) {
                        slot.memory = Some(memory);
                    }
                }
            }
        }
        let cache: &mut ExpertCache = &mut cache;
        for (index, slot) in cache.slots.iter_mut().enumerate() {
            let Some((expert, outcome)) = &slot.moving else { continue };
            let done: bool = match outcome.get() {
                None => false,
                Some(Ok(event)) => event.done()?,
                Some(Err(_)) => {
                    slot.moving = None;
                    continue;
                }
            };
            if done {
                cache.resident[*expert] = Some(index);
                slot.holds = Some(*expert);
                slot.moving = None;
            }
        }
        let plan = cache.plan(!routes.is_empty() && routes.len() <= Self::REFILL_TOKENS);
        if plan.is_empty() {
            return Ok(());
        }
        // After the work queued so far, which may read the slots' experts.
        let after = Arc::new(backend.gpu.event()?);
        for (best, slot) in plan {
            let outcome: MoveOutcome = Arc::new(OnceLock::new());
            let queued: Result<(), EngineError> = backend.queue_move(Move {
                expert: self.matrices[best].clone(),
                pinned: Arc::clone(&self.pinned),
                index: best,
                slot: Arc::clone(cache.slots[slot].memory.as_ref().expect("planned slots have memory")),
                after: Arc::clone(&after),
                outcome: Arc::clone(&outcome),
            });
            if queued.is_err() {
                // No mover took it: nothing will be written to the slot,
                // which keeps the expert it holds, and nothing would ever
                // set the outcome of a slot marked as moving (it would
                // keep the layer from giving memory up, and every long
                // pass waiting). The rest of the plan waits for another
                // call.
                break;
            }
            // The slot is the new expert's from here: what was in it is
            // overwritten once the work queued so far is done.
            if let Some(old) = cache.slots[slot].holds.take() {
                cache.resident[old] = None;
            }
            cache.slots[slot].moving = Some((best, outcome));
        }
        Ok(())
    }
}

impl Backend for GPUBackend {
    type Tensor = GPUTensor;
    type Weight = GPUWeight;
    type KVCache = PagedKV;
    type RecurrentState = GPURecurrentState;
    type Experts = GPUExperts;
    type IndexerCache = PagedIndexer;
    type Selection = BlockSelection;

    fn name(&self) -> String {
        let info: &DeviceInfo = self.gpu.info();
        // The number a user names it by (see DeviceChoice).
        let number: usize = GPU::devices_of(info.backend).iter().position(|d| d.index == info.index).unwrap_or(0);
        format!("{}:{number} ({})", info.backend.to_string().to_lowercase(), info.name)
    }

    fn host_kernels(&self) -> &CPUKernels {
        self.cpu.kernels()
    }

    fn weight(&self, m: &Matrix) -> Result<GPUWeight, EngineError> {
        let supported: bool = GPU::supports_type(m.element_type.id());
        if supported && let Some(device) = self.device_matrix(m, self.room()?)? {
            return Ok(GPUWeight::Device(device));
        }
        let (copy, pinned): (Option<HostCopy>, Option<PinnedShare>) =
            if supported { self.host_copy(m) } else { (None, None) };
        Ok(GPUWeight::Host(HostMatrix { copy, pinned, matrix: m.clone(), front: None }))
    }

    fn dense_loader<'a>(
        &self,
        tensors: impl Iterator<Item = &'a ertlm_gguf::GGUFTensorInfo>,
    ) -> Result<impl Fn(&Matrix) -> Result<GPUWeight, EngineError>, EngineError> {
        let plan = if self.copy_tokens > 1 && !self.is_unified() {
            dense::Plan::new(tensors, self.room()?)
        } else {
            dense::Plan::default()
        };
        Ok(move |m: &Matrix| plan.place(self, m))
    }

    fn tensor(&self, values: &[f32]) -> Result<GPUTensor, EngineError> {
        self.timed("tensor", || Ok(GPUTensor { buffer: self.gpu.upload_f32(values)?, len: values.len() }))
    }

    fn output(&self, len: usize) -> Result<GPUTensor, EngineError> {
        self.alloc(len)
    }

    fn zeros(&self, len: usize) -> Result<GPUTensor, EngineError> {
        Ok(GPUTensor { buffer: self.gpu.zeros(Self::tensor_bytes(len)?)?, len })
    }

    fn finish_pass(&self) -> Result<(), EngineError> {
        Ok(self.gpu.synchronize()?)
    }

    fn read(&self, t: &GPUTensor) -> Result<Vec<f32>, EngineError> {
        self.timed("read", || Ok(t.buffer.download_f32(t.len)?))
    }

    fn greedy(&self, logits: GPUTensor, width: usize, out: &mut [Option<u32>]) -> Result<(), EngineError> {
        Self::check(width > 0 && width.checked_mul(out.len()) == Some(logits.len), "greedy logits")?;
        if !out.is_empty() && self.timed("greedy", || Ok(self.gpu.greedy(&logits.buffer, width, out)?))? {
            return Ok(());
        }
        crate::model::greedy_rows(&self.read(&logits)?, width, out)
    }

    fn slice(&self, t: &GPUTensor, start: usize, len: usize) -> Result<GPUTensor, EngineError> {
        self.timed("slice", || {
            Self::check(start.checked_add(len).is_some_and(|end| end <= t.len), "tensor slice bounds")?;
            let mut out: GPUTensor = self.alloc(len)?;
            out.buffer.copy_f32(0, &t.buffer, start, len)?;
            Ok(out)
        })
    }

    fn matmuls(
        &self,
        x: &GPUTensor,
        n: usize,
        products: &mut [(&GPUWeight, &mut GPUTensor)],
    ) -> Result<(), EngineError> {
        self.timed("matmuls", || {
            for (w, out) in products.iter() {
                let (rows, columns) = w.shape();
                Self::check(
                    n > 0 && n.checked_mul(columns) == Some(x.len) && n.checked_mul(rows) == Some(out.len),
                    "matrix product sizes",
                )?;
            }
            // The rows the CPU computes need the input read back, which waits
            // for the work queued before: first of all, so that the GPU's
            // products run beside the CPU's.
            let copies = |h: &HostMatrix| n >= self.copy_tokens && h.copy.is_some();
            let on_cpu = |w: &GPUWeight| matches!(w, GPUWeight::Host(h) if !copies(h));
            let mut input: Option<Vec<f32>> =
                if products.iter().any(|(w, _)| on_cpu(w)) { Some(x.buffer.download_f32(x.len)?) } else { None };
            // Products of one element type and row size prepare their input once.
            type ProductKey = (u32, usize, usize);
            let mut groups: Vec<(ProductKey, Vec<Product<'_>>)> = Vec::new();
            let mut hosts: Vec<(&HostMatrix, usize, usize)> = Vec::new();
            let mut outputs: Vec<&mut GPUTensor> = Vec::new();
            for (w, out) in products.iter_mut() {
                let (rows, _) = w.shape();
                let device: Option<&DeviceMatrix> = match w {
                    GPUWeight::Device(d) => Some(d),
                    GPUWeight::Host(h) => h.front.as_ref(),
                };
                if let GPUWeight::Host(h) = w {
                    // Its rows wait until the others are queued.
                    if let Some(d) = device {
                        self.device_rows(d, x, n, 0, rows, out)?;
                    }
                    hosts.push((h, outputs.len(), rows));
                    outputs.push(out);
                } else if let Some(d) = device {
                    let key: ProductKey = (d.element_type, d.columns, d.row_bytes);
                    let product: Product<'_> = Product::new(&d.buffer, d.rows, &mut out.buffer);
                    match groups.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, members)) => members.push(product),
                        None => groups.push((key, vec![product])),
                    }
                }
            }
            for ((element_type, columns, row_bytes), members) in &mut groups {
                self.gpu.products(*element_type, members, *columns, *row_bytes, &x.buffer, n)?;
            }
            for (h, output, rows) in hosts {
                let (out, m) = (&mut *outputs[output], &h.matrix);
                let first: usize = rows - m.rows;
                if let Some(copy) = h.copy.as_ref().filter(|_| copies(h)) {
                    let copied = self.timed("matmuls:copied", || self.copied_matrix(m, copy))?;
                    if let Some((buffer, element_type, row_bytes)) = copied {
                        let (rows, columns) = (m.rows, m.columns);
                        let d = DeviceMatrix {
                            buffer: buffer.into(),
                            element_type: element_type.id(),
                            rows,
                            columns,
                            row_bytes,
                        };
                        self.device_rows(&d, x, n, first, first + rows, out)?;
                        continue;
                    }
                }
                let values: &[f32] = match &mut input {
                    Some(values) => values,
                    input => input.insert(x.buffer.download_f32(x.len)?),
                };
                let mut y = self.cpu.zeros(n * m.rows)?;
                self.gpu.start()?;
                self.cpu.kernels().matmul(m, values, n, &mut y);
                if m.rows == rows {
                    out.buffer.write_f32_at(0, &y)?;
                } else {
                    let part: DeviceBuffer = self.gpu.upload_f32(&y)?;
                    self.gpu.copy_columns((&part, m.rows, 0), (&mut out.buffer, rows, first), n, m.rows)?;
                }
            }
            Ok(())
        })
    }

    fn rms_norm(&self, x: &GPUTensor, weight: &GPUTensor, eps: f32, out: &mut GPUTensor) -> Result<(), EngineError> {
        self.timed("rms_norm", || {
            let width: usize = weight.len;
            Self::check(width > 0 && x.len == out.len && x.len.is_multiple_of(width), "norm sizes")?;
            Ok(self.gpu.rms_norm(&x.buffer, &weight.buffer, eps, x.len / width, width, 1, &mut out.buffer)?)
        })
    }

    fn group_rms_norm(
        &self,
        x: &GPUTensor,
        weight: &GPUTensor,
        group: usize,
        eps: f32,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.timed("group_rms_norm", || {
            GPUBackend::check(group > 0 && weight.len > 0 && weight.len.is_multiple_of(group), "norm group")?;
            GPUBackend::check(x.len == out.len && x.len.is_multiple_of(weight.len), "norm sizes")?;
            let groups: usize = weight.len / group;
            Ok(self.gpu.rms_norm(&x.buffer, &weight.buffer, eps, x.len / group, group, groups, &mut out.buffer)?)
        })
    }

    fn add(&self, x: &mut GPUTensor, y: &GPUTensor) -> Result<(), EngineError> {
        self.timed("add", || {
            let len: usize = x.len;
            Ok(self.gpu.add(&mut x.buffer, &y.buffer, len)?)
        })
    }

    fn activate(&self, x: &mut GPUTensor, scale: f32, f: Activation) -> Result<(), EngineError> {
        self.timed("activate", || {
            let f: ertlm_gpu::Activation = match f {
                Activation::Identity => ertlm_gpu::Activation::Identity,
                Activation::SiLU => ertlm_gpu::Activation::SiLU,
                Activation::Sigmoid => ertlm_gpu::Activation::Sigmoid,
            };
            let len: usize = x.len;
            Ok(self.gpu.activate(&mut x.buffer, len, scale, f)?)
        })
    }

    fn scale_rows(&self, x: &mut GPUTensor, s: &GPUTensor) -> Result<(), EngineError> {
        self.timed("scale_rows", || {
            GPUBackend::check(s.len > 0 && x.len > 0 && x.len.is_multiple_of(s.len), "row scales")?;
            let width: usize = x.len / s.len;
            Ok(self.gpu.scale_rows(&mut x.buffer, &s.buffer, s.len, width)?)
        })
    }

    fn hyper_mix(
        &self,
        normed: &GPUTensor,
        gate: &GPUTensor,
        n: usize,
        streams: usize,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.timed("hyper_mix", || {
            GPUBackend::check(
                n > 0
                    && streams > 0
                    && normed.len == gate.len
                    && out.len > 0
                    && out.len.checked_mul(streams) == Some(normed.len)
                    && out.len.is_multiple_of(n),
                "hyper-connection mix sizes",
            )?;
            let width: usize = out.len / n;
            Ok(self.gpu.hyper_mix(&normed.buffer, &gate.buffer, n, streams, width, &mut out.buffer)?)
        })
    }

    fn hyper_combine_norm(
        &self,
        residual: &mut GPUTensor,
        block: &GPUTensor,
        weights: &GPUTensor,
        streams: usize,
        norm: &GPUTensor,
        group: usize,
        eps: f32,
        normed: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        // One pass when each stream of a row is one group of the norm.
        if streams == 0
            || group.checked_mul(streams) != Some(norm.len)
            || block.len.checked_mul(streams) != Some(residual.len)
        {
            self.hyper_combine(residual, block, weights, streams)?;
            return self.group_rms_norm(residual, norm, group, eps, normed);
        }
        self.timed("hyper_combine_norm", || {
            GPUBackend::check(weights.len.is_multiple_of(streams), "hyper-connection combine sizes")?;
            let n: usize = weights.len / streams;
            GPUBackend::check(
                n > 0 && group > 0 && n.checked_mul(group) == Some(block.len) && normed.len == residual.len,
                "hyper-connection combine rows",
            )?;
            Ok(self.gpu.hyper_combine_norm(
                &mut residual.buffer,
                &block.buffer,
                &weights.buffer,
                n,
                streams,
                group,
                &norm.buffer,
                eps,
                &mut normed.buffer,
            )?)
        })
    }

    fn hyper_combine(
        &self,
        residual: &mut GPUTensor,
        block: &GPUTensor,
        weights: &GPUTensor,
        streams: usize,
    ) -> Result<(), EngineError> {
        self.timed("hyper_combine", || {
            GPUBackend::check(
                streams > 0
                    && block.len > 0
                    && block.len.checked_mul(streams) == Some(residual.len)
                    && weights.len.is_multiple_of(streams),
                "hyper-connection combine sizes",
            )?;
            let n: usize = weights.len / streams;
            GPUBackend::check(n > 0 && block.len.is_multiple_of(n), "hyper-connection combine rows")?;
            Ok(self.gpu.hyper_combine(
                &mut residual.buffer,
                &block.buffer,
                &weights.buffer,
                n,
                streams,
                block.len / n,
            )?)
        })
    }

    fn ngram_mix(
        &self,
        input: NgramMixInput<'_, GPUBackend>,
        history: &mut GPUTensor,
        hidden: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.timed("ngram_mix", || {
            let s = input.shape;
            let arguments: NgramArguments = NgramArguments {
                n: input.n,
                streams: s.streams,
                width: s.width,
                taps: s.conv_kernel,
                dilation: s.dilation,
                eps: s.eps,
            };
            let norms: [&DeviceBuffer; 3] = [&input.key_norm.buffer, &input.query_norm.buffer, &input.conv_norm.buffer];
            Ok(self.gpu.ngram_mix(
                arguments,
                &input.key.buffer,
                &input.value.buffer,
                norms,
                &input.conv.buffer,
                &mut history.buffer,
                &mut hidden.buffer,
            )?)
        })
    }

    fn swiglu(&self, gate: &mut GPUTensor, up: &GPUTensor, limit: Option<f32>) -> Result<(), EngineError> {
        self.timed("swiglu", || {
            GPUBackend::check(gate.len == up.len, "swiglu sizes")?;
            let len: usize = gate.len;
            Ok(self.gpu.swiglu(&mut gate.buffer, &up.buffer, len, limit)?)
        })
    }

    fn stream_mix(
        &self,
        x: &GPUTensor,
        weights: &GPUTensor,
        n: usize,
        streams: usize,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.timed("stream_mix", || {
            GPUBackend::check(n > 0 && out.len.is_multiple_of(n), "stream mix sizes")?;
            let width: usize = out.len / n;
            Ok(self.gpu.stream_mix(&x.buffer, &weights.buffer, n, streams, width, &mut out.buffer)?)
        })
    }

    fn stream_post(
        &self,
        block: &GPUTensor,
        x: &GPUTensor,
        post: &GPUTensor,
        comb: &GPUTensor,
        n: usize,
        streams: usize,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.timed("stream_post", || {
            GPUBackend::check(n > 0 && block.len.is_multiple_of(n), "stream post sizes")?;
            let width: usize = block.len / n;
            Ok(self.gpu.stream_post(
                &block.buffer,
                &x.buffer,
                &post.buffer,
                &comb.buffer,
                n,
                streams,
                width,
                &mut out.buffer,
            )?)
        })
    }

    fn copy_columns(
        &self,
        src: &GPUTensor,
        src_row: usize,
        src_at: usize,
        dst: &mut GPUTensor,
        dst_row: usize,
        dst_at: usize,
        n: usize,
        width: usize,
    ) -> Result<(), EngineError> {
        self.timed("copy_columns", || {
            Ok(self.gpu.copy_columns((&src.buffer, src_row, src_at), (&mut dst.buffer, dst_row, dst_at), n, width)?)
        })
    }

    fn latent_attention(
        &self,
        params: &LatentParams,
        input: LatentTensors<'_, GPUBackend>,
        cache: &mut LatentCache,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.timed("latent_attention", || {
            // The attention runs on the host (see crate::latent): its inputs are read back.
            let queries: Vec<f32> = self.read(input.queries)?;
            let keys: Vec<f32> = self.read(input.keys)?;
            let compress: Option<(Vec<f32>, Vec<f32>)> = match input.compress {
                Some((a, b)) => Some((self.read(a)?, self.read(b)?)),
                None => None,
            };
            let index: Option<[Vec<f32>; 4]> = match input.index {
                Some([a, b, c, d]) => Some([self.read(a)?, self.read(b)?, self.read(c)?, self.read(d)?]),
                None => None,
            };
            let inputs: LatentInputs<'_> = LatentInputs {
                n: input.n,
                start: input.start,
                queries: &queries,
                keys: &keys,
                compress: compress.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())),
                index: index.as_ref().map(|[kv, score, queries, weights]| IndexInputs { kv, score, queries, weights }),
            };
            let y: Vec<f32> = cache.forward(params, &inputs, self.cpu.kernels())?;
            GPUBackend::check(y.len() == out.len, "latent attention output size")?;
            Ok(out.buffer.write_f32_at(0, &y)?)
        })
    }

    fn heads(
        &self,
        x: &mut GPUTensor,
        layout: HeadLayout,
        norm: HeadNorm<'_, GPUBackend>,
        rope: Option<HeadRope<'_>>,
    ) -> Result<(), EngineError> {
        self.timed("heads", || {
            let l: HeadsLayout = HeadsLayout {
                n: layout.n,
                heads: layout.heads,
                row: layout.row,
                stride: layout.stride,
                offset: layout.offset,
                width: layout.width,
            };
            let norm: HeadsNorm<'_> = match norm {
                HeadNorm::None => HeadsNorm::None,
                HeadNorm::Plain(eps) => HeadsNorm::Plain(eps),
                HeadNorm::Weighted(w, eps) => HeadsNorm::Weighted(&w.buffer, eps),
            };
            let table: Option<Arc<DeviceBuffer>> = match &rope {
                Some(r) => Some(self.rope_table(r.rope)?),
                None => None,
            };
            let rope: Option<(Rotation<'_>, usize, bool)> =
                rope.as_ref().zip(table.as_deref()).map(|(r, t)| (GPUBackend::rotation(r.rope, t), r.start, r.inverse));
            Ok(self.gpu.heads(&mut x.buffer, l, norm, rope)?)
        })
    }

    fn fork_kv_cache(&self, cache: &PagedKV) -> Result<PagedKV, EngineError> {
        // The copy shares the pages until either writes to them.
        Ok(cache.fork())
    }

    fn truncate_kv_cache(&self, cache: &mut PagedKV, len: usize) -> Result<(), EngineError> {
        Ok(cache.truncate(len)?)
    }

    fn truncate_indexer_cache(&self, cache: &mut PagedIndexer, len: usize, _block: usize) -> Result<(), EngineError> {
        Ok(cache.truncate(len)?)
    }

    fn copy_recurrent_state(&self, state: &GPURecurrentState) -> Result<GPURecurrentState, EngineError> {
        self.timed("copy_recurrent_state", || {
            Ok(match state {
                GPURecurrentState::Device { history, state } => {
                    GPURecurrentState::Device { history: history.duplicate()?.into(), state: state.duplicate()?.into() }
                }
                GPURecurrentState::Host { history, state } => {
                    GPURecurrentState::Host { history: history.clone(), state: state.clone() }
                }
            })
        })
    }

    fn park_recurrent_state(&self, state: &GPURecurrentState) -> Result<GPURecurrentState, EngineError> {
        self.timed("park_recurrent_state", || {
            Ok(match state {
                GPURecurrentState::Device { history, state } => {
                    let mut h: Vec<f32> = vec![0.0; history.len_f32()];
                    let mut s: Vec<f32> = vec![0.0; state.len_f32()];
                    self.gpu.download_many(&mut [(history, &mut h), (state, &mut s)])?;
                    GPURecurrentState::Host { history: h, state: s }
                }
                GPURecurrentState::Host { history, state } => {
                    GPURecurrentState::Host { history: history.clone(), state: state.clone() }
                }
            })
        })
    }

    fn copy_indexer_cache(&self, cache: &PagedIndexer) -> Result<PagedIndexer, EngineError> {
        Ok(cache.fork()?)
    }

    fn plan_kv_cache(&self, widths: &[usize], positions: usize) -> Result<(), EngineError> {
        let positions: usize = self.kv_positions.min(positions);
        let mut plans: HashMap<usize, usize> = HashMap::new();
        for width in widths {
            let page: usize = self.kv_type.page_bytes(*width).ok_or_else(|| {
                EngineError::Unsupported(format!(
                    "a key/value cache of {width} values per position as {:?}",
                    self.kv_type
                ))
            })?;
            // Whole pages, as a cache takes them.
            let bytes: usize = positions.div_ceil(PagedKV::PAGE).saturating_mul(page);
            let entry: &mut usize = plans.entry(page).or_insert(0);
            *entry = entry.saturating_add(bytes);
        }
        *self.kv_planned.lock().unwrap_or_else(|e| e.into_inner()) =
            plans.values().fold(0, |a, b| a.saturating_add(*b));
        *self.kv_plans.lock().unwrap_or_else(|e| e.into_inner()) = plans;
        Ok(())
    }

    fn plan_indexer_cache(&self, caches: &[(usize, usize)], positions: usize) -> Result<(), EngineError> {
        // Indexer pages may be the size of key/value pages and share their
        // pool (as Qwen4's: 1024 keys of 128 f32, 256 positions of 2 x 2 x
        // 256 f16), so they join the same plan.
        let positions: usize = self.kv_positions.min(positions);
        let mut plans = self.kv_plans.lock().unwrap_or_else(|e| e.into_inner());
        let mut planned = self.kv_planned.lock().unwrap_or_else(|e| e.into_inner());
        for (dim, block) in caches {
            Self::check((1..=1024).contains(dim) && *block > 0, "block indexer shape")?;
            let page: usize = PagedIndexer::page_bytes(*dim);
            let bytes: usize = positions.div_ceil(*block).div_ceil(PagedIndexer::PAGE).saturating_mul(page);
            let entry: &mut usize = plans.entry(page).or_insert(0);
            *entry = entry.saturating_add(bytes);
            *planned = planned.saturating_add(bytes);
        }
        Ok(())
    }

    fn kv_cache(&self, width: usize) -> Result<PagedKV, EngineError> {
        let bytes: usize = self.kv_type.page_bytes(width).ok_or_else(|| {
            EngineError::Unsupported(format!("a key/value cache of {width} values per position as {:?}", self.kv_type))
        })?;
        Ok(PagedKV::new(&self.page_pool(bytes)?, self.kv_type, width)?)
    }

    fn store_kv(
        &self,
        s: crate::backend::AttentionShape,
        keys: &GPUTensor,
        values: &GPUTensor,
        cache: &mut PagedKV,
    ) -> Result<(), EngineError> {
        Self::check(s.valid_kv(cache.len(), cache.width(), keys.len, values.len), "KV update")?;
        cache.append(&keys.buffer, &values.buffer, s.n)?;
        Ok(())
    }

    fn gated_attention(
        &self,
        input: AttentionInput<'_, GPUBackend>,
        cache: &mut PagedKV,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.timed("gated_attention", || {
            let AttentionInput { shape: s, query_gate, keys, values, selection } = input;
            Self::check(s.valid_queries(query_gate.len, out.len), "attention geometry")?;
            self.store_kv(s, keys, values, cache)?;
            let shape: PagedShape =
                PagedShape { n: s.n, start: s.start, heads: s.heads, kv_heads: s.kv_heads, head_dim: s.head_dim };
            if let Err(error) = cache.attention(&query_gate.buffer, shape, selection, &mut out.buffer) {
                cache.truncate(s.start)?;
                return Err(error.into());
            }
            Ok(())
        })
    }

    fn indexer_cache(&self, shape: &BlockSelectShape) -> Result<PagedIndexer, EngineError> {
        Self::check((1..=1024).contains(&shape.dim) && shape.block > 0, "block indexer shape")?;
        let pool: Arc<PagePool> = self.page_pool(PagedIndexer::page_bytes(shape.dim))?;
        Ok(PagedIndexer::new(&pool, shape.dim, shape.block)?)
    }

    fn select_blocks(
        &self,
        queries: &GPUTensor,
        raw_keys: &GPUTensor,
        shape: BlockSelectShape,
        key_norm: &GPUTensor,
        rope: &Rope,
        cache: &mut PagedIndexer,
    ) -> Result<Option<BlockSelection>, EngineError> {
        self.timed("select_blocks", || {
            let dim: usize = shape.dim;
            GPUBackend::check(
                shape.valid_sizes(queries.len, raw_keys.len)
                    && cache.dim() == dim
                    && cache.block() == shape.block
                    && key_norm.len == dim
                    && cache.len() == shape.start,
                "block selection sizes",
            )?;
            let table: Arc<DeviceBuffer> = self.rope_table(rope)?;
            let rotation: Rotation<'_> = GPUBackend::rotation(rope, &table);
            cache.append(&raw_keys.buffer, shape.n, &key_norm.buffer, shape.eps, rotation)?;
            if BlockIndexer::keeps_everything(&shape) {
                return Ok(None);
            }
            Ok(Some(cache.select(&queries.buffer, shape.n, shape.heads, shape.top_blocks)?))
        })
    }

    fn experts(&self, layers: Vec<Vec<ExpertMatrices>>) -> Result<Vec<GPUExperts>, EngineError> {
        // The same number of experts per layer: every layer routes the same
        // number of experts per token, so none needs the room more.
        let bytes: usize = layers
            .iter()
            .flatten()
            .map(|e| self.device_bytes(&e.gate) + self.device_bytes(&e.up) + self.device_bytes(&e.down))
            .max()
            .unwrap_or(0);
        let computes = |e: &ExpertMatrices| -> bool {
            [&e.gate, &e.up, &e.down].iter().all(|m| GPU::supports_type(m.element_type.id()))
        };
        let supported: bool = layers.iter().flatten().all(computes);
        let mut room: usize = if bytes == 0 { 0 } else { self.expert_room()? };
        let mut in_place: Vec<Option<Arc<Mutex<ExpertCache>>>> = Vec::with_capacity(layers.len());
        for matrices in &layers {
            let size: usize = matrices.iter().map(ExpertMatrices::bytes).sum();
            let reads =
                self.is_unified() && size <= room && matrices.iter().all(computes) && self.expert_limit.is_none();
            let cache = if reads { self.experts_in_place(matrices, room)? } else { None };
            if cache.is_some() {
                room -= size;
            }
            in_place.push(cache);
        }
        // Less the slack of their blocks, so that the key/value set-aside
        // stays free.
        let fit: usize = if bytes == 0 || !supported { 0 } else { room.saturating_sub(GPU::PERSISTENT_SLACK) / bytes };
        let others: usize = in_place.iter().filter(|cache| cache.is_none()).count();
        let per_layer: usize = (fit / others.max(1)).min(self.expert_limit.unwrap_or(usize::MAX));
        let pin: bool = self.pins(&layers);
        let mut plans: Vec<BlockPlan> = Vec::with_capacity(layers.len());
        for (matrices, cache) in layers.iter().zip(&in_place) {
            // Every expert of a layer in the same layout, or none on the GPU.
            let layout = if cache.is_none() { self.slot_layout(matrices) } else { None };
            plans.push(layout.map_or_else(BlockPlan::default, |(layout, slot_bytes)| {
                let count: usize = per_layer.min(matrices.len());
                BlockPlan { layout, slot_bytes, count, group: GPUExperts::group(count, slot_bytes) }
            }));
        }
        // Blocks of `group` slots, each of which can be freed whole: the first
        // of every layer, then the second, and so on, as they are given up in
        // the opposite order (see GPUExperts::give_up). What is given up
        // together then lies together, and goes back to the driver.
        let mut memory: Vec<Vec<Arc<DeviceExpert>>> = plans.iter().map(|_| Vec::new()).collect();
        while plans.iter().zip(&memory).any(|(plan, memory)| memory.len() < plan.count) {
            for (plan, memory) in plans.iter_mut().zip(&mut memory) {
                let size: usize = plan.group.min(plan.count - memory.len());
                if size == 0 {
                    continue;
                }
                match self.gpu.alloc_exact(size * plan.slot_bytes) {
                    Ok(block) => {
                        memory.extend(DeviceExpert::carve(Arc::new(block.into()), plan.layout, plan.slot_bytes, size))
                    }
                    // Less room than planned: the layer keeps what it has.
                    Err(error) if error.is_out_of_memory() => plan.count = memory.len(),
                    Err(error) => return Err(error.into()),
                }
            }
        }
        let mut placed: Vec<GPUExperts> = Vec::with_capacity(layers.len());
        for (((matrices, cache), plan), memory) in layers.into_iter().zip(in_place).zip(plans).zip(memory) {
            if let Some(cache) = cache {
                let pinned: Arc<PinnedExperts> = Arc::default();
                placed.push(GPUExperts { cache, matrices, pinned, prefetch: Mutex::new(None) });
                continue;
            }
            // Pinned memory is what the GPU copies experts from to compute
            // them: experts of a type it has no kernels for are not pinned,
            // and so stay the CPU's (pinned, they were sent to the GPU by
            // their cost alone, and every call of the layer failed there).
            let pinned: PinnedExperts = if pin && matrices.iter().all(computes) {
                self.register_experts(&matrices)
            } else {
                PinnedExperts::default()
            };
            let mut slots: Vec<Slot> = Vec::with_capacity(plan.count);
            let mut resident: Vec<Option<usize>> = vec![None; matrices.len()];
            // The first experts fill the slots until the counts say better.
            for (e, (m, memory)) in matrices.iter().zip(memory).enumerate() {
                let targets = memory.blocks.iter().zip(&memory.matrices);
                for (matrix, (block, target)) in [&m.gate, &m.up, &m.down].into_iter().zip(targets) {
                    let (data, _, _) = GPUBackend::stored(self.compacts(matrix), matrix, Some(self.cpu.kernels()));
                    block.write_bytes_at(target.offset, &data)?;
                }
                slots.push(Slot { memory: Some(memory), holds: Some(e), moving: None });
                resident[e] = Some(e);
            }
            let BlockPlan { layout, slot_bytes, group, .. } = plan;
            let counts: Vec<f64> = vec![0.0; matrices.len()];
            let cache: Arc<Mutex<ExpertCache>> =
                Arc::new(Mutex::new(ExpertCache { slots, resident, counts, calls: 0, layout, slot_bytes, group }));
            self.expert_caches.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&cache));
            placed.push(GPUExperts { cache, matrices, pinned: Arc::new(pinned), prefetch: Mutex::new(None) });
        }
        // What placement really left: the experts' memory comes in whole
        // arena chunks, so the set-aside may be more than is free beyond
        // the reserve and the long passes' temporaries.
        let (free, _) = self.gpu.memory();
        let left: usize = free.saturating_sub(self.reserve.saturating_add(self.extra_work()));
        let mut set_aside = self.kv_set_aside.lock().unwrap_or_else(|e| e.into_inner());
        *set_aside = (*set_aside).min(left);
        drop(set_aside);
        Ok(placed)
    }

    fn prepare_experts(&self, experts: &GPUExperts, n: usize, ahead: bool) -> Result<bool, EngineError> {
        // Only for passes that will use nearly every expert.
        let computes =
            |e: &ExpertMatrices| [&e.gate, &e.up, &e.down].iter().all(|m| GPU::supports_type(m.element_type.id()));
        if n < GPUBackend::PREFETCH_TOKENS || !experts.matrices.iter().all(computes) {
            return Ok(false);
        }
        if !ahead {
            self.pace_moe()?;
            if n > GPUBackend::PLACED_PASS_TOKENS {
                self.make_room_for_pass(experts, n)?;
            }
        }
        // A copy started earlier (while the layer before ran) stays:
        // replacing it would free memory the side stream may still write.
        if let Some(p) = experts.prefetch.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return Ok(p.complete);
        }
        let mut wanted: Vec<usize> = {
            let cache = experts.lock();
            (0..experts.matrices.len()).filter(|e| cache.resident[*e].is_none()).collect()
        };
        if wanted.is_empty() {
            return Ok(true);
        }
        // What the pass itself needs comes first: the copy takes what is left
        // of the budget after the pass's temporaries.
        // (A free slot of the copy ring holds memory the copy can take too.)
        let spare: usize = {
            let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            ring.slots
                .iter()
                .filter(|(_, state)| !state.lock().unwrap_or_else(|e| e.into_inner()).busy)
                .map(|(buffer, _)| buffer.bytes())
                .max()
                .unwrap_or(0)
        };
        let left: usize =
            self.gpu.available().saturating_sub(n * GPUBackend::TEMPORARY_PER_TOKEN).saturating_add(spare);
        let all = wanted.iter().map(|e| &experts.matrices[*e]);
        let (layout, bytes) = self.stream_layout(all, self.stream_budget().min(left));
        if layout.is_empty() {
            return Ok(false);
        }
        // Only an optimisation: without a slot, the call copies them itself.
        let Some((memory, state, after)) = self.ring_slot(bytes, ahead)? else { return Ok(false) };
        let complete = layout.len() == wanted.len();
        wanted.truncate(layout.len());
        let group: Vec<_> = wanted.iter().map(|&e| (e, &experts.matrices[e])).collect();
        let copied = self.copy_into(&group, &layout, &experts.pinned, &memory, after, true);
        let slot: Option<(Arc<GPU>, Arc<SlotState>)> = Some((Arc::clone(&self.gpu), state));
        // (Made before the copy's result is looked at: on an error, dropping
        // it gives the slot back after whatever of the copy was queued.)
        let failed = || Arc::new(OnceLock::from(Err(EngineError::Device("no copy was started".into()))));
        let done = copied.as_ref().map_or_else(|_| failed(), Arc::clone);
        let prefetch = Prefetch { experts: wanted, layout, memory, done, complete, slot };
        copied?;
        *experts.prefetch.lock().unwrap_or_else(|e| e.into_inner()) = Some(prefetch);
        Ok(complete)
    }

    fn pass_tokens(&self, chunk: usize, most: usize) -> usize {
        let chunk: usize = chunk.max(1);
        // (Longer passes spare copies of experts, which only cards make.)
        if most <= chunk || self.is_unified() {
            return chunk;
        }
        // The memory free and the experts' (which they give up for long
        // passes), less the copies of a layer's experts and the next's
        // (all of them, when they have given theirs up) and some to spare.
        // (The list's lock is not held while a cache is locked, and a cache
        // in use is passed over, counted as holding nothing: an allocation
        // in a step may reclaim, which takes the list's lock while it holds
        // that cache's.)
        let caches: Vec<Arc<Mutex<ExpertCache>>> =
            self.expert_caches.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
        let (mut held, mut layer): (usize, usize) = (0, 0);
        for cache in &caches {
            let Ok(c) = cache.try_lock() else { continue };
            held += c.slots.iter().filter(|s| s.memory.is_some()).count() * c.slot_bytes;
            layer = layer.max(c.resident.len() * c.slot_bytes);
        }
        let available: usize = self.gpu.available();
        let room: usize = available.saturating_add(held).saturating_sub(2 * layer + GPUBackend::PASS_SPARE);
        // A short tail may join the pass (an eighth more; Engine::pass_length).
        let fits: usize = room / (GPUBackend::PASS_PER_TOKEN + GPUBackend::PASS_PER_TOKEN / 8) / chunk * chunk;
        fits.clamp(chunk, most / chunk * chunk)
    }

    fn moe(
        &self,
        x: &GPUTensor,
        n: usize,
        logits: &GPUTensor,
        fixed: Option<&[usize]>,
        experts: &GPUExperts,
        routing: &Routing,
        shared: Option<SharedExpert<'_, GPUBackend>>,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.timed("moe", || {
            GPUBackend::check(
                n > 0
                    && routing.experts > 0
                    && experts.matrices.len() == routing.experts
                    && n.checked_mul(routing.experts) == Some(logits.len),
                "router size",
            )?;
            let hidden: usize = experts.matrices.first().map(|e| e.gate.columns).unwrap_or(0);
            GPUBackend::check(
                hidden > 0 && n.checked_mul(hidden) == Some(x.len) && out.len == x.len,
                "expert input size",
            )?;
            let k: usize = routing.top_k;
            GPUBackend::check(k > 0 && k <= routing.experts, "number of routed experts")?;
            // The shared expert runs with the routed ones when its matrices are
            // on the GPU in a form the fused kernels read.
            let fused: Option<(ExpertShape, DeviceExpertParts<'_>)> = match &shared {
                Some(SharedExpert {
                    gate: GPUWeight::Device(g),
                    up: GPUWeight::Device(u),
                    down: GPUWeight::Device(d),
                    ..
                }) => {
                    let parts: DeviceExpertParts<'_> =
                        DeviceExpertParts { gate: g.view(), up: u.view(), down: d.view() };
                    parts.shape().filter(|s| s.hidden == hidden).map(|s| (s, parts))
                }
                _ => None,
            };
            if fixed.is_none()
                && self.timed("moe:on_device", || {
                    self.moe_routed_on_device(x, n, logits, experts, routing, &shared, &fused, out)
                })?
            {
                return Ok(());
            }
            // One wait for the router's logits, the input (for the experts the
            // CPU computes) and the shared expert's gate. A long window's input
            // is fetched only if the CPU computes some of its experts.
            let eager: bool = x.len <= GPUBackend::EAGER_INPUT_VALUES;
            let mut scores = self.cpu.zeros(logits.len)?;
            let mut input = self.cpu.zeros(if eager { x.len } else { 0 })?;
            let mut shared_logits = self.cpu.zeros(n)?;
            let gate_logits: Option<&GPUTensor> =
                shared.as_ref().and_then(|s| s.gate_logits).filter(|_| fused.is_some());
            if let Some(g) = gate_logits {
                GPUBackend::check(g.len >= n, "shared expert gate size")?;
            }
            {
                let mut downloads: Vec<(&DeviceBuffer, &mut [f32])> = vec![(&logits.buffer, &mut scores)];
                if eager {
                    downloads.push((&x.buffer, &mut input));
                }
                if let Some(g) = gate_logits {
                    downloads.push((&g.buffer, &mut shared_logits));
                }
                self.timed("moe:download", || Ok(self.gpu.download_many(&mut downloads)?))?;
            }
            let routes: Vec<Route> = self.timed("moe:routes", || {
                if n < Routing::PARALLEL_TOKENS {
                    routing.routes(&scores, n, fixed)
                } else {
                    self.cpu.kernels().install(|| routing.routes(&scores, n, fixed))
                }
            })?;
            let batches: ExpertBatches = ExpertBatches::new(&routes, routing.experts);
            let cache = experts.lock();
            let (host_batches, device_batches): (Vec<&ExpertBatch>, Vec<_>) =
                batches.batches.iter().partition(|(e, _)| cache.resident[*e].is_none());
            // The experts not on the GPU: from pinned memory, shared between
            // the CPU and copies to the GPU by their costs (which sends nearly
            // all of a long prompt's to the GPU); without it, all copied to the
            // GPU for calls of many tokens (see GPUBackend::STREAM_TOKENS), else
            // all computed by the CPU.
            let stream: bool = experts.pinned.is_empty()
                && n >= GPUBackend::STREAM_TOKENS
                && experts
                    .matrices
                    .first()
                    .is_some_and(|e| [&e.gate, &e.up, &e.down].iter().all(|m| GPU::supports_type(m.element_type.id())));
            // Experts copied ahead (prepare_experts) are on the GPU already.
            let prefetch: Option<Prefetch> = experts.prefetch.lock().unwrap_or_else(|e| e.into_inner()).take();
            let copied = |e: &usize| prefetch.as_ref().is_some_and(|p| p.experts.contains(e));
            let (ready, host_batches): (Vec<_>, Vec<_>) = host_batches.into_iter().partition(|(e, _)| copied(e));
            // What the copy ahead holds is not available to the rest.
            let held: usize = prefetch.as_ref().map_or(0, |p| p.memory.bytes());
            let budget: usize = self.stream_budget().saturating_sub(held).max(GPUBackend::STREAM_FLOOR);
            let (host_batches, mut streamed): (Vec<_>, Vec<_>) =
                if stream { (Vec::new(), host_batches) } else { self.share_misses(experts, host_batches) };
            streamed.extend(ready);
            let host: bool = !host_batches.is_empty();
            if host && !eager {
                // download_many waits for earlier work on the main stream.
                // Do this before queuing the experts so the CPU can work
                // while their weights cross PCIe and the GPU computes.
                input = self.cpu.zeros(x.len)?;
                self.timed("moe:input", || Ok(self.gpu.download_many(&mut [(&x.buffer, &mut input)])?))?;
            }
            // Pack small sets of host rows in route order. The table
            // and CPU rows share one transfer with the weights. Bound the
            // additional staging space on long or predominantly CPU passes.
            let cpu_rows = host_batches.iter().fold(0usize, |sum, (_, ts)| sum.saturating_add(ts.len()));
            let packed = host
                && cpu_rows.saturating_mul(hidden).saturating_add(n * k).saturating_mul(size_of::<f32>())
                    <= (budget / 4).min(64 << 20);
            // Routed slots, the optional shared expert, and (outside
            // the staging budget) one partial CPU sum for each token.
            let shared_rows: usize = if fused.is_some() { n } else { 0 };
            let rows = (n * k)
                .checked_add(shared_rows)
                .and_then(|size| size.checked_add(if host && !packed { n } else { 0 }))
                .ok_or_else(|| EngineError::Invalid("too many expert rows".into()))?;
            let entries =
                rows.checked_mul(hidden).ok_or_else(|| EngineError::Invalid("expert buffer size overflow".into()))?;
            let mut slots: GPUTensor = self.alloc(entries)?;
            let limit: Option<f32> = shared.as_ref().and_then(|s| s.limit);
            let shared_job = fused.map(|(shape, parts)| shared_expert_job(shape, parts, n, k, limit));
            // The GPU's experts are queued first and run while the CPU computes the others.
            let resident: Vec<ResidentExpert<'_>> = device_batches
                .iter()
                .map(|(e, tokens)| {
                    let slot: &Slot = &cache.slots[cache.resident[*e].expect("partitioned")];
                    (slot.memory.as_ref().expect("a resident expert's slot has memory").parts(), tokens.as_slice())
                })
                .collect();
            self.timed("moe:resident", || {
                self.queue_experts(&resident, shared_job, routing.swiglu_limit, x, n, k, rows, &mut slots)
            })?;
            // Experts copied ahead run from their copy; the rest are copied now.
            let mut later: Vec<StreamExpert<'_>> = Vec::new();
            let mut early: Vec<ResidentExpert<'_>> = Vec::new();
            for (e, tokens) in &streamed {
                let copied: Option<usize> = prefetch.as_ref().and_then(|p| p.experts.binary_search(e).ok());
                match (copied, &prefetch) {
                    (Some(i), Some(p)) => {
                        let m: &ExpertMatrices = &experts.matrices[*e];
                        let view = |(at, element_type, row_bytes): (usize, GGMLType, usize), m: &Matrix| MatrixRef {
                            buffer: &p.memory,
                            offset: at,
                            element_type: element_type.id(),
                            rows: m.rows,
                            columns: m.columns,
                            row_bytes,
                        };
                        let [g, u, d] = p.layout[i];
                        let parts =
                            DeviceExpertParts { gate: view(g, &m.gate), up: view(u, &m.up), down: view(d, &m.down) };
                        early.push((parts, tokens.as_slice()));
                    }
                    _ => later.push((*e, &experts.matrices[*e], tokens.as_slice())),
                }
            }
            if let Some(p) = &prefetch {
                self.timed("moe:wait", || GPUBackend::wait_for_copy(&p.done))?;
                self.timed("moe:early", || {
                    self.queue_experts(&early, None, routing.swiglu_limit, x, n, k, rows, &mut slots)
                })?;
            }
            self.timed("moe:stream", || {
                self.stream_experts(&later, &experts.pinned, budget, routing.swiglu_limit, x, n, k, rows, &mut slots)
            })?;
            drop(early);
            drop(prefetch);
            let mut weights: Vec<f32> = routes.iter().flat_map(|r| r.iter().map(|(_, w)| *w)).collect();
            if fused.is_some() {
                weights
                    .extend(shared_logits.iter().map(|l| if gate_logits.is_some() { Ops::sigmoid(*l) } else { 1.0 }));
            }
            drop(cache);
            if host {
                // Match every CPU result to its original route, even after sorting the work.
                let jobs: Vec<(&ExpertMatrices, &[(usize, usize)])> =
                    host_batches.iter().map(|(e, tokens)| (&experts.matrices[*e], tokens.as_slice())).collect();
                self.gpu.start()?;
                let results: Vec<Vec<f32>> =
                    self.timed("moe:cpu", || Ok(self.cpu.experts(&jobs, &input, routing.swiglu_limit)))?;
                let mut by_slot: Vec<Option<&[f32]>> = vec![None; n * k];
                for ((_, tokens), y) in host_batches.iter().zip(&results) {
                    for ((t, slot), row) in tokens.iter().zip(y.chunks_exact(hidden)) {
                        by_slot[t * k + slot] = Some(row);
                    }
                }
                if packed {
                    self.timed("moe:mixed", || {
                        Ok(self.gpu.moe_combine_rows(
                            &slots.buffer,
                            &weights,
                            &by_slot,
                            fused.is_some(),
                            n,
                            k,
                            hidden,
                            &mut out.buffer,
                        )?)
                    })?;
                } else {
                    let mut sums = self.cpu.zeros(x.len)?;
                    for (i, row) in by_slot.iter().enumerate() {
                        if let Some(row) = row {
                            Ops::axpy(&mut sums[i / k * hidden..][..hidden], weights[i], row);
                            weights[i] = 0.0;
                        }
                    }
                    slots.buffer.write_f32_at((n * k + shared_rows) * hidden, &sums)?;
                }
            }
            if !packed {
                let weights: GPUTensor = self.tensor(&weights)?;
                self.timed("moe:combine", || {
                    Ok(self.gpu.moe_combine(
                        &slots.buffer,
                        &weights.buffer,
                        fused.is_some(),
                        host,
                        n,
                        k,
                        hidden,
                        &mut out.buffer,
                    )?)
                })?;
            }
            if let (Some(s), None) = (&shared, &fused) {
                s.add_to(self, x, n, hidden, out)?;
            }
            self.timed("moe:count", || experts.count(self, &routes))?;
            Ok(())
        })
    }

    fn recurrent_state(&self, shape: &DeltaNetShape) -> Result<GPURecurrentState, EngineError> {
        shape.check()?;
        Ok(GPURecurrentState::Device {
            history: self.gpu.zeros(shape.channels() * (shape.conv_kernel - 1) * 4)?.into(),
            state: self.gpu.zeros(shape.value_heads * shape.key_dim * shape.value_dim * 4)?.into(),
        })
    }

    fn delta_net_pair(
        &self,
        input: &DeltaNetInput<'_, GPUBackend>,
        state: &mut GPURecurrentState,
        out: &mut GPUTensor,
    ) -> Result<Option<GPURecurrentState>, EngineError> {
        if input.n != 2 {
            return Ok(None);
        }
        self.run_delta_net(input, state, out, true)
    }

    fn delta_net(
        &self,
        input: DeltaNetInput<'_, GPUBackend>,
        state: &mut GPURecurrentState,
        out: &mut GPUTensor,
    ) -> Result<(), EngineError> {
        self.run_delta_net(&input, state, out, false).map(drop)
    }
}

impl GPUBackend {
    fn run_delta_net(
        &self,
        input: &DeltaNetInput<'_, GPUBackend>,
        state: &mut GPURecurrentState,
        out: &mut GPUTensor,
        checkpoint: bool,
    ) -> Result<Option<GPURecurrentState>, EngineError> {
        self.timed("delta_net", || {
            let s: DeltaNetShape = input.shape;
            s.check()?;
            let arguments: DeltaNetArguments<'_> = DeltaNetArguments {
                n: input.n,
                key_heads: s.key_heads,
                value_heads: s.value_heads,
                key_dim: s.key_dim,
                value_dim: s.value_dim,
                conv_kernel: s.conv_kernel,
                eps: s.eps,
                sigmoid_gate: s.gate == GateActivation::Sigmoid,
                qkv: &input.qkv.buffer,
                z: &input.z.buffer,
                alpha: &input.alpha.buffer,
                beta: &input.beta.buffer,
                conv: &input.conv.buffer,
                a: &input.a.buffer,
                dt_bias: &input.dt_bias.buffer,
                norm: &input.norm.buffer,
            };
            // A parked state moves back to the GPU.
            if let GPURecurrentState::Host { history, state: values } = state {
                let restored = GPURecurrentState::Device {
                    history: self.gpu.upload_f32(history)?.into(),
                    state: self.gpu.upload_f32(values)?.into(),
                };
                *state = restored;
            }
            let GPURecurrentState::Device { history, state } = state else { unreachable!("moved to the GPU above") };
            if checkpoint {
                let mut h = self.gpu.alloc(history.bytes())?;
                let mut s = self.gpu.alloc(state.bytes())?;
                self.gpu.delta_net(arguments, history, state, &mut out.buffer, Some((&mut h, &mut s)))?;
                Ok(Some(GPURecurrentState::Device { history: h.into(), state: s.into() }))
            } else {
                self.gpu.delta_net(arguments, history, state, &mut out.buffer, None)?;
                Ok(None)
            }
        })
    }
}

impl Drop for GPUBackend {
    fn drop(&mut self) {
        // The mover thread holds the GPU too: it must let go before the
        // backend is gone, or it may free the GPU's context while the
        // process exits and the platform's runtime is being torn down (seen
        // as a crash in hipFree at exit after long prompts).
        let mover = self.mover.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        if let Some((send, thread)) = mover {
            drop(send);
            let _ = thread.join();
        }
        let Some(profile) = &self.profile else { return };
        let table = profile.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(&&'static str, &(u64, f64))> = table.iter().collect();
        rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        let total: f64 = rows.iter().map(|r| r.1.1).sum();
        eprintln!("{:24} {:>10} {:>10} {:>10} {:>6}", "operation", "calls", "seconds", "ms/call", "%");
        for (name, (calls, seconds)) in rows {
            eprintln!(
                "{:24} {:>10} {:>10.3} {:>10.3} {:>6.1}",
                name,
                calls,
                seconds,
                seconds * 1e3 / *calls as f64,
                100.0 * seconds / total
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};

    /// A copy ahead that failed is reported once. The next pass copies again.
    #[test]
    fn a_failed_copy_ahead_does_not_outlive_its_pass() {
        let Some(info) = GPUBackend::devices().into_iter().next() else { return };
        let (hidden, ff, count, n) = (64usize, 64usize, 4usize, GPUBackend::PREFETCH_TOKENS);
        let mut file = GGUFWriter::new();
        file.set("general.architecture", GGUFValue::String("test".into()));
        for name in ["gate", "up", "down"] {
            let shape = [hidden as u64, ff as u64, count as u64];
            file.tensor(name, &shape, GGMLType::F32, vec![0u8; hidden * ff * count * 4]).unwrap();
        }
        let path = std::env::temp_dir().join(format!("ertlm-failed-copy-{}.gguf", std::process::id()));
        file.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
        let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let weights = crate::weights::Weights::new(Arc::new(split)).unwrap();
        let matrices = |name: &str| weights.matrices(name, hidden, ff, count).unwrap().into_iter();
        let layer: Vec<ExpertMatrices> = matrices("gate")
            .zip(matrices("up"))
            .zip(matrices("down"))
            .map(|((gate, up), down)| ExpertMatrices { gate, up, down })
            .collect();
        let b = GPUBackend::open(&info, CPUKernels::new(2), 1 << 30, GPUSettings::default())
            .unwrap()
            .with_expert_limit(Some(0));
        let experts = b.experts(vec![layer]).unwrap().pop().unwrap();
        let routing = Routing {
            experts: count,
            top_k: 2,
            gating: Gating::Softmax,
            normalize: true,
            normalize_epsilon: None,
            scale: 1.0,
            bias: None,
            swiglu_limit: None,
        };
        let (x, logits) = (b.zeros(n * hidden).unwrap(), b.zeros(n * count).unwrap());
        let mut out = b.zeros(n * hidden).unwrap();
        let mut pass = || b.moe(&x, n, &logits, None, &experts, &routing, None, &mut out);
        assert!(b.prepare_experts(&experts, n, false).unwrap());
        let failed = Arc::new(OnceLock::from(Err(EngineError::Device("no memory".into()))));
        experts.prefetch.lock().unwrap().as_mut().unwrap().done = failed;
        assert!(pass().is_err());
        assert!(b.prepare_experts(&experts, n, false).unwrap());
        pass().unwrap();
    }
}
