//! Device memory, host memory a device reaches, and copies between them.

use std::any::Any;
use std::collections::HashMap;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use mibri::kernel::Element;
use mibri::{BackendKind, Buffer, Commands, DeviceInfo, Fence, MemoryLocation};

use crate::device::Device;
use crate::error::{DeviceError, Size};

/// Memory on a device. Dropping it gives it back once the work queued before
/// that reads or writes it is done.
pub struct DeviceBuffer {
    device: Arc<Device>,
    memory: Buffer<u8>,
    bytes: usize,
    kind: BufferKind,
    /// Work queued up to this position may use the memory still, for a buffer
    /// that had it before: see [`Device::position`].
    since: u64,
    /// The last copy alongside the main queue into this memory. Such a copy
    /// is not in the order of the work queued on the device, which is what
    /// lets dropped memory go to later work at once.
    behind: Mutex<Option<Fence>>,
    /// Whether the main queue waits for that copy already.
    awaited: AtomicBool,
}

/// Where the memory of a [`DeviceBuffer`] goes when it is dropped.
enum BufferKind {
    /// To the pool of temporaries, under its size class.
    Pooled(usize),
    /// To the driver.
    Exact { _counted: Counted },
    /// A part of the arena, which lives as long as the device.
    Persistent,
    /// Memory of the host that the device uses in place.
    Imported { _registration: Arc<Registration> },
}

/// The bytes this program allocated on a device through every [`Device`]
/// opened on it by the same backend, so that a limit holds for several models
/// together. (What was allocated through another backend shows only in what
/// the driver says is free.)
struct Held {
    backend: BackendKind,
    index: usize,
    bytes: AtomicUsize,
    /// Those of them that are pages of files, used in place.
    in_place: AtomicUsize,
}

impl Held {
    /// Those of the devices that are open.
    fn of(info: &DeviceInfo) -> Arc<Held> {
        static OPEN: Mutex<Vec<Weak<Held>>> = Mutex::new(Vec::new());
        let mut open = Device::lock(&OPEN);
        open.retain(|held| held.strong_count() > 0);
        let known = open.iter().filter_map(Weak::upgrade);
        if let Some(held) = known.into_iter().find(|h| h.backend == info.backend && h.index == info.index) {
            return held;
        }
        let held = Arc::new(Held {
            backend: info.backend,
            index: info.index,
            bytes: AtomicUsize::new(0),
            in_place: AtomicUsize::new(0),
        });
        open.push(Arc::downgrade(&held));
        held
    }
}

/// The bytes a [`Device`] allocated.
pub(crate) struct Account {
    hardware: Arc<Held>,
    /// All bytes of buffers dropped so far, which queued work may still use,
    /// and those of them that are the driver's again: a dropped buffer counts
    /// until the work queued before was waited for.
    given: AtomicUsize,
    returned: AtomicUsize,
    /// This `Device`'s part of the hardware's, given back at the end.
    own: AtomicUsize,
}

impl Drop for Account {
    fn drop(&mut self) {
        // (Weights in the arena are never given back one by one.)
        self.hardware.bytes.fetch_sub(*self.own.get_mut(), Ordering::Relaxed);
    }
}

impl Account {
    pub fn new(info: &DeviceInfo) -> Account {
        Account {
            hardware: Held::of(info),
            given: AtomicUsize::new(0),
            returned: AtomicUsize::new(0),
            own: AtomicUsize::new(0),
        }
    }

    fn take(&self, bytes: usize) {
        self.own.fetch_add(bytes, Ordering::Relaxed);
        self.hardware.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Take `bytes` if all that is held then stays within `limit`: checked
    /// and taken at once, as other threads allocate too.
    fn reserve(&self, bytes: usize, limit: usize) -> bool {
        let more = |held: usize| held.checked_add(bytes).filter(|held| *held <= limit);
        let taken = self.hardware.bytes.try_update(Ordering::Relaxed, Ordering::Relaxed, more).is_ok();
        if taken {
            self.own.fetch_add(bytes, Ordering::Relaxed);
        }
        taken
    }

    /// The driver has `bytes` (again).
    fn release(&self, bytes: usize) {
        self.own.fetch_sub(bytes, Ordering::Relaxed);
        self.hardware.bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    fn give(&self, bytes: usize) {
        self.given.fetch_add(bytes, Ordering::Relaxed);
    }

    fn returning(&self) -> bool {
        self.given.load(Ordering::Relaxed) != self.returned.load(Ordering::Relaxed)
    }

    /// All that was given so far: for [`Account::returned_up_to`], once the
    /// work queued by then is over.
    pub fn given(&self) -> usize {
        self.given.load(Ordering::Relaxed)
    }

    /// The driver has what was given up to `given`. (Of several threads that
    /// waited for the same bytes, one counts them.)
    pub fn returned_up_to(&self, given: usize) {
        let before = self.returned.fetch_max(given, Ordering::Relaxed);
        self.release(given.saturating_sub(before));
    }

    /// Through every [`Device`] opened on the hardware.
    fn held(&self) -> usize {
        self.hardware.bytes.load(Ordering::Relaxed)
    }

    /// The part of [`Account::held`] that is used in place.
    fn in_place(&self) -> usize {
        self.hardware.in_place.load(Ordering::Relaxed)
    }
}

/// Bytes on a device's account while held.
pub(crate) struct Counted {
    account: Arc<Account>,
    bytes: usize,
}

impl Counted {
    fn new(account: &Arc<Account>, bytes: usize) -> Counted {
        account.take(bytes);
        Counted::of(account, bytes)
    }

    /// For bytes that were taken before.
    fn of(account: &Arc<Account>, bytes: usize) -> Counted {
        Counted { account: Arc::clone(account), bytes }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.account.give(self.bytes);
    }
}

/// Bytes on a device's account that it uses in place while held.
struct CountedInPlace {
    counted: Counted,
}

impl CountedInPlace {
    fn new(account: &Arc<Account>, bytes: usize) -> CountedInPlace {
        account.hardware.in_place.fetch_add(bytes, Ordering::Relaxed);
        CountedInPlace { counted: Counted::new(account, bytes) }
    }
}

impl Drop for CountedInPlace {
    fn drop(&mut self) {
        self.counted.account.hardware.in_place.fetch_sub(self.counted.bytes, Ordering::Relaxed);
    }
}

/// Dropped temporaries by size class, reused without asking the driver. The
/// next use is ordered after the last one by the device's queue.
#[derive(Default)]
pub(crate) struct BufferPool {
    free: HashMap<usize, Vec<Buffer<u8>>>,
    /// Bytes held in `free`.
    cached: usize,
}

impl BufferPool {
    /// Temporaries larger than this are allocated and freed each time.
    const LARGEST: usize = 2 << 30;
    /// Above this size, classes are multiples of [`BufferPool::STEP`]
    /// instead of powers of two (which would waste up to half).
    const POWERS: usize = 64 << 20;
    const STEP: usize = 32 << 20;

    fn class(bytes: usize) -> Option<usize> {
        let class: usize = if bytes > BufferPool::POWERS {
            bytes.checked_next_multiple_of(BufferPool::STEP)?
        } else {
            bytes.max(Device::ALIGNMENT).checked_next_power_of_two()?
        };
        (class <= BufferPool::LARGEST).then_some(class)
    }

    fn take(&mut self, class: usize) -> Option<Buffer<u8>> {
        let buffer = self.free.get_mut(&class)?.pop()?;
        self.cached -= class;
        Some(buffer)
    }

    fn give(&mut self, class: usize, buffer: Buffer<u8>) {
        self.cached += class;
        self.free.entry(class).or_default().push(buffer);
    }

    /// Take out every buffer of a class above `least`, with the classes.
    fn drain(&mut self, least: usize) -> Vec<(usize, Vec<Buffer<u8>>)> {
        let drained: Vec<(usize, Vec<Buffer<u8>>)> = self.free.extract_if(|class, _| *class > least).collect();
        self.cached -= drained.iter().map(|(class, buffers)| class * buffers.len()).sum::<usize>();
        drained
    }
}

/// Long-lived buffers (weights) cut from large allocations: drivers round
/// allocations up to whole pages of the device (2 MB with ROCm 7.2), which
/// for thousands of matrices of about a megabyte wastes almost half.
#[derive(Default)]
pub(crate) struct Arena {
    /// The unused end of each allocation. A matrix too large for one must
    /// not strand it for all later ones.
    tails: Vec<Buffer<u8>>,
}

impl Arena {
    /// The smallest tail that holds `size` bytes, leaving the larger ones
    /// for the next big matrix.
    fn take(&mut self, size: usize) -> Option<Buffer<u8>> {
        let (i, _) = self.tails.iter().enumerate().filter(|(_, t)| t.len() >= size).min_by_key(|(_, t)| t.len())?;
        let tail = self.tails.swap_remove(i);
        self.keep(&tail, size);
        Some(tail.slice(..size))
    }

    /// Keep what follows the first `size` bytes of `chunk`.
    fn keep(&mut self, chunk: &Buffer<u8>, size: usize) {
        if chunk.len() > size {
            self.tails.push(chunk.slice(size..));
        }
    }
}

/// Host memory that the device reaches. Where the device's memory is the
/// host's, it counts as any other, but may go beyond the limit: it is what is
/// used when that is reached.
pub(crate) struct HostMemory {
    buffer: Buffer<u8>,
    counted: Option<Counted>,
}

impl HostMemory {
    /// Drop parts that are used in turn, unless a copy still reads one. `next` is the one whose turn it is.
    fn release(parts: &mut Vec<(HostMemory, Option<Fence>)>, next: &mut usize) -> bool {
        // (A copy that failed is over, too.)
        let idle =
            |(_, busy): &(HostMemory, Option<Fence>)| busy.as_ref().is_none_or(|fence| fence.is_done().unwrap_or(true));
        if parts.is_empty() || !parts.iter().all(idle) {
            return false;
        }
        parts.clear();
        *next = 0;
        true
    }
}

/// Host memory through which large uploads go, in parts used in turn.
#[derive(Default)]
pub(crate) struct Staging {
    parts: Vec<(HostMemory, Option<Fence>)>,
    next: usize,
}

impl Staging {
    const PARTS: usize = 4;
    const PART: usize = 16 << 20;
    /// Uploads up to this size go through Mibri's own staging memory.
    const SMALL: usize = 1 << 20;

    /// Let go of the parts if nothing copies from them. Whether there were any.
    fn release(&mut self) -> bool {
        HostMemory::release(&mut self.parts, &mut self.next)
    }
}

/// Host memory that [`Device::stream_behind`] fills and copies from, a part at a
/// time, each with the copy that last read it.
#[derive(Default)]
pub(crate) struct Stream {
    parts: Vec<(HostMemory, Option<Fence>)>,
    next: usize,
}

impl Stream {
    const PARTS: usize = 4;

    /// See [`Staging::release`].
    fn release(&mut self) -> bool {
        HostMemory::release(&mut self.parts, &mut self.next)
    }
}

/// Host memory of a device's own that the device copies from at full speed, and
/// can read and write in place.
pub struct PinnedBuffer {
    device: Arc<Device>,
    memory: Buffer<u8>,
    bytes: usize,
    _counted: Option<Counted>,
}

/// A buffer that kernels only read: they are given their outputs as
/// `&mut DeviceBuffer`, which nobody gets of it. Copies from the host can
/// still replace its contents, in order with the work that reads them. Memory of the host that is
/// used in place comes as one.
pub struct SharedBuffer(DeviceBuffer);

impl std::ops::Deref for SharedBuffer {
    type Target = DeviceBuffer;

    fn deref(&self) -> &DeviceBuffer {
        &self.0
    }
}

impl From<DeviceBuffer> for SharedBuffer {
    fn from(buffer: DeviceBuffer) -> SharedBuffer {
        SharedBuffer(buffer)
    }
}

/// Memory of the host, such as a mapped file, that the device uses in place
/// (see [`Device::register`]).
pub struct Registration {
    device: Arc<Device>,
    start: usize,
    end: usize,
    /// The imported ranges it lies in, in order of address. Other
    /// registrations may share them.
    ranges: Vec<Arc<ImportedRange>>,
    /// What keeps the memory mapped; dropped after the ranges.
    owner: Option<Arc<dyn Any + Send + Sync>>,
}

/// Pages imported once. Registrations may share pages (two matrices can
/// meet within one), but a driver must not be given one page twice: HIP
/// reports success and then releases the shared pages with the first.
pub(crate) struct ImportedRange {
    start: usize,
    end: usize,
    memory: Buffer<u8>,
    /// Where the device's memory is the host's, imported pages count as
    /// allocated: it can only work with so many at a time.
    _counted: Option<CountedInPlace>,
    /// What keeps the pages mapped, for registrations that share them and
    /// outlive the first. Dropped after the memory.
    _owner: Option<Arc<dyn Any + Send + Sync>>,
}

/// Host data for a copy alongside the main queue.
pub enum PinnedSource<'a> {
    Registered(&'a Registration, &'a [u8]),
    /// A buffer, the first byte and the number of bytes.
    Buffer(&'a PinnedBuffer, usize, usize),
}

/// A point in a device's work, which completes once the work before it is done.
pub struct DeviceEvent {
    pub(crate) device: Arc<Device>,
    pub(crate) fence: Fence,
    /// How many times work was handed to the main queue before it; 0 for
    /// copies beside it.
    pub(crate) position: u64,
}

impl DeviceEvent {
    /// Make the work queued on the device from now on wait for this event.
    pub fn wait_on_device(&self) -> Result<(), DeviceError> {
        self.device.wait_for(&self.fence)
    }

    /// Wait on the host.
    pub fn synchronize(&self) -> Result<(), DeviceError> {
        self.device.kept(self.fence.wait())
    }

    pub fn done(&self) -> Result<bool, DeviceError> {
        self.device.kept(self.fence.is_done())
    }
}

impl Device {
    /// Every buffer starts at a multiple of this and has room up to one, so
    /// that kernels can read whole words of its last bytes.
    pub(crate) const ALIGNMENT: usize = 256;

    /// Bytes of one allocation for persistent buffers.
    pub const CHUNK: usize = 256 << 20;

    /// What Mibri takes from a Vulkan driver at a time for buffers of up to
    /// half of it, which leave the rest to others that fit. Such memory is
    /// only the driver's again when all of them are gone.
    pub const BLOCK: usize = 64 << 20;

    /// Device memory left free at least: other programs may take more
    /// meanwhile, and a driver short of memory moves some of it to the host,
    /// which slows every read of it down many times over.
    pub const MARGIN: usize = 512 << 20;

    /// Device memory persistent allocations may take beyond their bytes: the
    /// rest of the arena's last chunk, and the ends of earlier ones.
    pub const PERSISTENT_SLACK: usize = Device::CHUNK + (Device::CHUNK >> 4);

    /// Pooled buffers larger than this go back to the driver in
    /// [`Device::release_pools`].
    pub const RELEASE_ABOVE: usize = 8 << 20;

    /// The most buffers of one [`Device::download_many`].
    pub const DOWNLOADS: usize = 16;

    /// Bytes of a page of host memory, which drivers import whole.
    pub fn page_size() -> usize {
        #[cfg(unix)]
        {
            unsafe extern "C" {
                safe fn getpagesize() -> std::ffi::c_int;
            }
            usize::try_from(getpagesize()).ok().filter(|size| size.is_power_of_two()).unwrap_or(4096)
        }
        #[cfg(not(unix))]
        {
            4096
        }
    }

    fn round(bytes: usize) -> Result<usize, DeviceError> {
        bytes
            .max(1)
            .checked_next_multiple_of(Device::ALIGNMENT)
            .ok_or_else(|| DeviceError::argument("allocation: size overflows"))
    }

    /// Bytes that are free for this device, and the most it may take. Pooled
    /// temporaries go back first.
    pub fn memory(&self) -> (usize, usize) {
        if Device::lock(&self.pool).cached > 0 || self.account.returning() {
            // A failure is kept, and reported by the next operation.
            let _ = self.release_pools_above(0);
        }
        (self.free(), self.limit)
    }

    /// What is left of the limit, whatever other programs hold: for files of the
    /// host that the device uses in place, whose pages the system takes back when it needs them.
    pub fn unclaimed(&self) -> usize {
        self.limit.saturating_sub(self.account.held())
    }

    /// What is left of the limit, as far as no program holds it.
    fn free(&self) -> usize {
        // (A driver that does not tell leaves only the limit to go by.)
        let of_device = self.driver.memory().map_or(u64::MAX, |status| status.available);
        // Pages of files that a kernel has read stay fixed for some seconds and
        // count as taken so long, though the system can have them back.
        let of_device = usize::try_from(of_device).unwrap_or(usize::MAX).saturating_add(self.account.in_place());
        self.unclaimed().min(of_device)
    }

    /// Bytes that can still be allocated: free memory and the pooled
    /// temporaries, less [`Device::margin`].
    pub fn available(&self) -> usize {
        let pooled: usize = Device::lock(&self.pool).cached;
        (self.free() + pooled).saturating_sub(self.margin())
    }

    /// [`Device::MARGIN`], or an eighth of a small limit.
    pub fn margin(&self) -> usize {
        Device::MARGIN.min(self.limit / 8)
    }

    /// Whether `bytes` more leave [`Device::margin`] free now.
    fn fits(&self, bytes: usize) -> bool {
        self.free() >= bytes.saturating_add(self.margin())
    }

    /// [`Device::fits`], given the time a driver takes to clear memory it just
    /// got back.
    fn fits_soon(&self, bytes: usize) -> bool {
        if self.unclaimed() < bytes.saturating_add(self.margin()) {
            // Waiting changes only what the driver says.
            return false;
        }
        const MOST: Duration = Duration::from_millis(10);
        let start = Instant::now();
        while !self.fits(bytes) {
            if start.elapsed() > MOST {
                return false;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        true
    }

    /// New memory of `size` bytes (a multiple of [`Device::ALIGNMENT`]), on
    /// the account already.
    fn allocate(&self, size: usize) -> Result<Buffer<u8>, DeviceError> {
        if size.saturating_add(self.margin()) > self.limit {
            // Nobody has to give anything up for what never fits.
            return Err(DeviceError::OutOfMemory { bytes: size });
        }
        if !self.fits(size) {
            self.release_pools_above(0)?;
        }
        if !self.fits_soon(size) && self.release_uploads() {
            self.release_pools_above(0)?;
        }
        if !self.fits_soon(size) {
            let missing = size.saturating_add(self.margin()).saturating_sub(self.free());
            let reclaim = Device::lock(&self.reclaim).clone();
            if let Some(reclaim) = reclaim {
                reclaim(missing);
            }
            self.release_pools_above(0)?;
        }
        if !self.fits_soon(size) || !self.account.reserve(size, self.limit - self.margin()) {
            return Err(DeviceError::OutOfMemory { bytes: size });
        }
        let memory = self.driver_memory(size);
        if memory.is_err() {
            self.account.release(size);
        }
        memory
    }

    fn driver_memory(&self, size: usize) -> Result<Buffer<u8>, DeviceError> {
        match self.driver.buffer::<u8>(size) {
            Err(mibri::Error::OutOfMemory { .. }) => {
                // Other programs hold more than the margin, or finished work
                // still has to let go of its memory.
                self.release_pools_above(0)?;
                Ok(self.driver.buffer::<u8>(size)?)
            }
            result => Ok(result?),
        }
    }

    fn device_buffer(self: &Arc<Device>, memory: Buffer<u8>, bytes: usize, kind: BufferKind) -> DeviceBuffer {
        // (The driver gives memory out only after the work that used it.)
        let since = if matches!(kind, BufferKind::Pooled(_)) { self.position() } else { 0 };
        DeviceBuffer {
            device: Arc::clone(self),
            memory,
            bytes,
            kind,
            since,
            behind: Mutex::new(None),
            awaited: AtomicBool::new(false),
        }
    }

    /// A buffer for kernels to be given where they read nothing.
    pub(crate) fn unused(&self) -> Result<Buffer<f32>, DeviceError> {
        let mut unused = Device::lock(&self.unused);
        if unused.is_none() {
            *unused = Some(self.driver.buffer_from(&[0.0f32; 64])?);
        }
        unused.clone().ok_or_else(|| DeviceError::argument("no memory"))
    }

    /// `bytes` of memory with undefined contents, for a temporary: from the
    /// pool of dropped ones when it has one of the size class.
    pub fn alloc(self: &Arc<Device>, bytes: usize) -> Result<DeviceBuffer, DeviceError> {
        let Some(class) = BufferPool::class(bytes) else { return self.alloc_exact(bytes) };
        let pooled = Device::lock(&self.pool).take(class);
        let memory = match pooled {
            Some(memory) => memory,
            None => self.allocate(class)?,
        };
        Ok(self.device_buffer(memory, bytes, BufferKind::Pooled(class)))
    }

    /// [`Device::alloc`] that only takes a pooled buffer or memory that is free
    /// now, for memory that only speeds work up: `None` where `alloc` would
    /// first have to wait for the device.
    pub fn try_alloc(self: &Arc<Device>, bytes: usize) -> Result<Option<DeviceBuffer>, DeviceError> {
        let Some(class) = BufferPool::class(bytes) else { return Ok(None) };
        let pooled = Device::lock(&self.pool).take(class);
        if let Some(memory) = pooled {
            return Ok(Some(self.device_buffer(memory, bytes, BufferKind::Pooled(class))));
        }
        if !self.fits(class) {
            return Ok(None);
        }
        match self.alloc(bytes) {
            Err(error) if error.is_out_of_memory() => Ok(None),
            result => result.map(Some),
        }
    }

    /// Memory of exactly this size, never pooled.
    pub fn alloc_exact(self: &Arc<Device>, bytes: usize) -> Result<DeviceBuffer, DeviceError> {
        let size = Device::round(bytes)?;
        let memory = self.allocate(size)?;
        let kind = BufferKind::Exact { _counted: Counted::of(&self.account, size) };
        Ok(self.device_buffer(memory, bytes, kind))
    }

    /// Memory that lives as long as this device (dropping the buffer frees
    /// nothing), for weights, taking at most `budget` more bytes from the
    /// driver: `None` when that is not enough.
    pub fn alloc_persistent(
        self: &Arc<Device>,
        bytes: usize,
        budget: usize,
    ) -> Result<Option<DeviceBuffer>, DeviceError> {
        let size = Device::round(bytes)?;
        let mut arena = Device::lock(&self.arena);
        if let Some(memory) = arena.take(size) {
            return Ok(Some(self.device_buffer(memory, bytes, BufferKind::Persistent)));
        }
        if size > budget {
            return Ok(None);
        }
        // Large matrices get an allocation of their own.
        let chunk: usize = if size > Device::CHUNK / 4 {
            size
        } else {
            Device::CHUNK.min(budget) / Device::ALIGNMENT * Device::ALIGNMENT
        };
        let memory = match self.allocate(chunk) {
            Err(error) if error.is_out_of_memory() && chunk > size => self.allocate(size),
            result => result,
        };
        let memory = match memory {
            Err(error) if error.is_out_of_memory() => return Ok(None),
            result => result?,
        };
        arena.keep(&memory, size);
        Ok(Some(self.device_buffer(memory.slice(..size), bytes, BufferKind::Persistent)))
    }

    /// The largest unused contiguous part of the persistent allocations.
    pub fn persistent_tail(&self) -> usize {
        Device::lock(&self.arena).tails.iter().map(Buffer::len).max().unwrap_or(0)
    }

    /// Ask for the memory that caches can do without (see [`Device::set_reclaim`]), as far as `bytes`
    /// are not available.
    pub(crate) fn reclaim_for(&self, bytes: usize) -> Result<(), DeviceError> {
        let reclaim = Device::lock(&self.reclaim).clone();
        if let Some(reclaim) = reclaim {
            reclaim(bytes.saturating_sub(self.available()));
        }
        self.release_pools_above(0)
    }

    /// Set what an allocation that does not fit calls with the bytes
    /// missing, before it fails: it may drop buffers its owner can do
    /// without (a cache's). It must not wait on locks the allocating code
    /// may hold.
    pub fn set_reclaim(&self, reclaim: Option<Reclaim>) {
        *Device::lock(&self.reclaim) = reclaim.map(Arc::new);
    }

    /// Give the pooled temporaries back to the driver.
    pub fn trim(&self) {
        self.release_above(0);
    }

    fn release_above(&self, least: usize) {
        let drained = Device::lock(&self.pool).drain(least);
        let bytes = drained.iter().map(|(class, buffers)| class * buffers.len()).sum();
        drop(drained);
        self.account.give(bytes);
    }

    /// Let go of the memory that uploads go through, as far as it is idle: the next
    /// ones take it again. Whether there was any.
    fn release_uploads(&self) -> bool {
        // (Whoever uploads now needs it.)
        let staging = self.staging.try_lock().is_ok_and(|mut staging| staging.release());
        let stream = self.stream.try_lock().is_ok_and(|mut stream| stream.release());
        staging || stream
    }

    fn release_pools_above(&self, least: usize) -> Result<(), DeviceError> {
        self.release_above(least);
        // Work that is over lets go of its memory when it is waited for.
        self.synchronize()
    }

    /// Give the large pooled temporaries back to the driver, after the work
    /// that uses them. The small ones stay, as the next pass would allocate
    /// them again.
    pub fn release_pools(&self) -> Result<(), DeviceError> {
        self.release_pools_above(Device::RELEASE_ABOVE)
    }

    /// Memory set to zero.
    pub fn zeros(self: &Arc<Device>, bytes: usize) -> Result<DeviceBuffer, DeviceError> {
        let buffer = self.alloc(bytes)?;
        let words: Buffer<u32> = buffer.words(bytes.div_ceil(4).max(1))?;
        self.record(|commands| commands.clear(&words).map(|_| ()))?;
        Ok(buffer)
    }

    /// A copy of `data` in persistent memory, for weights.
    pub fn upload(self: &Arc<Device>, data: &[u8]) -> Result<DeviceBuffer, DeviceError> {
        self.upload_weight(data, usize::MAX)?.ok_or(DeviceError::OutOfMemory { bytes: data.len() })
    }

    /// [`Device::upload`] within a budget (see [`Device::alloc_persistent`]).
    pub fn upload_weight(self: &Arc<Device>, data: &[u8], budget: usize) -> Result<Option<DeviceBuffer>, DeviceError> {
        let Some(buffer) = self.alloc_persistent(data.len(), budget)? else { return Ok(None) };
        buffer.write_bytes_at(0, data)?;
        Ok(Some(buffer))
    }

    /// A temporary holding a copy of `data`.
    pub fn upload_temporary<T: Element>(self: &Arc<Device>, data: &[T]) -> Result<DeviceBuffer, DeviceError> {
        let buffer = self.alloc(size_of_val(data))?;
        buffer.write_bytes_at(0, mibri::bytemuck::cast_slice(data))?;
        Ok(buffer)
    }

    pub fn upload_f32(self: &Arc<Device>, data: &[f32]) -> Result<DeviceBuffer, DeviceError> {
        self.upload_temporary(data)
    }

    fn host_memory(&self, bytes: usize, location: MemoryLocation) -> Result<HostMemory, DeviceError> {
        let buffer = self.driver.buffer_in::<u8>(bytes, location)?;
        // (With Vulkan this is a card's own memory where the host can write to that.)
        let is_direct = location == MemoryLocation::DeviceWrite && self.info().backend == BackendKind::Vulkan;
        let is_own = self.info().unified_memory || is_direct;
        let counted = is_own.then(|| Counted::new(&self.account, bytes));
        Ok(HostMemory { buffer, counted })
    }

    /// Host memory the device copies from, and reads and writes in place.
    pub fn pinned(self: &Arc<Device>, bytes: usize) -> Result<PinnedBuffer, DeviceError> {
        let HostMemory { buffer, counted } = self.host_memory(Device::round(bytes)?, MemoryLocation::HostRead)?;
        Ok(PinnedBuffer { device: Arc::clone(self), memory: buffer, bytes, _counted: counted })
    }

    /// Let the device use the pages that hold `data` in place, widened to
    /// whole pages, which other registrations of this device may share.
    /// `owner` is held until the device has let go of them.
    ///
    /// # Safety
    /// The pages must stay mapped until `owner` is dropped and must not change
    /// meanwhile. Without an owner, they must stay mapped until this
    /// registration, the buffers made of it, and every other registration
    /// of the same pages are gone.
    pub unsafe fn register(
        self: &Arc<Device>,
        data: &[u8],
        owner: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Result<Arc<Registration>, DeviceError> {
        let page = Device::page_size();
        let first = data.as_ptr() as usize;
        let (start, end) = (first / page * page, (first + data.len().max(1)).next_multiple_of(page));
        let mut imported = Device::lock(&self.imported);
        let unified = self.driver.info().unified_memory;
        // What is imported already in [start, end), and the gaps between.
        // Copies can take a range in parts, but kernels read a buffer that
        // lies in one import. Data next to each other share a page, which is
        // then imported for both. Drivers of discrete cards refuse that.
        let mut ranges: Vec<Arc<ImportedRange>> = imported
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|r| if unified { r.start <= start && end <= r.end } else { r.start < end && start < r.end })
            .collect();
        if unified {
            ranges.truncate(1);
        }
        ranges.sort_unstable_by_key(|r| r.start);
        let mut gaps: Vec<(usize, usize)> = Vec::new();
        let mut at = start;
        for range in &ranges {
            if range.start > at {
                gaps.push((at, range.start));
            }
            at = at.max(range.end);
        }
        if at < end {
            gaps.push((at, end));
        }
        for (start, end) in gaps {
            let pointer = NonNull::new(std::ptr::with_exposed_provenance_mut::<u8>(start))
                .ok_or_else(|| DeviceError::argument("register: no memory"))?;
            // SAFETY: whole pages of the caller's mapping, which stays valid
            // for as long as the registration holds the range.
            let memory = unsafe { self.driver.import(NonNull::slice_from_raw_parts(pointer, end - start)) }?;
            // (The processor pages a file in and out as it likes.)
            let counted = (unified && !self.is_processor()).then(|| CountedInPlace::new(&self.account, end - start));
            let range = Arc::new(ImportedRange { start, end, memory, _counted: counted, _owner: owner.clone() });
            imported.push(Arc::downgrade(&range));
            ranges.push(range);
        }
        ranges.sort_unstable_by_key(|r| r.start);
        Ok(Arc::new(Registration { device: Arc::clone(self), start, end, ranges, owner }))
    }

    /// Read several buffers after everything queued, waiting for the device
    /// once: each `(buffer, values)` fills `values` with the first ones.
    pub fn download_many(&self, items: &mut [(&DeviceBuffer, &mut [f32])]) -> Result<(), DeviceError> {
        if items.len() > Device::DOWNLOADS {
            return Err(DeviceError::argument("download_many: too many buffers"));
        }
        let mut parts: Vec<(&DeviceBuffer, &mut [u8])> = Vec::with_capacity(items.len());
        for (buffer, values) in items.iter_mut() {
            self.check_f32(buffer, values.len(), "download")?;
            parts.push((*buffer, mibri::bytemuck::cast_slice_mut(values)));
        }
        self.read_bytes(&mut parts)
    }

    fn read_bytes(&self, parts: &mut [(&DeviceBuffer, &mut [u8])]) -> Result<(), DeviceError> {
        parts.iter().try_for_each(|(buffer, out)| {
            self.owns(buffer, "download")?;
            if out.len() > buffer.bytes { Err(DeviceError::argument("download: beyond the buffer")) } else { Ok(()) }
        })?;
        parts.sort_unstable_by_key(|(buffer, _)| buffer.memory.pointer().address());
        if self.driver.info().unified_memory {
            self.synchronize()?;
            for (buffer, out) in parts.iter_mut().filter(|(_, out)| !out.is_empty()) {
                buffer.memory.read_into(out)?;
            }
            return Ok(());
        }
        // Through host memory kept for this, all in one submission.
        let mut total: usize = 0;
        let places: Vec<usize> = parts
            .iter()
            .map(|(_, out)| {
                let at = total;
                total += out.len().next_multiple_of(Device::ALIGNMENT);
                at
            })
            .collect();
        if total == 0 {
            return self.synchronize();
        }
        let mut results = Device::lock(&self.results);
        if results.as_ref().is_none_or(|memory| memory.buffer.len() < total) {
            *results = None;
            let size = total.checked_next_power_of_two().unwrap_or(total);
            *results = Some(self.host_memory(size, MemoryLocation::HostRead)?);
        }
        let Some(HostMemory { buffer: memory, .. }) = results.as_ref() else { unreachable!("made above") };
        for ((buffer, out), at) in parts.iter().zip(&places).filter(|((_, out), _)| !out.is_empty()) {
            // (Whole words: some drivers copy nothing smaller.)
            let size = buffer.whole_words(out.len())?;
            let (from, to) = (buffer.memory.slice(..size), memory.slice(*at..*at + size));
            self.record(|commands| commands.copy(&from, &to).map(|_| ()))?;
        }
        self.synchronize()?;
        let mapped = memory.mapped().ok_or_else(|| DeviceError::argument("download: host memory is not mapped"))?;
        for ((_, out), at) in parts.iter_mut().zip(&places) {
            // SAFETY: the range lies in the results' memory, the device has
            // finished writing it, and the lock keeps other readers out.
            unsafe { std::ptr::copy_nonoverlapping(mapped.add(*at).as_ptr(), out.as_mut_ptr(), out.len()) };
        }
        Ok(())
    }

    /// What a copy into `target` beside the main queue waits for: `after`,
    /// and what the memory was used for before `target` had it.
    fn before_copy(
        &self,
        target: &DeviceBuffer,
        after: Option<&DeviceEvent>,
        what: &str,
    ) -> Result<Vec<Fence>, DeviceError> {
        self.owns(target, what)?;
        target.writable(what)?;
        if after.is_some_and(|event| !std::ptr::eq(Arc::as_ptr(&event.device), self)) {
            return Err(DeviceError::argument(format!("{what}: an event of another device")));
        }
        let mut fences: Vec<Fence> = after.iter().map(|event| event.fence.clone()).collect();
        if after.map_or(0, |event| event.position) < target.since {
            fences.push(self.flush()?);
        }
        Ok(fences)
    }

    /// Submit copies into `target` beside the main queue, after `fences`.
    fn copy_behind(
        &self,
        target: &DeviceBuffer,
        fences: &[Fence],
        add: impl FnOnce(&mut Commands) -> Result<(), DeviceError>,
    ) -> Result<Fence, DeviceError> {
        let mut commands = self.copies.commands();
        for fence in fences {
            commands.wait_for(fence);
        }
        add(&mut commands)?;
        // Held while submitting, so that the last copy is the one kept.
        let mut behind = Device::lock(&target.behind);
        let fence = self.kept(commands.submit())?;
        *behind = Some(fence.clone());
        target.awaited.store(false, Ordering::Relaxed);
        drop(behind);
        Device::lock(&self.copying).push(fence.clone());
        self.check_copies()?;
        Ok(fence)
    }

    /// Keep the failure of any copy beside the main queue. (A driver may
    /// signal the end of a failed one like that of any other, and work that
    /// waited for it then goes on with what it left.) An error also if another
    /// thread found the failure first.
    pub(crate) fn check_copies(&self) -> Result<(), DeviceError> {
        Device::lock(&self.copying).retain(|fence| {
            let running = matches!(fence.is_done(), Ok(false));
            if !running {
                // Over already. Only waiting for it lets go of the memory it used.
                let _ = self.kept(fence.wait());
            }
            running
        });
        self.failure().map_or(Ok(()), Err)
    }

    /// Bytes of host memory that [`Device::stream_behind`] fills at a time.
    pub const STREAM_PART: usize = 32 << 20;

    /// Fill ranges of `target`, in increasing order, through a few buffers of
    /// host memory, beside the main queue. The caller makes sure that no work
    /// reads them between `after` and the returned event. `fill` is given some of the pieces
    /// at a time, each its number and the memory for its bytes. This returns
    /// once all are filled, while the last copies still run; the event tells
    /// when they are done. The copies start once `after` is done.
    pub fn stream_behind(
        self: &Arc<Device>,
        target: &DeviceBuffer,
        pieces: &[Range<usize>],
        after: Option<&DeviceEvent>,
        fill: impl Fn(&mut [(usize, &mut [u8])]),
    ) -> Result<DeviceEvent, DeviceError> {
        self.stream(target, pieces, after, fill).inspect_err(|_| {
            // Nobody gets an event for the copies made before the failure.
            let _ = self.copies.wait();
        })
    }

    fn stream(
        self: &Arc<Device>,
        target: &DeviceBuffer,
        pieces: &[Range<usize>],
        after: Option<&DeviceEvent>,
        fill: impl Fn(&mut [(usize, &mut [u8])]),
    ) -> Result<DeviceEvent, DeviceError> {
        const WHAT: &str = "stream_behind";
        let fences = self.before_copy(target, after, WHAT)?;
        let ordered = pieces.windows(2).all(|pair| pair[0].end <= pair[1].start);
        if !ordered
            || pieces.iter().any(|piece| piece.is_empty() || piece.len() > Device::STREAM_PART)
            || pieces.last().is_some_and(|piece| piece.end > target.bytes)
        {
            return Err(DeviceError::argument("stream_behind: pieces out of order, empty or too long"));
        }
        let mut stream = Device::lock(&self.stream);
        let mut last: Option<DeviceEvent> = None;
        let mut first = 0;
        while first < pieces.len() {
            let start = pieces[first].start;
            let count = pieces[first..].iter().take_while(|piece| piece.end - start <= Device::STREAM_PART).count();
            let group = &pieces[first..first + count];
            let slot = stream.next;
            if slot == stream.parts.len() {
                // (Only written by the host.)
                let memory = self.host_memory(Device::STREAM_PART, MemoryLocation::DeviceWrite)?;
                stream.parts.push((memory, None));
            }
            stream.next = (slot + 1) % Stream::PARTS;
            let (HostMemory { buffer: memory, .. }, busy) = &mut stream.parts[slot];
            if let Some(fence) = busy.take() {
                fence.wait()?;
            }
            let mut memory = PinnedBuffer {
                device: Arc::clone(self),
                memory: memory.clone(),
                bytes: Device::STREAM_PART,
                _counted: None,
            };
            // SAFETY: the copy that read the part last is done, and the lock
            // keeps other streams out.
            let mut rest: &mut [u8] = unsafe { memory.as_mut_slice() }?;
            let mut at = start;
            let mut parts: Vec<(usize, &mut [u8])> = Vec::with_capacity(count);
            for (i, piece) in group.iter().enumerate() {
                let (_, tail) = rest.split_at_mut(piece.start - at);
                let (part, tail) = tail.split_at_mut(piece.len());
                parts.push((first + i, part));
                (rest, at) = (tail, piece.end);
            }
            fill(&mut parts);
            // (The gaps between the pieces hold nothing: they are not copied.)
            let sources: Vec<(PinnedSource<'_>, usize)> = group
                .iter()
                .map(|piece| (PinnedSource::Buffer(&memory, piece.start - start, piece.len()), piece.start))
                .collect();
            let fence = self.copy_behind(target, &fences, |commands| self.add_copies(commands, target, &sources))?;
            *busy = Some(fence.clone());
            last = Some(DeviceEvent { device: Arc::clone(self), fence, position: 0 });
            first += count;
        }
        last.ok_or_else(|| DeviceError::argument("stream_behind: nothing to copy"))
    }

    /// Copy ranges of host memory into `target` beside the main queue. The
    /// batch waits for `after`; the event tells when all of it is done, and
    /// the sources must not change before. Each entry is a source and the
    /// byte offset in `target`.
    pub fn copy_pinned_batch(
        self: &Arc<Device>,
        target: &DeviceBuffer,
        sources: &[(PinnedSource<'_>, usize)],
        after: Option<&DeviceEvent>,
    ) -> Result<DeviceEvent, DeviceError> {
        let fences = self.before_copy(target, after, "copy_pinned_batch")?;
        let fence = self.copy_behind(target, &fences, |commands| self.add_copies(commands, target, sources))?;
        Ok(DeviceEvent { device: Arc::clone(self), fence, position: 0 })
    }

    fn add_copies(
        &self,
        commands: &mut Commands,
        target: &DeviceBuffer,
        sources: &[(PinnedSource<'_>, usize)],
    ) -> Result<(), DeviceError> {
        const WHAT: &str = "copy to the device";
        for (source, to) in sources {
            let parts: Vec<Buffer<u8>> = match source {
                PinnedSource::Buffer(buffer, from, bytes) => {
                    if !std::ptr::eq(Arc::as_ptr(&buffer.device), self)
                        || Size::sum(&[*from, *bytes], WHAT)? > buffer.bytes
                    {
                        return Err(DeviceError::argument("copy to the device: invalid source buffer or range"));
                    }
                    if *bytes == 0 { Vec::new() } else { vec![buffer.memory.slice(*from..*from + *bytes)] }
                }
                // (A registration waits for the copies when it is dropped.)
                PinnedSource::Registered(registration, data) => {
                    if !std::ptr::eq(Arc::as_ptr(&registration.device), self) {
                        return Err(DeviceError::argument("copy to the device: a registration of another device"));
                    }
                    registration.parts(data)?
                }
            };
            let mut at = *to;
            for part in parts {
                commands.copy(&part, &target.part(at, part.len(), WHAT)?)?;
                at += part.len();
            }
        }
        Ok(())
    }
}

/// See [`Device::set_reclaim`].
pub type Reclaim = Box<dyn Fn(usize) + Send + Sync>;

impl Registration {
    /// Whether `data` lies inside the registered pages.
    pub fn holds(&self, data: &[u8]) -> bool {
        let first = data.as_ptr() as usize;
        self.start <= first && first + data.len() <= self.end
    }

    pub fn bytes(&self) -> usize {
        self.end - self.start
    }

    /// The device's views of `data`, one for each imported range it crosses.
    fn parts(&self, data: &[u8]) -> Result<Vec<Buffer<u8>>, DeviceError> {
        if !self.holds(data) {
            return Err(DeviceError::argument("the data lies outside of its registration"));
        }
        let first = data.as_ptr() as usize;
        let last = first + data.len();
        Ok(self
            .ranges
            .iter()
            .map(|range| (range, range.start.max(first), range.end.min(last)))
            .filter(|(_, from, to)| from < to)
            .map(|(range, from, to)| range.memory.slice(from - range.start..to - range.start))
            .collect())
    }

    /// `data`, which lies in this registration, as a buffer that kernels
    /// read in place. `None` where it crosses separately imported pages.
    pub fn buffer(self: &Arc<Registration>, data: &[u8]) -> Result<Option<SharedBuffer>, DeviceError> {
        if data.is_empty() || !self.holds(data) {
            return Err(DeviceError::argument("the data is empty or lies outside of its registration"));
        }
        // To whole words, which copies are made of. (Pages are.)
        let first = data.as_ptr() as usize;
        let last = first + data.len().next_multiple_of(4);
        let Some(range) = self.ranges.iter().find(|r| r.start <= first && first + data.len() <= r.end) else {
            return Ok(None);
        };
        let memory = range.memory.slice(first - range.start..last.min(range.end) - range.start);
        let kind = BufferKind::Imported { _registration: Arc::clone(self) };
        Ok(Some(SharedBuffer(self.device.device_buffer(memory, data.len(), kind))))
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        // The device lets go of the pages before their owner may unmap them.
        // A failure of the work cannot be reported here; it is over then.
        let _ = self.device.synchronize_copies();
        let _ = self.device.synchronize();
        // Until the driver has let go of a page it takes it from nobody else.
        let mut imported = Device::lock(&self.device.imported);
        self.ranges.clear();
        imported.retain(|range| range.strong_count() > 0);
        drop(imported);
        self.owner.take();
    }
}

impl PinnedBuffer {
    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// The memory, to fill.
    ///
    /// # Safety
    /// No work that reads or writes it may still be running: wait for the
    /// events of the copies made from it.
    pub unsafe fn as_mut_slice(&mut self) -> Result<&mut [u8], DeviceError> {
        let mapped = self.memory.mapped().ok_or_else(|| DeviceError::argument("host memory is not mapped"))?;
        // SAFETY: the buffer holds `bytes` bytes, and nothing else uses them.
        Ok(unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), self.bytes) })
    }

    pub(crate) fn memory(&self) -> &Buffer<u8> {
        &self.memory
    }
}

impl DeviceBuffer {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn len_f32(&self) -> usize {
        self.bytes / 4
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub(crate) fn memory(&self) -> &Buffer<u8> {
        &self.memory
    }

    /// Make the work queued from now on wait for the copy that `event` ends, the last one
    /// beside the main queue into this buffer. (Dropping the buffer then need not.)
    pub fn wait_for_copy(&self, event: &DeviceEvent) -> Result<(), DeviceError> {
        event.wait_on_device()?;
        self.awaited.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// The device's address of the byte at `offset`.
    pub(crate) fn address(&self, offset: usize) -> u64 {
        self.memory.pointer().address() + offset as u64
    }

    /// The first `length` elements.
    fn elements<T: Element>(&self, length: usize) -> Result<Buffer<T>, DeviceError> {
        let bytes = Size::product(&[length, size_of::<T>()], "buffer")?;
        if length == 0 || bytes > self.memory.len() {
            return Err(DeviceError::argument(format!("a buffer of {} bytes used as one of {bytes}", self.bytes)));
        }
        Ok(self.memory.slice(..bytes).cast()?)
    }

    pub(crate) fn words(&self, length: usize) -> Result<Buffer<u32>, DeviceError> {
        self.elements(length)
    }

    pub(crate) fn typed<T: Element>(&self, length: usize) -> Result<Buffer<T>, DeviceError> {
        self.elements(length)
    }

    /// Every `f32` it holds.
    pub(crate) fn floats(&self) -> Result<Buffer<f32>, DeviceError> {
        self.elements(self.len_f32())
    }

    fn part(&self, at: usize, bytes: usize, what: &str) -> Result<Buffer<u8>, DeviceError> {
        let end = Size::sum(&[at, bytes], what)?;
        if bytes == 0 || end > self.bytes {
            return Err(DeviceError::argument(format!("{what}: bytes {at}..{end} of a buffer of {}", self.bytes)));
        }
        Ok(self.memory.slice(at..end))
    }

    /// Memory of the host that is used in place belongs to its owner.
    fn writable(&self, what: &str) -> Result<(), DeviceError> {
        match self.kind {
            BufferKind::Imported { .. } => {
                Err(DeviceError::argument(format!("{what}: the buffer is memory that is only read")))
            }
            _ => Ok(()),
        }
    }

    /// The bytes, after everything queued on the device.
    pub fn download(&self) -> Result<Vec<u8>, DeviceError> {
        let mut out: Vec<u8> = DeviceBuffer::host_storage(self.bytes)?;
        self.device.read_bytes(&mut [(self, &mut out)])?;
        Ok(out)
    }

    /// The first elements, as many as `out` has, after everything queued.
    pub(crate) fn download_into<T: Element>(&self, out: &mut [T]) -> Result<(), DeviceError> {
        self.device.read_bytes(&mut [(self, mibri::bytemuck::cast_slice_mut(out))])
    }

    /// The first `count` values, after everything queued.
    pub fn download_f32(&self, count: usize) -> Result<Vec<f32>, DeviceError> {
        self.device.check_f32(self, count, "download")?;
        let mut out: Vec<f32> = DeviceBuffer::host_storage(count)?;
        self.device.read_bytes(&mut [(self, mibri::bytemuck::cast_slice_mut(&mut out))])?;
        Ok(out)
    }

    fn host_storage<T: Default + Clone>(count: usize) -> Result<Vec<T>, DeviceError> {
        let mut out: Vec<T> = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| DeviceError::argument(format!("no host memory for {count} downloaded values")))?;
        out.resize(count, T::default());
        Ok(out)
    }

    /// Overwrite the bytes from `at` with `data`, in order with the work
    /// queued. It takes a shared reference: no reference of the host leads to
    /// device memory, and a buffer that several hold is written by the one
    /// that has it for the purpose.
    pub fn write_bytes_at(&self, at: usize, data: &[u8]) -> Result<(), DeviceError> {
        if data.is_empty() {
            return Ok(());
        }
        self.writable("write")?;
        let to = self.part(at, data.len(), "write")?;
        if data.len() <= Staging::SMALL {
            return self.device.record(|commands| commands.write(&to, data).map(|_| ()));
        }
        let mut staging = Device::lock(&self.device.staging);
        for (i, chunk) in data.chunks(Staging::PART).enumerate() {
            let slot = staging.next;
            if slot == staging.parts.len() {
                let memory = self.device.host_memory(Staging::PART, MemoryLocation::DeviceWrite)?;
                staging.parts.push((memory, None));
            }
            staging.next = (slot + 1) % Staging::PARTS;
            let (HostMemory { buffer: memory, .. }, busy) = &mut staging.parts[slot];
            if let Some(fence) = busy.take() {
                fence.wait()?;
            }
            let mapped = memory.mapped().ok_or_else(|| DeviceError::argument("write: host memory is not mapped"))?;
            // SAFETY: the part holds the chunk, and the copy that read it
            // last is done.
            unsafe { std::ptr::copy_nonoverlapping(chunk.as_ptr(), mapped.as_ptr(), chunk.len()) };
            let from = memory.slice(..chunk.len());
            let to = to.slice(i * Staging::PART..i * Staging::PART + chunk.len());
            self.device.record(|commands| commands.copy(&from, &to).map(|_| ()))?;
            *busy = Some(self.device.flush()?);
        }
        Ok(())
    }

    /// Overwrite the values from `at` with `data`.
    pub fn write_f32_at(&mut self, at: usize, data: &[f32]) -> Result<(), DeviceError> {
        self.write_bytes_at(Size::product(&[at, 4], "write")?, mibri::bytemuck::cast_slice(data))
    }

    /// Copy `values` f32 of `source` from `from` to this buffer at `to`.
    pub fn copy_f32(
        &mut self,
        to: usize,
        source: &DeviceBuffer,
        from: usize,
        values: usize,
    ) -> Result<(), DeviceError> {
        self.device.owns(source, "copy source")?;
        if values == 0 {
            return Ok(());
        }
        let bytes = Size::product(&[values, 4], "copy")?;
        let from = source.part(Size::product(&[from, 4], "copy")?, bytes, "copy source")?;
        let to = self.part(Size::product(&[to, 4], "copy")?, bytes, "copy destination")?;
        self.device.record(|commands| commands.copy(&from, &to).map(|_| ()))
    }

    /// The first `bytes` of the buffer up to a multiple of four, as drivers
    /// copy them. Imported memory may end before.
    fn whole_words(&self, bytes: usize) -> Result<usize, DeviceError> {
        let size = bytes.next_multiple_of(4);
        if size > self.memory.len() {
            return Err(DeviceError::argument("a copy of memory that ends inside of a word"));
        }
        Ok(size)
    }

    /// A copy of the whole buffer.
    pub fn duplicate(&self) -> Result<DeviceBuffer, DeviceError> {
        let size = self.whole_words(self.bytes.max(1))?;
        let copy = self.device.alloc(self.bytes)?;
        let (from, to) = (self.memory.slice(..size), copy.memory.slice(..size));
        self.device.record(|commands| commands.copy(&from, &to).map(|_| ()))?;
        Ok(copy)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if matches!(self.kind, BufferKind::Persistent | BufferKind::Imported { .. }) {
            return;
        }
        // A copy beside the main queue may still write the memory, which
        // goes to later work of that queue, or counts as free once that queue
        // was waited for: that work waits for the copy. The host waits for
        // nothing, unless that cannot be arranged.
        let behind = self.behind.get_mut().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(fence) = behind
            && !self.awaited.load(Ordering::Relaxed)
            && !fence.is_done().unwrap_or(false)
            && self.device.wait_for(&fence).is_err()
        {
            let _ = fence.wait();
        }
        if let BufferKind::Pooled(class) = self.kind {
            Device::lock(&self.device.pool).give(class, self.memory.clone());
        }
    }
}
