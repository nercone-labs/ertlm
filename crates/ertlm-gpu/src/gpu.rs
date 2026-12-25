use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use mibri::{
    BackendKind, Buffer, Commands, Device, DeviceInfo, DeviceKind, DeviceOptions, DeviceQueue, Dispatch, Fence,
    FileCache, Invocation, QueueKind,
};

use crate::error::GPUError;
use crate::memory::{Account, Arena, BufferPool, DeviceBuffer, GPUEvent, ImportedRange, Reclaim, Staging, Stream};
use crate::products::ProductPlan;

/// One GPU and the work queued on it. Operations take effect in the order
/// they are called; reading results back waits for them.
///
/// Operations are collected and handed to the device in batches: starting
/// work costs more than most operations take.
pub struct GPU {
    pub(crate) device: Device,
    /// Copies beside the main queue.
    pub(crate) copies: DeviceQueue,
    work: Mutex<Work>,
    /// How products of many tokens are computed here.
    pub(crate) plan: ProductPlan,
    pub(crate) pool: Mutex<BufferPool>,
    pub(crate) arena: Mutex<Arena>,
    pub(crate) staging: Mutex<Staging>,
    pub(crate) stream: Mutex<Stream>,
    /// Host memory that downloads go through.
    pub(crate) results: Mutex<Option<Buffer<u8>>>,
    /// See [`GPU::unused`].
    pub(crate) unused: Mutex<Option<Buffer<f32>>>,
    pub(crate) imported: Mutex<Vec<Weak<ImportedRange>>>,
    pub(crate) reclaim: Mutex<Option<Arc<Reclaim>>>,
    /// The first failure of queued work. What was lost with it is not known,
    /// so every later operation reports it.
    failure: Mutex<Option<mibri::Error>>,
    pub(crate) account: Arc<Account>,
    /// The most bytes to allocate.
    pub(crate) limit: usize,
}

/// How a [`GPU`] is opened.
#[derive(Clone, Debug, Default)]
pub struct GPUSettings {
    /// The most bytes of the device's memory to take (`None`: all that is
    /// free).
    pub memory: Option<usize>,
    /// A directory to keep compiled kernels in, for drivers that take long
    /// to compile and do not keep them themselves (HIP). `None` writes
    /// nothing.
    pub cache: Option<PathBuf>,
}

/// Operations not handed to the device yet, and the last that were.
#[derive(Default)]
struct Work {
    commands: Option<Commands>,
    count: usize,
    last: Option<Fence>,
    /// How many times work was handed over.
    submitted: u64,
}

impl GPU {
    /// Operations handed to the device together at most.
    const BATCH: usize = 48;
    /// As many go at once when the device has nothing to do.
    const EAGER: usize = 6;

    /// The GPUs of this machine, the best for general use first. A card can
    /// appear once for each backend that reaches it. Software renderers are
    /// left out: ErtLM's own CPU backend is faster.
    pub fn devices() -> Vec<DeviceInfo> {
        let mut devices = Device::list();
        devices.retain(|info| matches!(info.kind, DeviceKind::Discrete | DeviceKind::Integrated));
        devices
    }

    /// The devices of [`GPU::devices`] that `backend` reaches.
    pub fn devices_of(backend: BackendKind) -> Vec<DeviceInfo> {
        let mut devices = GPU::devices();
        devices.retain(|info| info.backend == backend);
        devices
    }

    /// Open a device. It never takes more of the memory than is free (see
    /// [`GPU::memory`]): drivers would not refuse, but move some of it to the
    /// host.
    pub fn open(info: &DeviceInfo, settings: GPUSettings) -> Result<Arc<GPU>, GPUError> {
        let program_cache = settings.cache.map(FileCache::open).transpose()?;
        let options = DeviceOptions { memory_block: GPU::BLOCK as u64, program_cache, ..DeviceOptions::default() };
        let device = Device::open(info, options)?;
        let copies = device.queue(QueueKind::Copy)?;
        let memory = usize::try_from(info.memory).unwrap_or(usize::MAX);
        Ok(Arc::new(GPU {
            plan: ProductPlan::new(&device),
            device,
            copies,
            work: Mutex::default(),
            pool: Mutex::default(),
            arena: Mutex::default(),
            staging: Mutex::default(),
            stream: Mutex::default(),
            results: Mutex::default(),
            unused: Mutex::default(),
            imported: Mutex::default(),
            reclaim: Mutex::default(),
            failure: Mutex::default(),
            account: Arc::new(Account::new(info)),
            limit: settings.memory.unwrap_or(memory).min(memory),
        }))
    }

    pub fn info(&self) -> &DeviceInfo {
        self.device.info()
    }

    /// Whether the device has matrix units that the kernels for many tokens
    /// use. Without them those run on its general arithmetic, slower.
    pub fn matrix_cores(&self) -> bool {
        self.plan.tile.is_some()
    }

    /// The data of a mutex, also after a panic of another thread: what is
    /// locked here is consistent between statements.
    pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Add commands to the work of this GPU.
    pub(crate) fn record(&self, add: impl FnOnce(&mut Commands) -> Result<(), mibri::Error>) -> Result<(), GPUError> {
        self.check()?;
        let mut work = GPU::lock(&self.work);
        add(work.commands.get_or_insert_with(|| self.device.commands()))?;
        work.count += 1;
        let idle = || work.last.as_ref().is_none_or(|fence| fence.is_done().unwrap_or(true));
        if work.count >= GPU::BATCH || (work.count >= GPU::EAGER && idle()) {
            self.submit(&mut work)?;
        }
        Ok(())
    }

    /// Queue a kernel.
    pub(crate) fn run(&self, kernel: Invocation, size: Dispatch) -> Result<(), GPUError> {
        self.record(|commands| commands.dispatch(kernel, size).map(|_| ()))
    }

    /// Whether queued work failed before.
    fn check(&self) -> Result<(), GPUError> {
        GPU::lock(&self.failure).clone().map_or(Ok(()), |error| Err(GPUError::Device(error)))
    }

    /// Remember a failure of queued work.
    pub(crate) fn kept<T>(&self, result: Result<T, mibri::Error>) -> Result<T, GPUError> {
        result.map_err(|error| {
            GPU::lock(&self.failure).get_or_insert_with(|| error.clone());
            GPUError::Device(error)
        })
    }

    fn submit(&self, work: &mut Work) -> Result<(), GPUError> {
        self.check()?;
        work.count = 0;
        if let Some(commands) = work.commands.take() {
            work.last = Some(self.kept(commands.submit())?);
            work.submitted += 1;
        }
        Ok(())
    }

    /// The position in the work up to which memory from the pool may still be
    /// in use by what was queued before: see [`GPUEvent::position`].
    pub(crate) fn position(&self) -> u64 {
        let work = GPU::lock(&self.work);
        work.submitted + u64::from(work.commands.is_some())
    }

    /// Hand what is collected to the device. The fence tells when all of the
    /// work so far is done.
    pub(crate) fn flush(&self) -> Result<Fence, GPUError> {
        self.flush_at().map(|(fence, _)| fence)
    }

    fn flush_at(&self) -> Result<(Fence, u64), GPUError> {
        let mut work = GPU::lock(&self.work);
        self.submit(&mut work)?;
        let fence = match &work.last {
            Some(fence) => fence.clone(),
            None => work.last.insert(self.kept(self.device.commands().submit())?).clone(),
        };
        Ok((fence, work.submitted))
    }

    /// Hand what is queued to the device now, so that it runs beside work of
    /// the host.
    pub fn start(&self) -> Result<(), GPUError> {
        self.submit(&mut GPU::lock(&self.work))
    }

    /// Make the work queued from now on wait for a fence of the copies.
    pub(crate) fn wait_for(&self, fence: &Fence) -> Result<(), GPUError> {
        let mut work = GPU::lock(&self.work);
        self.submit(&mut work)?;
        let mut commands = self.device.commands();
        commands.wait_for(fence);
        work.commands = Some(commands);
        Ok(())
    }

    /// Wait for everything queued so far, and report if any of it failed.
    pub fn synchronize(&self) -> Result<(), GPUError> {
        let returning = self.account.returning();
        let submitted = self.submit(&mut GPU::lock(&self.work));
        // (Also after a failure: memory may be freed once this returns.)
        self.kept(self.device.wait())?;
        self.account.returned(returning);
        submitted
    }

    /// Wait for the copies beside the main queue.
    pub fn synchronize_copies(&self) -> Result<(), GPUError> {
        self.kept(self.copies.wait())
    }

    /// An event that completes with everything queued so far.
    pub fn event(self: &Arc<GPU>) -> Result<GPUEvent, GPUError> {
        let (fence, position) = self.flush_at()?;
        Ok(GPUEvent { gpu: Arc::clone(self), fence, position })
    }

    /// Kernels are only given memory of their own device.
    pub(crate) fn owns(&self, buffer: &DeviceBuffer, what: &str) -> Result<(), GPUError> {
        if !std::ptr::eq(Arc::as_ptr(buffer.gpu()), self) {
            return Err(GPUError::argument(format!("{what}: a buffer of another GPU")));
        }
        Ok(())
    }

    /// `buffer` is this GPU's and holds at least `values` f32.
    pub(crate) fn check_f32(&self, buffer: &DeviceBuffer, values: usize, what: &str) -> Result<(), GPUError> {
        self.owns(buffer, what)?;
        if buffer.len_f32() < values {
            return Err(GPUError::argument(format!("{what}: {} values for {values}", buffer.len_f32())));
        }
        Ok(())
    }
}

impl Drop for GPU {
    fn drop(&mut self) {
        // The pages of registrations and the driver's memory go only after
        // the work is over. Nobody is left to tell of a failure.
        let _ = self.copies.wait();
        let _ = self.synchronize();
    }
}
