use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use mibri::{
    BackendKind, Buffer, Commands, DeviceInfo, DeviceKind, DeviceOptions, DeviceQueue, Dispatch, Engines, Fence,
    FileCache, Invocation, Precompiled, QueueKind,
};

use crate::error::DeviceError;
use crate::memory::{
    Account, Arena, BufferPool, DeviceBuffer, DeviceEvent, HostMemory, ImportedRange, Reclaim, Staging, Stream,
};
use crate::products::ProductPlan;

/// One device (a GPU, or the processor through Mibri) and the work queued on it. Operations take effect in the order
/// they are called; reading results back waits for them.
///
/// Operations are collected and handed to the device in batches: starting
/// work costs more than most operations take.
pub struct Device {
    pub(crate) driver: mibri::Device,
    /// Copies beside the main queue.
    pub(crate) copies: DeviceQueue,
    /// The copies there that were not seen to be done.
    pub(crate) copying: Mutex<Vec<Fence>>,
    work: Mutex<Work>,
    /// How products of many tokens are computed here.
    pub(crate) plan: ProductPlan,
    pub(crate) pool: Mutex<BufferPool>,
    pub(crate) arena: Mutex<Arena>,
    pub(crate) staging: Mutex<Staging>,
    pub(crate) stream: Mutex<Stream>,
    /// Host memory that downloads go through.
    pub(crate) results: Mutex<Option<HostMemory>>,
    /// The codebooks of some element types, once one is used.
    pub(crate) grids: Mutex<Option<Buffer<u32>>>,
    /// See [`Device::unused`].
    pub(crate) unused: Mutex<Option<Buffer<f32>>>,
    pub(crate) imported: Mutex<Vec<Weak<ImportedRange>>>,
    pub(crate) reclaim: Mutex<Option<Arc<Reclaim>>>,
    /// The first failure of queued work. What was lost with it is not known,
    /// so every later operation reports it.
    failure: Mutex<Option<mibri::Error>>,
    /// Held while the host waits for the main queue.
    waiting: Mutex<()>,
    pub(crate) account: Arc<Account>,
    /// The most bytes to allocate.
    pub(crate) limit: usize,
}

/// How a [`Device`] is opened.
#[derive(Clone, Debug, Default)]
pub struct DeviceSettings {
    /// The most bytes of the device's memory to take (`None`: all that is
    /// free).
    pub memory: Option<usize>,
    /// A directory to keep compiled kernels in, for drivers that take long
    /// to compile and do not keep them themselves (HIP). `None` writes
    /// nothing.
    pub cache: Option<PathBuf>,
    /// Never round the inputs of products to eight bits, which processors do
    /// for a few tokens.
    pub exact: bool,
    /// Threads of the processor, if it is the device (`None`: as many as it runs
    /// at once).
    pub threads: Option<usize>,
    /// Kernels that were compiled with the program (`ertlm-kernels` has them).
    /// Others are compiled when they are first used, or on a processor gone through
    /// step by step where the system lets programs make no code: a hundred times slower.
    pub precompiled: Vec<&'static Precompiled>,
    /// Which of these ways are allowed: all if nobody says.
    pub engines: Engines,
}

/// Operations not handed to the device yet, and the last that were.
#[derive(Default)]
struct Work {
    commands: Option<Commands>,
    count: usize,
    /// What the operations in it take, as far as they said ([`Device::spend`]).
    load: u64,
    last: Option<Fence>,
    /// How many times work was handed over.
    submitted: u64,
}

impl Device {
    /// Operations handed to the device together at most.
    const BATCH: usize = 48;
    /// As many go at once when the device has nothing to do.
    const EAGER: usize = 6;
    /// Multiplications handed over together at about most, and those of one dispatch
    /// ([`Device::portions`]). Systems end work of a card that
    /// takes some seconds, and the device is lost then: on one of 1 TFLOPS
    /// this is a quarter of a second, and on a fast one still more than handing over costs.
    pub(crate) const HEAVY: u64 = 1 << 37;
    /// Lanes that the kernels for processors are made for.
    const PROCESSOR_LANES: u32 = 8;

    /// The devices of this machine, the best for general use first and the
    /// processor last. A card can appear once for each backend that reaches it.
    /// Software renderers are left out: the processor is faster by itself.
    pub fn list() -> Vec<DeviceInfo> {
        let mut devices = mibri::Device::list();
        devices.retain(|info| info.kind != DeviceKind::Software);
        devices
    }

    /// The devices of [`Device::list`] that `backend` reaches.
    /// No driver of another is loaded for it.
    pub fn list_of(backend: BackendKind) -> Vec<DeviceInfo> {
        let mut devices = mibri::Device::list_of(backend);
        devices.retain(|info| info.kind != DeviceKind::Software);
        devices
    }

    /// The processor.
    pub fn processor() -> Option<DeviceInfo> {
        Device::list_of(BackendKind::CPU).into_iter().next()
    }

    /// The threads that the processor computes with if nobody says: one for each
    /// core.
    pub fn usual_threads() -> usize {
        DeviceOptions::usual_threads()
    }

    /// Open a device. It never takes more of the memory than is free (see
    /// [`Device::memory`]): drivers would not refuse, but move some of it to the
    /// host.
    pub fn open(info: &DeviceInfo, settings: DeviceSettings) -> Result<Arc<Device>, DeviceError> {
        let options = DeviceOptions {
            threads: settings.threads,
            memory_block: Device::BLOCK as u64,
            program_cache: settings.cache.as_ref().map(FileCache::open).transpose()?,
            // (An interpreted subgroup would have 32 lanes, more than share a run.)
            cpu_subgroup_size: Some(Device::PROCESSOR_LANES),
            precompiled: settings.precompiled.clone(),
            engines: settings.engines,
            ..DeviceOptions::default()
        };
        Device::with_driver(mibri::Device::open(info, options)?, &settings)
    }

    /// A device of Mibri's that is open already, such as one that only notes which
    /// kernels it is asked for. Of the settings `memory` and `exact` matter.
    pub fn with_driver(driver: mibri::Device, settings: &DeviceSettings) -> Result<Arc<Device>, DeviceError> {
        let info = driver.info().clone();
        let copies = driver.queue(QueueKind::Copy)?;
        let memory = usize::try_from(info.memory).unwrap_or(usize::MAX);
        Ok(Arc::new(Device {
            plan: ProductPlan::new(&driver, settings.exact),
            driver,
            copies,
            copying: Mutex::default(),
            work: Mutex::default(),
            pool: Mutex::default(),
            arena: Mutex::default(),
            staging: Mutex::default(),
            stream: Mutex::default(),
            results: Mutex::default(),
            grids: Mutex::default(),
            unused: Mutex::default(),
            imported: Mutex::default(),
            reclaim: Mutex::default(),
            failure: Mutex::default(),
            waiting: Mutex::default(),
            account: Arc::new(Account::new(&info)),
            limit: settings.memory.unwrap_or(memory).min(memory),
        }))
    }

    pub fn info(&self) -> &DeviceInfo {
        self.driver.info()
    }

    /// Whether the device has matrix units that the kernels for many tokens
    /// use. Without them those run on its general arithmetic, slower.
    pub fn matrix_cores(&self) -> bool {
        self.plan.tile.is_some()
    }

    pub fn is_processor(&self) -> bool {
        self.info().backend == BackendKind::CPU
    }

    /// Whether the inputs of products are never rounded to eight bits.
    pub fn is_exact(&self) -> bool {
        !self.plan.codes_inputs()
    }

    /// The data of a mutex, also after a panic of another thread: what is
    /// locked here is consistent between statements.
    pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Add commands to the work of this device.
    pub(crate) fn record(
        &self,
        add: impl FnOnce(&mut Commands) -> Result<(), mibri::Error>,
    ) -> Result<(), DeviceError> {
        self.check()?;
        let mut work = Device::lock(&self.work);
        add(work.commands.get_or_insert_with(|| self.driver.commands()))?;
        work.count += 1;
        let idle = || work.last.as_ref().is_none_or(|fence| fence.is_done().unwrap_or(true));
        if work.count >= Device::BATCH || work.load >= Device::HEAVY || (work.count >= Device::EAGER && idle()) {
            self.submit(&mut work)?;
        }
        Ok(())
    }

    /// Say how many multiplications the operations queued next take, so that not too
    /// much is handed over at once: what is collected goes first if both would be too much.
    pub(crate) fn spend(&self, factors: &[usize]) -> Result<(), DeviceError> {
        let load = Device::load(factors);
        let mut work = Device::lock(&self.work);
        if work.load > 0 && work.load.saturating_add(load) > Device::HEAVY {
            self.submit(&mut work)?;
        }
        work.load = work.load.saturating_add(load);
        Ok(())
    }

    fn load(factors: &[usize]) -> u64 {
        factors.iter().fold(1u64, |load, factor| load.saturating_mul(*factor as u64))
    }

    /// `count` rows or tokens that each take the product of `factors` multiplications,
    /// divided for dispatches of about [`Device::HEAVY`] at most, but not within `step` of them (those that
    /// a workgroup takes). All together where that is not too much.
    pub(crate) fn portions(count: usize, step: usize, factors: &[usize]) -> impl Iterator<Item = Range<usize>> + use<> {
        let load = Device::load(factors).saturating_mul(count as u64);
        let parts = usize::try_from(load.div_ceil(Device::HEAVY)).unwrap_or(usize::MAX).max(1);
        let size = count.div_ceil(parts).next_multiple_of(step.max(1)).max(1);
        (0..count).step_by(size).map(move |first| first..count.min(first + size))
    }

    /// The failure that ended the work of this device, if one did: nothing
    /// works with it any more.
    pub fn failure(&self) -> Option<DeviceError> {
        self.check().err()
    }

    /// Queue a kernel.
    pub(crate) fn run(&self, kernel: Invocation, size: Dispatch) -> Result<(), DeviceError> {
        self.record(|commands| commands.dispatch(kernel, size).map(|_| ()))
    }

    /// Whether queued work failed before.
    fn check(&self) -> Result<(), DeviceError> {
        Device::lock(&self.failure).clone().map_or(Ok(()), |error| Err(DeviceError::Device(error)))
    }

    /// Remember a failure of queued work.
    pub(crate) fn kept<T>(&self, result: Result<T, mibri::Error>) -> Result<T, DeviceError> {
        result.map_err(|error| {
            Device::lock(&self.failure).get_or_insert_with(|| error.clone());
            DeviceError::Device(error)
        })
    }

    fn submit(&self, work: &mut Work) -> Result<(), DeviceError> {
        // Taken also after a failure: they hold memory of the host whose owner may unmap it.
        let commands = work.commands.take();
        (work.count, work.load) = (0, 0);
        self.check()?;
        if let Some(commands) = commands {
            work.last = Some(self.kept(commands.submit())?);
            work.submitted += 1;
        }
        Ok(())
    }

    /// The position in the work up to which memory from the pool may still be
    /// in use by what was queued before: see [`DeviceEvent::position`].
    pub(crate) fn position(&self) -> u64 {
        let work = Device::lock(&self.work);
        work.submitted + u64::from(work.commands.is_some())
    }

    /// Hand what is collected to the device. The fence tells when all of the
    /// work so far is done.
    pub(crate) fn flush(&self) -> Result<Fence, DeviceError> {
        self.flush_at().map(|(fence, _)| fence)
    }

    fn flush_at(&self) -> Result<(Fence, u64), DeviceError> {
        let mut work = Device::lock(&self.work);
        self.submit(&mut work)?;
        let fence = match &work.last {
            Some(fence) => fence.clone(),
            None => work.last.insert(self.kept(self.driver.commands().submit())?).clone(),
        };
        Ok((fence, work.submitted))
    }

    /// Hand what is queued to the device now, so that it runs beside work of
    /// the host.
    pub fn start(&self) -> Result<(), DeviceError> {
        self.submit(&mut Device::lock(&self.work))
    }

    /// Make the work queued from now on wait for a fence of the copies.
    pub(crate) fn wait_for(&self, fence: &Fence) -> Result<(), DeviceError> {
        let mut work = Device::lock(&self.work);
        self.submit(&mut work)?;
        let mut commands = self.driver.commands();
        commands.wait_for(fence);
        work.commands = Some(commands);
        Ok(())
    }

    /// Wait for everything queued so far, and report if any of it failed.
    pub fn synchronize(&self) -> Result<(), DeviceError> {
        let returning = self.account.given();
        let submitted = self.submit(&mut Device::lock(&self.work));
        // (Also after a failure: memory may be freed once this returns.)
        let waited = {
            // Of threads that wait together one is given the failure: the others must
            // find it kept.
            let _order = Device::lock(&self.waiting);
            self.kept(self.driver.wait())
        };
        waited?;
        self.check_copies()?;
        self.account.returned_up_to(returning);
        submitted
    }

    /// Wait for the copies beside the main queue.
    pub fn synchronize_copies(&self) -> Result<(), DeviceError> {
        self.kept(self.copies.wait())
    }

    /// An event that completes with everything queued so far.
    pub fn event(self: &Arc<Device>) -> Result<DeviceEvent, DeviceError> {
        let (fence, position) = self.flush_at()?;
        Ok(DeviceEvent { device: Arc::clone(self), fence, position })
    }

    /// Kernels are only given memory of their own device.
    pub(crate) fn owns(&self, buffer: &DeviceBuffer, what: &str) -> Result<(), DeviceError> {
        if !std::ptr::eq(Arc::as_ptr(buffer.device()), self) {
            return Err(DeviceError::argument(format!("{what}: a buffer of another device")));
        }
        Ok(())
    }

    /// `buffer` is this device's and holds at least `values` f32.
    pub(crate) fn check_f32(&self, buffer: &DeviceBuffer, values: usize, what: &str) -> Result<(), DeviceError> {
        self.owns(buffer, what)?;
        if buffer.len_f32() < values {
            return Err(DeviceError::argument(format!("{what}: {} values for {values}", buffer.len_f32())));
        }
        Ok(())
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // The pages of registrations and the driver's memory go only after
        // the work is over. Nobody is left to tell of a failure.
        let _ = self.copies.wait();
        let _ = self.synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portions_are_whole_steps_and_none_is_much_too_heavy() {
        let heavy = usize::try_from(Device::HEAVY).unwrap();
        for (count, step, each) in
            [(1, 1, 1), (1000, 64, heavy / 1000), (1001, 64, heavy / 1000), (4096, 128, heavy / 100)]
        {
            let portions: Vec<_> = Device::portions(count, step, &[each]).collect();
            assert_eq!(portions.iter().cloned().flatten().collect::<Vec<_>>(), (0..count).collect::<Vec<_>>());
            assert!(portions.iter().all(|portion| portion.start.is_multiple_of(step)));
            assert!(portions.iter().all(|portion| portion.len() * each <= heavy + step * each));
            assert_eq!(portions.len() == 1, count * each <= heavy);
        }
        // What cannot be divided goes alone, however much it is.
        assert_eq!(Device::portions(3, 1, &[usize::MAX, 2]).collect::<Vec<_>>(), [0..1, 1..2, 2..3]);
        assert_eq!(Device::portions(0, 1, &[1]).count(), 0);
    }
}
