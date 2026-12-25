//! Copies of experts from the model file to the device, beside the work of
//! the layers.

use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

use ertlm_device::{Device, DeviceBuffer, DeviceEvent, PinnedBuffer, PinnedSource, Registration};
use rayon::prelude::*;

use super::DeviceExperts;
use super::cache::ExpertCache;
use super::layout::{ExpertLayout, ExpertParts};
use crate::device::DeviceBackend;
use crate::device::weights::PinnedShare;
use crate::error::ComputeError;
use crate::host::HostBackend;
use crate::host::ops::Ops;
use crate::lock::Locked;
use crate::matrix::Matrix;
use crate::routing::ExpertMatrices;

/// A copy to the device: its event once it is queued, or why it was not.
#[derive(Clone, Default)]
pub(super) struct Copying(Arc<OnceLock<Result<DeviceEvent, ComputeError>>>);

impl Copying {
    pub fn queued(outcome: Result<DeviceEvent, ComputeError>) -> Copying {
        Copying(Arc::new(OnceLock::from(outcome)))
    }

    /// `None` while the copy is not queued.
    pub fn outcome(&self) -> Option<&Result<DeviceEvent, ComputeError>> {
        self.0.get()
    }

    /// Make the work queued on the device from now on wait for the copy. The
    /// host waits until the copy is queued.
    pub fn wait_on_device(&self) -> Result<(), ComputeError> {
        match self.0.wait() {
            Ok(event) => Ok(event.wait_on_device()?),
            Err(error) => Err(error.clone()),
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// A thread that makes copies in turn, so that the others can queue work
/// meanwhile. It starts with its first copy and is joined when this is
/// dropped: it holds the device, whose driver may crash when a program ends
/// before it was closed (seen in `hipFree`).
pub(in crate::device) struct Copier {
    name: &'static str,
    thread: Mutex<Option<(Sender<Job>, JoinHandle<()>)>>,
}

impl Copier {
    pub fn new(name: &'static str) -> Copier {
        Copier { name, thread: Mutex::new(None) }
    }

    pub(super) fn start(
        &self,
        copy: impl FnOnce() -> Result<DeviceEvent, ComputeError> + Send + 'static,
    ) -> Result<Copying, ComputeError> {
        let copying = Copying::default();
        let report = copying.clone();
        let job: Job = Box::new(move || {
            // (What the copy holds, the device among it, is let go of before
            // those who wait hear of it.)
            let outcome = std::panic::catch_unwind(AssertUnwindSafe(copy))
                .unwrap_or_else(|_| Err(ComputeError::Device("copying experts to the device panicked".into())));
            report.0.get_or_init(|| outcome);
        });
        let mut thread = self.thread.locked();
        if thread.is_none() {
            let (send, receive) = channel::<Job>();
            let handle = std::thread::Builder::new()
                .name(self.name.into())
                .spawn(move || receive.into_iter().for_each(|job| job()))
                .map_err(|e| ComputeError::Device(format!("cannot start the thread {}: {e}", self.name)))?;
            *thread = Some((send, handle));
        }
        let sent = thread.as_ref().is_some_and(|(send, _)| send.send(job).is_ok());
        if sent { Ok(copying) } else { Err(ComputeError::Device(format!("the thread {} stopped", self.name))) }
    }
}

impl Drop for Copier {
    fn drop(&mut self) {
        if let Some((send, handle)) = self.thread.locked().take() {
            drop(send);
            // (It catches panics of the copies.)
            let _ = handle.join();
        }
    }
}

/// Where a layer's experts can be copied to the device from directly: the
/// model file's memory, pinned in place, for the matrices kept as they are;
/// and, for the matrices the device stores compacted (16-bit floats as Q8_0),
/// a compacted copy in pinned memory, made at load.
///
/// Either every matrix has a place here, or none.
#[derive(Default)]
pub(super) struct PinnedExperts {
    registrations: Vec<Arc<Registration>>,
    compacted: Option<CompactedExperts>,
    /// Counted among the backend's pinned memory while held.
    _share: Option<PinnedShare>,
}

struct CompactedExperts {
    memory: PinnedBuffer,
    /// Where each expert's gate, up and down are in it (`None` for a matrix
    /// kept as it is).
    offsets: Vec<[Option<usize>; 3]>,
}

impl PinnedExperts {
    pub fn is_empty(&self) -> bool {
        self.registrations.is_empty() && self.compacted.is_none()
    }

    /// The pinned source of matrix `part` (gate, up, down) of expert `e`,
    /// `m`, of `bytes` as the device stores it, if it has one.
    fn source<'a>(&'a self, e: usize, part: usize, m: &'a Matrix, bytes: usize) -> Option<PinnedSource<'a>> {
        if let Some(compacted) = &self.compacted
            && let Some(at) = compacted.offsets.get(e).and_then(|offsets| offsets[part])
        {
            return Some(PinnedSource::Buffer(&compacted.memory, at, bytes));
        }
        let data = m.bytes();
        if data.len() != bytes {
            return None;
        }
        self.registrations.iter().find(|r| r.holds(data)).map(|r| PinnedSource::Registered(r, data))
    }

    /// Whether every matrix of expert `e` has a pinned source, given its
    /// bytes on the device.
    pub fn holds(&self, e: usize, expert: &ExpertMatrices, bytes: impl Fn(&Matrix) -> usize) -> bool {
        expert.parts().into_iter().enumerate().all(|(part, m)| self.source(e, part, m, bytes(m)).is_some())
    }
}

/// Experts to copy into one buffer, each to its place.
pub(super) struct ExpertCopy {
    device: Arc<Device>,
    host: Arc<HostBackend>,
    // Before the matrices, whose mapping it pins.
    pinned: Arc<PinnedExperts>,
    matrices: Arc<Vec<ExpertMatrices>>,
    /// In increasing order of their places.
    experts: Vec<(usize, ExpertLayout)>,
    /// What the copy waits for: work that may use the memory still.
    after: Arc<DeviceEvent>,
    /// Whether the host's workers fill staging memory together, or the thread
    /// that copies alone.
    parallel: bool,
}

/// Rows of a matrix that a worker writes at once.
struct Piece<'a> {
    matrix: &'a Matrix,
    rows: Range<usize>,
    compact: bool,
}

impl Piece<'_> {
    /// Bytes of a piece at most (or one row): the workers take pieces in turn.
    const BYTES: usize = 1 << 20;

    fn write(&self, out: &mut [u8]) {
        if self.compact {
            DeviceBackend::compact_rows(self.matrix, self.rows.clone(), out, None);
        } else {
            let row_bytes = self.matrix.row_bytes;
            Ops::copy_streaming(out, &self.matrix.bytes()[self.rows.start * row_bytes..self.rows.end * row_bytes]);
        }
    }
}

impl ExpertCopy {
    /// Every matrix from pinned memory, if all of them have a place there.
    fn direct(&self) -> Option<Vec<(PinnedSource<'_>, usize)>> {
        let mut sources = Vec::with_capacity(3 * self.experts.len());
        for (e, layout) in &self.experts {
            for (part, (m, place)) in self.matrices[*e].parts().into_iter().zip(layout).enumerate() {
                sources.push((self.pinned.source(*e, part, m, place.bytes())?, place.offset));
            }
        }
        Some(sources)
    }

    /// Queue the copy: straight from pinned memory, else through staging
    /// memory that this thread fills with the host's workers.
    pub fn run(&self, memory: &DeviceBuffer) -> Result<DeviceEvent, ComputeError> {
        if let Some(direct) = self.direct() {
            return Ok(self.device.copy_pinned_batch(memory, &direct, Some(&self.after))?);
        }
        let mut pieces: Vec<Piece<'_>> = Vec::new();
        let mut places: Vec<Range<usize>> = Vec::new();
        for (e, layout) in &self.experts {
            for (matrix, place) in self.matrices[*e].parts().into_iter().zip(layout) {
                let compact = place.element_type != matrix.element_type.id();
                let count = (Piece::BYTES / place.row_bytes).max(1);
                for first in (0..matrix.rows).step_by(count) {
                    let rows = first..(first + count).min(matrix.rows);
                    places.push(place.offset + rows.start * place.row_bytes..place.offset + rows.end * place.row_bytes);
                    pieces.push(Piece { matrix, rows, compact });
                }
            }
        }
        let event = self.device.stream_behind(memory, &places, Some(&self.after), |parts| {
            let write = |(piece, out): &mut (usize, &mut [u8])| pieces[*piece].write(out);
            // A single worker may be the one that waits for this copy.
            if self.parallel && self.host.kernels().threads() > 1 {
                self.host.kernels().apart(parts, write);
            } else {
                parts.iter_mut().for_each(write);
            }
        })?;
        Ok(event)
    }
}

/// Memory that the experts' copies ahead of prompt layers go to, reused from
/// layer to layer. A copy into a slot waits for the end of the work that last
/// read it and nothing else, so the copies run beside the layers' work
/// however far ahead of the device the host has queued it. Memory taken for
/// each copy instead had to wait for all the work queued before it (it may
/// be memory that work frees), which held each layer's copy back until the
/// device reached the layer.
#[derive(Default)]
pub(in crate::device) struct CopyRing {
    slots: Mutex<Vec<Arc<RingSlot>>>,
}

#[derive(Default)]
struct RingSlot(Mutex<RingState>);

#[derive(Default)]
struct RingState {
    memory: Option<Arc<DeviceBuffer>>,
    busy: bool,
    /// The end of the work that last read it.
    released: Option<DeviceEvent>,
}

impl RingState {
    fn bytes(&self) -> usize {
        self.memory.as_ref().map_or(0, |memory| memory.bytes())
    }
}

impl CopyRing {
    /// Slots at most: a layer's copy and the next layer's, copied ahead (a
    /// layer's slot is given back when its call is queued, before the copy
    /// after next is started). A third slot took memory the key/value pages
    /// of long contexts needed: 64K generation 45 to 39 tok/s.
    const SLOTS: usize = 2;

    /// A free slot with memory of at least `bytes`, and what a copy into it
    /// waits for (`None`: all the work queued so far). None when every slot
    /// is taken, or without memory (for a copy `ahead`: free now).
    #[allow(clippy::type_complexity)]
    fn take(
        &self,
        device: &Arc<Device>,
        bytes: usize,
        ahead: bool,
    ) -> Option<(Arc<RingSlot>, Arc<DeviceBuffer>, Option<DeviceEvent>)> {
        let mut slots = self.slots.locked();
        let free = slots.iter().find(|slot| !slot.0.locked().busy).cloned();
        let slot = match free {
            Some(slot) => slot,
            None if slots.len() < CopyRing::SLOTS => {
                slots.push(Arc::default());
                Arc::clone(slots.last()?)
            }
            None => return None,
        };
        let mut state = slot.0.locked();
        let kept = state.memory.clone().filter(|memory| memory.bytes() >= bytes);
        let (memory, after) = match kept {
            Some(memory) => (memory, state.released.take()),
            None => {
                let memory = if ahead { device.try_alloc(bytes).ok()?? } else { device.alloc(bytes).ok()? };
                // The old buffer goes back to the pool in the main queue's
                // order; the new one is memory of that order too.
                let memory = Arc::new(memory);
                state.memory = Some(Arc::clone(&memory));
                state.released = None;
                (memory, None)
            }
        };
        state.busy = true;
        drop(state);
        Some((slot, memory, after))
    }

    /// The bytes of the largest free slot.
    pub fn spare(&self) -> usize {
        let slots = self.slots.locked();
        slots
            .iter()
            .map(|slot| slot.0.locked())
            .filter(|state| !state.busy)
            .map(|state| state.bytes())
            .max()
            .unwrap_or(0)
    }

    /// Let go of the memory of free slots.
    fn shed(&self) {
        for slot in self.slots.locked().iter() {
            let mut state = slot.0.locked();
            if !state.busy {
                *state = RingState::default();
            }
        }
    }
}

/// Marks a layer as copied ahead while it lives (see [`ExpertCache::ahead`]).
struct AheadMark(Arc<AtomicBool>);

impl AheadMark {
    fn new(cache: &ExpertCache) -> AheadMark {
        cache.ahead.store(true, Ordering::Relaxed);
        AheadMark(Arc::clone(&cache.ahead))
    }
}

impl Drop for AheadMark {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// Experts the device does not hold, copied for one call ahead of it.
pub(super) struct Prefetch {
    device: Arc<Device>,
    /// Keeps the layer from giving up experts that the copy does not hold.
    _ahead: AheadMark,
    /// Increasing, each with its place in `memory`.
    experts: Vec<(usize, ExpertLayout)>,
    pub memory: Arc<DeviceBuffer>,
    pub copy: Copying,
    /// The slot `memory` is, given back when this is dropped.
    slot: Arc<RingSlot>,
}

impl Prefetch {
    pub fn parts(&self, expert: usize) -> Option<ExpertParts<'_>> {
        let i = self.experts.binary_search_by_key(&expert, |(e, _)| *e).ok()?;
        Some(ExpertParts::within(&self.memory, &self.experts[i].1))
    }
}

impl Drop for Prefetch {
    /// The slot is free for the next copy once the work queued so far (which
    /// read the experts) is done: that work's end is recorded now.
    fn drop(&mut self) {
        // Nothing writes to the memory after this.
        let _ = self.copy.wait_on_device();
        let mut state = self.slot.0.locked();
        state.released = self.device.event().ok();
        state.busy = false;
    }
}

impl DeviceBackend {
    /// Passes of at least this many tokens copy the experts the device does
    /// not hold before their layer runs: with 8 of 256 experts per token, an
    /// expert serves none of 256 tokens with a probability of 0.03%. (From
    /// 128, a pass of 166 tokens took 1.2 s against 0.9 s sharing its experts
    /// with the CPU; at 1024, one of 574 took 2.0 s against 1.4 s.)
    pub(super) const PREFETCH_TOKENS: usize = 256;
    // All eligible passes may also copy the next layer's experts
    // while a layer runs (`ahead` in prepare_experts). Measured on Qwen4
    // 35B A3B (16 GB card, all of a layer's missing experts, 583 MB, fit
    // one copy): 2048-token prompts went from 1192 to 1385 tok/s, 4096-token
    // ones first from 1636 down to 1490, when each copy waited for all the
    // work queued before it. With the copy ring (each copy waits for its
    // slot's last reader only) every pass gains: 4K 2145 to 2173 tok/s, 8K
    // 2055 to 2094, 16K 2070 to 2090.

    /// Device memory a pass's temporaries take per token, at most (measured
    /// on Qwen4 35B A3B: about 200 KB, with a hidden size of 2048 in 4 streams).
    pub(in crate::device) const TEMPORARY_PER_TOKEN: usize = 256 << 10;
    /// Device memory a long pass takes per token, temporaries and all
    /// (measured on Qwen4 35B A3B: passes of 8192 tokens ran with 1.5 GiB
    /// more reserved than passes of 4096).
    const PASS_PER_TOKEN: usize = 384 << 10;
    /// Memory a long pass leaves free beyond its estimate.
    const PASS_SPARE: usize = 1 << 30;
    /// The longest pass placement leaves room for (a 4096-token chunk and
    /// the tail merged into it).
    pub(in crate::device) const PLACED_PASS_TOKENS: usize = 4096 + 512;

    /// The least device memory for experts copied in one call.
    pub(super) const STREAM_FLOOR: usize = 64 << 20;

    /// Device memory for the experts copied for one call (ahead of it and
    /// during it, together): a third of the reserve, which the passes'
    /// other temporaries share (more ran out of memory with 2048-token
    /// prompt chunks and the 2 GiB default reserve on a 16 GB card).
    pub(super) fn stream_budget(&self) -> usize {
        (self.reserve() / 3).max(DeviceBackend::STREAM_FLOOR)
    }

    /// Pin the memory of one layer's experts (each merged tensor whole), for
    /// copies straight from it; of the matrices the device stores compacted,
    /// make a compacted copy in pinned memory. Pinning is only an
    /// optimisation: what cannot be pinned is copied through staging memory.
    pub(super) fn pin_experts(&self, experts: &[ExpertMatrices]) -> PinnedExperts {
        let mut pinned = PinnedExperts::default();
        let Some(first) = experts.first() else { return pinned };
        for (part, m) in first.parts().into_iter().enumerate() {
            // The experts of one merged tensor lie one after another, and are
            // pinned as one range. (Others are not pinned: the range from the
            // first to the last would hold memory that is none of theirs.)
            if !self.compacts(m)
                && let Some(data) = Matrix::contiguous(experts.iter().map(|e| e.parts()[part]))
                && let Ok(registration) = self.register(data, m)
            {
                pinned.registrations.push(registration);
            }
        }
        if experts.iter().flat_map(ExpertMatrices::parts).any(|m| self.compacts(m)) {
            pinned.compacted = self.compact_experts(experts).ok();
        }
        let whole = experts.iter().enumerate().all(|(e, expert)| pinned.holds(e, expert, |m| self.device_bytes(m)));
        if !whole {
            return PinnedExperts::default();
        }
        let bytes = experts.iter().flat_map(ExpertMatrices::parts).map(|m| self.device_bytes(m)).sum();
        pinned._share = Some(PinnedShare::new(&self.pinned, bytes));
        pinned
    }

    /// The compacted copy of the experts' 16-bit float matrices in pinned
    /// memory, and where each is in it.
    fn compact_experts(&self, experts: &[ExpertMatrices]) -> Result<CompactedExperts, ComputeError> {
        let mut bytes = 0;
        let offsets: Vec<[Option<usize>; 3]> = experts
            .iter()
            .map(|e| {
                e.parts().map(|m| {
                    let at = bytes;
                    self.compacts(m).then(|| bytes += self.device_bytes(m)).map(|()| at)
                })
            })
            .collect();
        let mut memory = self.device.pinned(bytes)?;
        // SAFETY: nothing was copied from the new buffer yet.
        let mut rest: &mut [u8] = unsafe { memory.as_mut_slice() }?;
        let mut parts: Vec<(&Matrix, &mut [u8])> = Vec::new();
        for m in experts.iter().flat_map(ExpertMatrices::parts).filter(|m| self.compacts(m)) {
            let (part, tail) = rest.split_at_mut(self.device_bytes(m));
            parts.push((m, part));
            rest = tail;
        }
        self.host.kernels().install(|| {
            parts.par_iter_mut().for_each(|(m, part)| DeviceBackend::compact_rows(m, 0..m.rows, part, None));
        });
        Ok(CompactedExperts { memory, offsets })
    }

    /// A copy of `chosen` of `experts` to their places.
    pub(super) fn expert_copy(
        &self,
        experts: &DeviceExperts,
        chosen: Vec<(usize, ExpertLayout)>,
        after: Arc<DeviceEvent>,
        parallel: bool,
    ) -> ExpertCopy {
        ExpertCopy {
            device: Arc::clone(&self.device),
            host: Arc::clone(&self.host),
            pinned: Arc::clone(&experts.pinned),
            matrices: Arc::clone(&experts.matrices),
            experts: chosen,
            after,
            parallel,
        }
    }

    /// Free the memory long passes leave behind for generation's experts:
    /// the copy ring's idle buffers and the large pooled temporaries.
    pub(super) fn shed_pass_memory(&self) -> Result<(), ComputeError> {
        // A ring buffer given back early (on an error) may still be written
        // by its copy beside the main queue.
        self.device.synchronize_copies()?;
        self.ring.shed();
        Ok(self.device.release_pools()?)
    }

    /// Have the experts give up memory until a pass of `n` tokens, longer
    /// than placement left room for, has room for its temporaries and for
    /// copying the experts of this layer and the next that are not on the
    /// device: without that room the pass copies them a few at a time and
    /// computes many on the host (Qwen4 35B, 8K prompt in passes of 8192:
    /// 1172 tok/s against 2272 with the room reserved).
    fn make_room_for_pass(&self, experts: &DeviceExperts, n: usize) -> Result<(), ComputeError> {
        let outside = {
            let cache = experts.cache.locked();
            cache.outside().count() * cache.slot_bytes
        };
        let wanted = n.saturating_mul(DeviceBackend::PASS_PER_TOKEN).saturating_add(outside.saturating_mul(2));
        // (A free slot of the ring is memory for one of the copies.)
        let available = self.device.available().saturating_add(self.ring.spare());
        if available < wanted {
            // Only when memory must be given up: waiting at every layer
            // stalled the passes (8K 2045 to 1985 tok/s).
            self.expert_caches.wait_for_moves(&self.device)?;
            if self.expert_caches.give_up(wanted - available) > 0 {
                self.device.release_pools()?;
            }
        }
        Ok(())
    }

    /// See [`crate::Backend::prepare_experts`].
    pub(in crate::device) fn copy_experts_ahead(
        &self,
        experts: &DeviceExperts,
        n: usize,
        ahead: bool,
    ) -> Result<bool, ComputeError> {
        // Only for passes that will use nearly every expert.
        if n < DeviceBackend::PREFETCH_TOKENS || !experts.computable {
            return Ok(false);
        }
        if !ahead {
            self.pace()?;
            if n > DeviceBackend::PLACED_PASS_TOKENS {
                self.make_room_for_pass(experts, n)?;
            }
        }
        // A copy started earlier (while the layer before ran) stays:
        // replacing it would free memory the copy may still write.
        let (wanted, mark) = {
            let cache = experts.cache.locked();
            let wanted: Vec<usize> = cache.outside().collect();
            if let Some(prefetch) = experts.prefetch.locked().as_ref() {
                return Ok(wanted.iter().all(|expert| prefetch.parts(*expert).is_some()));
            }
            // From here on the layer gives up none that is not among these.
            (wanted, AheadMark::new(&cache))
        };
        if wanted.is_empty() {
            return Ok(true);
        }
        // What the pass itself needs comes first: the copy takes what is left
        // of the budget after the pass's temporaries. (A free slot of the
        // ring holds memory the copy can take too.)
        let left = self
            .device
            .available()
            .saturating_sub(n.saturating_mul(DeviceBackend::TEMPORARY_PER_TOKEN))
            .saturating_add(self.ring.spare());
        let all = wanted.iter().map(|e| &experts.matrices[*e]);
        let (layouts, bytes) = self.packed_layout(all, self.stream_budget().min(left));
        if layouts.is_empty() {
            return Ok(false);
        }
        // Only an optimisation: without a slot, the call copies them itself.
        let Some((slot, memory, after)) = self.ring.take(&self.device, bytes, ahead) else { return Ok(false) };
        let complete = layouts.len() == wanted.len();
        // (Made before the copy is queued: on an error, dropping it gives the
        // slot back after whatever of the copy was queued.)
        let mut prefetch = Prefetch {
            device: Arc::clone(&self.device),
            _ahead: mark,
            experts: wanted.into_iter().zip(layouts).collect(),
            memory,
            copy: Copying::queued(Err(ComputeError::Device("no copy was started".into()))),
            slot,
        };
        let after = Arc::new(after.map_or_else(|| self.device.event(), Ok)?);
        let copy = self.expert_copy(experts, prefetch.experts.clone(), after, true);
        prefetch.copy = if !experts.pinned.is_empty() {
            Copying::queued(Ok(copy.run(&prefetch.memory)?))
        } else {
            let memory = Arc::clone(&prefetch.memory);
            self.ahead.start(move || copy.run(&memory))?
        };
        *experts.prefetch.locked() = Some(prefetch);
        Ok(complete)
    }

    /// See [`crate::Backend::pass_tokens`].
    pub(in crate::device) fn longest_pass(&self, chunk: usize, most: usize) -> usize {
        let chunk = chunk.max(1);
        // (Longer passes spare copies of experts, which only cards make.)
        if most <= chunk || self.is_unified() {
            return chunk;
        }
        // The memory free and the experts' (which they give up for long
        // passes), less the copies of a layer's experts and the next's
        // (all of them, when they have given theirs up) and some to spare.
        let (held, layer) = self.expert_caches.sizes();
        let room = self
            .device
            .available()
            .saturating_add(held)
            .saturating_sub(layer.saturating_mul(2).saturating_add(DeviceBackend::PASS_SPARE));
        // A short tail may join the pass (an eighth more; Engine::pass_length).
        let fits = room / (DeviceBackend::PASS_PER_TOKEN + DeviceBackend::PASS_PER_TOKEN / 8) / chunk * chunk;
        fits.clamp(chunk, most / chunk * chunk)
    }
}
