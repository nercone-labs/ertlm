//! The experts of a layer that the device holds, and which they should be.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use ertlm_device::{Device, SharedBuffer};

use super::copies::Copying;
use super::layout::{ExpertLayout, ExpertParts};
use crate::error::ComputeError;
use crate::lock::Locked;
use crate::routing::Route;
use crate::weights::MatrixRef;

/// The slots of one layer, each the memory of one expert.
///
/// Their memory is blocks of `group` slots (the last one fewer), so that a
/// block can be given up whole to passes that need the room, the last first,
/// and taken again when there is room.
pub(super) struct ExpertCache {
    pub slots: Vec<Slot>,
    /// For each expert, the slot holding it, once its copy is done.
    pub resident: Vec<Option<usize>>,
    pub counts: Vec<f64>,
    pub calls: u64,
    /// Of the experts in the slots, unless they are the file's.
    pub layout: Option<ExpertLayout>,
    /// From one slot of a block to the next.
    pub slot_bytes: usize,
    pub group: usize,
    /// Whether the experts that are not in a slot are being copied for the
    /// next call: it needs all others where they are.
    pub ahead: Arc<AtomicBool>,
}

/// Memory for one expert (`None` while its block is given up).
pub(super) struct Slot {
    pub memory: Option<Arc<ExpertMemory>>,
    /// The expert it holds, ready to use.
    pub holds: Option<usize>,
    /// The expert being copied into it, and the copy.
    pub moving: Option<(usize, Copying)>,
}

/// The memory of one expert: its matrices' places in blocks of its layer,
/// each freed once no slot uses it.
pub(super) struct ExpertMemory {
    pub blocks: [Arc<SharedBuffer>; 3],
    pub layout: ExpertLayout,
}

impl ExpertMemory {
    pub fn parts(&self) -> ExpertParts<'_> {
        let part = |i: usize| MatrixRef { buffer: &self.blocks[i], place: self.layout[i] };
        ExpertParts { gate: part(0), up: part(1), down: part(2) }
    }

    /// The `count` slots of a block, `bytes` apart.
    pub fn carve(block: SharedBuffer, layout: ExpertLayout, bytes: usize, count: usize) -> Vec<Arc<ExpertMemory>> {
        let block = Arc::new(block);
        (0..count)
            .map(|slot| {
                let mut layout = layout;
                layout.iter_mut().for_each(|place| place.offset += slot * bytes);
                Arc::new(ExpertMemory { blocks: [(); 3].map(|()| Arc::clone(&block)), layout })
            })
            .collect()
    }
}

impl ExpertCache {
    /// Calls between two rebalancings of a layer's experts.
    pub const REBALANCE: u64 = 4;
    /// A layer's first calls, after which it rebalances less often.
    pub const WARMUP: u64 = 24;
    /// How much more an expert must be used to replace one on the device.
    pub const MARGIN: f64 = 1.25;
    /// Experts of one layer being moved at once, at most.
    pub const MOVES: usize = 4;
    /// The decay of the counts per call.
    pub const DECAY: f64 = 0.995;
    /// Blocks of each layer's memory, about.
    const BLOCKS: usize = 4;

    /// Slots of `slot_bytes` in a block of a layer that has `count`: about a
    /// `BLOCKS`th of them, as many as leave the least unused of what the
    /// device's memory is taken from the driver in.
    pub fn group(count: usize, slot_bytes: usize) -> usize {
        let wanted = count.div_ceil(ExpertCache::BLOCKS).max(1);
        let unused = |group: &usize| match group * slot_bytes {
            0 => 0,
            bytes if bytes > Device::BLOCK / 2 => 0,
            bytes => Device::BLOCK % bytes,
        };
        (wanted.div_ceil(2)..=2 * wanted).min_by_key(|group| (unused(group), group.abs_diff(wanted))).unwrap_or(wanted)
    }

    /// The matrices of an expert that is on the device and ready.
    pub fn parts(&self, expert: usize) -> Option<ExpertParts<'_>> {
        self.slots[self.resident[expert]?].memory.as_ref().map(|memory| memory.parts())
    }

    /// Experts that are not on the device.
    pub fn outside(&self) -> impl Iterator<Item = usize> {
        self.resident.iter().enumerate().filter(|(_, slot)| slot.is_none()).map(|(expert, _)| expert)
    }

    /// Bytes of the slots that have memory.
    fn held(&self) -> usize {
        self.slots.iter().filter(|slot| slot.memory.is_some()).count() * self.slot_bytes
    }

    /// Count the routes of a call. It counts as one token, however many it
    /// has: a prompt's experts would otherwise crowd out the ones its answer uses.
    pub fn count(&mut self, routes: &[Route]) {
        self.counts.iter_mut().for_each(|count| *count *= ExpertCache::DECAY);
        let share = 1.0 / routes.len().max(1) as f64;
        for (expert, _) in routes.iter().flatten() {
            self.counts[*expert] += share;
        }
        self.calls += 1;
    }

    /// Put the experts whose copies are done into use. A copy that failed
    /// leaves its slot empty: moving is only an optimisation.
    pub fn finish_moves(&mut self) -> Result<(), ComputeError> {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let Some((expert, copy)) = &slot.moving else { continue };
            match copy.outcome() {
                Some(Err(_)) => slot.moving = None,
                Some(Ok(event)) if event.done()? => {
                    self.resident[*expert] = Some(index);
                    slot.holds = Some(*expert);
                    slot.moving = None;
                }
                None | Some(Ok(_)) => {}
            }
        }
        Ok(())
    }

    /// Whether a copy into one of the slots may still run. A copy is over
    /// once its event has completed (it stays marked as moving until the
    /// layer's next call); of one that failed parts may have been queued.
    fn copying(&self) -> bool {
        self.slots.iter().filter_map(|slot| slot.moving.as_ref()).any(|(_, copy)| match copy.outcome() {
            Some(Ok(event)) => !event.done().unwrap_or(false),
            None | Some(Err(_)) => true,
        })
    }

    /// The first slot and the slots of a block given up before.
    pub fn missing_block(&self) -> Option<(usize, usize)> {
        let first = (0..self.slots.len()).step_by(self.group.max(1)).find(|i| self.slots[*i].memory.is_none())?;
        Some((first, self.group.max(1).min(self.slots.len() - first)))
    }

    /// Give up the last block that has memory. Returns its bytes.
    fn give_up_block(&mut self) -> Option<usize> {
        let group = self.group.max(1);
        let first = (0..self.slots.len()).step_by(group).rev().find(|i| self.slots[*i].memory.is_some())?;
        let end = (first + group).min(self.slots.len());
        for slot in &mut self.slots[first..end] {
            if let Some(expert) = slot.holds.take() {
                self.resident[expert] = None;
            }
            slot.moving = None;
            slot.memory = None;
        }
        Some((end - first) * self.slot_bytes)
    }
}

/// The caches of every layer, for giving their memory up to passes that
/// need it. (The list's lock is never held while a cache is locked: a step
/// may hold a cache while an allocation of its reclaims memory here.)
#[derive(Default)]
pub(crate) struct ExpertCaches {
    layers: Mutex<Vec<Weak<Mutex<ExpertCache>>>>,
}

impl ExpertCaches {
    /// Memory given up beyond what an allocation misses: a pass that runs
    /// short again waits for the device at every allocation that does not fit.
    const EXTRA: usize = 2 << 30;
    /// The longest wait for copies in [`ExpertCaches::wait_for_moves`].
    const MOVES_WAIT: Duration = Duration::from_secs(10);

    pub(super) fn add(&self, cache: &Arc<Mutex<ExpertCache>>) {
        let mut layers = self.layers.locked();
        layers.retain(|layer| layer.strong_count() > 0);
        layers.push(Arc::downgrade(cache));
    }

    fn all(&self) -> Vec<Arc<Mutex<ExpertCache>>> {
        self.layers.locked().iter().filter_map(Weak::upgrade).collect()
    }

    /// What an allocation that misses `missing` bytes calls.
    pub fn reclaim(&self, missing: usize) {
        self.give_up(missing.saturating_add(ExpertCaches::EXTRA));
    }

    /// Give up blocks until about `wanted` bytes are freed (once the work
    /// queued that may read them has run). Layers in use, or with a copy
    /// still running, are left as they are: the copy may write the memory
    /// after the main queue's work. So are those copied ahead.
    ///
    /// A block of each layer in turn: every layer keeps most of its experts,
    /// as a layer with none would copy all of them for every pass. In the
    /// layers' order, as those of neighbours lie in the same memory of the
    /// driver, which gets it back once all are gone.
    ///
    /// Returns the bytes freed.
    pub fn give_up(&self, wanted: usize) -> usize {
        let mut layers = self.all();
        let mut freed = 0;
        while freed < wanted && !layers.is_empty() {
            layers.retain(|layer| {
                if freed >= wanted {
                    return true;
                }
                let Ok(mut cache) = layer.try_lock() else { return false };
                let kept = cache.copying() || cache.ahead.load(Ordering::Relaxed);
                let given = if kept { None } else { cache.give_up_block() };
                freed += given.unwrap_or(0);
                given.is_some()
            });
        }
        freed
    }

    /// The bytes of all experts on the device, and those of the largest
    /// layer's experts. A cache in use counts as holding nothing.
    pub fn sizes(&self) -> (usize, usize) {
        let (mut held, mut layer) = (0, 0);
        for cache in &self.all() {
            let Ok(cache) = cache.try_lock() else { continue };
            held += cache.held();
            layer = layer.max(cache.resident.len() * cache.slot_bytes);
        }
        (held, layer)
    }

    /// Wait until the copies asked for so far are done: a layer with a copy
    /// under way cannot give its memory up, and an answer fills all of its
    /// given-up slots at once, so a long prompt right after one found little
    /// to take (and ran out of memory with a 1.5 GiB reserve).
    pub fn wait_for_moves(&self, device: &Device) -> Result<(), ComputeError> {
        let mut pending: Vec<Copying> = Vec::new();
        for cache in &self.all() {
            pending.extend(cache.locked().slots.iter().filter_map(|slot| slot.moving.as_ref()).map(|(_, c)| c.clone()));
        }
        if pending.is_empty() {
            return Ok(());
        }
        // A thread queues them in turn; then the copies run.
        let end = Instant::now() + ExpertCaches::MOVES_WAIT;
        while pending.iter().any(|copy| copy.outcome().is_none()) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(device.synchronize_copies()?)
    }
}
