//! The routed experts of mixture-of-experts layers: which the device holds,
//! how the others get there, and the layers' arithmetic.

mod cache;
mod copies;
mod layout;
mod mixture;
mod ranking;

use std::sync::{Arc, Mutex};

use ertlm_device::{Device, DeviceError, SharedBuffer};

pub(crate) use self::cache::ExpertCaches;
use self::cache::{ExpertCache, ExpertMemory, Slot};
pub(crate) use self::copies::{Copier, CopyRing};
use self::copies::{PinnedExperts, Prefetch};
use self::layout::ExpertLayout;
pub(crate) use self::mixture::CallQueue;
use crate::backend::Backend;
use crate::error::ComputeError;
use crate::lock::Locked;
use crate::matrix::Matrix;
use crate::routing::{ExpertMatrices, Route};
use crate::weights::Placement;

/// The routed experts of one layer: every expert's weights in the model
/// file, and the ones in memory of the device.
///
/// The layer has a fixed number of slots on the device, each the memory of
/// one expert. Each call's choices are counted (as one token's, with a slow
/// decay, so the counts follow the answers being generated); every few calls
/// the most used experts that are not on the device replace the least used
/// ones that are, when they are used clearly more.
///
/// A move does not stop the model: the slot is taken out of use at once, and
/// a thread of the backend copies the new expert into it beside the main
/// queue, after the work already queued that may read the slot. The slot is
/// used again once its copy is done.
pub struct Experts {
    /// Declared before the matrices, whose file mapping the memory lies in,
    /// so that it is unpinned first.
    pinned: Arc<PinnedExperts>,
    matrices: Arc<Vec<ExpertMatrices>>,
    /// Every expert where the processor reads it, unless the device holds all
    /// in place.
    host: Vec<Arc<ExpertMemory>>,
    cache: Arc<Mutex<ExpertCache>>,
    /// Experts copied ahead for the next call.
    prefetch: Mutex<Option<Prefetch>>,
}

/// The slots a layer is to get: `count` of `slot_bytes`, in blocks of `group`.
#[derive(Default)]
struct SlotPlan {
    layout: Option<ExpertLayout>,
    slot_bytes: usize,
    count: usize,
    group: usize,
}

impl Experts {
    /// Calls of at most this many tokens (generation's) take a block given
    /// up to a long pass again.
    const REFILL_TOKENS: usize = 8;

    /// Experts of this layer on the device now (ready to use).
    pub fn on_device(&self) -> usize {
        self.cache.locked().slots.iter().filter(|slot| slot.holds.is_some()).count()
    }

    /// Whether the device holds only some of them at a time.
    pub(crate) fn moves(&self) -> bool {
        !self.host.is_empty()
    }

    /// Count the routes of a call (none, for one routed on the device), finish
    /// the moves whose copies are done, and every few calls start new ones.
    fn count(&self, backend: &Backend, routes: &[Route]) -> Result<(), ComputeError> {
        let mut cache = self.cache.locked();
        cache.count(routes);
        let generating = !routes.is_empty() && routes.len() <= Experts::REFILL_TOKENS;
        if generating {
            self.refill(backend, &mut cache)?;
        }
        cache.finish_moves()?;
        let moves = cache.plan(generating);
        if moves.is_empty() {
            return Ok(());
        }
        // After the work queued so far, which may read the slots' experts.
        let after = Arc::new(backend.device.event()?);
        for (expert, index) in moves {
            let slot = &cache.slots[index];
            let Some(memory) = slot.memory.clone() else { continue };
            let copy = backend.expert_copy(self, vec![(expert, memory.layout)], Arc::clone(&after), false);
            // (The matrices of a slot are parts of one block.)
            let Ok(copying) = backend.mover.start(move || copy.run(&memory.blocks[0])) else {
                // Nothing will be written to the slot, which keeps the expert
                // it holds. The rest of the plan waits for another call.
                break;
            };
            // The slot is the new expert's from here: what was in it is
            // overwritten once the work queued so far is done.
            let slot = &mut cache.slots[index];
            slot.moving = Some((expert, copying));
            if let Some(old) = slot.holds.take() {
                cache.resident[old] = None;
            }
        }
        Ok(())
    }

    /// Take a block that was given up for a long pass again, if there is
    /// room for it; the counts then fill its slots. One a call, so that the
    /// layers' blocks lie as they were made (see [`ExpertCaches::give_up`]).
    fn refill(&self, backend: &Backend, cache: &mut ExpertCache) -> Result<(), ComputeError> {
        let Some((first, count)) = cache.missing_block() else { return Ok(()) };
        let bytes = count * cache.slot_bytes;
        // With the margin an allocation keeps free, so that taking the block
        // back never makes other layers give theirs up.
        let needed = bytes + backend.device.margin();
        // Draining the pools and waiting for the device at every token is no
        // way to find that there is no room.
        let most = backend.device.available().saturating_add(backend.device.margin() + backend.ring.spare());
        if most.saturating_sub(backend.reserve()) < needed {
            return Ok(());
        }
        if backend.room() < needed {
            backend.shed_pass_memory()?;
        }
        if backend.room() >= needed
            && let Some(layout) = cache.layout
            && let Ok(block) = backend.device.alloc_exact(bytes)
        {
            let memory = ExpertMemory::carve(block.into(), layout, cache.slot_bytes, count);
            for (slot, memory) in cache.slots[first..].iter_mut().zip(memory) {
                slot.memory = Some(memory);
            }
        }
        Ok(())
    }
}

impl Backend {
    /// The memory of every expert of a layer without a copy, each part of the
    /// matrices as `read` gives it to a device; `None` where it does not.
    fn whole_memory(
        &self,
        experts: &[ExpertMatrices],
        read: impl Fn(&[u8], &Matrix) -> Result<Option<SharedBuffer>, ComputeError>,
    ) -> Result<Option<Vec<Arc<ExpertMemory>>>, ComputeError> {
        let first_of = |m: &Matrix| m.bytes().as_ptr() as usize;
        // For each part the buffer of each expert, and what address it starts at.
        // The experts of a merged tensor lie together and share one.
        let mut buffers: Vec<Vec<(Arc<SharedBuffer>, usize)>> = Vec::with_capacity(3);
        for part in 0..3 {
            let matrices = || experts.iter().map(|e| e.parts()[part]);
            let Some(first) = matrices().next() else { return Ok(None) };
            buffers.push(match Matrix::contiguous(matrices()) {
                Some(data) => {
                    let Some(buffer) = read(data, first)? else { return Ok(None) };
                    vec![(Arc::new(buffer), first_of(first)); experts.len()]
                }
                None => {
                    let mut own = Vec::with_capacity(experts.len());
                    for m in matrices() {
                        let Some(buffer) = read(m.bytes(), m)? else { return Ok(None) };
                        own.push((Arc::new(buffer), first_of(m)));
                    }
                    own
                }
            });
        }
        let memory = experts.iter().enumerate().map(|(e, expert)| {
            let parts = expert.parts();
            Arc::new(ExpertMemory {
                blocks: std::array::from_fn(|part| Arc::clone(&buffers[part][e].0)),
                layout: std::array::from_fn(|part| {
                    Placement::of_file(parts[part], first_of(parts[part]) - buffers[part][e].1)
                }),
            })
        });
        Ok(Some(memory.collect()))
    }

    /// Every expert of a layer in the model file, where the device can read it in
    /// place and has room to; none of them ever moves.
    fn experts_in_place(
        &self,
        experts: &[ExpertMatrices],
        room: usize,
    ) -> Result<Option<Arc<Mutex<ExpertCache>>>, ComputeError> {
        let Some(memory) = self.whole_memory(experts, |data, m| self.in_place(data, m, room))? else {
            return Ok(None);
        };
        let count = experts.len();
        let slots = memory.into_iter().enumerate();
        let slots = slots.map(|(e, memory)| Slot { memory: Some(memory), holds: Some(e), moving: None }).collect();
        // (Not listed among the caches that give memory up: it is the file's.)
        Ok(Some(Arc::new(Mutex::new(ExpertCache {
            slots,
            resident: (0..count).map(Some).collect(),
            counts: vec![0.0; count],
            calls: 0,
            layout: None,
            slot_bytes: 0,
            group: count,
            ahead: Arc::default(),
        }))))
    }

    /// Memory for the slots of `plans`, one layer's after another's: the
    /// first block of every layer, then the second, and so on, as they are
    /// given up in the opposite order. What is given up together then lies
    /// together, and goes back to the driver.
    fn slot_memory(&self, plans: &mut [SlotPlan]) -> Result<Vec<Vec<Arc<ExpertMemory>>>, ComputeError> {
        let mut memory: Vec<Vec<Arc<ExpertMemory>>> = plans.iter().map(|_| Vec::new()).collect();
        loop {
            let mut progress = false;
            for (plan, memory) in plans.iter_mut().zip(&mut memory) {
                let size = plan.group.min(plan.count - memory.len());
                if size == 0 {
                    continue;
                }
                match self.device.alloc_exact(size * plan.slot_bytes) {
                    Ok(block) => {
                        let Some(layout) = plan.layout else { continue };
                        memory.extend(ExpertMemory::carve(block.into(), layout, plan.slot_bytes, size));
                        progress = true;
                    }
                    // Less room than planned: the layer keeps what it has.
                    Err(DeviceError::OutOfMemory { .. }) => plan.count = memory.len(),
                    Err(error) => return Err(error.into()),
                }
            }
            if !progress {
                return Ok(memory);
            }
        }
    }

    /// See [`Backend::experts`]. Every layer gets the same number of
    /// slots: each routes the same number of experts per token, so none
    /// needs the room more.
    pub(crate) fn place_experts(&self, layers: Vec<Vec<ExpertMatrices>>) -> Result<Vec<Experts>, ComputeError> {
        // Every expert of a layer in the same layout, or none on the device.
        let layouts: Vec<Option<(ExpertLayout, usize)>> = layers.iter().map(|layer| self.slot_layout(layer)).collect();
        let largest = layouts.iter().flatten().map(|(_, bytes)| *bytes).max().unwrap_or(0);
        let mut room = if largest == 0 { 0 } else { self.caches.leave_room(self.room(), self.extra_work()) };
        let mut in_place = Vec::with_capacity(layers.len());
        for layer in &layers {
            let size: usize = layer.iter().map(ExpertMatrices::bytes).sum();
            let fits = size <= room || self.device.is_processor();
            let reads = self.is_unified() && fits && self.options.expert_limit.is_none();
            let cache = if reads { self.experts_in_place(layer, room)? } else { None };
            if cache.is_some() {
                room = room.saturating_sub(size);
            }
            in_place.push(cache);
        }
        let others = in_place.iter().zip(&layouts).filter(|(cache, layout)| cache.is_none() && layout.is_some());
        let others = others.count().max(1);
        // Less the slack of their blocks, so that the room left for
        // key/value caches stays free.
        let fit = room.saturating_sub(Device::PERSISTENT_SLACK).checked_div(largest).unwrap_or(0);
        let per_layer = (fit / others).min(self.options.expert_limit.unwrap_or(usize::MAX));
        let mut plans: Vec<SlotPlan> = Vec::with_capacity(layers.len());
        for ((layer, cache), layout) in layers.iter().zip(&in_place).zip(layouts) {
            plans.push(match layout {
                Some((layout, slot_bytes)) if cache.is_none() => {
                    let count = per_layer.min(layer.len());
                    SlotPlan { layout: Some(layout), slot_bytes, count, group: ExpertCache::group(count, slot_bytes) }
                }
                _ => SlotPlan::default(),
            });
        }
        let memory = self.slot_memory(&mut plans)?;
        let bytes: usize =
            layers.iter().flatten().flat_map(ExpertMatrices::matrices).map(|m| self.device_bytes(m)).sum();
        let pins = self.pins(bytes);
        let mut placed: Vec<Experts> = Vec::with_capacity(layers.len());
        for (((layer, cache), plan), memory) in layers.into_iter().zip(in_place).zip(plans).zip(memory) {
            let pinned = if pins && cache.is_none() { self.pin_experts(&layer) } else { PinnedExperts::default() };
            let (cache, host) = match cache {
                Some(cache) => (cache, Vec::new()),
                None => {
                    let host = self.whole_memory(&layer, |data, m| self.for_processor(data, m).map(Some))?;
                    (self.fill_slots(&layer, plan, memory)?, host.unwrap_or_default())
                }
            };
            placed.push(Experts {
                pinned: Arc::new(pinned),
                matrices: Arc::new(layer),
                host,
                cache,
                prefetch: Mutex::new(None),
            });
        }
        // The experts' memory comes in whole blocks: what is set aside for
        // caches is what placement really left beyond the reserve and the
        // long passes' temporaries.
        self.caches.limit_set_aside(self.room().saturating_sub(self.extra_work()));
        Ok(placed)
    }

    /// The first experts fill the slots until the counts say better.
    fn fill_slots(
        &self,
        layer: &[ExpertMatrices],
        plan: SlotPlan,
        memory: Vec<Arc<ExpertMemory>>,
    ) -> Result<Arc<Mutex<ExpertCache>>, ComputeError> {
        let mut slots = Vec::with_capacity(memory.len());
        let mut resident = vec![None; layer.len()];
        for (e, (expert, memory)) in layer.iter().zip(memory).enumerate() {
            for (part, m) in expert.distinct() {
                self.write_matrix(&memory.blocks[part], &memory.layout[part], m)?;
            }
            slots.push(Slot { memory: Some(memory), holds: Some(e), moving: None });
            resident[e] = Some(e);
        }
        let SlotPlan { layout, slot_bytes, group, .. } = plan;
        let counts = vec![0.0; layer.len()];
        let cache = Arc::new(Mutex::new(ExpertCache {
            slots,
            resident,
            counts,
            calls: 0,
            layout,
            slot_bytes,
            group,
            ahead: Arc::default(),
        }));
        self.expert_caches.add(&cache);
        Ok(cache)
    }
}

#[cfg(test)]
mod tests;
