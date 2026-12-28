//! Room for key/value caches and block indexers in the memory of a device.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ertlm_device::{Device, KVType, PagePool, PagedIndexer, PagedKV, PagedKeys};

use crate::error::ComputeError;
use crate::lock::Locked;

/// The pages of a model's caches: a pool per size of page, and how much
/// memory the routed experts leave for each.
pub(crate) struct CachePages {
    kv_type: KVType,
    /// Device memory that pages leave free beyond their plan.
    floor: usize,
    /// Positions to plan for at most.
    positions: usize,
    plan: Mutex<CachePlan>,
    pools: Mutex<HashMap<usize, Arc<PagePool>>>,
}

#[derive(Default)]
struct CachePlan {
    /// Bytes planned for pages of each size.
    bytes: HashMap<usize, usize>,
    /// What the experts left of that (0 before they are placed).
    set_aside: usize,
}

impl CachePlan {
    fn total(&self) -> usize {
        self.bytes.values().fold(0, |sum, bytes| sum.saturating_add(*bytes))
    }

    fn add(&mut self, page: usize, pages: usize) {
        let bytes = self.bytes.entry(page).or_default();
        *bytes = bytes.saturating_add(pages.saturating_mul(page));
    }
}

impl CachePages {
    pub fn new(kv_type: KVType, floor: usize, positions: usize) -> CachePages {
        CachePages { kv_type, floor, positions, plan: Mutex::default(), pools: Mutex::default() }
    }

    /// Give memory that no cache uses back. Returns the bytes of the device's among it.
    pub fn trim(&self) -> usize {
        let pools: Vec<Arc<PagePool>> = self.pools.locked().values().cloned().collect();
        pools.iter().map(|pool| pool.trim()).sum()
    }

    /// What a cache of `width` values stores.
    fn type_for(&self, width: usize, tied: bool) -> KVType {
        if self.kv_type.page_bytes(width, tied).is_some() { self.kv_type } else { KVType::F16 }
    }

    fn page_bytes(&self, width: usize, tied: bool) -> Result<usize, ComputeError> {
        self.type_for(width, tied)
            .page_bytes(width, tied)
            .ok_or_else(|| ComputeError::Unsupported(format!("a key/value cache of {width} values per position")))
    }

    fn check_indexer(dim: usize, block: usize) -> Result<(), ComputeError> {
        if (1..=1024).contains(&dim) && block > 0 {
            return Ok(());
        }
        Err(ComputeError::Invalid(format!("a block indexer of {dim} values and blocks of {block}")))
    }

    /// Plan for caches of these widths and nothing else, in whole pages.
    pub fn plan(&self, widths: &[usize], positions: usize) -> Result<(), ComputeError> {
        let pages = self.positions.min(positions).div_ceil(PagedKV::PAGE);
        let mut plan = CachePlan::default();
        for width in widths {
            plan.add(self.page_bytes(*width, false)?, pages);
        }
        *self.plan.locked() = plan;
        Ok(())
    }

    /// Plan for tied caches too, each `(width, per_row)`: a row for that many
    /// positions.
    pub fn plan_rows(&self, caches: &[(usize, usize)], positions: usize) -> Result<(), ComputeError> {
        for (width, per_row) in caches {
            let pages = self.positions.min(positions).div_ceil((*per_row).max(1)).div_ceil(PagedKV::PAGE);
            self.plan.locked().add(self.page_bytes(*width, true)?, pages);
        }
        Ok(())
    }

    /// Plan for indexers too, each `(dim, block)`. Their pages may be of the
    /// size of key/value pages and share their pool (as Qwen4's: 1024 keys
    /// of 128 f32, 256 positions of 2 x 2 x 256 f16).
    pub fn plan_indexers(&self, caches: &[(usize, usize)], positions: usize) -> Result<(), ComputeError> {
        caches.iter().try_for_each(|(dim, block)| CachePages::check_indexer(*dim, *block))?;
        let mut plan = self.plan.locked();
        for (dim, block) in caches {
            let pages = self.positions.min(positions).div_ceil(*block).div_ceil(PagedKeys::PAGE);
            plan.add(PagedKeys::page_bytes(*dim), pages);
        }
        Ok(())
    }

    /// What experts may take of `room`: all but the plan and `work` bytes
    /// for the temporaries of long passes, which get half of it at most.
    pub fn leave_room(&self, room: usize, work: usize) -> usize {
        let mut plan = self.plan.locked();
        let left = plan.total().saturating_add(work).min(room / 2);
        plan.set_aside = left.saturating_sub(work).min(plan.total());
        room - left
    }

    /// The set-aside is at most what placement really left free.
    pub fn limit_set_aside(&self, bytes: usize) {
        let mut plan = self.plan.locked();
        plan.set_aside = plan.set_aside.min(bytes);
    }

    /// The pool of pages of `bytes`.
    fn pool(&self, device: &Arc<Device>, bytes: usize) -> Result<Arc<PagePool>, ComputeError> {
        let mut pools = self.pools.locked();
        if let Some(pool) = pools.get(&bytes) {
            return Ok(Arc::clone(pool));
        }
        let pool = PagePool::new(device, bytes, self.floor)?;
        let plan = self.plan.locked();
        let own = plan.bytes.get(&bytes).copied().unwrap_or(0);
        // The pool's share of the set-aside.
        if let Some(budget) = (plan.set_aside as u128 * own as u128).checked_div(plan.total() as u128) {
            pool.set_budget(usize::try_from(budget).unwrap_or(usize::MAX));
        }
        pools.insert(bytes, Arc::clone(&pool));
        Ok(pool)
    }

    /// A cache of `width` values per position, whose keys are its values too if
    /// it is `tied`.
    pub fn kv_cache(&self, device: &Arc<Device>, width: usize, tied: bool) -> Result<PagedKV, ComputeError> {
        let pool = self.pool(device, self.page_bytes(width, tied)?)?;
        Ok(PagedKV::new(&pool, self.type_for(width, tied), width, tied)?)
    }

    pub fn keys(&self, device: &Arc<Device>, dim: usize) -> Result<PagedKeys, ComputeError> {
        CachePages::check_indexer(dim, 1)?;
        Ok(PagedKeys::new(&self.pool(device, PagedKeys::page_bytes(dim))?, dim)?)
    }

    pub fn indexer(&self, device: &Arc<Device>, dim: usize, block: usize) -> Result<PagedIndexer, ComputeError> {
        CachePages::check_indexer(dim, block)?;
        let pool = self.pool(device, PagedKeys::page_bytes(dim))?;
        Ok(PagedIndexer::new(&pool, dim, block)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_takes_at_most_half_of_the_room() {
        let pages = CachePages::new(KVType::F16, 0, 1000);
        pages.plan(&[64, 64], 4096).unwrap();
        // Four pages of 256 positions hold 1000: keys and values of 64 f16.
        let planned = 2 * 4 * 256 * 64 * 2 * 2;
        assert_eq!(pages.plan.locked().total(), planned);
        assert_eq!(pages.leave_room(10 * planned, 100), 9 * planned - 100);
        assert_eq!(pages.plan.locked().set_aside, planned);
        assert_eq!(pages.leave_room(planned, 100), planned / 2);
        assert_eq!(pages.plan.locked().set_aside, planned / 2 - 100);
        pages.limit_set_aside(5);
        assert_eq!(pages.plan.locked().set_aside, 5);
        // Q8 has a scale for every 32 values: other widths are halves.
        let pages = CachePages::new(KVType::Q8, 0, 1000);
        assert_eq!([64, 40].map(|width| pages.type_for(width, true)), [KVType::Q8, KVType::F16]);
        assert!(pages.page_bytes(40, true).is_ok());
        assert!(pages.plan_indexers(&[(0, 4)], 10).is_err());
        assert!(pages.plan_indexers(&[(8, 0)], 10).is_err());
    }
}
