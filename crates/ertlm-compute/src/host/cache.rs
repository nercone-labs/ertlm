use std::sync::Arc;

use half::f16;
use half::slice::HalfFloatSliceExt;

use crate::error::ComputeError;

/// Keys and values of every position, f16, `width` values per position, in
/// pages of [`HostKVCache::PAGE`] positions. A copy ([`crate::Backend::fork_kv_cache`])
/// shares the pages; a shared page is copied before it is written.
#[derive(Clone)]
pub struct HostKVCache {
    pub(super) keys: Vec<Arc<Vec<f16>>>,
    pub(super) values: Vec<Arc<Vec<f16>>>,
    pub(super) width: usize,
    pub(super) length: usize,
}

impl HostKVCache {
    /// Positions per page.
    pub const PAGE: usize = 256;

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Only `length` positions are visible, even if the last page is
    /// shared with a longer sequence. Replace its suffix on the next write.
    pub(super) fn truncate(&mut self, length: usize) {
        let pages = length.div_ceil(Self::PAGE);
        self.keys.truncate(pages);
        self.values.truncate(pages);
        self.length = length;
    }

    /// Commit the new length only after both sets of pages are ready.
    pub(super) fn push(&mut self, keys: &[f32], values: &[f32]) -> Result<(), ComputeError> {
        self.push_with(keys, values, super::pages::page)
    }

    pub(super) fn push_with(
        &mut self,
        keys: &[f32],
        values: &[f32],
        allocate: impl FnMut(usize, &[f16]) -> Result<Arc<Vec<f16>>, ComputeError>,
    ) -> Result<(), ComputeError> {
        self.append(keys, values, allocate, |dst, values| dst.convert_from_f32_slice(values))
    }

    pub(super) fn append<S>(
        &mut self,
        keys: &[S],
        values: &[S],
        mut allocate: impl FnMut(usize, &[f16]) -> Result<Arc<Vec<f16>>, ComputeError>,
        convert: impl Fn(&mut [f16], &[S]),
    ) -> Result<(), ComputeError> {
        let w = self.width;
        debug_assert!(w > 0 && keys.len() == values.len() && keys.len().is_multiple_of(w));
        let end = self
            .length
            .checked_add(keys.len() / w)
            .ok_or_else(|| ComputeError::Invalid("CPU KV length overflow".into()))?;
        let capacity = Self::PAGE * w;
        let extra = end.div_ceil(Self::PAGE) - self.keys.len();
        for pages in [&mut self.keys, &mut self.values] {
            pages
                .try_reserve(extra)
                .map_err(|_| ComputeError::OutOfMemory("cannot extend CPU KV page table".into()))?;
        }
        let mut append = |pages: &mut Vec<Arc<Vec<f16>>>, src: &[S]| {
            super::pages::append(pages, capacity, self.length % Self::PAGE * w, src, &mut allocate, &convert)
        };
        let result = append(&mut self.keys, keys).and_then(|()| append(&mut self.values, values));
        if result.is_err() {
            // Only the suffix beyond the committed length was written.
            // Drop every newly appended page on both sides. A partially
            // written last page will be overwritten from the same offset.
            self.truncate(self.length);
            return result;
        }
        self.length = end;
        Ok(())
    }

    pub(super) fn key(&self, position: usize) -> &[f16] {
        debug_assert!(position < self.length);
        let at: usize = (position % HostKVCache::PAGE) * self.width;
        &self.keys[position / HostKVCache::PAGE][at..at + self.width]
    }

    pub(super) fn value(&self, position: usize) -> &[f16] {
        debug_assert!(position < self.length);
        let at: usize = (position % HostKVCache::PAGE) * self.width;
        &self.values[position / HostKVCache::PAGE][at..at + self.width]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::host::kernels::HostKernels;
    use crate::host::{HostBackend, pages};

    #[test]
    fn a_rewind_shares_the_last_page_until_the_first_write() {
        let b = HostBackend::new(HostKernels::new(1));
        let mut cache = b.kv_cache(2).unwrap();
        let page = HostKVCache::PAGE;
        cache.push(&vec![2.0; page * 4], &vec![3.0; page * 4]).unwrap();
        let mut fork = b.fork_kv_cache(&cache).unwrap();
        b.truncate_kv_cache(&mut fork, page + 5).unwrap();
        assert!(Arc::ptr_eq(&cache.values[1], &fork.values[1]));
        fork.push(&[7.0; 2], &[8.0; 2]).unwrap();
        assert_eq!(fork.key(page + 4)[0].to_f32(), 2.0);
        assert_eq!(fork.value(page + 5)[0].to_f32(), 8.0);
        assert_eq!(cache.value(page + 5)[0].to_f32(), 3.0);
        assert!(Arc::ptr_eq(&cache.keys[0], &fork.keys[0]));
        assert!(!Arc::ptr_eq(&cache.keys[1], &fork.keys[1]));
        assert_eq!(fork.keys[1].len(), 12);
        assert!(fork.keys[1].capacity() >= 2 * page);
        // The original page is now private. Reuse its allocation and
        // overwrite its old suffix, including across a page boundary.
        cache.truncate(page + 1);
        cache.push(&vec![4.0; 2 * page], &vec![5.0; 2 * page]).unwrap();
        assert_eq!(cache.len(), page * 2 + 1);
        assert_eq!(cache.key(page)[0].to_f32(), 2.0);
        assert_eq!(cache.key(page + 1)[0].to_f32(), 4.0);
        assert_eq!(cache.value(page * 2)[0].to_f32(), 5.0);
        assert_eq!(fork.key(page + 5)[0].to_f32(), 7.0);
    }

    #[test]
    fn failed_kv_appends_leave_a_reusable_prefix_and_do_not_change_a_fork() {
        let b = HostBackend::new(HostKernels::new(1));
        let page = HostKVCache::PAGE;
        for start in [0, page - 1, page] {
            let mut original = b.kv_cache(1).unwrap();
            original.push(&vec![2.0; start], &vec![3.0; start]).unwrap();
            let allocations = if start == page - 1 { 6 } else { 4 };
            for fail_at in 0..allocations {
                let mut cache = b.fork_kv_cache(&original).unwrap();
                let mut calls = 0;
                let result = cache.push_with(&vec![4.0; page + 2], &vec![5.0; page + 2], |capacity, prefix| {
                    calls += 1;
                    if calls == fail_at + 1 {
                        return Err(ComputeError::Device("injected allocation failure".into()));
                    }
                    pages::page(capacity, prefix)
                });
                assert!(result.is_err());
                assert_eq!(cache.len(), start);
                assert_eq!(cache.keys.len(), start.div_ceil(page));
                assert_eq!(cache.keys.len(), cache.values.len());
                cache.push(&[7.0], &[8.0]).unwrap();
                for i in 0..start {
                    assert_eq!(cache.key(i), original.key(i));
                    assert_eq!(cache.value(i), original.value(i));
                }
                assert_eq!(cache.key(start)[0].to_f32(), 7.0);
                assert_eq!(cache.value(start)[0].to_f32(), 8.0);
                assert_eq!(original.len(), start);
            }
        }
    }

    #[test]
    fn impossible_page_capacity_returns_an_error() {
        assert!(pages::page::<f16>(usize::MAX, &[]).is_err());
    }
}
