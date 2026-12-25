//! Block-sparse attention: which cached positions each token attends to.
//!
//! See [`crate::backend::Backend::select_blocks`] for the definition. The
//! choice runs on the host on every backend: the keys it keeps are a few
//! hundred bytes per block, and the scores are cheap next to the attention
//! they save.

use std::sync::Arc;

use rayon::prelude::*;

use crate::error::ComputeError;
use crate::host::kernels::HostKernels;
use crate::host::ops::Ops;
use crate::host::values::HostValues;
use crate::operands::BlockSelectShape;
use crate::rope::Rope;

/// The indexer keys of one layer: the raw key of every position, and the
/// key of every complete block.
#[derive(Clone, Debug, Default)]
pub struct BlockIndexer {
    dim: usize,
    block: Option<usize>,
    /// Raw keys are needed to rebuild a partial block after rewinding.
    /// Snapshots share their complete pages and the visible last prefix.
    raw: Vec<Arc<Vec<f32>>>,
    length: usize,
    blocks: Vec<f32>,
}

/// Per token, the positions it attends to (`width` slots, unused ones `-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PositionLists {
    pub width: usize,
    pub positions: Vec<i32>,
}

impl BlockIndexer {
    const PAGE: usize = 256;

    /// Snapshot the page table and the much smaller block means. Raw keys
    /// are copied only if a fork writes a shared page.
    pub fn try_clone(&self) -> Result<Self, ComputeError> {
        Ok(Self {
            dim: self.dim,
            block: self.block,
            length: self.length,
            raw: HostValues::copy(&self.raw)?,
            blocks: HostValues::copy(&self.blocks)?,
        })
    }

    pub fn new(dim: usize) -> BlockIndexer {
        BlockIndexer { dim, block: None, raw: Vec::new(), length: 0, blocks: Vec::new() }
    }

    /// Changing the block size would make the existing means refer to other positions.
    pub(crate) fn matches_block(&self, block: usize) -> bool {
        self.block.is_none_or(|b| b == block)
    }

    /// Values of a key.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Positions whose raw keys are held.
    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Complete blocks whose keys are held.
    pub fn blocks(&self) -> usize {
        self.blocks.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Keep the keys of the first `len` positions (blocks of `block`).
    pub fn truncate(&mut self, len: usize, block: usize) {
        let len: usize = len.min(self.len());
        self.length = len;
        self.raw.truncate(len.div_ceil(Self::PAGE));
        let size = self.block.unwrap_or(block).max(1);
        self.blocks.truncate((len / size) * self.dim);
    }

    /// The most slots a token's list needs: the kept blocks and an incomplete one.
    pub fn width(shape: &BlockSelectShape) -> usize {
        shape.block * shape.top_blocks + shape.block - 1
    }

    /// Whether every token of `shape` keeps all of its visible blocks, so
    /// that it attends to every position up to its own.
    pub fn keeps_everything(shape: &BlockSelectShape) -> bool {
        (shape.start + shape.n) / shape.block <= shape.top_blocks
    }

    /// Append `raw_keys` (`shape.n` rows of `dim`) at `shape.start` and make
    /// the keys of the blocks they complete.
    pub fn append(&mut self, raw_keys: &[f32], shape: &BlockSelectShape, key_norm: &[f32], rope: &Rope) {
        self.try_append(raw_keys, shape, key_norm, rope).expect("indexer append");
    }

    /// Check dimensions and reserve the table and summaries before
    /// appending. An allocation error leaves the previous prefix visible.
    pub fn try_append(
        &mut self,
        raw_keys: &[f32],
        shape: &BlockSelectShape,
        key_norm: &[f32],
        rope: &Rope,
    ) -> Result<(), ComputeError> {
        self.append_with(raw_keys, shape, key_norm, rope, super::pages::page)
    }

    fn append_with(
        &mut self,
        raw_keys: &[f32],
        shape: &BlockSelectShape,
        key_norm: &[f32],
        rope: &Rope,
        allocate: impl FnMut(usize, &[f32]) -> Result<Arc<Vec<f32>>, ComputeError>,
    ) -> Result<(), ComputeError> {
        let dim = self.dim;
        let invalid = || ComputeError::Invalid("invalid block indexer append".into());
        let end = self.length.checked_add(shape.n).ok_or_else(invalid)?;
        if shape.start != self.length
            || shape.block == 0
            || !self.matches_block(shape.block)
            || dim == 0
            || dim != shape.dim
            || key_norm.len() != dim
            || shape.n.checked_mul(dim) != Some(raw_keys.len())
            || end > i32::MAX as usize
            || rope.inverse_frequencies().len().checked_mul(2) != Some(rope.dimensions)
            || !rope.offset.checked_add(rope.dimensions).is_some_and(|n| n <= dim)
        {
            return Err(invalid());
        }
        let capacity = Self::PAGE.checked_mul(dim).ok_or_else(invalid)?;
        let complete = end / shape.block;
        let values = complete.checked_mul(dim).ok_or_else(invalid)?;
        let no_memory = |_| ComputeError::OutOfMemory("cannot extend block indexer".into());
        self.raw.try_reserve(end.div_ceil(Self::PAGE) - self.raw.len()).map_err(no_memory)?;
        self.blocks.try_reserve(values - self.blocks.len()).map_err(no_memory)?;
        let old_pages = self.raw.len();
        if let Err(e) = super::pages::append(
            &mut self.raw,
            capacity,
            self.length % Self::PAGE * dim,
            raw_keys,
            allocate,
            |dest, values| dest.copy_from_slice(values),
        ) {
            self.raw.truncate(old_pages);
            return Err(e);
        }
        let first = self.blocks();
        self.blocks.resize(values, 0.0);
        for b in first..complete {
            let key = &mut self.blocks[b * dim..(b + 1) * dim];
            for p in b * shape.block..(b + 1) * shape.block {
                let at = (p % Self::PAGE) * dim;
                Ops::axpy(key, 1.0, &self.raw[p / Self::PAGE][at..at + dim]);
            }
            for v in key.iter_mut() {
                *v /= shape.block as f32;
            }
            Ops::rms_norm_in_place(key, key_norm, shape.eps);
            rope.apply(key, b * shape.block);
        }
        self.length = end;
        self.block = Some(shape.block);
        Ok(())
    }

    /// The lists of the `shape.n` new tokens, given their queries
    /// (`n` rows of `heads * dim`, normalized and rotated); the tokens are
    /// spread over the workers of `kernels`.
    pub fn select(&self, queries: &[f32], shape: &BlockSelectShape, kernels: &HostKernels) -> PositionLists {
        self.try_select(queries, shape, kernels).expect("indexer selection")
    }

    /// The fallible form of [`BlockIndexer::select`]. Each worker reuses
    /// its candidate and score buffers across queries. A query keeping
    /// its entire history needs neither temporary.
    pub fn try_select(
        &self,
        queries: &[f32],
        shape: &BlockSelectShape,
        kernels: &HostKernels,
    ) -> Result<PositionLists, ComputeError> {
        let (dim, heads, block) = (self.dim, shape.heads, shape.block);
        if dim != shape.dim
            || !self.matches_block(block)
            || !dim.checked_mul(shape.n).is_some_and(|keys| shape.valid_sizes(queries.len(), keys))
            || shape.start + shape.n > self.length
        {
            return Err(ComputeError::Invalid("invalid block selection".into()));
        }
        let width = Self::width(shape);
        let scale = 1.0 / (dim as f32).sqrt();
        let no_memory = |_| ComputeError::OutOfMemory("cannot allocate block selection".into());
        let mut positions = Vec::new();
        positions.try_reserve_exact(shape.n * width).map_err(no_memory)?;
        positions.resize(shape.n * width, -1);
        kernels.install(|| {
            positions.par_chunks_mut(width).enumerate().try_for_each_init(
                || (Vec::<usize>::new(), Vec::<f32>::new()),
                |(chosen, scores), (t, list)| -> Result<(), ComputeError> {
                    let p = shape.start + t;
                    let visible = (p + 1) / block;
                    if visible <= shape.top_blocks {
                        for (i, slot) in list[..=p].iter_mut().enumerate() {
                            *slot = i as i32;
                        }
                        return Ok(());
                    }
                    let q = &queries[t * heads * dim..(t + 1) * heads * dim];
                    let score = |b: usize| {
                        let key = &self.blocks[b * dim..(b + 1) * dim];
                        q.chunks_exact(dim).map(|h| kernels.dot().f32(h, key).max(0.0)).sum::<f32>() * scale
                    };
                    chosen.clear();
                    chosen.try_reserve(visible).map_err(no_memory)?;
                    chosen.extend(0..visible);
                    scores.clear();
                    scores.try_reserve(visible).map_err(no_memory)?;
                    if shape.n < kernels.threads() && visible.saturating_mul(q.len()) >= 65536 {
                        scores.resize(visible, 0.0);
                        scores.par_iter_mut().enumerate().for_each(|(i, v)| *v = score(i));
                    } else {
                        scores.extend((0..visible).map(score));
                    }
                    let better = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
                    chosen.select_nth_unstable_by(shape.top_blocks - 1, better);
                    chosen.truncate(shape.top_blocks);
                    chosen.sort_unstable();
                    let mut slot = 0;
                    for &b in chosen.iter() {
                        for pos in b * block..(b + 1) * block {
                            list[slot] = pos as i32;
                            slot += 1;
                        }
                    }
                    for pos in visible * block..=p {
                        list[slot] = pos as i32;
                        slot += 1;
                    }
                    Ok(())
                },
            )
        })?;
        Ok(PositionLists { width, positions })
    }

    pub(crate) fn update(
        &mut self,
        queries: &[f32],
        raw_keys: &[f32],
        shape: &BlockSelectShape,
        key_norm: &[f32],
        rope: &Rope,
        kernels: &HostKernels,
    ) -> Result<Option<PositionLists>, ComputeError> {
        if !shape.valid_sizes(queries.len(), raw_keys.len()) {
            return Err(ComputeError::Invalid("block selection sizes".into()));
        }
        let original = self.block;
        self.try_append(raw_keys, shape, key_norm, rope)?;
        if Self::keeps_everything(shape) {
            return Ok(None);
        }
        match self.try_select(queries, shape, kernels) {
            Ok(lists) => Ok(Some(lists)),
            Err(e) => {
                self.truncate(shape.start, shape.block);
                self.block = original;
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(start: usize, n: usize) -> BlockSelectShape {
        BlockSelectShape { start, n, dim: 4, heads: 2, block: 7, top_blocks: 3, eps: 1e-6 }
    }

    fn keys(n: usize, offset: usize) -> Vec<f32> {
        (0..4 * n).map(|i| ((i + offset) % 17) as f32 - 8.0).collect()
    }

    #[test]
    fn a_fork_recomputes_a_partial_block_across_page_boundaries() {
        let page = BlockIndexer::PAGE;
        let rope = Rope::new(4, 10000.0);
        let norm = [1.0, 0.5, 0.875, -1.0];
        let count = 2 * page + 21;
        let raw = keys(count, 0);
        let mut history = BlockIndexer::new(4);
        history.try_append(&raw, &shape(0, count), &norm, &rope).unwrap();
        let original = history.blocks.clone();
        let cpu = HostKernels::new(3);
        for start in [0, page - 1, page, page + 1, 2 * page - 2, 2 * page + 2] {
            let mut fork = history.try_clone().unwrap();
            fork.truncate(start, 7);
            let next = shape(start, 19);
            let added = keys(next.n, 5);
            let mut expected = BlockIndexer::new(4);
            let all = [&raw[..start * 4], added.as_slice()].concat();
            expected.try_append(&all, &shape(0, start + next.n), &norm, &rope).unwrap();
            fork.try_append(&added, &next, &norm, &rope).unwrap();
            assert_eq!(fork.blocks, expected.blocks);
            if start >= page {
                assert!(Arc::ptr_eq(&fork.raw[0], &history.raw[0]));
            }
            if start % page > 0 {
                assert!(!Arc::ptr_eq(&fork.raw[start / page], &history.raw[start / page]));
            }
            let q = keys(2 * next.n, 17);
            assert_eq!(fork.try_select(&q, &next, &cpu).unwrap(), expected.try_select(&q, &next, &cpu).unwrap());
            assert_eq!(history.blocks, original);
        }
    }

    #[test]
    fn a_failed_indexer_allocation_can_be_retried_after_a_fork() {
        let rope = Rope::new(4, 10000.0);
        let norm = [1.; 4];
        let first = shape(0, BlockIndexer::PAGE - 1);
        let next = shape(first.n, BlockIndexer::PAGE + 2);
        let mut old = BlockIndexer::new(4);
        old.try_append(&keys(first.n, 0), &first, &norm, &rope).unwrap();
        let mut reference = old.try_clone().unwrap();
        reference.try_append(&keys(next.n, 1), &next, &norm, &rope).unwrap();
        for fail in 0..3 {
            let mut fork = old.try_clone().unwrap();
            let mut calls = 0;
            let result = fork.append_with(&keys(next.n, 2), &next, &norm, &rope, |n, values| {
                if calls == fail {
                    return Err(ComputeError::Device("test allocation".into()));
                }
                calls += 1;
                crate::host::pages::page(n, values)
            });
            assert!(result.is_err());
            assert_eq!((fork.len(), fork.raw.len()), (first.n, 1));
            assert_eq!(fork.blocks, old.blocks);
            fork.try_append(&keys(next.n, 1), &next, &norm, &rope).unwrap();
            assert_eq!(fork.blocks, reference.blocks);
            assert_eq!(fork.raw, reference.raw);
        }
    }

    #[test]
    fn ties_choose_the_earliest_blocks_and_include_only_the_visible_tail() {
        let cpu = HostKernels::new(3);
        let mut cache = BlockIndexer::new(4);
        let s = shape(0, 89);
        let lists = cache
            .update(&vec![0.0; 8 * s.n], &keys(s.n, 0), &s, &[1.; 4], &Rope::new(4, 10000.), &cpu)
            .unwrap()
            .unwrap();
        for (t, list) in lists.positions.chunks_exact(lists.width).enumerate() {
            let full = (t + 1) / s.block;
            let expected =
                (0..full.min(s.top_blocks) * s.block).chain(full * s.block..=t).map(|p| p as i32).collect::<Vec<_>>();
            assert_eq!(&list[..expected.len()], expected);
            assert!(list[expected.len()..].iter().all(|&i| i == -1));
        }
        let invalid = BlockSelectShape { start: usize::MAX, ..s };
        assert!(cache.try_select(&[], &invalid, &cpu).is_err());
        assert!(cache.try_append(&[], &invalid, &[], &Rope::new(4, 10000.)).is_err());
        assert_eq!(cache.len(), s.n);
    }
}
