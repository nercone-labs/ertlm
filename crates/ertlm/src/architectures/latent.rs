//! What the attention of DeepSeek V4 and V4.1 has in common: one key/value head
//! over a window of recent positions and over compressed blocks of the whole
//! sequence.
//!
//! The keys are the values too. A block of `ratio` positions becomes one row,
//! `key[c] = sum_j softmax_j(score_j[c]) * kv_j[c]` over the block's positions, which
//! a token sees once the block is complete. Every head has a learnt score of
//! its own that belongs to no position (`sinks`).

use ertlm_compute::operands::{HeadLayout, HeadNorm, HeadRope};
use ertlm_compute::{Backend, PagedKV, Rope, Tensor, Weight};

use crate::errors::EngineError;

/// The keys of the recent positions of one layer.
pub(super) struct Window {
    pub rows: PagedKV,
    pub length: usize,
}

impl Window {
    pub fn new(b: &Backend, dim: usize) -> Result<Window, EngineError> {
        Ok(Window { rows: b.row_cache(dim)?, length: 0 })
    }

    pub fn fork(&self) -> Window {
        Window { rows: self.rows.fork(), length: self.length }
    }

    /// Append the keys of `n` positions, and forget those that no token from the
    /// first of them on sees any more.
    pub fn append(&mut self, b: &Backend, keys: &Tensor, n: usize, window: usize) -> Result<(), EngineError> {
        self.rows.forget((self.length + 1).saturating_sub(window));
        b.append_rows(&mut self.rows, keys, n)?;
        self.length += n;
        Ok(())
    }
}

/// `rows` rows of `width` values, each a head of its own.
pub(super) fn single_heads(rows: usize, width: usize) -> HeadLayout {
    HeadLayout { n: rows, heads: 1, row: width, stride: width, offset: 0, width }
}

/// Normalize compressed rows and rotate each to the first position of its block,
/// of which the first is `block`.
pub(super) fn finish_blocks(
    b: &Backend,
    rows: &mut Tensor,
    count: usize,
    (norm, eps): (&Tensor, f32),
    rope: &Rope,
    [block, ratio]: [usize; 2],
) -> Result<(), EngineError> {
    let layout = single_heads(count, rows.len() / count);
    let rope = HeadRope { step: ratio, ..HeadRope::from(rope, block * ratio) };
    Ok(b.heads(rows, layout, HeadNorm::Weighted(norm, eps), Some(rope))?)
}

/// The projection of the heads' outputs `out` (`n` rows): each group of heads
/// through a matrix of its own to `rank` values, and all of them to the hidden
/// size.
pub(super) fn project_groups(
    b: &Backend,
    out: &Tensor,
    n: usize,
    groups: &[Weight],
    rank: usize,
    (last, hidden): (&Weight, usize),
) -> Result<Tensor, EngineError> {
    let row = out.len() / n;
    let (count, width) = (groups.len(), row / groups.len());
    let mut low = b.output(n * count * rank)?;
    let mut part = b.output(n * width)?;
    let mut projected = b.output(n * rank)?;
    for (g, weight) in groups.iter().enumerate() {
        b.copy_columns(out, row, g * width, &mut part, width, 0, n, width)?;
        b.matmuls(&part, n, &mut [(weight, &mut projected)])?;
        b.copy_columns(&projected, rank, 0, &mut low, count * rank, g * rank, n, rank)?;
    }
    let mut y = b.output(n * hidden)?;
    b.matmuls(&low, n, &mut [(last, &mut y)])?;
    Ok(y)
}
