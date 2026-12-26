//! Neighbouring rows compressed to one (DeepSeek's compressed attention).

use mibri::kernel::Expr;
use mibri::prelude::*;

use crate::device::Device;
use crate::error::{DeviceError, Size};
use crate::memory::DeviceBuffer;

/// How [`Device::compress`] divides rows into blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Compression {
    /// Rows of a block.
    pub ratio: usize,
    /// Values of a compressed row.
    pub dim: usize,
    /// Whether a block also takes the rows of the one before. Rows then hold
    /// `2 * dim` values: those for the block after theirs, and those for their own.
    pub overlaps: bool,
}

impl Compression {
    /// Values of a row.
    pub fn width(&self) -> usize {
        if self.overlaps { 2 * self.dim } else { self.dim }
    }

    /// Rows that `blocks` blocks take.
    pub fn rows(&self, blocks: usize) -> usize {
        (blocks + usize::from(self.overlaps)) * self.ratio
    }
}

/// `out[b, c] = sum_j softmax_j(scores[j, c] + bias[j, c]) * values[j, c]` over
/// the rows `j` of block `b`.
#[kernel]
fn compress_rows(
    values: &[f32],
    scores: &[f32],
    bias: &[f32],
    dim: u32,
    ratio: u32,
    out: &mut [f32],
    #[constant] overlaps: bool,
    #[constant] scored: bool,
    #[constant] biased: bool,
) {
    let (column, block) = (Global::id().x, Global::id().y);
    let (line, rows) = if overlaps { (dim * 2, ratio * 2) } else { (dim, ratio) };
    let place = |j: Expr<u32>| if overlaps && j >= ratio { dim + column } else { column };
    let score = |j: Expr<u32>| {
        let own = if scored { scores[(block * ratio + j) * line + place(j)] } else { 0.0f32.constant() };
        if biased { own + bias[j % ratio * line + place(j)] } else { own }
    };
    let mut most = f32::NEG_INFINITY.constant();
    for j in 0..rows {
        most = most.max(score(j));
    }
    let mut total = 0.0f32;
    let mut sum = 0.0f32;
    for j in 0..rows {
        let weight = (score(j) - most).exp();
        total += weight;
        sum += weight * values[(block * ratio + j) * line + place(j)];
    }
    out[block * dim + column] = sum / total;
}

impl Device {
    /// Compress `blocks` blocks of rows into a row each: every value is the mean
    /// of those of its column, weighted by the softmax of their scores. With
    /// `shape.overlaps` the first rows are those of the block before the first.
    /// `bias` is added to the scores of each block's rows: `ratio` rows as wide.
    /// Without `scores` they are 0.
    pub fn compress(
        &self,
        shape: Compression,
        blocks: usize,
        values: &DeviceBuffer,
        scores: Option<&DeviceBuffer>,
        bias: Option<&DeviceBuffer>,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        const WHAT: &str = "compress";
        if [shape.dim, shape.ratio, blocks].iter().any(|size| *size > 1 << 28) {
            return Err(DeviceError::argument("compress: sizes"));
        }
        let (width, rows) = (shape.width(), shape.rows(blocks));
        let given = Size::product(&[rows, width], WHAT)?;
        let results = Size::product(&[blocks, shape.dim], WHAT)?;
        if results == 0 || shape.ratio == 0 {
            return Err(DeviceError::argument("compress: sizes"));
        }
        self.check_f32(values, given, "compressed values")?;
        self.check_f32(out, results, "compressed rows")?;
        Size::index(given, WHAT)?;
        if let Some(scores) = scores {
            self.check_f32(scores, given, "compression scores")?;
        }
        if let Some(bias) = bias {
            self.check_f32(bias, shape.ratio * width, "compression bias")?;
        }
        let unused = self.unused()?;
        let of_scores = scores.map(|scores| scores.typed::<f32>(given)).transpose()?;
        let of_bias = bias.map(|bias| bias.typed::<f32>(shape.ratio * width)).transpose()?;
        let (dim, count) = (Size::index(shape.dim, WHAT)?, Size::index(blocks, WHAT)?);
        let kernel = compress_rows(
            &values.typed(given)?,
            of_scores.as_ref().unwrap_or(&unused),
            of_bias.as_ref().unwrap_or(&unused),
            dim,
            Size::index(shape.ratio, WHAT)?,
            &out.typed(results)?,
            shape.overlaps,
            scores.is_some(),
            bias.is_some(),
        );
        self.run(kernel, [dim, count].into())
    }
}
