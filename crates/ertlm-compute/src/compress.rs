use ertlm_device::Compression;

use crate::backend::{Backend, Tensor};
use crate::error::ComputeError;

/// Rows that wait for the rest of their block to be compressed (see
/// [`Backend::compress`]).
///
/// Where blocks overlap, those of the last complete block are held too.
pub struct Compressor {
    shape: Compression,
    /// Rows seen so far.
    length: usize,
    values: Option<Tensor>,
    scores: Option<Tensor>,
}

impl Compressor {
    /// Before the first row.
    pub fn new(shape: Compression) -> Compressor {
        Compressor { shape, length: 0, values: None, scores: None }
    }

    /// Rows held after `length` in all.
    fn held(&self, length: usize) -> usize {
        length % self.shape.ratio + if self.shape.overlaps { self.shape.ratio } else { 0 }
    }
}

impl Backend {
    pub fn copy_compressor(&self, state: &Compressor) -> Result<Compressor, ComputeError> {
        let copy = |t: &Option<Tensor>| t.as_ref().map(|t| self.slice(t, 0, t.len)).transpose();
        Ok(Compressor {
            shape: state.shape,
            length: state.length,
            values: copy(&state.values)?,
            scores: copy(&state.scores)?,
        })
    }

    /// Give `state` the next `n` rows of `values`, with their `scores` (0
    /// without them), and compress the blocks they complete, one row each: every
    /// value is the mean of its column's, weighted by the softmax of the scores.
    /// `bias` is added to the scores of the rows of each block. Returns the
    /// compressed rows and their number, if there are any.
    pub fn compress(
        &self,
        state: &mut Compressor,
        values: &Tensor,
        scores: Option<&Tensor>,
        bias: Option<&Tensor>,
        n: usize,
    ) -> Result<Option<(Tensor, usize)>, ComputeError> {
        let (shape, width) = (state.shape, state.shape.width());
        let before = state.held(state.length);
        let end = state.length + n;
        let (rows, blocks) = (before + n, end / shape.ratio - state.length / shape.ratio);
        // What was held, and then the new rows.
        let joined = |held: Option<&Tensor>, new: &Tensor, first: f32| -> Result<Tensor, ComputeError> {
            Backend::check(new.len == n * width, "compressor input size")?;
            let mut all = self.output(rows * width)?;
            match held {
                Some(held) => all.buffer.copy_f32(0, &held.buffer, 0, before * width)?,
                // Before the first block there is nothing to take part.
                None if before > 0 => all.buffer.write_f32_at(0, &vec![first; before * width])?,
                None => {}
            }
            all.buffer.copy_f32(before * width, &new.buffer, 0, n * width)?;
            Ok(all)
        };
        let of_none;
        let scores = match scores {
            Some(scores) => scores,
            None => {
                of_none = self.zeros(n * width)?;
                &of_none
            }
        };
        let values = joined(state.values.as_ref(), values, 0.0)?;
        let scores = joined(state.scores.as_ref(), scores, f32::NEG_INFINITY)?;
        let compressed = if blocks == 0 {
            None
        } else {
            let mut out = self.output(blocks * shape.dim)?;
            let bias = bias.map(|bias| &bias.buffer);
            self.device.compress(shape, blocks, &values.buffer, Some(&scores.buffer), bias, &mut out.buffer)?;
            Some((out, blocks))
        };
        let after = state.held(end);
        let rest = |all: &Tensor| -> Result<Option<Tensor>, ComputeError> {
            if after == 0 { Ok(None) } else { self.slice(all, (rows - after) * width, after * width).map(Some) }
        };
        (state.values, state.scores, state.length) = (rest(&values)?, rest(&scores)?, end);
        Ok(compressed)
    }
}
