use std::sync::Arc;

use crate::errors::EngineError;
use crate::{CPUKernels, Matrix};
use rayon::prelude::*;

/// Which positions need the vocabulary projection at the end of a pass.
pub(crate) enum LogitRows<'a> {
    Skip,
    Last,
    All,
    /// At the end of a greedy pass the sampler needs only the winning ids.
    Greedy(&'a mut [Option<u32>]),
}

impl LogitRows<'_> {
    pub(crate) fn count(&self, tokens: usize) -> usize {
        match self {
            Self::Skip => 0,
            Self::Last => 1,
            Self::All => tokens,
            Self::Greedy(ids) => ids.len(),
        }
    }

    pub(crate) fn finish<B: crate::backend::Backend>(
        self,
        backend: &B,
        logits: B::Tensor,
        vocabulary: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        if let Self::Greedy(ids) = self {
            backend.greedy(logits, vocabulary, ids)?;
            Ok(Vec::new())
        } else {
            logit_rows(backend.take_values(logits)?, vocabulary)
        }
    }
}

pub(crate) fn greedy_rows(logits: &[f32], width: usize, out: &mut [Option<u32>]) -> Result<(), EngineError> {
    if width == 0 || width.checked_mul(out.len()) != Some(logits.len()) {
        return Err(EngineError::Invalid("invalid greedy logit rows".into()));
    }
    for (id, row) in out.iter_mut().zip(logits.chunks_exact(width)) {
        *id = crate::sampler::Sampler::greedy_token(row);
    }
    Ok(())
}

/// A fallible, initialized host tensor. Asking the allocator for zeroed
/// memory lets it supply fresh pages without a separate serial fill.
pub(crate) fn try_zeros(len: usize) -> Result<Vec<f32>, EngineError> {
    use std::alloc::{Layout, alloc_zeroed};
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = Layout::array::<f32>(len)
        .map_err(|_| EngineError::Device(format!("CPU tensor of {len} values is too large")))?;
    // SAFETY: this layout is nonempty and checked against isize::MAX.
    let ptr = unsafe { alloc_zeroed(layout) }.cast::<f32>();
    if ptr.is_null() {
        return Err(EngineError::Device(format!("cannot allocate {len} CPU values")));
    }
    // SAFETY: a successful global allocation with exactly Vec<f32>'s
    // layout. Every element contains the valid representation of +0.0.
    // Ownership of the full allocation passes to the vector.
    Ok(unsafe { Vec::from_raw_parts(ptr, len, len) })
}

/// Reserve before copying large host buffers, including optional snapshots.
pub(crate) fn try_copy<T: Clone>(src: &[T]) -> Result<Vec<T>, EngineError> {
    let mut out = Vec::new();
    out.try_reserve_exact(src.len())
        .map_err(|_| EngineError::Device(format!("cannot copy {} host values", src.len())))?;
    out.extend_from_slice(src);
    Ok(out)
}

/// Check every id and the full range before decoding a row or changing
/// sequence state. This also covers direct callers of Sequence.
pub(crate) fn check_batch(
    tokens: &[u32],
    length: usize,
    capacity: usize,
    vocabulary: usize,
) -> Result<usize, EngineError> {
    if tokens.is_empty() {
        return Err(EngineError::Request("no tokens to run".into()));
    }
    let end =
        length.checked_add(tokens.len()).ok_or_else(|| EngineError::Request("sequence length overflow".into()))?;
    if end > capacity {
        return Err(EngineError::Request(format!("{end} tokens exceed the capacity of {capacity}")));
    }
    if let Some(id) = tokens.iter().find(|&&id| id as usize >= vocabulary) {
        return Err(EngineError::Request(format!("token {id} is outside the vocabulary")));
    }
    Ok(tokens.len())
}

/// Decode validated tokens directly into their residual rows. Multi-stream
/// models share the decode across copies of the same embedding.
pub(crate) fn embeddings(
    kernels: &CPUKernels,
    matrix: &Matrix,
    tokens: &[u32],
    streams: usize,
) -> Result<Vec<f32>, EngineError> {
    let h = matrix.columns;
    let width =
        h.checked_mul(streams).filter(|w| *w > 0).ok_or_else(|| EngineError::Invalid("embedding width".into()))?;
    let len = width.checked_mul(tokens.len()).ok_or_else(|| EngineError::Request("embedding size overflow".into()))?;
    let mut data = try_zeros(len)?;
    let decode = |(row, &token): (&mut [f32], &u32)| {
        let (first, others) = row.split_at_mut(h);
        matrix.decode_row(token as usize, first);
        for stream in others.chunks_exact_mut(h) {
            stream.copy_from_slice(first);
        }
    };
    if tokens.len() < 4 || kernels.threads() == 1 {
        data.chunks_exact_mut(width).zip(tokens).for_each(decode);
    } else {
        kernels.install(|| data.par_chunks_mut(width).zip(tokens).for_each(decode));
    }
    Ok(data)
}

/// A single output row is already contiguous and owned. Only batched
/// verification needs separate allocations for the sampler.
pub(crate) fn logit_rows(values: Vec<f32>, vocabulary: usize) -> Result<Vec<Vec<f32>>, EngineError> {
    if vocabulary == 0 || !values.len().is_multiple_of(vocabulary) {
        return Err(EngineError::Invalid("incomplete logit rows".into()));
    }
    if values.len() == vocabulary {
        return Ok(vec![values]);
    }
    let mut rows = Vec::new();
    rows.try_reserve_exact(values.len() / vocabulary)
        .map_err(|_| EngineError::Device("cannot allocate logit rows".into()))?;
    for row in values.chunks_exact(vocabulary) {
        rows.push(try_copy(row)?);
    }
    Ok(rows)
}

/// What a loaded model is, independent of its architecture.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    /// `general.architecture` of the file.
    pub architecture: String,
    /// `general.name`, if the file has one.
    pub name: Option<String>,
    /// The longest context the model was trained for.
    pub context_length: usize,
    pub vocabulary_size: usize,
    /// Bytes of tensor data in the model file.
    pub tensor_bytes: u64,
}

/// A model ready to run: the weights of one architecture.
///
/// Each conversation runs in a [`Sequence`] of its own, which holds that
/// conversation's caches; the model itself is shared and never changes.
pub trait Model: Send + Sync {
    fn info(&self) -> &ModelInfo;

    /// A new, empty sequence that can hold up to `capacity` tokens.
    fn new_sequence(self: Arc<Self>, capacity: usize) -> Result<Box<dyn Sequence>, EngineError>;
}

/// The state of one token sequence run through a [`Model`]: the attention
/// caches and recurrent states after the tokens given so far.
pub trait Sequence: Send {
    /// Tokens consumed so far.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The most tokens this sequence can hold.
    fn capacity(&self) -> usize;

    /// Consume `tokens` (appended after the ones given before) and return the
    /// logits that predict the token after the last of them.
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError>;

    /// As [`Sequence::forward`], returning just the greedy token without
    /// penalties. None means the final row has no usable logit.
    fn forward_greedy(&mut self, tokens: &[u32]) -> Result<Option<u32>, EngineError> {
        Ok(crate::sampler::Sampler::greedy_token(&self.forward(tokens)?))
    }

    /// Consume a nonfinal prompt chunk, keeping the same state as
    /// [`Sequence::forward`] but allowing the model to skip its output head.
    fn advance(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        self.forward(tokens).map(drop)
    }

    /// The prompt tokens to give the next [`Sequence::forward`] when the
    /// configuration leaves it to the model: `chunk` (the device's default),
    /// unless the model runs longer passes better where the device has the
    /// memory for them.
    fn pass_tokens(&self, chunk: usize) -> usize {
        chunk
    }

    /// Like [`Sequence::forward`], with the logits after each of `tokens`
    /// (to check several guessed tokens at once).
    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, EngineError>;

    /// Like [`Sequence::forward_all`], keeping what [`Sequence::rewind`] needs
    /// to return to any point inside `tokens`: guesses are checked this way
    /// without copying the sequence first. `None` (and nothing run) when this
    /// sequence cannot rewind; callers then copy it with [`Sequence::snapshot`].
    fn forward_tentative(&mut self, tokens: &[u32]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        let _ = tokens;
        Ok(None)
    }

    /// Greedy counterpart to [`Sequence::forward_tentative`]. The outer
    /// None declines the pass. An unusable row is marked individually,
    /// since a rejected draft can leave later predictions unused.
    fn forward_tentative_greedy(&mut self, tokens: &[u32]) -> Result<Option<Vec<Option<u32>>>, EngineError> {
        Ok(self
            .forward_tentative(tokens)?
            .map(|rows| rows.iter().map(|row| crate::sampler::Sampler::greedy_token(row)).collect()))
    }

    /// After [`Sequence::forward_tentative`], keep its first `kept` tokens
    /// (at least one) as if only they had been given, and forget the rest.
    fn rewind(&mut self, kept: usize) -> Result<(), EngineError> {
        let _ = kept;
        Err(EngineError::Invalid("this sequence cannot rewind".into()))
    }

    /// Guess up to `count` tokens that follow `next` (the token after the
    /// last one consumed) with the model's own prediction layers, greedily.
    /// Nothing changes in the sequence. A model without such layers guesses
    /// nothing.
    fn draft(&mut self, next: u32, count: usize) -> Result<Vec<u32>, EngineError> {
        let _ = (next, count);
        Ok(Vec::new())
    }

    /// Have the prediction layers follow the tokens from now on, so that
    /// [`Sequence::draft`] can guess; only for a sequence that consumed
    /// nothing yet (off by default, as following costs a layer per token).
    fn enable_drafts(&mut self, on: bool) {
        let _ = on;
    }

    /// An independent copy of this sequence's state: a checkpoint to continue
    /// from later. Running either changes nothing in the other. A sequence
    /// that failed part-way cannot be copied.
    fn snapshot(&self) -> Result<Box<dyn Sequence>, EngineError>;
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    #[test]
    fn host_tensors_are_zeroed_and_reject_impossible_sizes() {
        for len in [0, 1, 29, 1025, 65_537] {
            let mut values = try_zeros(len).unwrap();
            assert_eq!(values.len(), len);
            assert!(values.iter().all(|v| v.to_bits() == 0));
            values.push(7.0);
            assert_eq!(values[len], 7.0);
        }
        for len in [usize::MAX, isize::MAX as usize / size_of::<f32>() + 1] {
            assert!(matches!(try_zeros(len), Err(EngineError::Device(_))));
        }
    }

    #[test]
    fn validate_whole_batch_before_embedding() {
        assert!(check_batch(&[], 0, 8, 9).is_err());
        assert!(check_batch(&[1, 2, 9], 0, 8, 9).is_err());
        assert!(check_batch(&[1, 2], 7, 8, 9).is_err());
        assert!(check_batch(&[1], usize::MAX, usize::MAX, 9).is_err());
        assert_eq!(check_batch(&[0, 8], 6, 8, 9).unwrap(), 2);
    }

    #[test]
    fn logit_rows_require_a_whole_number_of_rows() {
        assert!(logit_rows(vec![], 0).is_err());
        assert!(logit_rows(vec![0.0; 5], 2).is_err());
        let values = vec![1.0, 2.0];
        let original = values.as_ptr();
        let rows = logit_rows(values, 2).unwrap();
        assert_eq!(rows[0].as_ptr(), original);
        assert_eq!(logit_rows(vec![1.0, 2.0, 3.0, 4.0], 2).unwrap(), [[1.0, 2.0], [3.0, 4.0]]);
    }
}
