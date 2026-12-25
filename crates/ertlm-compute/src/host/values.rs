use super::ops::Ops;
use crate::error::ComputeError;

/// Values in the memory of the host, made without aborting when there is no
/// room for them.
pub struct HostValues;

impl HostValues {
    /// `len` zeros, or an error when there is no memory. Asking the allocator for zeroed
    /// memory lets it supply fresh pages without a separate serial fill.
    pub fn zeros(len: usize) -> Result<Vec<f32>, ComputeError> {
        use std::alloc::{Layout, alloc_zeroed};
        if len == 0 {
            return Ok(Vec::new());
        }
        let layout = Layout::array::<f32>(len)
            .map_err(|_| ComputeError::OutOfMemory(format!("CPU tensor of {len} values is too large")))?;
        // SAFETY: this layout is nonempty and checked against isize::MAX.
        let ptr = unsafe { alloc_zeroed(layout) }.cast::<f32>();
        if ptr.is_null() {
            return Err(ComputeError::OutOfMemory(format!("cannot allocate {len} CPU values")));
        }
        // SAFETY: a successful global allocation with exactly Vec<f32>'s
        // layout. Every element contains the valid representation of +0.0.
        // Ownership of the full allocation passes to the vector.
        Ok(unsafe { Vec::from_raw_parts(ptr, len, len) })
    }

    /// Reserve before copying large host buffers, including optional snapshots.
    pub fn copy<T: Clone>(src: &[T]) -> Result<Vec<T>, ComputeError> {
        let mut out = Vec::new();
        out.try_reserve_exact(src.len())
            .map_err(|_| ComputeError::OutOfMemory(format!("cannot copy {} host values", src.len())))?;
        out.extend_from_slice(src);
        Ok(out)
    }

    /// The first maximum of each row of raw logits (`None` without one).
    pub fn greedy_rows(logits: &[f32], width: usize, out: &mut [Option<u32>]) -> Result<(), ComputeError> {
        if width == 0 || width.checked_mul(out.len()) != Some(logits.len()) {
            return Err(ComputeError::Invalid("invalid greedy logit rows".into()));
        }
        for (id, row) in out.iter_mut().zip(logits.chunks_exact(width)) {
            *id = Ops::greedy(row);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_are_zero_and_impossible_sizes_are_rejected() {
        for len in [0, 1, 29, 1025, 65_537] {
            let mut values = HostValues::zeros(len).unwrap();
            assert_eq!(values.len(), len);
            assert!(values.iter().all(|v| v.to_bits() == 0));
            values.push(7.0);
            assert_eq!(values[len], 7.0);
        }
        for len in [usize::MAX, isize::MAX as usize / size_of::<f32>() + 1] {
            assert!(matches!(HostValues::zeros(len), Err(ComputeError::OutOfMemory(_))));
        }
    }
}
