//! Shared copy-on-write storage for CPU key/value and indexer histories.
//! The owner commits the visible row count only after all columns succeed.
//! A failed append can therefore leave bytes only beyond the visible prefix.

use std::sync::Arc;

use crate::error::ComputeError;

pub(crate) fn page<T: Copy>(capacity: usize, prefix: &[T]) -> Result<Arc<Vec<T>>, ComputeError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ComputeError::OutOfMemory("cannot allocate CPU cache page".into()))?;
    values.extend_from_slice(prefix);
    Ok(Arc::new(values))
}

/// The table must be reserved up to the last page. `offset` counts visible
/// elements of the final partial page, or zero at a page boundary.
pub(crate) fn append<T: Copy + Default, S>(
    pages: &mut Vec<Arc<Vec<T>>>,
    capacity: usize,
    mut offset: usize,
    mut src: &[S],
    mut allocate: impl FnMut(usize, &[T]) -> Result<Arc<Vec<T>>, ComputeError>,
    convert: impl Fn(&mut [T], &[S]),
) -> Result<(), ComputeError> {
    debug_assert!(capacity > 0 && offset < capacity);
    while !src.is_empty() {
        if offset == 0 {
            debug_assert!(pages.len() < pages.capacity());
            pages.push(allocate(capacity, &[])?);
        }
        let page = pages.last_mut().expect("nonempty page table");
        let data = match Arc::get_mut(page) {
            Some(data) => data,
            None => {
                *page = allocate(capacity, &page[..offset])?;
                Arc::get_mut(page).expect("private cache page")
            }
        };
        let count = src.len().min(capacity - offset);
        debug_assert!(data.capacity() >= capacity);
        data.resize(offset + count, T::default());
        convert(&mut data[offset..], &src[..count]);
        src = &src[count..];
        offset = 0;
    }
    Ok(())
}
