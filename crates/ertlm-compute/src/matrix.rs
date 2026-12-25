use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use ertlm_gguf::{GGUFSplit, GGUFTensor};
use ertlm_quant::GGMLType;

use crate::error::ComputeError;

/// A two-dimensional tensor kept in the model file (memory-mapped, never
/// copied): `rows` rows of `columns` elements of `element_type`.
///
/// In GGUF a weight of a linear layer `y = W x` has its rows as outputs, so
/// `columns` is the input size and `rows` the output size.
#[derive(Clone)]
pub struct Matrix {
    split: Arc<GGUFSplit>,
    file: usize,
    range: Range<usize>,
    pub name: String,
    pub element_type: GGMLType,
    pub rows: usize,
    pub columns: usize,
    pub row_bytes: usize,
    /// Keep the element type of the file wherever the matrix is placed: for a
    /// projection whose precision matters more than its memory.
    pub preserve_type: bool,
}

impl Matrix {
    /// `tensor`, which belongs to a file of `split`, as `rows` rows of
    /// `columns` elements.
    pub fn new(
        split: &Arc<GGUFSplit>,
        tensor: GGUFTensor<'_>,
        columns: usize,
        rows: usize,
    ) -> Result<Matrix, ComputeError> {
        let (name, element_type) = (&tensor.info.name, tensor.info.element_type);
        if element_type.is_integer() {
            return Err(ComputeError::Unsupported(format!("{name} has integer type {}", element_type.name())));
        }
        // A GGUF tensor may be empty; no weight of a model is.
        if columns == 0 || rows == 0 {
            return Err(ComputeError::Invalid(format!("{name} is empty ([{columns}, {rows}])")));
        }
        let data: &[u8] = tensor.data();
        let row_bytes: usize = tensor.info.row_bytes() as usize;
        let layout = element_type.layout();
        if !columns.is_multiple_of(layout.elements)
            || columns / layout.elements * layout.bytes != row_bytes
            || row_bytes.checked_mul(rows) != Some(data.len())
        {
            return Err(ComputeError::Invalid(format!("{name} does not hold {rows} rows of {columns} elements")));
        }
        let file: usize = split
            .files()
            .iter()
            .position(|file| std::ptr::eq(file, tensor.file))
            .ok_or_else(|| ComputeError::Invalid(format!("{name} is of another model file")))?;
        let start: usize = data.as_ptr() as usize - tensor.file.bytes().as_ptr() as usize;
        Ok(Matrix {
            split: Arc::clone(split),
            file,
            preserve_type: false,
            range: start..start + data.len(),
            name: name.clone(),
            element_type,
            rows,
            columns,
            row_bytes,
        })
    }

    /// The bytes of the whole matrix.
    pub fn bytes(&self) -> &[u8] {
        &self.split.files()[self.file].bytes()[self.range.clone()]
    }

    /// The whole mapping of the file the matrix is in, and the matrix's
    /// bytes in it (for what handles the memory itself: pinning it for a
    /// GPU, or telling whether matrices lie one after another).
    pub fn mapped_range(&self) -> (&[u8], Range<usize>) {
        (self.split.files()[self.file].bytes(), self.range.clone())
    }

    /// What keeps the file mapped, for a GPU to hold while it reads the
    /// matrix in place.
    pub fn owner(&self) -> Arc<dyn Any + Send + Sync> {
        Arc::clone(&self.split) as Arc<dyn Any + Send + Sync>
    }

    /// The bytes of row `i`.
    pub fn row(&self, i: usize) -> &[u8] {
        &self.bytes()[i * self.row_bytes..(i + 1) * self.row_bytes]
    }

    /// Row `i` decoded to `f32`.
    pub fn decode_row(&self, i: usize, out: &mut [f32]) {
        // The row length was checked when the matrix was made, so this cannot fail.
        self.element_type.dequantize(self.row(i), out).expect("row length checked at load");
    }

    /// The rows `range` viewed as a matrix of their own (for merged tensors).
    pub fn rows_view(&self, range: Range<usize>) -> Matrix {
        assert!(range.end <= self.rows && range.start <= range.end);
        let start: usize = self.range.start + range.start * self.row_bytes;
        Matrix {
            split: Arc::clone(&self.split),
            file: self.file,
            range: start..start + range.len() * self.row_bytes,
            name: format!("{}[{}..{}]", self.name, range.start, range.end),
            element_type: self.element_type,
            rows: range.len(),
            columns: self.columns,
            row_bytes: self.row_bytes,
            preserve_type: self.preserve_type,
        }
    }

    /// The memory of `matrices` as one slice, if each begins where the one
    /// before ends, in the same mapping.
    pub fn contiguous<'a>(mut matrices: impl Iterator<Item = &'a Matrix>) -> Option<&'a [u8]> {
        let (map, first) = matrices.next()?.mapped_range();
        let mut end = first.end;
        for matrix in matrices {
            let (other, range) = matrix.mapped_range();
            if !std::ptr::eq(other, map) || range.start != end {
                return None;
            }
            end = range.end;
        }
        (end > first.start).then(|| &map[first.start..end])
    }
}
