const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        layout: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn cblas_strsm(
        layout: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *mut f32,
        ldb: i32,
    );
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Transpose {
    Neither,
    Left,
    Right,
}

/// C = op(A) op(B) + beta C. All slices are contiguous in row-major order.
pub(super) fn product(a: &[f32], b: &[f32], c: &mut [f32], k: usize, transpose: Transpose, beta: f32) {
    let n = b.len() / k;
    assert_eq!((a.len() / k).checked_mul(n), Some(c.len()));
    strided(a, b, c, k, transpose, beta, n);
}

/// As product, writing only the first n columns of each output stride.
/// The caller may pass a subslice starting at a nonzero column.
fn strided(a: &[f32], b: &[f32], c: &mut [f32], k: usize, transpose: Transpose, beta: f32, stride: usize) {
    let (m, n) = (a.len() / k, b.len() / k);
    assert!(
        m > 0
            && n > 0
            && a.len() == m * k
            && b.len() == n * k
            && stride >= n
            && c.len() >= n
            && (c.len() - n) / stride >= m - 1
    );
    let [m, n, k, stride] = [m, n, k, stride].map(|d| i32::try_from(d).expect("bounded BLAS tile"));
    let ta = transpose == Transpose::Left;
    let tb = transpose == Transpose::Right;
    // SAFETY: all m*k and k*n input elements exist. The last output row
    // ends at (m-1)*stride + n, checked without overflow. C is exclusive
    // and Accelerate completes the operation synchronously.
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            if ta { TRANS } else { NO_TRANS },
            if tb { TRANS } else { NO_TRANS },
            m,
            n,
            k,
            1.0,
            a.as_ptr(),
            if ta { m } else { k },
            b.as_ptr(),
            if tb { k } else { n },
            beta,
            c.as_mut_ptr(),
            stride,
        );
    }
}

/// Solve a unit lower triangular system with n right-hand sides in place.
pub(super) fn solve(a: &[f32], b: &mut [f32], m: usize) {
    let n = b.len() / m;
    assert!(n > 0 && m.checked_mul(m) == Some(a.len()) && n * m == b.len());
    let [m, n] = [m, n].map(|d| i32::try_from(d).expect("bounded BLAS tile"));
    const LEFT: i32 = 141;
    const LOWER: i32 = 122;
    const UNIT: i32 = 132;
    // SAFETY: A is m x m, B is m x n and exclusive. Both remain live for this synchronous call.
    unsafe {
        cblas_strsm(ROW_MAJOR, LEFT, LOWER, NO_TRANS, UNIT, m, n, 1.0, a.as_ptr(), m, b.as_mut_ptr(), n);
    }
}

/// Decode a bounded panel of a weight matrix once for all prompt tokens.
/// Write it directly into the corresponding columns of the full result.
pub(super) fn project(kernels: &super::HostKernels, w: &super::Matrix, x: &[f32], n: usize, y: &mut [f32]) -> bool {
    use rayon::prelude::*;
    const VALUES: usize = 4 * 1024 * 1024;
    let (rows, cols) = (w.rows, w.columns);
    if kernels.is_exact()
        || kernels.threads() == 1
        || !(16..=8192).contains(&n)
        || !(128..=1 << 20).contains(&rows)
        || !(128..=32768).contains(&cols)
        || n * rows > i32::MAX as usize
    {
        return false;
    }
    assert_eq!(x.len(), n * cols);
    assert_eq!(y.len(), n * rows);
    if worker_panels(w, n) {
        return short_project(kernels, w, x, n, y);
    }
    if n < 128 {
        return false;
    }
    let tile = rows.min(VALUES / cols);
    let mut weights = Vec::new();
    if weights.try_reserve_exact(tile * cols).is_err() {
        return false;
    }
    weights.resize(tile * cols, 0.0);
    for first in (0..rows).step_by(tile) {
        let count = tile.min(rows - first);
        let decoded = &mut weights[..count * cols];
        kernels.install(|| {
            decoded.par_chunks_exact_mut(cols).enumerate().for_each(|(i, row)| w.decode_row(first + i, row))
        });
        strided(x, decoded, &mut y[first..], cols, Transpose::Right, 0.0, rows);
    }
    true
}

// Decode and consume each panel on the same worker. A worker reuses at
// most 2 MiB, even when a row is wider than a single 4096-value panel.
// No Rayon work is submitted while the panel is borrowed.
thread_local! {
    static PANEL: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn worker_panels(w: &super::Matrix, n: usize) -> bool {
    use ertlm_quant::GGMLType::{Q4_K, Q5_K, Q6_K, Q8_0};
    matches!(w.element_type, Q8_0 | Q4_K | Q5_K | Q6_K)
        && if w.columns <= 4096 { (16..=512).contains(&n) } else { (32..=256).contains(&n) }
}

fn short_project(kernels: &super::HostKernels, w: &super::Matrix, x: &[f32], n: usize, y: &mut [f32]) -> bool {
    use crate::host::kernels::SharedRows;
    use rayon::prelude::*;

    let (cols, rows) = (w.columns, w.rows);
    let k = cols.min(4096);
    let tile = match n {
        ..=64 => 64,
        65..=256 if cols <= 4096 => 96,
        65..=256 => 128,
        _ => 256,
    };
    let tile = tile.min((512 * 1024) / k).min(rows);
    let block = w.element_type.layout();
    let output = SharedRows::new(y);
    kernels.install(|| {
        (0..rows.div_ceil(tile))
            .into_par_iter()
            .try_for_each(|panel| {
                let first = panel * tile;
                let count = tile.min(rows - first);
                PANEL.with(|storage| {
                    let mut buffer = storage.try_borrow_mut().ok()?;
                    let len = count * k;
                    if buffer.len() < len {
                        let extra = len - buffer.len();
                        buffer.try_reserve_exact(extra).ok()?;
                        buffer.resize(len, 0.0);
                    }
                    for start in (0..cols).step_by(k) {
                        let width = k.min(cols - start);
                        let weights = &mut buffer[..count * width];
                        if width == cols {
                            for (i, row) in weights.chunks_exact_mut(cols).enumerate() {
                                w.decode_row(first + i, row);
                            }
                        } else {
                            // 4096 is a multiple of every supported block size.
                            let offset = start / block.elements * block.bytes;
                            let bytes = width / block.elements * block.bytes;
                            for (i, row) in weights.chunks_exact_mut(width).enumerate() {
                                let codes = &w.row(first + i)[offset..][..bytes];
                                w.element_type.dequantize(codes, row).ok()?;
                            }
                        }
                        let dst = output.column_ptr(first..first + count, rows, n);
                        // SAFETY: project bounded all dimensions and checked the
                        // full input and output lengths. start + width <= cols.
                        // Each of n rows reads width adjacent inputs, with stride
                        // cols. The transposed panel holds count * width values.
                        // Only this task writes these count columns in each row.
                        // Calls on the same panel are synchronous and accumulate
                        // only after the first product has overwritten its region.
                        unsafe {
                            cblas_sgemm(
                                ROW_MAJOR,
                                NO_TRANS,
                                TRANS,
                                n as i32,
                                count as i32,
                                width as i32,
                                1.0,
                                x.as_ptr().add(start),
                                cols as i32,
                                weights.as_ptr(),
                                width as i32,
                                if start == 0 { 0.0 } else { 1.0 },
                                dst,
                                rows as i32,
                            );
                        }
                    }
                    Some(())
                })
            })
            .is_some()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_panels_preserve_neighbours_and_handle_one_last_column() {
        let x = [1.0, 2.0, -1.0, 4.0, 0.5, 0.0];
        let mut y = [-42.0; 12];
        strided(&x, &[3.0, 1.0, 4.0, -3.0], &mut y[1..], 2, Transpose::Right, 0.0, 4);
        assert_eq!(y, [-42.0, 5.0, -2.0, -42.0, -42.0, 1.0, -16.0, -42.0, -42.0, 1.5, 2.0, -42.0]);
        strided(&x, &[2.0, 3.0], &mut y[3..], 2, Transpose::Right, 0.0, 4);
        assert_eq!(y, [-42.0, 5.0, -2.0, 8.0, -42.0, 1.0, -16.0, 10.0, -42.0, 1.5, 2.0, 1.0]);
    }

    #[test]
    #[should_panic]
    fn short_last_row_is_rejected_before_blas() {
        strided(&[1.0; 8], &[2.0; 4], &mut [3.0; 13], 2, Transpose::Right, 0.0, 4);
    }
}
