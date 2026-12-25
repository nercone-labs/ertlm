//! Batched CPU projections. A prompt tile stays in full precision while
//! one panel of the weight matrix is decoded into a worker-local buffer.

use std::arch::x86_64::*;

use ertlm_quant::GGMLType;
use rayon::prelude::*;

use super::{HostKernels, MatmulInput, Matrix, SharedRows};
use crate::host::values::HostValues;

const M: usize = 6;
const R: usize = 16;
const K: usize = 256;

// Interleave M tokens at each inner index. The destination is initialized
// to zero so the last partial tile can use the same vector loop.
fn interleave(dst: &mut [f32], src: &[f32], cols: usize) {
    for (t, row) in src.chunks_exact(cols).enumerate() {
        for (j, v) in row.iter().enumerate() {
            dst[j * M + t] = *v;
        }
    }
}

fn pack(x: &[f32], n: usize, cols: usize) -> Option<Vec<f32>> {
    let padded = n.next_multiple_of(M);
    let size = padded * cols;
    let mut tiles = HostValues::zeros(size).ok()?;
    // K-major order, one contiguous run of all token tiles per panel.
    tiles.par_chunks_exact_mut(padded * K).enumerate().for_each(|(panel, dst)| {
        for (tile, tokens) in dst.as_chunks_mut::<{ M * K }>().0.iter_mut().zip(x.chunks(M * cols)) {
            for (t, row) in tokens.chunks_exact(cols).enumerate() {
                for (j, value) in row[panel * K..][..K].iter().enumerate() {
                    tile[j * M + t] = *value;
                }
            }
        }
    });
    Some(tiles)
}

// Transpose eight registers as an 8 by 8 array of words. The
// first two exchanges stay within the 128-bit lanes.
#[target_feature(enable = "avx2")]
fn transpose_registers(rows: [__m256; 8]) -> [__m256; 8] {
    let mut pairs = [_mm256_setzero_ps(); 8];
    for i in (0..8).step_by(2) {
        pairs[i] = _mm256_unpacklo_ps(rows[i], rows[i + 1]);
        pairs[i + 1] = _mm256_unpackhi_ps(rows[i], rows[i + 1]);
    }
    let mut quads = [_mm256_setzero_ps(); 8];
    for i in [0, 4] {
        quads[i] = _mm256_shuffle_ps(pairs[i], pairs[i + 2], 0x44);
        quads[i + 1] = _mm256_shuffle_ps(pairs[i], pairs[i + 2], 0xee);
        quads[i + 2] = _mm256_shuffle_ps(pairs[i + 1], pairs[i + 3], 0x44);
        quads[i + 3] = _mm256_shuffle_ps(pairs[i + 1], pairs[i + 3], 0xee);
    }
    let mut out = [_mm256_setzero_ps(); 8];
    for i in 0..4 {
        out[i] = _mm256_permute2f128_ps(quads[i], quads[i + 4], 0x20);
        out[i + 4] = _mm256_permute2f128_ps(quads[i], quads[i + 4], 0x31);
    }
    out
}

// Transpose eight packed rows while the weights are still bytes. A
// register then holds four columns of codes for eight different rows.
// Decoding those words gives the column-major tiles used by product.
#[target_feature(enable = "avx2")]
fn words<const B: usize>(rows: [&[u8; B]; 8], offset: usize) -> [__m256i; 8] {
    assert!(offset.checked_add(32).is_some_and(|end| end <= B));
    // SAFETY: each row contains all 32 bytes. Treating a vector of
    // those bits as floats for the transpose does no arithmetic.
    let packed = rows.map(|b| unsafe { _mm256_loadu_ps(b.as_ptr().add(offset).cast()) });
    transpose_registers(packed).map(|v| _mm256_castps_si256(v))
}

#[target_feature(enable = "avx2,f16c")]
fn scales<const B: usize>(rows: [&[u8; B]; 8], at: usize) -> __m256 {
    let bits = rows.map(|b| u16::from_le_bytes([b[at], b[at + 1]]));
    // SAFETY: the eight half values occupy exactly 16 bytes.
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(bits.as_ptr().cast())) }
}

#[target_feature(enable = "avx2")]
fn store_row(dst: &mut [f32; R], start: usize, value: __m256) {
    assert!(start <= R - 8);
    // SAFETY: the destination has eight writable elements from start.
    unsafe {
        _mm256_storeu_ps(dst.as_mut_ptr().add(start), value);
    }
}

#[target_feature(enable = "avx2,f16c")]
fn pack_q8(m: &Matrix, first: usize, panel: usize, weights: &mut [[f32; R]; K]) {
    const BLOCKS: usize = K / 32;
    for start in (0..R).step_by(8) {
        let blocks: [&[[u8; 34]; BLOCKS]; 8] =
            std::array::from_fn(|r| &m.row(first + start + r).as_chunks::<34>().0.as_chunks::<BLOCKS>().0[panel]);
        for b in 0..BLOCKS {
            let rows = blocks.map(|row| &row[b]);
            let d = scales(rows, 0);
            for (j, mut v) in words(rows, 2).into_iter().enumerate() {
                for lane in 0..4 {
                    let signed = _mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(v));
                    let z = _mm256_mul_ps(d, _mm256_cvtepi32_ps(signed));
                    store_row(&mut weights[b * 32 + j * 4 + lane], start, z);
                    v = _mm256_srli_epi32::<8>(v);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
fn pack_k45<const B: usize>(m: &Matrix, first: usize, panel: usize, weights: &mut [[f32; R]; K]) {
    const { assert!(B == 144 || B == 176) };
    // Two groups of 32 share one set of nibble bytes. Q5_K adds
    // the corresponding bit from the separate plane at offset 16.
    for start in (0..R).step_by(8) {
        let rows: [&[u8; B]; 8] = std::array::from_fn(|r| &m.row(first + start + r).as_chunks::<B>().0[panel]);
        let d = scales(rows, 0);
        let min = scales(rows, 2);
        let high = if B == 176 { words(rows, 16) } else { [_mm256_setzero_si256(); 8] };
        for pair in 0..4 {
            let packed = words(rows, B - 128 + pair * 32);
            for side in 0..2 {
                let group = pair * 2 + side;
                let scale = rows.map(|b| ertlm_quant::Scalars::scale_min_k4(group, &b[4..16]));
                let factors = scale.map(|(s, _)| s as f32);
                let mins = scale.map(|(_, s)| s as f32);
                // SAFETY: both arrays have eight initialized floats.
                let (a, b) = unsafe {
                    (
                        _mm256_mul_ps(d, _mm256_loadu_ps(factors.as_ptr())),
                        _mm256_mul_ps(min, _mm256_loadu_ps(mins.as_ptr())),
                    )
                };
                for j in 0..8 {
                    let mut v = if side == 0 { packed[j] } else { _mm256_srli_epi32::<4>(packed[j]) };
                    if B == 176 {
                        let h = _mm256_srl_epi32(high[j], _mm_cvtsi32_si128(group as i32));
                        let extra = _mm256_slli_epi32::<4>(_mm256_and_si256(h, _mm256_set1_epi32(0x01010101)));
                        v = _mm256_or_si256(_mm256_and_si256(v, _mm256_set1_epi32(0x0f0f0f0f)), extra);
                    }
                    for lane in 0..4 {
                        let q = _mm256_and_si256(v, _mm256_set1_epi32(if B == 176 { 31 } else { 15 }));
                        // The half scale, 6-bit factor and 5-bit code
                        // have an exact product before subtraction.
                        let z = _mm256_fmsub_ps(_mm256_cvtepi32_ps(q), a, b);
                        store_row(&mut weights[group * 32 + j * 4 + lane], start, z);
                        v = _mm256_srli_epi32::<8>(v);
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,f16c")]
fn pack_k6(m: &Matrix, first: usize, panel: usize, weights: &mut [[f32; R]; K]) {
    for start in (0..R).step_by(8) {
        let rows: [&[u8; 210]; 8] = std::array::from_fn(|r| &m.row(first + start + r).as_chunks::<210>().0[panel]);
        let d = scales(rows, 208);
        for half in 0..2 {
            // Each high byte holds four pairs of bits. A signed scale
            // applies to 16 values, half a group at a time.
            let high = words(rows, 128 + half * 32);
            for side in 0..2 {
                let low = words(rows, half * 64 + side * 32);
                for plane in 0..2 {
                    let group = side + 2 * plane;
                    for segment in 0..2 {
                        let s = half * 8 + group * 2 + segment;
                        let factors = rows.map(|b| b[192 + s] as i8 as f32);
                        // SAFETY: the scale vector spans all eight rows.
                        let a = unsafe { _mm256_mul_ps(d, _mm256_loadu_ps(factors.as_ptr())) };
                        for j in segment * 4..segment * 4 + 4 {
                            let lo = if plane == 0 { low[j] } else { _mm256_srli_epi32::<4>(low[j]) };
                            let hi = _mm256_srl_epi32(high[j], _mm_cvtsi32_si128(2 * group as i32));
                            let lo = _mm256_and_si256(lo, _mm256_set1_epi32(0x0f0f0f0f));
                            let hi = _mm256_slli_epi32::<4>(_mm256_and_si256(hi, _mm256_set1_epi32(0x03030303)));
                            let mut v = _mm256_or_si256(lo, hi);
                            for lane in 0..4 {
                                let q =
                                    _mm256_sub_epi32(_mm256_and_si256(v, _mm256_set1_epi32(63)), _mm256_set1_epi32(32));
                                let z = _mm256_mul_ps(a, _mm256_cvtepi32_ps(q));
                                store_row(&mut weights[half * 128 + group * 32 + j * 4 + lane], start, z);
                                v = _mm256_srli_epi32::<8>(v);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
fn pack_weights(m: &Matrix, first: usize, panel: usize, weights: &mut [f32]) {
    let weights: &mut [[f32; R]; K] = weights.as_chunks_mut::<R>().0.try_into().unwrap();
    match m.element_type {
        GGMLType::Q4_K => pack_k45::<144>(m, first, panel, weights),
        GGMLType::Q5_K => pack_k45::<176>(m, first, panel, weights),
        GGMLType::Q6_K => pack_k6(m, first, panel, weights),
        GGMLType::Q8_0 => pack_q8(m, first, panel, weights),
        _ => unreachable!("only eligible GGUF blocks are packed"),
    }
}

pub(super) fn eligible(kernels: &HostKernels, m: &Matrix, n: usize) -> bool {
    // Keep decode and every short verification window on the same dots.
    (super::SHORT_TOKENS + 1..=1024).contains(&n)
        && (K..=32768).contains(&m.columns)
        && m.columns.is_multiple_of(K)
        && m.rows >= 256
        && m.rows.is_multiple_of(R)
        && !kernels.exact
        && kernels.integer.features().avx2_fma
        && matches!(m.element_type, GGMLType::Q8_0 | GGMLType::Q4_K | GGMLType::Q5_K | GGMLType::Q6_K)
}

pub(super) fn project(kernels: &HostKernels, m: &Matrix, input: &MatmulInput<'_>, out: &mut [f32]) -> bool {
    let (cols, rows, n) = (m.columns, m.rows, input.n);
    if !eligible(kernels, m, n) {
        return false;
    }
    assert_eq!(input.columns, cols);
    assert_eq!(input.x.len(), n * cols);
    assert_eq!(rows.checked_mul(n), Some(out.len()));
    let output = &SharedRows::new(out);
    kernels.install(|| {
        // Packing can run nested Rayon jobs. Never hold a OnceLock
        // initializer while helping other jobs using this same input.
        if input.packed.get().is_none() {
            let Some(packed) = pack(input.x, n, cols) else { return false };
            let _ = input.packed.set(packed);
        }
        let x = input.packed.get().expect("packed input installed");
        assert_eq!(x.len(), n.next_multiple_of(M) * cols);
        // Two neighboring blocks share cache lines of the result and
        // revisit the same packed activation panel immediately. Leave
        // the scheduler free to distribute the last uneven blocks.
        const GROUP: usize = 2;
        let count = rows / R;
        let size = K * R;
        (0..count.div_ceil(GROUP))
            .into_par_iter()
            .try_for_each_init(
                || {
                    let mut scratch = Vec::new();
                    scratch.try_reserve_exact(size).ok()?;
                    scratch.resize(size, 0.0);
                    Some(scratch)
                },
                |scratch, i| {
                    let w = scratch.as_mut()?;
                    let begin = i * GROUP;
                    for (panel, activations) in x.chunks_exact(n.next_multiple_of(M) * K).enumerate() {
                        for block in begin..count.min(begin + GROUP) {
                            let first = block * R;
                            // SAFETY: AVX2, FMA and F16C were checked above. The
                            // complete R-row block belongs to this task for every
                            // panel. Activation tiles are padded to M tokens.
                            unsafe {
                                pack_weights(m, first, panel, w);
                                product(activations, w, output.pointer.add(first), K, n, rows, panel != 0);
                            }
                        }
                    }
                    Some(())
                },
            )
            .is_some()
    })
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Transpose {
    Right,
    Neither,
}

pub(crate) fn attention(a: &[f32], b: &[f32], y: &mut [f32], k: usize, op: Transpose, beta: f32) {
    assert!(k > 0);
    let (m, n) = (a.len() / k, b.len() / k);
    assert!(m > 0 && n > 0 && m <= 1024 && n <= 512 && k <= 512);
    assert!(a.len() == m * k && b.len() == n * k && y.len() == m * n && matches!(beta, 0.0 | 1.0));
    assert!(ertlm_quant::CPUFeatures::detect().avx2_fma);
    let mut x = vec![0.0; m.next_multiple_of(M) * k];
    for (dst, src) in x.chunks_exact_mut(M * k).zip(a.chunks(M * k)) {
        interleave(dst, src, k);
    }
    let mut weights = vec![0.0; k * R];
    let mut tail = Vec::new();
    for first in (0..n).step_by(R) {
        let count = R.min(n - first);
        if op == Transpose::Right {
            for r in 0..count {
                let row = &b[(first + r) * k..][..k];
                for j in 0..k {
                    weights[j * R + r] = row[j];
                }
            }
        } else {
            for (row, src) in weights.as_chunks_mut::<R>().0.iter_mut().zip(b.chunks_exact(n)) {
                row[..count].copy_from_slice(&src[first..][..count]);
            }
        }
        if count == R {
            // SAFETY: packed operands, m complete rows have R writable columns.
            unsafe { product(&x, &weights, y[first..].as_mut_ptr(), k, m, n, beta != 0.0) };
        } else {
            tail.resize(m * R, 0.0);
            if beta != 0.0 {
                for (dst, src) in tail.as_chunks_mut::<R>().0.iter_mut().zip(y.chunks_exact(n)) {
                    dst[..count].copy_from_slice(&src[first..]);
                }
            }
            // SAFETY: the final short tile goes into a full-width temporary.
            unsafe { product(&x, &weights, tail.as_mut_ptr(), k, m, R, beta != 0.0) };
            for (dst, src) in y.chunks_exact_mut(n).zip(tail.as_chunks::<R>().0.iter()) {
                dst[first..].copy_from_slice(&src[..count]);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn product(x: &[f32], w: &[f32], y: *mut f32, cols: usize, n: usize, stride: usize, add: bool) {
    for (tile, a) in x.chunks_exact(M * cols).enumerate() {
        let mut acc = [[_mm256_setzero_ps(); 2]; M];
        // SAFETY: every step loads one M by R outer product. Only real
        // tokens have an output, with room for R consecutive floats.
        unsafe {
            if add {
                for (i, c) in acc.iter_mut().enumerate().take(n - tile * M) {
                    let dest = y.add((tile * M + i) * stride);
                    c[0] = _mm256_loadu_ps(dest);
                    c[1] = _mm256_loadu_ps(dest.add(8));
                }
            }
            for k in 0..cols {
                let b0 = _mm256_loadu_ps(w.as_ptr().add(k * R));
                let b1 = _mm256_loadu_ps(w.as_ptr().add(k * R + 8));
                for (i, c) in acc.iter_mut().enumerate() {
                    let v = _mm256_set1_ps(*a.get_unchecked(k * M + i));
                    c[0] = _mm256_fmadd_ps(b0, v, c[0]);
                    c[1] = _mm256_fmadd_ps(b1, v, c[1]);
                }
            }
            for (i, c) in acc.iter().enumerate().take(n - tile * M) {
                let dest = y.add((tile * M + i) * stride);
                _mm256_storeu_ps(dest, c[0]);
                _mm256_storeu_ps(dest.add(8), c[1]);
            }
        }
    }
}

#[test]
fn attention_products_match_ordered_fma_including_partial_tiles() {
    if !ertlm_quant::CPUFeatures::detect().avx2_fma {
        return;
    }
    for (m, k, n) in [(1, 1, 1), (7, 31, 19), (16, 128, 256), (125, 256, 127)] {
        let a: Vec<f32> = (0..m * k).map(|i| (i % 19) as f32 * 0.07 - 0.45).collect();
        let b: Vec<f32> = (0..n * k).map(|i| (i % 23) as f32 * 0.13 - 1.02).collect();
        for op in [Transpose::Right, Transpose::Neither] {
            for beta in [0.0, 1.0] {
                let mut y = vec![0.25; m * n + 2];
                attention(&a, &b, &mut y[1..=m * n], k, op, beta);
                assert_eq!((y[0], y[m * n + 1]), (0.25, 0.25));
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = beta * 0.25;
                        for d in 0..k {
                            let index = if op == Transpose::Right { j * k + d } else { d * n + j };
                            sum = a[i * k + d].mul_add(b[index], sum);
                        }
                        assert_eq!(y[1 + i * n + j], sum);
                    }
                }
            }
        }
    }
}
