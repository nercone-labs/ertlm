//! Dense causal attention. Each tile shares the same half-precision
//! KV page across query positions and all query heads in one GQA group.
//! Only a page of scores is live, even for a long cached prefix.

use rayon::prelude::*;

use super::HostKVCache;
use crate::host::ops::Ops;
use crate::operands::AttentionShape;

pub(super) fn prefill(cache: &HostKVCache, s: AttentionShape, qg: &[f32], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "aarch64")]
    use super::blas::{Transpose, product};
    #[cfg(target_arch = "x86_64")]
    use crate::host::kernels::prefill::{Transpose, attention as product};
    #[cfg(target_arch = "x86_64")]
    if s.n < 128 || !ertlm_quant::CPUFeatures::detect().avx2_fma {
        return false;
    }
    use half::slice::HalfFloatSliceExt;
    const TILE: usize = if cfg!(target_arch = "x86_64") { 16 } else { 64 };
    let d = s.head_dim;
    let group = s.heads / s.kv_heads;
    if s.n < 32 || cache.len() < 128 || !(32..=512).contains(&d) || group > 16 {
        return false;
    }
    let width = s.heads * d;
    let scale = (d as f32).sqrt().recip();
    out.par_chunks_mut(TILE * width).enumerate().all(|(tile, dst)| {
        let nt = dst.len() / width;
        let start = s.start + tile * TILE;
        let rows = nt * group;
        let mut queries = vec![0.0; rows * d];
        let mut accum = vec![0.0; rows * d];
        let mut scores = vec![0.0; rows * HostKVCache::PAGE];
        let mut kv = vec![0.0; d * HostKVCache::PAGE];
        let mut maxima = vec![f32::NEG_INFINITY; rows];
        let mut totals = vec![0.0; rows];
        for head in 0..s.kv_heads {
            let offset = |r: usize| (r / group) * width + (head * group + r % group) * d;
            for (r, q) in queries.chunks_exact_mut(d).enumerate() {
                q.copy_from_slice(&qg[tile * TILE * width * 2 + 2 * offset(r)..][..d]);
            }
            maxima.fill(f32::NEG_INFINITY);
            totals.fill(0.0);
            accum.fill(0.0);
            for first in (0..start + nt).step_by(HostKVCache::PAGE) {
                let count = HostKVCache::PAGE.min(start + nt - first);
                let block = &mut kv[..count * d];
                for (p, k) in block.chunks_exact_mut(d).enumerate() {
                    cache.key(first + p)[head * d..][..d].convert_to_f32_slice(k);
                }
                let weights = &mut scores[..rows * count];
                product(&queries, block, weights, d, Transpose::Right, 0.0);
                for (r, row) in weights.chunks_exact_mut(count).enumerate() {
                    let visible = (start + r / group + 1).saturating_sub(first).min(count);
                    let (valid, masked) = row.split_at_mut(visible);
                    masked.fill(0.0);
                    if valid.is_empty() {
                        continue;
                    }
                    let mut max = maxima[r];
                    for v in &mut *valid {
                        *v *= scale;
                        max = max.max(*v);
                    }
                    if max > maxima[r] {
                        let factor = (maxima[r] - max).exp();
                        totals[r] *= factor;
                        accum[r * d..][..d].iter_mut().for_each(|x| *x *= factor);
                        maxima[r] = max;
                    }
                    for v in &mut *valid {
                        *v = Ops::exp(*v - max);
                    }
                    totals[r] += valid.iter().sum::<f32>();
                }
                for (p, v) in block.chunks_exact_mut(d).enumerate() {
                    cache.value(first + p)[head * d..][..d].convert_to_f32_slice(v);
                }
                product(weights, block, &mut accum, count, Transpose::Neither, 1.0);
            }
            for (r, source) in accum.chunks_exact(d).enumerate() {
                let gate = &qg[tile * TILE * width * 2 + 2 * offset(r) + d..][..d];
                for ((v, a), g) in dst[offset(r)..][..d].iter_mut().zip(source).zip(gate) {
                    *v = (*a / totals[r]) * Ops::sigmoid(*g);
                }
            }
        }
        // A nonfinite value in a future position can affect the matrix product
        // even with a zero weight. Recompute with strictly causal reads.
        dst.iter().all(|v| v.is_finite())
    })
}

pub(super) const GROUPED_PREFIX: usize = 384;

/// Split the visible prefix into independent ranges. Each worker
/// widens one key/value for four or six query heads, then we merge
/// in position order so scheduling cannot change the reduction.
pub(super) fn decode(cache: &HostKVCache, s: AttentionShape, qg: &[f32], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if !ertlm_quant::CPUFeatures::detect().avx2_fma {
        return false;
    }
    if s.start + 1 < GROUPED_PREFIX || !matches!(s.head_dim, 128 | 256) || s.heads > 128 {
        return false;
    }
    match s.heads / s.kv_heads {
        6 => grouped::<6>(cache, s, qg, out),
        g if g.is_multiple_of(4) => grouped::<4>(cache, s, qg, out),
        _ => false,
    }
}

fn grouped<const H: usize>(cache: &HostKVCache, s: AttentionShape, qg: &[f32], out: &mut [f32]) -> bool {
    use ertlm_quant::Dot;
    let d = s.head_dim;
    let group = s.heads / s.kv_heads;
    debug_assert!(group.is_multiple_of(H));
    let scale = (d as f32).sqrt().recip();
    const PAGE: usize = HostKVCache::PAGE;
    // At most 32 parts per group, hence at most 128 * 32 * 258
    // floats for the per-head maxima, denominators and numerators.
    // A speculative window has already appended later keys. Size the
    // reduction for the visible prefix only, including the 32-part split.
    let visible = s.start + 1;
    debug_assert!(s.n == 1 && visible <= cache.len());
    // Half a page yields enough independent work for shorter
    // prefixes. The chunk size divides PAGE, so each read stays
    // within one physical page even when a part spans several.
    const { assert!(PAGE >= 2 && PAGE.is_multiple_of(2)) };
    let chunk_size = if visible <= 1024 { PAGE / 2 } else { PAGE };
    let span = visible.div_ceil(32).next_multiple_of(chunk_size);
    let parts = visible.div_ceil(span);
    let stride = H * (d + 2);
    let needed = s.heads / H * parts * stride;
    let mut scratch = Vec::new();
    if scratch.try_reserve_exact(needed).is_err() {
        return false;
    }
    scratch.resize(needed, 0.0);
    scratch.par_chunks_exact_mut(stride).enumerate().for_each(|(job, chunk)| {
        let first = (job % parts) * span;
        let last = (first + span).min(visible);
        let h = job / parts * H;
        let kv = h / group * d;
        let query = &qg[h * 2 * d..][..2 * H * d];
        let (stats, y) = chunk.split_at_mut(2 * H);
        let (max, total) = stats.split_at_mut(H);
        max.fill(f32::NEG_INFINITY);
        let mut scores = [[0.0; H]; PAGE];
        for start in (first..last).step_by(chunk_size) {
            let count = chunk_size.min(last - start);
            let keys = &cache.keys[start / PAGE][start % PAGE * cache.width..];
            let values = &cache.values[start / PAGE][start % PAGE * cache.width..];
            let rows = &mut scores[..count];
            let mut peak = [f32::NEG_INFINITY; H];
            for (t, row) in rows.iter_mut().enumerate() {
                *row = Dot::group_scores(query, &keys[t * cache.width + kv..][..d]);
                for j in 0..H {
                    row[j] *= scale;
                    peak[j] = peak[j].max(row[j]);
                }
            }
            for j in 0..H {
                if peak[j] > max[j] {
                    let ratio = (max[j] - peak[j]).exp();
                    y[j * d..][..d].iter_mut().for_each(|v| *v *= ratio);
                    total[j] *= ratio;
                    max[j] = peak[j];
                }
            }
            for row in &mut *rows {
                for j in 0..H {
                    row[j] = Ops::exp(row[j] - max[j]);
                }
            }
            for row in rows.iter() {
                for j in 0..H {
                    total[j] += row[j];
                }
            }
            let (blocks, tail) = rows.as_chunks::<4>();
            for (t, block) in blocks.iter().enumerate() {
                Dot::group_values(y, block, &values[4 * t * cache.width + kv..], cache.width);
            }
            for (t, row) in tail.iter().enumerate() {
                let offset = (4 * blocks.len() + t) * cache.width + kv;
                Dot::group_values(y, std::array::from_ref(row), &values[offset..], cache.width);
            }
        }
    });
    for (h, dst) in out.chunks_exact_mut(d).enumerate() {
        let chunks = scratch[h / H * parts * stride..][..parts * stride].chunks_exact(stride);
        let j = h % H;
        let peak = chunks.clone().map(|c| c[j]).fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        dst.fill(0.0);
        for c in chunks {
            let factor = (c[j] - peak).exp();
            total += factor * c[H + j];
            Ops::axpy(dst, factor, &c[2 * H + j * d..][..d]);
        }
        for (v, g) in dst.iter_mut().zip(&qg[(h * 2 + 1) * d..][..d]) {
            *v = (*v / total) * Ops::sigmoid(*g);
        }
    }
    out.iter().all(|v| v.is_finite())
}
