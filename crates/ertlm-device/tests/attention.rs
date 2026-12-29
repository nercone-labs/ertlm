//! Attention over paged caches, and block-sparse attention's choice of blocks.

mod common;

use std::sync::Arc;

use common::Fixture;
use ertlm_device::{
    AttentionShape, BlockSelection, Device, DeviceBuffer, KVType, PagePool, PagedIndexer, PagedKV, PagedKeys, Rotation,
};

/// Keys and values as a cache of `kv_type` keeps them: f16, or Q8_0 (an
/// f16 scale per 32 values and round(x / scale), as ggml quantizes).
fn stored(values: &[f32], kv_type: KVType) -> Vec<f32> {
    let f16 = |x: f32| half::f16::from_f32(x).to_f32();
    match kv_type {
        KVType::F16 => values.iter().map(|x| f16(*x)).collect(),
        KVType::Q8 => values
            .chunks(32)
            .flat_map(|group| {
                let amax: f32 = group.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let d: f32 = amax / 127.0;
                let id: f32 = if d != 0.0 { 1.0 / d } else { 0.0 };
                group.iter().map(move |x| f16(d) * (x * id).round()).collect::<Vec<f32>>()
            })
            .collect(),
    }
}

/// The attention a token gives `seen` positions, computed directly in f64.
#[allow(clippy::too_many_arguments)]
fn exact_attention(
    query_gate: &[f32],
    keys: &[f32],
    values: &[f32],
    seen: &[usize],
    width: usize,
    kv: usize,
    head_dim: usize,
    out: &mut [f64],
) {
    let scores: Vec<f64> = seen
        .iter()
        .map(|p| {
            let k: &[f32] = &keys[p * width + kv * head_dim..][..head_dim];
            k.iter().zip(query_gate).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / (head_dim as f64).sqrt()
        })
        .collect();
    let max: f64 = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
    let total: f64 = weights.iter().sum();
    for (d, o) in out.iter_mut().enumerate() {
        let v: f64 =
            seen.iter().zip(&weights).map(|(p, w)| w * values[p * width + kv * head_dim + d] as f64).sum::<f64>()
                / total;
        *o = v / (1.0 + (-(query_gate[head_dim + d] as f64)).exp());
    }
}

/// Gated attention over paged caches against a direct f64 computation:
/// both storage types, head sizes and numbers of tokens that take the
/// matrix-core kernel (on devices that have it) and the split kernel, a context
/// over several pages and splits, appended in two parts, without a selection
/// of blocks and with a dense one and a sparse one (few blocks out of many,
/// which the kernels treat differently), and with pages in device memory and
/// in host memory; with 6 query heads per key head and with 8 (whose two
/// tokens fill a matrix kernel's 16 rows, which list mode takes on its own).
#[test]
fn paged_attention_equals_the_exact_softmax() {
    Fixture::each(|device| {
        for (heads, kv_heads) in [(12usize, 2usize), (16, 2)] {
            for kv_type in [KVType::F16, KVType::Q8] {
                for (head_dim, n, cached) in [
                    (128usize, 3usize, 37usize),
                    (256, 40, 37),
                    (128, 2, 1300),
                    (256, 70, 600),
                    (64, 5, 300),
                    (128, 50, 1300),
                    (256, 35, 2100),
                    (128, 25, 1000),
                    // Sizes that lanes cannot share evenly.
                    (96, 3, 300),
                    (48, 20, 40),
                    (80, 2, 290),
                    (24, 2, 20),
                ] {
                    if kv_type == KVType::Q8 && !(kv_heads * head_dim).is_multiple_of(32) {
                        continue;
                    }
                    for host_pages in [false, true] {
                        let width: usize = kv_heads * head_dim;
                        let positions: usize = cached + n;
                        let keys: Vec<f32> = Fixture::random(positions * width, 11 + head_dim as u64);
                        let values: Vec<f32> = Fixture::random(positions * width, 13 + head_dim as u64);
                        let query_gate: Vec<f32> = Fixture::random(n * heads * 2 * head_dim, 17 + n as u64);
                        let (k_kept, v_kept) = (stored(&keys, kv_type), stored(&values, kv_type));
                        // A floor larger than the device: every page in host memory.
                        let floor: usize = if host_pages { usize::MAX / 2 } else { 0 };
                        let pool = PagePool::new(device, kv_type.page_bytes(width, false).unwrap(), floor).unwrap();
                        let mut cache: PagedKV = PagedKV::new(&pool, kv_type, width, false).unwrap();
                        let rows = |from: usize, to: usize, v: &[f32]| {
                            device.upload_f32(&v[from * width..to * width]).unwrap()
                        };
                        let appended = cache.append(&rows(0, cached, &keys), &rows(0, cached, &values), cached);
                        if host_pages && device.info().unified_memory {
                            // There is no memory but the device's own, which the floor keeps.
                            assert!(appended.is_err_and(|error| error.is_out_of_memory()));
                            continue;
                        }
                        appended.unwrap();
                        cache.append(&rows(cached, positions, &keys), &rows(cached, positions, &values), n).unwrap();
                        assert_eq!(cache.pages().1 > 0, host_pages);
                        let qb: DeviceBuffer = device.upload_f32(&query_gate).unwrap();
                        // (1025 positions: the last block is incomplete and starts a
                        // new word of block bits, 256 = 8 * 32 blocks before it.)
                        // Blocks of 4, the token's own incomplete one implied: every
                        // third block (dense), or every twentieth, shifted per token
                        // so that neighbours choose differently (sparse).
                        let block: usize = 4;
                        for every in [0usize, 3, 20] {
                            let selected: bool = every > 0;
                            let lists: Vec<Vec<u32>> = (0..n)
                                .map(|t| {
                                    (0..(cached + t + 1) / block)
                                        .filter(|b| {
                                            every > 0 && (b + if every == 20 { t % 7 } else { 0 }) % every.max(1) == 0
                                        })
                                        .map(|b| b as u32)
                                        .collect()
                                })
                                .collect();
                            let list_width: usize = lists.iter().map(Vec::len).max().unwrap().max(1);
                            {
                                let selection = selected.then(|| {
                                    let counts: Vec<usize> = lists.iter().map(Vec::len).collect();
                                    let flat: Vec<u32> = lists
                                        .iter()
                                        .flat_map(|l| {
                                            l.iter().copied().chain(std::iter::repeat(u32::MAX)).take(list_width)
                                        })
                                        .collect();
                                    BlockSelection::upload(device, &counts, &flat, list_width, block, cached).unwrap()
                                });
                                let mut out: DeviceBuffer = device.zeros(n * heads * head_dim * 4).unwrap();
                                let shape = AttentionShape { n, start: cached, heads, kv_heads, head_dim };
                                cache.attention(&qb, shape, selection.as_ref(), &mut out).unwrap();
                                let got: Vec<f32> = out.download_f32(n * heads * head_dim).unwrap();
                                let mut worst: f64 = 0.0;
                                let mut exact: Vec<f64> = vec![0.0; head_dim];
                                for t in 0..n {
                                    let p: usize = cached + t;
                                    let seen: Vec<usize> = if selected {
                                        let tail: usize = (p + 1) / block * block;
                                        lists[t]
                                            .iter()
                                            .flat_map(|b| *b as usize * block..(*b as usize + 1) * block)
                                            .chain(tail..=p)
                                            .collect()
                                    } else {
                                        (0..=p).collect()
                                    };
                                    for h in 0..heads {
                                        let kv: usize = h / (heads / kv_heads);
                                        let qg: &[f32] = &query_gate[(t * heads + h) * 2 * head_dim..][..2 * head_dim];
                                        exact_attention(qg, &k_kept, &v_kept, &seen, width, kv, head_dim, &mut exact);
                                        for d in 0..head_dim {
                                            let g: f64 = got[(t * heads + h) * head_dim + d] as f64;
                                            worst = worst.max((g - exact[d]).abs());
                                        }
                                    }
                                }
                                // Values are within ±1; the matrix-core kernel rounds
                                // queries and probabilities to f16.
                                assert!(
                                    worst < 5e-3,
                                    "{heads}/{kv_heads} heads, {kv_type:?}, head size {head_dim}, {n} tokens after {cached}, every {every}th block, host {host_pages}: off by {worst}"
                                );
                            }
                        }
                    }
                }
            }
        }
    });
}

/// A copy of a cache shares its pages; writing to either afterwards (here
/// after truncating into a shared page) leaves the other as it was.
#[test]
fn forked_caches_are_independent() {
    Fixture::each(|device| {
        let (kv_heads, head_dim, heads) = (1usize, 64usize, 2usize);
        let width: usize = kv_heads * head_dim;
        let pool = PagePool::new(device, KVType::F16.page_bytes(width, false).unwrap(), 0).unwrap();
        let (first, more) = (300usize, 20usize);
        let keys: Vec<f32> = Fixture::random((first + more) * width, 3);
        let values: Vec<f32> = Fixture::random((first + more) * width, 5);
        let other: Vec<f32> = Fixture::random(more * width, 7);
        let mut a: PagedKV = PagedKV::new(&pool, KVType::F16, width, false).unwrap();
        let up = |v: &[f32]| device.upload_f32(v).unwrap();
        a.append(&up(&keys[..first * width]), &up(&values[..first * width]), first).unwrap();
        let mut b: PagedKV = a.fork();
        b.truncate(first - 10).unwrap();
        b.append(&up(&other), &up(&other), more).unwrap();
        a.append(&up(&keys[first * width..]), &up(&values[first * width..]), more).unwrap();
        let query_gate: Vec<f32> = Fixture::random(heads * 2 * head_dim, 9);
        let mut out: DeviceBuffer = device.zeros(heads * head_dim * 4).unwrap();
        let total: usize = first + more;
        a.attention(
            &up(&query_gate),
            AttentionShape { n: 1, start: total - 1, heads, kv_heads, head_dim },
            None,
            &mut out,
        )
        .unwrap();
        let got: Vec<f32> = out.download_f32(heads * head_dim).unwrap();
        let (k, v) = (stored(&keys, KVType::F16), stored(&values, KVType::F16));
        let seen: Vec<usize> = (0..total).collect();
        let mut exact: Vec<f64> = vec![0.0; head_dim];
        for h in 0..heads {
            exact_attention(
                &query_gate[h * 2 * head_dim..][..2 * head_dim],
                &k,
                &v,
                &seen,
                width,
                0,
                head_dim,
                &mut exact,
            );
            for d in 0..head_dim {
                assert!((got[h * head_dim + d] as f64 - exact[d]).abs() < 2e-3, "head {h} dimension {d}");
            }
        }
    });
}

#[test]
fn a_selection_lists_only_blocks_complete_before_its_token() {
    Fixture::each(|device| {
        // Blocks of 4; tokens at positions 7 and 8. Position 7 completes block 1
        // (positions 4..8), so token 0 sees blocks 0 and 1, token 1 also 0 and 1.
        let ok: Result<BlockSelection, _> = BlockSelection::upload(device, &[2, 2], &[0, 1, 0, 1], 2, 4, 7);
        assert!(ok.is_ok());
        // Block 1 before position 7 is not complete for a token at position 6.
        assert!(BlockSelection::upload(device, &[2, 2], &[0, 1, 0, 1], 2, 4, 6).is_err());
        // Block 2 (positions 8..12) is complete for neither token.
        assert!(BlockSelection::upload(device, &[1, 1], &[0, 2], 1, 4, 7).is_err());
        // Out of order.
        assert!(BlockSelection::upload(device, &[2, 0], &[1, 0, u32::MAX, u32::MAX], 2, 4, 7).is_err());
    });
}

#[test]
fn the_indexer_keeps_the_best_complete_blocks() {
    Fixture::each(|device| {
        // (heads, dim, interleaved): few heads, keys shorter than the most the
        // matrix-core scorer takes, a dimension that is not a multiple of 32,
        // and more heads than a tile of 64 rows holds.
        for (heads, dim, interleaved) in [(4usize, 128usize, false), (2, 64, true), (3, 40, true), (80, 32, false)] {
            let (block, top, positions, n): (usize, usize, usize, usize) = (4, 16, 300, 70);
            let (pairs, offset): (usize, usize) = (8, dim - 16);
            let (eps, magnitude): (f32, f32) = (1e-6, 1.25);
            let raw: Vec<f32> = Fixture::random(positions * dim, 31 + dim as u64);
            let norm: Vec<f32> = Fixture::random(dim, 37).iter().map(|v| 1.0 + v * 0.5).collect();
            let inverse: Vec<f32> = (0..pairs).map(|d| 10000f32.powf(-(d as f32) / pairs as f32)).collect();
            let queries: Vec<f32> = Fixture::random(n * heads * dim, 41 + heads as u64);
            let pool = PagePool::new(device, PagedKeys::page_bytes(dim), 0).unwrap();
            let mut indexer: PagedIndexer = PagedIndexer::new(&pool, dim, block).unwrap();
            let (norm_b, inverse_b) = (device.upload_f32(&norm).unwrap(), device.upload_f32(&inverse).unwrap());
            // Two appends, the second starting inside a block.
            for (from, to) in [(0usize, 230usize), (230, positions)] {
                let keys: DeviceBuffer = device.upload_f32(&raw[from * dim..to * dim]).unwrap();
                let rope = Rotation { inverse_frequencies: &inverse_b, pairs, offset, interleaved, magnitude };
                indexer.append(&keys, to - from, &norm_b, eps, rope).unwrap();
            }
            // The block keys as the header defines them.
            let keys: Vec<Vec<f64>> = (0..positions / block)
                .map(|b| {
                    let mean: Vec<f64> = (0..dim)
                        .map(|d| (0..block).map(|i| raw[(b * block + i) * dim + d] as f64).sum::<f64>() / block as f64)
                        .collect();
                    let scale: f64 = 1.0 / (mean.iter().map(|v| v * v).sum::<f64>() / dim as f64 + eps as f64).sqrt();
                    let mut key: Vec<f64> = mean.iter().zip(&norm).map(|(v, w)| v * scale * *w as f64).collect();
                    for (d, f) in inverse.iter().enumerate() {
                        let angle: f64 = (b * block) as f64 * *f as f64;
                        let (s, c) = (angle.sin() * magnitude as f64, angle.cos() * magnitude as f64);
                        let (a_at, b_at) = if interleaved {
                            (offset + 2 * d, offset + 2 * d + 1)
                        } else {
                            (offset + d, offset + d + pairs)
                        };
                        let (x, y) = (key[a_at], key[b_at]);
                        key[a_at] = x * c - y * s;
                        key[b_at] = x * s + y * c;
                    }
                    key
                })
                .collect();
            let qb: DeviceBuffer = device.upload_f32(&queries).unwrap();
            let (counts, lists) = indexer.select(&qb, n, heads, top).unwrap().download().unwrap();
            let start: usize = positions - n;
            for t in 0..n {
                let visible: usize = (start + t + 1) / block;
                let score = |b: usize| -> f64 {
                    (0..heads)
                        .map(|h| {
                            let q = &queries[(t * heads + h) * dim..][..dim];
                            q.iter().zip(&keys[b]).map(|(a, k)| *a as f64 * k).sum::<f64>().max(0.0)
                        })
                        .sum::<f64>()
                        / (dim as f64).sqrt()
                };
                let list: Vec<usize> = lists[t * top..][..counts[t]].iter().map(|b| *b as usize).collect();
                assert_eq!(counts[t], visible.min(top), "heads {heads} token {t}: count");
                assert!(
                    list.windows(2).all(|w| w[0] < w[1]) && list.iter().all(|b| *b < visible),
                    "heads {heads} token {t}: {list:?}"
                );
                if visible > top {
                    let mut all: Vec<f64> = (0..visible).map(score).collect();
                    all.sort_by(|a, b| b.total_cmp(a));
                    let (threshold, spread): (f64, f64) = (all[top - 1], all[0].abs().max(1.0));
                    for b in &list {
                        assert!(
                            score(*b) >= threshold - 1e-5 * spread,
                            "heads {heads} token {t}: block {b} is not among the best"
                        );
                    }
                }
            }
        }
    });
}

/// The indexer's block keys (no rotation): each block's mean of `block`
/// positions of `raw`, normalized by its root mean square and scaled by
/// `norm`, as the header defines them.
fn index_keys(raw: &[f32], dim: usize, block: usize, norm: &[f32], eps: f32) -> Vec<Vec<f64>> {
    (0..raw.len() / dim / block)
        .map(|b| {
            let mean: Vec<f64> = (0..dim)
                .map(|d| (0..block).map(|i| raw[(b * block + i) * dim + d] as f64).sum::<f64>() / block as f64)
                .collect();
            let scale: f64 = 1.0 / (mean.iter().map(|v| v * v).sum::<f64>() / dim as f64 + eps as f64).sqrt();
            mean.iter().zip(norm).map(|(v, w)| v * scale * *w as f64).collect()
        })
        .collect()
}

/// An indexer over `raw` (positions of `dim` values, no rotation) and the
/// selections of its last `n` positions.
#[allow(clippy::too_many_arguments)]
fn index_select(
    device: &Arc<Device>,
    raw: &[f32],
    dim: usize,
    block: usize,
    norm: &[f32],
    eps: f32,
    queries: &[f32],
    n: usize,
    heads: usize,
    top: usize,
) -> (Vec<usize>, Vec<u32>) {
    let pool = PagePool::new(device, PagedKeys::page_bytes(dim), 0).unwrap();
    let mut indexer: PagedIndexer = PagedIndexer::new(&pool, dim, block).unwrap();
    let (norm_b, inverse_b) = (device.upload_f32(norm).unwrap(), device.upload_f32(&[1.0]).unwrap());
    let keys: DeviceBuffer = device.upload_f32(raw).unwrap();
    let rope = Rotation { inverse_frequencies: &inverse_b, pairs: 0, offset: 0, interleaved: false, magnitude: 1.0 };
    indexer.append(&keys, raw.len() / dim, &norm_b, eps, rope).unwrap();
    let qb: DeviceBuffer = device.upload_f32(queries).unwrap();
    indexer.select(&qb, n, heads, top).unwrap().download().unwrap()
}

/// Selections among thousands of blocks (more than the selection holds in
/// shared memory at once, so that it samples a row first) keep the best
/// blocks, in order, as among few.
#[test]
fn the_indexer_keeps_the_best_blocks_of_long_rows() {
    Fixture::each(|device| {
        let (heads, dim, block, top, n, eps): (usize, usize, usize, usize, usize, f32) = (4, 128, 4, 512, 6, 1e-6);
        for positions in [24_000usize, 140_000] {
            let raw: Vec<f32> = Fixture::random(positions * dim, 71 + positions as u64);
            let norm: Vec<f32> = Fixture::random(dim, 73).iter().map(|v| 1.0 + v * 0.5).collect();
            let queries: Vec<f32> = Fixture::random(n * heads * dim, 79);
            let (counts, lists) = index_select(device, &raw, dim, block, &norm, eps, &queries, n, heads, top);
            let keys: Vec<Vec<f64>> = index_keys(&raw, dim, block, &norm, eps);
            let start: usize = positions - n;
            for t in 0..n {
                let visible: usize = (start + t + 1) / block;
                let score = |b: usize| -> f64 {
                    (0..heads)
                        .map(|h| {
                            let q = &queries[(t * heads + h) * dim..][..dim];
                            q.iter().zip(&keys[b]).map(|(a, k)| *a as f64 * k).sum::<f64>().max(0.0)
                        })
                        .sum::<f64>()
                        / (dim as f64).sqrt()
                };
                let list: Vec<usize> = lists[t * top..][..counts[t]].iter().map(|b| *b as usize).collect();
                assert_eq!(counts[t], top, "{positions} positions, token {t}: count");
                assert!(list.windows(2).all(|w| w[0] < w[1]) && list.iter().all(|b| *b < visible), "token {t}: order");
                let mut all: Vec<f64> = (0..visible).map(score).collect();
                all.sort_by(|a, b| b.total_cmp(a));
                let (threshold, spread): (f64, f64) = (all[top - 1], all[0].abs().max(1.0));
                for b in &list {
                    assert!(
                        score(*b) >= threshold - 1e-5 * spread,
                        "{positions} positions, token {t}: block {b} is not among the best"
                    );
                }
            }
        }
    });
}

/// When every block scores the same, the ties go to the earliest blocks:
/// the first `top`, among few blocks and among many (where every block
/// reaches a sample's floor, too many to hold). Keys and queries of +-1
/// (no epsilon in the norm): every product and sum is exact, so the scores
/// are equal in any order of summation (CUDA's matrix instructions through
/// ZLUDA sum in an order that depends on the tile position).
#[test]
fn the_indexer_breaks_ties_toward_earlier_blocks() {
    Fixture::each(|device| {
        let (heads, dim, block, top, n, eps): (usize, usize, usize, usize, usize, f32) = (4, 128, 4, 512, 3, 0.0);
        for positions in [12_000usize, 60_000] {
            let one: Vec<f32> = Fixture::random(dim, 83).iter().map(|v| if *v < 0.0 { -1.0 } else { 1.0 }).collect();
            let raw: Vec<f32> = (0..positions).flat_map(|_| one.iter().copied()).collect();
            let norm: Vec<f32> = vec![1.0; dim];
            // Queries along the key: every score positive and the same.
            let queries: Vec<f32> = (0..n * heads).flat_map(|_| one.iter().copied()).collect();
            let (counts, lists) = index_select(device, &raw, dim, block, &norm, eps, &queries, n, heads, top);
            for t in 0..n {
                let list: Vec<u32> = lists[t * top..][..counts[t]].to_vec();
                assert_eq!(list, (0..top as u32).collect::<Vec<u32>>(), "{positions} positions, token {t}");
            }
        }
    });
}

/// Scores that rise, or fall, by hundreds of powers of two along the
/// positions: the highest score of a row changes again and again, at other
/// places for neighbouring heads. The result is that of the last few
/// positions (or the first), and what the kernels summed up before must
/// neither overflow nor stay in it.
#[test]
fn attention_follows_scores_that_rise_and_fall_steeply() {
    Fixture::each(|device| {
        let (heads, kv_heads, head_dim, cached) = (8usize, 2usize, 128usize, 700usize);
        let width = kv_heads * head_dim;
        for (n, steepness) in [(3usize, 400.0f32), (40, 400.0), (40, -400.0), (40, 40.0)] {
            let positions = cached + n;
            let direction = Fixture::random(head_dim, 91);
            let norm: f32 = direction.iter().map(|v| v * v).sum::<f32>();
            // Along `direction`, position p has a score of about
            // steepness * p / positions, bent by a wave.
            let keys: Vec<f32> = (0..positions * width)
                .map(|i| {
                    let along = (i / width) as f32 / positions as f32;
                    let level = steepness * along + 6.0 * (along * 60.0 + (i % width / head_dim) as f32).sin();
                    direction[i % head_dim] * level / norm * (head_dim as f32).sqrt()
                })
                .collect();
            let values = Fixture::random(positions * width, 93);
            let query_gate: Vec<f32> = (0..n * heads)
                .flat_map(|row| {
                    // (Each head a little steeper than the one before.)
                    let scale = 1.0 + (row % heads) as f32 * 0.1;
                    let query = direction.iter().map(move |v| v * scale);
                    query.chain(std::iter::repeat_n(0.5f32, head_dim)).collect::<Vec<f32>>()
                })
                .collect();
            let kv_type = KVType::F16;
            let pool = PagePool::new(device, kv_type.page_bytes(width, false).unwrap(), 0).unwrap();
            let mut cache = PagedKV::new(&pool, kv_type, width, false).unwrap();
            let (kb, vb) = (device.upload_f32(&keys).unwrap(), device.upload_f32(&values).unwrap());
            cache.append(&kb, &vb, positions).unwrap();
            let mut out = device.zeros(n * heads * head_dim * 4).unwrap();
            let shape = AttentionShape { n, start: cached, heads, kv_heads, head_dim };
            cache.attention(&device.upload_f32(&query_gate).unwrap(), shape, None, &mut out).unwrap();
            let got = out.download_f32(n * heads * head_dim).unwrap();
            let (k, v) = (stored(&keys, kv_type), stored(&values, kv_type));
            let mut exact: Vec<f64> = vec![0.0; head_dim];
            for t in 0..n {
                let seen: Vec<usize> = (0..=cached + t).collect();
                for h in 0..heads {
                    let qg = &query_gate[(t * heads + h) * 2 * head_dim..][..2 * head_dim];
                    exact_attention(qg, &k, &v, &seen, width, h / (heads / kv_heads), head_dim, &mut exact);
                    for d in 0..head_dim {
                        let g = f64::from(got[(t * heads + h) * head_dim + d]);
                        // (Scores of hundreds are rounded by 2^-11 of
                        // themselves where queries and keys are f16.)
                        assert!(
                            (g - exact[d]).abs() < 0.12,
                            "{n} tokens, steepness {steepness}, token {t} head {h} value {d}: {g} against {}",
                            exact[d]
                        );
                    }
                }
            }
        }
    });
}

/// A broken value shows in the output, however the cache stores it.
#[test]
fn a_cache_does_not_hide_nan() {
    Fixture::each(|device| {
        let (width, positions) = (64usize, 3usize);
        for kv_type in [KVType::F16, KVType::Q8] {
            let pool = PagePool::new(device, kv_type.page_bytes(width, false).unwrap(), 0).unwrap();
            let mut cache = PagedKV::new(&pool, kv_type, width, false).unwrap();
            let keys = device.upload_f32(&Fixture::random(positions * width, 1)).unwrap();
            let mut values = Fixture::random(positions * width, 2);
            values[width + 5] = f32::NAN;
            cache.append(&keys, &device.upload_f32(&values).unwrap(), positions).unwrap();
            let query_gate = device.upload_f32(&Fixture::random(2 * width, 3)).unwrap();
            let mut out = device.alloc(width * 4).unwrap();
            let shape = AttentionShape { n: 1, start: positions - 1, heads: 1, kv_heads: 1, head_dim: width };
            cache.attention(&query_gate, shape, None, &mut out).unwrap();
            let out = out.download_f32(width).unwrap();
            assert!(out[5].is_nan(), "{kv_type:?}: {}", out[5]);
            assert!(out[40].is_finite());
        }
    });
}

/// Attention that would keep a device busy for too long at once is divided, which nobody sees:
/// a token gets what it gets among fewer tokens. Over every position, and over many chosen blocks.
#[test]
fn attention_over_long_contexts_equals_that_of_fewer_tokens() {
    Fixture::each(|device| {
        let (heads, head_dim, n, block): (usize, usize, usize, usize) = (48, 64, 512, 16);
        for (positions, listed) in [(49152usize, 0usize), (196608, 2900)] {
            if device.is_processor() && listed == 0 {
                continue; // (Which takes it seconds, and does the same with chosen blocks.)
            }
            let pool = PagePool::new(device, KVType::Q8.page_bytes(head_dim, false).unwrap(), 0).unwrap();
            let mut cache = PagedKV::new(&pool, KVType::Q8, head_dim, false).unwrap();
            for seed in 0..positions as u64 / 16384 {
                let rows = [1, 2].map(|half| Fixture::random(16384 * head_dim, 100 * half + seed));
                let [keys, values] = rows.map(|rows| device.upload_f32(&rows).unwrap());
                cache.append(&keys, &values, 16384).unwrap();
            }
            let queries = Fixture::random(n * heads * 2 * head_dim, 7);
            let start = positions - n;
            let run = |first: usize, count: usize| -> Vec<f32> {
                let mut cache = cache.fork();
                cache.truncate(start + first + count).unwrap();
                // Tokens far from each other have other blocks.
                let blocks = |t: usize| (0..listed).map(move |i| (i * 4 + (first + t) / 100 % 4) as u32);
                let lists: Vec<u32> = (0..count).flat_map(blocks).collect();
                let chosen = (listed > 0).then(|| {
                    BlockSelection::upload(device, &vec![listed; count], &lists, listed, block, start + first).unwrap()
                });
                let line = heads * 2 * head_dim;
                let queries = device.upload_f32(&queries[first * line..(first + count) * line]).unwrap();
                let mut out = device.alloc(count * heads * head_dim * 4).unwrap();
                let shape = AttentionShape { n: count, start: start + first, heads, kv_heads: 1, head_dim };
                cache.attention(&queries, shape, chosen.as_ref(), &mut out).unwrap();
                out.download_f32(count * heads * head_dim).unwrap()
            };
            let whole = run(0, n);
            // (The first tokens, and the last, which other dispatches take.)
            for (first, count) in [(0, 8), (n - 64, 64)] {
                let (among, alone) =
                    (&whole[first * heads * head_dim..][..count * heads * head_dim], run(first, count));
                let most = alone.iter().fold(0.0f32, |most, value| most.max(value.abs()));
                let apart = among.iter().zip(&alone).fold(0.0f32, |most, (a, b)| most.max((a - b).abs()));
                // (Sums over so many positions are made of more or fewer parts.)
                assert!(most > 1e-3 && apart <= 2e-3 * most, "{positions} positions, from {first}: {apart} of {most}");
            }
        }
    });
}
