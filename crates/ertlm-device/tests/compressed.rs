//! Attention over compressed rows: what DeepSeek V4 and V4.1 and NemoChonk
//! need beside plain attention.

mod common;

use common::Fixture;
use ertlm_device::{
    AttentionShape, AttentionSource, Compression, KVType, KeyGroups, KeyQuery, PagePool, PagedKV, PagedKeys,
};

struct Exact;

impl Exact {
    /// The place of the best `top` of `scores` in order, ties to the earlier.
    fn best(scores: &[f64], top: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..scores.len()).filter(|i| scores[*i] > f64::NEG_INFINITY).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
        order.truncate(top);
        order.sort_unstable();
        order
    }

    fn halves(values: &[f32]) -> Vec<f64> {
        values.iter().map(|v| half::f16::from_f32(*v).to_f64()).collect()
    }
}

#[test]
fn compressed_rows_are_the_means_by_their_scores() {
    Fixture::each(|device| {
        for (ratio, overlaps, scored, biased) in
            [(4, true, true, true), (128, false, true, true), (4, false, false, false), (2, false, true, false)]
        {
            let shape = Compression { ratio, dim: 40, overlaps };
            let (width, blocks) = (shape.width(), 3);
            let rows = shape.rows(blocks);
            let values = Fixture::random(rows * width, 1);
            let mut scores: Vec<f32> = Fixture::random(rows * width, 2).iter().map(|v| v * 9.0).collect();
            if overlaps {
                // Before the first block there is nothing.
                scores[..ratio * width].fill(f32::NEG_INFINITY);
            }
            let bias = Fixture::random(ratio * width, 3);
            let up = |v: &[f32]| device.upload_f32(v).unwrap();
            let mut out = device.alloc(blocks * shape.dim * 4).unwrap();
            let (s, b) = (up(&scores), up(&bias));
            device.compress(shape, blocks, &up(&values), scored.then_some(&s), biased.then_some(&b), &mut out).unwrap();
            for (i, got) in out.download_f32(blocks * shape.dim).unwrap().iter().enumerate() {
                let (block, c) = (i / shape.dim, i % shape.dim);
                let parts: Vec<(f64, f64)> = (0..ratio * if overlaps { 2 } else { 1 })
                    .map(|j| {
                        let column = if overlaps && j >= ratio { shape.dim + c } else { c };
                        let at = (block * ratio + j) * width + column;
                        let score = if scored { f64::from(scores[at]) } else { 0.0 };
                        let more = if biased { f64::from(bias[j % ratio * width + column]) } else { 0.0 };
                        ((score + more).exp(), f64::from(values[at]))
                    })
                    .collect();
                let total: f64 = parts.iter().map(|(w, _)| w).sum();
                let expected = parts.iter().map(|(w, v)| w * v).sum::<f64>() / total;
                assert!((f64::from(*got) - expected).abs() < 1e-5, "{shape:?} value {i}: {got} for {expected}");
            }
        }
    });
}

/// Keys by weighted heads, whose weights can be negative; then the groups of
/// the best keys, and keys of these groups only.
#[test]
fn keys_are_chosen_by_weighted_scores_and_by_groups() {
    Fixture::each(|device| {
        let (heads, dim, per_key, size) = (3usize, 32usize, 4usize, 8usize);
        let (count, n) = (270usize, 9usize);
        let start = count * per_key - n;
        let keys = Fixture::random(count * dim, 5);
        let queries = Fixture::random(n * heads * dim, 6);
        let weights = Fixture::random(n * heads, 7);
        let pool = PagePool::new(device, PagedKeys::page_bytes(dim), 0).unwrap();
        let mut store = PagedKeys::new(&pool, dim).unwrap();
        for (from, to) in [(0, 100), (100, 101), (101, count)] {
            store.append(&device.upload_f32(&keys[from * dim..to * dim]).unwrap(), to - from).unwrap();
        }
        let (q, w) = (device.upload_f32(&queries).unwrap(), device.upload_f32(&weights).unwrap());
        for top in [5usize, 60, 1000] {
            let query = KeyQuery { queries: &q, weights: Some(&w), n, start, heads, per_key, rows: 1, top };
            let (found, groups) = store.select(&query, KeyGroups::Choose { size, top: 6 }).unwrap();
            let groups = groups.unwrap();
            let (among, _) = store.select(&query, KeyGroups::Among { size, groups: &groups }).unwrap();
            let lists = [&found, &groups, &among].map(|selection| selection.download().unwrap());
            for t in 0..n {
                let visible = (start + t + 1) / per_key;
                let scores: Vec<f64> = (0..visible)
                    .map(|k| {
                        (0..heads)
                            .map(|h| {
                                let q = &queries[(t * heads + h) * dim..][..dim];
                                let dot: f64 =
                                    q.iter().zip(&keys[k * dim..]).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                                dot.max(0.0) * f64::from(weights[t * heads + h])
                            })
                            .sum()
                    })
                    .collect();
                let mut of_groups: Vec<f64> =
                    scores.chunks(size).map(|c| c.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect();
                *of_groups.last_mut().unwrap() += 1e30;
                let chosen = Exact::best(&of_groups, 6);
                let restricted: Vec<f64> = scores
                    .iter()
                    .enumerate()
                    .map(|(k, s)| if chosen.contains(&(k / size)) { *s } else { f64::NEG_INFINITY })
                    .collect();
                let expected = [Exact::best(&scores, top), chosen, Exact::best(&restricted, top)];
                for ((counts, list), expected) in lists.iter().zip(expected) {
                    let width = list.len() / n;
                    let got: Vec<usize> = list[t * width..][..counts[t]].iter().map(|k| *k as usize).collect();
                    assert_eq!(got, expected, "top {top}, token {t}");
                }
            }
        }
    });
}

/// A window over the latest positions together with rows that stand for
/// several positions, all of them or chosen ones, and with a score that
/// belongs to none.
#[test]
fn attention_over_a_window_and_compressed_rows_equals_the_exact_softmax() {
    Fixture::each(|device| {
        let (heads, d, ratio) = (5usize, 64usize, 4usize);
        for (n, start, window) in [(3usize, 2usize, 128usize), (1, 700, 128), (18, 600, 300)] {
            let end = start + n;
            let rows = end / ratio;
            let up = |v: &[f32]| device.upload_f32(v).unwrap();
            let (keys, compressed) = (Fixture::random(end * d, 1), Fixture::random(rows.max(1) * d, 2));
            let queries: Vec<f32> = Fixture::random(n * heads * d, 3).iter().map(|v| v * 6.0).collect();
            let sinks = Fixture::random(heads, 4);
            let pool = PagePool::new(device, KVType::F16.page_bytes(d, true).unwrap(), 0).unwrap();
            let mut recent = PagedKV::new(&pool, KVType::F16, d, true).unwrap();
            let all = up(&keys);
            recent.append(&all, &all, end).unwrap();
            recent.forget((start + 1).saturating_sub(window));
            let mut old = PagedKV::new(&pool, KVType::F16, d, true).unwrap();
            let some = up(&compressed);
            old.append(&some, &some, rows).unwrap();
            // Each token chooses its rows by keys that are the rows themselves.
            let key_pool = PagePool::new(device, PagedKeys::page_bytes(d), 0).unwrap();
            let mut index = PagedKeys::new(&key_pool, d).unwrap();
            index.append(&some, rows).unwrap();
            let q = up(&queries);
            let chosen = index
                .select(
                    &KeyQuery { queries: &q, weights: None, n, start, heads, per_key: ratio, rows: 1, top: 20 },
                    KeyGroups::None,
                )
                .unwrap()
                .0;
            let (counts, lists) = chosen.download().unwrap();
            let shape = AttentionShape { n, start, heads, kv_heads: 1, head_dim: d };
            for (selected, sunk) in [(false, true), (true, true), (true, false)] {
                let selection = selected.then_some(&chosen);
                let mut sources = [
                    AttentionSource { cache: &mut recent, per_row: 1, window, selection: None, tails: false },
                    AttentionSource { cache: &mut old, per_row: ratio, window: usize::MAX, selection, tails: false },
                ];
                let s = up(&sinks);
                let mut out = device.alloc(n * heads * d * 4).unwrap();
                device.attention(&q, false, sunk.then_some(&s), shape, &mut sources, &mut out).unwrap();
                let got = out.download_f32(n * heads * d).unwrap();
                let (k, c) = (Exact::halves(&keys), Exact::halves(&compressed));
                for t in 0..n {
                    let position = start + t;
                    let width = lists.len() / n;
                    let of_old: Vec<usize> = if selected {
                        lists[t * width..][..counts[t]].iter().map(|row| *row as usize).collect()
                    } else {
                        (0..(position + 1) / ratio).collect()
                    };
                    let seen: Vec<&[f64]> = ((position + 1).saturating_sub(window)..=position)
                        .map(|p| &k[p * d..][..d])
                        .chain(of_old.iter().map(|row| &c[row * d..][..d]))
                        .collect();
                    for h in 0..heads {
                        let query = &queries[(t * heads + h) * d..][..d];
                        let score = |row: &[f64]| -> f64 {
                            let dot: f64 = row.iter().zip(query).map(|(a, b)| a * f64::from(*b)).sum();
                            (dot / (d as f64).sqrt()).exp()
                        };
                        let weights: Vec<f64> = seen.iter().map(|row| score(row)).collect();
                        let sink = if sunk { f64::from(sinks[h]).exp() } else { 0.0 };
                        let total: f64 = weights.iter().sum::<f64>() + sink;
                        for i in 0..d {
                            let expected: f64 =
                                seen.iter().zip(&weights).map(|(row, w)| row[i] * w).sum::<f64>() / total;
                            let found = f64::from(got[(t * heads + h) * d + i]);
                            assert!(
                                (found - expected).abs() < 1e-5,
                                "{n} tokens after {start}, selected {selected}, sunk {sunk}, token {t} head {h}: {found} for {expected}"
                            );
                        }
                    }
                }
            }
            // What was given up cannot be attended to.
            if recent.kept_from() > 0 {
                let mut out = device.alloc(n * heads * d * 4).unwrap();
                let source = AttentionSource {
                    cache: &mut recent,
                    per_row: 1,
                    window: usize::MAX,
                    selection: None,
                    tails: false,
                };
                assert!(device.attention(&q, false, None, shape, &mut [source], &mut out).is_err());
            }
        }
    });
}

#[test]
fn layer_norms_and_gated_additions_equal_their_definitions() {
    Fixture::each(|device| {
        let (rows, width, eps) = (6usize, 100usize, 1e-3f32);
        let x: Vec<f32> = Fixture::random(rows * width, 1).iter().map(|v| v * 3.0 + 2.0).collect();
        let (weight, bias) = (Fixture::random(width, 2), Fixture::random(width, 3));
        let up = |v: &[f32]| device.upload_f32(v).unwrap();
        let mut y = up(&x);
        device.layer_norm(&mut y, &up(&weight), &up(&bias), eps, rows, width).unwrap();
        for (row, got) in x.chunks(width).zip(y.download_f32(rows * width).unwrap().chunks(width)) {
            let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / width as f64;
            let variance = row.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / width as f64;
            for i in 0..width {
                let scaled = (f64::from(row[i]) - mean) / (variance + f64::from(eps)).sqrt();
                let expected = scaled * f64::from(weight[i]) + f64::from(bias[i]);
                assert!((f64::from(got[i]) - expected).abs() < 1e-5, "{} for {expected}", got[i]);
            }
        }
        // Two tokens of three streams, one of which asks for nothing.
        let (n, streams) = (2usize, 3usize);
        let mut hidden = Fixture::random(n * streams * width, 4);
        hidden[width..2 * width].fill(0.0);
        let (key, value) = (Fixture::random(n * streams * width, 5), Fixture::random(n * width, 6));
        let gate: Vec<f32> = Fixture::random(streams * width, 7).iter().map(|v| v * 4.0).collect();
        let mut out = up(&hidden);
        device.add_gated(n, [streams, width], &up(&key), &up(&value), &up(&gate), eps, &mut out).unwrap();
        let got = out.download_f32(hidden.len()).unwrap();
        let rms = |v: &[f32]| {
            (v.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / width as f64 + f64::from(eps)).sqrt().recip()
        };
        for row in 0..n * streams {
            let (h, k) = (&hidden[row * width..][..width], &key[row * width..][..width]);
            let weights = &gate[row % streams * width..][..width];
            let dot: f64 = (0..width).map(|i| f64::from(h[i]) * f64::from(k[i]) * f64::from(weights[i])).sum::<f64>()
                * rms(h)
                * rms(k)
                / (width as f64).sqrt();
            let signed = if dot < 0.0 { -1.0 } else { 1.0 } * dot.abs().max(1e-6).sqrt();
            let g = 1.0 / (1.0 + (-signed).exp());
            for i in 0..width {
                let expected = f64::from(h[i]) + g * f64::from(value[row / streams * width + i]);
                assert!((f64::from(got[row * width + i]) - expected).abs() < 1e-5, "row {row}");
            }
        }
    });
}

/// Groups of keys, whose last may not be complete, are no selection for an
/// attention, and a selection does not reach rows that were given up.
#[test]
fn attention_refuses_selections_of_rows_that_are_not_there() {
    Fixture::each(|device| {
        let (heads, dim, per_key, size) = (2usize, 32usize, 1usize, 8usize);
        let (count, n) = (1100usize, 2usize);
        let start = count - n;
        let pool = PagePool::new(device, PagedKeys::page_bytes(dim), 0).unwrap();
        let mut keys = PagedKeys::new(&pool, dim).unwrap();
        keys.append(&device.upload_f32(&Fixture::random(count * dim, 1)).unwrap(), count).unwrap();
        let queries = device.upload_f32(&Fixture::random(n * heads * dim, 2)).unwrap();
        let query = KeyQuery { queries: &queries, weights: None, n, start, heads, per_key, rows: 1, top: 4 };
        let (chosen, groups) = keys.select(&query, KeyGroups::Choose { size, top: 3 }).unwrap();
        let groups = groups.unwrap();
        let pages = PagePool::new(device, KVType::F16.page_bytes(heads * dim, false).unwrap(), 0).unwrap();
        let mut cache = PagedKV::new(&pages, KVType::F16, heads * dim, false).unwrap();
        let rows = device.upload_f32(&Fixture::random(count * heads * dim, 3)).unwrap();
        cache.append(&rows, &rows, count).unwrap();
        let shape = AttentionShape { n, start, heads, kv_heads: heads, head_dim: dim };
        let mut out = device.alloc(n * heads * dim * 4).unwrap();
        let mut attend = |cache: &mut PagedKV, selection, window| {
            let source = AttentionSource { cache, per_row: 1, window, selection: Some(selection), tails: false };
            device.attention(&queries, false, None, shape, &mut [source], &mut out).and_then(|()| device.synchronize())
        };
        attend(&mut cache, &chosen, usize::MAX).unwrap();
        assert!(attend(&mut cache, &groups, usize::MAX).is_err());
        cache.forget(3 * PagedKV::PAGE);
        assert!(attend(&mut cache.fork(), &chosen, 1).is_err());
    });
}
