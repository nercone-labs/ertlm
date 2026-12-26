//! Element-wise operations, norms and streams.

mod common;

use common::Fixture;
use ertlm_device::{Activation, DeviceBuffer, HeadLayout, HeadNorm, NgramShape, Rotation, Turn};

/// `hyper_combine_norm`: residual[t, s] += block[t] * 2 * sigmoid(weights[t, s]),
/// then out[t, s] = residual[t, s] / rms(residual[t, s]) * norm[s].
#[test]
fn hyper_combine_norm_equals_combine_then_norm() {
    Fixture::each(|device| {
        let eps: f32 = 1e-6;
        for (n, streams, width) in [(1usize, 4usize, 2048usize), (5, 4, 300), (3, 2, 64)] {
            let residual: Vec<f32> = Fixture::random(n * streams * width, 21 + n as u64);
            let block: Vec<f32> = Fixture::random(n * width, 22 + n as u64);
            let weights: Vec<f32> = Fixture::random(n * streams, 23 + n as u64);
            let norm: Vec<f32> = Fixture::random(streams * width, 24 + n as u64);
            let mut rb: DeviceBuffer = device.upload_f32(&residual).unwrap();
            let mut out: DeviceBuffer = device.zeros(n * streams * width * 4).unwrap();
            device
                .hyper_combine_norm(
                    &mut rb,
                    &device.upload_f32(&block).unwrap(),
                    &device.upload_f32(&weights).unwrap(),
                    n,
                    streams,
                    width,
                    &device.upload_f32(&norm).unwrap(),
                    eps,
                    &mut out,
                )
                .unwrap();
            let got_residual: Vec<f32> = rb.download_f32(n * streams * width).unwrap();
            let got: Vec<f32> = out.download_f32(n * streams * width).unwrap();
            for t in 0..n {
                for st in 0..streams {
                    let gain: f64 = 2.0 / (1.0 + (-(weights[t * streams + st] as f64)).exp());
                    let row: Vec<f64> = (0..width)
                        .map(|h| residual[(t * streams + st) * width + h] as f64 + block[t * width + h] as f64 * gain)
                        .collect();
                    let rms: f64 = (row.iter().map(|v| v * v).sum::<f64>() / width as f64 + eps as f64).sqrt();
                    for h in 0..width {
                        let i: usize = (t * streams + st) * width + h;
                        assert!((got_residual[i] as f64 - row[h]).abs() <= 1e-5 * (1.0 + row[h].abs()), "residual {i}");
                        let exact: f64 = row[h] / rms * norm[st * width + h] as f64;
                        assert!(
                            (got[i] as f64 - exact).abs() <= 1e-4 * (1.0 + exact.abs()),
                            "normed {i}: {} against {exact}",
                            got[i]
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn greedy_matches_first_maximum_for_full_vocabularies_and_special_values() {
    Fixture::each(|device| {
        for d in [1usize, 31, 255, 257, 2048, 2049, 65539, 248320, 524301] {
            let mut logits = Fixture::random(d * 9, 541);
            let rows = logits.chunks_exact_mut(d);
            for (i, row) in rows.enumerate() {
                match i {
                    0 => row.fill(f32::NAN),
                    1 => row.fill(f32::NEG_INFINITY),
                    2 => {
                        row[d - 1] = f32::INFINITY;
                        row[d / 3] = f32::INFINITY;
                    }
                    3 => {
                        row.fill(-2.0);
                        row[d / 3] = -0.0;
                        row[d - 1] = 0.0;
                    }
                    4 => {
                        row.fill(f32::NAN);
                        row[d - 1] = -f32::MAX;
                    }
                    5 => {
                        row.fill(f32::from_bits(0x80000002));
                        row[d - 1] = f32::from_bits(0x80000001);
                    }
                    6 => {
                        row.fill(0.0);
                        row[d - 1] = f32::from_bits(1);
                    }
                    7 => {
                        row.fill(-1.0);
                        row[0] = f32::NAN;
                        row[d - 1] = 5.0;
                        row[d / 2] = 5.0;
                    }
                    _ => {}
                }
            }
            let reference: Vec<_> = logits
                .chunks_exact(d)
                .map(|row| {
                    let mut biggest = f32::NEG_INFINITY;
                    let mut id = None;
                    for (i, &score) in row.iter().enumerate() {
                        if score > biggest {
                            id = Some(i as u32);
                            biggest = score;
                        }
                    }
                    id
                })
                .collect();
            let values = device.upload_f32(&logits).unwrap();
            let mut got = [Some(u32::MAX); 9];
            assert!(device.greedy(&values, d, &mut got).unwrap());
            assert_eq!(got.as_slice(), reference, "width {d}");
            for bad in [0, d + 1, usize::MAX] {
                assert!(device.greedy(&values, bad, &mut got).is_err());
                assert_eq!(got.as_slice(), reference);
            }
        }
    });
}

struct Exact;

impl Exact {
    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f64) -> f64 {
        x * Exact::sigmoid(x)
    }

    /// `x / rms(x) * weight`.
    fn normalized(x: &[f64], weight: &[f32], eps: f32) -> Vec<f64> {
        let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + f64::from(eps)).sqrt();
        x.iter().zip(weight).map(|(v, w)| v / rms * f64::from(*w)).collect()
    }

    fn close(what: &str, got: &[f32], exact: &[f64]) {
        assert_eq!(got.len(), exact.len(), "{what}");
        for (i, (g, e)) in got.iter().zip(exact).enumerate() {
            assert!((f64::from(*g) - e).abs() <= 2e-5 * (1.0 + e.abs()), "{what} {i}: {g} against {e}");
        }
    }

    fn wide(values: &[f32]) -> Vec<f64> {
        values.iter().map(|v| f64::from(*v)).collect()
    }
}

/// Lengths that fill no workgroup, one and several.
#[test]
fn elementwise_operations_equal_their_definitions() {
    Fixture::each(|device| {
        for length in [1usize, 63, 1000] {
            let (x, y) = (Fixture::random(length, 1), Fixture::random(length, 2));
            let x: Vec<f32> = x.iter().map(|v| v * 8.0).collect();
            let up = |v: &[f32]| device.upload_f32(v).unwrap();
            let mut sum = up(&x);
            device.add(&mut sum, &up(&y), length).unwrap();
            let exact: Vec<f64> = x.iter().zip(&y).map(|(a, b)| f64::from(*a) + f64::from(*b)).collect();
            Exact::close("add", &sum.download_f32(length).unwrap(), &exact);
            type Function = fn(f64) -> f64;
            let functions: [(Activation, Function); 3] =
                [(Activation::Identity, |v| v), (Activation::SiLU, Exact::silu), (Activation::Sigmoid, Exact::sigmoid)];
            for (activation, f) in functions {
                let mut values = up(&x);
                device.activate(&mut values, length, -0.75, activation).unwrap();
                let exact: Vec<f64> = x.iter().map(|v| f(-0.75 * f64::from(*v))).collect();
                Exact::close(&format!("{activation:?}"), &values.download_f32(length).unwrap(), &exact);
            }
            for limit in [None, Some(0.5f32)] {
                let mut gate = up(&x);
                device.swiglu(&mut gate, &up(&y), length, limit).unwrap();
                let exact: Vec<f64> = x
                    .iter()
                    .zip(&y)
                    .map(|(g, u)| match limit {
                        Some(l) => Exact::silu(f64::from(g.min(l))) * f64::from(u.clamp(-l, l)),
                        None => Exact::silu(f64::from(*g)) * f64::from(*u),
                    })
                    .collect();
                Exact::close("swiglu", &gate.download_f32(length).unwrap(), &exact);
            }
        }
        let mut x = device.upload_f32(&[1.0; 4]).unwrap();
        let y = device.upload_f32(&[1.0; 4]).unwrap();
        for limit in [0.0, -1.0, f32::NAN] {
            assert!(device.swiglu(&mut x, &y, 4, Some(limit)).is_err());
        }
    });
}

#[test]
fn rows_are_scaled_copied_and_normalized() {
    Fixture::each(|device| {
        let up = |v: &[f32]| device.upload_f32(v).unwrap();
        for (rows, width, groups) in [(6usize, 40usize, 3usize), (4, 700, 2), (3, 7, 1)] {
            let x = Fixture::random(rows * width, 3);
            let scales = Fixture::random(rows, 4);
            let mut scaled = up(&x);
            device.scale_rows(&mut scaled, &up(&scales), rows, width).unwrap();
            let exact: Vec<f64> =
                x.iter().enumerate().map(|(i, v)| f64::from(*v) * f64::from(scales[i / width])).collect();
            Exact::close("scale_rows", &scaled.download_f32(x.len()).unwrap(), &exact);

            let weight = Fixture::random(groups * width, 5);
            let mut normed = device.zeros(x.len() * 4).unwrap();
            device.rms_norm(&up(&x), &up(&weight), 1e-6, rows, width, groups, &mut normed).unwrap();
            let exact: Vec<f64> = x
                .chunks_exact(width)
                .enumerate()
                .flat_map(|(r, row)| Exact::normalized(&Exact::wide(row), &weight[r % groups * width..][..width], 1e-6))
                .collect();
            Exact::close("rms_norm", &normed.download_f32(x.len()).unwrap(), &exact);

            let mut wide = up(&vec![-1.0; rows * (width + 5)]);
            device.copy_columns((&up(&x), width, 2), (&mut wide, width + 5, 3), rows, width - 2).unwrap();
            let got = wide.download_f32(rows * (width + 5)).unwrap();
            for (row, source) in got.chunks_exact(width + 5).zip(x.chunks_exact(width)) {
                assert_eq!(row[3..width + 1], source[2..]);
                assert!(row[..3].iter().chain(&row[width + 1..]).all(|v| *v == -1.0));
            }
            assert!(device.copy_columns((&up(&x), width, 3), (&mut wide, width + 5, 3), rows, width - 2).is_err());
        }
    });
}

/// The operations of hyper-connections as the interface defines them.
#[test]
fn streams_are_mixed_and_combined() {
    Fixture::each(|device| {
        let up = |v: &[f32]| device.upload_f32(v).unwrap();
        for (n, streams, width) in [(1usize, 4usize, 300usize), (5, 2, 64)] {
            let all = n * streams * width;
            let (x, gate, block) = (Fixture::random(all, 6), Fixture::random(all, 7), Fixture::random(n * width, 8));
            let weights = Fixture::random(n * streams, 9);
            let comb = Fixture::random(n * streams * streams, 10);
            let at = |t: usize, s: usize, i: usize| (t * streams + s) * width + i;
            let over = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
                (0..n).flat_map(|t| (0..width).map(move |i| (t, i))).map(|(t, i)| f(t, i)).collect()
            };
            let over_streams = |f: &dyn Fn(usize, usize, usize) -> f64| -> Vec<f64> {
                (0..all).map(|j| f(j / width / streams, j / width % streams, j % width)).collect()
            };
            let mut out = device.zeros(n * width * 4).unwrap();
            device.hyper_mix(&up(&x), &up(&gate), n, streams, width, &mut out).unwrap();
            let exact = over(&|t, i| {
                let of = |s| f64::from(x[at(t, s, i)]) * Exact::sigmoid(f64::from(gate[at(t, s, i)]));
                (0..streams).map(of).sum::<f64>() / streams as f64
            });
            Exact::close("hyper_mix", &out.download_f32(n * width).unwrap(), &exact);

            device.stream_mix(&up(&x), &up(&weights), n, streams, width, &mut out).unwrap();
            let exact = over(&|t, i| {
                (0..streams).map(|s| f64::from(weights[t * streams + s]) * f64::from(x[at(t, s, i)])).sum()
            });
            Exact::close("stream_mix", &out.download_f32(n * width).unwrap(), &exact);

            let mut residual = up(&x);
            device.hyper_combine(&mut residual, &up(&block), &up(&weights), n, streams, width).unwrap();
            let exact = over_streams(&|t, s, i| {
                f64::from(x[at(t, s, i)])
                    + f64::from(block[t * width + i]) * 2.0 * Exact::sigmoid(f64::from(weights[t * streams + s]))
            });
            Exact::close("hyper_combine", &residual.download_f32(all).unwrap(), &exact);

            let mut spread = device.zeros(all * 4).unwrap();
            let (b, w) = (up(&block), up(&weights));
            device.stream_post(&b, &up(&x), &w, &up(&comb), n, streams, width, &mut spread).unwrap();
            let exact = over_streams(&|t, d, i| {
                let own = f64::from(weights[t * streams + d]) * f64::from(block[t * width + i]);
                let of = |s| f64::from(comb[(t * streams + d) * streams + s]) * f64::from(x[at(t, s, i)]);
                own + (0..streams).map(of).sum::<f64>()
            });
            Exact::close("stream_post", &spread.download_f32(all).unwrap(), &exact);
        }
    });
}

/// Norm and rotation of heads that lie among other values, both layouts of
/// the rotated pairs, and the rotation undone.
#[test]
fn heads_are_normalized_and_rotated_in_place() {
    Fixture::each(|device| {
        let up = |v: &[f32]| device.upload_f32(v).unwrap();
        let layout = HeadLayout { n: 3, heads: 2, row: 90, stride: 42, offset: 4, width: 40 };
        let (pairs, start, magnitude, eps) = (12usize, 1000usize, 1.25f32, 1e-6f32);
        let x = Fixture::random(layout.n * layout.row, 11);
        let weight = Fixture::random(layout.width, 12);
        let inverse: Vec<f32> = (0..pairs).map(|i| 10000f32.powf(-(i as f32) / pairs as f32)).collect();
        let frequencies = up(&inverse);
        for (interleaved, step) in [(false, 1), (true, 1), (true, 128)] {
            let offset = 5usize;
            let rotation = Rotation { inverse_frequencies: &frequencies, pairs, offset, interleaved, magnitude };
            let mut exact = Exact::wide(&x);
            for t in 0..layout.n {
                for h in 0..layout.heads {
                    let first = t * layout.row + h * layout.stride + layout.offset;
                    let head = &mut exact[first..][..layout.width];
                    let normed = Exact::normalized(head, &weight, eps);
                    head.copy_from_slice(&normed);
                    for (i, f) in inverse.iter().enumerate() {
                        let (a, b) = if interleaved {
                            (offset + 2 * i, offset + 2 * i + 1)
                        } else {
                            (offset + i, offset + i + pairs)
                        };
                        // (The angle as the kernels compute it, in f32.)
                        let angle = f64::from((start + t * step) as f32 * f);
                        let (sine, cosine) = angle.sin_cos();
                        let (p, q, m) = (head[a], head[b], f64::from(magnitude));
                        head[a] = (p * cosine - q * sine) * m;
                        head[b] = (p * sine + q * cosine) * m;
                    }
                }
            }
            let mut heads = up(&x);
            device
                .heads(
                    &mut heads,
                    layout,
                    HeadNorm::Weighted(&up(&weight), eps),
                    Some(Turn { rotation, start, step, inverse: false }),
                )
                .unwrap();
            let got = heads.download_f32(x.len()).unwrap();
            for (i, (g, e)) in got.iter().zip(&exact).enumerate() {
                assert!((f64::from(*g) - e).abs() < 2e-3, "interleaved {interleaved} value {i}: {g} against {e}");
            }
            // Undone, only the norm is left.
            device
                .heads(&mut heads, layout, HeadNorm::None, Some(Turn { rotation, start, step, inverse: true }))
                .unwrap();
            let mut normed = up(&x);
            device.heads(&mut normed, layout, HeadNorm::Weighted(&up(&weight), eps), None).unwrap();
            let (a, b) = (heads.download_f32(x.len()).unwrap(), normed.download_f32(x.len()).unwrap());
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-5));
        }
        let mut heads = up(&x);
        let overlapping = HeadLayout { stride: 39, ..layout };
        assert!(device.heads(&mut heads, overlapping, HeadNorm::Plain(eps), None).is_err());
    });
}

/// The n-gram embedding over two calls, whose convolution reaches back into
/// the call before.
#[test]
fn ngram_embeddings_equal_their_definition_across_calls() {
    Fixture::each(|device| {
        let up = |v: &[f32]| device.upload_f32(v).unwrap();
        let (streams, width, taps, dilation, eps) = (2usize, 50usize, 3usize, 2usize, 1e-6f32);
        let (channels, rows) = (streams * width, (taps - 1) * dilation);
        let norms: Vec<Vec<f32>> = (0..3).map(|i| Fixture::random(channels, 13 + i)).collect();
        let conv = Fixture::random(taps * channels, 16);
        let buffers: Vec<DeviceBuffer> = norms.iter().map(|v| up(v)).collect();
        let mut history = device.zeros(rows * channels * 4).unwrap();
        // The inputs of the convolution so far, row after row.
        let mut inputs: Vec<Vec<f64>> = vec![vec![0.0; channels]; rows];
        for (call, n) in [(0u64, 5usize), (1, 1), (2, 3)] {
            let key = Fixture::random(n * channels, 20 + call);
            let value = Fixture::random(n * width, 30 + call);
            let hidden = Fixture::random(n * channels, 40 + call);
            let mut exact = Exact::wide(&hidden);
            for t in 0..n {
                let mut gated: Vec<f64> = Vec::new();
                let mut input: Vec<f64> = Vec::new();
                for s in 0..streams {
                    let part = |v: &[f32]| Exact::wide(&v[(t * streams + s) * width..][..width]);
                    let of = |norm: &[f32]| norm[s * width..][..width].to_vec();
                    let k = Exact::normalized(&part(&key), &of(&norms[0]), eps);
                    let q = Exact::normalized(&part(&hidden), &of(&norms[1]), eps);
                    let dot = k.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() / (width as f64).sqrt();
                    let gate = Exact::sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt());
                    let own: Vec<f64> = value[t * width..][..width].iter().map(|v| f64::from(*v) * gate).collect();
                    input.extend(Exact::normalized(&own, &of(&norms[2]), eps));
                    gated.extend(own);
                }
                inputs.push(input);
                let last = inputs.len() - 1;
                for c in 0..channels {
                    let sum: f64 = (0..taps)
                        .map(|k| f64::from(conv[k * channels + c]) * inputs[last - (taps - 1 - k) * dilation][c])
                        .sum();
                    exact[t * channels + c] += gated[c] + Exact::silu(sum);
                }
            }
            let mut out = up(&hidden);
            let shape = NgramShape { streams, width, conv_kernel: taps, dilation, eps };
            let norms = [&buffers[0], &buffers[1], &buffers[2]];
            device.ngram_mix(n, shape, &up(&key), &up(&value), norms, &up(&conv), &mut history, &mut out).unwrap();
            Exact::close("ngram_mix", &out.download_f32(n * channels).unwrap(), &exact);
        }
    });
}

/// A broken input shows in the result instead of becoming a number.
#[test]
fn nan_is_not_hidden_by_limits() {
    Fixture::each(|device| {
        let mut gate = device.upload_f32(&[f32::NAN, 1.0, 20.0, 20.0]).unwrap();
        let up = device.upload_f32(&[1.0, f32::NAN, 30.0, -30.0]).unwrap();
        device.swiglu(&mut gate, &up, 4, Some(10.0)).unwrap();
        let got = gate.download_f32(4).unwrap();
        let most = 100.0 / (1.0 + (-10f64).exp());
        assert!(got[0].is_nan() && got[1].is_nan(), "{got:?}");
        assert!((f64::from(got[2]) - most).abs() < 1e-3 && (f64::from(got[3]) + most).abs() < 1e-3, "{got:?}");
    });
}

/// Heads that lie on each other would be written by several workgroups.
#[test]
fn heads_that_overlap_are_refused() {
    Fixture::each(|device| {
        let mut x = device.zeros(1 << 16).unwrap();
        let mut heads = |n: usize, heads: usize, row: usize, stride: usize| {
            let layout = HeadLayout { n, heads, row, stride, offset: 0, width: 64 };
            device.heads(&mut x, layout, HeadNorm::Plain(1e-6), None)
        };
        heads(8, 4, 256, 64).unwrap();
        heads(4, 8, 64, 256).unwrap();
        assert!(heads(8, 1, 4, 0).is_err());
        assert!(heads(8, 2, 100, 64).is_err());
        assert!(heads(8, 2, 256, 32).is_err());
        assert!(heads(5, 8, 64, 256).is_err());
    });
}
