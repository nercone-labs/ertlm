//! Gated DeltaNet.

mod common;

use std::sync::Arc;

use common::Fixture;
use ertlm_device::{DeltaNetArguments, DeltaNetShape, Device, DeviceBuffer, GateActivation};

/// A rejected speculative token must reproduce the first step, including
/// the old rows shifted through the causal convolution. Check all key sizes
/// and both output gates, starting with nonzero state and history.
#[test]
fn two_token_delta_checkpoints_match_separate_steps() {
    Fixture::each(|device| {
        for (dim, vd, taps) in
            [(8, 7, 1), (16, 17, 2), (32, 31, 3), (64, 128, 4), (128, 128, 4), (256, 13, 6), (12, 9, 3), (96, 40, 4)]
        {
            let (kh, vh) = (2, 4);
            let width = kh * dim * 2 + vh * vd;
            let hist = (taps - 1) * width;
            let state = vh * dim * vd;
            let make = |n, seed| device.upload_f32(&Fixture::random(n, seed)).unwrap();
            let (qkv, z, alpha, beta) = (make(2 * width, 1), make(2 * vh * vd, 2), make(2 * vh, 3), make(2 * vh, 4));
            let (a, db, norm, conv) = (make(vh, 5), make(vh, 6), make(vd, 7), make(width * taps, 8));
            let args = |n| DeltaNetArguments {
                n,
                shape: DeltaNetShape {
                    key_heads: kh,
                    value_heads: vh,
                    key_dim: dim,
                    value_dim: vd,
                    conv_kernel: taps,
                    updates: 1,
                    decay_min: None,
                    eps: 1e-6,
                    gate: if taps % 2 == 0 { GateActivation::Sigmoid } else { GateActivation::SiLU },
                },
                qkv: &qkv,
                z: &z,
                alpha: &alpha,
                beta: &beta,
                conv: &conv,
                a: &a,
                dt_bias: &db,
                norm: &norm,
            };
            let fresh = || (make(hist.max(1), 9), make(state, 10));
            let (mut h, mut s) = fresh();
            let (mut h1, mut s1) = fresh();
            let (mut hr, mut sr) = fresh();
            let mut out = make(2 * vh * vd, 12);
            let mut reference = make(2 * vh * vd, 13);
            let mut short = make(state - 1, 14);
            for (n, dest) in [(1, &mut s1), (2, &mut short)] {
                assert!(device.delta_net(args(n), &mut h, &mut s, &mut out, Some((&mut h1, dest))).is_err());
            }
            let same = |x: &DeviceBuffer, y: &DeviceBuffer, len| {
                let a = x.download_f32(len).unwrap();
                let b = y.download_f32(len).unwrap();
                assert!(a.iter().zip(&b).all(|(x, y)| x.is_finite() && x == y), "dim={dim}, taps={taps}, len={len}");
            };
            same(&h, &hr, hist.max(1));
            same(&s, &sr, state);
            device.delta_net(args(2), &mut h, &mut s, &mut out, Some((&mut h1, &mut s1))).unwrap();
            device.delta_net(args(1), &mut hr, &mut sr, &mut reference, None).unwrap();
            same(&h1, &hr, hist.max(1));
            same(&s1, &sr, state);
            same(&out, &reference, vh * vd);
            let (mut hr, mut sr) = fresh();
            device.delta_net(args(2), &mut hr, &mut sr, &mut reference, None).unwrap();
            same(&h, &hr, hist.max(1));
            same(&s, &sr, state);
            same(&out, &reference, 2 * vh * vd);
        }
    });
}

/// The Gated DeltaNet step over many tokens at once (a chunked kernel)
/// against the same tokens one at a time (the token-by-token kernel):
/// outputs, recurrent state and convolution history.
#[test]
fn delta_net_in_chunks_equals_token_by_token() {
    Fixture::each(|device| {
        delta_net_in_chunks(device, [2, 4, 128, 128], 4, 100);
        delta_net_in_chunks(device, [1, 3, 64, 96], 3, 37);
        delta_net_in_chunks(device, [2, 2, 32, 200], 2, 64);
        delta_net_in_chunks(device, [1, 2, 48, 33], 3, 40);
        // Keys of fewer values than sums are divided into, and of a number that is no multiple of it.
        delta_net_in_chunks(device, [1, 2, 4, 40], 2, 40);
        delta_net_in_chunks(device, [2, 2, 7, 9], 2, 33);
    });
}

fn delta_net_in_chunks(device: &Arc<Device>, sizes: [usize; 4], taps: usize, n: usize) {
    let [key_heads, value_heads, key_dim, value_dim] = sizes;
    let channels: usize = 2 * key_heads * key_dim + value_heads * value_dim;
    let inner: usize = value_heads * value_dim;
    let qkv: Vec<f32> = Fixture::random(n * channels, 21);
    let z: Vec<f32> = Fixture::random(n * inner, 22);
    let alpha: Vec<f32> = Fixture::random(n * value_heads, 23);
    let beta: Vec<f32> = Fixture::random(n * value_heads, 24);
    let conv: Vec<f32> = Fixture::random(taps * channels, 25);
    // Decays from strong (a = -8) to weak.
    let a: Vec<f32> = (0..value_heads).map(|h| -8.0 / (1 << h) as f32).collect();
    let dt_bias: Vec<f32> = Fixture::random(value_heads, 26);
    let norm: Vec<f32> = Fixture::random(value_dim, 27).iter().map(|v| 1.0 + v).collect();
    let up = |v: &[f32]| device.upload_f32(v).unwrap();
    let (zb, ab, bb, cb, a_b, db, nb) = (up(&z), up(&alpha), up(&beta), up(&conv), up(&a), up(&dt_bias), up(&norm));
    let qb: DeviceBuffer = up(&qkv);
    let start: Vec<f32> = Fixture::random(value_heads * key_dim * value_dim, 28).iter().map(|v| v * 0.1).collect();
    let run = |first: usize, count: usize, history: &mut DeviceBuffer, state: &mut DeviceBuffer| -> Vec<f32> {
        let slice = |b: &DeviceBuffer, width: usize| -> DeviceBuffer {
            let mut out: DeviceBuffer = device.alloc(count * width * 4).unwrap();
            out.copy_f32(0, b, first * width, count * width).unwrap();
            out
        };
        let (q, zz, al, be) =
            (slice(&qb, channels), slice(&zb, inner), slice(&ab, value_heads), slice(&bb, value_heads));
        let mut out: DeviceBuffer = device.alloc(count * inner * 4).unwrap();
        let arguments = DeltaNetArguments {
            n: count,
            shape: DeltaNetShape {
                key_heads,
                value_heads,
                key_dim,
                value_dim,
                conv_kernel: taps,
                updates: 1,
                decay_min: None,
                eps: 1e-6,
                gate: GateActivation::Sigmoid,
            },
            qkv: &q,
            z: &zz,
            alpha: &al,
            beta: &be,
            conv: &cb,
            a: &a_b,
            dt_bias: &db,
            norm: &nb,
        };
        device.delta_net(arguments, history, state, &mut out, None).unwrap();
        out.download_f32(count * inner).unwrap()
    };
    let fresh = || (device.zeros((taps - 1) * channels * 4).unwrap(), device.upload_f32(&start).unwrap());
    let (mut h1, mut s1) = fresh();
    let all: Vec<f32> = run(0, n, &mut h1, &mut s1);
    let (mut h2, mut s2) = fresh();
    let mut one: Vec<f32> = Vec::new();
    for t in 0..n {
        one.extend(run(t, 1, &mut h2, &mut s2));
    }
    let worst = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs() / (1.0 + y.abs())).fold(0.0, f32::max)
    };
    let (sa, sb) = (s1.download_f32(start.len()).unwrap(), s2.download_f32(start.len()).unwrap());
    let (ha, hb) = (h1.download_f32((taps - 1) * channels).unwrap(), h2.download_f32((taps - 1) * channels).unwrap());
    assert!(worst(&all, &one) < 1e-4, "outputs differ by {}", worst(&all, &one));
    assert!(worst(&sa, &sb) < 1e-4, "states differ by {}", worst(&sa, &sb));
    assert!(worst(&ha, &hb) == 0.0, "histories differ");
}

/// Several updates for each token, bounded decays and a norm after the gate
/// (Gated DeltaProduct), against the definition in f64, in one call and two.
#[test]
fn delta_products_equal_their_definition() {
    Fixture::each(|device| {
        let (heads, d, vd, taps, updates, n) = (3usize, 16usize, 12usize, 4usize, 3usize, 7usize);
        let shape = DeltaNetShape {
            key_heads: heads,
            value_heads: heads,
            key_dim: d,
            value_dim: vd,
            conv_kernel: taps,
            updates,
            decay_min: Some(-0.4),
            eps: 1e-5,
            gate: GateActivation::SiLUFirst,
        };
        let channels = shape.channels();
        assert_eq!(channels, heads * (d + updates * (d + vd)));
        let wide = |values: &[f32]| -> Vec<f64> { values.iter().map(|v| f64::from(*v)).collect() };
        let make = |length: usize, seed: u64| Fixture::random(length, seed);
        let (qkv, z) = (make(n * channels, 1), make(n * heads * vd, 2));
        let (alpha, beta) = (make(n * heads, 3), make(n * heads * updates, 4));
        let a: Vec<f32> = make(heads, 5).iter().map(|v| -v.abs()).collect();
        let (bias, norm, conv) = (make(heads, 6), make(heads * vd, 7), make(taps * channels, 8));
        let (history, state) = (make((taps - 1) * channels, 9), make(heads * d * vd, 10));

        let silu = |x: f64| x / (1.0 + (-x).exp());
        let mut memory = wide(&state);
        let mut expected: Vec<f64> = Vec::new();
        let inputs = [wide(&history), wide(&qkv)].concat();
        for t in 0..n {
            let mut row: Vec<f64> = (0..channels)
                .map(|c| {
                    silu((0..taps).map(|j| inputs[(t + j) * channels + c] * f64::from(conv[j * channels + c])).sum())
                })
                .collect();
            for head in row[..(1 + updates) * heads * d].chunks_mut(d) {
                let length = (head.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                head.iter_mut().for_each(|v| *v /= length);
            }
            for h in 0..heads {
                let decay = f64::from(a[h]) * (f64::from(alpha[t * heads + h]) + f64::from(bias[h])).exp().ln_1p();
                let own = &mut memory[h * d * vd..][..d * vd];
                own.iter_mut().for_each(|v| *v *= decay.clamp(-0.4, 0.0).exp());
                for update in 0..updates {
                    let of = update * heads + h;
                    let key = &row[(heads + of) * d..][..d];
                    let value = &row[(1 + updates) * heads * d + of * vd..][..vd];
                    let weight = 1.0 / (1.0 + (-f64::from(beta[t * heads * updates + of])).exp());
                    for c in 0..vd {
                        let seen: f64 = (0..d).map(|r| key[r] * own[r * vd + c]).sum();
                        (0..d).for_each(|r| own[r * vd + c] += key[r] * (value[c] - seen) * weight);
                    }
                }
                let gated: Vec<f64> = (0..vd)
                    .map(|c| {
                        let sum: f64 = (0..d).map(|r| row[h * d + r] * own[r * vd + c]).sum();
                        sum / (d as f64).sqrt() * silu(f64::from(z[(t * heads + h) * vd + c]))
                    })
                    .collect();
                let scale = (gated.iter().map(|v| v * v).sum::<f64>() / vd as f64 + 1e-5).sqrt().recip();
                expected.extend(gated.iter().zip(&norm[h * vd..]).map(|(v, w)| v * scale * f64::from(*w)));
            }
        }

        let up = |values: &[f32]| device.upload_f32(values).unwrap();
        let (conv, a, bias, norm) = (up(&conv), up(&a), up(&bias), up(&norm));
        for cut in [0, 3] {
            let (mut history, mut state) = (up(&history), up(&state));
            let mut got = Vec::new();
            for (from, to) in [(0, cut), (cut, n)].into_iter().filter(|(from, to)| to > from) {
                let part = |values: &[f32]| up(&values[from * values.len() / n..to * values.len() / n]);
                let (qkv, z, alpha, beta) = (part(&qkv), part(&z), part(&alpha), part(&beta));
                let arguments = DeltaNetArguments {
                    n: to - from,
                    shape,
                    qkv: &qkv,
                    z: &z,
                    alpha: &alpha,
                    beta: &beta,
                    conv: &conv,
                    a: &a,
                    dt_bias: &bias,
                    norm: &norm,
                };
                let mut out = device.alloc((to - from) * heads * vd * 4).unwrap();
                device.delta_net(arguments, &mut history, &mut state, &mut out, None).unwrap();
                got.extend(out.download_f32((to - from) * heads * vd).unwrap());
            }
            for (i, (got, expected)) in got.iter().zip(&expected).enumerate() {
                assert!((f64::from(*got) - expected).abs() < 1e-4, "cut {cut} value {i}: {got} for {expected}");
            }
        }
    });
}
