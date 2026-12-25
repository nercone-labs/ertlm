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
        for (dim, vd, taps) in [(8, 7, 1), (16, 17, 2), (32, 31, 3), (64, 128, 4), (128, 128, 4), (256, 13, 6)] {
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
