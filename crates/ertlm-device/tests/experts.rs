//! Mixtures of experts: routing, the experts and their sum.

mod common;

use common::Fixture;
use ertlm_device::{
    DeviceBuffer, DeviceRoutes, ExpertGate, ExpertJob, ExpertLists, ExpertRouting, ExpertShape, ExpertWeights, Gating,
};
use ertlm_quant::GGMLType;

#[test]
fn expert_views_reject_unaligned_offsets_before_launch() {
    Fixture::each(|device| {
        // (A processor reads words from any address.)
        if device.is_processor() {
            return;
        }
        let w = device.zeros(32 * 32 * 4 + 64).unwrap();
        let x = device.zeros(32 * 9 * 4).unwrap();
        let mut y = device.upload_f32(&[123.0; 32 * 9]).unwrap();
        for ty in [GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0] {
            let shape = ExpertShape { hidden: 32, ff: 32, gate_type: ty, down_type: ty };
            for n in [1, 9] {
                let rows: Vec<_> = (0..n).collect();
                for i in 0..3 {
                    let mut offsets = [0; 3];
                    offsets[i] = if ty == GGMLType::Q8_0 { 1 } else { 8 };
                    let job = ExpertJob {
                        weights: ExpertWeights { gate: &w, up: &w, down: &w, offsets },
                        rows: &rows,
                        targets: &rows,
                    };
                    assert!(
                        device
                            .moe_experts(shape, &[job], &x, n, ExpertGate::SwiGLU { limit: None }, &mut y, n)
                            .is_err()
                    );
                }
            }
        }
        assert_eq!(y.download_f32(32 * 9).unwrap(), [123.0; 32 * 9]);
    });
}

#[test]
fn routes_on_the_gpu_follow_the_routing_rule() {
    Fixture::each(|device| {
        let (n, experts, k): (usize, usize, usize) = (300, 256, 8);
        let logits: Vec<f32> = Fixture::random(n * experts, 41).iter().map(|v| v * 6.0).collect();
        let lb: DeviceBuffer = device.upload_f32(&logits).unwrap();
        let rule = ExpertRouting {
            experts,
            top_k: k,
            gating: Gating::Softmax,
            normalize: true,
            normalize_epsilon: None,
            scale: 1.0,
            bias: None,
            bias_on_logits: false,
        };
        let routes: DeviceRoutes = device.moe_route(&lb, n, &rule, None).unwrap();
        let ids: Vec<i32> = routes.ids().download_f32(n * k).unwrap().iter().map(|v| v.to_bits() as i32).collect();
        let weights: Vec<f32> = routes.weights().download_f32(n * k).unwrap();
        for t in 0..n {
            let row: &[f32] = &logits[t * experts..(t + 1) * experts];
            let top: f64 = row.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v as f64));
            let scores: Vec<f64> = row.iter().map(|v| (*v as f64 - top).exp()).collect();
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
            let sum: f64 = order[..k].iter().map(|e| scores[*e]).sum();
            for slot in 0..k {
                assert_eq!(ids[t * k + slot] as usize, order[slot], "token {t} slot {slot}");
                let expected: f64 = scores[order[slot]] / sum;
                let got: f64 = weights[t * k + slot] as f64;
                assert!((got - expected).abs() < 1e-5, "token {t} slot {slot}: {got} vs {expected}");
            }
        }
    });
}

/// Gates that are nearly shut still differ: `sqrt(softplus(x))` of very
/// negative logits orders them as the logits do.
#[test]
fn routes_of_very_negative_logits_keep_their_order() {
    Fixture::each(|device| {
        for low in [-15.3f32, -9.95, -30.0, -5.05, -0.2, 18.0] {
            let logits: Vec<f32> = (0..6).map(|i| low + 0.1 * i as f32).collect();
            let rule = ExpertRouting {
                experts: 6,
                top_k: 2,
                gating: Gating::SqrtSoftplus,
                normalize: true,
                normalize_epsilon: None,
                scale: 1.0,
                bias: None,
                bias_on_logits: false,
            };
            let routes = device.moe_route(&device.upload_f32(&logits).unwrap(), 1, &rule, None).unwrap();
            let ids: Vec<u32> = routes.ids().download_f32(2).unwrap().iter().map(|v| v.to_bits()).collect();
            assert_eq!(ids, [5, 4], "{logits:?}");
            let score = |x: f32| f64::from(x).exp().ln_1p().sqrt();
            // Weights are divided by their sum, or by 2^-14 where that is more.
            let sum = (score(logits[5]) + score(logits[4])).max(2f64.powi(-14));
            for (weight, e) in routes.weights().download_f32(2).unwrap().iter().zip([5, 4]) {
                let expected = score(logits[e]) / sum;
                assert!((f64::from(*weight) - expected).abs() < 2e-6 * expected, "{low}: {weight} vs {expected}");
            }
        }
    });
}

/// Experts applied through lists made on the device (the tokens of each expert
/// sorted there) give each slot the same row as the same experts given the
/// same routes through lists made on the host.
#[test]
fn experts_from_gpu_lists_equal_experts_from_host_lists() {
    Fixture::each(|device| {
        let (n, experts, k, hidden, ff): (usize, usize, usize, usize, usize) = (300, 16, 2, 256, 128);
        let q8 = |rows: usize, columns: usize, seed: u64| -> Vec<u8> {
            let values: Vec<f32> = Fixture::random(rows * columns, seed);
            let mut out: Vec<u8> = Vec::new();
            for block in values.chunks(32) {
                out.extend(half::f16::from_f32(0.01).to_le_bytes());
                out.extend(block.iter().map(|v| ((v * 127.0) as i8) as u8));
            }
            out
        };
        let shape = ExpertShape { hidden, ff, gate_type: GGMLType::Q8_0, down_type: GGMLType::Q8_0 };
        let stored: Vec<[DeviceBuffer; 3]> = (0..experts as u64)
            .map(|e| {
                [
                    device.upload(&q8(ff, hidden, 100 + 3 * e)).unwrap(),
                    device.upload(&q8(ff, hidden, 101 + 3 * e)).unwrap(),
                    device.upload(&q8(hidden, ff, 102 + 3 * e)).unwrap(),
                ]
            })
            .collect();
        let weights: Vec<ExpertWeights<'_>> =
            stored.iter().map(|[g, u, d]| ExpertWeights { gate: g, up: u, down: d, offsets: [0, 0, 0] }).collect();
        let logits: Vec<f32> = Fixture::random(n * experts, 51).iter().map(|v| v * 4.0).collect();
        let x: Vec<f32> = Fixture::random(n * hidden, 52);
        let (lb, xb) = (device.upload_f32(&logits).unwrap(), device.upload_f32(&x).unwrap());
        let rule = ExpertRouting {
            experts,
            top_k: k,
            gating: Gating::Softmax,
            normalize: true,
            normalize_epsilon: None,
            scale: 1.0,
            bias: None,
            bias_on_logits: false,
        };
        let routes: DeviceRoutes = device.moe_route(&lb, n, &rule, None).unwrap();
        let lists: ExpertLists = device.expert_lists(&routes).unwrap();
        let mut from_gpu: DeviceBuffer = device.zeros(n * k * hidden * 4).unwrap();
        device
            .moe_experts_listed(shape, &weights, &lists, &xb, ExpertGate::SwiGLU { limit: None }, &mut from_gpu, n * k)
            .unwrap();
        let ids: Vec<usize> = routes.ids().download_f32(n * k).unwrap().iter().map(|v| v.to_bits() as usize).collect();
        let mut per_expert: Vec<(Vec<usize>, Vec<usize>)> = vec![(Vec::new(), Vec::new()); experts];
        for (slot, e) in ids.iter().enumerate() {
            per_expert[*e].0.push(slot / k);
            per_expert[*e].1.push(slot);
        }
        let jobs: Vec<ExpertJob<'_>> = per_expert
            .iter()
            .zip(&stored)
            .filter(|((rows, _), _)| !rows.is_empty())
            .map(|((rows, targets), [g, u, d])| ExpertJob {
                weights: ExpertWeights { gate: g, up: u, down: d, offsets: [0, 0, 0] },
                rows,
                targets,
            })
            .collect();
        let mut from_host: DeviceBuffer = device.zeros(n * k * hidden * 4).unwrap();
        device.moe_experts(shape, &jobs, &xb, n, ExpertGate::SwiGLU { limit: None }, &mut from_host, n * k).unwrap();
        let (a, b) = (from_gpu.download_f32(n * k * hidden).unwrap(), from_host.download_f32(n * k * hidden).unwrap());
        assert!(a.iter().any(|v| *v != 0.0));
        for (i, (p, q)) in a.iter().zip(&b).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "slot {} value {}: {p} vs {q}", i / hidden, i % hidden);
        }
    });
}

/// Routed experts of many tokens (which run on matrix cores where there are
/// some) equal the exact SwiGLU expert, down(swiglu(gate x, up x)), within
/// what 16-bit factors allow. Row counts that are not whole tiles (320 and 160
/// rows), a last step of columns that is half full (160 columns, steps of 64)
/// and experts of more tokens than a tile holds are included.
#[test]
fn routed_experts_equal_the_exact_swiglu() {
    Fixture::each(|device| {
        let (n, experts, k, hidden, ff): (usize, usize, usize, usize, usize) = (150, 3, 2, 320, 160);
        let q8 = |rows: usize, columns: usize, seed: u64| -> Vec<u8> {
            let values: Vec<f32> = Fixture::random(rows * columns, seed);
            let mut out: Vec<u8> = Vec::new();
            for block in values.chunks(32) {
                out.extend(half::f16::from_f32(0.02).to_le_bytes());
                out.extend(block.iter().map(|v| ((v * 127.0) as i8) as u8));
            }
            out
        };
        let values = |bytes: &[u8], rows: usize, columns: usize| -> Vec<f32> {
            let mut out: Vec<f32> = vec![0.0; rows * columns];
            GGMLType::Q8_0.dequantize(bytes, &mut out).unwrap();
            out
        };
        let shape = ExpertShape { hidden, ff, gate_type: GGMLType::Q8_0, down_type: GGMLType::Q8_0 };
        let blocks: Vec<[Vec<u8>; 3]> = (0..experts as u64)
            .map(|e| [q8(ff, hidden, 200 + 3 * e), q8(ff, hidden, 201 + 3 * e), q8(hidden, ff, 202 + 3 * e)])
            .collect();
        let stored: Vec<[DeviceBuffer; 3]> =
            blocks.iter().map(|b| [0, 1, 2].map(|i| device.upload(&b[i]).unwrap())).collect();
        let exact: Vec<[Vec<f32>; 3]> = blocks
            .iter()
            .map(|[g, u, d]| [values(g, ff, hidden), values(u, ff, hidden), values(d, hidden, ff)])
            .collect();
        let x: Vec<f32> = Fixture::random(n * hidden, 61);
        // Token t's slots j < k go to experts (t + j) % experts.
        let mut per_expert: Vec<(Vec<usize>, Vec<usize>)> = vec![(Vec::new(), Vec::new()); experts];
        for t in 0..n {
            for j in 0..k {
                per_expert[(t + j) % experts].0.push(t);
                per_expert[(t + j) % experts].1.push(t * k + j);
            }
        }
        assert!(per_expert.iter().all(|(rows, _)| rows.len() > 64));
        let jobs: Vec<ExpertJob<'_>> = per_expert
            .iter()
            .zip(&stored)
            .map(|((rows, targets), [g, u, d])| ExpertJob {
                weights: ExpertWeights { gate: g, up: u, down: d, offsets: [0, 0, 0] },
                rows,
                targets,
            })
            .collect();
        let xb: DeviceBuffer = device.upload_f32(&x).unwrap();
        // The steps of 8-bit rounding of a row's blocks of 32.
        let steps = |row: &[f64]| -> Vec<f64> {
            row.chunks(32).map(|b| b.iter().fold(0.0f64, |m, v| m.max(v.abs())) / 254.0).collect()
        };
        let silu = |g: f64| g / (1.0 + (-g).exp());
        let swiglu = |limit| ExpertGate::SwiGLU { limit };
        for gate in [swiglu(None), swiglu(Some(1.0f32)), ExpertGate::ClampedSquare] {
            let mut out: DeviceBuffer = device.zeros(n * k * hidden * 4).unwrap();
            device.moe_experts(shape, &jobs, &xb, n, gate, &mut out, n * k).unwrap();
            let got: Vec<f32> = out.download_f32(n * k * hidden).unwrap();
            for t in 0..n {
                let xt: Vec<f64> = x[t * hidden..(t + 1) * hidden].iter().map(|v| *v as f64).collect();
                let x_steps: Vec<f64> = steps(&xt);
                for j in 0..k {
                    let [wg, wu, wd] = &exact[(t + j) % experts];
                    // Each SwiGLU value and how far the device's may lie from it.
                    let mut h: Vec<f64> = vec![0.0; ff];
                    let mut dh: Vec<f64> = vec![0.0; ff];
                    for r in 0..ff {
                        let product = |w: &[f32]| -> (f64, f64) {
                            let row: &[f32] = &w[r * hidden..(r + 1) * hidden];
                            let value: f64 = row.iter().zip(&xt).map(|(a, b)| *a as f64 * b).sum();
                            let magnitude: f64 = row.iter().zip(&xt).map(|(a, b)| (*a as f64 * b).abs()).sum();
                            let rounding: f64 = row
                                .chunks(32)
                                .zip(&x_steps)
                                .map(|(b, s)| s * b.iter().map(|v| v.abs() as f64).sum::<f64>())
                                .sum();
                            (value, rounding + 1e-4 * magnitude + 1e-6)
                        };
                        let ((g, eg), (u, eu)) = (product(wg), product(wu));
                        let (g, u) = match gate {
                            ExpertGate::SwiGLU { limit: Some(l) } => (g.min(l as f64), u.clamp(-l as f64, l as f64)),
                            ExpertGate::SwiGLU { limit: None } => (g, u),
                            ExpertGate::ClampedSquare => {
                                let bounded = |u: f64| 16.0 * (u / 16.0).tanh().max(0.0);
                                h[r] = bounded(u).powi(2);
                                // tanh' is at most 1.
                                dh[r] = eu * (2.0 * bounded(u) + eu) + 1e-5 * h[r];
                                continue;
                            }
                        };
                        h[r] = silu(g) * u;
                        // silu' lies in (-0.1, 1.1); clamping moves nothing further.
                        dh[r] = 1.1 * eg * (u.abs() + eu) + silu(g).abs() * eu;
                    }
                    let h_steps: Vec<f64> = h
                        .chunks(32)
                        .zip(dh.chunks(32))
                        .map(|(b, d)| {
                            let largest: f64 = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                            (largest + d.iter().fold(0.0f64, |m, v| m.max(*v))) / 254.0
                        })
                        .collect();
                    for i in 0..hidden {
                        let row: &[f32] = &wd[i * ff..(i + 1) * ff];
                        let value: f64 = row.iter().zip(&h).map(|(a, b)| *a as f64 * b).sum();
                        let magnitude: f64 = row.iter().zip(&h).map(|(a, b)| (*a as f64 * b).abs()).sum();
                        let bound: f64 = row
                            .iter()
                            .enumerate()
                            .map(|(c, a)| (*a as f64).abs() * (dh[c] + h_steps[c / 32]))
                            .sum::<f64>()
                            + 1e-4 * magnitude
                            + 1e-6;
                        let g: f64 = got[(t * k + j) * hidden + i] as f64;
                        assert!(
                            (g - value).abs() <= bound,
                            "{gate:?} t={t} slot {j} row {i}: {g} vs {value} (bound {bound})"
                        );
                    }
                }
            }
        }
    });
}

/// Experts that would keep a device busy for too long at once are divided, which nobody
/// sees: a token gets what it gets among fewer tokens.
#[test]
fn experts_of_many_tokens_equal_those_of_fewer() {
    Fixture::each(|device| {
        // (Each of the two dispatches is more than one may be, not only the first.)
        let (n, hidden, ff): (usize, usize, usize) = (9216, 4096, 4096);
        let shape = ExpertShape { hidden, ff, gate_type: GGMLType::Q8_0, down_type: GGMLType::Q8_0 };
        let block =
            |i: usize| (0x1C00u16).to_le_bytes().into_iter().chain((0..32).map(move |j| (i * 37 + j * 101) as u8));
        let matrices: Vec<u8> = (0..3 * ff * hidden / 32).flat_map(|i| block(i + i / 4099)).collect();
        let bytes = matrices.len() / 3;
        let matrices = device.upload(&matrices).unwrap();
        let weights = ExpertWeights { gate: &matrices, up: &matrices, down: &matrices, offsets: [0, bytes, 2 * bytes] };
        let x = device.upload_f32(&Fixture::random(n * hidden, 3)).unwrap();
        let run = |bounds: &[usize]| -> Vec<f32> {
            let mut out = device.alloc(n * hidden * 4).unwrap();
            for part in bounds.windows(2) {
                let rows: Vec<usize> = (part[0]..part[1]).collect();
                let job = ExpertJob { weights, rows: &rows, targets: &rows };
                device.moe_experts(shape, &[job], &x, n, ExpertGate::SwiGLU { limit: None }, &mut out, n).unwrap();
            }
            out.download_f32(n * hidden).unwrap()
        };
        let (whole, parts) = (run(&[0, n]), run(&[0, n / 2, n]));
        let most = whole.iter().fold(0.0f32, |most, value| most.max(value.abs()));
        let apart = whole.iter().zip(&parts).fold(0.0f32, |most, (a, b)| most.max((a - b).abs()));
        assert!(most > 1e-3 && apart <= 1e-5 * most, "{apart} apart of {most}");
    });
}

#[test]
fn mixed_expert_rows_keep_route_order_and_reject_short_tables() {
    Fixture::each(|device| {
        let (n, k, width) = (2, 4, 67);
        let data = Fixture::random((k + 1) * n * width, 731);
        let mut slots = data.clone();
        let mut host = vec![None; n * k];
        for i in [1, 3, 4, 7] {
            host[i] = Some(&data[i * width..][..width]);
            slots[i * width..][..width].fill(f32::NAN);
        }
        let slots = device.upload_f32(&slots).unwrap();
        let full = device.upload_f32(&data).unwrap();
        for shared in [true, false] {
            let mut weights = Fixture::random(n * k + if shared { n } else { 0 }, 654);
            weights[3] = 0.0;
            let w = device.upload_f32(&weights).unwrap();
            let mut expected = device.zeros(n * width * 4).unwrap();
            device.moe_combine(&full, &w, shared, false, n, k, width, &mut expected).unwrap();
            let expected = expected.download_f32(n * width).unwrap();
            let mut output = device.upload_f32(&vec![-13.; n * width + 1]).unwrap();
            for held in [0, 1, 3, 5, 8] {
                let mut by_slot = vec![None; n * k];
                for i in 0..held {
                    by_slot[i] = Some(&data[i * width..][..width]);
                }
                device.moe_combine_rows(&full, &weights, &by_slot, shared, n, k, width, &mut output).unwrap();
                assert_eq!(output.download_f32(n * width).unwrap(), expected);
            }
            device.moe_combine_rows(&slots, &weights, &host, shared, n, k, width, &mut output).unwrap();
            let mut short = host.clone();
            short[7] = Some(&data[..width - 1]);
            assert!(device.moe_combine_rows(&slots, &weights, &short, shared, n, k, width, &mut output).is_err());
            assert!(device.moe_combine_rows(&slots, &weights, &host[..7], shared, n, k, width, &mut output).is_err());
            assert!(device.moe_combine_rows(&slots, &weights[..7], &host, shared, n, k, width, &mut output).is_err());
            assert!(
                device.moe_combine_rows(&slots, &weights, &host, shared, usize::MAX, 2, width, &mut output).is_err()
            );
            assert!(device.moe_combine_rows(&w, &weights, &host, shared, n, k, width, &mut output).is_err());
            let mut short_output = device.zeros((n * width - 1) * 4).unwrap();
            assert!(device.moe_combine_rows(&slots, &weights, &host, shared, n, k, width, &mut short_output).is_err());
            let result = output.download_f32(n * width + 1).unwrap();
            assert_eq!(&result[..n * width], expected);
            assert_eq!(result[n * width], -13.0);
        }
    });
}

#[test]
fn repeated_gather_indices_are_rejected_as_scatter_destinations() {
    Fixture::each(|device| {
        let input = device.upload_f32(&[1., 2., 3., 4., 5., 6.]).unwrap();
        let mut output = device.zeros(6 * 4).unwrap();
        let repeated = device.upload_rows(&[2, 0, 2], 3).unwrap();
        device.gather_rows(&input, &repeated, 2, &mut output).unwrap();
        let result = [5., 6., 1., 2., 5., 6.];
        assert_eq!(output.download_f32(6).unwrap(), result);
        assert!(device.scatter_rows(&input, &repeated, 2, &mut output).is_err());
        assert_eq!(output.download_f32(6).unwrap(), result);
        let distinct = device.upload_rows(&[2, 0, 1], 3).unwrap();
        device.scatter_rows(&input, &distinct, 2, &mut output).unwrap();
        assert_eq!(output.download_f32(6).unwrap(), [3., 4., 5., 6., 1., 2.]);
    });
}
