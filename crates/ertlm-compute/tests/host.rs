use ertlm_compute::host::indexer::PositionLists;
use ertlm_compute::operands::{AttentionInput, AttentionShape};
use ertlm_compute::{Backend, HostBackend, HostKernels, Ops, Rope};
use ertlm_quant::Dot;
use half::f16;

#[test]
fn tiled_attention_matches_full_softmax_with_and_without_a_sink() {
    let d: usize = 137;
    let count: usize = 263;
    let query: Vec<f32> = (0..d).map(|i| (i as f32 * 0.17).cos()).collect();
    let keys: Vec<Vec<f16>> =
        (0..count).map(|p| query.iter().map(|q| f16::from_f32(q * (p as f32 - 130.0) / 4.0)).collect()).collect();
    let values: Vec<Vec<f16>> =
        (0..count).map(|p| (0..d).map(|i| f16::from_f32(((p * d + i) as f32 * 0.3).sin())).collect()).collect();
    // The maximum increases across tiles, and the selected rows are sparse.
    let selected: Vec<usize> = (0..count).filter(|p| p % 3 != 1).collect();
    let scores: Vec<f64> = selected
        .iter()
        .map(|&p| query.iter().zip(&keys[p]).map(|(q, k)| *q as f64 * k.to_f64()).sum::<f64>() / (d as f64).sqrt())
        .collect();
    for sink in [None, Some(0.0), Some(90.0)] {
        let max: f64 = scores.iter().copied().fold(sink.map(f64::from).unwrap_or(f64::NEG_INFINITY), f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let total: f64 = weights.iter().sum::<f64>() + sink.map(|s| (s as f64 - max).exp()).unwrap_or(0.0);
        let mut output: Vec<f32> = vec![0.0; d];
        Ops::attention_f16(
            &Dot::default(),
            &query,
            selected.iter().map(|&p| (keys[p].as_slice(), values[p].as_slice())),
            sink,
            &mut output,
        );
        for (i, got) in output.iter().enumerate() {
            let expected: f64 = selected.iter().zip(&weights).map(|(&p, w)| w * values[p][i].to_f64() / total).sum();
            assert!((*got as f64 - expected).abs() < 2e-5, "{i}: {got} vs {expected}");
        }
    }
}

#[test]
fn attention_can_have_an_initial_tile_with_zero_mass() {
    let key: [f16; 1] = [f16::from_f32(-2.0)];
    let zero = [f16::ZERO];
    let value = [f16::from_f32(3.0)];
    let rows = std::iter::repeat_n((key.as_slice(), zero.as_slice()), 64)
        .chain(std::iter::once((zero.as_slice(), value.as_slice())));
    let mut out = [0.0];
    Ops::attention_f16(&Dot::default(), &[f32::MAX], rows, Some(f32::NEG_INFINITY), &mut out);
    assert_eq!(out, [3.0]);
}

#[test]
fn attention_is_causal_and_cache_pages_can_be_forked_and_truncated() {
    let backend: HostBackend = HostBackend::new(HostKernels::new(2));
    let mut cache = backend.kv_cache(1).unwrap();
    let shape = AttentionShape { n: 2, start: 0, heads: 1, kv_heads: 1, head_dim: 1 };
    let future = PositionLists { width: 1, positions: vec![1, 1] };
    let mut out = vec![0.0; 2];
    assert!(
        backend
            .gated_attention(
                AttentionInput {
                    shape,
                    query_gate: &vec![0.0; 4],
                    keys: &vec![0.0; 2],
                    values: &vec![1.0; 2],
                    selection: Some(&future),
                },
                &mut cache,
                &mut out
            )
            .is_err()
    );
    assert_eq!(cache.len(), 0);

    let n: usize = 270;
    let mut out = vec![0.0; n];
    let values: Vec<f32> = (0..n).map(|p| p as f32).collect();
    backend
        .gated_attention(
            AttentionInput {
                shape: AttentionShape { n, ..shape },
                query_gate: &vec![0.0; n * 2],
                keys: &vec![0.0; n],
                values: &values,
                selection: None,
            },
            &mut cache,
            &mut out,
        )
        .unwrap();
    for (p, value) in out.iter().enumerate() {
        assert!((*value - p as f32 / 4.0).abs() < 1e-4);
    }
    let mut fork = backend.fork_kv_cache(&cache).unwrap();
    backend.truncate_kv_cache(&mut fork, 253).unwrap();
    let mut out = vec![0.0; 7];
    backend
        .gated_attention(
            AttentionInput {
                shape: AttentionShape { n: 7, start: 253, ..shape },
                query_gate: &vec![0.0; 14],
                keys: &vec![0.0; 7],
                values: &vec![1000.0; 7],
                selection: None,
            },
            &mut fork,
            &mut out,
        )
        .unwrap();
    for (i, value) in out.iter().enumerate() {
        let expected: f32 = (252.0 * 253.0 / 2.0 + 1000.0 * (i + 1) as f32) / (254 + i) as f32 * 0.5;
        assert!((*value - expected).abs() < 1e-4);
    }
    assert_eq!(cache.len(), n);
    assert_eq!(fork.len(), 260);
}

#[test]
fn rope_coefficients_match_independent_rotation() {
    for rope in [Rope::new(8, 10000.0), Rope::interleaved(8, 10000.0, 2)] {
        for inverse in [false, true] {
            let mut head: Vec<f32> = (0..12).map(|p| p as f32 - 3.0).collect();
            let mut expected = head.clone();
            for (i, &frequency) in rope.inverse_frequencies().iter().enumerate() {
                let (x, y) = rope.pair(i);
                let angle: f32 = 129.0 * frequency * if inverse { -1.0 } else { 1.0 };
                expected[x] = head[x] * angle.cos() - head[y] * angle.sin();
                expected[y] = head[x] * angle.sin() + head[y] * angle.cos();
            }
            let mut coefficients = vec![(0.0, 0.0); 4];
            rope.coefficients(129, inverse, &mut coefficients);
            rope.apply_coefficients(&mut head, &coefficients);
            assert!(head.iter().zip(expected).all(|(a, b)| (*a - b).abs() < 1e-6));
        }
    }
}

#[test]
fn exp_is_within_its_stated_error_over_its_whole_range() {
    use ertlm_compute::Ops;
    let mut worst: f64 = 0.0;
    let mut x: f32 = Ops::EXP_MIN;
    while x <= Ops::EXP_MAX {
        let exact: f64 = (x as f64).exp();
        worst = worst.max(((Ops::exp(x) as f64 - exact) / exact).abs());
        x += 0.000_913;
    }
    assert!(worst <= 2e-7, "relative error {worst}");
    for x in [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.5 * std::f32::consts::LN_2,
        -0.5 * std::f32::consts::LN_2,
        Ops::EXP_MIN,
        Ops::EXP_MAX,
    ] {
        let exact: f64 = (x as f64).exp();
        assert!(((Ops::exp(x) as f64 - exact) / exact).abs() <= 2e-7, "exp({x})");
    }
    assert_eq!(Ops::exp(0.0), 1.0);
    // Outside the range: nothing, everything, and no number.
    assert_eq!(Ops::exp(Ops::EXP_MIN - 0.001), 0.0);
    assert_eq!(Ops::exp(f32::NEG_INFINITY), 0.0);
    assert_eq!(Ops::exp(Ops::EXP_MAX + 0.001), f32::INFINITY);
    assert_eq!(Ops::exp(f32::INFINITY), f32::INFINITY);
    assert!(Ops::exp(f32::NAN).is_nan());
}

#[test]
fn grouped_prefill_matches_causal_reads_across_a_partial_page() {
    let shape = AttentionShape { n: 141, start: 231, heads: 6, kv_heads: 2, head_dim: 64 };
    let width = shape.kv_heads * shape.head_dim;
    let data = |n: usize, f: f32| (0..n).map(|t| (t as f32 * f).sin()).collect::<Vec<_>>();
    let prefix = data(shape.start * width, 0.123);
    let keys = data(shape.n * width, 0.75);
    let mut values = data(shape.n * width, 0.65);
    let output = shape.heads * shape.n * shape.head_dim;
    let queries = data(output * 2, 0.027);
    let run = |exact, v: &Vec<f32>| {
        let b = HostBackend::new(HostKernels::new(2).exact(exact));
        let mut cache = b.kv_cache(width).unwrap();
        b.store_kv(AttentionShape { start: 0, n: shape.start, ..shape }, &prefix, &prefix, &mut cache).unwrap();
        let mut out = vec![0.0; output];
        b.gated_attention(
            AttentionInput { shape, query_gate: &queries, keys: &keys, values: v, selection: None },
            &mut cache,
            &mut out,
        )
        .unwrap();
        assert_eq!(cache.len(), shape.start + shape.n);
        out
    };
    let reference = run(true, &values);
    let fast = run(false, &values);
    let close = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 2e-5, "{x} vs {y}");
        }
    };
    close(&reference, &fast);
    *values.last_mut().unwrap() = f32::NAN;
    let earlier = output - shape.heads * shape.head_dim;
    close(&reference[..earlier], &run(false, &values)[..earlier]);
}

#[test]
fn invalid_geometry_leaves_the_cache_and_destination_untouched() {
    use ertlm_compute::operands::{HeadLayout, HeadNorm};
    let b = HostBackend::new(HostKernels::new(1));
    let shape = AttentionShape { n: 2, start: 0, heads: 2, kv_heads: 1, head_dim: 2 };
    let mut cache = b.kv_cache(2).unwrap();
    let src = vec![0.0; 4];
    let mut dst = vec![3.0; 4];
    assert!(b.kv_cache(usize::MAX).is_err());
    assert!(b.kv_cache(0).is_err());
    assert!(b.zeros(usize::MAX).is_err());
    assert!(b.slice(&src, usize::MAX, 2).is_err());
    assert!(b.copy_columns(&src, 2, 1, &mut dst, 2, 0, 2, 2).is_err());
    assert!(b.copy_columns(&src, 2, 0, &mut dst, 2, usize::MAX, 2, 1).is_err());
    assert!(b.rms_norm(&src, &vec![], 1e-6, &mut dst).is_err());
    assert!(b.group_rms_norm(&src, &vec![], 2, 1e-6, &mut dst).is_err());
    assert!(b.scale_rows(&mut vec![], &src).is_err());
    let layout = HeadLayout { n: 2, row: usize::MAX, heads: 1, stride: 2, offset: 0, width: 2 };
    assert!(b.heads(&mut dst, layout, HeadNorm::None, None).is_err());
    for invalid in [
        AttentionShape { start: 1, ..shape },
        AttentionShape { n: usize::MAX, ..shape },
        AttentionShape { kv_heads: 2, ..shape },
    ] {
        assert!(b.store_kv(invalid, &src, &src, &mut cache).is_err());
    }
    assert!(b.store_kv(shape, &src, &vec![], &mut cache).is_err());
    assert_eq!(cache.len(), 0);
    assert_eq!(dst, [3.0; 4]);
    b.store_kv(shape, &src, &src, &mut cache).unwrap();
    assert_eq!(cache.len(), 2);
}

#[test]
fn indexer_rejects_a_changed_block_size_or_empty_selection_before_append() {
    use ertlm_compute::host::indexer::BlockIndexer;
    use ertlm_compute::operands::BlockSelectShape;
    assert_eq!(BlockIndexer::default().len(), 0);
    assert_eq!(BlockIndexer::default().blocks(), 0);
    let b = HostBackend::new(HostKernels::new(1));
    let shape = BlockSelectShape { n: 3, start: 0, heads: 1, dim: 4, block: 2, top_blocks: 1, eps: 1e-6 };
    let mut cache = b.indexer_cache(&shape).unwrap();
    let rope = Rope::new(4, 10000.0);
    let q = vec![0.125; 12];
    let norm = vec![1.0; 4];
    b.select_blocks(&q, &q, shape, &norm, &rope, &mut cache).unwrap();
    let next = BlockSelectShape { start: 3, ..shape };
    for bad in [
        BlockSelectShape { block: 1, ..next },
        BlockSelectShape { top_blocks: 0, ..next },
        BlockSelectShape { top_blocks: usize::MAX, ..next },
        BlockSelectShape { n: usize::MAX, ..next },
    ] {
        assert!(b.select_blocks(&q, &q, bad, &norm, &rope, &mut cache).is_err());
        assert_eq!((cache.len(), cache.blocks()), (3, 1));
    }
    assert!(b.truncate_indexer_cache(&mut cache, 1, 1).is_err());
    b.select_blocks(&q, &q, next, &norm, &rope, &mut cache).unwrap();
    assert_eq!((cache.len(), cache.blocks()), (6, 3));
}

#[test]
fn hyper_connections_reject_unrepresentable_or_empty_shapes_before_writing() {
    let cpu = HostBackend::new(HostKernels::new(1));
    let mut out = vec![9.0, 1.0];
    assert!(cpu.hyper_mix(&vec![], &vec![], 1, usize::MAX, &mut out).is_err());
    assert_eq!(out, [9.0, 1.0]);
    assert!(cpu.hyper_mix(&vec![], &vec![], 1, 4, &mut vec![]).is_err());
    assert!(cpu.hyper_combine(&mut out, &vec![0.0, 0.0], &vec![], usize::MAX).is_err());
    assert_eq!(out, [9.0, 1.0]);
}

#[test]
fn short_attention_matches_each_visible_prefix_across_dispatch_and_reduction_boundaries() {
    let backend = HostBackend::new(HostKernels::new(4));
    let d = 128;
    let n = 5;
    let data = |len, seed| (0..len).map(|i| ((i * 97 + seed) % 257) as f32 * 0.018 - 2.0).collect::<Vec<_>>();
    let keys = data(n * d, 11usize);
    let values = data(n * d, 97);
    for (heads, start) in [(4, 381), (4, 1021), (4, 8190), (6, 381), (6, 510), (6, 1022), (6, 8190)] {
        let queries = data(n * 2 * heads * d, 55);
        let shape = AttentionShape { n, start, heads, kv_heads: 1, head_dim: d };
        let mut prefix = backend.kv_cache(d).unwrap();
        backend
            .store_kv(
                AttentionShape { n: start, start: 0, ..shape },
                &data(start * d, 73),
                &data(start * d, 89),
                &mut prefix,
            )
            .unwrap();
        let run = |step| {
            let mut cache = backend.fork_kv_cache(&prefix).unwrap();
            let mut output = vec![];
            for t in (0..n).step_by(step) {
                let mut y = vec![0.0; step * heads * d];
                backend
                    .gated_attention(
                        AttentionInput {
                            shape: AttentionShape { n: step, start: start + t, ..shape },
                            query_gate: &queries[t * 2 * heads * d..][..step * 2 * heads * d].to_vec(),
                            keys: &keys[t * d..][..step * d].to_vec(),
                            values: &values[t * d..][..step * d].to_vec(),
                            selection: None,
                        },
                        &mut cache,
                        &mut y,
                    )
                    .unwrap();
                output.extend(y.into_iter().map(f32::to_bits));
            }
            output
        };
        assert_eq!(run(n), run(1), "{heads} heads, prefix of {start} tokens");
    }
}

#[test]
fn grouped_decode_matches_independent_heads_and_is_schedule_independent() {
    for (start, d, group) in
        [(383, 128, 6), (522, 256, 6), (1539, 256, 6), (8210, 128, 6), (1023, 128, 4), (1037, 256, 8), (8210, 128, 4)]
    {
        let shape = AttentionShape { n: 1, start, heads: group * 2, kv_heads: 2, head_dim: d };
        let width = shape.kv_heads * d;
        let data = |n: usize, f: f32| (0..n).map(|i| (i as f32 * f).sin()).collect::<Vec<_>>();
        let mut prefix = data(start * width, 0.109);
        let values = data(start * width, 0.397);
        let mut queries = data(2 * shape.heads * d, 0.273);
        queries[..d].fill(0.0);
        // Changing maxima across pages, including in a short last part.
        for p in (0..start).step_by(256) {
            for i in 0..d {
                prefix[p * width + i] = queries[2 * d + i] * (p as f32 / 512.0);
            }
        }
        let k = data(width, 0.012);
        let v = data(width, 0.19);
        let run = |exact, workers| {
            let b = HostBackend::new(HostKernels::new(workers).exact(exact));
            let mut cache = b.kv_cache(width).unwrap();
            b.store_kv(AttentionShape { n: start, start: 0, ..shape }, &prefix, &values, &mut cache).unwrap();
            let mut out = vec![0.0; shape.heads * d];
            b.gated_attention(
                AttentionInput { shape, query_gate: &queries, keys: &k, values: &v, selection: None },
                &mut cache,
                &mut out,
            )
            .unwrap();
            out
        };
        let actual = run(false, 4);
        assert_eq!(actual, run(false, 2));
        for (got, want) in actual.into_iter().zip(run(true, 2)) {
            assert!((got - want).abs() < 5e-5, "length {}, head width {d}: {got} vs {want}", start + 1);
        }
    }
}

#[test]
#[should_panic(expected = "input dimensions")]
fn input_dimensions_cannot_wrap_to_zero() {
    HostKernels::new(1).input(&[], usize::MAX / 2 + 1, 2);
}

#[test]
fn prepared_products_follow_the_current_input_and_precision() {
    use ertlm_compute::Matrix;
    use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFWriter};
    use ertlm_quant::{CPUFeatures, GGMLType};
    use std::sync::Arc;

    const D: usize = 256;
    let ty = GGMLType::Q8_0;
    let weights: Vec<f32> = (0..D * D).map(|i| (i % 53) as f32 * 0.02 - 0.38).collect();
    let mut bytes = vec![0; ty.row_bytes(weights.len() as u64).unwrap() as usize];
    ty.quantize(&weights, &mut bytes).unwrap();
    let mut writer = GGUFWriter::new();
    writer.set("general.architecture", ertlm_gguf::GGUFValue::String("test".into()));
    writer.tensor("w", &[D as u64, D as u64], ty, bytes).unwrap();
    let path = std::env::temp_dir().join(format!("ertlm-products-{}.gguf", std::process::id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    writer.write_to(&mut file).unwrap();
    drop(file);
    let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let split = Arc::new(split);
    let matrix = Matrix::new(&split, split.tensor("w").unwrap(), D, D).unwrap();
    let cpu = HostKernels::new(2);
    let exact = HostKernels::new(2).exact(true);
    let q16 = HostKernels::new(2).q16(true);
    for n in [1, 2, 3, 4, 5, 8, 20, 131] {
        let x: Vec<f32> = (0..D * n).map(|i| (i % 71) as f32 * 0.015 - 0.67).collect();
        let zeros = vec![0.0; x.len()];
        let mut input = cpu.input(&x, n, D);
        let mut out = vec![f32::NAN; x.len()];
        cpu.matmul_input(&matrix, &input, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if n == 131 {
            use ertlm_compute::{Backend, HostBackend};
            // Three workers split 256 weight rows into unequal panels.
            let backend = HostBackend::new(HostKernels::new(3));
            let mut actual = vec![f32::NAN; n * D];
            backend.matmuls(&x, n, &mut [(&matrix, &mut actual)]).unwrap();
            let mut row = vec![0.0; D];
            for i in 0..D {
                matrix.decode_row(i, &mut row);
                for (t, token) in x.as_chunks::<D>().0.iter().enumerate() {
                    let reference: f64 = token.iter().zip(&row).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                    assert!((f64::from(actual[t * D + i]) - reference).abs() < 1e-5);
                }
            }
        }
        if n == 131 && CPUFeatures::detect().avx2_fma {
            // Two independent projections can be submitted to the same
            // worker pool before either has packed the shared input.
            let shared = cpu.input(&x, n, D);
            let apply = || {
                let mut values = vec![0.0; x.len()];
                cpu.matmul_input(&matrix, &shared, &mut values);
                assert_eq!(out, values);
            };
            cpu.install(|| rayon::join(apply, apply));
            let mut row = [0.0; D];
            for i in 0..D {
                matrix.decode_row(i, &mut row);
                for (t, v) in x.as_chunks::<D>().0.iter().enumerate() {
                    let expected = v.iter().zip(row).fold(0.0, |s, (a, b)| a.mul_add(b, s));
                    assert_eq!(out[t * D + i], expected);
                }
            }
        }
        if n == 1 {
            let mut expected = vec![0.0; D];
            exact.matmul(&matrix, &x, n, &mut expected);
            let error = |o: &[f32]| o.iter().zip(&expected).map(|(x, y)| (x - y).abs()).sum::<f32>();
            let q8_error = error(&out);
            q16.matmul_input(&matrix, &input, &mut out);
            if CPUFeatures::detect().avx2_fma {
                // The fused AVX2 dot moves the scale outside each 32-value
                // partial. The exact path multiplies the decoded floats.
                assert!(q8_error < 1e-5 * D as f32);
                assert_eq!(error(&out), q8_error);
            } else {
                assert!(error(&out) < q8_error * 0.025);
            }
            let mut serial = vec![0.0; D];
            HostKernels::new(1).q16(true).serial_work(usize::MAX).matmul_input(&matrix, &input, &mut serial);
            assert_eq!(serial, out);
            exact.matmul_input(&matrix, &input, &mut out);
            assert_eq!(out, expected);
            HostKernels::new(2).q16(true).exact(true).matmul_input(&matrix, &input, &mut out);
            assert_eq!(out, expected);
        }
        if n <= 20 {
            use ertlm_compute::{Ops, SwiGLUJob};
            let jobs = [1, n, 2.min(n)].map(|count| SwiGLUJob {
                gate: &matrix,
                up: &matrix,
                down: &matrix,
                n: count,
                x: &x[..count * D],
            });
            for limit in [None, Some(0.5)] {
                let results = cpu.swiglu_experts(&jobs, limit);
                for (j, y) in jobs.iter().zip(results) {
                    let mut h = vec![0.0; D * j.n];
                    cpu.matmul(&matrix, j.x, j.n, &mut h);
                    for v in &mut h {
                        *v = match limit {
                            Some(l) => Ops::silu(v.min(l)) * v.clamp(-l, l),
                            None => Ops::silu(*v) * *v,
                        };
                    }
                    let mut reference = vec![0.0; D * j.n];
                    cpu.matmul(&matrix, &h, j.n, &mut reference);
                    assert_eq!(reference, y);
                }
            }
            if CPUFeatures::detect().avx2_fma {
                let mut row = [0.0; D];
                for i in 0..D {
                    matrix.decode_row(i, &mut row);
                    for (t, token) in x.as_chunks::<D>().0.iter().enumerate() {
                        let expected = token.iter().zip(&row).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
                        assert!((out[t * D + i] as f64 - expected).abs() < 1e-5);
                    }
                }
            }
        }
        input.x = &zeros;
        q16.matmul_input(&matrix, &input, &mut out);
        assert_eq!(out, zeros);
        cpu.matmul_input(&matrix, &input, &mut out);
        assert_eq!(out, zeros);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn packed_projections_accumulate_panels_and_share_a_partial_token_tile() {
    use ertlm_compute::Matrix;
    use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
    use ertlm_quant::{CPUFeatures, GGMLType};
    use std::sync::Arc;

    if !CPUFeatures::detect().avx2_fma {
        return;
    }
    const ROWS: usize = 272;
    const COLS: usize = 768;
    let mut writer = GGUFWriter::new();
    writer.set("general.architecture", GGUFValue::String("test".into()));
    let types = [GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::Q8_0];
    for ty in types {
        let block = ty.layout().bytes;
        let mut bytes = vec![0; ROWS * ty.row_bytes(COLS as u64).unwrap() as usize];
        for (i, b) in bytes.chunks_exact_mut(block).enumerate() {
            for (j, x) in b.iter_mut().enumerate() {
                *x = (i * 173 + j * 83 + i / 257) as u8;
            }
            match ty {
                GGMLType::Q8_0 => {
                    let scale = [0x2113u16, 0, 0x8001, 0xa108, 0x03ff, 0x0400, 0x8101][i % 7];
                    b[..2].copy_from_slice(&scale.to_le_bytes());
                }
                GGMLType::Q6_K => {
                    let scale = [0x9401u16, 0x1423, 0x01, 0x81a3, 0x7800][i % 5];
                    b[208..].copy_from_slice(&scale.to_le_bytes());
                }
                _ => {
                    let fields = [0x1423u16, 0xa211, 0x8001, 0x7bff, 0x1, 0];
                    b[..2].copy_from_slice(&fields[i % fields.len()].to_le_bytes());
                    b[2..4].copy_from_slice(&fields[(i / 17) % fields.len()].to_le_bytes());
                }
            }
        }
        writer.tensor(ty.name(), &[COLS as u64, ROWS as u64], ty, bytes).unwrap();
    }
    let path = std::env::temp_dir().join(format!("ertlm-panels-{}.gguf", std::process::id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    writer.write_to(&mut file).unwrap();
    drop(file);
    let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let split = Arc::new(split);
    let cpu = HostKernels::new(3);
    for n in [16, 17, 23, 32, 33, 63, 127, 128, 131] {
        let x: Vec<f32> = (0..COLS * n).map(|i| (i % 73) as f32 * 0.015 - 0.67).collect();
        let input = cpu.input(&x, n, COLS);
        for ty in types {
            let w = Matrix::new(&split, split.tensor(ty.name()).unwrap(), COLS, ROWS).unwrap();
            let mut out = vec![f32::NAN; ROWS * n];
            cpu.matmul_input(&w, &input, &mut out);
            assert!(out.iter().all(|x| x.is_finite()));
            let mut row = [0.0; COLS];
            for r in [0, 1, 7, 8, 15, 16, 127, 128, ROWS - 1] {
                w.decode_row(r, &mut row);
                for (t, token) in x.as_chunks::<COLS>().0.iter().enumerate() {
                    let expected = token.iter().zip(row).fold(0.0, |s, (a, b)| a.mul_add(b, s));
                    assert_eq!(out[t * ROWS + r], expected, "{ty} {t} {r}");
                }
            }
        }
    }
}

// Short verifier windows must not change the reduction order of the
// small floating-point projections that control recurrent-state decay.
#[test]
fn short_products_match_each_token_including_float_gate_weights() {
    use ertlm_compute::Matrix;
    use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFWriter};
    use ertlm_quant::GGMLType;
    use std::sync::Arc;

    const D: usize = 1024;
    const R: usize = 9;
    let mut writer = GGUFWriter::new();
    writer.set("general.architecture", ertlm_gguf::GGUFValue::String("test".into()));
    let mut seed = 517u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32) as f32 * 1e-9
    };
    let w: Vec<f32> = (0..R * D).map(|_| sample()).collect();
    let kinds =
        [GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K];
    for ty in kinds {
        let mut bytes = vec![0; ty.row_bytes((R * D) as u64).unwrap() as usize];
        if matches!(ty, GGMLType::Q4_K | GGMLType::Q5_K | GGMLType::Q6_K) {
            for (i, b) in bytes.chunks_exact_mut(ty.layout().bytes).enumerate() {
                for (k, x) in b.iter_mut().enumerate() {
                    *x = (i * 431 + k * 31 + i * k) as u8;
                }
                if ty == GGMLType::Q6_K {
                    b[208..210].copy_from_slice(&[7, 0x10]);
                } else {
                    b[..4].copy_from_slice(&[19, 0x17, 32, 0x12]);
                }
            }
        } else {
            ty.quantize(&w, &mut bytes).unwrap();
        }
        writer.tensor(&ty.to_string(), &[D as u64, R as u64], ty, bytes).unwrap();
    }
    let path = std::env::temp_dir().join(format!("ertlm-verify-rows-{}.gguf", std::process::id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    writer.write_to(&mut file).unwrap();
    drop(file);
    let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let split = Arc::new(split);
    let x: Vec<f32> = (0..D * 15).map(|_| sample()).collect();
    for cpu in [HostKernels::new(2), HostKernels::new(2).q16(true), HostKernels::new(1).exact(true)] {
        for ty in kinds {
            let matrix = Matrix::new(&split, split.tensor(&ty.to_string()).unwrap(), D, R).unwrap();
            let mut expected = vec![0.0f32; R * 15];
            for (v, row) in x.as_chunks::<D>().0.iter().zip(expected.as_chunks_mut::<R>().0) {
                cpu.matmul(&matrix, v, 1, row);
            }
            for n in [2, 3, 4, 5, 6, 7, 8, 9, 15] {
                let mut got = vec![f32::NAN; n * R];
                cpu.matmul(&matrix, &x[..n * D], n, &mut got);
                for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty} {n} {i} {a} vs {b}");
                }
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn simultaneous_projections_accumulate_partial_k_panels_and_overwrite_old_results() {
    use ertlm_compute::Matrix;
    use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
    use ertlm_quant::GGMLType;
    use std::sync::Arc;

    let (cols, rows) = (4096 + 256, 259);
    let ty = GGMLType::Q4_K;
    let stride = ty.row_bytes(cols as u64).unwrap() as usize;
    let mut bytes = vec![0; rows * stride];
    for (r, row) in bytes.chunks_exact_mut(stride).enumerate() {
        for (i, block) in row.chunks_exact_mut(ty.layout().bytes).enumerate() {
            let factor = if i == 16 { -2.0 } else { 1.0 };
            block[..2].copy_from_slice(&f16::from_f32(factor).to_le_bytes());
            block[4..8].fill(1);
            block[12..16].fill(1);
            block[16..].fill(0x11 * (r % 13 + 1) as u8);
        }
    }
    let mut writer = GGUFWriter::new();
    writer.set("general.architecture", GGUFValue::String("test".into()));
    writer.tensor("panels", &[cols as u64, rows as u64], ty, bytes).unwrap();
    let path = std::env::temp_dir().join(format!("ertlm-panels-{}.gguf", std::process::id()));
    writer.write_to(&mut std::fs::File::create_new(&path).unwrap()).unwrap();
    let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
    std::fs::remove_file(path).unwrap();
    let split = Arc::new(split);
    let matrix = Matrix::new(&split, split.tensor("panels").unwrap(), cols, rows).unwrap();
    let suffix = matrix.rows_view(2..rows);
    let cpu = HostBackend::new(HostKernels::new(3));
    for n in [33, 131, 32] {
        let x: Vec<f32> = (0..cols * n).map(|i| [1.0, -0.5, 2.0][i / cols % 3]).collect();
        let mut a = vec![f32::NAN; n * rows];
        let mut b = vec![-31.0; n * (rows - 2)];
        cpu.matmuls(&x, n, &mut [(&matrix, &mut a), (&suffix, &mut b)]).unwrap();
        for (t, panel) in a.chunks_exact(rows).enumerate() {
            for (i, &actual) in panel.iter().enumerate() {
                assert_eq!(actual, (4096.0 - 2.0 * 256.0) * (i % 13 + 1) as f32 * x[t * cols]);
            }
            assert_eq!(&panel[2..], &b[t * (rows - 2)..][..rows - 2]);
        }
    }
}
