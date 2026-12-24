//! The GPU kernels against ertlm-quant's CPU decoders (which equal ggml's bit
//! for bit). Skipped, with a message, when the machine has no GPU.

#![cfg(any(feature = "hip", feature = "cuda"))]

use std::sync::Arc;

use ertlm_gpu::{
    AttentionShape, BlockSelection, DeviceBuffer, DeviceRoutes, ExpertGating, ExpertJob, ExpertLists, ExpertRouting,
    ExpertShape, ExpertWeights, GPU, IndexRope, KVType, PagePool, PagedIndexer, PagedKV, PinnedSource,
};
use ertlm_quant::GGMLType;

struct Fixture {
    element_type: GGMLType,
    blocks: Vec<u8>,
    count: usize,
}

impl Fixture {
    /// ertlm-quant's random blocks of every type (see its ggml_reference.rs).
    fn all() -> Vec<Fixture> {
        let data: &[u8] = include_bytes!("../../ertlm-quant/tests/data/ggml_dequant.bin");
        let word = |at: usize| -> u32 { u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) };
        let mut out: Vec<Fixture> = Vec::new();
        let mut at: usize = 0;
        while at < data.len() {
            let element_type: GGMLType = GGMLType::from_id(word(at)).unwrap();
            let (n_blocks, block_bytes, n_elements) =
                (word(at + 4) as usize, word(at + 8) as usize, word(at + 12) as usize);
            at += 16;
            out.push(Fixture { element_type, blocks: data[at..at + n_blocks * block_bytes].to_vec(), count: n_blocks });
            at += n_blocks * block_bytes + n_elements * 4;
        }
        out
    }

    fn gpu() -> Option<Arc<GPU>> {
        match GPU::devices() {
            Ok(devices) if !devices.is_empty() => {
                let gpu = GPU::open(0).unwrap();
                assert!(
                    std::env::var_os("ERTLM_REQUIRE_MATRIX_CORES").is_none() || gpu.matrix_cores(),
                    "dense matrix instructions were required but the compiled probe did not enable them"
                );
                Some(gpu)
            }
            _ => {
                assert!(
                    std::env::var_os("ERTLM_REQUIRE_GPU").is_none()
                        && std::env::var_os("ERTLM_REQUIRE_MATRIX_CORES").is_none(),
                    "a GPU was required but could not be opened"
                );
                eprintln!("no GPU: skipping");
                None
            }
        }
    }

    fn random(n: usize, seed: u64) -> Vec<f32> {
        let mut s: u64 = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
            })
            .collect()
    }
}

#[test]
fn decoding_equals_the_cpu() {
    let Some(gpu) = Fixture::gpu() else { return };
    let mut covered: Vec<GGMLType> = Vec::new();
    for f in Fixture::all() {
        if !GPU::supports_type(f.element_type.id()) {
            continue;
        }
        covered.push(f.element_type);
        let elements: usize = f.element_type.layout().elements;
        let mut expected: Vec<f32> = vec![0.0; f.count * elements];
        f.element_type.dequantize(&f.blocks, &mut expected).unwrap();
        let weights: DeviceBuffer = gpu.upload(&f.blocks).unwrap();
        let mut out: DeviceBuffer = gpu.alloc(expected.len() * 4).unwrap();
        gpu.dequantize(f.element_type.id(), &weights, f.count, &mut out).unwrap();
        let got: Vec<f32> = out.download_f32(expected.len()).unwrap();
        for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
            let same: bool =
                g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()) || (g - e).abs() <= 1e-6 * e.abs();
            assert!(same, "{} element {i}: gpu {g}, cpu {e}", f.element_type);
        }
    }
    use GGMLType::*;
    for t in [F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, MXFP4] {
        assert!(covered.contains(&t), "{t} not covered by the fixture");
    }
}

#[test]
fn products_equal_the_exact_sum() {
    let Some(gpu) = Fixture::gpu() else { return };
    for f in Fixture::all() {
        if !GPU::supports_type(f.element_type.id()) {
            continue;
        }
        let layout = f.element_type.layout();
        // Rows of whole blocks, at least 64 values, with finite values only.
        let per_row: usize = 64usize.div_ceil(layout.elements).max(1);
        let columns: usize = per_row * layout.elements;
        if !columns.is_multiple_of(8) && layout.elements > 1 {
            continue;
        }
        let row_bytes: usize = per_row * layout.bytes;
        let mut rows: Vec<(Vec<u8>, Vec<f32>)> = Vec::new();
        for bytes in f.blocks.chunks_exact(row_bytes) {
            let mut values: Vec<f32> = vec![0.0; columns];
            f.element_type.dequantize(bytes, &mut values).unwrap();
            if values.iter().all(|v| v.is_finite() && v.abs() < 1e4) {
                rows.push((bytes.to_vec(), values));
            }
        }
        if rows.is_empty() {
            continue;
        }
        let weights: Vec<u8> = rows.iter().flat_map(|(b, _)| b.clone()).collect();
        let w: DeviceBuffer = gpu.upload(&weights).unwrap();
        for n in [1usize, 3, 70] {
            let x: Vec<f32> = Fixture::random(n * columns, 7 + n as u64);
            let xb: DeviceBuffer = gpu.upload_f32(&x).unwrap();
            let mut out: DeviceBuffer = gpu.zeros(n * rows.len() * 4).unwrap();
            gpu.matmul(f.element_type.id(), &w, rows.len(), columns, row_bytes, &xb, n, &mut out).unwrap();
            let got: Vec<f32> = out.download_f32(n * rows.len()).unwrap();
            for t in 0..n {
                for (r, (_, values)) in rows.iter().enumerate() {
                    let terms = values.iter().zip(&x[t * columns..(t + 1) * columns]);
                    let exact: f64 = terms.clone().map(|(a, b)| *a as f64 * *b as f64).sum();
                    let magnitude: f64 = terms.map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                    let g: f64 = got[t * rows.len() + r] as f64;
                    // Products over many tokens may run on matrix cores, which
                    // round both inputs to f16 (2^-11 each), or for Q8_0
                    // quantize the activations to 8 bits per 32 values (scale
                    // max|x| / 127, rounded to nearest): each value moves by at
                    // most half a step, max|x| / 254 of its block.
                    let many: bool = n > GPU::EXPERT_TOKENS;
                    let relative: f64 = if many { 1e-3 } else { 1e-4 };
                    let quantized: f64 = if many && f.element_type == GGMLType::Q8_0 {
                        let xs: &[f32] = &x[t * columns..(t + 1) * columns];
                        values
                            .chunks(32)
                            .zip(xs.chunks(32))
                            .map(|(a, b)| {
                                let step: f64 = b.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64)) / 254.0;
                                step * a.iter().map(|v| v.abs() as f64).sum::<f64>()
                            })
                            .sum()
                    } else {
                        0.0
                    };
                    assert!(
                        (g - exact).abs() <= relative * magnitude + quantized + 1e-6,
                        "{} n={n} t={t} r={r}: {g} vs {exact}",
                        f.element_type
                    );
                }
            }
        }
    }
}

/// Products of many tokens whose activations lie far outside f16's range
/// or deep in its subnormals (matrix cores may compute in f16) equal the
/// exact sum as closely as others do: the inputs are rounded with f16's
/// precision kept, neither overflowed nor flushed toward zero.
#[test]
fn products_of_very_large_or_small_activations_equal_the_exact_sum() {
    let Some(gpu) = Fixture::gpu() else { return };
    // Tokens that take the kernel converting the activations per tile and
    // the one converting the weights once per call (see the kernels' notes).
    let cases = [(GGMLType::F16, 1e6f32), (GGMLType::F16, 1e-6), (GGMLType::F32, 1e6)];
    for ((element_type, scale), n) in cases.iter().copied().flat_map(|c| [(c, 140usize), (c, 520)]) {
        // Cross a full group of four tiles and a short last group
        // with a partial last token tile. 80 columns also exercises CUDA's 16-wide step.
        let (rows, columns) = if n == 520 {
            (647, 256)
        } else if element_type == GGMLType::F32 {
            (130, 80)
        } else {
            (130, 256)
        };
        let weights: Vec<f32> = Fixture::random(rows * columns, 3);
        let stored: Vec<u8> = match element_type {
            GGMLType::F16 => weights.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect(),
            _ => weights.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let values: Vec<f32> = match element_type {
            GGMLType::F16 => weights.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect(),
            _ => weights.clone(),
        };
        let x: Vec<f32> = Fixture::random(n * columns, 11).iter().map(|v| v * scale).collect();
        let w: DeviceBuffer = gpu.upload(&stored).unwrap();
        let xb: DeviceBuffer = gpu.upload_f32(&x).unwrap();
        let mut out: DeviceBuffer = gpu.zeros(n * rows * 4).unwrap();
        let row_bytes: usize = stored.len() / rows;
        gpu.matmul(element_type.id(), &w, rows, columns, row_bytes, &xb, n, &mut out).unwrap();
        let got: Vec<f32> = out.download_f32(n * rows).unwrap();
        for t in 0..n {
            for r in 0..rows {
                let terms = values[r * columns..(r + 1) * columns].iter().zip(&x[t * columns..(t + 1) * columns]);
                let exact: f64 = terms.clone().map(|(a, b)| *a as f64 * *b as f64).sum();
                let magnitude: f64 = terms.map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                let g: f64 = got[t * rows + r] as f64;
                // Both inputs rounded to f16 at worst: 2^-11 each.
                assert!(
                    g.is_finite() && (g - exact).abs() <= 1e-3 * magnitude,
                    "{element_type} x{scale} n={n} t={t} r={r}: {g} vs {exact}"
                );
            }
        }
    }
}

/// Rounding the two coefficients to half would make these scores equal,
/// which can change the discrete choice of an expert or an index block.
#[test]
fn dense_f32_projections_preserve_small_score_differences() {
    let Some(gpu) = Fixture::gpu() else { return };
    let (rows, columns) = (131, 64);
    let step = 1.0f32 / 8192.0;
    let weights = (0..rows * columns)
        .map(|i| if i % 2 == 0 && (i / columns) % 2 == 0 { 1.0 + step } else { 1.0 })
        .collect::<Vec<_>>();
    let weights = gpu.upload_f32(&weights).unwrap();
    for n in [1, 16, 64, 140, 256, 512] {
        let values = (0..n * columns).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect::<Vec<_>>();
        let x = gpu.upload_f32(&values).unwrap();
        let mut y = gpu.zeros(rows * n * 4).unwrap();
        gpu.matmul(GGMLType::F32.id(), &weights, rows, columns, columns * 4, &x, n, &mut y).unwrap();
        for (i, score) in y.download_f32(rows * n).unwrap().iter().enumerate() {
            let expected = if (i % rows) % 2 == 0 { step * (columns / 2) as f32 } else { 0.0 };
            assert_eq!(*score, expected, "{n} tokens, result {i}");
        }
    }
}

#[test]
fn split_products_validate_each_span_and_leave_unused_output_untouched() {
    let Some(gpu) = Fixture::gpu() else { return };
    let ty = GGMLType::Q4_K;
    let bytes = ty.layout().bytes;
    let front = gpu.zeros(3 * bytes).unwrap();
    let back = gpu.zeros(2 * bytes).unwrap();
    let x = gpu.zeros(256 * 4).unwrap();
    let mut out = gpu.upload_f32(&[1.0; 5]).unwrap();
    for (a, b) in [(0, 1), (4, 1), (1, 3), (1, usize::MAX)] {
        assert!(gpu.split_matmul(ty.id(), [(&front, a), (&back, b)], 256, bytes, &x, 1, &mut out).is_err());
    }
    let parts = [(&front, 3), (&back, 2)];
    assert!(gpu.split_matmul(ty.id(), parts, 256, bytes - 1, &x, 1, &mut out).is_err());
    assert!(gpu.split_matmul(ty.id(), parts, 256, bytes, &x, 2, &mut out).is_err());
    assert!(!gpu.split_matmul(ty.id(), parts, 256, bytes, &x, 1, &mut out).unwrap());
    assert_eq!(out.download_f32(5).unwrap(), [1.0; 5]);
}

/// Odd byte offsets and odd numbers of padding bytes are valid matrix
/// views. All values here are exact integers so a misplaced byte is visible.
#[test]
fn q8_odd_addresses_match_the_cpu_including_grouped_and_short_rows() {
    let Some(gpu) = Fixture::gpu() else { return };
    let ty = GGMLType::Q8_0;
    let rows = 17;
    for cols in [224, 1024] {
        let bytes = cols / 32 * 34;
        for (offset, padding) in [(1, 0), (0, 3), (3, 5)] {
            let stride = bytes + padding;
            let mut data = vec![0xff; offset + rows * stride];
            let mut w = vec![0.0; rows * cols];
            for r in 0..rows {
                let row = &mut data[offset + r * stride..][..bytes];
                for (k, b) in row.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                    b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                    for (i, q) in b[2..].iter_mut().enumerate() {
                        *q = (r * 59 + k * 101 + i * 47) as u8;
                    }
                }
                ty.dequantize(row, &mut w[r * cols..][..cols]).unwrap();
            }
            let wb = gpu.upload(&data).unwrap();
            for n in [1, 3, 8, 9, 65] {
                let x: Vec<f32> = (0..n * cols).map(|i| (i % 5) as f32 - 2.0).collect();
                let xb = gpu.upload_f32(&x).unwrap();
                let mut y = gpu.zeros(n * rows * 4).unwrap();
                gpu.matmul_at(ty.id(), &wb, offset, rows, cols, stride, &xb, n, &mut y).unwrap();
                let got = y.download_f32(n * rows).unwrap();
                for (t, input) in x.chunks_exact(cols).enumerate() {
                    for (r, row) in w.chunks_exact(cols).enumerate() {
                        let expected: f32 = input.iter().zip(row).map(|(a, b)| a * b).sum();
                        assert_eq!(got[t * rows + r], expected, "offset={offset} stride={stride} n={n} r={r} t={t}");
                    }
                }
                if offset == 0 {
                    let mut y2 = gpu.zeros(n * rows * 4).unwrap();
                    let mut outputs = [(&wb, rows, &mut y), (&wb, rows, &mut y2)];
                    gpu.matmuls(ty.id(), &mut outputs, cols, stride, &xb, n).unwrap();
                    assert_eq!(y.download_f32(n * rows).unwrap(), got);
                    assert_eq!(y2.download_f32(n * rows).unwrap(), got);
                }
            }
        }
    }
}

#[test]
fn expert_views_reject_unaligned_offsets_before_launch() {
    let Some(gpu) = Fixture::gpu() else { return };
    let w = gpu.zeros(32 * 32 * 4 + 64).unwrap();
    let x = gpu.zeros(32 * 9 * 4).unwrap();
    let mut y = gpu.upload_f32(&[123.0; 32 * 9]).unwrap();
    for ty in [GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0] {
        let shape = ExpertShape { hidden: 32, ff: 32, gate_type: ty.id(), down_type: ty.id() };
        for n in [1, 9] {
            let rows: Vec<_> = (0..n).collect();
            for i in 0..3 {
                let mut offsets = [0; 3];
                offsets[i] = if ty == GGMLType::Q8_0 { 1 } else { 8 };
                let job = ExpertJob { gate: &w, up: &w, down: &w, offsets, rows: &rows, targets: &rows };
                assert!(gpu.moe_experts(shape, &[job], &x, n, None, &mut y, n).is_err());
            }
        }
    }
    assert_eq!(y.download_f32(32 * 9).unwrap(), [123.0; 32 * 9]);
}

// One projection spans the entire 192 MiB K-tile staging area and a
// partial second band. Exact integer results also exercise the offset
// applied to a split allocation and to the destination in the last band.
#[cfg(feature = "cuda")]
#[test]
fn packed_product_preserves_rows_across_the_scratch_limit() {
    let Some(gpu) = Fixture::gpu() else { return };
    if !gpu.matrix_cores() {
        return;
    }
    let ty = GGMLType::Q4_K;
    let (columns, n) = (4096, 97);
    let band = (192 << 20) / (columns * 2);
    let (rows, first) = (band + 7, band + 3);
    let block = ty.layout().bytes;
    let stride = columns / 256 * block;
    let mut data = vec![0; rows * stride];
    for (r, row) in data.chunks_exact_mut(stride).enumerate() {
        for packed in row.chunks_exact_mut(block) {
            packed[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            packed[4..8].fill(1);
            packed[12..16].fill(1);
            packed[16..].fill(0x11 * (1 + r % 13) as u8);
        }
    }
    let front = gpu.upload(&data[..first * stride]).unwrap();
    let tail = gpu.upload(&data[first * stride..]).unwrap();
    let parts = [(&front, first), (&tail, rows - first)];
    let x: Vec<f32> = (0..n * columns).map(|i| [1.0, -0.5, 2.0][i / columns % 3]).collect();
    let input = gpu.upload_f32(&x).unwrap();
    let mut result = gpu.zeros(4 * rows * n).unwrap();
    assert!(gpu.split_matmul(ty.id(), parts, columns, stride, &input, n, &mut result).unwrap());
    let output = result.download_f32(rows * n).unwrap();
    for (t, token) in output.chunks_exact(rows).enumerate() {
        for (r, &value) in token.iter().enumerate() {
            assert_eq!(value, (1 + r % 13) as f32 * x[t * columns] * columns as f32, "{t} {r}");
        }
    }
}

/// A matrix may be a view into a larger allocation with padding
/// between rows. Neither the first block nor the stride must be aligned.
#[test]
fn packed_products_cover_partial_groups_and_padded_rows() {
    let Some(gpu) = Fixture::gpu() else { return };
    let (offset, rows, columns) = (3, 647, 512);
    for ty in [GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K] {
        let block = ty.layout().bytes;
        let stride = 2 * block + 7;
        let mut data = vec![0xff; offset + rows * stride];
        let mut decoded = vec![0.0; rows * columns];
        for r in 0..rows {
            let row = &mut data[offset + r * stride..][..2 * block];
            for (j, byte) in row.iter_mut().enumerate() {
                *byte = (r * 87 + j * 39 + 11) as u8;
            }
            let scale = [0x0001u16, 0x21c7, 0x7bff][r % 3].to_le_bytes();
            for b in row.chunks_exact_mut(block) {
                if ty == GGMLType::Q6_K {
                    b[208..210].copy_from_slice(&scale);
                } else {
                    b[..2].copy_from_slice(&scale);
                    b[2..4].copy_from_slice(&scale);
                }
            }
            ty.dequantize(row, &mut decoded[r * columns..][..columns]).unwrap();
        }
        let w = gpu.upload(&data).unwrap();
        let whole = gpu.upload(&data[offset..]).unwrap();
        let mut scales = gpu.upload_f32(&vec![-1.; rows + 1]).unwrap();
        for n in [16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 192, 193, 256, 512, 517] {
            let mut x = Fixture::random(n * columns, n as u64);
            for (i, v) in x.iter_mut().enumerate() {
                *v *= [1.0, 1e-6, 1e6][i / columns % 3];
            }
            let xb = gpu.upload_f32(&x).unwrap();
            let mut y = gpu.zeros(n * rows * 4).unwrap();
            gpu.matmul_at(ty.id(), &w, offset, rows, columns, stride, &xb, n, &mut y).unwrap();
            let y = y.download_f32(n * rows).unwrap();
            assert!(y.iter().all(|v| v.is_finite()));
            // One division inside a tile and one right on its boundary.
            // Include the padding at the end of both disjoint allocations.
            if gpu.matrix_cores() {
                let first = if n % 2 == 0 { 384 } else { 291 };
                let at = offset + first * stride;
                let front = gpu.upload(&data[offset..at]).unwrap();
                let back = gpu.upload(&data[at..]).unwrap();
                let mut split = gpu.zeros(n * rows * 4).unwrap();
                let parts = [(&front, first), (&back, rows - first)];
                assert!(gpu.split_matmul(ty.id(), parts, columns, stride, &xb, n, &mut split).unwrap());
                let result = split.download_f32(rows * n).unwrap();
                let worst = result.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(result.iter().all(|v| v.is_finite()));
                assert_eq!(worst, 0.0, "{ty} {n} split at {first}");
                // Save once and change both the activation length and
                // the allocation boundary across subsequent products.
                use ertlm_gpu::RowScales;
                let io = if n == 16 { RowScales::Write(&mut scales) } else { RowScales::Read(&scales) };
                let (leading, tail) =
                    if n == 16 || n % 2 == 1 { (parts[0], Some(parts[1])) } else { ((&whole, rows), None) };
                let mut cached = gpu.zeros(n * rows * 4).unwrap();
                assert!(
                    gpu.packed_matmul(ty.id(), leading, tail, columns, stride, &xb, n, &mut cached, Some(io)).unwrap()
                );
                assert_eq!(cached.download_f32(rows * n).unwrap(), y, "{ty} {n} saved scales");
                let actual = scales.download_f32(rows + 1).unwrap();
                assert_eq!(actual[rows], -1.0);
                assert!(actual[..rows].iter().all(|x| x.is_finite() && *x > 0.0));
                if n == 16 {
                    let mut short = gpu.zeros(4 * (rows - 1)).unwrap();
                    assert!(
                        gpu.packed_matmul(
                            ty.id(),
                            leading,
                            tail,
                            columns,
                            stride,
                            &xb,
                            n,
                            &mut cached,
                            Some(RowScales::Write(&mut short))
                        )
                        .is_err()
                    );
                    assert!(
                        gpu.packed_matmul(
                            ty.id(),
                            leading,
                            tail,
                            columns,
                            stride,
                            &xb,
                            n,
                            &mut cached,
                            Some(RowScales::Read(&short))
                        )
                        .is_err()
                    );
                }
            }
            for t in [0, 1, 2, n / 2, n - 1] {
                let x = &x[t * columns..][..columns];
                for (r, row) in decoded.chunks_exact(columns).enumerate() {
                    let terms = x.iter().zip(row).map(|(&a, &b)| f64::from(a) * f64::from(b));
                    let exact = terms.clone().sum::<f64>();
                    let magnitude = terms.map(f64::abs).sum::<f64>();
                    let got = f64::from(y[t * rows + r]);
                    assert!((got - exact).abs() <= 1e-3 * magnitude, "{ty} {n} {t} {r} {got} {exact}");
                }
            }
        }
    }
}

/// Routes made on the GPU follow the routing rule: the softmax of a
/// token's logits, its top_k experts by score (ties to the lower expert), in
/// order, weighted by their scores divided by their sum.
/// `hyper_combine_norm`: residual[t, s] += block[t] * 2 * sigmoid(weights[t, s]),
/// then out[t, s] = residual[t, s] / rms(residual[t, s]) * norm[s].
#[test]
fn hyper_combine_norm_equals_combine_then_norm() {
    let Some(gpu) = Fixture::gpu() else { return };
    let eps: f32 = 1e-6;
    for (n, streams, width) in [(1usize, 4usize, 2048usize), (5, 4, 300), (3, 2, 64)] {
        let residual: Vec<f32> = Fixture::random(n * streams * width, 21 + n as u64);
        let block: Vec<f32> = Fixture::random(n * width, 22 + n as u64);
        let weights: Vec<f32> = Fixture::random(n * streams, 23 + n as u64);
        let norm: Vec<f32> = Fixture::random(streams * width, 24 + n as u64);
        let mut rb: DeviceBuffer = gpu.upload_f32(&residual).unwrap();
        let mut out: DeviceBuffer = gpu.zeros(n * streams * width * 4).unwrap();
        gpu.hyper_combine_norm(
            &mut rb,
            &gpu.upload_f32(&block).unwrap(),
            &gpu.upload_f32(&weights).unwrap(),
            n,
            streams,
            width,
            &gpu.upload_f32(&norm).unwrap(),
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
}

/// `hyper_up_mix`: out[t, h] = mean_s(normed[t, s, h] * sigmoid(gate[t, s, h]))
/// with gate[t] = up x[t]; a GPU may decline (returns false) but must then
/// leave `out` untouched.
#[test]
fn hyper_up_mix_equals_the_exact_mix() {
    let Some(gpu) = Fixture::gpu() else { return };
    let Some(f) = Fixture::all().into_iter().find(|f| f.element_type == GGMLType::Q8_0) else { return };
    let layout = f.element_type.layout();
    let columns: usize = 2 * layout.elements;
    let row_bytes: usize = 2 * layout.bytes;
    let mut rows: Vec<(Vec<u8>, Vec<f32>)> = Vec::new();
    for bytes in f.blocks.chunks_exact(row_bytes) {
        let mut values: Vec<f32> = vec![0.0; columns];
        f.element_type.dequantize(bytes, &mut values).unwrap();
        if values.iter().all(|v| v.is_finite() && v.abs() < 1e3) {
            rows.push((bytes.to_vec(), values));
        }
    }
    assert!(!rows.is_empty());
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    for (streams, width) in [(4usize, 130usize), (2, 256)] {
        let all: Vec<&(Vec<u8>, Vec<f32>)> = (0..streams * width).map(|r| &rows[(r * 7) % rows.len()]).collect();
        let weights: Vec<u8> = all.iter().flat_map(|(b, _)| b.clone()).collect();
        let up: DeviceBuffer = gpu.upload(&weights).unwrap();
        for n in [3usize, 70] {
            let x: Vec<f32> = Fixture::random(n * columns, 11 + n as u64);
            let normed: Vec<f32> = Fixture::random(n * streams * width, 13 + n as u64);
            let xb: DeviceBuffer = gpu.upload_f32(&x).unwrap();
            let nb: DeviceBuffer = gpu.upload_f32(&normed).unwrap();
            let marker: Vec<f32> = vec![7.5; n * width];
            let mut out: DeviceBuffer = gpu.upload_f32(&marker).unwrap();
            let taken: bool = gpu
                .hyper_up_mix(f.element_type.id(), &up, width, columns, row_bytes, &xb, n, streams, &nb, &mut out)
                .unwrap();
            let got: Vec<f32> = out.download_f32(n * width).unwrap();
            if !taken {
                assert_eq!(got, marker, "a declined call must leave the output as it was");
                continue;
            }
            for t in 0..n {
                let xs: &[f32] = &x[t * columns..(t + 1) * columns];
                for h in 0..width {
                    let (mut exact, mut bound): (f64, f64) = (0.0, 0.0);
                    for s in 0..streams {
                        let values: &[f32] = &all[s * width + h].1;
                        let gate: f64 = values.iter().zip(xs).map(|(a, b)| *a as f64 * *b as f64).sum();
                        let magnitude: f64 = values.iter().zip(xs).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                        // The activations are quantized to 8 bits per 32
                        // values (see products_equal_the_exact_sum); sigmoid
                        // moves at most a quarter of its input's change.
                        let quantized: f64 = values
                            .chunks(32)
                            .zip(xs.chunks(32))
                            .map(|(a, b)| {
                                let step: f64 = b.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64)) / 254.0;
                                step * a.iter().map(|v| v.abs() as f64).sum::<f64>()
                            })
                            .sum();
                        let v: f64 = normed[(t * streams + s) * width + h] as f64;
                        exact += v * sigmoid(gate);
                        bound += v.abs() * 0.25 * (1e-3 * magnitude + quantized);
                    }
                    exact /= streams as f64;
                    bound = bound / streams as f64 + 1e-5;
                    let g: f64 = got[t * width + h] as f64;
                    assert!((g - exact).abs() <= bound, "streams {streams} n {n} t {t} h {h}: {g} against {exact}");
                }
            }
        }
    }
}

#[test]
fn routes_on_the_gpu_follow_the_routing_rule() {
    let Some(gpu) = Fixture::gpu() else { return };
    let (n, experts, k): (usize, usize, usize) = (300, 256, 8);
    let logits: Vec<f32> = Fixture::random(n * experts, 41).iter().map(|v| v * 6.0).collect();
    let lb: DeviceBuffer = gpu.upload_f32(&logits).unwrap();
    let rule = ExpertRouting {
        experts,
        top_k: k,
        gating: ExpertGating::Softmax,
        normalize: true,
        normalize_epsilon: None,
        scale: 1.0,
        bias: None,
    };
    let routes: DeviceRoutes = gpu.moe_route(&lb, n, &rule, None).unwrap();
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
}

/// Experts applied through lists made on the GPU (the tokens of each expert
/// sorted there) give each slot the same row as the same experts given the
/// same routes through lists made on the host.
#[test]
fn experts_from_gpu_lists_equal_experts_from_host_lists() {
    let Some(gpu) = Fixture::gpu() else { return };
    if !gpu.matrix_cores() {
        return;
    }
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
    let shape = ExpertShape { hidden, ff, gate_type: GGMLType::Q8_0.id(), down_type: GGMLType::Q8_0.id() };
    let stored: Vec<[DeviceBuffer; 3]> = (0..experts as u64)
        .map(|e| {
            [
                gpu.upload(&q8(ff, hidden, 100 + 3 * e)).unwrap(),
                gpu.upload(&q8(ff, hidden, 101 + 3 * e)).unwrap(),
                gpu.upload(&q8(hidden, ff, 102 + 3 * e)).unwrap(),
            ]
        })
        .collect();
    let weights: Vec<ExpertWeights<'_>> =
        stored.iter().map(|[g, u, d]| ExpertWeights { gate: g, up: u, down: d, offsets: [0, 0, 0] }).collect();
    let logits: Vec<f32> = Fixture::random(n * experts, 51).iter().map(|v| v * 4.0).collect();
    let x: Vec<f32> = Fixture::random(n * hidden, 52);
    let (lb, xb) = (gpu.upload_f32(&logits).unwrap(), gpu.upload_f32(&x).unwrap());
    let rule = ExpertRouting {
        experts,
        top_k: k,
        gating: ExpertGating::Softmax,
        normalize: true,
        normalize_epsilon: None,
        scale: 1.0,
        bias: None,
    };
    let routes: DeviceRoutes = gpu.moe_route(&lb, n, &rule, None).unwrap();
    let lists: ExpertLists = gpu.expert_lists(&routes).unwrap();
    let mut from_gpu: DeviceBuffer = gpu.zeros(n * k * hidden * 4).unwrap();
    gpu.moe_experts_listed(shape, &weights, &lists, &xb, None, &mut from_gpu, n * k).unwrap();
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
        .map(|((rows, targets), [g, u, d])| ExpertJob { gate: g, up: u, down: d, offsets: [0, 0, 0], rows, targets })
        .collect();
    let mut from_host: DeviceBuffer = gpu.zeros(n * k * hidden * 4).unwrap();
    gpu.moe_experts(shape, &jobs, &xb, n, None, &mut from_host, n * k).unwrap();
    let (a, b) = (from_gpu.download_f32(n * k * hidden).unwrap(), from_host.download_f32(n * k * hidden).unwrap());
    assert!(a.iter().any(|v| *v != 0.0));
    for (i, (p, q)) in a.iter().zip(&b).enumerate() {
        assert_eq!(p.to_bits(), q.to_bits(), "slot {} value {}: {p} vs {q}", i / hidden, i % hidden);
    }
}

/// Routed experts of many tokens (which run on matrix cores where there are
/// some) equal the exact SwiGLU expert, down(swiglu(gate x, up x)), within
/// what the activations' 8-bit rounding allows: each value of x, and of the
/// SwiGLU output that the down product reads, moves by at most half a step,
/// max|v| / 254 of its block of 32. Row counts that are not whole tiles
/// (320 and 160 rows, tiles of 128), a last step of columns that is half
/// full (160 columns, steps of 64) and experts of more tokens than a tile
/// holds (about 100 each, tiles of 64) are included.
#[test]
fn routed_experts_equal_the_exact_swiglu() {
    let Some(gpu) = Fixture::gpu() else { return };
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
    let shape = ExpertShape { hidden, ff, gate_type: GGMLType::Q8_0.id(), down_type: GGMLType::Q8_0.id() };
    let blocks: Vec<[Vec<u8>; 3]> = (0..experts as u64)
        .map(|e| [q8(ff, hidden, 200 + 3 * e), q8(ff, hidden, 201 + 3 * e), q8(hidden, ff, 202 + 3 * e)])
        .collect();
    let stored: Vec<[DeviceBuffer; 3]> = blocks.iter().map(|b| [0, 1, 2].map(|i| gpu.upload(&b[i]).unwrap())).collect();
    let exact: Vec<[Vec<f32>; 3]> =
        blocks.iter().map(|[g, u, d]| [values(g, ff, hidden), values(u, ff, hidden), values(d, hidden, ff)]).collect();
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
        .map(|((rows, targets), [g, u, d])| ExpertJob { gate: g, up: u, down: d, offsets: [0, 0, 0], rows, targets })
        .collect();
    let xb: DeviceBuffer = gpu.upload_f32(&x).unwrap();
    // The steps of 8-bit rounding of a row's blocks of 32.
    let steps = |row: &[f64]| -> Vec<f64> {
        row.chunks(32).map(|b| b.iter().fold(0.0f64, |m, v| m.max(v.abs())) / 254.0).collect()
    };
    let silu = |g: f64| g / (1.0 + (-g).exp());
    for limit in [None, Some(1.0f32)] {
        let mut out: DeviceBuffer = gpu.zeros(n * k * hidden * 4).unwrap();
        gpu.moe_experts(shape, &jobs, &xb, n, limit, &mut out, n * k).unwrap();
        let got: Vec<f32> = out.download_f32(n * k * hidden).unwrap();
        for t in 0..n {
            let xt: Vec<f64> = x[t * hidden..(t + 1) * hidden].iter().map(|v| *v as f64).collect();
            let x_steps: Vec<f64> = steps(&xt);
            for j in 0..k {
                let [wg, wu, wd] = &exact[(t + j) % experts];
                // Each SwiGLU value and how far the GPU's may lie from it.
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
                    let (g, u) = match limit {
                        Some(l) => (g.min(l as f64), u.clamp(-l as f64, l as f64)),
                        None => (g, u),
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
                    let bound: f64 =
                        row.iter().enumerate().map(|(c, a)| (*a as f64).abs() * (dh[c] + h_steps[c / 32])).sum::<f64>()
                            + 1e-4 * magnitude
                            + 1e-6;
                    let g: f64 = got[(t * k + j) * hidden + i] as f64;
                    assert!(
                        (g - value).abs() <= bound,
                        "limit {limit:?} t={t} slot {j} row {i}: {g} vs {value} (bound {bound})"
                    );
                }
            }
        }
    }
}

#[test]
fn bad_sizes_are_refused_before_launching() {
    let Some(gpu) = Fixture::gpu() else { return };
    let q4_0: u32 = GGMLType::Q4_0.id();
    let weights: DeviceBuffer = gpu.zeros(64 * 18).unwrap();
    let mut small: DeviceBuffer = gpu.zeros(64 * 4).unwrap();
    // 64 blocks of 32 values do not fit 64 floats.
    assert!(gpu.dequantize(q4_0, &weights, 64, &mut small).is_err());
    // More blocks than the weights hold.
    let mut out: DeviceBuffer = gpu.zeros(128 * 32 * 4).unwrap();
    assert!(gpu.dequantize(q4_0, &weights, 128, &mut out).is_err());
    // Rows that are not whole blocks, or claim fewer bytes than they hold.
    let x: DeviceBuffer = gpu.zeros(64 * 4).unwrap();
    let mut y: DeviceBuffer = gpu.zeros(64 * 4).unwrap();
    assert!(gpu.matmul(q4_0, &weights, 8, 48, 18, &x, 1, &mut y).is_err());
    assert!(gpu.matmul(q4_0, &weights, 8, 64, 0, &x, 1, &mut y).is_err());
    // Sizes whose products overflow.
    assert!(gpu.matmul(q4_0, &weights, usize::MAX / 2, 64, 36, &x, 1, &mut y).is_err());
    for (n, k, shared, host) in
        [(usize::MAX, 2, false, false), (usize::MAX, 1, true, false), (usize::MAX, 1, false, true)]
    {
        assert!(gpu.moe_combine(&weights, &x, shared, host, n, k, 1, &mut y).is_err());
    }
    // A failed call leaves no error behind for the next one.
    assert!(gpu.alloc(1usize << 50).is_err());
    assert!(gpu.matmul(q4_0, &weights, 8, 64, 36, &x, 1, &mut y).is_ok());
    gpu.synchronize().unwrap();
}

#[test]
fn repeated_gather_indices_are_rejected_as_scatter_destinations() {
    let Some(gpu) = Fixture::gpu() else { return };
    let input = gpu.upload_f32(&[1., 2., 3., 4., 5., 6.]).unwrap();
    let mut output = gpu.zeros(6 * 4).unwrap();
    let repeated = gpu.upload_rows(&[2, 0, 2], 3).unwrap();
    gpu.gather_rows(&input, &repeated, 2, &mut output).unwrap();
    let result = [5., 6., 1., 2., 5., 6.];
    assert_eq!(output.download_f32(6).unwrap(), result);
    assert!(gpu.scatter_rows(&input, &repeated, 2, &mut output).is_err());
    assert_eq!(output.download_f32(6).unwrap(), result);
    let distinct = gpu.upload_rows(&[2, 0, 1], 3).unwrap();
    gpu.scatter_rows(&input, &distinct, 2, &mut output).unwrap();
    assert_eq!(output.download_f32(6).unwrap(), [3., 4., 5., 6., 1., 2.]);
}

/// A buffer of one GPU context is refused by another (two contexts of the
/// same device stand for two devices: the pointer would be used on a stream
/// that does not order it), by every kind of operation.
#[test]
fn buffers_of_another_gpu_are_refused() {
    let Some(a) = Fixture::gpu() else { return };
    let b: Arc<GPU> = GPU::open(0).unwrap();
    let theirs: DeviceBuffer = a.upload_f32(&[1.0; 64]).unwrap();
    let mut mine: DeviceBuffer = b.upload_f32(&[1.0; 64]).unwrap();
    assert!(b.add(&mut mine, &theirs, 64).is_err());
    let mut theirs_out: DeviceBuffer = a.zeros(64 * 4).unwrap();
    assert!(b.add(&mut theirs_out, &mine, 64).is_err());
    assert!(b.matmul(GGMLType::F32.id(), &theirs, 8, 8, 32, &mine, 1, &mut b.zeros(8 * 4).unwrap()).is_err());
    let rows = a.upload_rows(&[0, 1], 8).unwrap();
    assert!(b.gather_rows(&mine, &rows, 8, &mut b.zeros(16 * 4).unwrap()).is_err());
    let mut copy: DeviceBuffer = b.zeros(64 * 4).unwrap();
    assert!(copy.copy_f32(0, &theirs, 0, 64).is_err());
    assert!(copy.copy_bytes_from(&theirs, 64).is_err());
    // The same operations with its own buffers work.
    assert!(b.add(&mut mine, &copy, 64).is_ok());
    assert!(copy.copy_f32(0, &mine, 0, 64).is_ok());
    // Routes and the lists made of them are buffers too.
    let (n, experts, k, hidden, ff): (usize, usize, usize, usize, usize) = (40, 4, 2, 64, 32);
    let rule = ExpertRouting {
        experts,
        top_k: k,
        gating: ExpertGating::Softmax,
        normalize: true,
        normalize_epsilon: None,
        scale: 1.0,
        bias: None,
    };
    let routes_of = |gpu: &Arc<GPU>| -> DeviceRoutes {
        let logits: DeviceBuffer = gpu.upload_f32(&Fixture::random(n * experts, 61)).unwrap();
        gpu.moe_route(&logits, n, &rule, None).unwrap()
    };
    let (theirs, mine): (DeviceRoutes, DeviceRoutes) = (routes_of(&a), routes_of(&b));
    let refused = |error: ertlm_gpu::GPUError| assert!(error.message.contains("another GPU"), "{error}");
    let Err(error) = b.expert_lists(&theirs) else { panic!("routes of another GPU were taken") };
    refused(error);
    let shape = ExpertShape { hidden, ff, gate_type: GGMLType::F32.id(), down_type: GGMLType::F32.id() };
    if !b.tiled_experts(shape) {
        return;
    }
    let (their_lists, my_lists): (ExpertLists, ExpertLists) =
        (a.expert_lists(&theirs).unwrap(), b.expert_lists(&mine).unwrap());
    let stored: Vec<[DeviceBuffer; 3]> = (0..experts)
        .map(|_| {
            [b.zeros(ff * hidden * 4).unwrap(), b.zeros(ff * hidden * 4).unwrap(), b.zeros(hidden * ff * 4).unwrap()]
        })
        .collect();
    let weights: Vec<ExpertWeights<'_>> =
        stored.iter().map(|[g, u, d]| ExpertWeights { gate: g, up: u, down: d, offsets: [0, 0, 0] }).collect();
    let x: DeviceBuffer = b.zeros(n * hidden * 4).unwrap();
    let mut out: DeviceBuffer = b.zeros(n * k * hidden * 4).unwrap();
    let Err(error) = b.moe_experts_listed(shape, &weights, &their_lists, &x, None, &mut out, n * k) else {
        panic!("lists of another GPU were taken")
    };
    refused(error);
    b.moe_experts_listed(shape, &weights, &my_lists, &x, None, &mut out, n * k).unwrap();
    b.synchronize().unwrap();
}

/// A size no memory holds is refused, by every kind of allocation: none
/// returns a buffer said to hold it.
#[test]
fn sizes_no_memory_holds_are_refused() {
    let Some(gpu) = Fixture::gpu() else { return };
    for bytes in [usize::MAX, usize::MAX - 1, usize::MAX - 255, usize::MAX - 256, usize::MAX / 2, 1usize << 60] {
        assert!(gpu.alloc_persistent(bytes).is_err(), "persistent {bytes}");
        assert!(gpu.alloc(bytes).is_err(), "pooled {bytes}");
        assert!(gpu.alloc_exact(bytes).is_err(), "exact {bytes}");
        assert!(gpu.zeros(bytes).is_err(), "zeros {bytes}");
    }
    // What can be held still is, afterwards.
    let values: Vec<f32> = Fixture::random(64, 71);
    assert_eq!(gpu.upload_f32(&values).unwrap().download_f32(64).unwrap(), values);
}

/// Memory whose buffer was dropped while a copy alongside the main stream
/// was still to be made into it goes to later work only after that copy:
/// what the later work writes there is what is read back, not the copy.
#[test]
fn memory_dropped_under_a_copy_alongside_is_not_written_by_it_later() {
    let Some(gpu) = Fixture::gpu() else { return };
    let bytes: usize = 1 << 20;
    let stale: Vec<u8> = vec![0xAA; bytes];
    let fresh: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
    // Work for the copy to wait behind, so that it is still to be made
    // when its target is dropped.
    let weights: DeviceBuffer = gpu.upload(&vec![0u8; 512 * 4096 * 4]).unwrap();
    let x: DeviceBuffer = gpu.upload_f32(&Fixture::random(64 * 4096, 81)).unwrap();
    for round in 0..40 {
        let mut y: DeviceBuffer = gpu.alloc(64 * 512 * 4).unwrap();
        for _ in 0..4 {
            gpu.matmul(GGMLType::F32.id(), &weights, 512, 4096, 4096 * 4, &x, 64, &mut y).unwrap();
        }
        let after = gpu.record().unwrap();
        let target: DeviceBuffer = gpu.alloc(bytes).unwrap();
        let _done = gpu.upload_behind(&target, 0, &stale, Some(&after)).unwrap();
        drop(target);
        // The next buffer of the size takes the memory just given back.
        let reused: DeviceBuffer = gpu.alloc(bytes).unwrap();
        reused.write_bytes_at(0, &fresh).unwrap();
        assert!(reused.download().unwrap() == fresh, "round {round}: the copy alongside wrote the reused memory");
    }
}

#[test]
fn a_pinned_batch_copies_all_ranges_after_its_dependency() {
    let Some(gpu) = Fixture::gpu() else { return };
    let page = GPU::page_size();
    let memory: Vec<u8> = (0..4 * page).map(|i| (i % 251) as u8).collect();
    let start = memory.as_ptr().align_offset(page);
    let data = &memory[start..start + 3 * page];
    // Pin the middle page on its own so the whole source takes three DMA ranges.
    // SAFETY: memory outlives both registrations and is never mutated.
    let _middle = unsafe { gpu.register(&data[page..2 * page]) }.unwrap();
    // SAFETY: as above, the complete range remains mapped until unregistered.
    let whole = unsafe { gpu.register(data) }.unwrap();
    let mut tail = gpu.pinned(4).unwrap();
    tail.as_mut_slice().copy_from_slice(b"tail");
    let target = gpu.zeros(data.len() + 4).unwrap();
    let after = gpu.record().unwrap();
    let invalid = [(PinnedSource::Registered(&whole, data), 0), (PinnedSource::Buffer(&tail, 1, 4), data.len())];
    assert!(gpu.copy_pinned_batch(&target, &invalid, Some(&after)).is_err());
    assert!(target.download().unwrap().iter().all(|&byte| byte == 0));
    let copies = [(PinnedSource::Registered(&whole, data), 0), (PinnedSource::Buffer(&tail, 0, 4), data.len())];
    gpu.copy_pinned_batch(&target, &copies, Some(&after)).unwrap().wait_on_gpu().unwrap();
    assert_eq!(target.download().unwrap(), [data, b"tail"].concat());
}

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
/// matrix-core kernel (on GPUs that have it) and the split kernel, a context
/// over several pages and splits, appended in two parts, without a selection
/// of blocks and with a dense one and a sparse one (few blocks out of many,
/// which the kernels treat differently), and with pages in device memory and
/// in host memory; with 6 query heads per key head and with 8 (whose two
/// tokens fill a matrix kernel's 16 rows, which list mode takes on its own).
#[test]
fn paged_attention_equals_the_exact_softmax() {
    let Some(gpu) = Fixture::gpu() else { return };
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
            ] {
                for host_pages in [false, true] {
                    let width: usize = kv_heads * head_dim;
                    let positions: usize = cached + n;
                    let keys: Vec<f32> = Fixture::random(positions * width, 11 + head_dim as u64);
                    let values: Vec<f32> = Fixture::random(positions * width, 13 + head_dim as u64);
                    let query_gate: Vec<f32> = Fixture::random(n * heads * 2 * head_dim, 17 + n as u64);
                    let (k_kept, v_kept) = (stored(&keys, kv_type), stored(&values, kv_type));
                    // A floor larger than the device: every page in host memory.
                    let floor: usize = if host_pages { usize::MAX / 2 } else { 0 };
                    let pool = PagePool::new(&gpu, kv_type.page_bytes(width).unwrap(), floor).unwrap();
                    let mut cache: PagedKV = PagedKV::new(&pool, kv_type, width).unwrap();
                    let rows =
                        |from: usize, to: usize, v: &[f32]| gpu.upload_f32(&v[from * width..to * width]).unwrap();
                    cache.append(&rows(0, cached, &keys), &rows(0, cached, &values), cached).unwrap();
                    cache.append(&rows(cached, positions, &keys), &rows(cached, positions, &values), n).unwrap();
                    assert_eq!(cache.pages().1 > 0, host_pages);
                    let qb: DeviceBuffer = gpu.upload_f32(&query_gate).unwrap();
                    // (1025 positions: the last block is incomplete and starts a
                    // new word of block bits, 256 = 8 * 32 blocks before it.)
                    // Blocks of 4, the token's own incomplete one implied: every
                    // third block (dense), or every twentieth, shifted per token
                    // so that neighbours choose differently (sparse).
                    let block: usize = 4;
                    for every in [0usize, 3, 20] {
                        let selected: bool = every > 0;
                        let lists: Vec<Vec<i32>> = (0..n)
                            .map(|t| {
                                (0..(cached + t + 1) / block)
                                    .filter(|b| {
                                        every > 0 && (b + if every == 20 { t % 7 } else { 0 }) % every.max(1) == 0
                                    })
                                    .map(|b| b as i32)
                                    .collect()
                            })
                            .collect();
                        let list_width: usize = lists.iter().map(Vec::len).max().unwrap().max(1);
                        {
                            let selection = selected.then(|| {
                                let counts: Vec<usize> = lists.iter().map(Vec::len).collect();
                                let flat: Vec<i32> = lists
                                    .iter()
                                    .flat_map(|l| l.iter().copied().chain(std::iter::repeat(-1)).take(list_width))
                                    .collect();
                                BlockSelection::upload(&gpu, &counts, &flat, list_width, block, cached).unwrap()
                            });
                            let mut out: DeviceBuffer = gpu.zeros(n * heads * head_dim * 4).unwrap();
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
}

/// A copy of a cache shares its pages; writing to either afterwards (here
/// after truncating into a shared page) leaves the other as it was.
#[test]
fn forked_caches_are_independent() {
    let Some(gpu) = Fixture::gpu() else { return };
    let (kv_heads, head_dim, heads) = (1usize, 64usize, 2usize);
    let width: usize = kv_heads * head_dim;
    let pool = PagePool::new(&gpu, KVType::F16.page_bytes(width).unwrap(), 0).unwrap();
    let (first, more) = (300usize, 20usize);
    let keys: Vec<f32> = Fixture::random((first + more) * width, 3);
    let values: Vec<f32> = Fixture::random((first + more) * width, 5);
    let other: Vec<f32> = Fixture::random(more * width, 7);
    let mut a: PagedKV = PagedKV::new(&pool, KVType::F16, width).unwrap();
    let up = |v: &[f32]| gpu.upload_f32(v).unwrap();
    a.append(&up(&keys[..first * width]), &up(&values[..first * width]), first).unwrap();
    let mut b: PagedKV = a.fork();
    b.truncate(first - 10).unwrap();
    b.append(&up(&other), &up(&other), more).unwrap();
    a.append(&up(&keys[first * width..]), &up(&values[first * width..]), more).unwrap();
    let query_gate: Vec<f32> = Fixture::random(heads * 2 * head_dim, 9);
    let mut out: DeviceBuffer = gpu.zeros(heads * head_dim * 4).unwrap();
    let total: usize = first + more;
    a.attention(&up(&query_gate), AttentionShape { n: 1, start: total - 1, heads, kv_heads, head_dim }, None, &mut out)
        .unwrap();
    let got: Vec<f32> = out.download_f32(heads * head_dim).unwrap();
    let (k, v) = (stored(&keys, KVType::F16), stored(&values, KVType::F16));
    let seen: Vec<usize> = (0..total).collect();
    let mut exact: Vec<f64> = vec![0.0; head_dim];
    for h in 0..heads {
        exact_attention(&query_gate[h * 2 * head_dim..][..2 * head_dim], &k, &v, &seen, width, 0, head_dim, &mut exact);
        for d in 0..head_dim {
            assert!((got[h * head_dim + d] as f64 - exact[d]).abs() < 2e-3, "head {h} dimension {d}");
        }
    }
}

/// A rejected speculative token must reproduce the first step, including
/// the old rows shifted through the causal convolution. Check all key sizes
/// and both output gates, starting with nonzero state and history.
#[test]
fn two_token_delta_checkpoints_match_separate_steps() {
    let Some(gpu) = Fixture::gpu() else { return };
    for (dim, vd, taps) in [(8, 7, 1), (16, 17, 2), (32, 31, 3), (64, 128, 4), (128, 128, 4), (256, 13, 6)] {
        let (kh, vh) = (2, 4);
        let width = kh * dim * 2 + vh * vd;
        let hist = (taps - 1) * width;
        let state = vh * dim * vd;
        let make = |n, seed| gpu.upload_f32(&Fixture::random(n, seed)).unwrap();
        let (qkv, z, alpha, beta) = (make(2 * width, 1), make(2 * vh * vd, 2), make(2 * vh, 3), make(2 * vh, 4));
        let (a, db, norm, conv) = (make(vh, 5), make(vh, 6), make(vd, 7), make(width * taps, 8));
        let args = |n| ertlm_gpu::DeltaNetArguments {
            n,
            key_heads: kh,
            value_heads: vh,
            key_dim: dim,
            value_dim: vd,
            conv_kernel: taps,
            eps: 1e-6,
            sigmoid_gate: taps % 2 == 0,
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
        let mut scratch = make(2 * width, 11);
        let mut out = make(2 * vh * vd, 12);
        let mut reference = make(2 * vh * vd, 13);
        let mut short = make(state - 1, 14);
        for (n, dest) in [(1, &mut s1), (2, &mut short)] {
            assert!(
                gpu.delta_net_checkpoint(args(n), &mut h, &mut s, &mut scratch, &mut out, Some((&mut h1, dest)))
                    .is_err()
            );
        }
        let same = |x: &DeviceBuffer, y: &DeviceBuffer, len| {
            let a = x.download_f32(len).unwrap();
            let b = y.download_f32(len).unwrap();
            assert!(a.iter().zip(&b).all(|(x, y)| x.is_finite() && x == y), "dim={dim}, taps={taps}, len={len}");
        };
        same(&h, &hr, hist.max(1));
        same(&s, &sr, state);
        gpu.delta_net_checkpoint(args(2), &mut h, &mut s, &mut scratch, &mut out, Some((&mut h1, &mut s1))).unwrap();
        gpu.delta_net(args(1), &mut hr, &mut sr, &mut scratch, &mut reference).unwrap();
        same(&h1, &hr, hist.max(1));
        same(&s1, &sr, state);
        same(&out, &reference, vh * vd);
        let (mut hr, mut sr) = fresh();
        gpu.delta_net(args(2), &mut hr, &mut sr, &mut scratch, &mut reference).unwrap();
        same(&h, &hr, hist.max(1));
        same(&s, &sr, state);
        same(&out, &reference, 2 * vh * vd);
    }
}

/// The Gated DeltaNet step over many tokens at once (a chunked kernel)
/// against the same tokens one at a time (the token-by-token kernel):
/// outputs, recurrent state and convolution history.
#[test]
fn delta_net_in_chunks_equals_token_by_token() {
    let Some(gpu) = Fixture::gpu() else { return };
    let (key_heads, value_heads, key_dim, value_dim, taps, n) = (2usize, 4usize, 128usize, 128usize, 4usize, 100usize);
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
    let up = |v: &[f32]| gpu.upload_f32(v).unwrap();
    let (zb, ab, bb, cb, a_b, db, nb) = (up(&z), up(&alpha), up(&beta), up(&conv), up(&a), up(&dt_bias), up(&norm));
    let qb: DeviceBuffer = up(&qkv);
    let start: Vec<f32> = Fixture::random(value_heads * key_dim * value_dim, 28).iter().map(|v| v * 0.1).collect();
    let run = |first: usize, count: usize, history: &mut DeviceBuffer, state: &mut DeviceBuffer| -> Vec<f32> {
        let slice = |b: &DeviceBuffer, width: usize| -> DeviceBuffer {
            let mut out: DeviceBuffer = gpu.alloc(count * width * 4).unwrap();
            out.copy_f32(0, b, first * width, count * width).unwrap();
            out
        };
        let (q, zz, al, be) =
            (slice(&qb, channels), slice(&zb, inner), slice(&ab, value_heads), slice(&bb, value_heads));
        let mut scratch: DeviceBuffer = gpu.alloc(count * channels * 4).unwrap();
        let mut out: DeviceBuffer = gpu.alloc(count * inner * 4).unwrap();
        let arguments = ertlm_gpu::DeltaNetArguments {
            n: count,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_kernel: taps,
            eps: 1e-6,
            sigmoid_gate: true,
            qkv: &q,
            z: &zz,
            alpha: &al,
            beta: &be,
            conv: &cb,
            a: &a_b,
            dt_bias: &db,
            norm: &nb,
        };
        gpu.delta_net(arguments, history, state, &mut scratch, &mut out).unwrap();
        out.download_f32(count * inner).unwrap()
    };
    let fresh = || (gpu.zeros((taps - 1) * channels * 4).unwrap(), gpu.upload_f32(&start).unwrap());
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

#[test]
fn a_selection_lists_only_blocks_complete_before_its_token() {
    let Some(gpu) = Fixture::gpu() else { return };
    // Blocks of 4; tokens at positions 7 and 8. Position 7 completes block 1
    // (positions 4..8), so token 0 sees blocks 0 and 1, token 1 also 0 and 1.
    let ok: Result<BlockSelection, _> = BlockSelection::upload(&gpu, &[2, 2], &[0, 1, 0, 1], 2, 4, 7);
    assert!(ok.is_ok());
    // Block 1 before position 7 is not complete for a token at position 6.
    assert!(BlockSelection::upload(&gpu, &[2, 2], &[0, 1, 0, 1], 2, 4, 6).is_err());
    // Block 2 (positions 8..12) is complete for neither token.
    assert!(BlockSelection::upload(&gpu, &[1, 1], &[0, 2], 1, 4, 7).is_err());
    // Out of order.
    assert!(BlockSelection::upload(&gpu, &[2, 0], &[1, 0, -1, -1], 2, 4, 7).is_err());
}

#[test]
fn the_indexer_keeps_the_best_complete_blocks() {
    let Some(gpu) = Fixture::gpu() else { return };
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
        let pool = PagePool::new(&gpu, PagedIndexer::page_bytes(dim), 0).unwrap();
        let mut indexer: PagedIndexer = PagedIndexer::new(&pool, dim, block).unwrap();
        let (norm_b, inverse_b) = (gpu.upload_f32(&norm).unwrap(), gpu.upload_f32(&inverse).unwrap());
        // Two appends, the second starting inside a block.
        for (from, to) in [(0usize, 230usize), (230, positions)] {
            let keys: DeviceBuffer = gpu.upload_f32(&raw[from * dim..to * dim]).unwrap();
            let rope = IndexRope { inverse_frequencies: &inverse_b, pairs, offset, interleaved, magnitude };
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
        let qb: DeviceBuffer = gpu.upload_f32(&queries).unwrap();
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
    gpu: &Arc<GPU>,
    raw: &[f32],
    dim: usize,
    block: usize,
    norm: &[f32],
    eps: f32,
    queries: &[f32],
    n: usize,
    heads: usize,
    top: usize,
) -> (Vec<usize>, Vec<i32>) {
    let pool = PagePool::new(gpu, PagedIndexer::page_bytes(dim), 0).unwrap();
    let mut indexer: PagedIndexer = PagedIndexer::new(&pool, dim, block).unwrap();
    let (norm_b, inverse_b) = (gpu.upload_f32(norm).unwrap(), gpu.upload_f32(&[1.0]).unwrap());
    let keys: DeviceBuffer = gpu.upload_f32(raw).unwrap();
    let rope = IndexRope { inverse_frequencies: &inverse_b, pairs: 0, offset: 0, interleaved: false, magnitude: 1.0 };
    indexer.append(&keys, raw.len() / dim, &norm_b, eps, rope).unwrap();
    let qb: DeviceBuffer = gpu.upload_f32(queries).unwrap();
    indexer.select(&qb, n, heads, top).unwrap().download().unwrap()
}

/// Selections among thousands of blocks (more than the selection holds in
/// shared memory at once, so that it samples a row first) keep the best
/// blocks, in order, as among few.
#[test]
fn the_indexer_keeps_the_best_blocks_of_long_rows() {
    let Some(gpu) = Fixture::gpu() else { return };
    let (heads, dim, block, top, n, eps): (usize, usize, usize, usize, usize, f32) = (4, 128, 4, 512, 6, 1e-6);
    for positions in [24_000usize, 140_000] {
        let raw: Vec<f32> = Fixture::random(positions * dim, 71 + positions as u64);
        let norm: Vec<f32> = Fixture::random(dim, 73).iter().map(|v| 1.0 + v * 0.5).collect();
        let queries: Vec<f32> = Fixture::random(n * heads * dim, 79);
        let (counts, lists) = index_select(&gpu, &raw, dim, block, &norm, eps, &queries, n, heads, top);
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
}

/// When every block scores the same, the ties go to the earliest blocks:
/// the first `top`, among few blocks and among many (where every block
/// reaches a sample's floor, too many to hold). Keys and queries of +-1
/// (no epsilon in the norm): every product and sum is exact, so the scores
/// are equal in any order of summation (CUDA's matrix instructions through
/// ZLUDA sum in an order that depends on the tile position).
#[test]
fn the_indexer_breaks_ties_toward_earlier_blocks() {
    let Some(gpu) = Fixture::gpu() else { return };
    let (heads, dim, block, top, n, eps): (usize, usize, usize, usize, usize, f32) = (4, 128, 4, 512, 3, 0.0);
    for positions in [12_000usize, 60_000] {
        let one: Vec<f32> = Fixture::random(dim, 83).iter().map(|v| if *v < 0.0 { -1.0 } else { 1.0 }).collect();
        let raw: Vec<f32> = (0..positions).flat_map(|_| one.iter().copied()).collect();
        let norm: Vec<f32> = vec![1.0; dim];
        // Queries along the key: every score positive and the same.
        let queries: Vec<f32> = (0..n * heads).flat_map(|_| one.iter().copied()).collect();
        let (counts, lists) = index_select(&gpu, &raw, dim, block, &norm, eps, &queries, n, heads, top);
        for t in 0..n {
            let list: Vec<i32> = lists[t * top..][..counts[t]].to_vec();
            assert_eq!(list, (0..top as i32).collect::<Vec<i32>>(), "{positions} positions, token {t}");
        }
    }
}

#[test]
fn four_short_gates_match_unfused_matvec_and_mix() {
    let Some(gpu) = Fixture::gpu() else { return };
    let kind = GGMLType::Q8_0;
    let (width, streams) = (131, 4);
    for columns in [160, 256] {
        let row_bytes = columns / 32 * 34;
        let rows = streams * width;
        let mut w = vec![0u8; rows * row_bytes];
        kind.quantize(&Fixture::random(rows * columns, 101), &mut w).unwrap();
        let up = gpu.upload(&w).unwrap();
        for n in 1..=4 {
            let x = gpu.upload_f32(&Fixture::random(n * columns, 32 + n as u64)).unwrap();
            let norm = gpu.upload_f32(&Fixture::random(n * rows, 89)).unwrap();
            let mut gates = gpu.upload_f32(&vec![0.0; n * rows]).unwrap();
            let mut out = gpu.upload_f32(&vec![0.0; n * width]).unwrap();
            gpu.matmul(kind.id(), &up, rows, columns, row_bytes, &x, n, &mut gates).unwrap();
            gpu.hyper_mix(&norm, &gates, n, streams, width, &mut out).unwrap();
            let expected = out.download_f32(n * width).unwrap();
            let mut out = gpu.upload_f32(&vec![f32::NAN; n * width]).unwrap();
            assert!(
                gpu.hyper_up_mix(kind.id(), &up, width, columns, row_bytes, &x, n, streams, &norm, &mut out).unwrap()
            );
            for (a, b) in out.download_f32(n * width).unwrap().iter().zip(expected) {
                assert!((a - b).abs() <= 2e-6 * (1.0 + b.abs()), "n={n}, columns={columns}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn hyper_down_matches_unfused_products_and_declines_before_writes() {
    let Some(gpu) = Fixture::gpu() else { return };
    let kind = GGMLType::Q8_0;
    let (columns, rank, streams) = (4096, 129, 4);
    let row_bytes = columns / 32 * 34;
    let matrix = |rows, seed| {
        let mut bytes = vec![0; row_bytes * rows];
        kind.quantize(&Fixture::random(rows * columns, seed), &mut bytes).unwrap();
        gpu.upload(&bytes).unwrap()
    };
    let down = matrix(rank, 101);
    let inject = matrix(streams, 103);
    for n in 1..=5 {
        let input = gpu.upload_f32(&Fixture::random(columns * n, n as u64)).unwrap();
        let new = |rows| gpu.upload_f32(&vec![7.0; rows * n]).unwrap();
        let (mut low, mut weights) = (new(rank), new(streams));
        let run = gpu
            .hyper_down_q8(&input, n, columns, row_bytes, [(&down, rank, &mut low), (&inject, streams, &mut weights)])
            .unwrap();
        assert_eq!(run, n <= 4);
        let (mut a, mut b) = (new(rank), new(streams));
        if run {
            gpu.matmuls(
                kind.id(),
                &mut [(&down, rank, &mut a), (&inject, streams, &mut b)],
                columns,
                row_bytes,
                &input,
                n,
            )
            .unwrap();
            let scale = 1.0 / streams as f32;
            gpu.activate(&mut a, rank * n, scale, 1).unwrap();
            gpu.activate(&mut b, streams * n, scale, 0).unwrap();
        }
        for (x, y, len) in [(low, a, rank * n), (weights, b, streams * n)] {
            for (got, want) in x.download_f32(len).unwrap().into_iter().zip(y.download_f32(len).unwrap()) {
                assert!((got - want).abs() <= 2e-6 * (1.0 + want.abs()), "{got} vs {want}");
            }
        }
    }
    let input = gpu.upload_f32(&vec![0.0; columns]).unwrap();
    let mut low = gpu.upload_f32(&vec![0.0; rank]).unwrap();
    let mut weights = gpu.upload_f32(&vec![0.0; streams]).unwrap();
    assert!(
        gpu.hyper_down_q8(&input, 1, columns, row_bytes, [(&inject, rank, &mut low), (&inject, streams, &mut weights)])
            .is_err()
    );
}

#[test]
fn greedy_matches_first_maximum_for_full_vocabularies_and_special_values() {
    let Some(gpu) = Fixture::gpu() else { return };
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
        let values = gpu.upload_f32(&logits).unwrap();
        let mut got = [Some(u32::MAX); 9];
        assert!(gpu.greedy(&values, d, &mut got).unwrap());
        assert_eq!(got.as_slice(), reference, "width {d}");
        for bad in [0, d + 1, usize::MAX] {
            assert!(gpu.greedy(&values, bad, &mut got).is_err());
            assert_eq!(got.as_slice(), reference);
        }
    }
}

#[test]
fn q8_tiles_preserve_every_supported_half_scale_exactly() {
    let columns = 256;
    let mut input = vec![0; columns * 17];
    let mut tile = vec![0; input.len()];
    assert!(!GPU::pack_q8_tile(0, &[], &mut []));
    assert!(!GPU::pack_q8_tile(columns, &input[1..], &mut tile));
    assert!(!GPU::pack_q8_tile(columns, &input, &mut tile[1..]));
    for bits in 0..=u16::MAX {
        input[..2].copy_from_slice(&bits.to_le_bytes());
        let before = half::f16::from_bits(bits).to_f32();
        let packed = GPU::pack_q8_tile(columns, &input, &mut tile);
        assert_eq!(packed, before.abs() < 0.5, "scale {bits:04x}");
        if packed {
            let at = columns * 16;
            let shifted = u16::from_le_bytes([tile[at], tile[at + 1]]);
            let after = half::f16::from_bits(shifted).to_f32();
            assert_eq!((before * 1024.0).to_bits(), after.to_bits());
            assert!(after == 0.0 || after.abs() >= half::f16::MIN_POSITIVE.to_f32());
        }
    }
}

#[test]
fn q8_tiles_cover_exact_vectors_and_partial_prompt_tiles() {
    let Some(gpu) = Fixture::gpu() else { return };
    if !gpu.matrix_cores() {
        return;
    }
    for (rows, columns) in [(64, 256), (128, 1024), (448, 1536), (1024, 3584), (6208, 256)] {
        let tile_size = 17 * columns;
        let mut data = vec![0; rows / 16 * tile_size];
        let mut tiles = vec![0; data.len()];
        let mut decoded = vec![0.; rows * columns];
        for (i, block) in data.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            let row = i / (columns / 32);
            let bits = [1u16, 0x83ff, 0x1045, 0x37ff, 0xb7ff, 0x8000, 0x0400, 0x22b2][(row + i) % 8];
            block[..2].copy_from_slice(&bits.to_le_bytes());
            for (j, v) in block[2..].iter_mut().enumerate() {
                *v = (i * 421 + 71 * j + row * 17) as u8;
            }
        }
        GGMLType::Q8_0.dequantize(&data, &mut decoded).unwrap();
        for (src, dst) in data.chunks_exact(tile_size).zip(tiles.chunks_exact_mut(tile_size)) {
            assert!(GPU::pack_q8_tile(columns, src, dst));
        }
        let raw = gpu.upload(&data).unwrap();
        let tiled = gpu.upload(&tiles).unwrap();
        for n in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 257, 512] {
            if rows > 1024 && n != 512 {
                continue;
            }
            let mut x = Fixture::random(n * columns, n as u64);
            for (i, x) in x.iter_mut().enumerate() {
                *x *= [1e-12, 1., 1e9][i / columns % 3];
            }
            let input = gpu.upload_f32(&x).unwrap();
            let mut out = gpu.upload_f32(&vec![f32::NAN; n * rows + 1]).unwrap();
            gpu.q8_tiles(&mut [(&tiled, rows, &mut out)], columns, &input, n).unwrap();
            let got = out.download_f32(n * rows + 1).unwrap();
            if rows >= 128 {
                let second = gpu.upload(&tiles[..tile_size * 4]).unwrap();
                let mut smaller = gpu.zeros(n * 64 * 4).unwrap();
                let mut batch = gpu.zeros(n * rows * 4).unwrap();
                gpu.q8_tiles(&mut [(&second, 64, &mut smaller), (&tiled, rows, &mut batch)], columns, &input, n)
                    .unwrap();
                assert_eq!(batch.download_f32(n * rows).unwrap(), &got[..n * rows]);
                for (i, v) in smaller.download_f32(n * 64).unwrap().as_chunks::<64>().0.iter().enumerate() {
                    assert_eq!(v, &got[i * rows..][..64]);
                }
            }
            assert!(got[n * rows].is_nan());
            assert!(got[..n * rows].iter().all(|x| x.is_finite()));
            if n <= 8 && columns >= 1024 {
                let mut y = gpu.zeros(n * rows * 4).unwrap();
                gpu.matmul(GGMLType::Q8_0.id(), &raw, rows, columns, columns / 32 * 34, &input, n, &mut y).unwrap();
                let old = y.download_f32(n * rows).unwrap();
                let mismatch = old.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(mismatch, 0, "{rows} {columns} {n}");
            }
            if n == 1 {
                let short = gpu.zeros(data.len() - 1).unwrap();
                assert!(gpu.q8_tiles(&mut [(&short, rows, &mut out)], columns, &input, n).is_err());
                assert!(gpu.q8_tiles(&mut [(&tiled, rows - 1, &mut out)], columns, &input, n).is_err());
                assert!(gpu.q8_tiles(&mut [(&tiled, rows, &mut out)], columns - 1, &input, n).is_err());
                assert!(gpu.q8_tiles(&mut [(&tiled, rows, &mut out)], columns, &input, n + 1).is_err());
            }
            for t in [0, n / 2, n - 1] {
                for r in (0..rows).step_by(13).chain([rows - 1]) {
                    let values = x[t * columns..][..columns]
                        .iter()
                        .zip(&decoded[r * columns..][..columns])
                        .map(|(&a, &b)| f64::from(a) * f64::from(b));
                    let correct = values.clone().sum::<f64>();
                    let abs = values.map(f64::abs).sum::<f64>();
                    let actual = f64::from(got[t * rows + r]);
                    assert!(
                        (actual - correct).abs() <= 1.1e-3 * abs,
                        "{rows}x{columns} n={n} t={t} r={r} got {actual} expected {correct}"
                    );
                }
            }
        }
    }
}

#[test]
fn mixed_expert_rows_keep_route_order_and_reject_short_tables() {
    let Some(gpu) = Fixture::gpu() else { return };
    let (n, k, width) = (2, 4, 67);
    let data = Fixture::random((k + 1) * n * width, 731);
    let mut slots = data.clone();
    let mut host = vec![None; n * k];
    for i in [1, 3, 4, 7] {
        host[i] = Some(&data[i * width..][..width]);
        slots[i * width..][..width].fill(f32::NAN);
    }
    let slots = gpu.upload_f32(&slots).unwrap();
    let full = gpu.upload_f32(&data).unwrap();
    for shared in [true, false] {
        let mut weights = Fixture::random(n * k + if shared { n } else { 0 }, 654);
        weights[3] = 0.0;
        let w = gpu.upload_f32(&weights).unwrap();
        let mut expected = gpu.zeros(n * width * 4).unwrap();
        gpu.moe_combine(&full, &w, shared, false, n, k, width, &mut expected).unwrap();
        let expected = expected.download_f32(n * width).unwrap();
        let mut output = gpu.upload_f32(&vec![-13.; n * width + 1]).unwrap();
        for held in [0, 1, 3, 5, 8] {
            let mut by_slot = vec![None; n * k];
            for i in 0..held {
                by_slot[i] = Some(&data[i * width..][..width]);
            }
            gpu.moe_combine_rows(&full, &weights, &by_slot, shared, n, k, width, &mut output).unwrap();
            assert_eq!(output.download_f32(n * width).unwrap(), expected);
        }
        gpu.moe_combine_rows(&slots, &weights, &host, shared, n, k, width, &mut output).unwrap();
        let mut short = host.clone();
        short[7] = Some(&data[..width - 1]);
        assert!(gpu.moe_combine_rows(&slots, &weights, &short, shared, n, k, width, &mut output).is_err());
        assert!(gpu.moe_combine_rows(&slots, &weights, &host[..7], shared, n, k, width, &mut output).is_err());
        assert!(gpu.moe_combine_rows(&slots, &weights[..7], &host, shared, n, k, width, &mut output).is_err());
        assert!(gpu.moe_combine_rows(&slots, &weights, &host, shared, usize::MAX, 2, width, &mut output).is_err());
        assert!(gpu.moe_combine_rows(&w, &weights, &host, shared, n, k, width, &mut output).is_err());
        let mut short_output = gpu.zeros((n * width - 1) * 4).unwrap();
        assert!(gpu.moe_combine_rows(&slots, &weights, &host, shared, n, k, width, &mut short_output).is_err());
        let result = output.download_f32(n * width + 1).unwrap();
        assert_eq!(&result[..n * width], expected);
        assert_eq!(result[n * width], -13.0);
    }
}
