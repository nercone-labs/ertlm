//! Decoding and matrix products against ertlm-quant's CPU decoders, which
//! equal ggml's bit for bit.

mod common;

use std::sync::Arc;

use common::Fixture;
use ertlm_device::{BackendKind, Device, DeviceBuffer, DeviceSettings, Product};
use ertlm_quant::GGMLType;

#[test]
fn decoding_equals_the_host() {
    Fixture::each(|device| {
        for f in Fixture::of_every_type() {
            let elements: usize = f.element_type.layout().elements;
            let mut expected: Vec<f32> = vec![0.0; f.count * elements];
            f.element_type.dequantize(&f.blocks, &mut expected).unwrap();
            let weights: DeviceBuffer = device.upload(&f.blocks).unwrap();
            let mut out: DeviceBuffer = device.alloc(expected.len() * 4).unwrap();
            device.dequantize(f.element_type, &weights, f.count, &mut out).unwrap();
            let got: Vec<f32> = out.download_f32(expected.len()).unwrap();
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                let same: bool = g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()) || (g - e).abs() <= 1e-6 * e.abs()
                    // Devices may take subnormal numbers for zero.
                    || (e.is_subnormal() && g.abs() <= f32::MIN_POSITIVE);
                assert!(same, "{} element {i}: kernel {g}, host {e}", f.element_type);
            }
        }
    });
}

#[test]
fn wide_floats_become_the_nearest() {
    Fixture::each(|device| {
        let mut values: Vec<f64> = Fixture::random(200, 5).iter().map(|v| f64::from(*v) / 3.0).collect();
        // Ties to even, a carry into the exponent, overflow, and what is no number.
        values.extend([
            0.0,
            -0.0,
            1.0 + 2f64.powi(-24),
            1.0 + 3.0 * 2f64.powi(-24),
            2.0 - 2f64.powi(-30),
            1e39,
            -1e300,
        ]);
        values.extend([f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e-300, f64::from(f32::MIN_POSITIVE)]);
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = device.alloc(values.len() * 4).unwrap();
        device.dequantize(GGMLType::F64, &device.upload(&bytes).unwrap(), values.len(), &mut out).unwrap();
        for (got, value) in out.download_f32(values.len()).unwrap().iter().zip(&values) {
            let expected = *value as f32;
            assert!(got.to_bits() == expected.to_bits() || (got.is_nan() && expected.is_nan()), "{value}: {got}");
        }
        let floats = Fixture::random(100, 6);
        let mut out = device.alloc(400).unwrap();
        device.dequantize(GGMLType::F32, &device.upload_f32(&floats).unwrap(), 100, &mut out).unwrap();
        assert_eq!(out.download_f32(100).unwrap(), floats);
    });
}

/// The last block of a buffer may end where the memory the device can reach
/// ends. Mibri's CPU backend reads the host's own memory, where touching a
/// mapped page beyond the end of its file ends the process.
#[test]
fn decoding_reads_nothing_beyond_the_last_block() {
    Fixture::each(|device| {
        if device.info().backend != BackendKind::CPU {
            return;
        }
        let page = Device::page_size();
        for f in Fixture::all().into_iter().filter(|f| !f.element_type.is_integer()) {
            let layout = f.element_type.layout();
            for count in [1, f.count.min(page / layout.bytes)] {
                let blocks = &f.blocks[..count * layout.bytes];
                let mut contents = vec![0u8; page - blocks.len()];
                contents.extend_from_slice(blocks);
                let path = std::env::temp_dir().join(format!("ertlm-device-last-block-{}", std::process::id()));
                std::fs::write(&path, &contents).unwrap();
                let file = std::fs::File::open(&path).unwrap();
                std::fs::remove_file(&path).unwrap();
                // SAFETY: nothing else has the file, and the page beyond its
                // end is not touched here.
                let map = Arc::new(unsafe { memmap2::MmapOptions::new().len(2 * page).map(&file) }.unwrap());
                let data = &map[page - blocks.len()..page];
                // SAFETY: the registration holds the mapping, which nothing writes to.
                let registration = unsafe { device.register(data, Some(map.clone())) }.unwrap();
                let weights = registration.buffer(data).unwrap().expect("one import");
                let mut expected = vec![0.0f32; count * layout.elements];
                f.element_type.dequantize(blocks, &mut expected).unwrap();
                let mut out = device.alloc(expected.len() * 4).unwrap();
                device.dequantize(f.element_type, &weights, count, &mut out).unwrap();
                assert_eq!(out.download_f32(expected.len()).unwrap().len(), expected.len());
                // Products of few tokens read weights in another way.
                let columns = expected.len();
                if columns.is_multiple_of(32) {
                    for n in [1usize, 3, 40] {
                        let x = device.upload_f32(&vec![1.0; n * columns]).unwrap();
                        let mut out = device.alloc(n * 4).unwrap();
                        device.matmul(f.element_type, &weights, 1, columns, blocks.len(), &x, n, &mut out).unwrap();
                        assert_eq!(out.download_f32(n).unwrap().len(), n);
                    }
                }
            }
        }
    });
}

#[test]
fn products_equal_the_exact_sum() {
    let settings = |exact| DeviceSettings { exact, ..DeviceSettings::default() };
    Fixture::each_with(&[settings(false), settings(true)], |device| {
        for f in Fixture::all() {
            if f.element_type.is_integer() {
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
            let w: DeviceBuffer = device.upload(&weights).unwrap();
            for n in [1usize, 3, 70] {
                let x: Vec<f32> = Fixture::random(n * columns, 7 + n as u64);
                let xb: DeviceBuffer = device.upload_f32(&x).unwrap();
                let mut out: DeviceBuffer = device.zeros(n * rows.len() * 4).unwrap();
                device.matmul(f.element_type, &w, rows.len(), columns, row_bytes, &xb, n, &mut out).unwrap();
                let got: Vec<f32> = out.download_f32(n * rows.len()).unwrap();
                for t in 0..n {
                    for (r, (_, values)) in rows.iter().enumerate() {
                        let terms = values.iter().zip(&x[t * columns..(t + 1) * columns]);
                        let exact: f64 = terms.clone().map(|(a, b)| *a as f64 * *b as f64).sum();
                        let magnitude: f64 = terms.map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                        let g: f64 = got[t * rows.len() + r] as f64;
                        // Products over many tokens may run on matrix units, which
                        // round both inputs to f16 (2^-11 each). Those over few may
                        // round the activations to 8 bits unless told not to: in
                        // units of max|x| / 127 of each 32 values, to the nearest,
                        // so that each moves by at most max|x| / 254.
                        let many: bool = n > 8;
                        let relative: f64 = if many { 1e-3 } else { 1e-4 };
                        let quantized: f64 = if !many && !device.is_exact() {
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
    });
}

/// Products of many tokens whose activations lie far outside f16's range
/// or deep in its subnormals (matrix cores may compute in f16) equal the
/// exact sum as closely as others do: the inputs are rounded with f16's
/// precision kept, neither overflowed nor flushed toward zero.
#[test]
fn products_of_very_large_or_small_activations_equal_the_exact_sum() {
    Fixture::each(|device| {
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
            let w: DeviceBuffer = device.upload(&stored).unwrap();
            let xb: DeviceBuffer = device.upload_f32(&x).unwrap();
            let mut out: DeviceBuffer = device.zeros(n * rows * 4).unwrap();
            let row_bytes: usize = stored.len() / rows;
            device.matmul(element_type, &w, rows, columns, row_bytes, &xb, n, &mut out).unwrap();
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
    });
}

/// Rounding the two coefficients to half would make these scores equal,
/// which can change the discrete choice of an expert or an index block.
#[test]
fn dense_f32_projections_preserve_small_score_differences() {
    Fixture::each(|device| {
        let (rows, columns) = (131, 64);
        let step = 1.0f32 / 8192.0;
        let weights = (0..rows * columns)
            .map(|i| if i % 2 == 0 && (i / columns) % 2 == 0 { 1.0 + step } else { 1.0 })
            .collect::<Vec<_>>();
        let weights = device.upload_f32(&weights).unwrap();
        for n in [1, 16, 64, 140, 256, 512] {
            let values = (0..n * columns).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect::<Vec<_>>();
            let x = device.upload_f32(&values).unwrap();
            let mut y = device.zeros(rows * n * 4).unwrap();
            device.matmul(GGMLType::F32, &weights, rows, columns, columns * 4, &x, n, &mut y).unwrap();
            for (i, score) in y.download_f32(rows * n).unwrap().iter().enumerate() {
                let expected = if (i % rows) % 2 == 0 { step * (columns / 2) as f32 } else { 0.0 };
                assert_eq!(*score, expected, "{n} tokens, result {i}");
            }
        }
    });
}

/// Rounding inputs to eight bits must not hide what is broken.
#[test]
fn products_of_broken_inputs_are_not_finite() {
    Fixture::each(|device| {
        let (ty, rows, columns) = (GGMLType::Q8_0, 3, 256);
        let row_bytes = columns / 32 * 34;
        let mut weights = vec![1u8; rows * row_bytes];
        weights.as_chunks_mut::<34>().0.iter_mut().for_each(|block| block[..2].copy_from_slice(&[0x00, 0x3c]));
        let w = device.upload(&weights).unwrap();
        for (n, broken) in [1usize, 4, 20].into_iter().flat_map(|n| [(n, f32::NAN), (n, f32::INFINITY)]) {
            let mut x = vec![1.0f32; n * columns];
            x[(n - 1) * columns + 77] = broken;
            let xb = device.upload_f32(&x).unwrap();
            let mut out = device.zeros(n * rows * 4).unwrap();
            device.matmul(ty, &w, rows, columns, row_bytes, &xb, n, &mut out).unwrap();
            let got = out.download_f32(n * rows).unwrap();
            let (whole, wrong) = got.split_at((n - 1) * rows);
            assert!(whole.iter().all(|v| (v - columns as f32).abs() < 1e-2 * columns as f32), "{n}: {whole:?}");
            assert!(wrong.iter().all(|v| !v.is_finite()), "{n} {broken}: {wrong:?}");
        }
    });
}

/// Processors read plain floats at any address, too.
#[test]
fn processors_read_floats_at_any_address() {
    let (rows, columns) = (3usize, 64usize);
    Fixture::each(|device| {
        if !device.is_processor() {
            return;
        }
        for element_type in [GGMLType::F32, GGMLType::F16, GGMLType::BF16] {
            let row_bytes = columns * element_type.layout().bytes;
            let mut matrix = vec![0u8; rows * row_bytes];
            element_type.quantize(&Fixture::random(rows * columns, 3), &mut matrix).unwrap();
            for (offset, stride) in [(1, row_bytes), (3, row_bytes + 1), (0, row_bytes + 5)] {
                let mut bytes = vec![0xffu8; offset + rows * stride];
                for (row, values) in matrix.chunks(row_bytes).enumerate() {
                    bytes[offset + row * stride..][..row_bytes].copy_from_slice(values);
                }
                let (aligned, anywhere) = (device.upload(&matrix).unwrap(), device.upload(&bytes).unwrap());
                for n in [1usize, 3, 20] {
                    let x = device.upload_f32(&Fixture::random(n * columns, 4)).unwrap();
                    let results =
                        [(&aligned, 0, row_bytes), (&anywhere, offset, stride)].map(|(weights, at, stride)| {
                            let mut out = device.alloc(4 * n * rows).unwrap();
                            device
                                .matmul_at(element_type, weights, at, rows, columns, stride, &x, n, &mut out)
                                .unwrap();
                            out.download_f32(n * rows).unwrap()
                        });
                    assert_eq!(results[0], results[1], "{element_type} at {offset} with rows of {stride}, {n} tokens");
                }
            }
        }
    });
}

/// Odd byte offsets and odd numbers of padding bytes are valid matrix
/// views. All values here are exact integers so a misplaced byte is visible.
#[test]
fn q8_odd_addresses_match_the_cpu_including_grouped_and_short_rows() {
    let exact = DeviceSettings { exact: true, ..DeviceSettings::default() };
    Fixture::each_with(&[exact], |device| {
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
                let wb = device.upload(&data).unwrap();
                for n in [1, 3, 8, 9, 65] {
                    let x: Vec<f32> = (0..n * cols).map(|i| (i % 5) as f32 - 2.0).collect();
                    let xb = device.upload_f32(&x).unwrap();
                    let mut y = device.zeros(n * rows * 4).unwrap();
                    device.matmul_at(ty, &wb, offset, rows, cols, stride, &xb, n, &mut y).unwrap();
                    let got = y.download_f32(n * rows).unwrap();
                    for (t, input) in x.chunks_exact(cols).enumerate() {
                        for (r, row) in w.chunks_exact(cols).enumerate() {
                            let expected: f32 = input.iter().zip(row).map(|(a, b)| a * b).sum();
                            assert_eq!(
                                got[t * rows + r],
                                expected,
                                "offset={offset} stride={stride} n={n} r={r} t={t}"
                            );
                        }
                    }
                    if offset == 0 {
                        let mut y2 = device.zeros(n * rows * 4).unwrap();
                        let mut both = [Product::new(&wb, rows, &mut y), Product::new(&wb, rows, &mut y2)];
                        device.products(ty, &mut both, cols, stride, &xb, n).unwrap();
                        assert_eq!(y.download_f32(n * rows).unwrap(), got);
                        assert_eq!(y2.download_f32(n * rows).unwrap(), got);
                    }
                }
            }
        }
    });
}

/// between rows. Neither the first block nor the stride must be aligned.
#[test]
fn packed_products_cover_partial_groups_and_padded_rows() {
    Fixture::each(|device| {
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
            let w = device.upload(&data).unwrap();
            for n in [16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 192, 193, 256, 512, 517] {
                let mut x = Fixture::random(n * columns, n as u64);
                for (i, v) in x.iter_mut().enumerate() {
                    *v *= [1.0, 1e-6, 1e6][i / columns % 3];
                }
                let xb = device.upload_f32(&x).unwrap();
                let mut y = device.zeros(n * rows * 4).unwrap();
                device.matmul_at(ty, &w, offset, rows, columns, stride, &xb, n, &mut y).unwrap();
                let y = y.download_f32(n * rows).unwrap();
                assert!(y.iter().all(|v| v.is_finite()));
                // The rows in two allocations, divided inside of a tile and on
                // its boundary, with the padding at the end of both.
                let first = if n % 2 == 0 { 384 } else { 291 };
                let at = offset + first * stride;
                let (front, back) = (device.upload(&data[offset..at]).unwrap(), device.upload(&data[at..]).unwrap());
                let mut split = device.zeros(n * rows * 4).unwrap();
                for (weights, out_at, count) in [(&front, 0, first), (&back, first, rows - first)] {
                    let product = Product { weights, offset: 0, rows: count, out: &mut split, out_at, out_row: rows };
                    device.products(ty, &mut [product], columns, stride, &xb, n).unwrap();
                }
                // (Where a row lies in a tile may change the order in which its
                // products are added, and so the last digits.)
                let split = split.download_f32(rows * n).unwrap();
                for t in [0, 1, 2, n / 2, n - 1] {
                    let x = &x[t * columns..][..columns];
                    for (r, row) in decoded.chunks_exact(columns).enumerate() {
                        let terms = x.iter().zip(row).map(|(&a, &b)| f64::from(a) * f64::from(b));
                        let exact = terms.clone().sum::<f64>();
                        let magnitude = terms.map(f64::abs).sum::<f64>();
                        for (what, y) in [("whole", &y), ("split", &split)] {
                            let got = f64::from(y[t * rows + r]);
                            let near = (got - exact).abs() <= 1e-3 * magnitude;
                            assert!(near, "{ty} {n} {t} {r}, {what}: {got} {exact}");
                        }
                    }
                }
            }
        }
    });
}

/// A product that would keep a device busy for too long at once is divided, which
/// nobody sees: every row's results are those of a product of fewer rows.
#[test]
fn large_products_equal_those_of_their_parts() {
    Fixture::each(|device| {
        let (n, columns, rows): (usize, usize, usize) = (2048, 4096, 24576);
        let layout = GGMLType::Q8_0.layout();
        let row_bytes = columns / layout.elements * layout.bytes;
        // (Rows of a few that lie one byte apart: enough to differ.)
        let block =
            |i: usize| (0x2C00u16).to_le_bytes().into_iter().chain((0..32).map(move |j| (i * 37 + j * 101) as u8));
        let weights: Vec<u8> = (0..rows * columns / 32).flat_map(|i| block(i + i / 4099)).collect();
        let weights = device.upload(&weights).unwrap();
        let x = device.upload_f32(&Fixture::random(n * columns, 5)).unwrap();
        let mut whole = device.alloc(n * rows * 4).unwrap();
        device.matmul(GGMLType::Q8_0, &weights, rows, columns, row_bytes, &x, n, &mut whole).unwrap();
        let mut parts = device.alloc(n * rows * 4).unwrap();
        for (first, end) in [(0, 8192), (8192, rows)] {
            let part = Product {
                offset: first * row_bytes,
                out_at: first,
                out_row: rows,
                ..Product::new(&weights, end - first, &mut parts)
            };
            device.products(GGMLType::Q8_0, &mut [part], columns, row_bytes, &x, n).unwrap();
        }
        let (whole, parts) = (whole.download_f32(n * rows).unwrap(), parts.download_f32(n * rows).unwrap());
        assert!(whole.iter().any(|value| value.abs() > 1.0));
        assert!(whole == parts);
    });
}
