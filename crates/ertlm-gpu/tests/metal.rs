#![cfg(all(feature = "metal", target_arch = "aarch64", target_os = "macos"))]

use ertlm_gpu::metal::{Mapping, Matrix, Product, Queue};
use ertlm_quant::GGMLType;
use memmap2::{Mmap, MmapMut};

/// A queue with the Metal 4 tensor kernels allowed or not, or `None` where
/// there is no Metal to test (unless `ERTLM_REQUIRE_METAL` says there must be).
fn open(tensors: bool) -> Option<Queue> {
    match Queue::open_with(tensors) {
        Ok(queue) => Some(queue),
        Err(error) if error.starts_with("Metal requires") && std::env::var_os("ERTLM_REQUIRE_METAL").is_none() => {
            eprintln!("{error}; skipping Metal tests");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

#[test]
fn the_tensor_kernels_are_used_where_allowed_and_only_there() {
    let (Some(with), Some(without)) = (open(true), open(false)) else { return };
    assert!(!without.tensors());
    if std::env::var_os("ERTLM_REQUIRE_METAL_TENSORS").is_some() {
        assert!(with.tensors(), "the Metal 4 tensor kernels were required but are unavailable");
    }
    // What `open` chooses is what the device has.
    assert_eq!(Queue::open().unwrap().tensors(), with.tensors());
}

#[test]
fn metal_products_match_ggml() {
    // Both kinds of kernels for 16 tokens and more, where the device has
    // both: one device otherwise runs only one of them.
    for tensors in [true, false] {
        let Some(queue) = open(tensors) else { return };
        products_match_ggml(queue);
    }
}

fn products_match_ggml(mut queue: Queue) {
    let reference: &[u8] = include_bytes!("../../ertlm-quant/tests/data/ggml_dequant.bin");
    let mut cursor: usize = 0;
    let mut tested: Vec<u32> = Vec::new();
    while cursor < reference.len() {
        let word = |i: usize| -> usize {
            u32::from_le_bytes(reference[cursor + i * 4..cursor + (i + 1) * 4].try_into().unwrap()) as usize
        };
        let (id, blocks, bytes, elements) = (word(0) as u32, word(1), word(2), word(3));
        cursor += 16;
        let weights: &[u8] = &reference[cursor..cursor + blocks * bytes];
        cursor += blocks * bytes;
        let expected: &[u8] = &reference[cursor..cursor + elements * 4];
        cursor += elements * 4;

        let Some((block, block_size)) = Queue::layout(id) else { continue };
        assert_eq!(block_size, bytes);
        assert_eq!(block * blocks, elements);
        let row_blocks: usize = 33usize.div_ceil(block);
        let columns: usize = row_blocks * block;
        let row_bytes: usize = row_blocks * block_size;
        let row_width: usize = columns * 4;
        let (values, finite_weights): (Vec<Vec<f32>>, Vec<&[u8]>) = expected
            .chunks_exact(row_width)
            .zip(weights.chunks_exact(row_bytes))
            .filter_map(|(row, w)| {
                let values: Vec<f32> = row.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
                values.iter().all(|x| x.is_finite() && x.abs() < 10000.0).then_some((values, w))
            })
            .take(35)
            .unzip();
        if values.is_empty() {
            continue;
        }
        let rows: usize = values.len();
        let page: usize = Queue::page_size();
        let offset: usize = 41;
        let len: usize = (offset + rows * row_bytes).next_multiple_of(page);
        let mut pages: MmapMut = MmapMut::map_anon(len).unwrap();
        for (dst, src) in pages[offset..offset + rows * row_bytes].chunks_exact_mut(row_bytes).zip(finite_weights) {
            dst.copy_from_slice(src);
        }
        let pages: Mmap = pages.make_read_only().unwrap();
        // SAFETY: The read-only mmap is page-aligned and lives until after the Metal buffer is released.
        let mapping: Mapping = unsafe { queue.map(pages.as_ptr(), pages.len()) }.expect("read-only Metal mapping");
        let kind: GGMLType = GGMLType::from_id(id).unwrap();
        let short = matches!(kind, GGMLType::Q4_K | GGMLType::Q5_K | GGMLType::Q6_K | GGMLType::Q8_0);
        let batches: &[usize] = if short { &[1, 2, 3, 4, 5, 8, 11, 15, 33] } else { &[1, 5, 33] };
        for &n in batches {
            let x: Vec<f32> = (0..n * columns).map(|i: usize| ((i * 991) % 101) as f32 / 101.0 - 0.5).collect();
            let mut output: Vec<f32> = vec![0.0; n * rows];
            let mut other: Vec<f32> = vec![0.0; n];
            let mut jobs: [Product<'_>; 2] = [
                Product {
                    weight: Matrix { mapping: &mapping, offset, element_type: id, rows, row_bytes },
                    output: &mut output,
                },
                Product {
                    weight: Matrix { mapping: &mapping, offset, element_type: id, rows: 1, row_bytes },
                    output: &mut other,
                },
            ];
            queue.matmuls(&x, n, &mut jobs).unwrap_or_else(|e| panic!("{kind}: {e}"));
            for (token, (result, activation)) in output.chunks_exact(rows).zip(x.chunks_exact(columns)).enumerate() {
                assert_eq!(result[0], other[token]);
                for (actual, row) in result.iter().zip(&values) {
                    let terms = row.iter().zip(activation).map(|(a, b)| f64::from(*a) * f64::from(*b));
                    let exact: f64 = terms.clone().sum();
                    let magnitude: f64 = terms.map(f64::abs).sum();
                    assert!(
                        (f64::from(*actual) - exact).abs() <= 1e-5 * magnitude + 1e-6,
                        "{kind} {n}: {actual} vs {exact}"
                    );
                }
            }
        }
        tested.push(id);
    }
    for kind in [GGMLType::Q8_0, GGMLType::MXFP4] {
        assert!(tested.contains(&kind.id()), "{kind} was not tested");
    }

    let page: usize = Queue::page_size();
    let mut memory: MmapMut = MmapMut::map_anon(page).unwrap();
    for (i, bytes) in memory.as_chunks_mut::<4>().0.iter_mut().take(33).enumerate() {
        bytes.copy_from_slice(&(i as f32).to_le_bytes());
    }
    let memory: Mmap = memory.make_read_only().unwrap();
    // SAFETY: The read-only mmap is page-aligned and outlives its Metal view.
    let mapping: Mapping = unsafe { queue.map(memory.as_ptr(), memory.len()) }.unwrap();
    for n in [1, 17] {
        let input: Vec<f32> = vec![1.0; n * 33];
        let mut output: Vec<f32> = vec![0.0; n];
        let matrix: Matrix<'_> = Matrix { mapping: &mapping, offset: 0, element_type: 0, rows: 1, row_bytes: 132 };
        queue.matmuls(&input, n, &mut [Product { weight: matrix, output: &mut output }]).unwrap();
        assert_eq!(output, vec![528.0; n]);
        // The first projection is 528; the gate and up are both clamped to
        // 2; the down weight is the scalar 3 at the fourth matrix element.
        let down: Matrix<'_> = Matrix { offset: 12, row_bytes: 4, ..matrix };
        queue.swiglu(&input, n, [matrix, matrix, down], Some(2.0), &mut output).unwrap();
        for value in output {
            assert!((value - 12.0 / (1.0 + (-2.0f32).exp())).abs() < 2e-5, "{value}");
        }
    }
}

#[test]
fn half_tiles_retry_the_entire_batch_on_overflow() {
    let Some(queue) = open(true) else { return };
    let mut queue = queue.with_half_tiles(true);
    let (n, rows, offset, row_bytes) = (35, 33, 41, 34);
    let mut pages = MmapMut::map_anon(Queue::page_size()).unwrap();
    for i in 0..=rows {
        let block = &mut pages[offset + i * row_bytes..][..row_bytes];
        let (scale, coefficient) = if i == rows { (0x7bff_u16, 2) } else { (0x3c00_u16, 1) };
        block[..2].copy_from_slice(&scale.to_le_bytes());
        block[2] = coefficient;
    }
    let pages = pages.make_read_only().unwrap();
    // SAFETY: The read-only mapping is page-aligned and outlives the Metal buffer.
    let mapping = unsafe { queue.map(pages.as_ptr(), pages.len()) }.unwrap();
    let matrix = |at, count| Matrix {
        mapping: &mapping,
        offset: offset + at * row_bytes,
        element_type: 8,
        rows: count,
        row_bytes,
    };
    let mut output = vec![0.0; n * rows];
    let mut other = vec![0.0; n];
    for (last, wide) in [(1.0, false), (70000.0, false), (1.0, true), (1.0, false)] {
        let mut x = vec![1.0002; n * 32];
        x[(n - 1) * 32] = last;
        queue
            .matmuls(
                &x,
                n,
                &mut [
                    Product { weight: matrix(0, rows), output: &mut output },
                    Product { weight: matrix(if wide { rows } else { 0 }, 1), output: &mut other },
                ],
            )
            .unwrap();
        let rounded = queue.tensors() && !wide && last == 1.0;
        assert_eq!(output[0], if rounded { 1.0 } else { x[0] });
        assert_eq!(output[n * rows - 1], last);
        assert_eq!(other[n - 1], if wide { 131008.0 } else { last });
    }
    // A finite gate and up can still overflow half at the down projection.
    queue.swiglu(&vec![320.0; n * 32], n, [matrix(0, 32), matrix(0, 32), matrix(0, 1)], None, &mut other).unwrap();
    assert!(other.iter().all(|&x| x == 102400.0));
}

#[test]
fn a_late_weight_overflow_retries_every_tile_before_publishing() {
    let Some(queue) = open(true) else { return };
    let mut queue = queue.with_half_tiles(true);
    // A final partial tile at both 128- and 64-token widths.
    // The last block has the only
    // coefficient that cannot be represented as a finite half.
    let (n, rows, offset) = (205, 64, 43);
    for columns in [256, 192] {
        let row_bytes = columns / 32 * 34;
        let bytes = (offset + rows * row_bytes + 34usize).next_multiple_of(Queue::page_size());
        let mut pages = MmapMut::map_anon(bytes).unwrap();
        let weights = &mut pages[offset..][..row_bytes * rows];
        for row in weights.chunks_exact_mut(row_bytes) {
            row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            row[2] = 1;
        }
        weights[rows * row_bytes - 34..][..2].copy_from_slice(&0x7bffu16.to_le_bytes());
        weights[rows * row_bytes - 1] = 2;
        let pages = pages.make_read_only().unwrap();
        // SAFETY: The read-only page mapping outlives its Metal view.
        let mapping = unsafe { queue.map(pages.as_ptr(), pages.len()) }.unwrap();
        let matrix = Matrix { mapping: &mapping, offset, element_type: 8, rows, row_bytes };
        let mut x = vec![0.0; n * columns];
        for (t, row) in x.chunks_exact_mut(columns).enumerate() {
            row[0] = 1.0002 + 0.01 * t as f32;
            row[columns - 1] = 1.0;
        }
        let mut y = vec![f32::NAN; n * rows];
        queue.matmuls(&x, n, &mut [Product { weight: matrix, output: &mut y }]).unwrap();
        for (input, output) in x.chunks_exact(columns).zip(y.chunks_exact(rows)) {
            assert!(output[..rows - 1].iter().all(|&v| v == input[0]));
            assert_eq!(output[rows - 1], 131008.0 + input[0]);
        }
    }
}
#[test]
fn full_tiles_and_tails_share_activations_and_precision() {
    for mixed in [false, true] {
        let Some(queue) = open(true) else { return };
        let mut queue = queue.with_half_tiles(mixed);
        let round = |v: f32| half::f16::from_f32(v).to_f32();
        let half = mixed && queue.tensors();
        let (rows, columns, offset) = (64, 512, 41);
        for id in [8, 12, 13, 14] {
            let (elements, bytes) = Queue::layout(id).unwrap();
            let row_bytes = (columns / elements) * bytes;
            let len = (offset + rows * row_bytes).next_multiple_of(Queue::page_size());
            let mut pages = MmapMut::map_anon(len).unwrap();
            let weights = &mut pages[offset..][..rows * row_bytes];
            for (i, block) in weights.chunks_exact_mut(bytes).enumerate() {
                for (j, v) in block.iter_mut().enumerate() {
                    *v = (i * 97 + j * 17 + 123) as u8;
                }
                match id {
                    8 => block[..2].copy_from_slice(&0x2153u16.to_le_bytes()),
                    12 | 13 => block[..4].copy_from_slice(&[83, 0x14, 12, 0x19]),
                    _ => block[208..].copy_from_slice(&0x1342u16.to_le_bytes()),
                }
            }
            let mut w = vec![0.0; rows * columns];
            GGMLType::from_id(id).unwrap().dequantize(weights, &mut w).unwrap();
            let pages = pages.make_read_only().unwrap();
            // SAFETY: This read-only mapping stays live until after the Metal view.
            let mapping = unsafe { queue.map(pages.as_ptr(), pages.len()) }.unwrap();
            let weight = Matrix { mapping: &mapping, offset, element_type: id, rows, row_bytes };
            for (n, overflow) in [
                (16, false),
                (17, true),
                (31, false),
                (32, false),
                (33, false),
                (61, false),
                (64, false),
                (65, false),
                (77, false),
                (97, true),
                (127, false),
                (128, true),
                (129, false),
                (143, false),
                (163, false),
                (192, false),
                (193, false),
                (257, false),
            ] {
                let mut x: Vec<f32> = (0..n * columns).map(|i| ((i * 17 % 137) as f32 - 68.0) * 0.013).collect();
                if overflow {
                    x[(n - 1) * columns] = 70000.0;
                }
                let mut y = vec![f32::NAN; n * rows];
                let mut other = vec![f32::NAN; n * rows];
                queue
                    .matmuls(&x, n, &mut [Product { weight, output: &mut y }, Product { weight, output: &mut other }])
                    .unwrap();
                assert_eq!(y, other);
                for t in [0, 1, 63.min(n - 1), n - 1, n / 2] {
                    let a = &x[t * columns..][..columns];
                    for (r, row) in w.chunks_exact(columns).enumerate() {
                        let terms = a.iter().zip(row).map(|(&u, &v)| {
                            if half && !overflow {
                                f64::from(round(u)) * f64::from(round(v))
                            } else {
                                f64::from(u) * f64::from(v)
                            }
                        });
                        let expected = terms.clone().sum::<f64>();
                        let tolerance = 1e-5 * terms.map(f64::abs).sum::<f64>() + 1e-6;
                        let actual = f64::from(y[t * rows + r]);
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "{id} {n} {t} {r}, half={half} overflow={overflow}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_partial_tile_cannot_overwrite_a_concurrent_projection() {
    let Some(queue) = open(true) else { return };
    let mut queue = queue.with_half_tiles(true);
    // Distinct bands expose reads or writes that stray into the next
    // product, even when all three products share input and output buffers.
    const ROWS: usize = 32;
    for columns in [64usize, 128, 192, 256] {
        let row_bytes = columns / 32 * 34;
        let size = ROWS * 3 * row_bytes;
        let mut pages = MmapMut::map_anon(size.next_multiple_of(Queue::page_size())).unwrap();
        for (i, row) in pages[..size].chunks_exact_mut(row_bytes).enumerate() {
            let block = &mut row[row_bytes - 34..];
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[33] = (i + 1) as u8;
        }
        let pages = pages.make_read_only().unwrap();
        // SAFETY: The immutable pages outlive the queue's view.
        let mapping = unsafe { queue.map(pages.as_ptr(), pages.len()) }.unwrap();
        for n in [16, 31, 33, 65, 97, 127, 129, 143, 191, 193, 257] {
            let mut x = vec![0.0; n * columns];
            for (t, row) in x.chunks_exact_mut(columns).enumerate() {
                row[columns - 1] = (t + 1) as f32;
            }
            let mut y = vec![f32::NAN; n * ROWS * 3];
            let mut jobs = y
                .chunks_exact_mut(n * ROWS)
                .enumerate()
                .map(|(i, output)| Product {
                    weight: Matrix {
                        mapping: &mapping,
                        offset: i * ROWS * row_bytes,
                        element_type: 8,
                        rows: ROWS,
                        row_bytes,
                    },
                    output,
                })
                .collect::<Vec<_>>();
            queue.matmuls(&x, n, &mut jobs).unwrap();
            for (i, &actual) in y.iter().enumerate() {
                let token = i / ROWS % n;
                let row = i % ROWS + i / (n * ROWS) * ROWS;
                assert_eq!(actual, ((row + 1) * (token + 1)) as f32, "{columns} {n} {i}");
            }
        }
    }
}

#[test]
fn fused_half_tiles_reuse_the_buffer_only_after_both_projections() {
    let Some(queue) = open(true) else { return };
    let mut queue = queue.with_half_tiles(true);
    // One nonzero coefficient per row makes the down projection select
    // one activated gate. Its input is twice as wide as the first input.
    let (columns, inner, rows) = (64usize, 128usize, 64usize);
    let gate_bytes = inner * 68;
    let down_bytes = rows * 136;
    let mut pages = MmapMut::map_anon((gate_bytes + down_bytes).next_multiple_of(Queue::page_size())).unwrap();
    for (i, row) in pages[..gate_bytes].as_chunks_mut::<68>().0.iter_mut().enumerate() {
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        row[2 + i % 32] = 1;
    }
    for (i, row) in pages[gate_bytes..][..down_bytes].as_chunks_mut::<136>().0.iter_mut().enumerate() {
        row[102..104].copy_from_slice(&0x3c00u16.to_le_bytes());
        row[104 + i % 32] = 1;
    }
    let pages = pages.make_read_only().unwrap();
    // SAFETY: These immutable pages outlive the Metal mapping.
    let mapping = unsafe { queue.map(pages.as_ptr(), pages.len()) }.unwrap();
    let gate = Matrix { mapping: &mapping, offset: 0, element_type: 8, rows: inner, row_bytes: 68 };
    let down = Matrix { mapping: &mapping, offset: gate_bytes, element_type: 8, rows, row_bytes: 136 };
    for (n, large) in [(128, false), (193, true), (67, false), (257, true), (256, false)] {
        let mut x: Vec<f32> = (0..n * columns).map(|i| 30.0 + (i % 19) as f32 * 0.25).collect();
        // The down projection alone exceeds the range of f16.
        if large {
            x[columns] = 320.0;
        }
        let mut y = vec![f32::NAN; n * rows];
        queue.swiglu(&x, n, [gate, gate, down], None, &mut y).unwrap();
        for (i, &value) in y.iter().enumerate() {
            let v = x[i / rows * columns + i % 32];
            let expected = if !large && queue.tensors() { half::f16::from_f32(v * v).to_f32() } else { v * v };
            assert_eq!(value, expected, "n={n} index={i}");
        }
    }
}

// A 128 x 128 state where only key channel zero has nonzero values.
// Each value head has a different decay. With a single active key,
// scalar arithmetic gives an independent reference for every output.
#[test]
fn a_fused_delta_prompt_commits_the_history_and_state_once() {
    use ertlm_gpu::metal::DeltaNet;

    let Some(queue) = open(true) else { return };
    let mut queue = queue.with_half_tiles(true);
    let (n, d, hv, c) = (193usize, 128usize, 2usize, 512usize);
    let bytes = d / 32 * 34;
    let rows = c + hv * d + 2 * hv;
    let offset = 47;
    let len = (offset + (rows + 2 * hv * 32) * bytes).next_multiple_of(Queue::page_size());
    let mut pages = MmapMut::map_anon(len).unwrap();
    // The first 128 query and key channels each select only the first
    // input. Values, gates and both scalar factors select it in every row.
    for i in 0..rows {
        if i >= 2 * d || i % d == 0 {
            let at = offset + i * bytes;
            pages[at..][..3].copy_from_slice(&[0, 0x3c, 1]);
        }
    }
    for second in [false, true] {
        for r in 0..32 {
            let at = offset + (rows + (usize::from(second) * 32 + r) * hv + r % hv) * bytes;
            pages[at..][..3].copy_from_slice(&[0, 0x3c, 1]);
            if second && r == 31 {
                // Overflow in the last projection after the recurrence.
                pages[at..][..3].copy_from_slice(&[0xff, 0x7b, 2]);
            }
        }
    }
    let pages = pages.make_read_only().unwrap();
    // SAFETY: The read-only pages remain mapped until the queue's view is dropped.
    let mapping = unsafe { queue.map(pages.as_ptr(), pages.len()) }.unwrap();
    let matrix = |start, rows, width| Matrix {
        mapping: &mapping,
        offset: offset + start * bytes,
        element_type: 8,
        rows,
        row_bytes: bytes * width,
    };
    let x: Vec<f32> = (0..n * d).map(|i| 0.61 + (i / d % 11) as f32 * 0.07).collect();
    let mut conv = vec![0.0f32; 4 * c];
    conv[..c].fill(0.25);
    conv[3 * c..].fill(0.75);
    let gamma = [0.875; 128];
    let a = [-0.8f32, -1.6];
    let bias = [-17.0f32, 0.2];
    for (overflow, sigmoid) in [(false, false), (true, true), (false, true)] {
        let layer = || DeltaNet {
            block: None,
            key_heads: 1,
            value_heads: hv,
            eps: 1e-6,
            sigmoid_gate: sigmoid,
            inputs: [matrix(0, c, 1), matrix(c, hv * d, 1), matrix(c + hv * d, hv, 1), matrix(c + hv * d + hv, hv, 1)],
            output: matrix(rows + usize::from(overflow) * 32 * hv, 32, hv),
            conv: &conv,
            a: &a,
            bias: &bias,
            norm: &gamma,
        };
        let mut state = vec![0.0f32; hv * d * d];
        let mut history = vec![0.0; 3 * c];
        for r in history.chunks_exact_mut(c) {
            r[0] = 0.25;
            r[d] = 0.25;
            r[2 * d..].fill(0.25);
        }
        let mut y = vec![f32::NAN; n * 32];
        let before = history.clone();
        let len = state.len();
        assert!(queue.delta_net(&x, n, layer(), &mut history, &mut state[..len - 1], &mut y).is_err());
        assert_eq!(history, before);
        assert!(state.iter().all(|&x| x == 0.0) && y.iter().all(|x| x.is_nan()));
        queue.delta_net(&x, n, layer(), &mut history, &mut state, &mut y).unwrap();
        let cast = |x| if queue.tensors() && !overflow { half::f16::from_f32(x).to_f32() } else { x };
        let mut expected = [0.0f32; 2];
        for t in 0..n {
            let p = cast(x[t * d]);
            let old = if t < 3 { 0.25 } else { cast(x[(t - 3) * d]) };
            let v = old * 0.25 + p * 0.75;
            let v = v / (1.0 + (-v).exp());
            let k = v / (v * v + 1e-6).sqrt();
            let update = 1.0 / (1.0 + (-p).exp());
            for h in 0..hv {
                let decay = (a[h] * (p + bias[h]).exp().ln_1p()).exp();
                let m = expected[h] * decay;
                expected[h] = m + k * ((v - k * m) * update);
                let dot = expected[h] * k / (d as f32).sqrt();
                let gate = if sigmoid { update } else { p * update };
                let value = cast(dot / (dot * dot + 1e-6).sqrt() * gamma[0] * gate);
                for r in (h..32).step_by(hv) {
                    let scale = if overflow && r == 31 { 131008.0 } else { 1.0 };
                    let actual = y[t * 32 + r] / scale;
                    let tol = if queue.tensors() && !overflow { 5e-4 } else { 3e-6 };
                    assert!((actual - value).abs() <= tol, "{t} {h} {r}, {actual} vs {value}");
                }
            }
        }
        for (row, t) in history.chunks_exact(c).zip(n - 3..n) {
            let p = cast(x[t * d]);
            assert_eq!(row[0], p);
            assert_eq!(row[d], p);
            assert!(row[2 * d..].iter().all(|&x| x == p));
        }
        for (head, value) in state.chunks_exact(d * d).zip(expected) {
            assert!(head[..d].iter().all(|&x| (x - value).abs() < 1e-6));
            assert!(head[d..].iter().all(|&x| x == 0.0));
        }
    }
}

// An odd head count puts the two scalar factors immediately before
// the gate norm at an offset that needs padding for float4. Compare
// with independently normalized inputs and a separate dense sublayer.
#[test]
fn recurrent_block_preserves_short_history_and_retries_after_the_down_projection() {
    use ertlm_gpu::metal::{DeltaNet, DenseBlock};

    let Some(mut q) = open(true) else { return };
    const D: usize = 128;
    const C: usize = 3 * D;
    const STRIDE: usize = D / 32 * 34;
    const EPS: f32 = 1e-6;
    let len = (5 * D * STRIDE).next_multiple_of(Queue::page_size());
    let mut pages = MmapMut::map_anon(len).unwrap();
    for r in 0..5 * D {
        // Five identity matrices. Only the last down projection
        // has an out-of-range coefficient in its last row.
        let j = r % D;
        let at = r * STRIDE + (j / 32) * 34;
        let (scale, code) = if r == 5 * D - 1 { (0x7bffu16, 2) } else { (0x3c00, 1) };
        pages[at..at + 2].copy_from_slice(&scale.to_le_bytes());
        pages[at + 2 + j % 32] = code;
    }
    let pages = pages.make_read_only().unwrap();
    // SAFETY: The mapped read-only pages outlive their Metal view.
    let mapping = unsafe { q.map(pages.as_ptr(), pages.len()) }.unwrap();
    let matrix =
        |first, rows| Matrix { mapping: &mapping, offset: first * STRIDE, element_type: 8, rows, row_bytes: STRIDE };
    let id = matrix(0, D);
    let mut conv = vec![0.0; 4 * C];
    conv[..C].fill(-0.5);
    conv[3 * C..].fill(0.75);
    let input = [0.75; D];
    let post = [0.875; D];
    let gamma = [1.25; D];
    let normalize = |x: &[f32], weight: &[f32]| {
        let mut y = x.to_vec();
        for row in y.as_chunks_mut::<D>().0 {
            let sum = row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            let scale = (sum / D as f64 + EPS as f64).sqrt().recip() as f32;
            for (v, w) in row.iter_mut().zip(weight) {
                *v = *v * scale * w;
            }
        }
        y
    };
    for (n, overflow) in [(1, false), (2, false), (16, false), (193, false), (193, true)] {
        let ffn = [id, id, matrix(if overflow { 4 * D } else { 3 * D }, D)];
        let block = || DenseBlock { input_norm: &input, post_norm: &post, ffn };
        let mixer = || DeltaNet {
            block: None,
            key_heads: 1,
            value_heads: 1,
            eps: EPS,
            sigmoid_gate: false,
            inputs: [matrix(0, C), id, matrix(0, 1), matrix(1, 1)],
            output: id,
            conv: &conv,
            a: &[-0.5],
            bias: &[-0.2],
            norm: &gamma,
        };
        let x = (0..n * D).map(|i| [0.25, 0.5, 1.25, 1.5][i / D % 4]).collect::<Vec<f32>>();
        let old = (0..3 * C).map(|i| (i / C) as f32 * 0.125).collect::<Vec<_>>();
        let mut h = old.clone();
        let mut state = vec![0.125; D * D];
        let mut y = vec![f32::NAN; x.len()];
        let mut wrong = block();
        wrong.post_norm = &post[..D - 1];
        q = q.with_half_tiles(true);
        assert!(q.delta_net(&x, n, DeltaNet { block: Some(wrong), ..mixer() }, &mut h, &mut state, &mut y).is_err());
        assert_eq!(old, h);
        assert!(state.iter().all(|v| *v == 0.125) && y.iter().all(|v| v.is_nan()));
        q.delta_net(&x, n, DeltaNet { block: Some(block()), ..mixer() }, &mut h, &mut state, &mut y).unwrap();

        // Give each layer different nonzero history and state. A failure
        // in the last layer must leave even the first one untouched.
        for depth in [2, 3] {
            let layer = |index: usize| {
                let mut b = block();
                if index + 1 != depth {
                    b.ffn[2] = id;
                }
                DeltaNet { block: Some(b), ..mixer() }
            };
            let mut expected: Vec<_> = (0..depth)
                .map(|i| {
                    (old.iter().map(|v| v + 0.25 * i as f32).collect::<Vec<_>>(), vec![0.0625 * (1 + i) as f32; D * D])
                })
                .collect();
            let mut actual = expected.clone();
            let mut results = x.clone();
            let mut temp = vec![0.0; x.len()];
            q = q.with_half_tiles(!overflow);
            for (i, (history, state)) in expected.iter_mut().enumerate() {
                q.delta_net(&results, n, layer(i), history, state, &mut temp).unwrap();
                std::mem::swap(&mut results, &mut temp);
            }
            q = q.with_half_tiles(true);
            let mut steps: Vec<_> = actual
                .iter_mut()
                .enumerate()
                .map(|(i, (history, state))| ertlm_gpu::metal::DeltaStep { layer: layer(i), history, state })
                .collect();
            temp.fill(-42.);
            steps[depth - 1].layer.eps = EPS * 2.;
            assert!(!q.delta_group(&x, n, &mut steps, &mut temp).unwrap());
            assert!(temp.iter().all(|v| *v == -42.));
            steps[depth - 1].layer.eps = EPS;
            let norm = steps[depth - 1].layer.norm;
            steps[depth - 1].layer.norm = &norm[1..];
            assert!(q.delta_group(&x, n, &mut steps, &mut temp).is_err());
            assert!(temp.iter().all(|v| *v == -42.));
            steps[depth - 1].layer.norm = norm;
            assert!(q.delta_group(&x, n, &mut steps, &mut temp).unwrap());
            assert_eq!(temp, results, "last output for {depth} layers, {n} inputs");
            assert_eq!(actual, expected, "states of {depth} layers, {n} inputs");
        }

        // A late overflow requires f32 for every earlier projection too.
        q = q.with_half_tiles(!overflow);
        let mut history = old;
        let mut reference = vec![0.125; D * D];
        let mut z = vec![0.; x.len()];
        q.delta_net(&normalize(&x, &input), n, mixer(), &mut history, &mut reference, &mut z).unwrap();
        let residual: Vec<_> = x.iter().zip(&z).map(|(x, y)| x + y).collect();
        q.swiglu(&normalize(&residual, &post), n, ffn, None, &mut z).unwrap();
        for (i, (&out, (&r, &ff))) in y.iter().zip(residual.iter().zip(&z)).enumerate() {
            let want = r + ff;
            let tolerance = if !overflow && n >= 16 { 2.5e-3 } else { 2e-5 };
            assert!(
                (out - want).abs() <= tolerance * want.abs().max(1.0),
                "n={n} overflow={overflow} i={i} {out} != {want}"
            );
        }
        for (a, b) in h.iter().zip(history).chain(state.iter().zip(reference)) {
            assert!((*a - b).abs() < 2e-5, "{a} != {b} with {n} inputs");
        }
    }
}

#[test]
fn attention_block_matches_causal_gqa_across_partial_pages_and_precision_retries() {
    use ertlm_gpu::metal::{Attention, DenseBlock};
    use half::f16;
    let Some(mut queue) = open(true) else { return };
    if !queue.tensors() {
        return;
    }
    const D: usize = 256;
    const STRIDE: usize = D / 32 * 34;
    const EPS: f32 = 1e-5;
    let mut data = MmapMut::map_anon((7 * D * STRIDE).next_multiple_of(Queue::page_size())).unwrap();
    let mut identity = |at: usize, j: usize, d: f32, code: i8| {
        let p = at + (j / 32) * 34;
        data[p..p + 2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        data[p + 2 + j % 32] = code as u8;
    };
    for j in 0..D {
        // Two opposite queries, gates of opposite signs and a shared KV.
        for (i, d) in [1.0, 0.5, -1.0, -0.5].into_iter().enumerate() {
            identity((i * D + j) * STRIDE, j, d, 1);
        }
        let at = (4 * D + 2 * j) * STRIDE;
        identity(at, j, 0.5, 1);
        identity(at + STRIDE, j, -0.25, 1);
        let last = (6 * D + j) * STRIDE;
        if j + 1 == D { identity(last, j, 65504.0, 2) } else { identity(last, j, 1.0, 1) }
    }
    let data = data.make_read_only().unwrap();
    // SAFETY: data is read-only, page aligned and lives longer than mapping.
    let map = unsafe { queue.map(data.as_ptr(), data.len()) }.unwrap();
    let matrix =
        |row, rows, stride| Matrix { mapping: &map, offset: row * STRIDE, rows, row_bytes: stride, element_type: 8 };
    let id = matrix(0, D, STRIDE);
    let huge = matrix(6 * D, D, STRIDE);
    let q = matrix(0, 4 * D, STRIDE);
    let o = matrix(4 * D, D, 2 * STRIDE);
    let one = [1.0; D];
    for (start, n) in [(0, 1), (12, 17), (254, 149), (385, 65)] {
        let raw =
            |t: usize, j: usize| if ((t * 4321 + j * 7411 + 13) * (t + j + 17)) % 103 < 51 { 1.0f32 } else { -1.0 };
        let input: Vec<f32> = (0..n * D).map(|i| raw(start + i / D, i % D)).collect();
        let coeff = |t: usize, i: usize| match (t * 7 + i) % 4 {
            0 => [0.0, 1.0],
            1 => [1.0, 0.0],
            2 => [0.0, -1.0],
            _ => [-1.0, 0.0],
        };
        let key = |t: usize, j: usize| {
            let [sin, cos] = coeff(t, j % 32);
            match j {
                0..32 => raw(t, j) * cos - raw(t, j + 32) * sin,
                32..64 => raw(t, j - 32) * sin + raw(t, j) * cos,
                _ => raw(t, j),
            }
        };
        let coefficients: Vec<[f32; 2]> = (0..n * 32).map(|i| coeff(start + i / 32, i % 32)).collect();
        let keys: Vec<_> = (0..(start + n) * D).map(|i| f16::from_f32(key(i / D, i % D)).to_bits()).collect();
        let values: Vec<_> = (0..(start + n) * D).map(|i| f16::from_f32(raw(i / D, i % D)).to_bits()).collect();
        let previous: Vec<_> = keys[..start * D].chunks(256 * D).zip(values[..start * D].chunks(256 * D)).collect();
        let suffix = [&keys[start * D..], &values[start * D..]].concat();
        let make = |down| Attention {
            heads: 2,
            kv_heads: 1,
            start,
            eps: EPS,
            coefficients: &coefficients,
            query_norm: &one,
            key_norm: &one,
            matrices: [q, id, id, o],
            block: DenseBlock { input_norm: &one, post_norm: &one, ffn: [id, id, down] },
        };
        let mut out = vec![7.0; input.len()];
        let mut appended = vec![0; 2 * input.len()];
        if start > 0 {
            let incomplete = &previous[..previous.len() - 1];
            assert!(queue.attention(&input, n, make(id), incomplete, &mut appended, &mut out).is_err());
        }
        let mut overflow = make(id);
        overflow.matrices[2] = huge;
        assert!(queue.attention(&input, n, overflow, &previous, &mut appended, &mut out).is_err());
        let mut invalid = make(id);
        invalid.start = usize::MAX;
        assert!(queue.attention(&input, n, invalid, &previous, &mut appended, &mut out).is_err());
        assert!(out.iter().all(|x| *x == 7.0) && appended.iter().all(|k| *k == 0));
        queue = queue.with_half_tiles(false);
        queue.attention(&input, n, make(id), &previous, &mut appended, &mut out).unwrap();
        assert_eq!(appended, suffix);
        let rms = (1.0 + EPS as f64).sqrt().recip();
        let qnorm = rms * (rms * rms + EPS as f64).sqrt().recip();
        // Independent f64 reference over every visible position.
        for t in 0..n {
            let pos = start + t;
            let mut residual: Vec<f64> = input[t * D..(t + 1) * D].iter().map(|x| *x as f64).collect();
            let scores: Vec<f64> = (0..=pos)
                .map(|p| (0..D).map(|j| (key(pos, j) * key(p, j)) as f64).sum::<f64>() * qnorm / 16.0)
                .collect();
            for (sign, weight) in [(1.0, 0.5), (-1.0, -0.25)] {
                let probs: Vec<_> = scores.iter().map(|s| (sign * s).exp()).collect();
                let mass = probs.iter().sum::<f64>();
                let mut y = [0.0; D];
                for (p, pr) in probs.into_iter().enumerate() {
                    for (j, a) in y.iter_mut().enumerate() {
                        *a += pr * raw(p, j) as f64;
                    }
                }
                for (j, x) in residual.iter_mut().enumerate() {
                    let gate = sign * 0.5 * rms * raw(pos, j) as f64;
                    *x += weight * y[j] / mass / (1.0 + (-gate).exp());
                }
            }
            let scale = (residual.iter().map(|x| x * x).sum::<f64>() / D as f64 + EPS as f64).sqrt().recip();
            for (j, x) in residual.iter().enumerate() {
                let z = x * scale;
                let expected = x + z * z / (1.0 + (-z).exp());
                let got = out[t * D + j] as f64;
                assert!((expected - got).abs() < 0.0001, "start {start}, t {t}, j {j}, got {got} vs {expected}");
            }
        }
        if n >= 64 {
            // A failure after the two norms, attention, and both gates
            // must retry all projections from the original prefix.
            queue.attention(&input, n, make(huge), &previous, &mut appended, &mut out).unwrap();
            let reference = out.clone();
            queue = queue.with_half_tiles(true);
            appended.fill(0);
            out.fill(f32::NAN);
            queue.attention(&input, n, make(huge), &previous, &mut appended, &mut out).unwrap();
            assert_eq!(out, reference);
            assert_eq!(appended, suffix);
        }
    }
}
