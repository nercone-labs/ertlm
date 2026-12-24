//! Integer dot products: unpacking reproduces ggml's decoded values, and the
//! dot product equals the exact sum over decoded weights and the quantized
//! activations (8-bit rounding of the activations being its only
//! approximation).

use ertlm_quant::{BlockLayout, GGMLType, IntegerDot, Q8Activations, Q16Vector, Unpacked, UnpackedRow};

struct Record {
    element_type: GGMLType,
    blocks: Vec<u8>,
    expected: Vec<f32>,
}

impl Record {
    /// The random blocks of `tests/data/ggml_dequant.bin` (see ggml_reference.rs)
    /// whose decoded values are all finite.
    fn integer_types() -> Vec<Record> {
        let data: &[u8] = include_bytes!("data/ggml_dequant.bin");
        let word = |at: usize| -> u32 { u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) };
        let mut records: Vec<Record> = Vec::new();
        let mut at: usize = 0;
        while at < data.len() {
            let element_type: GGMLType = GGMLType::from_id(word(at)).unwrap();
            let (n_blocks, block_bytes, n_elements) =
                (word(at + 4) as usize, word(at + 8) as usize, word(at + 12) as usize);
            at += 16;
            let blocks: Vec<u8> = data[at..at + n_blocks * block_bytes].to_vec();
            at += n_blocks * block_bytes;
            let expected: Vec<f32> =
                data[at..at + n_elements * 4].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            at += n_elements * 4;
            if element_type.has_integer_dot() {
                records.push(Record { element_type, blocks, expected });
            }
        }
        records
    }

    /// Whole rows of `columns` elements whose values are all finite.
    fn rows(&self, columns: usize) -> Vec<(Vec<u8>, Vec<f32>)> {
        let layout: BlockLayout = self.element_type.layout();
        let per_row: usize = columns / layout.elements;
        self.blocks
            .chunks_exact(per_row * layout.bytes)
            .zip(self.expected.chunks_exact(columns))
            .filter(|(_, values)| values.iter().all(|v| v.is_finite()))
            .map(|(b, v)| (b.to_vec(), v.to_vec()))
            .collect()
    }
}

struct Values;

impl Values {
    fn random(n: usize, seed: u64) -> Vec<f32> {
        let mut s: u64 = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 3.0
            })
            .collect()
    }

    /// The activations as the integer path sees them: scale · q.
    fn dequantized(x: &[f32], columns: usize) -> Vec<f64> {
        let a: Q8Activations = Q8Activations::quantize(x, columns);
        (0..a.vectors())
            .flat_map(|t| {
                let v = a.vector(t);
                (0..columns).map(move |i| v.scales[i / 32] as f64 * v.values[i] as f64).collect::<Vec<f64>>()
            })
            .collect()
    }
}

#[test]
fn the_fixture_covers_every_integer_type() {
    let types: Vec<GGMLType> = Record::integer_types().iter().map(|r| r.element_type).collect();
    for t in GGMLType::ALL {
        if t.has_integer_dot() {
            assert!(types.contains(&t), "{t} missing from the fixture");
        }
    }
}

#[test]
fn unpacking_gives_the_decoded_values() {
    for record in Record::integer_types() {
        let layout: BlockLayout = record.element_type.layout();
        let mut u: Unpacked = Unpacked::default();
        for (block, expected) in
            record.blocks.chunks_exact(layout.bytes).zip(record.expected.chunks_exact(layout.elements))
        {
            assert!(record.element_type.unpack(block, &mut u));
            for (i, want) in expected.iter().enumerate() {
                let got: f32 = u.scales[i / 16] * u.q[i] as f32 - u.mins[i / 16];
                if !want.is_finite() {
                    continue;
                }
                let tolerance: f32 = 1e-6 * want.abs().max(u.scales[i / 16].abs() * 128.0).max(1e-30);
                assert!((got - want).abs() <= tolerance, "{} element {i}: {got} vs {want}", record.element_type);
            }
        }
    }
}

#[test]
fn a_row_unpacks_as_its_blocks_do() {
    // Rows of every length around the stretches a row is unpacked in (64
    // blocks of 32 values), and long ones.
    let dot: IntegerDot = IntegerDot::default();
    for record in Record::integer_types() {
        let layout: BlockLayout = record.element_type.layout();
        let groups: usize = layout.elements / 16;
        let blocks: Vec<&[u8]> = record.blocks.chunks_exact(layout.bytes).collect();
        let mut row: UnpackedRow = UnpackedRow::default();
        for count in [1usize, 2, 7, 63, 64, 65, 127, 128, 129, 200, 3] {
            let packed: Vec<u8> =
                blocks.iter().cycle().skip(count).take(count).flat_map(|b| b.iter().copied()).collect();
            // (The same buffers for every length: what a longer row left is not read.)
            dot.unpack_row(record.element_type, &packed, &mut row);
            assert_eq!(row.q.len(), count * layout.elements, "{} blocks of {}", count, record.element_type);
            assert_eq!((row.scales.len(), row.mins.len()), (count * groups, count * groups));
            let mut block: Unpacked = Unpacked::default();
            for (b, bytes) in packed.chunks_exact(layout.bytes).enumerate() {
                assert!(record.element_type.unpack(bytes, &mut block));
                let what = |part: &str| format!("{} {part} of block {b} of {count}", record.element_type);
                assert_eq!(
                    row.q[b * layout.elements..(b + 1) * layout.elements],
                    block.q[..layout.elements],
                    "{}",
                    what("values")
                );
                let bits = |values: &[f32]| -> Vec<u32> { values.iter().map(|v| v.to_bits()).collect() };
                assert_eq!(
                    bits(&row.scales[b * groups..(b + 1) * groups]),
                    bits(&block.scales[..groups]),
                    "{}",
                    what("scales")
                );
                assert_eq!(
                    bits(&row.mins[b * groups..(b + 1) * groups]),
                    bits(&block.mins[..groups]),
                    "{}",
                    what("minimums")
                );
            }
            assert_eq!(row.symmetric, row.mins.iter().all(|m| *m == 0.0));
        }
    }
}

#[test]
fn dot_products_equal_the_exact_sum() {
    let dot: IntegerDot = IntegerDot::default();
    for record in Record::integer_types() {
        let columns: usize = record.element_type.layout().elements;
        let rows = record.rows(columns);
        assert!(!rows.is_empty(), "{}: no finite row", record.element_type);
        let x: Vec<f32> = Values::random(columns * 3, 5);
        let a: Q8Activations = Q8Activations::quantize(&x, columns);
        let xq: Vec<f64> = Values::dequantized(&x, columns);
        for (bytes, w) in &rows {
            let mut many: Vec<f32> = vec![0.0; 3];
            dot.rows(record.element_type, bytes, &a, &mut many);
            for t in 0..3 {
                let exact: f64 = w.iter().zip(&xq[t * columns..]).map(|(a, b)| *a as f64 * b).sum();
                let magnitude: f64 = w.iter().zip(&xq[t * columns..]).map(|(a, b)| (*a as f64 * b).abs()).sum();
                let got: f32 = dot.row(record.element_type, bytes, &a.vector(t));
                assert!(
                    (got as f64 - exact).abs() <= 1e-5 * magnitude + 1e-30,
                    "{}: {got} vs {exact}",
                    record.element_type
                );
                assert_eq!(got.to_bits(), many[t].to_bits(), "{}: rows and row differ", record.element_type);
                let direct: f32 =
                    dot.row_with_scratch(record.element_type, bytes, &a.vector(t), &mut Default::default());
                assert!(
                    (direct as f64 - exact).abs() <= 1e-5 * magnitude + 1e-30,
                    "{} packed: {direct} vs {exact}",
                    record.element_type
                );
            }
        }
    }
}

#[test]
fn quantized_activations_round_to_nearest() {
    let x: Vec<f32> = Values::random(64, 9);
    let a: Q8Activations = Q8Activations::quantize(&x, 64);
    let v = a.vector(0);
    for (i, value) in x.iter().enumerate() {
        let scale: f32 = v.scales[i / 32];
        assert!((v.values[i] as f32 * scale - value).abs() <= scale * 0.5 + 1e-6);
    }
    let amax: f32 = x[..32].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!((v.scales[0] - amax / 127.0).abs() < 1e-9);
    for g in 0..4 {
        assert_eq!(v.sums[g], v.values[g * 16..g * 16 + 16].iter().map(|q| *q as i32).sum::<i32>());
    }
    let zero: Q8Activations = Q8Activations::quantize(&[0.0; 32], 32);
    assert!(zero.vector(0).values.iter().all(|q| *q == 0));

    let small: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 1e-39).collect();
    let a = Q8Activations::quantize(&small, 32);
    let v = a.vector(0);
    for (i, value) in small.iter().enumerate() {
        assert!((-127..=127).contains(&v.values[i]));
        assert!((v.values[i] as f32 * v.scales[0] - value).abs() <= v.scales[0] * 0.5 + f32::from_bits(2));
    }
}

#[test]
fn four_rows_at_once_equal_one_at_a_time() {
    let dot: IntegerDot = IntegerDot::default();
    for record in Record::integer_types() {
        let columns: usize = record.element_type.layout().elements;
        let rows = record.rows(columns);
        if rows.len() < 4 {
            continue;
        }
        let x: Vec<f32> = Values::random(columns * 2, 13);
        let a: Q8Activations = Q8Activations::quantize(&x, columns);
        let unpacked: Vec<ertlm_quant::UnpackedRow> = rows[..4]
            .iter()
            .map(|(bytes, _)| {
                let mut w = ertlm_quant::UnpackedRow::default();
                dot.unpack_row(record.element_type, bytes, &mut w);
                w
            })
            .collect();
        let four: [f32; 4] = dot.dot4([&unpacked[0], &unpacked[1], &unpacked[2], &unpacked[3]], &a.vector(0));
        let pair =
            dot.dot4_pair([&unpacked[0], &unpacked[1], &unpacked[2], &unpacked[3]], [&a.vector(0), &a.vector(1)]);
        let xq = Values::dequantized(&x, columns);
        for r in 0..4 {
            let one: f32 = dot.dot(&unpacked[r], &a.vector(0));
            assert_eq!(four[r].to_bits(), one.to_bits(), "{} row {r}", record.element_type);
            for t in 0..2 {
                let products = rows[r].1.iter().zip(&xq[t * columns..]).map(|(w, a)| *w as f64 * a);
                let expected: f64 = products.clone().sum();
                let magnitude: f64 = products.map(f64::abs).sum();
                assert_eq!(pair[t][r].to_bits(), dot.dot(&unpacked[r], &a.vector(t)).to_bits());
                assert!((pair[t][r] as f64 - expected).abs() <= 1e-5 * magnitude + 1e-30);
            }
        }
    }
}

#[test]
fn packed_rows_cross_block_boundaries() {
    let dot: IntegerDot = IntegerDot::default();
    for record in Record::integer_types() {
        let block = record.element_type.layout().elements;
        let rows = record.rows(block);
        let columns: usize = block * 33;
        let row: Vec<u8> = rows.iter().cycle().take(33).flat_map(|(b, _)| b.iter().copied()).collect();
        let expected: Vec<f32> = rows.iter().cycle().take(33).flat_map(|(_, v)| v.iter().copied()).collect();
        let x: Vec<f32> = Values::random(columns, 41);
        let a = Q8Activations::quantize(&x, columns);
        let v = a.vector(0);
        let products =
            expected.iter().enumerate().map(|(i, w)| *w as f64 * v.values[i] as f64 * v.scales[i / 32] as f64);
        let exact: f64 = products.clone().sum();
        let magnitude: f64 = products.map(f64::abs).sum();
        let direct: f32 = dot.row_with_scratch(record.element_type, &row, &v, &mut Default::default());
        assert!(
            (direct as f64 - exact).abs() <= 1e-5 * magnitude + 1e-30,
            "{} packed long row: {direct} vs {exact}",
            record.element_type
        );
    }
}

#[test]
fn quantized_activations_follow_their_definition_for_every_kind_of_block() {
    // Ordinary values, zeros, one large value among small ones, subnormal
    // values and values at the top of f32's range.
    let mut blocks: Vec<[f32; 32]> = vec![[0.0; 32]];
    for seed in 0..40 {
        let v: Vec<f32> = Values::random(32, 100 + seed);
        blocks.push(std::array::from_fn(|i| v[i]));
        blocks.push(std::array::from_fn(|i| if i == (seed as usize) % 32 { 1e30 } else { v[i] }));
        blocks.push(std::array::from_fn(|i| v[i] * 1e-41));
        blocks.push(std::array::from_fn(|i| v[i] * 1e38));
        // A few steps of the smallest subnormal: the scale has one or two
        // bits, and a quotient can pass 127 (190 steps over a scale of one).
        let step: f32 = f32::from_bits(1);
        let most: f32 = [130.0, 190.0, 200.0, 250.0][seed as usize % 4];
        blocks.push(std::array::from_fn(|i| (v[i] / 3.0 * most).round() * step));
        blocks.push(std::array::from_fn(|i| if i == (seed as usize) % 32 { -most * step } else { v[i] * 40.0 * step }));
    }
    for block in blocks {
        let a: Q8Activations = Q8Activations::quantize(&block, 32);
        let v = a.vector(0);
        let amax: f32 = block.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert_eq!(v.scales[0].to_bits(), (amax / 127.0).to_bits(), "the scale is the largest magnitude over 127");
        for (i, x) in block.iter().enumerate() {
            assert!((-127..=127).contains(&v.values[i]), "codes are symmetric");
            let exact: f64 = if amax == 0.0 { 0.0 } else { *x as f64 / v.scales[0] as f64 };
            // Nearest, within the codes' range: within half a step of the
            // exact quotient (and a little, for the reciprocal's rounding),
            // or the end of the range where the quotient lies beyond it (a
            // subnormal scale is rounded, so the largest value over it can).
            let nearest: f64 = exact.clamp(-127.0, 127.0);
            assert!((v.values[i] as f64 - nearest).abs() <= 0.5 + 1e-4, "{x} / {} gave {}", v.scales[0], v.values[i]);
        }
        for g in 0..2 {
            let sum: i32 = v.values[g * 16..g * 16 + 16].iter().map(|q| *q as i32).sum();
            assert_eq!(v.sums[g], sum);
            assert_eq!(v.scaled_sums[g].to_bits(), (sum as f32 * v.scales[0]).to_bits());
        }
    }
}

#[test]
fn values_that_are_not_finite_reach_every_product() {
    // An 8-bit code cannot hold a NaN or an infinity; the products that
    // read one must not come out as ordinary numbers.
    let dot: IntegerDot = IntegerDot::default();
    for record in Record::integer_types() {
        let columns: usize = record.element_type.layout().elements * 2;
        let (bytes, _) = record.rows(columns).into_iter().next().expect("a finite row");
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, 17, columns - 1] {
                let mut x: Vec<f32> = Values::random(columns, 3);
                x[at] = bad;
                let a: Q8Activations = Q8Activations::quantize(&x, columns);
                let v = a.vector(0);
                let t = record.element_type;
                let mut many: [f32; 1] = [0.0];
                dot.rows(t, &bytes, &a, &mut many);
                let results: [f32; 3] =
                    [dot.row(t, &bytes, &v), dot.row_with_scratch(t, &bytes, &v, &mut Default::default()), many[0]];
                assert!(results.iter().all(|r| !r.is_finite()), "{t} with {bad} at {at}: {results:?}");
                if bad.is_nan() {
                    assert!(results.iter().all(|r| r.is_nan()), "{t} with NaN at {at}: {results:?}");
                }
            }
        }
    }
}

#[test]
fn q8_pair_matches_independent_dots_including_unaligned_signed_extremes() {
    for blocks in [1, 3, 32, 129] {
        let columns = blocks * 32;
        let mut bytes = vec![0u8; 1 + blocks * 34];
        let row = &mut bytes[1..];
        for (b, block) in row.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            block[..2].copy_from_slice(&(0x3000u16 + 11 * b as u16).to_le_bytes());
            for (i, q) in block[2..].iter_mut().enumerate() {
                *q = [128, 127, 0, 255, (i * 23 + b) as u8][i % 5];
            }
        }
        let src = (0..2 * columns).map(|i| (i as f32 * 0.295).sin()).collect::<Vec<_>>();
        let a = Q8Activations::quantize(&src, columns);
        let pair = [&a.vector(0), &a.vector(1)];
        for dot in [IntegerDot::default(), IntegerDot::new(ertlm_quant::CPUFeatures { avx2_fma: false })] {
            let mut w = UnpackedRow::default();
            dot.unpack_row(GGMLType::Q8_0, row, &mut w);
            let want = pair.map(|v| dot.dot(&w, v));
            assert_eq!(dot.row_pair_with_scratch(GGMLType::Q8_0, row, pair, &mut w), want);
        }
    }
}

#[test]
#[should_panic]
fn q8_pair_rejects_missing_second_scale() {
    let a = Q8Activations::quantize(&[1.0; 64], 32);
    let mut second = a.vector(1);
    second.scales = &[];
    IntegerDot::default().row_pair_with_scratch(
        GGMLType::Q8_0,
        &[0; 34],
        [&a.vector(0), &second],
        &mut UnpackedRow::default(),
    );
}

#[test]
fn long_packed_products_match_ggml_with_unaligned_scales_and_signed_extremes() {
    let dot = IntegerDot::default();
    for record in Record::integer_types() {
        let ty = record.element_type;
        if !matches!(ty, GGMLType::Q4_K | GGMLType::Q5_K | GGMLType::Q6_K | GGMLType::Q8_0) {
            continue;
        }
        let width = ty.layout().elements;
        let rows = record.rows(width);
        for blocks in [3, 4, 17, 68, 129] {
            let mut weights = vec![0];
            let mut decoded = Vec::new();
            for (bytes, floats) in rows.iter().cycle().take(blocks) {
                weights.extend_from_slice(bytes);
                decoded.extend_from_slice(floats);
            }
            let columns = blocks * width;
            let values: Vec<f32> =
                (0..columns).map(|i| (1 + (i / 32) % 13) as f32 * [-127.0, 127.0, 71.0, 0.0, -19.0][i % 5]).collect();
            let a = Q8Activations::quantize(&values, columns);
            let terms = decoded.iter().zip(&values).map(|(&w, &x)| f64::from(w) * f64::from(x));
            let exact = terms.clone().sum::<f64>();
            let magnitude = terms.map(f64::abs).sum::<f64>();
            let got = dot.row_with_scratch(ty, &weights[1..], &a.vector(0), &mut Default::default());
            assert!((f64::from(got) - exact).abs() <= 1e-5 * magnitude + 1e-30, "{ty} {blocks}: {got} vs {exact}");
        }
    }
}

#[test]
fn word_products_match_ggml_for_signed_boundaries_and_random_vectors() {
    let dot = IntegerDot::default();
    let scalar = IntegerDot::new(ertlm_quant::CPUFeatures { avx2_fma: false });
    let mut scratch = UnpackedRow::default();
    for record in Record::integer_types() {
        let ty = record.element_type;
        let width = ty.layout().elements;
        let rows = record.rows(width);
        assert!(!rows.is_empty());
        for blocks in [1, 4, 17, 68] {
            let mut weights = vec![43];
            let mut decoded = Vec::new();
            for (b, d) in rows.iter().cycle().take(blocks) {
                weights.extend_from_slice(b);
                decoded.extend_from_slice(d);
            }
            let n = blocks * width;
            let edge = [-32639., 32639., -32513., 32512., -256., 255., -128., 127., 128., 0., 1.];
            let extrema = (0..n).map(|i| edge[i % edge.len()] * (1 + i / 32 % 7) as f32).collect::<Vec<_>>();
            for x in [extrema, Values::random(n, 43)] {
                let a = Q16Vector::quantize(&x);
                let terms = decoded
                    .iter()
                    .zip(x.as_chunks::<32>().0.iter().flat_map(|v| {
                        let d = v.iter().fold(0.0f32, |m, &x| m.max(x.abs())) / 32639.0;
                        v.iter().map(move |&x| f64::from((x * d.recip()).round_ties_even()) * f64::from(d))
                    }))
                    .map(|(&w, x)| f64::from(w) * x);
                let magnitude = terms.clone().map(f64::abs).sum::<f64>();
                let exact = terms.sum::<f64>();
                for kernel in [dot, scalar] {
                    let got = f64::from(kernel.row_q16(ty, &weights[1..], &a, &mut scratch));
                    assert!((got - exact).abs() <= 1e-5 * magnitude + 1e-30, "{ty} {blocks} {got} vs {exact}");
                }
            }
        }
    }
}

#[test]
fn word_products_cover_zero_subnormals_and_non_finite_inputs() {
    let dot = IntegerDot::default();
    for record in Record::integer_types() {
        let ty = record.element_type;
        let n = ty.layout().elements * 4;
        let rows = record.rows(n);
        let w = &rows[0].0;
        for x in [0.0, f32::from_bits(20000), f32::MIN_POSITIVE, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = vec![0.0; n];
            values[n - 1] = x;
            let got = dot.row_q16(ty, w, &Q16Vector::quantize(&values), &mut UnpackedRow::default());
            assert_eq!(got.is_finite(), x.is_finite(), "{ty} {x} {got}");
            if x == 0.0 {
                assert_eq!(got, 0.0);
            }
        }
    }
}

#[test]
fn short_windows_use_the_single_token_reduction_order() {
    fn check<const N: usize>(dot: &IntegerDot, ty: GGMLType, row: &[u8], x: &Q8Activations) {
        let a: [_; N] = std::array::from_fn(|i| x.vector(i));
        let got = dot.short_row(ty, row, a, &mut Default::default());
        let expected = a.map(|v| dot.row_with_scratch(ty, row, &v, &mut Default::default()));
        assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits), "{ty} {} {N}", x.columns());
        let input = Values::random(x.columns() * N, 225);
        let high: [Q16Vector; N] =
            std::array::from_fn(|i| Q16Vector::quantize(&input[i * x.columns()..][..x.columns()]));
        let got = dot.short_q16(ty, row, high.each_ref(), &mut Default::default());
        let expected = high.each_ref().map(|v| dot.row_q16(ty, row, v, &mut Default::default()));
        assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits), "Q16 {ty} {} {N}", x.columns());
    }
    let dot = IntegerDot::default();
    for record in Record::integer_types() {
        let ty = record.element_type;
        let width = ty.layout().elements;
        let rows = record.rows(width);
        for blocks in [1, 4, 7, 20, 68] {
            let mut weights = vec![0];
            for (bytes, _) in rows.iter().cycle().take(blocks) {
                weights.extend_from_slice(bytes);
            }
            let cols = width * blocks;
            let x = Q8Activations::quantize(&Values::random(cols * 4, 98), cols);
            check::<2>(&dot, ty, &weights[1..], &x);
            check::<3>(&dot, ty, &weights[1..], &x);
            check::<4>(&dot, ty, &weights[1..], &x);
        }
    }
}

#[test]
#[should_panic]
fn short_windows_check_every_vector_before_a_packed_read() {
    let x = Q8Activations::quantize(&[1.0; 512], 256);
    let mut v = x.vector(1);
    v.scales = &v.scales[..7];
    IntegerDot::default().short_row(GGMLType::Q4_K, &[0; 144], [x.vector(0), v], &mut Default::default());
}

#[test]
#[should_panic(expected = "different Q16 input widths")]
fn short_q16_windows_check_every_vector_before_a_packed_read() {
    let a = Q16Vector::quantize(&[0.2; 256]);
    let b = Q16Vector::quantize(&[0.4; 128]);
    IntegerDot::default().short_q16(GGMLType::Q4_K, &[0; 144], [&a, &b], &mut Default::default());
}
