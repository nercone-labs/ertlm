//! Decoding must equal ggml's reference decoders bit for bit.
//!
//! `tests/data/ggml_dequant.bin` holds random blocks of every ggml type with a
//! float conversion and the values ggml's `to_float` gives for them; it is made
//! by `tools/ggml_dequant_reference.c` (see the comment at its top).

use ertlm_quant::{BlockLayout, GGMLType};

struct Record {
    element_type: GGMLType,
    blocks: Vec<u8>,
    expected: Vec<f32>,
}

impl Record {
    fn all() -> Vec<Record> {
        let data: &[u8] = include_bytes!("data/ggml_dequant.bin");
        let word = |at: usize| -> u32 { u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) };
        let mut records: Vec<Record> = Vec::new();
        let mut at: usize = 0;
        while at < data.len() {
            let id: u32 = word(at);
            let n_blocks: usize = word(at + 4) as usize;
            let block_bytes: usize = word(at + 8) as usize;
            let n_elements: usize = word(at + 12) as usize;
            at += 16;
            let blocks: Vec<u8> = data[at..at + n_blocks * block_bytes].to_vec();
            at += n_blocks * block_bytes;
            let expected: Vec<f32> = data[at..at + n_elements * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c: &[u8; 4]| f32::from_le_bytes(*c))
                .collect();
            at += n_elements * 4;
            let element_type: GGMLType = GGMLType::from_id(id).expect("ggml type known to ErtLM");
            let layout: BlockLayout = element_type.layout();
            assert_eq!(layout.bytes, block_bytes, "{element_type}: block bytes");
            assert_eq!(layout.elements * n_blocks, n_elements, "{element_type}: block elements");
            records.push(Record { element_type, blocks, expected });
        }
        records
    }
}

#[test]
fn every_type_decodes_like_ggml() {
    let records: Vec<Record> = Record::all();
    assert!(records.len() >= 27, "fixture covers {} types", records.len());
    for record in records {
        let mut out: Vec<f32> = vec![0.0; record.expected.len()];
        record.element_type.dequantize(&record.blocks, &mut out).unwrap();
        for (i, (got, want)) in out.iter().zip(&record.expected).enumerate() {
            let same: bool = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
            assert!(same, "{} element {i}: got {got}, ggml {want}", record.element_type);
        }
    }
}

#[test]
fn float_rows_decode_as_their_elements_do() {
    // Rows longer than any internal tile, with every kind of value.
    let values: Vec<f32> = (0..1000)
        .map(|i| match i % 7 {
            0 => 0.0,
            1 => -1.5e-40,
            2 => f32::INFINITY,
            3 => 65504.0,
            4 => -3.25,
            5 => 1.0e-7,
            _ => i as f32 * 0.37 - 150.0,
        })
        .collect();
    let f32_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16_bytes: Vec<u8> = values.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
    let bf16_bytes: Vec<u8> = values.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect();
    let mut out: Vec<f32> = vec![0.0; values.len()];
    GGMLType::F32.dequantize(&f32_bytes, &mut out).unwrap();
    assert!(out.iter().zip(&values).all(|(a, b)| a.to_bits() == b.to_bits()));
    GGMLType::F16.dequantize(&f16_bytes, &mut out).unwrap();
    assert!(out.iter().zip(&values).all(|(a, b)| a.to_bits() == half::f16::from_f32(*b).to_f32().to_bits()));
    GGMLType::BF16.dequantize(&bf16_bytes, &mut out).unwrap();
    assert!(out.iter().zip(&values).all(|(a, b)| a.to_bits() == half::bf16::from_f32(*b).to_f32().to_bits()));
}

#[test]
fn a_block_of_subnormal_values_is_encoded_by_the_definition() {
    // A block's scale is its largest magnitude over 127 and a code the
    // nearest integer to value / scale. Where the scale is subnormal its
    // reciprocal, which ggml multiplies by, is infinite (and the result
    // undefined in C): the codes must still be those of the definition,
    // within -127..=127, whatever the values' signs.
    let patterns: [fn(usize) -> f32; 5] = [
        |_| 1e-38,
        |_| -1e-38,
        |i| if i % 2 == 0 { 1e-38 } else { -1e-38 },
        |i| (i as f32 - 15.5) / 16.0 * 1e-38,
        |i| if i == 7 { -3e-39 } else { i as f32 * 1e-41 },
    ];
    for t in [GGMLType::Q8_0, GGMLType::Q8_1] {
        for (p, pattern) in patterns.iter().enumerate() {
            let x: [f32; 32] = std::array::from_fn(pattern);
            let mut block: Vec<u8> = vec![0; t.layout().bytes];
            t.quantize(&x, &mut block).unwrap_or_else(|e| panic!("{t}, pattern {p}: {e}"));
            let scale: f32 = x.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            assert!(scale > 0.0 && !(1.0 / scale).is_finite(), "the pattern is to have such a scale");
            let codes: &[u8] = &block[t.layout().bytes - 32..];
            for (i, (code, value)) in codes.iter().zip(&x).enumerate() {
                let exact: f64 = (f64::from(*value) / f64::from(scale)).clamp(-127.0, 127.0);
                let code: i8 = *code as i8;
                assert!(code >= -127, "{t}, pattern {p}, value {i}: code {code}");
                assert!(
                    (f64::from(code) - exact).abs() <= 0.5 + 1e-6,
                    "{t}, pattern {p}, value {i}: {code} for {exact}"
                );
            }
            let mut back: [f32; 32] = [1.0; 32];
            t.dequantize(&block, &mut back).unwrap();
            assert!(back.iter().all(|v| v.is_finite() && v.abs() <= 1e-37), "{t}, pattern {p}: {back:?}");
        }
    }
}

#[test]
fn a_value_that_is_no_number_is_not_read_back_as_one() {
    let types: [GGMLType; 7] =
        [GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0, GGMLType::Q8_1, GGMLType::Q8_K, GGMLType::Q4_0];
    for t in types {
        let block: usize = t.layout().elements;
        let n: usize = 3 * block.max(32);
        let plain: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7).sin()).collect();
        let encode = |x: &[f32]| -> Vec<f32> {
            let mut bytes: Vec<u8> = vec![0; n / block * t.layout().bytes];
            t.quantize(x, &mut bytes).unwrap();
            let mut back: Vec<f32> = vec![0.0; n];
            t.dequantize(&bytes, &mut back).unwrap();
            back
        };
        let expected: Vec<f32> = encode(&plain);
        assert!(expected.iter().all(|v| v.is_finite()), "{t}");
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in 0..n {
                let mut x: Vec<f32> = plain.clone();
                x[at] = bad;
                let back: Vec<f32> = encode(&x);
                assert!(!back[at].is_finite(), "{t}: {bad} at {at} became {}", back[at]);
                // The other blocks are what they were.
                for (i, (got, want)) in back.iter().zip(&expected).enumerate().filter(|(i, _)| i / block != at / block)
                {
                    assert_eq!(got, want, "{t}: value {i} with {bad} at {at}");
                }
            }
        }
    }
}
