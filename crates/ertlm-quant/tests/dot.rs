//! Products with half-precision vectors. Every binary16 value is a binary32
//! value (IEEE 754), so a product with a half-precision vector is the
//! product with its values widened, up to the rounding of the f32 sum.

use half::f16;

use ertlm_quant::dot::{CPUFeatures, Dot};

struct Case;

impl Case {
    /// Lengths around every width the kernels step by, and long ones.
    fn lengths() -> impl Iterator<Item = usize> {
        (0..=67).chain(126..=130).chain(254..=258).chain([1000, 4099])
    }

    /// `len` half-precision values of every kind: ordinary, tiny
    /// (subnormal), large and zero of both signs.
    fn halves(len: usize, seed: u64) -> Vec<f16> {
        let mut state: u64 = seed;
        (0..len)
            .map(|i| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let unit: f32 = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                match i % 11 {
                    3 => f16::from_bits((state >> 50) as u16 & 0x03FF),
                    5 => f16::from_f32(unit * 60000.0),
                    7 => f16::from_bits(((state >> 63) as u16) << 15),
                    _ => f16::from_f32(unit * 4.0),
                }
            })
            .collect()
    }

    fn floats(len: usize, seed: u64) -> Vec<f32> {
        let mut state: u64 = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0
            })
            .collect()
    }

    /// Half-precision values that are all subnormal (or zero): a product of
    /// them alone shows an error that larger values would hide.
    fn tiny(len: usize, seed: u64) -> Vec<f16> {
        let mut state: u64 = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                f16::from_bits((state >> 48) as u16 & 0x83FF)
            })
            .collect()
    }

    /// The kernels the CPU has, and the same with AVX2 left unused (which
    /// changes something on x86-64 only; the kernels through a buffer are
    /// called by name).
    fn dots() -> [Dot; 2] {
        [Dot::default(), Dot::new(CPUFeatures { avx2_fma: false })]
    }

    /// Every way a CPU can multiply by a half-precision vector.
    fn products(dot: &Dot, a: &[f32], b: &[f16]) -> [f32; 2] {
        [dot.f32_f16(a, b), dot.f32_f16_buffered(a, b)]
    }

    /// Every way a CPU can add a scaled half-precision vector to `y`.
    fn sums(y: &[f32], scale: f32, x: &[f16]) -> [Vec<f32>; 2] {
        let (mut widened, mut buffered): (Vec<f32>, Vec<f32>) = (y.to_vec(), y.to_vec());
        Dot::axpy_f16(&mut widened, scale, x);
        Dot::axpy_f16_buffered(&mut buffered, scale, x);
        [widened, buffered]
    }
}

#[test]
fn a_product_with_half_precision_is_that_of_the_widened_values() {
    for dot in Case::dots() {
        for len in Case::lengths() {
            let a: Vec<f32> = Case::floats(len, 1 + len as u64);
            // (Subnormal values on their own too: among large ones, an
            // error in them is smaller than the sum's rounding.)
            for b in [Case::halves(len, 7 + len as u64), Case::tiny(len, 11 + len as u64)] {
                let terms = a.iter().zip(&b).map(|(a, b)| f64::from(*a) * b.to_f64());
                let exact: f64 = terms.clone().sum();
                let magnitude: f64 = terms.map(f64::abs).sum();
                // The same as the product of two f32 vectors makes of them.
                let wide: Vec<f32> = b.iter().map(|b| b.to_f32()).collect();
                let plain: f64 = f64::from(dot.f32(&a, &wide));
                for got in Case::products(&dot, &a, &b) {
                    assert!(
                        (f64::from(got) - exact).abs() <= 1e-5 * magnitude + 1e-30,
                        "{len} values: {got} for {exact}"
                    );
                    assert!((plain - f64::from(got)).abs() <= 1e-5 * magnitude + 1e-30, "{len} values");
                }
            }
        }
    }
}

#[test]
fn a_scaled_half_precision_vector_is_added_value_by_value() {
    for len in Case::lengths() {
        for scale in [0.0f32, 1.0, -0.375, 1e-3, 12345.5] {
            let (y, x): (Vec<f32>, Vec<f16>) = (Case::floats(len, 3 + len as u64), Case::halves(len, 9 + len as u64));
            for got in Case::sums(&y, scale, &x) {
                for (i, ((got, y), x)) in got.iter().zip(&y).zip(&x).enumerate() {
                    let product: f64 = f64::from(scale) * x.to_f64();
                    let exact: f64 = f64::from(*y) + product;
                    // One rounding of the sum, or two where the product is rounded first.
                    let bound: f64 = 2.5 * f64::from(f32::EPSILON) * (f64::from(y.abs()) + product.abs()) + 1e-44;
                    assert!(
                        (f64::from(*got) - exact).abs() <= bound,
                        "{len} values, {scale}, value {i}: {got} for {exact}"
                    );
                }
            }
            // Onto zeros, the sum is the scaled value itself: exact up to
            // one rounding, for the smallest values too.
            let tiny: Vec<f16> = Case::tiny(len, 13 + len as u64);
            for got in Case::sums(&vec![0.0; len], scale, &tiny) {
                for (i, (got, x)) in got.iter().zip(&tiny).enumerate() {
                    let exact: f64 = f64::from(scale) * x.to_f64();
                    let bound: f64 = f64::from(f32::EPSILON) * exact.abs() + 1e-45;
                    assert!(
                        (f64::from(*got) - exact).abs() <= bound,
                        "{len} values, {scale}, value {i}: {got} for {exact}"
                    );
                }
            }
        }
    }
}

#[test]
fn values_that_are_not_finite_reach_the_result() {
    for dot in Case::dots() {
        for len in [1usize, 4, 5, 16, 17, 33, 130] {
            for at in [0, len / 2, len - 1] {
                let a: Vec<f32> = vec![1.0; len];
                let mut b: Vec<f16> = vec![f16::from_f32(0.5); len];
                b[at] = f16::INFINITY;
                assert_eq!(Case::products(&dot, &a, &b), [f32::INFINITY; 2], "{len} values, infinity at {at}");
                b[at] = f16::NEG_INFINITY;
                assert_eq!(Case::products(&dot, &a, &b), [f32::NEG_INFINITY; 2], "{len} values, -infinity at {at}");
                b[at] = f16::NAN;
                assert!(Case::products(&dot, &a, &b).iter().all(|p| p.is_nan()), "{len} values, NaN at {at}");
                for y in Case::sums(&vec![1.0; len], 2.0, &b) {
                    assert!(
                        y[at].is_nan() && y.iter().filter(|v| v.is_nan()).count() == 1,
                        "{len} values, NaN at {at}"
                    );
                }
            }
        }
    }
}

#[test]
fn grouped_values_use_the_requested_stride_and_skip_gates() {
    check_heads::<4, 1>();
    check_heads::<4, 4>();
    check_heads::<6, 1>();
    check_heads::<6, 4>();
}

fn check_heads<const H: usize, const N: usize>() {
    let (d, stride) = (128, 267);
    let mut qg = vec![f32::NAN; H * 2 * d];
    let mut x = vec![f16::NAN; (N - 1) * stride + d];
    for h in 0..H {
        for i in 0..d {
            qg[h * 2 * d + i] = ((h * d + i) as f32 * 0.371).cos();
        }
    }
    for h in 0..N {
        for i in 0..d {
            x[h * stride + i] = f16::from_f32(((h * d + i) as f32 * 0.236).sin());
        }
    }
    let dot = Dot::default();
    let weights = std::array::from_fn::<_, N, _>(|t| {
        let key = &x[t * stride..][..d];
        let scores = Dot::group_scores::<H>(&qg, key);
        for (h, score) in scores.iter().enumerate() {
            assert_eq!(*score, dot.f32_f16(&qg[h * 2 * d..][..d], key));
        }
        scores
    });
    let mut grouped = vec![0.23; H * d];
    let mut independent = grouped.clone();
    Dot::group_values(&mut grouped, &weights, &x, stride);
    for (t, w) in weights.iter().enumerate() {
        for (dst, weight) in independent.chunks_exact_mut(d).zip(w) {
            Dot::axpy_f16(dst, *weight, &x[t * stride..][..d]);
        }
    }
    assert_eq!(grouped, independent);
}

#[test]
#[should_panic]
fn grouped_values_check_the_last_strided_row_before_loading() {
    Dot::group_values(&mut [0.0; 64], &[[0.5; 4]; 4], &[f16::ZERO; 3 * 32 + 15], 32);
}

#[test]
fn grouped_value_tail_handles_unaligned_short_heads() {
    let weights = [[0.5, -0.25, 1.0, 0.0]];
    for d in [4, 8, 12, 16, 20] {
        let mut out = vec![1.0; 4 * d + 2];
        let values: Vec<f16> = (0..=d).map(|v| f16::from_f32(v as f32)).collect();
        Dot::group_values(&mut out[1..=4 * d], &weights, &values[1..], d + 1);
        assert_eq!((out[0], out[4 * d + 1]), (1.0, 1.0));
        for (head, w) in out[1..=4 * d].chunks_exact(d).zip(weights[0]) {
            for (i, v) in head.iter().enumerate() {
                assert_eq!(*v, 1.0 + w * (i + 1) as f32);
            }
        }
    }
}

#[test]
fn short_q8_products_match_f64_with_unaligned_rows_and_extreme_codes() {
    for blocks in [0, 1, 3, 13, 64, 513] {
        let mut storage = vec![0u8; 1 + 34 * blocks];
        let w = &mut storage[1..];
        for (k, block) in w.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            let scale = [0x0001u16, 0x1812, 0x7bff, 0xfaaa, 0x8001][k % 5];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (i, q) in block[2..].iter_mut().enumerate() {
                *q = match i {
                    0 => 128,
                    1 => 127,
                    _ => (k * 137 + i * 29) as u8,
                };
            }
        }
        let cols = blocks * 32;
        let mut weights = vec![0.0; cols];
        ertlm_quant::GGMLType::Q8_0.dequantize(w, &mut weights).unwrap();
        for n in 1..=5 {
            let input: Vec<_> = (0..n * cols).map(|i| (i % 127) as f32 * 0.153 - 8.5).collect();
            for dot in Case::dots() {
                let mut out = vec![f32::NAN; n];
                dot.q8_0_products(w, &input, &mut out);
                for (t, &value) in out.iter().enumerate() {
                    let terms = input[t * cols..].iter().zip(&weights).map(|(&a, &b)| a as f64 * b as f64);
                    let bound = terms.clone().map(f64::abs).sum::<f64>() * 1e-5;
                    assert!((value as f64 - terms.sum::<f64>()).abs() <= bound, "{blocks} {n} {t}");
                }
            }
        }
    }
    let mut w = [127; 34];
    w[..2].copy_from_slice(&1u16.to_le_bytes());
    let mut out = [0.0];
    Dot::default().q8_0_products(&w, &[1.0e37; 32], &mut out);
    assert!(out[0].is_finite() && out[0] > 1.0e33);
}

#[test]
#[should_panic]
fn six_queries_require_six_complete_pairs() {
    Dot::group_scores::<6>(&[0.; 12 * 16 - 1], &[f16::ZERO; 16]);
}

#[test]
#[should_panic]
fn six_heads_check_overflowing_value_offsets() {
    Dot::group_values(&mut [0.; 6 * 16], &[[0.5; 6]; 4], &[f16::ZERO; 128], usize::MAX);
}

#[test]
#[should_panic]
fn grouped_heads_check_partial_output() {
    Dot::group_values(&mut [0.; 6 * 16 - 1], &[[0.5; 6]; 1], &[f16::ZERO; 16], 16);
}
