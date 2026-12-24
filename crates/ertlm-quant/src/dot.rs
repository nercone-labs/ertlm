//! Dot products of a quantized row with f32 values, on the CPU.

use half::f16;

use crate::types::{BlockLayout, GGMLType};

/// The instruction sets the CPU kernels may use, found once at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CPUFeatures {
    /// AVX2, FMA and F16C.
    pub avx2_fma: bool,
}

impl CPUFeatures {
    /// The features of the running CPU.
    pub fn detect() -> CPUFeatures {
        #[cfg(target_arch = "x86_64")]
        {
            // Check the three instructions independently. A virtual CPU
            // may expose AVX2 without exposing F16C for the scale loads.
            CPUFeatures {
                avx2_fma: is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            CPUFeatures { avx2_fma: false }
        }
    }
}

/// Dot products. Every function gives the same result (up to floating-point
/// rounding) whichever instruction set it runs on.
pub struct Dot {
    features: CPUFeatures,
}

impl Default for Dot {
    fn default() -> Dot {
        Dot::new(CPUFeatures::detect())
    }
}

impl Dot {
    pub fn new(features: CPUFeatures) -> Dot {
        Dot { features: CPUFeatures { avx2_fma: features.avx2_fma && CPUFeatures::detect().avx2_fma } }
    }

    pub fn features(&self) -> CPUFeatures {
        self.features
    }

    /// `a · b` for two equally long f32 slices.
    #[inline]
    pub fn f32(&self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma {
            // SAFETY: the CPU was checked for AVX2 and FMA.
            return unsafe { Dot::f32_avx2(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON is available and the lengths agree.
            return unsafe { Dot::f32_neon(a, b) };
        }
        Dot::f32_portable(a, b)
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn f32_neon(a: &[f32], b: &[f32]) -> f32 {
        use std::arch::aarch64::*;
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i: usize = 0;
        // SAFETY: both slices have the same length; each load is within it.
        unsafe {
            while i + 16 <= a.len() {
                for (j, v) in acc.iter_mut().enumerate() {
                    *v = vfmaq_f32(*v, vld1q_f32(a.as_ptr().add(i + 4 * j)), vld1q_f32(b.as_ptr().add(i + 4 * j)));
                }
                i += 16;
            }
            while i + 4 <= a.len() {
                acc[0] = vfmaq_f32(acc[0], vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
                i += 4;
            }
        }
        let mut sum: f32 = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
        for (a, b) in a[i..].iter().zip(&b[i..]) {
            sum += a * b;
        }
        sum
    }

    /// Dot product with a half-precision vector, without changing its stored
    /// precision: each value is widened as it is multiplied.
    #[inline]
    pub fn f32_f16(&self, a: &[f32], b: &[f16]) -> f32 {
        assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma {
            // SAFETY: the CPU was checked for AVX2, FMA and F16C.
            return unsafe { Dot::f32_f16_avx2(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("fp16") {
            // SAFETY: the CPU converts half precision, and the lengths agree.
            return unsafe { Dot::f32_f16_neon(a, b) };
        }
        self.f32_f16_buffered(a, b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn group_scores_avx2<const H: usize>(qg: &[f32], key: &[f16]) -> [f32; H] {
        use std::arch::x86_64::*;
        let d = key.len();
        let mut acc = [[_mm256_setzero_ps(); 2]; H];
        // SAFETY: each step reads 16 entries from the key and each of the
        // queries, leaving the interleaved gates untouched.
        unsafe {
            for i in (0..d).step_by(16) {
                for j in 0..2 {
                    let k = i + 8 * j;
                    let v = _mm256_cvtph_ps(_mm_loadu_si128(key.as_ptr().add(k).cast()));
                    for (h, row) in acc.iter_mut().enumerate() {
                        let q = _mm256_loadu_ps(qg.as_ptr().add(2 * h * d + k));
                        row[j] = _mm256_fmadd_ps(q, v, row[j]);
                    }
                }
            }
        }
        acc.map(|[a, b]| Self::reduce_avx2(_mm256_add_ps(a, b)))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn group_values_avx2<const H: usize, const N: usize>(
        y: &mut [f32],
        weights: &[[f32; H]; N],
        x: &[f16],
        stride: usize,
    ) {
        use std::arch::x86_64::*;
        let d = y.len() / H;
        // SAFETY: all rows cover d entries, and d is a multiple of 8.
        unsafe {
            for i in (0..d).step_by(8) {
                let values: [_; N] =
                    std::array::from_fn(|t| _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(t * stride + i).cast())));
                for h in 0..H {
                    let at = y.as_mut_ptr().add(h * d + i);
                    let mut sum = _mm256_loadu_ps(at);
                    for (v, row) in values.iter().zip(weights) {
                        sum = _mm256_fmadd_ps(_mm256_set1_ps(row[h]), *v, sum);
                    }
                    _mm256_storeu_ps(at, sum);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    fn reduce_avx2(acc: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;
        let quad = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
        _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair)))
    }

    /// Four or six queries against a common key. Each pair of query and gate
    /// occupies 2*d elements. Widen the key once across all queries.
    #[inline]
    pub fn group_scores<const H: usize>(qg: &[f32], key: &[f16]) -> [f32; H] {
        let d = key.len();
        assert!(matches!(H, 4 | 6) && d.checked_mul(2 * H) == Some(qg.len()) && d.is_multiple_of(16));
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("fp16") {
            // SAFETY: dimensions checked, and the CPU widens f16.
            return unsafe { Self::group_scores_neon(qg, key) };
        }
        #[cfg(target_arch = "x86_64")]
        if CPUFeatures::detect().avx2_fma {
            // SAFETY: each query and the shared key have d values, d % 16 == 0.
            return unsafe { Self::group_scores_avx2(qg, key) };
        }
        std::array::from_fn(|i| Dot::default().f32_f16(&qg[i * 2 * d..][..d], key))
    }

    /// Accumulate one or four strided value rows into four or six heads.
    /// Keep each output vector in registers for the whole block.
    #[inline]
    pub fn group_values<const H: usize, const N: usize>(
        y: &mut [f32],
        weights: &[[f32; H]; N],
        x: &[f16],
        stride: usize,
    ) {
        assert!(matches!(H, 4 | 6));
        let d = y.len() / H;
        assert!(d > 0 && y.len().is_multiple_of(4 * H) && stride >= d && matches!(N, 1 | 4));
        assert!((N - 1).checked_mul(stride).and_then(|n| n.checked_add(d)).is_some_and(|n| n <= x.len()));
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("fp16") {
            // SAFETY: dimensions and the last row checked, and the CPU widens f16.
            return unsafe { Self::group_values_neon(y, weights, x, stride) };
        }
        #[cfg(target_arch = "x86_64")]
        if d.is_multiple_of(8) && CPUFeatures::detect().avx2_fma {
            // SAFETY: complete output rows and all N strided input rows
            // were checked above. No vector crosses a row boundary.
            return unsafe { Self::group_values_avx2(y, weights, x, stride) };
        }
        for (t, row) in weights.iter().enumerate() {
            for (dst, w) in y.chunks_exact_mut(d).zip(row) {
                Self::axpy_f16(dst, *w, &x[t * stride..][..d]);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn group_scores_neon<const H: usize>(qg: &[f32], key: &[f16]) -> [f32; H] {
        use std::arch::aarch64::*;
        let mut acc = [[vdupq_n_f32(0.0); 4]; H];
        let d = key.len();
        // SAFETY: d is a multiple of 16 and each query starts at head*2*d.
        unsafe {
            for i in (0..d).step_by(16) {
                for j in 0..4 {
                    let k = Self::widen4_neon(key.as_ptr().add(i + 4 * j));
                    for (head, row) in acc.iter_mut().enumerate() {
                        let q = vld1q_f32(qg.as_ptr().add(head * 2 * d + i + 4 * j));
                        row[j] = vfmaq_f32(row[j], q, k);
                    }
                }
            }
        }
        acc.map(|a| vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3]))))
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn group_values_neon<const H: usize, const N: usize>(
        y: &mut [f32],
        weights: &[[f32; H]; N],
        x: &[f16],
        stride: usize,
    ) {
        use std::arch::aarch64::*;
        let d = y.len() / H;
        // SAFETY: all N rows have at least d values and the disjoint
        // output rows have d elements each. d is a multiple of four.
        unsafe {
            for i in (0..d).step_by(4) {
                let vs: [_; N] = std::array::from_fn(|t| Self::widen4_neon(x.as_ptr().add(t * stride + i)));
                for h in 0..H {
                    let at = y.as_mut_ptr().add(h * d + i);
                    let mut acc = vld1q_f32(at);
                    for (v, row) in vs.iter().zip(weights) {
                        acc = vfmaq_n_f32(acc, *v, row[h]);
                    }
                    vst1q_f32(at, acc);
                }
            }
        }
    }

    /// Four query/gate pairs against one key. See [`Self::group_scores`].
    #[inline]
    pub fn four_scores(qg: &[f32], key: &[f16]) -> [f32; 4] {
        Self::group_scores(qg, key)
    }

    /// Add weighted rows to four heads. See [`Self::group_values`].
    #[inline]
    pub fn four_values<const N: usize>(y: &mut [f32], weights: &[[f32; 4]; N], x: &[f16], stride: usize) {
        Self::group_values(y, weights, x, stride)
    }

    /// Add a scaled half-precision vector to an f32 accumulator:
    /// `y[i] += a * x[i]`.
    #[inline]
    pub fn axpy_f16(y: &mut [f32], a: f32, x: &[f16]) {
        assert_eq!(y.len(), x.len());
        #[cfg(target_arch = "x86_64")]
        if CPUFeatures::detect().avx2_fma {
            // SAFETY: the CPU was checked for AVX2, FMA and F16C.
            return unsafe { Dot::axpy_f16_avx2(y, a, x) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("fp16") {
            // SAFETY: the CPU converts half precision, and the lengths agree.
            return unsafe { Dot::axpy_f16_neon(y, a, x) };
        }
        Dot::axpy_f16_buffered(y, a, x)
    }

    /// Four half-precision values at `x`, widened.
    ///
    /// # Safety
    ///
    /// `x` must point to four readable values.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,fp16")]
    #[inline]
    pub(super) unsafe fn widen4_neon(x: *const f16) -> std::arch::aarch64::float32x4_t {
        use std::arch::aarch64::*;
        // SAFETY: the caller's; `f16` is a `u16`.
        let halves: uint16x4_t = unsafe { vld1_u16(x.cast::<u16>()) };
        let wide: float32x4_t;
        // SAFETY: one instruction on registers.
        unsafe {
            std::arch::asm!("fcvtl {wide:v}.4s, {halves:v}.4h",
                wide = out(vreg) wide, halves = in(vreg) halves, options(pure, nomem, nostack));
        }
        wide
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn f32_f16_neon(a: &[f32], b: &[f16]) -> f32 {
        use std::arch::aarch64::*;
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i: usize = 0;
        // SAFETY: both slices have the same length; each load is within it.
        unsafe {
            while i + 16 <= a.len() {
                for (j, v) in acc.iter_mut().enumerate() {
                    let wide: float32x4_t = Dot::widen4_neon(b.as_ptr().add(i + 4 * j));
                    *v = vfmaq_f32(*v, vld1q_f32(a.as_ptr().add(i + 4 * j)), wide);
                }
                i += 16;
            }
            while i + 4 <= a.len() {
                acc[0] = vfmaq_f32(acc[0], vld1q_f32(a.as_ptr().add(i)), Dot::widen4_neon(b.as_ptr().add(i)));
                i += 4;
            }
        }
        let mut sum: f32 = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
        for (a, b) in a[i..].iter().zip(&b[i..]) {
            sum += a * b.to_f32();
        }
        sum
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn axpy_f16_neon(y: &mut [f32], a: f32, x: &[f16]) {
        use std::arch::aarch64::*;
        let scale: float32x4_t = vdupq_n_f32(a);
        let mut i: usize = 0;
        // SAFETY: both slices have the same length; each load and store is within it.
        unsafe {
            while i + 16 <= y.len() {
                for j in 0..4 {
                    let at: *mut f32 = y.as_mut_ptr().add(i + 4 * j);
                    vst1q_f32(at, vfmaq_f32(vld1q_f32(at), scale, Dot::widen4_neon(x.as_ptr().add(i + 4 * j))));
                }
                i += 16;
            }
            while i + 4 <= y.len() {
                let at: *mut f32 = y.as_mut_ptr().add(i);
                vst1q_f32(at, vfmaq_f32(vld1q_f32(at), scale, Dot::widen4_neon(x.as_ptr().add(i))));
                i += 4;
            }
        }
        // (Fused, as the values before: a value's result does not depend
        // on where in the vector it stands.)
        for (y, x) in y[i..].iter_mut().zip(&x[i..]) {
            *y = a.mul_add(x.to_f32(), *y);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn f32_f16_avx2(a: &[f32], b: &[f16]) -> f32 {
        use std::arch::x86_64::*;
        let n: usize = a.len();
        let mut acc0: __m256 = _mm256_setzero_ps();
        let mut acc1: __m256 = _mm256_setzero_ps();
        let mut i: usize = 0;
        // SAFETY: every load reads 8 values at i..i+8 <= n; `f16` is a `u16`.
        unsafe {
            let wide = |at: usize| -> __m256 { _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(at).cast::<__m128i>())) };
            while i + 16 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), wide(i), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), wide(i + 8), acc1);
                i += 16;
            }
            while i + 8 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), wide(i), acc0);
                i += 8;
            }
        }
        let mut sum = Self::reduce_avx2(_mm256_add_ps(acc0, acc1));
        for (a, b) in a[i..].iter().zip(&b[i..]) {
            sum += a * b.to_f32();
        }
        sum
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn axpy_f16_avx2(y: &mut [f32], a: f32, x: &[f16]) {
        use std::arch::x86_64::*;
        let n: usize = y.len();
        let scale: __m256 = _mm256_set1_ps(a);
        let mut i: usize = 0;
        // SAFETY: every load and store covers 8 values at i..i+8 <= n; `f16` is a `u16`.
        unsafe {
            while i + 8 <= n {
                let at: *mut f32 = y.as_mut_ptr().add(i);
                let wide: __m256 = _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(i).cast::<__m128i>()));
                _mm256_storeu_ps(at, _mm256_fmadd_ps(scale, wide, _mm256_loadu_ps(at)));
                i += 8;
            }
        }
        // (Fused, as the values before: a value's result does not depend
        // on where in the vector it stands.)
        for (y, x) in y[i..].iter_mut().zip(&x[i..]) {
            *y = a.mul_add(x.to_f32(), *y);
        }
    }

    /// [`Dot::f32_f16`] through a buffer: the values widened in bounded
    /// chunks by `half`'s conversion, then multiplied. What a CPU without an
    /// instruction that widens as it multiplies runs; every CPU can.
    pub fn f32_f16_buffered(&self, a: &[f32], b: &[f16]) -> f32 {
        use half::slice::HalfFloatSliceExt;
        assert_eq!(a.len(), b.len());
        let mut decoded: [f32; 128] = [0.0; 128];
        a.chunks(128)
            .zip(b.chunks(128))
            .map(|(a, b)| {
                b.convert_to_f32_slice(&mut decoded[..b.len()]);
                self.f32(a, &decoded[..b.len()])
            })
            .sum()
    }

    /// [`Dot::axpy_f16`] through a buffer, as [`Dot::f32_f16_buffered`].
    pub fn axpy_f16_buffered(y: &mut [f32], a: f32, x: &[f16]) {
        use half::slice::HalfFloatSliceExt;
        assert_eq!(y.len(), x.len());
        let mut decoded: [f32; 128] = [0.0; 128];
        for (y, x) in y.chunks_mut(128).zip(x.chunks(128)) {
            x.convert_to_f32_slice(&mut decoded[..x.len()]);
            for (o, v) in y.iter_mut().zip(&decoded) {
                *o += a * v;
            }
        }
    }

    fn f32_portable(a: &[f32], b: &[f32]) -> f32 {
        let mut acc: [f32; 8] = [0.0; 8];
        let chunks: usize = a.len() / 8;
        for c in 0..chunks {
            for k in 0..8 {
                acc[k] += a[c * 8 + k] * b[c * 8 + k];
            }
        }
        let mut sum: f32 = acc.iter().sum();
        for i in chunks * 8..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let n: usize = a.len();
        let mut acc0: __m256 = _mm256_setzero_ps();
        let mut acc1: __m256 = _mm256_setzero_ps();
        let mut acc2: __m256 = _mm256_setzero_ps();
        let mut acc3: __m256 = _mm256_setzero_ps();
        let mut i: usize = 0;
        // SAFETY: every load reads 8 floats at i..i+8 < n.
        unsafe {
            while i + 32 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                    _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i + 16)),
                    _mm256_loadu_ps(b.as_ptr().add(i + 16)),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i + 24)),
                    _mm256_loadu_ps(b.as_ptr().add(i + 24)),
                    acc3,
                );
                i += 32;
            }
            while i + 8 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
                i += 8;
            }
            let acc: __m256 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            let high: __m128 = _mm256_extractf128_ps(acc, 1);
            let low: __m128 = _mm256_castps256_ps128(acc);
            let sum4: __m128 = _mm_add_ps(low, high);
            let sum2: __m128 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
            let sum1: __m128 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 1));
            let mut sum: f32 = _mm_cvtss_f32(sum1);
            while i < n {
                sum += a[i] * b[i];
                i += 1;
            }
            sum
        }
    }

    /// One Q8_0 weight row applied to each consecutive f32 input. A
    /// vectorized short batch shares the signed-byte expansion and scale
    /// across all tokens, without quantizing the activations.
    pub fn q8_0_products(&self, row: &[u8], x: &[f32], out: &mut [f32]) {
        assert!(row.len().is_multiple_of(34));
        let columns = row.len() / 34 * 32;
        assert_eq!(columns.checked_mul(out.len()), Some(x.len()));
        if columns == 0 {
            out.fill(0.0);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma && out.len() > 4 {
            for (input, values) in x.chunks(4 * columns).zip(out.chunks_mut(4)) {
                self.q8_0_products(row, input, values);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma && !out.is_empty() {
            // SAFETY: every block has its scale and 32 codes. Every token has
            // 32 values per block. AVX2, FMA and F16C were checked at setup.
            unsafe {
                match out.len() {
                    1 => out.copy_from_slice(&Self::q8_f32_avx2::<1>(row, x, columns)),
                    2 => out.copy_from_slice(&Self::q8_f32_avx2::<2>(row, x, columns)),
                    3 => out.copy_from_slice(&Self::q8_f32_avx2::<3>(row, x, columns)),
                    _ => out.copy_from_slice(&Self::q8_f32_avx2::<4>(row, x, columns)),
                }
            }
            // A very large input may overflow an unscaled partial even
            // though multiplying the codes by their scale first would fit.
            if out.iter().all(|v| v.is_finite()) {
                return;
            }
        }
        for (v, input) in out.iter_mut().zip(x.chunks_exact(columns)) {
            *v = self.row(GGMLType::Q8_0, row, input);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn q8_f32_avx2<const N: usize>(row: &[u8], x: &[f32], columns: usize) -> [f32; N] {
        use std::arch::x86_64::*;
        let mut sums = [_mm256_setzero_ps(); N];
        for (p, block) in row.as_chunks::<34>().0.iter().enumerate() {
            let bits = i32::from(u16::from_le_bytes([block[0], block[1]]));
            let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits))));
            let mut partial = [_mm256_setzero_ps(); N];
            for j in 0..4 {
                // SAFETY: the last load covers bytes 26..34. Token t < N
                // holds columns values and 32*p + 8*j + 8 <= columns.
                unsafe {
                    let q = _mm_loadl_epi64(block.as_ptr().add(2 + 8 * j).cast());
                    let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                    for (t, dot) in partial.iter_mut().enumerate() {
                        let input = _mm256_loadu_ps(x.as_ptr().add(t * columns + 32 * p + 8 * j));
                        *dot = _mm256_fmadd_ps(w, input, *dot);
                    }
                }
            }
            for t in 0..N {
                sums[t] = _mm256_fmadd_ps(partial[t], d, sums[t]);
            }
        }
        sums.map(|v| Self::reduce_avx2(v))
    }

    /// `row · x`, where `row` holds `x.len()` elements of type `t`.
    ///
    /// Panics if the lengths disagree or `t` is an integer type.
    pub fn row(&self, t: GGMLType, row: &[u8], x: &[f32]) -> f32 {
        match t {
            GGMLType::F32 | GGMLType::F16 | GGMLType::BF16 => {
                let width: usize = t.layout().bytes;
                assert_eq!(row.len(), x.len() * width);
                let mut buffer: [f32; 256] = [0.0; 256];
                let mut sum: f32 = 0.0;
                for (bytes, xs) in row.chunks(256 * width).zip(x.chunks(256)) {
                    let decoded: &mut [f32] = &mut buffer[..xs.len()];
                    t.dequantize(bytes, decoded).expect("a float type and matching lengths");
                    sum += self.f32(decoded, xs);
                }
                sum
            }
            _ => {
                let layout: BlockLayout = t.layout();
                assert_eq!(x.len() % layout.elements, 0);
                assert_eq!(row.len(), x.len() / layout.elements * layout.bytes);
                let mut buffer: [f32; 256] = [0.0; 256];
                let mut sum: f32 = 0.0;
                for (block, xs) in row.chunks_exact(layout.bytes).zip(x.chunks_exact(layout.elements)) {
                    t.dequantize_block(block, &mut buffer[..layout.elements]);
                    sum += self.f32(&buffer[..layout.elements], xs);
                }
                sum
            }
        }
    }
}
