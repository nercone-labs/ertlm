//! Activation packing for normal blocks. All outputs are private and
//! already sized. A non-finite or tiny block requests scalar recomputation
//! of the batch, preserving NaNs and the direct-division fallback.

use super::{Q8Activations, Q16Vector};

pub(super) enum Pack<'a> {
    Bytes(&'a mut Q8Activations),
    Words(&'a mut Q16Vector),
}

impl Pack<'_> {
    pub(super) fn try_quantize(self, x: &[f32]) -> bool {
        let blocks = x.len() / 32;
        assert!(x.len().is_multiple_of(32));
        match &self {
            Self::Bytes(a) => {
                assert_eq!(a.values.len(), x.len());
                assert_eq!(a.scales.len(), blocks);
                assert_eq!(a.sums.len(), blocks * 2);
                assert_eq!(a.scaled_sums.len(), blocks * 2);
            }
            Self::Words(a) => {
                #[cfg(target_arch = "x86_64")]
                assert_eq!(a.words.len(), x.len());
                #[cfg(target_arch = "aarch64")]
                {
                    assert_eq!(a.high.len(), x.len());
                    assert_eq!(a.low.len(), x.len());
                }
                assert_eq!(a.scales.len(), blocks);
                assert_eq!(a.scaled_sums.len(), blocks * 2);
            }
        }
        #[cfg(target_arch = "x86_64")]
        if super::CPUFeatures::detect().avx2_fma {
            // SAFETY: the CPU and lengths were checked above.
            return unsafe { self.avx2(x) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the CPU and lengths were checked above.
            return unsafe { self.neon(x) };
        }
        false
    }

    fn limit(&self) -> f32 {
        match self {
            Self::Bytes(_) => 127.,
            Self::Words(_) => Q16Vector::LIMIT,
        }
    }

    #[inline]
    fn sums(&mut self, b: usize, scale: f32, sums: [i32; 2]) {
        let (scales, scaled) = match self {
            Self::Words(a) => (&mut a.scales, &mut a.scaled_sums),
            Self::Bytes(a) => {
                a.sums[b * 2..b * 2 + 2].copy_from_slice(&sums);
                (&mut a.scales, &mut a.scaled_sums)
            }
        };
        scales[b] = scale;
        scaled[b * 2] = sums[0] as f32 * scale;
        scaled[b * 2 + 1] = sums[1] as f32 * scale;
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn neon(mut self, x: &[f32]) -> bool {
        use std::arch::aarch64::*;
        let limit = self.limit();
        // SAFETY: each complete block owns exactly 32 elements of each
        // matching plane. Normal scales keep rounded codes in +/-limit.
        unsafe {
            for (b, block) in x.as_chunks::<32>().0.iter().enumerate() {
                let lanes: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(block.as_ptr().add(4 * i)));
                // The unsigned maximum of magnitude bits also detects
                // infinities and NaNs, independently of the lane order.
                let abs = lanes.map(|v| vreinterpretq_u32_f32(vabsq_f32(v)));
                let m = vmaxq_u32(
                    vmaxq_u32(vmaxq_u32(abs[0], abs[1]), vmaxq_u32(abs[2], abs[3])),
                    vmaxq_u32(vmaxq_u32(abs[4], abs[5]), vmaxq_u32(abs[6], abs[7])),
                );
                let peak = f32::from_bits(vmaxvq_u32(m));
                let scale = peak / limit;
                if !scale.is_normal() && peak != 0.0 {
                    return false;
                }
                let inv = if scale == 0. { 0. } else { scale.recip() };
                let codes = lanes.map(|v| vcvtnq_s32_f32(vmulq_n_f32(v, inv)));
                let q: [int16x8_t; 4] =
                    std::array::from_fn(|i| vmovn_high_s32(vmovn_s32(codes[2 * i]), codes[2 * i + 1]));
                let mut sums = [0; 2];
                for j in 0..2 {
                    let a = q[j * 2];
                    let c = q[j * 2 + 1];
                    let at = 32 * b + j * 16;
                    let low = vmovn_high_s16(vmovn_s16(a), c);
                    match &mut self {
                        Self::Bytes(dst) => {
                            vst1q_s8(dst.values.as_mut_ptr().add(at), low);
                            sums[j] = i32::from(vaddlvq_s8(low));
                        }
                        Self::Words(dst) => {
                            // Rounding right shift is (code + 128) >> 8.
                            let high = vrshrn_high_n_s16::<8>(vrshrn_n_s16::<8>(a), c);
                            vst1q_s8(dst.low.as_mut_ptr().add(at), low);
                            vst1q_s8(dst.high.as_mut_ptr().add(at), high);
                            sums[j] = vaddlvq_s16(a) + vaddlvq_s16(c);
                        }
                    }
                }
                self.sums(b, scale, sums);
            }
        }
        true
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(mut self, x: &[f32]) -> bool {
        use std::arch::x86_64::*;
        let limit = self.limit();
        // SAFETY: each block is four unaligned loads and emits 32
        // bytes or 32 words within the checked slices.
        unsafe {
            for (b, block) in x.as_chunks::<32>().0.iter().enumerate() {
                let lanes: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(block.as_ptr().add(8 * i)));
                let [a, c, d, e] = lanes.map(|v| _mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(i32::MAX)));
                let v = _mm256_max_epu32(_mm256_max_epu32(a, c), _mm256_max_epu32(d, e));
                let v = _mm_max_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                let v = _mm_max_epu32(v, _mm_srli_si128::<8>(v));
                let peak = f32::from_bits(_mm_cvtsi128_si32(_mm_max_epu32(v, _mm_srli_si128::<4>(v))) as u32);
                let scale = peak / limit;
                if !scale.is_normal() && peak != 0.0 {
                    return false;
                }
                let inv = _mm256_set1_ps(if scale == 0. { 0. } else { scale.recip() });
                let [a, c, d, e] = lanes.map(|v| _mm256_cvttps_epi32(_mm256_round_ps::<8>(_mm256_mul_ps(v, inv))));
                let halves = [_mm256_packs_epi32(a, c), _mm256_packs_epi32(d, e)];
                let sums = halves.map(|q| {
                    let pair = _mm256_madd_epi16(q, _mm256_set1_epi16(1));
                    let pair = _mm_add_epi32(_mm256_castsi256_si128(pair), _mm256_extracti128_si256::<1>(pair));
                    let pair = _mm_add_epi32(pair, _mm_srli_si128::<8>(pair));
                    _mm_cvtsi128_si32(_mm_add_epi32(pair, _mm_srli_si128::<4>(pair)))
                });
                match &mut self {
                    Self::Bytes(dst) => {
                        // Both pack operations work within 128-bit halves.
                        let q = _mm256_packs_epi16(halves[0], halves[1]);
                        let q = _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                        _mm256_storeu_si256(dst.values.as_mut_ptr().add(32 * b).cast(), q);
                    }
                    Self::Words(dst) => {
                        for (i, q) in halves.into_iter().enumerate() {
                            let q = _mm256_permute4x64_epi64::<0xd8>(q);
                            _mm256_storeu_si256(dst.words.as_mut_ptr().add(32 * b + i * 16).cast(), q);
                        }
                    }
                }
                self.sums(b, scale, sums);
            }
        }
        true
    }
}
