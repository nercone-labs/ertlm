//! Encoding and decoding of the ggml block formats.
//!
//! Every decoder follows ggml's reference `dequantize_row_*` exactly, so a
//! GGUF file means the same numbers here as in ggml. The encoders exist for the
//! formats ErtLM writes itself: activations (Q8_0, Q8_1, Q8_K), the KV cache
//! and test models (F32, F16, BF16, Q8_0, Q4_0).

use half::{bf16, f16};

use crate::tables::Tables;
use crate::types::{BlockLayout, GGMLType};

/// Why a conversion was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    /// The element count is not a whole number of blocks.
    PartialBlock { elements: usize, block: usize },
    /// The byte buffer does not hold exactly the blocks of the element count.
    Length { expected: usize, actual: usize },
    /// The type cannot be converted this way (an integer type, or a format
    /// ErtLM does not encode).
    Unsupported(GGMLType),
}

impl std::fmt::Display for CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CodecError::PartialBlock { elements, block } => {
                write!(f, "{elements} elements is not a multiple of the block size {block}")
            }
            CodecError::Length { expected, actual } => {
                write!(f, "expected {expected} bytes, got {actual}")
            }
            CodecError::Unsupported(t) => write!(f, "conversion not supported for {t}"),
        }
    }
}

impl std::error::Error for CodecError {}

/// Little-endian field readers over a block.
struct Fields;

impl Fields {
    #[inline(always)]
    fn f16(b: &[u8], at: usize) -> f32 {
        f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
    }

    #[inline(always)]
    fn u16(b: &[u8], at: usize) -> u16 {
        u16::from_le_bytes([b[at], b[at + 1]])
    }

    #[inline(always)]
    fn u32(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
    }

    #[inline(always)]
    fn f32(b: &[u8], at: usize) -> f32 {
        f32::from_bits(Fields::u32(b, at))
    }
}

/// Scalar conversions shared by several formats.
pub struct Scalars;

impl Scalars {
    /// An E8M0 exponent byte as half of its value (ggml's
    /// `ggml_e8m0_to_fp32_half`): MXFP4 stores doubled e2m1 values, so the
    /// scale is halved.
    #[inline(always)]
    pub fn e8m0_half(x: u8) -> f32 {
        let bits: u32 = if x < 2 { 0x0020_0000u32 << x } else { ((x as u32) - 1) << 23 };
        f32::from_bits(bits)
    }

    /// An unsigned E4M3 scale byte as used by NVFP4, halved likewise
    /// (ggml's `ggml_ue4m3_to_fp32`).
    #[inline(always)]
    pub fn ue4m3_half(x: u8) -> f32 {
        if x == 0 || x == 0x7F {
            return 0.0;
        }
        let exponent: i32 = ((x >> 3) & 0xF) as i32;
        let mantissa: i32 = (x & 0x7) as i32;
        let raw: f32 = if exponent == 0 {
            mantissa as f32 * 2f32.powi(-9)
        } else {
            (1.0 + mantissa as f32 / 8.0) * 2f32.powi(exponent - 7)
        };
        raw * 0.5
    }

    /// The 6-bit scale and minimum `j` of a Q4_K/Q5_K block (ggml's
    /// `get_scale_min_k4`).
    #[inline(always)]
    pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
        }
    }

    /// Round to nearest, ties to even, as ggml's `nearest_int`.
    #[inline(always)]
    pub fn nearest(x: f32) -> i32 {
        x.round_ties_even() as i32
    }
}

impl GGMLType {
    fn check(self, elements: usize, bytes: usize) -> Result<BlockLayout, CodecError> {
        let layout: BlockLayout = self.layout();
        if !elements.is_multiple_of(layout.elements) {
            return Err(CodecError::PartialBlock { elements, block: layout.elements });
        }
        let expected: usize = elements / layout.elements * layout.bytes;
        if bytes != expected {
            return Err(CodecError::Length { expected, actual: bytes });
        }
        Ok(layout)
    }

    /// Decode `src` (whole blocks) into `dst`, one f32 per element.
    pub fn dequantize(self, src: &[u8], dst: &mut [f32]) -> Result<(), CodecError> {
        if self.is_integer() {
            return Err(CodecError::Unsupported(self));
        }
        let layout: BlockLayout = self.check(dst.len(), src.len())?;
        match self {
            // The float types hold one element a block: decoded here in
            // plain loops, where a call per element costs ten times as much.
            GGMLType::F32 => {
                for (out, bytes) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                    *out = f32::from_le_bytes(*bytes);
                }
            }
            GGMLType::BF16 => {
                for (out, bytes) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                    *out = bf16::from_le_bytes(*bytes).to_f32();
                }
            }
            GGMLType::F16 => {
                use half::slice::HalfFloatSliceExt;
                let mut tile: [f16; 128] = [f16::ZERO; 128];
                for (out, bytes) in dst.chunks_mut(128).zip(src.chunks(256)) {
                    for (value, pair) in tile.iter_mut().zip(bytes.as_chunks::<2>().0) {
                        *value = f16::from_le_bytes(*pair);
                    }
                    tile[..out.len()].convert_to_f32_slice(out);
                }
            }
            Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::Q8_0 => {
                #[cfg(target_arch = "x86_64")]
                // (Each by itself: a virtual CPU may have one without another.)
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c")
                {
                    // SAFETY: AVX2, F16C and FMA were checked above.
                    unsafe { self.decode_packed_avx2(src, dst) };
                    return Ok(());
                }
                self.decode_packed(src, dst);
            }
            _ => {
                for (block, out) in src.chunks_exact(layout.bytes).zip(dst.chunks_exact_mut(layout.elements)) {
                    self.dequantize_block(block, out);
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn decode_q8(values: &[u8], scale: f32, out: &mut [f32]) {
        for (v, &code) in out.iter_mut().zip(values) {
            *v = code as i8 as f32 * scale;
        }
    }

    /// Decode one block. `block` and `out` must have exactly the block's bytes
    /// and elements; integer types are not decoded.
    #[inline]
    pub fn dequantize_block(self, b: &[u8], y: &mut [f32]) {
        match self {
            GGMLType::F32 => y[0] = Fields::f32(b, 0),
            GGMLType::F16 => y[0] = Fields::f16(b, 0),
            GGMLType::BF16 => y[0] = bf16::from_le_bytes([b[0], b[1]]).to_f32(),
            GGMLType::F64 => y[0] = f64::from_le_bytes(b[0..8].try_into().unwrap()) as f32,
            GGMLType::Q1_0 => {
                let d: f32 = Fields::f16(b, 0);
                for j in 0..128 {
                    y[j] = if (b[2 + j / 8] >> (j % 8)) & 1 != 0 { d } else { -d };
                }
            }
            GGMLType::Q2_0 => {
                let d: f32 = Fields::f16(b, 0);
                for j in 0..64 {
                    let q: i32 = ((b[2 + j / 4] >> ((j % 4) * 2)) & 3) as i32;
                    y[j] = (q - 1) as f32 * d;
                }
            }
            GGMLType::Q4_0 => {
                let d: f32 = Fields::f16(b, 0);
                for j in 0..16 {
                    y[j] = ((b[2 + j] & 0x0F) as i32 - 8) as f32 * d;
                    y[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
                }
            }
            GGMLType::Q4_1 => {
                let d: f32 = Fields::f16(b, 0);
                let m: f32 = Fields::f16(b, 2);
                for j in 0..16 {
                    y[j] = (b[4 + j] & 0x0F) as f32 * d + m;
                    y[j + 16] = (b[4 + j] >> 4) as f32 * d + m;
                }
            }
            GGMLType::Q5_0 => {
                let d: f32 = Fields::f16(b, 0);
                let qh: u32 = Fields::u32(b, 2);
                for j in 0..16 {
                    let h0: u8 = (((qh >> j) << 4) & 0x10) as u8;
                    let h1: u8 = ((qh >> (j + 12)) & 0x10) as u8;
                    y[j] = (((b[6 + j] & 0x0F) | h0) as i32 - 16) as f32 * d;
                    y[j + 16] = (((b[6 + j] >> 4) | h1) as i32 - 16) as f32 * d;
                }
            }
            GGMLType::Q5_1 => {
                let d: f32 = Fields::f16(b, 0);
                let m: f32 = Fields::f16(b, 2);
                let qh: u32 = Fields::u32(b, 4);
                for j in 0..16 {
                    let h0: u8 = (((qh >> j) << 4) & 0x10) as u8;
                    let h1: u8 = ((qh >> (j + 12)) & 0x10) as u8;
                    y[j] = ((b[8 + j] & 0x0F) | h0) as f32 * d + m;
                    y[j + 16] = ((b[8 + j] >> 4) | h1) as f32 * d + m;
                }
            }
            GGMLType::Q8_0 => {
                let d: f32 = Fields::f16(b, 0);
                Self::decode_q8(&b[2..], d, y);
            }
            GGMLType::Q8_1 => {
                let d: f32 = Fields::f16(b, 0);
                Self::decode_q8(&b[4..], d, y);
            }
            GGMLType::IQ4_NL => {
                let d: f32 = Fields::f16(b, 0);
                for j in 0..16 {
                    y[j] = d * Tables::KVALUES_IQ4NL[(b[2 + j] & 0xF) as usize] as f32;
                    y[j + 16] = d * Tables::KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
            GGMLType::MXFP4 => {
                let d: f32 = Scalars::e8m0_half(b[0]);
                for j in 0..16 {
                    y[j] = Tables::KVALUES_FP4[(b[1 + j] & 0x0F) as usize] as f32 * d;
                    y[j + 16] = Tables::KVALUES_FP4[(b[1 + j] >> 4) as usize] as f32 * d;
                }
            }
            GGMLType::NVFP4 => {
                for s in 0..4 {
                    let d: f32 = Scalars::ue4m3_half(b[s]);
                    for j in 0..8 {
                        let q: u8 = b[4 + s * 8 + j];
                        y[s * 16 + j] = Tables::KVALUES_FP4[(q & 0x0F) as usize] as f32 * d;
                        y[s * 16 + j + 8] = Tables::KVALUES_FP4[(q >> 4) as usize] as f32 * d;
                    }
                }
            }
            GGMLType::Q2_K => Self::dequantize_q2_k(b, y),
            GGMLType::Q3_K => Self::dequantize_q3_k(b, y),
            Self::Q4_K | Self::Q5_K | Self::Q6_K => self.decode_packed(&b[..self.layout().bytes], &mut y[..256]),
            GGMLType::Q8_K => {
                let d: f32 = Fields::f32(b, 0);
                for j in 0..256 {
                    y[j] = d * b[4 + j] as i8 as f32;
                }
            }
            GGMLType::IQ2_XXS => Self::dequantize_iq2_xxs(b, y),
            GGMLType::IQ2_XS => Self::dequantize_iq2_xs(b, y),
            GGMLType::IQ2_S => Self::dequantize_iq2_s(b, y),
            GGMLType::IQ3_XXS => Self::dequantize_iq3_xxs(b, y),
            GGMLType::IQ3_S => Self::dequantize_iq3_s(b, y),
            GGMLType::IQ1_S => Self::dequantize_iq1_s(b, y),
            GGMLType::IQ1_M => Self::dequantize_iq1_m(b, y),
            GGMLType::IQ4_XS => Self::dequantize_iq4_xs(b, y),
            GGMLType::TQ1_0 => Self::dequantize_tq1_0(b, y),
            GGMLType::TQ2_0 => {
                let d: f32 = Fields::f16(b, 64);
                let mut o: usize = 0;
                for j in (0..64).step_by(32) {
                    for l in 0..4 {
                        for m in 0..32 {
                            let q: i32 = ((b[j + m] >> (l * 2)) & 3) as i32;
                            y[o] = (q - 1) as f32 * d;
                            o += 1;
                        }
                    }
                }
            }
            GGMLType::I8 | GGMLType::I16 | GGMLType::I32 | GGMLType::I64 => {
                unreachable!("integer types are refused before decoding")
            }
        }
    }

    fn dequantize_q2_k(b: &[u8], y: &mut [f32]) {
        let scales: &[u8] = &b[0..16];
        let d: f32 = Fields::f16(b, 80);
        let min: f32 = Fields::f16(b, 82);
        let mut o: usize = 0;
        let mut is: usize = 0;
        for n in 0..2 {
            let q: &[u8] = &b[16 + n * 32..16 + n * 32 + 32];
            let mut shift: u32 = 0;
            for _ in 0..4 {
                for half in 0..2 {
                    let sc: u8 = scales[is];
                    is += 1;
                    let dl: f32 = d * (sc & 0xF) as f32;
                    let ml: f32 = min * (sc >> 4) as f32;
                    for l in 0..16 {
                        y[o] = dl * ((q[l + half * 16] >> shift) & 3) as f32 - ml;
                        o += 1;
                    }
                }
                shift += 2;
            }
        }
    }

    fn dequantize_q3_k(b: &[u8], y: &mut [f32]) {
        const KMASK1: u32 = 0x0303_0303;
        const KMASK2: u32 = 0x0f0f_0f0f;
        let hm: &[u8] = &b[0..32];
        let d_all: f32 = Fields::f16(b, 108);
        let mut aux: [u32; 4] = [Fields::u32(b, 96), Fields::u32(b, 100), Fields::u32(b, 104), 0];
        let tmp: u32 = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let mut scales: [i8; 16] = [0; 16];
        for (i, word) in aux.iter().enumerate() {
            for (k, byte) in word.to_le_bytes().iter().enumerate() {
                scales[i * 4 + k] = *byte as i8;
            }
        }
        let mut o: usize = 0;
        let mut is: usize = 0;
        let mut m: u8 = 1;
        for n in 0..2 {
            let q: &[u8] = &b[32 + n * 32..32 + n * 32 + 32];
            let mut shift: u32 = 0;
            for _ in 0..4 {
                for half in 0..2 {
                    let dl: f32 = d_all * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let i: usize = l + half * 16;
                        let low: i32 = ((q[i] >> shift) & 3) as i32;
                        let high: i32 = if hm[i] & m != 0 { 0 } else { 4 };
                        y[o] = dl * (low - high) as f32;
                        o += 1;
                    }
                }
                shift += 2;
                m <<= 1;
            }
        }
    }

    // One dispatch per row. Fixed extents let the compiler vectorize both
    // groups of 32 consecutive outputs without inner bounds checks.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,f16c,fma")]
    fn decode_packed_avx2(self, src: &[u8], dst: &mut [f32]) {
        self.decode_packed(src, dst)
    }

    #[inline(always)]
    fn decode_packed(self, src: &[u8], dst: &mut [f32]) {
        match self {
            Self::Q4_K => Self::decode_k45::<144>(src, dst),
            Self::Q5_K => Self::decode_k45::<176>(src, dst),
            Self::Q6_K => Self::decode_k6(src, dst),
            Self::Q8_0 => {
                for (block, out) in src.as_chunks::<34>().0.iter().zip(dst.as_chunks_mut::<32>().0) {
                    Self::decode_q8(&block[2..], Fields::f16(block, 0), out);
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn decode_k45<const BYTES: usize>(src: &[u8], dst: &mut [f32]) {
        // A finite half times a 6-bit scale times a 5-bit code needs
        // at most 22 significant bits. The product is exact in f32,
        // so fusing the subtraction introduces no change in rounding.
        #[inline(always)]
        fn decode(q: u8, d: f32, min: f32) -> f32 {
            if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
                (q as f32).mul_add(d, -min)
            } else {
                d * q as f32 - min
            }
        }

        for (block, out) in src.as_chunks::<BYTES>().0.iter().zip(dst.as_chunks_mut::<256>().0) {
            let d = Fields::f16(block, 0);
            let min = Fields::f16(block, 2);
            let scales = &block[4..16];
            for (pair, row) in out.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                let (s0, m0) = Scalars::scale_min_k4(pair * 2, scales);
                let (s1, m1) = Scalars::scale_min_k4(pair * 2 + 1, scales);
                let (d0, m0, d1, m1) = (d * s0 as f32, min * m0 as f32, d * s1 as f32, min * m1 as f32);
                let start = BYTES - 128 + pair * 32;
                let codes = &block[start..start + 32];
                let (lower, upper) = row.split_at_mut(32);
                for i in 0..32 {
                    let mut lo = codes[i] & 15;
                    let mut hi = codes[i] >> 4;
                    // Q5_K keeps one more bit per group in a separate plane.
                    if BYTES == 176 {
                        let high = block[16 + i] >> (pair * 2);
                        lo |= (high & 1) << 4;
                        hi |= (high & 2) << 3;
                    }
                    lower[i] = decode(lo, d0, m0);
                    upper[i] = decode(hi, d1, m1);
                }
            }
        }
    }

    #[inline(always)]
    fn decode_k6(src: &[u8], dst: &mut [f32]) {
        for (block, out) in src.as_chunks::<210>().0.iter().zip(dst.as_chunks_mut::<256>().0) {
            let d = Fields::f16(block, 208);
            for (half, result) in out.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                let low = &block[64 * half..64 * half + 64];
                let high = &block[128 + half * 32..128 + half * 32 + 32];
                // Each group of 32 uses two signed 16-element scales.
                for side in 0..2 {
                    let start = 192 + half * 8 + side;
                    let scales = [0, 2, 4, 6].map(|j| d * (block[start + j] as i8 as f32));
                    for i in 0..16 {
                        let j = i + side * 16;
                        let bits = high[j];
                        let a = low[j];
                        let b = low[j + 32];
                        let codes = [
                            (a & 15) | ((bits & 3) << 4),
                            (b & 15) | ((bits & 12) << 2),
                            (a >> 4) | (bits & 48),
                            (b >> 4) | ((bits >> 2) & 48),
                        ];
                        for g in 0..4 {
                            result[j + 32 * g] = scales[g] * (codes[g] as i32 - 32) as f32;
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn grid_byte(grid: u64, j: usize) -> f32 {
        ((grid >> (8 * j)) & 0xFF) as u8 as f32
    }

    #[inline(always)]
    fn sign(signs: u8, j: usize) -> f32 {
        if signs & Tables::KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 }
    }

    fn dequantize_iq2_xxs(b: &[u8], y: &mut [f32]) {
        let d: f32 = Fields::f16(b, 0);
        for ib32 in 0..8 {
            let at: usize = 2 + ib32 * 8;
            let aux0: u32 = Fields::u32(b, at);
            let aux1: u32 = Fields::u32(b, at + 4);
            let db: f32 = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid: u64 = Tables::IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xFF) as usize];
                let signs: u8 = Tables::KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    y[ib32 * 32 + l * 8 + j] = db * Self::grid_byte(grid, j) * Self::sign(signs, j);
                }
            }
        }
    }

    fn dequantize_iq2_xs(b: &[u8], y: &mut [f32]) {
        let d: f32 = Fields::f16(b, 0);
        for ib32 in 0..8 {
            let scale: u8 = b[66 + ib32];
            let db: [f32; 2] = [d * (0.5 + (scale & 0xF) as f32) * 0.25, d * (0.5 + (scale >> 4) as f32) * 0.25];
            for l in 0..4 {
                let q: u16 = Fields::u16(b, 2 + (4 * ib32 + l) * 2);
                let grid: u64 = Tables::IQ2XS_GRID[(q & 511) as usize];
                let signs: u8 = Tables::KSIGNS_IQ2XS[(q >> 9) as usize];
                for j in 0..8 {
                    y[ib32 * 32 + l * 8 + j] = db[l / 2] * Self::grid_byte(grid, j) * Self::sign(signs, j);
                }
            }
        }
    }

    fn dequantize_iq2_s(b: &[u8], y: &mut [f32]) {
        let d: f32 = Fields::f16(b, 0);
        let qs: &[u8] = &b[2..34];
        let signs: &[u8] = &b[34..66];
        let qh: &[u8] = &b[66..74];
        let scales: &[u8] = &b[74..82];
        for ib32 in 0..8 {
            let db: [f32; 2] =
                [d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25, d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25];
            for l in 0..4 {
                let index: usize = qs[ib32 * 4 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                let grid: u64 = Tables::IQ2S_GRID[index];
                let sign: u8 = signs[ib32 * 4 + l];
                for j in 0..8 {
                    y[ib32 * 32 + l * 8 + j] = db[l / 2] * Self::grid_byte(grid, j) * Self::sign(sign, j);
                }
            }
        }
    }

    fn dequantize_iq3_xxs(b: &[u8], y: &mut [f32]) {
        let d: f32 = Fields::f16(b, 0);
        let qs: &[u8] = &b[2..66];
        for ib32 in 0..8 {
            let aux: u32 = Fields::u32(b, 66 + 4 * ib32);
            let db: f32 = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs: u8 = Tables::KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let grid1: u32 = Tables::IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize];
                let grid2: u32 = Tables::IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize];
                for j in 0..4 {
                    let o: usize = ib32 * 32 + l * 8;
                    y[o + j] = db * Self::grid_byte(grid1 as u64, j) * Self::sign(signs, j);
                    y[o + j + 4] = db * Self::grid_byte(grid2 as u64, j) * Self::sign(signs, j + 4);
                }
            }
        }
    }

    fn dequantize_iq3_s(b: &[u8], y: &mut [f32]) {
        let d: f32 = Fields::f16(b, 0);
        let qs: &[u8] = &b[2..66];
        let qh: &[u8] = &b[66..74];
        let signs: &[u8] = &b[74..106];
        let scales: &[u8] = &b[106..110];
        let mut o: usize = 0;
        for ib32 in (0..8).step_by(2) {
            let db: [f32; 2] = [
                d * (1 + 2 * (scales[ib32 / 2] & 0xF) as i32) as f32,
                d * (1 + 2 * (scales[ib32 / 2] >> 4) as i32) as f32,
            ];
            for (half, scale) in db.iter().enumerate() {
                let ib: usize = ib32 + half;
                let h: usize = qh[ib] as usize;
                for l in 0..4 {
                    let q: &[u8] = &qs[ib * 8..ib * 8 + 8];
                    let grid1: u32 = Tables::IQ3S_GRID[q[2 * l] as usize | ((h << (8 - 2 * l)) & 256)];
                    let grid2: u32 = Tables::IQ3S_GRID[q[2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)];
                    let sign: u8 = signs[ib * 4 + l];
                    for j in 0..4 {
                        y[o + j] = scale * Self::grid_byte(grid1 as u64, j) * Self::sign(sign, j);
                        y[o + j + 4] = scale * Self::grid_byte(grid2 as u64, j) * Self::sign(sign, j + 4);
                    }
                    o += 8;
                }
            }
        }
    }

    /// ggml's `IQ1S_DELTA` (also `IQ1M_DELTA`).
    const IQ1_DELTA: f32 = 0.125;

    #[inline(always)]
    fn grid_signed(grid: u64, j: usize) -> f32 {
        ((grid >> (8 * j)) & 0xFF) as u8 as i8 as f32
    }

    fn dequantize_iq1_s(b: &[u8], y: &mut [f32]) {
        let d: f32 = Fields::f16(b, 0);
        for ib in 0..8 {
            let qh: u16 = Fields::u16(b, 34 + 2 * ib);
            let dl: f32 = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta: f32 = if qh & 0x8000 != 0 { -Self::IQ1_DELTA } else { Self::IQ1_DELTA };
            for l in 0..4 {
                let index: usize = b[2 + ib * 4 + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid: u64 = Tables::IQ1S_GRID[index];
                for j in 0..8 {
                    y[ib * 32 + l * 8 + j] = dl * (Self::grid_signed(grid, j) + delta);
                }
            }
        }
    }

    fn dequantize_iq1_m(b: &[u8], y: &mut [f32]) {
        let qs: &[u8] = &b[0..32];
        let qh: &[u8] = &b[32..48];
        let sc: [u16; 4] = [Fields::u16(b, 48), Fields::u16(b, 50), Fields::u16(b, 52), Fields::u16(b, 54)];
        let scale: u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d: f32 = f16::from_bits(scale).to_f32();
        for ib in 0..8 {
            let dl1: f32 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) + 1) as f32;
            let dl2: f32 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1) as f32;
            let q: &[u8] = &qs[ib * 4..ib * 4 + 4];
            let h: &[u8] = &qh[ib * 2..ib * 2 + 2];
            let index: [usize; 4] = [
                q[0] as usize | (((h[0] as usize) << 8) & 0x700),
                q[1] as usize | (((h[0] as usize) << 4) & 0x700),
                q[2] as usize | (((h[1] as usize) << 8) & 0x700),
                q[3] as usize | (((h[1] as usize) << 4) & 0x700),
            ];
            let delta = |bit: bool| -> f32 { if bit { -Self::IQ1_DELTA } else { Self::IQ1_DELTA } };
            let deltas: [f32; 4] =
                [delta(h[0] & 0x08 != 0), delta(h[0] & 0x80 != 0), delta(h[1] & 0x08 != 0), delta(h[1] & 0x80 != 0)];
            for l in 0..4 {
                let dl: f32 = if l < 2 { dl1 } else { dl2 };
                let grid: u64 = Tables::IQ1S_GRID[index[l]];
                for j in 0..8 {
                    y[ib * 32 + l * 8 + j] = dl * (Self::grid_signed(grid, j) + deltas[l]);
                }
            }
        }
    }

    fn dequantize_iq4_xs(b: &[u8], y: &mut [f32]) {
        let d: f32 = Fields::f16(b, 0);
        let scales_h: u16 = Fields::u16(b, 2);
        for ib in 0..8 {
            let low: i32 = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32;
            let high: i32 = (((scales_h >> (2 * ib)) & 3) as i32) << 4;
            let dl: f32 = d * ((low | high) - 32) as f32;
            let qs: &[u8] = &b[8 + ib * 16..8 + ib * 16 + 16];
            for j in 0..16 {
                y[ib * 32 + j] = dl * Tables::KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as f32;
                y[ib * 32 + j + 16] = dl * Tables::KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }
    }

    fn dequantize_tq1_0(b: &[u8], y: &mut [f32]) {
        const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
        let d: f32 = Fields::f16(b, 52);
        let trit = |byte: u8, n: usize| -> f32 {
            let q: u8 = byte.wrapping_mul(POW3[n]);
            let x: i16 = ((q as u16 * 3) >> 8) as i16;
            (x - 1) as f32 * d
        };
        let mut o: usize = 0;
        for n in 0..5 {
            for byte in &b[..32] {
                y[o] = trit(*byte, n);
                o += 1;
            }
        }
        for n in 0..5 {
            for m in 0..16 {
                y[o] = trit(b[32 + m], n);
                o += 1;
            }
        }
        for n in 0..4 {
            for j in 0..4 {
                y[o] = trit(b[48 + j], n);
                o += 1;
            }
        }
    }

    /// The largest magnitude in `x`; NaN if one of them is.
    ///
    /// (Compared as integers, in whose order NaN comes after infinity: a
    /// maximum of floats passes over it.)
    fn magnitude(x: &[f32]) -> f32 {
        f32::from_bits(x.iter().fold(0, |most: u32, v: &f32| most.max(v.abs().to_bits())))
    }

    /// Encode `src` into `dst` (whole blocks). Supported: F32, F16, BF16, Q8_0,
    /// Q8_1, Q8_K and Q4_0, each exactly as ggml's reference quantizer.
    ///
    /// The codes have no NaN: a block of values with one gets NaN for its
    /// scale, so that its values are read back as NaN and not as numbers.
    /// (An infinite one makes the scale infinite, which shows as well.)
    pub fn quantize(self, src: &[f32], dst: &mut [u8]) -> Result<(), CodecError> {
        let layout: BlockLayout = self.check(src.len(), dst.len())?;
        let blocks = src.chunks_exact(layout.elements).zip(dst.chunks_exact_mut(layout.bytes));
        match self {
            GGMLType::F32 => blocks.for_each(|(x, out)| out.copy_from_slice(&x[0].to_le_bytes())),
            GGMLType::F16 => blocks.for_each(|(x, out)| out.copy_from_slice(&f16::from_f32(x[0]).to_le_bytes())),
            GGMLType::BF16 => blocks.for_each(|(x, out)| out.copy_from_slice(&bf16::from_f32(x[0]).to_le_bytes())),
            GGMLType::Q8_0 | GGMLType::Q8_1 => {
                let with_sum: bool = self == GGMLType::Q8_1;
                for (x, out) in blocks {
                    let amax: f32 = Self::magnitude(x);
                    let d: f32 = amax / 127.0;
                    let id: f32 = if d != 0.0 { 1.0 / d } else { 0.0 };
                    let start: usize = if with_sum { 4 } else { 2 };
                    let mut sum: i32 = 0;
                    for j in 0..32 {
                        // The reciprocal of a subnormal scale is infinite
                        // (undefined in ggml's C): divide instead, within
                        // the codes' range. (With NaN every code is 0.)
                        let scaled: f32 = if id.is_finite() { x[j] * id } else { (x[j] / d).clamp(-127.0, 127.0) };
                        let q: i32 = scaled.round() as i32;
                        sum += q;
                        out[start + j] = q as i8 as u8;
                    }
                    out[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                    if with_sum {
                        out[2..4].copy_from_slice(&f16::from_f32(sum as f32 * d).to_le_bytes());
                    }
                }
            }
            GGMLType::Q8_K => {
                for (x, out) in blocks {
                    if Self::magnitude(x).is_nan() {
                        out.fill(0);
                        out[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
                        continue;
                    }
                    let (mut max, mut amax): (f32, f32) = (0.0, 0.0);
                    for v in x {
                        if v.abs() > amax {
                            amax = v.abs();
                            max = *v;
                        }
                    }
                    if amax == 0.0 {
                        out.fill(0);
                        continue;
                    }
                    let iscale: f32 = -127.0 / max;
                    for j in 0..256 {
                        out[4 + j] = Scalars::nearest(iscale * x[j]).min(127) as i8 as u8;
                    }
                    for g in 0..16 {
                        let sum: i16 = (0..16).map(|k: usize| out[4 + g * 16 + k] as i8 as i16).sum();
                        out[260 + g * 2..262 + g * 2].copy_from_slice(&sum.to_le_bytes());
                    }
                    out[0..4].copy_from_slice(&(1.0 / iscale).to_le_bytes());
                }
            }
            GGMLType::Q4_0 => {
                for (x, out) in blocks {
                    let (mut max, mut amax): (f32, f32) = (0.0, 0.0);
                    for v in x {
                        if v.abs() > amax {
                            amax = v.abs();
                            max = *v;
                        }
                    }
                    let d: f32 = if Self::magnitude(x).is_nan() { f32::NAN } else { max / -8.0 };
                    let id: f32 = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                    for j in 0..16 {
                        let x0: u8 = ((x[j] * id + 8.5) as i8).min(15) as u8;
                        let x1: u8 = ((x[j + 16] * id + 8.5) as i8).min(15) as u8;
                        out[2 + j] = x0 | (x1 << 4);
                    }
                }
            }
            _ => return Err(CodecError::Unsupported(self)),
        }
        Ok(())
    }
}

#[cfg(test)]
mod packed_tests {
    use super::{Fields, GGMLType, Scalars};

    fn reference(t: GGMLType, b: &[u8], i: usize) -> f32 {
        match t {
            GGMLType::Q4_K | GGMLType::Q5_K => {
                let group = i / 32;
                let (s, m) = Scalars::scale_min_k4(group, &b[4..16]);
                let data = b.len() - 128 + (group / 2) * 32 + i % 32;
                let low = (b[data] >> (4 * (group % 2))) & 15;
                let high = if t == GGMLType::Q5_K { (b[16 + i % 32] >> group) & 1 } else { 0 };
                Fields::f16(b, 0) * s as f32 * (low + high * 16) as f32 - Fields::f16(b, 2) * m as f32
            }
            GGMLType::Q6_K => {
                let low = (b[i / 128 * 64 + i % 64] >> (4 * (i / 64 % 2))) & 15;
                let high = (b[128 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3;
                Fields::f16(b, 208) * b[192 + i / 16] as i8 as f32 * ((low + high * 16) as i32 - 32) as f32
            }
            GGMLType::Q8_0 => Fields::f16(b, 0) * b[2 + i] as i8 as f32,
            _ => unreachable!(),
        }
    }

    #[test]
    fn packed_rows_match_each_code_with_unaligned_input() {
        let mut seed = 0xa018dca7u32;
        for t in [GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::Q8_0] {
            let layout = t.layout();
            let n = 137;
            let mut data = vec![0; n * layout.bytes + 1];
            for v in &mut data {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *v = seed as u8;
            }
            let src = &mut data[1..];
            // Include nonfinite, zero, subnormal and extreme scales.
            for (k, bits) in [0u16, 0x8000, 1, 0xfbff, 0x7bff, 0x7c00, 0xff00].into_iter().enumerate() {
                let start = k * layout.bytes + if t == GGMLType::Q6_K { 208 } else { 0 };
                src[start..start + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let mut dst = vec![-3.0; n * layout.elements + 2];
            t.dequantize(src, &mut dst[1..=n * layout.elements]).unwrap();
            assert_eq!(dst[0], -3.0);
            assert_eq!(dst[dst.len() - 1], -3.0);
            let mut single = vec![0.0; layout.elements];
            for (k, block) in src.chunks_exact(layout.bytes).enumerate() {
                t.dequantize_block(block, &mut single);
                for (i, &v) in single.iter().enumerate() {
                    let expected = reference(t, block, i);
                    for got in [v, dst[1 + k * layout.elements + i]] {
                        assert!(
                            got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan(),
                            "{t:?} block {k} element {i}: {got:?} != {expected:?}"
                        );
                    }
                }
            }
        }
    }
}
