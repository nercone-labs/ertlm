//! Integer dot products: quantized weights against activations quantized to
//! 8 or 16 bits.
//!
//! Weights are not decoded to floats. A weight block is *unpacked* into 8-bit
//! integers `q` with, per group of 16 elements, a scale and an offset (the
//! element is `scale * q - min`). Activations are quantized to blocks of 32
//! integers with an f32 scale. A dot product is then integer
//! multiply-adds per group of 16 and two float operations per group:
//!
//! ```text
//! Σ w·a = Σ_groups a_scale · (w_scale · Σ q·a_q − w_min · Σ a_q)
//! ```
//!
//! The activation quantization uses one scale per 32 values. Q16Vector
//! uses two signed byte planes on AArch64 and signed words on x86-64.
//! A 32-term integer sum fits i32 even at 32 × 128 × 32639.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod pack;
use half::f16;

use crate::dot::CPUFeatures;
use crate::tables::Tables;
use crate::types::GGMLType;

/// Activations quantized for [`IntegerDot`]: `vectors` vectors of
/// `columns` values, each stored as blocks of 32 `i8` with an f32 scale, and
/// the sum of every 16 `i8`.
#[derive(Clone, Debug, Default)]
pub struct Q8Activations {
    columns: usize,
    vectors: usize,
    values: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
    scaled_sums: Vec<f32>,
}

/// One vector of a [`Q8Activations`].
#[derive(Clone, Copy, Debug)]
pub struct Q8Vector<'a> {
    /// Symmetric 8-bit activation codes in -127..=127.
    pub values: &'a [i8],
    /// One per 32 values.
    pub scales: &'a [f32],
    /// One per 16 values.
    pub sums: &'a [i32],
    /// `sums[g] * scales[g / 2]`: the actual sum of each 16 values.
    pub scaled_sums: &'a [f32],
}

/// A weight block unpacked to integers: element `i` is
/// `scales[i / 16] * q[i] - mins[i / 16]`.
#[derive(Clone, Debug)]
pub struct Unpacked {
    pub q: [i8; 256],
    pub scales: [f32; 16],
    pub mins: [f32; 16],
}

/// A whole weight row unpacked to integers, in the form of [`Unpacked`].
#[derive(Clone, Debug, Default)]
pub struct UnpackedRow {
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
    pub mins: Vec<f32>,
    /// Whether every `mins` is 0 (the offset term can be skipped).
    pub symmetric: bool,
    /// Whether every `q` is in 0..=127 (multiplied without sign handling).
    pub unsigned: bool,
    /// `scales` laid out for 32 values at a time: for every 32 values, the
    /// first group's scale four times, then the second's four times. Filled
    /// on x86-64 only, whose AVX2 kernels read it; empty elsewhere.
    pub expanded: Vec<f32>,
}

/// Integer dot products, using the CPU's AVX2 or AArch64 dot-product
/// extension when available.
#[derive(Clone, Copy, Debug)]
pub struct IntegerDot {
    features: CPUFeatures,
    #[cfg(target_arch = "aarch64")]
    dotprod: bool,
}

/// One activation vector with a floating-point scale for every 32 signed
/// 16-bit codes. The symmetric limit makes both signed bytes in
/// `code = 256 * high + low` fit, even when the low byte is negative.
#[derive(Clone, Debug)]
pub struct Q16Vector {
    #[cfg(not(target_arch = "aarch64"))]
    words: Vec<i16>,
    #[cfg(target_arch = "aarch64")]
    high: Vec<i8>,
    #[cfg(target_arch = "aarch64")]
    low: Vec<i8>,
    scales: Vec<f32>,
    scaled_sums: Vec<f32>,
}

impl Q16Vector {
    const LIMIT: f32 = 32639.0;

    /// Quantize a single vector of complete blocks.
    pub fn quantize(x: &[f32]) -> Self {
        assert!(x.len().is_multiple_of(32));
        let mut a = Self {
            #[cfg(not(target_arch = "aarch64"))]
            words: vec![0; x.len()],
            #[cfg(target_arch = "aarch64")]
            high: vec![0; x.len()],
            #[cfg(target_arch = "aarch64")]
            low: vec![0; x.len()],
            scales: vec![0.0; x.len() / 32],
            scaled_sums: vec![0.0; x.len() / 16],
        };
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if pack::Pack::Words(&mut a).try_quantize(x) {
            return a;
        }
        a.quantize_scalar(x);
        a
    }

    fn quantize_scalar(&mut self, x: &[f32]) {
        for (p, block) in x.as_chunks::<32>().0.iter().enumerate() {
            let mut m = [0.0f32; 8];
            let mut nan = [false; 8];
            for part in block.as_chunks::<8>().0 {
                for i in 0..8 {
                    m[i] = m[i].max(part[i].abs());
                    nan[i] |= part[i].is_nan();
                }
            }
            let scale = if nan.contains(&true) { f32::NAN } else { m.into_iter().fold(0.0f32, f32::max) / Self::LIMIT };
            self.scales[p] = scale;
            let inverse = if scale > 0.0 { scale.recip() } else { 0.0 };
            for (j, part) in block.as_chunks::<16>().0.iter().enumerate() {
                let mut codes = [0i16; 16];
                for (q, &v) in codes.iter_mut().zip(part) {
                    let z = if inverse.is_infinite() { v / scale } else { v * inverse };
                    *q = z.round_ties_even().clamp(-Self::LIMIT, Self::LIMIT) as i16;
                }
                let sum: i32 = codes.iter().map(|&q| i32::from(q)).sum();
                self.scaled_sums[2 * p + j] = sum as f32 * scale;
                let at = p * 32 + j * 16;
                #[cfg(not(target_arch = "aarch64"))]
                self.words[at..at + 16].copy_from_slice(&codes);
                #[cfg(target_arch = "aarch64")]
                for (i, &q) in codes.iter().enumerate() {
                    self.high[at + i] = ((q + 128) >> 8) as i8;
                    self.low[at + i] = q as i8;
                }
            }
        }
    }

    fn value(&self, i: usize) -> i32 {
        #[cfg(target_arch = "aarch64")]
        {
            i32::from(self.high[i]) * 256 + i32::from(self.low[i])
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            i32::from(self.words[i])
        }
    }
}

/// Scales and group sums are shared between both kernels. Unused code
/// slices are empty and skipped at compile time.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct PackedVector<'a> {
    values: &'a [i8],
    #[cfg(target_arch = "aarch64")]
    low: &'a [i8],
    #[cfg(target_arch = "x86_64")]
    words: &'a [i16],
    scales: &'a [f32],
    scaled_sums: &'a [f32],
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl<'a> From<&Q8Vector<'a>> for PackedVector<'a> {
    fn from(a: &Q8Vector<'a>) -> Self {
        Self {
            values: a.values,
            #[cfg(target_arch = "aarch64")]
            low: &[],
            #[cfg(target_arch = "x86_64")]
            words: &[],
            scales: a.scales,
            scaled_sums: a.scaled_sums,
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl<'a> From<&'a Q16Vector> for PackedVector<'a> {
    fn from(a: &'a Q16Vector) -> Self {
        Self {
            #[cfg(target_arch = "aarch64")]
            values: &a.high,
            #[cfg(target_arch = "aarch64")]
            low: &a.low,
            #[cfg(target_arch = "x86_64")]
            values: &[],
            #[cfg(target_arch = "x86_64")]
            words: &a.words,
            scales: &a.scales,
            scaled_sums: &a.scaled_sums,
        }
    }
}

impl Q8Activations {
    /// The granularity of activation scales.
    pub const BLOCK: usize = 32;
    /// The granularity of weight scales and activation sums.
    pub const GROUP: usize = 16;

    /// Quantize `x`, which holds `x.len() / columns` vectors of `columns`
    /// values; `columns` must be a multiple of 32.
    pub fn quantize(x: &[f32], columns: usize) -> Q8Activations {
        let mut a: Q8Activations = Q8Activations::default();
        a.quantize_into(x, columns);
        a
    }

    /// As [`Q8Activations::quantize`], reusing this value's buffers.
    pub fn quantize_into(&mut self, x: &[f32], columns: usize) {
        assert!(columns > 0 && columns.is_multiple_of(Q8Activations::BLOCK), "columns must be a multiple of 32");
        assert!(x.len().is_multiple_of(columns));
        self.columns = columns;
        self.vectors = x.len() / columns;
        self.values.resize(x.len(), 0);
        self.scales.resize(x.len() / Q8Activations::BLOCK, 0.0);
        self.sums.resize(x.len() / Q8Activations::GROUP, 0);
        self.scaled_sums.resize(x.len() / Q8Activations::GROUP, 0.0);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if pack::Pack::Bytes(self).try_quantize(x) {
            return;
        }
        self.quantize_blocks(x);
    }

    /// The codes, scales and sums of every block of `x`, into buffers of
    /// the right sizes.
    #[inline(always)]
    fn quantize_blocks(&mut self, x: &[f32]) {
        for (b, block) in x.as_chunks::<{ Q8Activations::BLOCK }>().0.iter().enumerate() {
            // The largest magnitude, in eight lanes: one running maximum
            // would chain 32 dependent operations.
            let mut lanes: [f32; 8] = [0.0; 8];
            let mut unordered: [bool; 8] = [false; 8];
            for part in block.as_chunks::<8>().0 {
                for ((lane, nan), v) in lanes.iter_mut().zip(&mut unordered).zip(part) {
                    *lane = lane.max(v.abs());
                    *nan |= v.is_nan();
                }
            }
            let amax: f32 = lanes.iter().fold(0.0f32, |m, v| m.max(*v));
            // A NaN makes the block's scale NaN, and with it every product
            // that reads the block, as it would with f32 activations: an 8-bit
            // code cannot hold it, and code 0 would hide it. (An infinite
            // value already does: its scale is infinite and its codes are 0.)
            let scale: f32 = if unordered.contains(&true) { f32::NAN } else { amax / 127.0 };
            let inverse: f32 = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            self.scales[b] = scale;
            let out: &mut [i8] = &mut self.values[b * 32..b * 32 + 32];
            if inverse.is_infinite() {
                // A nonzero subnormal scale can overflow its reciprocal.
                // Divide directly and maintain the symmetric [-127, 127] range.
                for (o, v) in out.iter_mut().zip(block) {
                    *o = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            } else {
                for (o, v) in out.iter_mut().zip(block) {
                    *o = (v * inverse).round_ties_even() as i8;
                }
            }
            for half in 0..2 {
                let sum: i32 = out[half * 16..half * 16 + 16].iter().map(|q| *q as i32).sum();
                self.sums[b * 2 + half] = sum;
                self.scaled_sums[b * 2 + half] = sum as f32 * scale;
            }
        }
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn vectors(&self) -> usize {
        self.vectors
    }

    pub fn vector(&self, t: usize) -> Q8Vector<'_> {
        let c: usize = self.columns;
        Q8Vector {
            values: &self.values[t * c..(t + 1) * c],
            scales: &self.scales[t * c / 32..(t + 1) * c / 32],
            sums: &self.sums[t * c / 16..(t + 1) * c / 16],
            scaled_sums: &self.scaled_sums[t * c / 16..(t + 1) * c / 16],
        }
    }
}

/// Where [`GGMLType::unpack_into`] writes.
struct UnpackTarget<'a> {
    q: &'a mut [i8],
    scales: &'a mut [f32],
    mins: &'a mut [f32],
}

impl Default for Unpacked {
    fn default() -> Unpacked {
        Unpacked { q: [0; 256], scales: [0.0; 16], mins: [0.0; 16] }
    }
}

impl GGMLType {
    /// Whether [`GGMLType::unpack`] (and so [`IntegerDot`]) handles this type.
    pub fn has_integer_dot(self) -> bool {
        matches!(
            self,
            GGMLType::Q4_0
                | GGMLType::Q4_1
                | GGMLType::Q5_0
                | GGMLType::Q5_1
                | GGMLType::Q8_0
                | GGMLType::IQ4_NL
                | GGMLType::Q2_K
                | GGMLType::Q3_K
                | GGMLType::Q4_K
                | GGMLType::Q5_K
                | GGMLType::Q6_K
                | GGMLType::IQ4_XS
        )
    }

    /// Whether [`GGMLType::unpack`] gives values in 0..=127 for this type.
    pub fn unpacks_unsigned(self) -> bool {
        self.has_integer_dot() && !matches!(self, GGMLType::Q8_0 | GGMLType::IQ4_NL | GGMLType::IQ4_XS)
    }

    /// Unpack one block into `u` (its first `layout().elements` values and
    /// their groups). Returns `false`, touching nothing, for a type without
    /// an integer form.
    #[inline(always)]
    pub fn unpack(self, b: &[u8], u: &mut Unpacked) -> bool {
        self.unpack_into(b, &mut u.q, &mut u.scales, &mut u.mins)
    }

    /// As [`GGMLType::unpack`], into slices of one block's size
    /// (`elements` values, `elements / 16` scales and minimums).
    #[inline(always)]
    pub fn unpack_into(self, b: &[u8], q: &mut [i8], scales: &mut [f32], mins: &mut [f32]) -> bool {
        let u = UnpackTarget { q, scales, mins };
        self.unpack_target(b, u)
    }

    /// The block's integers, scales and minimums. Every loop runs over
    /// fixed-size arrays so that the compiler vectorizes it.
    #[inline(always)]
    fn unpack_target(self, b: &[u8], u: UnpackTarget<'_>) -> bool {
        let half = |at: usize| -> f32 { f16::from_le_bytes([b[at], b[at + 1]]).to_f32() };
        match self {
            GGMLType::Q8_0 => {
                let src: &[u8; 32] = b[2..34].try_into().unwrap();
                let q: &mut [i8; 32] = (&mut u.q[..32]).try_into().unwrap();
                for j in 0..32 {
                    q[j] = src[j] as i8;
                }
                u.scales[..2].fill(half(0));
                u.mins[..2].fill(0.0);
            }
            GGMLType::Q4_0 | GGMLType::Q4_1 => {
                let (d, min, start) =
                    if self == GGMLType::Q4_0 { (half(0), 8.0 * half(0), 2) } else { (half(0), -half(2), 4) };
                let qs: &[u8; 16] = b[start..start + 16].try_into().unwrap();
                let q: &mut [i8; 32] = (&mut u.q[..32]).try_into().unwrap();
                for j in 0..16 {
                    q[j] = (qs[j] & 0x0F) as i8;
                }
                for j in 0..16 {
                    q[j + 16] = (qs[j] >> 4) as i8;
                }
                u.scales[..2].fill(d);
                u.mins[..2].fill(min);
            }
            GGMLType::Q5_0 | GGMLType::Q5_1 => {
                let (d, min, h, start) =
                    if self == GGMLType::Q5_0 { (half(0), 16.0 * half(0), 2, 6) } else { (half(0), -half(2), 4, 8) };
                let qh: u32 = u32::from_le_bytes([b[h], b[h + 1], b[h + 2], b[h + 3]]);
                let qs: &[u8; 16] = b[start..start + 16].try_into().unwrap();
                let q: &mut [i8; 32] = (&mut u.q[..32]).try_into().unwrap();
                for j in 0..16 {
                    let h0: u8 = (((qh >> j) << 4) & 0x10) as u8;
                    let h1: u8 = ((qh >> (j + 12)) & 0x10) as u8;
                    q[j] = ((qs[j] & 0x0F) | h0) as i8;
                    q[j + 16] = ((qs[j] >> 4) | h1) as i8;
                }
                u.scales[..2].fill(d);
                u.mins[..2].fill(min);
            }
            GGMLType::IQ4_NL => {
                let qs: &[u8; 16] = b[2..18].try_into().unwrap();
                let q: &mut [i8; 32] = (&mut u.q[..32]).try_into().unwrap();
                for j in 0..16 {
                    q[j] = Tables::KVALUES_IQ4NL[(qs[j] & 0xF) as usize];
                    q[j + 16] = Tables::KVALUES_IQ4NL[(qs[j] >> 4) as usize];
                }
                u.scales[..2].fill(half(0));
                u.mins[..2].fill(0.0);
            }
            GGMLType::IQ4_XS => GGMLType::unpack_iq4_xs(b, u),
            GGMLType::Q4_K => GGMLType::unpack_q4_k(b, u.q, u.scales, u.mins),
            GGMLType::Q5_K => GGMLType::unpack_q5_k(b, u),
            GGMLType::Q6_K => GGMLType::unpack_q6_k(b, u),
            GGMLType::Q3_K => GGMLType::unpack_q3_k(b, u),
            GGMLType::Q2_K => GGMLType::unpack_q2_k(b, u),
            _ => return false,
        }
        true
    }

    /// A whole row of Q8_0 as [`GGMLType::unpack_into`] gives its blocks:
    /// `q`, two scales and two minimums (zero) for each. The scales of a
    /// stretch of blocks are widened together.
    #[inline(never)]
    fn unpack_q8_0_row(row: &[u8], q: &mut [i8], scales: &mut [f32], mins: &mut [f32]) {
        use half::slice::HalfFloatSliceExt;
        const TILE: usize = 64;
        let blocks: &[[u8; 34]] = row.as_chunks::<34>().0;
        for ((blocks, q), scales) in blocks.chunks(TILE).zip(q.chunks_mut(32 * TILE)).zip(scales.chunks_mut(2 * TILE)) {
            let mut halves: [f16; TILE] = [f16::ZERO; TILE];
            let mut wide: [f32; TILE] = [0.0; TILE];
            for ((block, q), half) in blocks.iter().zip(q.as_chunks_mut::<32>().0).zip(&mut halves) {
                *half = f16::from_le_bytes([block[0], block[1]]);
                let values: &[u8; 32] = block[2..].try_into().unwrap();
                for (q, value) in q.iter_mut().zip(values) {
                    *q = *value as i8;
                }
            }
            halves[..blocks.len()].convert_to_f32_slice(&mut wide[..blocks.len()]);
            for (scales, d) in scales.as_chunks_mut::<2>().0.iter_mut().zip(&wide) {
                *scales = [*d; 2];
            }
        }
        mins.fill(0.0);
    }

    /// A whole row of Q4_0 or Q4_1, as [`GGMLType::unpack_q8_0_row`].
    #[inline(never)]
    fn unpack_q4_row(t: GGMLType, row: &[u8], q: &mut [i8], scales: &mut [f32], mins: &mut [f32]) {
        use half::slice::HalfFloatSliceExt;
        const TILE: usize = 64;
        // Q4_0: a scale and 16 bytes, values offset by 8. Q4_1: a scale, a minimum and 16 bytes.
        let (bytes, offset): (usize, bool) = if t == GGMLType::Q4_0 { (18, true) } else { (20, false) };
        let tiles = row.chunks(bytes * TILE).zip(q.chunks_mut(32 * TILE));
        for ((blocks, q), (scales, mins)) in tiles.zip(scales.chunks_mut(2 * TILE).zip(mins.chunks_mut(2 * TILE))) {
            let count: usize = blocks.len() / bytes;
            let mut halves: [f16; 2 * TILE] = [f16::ZERO; 2 * TILE];
            let mut wide: [f32; 2 * TILE] = [0.0; 2 * TILE];
            for (i, (block, q)) in blocks.chunks_exact(bytes).zip(q.as_chunks_mut::<32>().0).enumerate() {
                halves[i] = f16::from_le_bytes([block[0], block[1]]);
                if !offset {
                    halves[TILE + i] = f16::from_le_bytes([block[2], block[3]]);
                }
                let packed: &[u8; 16] = block[bytes - 16..].try_into().unwrap();
                let (low, high) = q.split_at_mut(16);
                for ((low, high), byte) in low.iter_mut().zip(high).zip(packed) {
                    *low = (byte & 0x0F) as i8;
                    *high = (byte >> 4) as i8;
                }
            }
            halves[..count].convert_to_f32_slice(&mut wide[..count]);
            if !offset {
                halves[TILE..TILE + count].convert_to_f32_slice(&mut wide[TILE..TILE + count]);
            }
            let pairs = scales.as_chunks_mut::<2>().0.iter_mut().zip(mins.as_chunks_mut::<2>().0);
            for (i, (scales, mins)) in pairs.take(count).enumerate() {
                *scales = [wide[i]; 2];
                *mins = [if offset { 8.0 * wide[i] } else { -wide[TILE + i] }; 2];
            }
        }
    }

    // The 256-element types are unpacked by functions of their own, not
    // inlined into the dispatch: inlined into one large function, their loops
    // were not vectorized (measured 4 ns against 120 ns per Q4_K block).
    #[inline(never)]
    fn unpack_q4_k(b: &[u8], q: &mut [i8], scales: &mut [f32], mins: &mut [f32]) {
        let b: &[u8; 144] = b[..144].try_into().unwrap();
        let q: &mut [i8; 256] = (&mut q[..256]).try_into().unwrap();
        // One chunk of 32 bytes gives 32 low then 32 high values.
        for chunk in 0..4 {
            let (low, high) = q[chunk * 64..chunk * 64 + 64].split_at_mut(32);
            GGMLType::split_nibbles(&b[16 + chunk * 32..48 + chunk * 32], low, high);
        }
        let d: f32 = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin: f32 = f16::from_le_bytes([b[2], b[3]]).to_f32();
        GGMLType::k_scales(b, d, dmin, scales, mins);
    }

    #[inline(never)]
    fn unpack_iq4_xs(b: &[u8], u: UnpackTarget<'_>) {
        let half = |at: usize| -> f32 { f16::from_le_bytes([b[at], b[at + 1]]).to_f32() };
        let d: f32 = half(0);
        let scales_h: u16 = u16::from_le_bytes([b[2], b[3]]);
        let qs: &[u8; 128] = b[8..136].try_into().unwrap();
        let q: &mut [i8; 256] = (&mut u.q[..256]).try_into().unwrap();
        for ib in 0..8 {
            for j in 0..16 {
                q[ib * 32 + j] = Tables::KVALUES_IQ4NL[(qs[ib * 16 + j] & 0xF) as usize];
                q[ib * 32 + j + 16] = Tables::KVALUES_IQ4NL[(qs[ib * 16 + j] >> 4) as usize];
            }
            let low: i32 = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32;
            let high: i32 = (((scales_h >> (2 * ib)) & 3) as i32) << 4;
            let dl: f32 = d * ((low | high) - 32) as f32;
            u.scales[ib * 2] = dl;
            u.scales[ib * 2 + 1] = dl;
        }
        u.mins[..16].fill(0.0);
    }

    #[inline(never)]
    fn unpack_q5_k(b: &[u8], u: UnpackTarget<'_>) {
        let half = |at: usize| -> f32 { f16::from_le_bytes([b[at], b[at + 1]]).to_f32() };
        let qh: &[u8; 32] = b[16..48].try_into().unwrap();
        let qs: &[u8; 128] = b[48..176].try_into().unwrap();
        let q: &mut [i8; 256] = (&mut u.q[..256]).try_into().unwrap();
        for chunk in 0..4 {
            for l in 0..32 {
                let low: u8 = (qs[chunk * 32 + l] & 0xF) | (((qh[l] >> (2 * chunk)) & 1) << 4);
                let high: u8 = (qs[chunk * 32 + l] >> 4) | (((qh[l] >> (2 * chunk + 1)) & 1) << 4);
                q[chunk * 64 + l] = low as i8;
                q[chunk * 64 + 32 + l] = high as i8;
            }
        }
        GGMLType::k_scales(b, half(0), half(2), u.scales, u.mins);
    }

    #[inline(never)]
    fn unpack_q6_k(b: &[u8], u: UnpackTarget<'_>) {
        let half = |at: usize| -> f32 { f16::from_le_bytes([b[at], b[at + 1]]).to_f32() };
        let d: f32 = half(208);
        let q: &mut [i8; 256] = (&mut u.q[..256]).try_into().unwrap();
        for n in 0..2 {
            let ql: &[u8; 64] = b[n * 64..n * 64 + 64].try_into().unwrap();
            let qh: &[u8; 32] = b[128 + n * 32..160 + n * 32].try_into().unwrap();
            for l in 0..32 {
                q[n * 128 + l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8;
                q[n * 128 + l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8;
                q[n * 128 + l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8;
                q[n * 128 + l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8;
            }
        }
        // Group g (16 values in order) has scale g. The values are kept
        // unsigned (0..63); the stored offset of 32 becomes the minimum.
        for g in 0..16 {
            u.scales[g] = d * b[192 + g] as i8 as f32;
            u.mins[g] = 32.0 * u.scales[g];
        }
    }

    #[inline(never)]
    fn unpack_q3_k(b: &[u8], u: UnpackTarget<'_>) {
        let half = |at: usize| -> f32 { f16::from_le_bytes([b[at], b[at + 1]]).to_f32() };
        const KMASK1: u32 = 0x0303_0303;
        const KMASK2: u32 = 0x0f0f_0f0f;
        let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        let d: f32 = half(108);
        let mut aux: [u32; 4] = [word(96), word(100), word(104), 0];
        let tmp: u32 = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        for (i, w) in aux.iter().enumerate() {
            for (k, byte) in w.to_le_bytes().iter().enumerate() {
                u.scales[i * 4 + k] = d * (*byte as i8 as i32 - 32) as f32;
            }
        }
        let hm: &[u8; 32] = b[0..32].try_into().unwrap();
        let q: &mut [i8; 256] = (&mut u.q[..256]).try_into().unwrap();
        for n in 0..2 {
            let qs: &[u8; 32] = b[32 + n * 32..64 + n * 32].try_into().unwrap();
            for step in 0..4 {
                let bit: usize = n * 4 + step;
                for i in 0..32 {
                    let low: i8 = ((qs[i] >> (2 * step)) & 3) as i8;
                    // Unsigned (0..7): the value is low - 4 when its high bit is clear.
                    q[n * 128 + step * 32 + i] = low + ((((hm[i] >> bit) & 1) as i8) << 2);
                }
            }
        }
        for g in 0..16 {
            u.mins[g] = 4.0 * u.scales[g];
        }
    }

    #[inline(never)]
    fn unpack_q2_k(b: &[u8], u: UnpackTarget<'_>) {
        let half = |at: usize| -> f32 { f16::from_le_bytes([b[at], b[at + 1]]).to_f32() };
        let d: f32 = half(80);
        let dmin: f32 = half(82);
        for g in 0..16 {
            u.scales[g] = d * (b[g] & 0xF) as f32;
            u.mins[g] = dmin * (b[g] >> 4) as f32;
        }
        let q: &mut [i8; 256] = (&mut u.q[..256]).try_into().unwrap();
        for n in 0..2 {
            let qs: &[u8; 32] = b[16 + n * 32..48 + n * 32].try_into().unwrap();
            for step in 0..4 {
                for i in 0..32 {
                    q[n * 128 + step * 32 + i] = ((qs[i] >> (2 * step)) & 3) as i8;
                }
            }
        }
    }

    /// `low[i] = src[i] & 15`, `high[i] = src[i] >> 4` for 32 bytes.
    #[inline(always)]
    fn split_nibbles(src: &[u8], low: &mut [i8], high: &mut [i8]) {
        let src: &[u8; 32] = src.try_into().unwrap();
        let low: &mut [i8; 32] = low.try_into().unwrap();
        let high: &mut [i8; 32] = high.try_into().unwrap();
        for i in 0..32 {
            low[i] = (src[i] & 0xF) as i8;
        }
        for i in 0..32 {
            high[i] = (src[i] >> 4) as i8;
        }
    }

    /// The scales and minimums of a Q4_K / Q5_K block (two groups of 16 per
    /// 6-bit sub-block scale).
    #[inline(always)]
    fn k_scales(b: &[u8], d: f32, dmin: f32, scales: &mut [f32], mins: &mut [f32]) {
        let packed: &[u8] = &b[4..16];
        for sub in 0..8 {
            let (sc, m) = crate::codecs::Scalars::scale_min_k4(sub, packed);
            scales[sub * 2] = d * sc as f32;
            scales[sub * 2 + 1] = d * sc as f32;
            mins[sub * 2] = dmin * m as f32;
            mins[sub * 2 + 1] = dmin * m as f32;
        }
    }
}

impl Default for IntegerDot {
    fn default() -> IntegerDot {
        IntegerDot::new(CPUFeatures::detect())
    }
}

impl IntegerDot {
    pub fn new(features: CPUFeatures) -> IntegerDot {
        IntegerDot {
            features: CPUFeatures { avx2_fma: features.avx2_fma && CPUFeatures::detect().avx2_fma },
            #[cfg(target_arch = "aarch64")]
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
        }
    }

    pub fn features(&self) -> CPUFeatures {
        self.features
    }

    fn check(t: GGMLType, row: &[u8], columns: usize) {
        assert!(t.has_integer_dot(), "{} has no integer dot product", t.name());
        let layout = t.layout();
        assert!(
            columns.is_multiple_of(layout.elements) && row.len() == columns / layout.elements * layout.bytes,
            "row size"
        );
    }

    /// Unpack a whole row of type `t` into `out` (its buffers are reused).
    pub fn unpack_row(&self, t: GGMLType, row: &[u8], out: &mut UnpackedRow) {
        assert!(t.has_integer_dot(), "{} has no integer dot product", t.name());
        assert!(row.len().is_multiple_of(t.layout().bytes), "row size");
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma {
            // SAFETY: the CPU was checked for AVX2 and FMA.
            return unsafe { IntegerDot::unpack_row_avx2(t, row, out) };
        }
        IntegerDot::unpack_row_body(t, row, out)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn unpack_row_avx2(t: GGMLType, row: &[u8], out: &mut UnpackedRow) {
        IntegerDot::unpack_row_body(t, row, out)
    }

    #[inline(always)]
    fn unpack_row_body(t: GGMLType, row: &[u8], out: &mut UnpackedRow) {
        let layout = t.layout();
        let elements: usize = row.len() / layout.bytes * layout.elements;
        let groups: usize = layout.elements / 16;
        out.q.resize(elements, 0);
        out.scales.resize(elements / 16, 0.0);
        out.mins.resize(elements / 16, 0.0);
        match t {
            // Rows of the common types of small blocks have loops of their
            // own: a row has 8 of them for each block of 256, and block by
            // block through the dispatch below they took 200 to 400 ns per
            // 1024 values against the 40 ns of a row of Q4_K.
            GGMLType::Q8_0 => GGMLType::unpack_q8_0_row(row, &mut out.q, &mut out.scales, &mut out.mins),
            GGMLType::Q4_0 | GGMLType::Q4_1 => {
                GGMLType::unpack_q4_row(t, row, &mut out.q, &mut out.scales, &mut out.mins);
            }
            _ => {
                let q = out.q.chunks_exact_mut(layout.elements);
                let scales = out.scales.chunks_exact_mut(groups);
                let mins = out.mins.chunks_exact_mut(groups);
                for (((block, q), scales), mins) in row.chunks_exact(layout.bytes).zip(q).zip(scales).zip(mins) {
                    t.unpack_into(block, q, scales, mins);
                }
            }
        }
        out.symmetric = out.mins.iter().all(|m| *m == 0.0);
        out.unsigned = t.unpacks_unsigned();
        #[cfg(target_arch = "x86_64")]
        {
            out.expanded.resize(out.scales.len() * 4, 0.0);
            for (x, s) in out.expanded.as_chunks_mut::<4>().0.iter_mut().zip(&out.scales) {
                x.fill(*s);
            }
        }
    }

    /// Panics unless every part of `w` and `a` has the length the
    /// SIMD loops read (their fields are public, so they may be built by hand).
    fn check_parts(w: &UnpackedRow, a: &Q8Vector<'_>) {
        let n: usize = w.q.len();
        assert!(n.is_multiple_of(32) && a.values.len() == n, "row and vector sizes");
        assert!(w.scales.len() == n / 16 && w.mins.len() == n / 16, "row parts");
        #[cfg(target_arch = "x86_64")]
        assert!(w.expanded.len() == n / 4, "row parts");
        assert!(a.scales.len() >= n / 32 && a.sums.len() >= n / 16 && a.scaled_sums.len() >= n / 16, "vector parts");
    }

    /// `w · a` for an unpacked row.
    pub fn dot(&self, w: &UnpackedRow, a: &Q8Vector<'_>) -> f32 {
        IntegerDot::check_parts(w, a);
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma {
            // SAFETY: the CPU was checked for AVX2 and FMA, and the sizes agree.
            return unsafe { IntegerDot::dot_avx2(w, a) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.dotprod {
            // SAFETY: dotprod is available, and the row and vector were checked.
            return unsafe { IntegerDot::dot_neon::<1>([w], a)[0] };
        }
        IntegerDot::dot_portable(w, a)
    }

    /// `[w[0] · a, …, w[3] · a]`: four rows against one vector, reading the
    /// vector once (for products over many vectors, where reading the
    /// activations is the bottleneck).
    pub fn dot4(&self, w: [&UnpackedRow; 4], a: &Q8Vector<'_>) -> [f32; 4] {
        for row in w {
            IntegerDot::check_parts(row, a);
        }
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma {
            // SAFETY: the CPU was checked for AVX2 and FMA, and the sizes agree.
            return unsafe { IntegerDot::dot4_avx2_rows::<4>(w, a) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.dotprod {
            // SAFETY: dotprod is available, and each row was checked.
            return unsafe { IntegerDot::dot_neon(w, a) };
        }
        w.map(|row| IntegerDot::dot_portable(row, a))
    }

    /// Four rows against two vectors, reusing both weights and activations.
    pub fn dot4_pair(&self, w: [&UnpackedRow; 4], a: [&Q8Vector<'_>; 2]) -> [[f32; 4]; 2] {
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma {
            for vector in a {
                for row in w {
                    Self::check_parts(row, vector);
                }
            }
            // SAFETY: both vectors and every unpacked row agree; AVX2/FMA
            // are checked at construction. Keep the same lane order as dot4.
            return unsafe { Self::dot4_pair_avx2(w, a) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.dotprod {
            for v in a {
                for row in w {
                    Self::check_parts(row, v);
                }
            }
            // SAFETY: dotprod is available and every row and vector was checked.
            return unsafe { Self::dot4_pair_neon(w, a) };
        }
        a.map(|v| self.dot4(w, v))
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot4_pair_neon(w: [&UnpackedRow; 4], a: [&Q8Vector<'_>; 2]) -> [[f32; 4]; 2] {
        use std::arch::aarch64::*;
        let mut low = [[vdupq_n_f32(0.0); 4]; 2];
        let mut high = low;
        // SAFETY: all row parts and both activation vectors were checked.
        unsafe {
            for p in 0..a[0].values.len() / 32 {
                let av0 = a.map(|a| vld1q_s8(a.values.as_ptr().add(p * 32)));
                let av1 = a.map(|a| vld1q_s8(a.values.as_ptr().add(p * 32 + 16)));
                let d = a.map(|a| *a.scales.get_unchecked(p));
                for r in 0..4 {
                    let q = w[r].q.as_ptr().add(p * 32);
                    let q0 = vld1q_s8(q);
                    let q1 = vld1q_s8(q.add(16));
                    let d0 = *w[r].scales.get_unchecked(p * 2);
                    let d1 = *w[r].scales.get_unchecked(p * 2 + 1);
                    for t in 0..2 {
                        low[t][r] = vfmaq_n_f32(low[t][r], vcvtq_f32_s32(Self::sdot(q0, av0[t])), d0 * d[t]);
                        high[t][r] = vfmaq_n_f32(high[t][r], vcvtq_f32_s32(Self::sdot(q1, av1[t])), d1 * d[t]);
                    }
                }
            }
        }
        std::array::from_fn(|t| {
            std::array::from_fn(|r| vaddvq_f32(vaddq_f32(low[t][r], high[t][r])) - Self::offsets(w[r], a[t]))
        })
    }

    // SDOT is available in Rust's intrinsics from 1.98. Use the architectural
    // instruction on 1.95 as well, without raising the minimum Rust version.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn sdot(
        a: std::arch::aarch64::int8x16_t,
        b: std::arch::aarch64::int8x16_t,
    ) -> std::arch::aarch64::int32x4_t {
        use std::arch::aarch64::*;
        // SAFETY: the caller has checked for dotprod.
        unsafe { Self::sdot_add(vdupq_n_s32(0), a, b) }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn sdot_add(
        mut sum: std::arch::aarch64::int32x4_t,
        a: std::arch::aarch64::int8x16_t,
        b: std::arch::aarch64::int8x16_t,
    ) -> std::arch::aarch64::int32x4_t {
        // SAFETY: the target feature enables SDOT; only these registers are used.
        unsafe {
            std::arch::asm!("sdot {sum:v}.4s, {a:v}.16b, {b:v}.16b",
                sum = inout(vreg) sum, a = in(vreg) a, b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags));
        }
        sum
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_neon<const ROWS: usize>(w: [&UnpackedRow; ROWS], a: &Q8Vector<'_>) -> [f32; ROWS] {
        use std::arch::aarch64::*;
        let mut low: [float32x4_t; ROWS] = [vdupq_n_f32(0.0); ROWS];
        let mut high: [float32x4_t; ROWS] = [vdupq_n_f32(0.0); ROWS];
        // SAFETY: all row parts and activation parts have been checked.
        unsafe {
            for p in 0..a.values.len() / 32 {
                let a0 = vld1q_s8(a.values.as_ptr().add(p * 32));
                let a1 = vld1q_s8(a.values.as_ptr().add(p * 32 + 16));
                let d: f32 = *a.scales.get_unchecked(p);
                for r in 0..ROWS {
                    let q = w[r].q.as_ptr().add(p * 32);
                    let s0 = vcvtq_f32_s32(Self::sdot(vld1q_s8(q), a0));
                    let s1 = vcvtq_f32_s32(Self::sdot(vld1q_s8(q.add(16)), a1));
                    low[r] = vfmaq_n_f32(low[r], s0, d * *w[r].scales.get_unchecked(p * 2));
                    high[r] = vfmaq_n_f32(high[r], s1, d * *w[r].scales.get_unchecked(p * 2 + 1));
                }
            }
        }
        std::array::from_fn(|r| vaddvq_f32(vaddq_f32(low[r], high[r])) - Self::offsets(w[r], a))
    }

    /// Product of a packed row and one high-precision activation vector.
    /// Like `row_with_scratch`, supports all integer weight types.
    pub fn row_q16(&self, t: GGMLType, row: &[u8], a: &Q16Vector, scratch: &mut UnpackedRow) -> f32 {
        self.short_q16(t, row, [a], scratch)[0]
    }

    /// Apply one packed weight row to one through four Q16 inputs.
    /// Every vector must have the same width as the row.
    pub fn short_q16<const N: usize>(
        &self,
        t: GGMLType,
        row: &[u8],
        vectors: [&Q16Vector; N],
        scratch: &mut UnpackedRow,
    ) -> [f32; N] {
        assert!((1..=4).contains(&N), "a Q16 window has one to four vectors");
        let columns = vectors[0].scales.len() * 32;
        assert!(vectors.iter().all(|a| a.scales.len() * 32 == columns), "different Q16 input widths");
        Self::check(t, row, columns);
        #[cfg(target_arch = "aarch64")]
        if self.dotprod {
            // SAFETY: only quantize() constructs a Q16Vector. It stores
            // two bytes per code, one scale per 32 and one sum per 16.
            // The checked row contains the corresponding whole blocks.
            unsafe {
                match t {
                    GGMLType::Q4_K => return Self::dot_k_neon::<144, true, N>(row, vectors.map(PackedVector::from)),
                    GGMLType::Q5_K => return Self::dot_k_neon::<176, true, N>(row, vectors.map(PackedVector::from)),
                    GGMLType::Q6_K => return Self::dot_q6_k_neon::<true, N>(row, vectors.map(PackedVector::from)),
                    GGMLType::Q8_0
                        if columns.is_multiple_of(128) && std::arch::is_aarch64_feature_detected!("fp16") =>
                    {
                        return Self::dot_q8_neon::<true, N>(row, vectors.map(PackedVector::from));
                    }
                    _ => {}
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma {
            // SAFETY: AVX2, FMA and F16C are available. Each checked
            // row has as many weights as the private word array.
            unsafe {
                match t {
                    GGMLType::Q4_K => return Self::dot_k_avx2::<144, true, N>(row, vectors.map(PackedVector::from)),
                    GGMLType::Q5_K => return Self::dot_k_avx2::<176, true, N>(row, vectors.map(PackedVector::from)),
                    GGMLType::Q6_K => return Self::dot_q6_k_avx2::<true, N>(row, vectors.map(PackedVector::from)),
                    GGMLType::Q8_0 => return vectors.map(|a| Self::dot_q8_0_avx2::<true>(row, a.into())),
                    _ => {}
                }
            }
        }
        self.unpack_row(t, row, scratch);
        vectors.map(|a| {
            let mut sum = 0f32;
            for (g, w) in scratch.q.as_chunks::<16>().0.iter().enumerate() {
                let mut dot = 0;
                for (j, &q) in w.iter().enumerate() {
                    let code = i32::from(q);
                    dot += code * a.value(g * 16 + j);
                }
                sum += (dot as f32) * (scratch.scales[g] * a.scales[g / 2]) - scratch.mins[g] * a.scaled_sums[g];
            }
            sum
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn word_dot(w: std::arch::x86_64::__m256i, x: *const i16) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        // SAFETY: x points to two complete groups of 16 words. Place the
        // 8 partial sums of each group in its own half, as for byte dots.
        unsafe {
            let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
            let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
            let a = _mm256_madd_epi16(lo, _mm256_loadu_si256(x.cast()));
            let b = _mm256_madd_epi16(hi, _mm256_loadu_si256(x.add(16).cast()));
            _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31))
        }
    }

    /// Direct product of a packed row with one vector, using scratch only
    /// for types that do not have a direct kernel on this CPU.
    pub fn row_with_scratch(&self, t: GGMLType, row: &[u8], a: &Q8Vector<'_>, w: &mut UnpackedRow) -> f32 {
        if t == GGMLType::Q8_0 {
            return self.dot_q8_0(row, a);
        }
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma && IntegerDot::has_packed_avx2(t) {
            Self::check(t, row, a.values.len());
            assert!(a.scales.len() >= a.values.len() / 32 && a.scaled_sums.len() >= a.values.len() / 16);
            // SAFETY: AVX2, FMA and F16C are available and all read slices were checked.
            return unsafe { Self::dot_packed_avx2(t, row, a) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.dotprod && matches!(t, GGMLType::Q4_0 | GGMLType::Q4_1 | GGMLType::IQ4_NL) {
            Self::check(t, row, a.values.len());
            assert!(a.scales.len() >= a.values.len() / 32 && a.scaled_sums.len() >= a.values.len() / 16);
            // SAFETY: dotprod is available and all read slices were checked.
            return unsafe { Self::dot_packed_neon(t, row, a) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.dotprod && matches!(t, GGMLType::Q4_K | GGMLType::Q5_K) {
            Self::check(t, row, a.values.len());
            assert!(a.scales.len() >= a.values.len() / 32 && a.scaled_sums.len() >= a.values.len() / 16);
            // SAFETY: dotprod is available and all read slices were checked.
            return unsafe {
                if t == GGMLType::Q4_K {
                    Self::dot_k_neon::<144, false, 1>(row, [a.into()])[0]
                } else {
                    Self::dot_k_neon::<176, false, 1>(row, [a.into()])[0]
                }
            };
        }
        #[cfg(target_arch = "aarch64")]
        if self.dotprod && t == GGMLType::Q6_K {
            Self::check(t, row, a.values.len());
            assert!(a.scales.len() >= a.values.len() / 32);
            // SAFETY: the CPU supports dotprod and both operands have complete blocks.
            return unsafe { Self::dot_q6_k_neon::<false, 1>(row, [a.into()])[0] };
        }
        #[cfg(target_arch = "aarch64")]
        if self.dotprod && t == GGMLType::IQ4_XS {
            Self::check(t, row, a.values.len());
            assert!(a.scales.len() >= a.values.len() / 32);
            // SAFETY: dotprod is available and both read slices were checked.
            return unsafe { Self::dot_iq4_xs_neon(row, a) };
        }
        self.unpack_row(t, row, w);
        self.dot(w, a)
    }

    /// Four Q8_0 blocks at once. Each lane holds the full 32-term
    /// integer product for one block before the pair of scales is applied.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod,fp16")]
    unsafe fn dot_q8_neon<const WIDE: bool, const N: usize>(row: &[u8], inputs: [PackedVector<'_>; N]) -> [f32; N] {
        use std::arch::aarch64::*;
        let mut sum = [vdupq_n_f32(0.0); N];
        // SAFETY: for each 136 bytes the caller checked that there are
        // 128 activation values and four scales. No aligned loads from
        // the possibly unaligned packed scales.
        unsafe {
            for (i, blocks) in row.as_chunks::<136>().0.iter().enumerate() {
                let mut partial = [[vdupq_n_s32(0); 4]; N];
                let mut scales = [f16::ZERO; 4];
                for (j, block) in blocks.as_chunks::<34>().0.iter().enumerate() {
                    scales[j] = f16::from_le_bytes([block[0], block[1]]);
                    let w = block.as_ptr().add(2).cast::<i8>();
                    let at = i * 128 + j * 32;
                    let w0 = vld1q_s8(w);
                    let w1 = vld1q_s8(w.add(16));
                    for (partial, a) in partial.iter_mut().zip(&inputs) {
                        let x = a.values.as_ptr().add(at);
                        let high = Self::sdot_add(Self::sdot(w0, vld1q_s8(x)), w1, vld1q_s8(x.add(16)));
                        partial[j] = if WIDE {
                            let y = a.low.as_ptr().add(at);
                            let hi = Self::sdot_add(vshlq_n_s32::<8>(high), w0, vld1q_s8(y));
                            Self::sdot_add(hi, w1, vld1q_s8(y.add(16)))
                        } else {
                            high
                        };
                    }
                }
                let ws = crate::dot::Dot::widen4_neon(scales.as_ptr());
                for ((partial, a), sum) in partial.into_iter().zip(&inputs).zip(&mut sum) {
                    let scale = vmulq_f32(ws, vld1q_f32(a.scales.as_ptr().add(i * 4)));
                    let [a, b, c, d] = partial;
                    let dots = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
                    *sum = vfmaq_f32(*sum, vcvtq_f32_s32(dots), scale);
                }
            }
        }
        sum.map(|v| vaddvq_f32(v))
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_packed_neon(t: GGMLType, row: &[u8], a: &Q8Vector<'_>) -> f32 {
        use std::arch::aarch64::*;
        let mask = vdupq_n_u8(15);
        let mut low = vdupq_n_f32(0.0);
        let mut high = vdupq_n_f32(0.0);
        let mut offset: f32 = 0.0;
        // SAFETY: every block and each activation part has the checked size.
        unsafe {
            let table = vld1q_s8(Tables::KVALUES_IQ4NL.as_ptr());
            for (p, block) in row.chunks_exact(t.layout().bytes).enumerate() {
                let d: f32 = f16::from_le_bytes([block[0], block[1]]).to_f32();
                let (q0, q1) = if t == GGMLType::Q8_0 {
                    (vld1q_s8(block.as_ptr().add(2).cast()), vld1q_s8(block.as_ptr().add(18).cast()))
                } else {
                    let start: usize = if t == GGMLType::Q4_1 { 4 } else { 2 };
                    let qs = vld1q_u8(block.as_ptr().add(start));
                    let lo = vandq_u8(qs, mask);
                    let hi = vshrq_n_u8::<4>(qs);
                    if t == GGMLType::IQ4_NL {
                        (vqtbl1q_s8(table, lo), vqtbl1q_s8(table, hi))
                    } else if t == GGMLType::Q4_0 {
                        let zero = vdupq_n_s8(8);
                        (vsubq_s8(vreinterpretq_s8_u8(lo), zero), vsubq_s8(vreinterpretq_s8_u8(hi), zero))
                    } else {
                        let min: f32 = -f16::from_le_bytes([block[2], block[3]]).to_f32();
                        offset += min * a.scaled_sums[p * 2] + min * a.scaled_sums[p * 2 + 1];
                        (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi))
                    }
                };
                let a0 = vld1q_s8(a.values.as_ptr().add(p * 32));
                let a1 = vld1q_s8(a.values.as_ptr().add(p * 32 + 16));
                let scale: f32 = d * *a.scales.get_unchecked(p);
                low = vfmaq_n_f32(low, vcvtq_f32_s32(Self::sdot(q0, a0)), scale);
                high = vfmaq_n_f32(high, vcvtq_f32_s32(Self::sdot(q1, a1)), scale);
            }
        }
        vaddvq_f32(vaddq_f32(low, high)) - offset
    }

    /// IQ4_XS uses the same nonlinear codebook as IQ4_NL, with an additional
    /// signed six-bit scale per 32 weights.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_iq4_xs_neon(row: &[u8], a: &Q8Vector<'_>) -> f32 {
        use std::arch::aarch64::*;
        let mask = vdupq_n_u8(15);
        let mut low = vdupq_n_f32(0.0);
        let mut high = vdupq_n_f32(0.0);
        // SAFETY: each block holds 256 weights; corresponding activation
        // values and scales were checked by the caller.
        unsafe {
            let table = vld1q_s8(Tables::KVALUES_IQ4NL.as_ptr());
            for (p, block) in row.as_chunks::<136>().0.iter().enumerate() {
                let d: f32 = f16::from_le_bytes([block[0], block[1]]).to_f32();
                let scales_h: u16 = u16::from_le_bytes([block[2], block[3]]);
                for sub in 0..8 {
                    let g: usize = p * 8 + sub;
                    let sc: i32 = ((block[4 + sub / 2] >> (4 * (sub % 2))) & 15) as i32
                        | (((scales_h >> (2 * sub)) & 3) as i32) << 4;
                    let scale: f32 = (d * (sc - 32) as f32) * *a.scales.get_unchecked(g);
                    let qs = vld1q_u8(block.as_ptr().add(8 + sub * 16));
                    let q0 = vqtbl1q_s8(table, vandq_u8(qs, mask));
                    let q1 = vqtbl1q_s8(table, vshrq_n_u8::<4>(qs));
                    let a0 = vld1q_s8(a.values.as_ptr().add(g * 32));
                    let a1 = vld1q_s8(a.values.as_ptr().add(g * 32 + 16));
                    low = vfmaq_n_f32(low, vcvtq_f32_s32(Self::sdot(q0, a0)), scale);
                    high = vfmaq_n_f32(high, vcvtq_f32_s32(Self::sdot(q1, a1)), scale);
                }
            }
        }
        vaddvq_f32(vaddq_f32(low, high))
    }

    /// Q6_K stores four 32-value groups across two nibble planes and one
    /// high-bit plane. Centre the six-bit codes before the signed dot so
    /// no scratch row or floating-point zero-point correction is needed.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_q6_k_neon<const WIDE: bool, const N: usize>(row: &[u8], inputs: [PackedVector<'_>; N]) -> [f32; N] {
        use std::arch::aarch64::*;
        let mut sums = [[vdupq_n_f32(0.0); 4]; N];
        let nibble = vdupq_n_u8(15);
        let top_bits = vdupq_n_u8(48);
        let zero = vdupq_n_s8(32);
        // SAFETY: each 210-byte block has 128 low bytes, 64 high bytes,
        // 16 signed scales and one half. It corresponds to 256 activations.
        unsafe {
            for (b, block) in row.as_chunks::<210>().0.iter().enumerate() {
                let d = f16::from_le_bytes([block[208], block[209]]).to_f32();
                // De-interleave each group's two signed scales. The same
                // activation scale applies to both 16-code halves.
                let scales = vld2_s8(block.as_ptr().add(192).cast());
                for half in 0..2 {
                    for (lane, sc) in [scales.0, scales.1].into_iter().enumerate() {
                        let sc = vmovl_s8(sc);
                        let sc = if half == 0 { vmovl_s16(vget_low_s16(sc)) } else { vmovl_high_s16(sc) };
                        let weight_scale = vmulq_n_f32(vcvtq_f32_s32(sc), d);
                        let offset = half * 64 + lane * 16;
                        let lo = vld1q_u8(block.as_ptr().add(offset));
                        let hi = vld1q_u8(block.as_ptr().add(offset + 32));
                        let top = vld1q_u8(block.as_ptr().add(128 + half * 32 + lane * 16));
                        let codes = [
                            vorrq_u8(vandq_u8(lo, nibble), vandq_u8(vshlq_n_u8::<4>(top), top_bits)),
                            vorrq_u8(vandq_u8(hi, nibble), vandq_u8(vshlq_n_u8::<2>(top), top_bits)),
                            vorrq_u8(vshrq_n_u8::<4>(lo), vandq_u8(top, top_bits)),
                            vorrq_u8(vshrq_n_u8::<4>(hi), vandq_u8(vshrq_n_u8::<2>(top), top_bits)),
                        ];
                        for (a, sums) in inputs.iter().zip(&mut sums) {
                            let activations = vld1q_f32(a.scales.as_ptr().add(b * 8 + half * 4));
                            let scale = vmulq_f32(weight_scale, activations);
                            let mut partial = [vdupq_n_s32(0); 4];
                            for (quarter, q) in codes.into_iter().enumerate() {
                                let g = b * 16 + half * 8 + quarter * 2 + lane;
                                let weights = vsubq_s8(vreinterpretq_s8_u8(q), zero);
                                let x = vld1q_s8(a.values.as_ptr().add(g * 16));
                                let high = Self::sdot(weights, x);
                                partial[quarter] = if WIDE {
                                    let y = vld1q_s8(a.low.as_ptr().add(g * 16));
                                    Self::sdot_add(vshlq_n_s32::<8>(high), weights, y)
                                } else {
                                    high
                                };
                            }
                            let [a, b, c, d] = partial;
                            let dots = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
                            let sum = &mut sums[half * 2 + lane];
                            *sum = vfmaq_f32(*sum, vcvtq_f32_s32(dots), scale);
                        }
                    }
                }
            }
        }
        sums.map(|sums| vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[1]), vaddq_f32(sums[2], sums[3]))))
    }

    /// Q4_K and Q5_K share eight scale/minimum pairs in twelve bytes.
    /// Keep the two halves of the block in four lanes each. Reduce the
    /// integer products before applying the scales, once per 32 codes.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_k_neon<const BYTES: usize, const WIDE: bool, const N: usize>(
        row: &[u8],
        inputs: [PackedVector<'_>; N],
    ) -> [f32; N] {
        use std::arch::aarch64::*;
        let mask = vdupq_n_u8(15);
        let mut sums = [[vdupq_n_f32(0.0); 2]; N];
        let mut offsets = [[vdupq_n_f32(0.0); 2]; N];
        // SAFETY: BYTES is 144 or 176. Each complete block spans eight
        // activation scales, 16 sums and 256 activations, checked by the
        // caller. The optional 32 high-bit bytes precede the 128 bytes of nibbles.
        unsafe {
            for (p, block) in row.as_chunks::<BYTES>().0.iter().enumerate() {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                let dm = f16::from_le_bytes([block[2], block[3]]).to_f32();
                let fields = vld1_u8(block.as_ptr().add(4));
                let tail = u32::from_le_bytes(block[12..16].try_into().unwrap());
                let packed = vreinterpret_u8_u32(vdup_n_u32(tail));
                let nibbles = vshr_n_u8::<4>(packed);
                let lo = vand_u8(packed, vdup_n_u8(15));
                let hi = vext_u8::<4>(lo, nibbles);
                let first = vmovl_u8(vand_u8(fields, vdup_n_u8(63)));
                let last = vmovl_u8(vorr_u8(hi, vshl_n_u8::<4>(vshr_n_u8::<6>(fields))));
                let codes = block.as_ptr().add(BYTES - 128);
                for (half, fields) in [first, last].into_iter().enumerate() {
                    let base = 8 * p + half * 4;
                    let scales = vcvtq_f32_u32(vmovl_u16(vget_low_u16(fields)));
                    let mins = vcvtq_f32_u32(vmovl_high_u16(fields));
                    let mut partial = [[vdupq_n_s32(0); N]; 4];
                    for (i, dst) in partial.iter_mut().enumerate() {
                        let pair = codes.add(half * 64 + i / 2 * 32);
                        let mut dot = [vdupq_n_s32(0); N];
                        let mut low = [vdupq_n_s32(0); N];
                        for j in [0, 16] {
                            let bits = vld1q_u8(pair.add(j));
                            let mut q = if i % 2 == 0 { vandq_u8(bits, mask) } else { vshrq_n_u8::<4>(bits) };
                            if BYTES == 176 {
                                let shift = vdupq_n_s8(4 - (half * 4 + i) as i8);
                                let top = vshlq_u8(vld1q_u8(block.as_ptr().add(16 + j)), shift);
                                q = vorrq_u8(q, vandq_u8(top, vdupq_n_u8(16)));
                            }
                            for (t, a) in inputs.iter().enumerate() {
                                let x = vld1q_s8(a.values.as_ptr().add((base + i) * 32 + j));
                                dot[t] = Self::sdot_add(dot[t], vreinterpretq_s8_u8(q), x);
                                if WIDE {
                                    let y = vld1q_s8(a.low.as_ptr().add((base + i) * 32 + j));
                                    low[t] = Self::sdot_add(low[t], vreinterpretq_s8_u8(q), y);
                                }
                            }
                        }
                        for t in 0..N {
                            dst[t] = if WIDE { vaddq_s32(vshlq_n_s32::<8>(dot[t]), low[t]) } else { dot[t] };
                        }
                    }
                    for (t, a) in inputs.iter().enumerate() {
                        let scale = vmulq_f32(vmulq_n_f32(scales, d), vld1q_f32(a.scales.as_ptr().add(base)));
                        let sums_at = a.scaled_sums.as_ptr().add(2 * base);
                        let sum = vpaddq_f32(vld1q_f32(sums_at), vld1q_f32(sums_at.add(4)));
                        offsets[t][half] = vfmaq_f32(offsets[t][half], vmulq_n_f32(mins, dm), sum);
                        let [a, b, c, d] = partial.map(|v| v[t]);
                        let dots = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
                        sums[t][half] = vfmaq_f32(sums[t][half], vcvtq_f32_s32(dots), scale);
                    }
                }
            }
        }
        std::array::from_fn(|t| {
            vaddvq_f32(vaddq_f32(vsubq_f32(sums[t][0], offsets[t][0]), vsubq_f32(sums[t][1], offsets[t][1])))
        })
    }

    #[cfg(target_arch = "x86_64")]
    fn has_packed_avx2(t: GGMLType) -> bool {
        matches!(
            t,
            GGMLType::Q4_0
                | GGMLType::Q4_1
                | GGMLType::Q5_0
                | GGMLType::Q5_1
                | GGMLType::IQ4_NL
                | GGMLType::IQ4_XS
                | GGMLType::Q4_K
                | GGMLType::Q5_K
                | GGMLType::Q6_K
        )
    }

    /// `row · a` for a packed row of one of the types of
    /// [`IntegerDot::has_packed_avx2`]: every 32 weights are decoded into a
    /// register and multiplied at once, as [`IntegerDot::dot_avx2`]
    /// multiplies unpacked ones.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_packed_avx2(t: GGMLType, row: &[u8], a: &Q8Vector<'_>) -> f32 {
        // SAFETY: the caller checked the row and the vector for `t`.
        unsafe {
            match t {
                GGMLType::Q4_K => Self::dot_k_avx2::<144, false, 1>(row, [a.into()])[0],
                GGMLType::Q5_K => Self::dot_k_avx2::<176, false, 1>(row, [a.into()])[0],
                GGMLType::Q6_K => IntegerDot::dot_q6_k_avx2::<false, 1>(row, [a.into()])[0],
                GGMLType::IQ4_XS => IntegerDot::dot_iq4_xs_avx2(row, a),
                _ => IntegerDot::dot_small_avx2(t, row, a),
            }
        }
    }

    /// The f16 at `at` as f32.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    unsafe fn half_avx2(at: *const u8) -> f32 {
        use std::arch::x86_64::*;
        // SAFETY: the caller gives two readable bytes.
        unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((at as *const u16).read_unaligned() as i32))) }
    }

    /// `acc + scale · Σ q·a` per group of four values, for 32 unsigned
    /// weights `q` (at most 127) and 32 signed activations.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn accumulate_avx2(
        acc: std::arch::x86_64::__m256,
        q: std::arch::x86_64::__m256i,
        a: std::arch::x86_64::__m256i,
        scale: std::arch::x86_64::__m256,
    ) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        let products: __m256i = _mm256_maddubs_epi16(q, a);
        let sums: __m256 = _mm256_cvtepi32_ps(_mm256_madd_epi16(products, _mm256_set1_epi16(1)));
        _mm256_fmadd_ps(sums, scale, acc)
    }

    /// As [`IntegerDot::accumulate_avx2`] for signed weights (magnitudes of
    /// at most 128): the weights' signs move to the activations.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn accumulate_signed_avx2(
        acc: std::arch::x86_64::__m256,
        q: std::arch::x86_64::__m256i,
        a: std::arch::x86_64::__m256i,
        scale: std::arch::x86_64::__m256,
    ) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        // SAFETY: register arithmetic only.
        unsafe { IntegerDot::accumulate_avx2(acc, _mm256_sign_epi8(q, q), _mm256_sign_epi8(a, q), scale) }
    }

    /// The 32-value types with one scale per block: Q4_0, Q4_1, Q5_0, Q5_1
    /// (unsigned, with an offset) and IQ4_NL (signed, through its table).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_small_avx2(t: GGMLType, row: &[u8], a: &Q8Vector<'_>) -> f32 {
        use std::arch::x86_64::*;
        // Where a block keeps its minimum, its fifth bits and its nibbles.
        let (minimum_at, fifth_at, nibbles_at): (Option<usize>, Option<usize>, usize) = match t {
            GGMLType::Q4_0 | GGMLType::IQ4_NL => (None, None, 2),
            GGMLType::Q4_1 => (Some(2), None, 4),
            GGMLType::Q5_0 => (None, Some(2), 6),
            GGMLType::Q5_1 => (Some(2), Some(4), 8),
            _ => unreachable!("not a 32-value type with a packed kernel"),
        };
        // The offset of a type without a stored minimum: its codes are
        // centred on 8 (four bits) or 16 (five).
        let centre: f32 = if fifth_at.is_some() { 16.0 } else { 8.0 };
        let bytes: usize = t.layout().bytes;
        let mut acc: [__m256; 2] = [_mm256_setzero_ps(); 2];
        let mut offset: f32 = 0.0;
        // SAFETY: the row holds a block per 32 values of `a`, which has a
        // scale per 32 values and a scaled sum per 16 (checked by the caller).
        unsafe {
            let nibble: __m256i = _mm256_set1_epi8(0x0F);
            let table: __m256i =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(Tables::KVALUES_IQ4NL.as_ptr() as *const __m128i));
            // Byte `i` of a register selects bit `i % 8` of byte `i / 8` of a u32.
            let spread: __m256i =
                _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
            let bit: __m256i = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            for p in 0..a.values.len() / 32 {
                let block: *const u8 = row.as_ptr().add(p * bytes);
                let d: f32 = IntegerDot::half_avx2(block);
                // The low nibbles are the first 16 values, the high ones the next 16.
                let packed: __m128i = _mm_loadu_si128(block.add(nibbles_at) as *const __m128i);
                let mut q: __m256i = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(packed, 4), packed), nibble);
                let av: __m256i = _mm256_loadu_si256(a.values.as_ptr().add(p * 32) as *const __m256i);
                let scale: __m256 = _mm256_set1_ps(d * *a.scales.get_unchecked(p));
                if t == GGMLType::IQ4_NL {
                    acc[p % 2] =
                        IntegerDot::accumulate_signed_avx2(acc[p % 2], _mm256_shuffle_epi8(table, q), av, scale);
                    continue;
                }
                if let Some(at) = fifth_at {
                    let bits: __m256i = _mm256_set1_epi32((block.add(at) as *const u32).read_unaligned() as i32);
                    let set: __m256i = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bits, spread), bit), bit);
                    q = _mm256_or_si256(q, _mm256_and_si256(set, _mm256_set1_epi8(0x10)));
                }
                acc[p % 2] = IntegerDot::accumulate_avx2(acc[p % 2], q, av, scale);
                let minimum: f32 = match minimum_at {
                    Some(at) => -IntegerDot::half_avx2(block.add(at)),
                    None => centre * d,
                };
                offset +=
                    minimum * *a.scaled_sums.get_unchecked(p * 2) + minimum * *a.scaled_sums.get_unchecked(p * 2 + 1);
            }
            IntegerDot::sum_lanes(_mm256_add_ps(acc[0], acc[1])) - offset
        }
    }

    /// Reduce four groups of 32 dot products, keeping the two halves
    /// separate. Lanes 0..4 are the first 16 values of each input.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn sum_halves([a, b, c, d]: [std::arch::x86_64::__m256i; 4]) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d))
    }

    /// A Q4_K or Q5_K block gives eight sums with different scales. Reduce
    /// in integers and apply all scales and offsets in parallel.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_k_avx2<const BYTES: usize, const WIDE: bool, const N: usize>(
        row: &[u8],
        inputs: [PackedVector<'_>; N],
    ) -> [f32; N] {
        use std::arch::x86_64::*;
        let mut acc = [_mm256_setzero_ps(); N];
        let mut offsets = [_mm256_setzero_ps(); N];
        // SAFETY: the caller supplies 144- or 176-byte blocks with 128
        // bytes of nibbles at the end. Each has 256 activation bytes, 8
        // scales and 16 scaled sums. AVX loads accept unaligned addresses.
        unsafe {
            let nibble = _mm256_set1_epi8(15);
            for (p, block) in row.as_chunks::<BYTES>().0.iter().enumerate() {
                let b = block.as_ptr();
                let d = _mm256_set1_ps(Self::half_avx2(b));
                let dm = _mm256_set1_ps(Self::half_avx2(b.add(2)));
                // First four fields in the low six bits. The top two
                // bits combine with the packed nibbles of the last word.
                let l = b.add(4).cast::<u32>().read_unaligned();
                let h = b.add(8).cast::<u32>().read_unaligned();
                let tail = b.add(12).cast::<u32>().read_unaligned();
                let unpack = |v: u32, n: u32| {
                    let second = ((v >> 2) & 0x30303030) | (n & 0x0f0f0f0f);
                    let bytes = (u64::from(second) << 32) | u64::from(v & 0x3f3f3f3f);
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes as i64)))
                };
                let sc = unpack(l, tail);
                let min = unpack(h, tail >> 4);
                let mut halves = [[_mm256_setzero_si256(); 2]; N];
                for half in 0..2 {
                    let mut partial = [[_mm256_setzero_si256(); 4]; N];
                    for i in 0..4 {
                        let sub = 4 * half + i;
                        let packed = _mm256_loadu_si256(b.add(BYTES - 128 + (sub / 2) * 32).cast());
                        let bits = if i % 2 == 0 { packed } else { _mm256_srli_epi16(packed, 4) };
                        let mut q = _mm256_and_si256(bits, nibble);
                        if BYTES == 176 {
                            let bit = _mm256_set1_epi8((1u8 << sub) as i8);
                            let high = _mm256_loadu_si256(b.add(16).cast());
                            let set = _mm256_cmpeq_epi8(_mm256_and_si256(high, bit), bit);
                            q = _mm256_or_si256(q, _mm256_and_si256(set, _mm256_set1_epi8(16)));
                        }
                        let at = p * 256 + sub * 32;
                        for (s, a) in partial.iter_mut().zip(inputs.iter()) {
                            s[i] = if WIDE {
                                Self::word_dot(q, a.words.as_ptr().add(at))
                            } else {
                                let x = _mm256_loadu_si256(a.values.as_ptr().add(at).cast());
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), _mm256_set1_epi16(1))
                            };
                        }
                    }
                    for (sum, parts) in halves.iter_mut().zip(partial) {
                        sum[half] = Self::sum_halves(parts);
                    }
                }
                for (t, (a, halves)) in inputs.iter().zip(halves).enumerate() {
                    let lo = _mm256_permute2x128_si256(halves[0], halves[1], 0x20);
                    let hi = _mm256_permute2x128_si256(halves[0], halves[1], 0x31);
                    let dots = _mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi));
                    let scales = _mm256_mul_ps(_mm256_mul_ps(d, sc), _mm256_loadu_ps(a.scales.as_ptr().add(p * 8)));
                    acc[t] = _mm256_fmadd_ps(dots, scales, acc[t]);
                    let x = a.scaled_sums.as_ptr().add(p * 16);
                    let pairs = _mm256_hadd_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(x.add(8)));
                    let sums = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(pairs), 0xd8));
                    offsets[t] = _mm256_fmadd_ps(_mm256_mul_ps(dm, min), sums, offsets[t]);
                }
            }
            std::array::from_fn(|t| Self::sum_lanes(_mm256_sub_ps(acc[t], offsets[t])))
        }
    }

    /// Centre Q6_K's unsigned six-bit codes in i16 before reducing.
    /// Each pair fits even for -128 activations (2 * 63 * 128 < 32768).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q6_k_avx2<const WIDE: bool, const N: usize>(row: &[u8], inputs: [PackedVector<'_>; N]) -> [f32; N] {
        use std::arch::x86_64::*;
        let mut acc = [[_mm256_setzero_ps(); N]; 2];
        // SAFETY: each checked block has 128 bytes of nibbles, 64 of
        // upper bits, 16 signed scales and an f16. Each reads 256
        // activations and their eight scales.
        unsafe {
            let mask = _mm256_set1_epi8(15);
            let pair = _mm256_set1_epi8(3);
            for (p, block) in row.as_chunks::<210>().0.iter().enumerate() {
                let b = block.as_ptr();
                let d = _mm256_set1_ps(Self::half_avx2(b.add(208)));
                for (half, sums) in acc.iter_mut().enumerate() {
                    let high = _mm256_loadu_si256(b.add(128 + half * 32).cast());
                    let mut partial = [[_mm256_setzero_si256(); 4]; N];
                    for i in 0..4 {
                        let low = _mm256_loadu_si256(b.add(half * 64 + i % 2 * 32).cast());
                        let low = if i < 2 { low } else { _mm256_srli_epi16(low, 4) };
                        let top = match i {
                            0 => high,
                            1 => _mm256_srli_epi16(high, 2),
                            2 => _mm256_srli_epi16(high, 4),
                            _ => _mm256_srli_epi16(high, 6),
                        };
                        let q = _mm256_or_si256(
                            _mm256_and_si256(low, mask),
                            _mm256_slli_epi16(_mm256_and_si256(top, pair), 4),
                        );
                        let at = p * 256 + half * 128 + i * 32;
                        for (s, a) in partial.iter_mut().zip(inputs.iter()) {
                            s[i] = if WIDE {
                                Self::word_dot(_mm256_sub_epi8(q, _mm256_set1_epi8(32)), a.words.as_ptr().add(at))
                            } else {
                                let x = _mm256_loadu_si256(a.values.as_ptr().add(at).cast());
                                let products = _mm256_sub_epi16(
                                    _mm256_maddubs_epi16(q, x),
                                    _mm256_maddubs_epi16(_mm256_set1_epi8(32), x),
                                );
                                _mm256_madd_epi16(products, _mm256_set1_epi16(1))
                            };
                        }
                    }
                    let scales = _mm_loadl_epi64(b.add(192 + half * 8).cast());
                    let order = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
                    let sc = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(scales, order)));
                    for (t, (a, parts)) in inputs.iter().zip(partial).enumerate() {
                        let dots = _mm256_cvtepi32_ps(Self::sum_halves(parts));
                        let x = _mm_loadu_ps(a.scales.as_ptr().add(p * 8 + half * 4));
                        let scale = _mm256_mul_ps(_mm256_mul_ps(d, sc), _mm256_set_m128(x, x));
                        sums[t] = _mm256_fmadd_ps(dots, scale, sums[t]);
                    }
                }
            }
            std::array::from_fn(|i| Self::sum_lanes(_mm256_add_ps(acc[0][i], acc[1][i])))
        }
    }

    /// IQ4_XS: IQ4_NL's table with a signed six-bit scale per 32 values.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_iq4_xs_avx2(row: &[u8], a: &Q8Vector<'_>) -> f32 {
        use std::arch::x86_64::*;
        let mut acc: [__m256; 2] = [_mm256_setzero_ps(); 2];
        // SAFETY: every block holds 256 values, and `a` has a scale per 32
        // values for each of them (checked by the caller).
        unsafe {
            let nibble: __m256i = _mm256_set1_epi8(0x0F);
            let table: __m256i =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(Tables::KVALUES_IQ4NL.as_ptr() as *const __m128i));
            for (p, block) in row.as_chunks::<136>().0.iter().enumerate() {
                let b: *const u8 = block.as_ptr();
                let d: f32 = IntegerDot::half_avx2(b);
                let scales_h: u16 = u16::from_le_bytes([block[2], block[3]]);
                for sub in 0..8 {
                    let low: i32 = ((block[4 + sub / 2] >> (4 * (sub % 2))) & 0xF) as i32;
                    let high: i32 = (((scales_h >> (2 * sub)) & 3) as i32) << 4;
                    let g: usize = p * 8 + sub;
                    let scale: __m256 = _mm256_set1_ps((d * ((low | high) - 32) as f32) * *a.scales.get_unchecked(g));
                    let packed: __m128i = _mm_loadu_si128(b.add(8 + sub * 16) as *const __m128i);
                    let codes: __m256i = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(packed, 4), packed), nibble);
                    let av: __m256i = _mm256_loadu_si256(a.values.as_ptr().add(g * 32) as *const __m256i);
                    acc[sub % 2] =
                        IntegerDot::accumulate_signed_avx2(acc[sub % 2], _mm256_shuffle_epi8(table, codes), av, scale);
                }
            }
            IntegerDot::sum_lanes(_mm256_add_ps(acc[0], acc[1]))
        }
    }

    /// `Σ_groups w_min · a_scale · Σ a_q`: the offset part of a dot product.
    #[inline(always)]
    fn offsets(w: &UnpackedRow, a: &Q8Vector<'_>) -> f32 {
        if w.symmetric {
            return 0.0;
        }
        let mut lanes: [f32; 8] = [0.0; 8];
        for (m, s) in w.mins.as_chunks::<8>().0.iter().zip(a.scaled_sums.as_chunks::<8>().0) {
            for k in 0..8 {
                lanes[k] += m[k] * s[k];
            }
        }
        let mut total: f32 = lanes.iter().sum();
        let tail: usize = w.mins.len() / 8 * 8;
        for (m, s) in w.mins[tail..].iter().zip(&a.scaled_sums[tail..]) {
            total += m * s;
        }
        total
    }

    fn dot_portable(w: &UnpackedRow, a: &Q8Vector<'_>) -> f32 {
        let mut total: f32 = 0.0;
        for (g, (q, x)) in w.q.as_chunks::<16>().0.iter().zip(a.values.as_chunks::<16>().0).enumerate() {
            let sum: i32 = q.iter().zip(x).map(|(q, x)| *q as i32 * *x as i32).sum();
            total += w.scales[g] * a.scales[g / 2] * sum as f32;
        }
        total - IntegerDot::offsets(w, a)
    }

    /// 32 values at a time: `maddubs` multiplies unsigned weights by signed
    /// activations into pairs of i16 (no overflow: |w|, |a| <= 128 and two
    /// products fit an i16; signed weights take the sign of the activation
    /// instead), `madd` adds pairs into eight i32, whose low four lanes are
    /// the first group of 16 and high four the second. These are scaled by
    /// the expanded weight scales and the activation scale and accumulated
    /// as f32.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_avx2(w: &UnpackedRow, a: &Q8Vector<'_>) -> f32 {
        // SAFETY: as for dot4_avx2, which this calls with one row repeated.
        let four: [f32; 4] = unsafe { IntegerDot::dot4_avx2_rows::<1>([w, w, w, w], a) };
        four[0]
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn sum_lanes(v: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;
        let quad: __m128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let pair: __m128 = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
        _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot4_pair_avx2(w: [&UnpackedRow; 4], a: [&Q8Vector<'_>; 2]) -> [[f32; 4]; 2] {
        use std::arch::x86_64::*;
        let ones = _mm256_set1_epi16(1);
        let mut acc = [[_mm256_setzero_ps(); 4]; 2];
        // SAFETY: check_parts covers 32 codes and 8 expanded scales per row
        // per iteration, and one scale and 32 codes from each activation.
        unsafe {
            for p in 0..a[0].values.len() / 32 {
                let av = a.map(|v| _mm256_loadu_si256(v.values.as_ptr().add(p * 32).cast()));
                let scale = a.map(|v| _mm256_set1_ps(*v.scales.get_unchecked(p)));
                for r in 0..4 {
                    let q = _mm256_loadu_si256(w[r].q.as_ptr().add(p * 32).cast());
                    let d = _mm256_loadu_ps(w[r].expanded.as_ptr().add(p * 8));
                    let abs = if w[r].unsigned { q } else { _mm256_abs_epi8(q) };
                    for t in 0..2 {
                        let input = if w[r].unsigned { av[t] } else { _mm256_sign_epi8(av[t], q) };
                        let products = _mm256_maddubs_epi16(abs, input);
                        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(products, ones));
                        acc[t][r] = _mm256_fmadd_ps(sums, _mm256_mul_ps(d, scale[t]), acc[t][r]);
                    }
                }
            }
            std::array::from_fn(|t| std::array::from_fn(|r| Self::sum_lanes(acc[t][r]) - Self::offsets(w[r], a[t])))
        }
    }

    /// The first `ROWS` of `w` against `a` (see [`IntegerDot::dot_avx2`]).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot4_avx2_rows<const ROWS: usize>(w: [&UnpackedRow; 4], a: &Q8Vector<'_>) -> [f32; 4] {
        use std::arch::x86_64::*;
        let pairs: usize = a.values.len() / 32;
        let ones: __m256i = _mm256_set1_epi16(1);
        let mut acc: [__m256; 4] = [_mm256_setzero_ps(); 4];
        // SAFETY: every row and the vector hold 32 * pairs values, every row
        // 8 * pairs expanded scales and the vector pairs scales (checked by
        // the callers).
        unsafe {
            for p in 0..pairs {
                let av: __m256i = _mm256_loadu_si256(a.values.as_ptr().add(p * 32) as *const __m256i);
                let scale: __m256 = _mm256_set1_ps(*a.scales.get_unchecked(p));
                for r in 0..ROWS {
                    let wv: __m256i = _mm256_loadu_si256(w[r].q.as_ptr().add(p * 32) as *const __m256i);
                    let products: __m256i = if w[r].unsigned {
                        _mm256_maddubs_epi16(wv, av)
                    } else {
                        _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(av, wv))
                    };
                    let sums: __m256 = _mm256_cvtepi32_ps(_mm256_madd_epi16(products, ones));
                    let scales: __m256 = _mm256_mul_ps(_mm256_loadu_ps(w[r].expanded.as_ptr().add(p * 8)), scale);
                    acc[r] = _mm256_fmadd_ps(sums, scales, acc[r]);
                }
            }
            let mut out: [f32; 4] = [0.0; 4];
            for r in 0..ROWS {
                out[r] = IntegerDot::sum_lanes(acc[r]) - IntegerDot::offsets(w[r], a);
            }
            out
        }
    }

    /// `row · a` for a row of Q8_0 blocks, read in place: Q8_0 is already
    /// 8-bit integers with one scale per 32, so it needs no unpacking. The
    /// result equals [`IntegerDot::dot`] of the unpacked row up to the order
    /// of the float additions.
    /// Panics if the sizes disagree.
    pub fn dot_q8_0(&self, row: &[u8], a: &Q8Vector<'_>) -> f32 {
        let blocks: usize = a.values.len() / 32;
        assert!(
            a.values.len().is_multiple_of(32) && row.len() == blocks * 34 && a.scales.len() >= blocks,
            "row and vector sizes"
        );
        #[cfg(target_arch = "x86_64")]
        if self.features.avx2_fma {
            // SAFETY: the CPU was checked for AVX2 and FMA, and the sizes agree.
            return unsafe { IntegerDot::dot_q8_0_avx2::<false>(row, a.into()) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.dotprod {
            if blocks.is_multiple_of(4) && std::arch::is_aarch64_feature_detected!("fp16") {
                // SAFETY: four complete blocks per iteration, with dotprod and fp16.
                return unsafe { Self::dot_q8_neon::<false, 1>(row, [a.into()])[0] };
            }
            // SAFETY: dotprod is available; the packed Q8_0 kernel does not read sums.
            return unsafe { Self::dot_packed_neon(GGMLType::Q8_0, row, a) };
        }
        let mut lanes: [[f32; 8]; 2] = [[0.0; 8]; 2];
        for (p, block) in row.as_chunks::<34>().0.iter().enumerate() {
            let d: f32 = f16::from_le_bytes([block[0], block[1]]).to_f32() * a.scales[p];
            // In the lanes the AVX2 loop uses, so both round alike.
            for (lane, sum) in lanes[p % 2].iter_mut().enumerate() {
                let s: i32 =
                    (0..4).map(|k| block[2 + lane * 4 + k] as i8 as i32 * a.values[p * 32 + lane * 4 + k] as i32).sum();
                *sum = (s as f32).mul_add(d, *sum);
            }
        }
        let lanes: [f32; 8] = std::array::from_fn(|i| lanes[0][i] + lanes[1][i]);
        let quad: [f32; 4] = std::array::from_fn(|i| lanes[i] + lanes[i + 4]);
        let pair: [f32; 2] = [quad[0] + quad[2], quad[1] + quad[3]];
        pair[0] + pair[1]
    }

    /// Whether this CPU can decode packed blocks once for several tokens.
    pub fn supports_short_row(&self, ty: GGMLType) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.features.avx2_fma && matches!(ty, GGMLType::Q4_K | GGMLType::Q5_K | GGMLType::Q6_K)
        }
        #[cfg(target_arch = "aarch64")]
        {
            self.dotprod && matches!(ty, GGMLType::Q4_K | GGMLType::Q5_K | GGMLType::Q6_K | GGMLType::Q8_0)
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let _ = ty;
            false
        }
    }

    /// Products against a short verification window, with the same
    /// reduction order as independent calls to [Self::row_with_scratch].
    /// On CPUs with AVX2 or Arm dot products the tokens share the decoded
    /// codes and scale fields of each block.
    pub fn short_row<const N: usize>(
        &self,
        t: GGMLType,
        row: &[u8],
        vectors: [Q8Vector<'_>; N],
        scratch: &mut UnpackedRow,
    ) -> [f32; N] {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if (2..=4).contains(&N) && self.supports_short_row(t) {
            let cols = vectors[0].values.len();
            Self::check(t, row, cols);
            let offsets = matches!(t, GGMLType::Q4_K | GGMLType::Q5_K);
            assert!(
                vectors.iter().all(|v| v.values.len() == cols
                    && v.scales.len() >= cols / 32
                    && (!offsets || v.scaled_sums.len() >= cols / 16)),
                "incomplete activation vector"
            );
            let inputs = vectors.each_ref().map(PackedVector::from);
            #[cfg(target_arch = "x86_64")]
            // SAFETY: AVX2, FMA and F16C were checked. The row and every
            // vector have the required number of values, scales and sums.
            unsafe {
                match t {
                    GGMLType::Q4_K => return Self::dot_k_avx2::<144, false, N>(row, inputs),
                    GGMLType::Q5_K => return Self::dot_k_avx2::<176, false, N>(row, inputs),
                    GGMLType::Q6_K => return Self::dot_q6_k_avx2::<false, N>(row, inputs),
                    _ => {}
                }
            }
            #[cfg(target_arch = "aarch64")]
            // SAFETY: dotprod and all block, activation and scale lengths
            // were checked. The four-block Q8 path additionally needs FP16.
            unsafe {
                match t {
                    GGMLType::Q4_K => return Self::dot_k_neon::<144, false, N>(row, inputs),
                    GGMLType::Q5_K => return Self::dot_k_neon::<176, false, N>(row, inputs),
                    GGMLType::Q6_K => return Self::dot_q6_k_neon::<false, N>(row, inputs),
                    GGMLType::Q8_0 if cols.is_multiple_of(128) && std::arch::is_aarch64_feature_detected!("fp16") => {
                        return Self::dot_q8_neon::<false, N>(row, inputs);
                    }
                    _ => {}
                }
            }
        }
        vectors.map(|v| self.row_with_scratch(t, row, &v, scratch))
    }

    /// Two products of one packed row, as unpacking once and applying
    /// [`IntegerDot::dot`] twice. In particular, a two-token verification
    /// pass keeps its single accumulator per vector on AVX2.
    pub fn row_pair_with_scratch(
        &self,
        t: GGMLType,
        row: &[u8],
        a: [&Q8Vector<'_>; 2],
        scratch: &mut UnpackedRow,
    ) -> [f32; 2] {
        #[cfg(target_arch = "x86_64")]
        if t == GGMLType::Q8_0 && self.features.avx2_fma {
            Self::check(t, row, a[0].values.len());
            assert!(
                a[0].values.len() == a[1].values.len() && a.iter().all(|v| v.scales.len() >= v.values.len() / 32),
                "row and vector sizes"
            );
            // SAFETY: both vectors and the entire row are checked. The feature
            // flag covers AVX2, FMA and F16C.
            return unsafe { Self::q8_pair_avx2(row, a) };
        }
        self.unpack_row(t, row, scratch);
        a.map(|v| self.dot(scratch, v))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn q8_pair_avx2(row: &[u8], a: [&Q8Vector<'_>; 2]) -> [f32; 2] {
        use std::arch::x86_64::*;
        let mut acc = [_mm256_setzero_ps(); 2];
        let ones = _mm256_set1_epi16(1);
        // SAFETY: each block has two scale bytes and 32 codes. Each
        // activation has one scale and 32 signed codes for every block.
        unsafe {
            for (p, block) in row.as_chunks::<34>().0.iter().enumerate() {
                let d = Self::half_avx2(block.as_ptr());
                let w = _mm256_loadu_si256(block.as_ptr().add(2).cast());
                let magnitude = _mm256_abs_epi8(w);
                for t in 0..2 {
                    let v = _mm256_loadu_si256(a[t].values.as_ptr().add(p * 32).cast());
                    let pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(v, w));
                    let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
                    acc[t] = _mm256_fmadd_ps(sums, _mm256_set1_ps(d * *a[t].scales.get_unchecked(p)), acc[t]);
                }
            }
            [Self::sum_lanes(acc[0]), Self::sum_lanes(acc[1])]
        }
    }

    /// Two blocks at a time, in two accumulators added at the end; the sum
    /// of each lane is the same as one accumulator's would be only up to
    /// rounding, so the portable loop above keeps the two as well.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q8_0_avx2<const WIDE: bool>(row: &[u8], a: PackedVector<'_>) -> f32 {
        use std::arch::x86_64::*;
        let blocks = row.len() / 34;
        let ones: __m256i = _mm256_set1_epi16(1);
        let mut acc: [__m256; 2] = [_mm256_setzero_ps(); 2];
        // SAFETY: the row holds `blocks` blocks of 34 bytes and the vector
        // 32 * blocks values and `blocks` scales (checked by the caller).
        unsafe {
            for p in 0..blocks {
                let block: *const u8 = row.as_ptr().add(p * 34);
                let bits: i32 = (block as *const u16).read_unaligned() as i32;
                let d: f32 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits))) * *a.scales.get_unchecked(p);
                let wv: __m256i = _mm256_loadu_si256(block.add(2) as *const __m256i);
                let sums = if WIDE {
                    _mm256_cvtepi32_ps(Self::word_dot(wv, a.words.as_ptr().add(p * 32)))
                } else {
                    let av: __m256i = _mm256_loadu_si256(a.values.as_ptr().add(p * 32) as *const __m256i);
                    let products: __m256i = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(av, wv));
                    _mm256_cvtepi32_ps(_mm256_madd_epi16(products, ones))
                };
                acc[p % 2] = _mm256_fmadd_ps(sums, _mm256_set1_ps(d), acc[p % 2]);
            }
            IntegerDot::sum_lanes(_mm256_add_ps(acc[0], acc[1]))
        }
    }

    /// `row · a`, where `row` holds `a.values.len()` elements of type `t`.
    /// Panics if `t` has no integer form or the sizes disagree.
    pub fn row(&self, t: GGMLType, row: &[u8], a: &Q8Vector<'_>) -> f32 {
        IntegerDot::check(t, row, a.values.len());
        let mut w: UnpackedRow = UnpackedRow::default();
        self.unpack_row(t, row, &mut w);
        self.dot(&w, a)
    }

    /// `out[v] = row · a[v]` for every vector of `a`: the row is unpacked
    /// once for all vectors.
    pub fn rows(&self, t: GGMLType, row: &[u8], a: &Q8Activations, out: &mut [f32]) {
        IntegerDot::check(t, row, a.columns());
        assert_eq!(out.len(), a.vectors());
        let mut w: UnpackedRow = UnpackedRow::default();
        self.unpack_row(t, row, &mut w);
        for (v, o) in out.iter_mut().enumerate() {
            *o = self.dot(&w, &a.vector(v));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Q8Activations, Q16Vector};

    fn check(values: &[f32]) {
        let fast = Q8Activations::quantize(values, 32);
        let mut slow = fast.clone();
        slow.values.fill(-128);
        slow.scales.fill(-1.0);
        slow.sums.fill(i32::MIN);
        slow.scaled_sums.fill(-1.0);
        slow.quantize_blocks(values);
        assert_eq!(fast.values, slow.values);
        assert_eq!(fast.sums, slow.sums);
        let same = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            for (j, (a, b)) in a.iter().zip(b).enumerate() {
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "at {j} got {a:?} != {b:?}");
            }
        };
        same(&fast.scales, &slow.scales);
        same(&fast.scaled_sums, &slow.scaled_sums);

        let fast = Q16Vector::quantize(values);
        let mut slow = fast.clone();
        slow.quantize_scalar(values);
        for i in 0..values.len() {
            assert_eq!(fast.value(i), slow.value(i), "at {i}");
        }
        same(&fast.scales, &slow.scales);
        same(&fast.scaled_sums, &slow.scaled_sums);
    }

    #[test]
    fn packed_activations_match_scalar_codes_and_sums() {
        let mut seed = 0xb3c372adu32;
        let mut x = Vec::new();
        for b in 0..4096 {
            for _ in 0..32 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                x.push((seed as i32 as f32) * 2.0f32.powi(b % 201 - 128));
            }
        }
        // A deliberately unaligned start and a wide spread of exponents.
        check(&x[1..x.len() - 31]);
        for limit in [127., Q16Vector::LIMIT] {
            let mut x = Vec::new();
            for i in (-32640..32640).step_by(31) {
                x.push(limit);
                x.extend((0..31).map(|k| (i as f32 + k as f32 + 0.5).clamp(-limit, limit)));
            }
            check(&x);
        }
        for special in [
            0.0,
            -0.0,
            f32::from_bits(1),
            1e-37,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            let mut block = [0.25; 96];
            block[32..64].fill(0.0);
            block[58] = special;
            check(&block);
        }
    }
}
