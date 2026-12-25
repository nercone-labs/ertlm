use ertlm_quant::Dot;

use crate::operands::Activation;

/// Element-wise and per-vector operations of transformer layers.
pub struct Ops;

impl Ops {
    /// The least `x` whose `e^x` is a normal f32 (`ln 2^-126`).
    pub const EXP_MIN: f32 = -87.33654;
    /// The largest `x` [`Ops::exp`] computes (`127.5 ln 2`); f32 itself reaches 88.72284.
    pub const EXP_MAX: f32 = 88.37626;
    const LN2_HIGH: f32 = 0.693_359_4;
    const LN2_LOW: f32 = -2.121_944_4e-4;

    /// Attention over half-precision cache rows with an optional sink logit.
    /// Keep a running softmax and numerator, processing tiles of cache rows
    /// so scratch space does not grow with the context length.
    pub fn attention_f16<'a>(
        dot: &Dot,
        query: &[f32],
        rows: impl Iterator<Item = (&'a [half::f16], &'a [half::f16])>,
        sink: Option<f32>,
        out: &mut [f32],
    ) {
        const TILE: usize = 64;
        let scale: f32 = (query.len() as f32).sqrt().recip();
        let mut rows = rows;
        let mut max: f32 = sink.unwrap_or(f32::NEG_INFINITY);
        let mut total: f32 = match sink {
            None | Some(f32::NEG_INFINITY) => 0.0,
            Some(s) if s.is_finite() => 1.0,
            Some(_) => f32::NAN,
        };
        let mut tile: [(&[half::f16], f32); TILE] = [(&[], 0.0); TILE];
        let mut seen: bool = false;
        out.fill(0.0);
        loop {
            let mut count: usize = 0;
            let mut next_max: f32 = max;
            for slot in &mut tile {
                let Some((key, value)) = rows.next() else { break };
                let score: f32 = dot.f32_f16(query, key) * scale;
                next_max = next_max.max(score);
                *slot = (value, score);
                count += 1;
            }
            if count == 0 {
                break;
            }
            seen = true;
            // A leading tile containing only masked logits has no mass.
            // Avoid -inf - -inf before a later tile supplies a finite maximum.
            if next_max == f32::NEG_INFINITY {
                if tile[..count].iter().any(|(_, score)| score.is_nan()) {
                    out.fill(f32::NAN);
                    return;
                }
                continue;
            }
            if next_max > max {
                let rescale: f32 = (max - next_max).exp();
                total *= rescale;
                out.iter_mut().for_each(|v| *v *= rescale);
                max = next_max;
            }
            // (The tile's weights in one loop, which the compiler makes
            // several at a time, then each row's values.)
            let mut weights: [f32; TILE] = [0.0; TILE];
            for (weight, (_, score)) in weights.iter_mut().zip(&tile[..count]) {
                *weight = Ops::exp(*score - max);
            }
            for (weight, (v, _)) in weights.iter().zip(&tile[..count]) {
                total += *weight;
                Dot::axpy_f16(out, *weight, v);
            }
        }
        if seen {
            out.iter_mut().for_each(|v| *v /= total);
        }
    }

    /// `target.copy_from_slice(source)` for data that will not be read again
    /// soon (copies into memory a device reads): with AVX2, through stores
    /// that bypass the caches, which saves reading the target first and
    /// copies about half again as fast from RAM.
    pub fn copy_streaming(target: &mut [u8], source: &[u8]) {
        assert_eq!(target.len(), source.len(), "copy sizes");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, and the slices have the same length.
            return unsafe { Ops::copy_streaming_avx2(target, source) };
        }
        target.copy_from_slice(source);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn copy_streaming_avx2(target: &mut [u8], source: &[u8]) {
        use std::arch::x86_64::*;
        // Streaming stores need 32-byte aligned targets: the unaligned head
        // and the tail are copied plainly.
        let head: usize = target.as_ptr().align_offset(32).min(target.len());
        target[..head].copy_from_slice(&source[..head]);
        let body: usize = (target.len() - head) / 32;
        // SAFETY: the body's 32-byte stores are aligned and inside `target`,
        // its loads inside `source` (same length).
        unsafe {
            let (t, s) = (target.as_mut_ptr().add(head), source.as_ptr().add(head));
            for i in 0..body {
                let v: __m256i = _mm256_loadu_si256(s.add(i * 32) as *const __m256i);
                _mm256_stream_si256(t.add(i * 32) as *mut __m256i, v);
            }
            _mm_sfence();
        }
        let tail: usize = head + body * 32;
        target[tail..].copy_from_slice(&source[tail..]);
    }

    /// `out = x / rms(x) * w`, with `rms(x) = sqrt(mean(x²) + eps)`.
    pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let scale: f32 = Ops::rms_scale(x, eps);
        for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
            *o = v * scale * g;
        }
    }

    /// `x = x / rms(x) * w` in place.
    pub fn rms_norm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
        let scale: f32 = Ops::rms_scale(x, eps);
        for (v, g) in x.iter_mut().zip(w) {
            *v = *v * scale * g;
        }
    }

    /// `1 / sqrt(mean(x²) + eps)`, accumulated in `f64`.
    pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
        let sum: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        (1.0 / (sum / x.len() as f64 + eps as f64).sqrt()) as f32
    }

    /// `x = x / sqrt(sum(x²) + eps)`.
    pub fn l2_normalize(x: &mut [f32], eps: f32) {
        let sum: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let scale: f32 = (1.0 / (sum + eps as f64).sqrt()) as f32;
        for v in x.iter_mut() {
            *v *= scale;
        }
    }

    /// `e^x` to within 2e-7 of its value, written with operations a compiler
    /// turns into vector instructions when it is called in a loop (the C
    /// library's `exp` is called once per value). Results under f32's
    /// smallest normal number (`x < -87.33654`) are 0 and those from
    /// `x > 88.37626` on are infinite; NaN stays NaN.
    #[inline(always)]
    pub fn exp(x: f32) -> f32 {
        // x = n ln 2 + r with |r| <= ln 2 / 2, so e^x = 2^n e^r.
        let bounded: f32 = x.clamp(Ops::EXP_MIN, Ops::EXP_MAX);
        let t: f32 = bounded * std::f32::consts::LOG2_E;
        // ARMv8 has vector round-to-nearest and fused multiply-add.
        // On other targets keep the loop free of libm calls.
        #[cfg(target_arch = "aarch64")]
        let n: i32 = t.round_ties_even() as i32;
        #[cfg(not(target_arch = "aarch64"))]
        let n: i32 = (t + 0.5f32.copysign(t)) as i32;
        let k: f32 = n as f32;
        // ln 2 in two parts, the first with few bits, so that `k * LN2_HIGH` is exact.
        let r: f32 = (bounded - k * Ops::LN2_HIGH) - k * Ops::LN2_LOW;
        // The Taylor series of e^r. Its next term is under 6e-9 here.
        #[cfg(target_arch = "aarch64")]
        let madd = |a: f32, b: f32| r.mul_add(a, b);
        #[cfg(not(target_arch = "aarch64"))]
        let madd = |a: f32, b: f32| r * a + b;
        let series = madd(1.0 / 5040.0, 1.0 / 720.0);
        let series = madd(series, 1.0 / 120.0);
        let series = madd(series, 1.0 / 24.0);
        let series = madd(series, 1.0 / 6.0);
        let series = madd(series, 0.5);
        let series = madd(madd(series, 1.0), 1.0);
        let power: f32 = f32::from_bits(((n + 127) as u32) << 23);
        let value: f32 = power * series;
        if x < Ops::EXP_MIN {
            0.0
        } else if x > Ops::EXP_MAX {
            f32::INFINITY
        } else {
            value
        }
    }

    /// `1 / (1 + e^-x)`, through [`Ops::exp`]: in a loop over values, several at a time.
    #[inline(always)]
    pub fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + Ops::exp(-x))
    }

    #[inline(always)]
    pub fn silu(x: f32) -> f32 {
        x * Ops::sigmoid(x)
    }

    /// `f(x)` for an [`Activation`].
    pub fn activate(x: f32, f: Activation) -> f32 {
        match f {
            Activation::Identity => x,
            Activation::SiLU => Ops::silu(x),
            Activation::Sigmoid => Ops::sigmoid(x),
        }
    }

    /// `sign(x) * sqrt(max(|x|, 1e-6))`, with `sign(0) = 0`.
    pub fn signed_sqrt(x: f32) -> f32 {
        if x == 0.0 { 0.0 } else { x.signum() * x.abs().max(1e-6).sqrt() }
    }

    /// `ln(1 + e^x)`, without overflow for large `x` (the same cut-off as PyTorch).
    pub fn softplus(x: f32) -> f32 {
        if x > 20.0 { x } else { x.exp().ln_1p() }
    }

    /// `gate = silu(gate) * up`, the gated unit of a SwiGLU feed-forward block.
    pub fn swiglu(gate: &mut [f32], up: &[f32]) {
        for (g, u) in gate.iter_mut().zip(up) {
            *g = Ops::silu(*g) * u;
        }
    }

    /// [`Ops::swiglu`] with DeepSeek V4's limit: `silu(min(gate, limit)) * clamp(up, -limit, limit)`.
    pub fn swiglu_limited(gate: &mut [f32], up: &[f32], limit: f32) {
        for (g, u) in gate.iter_mut().zip(up) {
            // (`min` would hide a NaN.)
            let gate: f32 = if *g > limit { limit } else { *g };
            *g = Ops::silu(gate) * u.clamp(-limit, limit);
        }
    }

    /// Softmax in place; returns nothing for an empty slice.
    pub fn softmax(x: &mut [f32]) {
        let max: f32 = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum: f32 = 0.0;
        for v in x.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in x.iter_mut() {
            *v /= sum;
        }
    }

    /// `y += a * x`.
    pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
        for (o, v) in y.iter_mut().zip(x) {
            *o += a * v;
        }
    }

    /// Values [`Ops::largest`] and [`Ops::first`] compare at once.
    const LANES: usize = 32;

    /// The largest of `values`, NaN ignored; minus infinity when there is
    /// no other value.
    pub fn largest(values: &[f32]) -> f32 {
        let mut lanes = [f32::NEG_INFINITY; Ops::LANES];
        let (chunks, rest) = values.as_chunks::<{ Ops::LANES }>();
        for chunk in chunks {
            for (lane, v) in lanes.iter_mut().zip(chunk) {
                // On x86 the ordered comparison can use MAXPS with
                // the accumulator as its second operand. A NaN in the
                // new values then leaves the numeric lane alone.
                if cfg!(target_arch = "x86_64") {
                    if *v > *lane {
                        *lane = *v;
                    }
                } else {
                    *lane = lane.max(*v);
                }
            }
        }
        lanes.iter().chain(rest).copied().fold(f32::NEG_INFINITY, f32::max)
    }

    /// The index of the first of `values` equal to `value`, or 0.
    pub fn first(values: &[f32], value: f32) -> u32 {
        for (index, group) in values.chunks(Ops::LANES).enumerate() {
            // (Without an early exit, so that the comparisons are vectorized.)
            if group.iter().fold(false, |found, v| found | (*v == value))
                && let Some(at) = group.iter().position(|v| *v == value)
            {
                return (index * Ops::LANES + at) as u32;
            }
        }
        0
    }

    /// The index of the largest of `logits` (the first of equals), if any is
    /// a number above minus infinity.
    pub fn greedy(logits: &[f32]) -> Option<u32> {
        let largest = Ops::largest(logits);
        (largest != f32::NEG_INFINITY).then(|| Ops::first(logits, largest))
    }
}
