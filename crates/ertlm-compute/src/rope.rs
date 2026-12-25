//! Rotary position embeddings.

/// Rotary position embedding of `dimensions` values of a head, starting
/// `offset` values in. Pair `i` is rotated by `position * inverse_frequencies[i]`;
/// its two values are `i` and `i + dimensions / 2` (NEOX, the default) or
/// `2i` and `2i + 1` (interleaved, ggml's "normal" rope).
#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    pub dimensions: usize,
    pub base: f64,
    pub offset: usize,
    pub interleaved: bool,
    inverse_frequencies: Vec<f32>,
    magnitude: f32,
}

/// YaRN's correction of rope frequencies for a longer context than trained
/// (as ggml computes it, with the correction dimensions rounded outwards),
/// and its scaling of the rotated values (`magnitude`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    /// The context extension factor (`1 / freq_scale`).
    pub factor: f64,
    pub original_context: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    /// How much of the extrapolated frequency to keep in the ramp (1 for YaRN).
    pub ext_factor: f64,
    /// How much the rotation scales the rotated values of queries and keys
    /// (YaRN's attention factor; 1 for models that cancel it).
    pub magnitude: f64,
}

impl Rope {
    /// NEOX pairs over the first `dimensions` of each head, with frequencies
    /// `base^(-2i / dimensions)`.
    pub fn new(dimensions: usize, base: f64) -> Rope {
        assert!(dimensions.is_multiple_of(2));
        let inverse_frequencies: Vec<f32> =
            (0..dimensions / 2).map(|i| base.powf(-2.0 * i as f64 / dimensions as f64) as f32).collect();
        Rope { dimensions, base, offset: 0, interleaved: false, inverse_frequencies, magnitude: 1.0 }
    }

    /// Interleaved pairs over `dimensions` values from `offset`.
    pub fn interleaved(dimensions: usize, base: f64, offset: usize) -> Rope {
        Rope { offset, interleaved: true, ..Rope::new(dimensions, base) }
    }

    /// The frequencies corrected by YaRN: pair `i` turns at
    /// `f_i * (s * (1 - m_i) + m_i)` with `s = 1 / factor` and `m_i` the ramp
    /// (1 below the fast correction dimension, 0 above the slow one) times
    /// `ext_factor`.
    pub fn with_yarn(mut self, y: Yarn) -> Rope {
        let n: f64 = self.dimensions as f64;
        let dimension = |beta: f64| -> f64 {
            n * (y.original_context as f64 / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * self.base.ln())
        };
        let low: f64 = dimension(y.beta_fast).floor().max(0.0);
        let high: f64 = dimension(y.beta_slow).ceil().min(n - 1.0);
        let scale: f64 = 1.0 / y.factor;
        for (i, f) in self.inverse_frequencies.iter_mut().enumerate() {
            let ramp: f64 = 1.0 - ((i as f64 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
            let mix: f64 = ramp * y.ext_factor;
            *f = (*f as f64 * (scale * (1.0 - mix) + mix)) as f32;
        }
        self.magnitude = y.magnitude as f32;
        self
    }

    /// How much the rotation scales the rotated values (1 unless YaRN's
    /// attention factor applies).
    pub fn magnitude(&self) -> f32 {
        self.magnitude
    }

    /// The rotation speed of each pair.
    pub fn inverse_frequencies(&self) -> &[f32] {
        &self.inverse_frequencies
    }

    /// The two values of pair `i`, relative to the head.
    pub fn pair(&self, i: usize) -> (usize, usize) {
        if self.interleaved {
            (self.offset + 2 * i, self.offset + 2 * i + 1)
        } else {
            (self.offset + i, self.offset + i + self.dimensions / 2)
        }
    }

    /// Rotate one head (`head.len() >= offset + dimensions`) for `position`.
    pub fn apply(&self, head: &mut [f32], position: usize) {
        self.rotate(head, position, 1.0);
    }

    /// Undo [`Rope::apply`] for `position`.
    pub fn apply_inverse(&self, head: &mut [f32], position: usize) {
        self.rotate(head, position, -1.0);
    }

    /// Rotation coefficients (sine and cosine, with magnitude applied) for
    /// all pairs at a position. They may be reused across heads.
    pub fn coefficients(&self, position: usize, inverse: bool, out: &mut [(f32, f32)]) {
        assert_eq!(out.len(), self.inverse_frequencies.len());
        let (sign, scale) = if inverse { (-1.0, 1.0 / self.magnitude) } else { (1.0, self.magnitude) };
        for (frequency, coeff) in self.inverse_frequencies.iter().zip(out) {
            let (sin, cos) = (position as f32 * frequency).sin_cos();
            *coeff = (sin * sign * scale, cos * scale);
        }
    }

    /// Apply precalculated coefficients of this rope to a head.
    pub fn apply_coefficients(&self, head: &mut [f32], coefficients: &[(f32, f32)]) {
        assert_eq!(coefficients.len(), self.inverse_frequencies.len());
        for (i, &(sin, cos)) in coefficients.iter().enumerate() {
            let (x, y) = self.pair(i);
            let (a, b) = (head[x], head[y]);
            head[x] = a * cos - b * sin;
            head[y] = a * sin + b * cos;
        }
    }

    fn rotate(&self, head: &mut [f32], position: usize, sign: f32) {
        let scale: f32 = if sign > 0.0 { self.magnitude } else { 1.0 / self.magnitude };
        for (i, frequency) in self.inverse_frequencies.iter().enumerate() {
            let angle: f32 = position as f32 * frequency;
            let (sin, cos) = angle.sin_cos();
            let (sin, cos): (f32, f32) = (sin * sign * scale, cos * scale);
            let (x, y) = self.pair(i);
            let (a, b) = (head[x], head[y]);
            head[x] = a * cos - b * sin;
            head[y] = a * sin + b * cos;
        }
    }
}
