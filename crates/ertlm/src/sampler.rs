use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};

use ertlm_compute::Ops;
use ertlm_gguf::GGUFSplit;
use serde::{Deserialize, Serialize};

use crate::errors::EngineError;

/// How the next token is chosen from the logits.
///
/// The steps run in this order: penalties, temperature, top-k, min-p, top-p,
/// each on what the one before left. A temperature of 0 picks the most
/// likely token (after penalties).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplerConfig {
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens; 0 keeps all.
    pub top_k: usize,
    /// Keep the most likely tokens whose probabilities add up to `top_p`; 1
    /// keeps all, 0 only the most likely one.
    pub top_p: f32,
    /// Drop tokens less likely than `min_p` times the most likely one; 0 keeps all.
    pub min_p: f32,
    /// Subtracted from the logit of every token already generated.
    pub presence_penalty: f32,
    /// Subtracted once per earlier occurrence of a token.
    pub frequency_penalty: f32,
    /// Divides positive (multiplies negative) logits of tokens already seen; 1 is none.
    pub repetition_penalty: f32,
    /// Fixed seed for repeatable sampling; `None` draws one at random.
    pub seed: Option<u64>,
}

/// The splitmix64 generator: small, fast, and good enough to sample tokens.
#[derive(Clone, Debug)]
pub struct Random {
    state: u64,
}

/// Picks tokens according to a [`SamplerConfig`].
#[derive(Clone, Debug)]
pub struct Sampler {
    config: SamplerConfig,
    random: Random,
    /// The weight of every token at the last draw (kept for its memory).
    weights: Vec<f32>,
    /// The candidates of the last top-k (kept for their memory).
    candidates: Vec<(u32, f32)>,
    /// The logits of the last large top-k, the others at minus infinity
    /// (kept for their memory).
    masked: Vec<f32>,
}

impl Default for SamplerConfig {
    fn default() -> SamplerConfig {
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
}

impl SamplerConfig {
    /// Greedy decoding: always the most likely token.
    pub fn greedy() -> SamplerConfig {
        SamplerConfig { temperature: 0.0, ..SamplerConfig::default() }
    }

    /// Where a model's makers recommend nothing: the unlikely tokens left out, whose
    /// probabilities a quantized model gets wrong the most. (It is also faster: only 40
    /// tokens are sorted and drawn from.)
    pub fn recommended() -> SamplerConfig {
        SamplerConfig { top_k: 40, top_p: 0.95, min_p: 0.05, ..SamplerConfig::default() }
    }

    /// What a model file recommends (`general.sampling.*`, as llama.cpp reads it). A file that
    /// says something is taken at its word: what it leaves out truncates nothing. One that
    /// says nothing gets [`SamplerConfig::recommended`].
    pub fn of_model(split: &GGUFSplit) -> Result<SamplerConfig, EngineError> {
        const PREFIX: &str = "general.sampling.";
        let number = |key: &str| -> Result<Option<f64>, EngineError> {
            let Some(value) = split.get(&format!("{PREFIX}{key}")) else { return Ok(None) };
            value.as_f64().map(Some).ok_or_else(|| EngineError::Invalid(format!("{PREFIX}{key} is not a number")))
        };
        let [temperature, top_k, top_p, min_p] = ["temp", "top_k", "top_p", "min_p"].map(number);
        let repetition = number("penalty_repeat")?;
        let (temperature, top_k, top_p, min_p) = (temperature?, top_k?, top_p?, min_p?);
        if [temperature, top_k, top_p, min_p, repetition].iter().all(Option::is_none) {
            return Ok(SamplerConfig::recommended());
        }
        let usual = SamplerConfig::default();
        let or = |value: Option<f64>, usual: f32| value.map_or(usual, |value| value as f32);
        let config = SamplerConfig {
            temperature: or(temperature, usual.temperature),
            // (0 and less keep all.)
            top_k: top_k.map_or(usual.top_k, |k| k as usize),
            top_p: or(top_p, usual.top_p),
            min_p: or(min_p, usual.min_p),
            repetition_penalty: or(repetition, usual.repetition_penalty),
            ..usual
        };
        config.validate().map_err(|e| EngineError::Invalid(format!("{PREFIX}*: {e}")))?;
        Ok(config)
    }

    pub(crate) fn uses_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repetition_penalty != 1.0
    }

    /// Whether every value is in its valid range.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(format!("temperature {} must be a finite number >= 0", self.temperature));
        }
        if !(0.0..=1.0).contains(&self.top_p) {
            return Err(format!("top_p {} must be in [0, 1]", self.top_p));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(format!("min_p {} must be in [0, 1]", self.min_p));
        }
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0) {
            return Err(format!("repetition_penalty {} must be > 0", self.repetition_penalty));
        }
        if !self.presence_penalty.is_finite() || !self.frequency_penalty.is_finite() {
            return Err("penalties must be finite".into());
        }
        Ok(())
    }
}

impl Random {
    pub fn new(seed: u64) -> Random {
        Random { state: seed }
    }

    /// A generator seeded from the operating system's randomness.
    pub fn from_entropy() -> Random {
        Random::new(RandomState::new().hash_one(0u64))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z: u64 = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Sampler {
    /// Tokens whose weights are added together when a token is drawn.
    const BLOCK: usize = 4096;
    /// Buckets of the nucleus search, [`Sampler::BUCKETS_PER_UNIT`] per unit
    /// of `ln` of the weight; the last takes every smaller weight.
    const BUCKETS: usize = 512;
    const BUCKETS_PER_UNIT: f32 = 8.0;

    pub fn new(config: SamplerConfig) -> Sampler {
        let random: Random = match config.seed {
            Some(seed) => Random::new(seed),
            None => Random::from_entropy(),
        };
        Sampler { config, random, weights: Vec::new(), candidates: Vec::new(), masked: Vec::new() }
    }

    pub fn config(&self) -> &SamplerConfig {
        &self.config
    }

    /// Choose the next token. `history` holds the tokens penalties apply to;
    /// `logits` is modified.
    ///
    /// Each step works on what the step before left: top-k keeps the most
    /// likely tokens, min-p those at least `min_p` times as likely as the
    /// most likely one, and top-p the most likely of the rest whose
    /// probabilities, among that rest, reach `top_p`. Where top-k or top-p
    /// must choose among equally likely tokens (0.0 and -0.0 are one
    /// logit), those of the lower ids stay. An infinite logit is certain:
    /// the first is chosen. NaN logits are never chosen while another
    /// exists.
    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        self.try_sample(logits, history).unwrap_or(0)
    }

    /// As [`Sampler::sample`], or `None` when there is nothing to choose
    /// from: no logit at all, or none that is a number above minus
    /// infinity (what a model computes from broken weights or state).
    pub fn try_sample(&mut self, logits: &mut [f32], history: &[u32]) -> Option<u32> {
        if self.config.uses_penalties() && !history.is_empty() {
            let mut counts = HashMap::new();
            for &id in history {
                *counts.entry(id).or_default() += 1;
            }
            return self.sample_counted(logits, Some(&counts));
        }
        self.sample_counted(logits, None)
    }

    pub(crate) fn sample_counted(&mut self, logits: &mut [f32], counts: Option<&HashMap<u32, usize>>) -> Option<u32> {
        if let Some(counts) = counts {
            self.apply_penalties(logits, counts);
        }
        let top_k = self.config.top_k;
        let truncate = top_k > 0 && top_k < logits.len();
        if truncate && (2..=Self::FEW).contains(&top_k) && self.config.temperature > 0.0 && self.config.top_p > 0.0 {
            // The best candidate also gives the maximum. Avoid a second
            // sweep of the vocabulary when the retained set is small.
            Self::most_likely(logits, top_k, &mut self.candidates);
            return self.sample_few();
        }
        let max = Ops::largest(logits);
        if max == f32::NEG_INFINITY {
            return None;
        }
        if self.config.temperature == 0.0 || max == f32::INFINITY {
            return Some(Ops::first(logits, max));
        }
        if top_k == 1 || self.config.top_p == 0.0 {
            // A non-greedy draw advances the generator even for a singleton.
            self.random.next_u64();
            return Some(Ops::first(logits, max));
        }
        if !truncate {
            return Some(self.sample_all(logits, max));
        }
        // A large top-k uses the full sampler with zero weight elsewhere.
        Self::most_likely(logits, top_k, &mut self.candidates);
        let mut masked = std::mem::take(&mut self.masked);
        masked.clear();
        masked.resize(logits.len(), f32::NEG_INFINITY);
        for (id, logit) in &self.candidates {
            masked[*id as usize] = *logit;
        }
        let token = self.sample_all(&masked, max);
        self.masked = masked;
        Some(token)
    }

    /// The largest top-k whose tokens are sorted to draw from them.
    const FEW: usize = 256;

    /// The `top_k` most likely tokens of `logits` with their logits, into
    /// `kept` (in no particular order): of equally likely tokens those of
    /// the lower ids, and never one whose logit is NaN or minus infinity
    /// (fewer are kept if there are not `top_k` others).
    ///
    /// One pass, with room for twice `top_k` candidates: a token enters
    /// while it is more likely than the least likely one kept, and a full
    /// buffer is cut to its best `top_k`, which sets that bar. A cut removes
    /// `top_k` candidates, so the pass takes time in proportion to the
    /// logits whatever their order and whatever `top_k`. (Keeping exactly
    /// `top_k` and looking for the least likely at each replacement took
    /// `top_k` steps per replacement: 4 ms for 150,000 logits in ascending
    /// order at a top-k of 40, and seconds at a top-k in the thousands.)
    pub fn most_likely(logits: &[f32], top_k: usize, kept: &mut Vec<(u32, f32)>) {
        kept.clear();
        if top_k == 0 {
            return;
        }
        let mut bar = f32::NEG_INFINITY;
        let room = top_k.saturating_mul(2);
        for (index, group) in logits.chunks(Self::LANES).enumerate() {
            // The bar only rises. A tie later in the scan has a higher
            // token id. Test an entire group before branching per logit.
            if Self::skip(group, |v| v > bar) {
                continue;
            }
            for (offset, &value) in group.iter().enumerate() {
                if value > bar {
                    kept.push(((index * Self::LANES + offset) as u32, value));
                    if kept.len() >= room {
                        kept.select_nth_unstable_by(top_k - 1, Self::more_likely);
                        kept.truncate(top_k);
                        bar = kept[top_k - 1].1;
                    }
                }
            }
        }
        if kept.len() > top_k {
            kept.select_nth_unstable_by(top_k - 1, Sampler::more_likely);
            kept.truncate(top_k);
        }
    }

    const LANES: usize = 32;

    // A fixed-width reduction allows vector comparisons without a branch
    // per lane. Inspect an incomplete final group in the caller.
    #[inline(always)]
    fn skip(group: &[f32], test: impl Fn(f32) -> bool) -> bool {
        if group.len() != Self::LANES {
            return false;
        }
        let mut found = false;
        for &value in &group[..Self::LANES] {
            found |= test(value);
        }
        !found
    }

    /// The order of tokens with their logits (none NaN): the more likely
    /// first, equally likely ones by id.
    fn more_likely(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0))
    }

    /// The sum of `weights`, in eight lanes (one running sum would wait for
    /// each addition before the next).
    fn mass(weights: &[f32]) -> f64 {
        let mut lanes: [f64; 8] = [0.0; 8];
        let (chunks, rest) = weights.as_chunks::<8>();
        for chunk in chunks {
            for (lane, w) in lanes.iter_mut().zip(chunk) {
                *lane += *w as f64;
            }
        }
        lanes.iter().sum::<f64>() + rest.iter().map(|w| *w as f64).sum::<f64>()
    }

    /// A draw among the candidates, few enough to sort.
    fn sample_few(&mut self) -> Option<u32> {
        let c = &self.config;
        let kept = &mut self.candidates;
        kept.sort_unstable_by(Self::more_likely);
        let &(first, max) = kept.first()?;
        if max == f32::INFINITY {
            return Some(first);
        }
        // In f64, where dividing by a tiny temperature cannot overflow.
        let temperature = c.temperature as f64;
        let mut storage = [0.0; Self::FEW];
        let mut weights = &mut storage[..kept.len()];
        for (w, &(_, logit)) in weights.iter_mut().zip(kept.iter()) {
            *w = ((logit as f64 - max as f64) / temperature).exp();
        }
        // min-p: the first token has weight 1.
        let floor: f64 = c.min_p as f64;
        if floor == 1.0 {
            weights = &mut weights[..kept.partition_point(|&(_, logit)| logit == max)];
        } else {
            let count = weights.iter().position(|w| *w < floor).unwrap_or(weights.len()).max(1);
            weights = &mut weights[..count];
        }
        // top-p, among what min-p left.
        if c.top_p < 1.0 {
            let target: f64 = c.top_p as f64 * weights.iter().sum::<f64>();
            let mut mass: f64 = 0.0;
            let mut count: usize = 0;
            for w in weights.iter() {
                if count > 0 && mass >= target {
                    break;
                }
                mass += w;
                count += 1;
            }
            weights = &mut weights[..count];
        }
        let mut target: f64 = self.random.next_f64() * weights.iter().sum::<f64>();
        for (candidate, w) in kept.iter().zip(weights.iter()) {
            if target < *w {
                return Some(candidate.0);
            }
            target -= w;
        }
        Some(kept[weights.len() - 1].0)
    }

    /// A draw among every token: the weights of all of them in one pass,
    /// without sorting them.
    fn sample_all(&mut self, logits: &[f32], max: f32) -> u32 {
        let (temperature, floor, top_p) = (self.config.temperature, self.config.min_p, self.config.top_p);
        self.weights.resize(logits.len(), 0.0);
        // Weights relative to the most likely token's 1; min-p drops those
        // under `min_p`, and NaN has none. (A tiny temperature divides to
        // minus infinity, whose weight is 0, or to 0 for the most likely
        // tokens.)
        if floor == 1.0 {
            for (w, &l) in self.weights.iter_mut().zip(logits) {
                *w = if l == max { 1.0 } else { 0.0 };
            }
        } else if temperature > f32::MAX / 128.0 {
            // Opposite finite extremes can overflow the subtraction before
            // a large temperature brings the scaled difference back into range.
            for (w, &l) in self.weights.iter_mut().zip(logits) {
                let weight = ((f64::from(l) - f64::from(max)) / f64::from(temperature)).exp() as f32;
                *w = if weight >= floor { weight } else { 0.0 };
            }
        } else if floor > 0.0 {
            // For a normal floor with exponent e, a scaled logit no larger
            // than (e - 3) ln 2 has weight at most 2^e / 8. This leaves
            // ample room for rounding. With a subnormal floor the cutoff
            // falls below EXP_MIN, where Ops::exp returns zero.
            let exponent = (floor.to_bits() >> 23) as i32 - 127;
            let cutoff = (exponent - 3) as f32 * std::f32::consts::LN_2;
            for (dst, src) in self.weights.chunks_mut(Self::LANES).zip(logits.chunks(Self::LANES)) {
                if Self::skip(src, |v| (v - max) / temperature > cutoff) {
                    dst.fill(0.0);
                } else {
                    Self::fill_weights(dst, src, max, temperature, floor);
                }
            }
        } else {
            Self::fill_weights(&mut self.weights, logits, max, temperature, floor);
        }
        if top_p < 1.0 {
            self.keep_nucleus(logits, max);
        }
        // The token at a uniformly drawn point of the total weight: first
        // its block, then the token in it.
        let blocks: Vec<f64> = self.weights.chunks(Sampler::BLOCK).map(Sampler::mass).collect();
        let mut target: f64 = self.random.next_f64() * blocks.iter().sum::<f64>();
        // The last token with a weight before the point, should rounding
        // leave the point just past a block or the last token.
        let mut last: usize = Ops::first(logits, max) as usize;
        for (b, mass) in blocks.iter().enumerate().filter(|(_, mass)| **mass > 0.0) {
            let start: usize = b * Sampler::BLOCK;
            let block: &[f32] = &self.weights[start..(start + Sampler::BLOCK).min(self.weights.len())];
            if target >= *mass {
                target -= mass;
                last = block.iter().rposition(|w| *w > 0.0).map_or(last, |i| start + i);
                continue;
            }
            for (i, w) in block.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                if target < *w as f64 {
                    return (start + i) as u32;
                }
                target -= *w as f64;
                last = start + i;
            }
            break;
        }
        last as u32
    }

    #[inline(always)]
    fn fill_weights(dst: &mut [f32], logits: &[f32], max: f32, temperature: f32, floor: f32) {
        for (w, &l) in dst.iter_mut().zip(logits) {
            let weight = Ops::exp((l - max) / temperature);
            *w = if weight >= floor { weight } else { 0.0 };
        }
    }

    /// Top-p over `self.weights`: set to 0 every weight outside the most
    /// likely tokens whose weights reach `top_p` of the total. The tokens
    /// are put in buckets by how far their logits are under the largest;
    /// only the bucket the boundary falls in is sorted.
    fn keep_nucleus(&mut self, logits: &[f32], max: f32) {
        // Buckets per unit of logit. (Past f32's range for a tiny
        // temperature: the most likely tokens' NaN is bucket 0, every
        // other token's infinity the last bucket.)
        let scale: f32 = Sampler::BUCKETS_PER_UNIT / self.config.temperature;
        let bucket = |l: f32| -> usize { (((max - l) * scale) as u32).min((Sampler::BUCKETS - 1) as u32) as usize };
        let mut mass: [f64; Sampler::BUCKETS] = [0.0; Sampler::BUCKETS];
        for (w, l) in self.weights.iter().zip(logits).filter(|(w, _)| **w > 0.0) {
            mass[bucket(*l)] += *w as f64;
        }
        let target: f64 = self.config.top_p as f64 * mass.iter().sum::<f64>();
        // The first bucket with which the mass reaches the target.
        let mut before: f64 = 0.0;
        let mut boundary: usize = Sampler::BUCKETS - 1;
        for (b, m) in mass.iter().enumerate() {
            if before + m >= target {
                boundary = b;
                break;
            }
            before += m;
        }
        // Less likely buckets go; the boundary bucket's tokens are listed.
        let mut edge: Vec<(u32, f32)> = Vec::new();
        for (i, (w, l)) in self.weights.iter_mut().zip(logits).enumerate().filter(|(_, (w, _))| **w > 0.0) {
            let b: usize = bucket(*l);
            if b > boundary {
                *w = 0.0;
            } else if b == boundary {
                edge.push((i as u32, *l));
            }
        }
        // Of those, the most likely stay until the target is reached (the
        // first always: the target is not reached before it).
        // Two distinct logits can round to the same exponential weight.
        // Rank by the original logits, exactly as the top-k step does.
        edge.sort_unstable_by(Sampler::more_likely);
        for (count, (i, _)) in edge.iter().enumerate() {
            let weight = &mut self.weights[*i as usize];
            if count > 0 && before >= target {
                *weight = 0.0;
            } else {
                before += *weight as f64;
            }
        }
    }

    fn apply_penalties(&self, logits: &mut [f32], counts: &HashMap<u32, usize>) {
        let c = &self.config;
        for (&token, &count) in counts {
            let Some(logit) = logits.get_mut(token as usize) else { continue };
            if c.repetition_penalty != 1.0 {
                *logit = if *logit > 0.0 { *logit / c.repetition_penalty } else { *logit * c.repetition_penalty };
            }
            *logit -= c.presence_penalty + c.frequency_penalty * count as f32;
        }
    }

    /// The index of the largest logit (the first of equals; NaN is never
    /// the largest, and 0 when there is no other value).
    pub fn argmax(logits: &[f32]) -> u32 {
        Ops::first(logits, Ops::largest(logits))
    }
}
