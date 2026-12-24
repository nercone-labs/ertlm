//! Hashed n-gram embeddings (Qwen4's per-layer embeddings, "PLE").
//!
//! Each token looks up `heads` rows of one shared table. Head `h` belongs to
//! the n-grams of one length `n` (2 to `ngram`; `heads_per_ngram` heads per
//! length) and reads row
//!
//! ```text
//! mixed = (t[0] * m[0]) ^ (t[1] * m[1]) ^ ... ^ (t[n - 1] * m[n - 1])     (wrapping u64)
//! row   = mixed % sizes[h] + offsets[h]
//! ```
//!
//! where `t[0]` is the token and `t[j]` the token `j` places before it. A
//! predecessor before the start of the sequence, an end-of-text token, and
//! every predecessor before either, read as the end-of-text token. (The
//! token's own end-of-text does not cut its context.)

use crate::errors::EngineError;

/// The hash of an n-gram embedding table.
#[derive(Clone, Debug)]
pub struct NgramHash {
    /// The longest n-gram.
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub eos: u32,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
}

impl NgramHash {
    /// The most heads accepted (and the longest n-gram), far above any model's.
    pub const MAX_HEADS: usize = 1024;
    pub const MAX_NGRAM: usize = 64;

    /// Check the sizes alone (before [`NgramHash::heads`] may be called).
    pub fn validate_shape(&self) -> Result<(), EngineError> {
        if self.ngram < 2 || self.ngram > NgramHash::MAX_NGRAM {
            return Err(EngineError::Invalid(format!("n-gram size {}", self.ngram)));
        }
        let heads: Option<usize> = (self.ngram - 1).checked_mul(self.heads_per_ngram);
        if heads.is_none_or(|h| h == 0 || h > NgramHash::MAX_HEADS) {
            return Err(EngineError::Invalid(format!("{} n-gram heads per length", self.heads_per_ngram)));
        }
        Ok(())
    }

    /// Check the parameters against each other; `rows` is the table's size.
    pub fn validate(&self, rows: u64) -> Result<(), EngineError> {
        self.validate_shape()?;
        let heads: usize = self.heads();
        if self.multipliers.len() < self.ngram || self.offsets.len() < heads || self.sizes.len() < heads {
            return Err(EngineError::Invalid(format!(
                "{} multipliers, {} offsets and {} sizes for {heads} heads of n-grams up to {}",
                self.multipliers.len(),
                self.offsets.len(),
                self.sizes.len(),
                self.ngram
            )));
        }
        for h in 0..heads {
            let (offset, size) = (self.offsets[h], self.sizes[h]);
            if size == 0 || offset.checked_add(size).is_none_or(|end| end > rows) {
                return Err(EngineError::Invalid(format!("n-gram head {h} reads rows {offset} + {size} of {rows}")));
            }
        }
        // Every range is now within `rows`, so the sums below cannot overflow.
        for h in 0..heads {
            let (offset, size) = (self.offsets[h], self.sizes[h]);
            for g in h + 1..heads {
                if offset < self.offsets[g] + self.sizes[g] && self.offsets[g] < offset + size {
                    return Err(EngineError::Invalid(format!("n-gram heads {h} and {g} share rows")));
                }
            }
        }
        Ok(())
    }

    /// Rows looked up per token: `(ngram - 1) * heads_per_ngram` (after
    /// [`NgramHash::validate_shape`]).
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// The rows of `token`, preceded by `previous` (oldest first; only the
    /// last `ngram - 1` are read).
    pub fn rows(&self, token: u32, previous: &[u32]) -> Vec<u64> {
        let mut context: Vec<u64> = Vec::with_capacity(self.ngram);
        context.push(token as u64);
        let mut cut: bool = false;
        for back in 1..self.ngram {
            let before: Option<u32> = previous.len().checked_sub(back).map(|i| previous[i]);
            cut = cut || before.is_none_or(|t| t == self.eos);
            context.push(if cut { self.eos as u64 } else { before.unwrap_or(self.eos) as u64 });
        }
        let mut rows: Vec<u64> = Vec::with_capacity(self.heads());
        for n in 2..=self.ngram {
            let mut mixed: u64 = context[0].wrapping_mul(self.multipliers[0]);
            for j in 1..n {
                mixed ^= context[j].wrapping_mul(self.multipliers[j]);
            }
            for g in 0..self.heads_per_ngram {
                let h: usize = (n - 2) * self.heads_per_ngram + g;
                rows.push(mixed % self.sizes[h] + self.offsets[h]);
            }
        }
        rows
    }
}

/// DeepSeek V4.1's Engram hash: [`NgramHash`]'s mixing over tokens mapped
/// to compressed ids (`token_map`), with one set of constants per module.
///
/// A token outside the map (or mapped to -1), and a position before the
/// sequence, is "dead": from the first dead one on (the token itself
/// included) every place of the n-gram reads `token_map[pad]`.
///
/// [`EngramHash::validate`] must accept the parameters before `heads` or
/// `rows` is used. It is stricter than llama.cpp: map values below -1 and a
/// dead pad are refused (llama.cpp would hash the pad as a huge id).
#[derive(Clone, Debug)]
pub struct EngramHash {
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub token_map: Vec<i64>,
    pub pad: usize,
    /// Per module: `ngram` multipliers, and `heads()` offsets and sizes.
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
    pub modules: usize,
}

impl EngramHash {
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Check the parameters; `rows` is the table's size.
    pub fn validate(&self, rows: u64) -> Result<(), EngineError> {
        let invalid = |m: String| Err(EngineError::Invalid(m));
        if self.ngram < 2 || self.ngram > NgramHash::MAX_NGRAM || self.modules == 0 {
            return invalid(format!("Engram of {}-grams in {} modules", self.ngram, self.modules));
        }
        let heads: Option<usize> = (self.ngram - 1).checked_mul(self.heads_per_ngram);
        if heads.is_none_or(|h| h == 0 || h > NgramHash::MAX_HEADS) || self.modules > NgramHash::MAX_HEADS {
            return invalid(format!("{} Engram heads per length", self.heads_per_ngram));
        }
        let heads: usize = self.heads();
        if self.multipliers.len() != self.modules * self.ngram
            || self.offsets.len() != self.modules * heads
            || self.sizes.len() != self.modules * heads
        {
            return invalid("Engram constants of the wrong length".into());
        }
        if self.pad >= self.token_map.len() || self.token_map.iter().any(|t| *t < -1) || self.token_map[self.pad] < 0 {
            return invalid(format!("Engram pad {} of a map of {}", self.pad, self.token_map.len()));
        }
        for (offset, size) in self.offsets.iter().zip(&self.sizes) {
            // The reference hashes modulo the size; 0 or 1 cannot be a bucket count.
            if *size < 2 || offset.checked_add(*size).is_none_or(|end| end > rows) {
                return invalid(format!("Engram head reads rows {offset} + {size} of {rows}"));
            }
        }
        Ok(())
    }

    /// The rows of `token` for module `module`, preceded by `previous` (oldest first).
    pub fn rows(&self, module: usize, token: u32, previous: &[u32]) -> Vec<u64> {
        let heads: usize = self.heads();
        let multipliers: &[u64] = &self.multipliers[module * self.ngram..(module + 1) * self.ngram];
        let offsets: &[u64] = &self.offsets[module * heads..(module + 1) * heads];
        let sizes: &[u64] = &self.sizes[module * heads..(module + 1) * heads];
        let map = |t: Option<u32>| -> Option<u64> {
            t.and_then(|t| self.token_map.get(t as usize)).filter(|c| **c >= 0).map(|c| *c as u64)
        };
        let pad: u64 = self.token_map[self.pad] as u64;
        let mut blocked: bool = false;
        let mut tokens: Vec<u64> = Vec::with_capacity(self.ngram);
        for back in 0..self.ngram {
            let t: Option<u32> =
                if back == 0 { Some(token) } else { previous.len().checked_sub(back).map(|i| previous[i]) };
            let c: Option<u64> = map(t);
            blocked = blocked || c.is_none();
            tokens.push(if blocked { pad } else { c.unwrap_or(pad) });
        }
        let mut rows: Vec<u64> = Vec::with_capacity(heads);
        let mut rolling: u64 = tokens[0].wrapping_mul(multipliers[0]);
        for o in 1..self.ngram {
            rolling ^= tokens[o].wrapping_mul(multipliers[o]);
            for g in 0..self.heads_per_ngram {
                let h: usize = (o - 1) * self.heads_per_ngram + g;
                rows.push(rolling % sizes[h] + offsets[h]);
            }
        }
        rows
    }
}
