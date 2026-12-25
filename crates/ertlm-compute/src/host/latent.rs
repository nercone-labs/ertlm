//! DeepSeek V4's attention: one shared key/value head over a sliding window
//! of recent positions and over compressed blocks of the whole sequence.
//!
//! Each layer keeps the keys of the last `window` positions. A layer with a
//! compression ratio `r` also keeps one compressed key per complete block of
//! `r` positions (block `b` is `b * r .. (b + 1) * r`, complete and visible
//! from position `(b + 1) * r - 1` on):
//!
//! ```text
//! key_b[c] = sum_j softmax_j(score_j[c]) * kv_j[c]       (per channel, over the block's rows)
//! key_b    = rope(rms_norm(key_b) * norm, at position b * r)
//! ```
//!
//! where `kv_j` and `score_j` are projections of the layer's input and
//! `score_j` also gets a learnt bias for the row's place in its block
//! (`ape[j % r]`). With `r = 4` the compression overlaps: a block reads the
//! first half of the previous block's rows and the second half of its own (8
//! rows; the first block has no previous one). With `r = 128` it does not.
//!
//! At `r = 128` a token attends to every visible compressed key. At `r = 4` an
//! indexer chooses `top_k` of them: its keys are compressed the same way from
//! their own projections, and a token scores block `b` as
//! `sum_h w[h] * relu(q[h] · key_b)`. Without compression a layer attends to
//! the window alone.
//!
//! The attention has one learnt "sink" logit per head that only enlarges the
//! softmax's denominator; values are the keys. The reference is llama.cpp's
//! `src/models/deepseek4.cpp` and `src/llama-kv-cache-dsv4.cpp`. Keys are kept
//! in f16, as llama.cpp's caches keep them.
//!
//! The state is on the host: the compression is a few hundred values per
//! token, and both backends run it here (the GPU reads its inputs back).

use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

use crate::error::ComputeError;
use crate::host::kernels::HostKernels;
use crate::host::ops::Ops;
use crate::rope::Rope;

/// A compressor's constants.
#[derive(Clone, Debug)]
pub struct CompressorParams {
    pub ratio: usize,
    /// Overlapping blocks (the projections are twice as wide).
    pub overlap: bool,
    /// Values of a compressed key.
    pub dim: usize,
    /// `ratio` rows of the projection width.
    pub ape: Vec<f32>,
    pub norm: Vec<f32>,
    pub eps: f32,
    pub rope: Rope,
}

/// The indexer that chooses compressed keys.
#[derive(Clone, Debug)]
pub struct IndexerParams {
    pub heads: usize,
    pub top_k: usize,
    pub compressor: CompressorParams,
}

/// One layer's attention constants.
#[derive(Clone, Debug)]
pub struct LatentParams {
    pub heads: usize,
    pub dim: usize,
    pub window: usize,
    /// Per head.
    pub sinks: Vec<f32>,
    pub compressor: Option<CompressorParams>,
    pub indexer: Option<IndexerParams>,
}

/// The inputs of `n` new tokens (host values).
pub struct LatentInputs<'a> {
    pub n: usize,
    pub start: usize,
    /// `n` rows of `heads * dim`, normalized and rotated.
    pub queries: &'a [f32],
    /// `n` rows of `dim`, normalized and rotated: the keys (and values).
    pub keys: &'a [f32],
    /// The compressor's projections: `n` rows of its width each.
    pub compress: Option<(&'a [f32], &'a [f32])>,
    /// The indexer's compressor projections, its queries (`n` rows of
    /// `heads * dim`, rotated) and head weights (`n` rows of `heads`).
    pub index: Option<IndexInputs<'a>>,
}

pub struct IndexInputs<'a> {
    pub kv: &'a [f32],
    pub score: &'a [f32],
    pub queries: &'a [f32],
    pub weights: &'a [f32],
}

/// A compressor's rows since its last complete block.
#[derive(Clone, Debug, Default)]
struct Compressor {
    /// The current block's rows: projections, then scores (with `ape`).
    kv: Vec<f32>,
    score: Vec<f32>,
    /// The previous complete block's rows (overlapping compressors only).
    previous_kv: Vec<f32>,
    previous_score: Vec<f32>,
    /// Compressed keys so far, f16.
    keys: Vec<f16>,
}

/// One layer's keys: the window, and the compressed keys.
#[derive(Clone, Debug)]
pub struct LatentCache {
    dim: usize,
    window: usize,
    /// `rows` rows (the window, or the sequence's capacity if it is
    /// smaller), position `p` at row `p % rows`.
    raw: Vec<f16>,
    rows: usize,
    length: usize,
    compressor: Option<Compressor>,
    indexer: Option<Compressor>,
}

impl CompressorParams {
    /// Values of a projection row.
    pub fn width(&self) -> usize {
        if self.overlap { 2 * self.dim } else { self.dim }
    }

    pub fn validate(&self) -> Result<(), ComputeError> {
        if self.ratio < 2
            || self.dim == 0
            || self.ape.len() != self.ratio * self.width()
            || self.norm.len() != self.dim
            || self.rope.offset + self.rope.dimensions > self.dim
        {
            return Err(ComputeError::Invalid(format!("compressor of ratio {} over {} values", self.ratio, self.dim)));
        }
        Ok(())
    }
}

impl LatentParams {
    pub fn validate(&self) -> Result<(), ComputeError> {
        if self.heads == 0 || self.dim == 0 || self.window == 0 || self.sinks.len() != self.heads {
            return Err(ComputeError::Invalid(format!(
                "latent attention of {} heads of {} with a window of {}",
                self.heads, self.dim, self.window
            )));
        }
        if let Some(c) = &self.compressor {
            c.validate()?;
            if c.dim != self.dim {
                return Err(ComputeError::Invalid("compressed keys of another size than the keys".into()));
            }
        }
        if let Some(ix) = &self.indexer {
            ix.compressor.validate()?;
            let ratio: Option<usize> = self.compressor.as_ref().map(|c| c.ratio);
            if ix.heads == 0 || ix.top_k == 0 || ratio != Some(ix.compressor.ratio) {
                return Err(ComputeError::Invalid("indexer without a compressor of the same ratio".into()));
            }
        }
        Ok(())
    }
}

impl Compressor {
    /// Add one row (at `position`); returns the compressed key if the row
    /// completes a block.
    fn push(&mut self, p: &CompressorParams, kv: &[f32], score: &[f32], position: usize) -> Option<Vec<f32>> {
        let w: usize = p.width();
        let at: usize = position % p.ratio;
        self.kv.extend_from_slice(kv);
        self.score.extend(score.iter().zip(&p.ape[at * w..(at + 1) * w]).map(|(s, a)| s + a));
        if at + 1 < p.ratio {
            return None;
        }
        let d: usize = p.dim;
        let mut key: Vec<f32> = vec![0.0; d];
        for (c, k) in key.iter_mut().enumerate() {
            // The rows of the block, as (value, score) for channel c.
            let mut rows: Vec<(f32, f32)> = Vec::with_capacity(2 * p.ratio);
            if p.overlap {
                for j in 0..self.previous_kv.len() / w {
                    rows.push((self.previous_kv[j * w + c], self.previous_score[j * w + c]));
                }
                for j in 0..p.ratio {
                    rows.push((self.kv[j * w + d + c], self.score[j * w + d + c]));
                }
            } else {
                for j in 0..p.ratio {
                    rows.push((self.kv[j * w + c], self.score[j * w + c]));
                }
            }
            let max: f32 = rows.iter().map(|(_, s)| *s).fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = rows.iter().map(|(_, s)| (s - max).exp()).sum();
            *k = rows.iter().map(|(v, s)| v * (s - max).exp()).sum::<f32>() / total;
        }
        Ops::rms_norm_in_place(&mut key, &p.norm, p.eps);
        let block: usize = position / p.ratio;
        p.rope.apply(&mut key, block * p.ratio);
        if p.overlap {
            self.previous_kv = std::mem::take(&mut self.kv);
            self.previous_score = std::mem::take(&mut self.score);
        } else {
            self.kv.clear();
            self.score.clear();
        }
        self.keys.extend(key.iter().map(|v| f16::from_f32(*v)));
        Some(key)
    }

    fn key(&self, b: usize, dim: usize) -> &[f16] {
        &self.keys[b * dim..(b + 1) * dim]
    }
}

impl LatentCache {
    /// The cache of a sequence of at most `capacity` positions; refused if
    /// the size of its window cannot be expressed. (Memory is taken as
    /// positions are stored, and refused there.)
    pub fn new(p: &LatentParams, capacity: usize) -> Result<LatentCache, ComputeError> {
        let rows: usize = p.window.min(capacity).max(1);
        rows.checked_mul(p.dim)
            .ok_or_else(|| ComputeError::Invalid("latent attention window size overflows".into()))?;
        // The rows are taken as positions are stored (see `store`): a
        // sequence pays for the window it uses, whatever a model declares.
        Ok(LatentCache {
            dim: p.dim,
            window: p.window,
            raw: Vec::new(),
            rows,
            length: 0,
            compressor: p.compressor.as_ref().map(|_| Compressor::default()),
            indexer: p.indexer.as_ref().map(|_| Compressor::default()),
        })
    }

    /// Keep the key of `position` (the next one) in the window, taking the
    /// memory of its row the first time the row is used.
    fn store(&mut self, position: usize, key: &[f32]) -> Result<(), ComputeError> {
        let d: usize = self.dim;
        let row: usize = position % self.rows;
        let end: usize = (row + 1) * d;
        if self.raw.len() < end {
            if self.raw.capacity() < end {
                // Twice the room held, as a vector grows, up to the window:
                // asked for only when the room is used up, so the keys
                // move a number of times that grows with the logarithm of
                // the positions, not with the positions.
                let target: usize = end.max(self.raw.capacity().saturating_mul(2)).min(self.rows * d);
                self.raw.try_reserve_exact(target - self.raw.len()).map_err(|_| {
                    ComputeError::OutOfMemory(format!("no memory for a window of {} keys of {d}", self.rows))
                })?;
            }
            self.raw.resize(end, f16::ZERO);
        }
        self.raw[row * d..end].convert_from_f32_slice(key);
        Ok(())
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Run `inputs.n` tokens: store their keys, compress what they complete,
    /// and return their attention outputs (`n` rows of `heads * dim`, still
    /// rotated).
    pub fn forward(
        &mut self,
        p: &LatentParams,
        inputs: &LatentInputs<'_>,
        kernels: &HostKernels,
    ) -> Result<Vec<f32>, ComputeError> {
        let (n, d, heads) = (inputs.n, p.dim, p.heads);
        let check = |ok: bool, what: &str| -> Result<(), ComputeError> {
            if ok { Ok(()) } else { Err(ComputeError::Invalid(format!("latent attention: {what}"))) }
        };
        check(inputs.start == self.length, "position out of step with the cache")?;
        check(inputs.queries.len() == n * heads * d && inputs.keys.len() == n * d, "query or key size")?;
        check(inputs.compress.is_some() == p.compressor.is_some(), "compressor inputs")?;
        check(inputs.index.is_some() == p.indexer.is_some(), "indexer inputs")?;
        if let (Some((kv, score)), Some(c)) = (inputs.compress, &p.compressor) {
            check(kv.len() == n * c.width() && score.len() == n * c.width(), "compressor input size")?;
        }
        if let (Some(ix), Some(ip)) = (&inputs.index, &p.indexer) {
            let w: usize = ip.compressor.width();
            check(
                ix.kv.len() == n * w
                    && ix.score.len() == n * w
                    && ix.queries.len() == n * ip.heads * ip.compressor.dim
                    && ix.weights.len() == n * ip.heads,
                "indexer input size",
            )?;
        }
        let mut out: Vec<f32> = vec![0.0; n * heads * d];
        for t in 0..n {
            let position: usize = inputs.start + t;
            check(position < self.rows || self.rows == self.window, "position beyond the sequence's capacity")?;
            self.store(position, &inputs.keys[t * d..(t + 1) * d])?;
            self.length += 1;
            if let (Some(state), Some(c), Some((kv, score))) = (&mut self.compressor, &p.compressor, inputs.compress) {
                let w: usize = c.width();
                state.push(c, &kv[t * w..(t + 1) * w], &score[t * w..(t + 1) * w], position);
            }
            if let (Some(state), Some(ip), Some(ix)) = (&mut self.indexer, &p.indexer, &inputs.index) {
                let w: usize = ip.compressor.width();
                state.push(&ip.compressor, &ix.kv[t * w..(t + 1) * w], &ix.score[t * w..(t + 1) * w], position);
            }
            let compressed: Vec<usize> = self.chosen(p, inputs, t, position, kernels);
            let extra: Vec<&[f16]> = compressed
                .iter()
                .map(|b| self.compressor.as_ref().expect("compressed keys exist").key(*b, d))
                .collect();
            let queries: &[f32] = &inputs.queries[t * heads * d..(t + 1) * heads * d];
            self.attend_all(p, position, queries, &extra, &mut out[t * heads * d..(t + 1) * heads * d], kernels);
        }
        Ok(out)
    }

    /// DeepSeek V4.1's form: store the `n` new keys and attend, for each
    /// token, to the window and to the compressed keys `extra(t)` gives (rows
    /// whose first `dim` values are the key).
    pub fn forward_with<'a>(
        &mut self,
        p: &LatentParams,
        start: usize,
        queries: &[f32],
        keys: &[f32],
        extra: &dyn Fn(usize) -> Vec<&'a [f16]>,
        kernels: &HostKernels,
    ) -> Result<Vec<f32>, ComputeError> {
        let (d, heads) = (p.dim, p.heads);
        let n: usize = keys.len() / d.max(1);
        if start != self.length || keys.len() != n * d || queries.len() != n * heads * d {
            return Err(ComputeError::Invalid("latent attention: input sizes or position".into()));
        }
        let mut out: Vec<f32> = vec![0.0; n * heads * d];
        for t in 0..n {
            let position: usize = start + t;
            if position >= self.rows && self.rows != self.window {
                return Err(ComputeError::Invalid("latent attention: position beyond the sequence's capacity".into()));
            }
            self.store(position, &keys[t * d..(t + 1) * d])?;
            self.length += 1;
            let rows: Vec<&[f16]> = extra(t);
            let queries: &[f32] = &queries[t * heads * d..(t + 1) * heads * d];
            self.attend_all(p, position, queries, &rows, &mut out[t * heads * d..(t + 1) * heads * d], kernels);
        }
        Ok(out)
    }

    /// Every head of one token over the window and `extra` keys.
    fn attend_all(
        &self,
        p: &LatentParams,
        position: usize,
        queries: &[f32],
        extra: &[&[f16]],
        out: &mut [f32],
        kernels: &HostKernels,
    ) {
        let d: usize = self.dim;
        let window = position.saturating_sub(self.window - 1)..=position;
        let raw = |position: usize| -> &[f16] { &self.raw[(position % self.rows) * d..][..d] };
        kernels.install(|| {
            out.par_chunks_mut(d).zip(queries.par_chunks(d)).enumerate().for_each(|(h, (o, q))| {
                let keys = window.clone().map(raw).chain(extra.iter().map(|k| &k[..d]));
                Ops::attention_f16(kernels.dot(), q, keys.map(|k| (k, k)), Some(p.sinks[h]), o);
            });
        });
    }

    /// The compressed keys token `t` attends to.
    fn chosen(
        &self,
        p: &LatentParams,
        inputs: &LatentInputs<'_>,
        t: usize,
        position: usize,
        kernels: &HostKernels,
    ) -> Vec<usize> {
        let Some(c) = &p.compressor else { return Vec::new() };
        let visible: usize = (position + 1) / c.ratio;
        let (Some(ip), Some(ix), Some(state)) = (&p.indexer, &inputs.index, &self.indexer) else {
            return (0..visible).collect();
        };
        if visible <= ip.top_k {
            return (0..visible).collect();
        }
        let id: usize = ip.compressor.dim;
        let queries: &[f32] = &ix.queries[t * ip.heads * id..(t + 1) * ip.heads * id];
        let weights: &[f32] = &ix.weights[t * ip.heads..(t + 1) * ip.heads];
        let score = |decoded: &mut Vec<f32>, b: usize| -> f32 {
            state.key(b, id).convert_to_f32_slice(decoded);
            queries.chunks_exact(id).zip(weights).map(|(q, w)| kernels.dot().f32(q, decoded).max(0.0) * w).sum()
        };
        let scores: Vec<f32> = if visible.saturating_mul(queries.len()) >= 65536 {
            kernels.install(|| (0..visible).into_par_iter().map_init(|| vec![0.0; id], score).collect())
        } else {
            let mut decoded = vec![0.0; id];
            (0..visible).map(|b| score(&mut decoded, b)).collect()
        };
        let mut order: Vec<usize> = (0..visible).collect();
        let better = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
        order.select_nth_unstable_by(ip.top_k - 1, better);
        order.truncate(ip.top_k);
        order.sort_unstable();
        order
    }
}
