use ertlm_compute::operands::KeyChoice;
use ertlm_compute::{AttentionShape, AttentionSource, Backend, BlockSelection, KeyGroups, PagedKV, PagedKeys, Tensor};

use super::{Config, Linear};
use crate::errors::EngineError;
use crate::weights::Weights;

#[derive(Clone, Copy)]
pub(super) struct AttentionConfig {
    heads: usize,
    dim: usize,
    index_heads: usize,
    index_dim: usize,
    top_k: usize,
    eps: f32,
}

pub(super) struct Attention {
    pub(super) c: AttentionConfig,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    index_q: Linear,
    index_k: Linear,
    index_weights: Linear,
    query_norm: LayerNorm,
    key_norm: LayerNorm,
}

struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl AttentionConfig {
    const MAX_DIM: usize = 512;

    pub(super) fn load(w: &Weights) -> Result<AttentionConfig, EngineError> {
        let heads: usize = Config::dimension(w, "attention.head_count", 128)?;
        let dim: usize = Config::dimension(w, "attention.key_length", Self::MAX_DIM)?;
        let index_heads: usize = Config::dimension(w, "attention.indexer.head_count", 64)?;
        let index_dim: usize = Config::dimension(w, "attention.indexer.key_length", Self::MAX_DIM)?;
        let top_k: usize = Config::dimension(w, "attention.indexer.top_k", 1_048_576)?;
        let eps: f32 = Config::positive_float(w, "attention.layer_norm_epsilon")?;
        if w.usize("attention.value_length")? != dim {
            return Err(EngineError::Unsupported(
                "NemoChonk attention requires equal key and value head dimensions".into(),
            ));
        }
        Ok(AttentionConfig { heads, dim, index_heads, index_dim, top_k, eps })
    }

    /// Values of a key, and of a value.
    pub(super) fn dim(self) -> usize {
        self.dim
    }

    pub(super) fn index_dim(self) -> usize {
        self.index_dim
    }
}

impl LayerNorm {
    fn load(w: &Weights, b: &Backend, path: &str, width: usize) -> Result<LayerNorm, EngineError> {
        Ok(LayerNorm {
            weight: b.tensor(&w.vector(&format!("{path}.weight"), &[width])?)?,
            bias: b.tensor(&w.vector(&format!("{path}.bias"), &[width])?)?,
        })
    }

    fn run(&self, b: &Backend, x: &mut Tensor, eps: f32) -> Result<(), EngineError> {
        Ok(b.layer_norm(x, &self.weight, &self.bias, eps)?)
    }
}

impl Attention {
    pub(super) fn load(
        w: &Weights,
        b: &Backend,
        path: &str,
        h: usize,
        c: AttentionConfig,
    ) -> Result<Attention, EngineError> {
        let q: usize = c.heads * c.dim;
        Ok(Attention {
            c,
            q: Linear::load(w, b, &format!("{path}.attn_q.weight"), h, q)?,
            k: Linear::load(w, b, &format!("{path}.attn_k.weight"), h, c.dim)?,
            v: Linear::load(w, b, &format!("{path}.attn_v.weight"), h, c.dim)?,
            out: Linear::load(w, b, &format!("{path}.attn_output.weight"), q, h)?,
            index_q: Linear::load(w, b, &format!("{path}.indexer.attn_q_b.weight"), h, c.index_dim * c.index_heads)?,
            index_k: Linear::load(w, b, &format!("{path}.indexer.attn_k.weight"), h, c.index_dim)?,
            index_weights: Linear::load(w, b, &format!("{path}.indexer.proj.weight"), h, c.index_heads)?,
            query_norm: LayerNorm::load(w, b, &format!("{path}.indexer.q_norm"), h)?,
            key_norm: LayerNorm::load(w, b, &format!("{path}.indexer.k_norm"), c.index_dim)?,
        })
    }

    pub(super) fn run(
        &self,
        b: &Backend,
        x: &Tensor,
        n: usize,
        start: usize,
        rows: &mut PagedKV,
        index: &mut PagedKeys,
    ) -> Result<Tensor, EngineError> {
        if rows.len() != start || index.len() != start {
            return Err(EngineError::Invalid("NemoChonk attention cache is out of step".into()));
        }
        let c: AttentionConfig = self.c;
        let [queries, keys, values, mut index_keys] =
            Linear::project_many(b, x, n, [&self.q, &self.k, &self.v, &self.index_k])?;
        self.key_norm.run(b, &mut index_keys, c.eps)?;
        b.append_keys(index, &index_keys, n)?;
        let shape = AttentionShape { n, start, heads: c.heads, kv_heads: 1, head_dim: c.dim };
        b.store_kv(shape, &keys, &values, rows)?;

        // Up to `top_k` positions, all are chosen.
        let selection: Option<BlockSelection> = if start + n > c.top_k {
            let mut normalized: Tensor = b.slice(x, 0, x.len())?;
            self.query_norm.run(b, &mut normalized, c.eps)?;
            let queries: Tensor = self.index_q.project(b, &normalized, n)?;
            let weights: Tensor = self.index_weights.project(b, x, n)?;
            let (queries, weights) = (&queries, Some(&weights));
            let choice = KeyChoice { queries, weights, n, start, heads: c.index_heads, per_key: 1, top: c.top_k };
            Some(b.select(index, &choice, KeyGroups::None)?.0)
        } else {
            None
        };
        let selection = selection.as_ref();
        let mut output: Tensor = b.output(queries.len())?;
        let source = AttentionSource { cache: rows, per_row: 1, window: usize::MAX, selection, tails: false };
        b.attention(&queries, None, shape, &mut [source], &mut output)?;
        self.out.project(b, &output, n)
    }
}
