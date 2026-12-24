use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use ertlm_gpu::metal::{Mapping, Matrix as DeviceMatrix, Product, Queue};

use crate::backend::{DeltaPass, Device, GateActivation};
use crate::cpu::CPUBackend;
use crate::errors::EngineError;
use crate::weights::Matrix;

/// GPU projections of the host backend. The registered page views keep their
/// file mappings alive, and their total size stays within the working set.
///
/// A batch of products is one submission to the GPU that the CPU waits
/// for, which costs about as much as the CPU's own product of a megabyte of
/// weights by a few tokens: the GPU takes a batch only from
/// [`MetalProjections::with_dispatch`]'s tokens and work, and the CPU keeps
/// the rest. What the GPU fails to compute, the CPU computes.
pub(crate) struct MetalProjections {
    mapped: HashMap<(usize, usize), MetalMatrix>,
    /// Matrices that could not be registered: not tried again at every product.
    refused: HashSet<(usize, usize)>,
    remaining: usize,
    refreshed: Instant,
    queue: Queue,
    tokens: usize,
    work: usize,
    /// Batches in a row that the GPU failed.
    failures: usize,
}

struct MetalMatrix {
    mapping: Mapping,
    offset: usize,
    _matrix: Matrix,
}

impl MetalProjections {
    /// Failed batches in a row after which the GPU is left unused: each
    /// costs its attempt before the CPU computes it.
    const MAX_FAILURES: usize = 3;

    pub(crate) fn open(reserve: usize, half_tiles: bool) -> Result<Self, EngineError> {
        let queue: Queue = Queue::open().map_err(EngineError::Device)?.with_half_tiles(half_tiles);
        let remaining: usize = queue.working_set().saturating_sub(reserve);
        Ok(Self {
            mapped: HashMap::new(),
            refused: HashSet::new(),
            remaining,
            refreshed: Instant::now(),
            queue,
            tokens: Device::DEFAULT_METAL_TOKENS,
            work: Device::DEFAULT_METAL_WORK,
            failures: 0,
        })
    }

    /// The GPU takes a batch of at least `tokens` tokens whose matrices'
    /// bytes times its tokens are at least `work` (see
    /// [`crate::backend::GPUOptions::metal_tokens`]).
    pub(crate) fn with_dispatch(mut self, tokens: usize, work: usize) -> Self {
        (self.tokens, self.work) = (tokens, work);
        self
    }

    /// The initial allowance before any matrices are registered.
    pub(crate) fn tensor_room(&self) -> usize {
        if self.queue.tensors() { self.remaining } else { 0 }
    }

    fn key(m: &Matrix) -> (usize, usize) {
        let bytes: &[u8] = m.bytes();
        (bytes.as_ptr().addr(), bytes.len())
    }

    fn register(&mut self, m: &Matrix) {
        let key: (usize, usize) = Self::key(m);
        if self.mapped.contains_key(&key) || self.refused.contains(&key) || !Self::computes(m) {
            return;
        }
        let (map, range) = m.mapped_range();
        let page: usize = Queue::page_size();
        let start: usize = range.start / page * page;
        let length: usize = (range.end - start).div_ceil(page) * page;
        // SAFETY: A Matrix holds an Arc to the file map. Its base is aligned
        // to the OS page size and mmap covers the rounded final page. The
        // buffer is released before the owning Matrix field is dropped.
        let mapping: Option<Mapping> = match length <= self.remaining {
            true => unsafe { self.queue.map(map.as_ptr().wrapping_add(start), length) },
            // (What is left only shrinks: it will not fit later either.)
            false => None,
        };
        match mapping {
            Some(mapping) => {
                self.mapped.insert(key, MetalMatrix { mapping, offset: range.start - start, _matrix: m.clone() });
                self.remaining -= length;
            }
            None => {
                self.refused.insert(key);
            }
        }
    }

    /// Whether the GPU has kernels for the matrix's type.
    fn computes(m: &Matrix) -> bool {
        Queue::layout(m.element_type as u32).is_some()
    }

    /// Whether a batch of `n` tokens is the GPU's to try at all.
    fn takes(&mut self, n: usize) -> bool {
        if self.failures >= Self::MAX_FAILURES {
            return false;
        }
        // Long prompts and CPU decoding can outlive the initial request.
        // Refresh during active work only. Metal can revoke any hint.
        let now = Instant::now();
        if now.duration_since(self.refreshed) >= Duration::from_millis(400) {
            self.refreshed = now;
            for weight in self.mapped.values() {
                weight.mapping.request_residency();
            }
        }
        n >= self.tokens
    }

    /// Whether matrices of `bytes` together are worth a submission for
    /// `n` tokens.
    fn worth(&self, bytes: usize, n: usize) -> bool {
        bytes > 0 && bytes.saturating_mul(n) >= self.work
    }

    /// A batch ran, or failed with `error`: the CPU computes what failed,
    /// and after [`MetalProjections::MAX_FAILURES`] in a row everything.
    fn ran(&mut self, result: Result<(), String>) -> bool {
        match result {
            Ok(()) => {
                self.failures = 0;
                true
            }
            Err(error) => {
                self.failures += 1;
                if self.failures == 1 {
                    eprintln!("warning: Metal failed ({error}); the CPU computes instead");
                }
                if self.failures == Self::MAX_FAILURES {
                    eprintln!("warning: Metal failed {} times in a row and is no longer used", self.failures);
                }
                false
            }
        }
    }

    /// Compute on the GPU those of `products` it is worth it for. Returns
    /// which were computed (as many flags as products, or none when none
    /// was): the rest is the caller's to compute.
    pub(crate) fn matmuls(&mut self, x: &[f32], n: usize, products: &mut [(&Matrix, &mut Vec<f32>)]) -> Vec<bool> {
        // (Matrices are registered only for a batch that would be worth it
        // with all of them: a model's small ones never are.)
        let all = products.iter().filter(|(m, _)| Self::computes(m)).map(|(m, _)| m.bytes().len());
        if !self.takes(n) || !self.worth(all.fold(0, usize::saturating_add), n) {
            return Vec::new();
        }
        for (m, _) in products.iter() {
            self.register(m);
        }
        let registered: Vec<bool> = products.iter().map(|(m, _)| self.mapped.contains_key(&Self::key(m))).collect();
        let bytes: usize = products
            .iter()
            .zip(&registered)
            .filter(|(_, registered)| **registered)
            .fold(0, |sum: usize, ((m, _), _)| sum.saturating_add(m.bytes().len()));
        if !self.worth(bytes, n) {
            return Vec::new();
        }
        let mut jobs: Vec<Product<'_>> = Vec::with_capacity(products.len());
        for ((m, out), _) in products.iter_mut().zip(&registered).filter(|(_, registered)| **registered) {
            jobs.push(Product { weight: self.mapped[&Self::key(m)].view(m), output: out });
        }
        let result: Result<(), String> = self.queue.matmuls(x, n, &mut jobs);
        drop(jobs);
        if self.ran(result) { registered } else { Vec::new() }
    }

    /// Run both sublayers in one command and leave the cache untouched
    /// until the device has produced the complete residual and KV suffix.
    pub(crate) fn attention_project(
        &mut self,
        x: &[f32],
        layer: crate::backend::AttentionBlock<'_, CPUBackend>,
        cache: &mut crate::cpu::CPUKVCache,
        out: &mut [f32],
    ) -> Result<bool, EngineError> {
        let s = layer.shape;
        if !self.takes(s.n) || !self.queue.tensors() {
            return Ok(false);
        }
        let width = s.kv_heads * 256;
        let end = s.start + s.n;
        if end > Queue::ATTENTION_BYTES / 4 / width {
            return Ok(false);
        }
        let all = layer.matrices.into_iter().chain(layer.block.ffn);
        let bytes = all.clone().fold(0usize, |sum, m| sum.saturating_add(m.bytes().len()));
        if !self.worth(bytes, s.n) {
            return Ok(false);
        }
        for m in all {
            self.register(m);
        }
        let view = |m: &Matrix| self.mapped.get(&Self::key(m)).map(|w| w.view(m));
        let [Some(q), Some(k), Some(v), Some(o)] = layer.matrices.map(view) else {
            return Ok(false);
        };
        let [Some(gate), Some(up), Some(down)] = layer.block.ffn.map(view) else {
            return Ok(false);
        };
        let (mut coefficients, mut kv) = (Vec::new(), Vec::new());
        if coefficients.try_reserve_exact(s.n * 32).is_err() || kv.try_reserve_exact(2 * s.n * width).is_err() {
            return Ok(false);
        }
        let mut row = [(0.0, 0.0); 32];
        for position in s.start..end {
            layer.rope.coefficients(position, false, &mut row);
            coefficients.extend(row.map(|(sin, cos)| [sin, cos]));
        }
        kv.resize(2 * s.n * width, 0u16);
        let block = ertlm_gpu::metal::DenseBlock {
            input_norm: layer.block.input_norm,
            post_norm: layer.block.post_norm,
            ffn: [gate, up, down],
        };
        let op = ertlm_gpu::metal::Attention {
            heads: s.heads,
            kv_heads: s.kv_heads,
            start: s.start,
            eps: layer.eps,
            query_norm: layer.query_norm,
            key_norm: layer.key_norm,
            coefficients: &coefficients,
            matrices: [q, k, v, o],
            block,
        };
        let Some(previous) = cache.half_pages() else {
            return Ok(false);
        };
        let result = self.queue.attention(x, s.n, op, &previous, &mut kv, out);
        if !self.ran(result) {
            return Ok(false);
        }
        cache.push_bits(&kv)?;
        Ok(true)
    }

    /// Keep all the projected inputs on the device. The final output
    /// and both parts of the recurrent state return in one submission.
    pub(crate) fn delta_project(
        &mut self,
        x: &[f32],
        n: usize,
        steps: &mut [DeltaPass<'_, CPUBackend>],
        out: &mut [f32],
    ) -> bool {
        if !self.takes(n) {
            return false;
        }
        fn matrices(w: &crate::backend::DeltaNetWeights<CPUBackend>) -> [&Matrix; 5] {
            [&w.qkv, &w.gate, &w.alpha, &w.beta, &w.output]
        }
        for step in steps.iter() {
            let weights = matrices(step.weights).into_iter().chain(step.block.iter().flat_map(|b| b.ffn));
            let bytes = weights.clone().fold(0usize, |sum, m| sum.saturating_add(m.bytes().len()));
            if !self.worth(bytes, n) {
                return false;
            }
            for m in weights {
                self.register(m);
            }
        }
        let mut group = Vec::with_capacity(steps.len());
        for step in steps {
            let weights = step.weights;
            let matrices = matrices(weights);
            let block = if let Some(b) = step.block.as_ref() {
                let [Some(gate), Some(up), Some(down)] =
                    b.ffn.map(|m| self.mapped.get(&Self::key(m)).map(|w| w.view(m)))
                else {
                    return false;
                };
                Some(ertlm_gpu::metal::DenseBlock {
                    input_norm: b.input_norm,
                    post_norm: b.post_norm,
                    ffn: [gate, up, down],
                })
            } else {
                None
            };
            let [Some(qkv), Some(gate), Some(alpha), Some(beta), Some(output)] =
                matrices.map(|m| self.mapped.get(&Self::key(m)).map(|w| w.view(m)))
            else {
                return false;
            };
            let layer = ertlm_gpu::metal::DeltaNet {
                block,
                key_heads: weights.shape.key_heads,
                value_heads: weights.shape.value_heads,
                eps: weights.shape.eps,
                sigmoid_gate: weights.shape.gate == GateActivation::Sigmoid,
                inputs: [qkv, gate, alpha, beta],
                output,
                conv: &weights.conv,
                a: &weights.a,
                bias: &weights.dt_bias,
                norm: &weights.norm,
            };
            let (history, state) = step.state.parts();
            group.push(ertlm_gpu::metal::DeltaStep { layer, history, state });
        }
        match self.queue.delta_group(x, n, &mut group, out) {
            Ok(false) => false,
            result => self.ran(result.map(|_| ())),
        }
    }

    /// `down(swiglu(gate x, up x))` in one submission, if all three
    /// matrices are registered and it is worth it. Returns whether `out`
    /// was computed.
    pub(crate) fn swiglu(
        &mut self,
        x: &[f32],
        n: usize,
        [gate, up, down]: [&Matrix; 3],
        limit: Option<f32>,
        out: &mut [f32],
    ) -> bool {
        let bytes: usize = [gate, up, down].iter().fold(0, |sum: usize, m| sum.saturating_add(m.bytes().len()));
        if !self.takes(n) || !self.worth(bytes, n) {
            return false;
        }
        for matrix in [gate, up, down] {
            self.register(matrix);
        }
        let [Some(g), Some(u), Some(d)] = [gate, up, down].map(|m| self.mapped.get(&Self::key(m))) else {
            return false;
        };
        let result: Result<(), String> = self.queue.swiglu(x, n, [g.view(gate), u.view(up), d.view(down)], limit, out);
        self.ran(result)
    }
}

impl MetalMatrix {
    fn view(&self, m: &Matrix) -> DeviceMatrix<'_> {
        DeviceMatrix {
            mapping: &self.mapping,
            offset: self.offset,
            element_type: m.element_type as u32,
            rows: m.rows,
            row_bytes: m.row_bytes,
        }
    }
}
