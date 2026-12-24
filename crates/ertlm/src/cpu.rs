#[cfg(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64")))]
mod attention;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod blas;
mod delta;

use std::borrow::Cow;
use std::sync::Arc;

use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

use crate::backend::{
    Activation, AttentionInput, Backend, BlockSelectShape, DeltaNetInput, DeltaNetShape, GateActivation, HeadLayout,
    HeadNorm, HeadRope, LatentTensors, NgramMixInput, SharedExpert,
};
use crate::errors::EngineError;
use crate::kernels::{CPUKernels, MatmulInput, Ops, Rope, SwiGLUJob};
use crate::latent::{IndexInputs, LatentCache, LatentInputs, LatentParams};
use crate::moe::{ExpertBatches, ExpertMatrices, Route, Routing};
use crate::sparse::{BlockIndexer, PositionLists};
use crate::weights::Matrix;

/// The CPU [`Backend`]: weights stay memory-mapped, tensors are `Vec<f32>`.
pub struct CPUBackend {
    kernels: CPUKernels,
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    metal: Option<std::sync::Mutex<crate::metal::MetalProjections>>,
}

/// Keys and values of every position, f16, `width` values per position, in
/// pages of [`CPUKVCache::PAGE`] positions. A copy ([`Backend::fork_kv_cache`])
/// shares the pages; a shared page is copied before it is written.
#[derive(Clone)]
pub struct CPUKVCache {
    keys: Vec<Arc<Vec<f16>>>,
    values: Vec<Arc<Vec<f16>>>,
    width: usize,
    length: usize,
}

/// The last `conv_kernel - 1` convolution inputs (time-major), and the
/// recurrent state (`key_dim x value_dim` per value head).
#[derive(Clone)]
pub struct CPURecurrentState {
    conv: Vec<f32>,
    state: Vec<f32>,
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
impl CPURecurrentState {
    pub(crate) fn parts(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.conv, &mut self.state)
    }
}

impl CPUKVCache {
    /// Positions per page.
    pub const PAGE: usize = 256;

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Only `length` positions are visible, even if the last page is
    /// shared with a longer sequence. Replace its suffix on the next write.
    fn truncate(&mut self, length: usize) {
        let pages = length.div_ceil(Self::PAGE);
        self.keys.truncate(pages);
        self.values.truncate(pages);
        self.length = length;
    }

    /// Commit the new length only after both sets of pages are ready.
    fn push(&mut self, keys: &[f32], values: &[f32]) -> Result<(), EngineError> {
        self.push_with(keys, values, crate::pages::page)
    }

    fn push_with(
        &mut self,
        keys: &[f32],
        values: &[f32],
        allocate: impl FnMut(usize, &[f16]) -> Result<Arc<Vec<f16>>, EngineError>,
    ) -> Result<(), EngineError> {
        self.append(keys, values, allocate, |dst, values| dst.convert_from_f32_slice(values))
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn half_pages(&self) -> Option<Vec<(&[u16], &[u16])>> {
        let mut pages = Vec::new();
        pages.try_reserve_exact(self.keys.len()).ok()?;
        for (i, (k, v)) in self.keys.iter().zip(&self.values).enumerate() {
            let len = (self.length - i * Self::PAGE).min(Self::PAGE) * self.width;
            pages.push((k[..len].reinterpret_cast(), v[..len].reinterpret_cast()));
        }
        Some(pages)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn push_bits(&mut self, kv: &[u16]) -> Result<(), EngineError> {
        use half::slice::HalfBitsSliceExt;
        let (keys, values) = kv.split_at(kv.len() / 2);
        self.append(keys, values, crate::pages::page, |dst, values| dst.copy_from_slice(values.reinterpret_cast()))
    }

    fn append<S>(
        &mut self,
        keys: &[S],
        values: &[S],
        mut allocate: impl FnMut(usize, &[f16]) -> Result<Arc<Vec<f16>>, EngineError>,
        convert: impl Fn(&mut [f16], &[S]),
    ) -> Result<(), EngineError> {
        let w = self.width;
        debug_assert!(w > 0 && keys.len() == values.len() && keys.len().is_multiple_of(w));
        let end = self
            .length
            .checked_add(keys.len() / w)
            .ok_or_else(|| EngineError::Invalid("CPU KV length overflow".into()))?;
        let capacity = Self::PAGE * w;
        let extra = end.div_ceil(Self::PAGE) - self.keys.len();
        for pages in [&mut self.keys, &mut self.values] {
            pages.try_reserve(extra).map_err(|_| EngineError::Device("cannot extend CPU KV page table".into()))?;
        }
        let mut append = |pages: &mut Vec<Arc<Vec<f16>>>, src: &[S]| {
            crate::pages::append(pages, capacity, self.length % Self::PAGE * w, src, &mut allocate, &convert)
        };
        let result = append(&mut self.keys, keys).and_then(|()| append(&mut self.values, values));
        if result.is_err() {
            // Only the suffix beyond the committed length was written.
            // Drop every newly appended page on both sides. A partially
            // written last page will be overwritten from the same offset.
            self.truncate(self.length);
            return result;
        }
        self.length = end;
        Ok(())
    }

    fn key(&self, position: usize) -> &[f16] {
        debug_assert!(position < self.length);
        let at: usize = (position % CPUKVCache::PAGE) * self.width;
        &self.keys[position / CPUKVCache::PAGE][at..at + self.width]
    }

    fn value(&self, position: usize) -> &[f16] {
        debug_assert!(position < self.length);
        let at: usize = (position % CPUKVCache::PAGE) * self.width;
        &self.values[position / CPUKVCache::PAGE][at..at + self.width]
    }
}

impl CPUBackend {
    pub fn new(kernels: CPUKernels) -> CPUBackend {
        CPUBackend {
            kernels,
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            metal: None,
        }
    }

    /// Accelerate matrix products using Metal on Apple Silicon.
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub fn with_metal(self, reserve: usize) -> Result<Self, EngineError> {
        self.with_metal_tiles(reserve, false)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn with_metal_tiles(mut self, reserve: usize, half_tiles: bool) -> Result<Self, EngineError> {
        self.metal = Some(std::sync::Mutex::new(crate::metal::MetalProjections::open(
            reserve,
            half_tiles && !self.kernels.is_exact(),
        )?));
        Ok(self)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn metal_tensor_room(&self) -> usize {
        self.metal.as_ref().map_or(0, |q| q.lock().unwrap_or_else(|e| e.into_inner()).tensor_room())
    }

    /// Which products Metal computes (after [`CPUBackend::with_metal`]):
    /// those of at least `tokens` tokens whose matrices' bytes times the
    /// tokens are at least `work`; see
    /// [`crate::backend::GPUOptions::metal_tokens`].
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub fn with_metal_dispatch(mut self, tokens: usize, work: usize) -> Self {
        self.metal = self.metal.map(|metal| {
            let metal = metal.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
            std::sync::Mutex::new(metal.with_dispatch(tokens, work))
        });
        self
    }

    fn check(condition: bool, what: &str) -> Result<(), EngineError> {
        if condition { Ok(()) } else { Err(EngineError::Invalid(format!("{what} do not match"))) }
    }

    /// One SwiGLU expert over the `tokens` (`(token, slot)` pairs) of `x`:
    /// one row of output per token, in the order of `tokens`.
    pub fn expert(&self, e: &ExpertMatrices, x: &[f32], tokens: &[(usize, usize)], limit: Option<f32>) -> Vec<f32> {
        self.experts(&[(e, tokens)], x, limit).pop().expect("one job")
    }

    /// Several experts, each over its tokens of `x` (rows of `hidden`), as
    /// [`CPUBackend::expert`] computes each, in two passes over the workers
    /// for all of them (see [`CPUKernels::swiglu_experts`]).
    pub fn experts(
        &self,
        jobs: &[(&ExpertMatrices, &[(usize, usize)])],
        x: &[f32],
        limit: Option<f32>,
    ) -> Vec<Vec<f32>> {
        let inputs: Vec<Cow<'_, [f32]>> = jobs
            .iter()
            .map(|(e, tokens)| {
                let hidden: usize = e.gate.columns;
                if let [(t, _)] = tokens {
                    return Cow::Borrowed(&x[t * hidden..(t + 1) * hidden]);
                }
                Cow::Owned(tokens.iter().flat_map(|(t, _)| x[t * hidden..(t + 1) * hidden].iter().copied()).collect())
            })
            .collect();
        let swiglu: Vec<SwiGLUJob<'_>> = jobs
            .iter()
            .zip(&inputs)
            .map(|((e, tokens), input)| SwiGLUJob {
                gate: &e.gate,
                up: &e.up,
                down: &e.down,
                x: input,
                n: tokens.len(),
            })
            .collect();
        self.kernels.swiglu_experts(&swiglu, limit)
    }

    pub fn kernels(&self) -> &CPUKernels {
        &self.kernels
    }
}

impl Backend for CPUBackend {
    type Tensor = Vec<f32>;
    type Weight = Matrix;
    type KVCache = CPUKVCache;
    type RecurrentState = CPURecurrentState;
    type Experts = Vec<ExpertMatrices>;
    type IndexerCache = BlockIndexer;
    type Selection = PositionLists;

    fn name(&self) -> String {
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        if self.metal.is_some() {
            return format!("metal ({} CPU threads)", self.kernels.threads());
        }
        format!("cpu ({} threads)", self.kernels.threads())
    }

    fn host_kernels(&self) -> &CPUKernels {
        &self.kernels
    }

    fn weight(&self, m: &Matrix) -> Result<Matrix, EngineError> {
        Ok(m.clone())
    }

    fn tensor(&self, values: &[f32]) -> Result<Vec<f32>, EngineError> {
        crate::model::try_copy(values)
    }

    fn tensor_owned(&self, values: Vec<f32>) -> Result<Vec<f32>, EngineError> {
        Ok(values)
    }

    fn zeros(&self, len: usize) -> Result<Vec<f32>, EngineError> {
        crate::model::try_zeros(len)
    }

    fn take_values(&self, tensor: Vec<f32>) -> Result<Vec<f32>, EngineError> {
        Ok(tensor)
    }

    fn read(&self, t: &Vec<f32>) -> Result<Vec<f32>, EngineError> {
        self.tensor(t)
    }

    fn slice(&self, t: &Vec<f32>, start: usize, len: usize) -> Result<Vec<f32>, EngineError> {
        t.get(start..)
            .and_then(|tail| tail.get(..len))
            .ok_or_else(|| EngineError::Invalid("tensor slice outside its input".into()))
            .and_then(crate::model::try_copy)
    }

    fn matmuls(&self, x: &Vec<f32>, n: usize, products: &mut [(&Matrix, &mut Vec<f32>)]) -> Result<(), EngineError> {
        let Some(columns) = products.first().map(|(first, _)| first.columns) else { return Ok(()) };
        CPUBackend::check(
            n > 0
                && columns.checked_mul(n) == Some(x.len())
                && products.iter().all(|(w, out)| w.columns == columns && w.rows.checked_mul(n) == Some(out.len())),
            "matrix product sizes",
        )?;
        // Which products the GPU computed. The lock is held for those
        // only: the CPU's products run without it. (A panic while it was
        // held leaves the queue in no known state: the CPU computes all.)
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        let done: Vec<bool> = match self.metal.as_ref().map(|metal| metal.lock()) {
            Some(Ok(mut metal)) => metal.matmuls(x, n, products),
            _ => Vec::new(),
        };
        #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
        let done: Vec<bool> = Vec::new();
        let input: MatmulInput<'_> = self.kernels.input(x, n, columns);
        let apply = |(w, out): &mut (&Matrix, &mut Vec<f32>)| {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if blas::project(&self.kernels, w, x, n, out) {
                return;
            }
            self.kernels.matmul_input(w, &input, out);
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.kernels.threads() > 1
            && products.len() >= 2
            && columns >= 512
            && !done.iter().any(|v| *v)
            && (n == 1 || (!self.kernels.is_exact() && products.iter().all(|(w, _)| blas::worker_panels(w, n))))
        {
            // The products share their input but own disjoint outputs.
            // Use the same workers for products and for their row panels.
            self.kernels.install(|| products.par_iter_mut().for_each(apply));
            return Ok(());
        }
        for (i, product) in products.iter_mut().enumerate() {
            if done.get(i) != Some(&true) {
                apply(product);
            }
        }
        Ok(())
    }

    fn rms_norm(&self, x: &Vec<f32>, weight: &Vec<f32>, eps: f32, out: &mut Vec<f32>) -> Result<(), EngineError> {
        let width: usize = weight.len();
        Self::check(width != 0 && x.len() == out.len() && x.len().is_multiple_of(width), "norm sizes")?;
        if x.len() >= 65536 && x.len() / width >= 8 {
            self.kernels.install(|| {
                x.par_chunks_exact(width)
                    .zip(out.par_chunks_exact_mut(width))
                    .for_each(|(row, target)| Ops::rms_norm(row, weight, eps, target));
            });
        } else {
            for (row, target) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
                Ops::rms_norm(row, weight, eps, target);
            }
        }
        Ok(())
    }

    fn group_rms_norm(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        group: usize,
        eps: f32,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        CPUBackend::check(group > 0 && !weight.is_empty() && weight.len().is_multiple_of(group), "norm group")?;
        CPUBackend::check(x.len() == out.len() && x.len().is_multiple_of(weight.len()), "norm sizes")?;
        for (row, target) in x.chunks_exact(weight.len()).zip(out.chunks_exact_mut(weight.len())) {
            for ((x, w), o) in
                row.chunks_exact(group).zip(weight.chunks_exact(group)).zip(target.chunks_exact_mut(group))
            {
                Ops::rms_norm(x, w, eps, o);
            }
        }
        Ok(())
    }

    fn add(&self, x: &mut Vec<f32>, y: &Vec<f32>) -> Result<(), EngineError> {
        Self::check(x.len() == y.len(), "addition sizes")?;
        Ops::axpy(x, 1.0, y);
        Ok(())
    }

    fn activate(&self, x: &mut Vec<f32>, scale: f32, f: Activation) -> Result<(), EngineError> {
        for v in x.iter_mut() {
            *v = Ops::activate(scale * *v, f);
        }
        Ok(())
    }

    fn scale_rows(&self, x: &mut Vec<f32>, s: &Vec<f32>) -> Result<(), EngineError> {
        CPUBackend::check(!s.is_empty() && !x.is_empty() && x.len().is_multiple_of(s.len()), "row scales")?;
        let width: usize = x.len() / s.len();
        for (row, scale) in x.chunks_exact_mut(width).zip(s) {
            row.iter_mut().for_each(|v| *v *= scale);
        }
        Ok(())
    }

    fn hyper_mix(
        &self,
        normed: &Vec<f32>,
        gate: &Vec<f32>,
        n: usize,
        streams: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        CPUBackend::check(
            n > 0
                && streams > 0
                && !out.is_empty()
                && normed.len() == gate.len()
                && out.len().checked_mul(streams) == Some(normed.len()),
            "hyper-connection mix sizes",
        )?;
        CPUBackend::check(out.len().is_multiple_of(n), "hyper-connection mix rows")?;
        out.fill(0.0);
        let width: usize = out.len() / n;
        for t in 0..n {
            let o: &mut [f32] = &mut out[t * width..(t + 1) * width];
            for s in 0..streams {
                let at: usize = (t * streams + s) * width;
                for ((o, x), g) in o.iter_mut().zip(&normed[at..at + width]).zip(&gate[at..at + width]) {
                    *o += x * Ops::sigmoid(*g);
                }
            }
            o.iter_mut().for_each(|v| *v /= streams as f32);
        }
        Ok(())
    }

    fn hyper_combine(
        &self,
        residual: &mut Vec<f32>,
        block: &Vec<f32>,
        weights: &Vec<f32>,
        streams: usize,
    ) -> Result<(), EngineError> {
        CPUBackend::check(
            streams > 0
                && !block.is_empty()
                && block.len().checked_mul(streams) == Some(residual.len())
                && weights.len().is_multiple_of(streams),
            "hyper-connection combine sizes",
        )?;
        let rows: usize = weights.len() / streams;
        CPUBackend::check(rows > 0 && block.len().is_multiple_of(rows), "hyper-connection combine rows")?;
        let width: usize = block.len() / rows;
        for t in 0..rows {
            let b: &[f32] = &block[t * width..(t + 1) * width];
            for s in 0..streams {
                let w: f32 = 2.0 * Ops::sigmoid(weights[t * streams + s]);
                Ops::axpy(&mut residual[(t * streams + s) * width..][..width], w, b);
            }
        }
        Ok(())
    }

    fn ngram_mix(
        &self,
        input: NgramMixInput<'_, CPUBackend>,
        history: &mut Vec<f32>,
        hidden: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        let s = input.shape;
        let (n, streams, width, channels) = (input.n, s.streams, s.width, s.channels());
        let rows: usize = s.history_rows();
        CPUBackend::check(
            hidden.len() == n * channels
                && input.key.len() == n * channels
                && input.value.len() == n * width
                && input.key_norm.len() == channels
                && input.query_norm.len() == channels
                && input.conv_norm.len() == channels
                && input.conv.len() == s.conv_kernel * channels
                && history.len() == rows * channels,
            "n-gram mix sizes",
        )?;
        let mut gated: Vec<f32> = vec![0.0; n * channels];
        let mut normed: Vec<f32> = vec![0.0; channels];
        let (mut k, mut q) = (vec![0.0f32; width], vec![0.0f32; width]);
        for t in 0..n {
            for st in 0..streams {
                let at: usize = t * channels + st * width;
                Ops::rms_norm(&input.key[at..at + width], &input.key_norm[st * width..][..width], s.eps, &mut k);
                Ops::rms_norm(&hidden[at..at + width], &input.query_norm[st * width..][..width], s.eps, &mut q);
                let dot: f32 = k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() / (width as f32).sqrt();
                let g: f32 = Ops::sigmoid(Ops::signed_sqrt(dot));
                for (o, v) in gated[at..at + width].iter_mut().zip(&input.value[t * width..(t + 1) * width]) {
                    *o = v * g;
                }
            }
        }
        // The convolution reads the history then the new tokens, time-major.
        let mut inputs: Vec<f32> = Vec::with_capacity((rows + n) * channels);
        inputs.extend_from_slice(history);
        for t in 0..n {
            let row: &[f32] = &gated[t * channels..(t + 1) * channels];
            for st in 0..streams {
                let at: usize = st * width;
                Ops::rms_norm(
                    &row[at..at + width],
                    &input.conv_norm[at..at + width],
                    s.eps,
                    &mut normed[at..at + width],
                );
            }
            inputs.extend_from_slice(&normed);
        }
        for t in 0..n {
            let out: &mut [f32] = &mut hidden[t * channels..(t + 1) * channels];
            let mut conv: Vec<f32> = vec![0.0; channels];
            for k in 0..s.conv_kernel {
                let x: &[f32] = &inputs[(t + k * s.dilation) * channels..][..channels];
                for ((c, w), x) in conv.iter_mut().zip(&input.conv[k * channels..(k + 1) * channels]).zip(x) {
                    *c += w * x;
                }
            }
            for ((o, g), c) in out.iter_mut().zip(&gated[t * channels..(t + 1) * channels]).zip(&conv) {
                *o += g + Ops::silu(*c);
            }
        }
        history.copy_from_slice(&inputs[n * channels..]);
        Ok(())
    }

    fn swiglu(&self, gate: &mut Vec<f32>, up: &Vec<f32>, limit: Option<f32>) -> Result<(), EngineError> {
        CPUBackend::check(gate.len() == up.len(), "swiglu sizes")?;
        match limit {
            Some(l) => Ops::swiglu_limited(gate, up, l),
            None => Ops::swiglu(gate, up),
        }
        Ok(())
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn dense_swiglu(
        &self,
        x: &Vec<f32>,
        n: usize,
        [gate, up, down]: [&Matrix; 3],
        width: usize,
        limit: Option<f32>,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        Self::check(
            gate.rows == width
                && up.rows == width
                && up.columns == gate.columns
                && down.columns == width
                && gate.columns.checked_mul(n) == Some(x.len())
                && down.rows.checked_mul(n) == Some(out.len()),
            "SwiGLU projection sizes",
        )?;
        if let Some(Ok(mut metal)) = self.metal.as_ref().map(|metal| metal.lock())
            && metal.swiglu(x, n, [gate, up, down], limit, out)
        {
            return Ok(());
        }
        let length: usize = n.checked_mul(width).ok_or_else(|| EngineError::Invalid("SwiGLU output size".into()))?;
        let mut g: Vec<f32> = self.output(length)?;
        let mut u: Vec<f32> = self.output(length)?;
        self.matmuls(x, n, &mut [(gate, &mut g), (up, &mut u)])?;
        self.swiglu(&mut g, &u, limit)?;
        self.matmuls(&g, n, &mut [(down, out)])
    }

    fn stream_mix(
        &self,
        x: &Vec<f32>,
        weights: &Vec<f32>,
        n: usize,
        streams: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        CPUBackend::check(
            n > 0 && weights.len() == n * streams && x.len() == out.len() * streams && out.len().is_multiple_of(n),
            "stream mix sizes",
        )?;
        let width: usize = out.len() / n;
        for t in 0..n {
            let o: &mut [f32] = &mut out[t * width..(t + 1) * width];
            o.fill(0.0);
            for s in 0..streams {
                Ops::axpy(o, weights[t * streams + s], &x[(t * streams + s) * width..][..width]);
            }
        }
        Ok(())
    }

    fn stream_post(
        &self,
        block: &Vec<f32>,
        x: &Vec<f32>,
        post: &Vec<f32>,
        comb: &Vec<f32>,
        n: usize,
        streams: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        CPUBackend::check(
            n > 0
                && block.len().is_multiple_of(n)
                && x.len() == block.len() * streams
                && out.len() == x.len()
                && post.len() == n * streams
                && comb.len() == n * streams * streams,
            "stream post sizes",
        )?;
        let width: usize = block.len() / n;
        for t in 0..n {
            for d in 0..streams {
                let o: &mut [f32] = &mut out[(t * streams + d) * width..][..width];
                o.fill(0.0);
                Ops::axpy(o, post[t * streams + d], &block[t * width..(t + 1) * width]);
                for s in 0..streams {
                    Ops::axpy(o, comb[(t * streams + d) * streams + s], &x[(t * streams + s) * width..][..width]);
                }
            }
        }
        Ok(())
    }

    fn copy_columns(
        &self,
        src: &Vec<f32>,
        src_row: usize,
        src_at: usize,
        dst: &mut Vec<f32>,
        dst_row: usize,
        dst_at: usize,
        n: usize,
        width: usize,
    ) -> Result<(), EngineError> {
        if n == 0 || width == 0 {
            return Ok(());
        }
        let fits = |len: usize, row: usize, at: usize| {
            at.checked_add(width).is_some_and(|end| {
                end <= row
                    && (n - 1).checked_mul(row).and_then(|start| start.checked_add(end)).is_some_and(|last| last <= len)
            })
        };
        CPUBackend::check(fits(src.len(), src_row, src_at) && fits(dst.len(), dst_row, dst_at), "column copy sizes")?;
        for t in 0..n {
            dst[t * dst_row + dst_at..][..width].copy_from_slice(&src[t * src_row + src_at..][..width]);
        }
        Ok(())
    }

    fn latent_attention(
        &self,
        params: &LatentParams,
        input: LatentTensors<'_, CPUBackend>,
        cache: &mut LatentCache,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        let inputs: LatentInputs<'_> = LatentInputs {
            n: input.n,
            start: input.start,
            queries: input.queries,
            keys: input.keys,
            compress: input.compress.map(|(a, b)| (a.as_slice(), b.as_slice())),
            index: input.index.map(|[kv, score, queries, weights]| IndexInputs { kv, score, queries, weights }),
        };
        let y: Vec<f32> = cache.forward(params, &inputs, &self.kernels)?;
        CPUBackend::check(y.len() == out.len(), "latent attention output size")?;
        *out = y;
        Ok(())
    }

    fn heads(
        &self,
        x: &mut Vec<f32>,
        layout: HeadLayout,
        norm: HeadNorm<'_, CPUBackend>,
        rope: Option<HeadRope<'_>>,
    ) -> Result<(), EngineError> {
        let width: usize = layout.width;
        if layout.n == 0 || layout.heads == 0 {
            return Ok(());
        }
        let last = (layout.n - 1)
            .checked_mul(layout.row)
            .and_then(|v| v.checked_add((layout.heads - 1).checked_mul(layout.stride)?))
            .and_then(|v| v.checked_add(layout.offset))
            .and_then(|v| v.checked_add(width));
        CPUBackend::check(width > 0 && last.is_some_and(|end| end <= x.len()), "head layout and tensor size")?;
        if let HeadNorm::Weighted(w, _) = norm {
            CPUBackend::check(w.len() == width, "head norm weight")?;
        }
        if let Some(r) = rope {
            CPUBackend::check(
                r.start.checked_add(layout.n - 1).is_some()
                    && r.rope.inverse_frequencies().len() * 2 == r.rope.dimensions
                    && r.rope.offset.checked_add(r.rope.dimensions).is_some_and(|end| end <= width),
                "rope and head width",
            )?;
        }
        let mut rotation: Vec<(f32, f32)> = rope.map(|r| vec![(0.0, 0.0); r.rope.dimensions / 2]).unwrap_or_default();
        for t in 0..layout.n {
            if let Some(r) = rope {
                r.rope.coefficients(r.start + t, r.inverse, &mut rotation);
            }
            for h in 0..layout.heads {
                let at: usize = t * layout.row + h * layout.stride + layout.offset;
                let head: &mut [f32] = &mut x[at..at + width];
                match norm {
                    HeadNorm::None => {}
                    HeadNorm::Plain(eps) => {
                        let scale: f32 = Ops::rms_scale(head, eps);
                        head.iter_mut().for_each(|v| *v *= scale);
                    }
                    HeadNorm::Weighted(w, eps) => Ops::rms_norm_in_place(head, w, eps),
                }
                if let Some(r) = rope {
                    r.rope.apply_coefficients(head, &rotation);
                }
            }
        }
        Ok(())
    }

    fn fork_kv_cache(&self, cache: &CPUKVCache) -> Result<CPUKVCache, EngineError> {
        Ok(CPUKVCache {
            keys: crate::model::try_copy(&cache.keys)?,
            values: crate::model::try_copy(&cache.values)?,
            width: cache.width,
            length: cache.length,
        })
    }

    fn truncate_kv_cache(&self, cache: &mut CPUKVCache, len: usize) -> Result<(), EngineError> {
        CPUBackend::check(len <= cache.length, "cache truncation")?;
        cache.truncate(len);
        Ok(())
    }

    fn truncate_indexer_cache(&self, cache: &mut BlockIndexer, len: usize, block: usize) -> Result<(), EngineError> {
        Self::check(
            block > 0 && cache.dim() > 0 && cache.matches_block(block) && len <= cache.len(),
            "indexer truncation",
        )?;
        cache.truncate(len, block);
        Ok(())
    }

    fn copy_recurrent_state(&self, state: &CPURecurrentState) -> Result<CPURecurrentState, EngineError> {
        Ok(CPURecurrentState { conv: self.tensor(&state.conv)?, state: self.tensor(&state.state)? })
    }

    fn copy_indexer_cache(&self, cache: &BlockIndexer) -> Result<BlockIndexer, EngineError> {
        cache.try_clone()
    }

    fn kv_cache(&self, width: usize) -> Result<CPUKVCache, EngineError> {
        Self::check(
            width > 0 && width <= (isize::MAX as usize) / size_of::<f16>() / CPUKVCache::PAGE,
            "KV page width",
        )?;
        Ok(CPUKVCache { keys: Vec::new(), values: Vec::new(), width, length: 0 })
    }

    fn store_kv(
        &self,
        s: crate::backend::AttentionShape,
        keys: &Vec<f32>,
        values: &Vec<f32>,
        cache: &mut CPUKVCache,
    ) -> Result<(), EngineError> {
        Self::check(s.valid_kv(cache.len(), cache.width, keys.len(), values.len()), "KV update")?;
        cache.push(keys, values)
    }

    fn gated_attention(
        &self,
        input: AttentionInput<'_, CPUBackend>,
        cache: &mut CPUKVCache,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        let AttentionInput { shape: s, query_gate, keys, values, selection } = input;
        let (hd, heads, kv_heads) = (s.head_dim, s.heads, s.kv_heads);
        Self::check(s.valid_queries(query_gate.len(), out.len()), "attention geometry")?;
        if let Some(lists) = selection {
            CPUBackend::check(
                lists.width > 0 && s.n.checked_mul(lists.width) == Some(lists.positions.len()),
                "selection size",
            )?;
            CPUBackend::check(
                lists
                    .positions
                    .chunks_exact(lists.width)
                    .enumerate()
                    .all(|(t, positions)| positions.iter().all(|p| *p < 0 || *p as usize <= s.start + t)),
                "selection beyond the token",
            )?;
        }
        self.store_kv(s, keys, values, cache)?;
        let cache: &CPUKVCache = cache;
        if selection.is_none() && !self.kernels.is_exact() {
            #[cfg(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64")))]
            if s.n >= 32 && self.kernels.install(|| attention::prefill(cache, s, query_gate, out)) {
                return Ok(());
            }
        }
        let group: usize = heads / kv_heads;
        self.kernels.install(|| {
            let independent = |(index, o): (usize, &mut [f32])| {
                let (t, head) = (index / heads, index % heads);
                let kv: usize = head / group;
                let q: &[f32] = &query_gate[(t * heads + head) * 2 * hd..][..hd];
                let gate: &[f32] = &query_gate[(t * heads + head) * 2 * hd + hd..][..hd];
                let row = |p: usize| (&cache.key(p)[kv * hd..][..hd], &cache.value(p)[kv * hd..][..hd]);
                match selection {
                    Some(lists) => Ops::attention_f16(
                        self.kernels.dot(),
                        q,
                        lists.positions[t * lists.width..(t + 1) * lists.width]
                            .iter()
                            .filter(|p| **p >= 0)
                            .map(|p| row(*p as usize)),
                        None,
                        o,
                    ),
                    None => Ops::attention_f16(self.kernels.dot(), q, (0..s.start + t + 1).map(row), None, o),
                }
                for (v, g) in o.iter_mut().zip(gate) {
                    *v *= Ops::sigmoid(*g);
                }
            };
            #[cfg(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64")))]
            if selection.is_none()
                && !self.kernels.is_exact()
                && s.n <= crate::kernels::SHORT_TOKENS
                && cache.len() >= attention::GROUPED_PREFIX
                && (group == 6 || group.is_multiple_of(4))
            {
                // Preserve the arithmetic of individual decode calls, even
                // when the window straddles a dispatch or page boundary.
                let width = hd * heads;
                for (t, dst) in out.chunks_exact_mut(width).enumerate() {
                    let one = crate::backend::AttentionShape { start: s.start + t, n: 1, ..s };
                    let qg = &query_gate[t * width * 2..][..width * 2];
                    if !attention::decode(cache, one, qg, dst) {
                        dst.par_chunks_mut(hd).enumerate().for_each(|(h, o)| independent((t * heads + h, o)));
                    }
                }
                return;
            }
            out.par_chunks_mut(hd).enumerate().for_each(independent);
        });
        Ok(())
    }

    fn indexer_cache(&self, shape: &BlockSelectShape) -> Result<BlockIndexer, EngineError> {
        Self::check(shape.dim > 0 && shape.block > 0, "block indexer shape")?;
        Ok(BlockIndexer::new(shape.dim))
    }

    fn select_blocks(
        &self,
        queries: &Vec<f32>,
        raw_keys: &Vec<f32>,
        shape: BlockSelectShape,
        key_norm: &Vec<f32>,
        rope: &Rope,
        cache: &mut BlockIndexer,
    ) -> Result<Option<PositionLists>, EngineError> {
        cache.update(queries, raw_keys, &shape, key_norm, rope, &self.kernels)
    }

    fn experts(&self, layers: Vec<Vec<ExpertMatrices>>) -> Result<Vec<Vec<ExpertMatrices>>, EngineError> {
        Ok(layers)
    }

    fn moe(
        &self,
        x: &Vec<f32>,
        n: usize,
        logits: &Vec<f32>,
        fixed: Option<&[usize]>,
        experts: &Vec<ExpertMatrices>,
        routing: &Routing,
        shared: Option<SharedExpert<'_, CPUBackend>>,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        CPUBackend::check(experts.len() == routing.experts && logits.len() == n * routing.experts, "router size")?;
        let hidden: usize = experts.first().map(|e| e.gate.columns).unwrap_or(0);
        CPUBackend::check(x.len() == n * hidden && out.len() == n * hidden, "expert input size")?;
        let routes: Vec<Route> = self.kernels.install(|| routing.routes(logits, n, fixed))?;
        let batches: ExpertBatches = ExpertBatches::new(&routes, routing.experts);
        let jobs: Vec<(&ExpertMatrices, &[(usize, usize)])> =
            batches.batches.iter().map(|(e, tokens)| (&experts[*e], tokens.as_slice())).collect();
        let results: Vec<Vec<f32>> = self.experts(&jobs, x, routing.swiglu_limit);
        // Sum each token's experts in the order of its route, whatever order they ran in.
        let k: usize = routing.top_k;
        let mut by_slot: Vec<Option<&[f32]>> = vec![None; n * k];
        for ((_, tokens), y) in batches.batches.iter().zip(&results) {
            for ((t, slot), row) in tokens.iter().zip(y.chunks_exact(hidden)) {
                by_slot[t * k + slot] = Some(row);
            }
        }
        for (t, o) in out.chunks_exact_mut(hidden).enumerate() {
            o.fill(0.0);
            for (slot, (_, w)) in routes[t].iter().enumerate() {
                let row: &[f32] = by_slot[t * k + slot].expect("every routed slot ran");
                Ops::axpy(o, *w, row);
            }
        }
        match shared {
            Some(s) => s.add_to(self, x, n, hidden, out),
            None => Ok(()),
        }
    }

    fn recurrent_state(&self, shape: &DeltaNetShape) -> Result<CPURecurrentState, EngineError> {
        shape.check()?;
        Ok(CPURecurrentState {
            conv: self.zeros(shape.channels() * (shape.conv_kernel - 1))?,
            state: self.zeros(shape.value_heads * shape.key_dim * shape.value_dim)?,
        })
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn try_attention_project(
        &self,
        x: &Vec<f32>,
        layer: crate::backend::AttentionBlock<'_, Self>,
        cache: &mut CPUKVCache,
        out: &mut Vec<f32>,
    ) -> Result<bool, EngineError> {
        let s = layer.shape;
        if self.kernels.is_exact()
            || s.head_dim != 256
            || s.n < 16
            || (layer.rope.dimensions, layer.rope.offset, layer.rope.interleaved) != (64, 0, false)
        {
            return Ok(false);
        }
        let Some(Ok(mut metal)) = self.metal.as_ref().map(|m| m.lock()) else {
            return Ok(false);
        };
        let [q, k, v, o] = layer.matrices;
        let [gate, up, down] = layer.block.ffn;
        let width = layer.block.input_norm.len();
        Self::check(
            cache.width > 0
                && s.start == cache.len()
                && s.start.checked_add(s.n).is_some()
                && s.kv_heads.checked_mul(s.head_dim) == Some(cache.width)
                && s.heads > 0
                && s.heads.is_multiple_of(s.kv_heads)
                && s.heads.checked_mul(s.head_dim) == Some(o.columns)
                && o.columns.checked_mul(2) == Some(q.rows)
                && k.rows == cache.width
                && v.rows == cache.width
                && [q, k, v, gate, up].iter().all(|m| m.columns == width)
                && o.rows == width
                && gate.rows == up.rows
                && down.columns == gate.rows
                && down.rows == width
                && width.checked_mul(s.n) == Some(x.len())
                && out.len() == x.len(),
            "attention block shape",
        )?;
        metal.attention_project(x, layer, cache, out)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn delta_span(&self, n: usize) -> usize {
        if self.metal.is_some() && !self.kernels.is_exact() && n >= 16 { 3 } else { 1 }
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn try_delta_group(
        &self,
        x: &Vec<f32>,
        n: usize,
        steps: &mut [crate::backend::DeltaPass<'_, Self>],
        out: &mut Vec<f32>,
    ) -> Result<bool, EngineError> {
        if n == 0 || self.kernels.is_exact() || !(1..=3).contains(&steps.len()) {
            return Ok(false);
        }
        let Some(Ok(mut metal)) = self.metal.as_ref().map(|m| m.lock()) else {
            return Ok(false);
        };
        for step in steps.iter() {
            let weights = step.weights;
            let block = step.block.as_ref();
            let s = weights.shape;
            if (s.key_dim, s.value_dim, s.conv_kernel) != (128, 128, 4) {
                return Ok(false);
            }
            s.check()?;
            let input = [&weights.qkv, &weights.gate, &weights.alpha, &weights.beta];
            Self::check(
                weights.hidden.checked_mul(n) == Some(x.len())
                    && x.len() == out.len()
                    && input.iter().all(|m| m.columns == weights.hidden)
                    && weights.output.columns == s.value_heads * s.value_dim
                    && weights.output.rows == weights.hidden,
                "Gated DeltaNet projection sizes",
            )?;
            if let Some(block) = block {
                let [gate, up, down] = block.ffn;
                Self::check(
                    block.input_norm.len() == weights.hidden
                        && block.post_norm.len() == weights.hidden
                        && gate.columns == weights.hidden
                        && up.columns == weights.hidden
                        && gate.rows == up.rows
                        && down.columns == gate.rows
                        && down.rows == weights.hidden,
                    "Gated DeltaNet block sizes",
                )?;
            }
        }
        Ok(metal.delta_project(x, n, steps, out))
    }

    fn delta_net(
        &self,
        input: DeltaNetInput<'_, CPUBackend>,
        state: &mut CPURecurrentState,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        let s: DeltaNetShape = input.shape;
        let n: usize = input.n;
        s.check()?;
        let channels: usize = s.channels();
        let inner: usize = s.value_heads * s.value_dim;
        let (dk, dv, hv, hk) = (s.key_dim, s.value_dim, s.value_heads, s.key_heads);
        let k: &CPUKernels = &self.kernels;
        let taps: usize = s.conv_kernel;
        let history = taps - 1;
        let valid = |width: usize, values: &[f32]| n.checked_mul(width) == Some(values.len());
        CPUBackend::check(
            valid(channels, input.qkv)
                && valid(inner, input.z)
                && valid(inner, out)
                && valid(hv, input.alpha)
                && valid(hv, input.beta)
                && input.a.len() == hv
                && input.dt_bias.len() == hv
                && input.norm.len() == dv
                && input.conv.len() == taps * channels
                && state.conv.len() == history * channels
                && Some(state.state.len()) == s.state_values(),
            "Gated DeltaNet input and state sizes",
        )?;
        if n == 0 {
            return Ok(());
        }
        // Convolve each token directly over the history and the new inputs.
        let mut qkv = self.zeros(input.qkv.len())?;
        // Allocate both workspaces before changing the convolution history.
        let mut scratch = if n == 1 { Vec::new() } else { self.zeros(out.len())? };
        let query_scale: f32 = 1.0 / (dk as f32).sqrt();
        let convolve = |(t, out): (usize, &mut [f32])| {
            for (j, weights) in input.conv.chunks_exact(channels).enumerate() {
                let position = t + j;
                let (rows, row) = if position < history {
                    (state.conv.as_slice(), position)
                } else {
                    (input.qkv.as_slice(), position - history)
                };
                let x = &rows[row * channels..(row + 1) * channels];
                for ((o, w), x) in out.iter_mut().zip(weights).zip(x) {
                    *o += w * x;
                }
            }
            for o in out.iter_mut() {
                *o = Ops::silu(*o);
            }
            let (query, rest) = out.split_at_mut(hk * dk);
            for head in query.chunks_exact_mut(dk) {
                Ops::l2_normalize(head, 1e-6);
                for value in head {
                    *value *= query_scale;
                }
            }
            for head in rest[..hk * dk].chunks_exact_mut(dk) {
                Ops::l2_normalize(head, 1e-6);
            }
        };
        if n == 1 {
            convolve((0, &mut qkv));
        } else {
            k.install(|| qkv.par_chunks_mut(channels).enumerate().for_each(convolve));
        }
        let new_rows = n.min(history);
        state.conv.copy_within(new_rows * channels.., 0);
        state.conv[(history - new_rows) * channels..].copy_from_slice(&input.qkv[(n - new_rows) * channels..]);
        // The recurrence: value heads are independent, tokens are sequential.
        let by_head = if n == 1 { out.as_mut_slice() } else { scratch.as_mut_slice() };
        let qkv: &[f32] = &qkv;
        k.install(|| {
            state.state.par_chunks_mut(dk * dv).zip(by_head.par_chunks_mut(n * dv)).enumerate().for_each(
                |(h, (s, out))| {
                    delta::head(&input, qkv, h, s, out, k.is_exact());
                    for (t, o) in out.chunks_exact_mut(dv).enumerate() {
                        Ops::rms_norm_in_place(o, input.norm, input.shape.eps);
                        let at = t * inner + h * dv;
                        for (v, g) in o.iter_mut().zip(&input.z[at..at + dv]) {
                            *v *= match input.shape.gate {
                                GateActivation::SiLU => Ops::silu(*g),
                                GateActivation::Sigmoid => Ops::sigmoid(*g),
                            };
                        }
                    }
                },
            );
        });
        if n == 1 {
            return Ok(());
        }
        // Write contiguous output rows in token order.
        for (t, row) in out.chunks_exact_mut(inner).enumerate() {
            for (h, head) in row.chunks_exact_mut(dv).enumerate() {
                head.copy_from_slice(&scratch[(h * n + t) * dv..][..dv]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn a_rewind_shares_the_last_page_until_the_first_write() {
        let b = CPUBackend::new(CPUKernels::new(1));
        let mut cache = b.kv_cache(2).unwrap();
        let page = CPUKVCache::PAGE;
        cache.push(&vec![2.0; page * 4], &vec![3.0; page * 4]).unwrap();
        let mut fork = b.fork_kv_cache(&cache).unwrap();
        b.truncate_kv_cache(&mut fork, page + 5).unwrap();
        assert!(Arc::ptr_eq(&cache.values[1], &fork.values[1]));
        fork.push(&[7.0; 2], &[8.0; 2]).unwrap();
        assert_eq!(fork.key(page + 4)[0].to_f32(), 2.0);
        assert_eq!(fork.value(page + 5)[0].to_f32(), 8.0);
        assert_eq!(cache.value(page + 5)[0].to_f32(), 3.0);
        assert!(Arc::ptr_eq(&cache.keys[0], &fork.keys[0]));
        assert!(!Arc::ptr_eq(&cache.keys[1], &fork.keys[1]));
        assert_eq!(fork.keys[1].len(), 12);
        assert!(fork.keys[1].capacity() >= 2 * page);
        // The original page is now private. Reuse its allocation and
        // overwrite its old suffix, including across a page boundary.
        cache.truncate(page + 1);
        cache.push(&vec![4.0; 2 * page], &vec![5.0; 2 * page]).unwrap();
        assert_eq!(cache.len(), page * 2 + 1);
        assert_eq!(cache.key(page)[0].to_f32(), 2.0);
        assert_eq!(cache.key(page + 1)[0].to_f32(), 4.0);
        assert_eq!(cache.value(page * 2)[0].to_f32(), 5.0);
        assert_eq!(fork.key(page + 5)[0].to_f32(), 7.0);
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn metal_sees_only_the_committed_prefix_and_returns_half_bits_without_rounding() {
        let b = CPUBackend::new(CPUKernels::new(1));
        let mut cache = b.kv_cache(2).unwrap();
        let page = CPUKVCache::PAGE;
        cache.push(&vec![2.0; page * 4], &vec![3.0; page * 4]).unwrap();
        let mut fork = b.fork_kv_cache(&cache).unwrap();
        b.truncate_kv_cache(&mut fork, 2 * page - 1).unwrap();
        let pages = fork.half_pages().unwrap();
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].0.len(), 2 * page);
        assert_eq!(pages[1].0.len(), 2 * page - 2);
        assert_eq!(pages[1].1.len(), 2 * page - 2);
        let bits = [0x8000, 1, 0x8001, 0x3c00, 0x4001, 0x7bff, 0x1234, 0x4321];
        fork.push_bits(&bits).unwrap();
        let pages = fork.half_pages().unwrap();
        assert_eq!(&pages[1].0[2 * page - 2..], &bits[..2]);
        assert_eq!(pages[2].0, &bits[2..4]);
        assert_eq!(&pages[1].1[2 * page - 2..], &bits[4..6]);
        assert_eq!(pages[2].1, &bits[6..]);
        assert_eq!(cache.value(2 * page - 1)[0].to_f32(), 3.0);
    }

    #[test]
    fn failed_kv_appends_leave_a_reusable_prefix_and_do_not_change_a_fork() {
        let b = CPUBackend::new(CPUKernels::new(1));
        let page = CPUKVCache::PAGE;
        for start in [0, page - 1, page] {
            let mut original = b.kv_cache(1).unwrap();
            original.push(&vec![2.0; start], &vec![3.0; start]).unwrap();
            let allocations = if start == page - 1 { 6 } else { 4 };
            for fail_at in 0..allocations {
                let mut cache = b.fork_kv_cache(&original).unwrap();
                let mut calls = 0;
                let result = cache.push_with(&vec![4.0; page + 2], &vec![5.0; page + 2], |capacity, prefix| {
                    calls += 1;
                    if calls == fail_at + 1 {
                        return Err(EngineError::Device("injected allocation failure".into()));
                    }
                    crate::pages::page(capacity, prefix)
                });
                assert!(result.is_err());
                assert_eq!(cache.len(), start);
                assert_eq!(cache.keys.len(), start.div_ceil(page));
                assert_eq!(cache.keys.len(), cache.values.len());
                cache.push(&[7.0], &[8.0]).unwrap();
                for i in 0..start {
                    assert_eq!(cache.key(i), original.key(i));
                    assert_eq!(cache.value(i), original.value(i));
                }
                assert_eq!(cache.key(start)[0].to_f32(), 7.0);
                assert_eq!(cache.value(start)[0].to_f32(), 8.0);
                assert_eq!(original.len(), start);
            }
        }
    }

    #[test]
    fn impossible_page_capacity_returns_an_error() {
        assert!(crate::pages::page::<f16>(usize::MAX, &[]).is_err());
    }
}
