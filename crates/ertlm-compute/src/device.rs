//! The [`Backend`] on a device that Mibri reaches.

mod caches;
mod dense;
mod experts;
mod options;
mod profile;
mod recurrent;
mod weights;

use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ertlm_device::{
    BlockSelection, Device, DeviceBuffer, DeviceInfo, DeviceSettings, HeadNorm as DeviceHeadNorm, PagedIndexer,
    PagedKV, Rotation,
};

use self::caches::CachePages;

pub use self::experts::DeviceExperts;
use self::experts::{CallQueue, Copier, CopyRing, ExpertCaches};
pub use self::options::DeviceOptions;
use self::profile::Profile;
pub use self::recurrent::DeviceRecurrentState;
pub use self::weights::{DeviceMatrix, DeviceWeight, HostMatrix};
use crate::backend::{Backend, SharedExpert};
use crate::choice::DeviceChoice;
use crate::error::ComputeError;
use crate::host::HostBackend;
use crate::host::indexer::BlockIndexer;
use crate::host::kernels::HostKernels;
use crate::host::latent::{IndexInputs, LatentCache, LatentInputs, LatentParams};
use crate::host::values::HostValues;
use crate::lock::Locked;
use crate::matrix::Matrix;
use crate::operands::{
    Activation, AttentionInput, AttentionShape, BlockSelectShape, DeltaNetInput, DeltaNetShape, HeadLayout, HeadNorm,
    HeadRope, LatentTensors, NgramMixInput,
};
use crate::rope::Rope;
use crate::routing::{ExpertMatrices, Routing};

/// The [`Backend`] on a device: a GPU through Vulkan, CUDA, HIP or Metal, or
/// the processor through Mibri.
///
/// Where the device shares the processor's memory, weights stay in the model
/// file, which it reads in place. Else weights go to the device's memory while
/// it has room beyond a reserve kept for caches and work buffers; the rest
/// stay in the model file and are computed by the processor, which reads the
/// activations back for them. The routed experts of each mixture-of-experts
/// layer share what memory is left once the dense weights are placed, and
/// the experts used most are moved into it as the model runs (see
/// [`DeviceExperts`]).
pub struct DeviceBackend {
    device: Arc<Device>,
    /// Computes what the device does not hold.
    host: Arc<HostBackend>,
    options: DeviceOptions,
    /// The operations' times, if they are measured.
    profile: Option<Profile>,
    /// Rope frequency tables, uploaded once each.
    ropes: Mutex<HashMap<Vec<u32>, Arc<DeviceBuffer>>>,
    /// Key/value caches and indexers.
    caches: CachePages,
    /// Bytes of pinned memory held by matrices left in host memory.
    pinned: Arc<AtomicUsize>,
    expert_caches: Arc<ExpertCaches>,
    ring: CopyRing,
    calls: Mutex<CallQueue>,
    /// Copies the experts of layers that run soon.
    ahead: Copier,
    /// Moves experts into the slots of others.
    mover: Copier,
}

/// `len` f32 values on the device.
pub struct DeviceTensor {
    buffer: DeviceBuffer,
    len: usize,
}

impl DeviceBackend {
    /// Open a device. `kernels` compute what does not fit on it.
    pub fn open(
        info: &DeviceInfo,
        kernels: HostKernels,
        options: DeviceOptions,
    ) -> Result<DeviceBackend, ComputeError> {
        let settings = DeviceSettings { memory: options.memory, cache: options.cache.clone() };
        let device = Device::open(info, settings)?;
        let expert_caches = Arc::new(ExpertCaches::default());
        let reclaimed = Arc::clone(&expert_caches);
        device.set_reclaim(Some(Box::new(move |missing| reclaimed.reclaim(missing))));
        Ok(DeviceBackend {
            device,
            host: Arc::new(HostBackend::new(kernels)),
            profile: options.profile.then(Profile::default),
            ropes: Mutex::default(),
            caches: CachePages::new(
                options.kv_type,
                options.kv_floor,
                options.kv_positions.unwrap_or(DeviceOptions::DEFAULT_KV_POSITIONS),
            ),
            pinned: Arc::default(),
            expert_caches,
            ring: CopyRing::default(),
            calls: Mutex::default(),
            ahead: Copier::new("ertlm-ahead"),
            mover: Copier::new("ertlm-mover"),
            options,
        })
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Run `f` as operation `name`: when profiling, wait for the device
    /// before and after and count the time.
    fn timed<T>(&self, name: &'static str, f: impl FnOnce() -> Result<T, ComputeError>) -> Result<T, ComputeError> {
        let Some(profile) = &self.profile else { return f() };
        self.device.synchronize()?;
        let started = Instant::now();
        let result = f();
        self.device.synchronize()?;
        profile.add(name, started.elapsed());
        result
    }

    fn reserve(&self) -> usize {
        self.options.reserve.unwrap_or(DeviceOptions::DEFAULT_RESERVE)
    }

    /// Device memory weights may still take.
    fn room(&self) -> usize {
        let (free, _) = self.device.memory();
        free.saturating_sub(self.reserve())
    }

    /// Temporaries of the longest pass beyond what the reserve covers.
    /// Passes longer than [`DeviceBackend::PLACED_PASS_TOKENS`] take the rest
    /// of their room from the experts when they run, so that generation
    /// keeps those experts.
    fn extra_work(&self) -> usize {
        if self.is_unified() {
            return 0; // Passes are short there (see longest_pass).
        }
        self.options
            .prefill_tokens
            .unwrap_or(DeviceOptions::RESERVE_TOKENS)
            .min(DeviceBackend::PLACED_PASS_TOKENS)
            .saturating_sub(DeviceOptions::RESERVE_TOKENS)
            .saturating_mul(DeviceBackend::TEMPORARY_PER_TOKEN)
    }

    fn rope_table(&self, rope: &Rope) -> Result<Arc<DeviceBuffer>, ComputeError> {
        let key: Vec<u32> = rope.inverse_frequencies().iter().map(|f| f.to_bits()).collect();
        let mut ropes = self.ropes.locked();
        if let Some(table) = ropes.get(&key) {
            return Ok(Arc::clone(table));
        }
        let table = Arc::new(self.device.upload_f32(rope.inverse_frequencies())?);
        ropes.insert(key, Arc::clone(&table));
        Ok(table)
    }

    /// `rope` with its table of frequencies.
    fn rotation<'a>(rope: &Rope, table: &'a DeviceBuffer) -> Rotation<'a> {
        Rotation {
            inverse_frequencies: table,
            pairs: rope.dimensions / 2,
            offset: rope.offset,
            interleaved: rope.interleaved,
            magnitude: rope.magnitude(),
        }
    }

    fn check(condition: bool, what: &str) -> Result<(), ComputeError> {
        if condition { Ok(()) } else { Err(ComputeError::Invalid(format!("{what} do not match"))) }
    }

    fn tensor_bytes(len: usize) -> Result<usize, ComputeError> {
        len.checked_mul(size_of::<f32>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or_else(|| ComputeError::Invalid("tensor byte size overflow".into()))
    }
}

impl Backend for DeviceBackend {
    type Tensor = DeviceTensor;
    type Weight = DeviceWeight;
    type KVCache = PagedKV;
    type RecurrentState = DeviceRecurrentState;
    type Experts = DeviceExperts;
    type IndexerCache = PagedIndexer;
    type Selection = BlockSelection;

    fn name(&self) -> String {
        let info = self.device.info();
        // The number a user names it by (see [`crate::DeviceChoice`]).
        let number = Device::list_of(info.backend).iter().position(|d| d.index == info.index).unwrap_or(0);
        format!("{}:{number} ({})", DeviceChoice::name_of(info.backend), info.name)
    }

    fn host_kernels(&self) -> &HostKernels {
        self.host.kernels()
    }

    fn weight(&self, m: &Matrix) -> Result<DeviceWeight, ComputeError> {
        if Device::supports_type(m.element_type.id())
            && let Some(device) = self.device_matrix(m, self.room())?
        {
            return Ok(DeviceWeight::Device(device));
        }
        Ok(DeviceWeight::Host(self.host_matrix(m.clone(), None)))
    }

    fn dense_loader<'a>(
        &self,
        tensors: impl Iterator<Item = &'a ertlm_gguf::GGUFTensorInfo>,
    ) -> Result<impl Fn(&Matrix) -> Result<DeviceWeight, ComputeError>, ComputeError> {
        let plan = if self.options.copy_tokens > 1 && !self.is_unified() {
            dense::Plan::new(tensors, self.room())
        } else {
            dense::Plan::default()
        };
        Ok(move |m: &Matrix| plan.place(self, m))
    }

    fn tensor(&self, values: &[f32]) -> Result<DeviceTensor, ComputeError> {
        self.timed("tensor", || Ok(DeviceTensor { buffer: self.device.upload_f32(values)?, len: values.len() }))
    }

    fn output(&self, len: usize) -> Result<DeviceTensor, ComputeError> {
        Ok(DeviceTensor { buffer: self.device.alloc(DeviceBackend::tensor_bytes(len)?)?, len })
    }

    fn zeros(&self, len: usize) -> Result<DeviceTensor, ComputeError> {
        Ok(DeviceTensor { buffer: self.device.zeros(DeviceBackend::tensor_bytes(len)?)?, len })
    }

    fn finish_pass(&self) -> Result<(), ComputeError> {
        Ok(self.device.synchronize()?)
    }

    fn read(&self, t: &DeviceTensor) -> Result<Vec<f32>, ComputeError> {
        self.timed("read", || Ok(t.buffer.download_f32(t.len)?))
    }

    fn greedy(&self, logits: DeviceTensor, width: usize, out: &mut [Option<u32>]) -> Result<(), ComputeError> {
        DeviceBackend::check(width > 0 && width.checked_mul(out.len()) == Some(logits.len), "greedy logits")?;
        if !out.is_empty() && self.timed("greedy", || Ok(self.device.greedy(&logits.buffer, width, out)?))? {
            return Ok(());
        }
        HostValues::greedy_rows(&self.read(&logits)?, width, out)
    }

    fn slice(&self, t: &DeviceTensor, start: usize, len: usize) -> Result<DeviceTensor, ComputeError> {
        self.timed("slice", || {
            DeviceBackend::check(start.checked_add(len).is_some_and(|end| end <= t.len), "tensor slice bounds")?;
            let mut out: DeviceTensor = self.output(len)?;
            out.buffer.copy_f32(0, &t.buffer, start, len)?;
            Ok(out)
        })
    }

    fn matmuls(
        &self,
        x: &DeviceTensor,
        n: usize,
        products: &mut [(&DeviceWeight, &mut DeviceTensor)],
    ) -> Result<(), ComputeError> {
        self.timed("matmuls", || self.multiply(x, n, products))
    }

    fn rms_norm(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        eps: f32,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("rms_norm", || {
            let width: usize = weight.len;
            DeviceBackend::check(width > 0 && x.len == out.len && x.len.is_multiple_of(width), "norm sizes")?;
            Ok(self.device.rms_norm(&x.buffer, &weight.buffer, eps, x.len / width, width, 1, &mut out.buffer)?)
        })
    }

    fn group_rms_norm(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        group: usize,
        eps: f32,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("group_rms_norm", || {
            DeviceBackend::check(group > 0 && weight.len > 0 && weight.len.is_multiple_of(group), "norm group")?;
            DeviceBackend::check(x.len == out.len && x.len.is_multiple_of(weight.len), "norm sizes")?;
            let groups: usize = weight.len / group;
            Ok(self.device.rms_norm(&x.buffer, &weight.buffer, eps, x.len / group, group, groups, &mut out.buffer)?)
        })
    }

    fn add(&self, x: &mut DeviceTensor, y: &DeviceTensor) -> Result<(), ComputeError> {
        self.timed("add", || {
            let len: usize = x.len;
            Ok(self.device.add(&mut x.buffer, &y.buffer, len)?)
        })
    }

    fn activate(&self, x: &mut DeviceTensor, scale: f32, f: Activation) -> Result<(), ComputeError> {
        self.timed("activate", || Ok(self.device.activate(&mut x.buffer, x.len, scale, f)?))
    }

    fn scale_rows(&self, x: &mut DeviceTensor, s: &DeviceTensor) -> Result<(), ComputeError> {
        self.timed("scale_rows", || {
            DeviceBackend::check(s.len > 0 && x.len > 0 && x.len.is_multiple_of(s.len), "row scales")?;
            let width: usize = x.len / s.len;
            Ok(self.device.scale_rows(&mut x.buffer, &s.buffer, s.len, width)?)
        })
    }

    fn hyper_mix(
        &self,
        normed: &DeviceTensor,
        gate: &DeviceTensor,
        n: usize,
        streams: usize,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("hyper_mix", || {
            DeviceBackend::check(
                n > 0
                    && streams > 0
                    && normed.len == gate.len
                    && out.len > 0
                    && out.len.checked_mul(streams) == Some(normed.len)
                    && out.len.is_multiple_of(n),
                "hyper-connection mix sizes",
            )?;
            let width: usize = out.len / n;
            Ok(self.device.hyper_mix(&normed.buffer, &gate.buffer, n, streams, width, &mut out.buffer)?)
        })
    }

    fn hyper_combine_norm(
        &self,
        residual: &mut DeviceTensor,
        block: &DeviceTensor,
        weights: &DeviceTensor,
        streams: usize,
        norm: &DeviceTensor,
        group: usize,
        eps: f32,
        normed: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        // One pass when each stream of a row is one group of the norm.
        if streams == 0
            || group.checked_mul(streams) != Some(norm.len)
            || block.len.checked_mul(streams) != Some(residual.len)
        {
            self.hyper_combine(residual, block, weights, streams)?;
            return self.group_rms_norm(residual, norm, group, eps, normed);
        }
        self.timed("hyper_combine_norm", || {
            DeviceBackend::check(weights.len.is_multiple_of(streams), "hyper-connection combine sizes")?;
            let n: usize = weights.len / streams;
            DeviceBackend::check(
                n > 0 && group > 0 && n.checked_mul(group) == Some(block.len) && normed.len == residual.len,
                "hyper-connection combine rows",
            )?;
            Ok(self.device.hyper_combine_norm(
                &mut residual.buffer,
                &block.buffer,
                &weights.buffer,
                n,
                streams,
                group,
                &norm.buffer,
                eps,
                &mut normed.buffer,
            )?)
        })
    }

    fn hyper_combine(
        &self,
        residual: &mut DeviceTensor,
        block: &DeviceTensor,
        weights: &DeviceTensor,
        streams: usize,
    ) -> Result<(), ComputeError> {
        self.timed("hyper_combine", || {
            DeviceBackend::check(
                streams > 0
                    && block.len > 0
                    && block.len.checked_mul(streams) == Some(residual.len)
                    && weights.len.is_multiple_of(streams),
                "hyper-connection combine sizes",
            )?;
            let n: usize = weights.len / streams;
            DeviceBackend::check(n > 0 && block.len.is_multiple_of(n), "hyper-connection combine rows")?;
            Ok(self.device.hyper_combine(
                &mut residual.buffer,
                &block.buffer,
                &weights.buffer,
                n,
                streams,
                block.len / n,
            )?)
        })
    }

    fn ngram_mix(
        &self,
        input: NgramMixInput<'_, DeviceBackend>,
        history: &mut DeviceTensor,
        hidden: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("ngram_mix", || {
            let norms = [&input.key_norm.buffer, &input.query_norm.buffer, &input.conv_norm.buffer];
            Ok(self.device.ngram_mix(
                input.n,
                input.shape,
                &input.key.buffer,
                &input.value.buffer,
                norms,
                &input.conv.buffer,
                &mut history.buffer,
                &mut hidden.buffer,
            )?)
        })
    }

    fn swiglu(&self, gate: &mut DeviceTensor, up: &DeviceTensor, limit: Option<f32>) -> Result<(), ComputeError> {
        self.timed("swiglu", || {
            DeviceBackend::check(gate.len == up.len, "swiglu sizes")?;
            let len: usize = gate.len;
            Ok(self.device.swiglu(&mut gate.buffer, &up.buffer, len, limit)?)
        })
    }

    fn stream_mix(
        &self,
        x: &DeviceTensor,
        weights: &DeviceTensor,
        n: usize,
        streams: usize,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("stream_mix", || {
            DeviceBackend::check(n > 0 && out.len.is_multiple_of(n), "stream mix sizes")?;
            let width: usize = out.len / n;
            Ok(self.device.stream_mix(&x.buffer, &weights.buffer, n, streams, width, &mut out.buffer)?)
        })
    }

    fn stream_post(
        &self,
        block: &DeviceTensor,
        x: &DeviceTensor,
        post: &DeviceTensor,
        comb: &DeviceTensor,
        n: usize,
        streams: usize,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("stream_post", || {
            DeviceBackend::check(n > 0 && block.len.is_multiple_of(n), "stream post sizes")?;
            let width: usize = block.len / n;
            Ok(self.device.stream_post(
                &block.buffer,
                &x.buffer,
                &post.buffer,
                &comb.buffer,
                n,
                streams,
                width,
                &mut out.buffer,
            )?)
        })
    }

    fn copy_columns(
        &self,
        src: &DeviceTensor,
        src_row: usize,
        src_at: usize,
        dst: &mut DeviceTensor,
        dst_row: usize,
        dst_at: usize,
        n: usize,
        width: usize,
    ) -> Result<(), ComputeError> {
        self.timed("copy_columns", || {
            Ok(self.device.copy_columns(
                (&src.buffer, src_row, src_at),
                (&mut dst.buffer, dst_row, dst_at),
                n,
                width,
            )?)
        })
    }

    fn latent_attention(
        &self,
        params: &LatentParams,
        input: LatentTensors<'_, DeviceBackend>,
        cache: &mut LatentCache,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("latent_attention", || {
            // The attention runs on the host (see crate::host::latent): its inputs are read back.
            let queries: Vec<f32> = self.read(input.queries)?;
            let keys: Vec<f32> = self.read(input.keys)?;
            let compress: Option<(Vec<f32>, Vec<f32>)> = match input.compress {
                Some((a, b)) => Some((self.read(a)?, self.read(b)?)),
                None => None,
            };
            let index: Option<[Vec<f32>; 4]> = match input.index {
                Some([a, b, c, d]) => Some([self.read(a)?, self.read(b)?, self.read(c)?, self.read(d)?]),
                None => None,
            };
            let inputs: LatentInputs<'_> = LatentInputs {
                n: input.n,
                start: input.start,
                queries: &queries,
                keys: &keys,
                compress: compress.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())),
                index: index.as_ref().map(|[kv, score, queries, weights]| IndexInputs { kv, score, queries, weights }),
            };
            let y: Vec<f32> = cache.forward(params, &inputs, self.host.kernels())?;
            DeviceBackend::check(y.len() == out.len, "latent attention output size")?;
            Ok(out.buffer.write_f32_at(0, &y)?)
        })
    }

    fn heads(
        &self,
        x: &mut DeviceTensor,
        layout: HeadLayout,
        norm: HeadNorm<'_, DeviceBackend>,
        rope: Option<HeadRope<'_>>,
    ) -> Result<(), ComputeError> {
        self.timed("heads", || {
            let norm = match norm {
                HeadNorm::None => DeviceHeadNorm::None,
                HeadNorm::Plain(eps) => DeviceHeadNorm::Plain(eps),
                HeadNorm::Weighted(weight, eps) => DeviceHeadNorm::Weighted(&weight.buffer, eps),
            };
            let table = rope.map(|r| self.rope_table(r.rope)).transpose()?;
            let rotation = rope
                .zip(table.as_deref())
                .map(|(r, table)| (DeviceBackend::rotation(r.rope, table), r.start, r.inverse));
            Ok(self.device.heads(&mut x.buffer, layout, norm, rotation)?)
        })
    }

    fn fork_kv_cache(&self, cache: &PagedKV) -> Result<PagedKV, ComputeError> {
        // The copy shares the pages until either writes to them.
        Ok(cache.fork())
    }

    fn truncate_kv_cache(&self, cache: &mut PagedKV, len: usize) -> Result<(), ComputeError> {
        Ok(cache.truncate(len)?)
    }

    fn truncate_indexer_cache(&self, cache: &mut PagedIndexer, len: usize, _block: usize) -> Result<(), ComputeError> {
        Ok(cache.truncate(len)?)
    }

    fn copy_recurrent_state(&self, state: &DeviceRecurrentState) -> Result<DeviceRecurrentState, ComputeError> {
        self.timed("copy_recurrent_state", || self.copy_state(state, false))
    }

    fn park_recurrent_state(&self, state: &DeviceRecurrentState) -> Result<DeviceRecurrentState, ComputeError> {
        self.timed("park_recurrent_state", || self.copy_state(state, true))
    }

    fn copy_indexer_cache(&self, cache: &PagedIndexer) -> Result<PagedIndexer, ComputeError> {
        Ok(cache.fork()?)
    }

    fn plan_kv_cache(&self, widths: &[usize], positions: usize) -> Result<(), ComputeError> {
        self.caches.plan(widths, positions)
    }

    fn plan_indexer_cache(&self, caches: &[(usize, usize)], positions: usize) -> Result<(), ComputeError> {
        self.caches.plan_indexers(caches, positions)
    }

    fn kv_cache(&self, width: usize) -> Result<PagedKV, ComputeError> {
        self.caches.kv_cache(&self.device, width)
    }

    fn store_kv(
        &self,
        s: AttentionShape,
        keys: &DeviceTensor,
        values: &DeviceTensor,
        cache: &mut PagedKV,
    ) -> Result<(), ComputeError> {
        DeviceBackend::check(s.valid_kv(cache.len(), cache.width(), keys.len, values.len), "KV update")?;
        cache.append(&keys.buffer, &values.buffer, s.n)?;
        Ok(())
    }

    fn gated_attention(
        &self,
        input: AttentionInput<'_, DeviceBackend>,
        cache: &mut PagedKV,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("gated_attention", || {
            let AttentionInput { shape: s, query_gate, keys, values, selection } = input;
            DeviceBackend::check(s.valid_queries(query_gate.len, out.len), "attention geometry")?;
            self.store_kv(s, keys, values, cache)?;
            if let Err(error) = cache.attention(&query_gate.buffer, s, selection, &mut out.buffer) {
                cache.truncate(s.start)?;
                return Err(error.into());
            }
            Ok(())
        })
    }

    fn indexer_cache(&self, shape: &BlockSelectShape) -> Result<PagedIndexer, ComputeError> {
        self.caches.indexer(&self.device, shape.dim, shape.block)
    }

    fn select_blocks(
        &self,
        queries: &DeviceTensor,
        raw_keys: &DeviceTensor,
        shape: BlockSelectShape,
        key_norm: &DeviceTensor,
        rope: &Rope,
        cache: &mut PagedIndexer,
    ) -> Result<Option<BlockSelection>, ComputeError> {
        self.timed("select_blocks", || {
            let dim: usize = shape.dim;
            DeviceBackend::check(
                shape.valid_sizes(queries.len, raw_keys.len)
                    && cache.dim() == dim
                    && cache.block() == shape.block
                    && key_norm.len == dim
                    && cache.len() == shape.start,
                "block selection sizes",
            )?;
            let table: Arc<DeviceBuffer> = self.rope_table(rope)?;
            let rotation: Rotation<'_> = DeviceBackend::rotation(rope, &table);
            cache.append(&raw_keys.buffer, shape.n, &key_norm.buffer, shape.eps, rotation)?;
            if BlockIndexer::keeps_everything(&shape) {
                return Ok(None);
            }
            Ok(Some(cache.select(&queries.buffer, shape.n, shape.heads, shape.top_blocks)?))
        })
    }

    fn experts(&self, layers: Vec<Vec<ExpertMatrices>>) -> Result<Vec<DeviceExperts>, ComputeError> {
        self.place_experts(layers)
    }

    fn prepare_experts(&self, experts: &DeviceExperts, n: usize, ahead: bool) -> Result<bool, ComputeError> {
        self.copy_experts_ahead(experts, n, ahead)
    }

    fn pass_tokens(&self, chunk: usize, most: usize) -> usize {
        self.longest_pass(chunk, most)
    }

    fn moe(
        &self,
        x: &DeviceTensor,
        n: usize,
        logits: &DeviceTensor,
        fixed: Option<&[usize]>,
        experts: &DeviceExperts,
        routing: &Routing,
        shared: Option<SharedExpert<'_, DeviceBackend>>,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("moe", || self.mixture(x, n, logits, fixed, experts, routing, shared, out))
    }

    fn recurrent_state(&self, shape: &DeltaNetShape) -> Result<DeviceRecurrentState, ComputeError> {
        self.new_recurrent_state(shape)
    }

    fn delta_net_pair(
        &self,
        input: &DeltaNetInput<'_, DeviceBackend>,
        state: &mut DeviceRecurrentState,
        out: &mut DeviceTensor,
    ) -> Result<Option<DeviceRecurrentState>, ComputeError> {
        if input.n != 2 {
            return Ok(None);
        }
        self.timed("delta_net", || self.step_delta_net(input, state, out, true))
    }

    fn delta_net(
        &self,
        input: DeltaNetInput<'_, DeviceBackend>,
        state: &mut DeviceRecurrentState,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        self.timed("delta_net", || self.step_delta_net(&input, state, out, false)).map(drop)
    }
}
