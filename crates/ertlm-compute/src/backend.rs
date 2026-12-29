//! The operations that model architectures are made of, on one device.

use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use ertlm_device::{
    AttentionSource, BlockSelection, Device, DeviceBuffer, DeviceInfo, DeviceSettings, HeadNorm as DeviceHeadNorm,
    KeyGroups, KeyQuery, PagedIndexer, PagedKV, PagedKeys, Rotation, Turn,
};

use crate::caches::CachePages;
use crate::choice::DeviceChoice;
use crate::dense;
use crate::error::ComputeError;
use crate::experts::{CallQueue, Copier, CopyRing, ExpertCaches, Experts};
use crate::lock::Locked;
use crate::matrix::Matrix;
use crate::operands::{
    Activation, AttentionInput, AttentionShape, BlockSelectShape, DeltaNetInput, DeltaNetShape, HeadLayout, HeadNorm,
    HeadRope, KeyChoice, NgramMixInput, SharedExpert,
};
use crate::options::DeviceOptions;
use crate::profile::Profile;
use crate::recurrent::RecurrentState;
use crate::rope::Rope;
use crate::routing::{ExpertMatrices, Routing};
use crate::values::HostValues;
use crate::weights::Weight;
use crate::workers::Workers;

/// Where a model's arithmetic runs: a graphics card, or the processor.
///
/// An architecture is written once against it. Every operation works
/// on `n` tokens at once (row-major, one row per token) and on the memory of
/// the device, so that weights and states never move.
///
/// Where the device shares the processor's memory, or is the processor, weights
/// stay in the model
/// file, which it reads in place. Else weights go to the device's memory while
/// it has room beyond a reserve kept for caches and work buffers; the rest
/// stay in the model file, and the processor computes their products with the same
/// kernels, for which the activations are read back. The routed experts of each
/// mixture-of-experts
/// layer share what memory is left once the dense weights are placed, and
/// the experts used most are moved into it as the model runs (see
/// [`Experts`]).
pub struct Backend {
    pub(crate) device: Arc<Device>,
    /// Computes what the device does not hold; opened when that is needed.
    processor: OnceLock<Arc<Device>>,
    /// For work of the host besides kernels.
    pub(crate) workers: Workers,
    pub(crate) options: DeviceOptions,
    /// The operations' times, if they are measured.
    profile: Option<Profile>,
    /// Rope frequency tables, uploaded once each.
    ropes: Mutex<HashMap<Vec<u32>, Arc<DeviceBuffer>>>,
    /// Key/value caches and indexers.
    pub(crate) caches: Arc<CachePages>,
    /// Bytes of pinned memory held by matrices left in host memory.
    pub(crate) pinned: Arc<AtomicUsize>,
    pub(crate) expert_caches: Arc<ExpertCaches>,
    pub(crate) ring: CopyRing,
    pub(crate) calls: Mutex<CallQueue>,
    /// Copies the experts of layers that run soon.
    pub(crate) ahead: Copier,
    /// Moves experts into the slots of others.
    pub(crate) mover: Copier,
    /// See [`Backend::skipped`].
    skipped: Vec<String>,
}

/// `len` f32 values on the device.
pub struct Tensor {
    pub(crate) buffer: DeviceBuffer,
    pub(crate) len: usize,
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Backend {
    /// Open the device that `choice` names.
    pub fn open(choice: DeviceChoice, options: DeviceOptions) -> Result<Backend, ComputeError> {
        let mut failure = ComputeError::Unsupported(format!("there is no device {choice}"));
        let mut skipped: Vec<String> = Vec::new();
        for info in choice.find()? {
            match Backend::open_device(&info, options.clone()) {
                Err(error) => {
                    skipped.push(format!("{} ({}): {error}", DeviceChoice::name_of(info.backend), info.name));
                    failure = error;
                }
                Ok(backend) => return Ok(Backend { skipped, ..backend }),
            }
        }
        Err(failure)
    }

    pub fn open_device(info: &DeviceInfo, options: DeviceOptions) -> Result<Backend, ComputeError> {
        let device = Device::open(info, Backend::settings(&options, options.memory))?;
        let expert_caches = Arc::new(ExpertCaches::default());
        // Passes are short where the device uses the host's memory, and there is no other for pages.
        let unified = device.info().unified_memory;
        let kv_floor = if unified { options.kv_floor.min(device.margin() / 2) } else { options.kv_floor };
        let caches = Arc::new(CachePages::new(
            options.kv_type,
            kv_floor,
            options.kv_positions.unwrap_or(DeviceOptions::DEFAULT_KV_POSITIONS),
        ));
        // An allocation that finds no memory takes what caches left unused, then experts'.
        // (The pages hold the device, which holds this.)
        let (reclaimed, pages) = (Arc::clone(&expert_caches), Arc::downgrade(&caches));
        device.set_reclaim(Some(Box::new(move |missing| {
            let trimmed = pages.upgrade().map_or(0, |pages| pages.trim());
            if trimmed < missing {
                reclaimed.reclaim(missing - trimmed);
            }
        })));
        Ok(Backend {
            device,
            processor: OnceLock::new(),
            workers: Workers::new(options.threads),
            profile: options.profile.then(Profile::default),
            ropes: Mutex::default(),
            caches,
            pinned: Arc::default(),
            expert_caches,
            ring: CopyRing::default(),
            calls: Mutex::default(),
            ahead: Copier::new("ertlm-ahead"),
            mover: Copier::new("ertlm-mover"),
            skipped: Vec::new(),
            options,
        })
    }

    fn settings(options: &DeviceOptions, memory: Option<usize>) -> DeviceSettings {
        DeviceSettings {
            memory,
            cache: options.cache.clone(),
            exact: options.exact,
            threads: options.threads,
            #[cfg(feature = "precompiled")]
            precompiled: vec![&ertlm_kernels::KERNELS],
            ..DeviceSettings::default()
        }
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Better devices that [`DeviceChoice::Auto`] passed over because they did not
    /// open, and why.
    pub fn skipped(&self) -> &[String] {
        &self.skipped
    }

    /// Why nothing can be computed any more, if a device failed.
    pub fn failure(&self) -> Option<ComputeError> {
        let processor = self.processor.get().and_then(|processor| processor.failure());
        self.device.failure().or(processor).map(ComputeError::from)
    }

    /// The processor as a device.
    pub(crate) fn processor(&self) -> Result<&Arc<Device>, ComputeError> {
        if self.device.is_processor() {
            return Ok(&self.device);
        }
        if let Some(processor) = self.processor.get() {
            return Ok(processor);
        }
        let info = Device::processor()
            .ok_or_else(|| ComputeError::Unsupported("Mibri has no kernels for this processor".into()))?;
        let opened = Device::open(&info, Backend::settings(&self.options, None))?;
        // (Another thread may have been faster.)
        Ok(self.processor.get_or_init(|| opened))
    }

    /// Run `f` as operation `name`: when profiling, wait for the device
    /// before and after and count the time.
    pub(crate) fn timed<T>(
        &self,
        name: &'static str,
        f: impl FnOnce() -> Result<T, ComputeError>,
    ) -> Result<T, ComputeError> {
        let Some(profile) = &self.profile else { return f() };
        self.device.synchronize()?;
        let started = Instant::now();
        let result = f();
        self.device.synchronize()?;
        profile.add(name, started.elapsed());
        result
    }

    pub(crate) fn reserve(&self) -> usize {
        self.options.reserve.unwrap_or(DeviceOptions::DEFAULT_RESERVE)
    }

    /// Device memory weights may still take.
    pub(crate) fn room(&self) -> usize {
        let (free, _) = self.device.memory();
        // (Files read in place do not need memory that is free now.)
        let free = if self.is_unified() { self.device.unclaimed() } else { free };
        free.saturating_sub(self.reserve())
    }

    /// Temporaries of the longest pass beyond what the reserve covers.
    /// Passes longer than [`Backend::PLACED_PASS_TOKENS`] take the rest
    /// of their room from the experts when they run, so that generation
    /// keeps those experts.
    pub(crate) fn extra_work(&self) -> usize {
        if self.is_unified() {
            return 0; // Passes are short there (see longest_pass).
        }
        self.options
            .prefill_tokens
            .unwrap_or(DeviceOptions::RESERVE_TOKENS)
            .min(Backend::PLACED_PASS_TOKENS)
            .saturating_sub(DeviceOptions::RESERVE_TOKENS)
            .saturating_mul(Backend::TEMPORARY_PER_TOKEN)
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

    pub(crate) fn check(condition: bool, what: &str) -> Result<(), ComputeError> {
        if condition { Ok(()) } else { Err(ComputeError::Invalid(format!("{what} do not match"))) }
    }

    fn tensor_bytes(len: usize) -> Result<usize, ComputeError> {
        len.checked_mul(size_of::<f32>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or_else(|| ComputeError::Invalid("tensor byte size overflow".into()))
    }

    /// The name for messages: the device's as a user names it (see
    /// [`DeviceChoice`]), and what it is.
    pub fn name(&self) -> String {
        let info = self.device.info();
        let number = Device::list_of(info.backend).iter().position(|d| d.index == info.index).unwrap_or(0);
        format!("{}:{number} ({})", DeviceChoice::name_of(info.backend), info.name)
    }

    /// Place a weight matrix.
    pub fn weight(&self, m: &Matrix) -> Result<Weight, ComputeError> {
        match self.device_matrix(m, self.room())? {
            Some(device) => Ok(Weight::Device(device)),
            None => Ok(Weight::Host(Box::new(self.host_matrix(m.clone(), None)?))),
        }
    }

    /// Plan the placement of a set of dense weights before uploading any of
    /// them. The iterator excludes the embedding table when it is only used
    /// for lookups. The returned loader belongs to this model alone.
    pub fn dense_loader<'a>(
        &self,
        tensors: impl Iterator<Item = &'a ertlm_gguf::GGUFTensorInfo>,
    ) -> Result<impl Fn(&Matrix) -> Result<Weight, ComputeError>, ComputeError> {
        let plan = if self.options.copy_tokens > 1 && !self.is_unified() {
            dense::Plan::new(tensors, self.room())
        } else {
            dense::Plan::default()
        };
        Ok(move |m: &Matrix| plan.place(self, m))
    }

    pub fn tensor(&self, values: &[f32]) -> Result<Tensor, ComputeError> {
        self.timed("tensor", || Ok(Tensor { buffer: self.device.upload_f32(values)?, len: values.len() }))
    }

    /// `len` values for an operation to write in full: what it holds before
    /// is unspecified (a GPU skips setting it to zero).
    pub fn output(&self, len: usize) -> Result<Tensor, ComputeError> {
        Ok(Tensor { buffer: self.device.alloc(Backend::tensor_bytes(len)?)?, len })
    }

    pub fn zeros(&self, len: usize) -> Result<Tensor, ComputeError> {
        Ok(Tensor { buffer: self.device.zeros(Backend::tensor_bytes(len)?)?, len })
    }

    /// Finish a pass without a readback, including any asynchronous errors.
    pub fn finish_pass(&self) -> Result<(), ComputeError> {
        Ok(self.device.synchronize()?)
    }

    pub fn read(&self, t: &Tensor) -> Result<Vec<f32>, ComputeError> {
        self.timed("read", || Ok(t.buffer.download_f32(t.len)?))
    }

    /// First maximum per row of raw logits. Missing choices remain None
    /// until the caller actually needs that row for a committed token.
    pub fn greedy(&self, logits: Tensor, width: usize, out: &mut [Option<u32>]) -> Result<(), ComputeError> {
        Backend::check(width > 0 && width.checked_mul(out.len()) == Some(logits.len), "greedy logits")?;
        if !out.is_empty() && self.timed("greedy", || Ok(self.device.greedy(&logits.buffer, width, out)?))? {
            return Ok(());
        }
        HostValues::greedy_rows(&self.read(&logits)?, width, out)
    }

    /// A copy of `len` values of `t` from `start`.
    pub fn slice(&self, t: &Tensor, start: usize, len: usize) -> Result<Tensor, ComputeError> {
        self.timed("slice", || {
            Backend::check(start.checked_add(len).is_some_and(|end| end <= t.len), "tensor slice bounds")?;
            let mut out: Tensor = self.output(len)?;
            out.buffer.copy_f32(0, &t.buffer, start, len)?;
            Ok(out)
        })
    }

    /// For each `(w, out)`: `out[t] = w · x[t]` for the `n` rows of `x`.
    /// The products share their input, which is prepared once.
    pub fn matmuls(&self, x: &Tensor, n: usize, products: &mut [(&Weight, &mut Tensor)]) -> Result<(), ComputeError> {
        self.timed("matmuls", || self.multiply(x, n, products))
    }

    /// `out = x / rms(x) * weight` for each row of `weight.len()` values.
    pub fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f32, out: &mut Tensor) -> Result<(), ComputeError> {
        self.timed("rms_norm", || {
            let width: usize = weight.len;
            Backend::check(width > 0 && x.len == out.len && x.len.is_multiple_of(width), "norm sizes")?;
            Ok(self.device.rms_norm(&x.buffer, &weight.buffer, eps, x.len / width, width, 1, &mut out.buffer)?)
        })
    }

    /// `out = x / rms(x) * weight` where each row of `weight.len()` values is
    /// normalized in groups of `group` values (`rms` taken over one group),
    /// and every group has its own part of `weight`.
    pub fn group_rms_norm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        group: usize,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        self.timed("group_rms_norm", || {
            Backend::check(group > 0 && weight.len > 0 && weight.len.is_multiple_of(group), "norm group")?;
            Backend::check(x.len == out.len && x.len.is_multiple_of(weight.len), "norm sizes")?;
            let groups: usize = weight.len / group;
            Ok(self.device.rms_norm(&x.buffer, &weight.buffer, eps, x.len / group, group, groups, &mut out.buffer)?)
        })
    }

    /// `x = (x - mean(x)) / sqrt(variance(x) + eps) * weight + bias` for each row
    /// of `weight.len()` values.
    pub fn layer_norm(&self, x: &mut Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<(), ComputeError> {
        self.timed("layer_norm", || {
            let width = weight.len;
            Backend::check(width > 0 && bias.len == width && x.len.is_multiple_of(width), "norm sizes")?;
            let rows = x.len / width;
            Ok(self.device.layer_norm(&mut x.buffer, &weight.buffer, &bias.buffer, eps, rows, width)?)
        })
    }

    /// `x += y`.
    pub fn add(&self, x: &mut Tensor, y: &Tensor) -> Result<(), ComputeError> {
        self.timed("add", || {
            let len: usize = x.len;
            Ok(self.device.add(&mut x.buffer, &y.buffer, len)?)
        })
    }

    /// `x = f(scale * x)` element by element.
    pub fn activate(&self, x: &mut Tensor, scale: f32, f: Activation) -> Result<(), ComputeError> {
        self.timed("activate", || Ok(self.device.activate(&mut x.buffer, x.len, scale, f)?))
    }

    /// `x[t] *= s[t]`: each of the `s.len()` rows of `x` scaled by its own value.
    pub fn scale_rows(&self, x: &mut Tensor, s: &Tensor) -> Result<(), ComputeError> {
        self.timed("scale_rows", || {
            Backend::check(s.len > 0 && x.len > 0 && x.len.is_multiple_of(s.len), "row scales")?;
            let width: usize = x.len / s.len;
            Ok(self.device.scale_rows(&mut x.buffer, &s.buffer, s.len, width)?)
        })
    }

    /// The input of a block in a hyper-connected residual of `streams`
    /// streams: `out[t] = mean_s(normed[t, s] * sigmoid(gate[t, s]))` for the
    /// `n` tokens. `normed` and `gate` hold per token `streams` rows of
    /// `out`'s width.
    pub fn hyper_mix(
        &self,
        normed: &Tensor,
        gate: &Tensor,
        n: usize,
        streams: usize,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        self.timed("hyper_mix", || {
            Backend::check(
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

    /// [`Backend::hyper_combine`], then `normed` = [`Backend::group_rms_norm`]
    /// of the residual (`norm` in groups of `group` values): in one pass
    /// where a backend can.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_norm(
        &self,
        residual: &mut Tensor,
        block: &Tensor,
        weights: &Tensor,
        streams: usize,
        norm: &Tensor,
        group: usize,
        eps: f32,
        normed: &mut Tensor,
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
            Backend::check(weights.len.is_multiple_of(streams), "hyper-connection combine sizes")?;
            let n: usize = weights.len / streams;
            Backend::check(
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

    /// The output of a block added to a hyper-connected residual:
    /// `residual[t, s] += block[t] * 2 * sigmoid(weights[t, s])`.
    pub fn hyper_combine(
        &self,
        residual: &mut Tensor,
        block: &Tensor,
        weights: &Tensor,
        streams: usize,
    ) -> Result<(), ComputeError> {
        self.timed("hyper_combine", || {
            Backend::check(
                streams > 0
                    && block.len > 0
                    && block.len.checked_mul(streams) == Some(residual.len)
                    && weights.len.is_multiple_of(streams),
                "hyper-connection combine sizes",
            )?;
            let n: usize = weights.len / streams;
            Backend::check(n > 0 && block.len.is_multiple_of(n), "hyper-connection combine rows")?;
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

    /// Add `value` to each stream of a hyper-connected residual as far as the
    /// stream asks for it (see [`Device::add_gated`]).
    pub fn add_gated(
        &self,
        hidden: &mut Tensor,
        [key, value, weight]: [&Tensor; 3],
        [n, streams, width]: [usize; 3],
        eps: f32,
    ) -> Result<(), ComputeError> {
        self.timed("add_gated", || {
            let (key, value, weight) = (&key.buffer, &value.buffer, &weight.buffer);
            Ok(self.device.add_gated(n, [streams, width], key, value, weight, eps, &mut hidden.buffer)?)
        })
    }

    /// Rows `rows` of a matrix in the model file, each `copies` times.
    pub fn embeddings(&self, m: &Matrix, rows: &[u32], copies: usize) -> Result<Tensor, ComputeError> {
        /// Rows that a thread decodes at once.
        const ROWS: usize = 64;
        self.timed("embeddings", || {
            Backend::check(copies > 0 && rows.iter().all(|row| (*row as usize) < m.rows), "embedding rows")?;
            let width = m.columns * copies;
            let len = width.checked_mul(rows.len());
            let mut values = HostValues::zeros(len.ok_or_else(|| ComputeError::Invalid("embedding size".into()))?)?;
            let parts = rows.chunks(ROWS).zip(values.chunks_mut(ROWS * width));
            self.workers.each(parts, |(rows, values)| {
                for (row, out) in rows.iter().zip(values.chunks_exact_mut(width)) {
                    let (first, others) = out.split_at_mut(m.columns);
                    m.decode_row(*row as usize, first);
                    others.chunks_exact_mut(m.columns).for_each(|other| other.copy_from_slice(first));
                }
            });
            self.tensor(&values)
        })
    }

    /// Add an n-gram embedding to a hyper-connected residual (see
    /// [`NgramMixInput`]). `history` holds the last
    /// `(conv_kernel - 1) * dilation` inputs of the convolution, time-major,
    /// and is updated.
    pub fn ngram_mix(
        &self,
        input: NgramMixInput<'_>,
        history: &mut Tensor,
        hidden: &mut Tensor,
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

    /// `gate = silu(gate) * up`; with a `limit`, the gate is first clamped
    /// to at most `limit` and `up` to `[-limit, limit]` (DeepSeek V4).
    pub fn swiglu(&self, gate: &mut Tensor, up: &Tensor, limit: Option<f32>) -> Result<(), ComputeError> {
        self.timed("swiglu", || {
            Backend::check(gate.len == up.len, "swiglu sizes")?;
            let len: usize = gate.len;
            Ok(self.device.swiglu(&mut gate.buffer, &up.buffer, len, limit)?)
        })
    }

    /// `out[t] = sum_s weights[t, s] * x[t, s]`: `x` holds per token `streams`
    /// rows of `out`'s width (`n` tokens, `weights` `n` rows of `streams`).
    pub fn stream_mix(
        &self,
        x: &Tensor,
        weights: &Tensor,
        n: usize,
        streams: usize,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        self.timed("stream_mix", || {
            Backend::check(n > 0 && out.len.is_multiple_of(n), "stream mix sizes")?;
            let width: usize = out.len / n;
            Ok(self.device.stream_mix(&x.buffer, &weights.buffer, n, streams, width, &mut out.buffer)?)
        })
    }

    /// The streams of a manifold hyper-connection after a block:
    /// `out[t, d] = post[t, d] * block[t] + sum_s comb[t, d, s] * x[t, s]`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_post(
        &self,
        block: &Tensor,
        x: &Tensor,
        post: &Tensor,
        comb: &Tensor,
        n: usize,
        streams: usize,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        self.timed("stream_post", || {
            Backend::check(n > 0 && block.len.is_multiple_of(n), "stream post sizes")?;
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

    /// Copy `width` values of each of `n` rows: `dst[t * dst_row + dst_at ..]
    /// = src[t * src_row + src_at ..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_columns(
        &self,
        src: &Tensor,
        src_row: usize,
        src_at: usize,
        dst: &mut Tensor,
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

    /// Normalize and/or rotate the heads of `x` in place: token `t`, head
    /// `h` is the `layout.width` values at `x[t * row + h * stride + offset ..]`.
    /// The norm (if any) runs first, over the whole head; the rope (if any)
    /// rotates token `t` for position `start + t`, or undoes that rotation.
    pub fn heads(
        &self,
        x: &mut Tensor,
        layout: HeadLayout,
        norm: HeadNorm<'_>,
        rope: Option<HeadRope<'_>>,
    ) -> Result<(), ComputeError> {
        self.timed("heads", || {
            let norm = match norm {
                HeadNorm::None => DeviceHeadNorm::None,
                HeadNorm::Plain(eps) => DeviceHeadNorm::Plain(eps),
                HeadNorm::Weighted(weight, eps) => DeviceHeadNorm::Weighted(&weight.buffer, eps),
            };
            let table = rope.map(|r| self.rope_table(r.rope)).transpose()?;
            let turn = rope.zip(table.as_deref()).map(|(r, table)| Turn {
                rotation: Backend::rotation(r.rope, table),
                start: r.start,
                step: r.step,
                inverse: r.inverse,
            });
            Ok(self.device.heads(&mut x.buffer, layout, norm, turn)?)
        })
    }

    /// An independent copy of `cache` (pages may be shared until written; a
    /// backend may hold it where memory is cheaper until it is used).
    pub fn fork_kv_cache(&self, cache: &PagedKV) -> Result<PagedKV, ComputeError> {
        // The copy shares the pages until either writes to them.
        Ok(cache.fork())
    }

    /// Keep the first `len` positions of `cache` (`len` at most what it holds).
    pub fn truncate_kv_cache(&self, cache: &mut PagedKV, len: usize) -> Result<(), ComputeError> {
        Ok(cache.truncate(len)?)
    }

    /// Keep the indexer keys of the first `len` positions (blocks of `block`).
    pub fn truncate_indexer_cache(
        &self,
        cache: &mut PagedIndexer,
        len: usize,
        _block: usize,
    ) -> Result<(), ComputeError> {
        Ok(cache.truncate(len)?)
    }

    /// An independent copy of a Gated DeltaNet state.
    pub fn copy_recurrent_state(&self, state: &RecurrentState) -> Result<RecurrentState, ComputeError> {
        self.timed("copy_recurrent_state", || self.copy_state(state, false))
    }

    /// A copy of a Gated DeltaNet state to keep for a while (a checkpoint):
    /// as [`Backend::copy_recurrent_state`], but a backend may hold it where
    /// memory is cheaper and move it back when it is used.
    pub fn park_recurrent_state(&self, state: &RecurrentState) -> Result<RecurrentState, ComputeError> {
        self.timed("park_recurrent_state", || self.copy_state(state, true))
    }

    /// An independent copy of a block indexer's keys (for checkpoints; a
    /// backend may hold it where memory is cheaper).
    pub fn copy_indexer_cache(&self, cache: &PagedIndexer) -> Result<PagedIndexer, ComputeError> {
        Ok(cache.fork()?)
    }

    /// Say, before loading weights, the widths (values per position) of the
    /// model's key/value caches and the most positions the model takes, so
    /// that a backend placing weights in limited memory leaves room for
    /// them. Nothing by default.
    pub fn plan_kv_cache(&self, widths: &[usize], positions: usize) -> Result<(), ComputeError> {
        self.caches.plan(widths, positions)
    }

    /// As [`Backend::plan_kv_cache`], for the indexer caches of block-sparse
    /// attention: one `(dim, block)` per cache (the size of a block key and
    /// the positions per block). Nothing by default.
    pub fn plan_indexer_cache(&self, caches: &[(usize, usize)], positions: usize) -> Result<(), ComputeError> {
        self.caches.plan_indexers(caches, positions)
    }

    /// As [`Backend::plan_kv_cache`], for [`Backend::row_cache`]s: one
    /// `(width, positions per row)` for each.
    pub fn plan_row_cache(&self, caches: &[(usize, usize)], positions: usize) -> Result<(), ComputeError> {
        self.caches.plan_rows(caches, positions)
    }

    pub fn kv_cache(&self, width: usize) -> Result<PagedKV, ComputeError> {
        self.caches.kv_cache(&self.device, width, false)
    }

    /// Rows of `width` values for [`Backend::attention`], keys and values at once.
    pub fn row_cache(&self, width: usize) -> Result<PagedKV, ComputeError> {
        self.caches.kv_cache(&self.device, width, true)
    }

    /// Append `n` rows to a [`Backend::row_cache`].
    pub fn append_rows(&self, cache: &mut PagedKV, rows: &Tensor, n: usize) -> Result<(), ComputeError> {
        Backend::check(cache.is_tied() && rows.len == n * cache.width(), "cached rows")?;
        Ok(cache.append(&rows.buffer, &rows.buffer, n)?)
    }

    /// Keys of `dim` values for [`Backend::select`].
    pub fn key_cache(&self, dim: usize) -> Result<PagedKeys, ComputeError> {
        self.caches.keys(&self.device, dim)
    }

    pub fn append_keys(&self, cache: &mut PagedKeys, keys: &Tensor, n: usize) -> Result<(), ComputeError> {
        Backend::check(keys.len == n * cache.dim(), "indexer keys")?;
        Ok(cache.append(&keys.buffer, n)?)
    }

    /// The keys that tokens choose (see [`PagedKeys::select`]).
    pub fn select(
        &self,
        keys: &mut PagedKeys,
        input: &KeyChoice<'_>,
        groups: KeyGroups<'_>,
    ) -> Result<(BlockSelection, Option<BlockSelection>), ComputeError> {
        self.timed("select", || {
            let KeyChoice { queries, weights, n, start, heads, per_key, top } = *input;
            Backend::check(queries.len == n * heads * keys.dim(), "indexer queries")?;
            Backend::check(weights.is_none_or(|weights| weights.len == n * heads), "indexer weights")?;
            let weights = weights.map(|weights| &weights.buffer);
            let query = KeyQuery { queries: &queries.buffer, weights, n, start, heads, per_key, rows: 1, top };
            Ok(keys.select(&query, groups)?)
        })
    }

    /// Softmax attention without a gate over the rows of several `sources`
    /// together (see [`Device::attention`]). `sinks` are scores that belong to
    /// no row, one for each head.
    pub fn attention(
        &self,
        queries: &Tensor,
        sinks: Option<&Tensor>,
        shape: AttentionShape,
        sources: &mut [AttentionSource<'_>],
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        self.timed("attention", || {
            Backend::check(queries.len == out.len, "attention geometry")?;
            let sinks = sinks.map(|sinks| &sinks.buffer);
            Ok(self.device.attention(&queries.buffer, false, sinks, shape, sources, &mut out.buffer)?)
        })
    }

    /// Update only the KV state of a prediction layer. Backends without
    /// a separate store can run attention and discard its output.
    pub fn store_kv(
        &self,
        s: AttentionShape,
        keys: &Tensor,
        values: &Tensor,
        cache: &mut PagedKV,
    ) -> Result<(), ComputeError> {
        Backend::check(s.valid_kv(cache.len(), cache.width(), keys.len, values.len), "KV update")?;
        cache.append(&keys.buffer, &values.buffer, s.n)?;
        Ok(())
    }

    /// Causal softmax attention with an output gate (see [`AttentionInput`]);
    /// the new keys and values are appended to `cache`.
    pub fn gated_attention(
        &self,
        input: AttentionInput<'_>,
        cache: &mut PagedKV,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        self.timed("gated_attention", || {
            let AttentionInput { shape: s, query_gate, keys, values, selection } = input;
            Backend::check(s.valid_queries(query_gate.len, out.len), "attention geometry")?;
            self.store_kv(s, keys, values, cache)?;
            if let Err(error) = cache.attention(&query_gate.buffer, s, selection, &mut out.buffer) {
                cache.truncate(s.start)?;
                return Err(error.into());
            }
            Ok(())
        })
    }

    pub fn indexer_cache(&self, shape: &BlockSelectShape) -> Result<PagedIndexer, ComputeError> {
        self.caches.indexer(&self.device, shape.dim, shape.block)
    }

    /// Block-sparse attention's choice of positions (Qwen4's QSA). The
    /// positions are grouped in blocks of `shape.block`; block `b` is
    /// `b * block .. (b + 1) * block` and becomes visible once complete.
    ///
    /// `raw_keys` (one per new token, `shape.dim` values) are appended to
    /// `cache`. A block's key is the mean of its members' raw keys,
    /// RMS-normalized with `key_norm` and rotated to the position of its first
    /// member. Token `t` (at position `p`) scores every visible block as
    /// `sum_h relu(queries[t, h] · key) / sqrt(dim)`, keeps the
    /// `shape.top_blocks` best, and selects their positions together with its
    /// incomplete block (`p - (p + 1) % block + 1 ..= p`).
    ///
    /// `None` means no token has more visible blocks than it keeps: every
    /// token then selects every position up to its own.
    pub fn select_blocks(
        &self,
        queries: &Tensor,
        raw_keys: &Tensor,
        shape: BlockSelectShape,
        key_norm: &Tensor,
        rope: &Rope,
        cache: &mut PagedIndexer,
    ) -> Result<Option<BlockSelection>, ComputeError> {
        self.timed("select_blocks", || {
            let dim: usize = shape.dim;
            Backend::check(
                shape.valid_sizes(queries.len, raw_keys.len)
                    && cache.dim() == dim
                    && cache.block() == shape.block
                    && key_norm.len == dim
                    && cache.len() == shape.start,
                "block selection sizes",
            )?;
            let table: Arc<DeviceBuffer> = self.rope_table(rope)?;
            let rotation: Rotation<'_> = Backend::rotation(rope, &table);
            cache.append(&raw_keys.buffer, shape.n, &key_norm.buffer, shape.eps, rotation)?;
            if shape.keeps_everything() {
                return Ok(None);
            }
            Ok(Some(cache.select(&queries.buffer, shape.n, shape.heads, shape.top_blocks)?))
        })
    }

    /// Place the routed experts of every layer (`layers[i]` holds layer `i`'s)
    /// in the backend's memory, or, as far as they do not fit, where the
    /// backend can still compute them.
    pub fn experts(&self, layers: Vec<Vec<ExpertMatrices>>) -> Result<Vec<Experts>, ComputeError> {
        self.place_experts(layers)
    }

    /// A hint that `experts` will soon run over `n` tokens: a backend may
    /// start moving experts it will need. `ahead` means they run after
    /// other work queued later (the next layer's, before this layer's
    /// experts run): the move must then not wait for memory that work
    /// holds. Changes no result. Returns whether the move under way covers
    /// every expert the backend would move for them, so that a move for
    /// later experts would not hold back the rest of these (false when
    /// there is no move and the call itself would have to make one).
    pub fn prepare_experts(&self, experts: &Experts, n: usize, ahead: bool) -> Result<bool, ComputeError> {
        self.copy_experts_ahead(experts, n, ahead)
    }

    /// The tokens of a prompt pass, from `chunk` to `most`: as many as the
    /// device has the memory for (routed experts giving theirs up for the
    /// pass where the backend can), in steps of `chunk`.
    pub fn pass_tokens(&self, chunk: usize, most: usize) -> usize {
        self.longest_pass(chunk, most)
    }

    /// A mixture of SwiGLU experts: route each of the `n` tokens by its
    /// `logits` (`n` rows of one value per expert), or take the experts
    /// `fixed` gives (`n` rows of `top_k`, weighted by the logits' scores), then
    /// `out[t] = sum_e weight[t, e] * down_e(swiglu(gate_e x[t], up_e x[t]))`
    /// over the chosen experts, plus the `shared` expert if there is one.
    #[allow(clippy::too_many_arguments)]
    pub fn moe(
        &self,
        x: &Tensor,
        n: usize,
        logits: &Tensor,
        fixed: Option<&[usize]>,
        experts: &Experts,
        routing: &Routing,
        shared: Option<SharedExpert<'_>>,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        self.timed("moe", || self.mixture(x, n, logits, fixed, experts, routing, shared, out))
    }

    pub fn recurrent_state(&self, shape: &DeltaNetShape) -> Result<RecurrentState, ComputeError> {
        self.new_recurrent_state(shape)
    }

    /// For a two-token verification pass, optionally run both tokens and
    /// return the recurrent state after just the first. Returning None
    /// leaves all buffers untouched so the caller can use normal replay.
    pub fn delta_net_pair(
        &self,
        input: &DeltaNetInput<'_>,
        state: &mut RecurrentState,
        out: &mut Tensor,
    ) -> Result<Option<RecurrentState>, ComputeError> {
        if input.n != 2 {
            return Ok(None);
        }
        self.timed("delta_net", || self.step_delta_net(input, state, out, true))
    }

    /// One Gated DeltaNet step over `n` tokens: causal convolution and SiLU
    /// of `qkv`, L2 normalization of the queries and keys (queries also
    /// scaled by `1 / sqrt(key_dim)`), the gated delta rule, and the gated
    /// RMSNorm of the output with `z`. Value head `h` reads query/key head
    /// `h % key_heads`.
    pub fn delta_net(
        &self,
        input: DeltaNetInput<'_>,
        state: &mut RecurrentState,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        self.timed("delta_net", || self.step_delta_net(&input, state, out, false)).map(drop)
    }

    /// Transfer a host allocation into the backend. Host backends can
    /// reuse its storage, while accelerators copy the values as usual.
    pub fn tensor_owned(&self, values: Vec<f32>) -> Result<Tensor, ComputeError> {
        self.tensor(&values)
    }

    /// Consume an output tensor. Host backends can return the storage itself.
    pub fn take_values(&self, tensor: Tensor) -> Result<Vec<f32>, ComputeError> {
        self.read(&tensor)
    }

    /// [`Backend::hyper_mix`] of `gate = up x` (`x`: `n` rows; `up`:
    /// `streams * width` rows, `width` being `out`'s per token), without
    /// keeping the gate where a backend can.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_up_mix(
        &self,
        x: &Tensor,
        up: &Weight,
        normed: &Tensor,
        n: usize,
        streams: usize,
        width: usize,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        let values = n
            .checked_mul(streams)
            .and_then(|r| r.checked_mul(width))
            .filter(|&len| len > 0)
            .ok_or_else(|| ComputeError::Invalid("invalid hyper-connection mix sizes".into()))?;
        let mut gate: Tensor = self.output(values)?;
        self.matmuls(x, n, &mut [(up, &mut gate)])?;
        self.hyper_mix(normed, &gate, n, streams, out)
    }

    /// Apply gate and up projections, SwiGLU and the down projection.
    pub fn dense_swiglu(
        &self,
        x: &Tensor,
        n: usize,
        [gate, up, down]: [&Weight; 3],
        width: usize,
        limit: Option<f32>,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        let length: usize = n.checked_mul(width).ok_or_else(|| ComputeError::Invalid("SwiGLU output size".into()))?;
        let mut g: Tensor = self.output(length)?;
        let mut u: Tensor = self.output(length)?;
        self.matmuls(x, n, &mut [(gate, &mut g), (up, &mut u)])?;
        self.swiglu(&mut g, &u, limit)?;
        self.matmuls(&g, n, &mut [(down, out)])
    }

    /// RMS-normalize (with `weight`) and rotate the heads of `x` (see [`Backend::heads`]).
    pub fn head_norm_rope(
        &self,
        x: &mut Tensor,
        layout: HeadLayout,
        weight: &Tensor,
        eps: f32,
        rope: &Rope,
        start: usize,
    ) -> Result<(), ComputeError> {
        self.heads(x, layout, HeadNorm::Weighted(weight, eps), Some(HeadRope::from(rope, start)))
    }
}
