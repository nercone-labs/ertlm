//! Synchronous matrix products and fused mixers using shared Metal buffers.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

unsafe extern "C" {
    fn ertlm_metal_open(
        source: *const u8,
        bytes: usize,
        tensors: c_int,
        error: *mut c_char,
        length: usize,
    ) -> *mut c_void;
    fn ertlm_metal_close(context: *mut c_void);
    fn ertlm_metal_working_set(context: *const c_void) -> usize;
    fn ertlm_metal_tensors(context: *const c_void) -> c_int;
    fn ertlm_metal_map(context: *mut c_void, pages: *const u8, length: usize) -> *mut c_void;
    fn ertlm_metal_residency(buffer: *mut c_void) -> *mut c_void;
    fn ertlm_metal_refresh(residency: *mut c_void);
    fn ertlm_metal_unmap(buffer: *mut c_void, residency: *mut c_void);
    fn ertlm_metal_run(
        context: *mut c_void,
        input: *const f32,
        input_bytes: usize,
        output_bytes: usize,
        jobs: *const RawProduct,
        count: usize,
        swiglu_values: usize,
        swiglu_limit: f32,
        delta: *const RawDelta,
        attention: *const RawAttention,
        layers: usize,
        allow_half: c_int,
        error: *mut c_char,
        error_length: usize,
    ) -> c_int;
    fn getpagesize() -> c_int;
}

/// A read-only GPU view of shared host memory.
pub struct Mapping {
    buffer: NonNull<c_void>,
    residency: Option<NonNull<c_void>>,
    length: usize,
    // The identity stays live even when a mapping outlives its queue.
    origin: Arc<()>,
}

// SAFETY: The mapped range is immutable for this object's lifetime and Metal resources can be released on any thread.
unsafe impl Send for Mapping {}

/// One matrix product in a batch sharing the same input.
pub struct Product<'a> {
    pub weight: Matrix<'a>,
    pub output: &'a mut [f32],
}

/// A matrix stored in a shared Metal mapping.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub mapping: &'a Mapping,
    pub offset: usize,
    pub element_type: u32,
    pub rows: usize,
    pub row_bytes: usize,
}

/// Five projections of a 128-wide Gated DeltaNet mixer with four
/// convolution taps. Matrix rows are checked against the head counts.
pub struct DeltaNet<'a> {
    /// Include the residual and dense sublayers in this submission.
    pub block: Option<DenseBlock<'a>>,
    pub key_heads: usize,
    pub value_heads: usize,
    pub eps: f32,
    /// Apply sigmoid to the output gate. Otherwise apply SiLU.
    pub sigmoid_gate: bool,
    /// QKV, output gate, decay and update, in that order.
    pub inputs: [Matrix<'a>; 4],
    pub output: Matrix<'a>,
    /// Oldest tap first, one row of channels per tap.
    pub conv: &'a [f32],
    pub a: &'a [f32],
    pub bias: &'a [f32],
    pub norm: &'a [f32],
}

/// A recurrent block and its exclusive state. The queue publishes
/// all of a group's updates together after successful completion.
pub struct DeltaStep<'a> {
    pub layer: DeltaNet<'a>,
    pub history: &'a mut [f32],
    pub state: &'a mut [f32],
}

/// RMS weights and the gate, up and down projections.
pub struct DenseBlock<'a> {
    pub input_norm: &'a [f32],
    pub post_norm: &'a [f32],
    pub ffn: [Matrix<'a>; 3],
}

/// A complete Qwen3.5 attention layer for Metal 4. Each query is
/// followed by its gate. Heads have 256 channels. Coefficients are
/// (sin, cos) pairs for the first 64 channels in NEOX order.
pub struct Attention<'a> {
    pub heads: usize,
    pub kv_heads: usize,
    pub start: usize,
    pub eps: f32,
    pub coefficients: &'a [[f32; 2]],
    pub query_norm: &'a [f32],
    pub key_norm: &'a [f32],
    /// Query and gate, key, value and attention output projections.
    pub matrices: [Matrix<'a>; 4],
    pub block: DenseBlock<'a>,
}

#[repr(C)]
struct AttentionShape {
    tokens: u32,
    start: u32,
    heads: u32,
    kv_heads: u32,
    eps: f32,
}

#[repr(C)]
struct Page {
    keys: *const u16,
    values: *const u16,
    count: usize,
}

#[repr(C)]
struct RawAttention {
    shape: AttentionShape,
    query_norm: *const f32,
    key_norm: *const f32,
    coefficients: *const [f32; 2],
    input_norm: *const f32,
    post_norm: *const f32,
    pages: *const Page,
    count: usize,
    appended: *mut u16,
}

enum Mixer<'a> {
    Delta(&'a [RawDelta]),
    Attention(&'a RawAttention),
}

#[repr(C)]
struct DeltaShape {
    tokens: u32,
    key_heads: u32,
    value_heads: u32,
    eps: f32,
    sigmoid_gate: u32,
}

#[repr(C)]
struct RawDelta {
    shape: DeltaShape,
    conv: *const f32,
    a: *const f32,
    bias: *const f32,
    norm: *const f32,
    history: *mut f32,
    state: *mut f32,
    input_norm: *const f32,
    post_norm: *const f32,
}

#[repr(C)]
struct Shape {
    rows: u32,
    columns: u32,
    tokens: u32,
    row_bytes: u32,
    weights_at: u64,
    output_at: u64,
}

#[repr(C)]
struct RawProduct {
    weights: *mut c_void,
    /// Where the product's values go once the batch has run; null leaves
    /// them on the GPU.
    output: *mut f32,
    element_type: u32,
    shape: Shape,
}

/// An Apple Silicon device, command queue and reusable activation buffers.
pub struct Queue {
    context: NonNull<c_void>,
    half_tiles: bool,
    identity: Arc<()>,
}

// SAFETY: Commands require exclusive access, and Metal resources can be released on any thread.
unsafe impl Send for Queue {}

impl Queue {
    const SOURCE: &str = concat!(
        include_str!("../kernels/ertlm_metal_prelude.h"),
        include_str!("../kernels/ertlm_blocks.h"),
        include_str!("../kernels/ertlm_metal.metal"),
        include_str!("../kernels/ertlm_metal_delta.metal"),
        include_str!("../kernels/ertlm_metal_attention.metal")
    );

    /// Compile the kernels once and open the default Metal device, with
    /// the fastest kernels it has.
    pub fn open() -> Result<Self, String> {
        Self::open_with(true)
    }

    /// As [`Queue::open`]. Without `tensors`, products of 16 tokens and
    /// more use the SIMD-group kernels (those of devices older than Apple
    /// family 10 and of systems older than macOS 26) on every device.
    pub fn open_with(tensors: bool) -> Result<Self, String> {
        let mut error: [c_char; 4096] = [0; 4096];
        // SAFETY: Source and error buffer are valid for their lengths for the duration of the call.
        let context: *mut c_void = unsafe {
            ertlm_metal_open(
                Self::SOURCE.as_ptr(),
                Self::SOURCE.len(),
                c_int::from(tensors),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let context: NonNull<c_void> = NonNull::new(context).ok_or_else(|| Self::error(&error))?;
        Ok(Self { context, half_tiles: false, identity: Arc::new(()) })
    }

    /// Use half inputs with f32 accumulation for Q8_0, Q4_K, Q5_K and Q6_K tensor products.
    /// A batch exceeding the f16 range retries in f32 before returning.
    pub fn with_half_tiles(mut self, enabled: bool) -> Self {
        self.half_tiles = enabled;
        self
    }

    /// Whether products of 16 tokens and more run the Metal 4 tensor
    /// kernels (Apple family 10 and newer, macOS 26 and newer).
    pub fn tensors(&self) -> bool {
        // SAFETY: The context is live.
        unsafe { ertlm_metal_tensors(self.context.as_ptr()) != 0 }
    }

    fn error(error: &[c_char]) -> String {
        // SAFETY: The native calls write errors with snprintf into a zero-filled buffer.
        unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy().into_owned()
    }

    /// Recommended GPU working set reported by Metal, in bytes.
    pub fn working_set(&self) -> usize {
        // SAFETY: The context is live.
        unsafe { ertlm_metal_working_set(self.context.as_ptr()) }
    }

    /// The alignment and granularity of shared buffer mappings.
    pub fn page_size() -> usize {
        // SAFETY: getpagesize has no preconditions and returns a positive value on macOS.
        unsafe { getpagesize() as usize }
    }

    /// Map a page-aligned range of immutable memory. A failed registration returns no mapping.
    ///
    /// # Safety
    ///
    /// The caller must keep every page of the range mapped and immutable until
    /// the returned mapping is dropped, including any padding in the final page.
    pub unsafe fn map(&mut self, pages: *const u8, length: usize) -> Option<Mapping> {
        let page: usize = Self::page_size();
        if pages.is_null() || !pages.addr().is_multiple_of(page) || length == 0 || !length.is_multiple_of(page) {
            return None;
        }
        // SAFETY: The caller guarantees the lifetime and immutability of this aligned range.
        let buffer: NonNull<c_void> = NonNull::new(unsafe { ertlm_metal_map(self.context.as_ptr(), pages, length) })?;
        // SAFETY: The retained buffer and its pages stay valid up to
        // the matching unmap. Unsupported systems return a null hint.
        let residency = NonNull::new(unsafe { ertlm_metal_residency(buffer.as_ptr()) });
        Some(Mapping { buffer, residency, length, origin: Arc::clone(&self.identity) })
    }

    /// The ggml block geometry implemented by Metal.
    pub fn layout(element_type: u32) -> Option<(usize, usize)> {
        Some(match element_type {
            0 => (1, 4),
            1 | 30 => (1, 2),
            2 | 20 => (32, 18),
            3 => (32, 20),
            6 => (32, 22),
            7 => (32, 24),
            8 => (32, 34),
            10 => (256, 84),
            11 => (256, 110),
            12 => (256, 144),
            13 => (256, 176),
            14 => (256, 210),
            23 => (256, 136),
            39 => (32, 17),
            _ => return None,
        })
    }

    /// Run all products and return after their results are visible to the CPU.
    pub fn matmuls(&mut self, x: &[f32], tokens: usize, products: &mut [Product<'_>]) -> Result<(), String> {
        if products.is_empty() {
            return Ok(());
        }
        let columns: usize = Self::columns(x, tokens)?;
        let mut length: usize = 0;
        let mut jobs: Vec<RawProduct> = Vec::with_capacity(products.len());
        for p in products.iter_mut() {
            if p.weight.rows.checked_mul(tokens) != Some(p.output.len()) {
                return Err(Self::invalid_shape());
            }
            // (Each output holds the product's `rows * tokens` values.)
            jobs.push(self.job(p.weight, columns, tokens, length, p.output.as_mut_ptr())?);
            length = length.checked_add(p.output.len()).ok_or_else(Self::invalid_shape)?;
        }
        self.run(x, length, &jobs, 0, 0.0, None)
    }

    /// Run gate/up projections, SwiGLU and the down projection in one submission.
    pub fn swiglu(
        &mut self,
        x: &[f32],
        tokens: usize,
        [gate, up, down]: [Matrix<'_>; 3],
        limit: Option<f32>,
        y: &mut [f32],
    ) -> Result<(), String> {
        let columns: usize = Self::columns(x, tokens)?;
        let intermediate: usize = gate.rows.checked_mul(tokens).ok_or_else(Self::invalid_shape)?;
        if up.rows != gate.rows
            || down.rows.checked_mul(tokens) != Some(y.len())
            || limit.is_some_and(|value: f32| value.is_nan() || value < 0.0)
            || intermediate > u32::MAX as usize
            || intermediate.checked_mul(2 * std::mem::size_of::<f32>()).is_none()
        {
            return Err(Self::invalid_shape());
        }
        let jobs: [RawProduct; 3] = [
            self.job(gate, columns, tokens, 0, std::ptr::null_mut())?,
            self.job(up, columns, tokens, intermediate, std::ptr::null_mut())?,
            self.job(down, gate.rows, tokens, 0, y.as_mut_ptr())?,
        ];
        self.run(x, y.len(), &jobs, intermediate, limit.unwrap_or(-1.0), None)
    }

    /// Project a prompt and apply the recurrent mixer in one submission.
    /// The optional block takes unnormalized residuals and returns the
    /// whole layer output. On failure history, state and output stay
    /// untouched, including on a failed f32 retry.
    pub fn delta_net(
        &mut self,
        x: &[f32],
        tokens: usize,
        layer: DeltaNet<'_>,
        history: &mut [f32],
        state: &mut [f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        // A single layer never declines for group size or compatibility.
        self.delta_group(x, tokens, &mut [DeltaStep { layer, history, state }], y).map(|_| ())
    }

    /// Chain up to three consecutive blocks with matching dimensions.
    /// A single submission also accepts a mixer without its feed-forward layer.
    /// A group outside the shared layout or memory budget returns
    /// `Ok(false)` without modifying any output or recurrent state.
    pub fn delta_group(
        &mut self,
        x: &[f32],
        tokens: usize,
        group: &mut [DeltaStep<'_>],
        y: &mut [f32],
    ) -> Result<bool, String> {
        if !(1..=3).contains(&group.len()) {
            return Err(Self::invalid_shape());
        }
        if group.len() > 1 {
            let first = &group[0];
            let Some(block) = &first.layer.block else { return Ok(false) };
            let shape = |step: &DeltaStep<'_>| {
                (
                    step.layer.key_heads,
                    step.layer.value_heads,
                    step.layer.eps,
                    step.layer.block.as_ref().map(|b| b.ffn[0].rows),
                )
            };
            if group.iter().skip(1).any(|step| shape(step) != shape(first)) {
                return Ok(false);
            }
            // One extra state plus history, parameters, two RMS weights,
            // alignment padding and residual per additional layer. Keep
            // the two extra parameter buffers within 32 MiB each.
            let layer = &first.layer;
            let sizes = [
                first.state.len(),
                first.history.len(),
                layer.conv.len(),
                layer.a.len(),
                layer.bias.len(),
                3,
                layer.norm.len(),
                block.input_norm.len(),
                block.post_norm.len(),
                x.len(),
            ];
            if sizes.into_iter().fold(0usize, usize::saturating_add) > (32 << 20) / size_of::<f32>() {
                return Ok(false);
            }
        }
        let mut products = Vec::with_capacity(8 * group.len());
        let mut deltas = Vec::with_capacity(group.len());
        let mut count = None;
        for step in group.iter_mut() {
            let (command, size) = self.delta_command(x, tokens, step, y.len(), &mut products)?;
            if count.is_some_and(|c| c != size) {
                return Err(Self::invalid_shape());
            }
            count = Some(size);
            deltas.push(command);
        }
        let count = count.unwrap_or(0);
        if group.len() > 1 && count == 0 {
            return Err(Self::invalid_shape());
        }
        // The earlier results stay on the device. Lend the output
        // pointer only once, to the very last product in the chain.
        products.last_mut().ok_or_else(Self::invalid_shape)?.output = y.as_mut_ptr();
        self.run(x, y.len(), &products, count, -1.0, Some(Mixer::Delta(&deltas))).map(|_| true)
    }

    fn delta_command(
        &self,
        x: &[f32],
        tokens: usize,
        step: &mut DeltaStep<'_>,
        length: usize,
        products: &mut Vec<RawProduct>,
    ) -> Result<(RawDelta, usize), String> {
        let DeltaStep { layer, history, state } = step;
        const D: usize = 128;
        let columns = Self::columns(x, tokens)?;
        let (hk, hv) = (layer.key_heads, layer.value_heads);
        // A nonempty, divisible head set gives hk <= hv. The bound
        // keeps every channel and state offset within 32 bits.
        if hk == 0
            || hv == 0
            || !hv.is_multiple_of(hk)
            || hv > u32::MAX as usize / (D * D)
            || !layer.eps.is_finite()
            || layer.eps < 0.0
        {
            return Err(Self::invalid_shape());
        }
        let inner = hv * D;
        let channels = 2 * hk * D + inner;
        if layer.conv.len() != 4 * channels
            || layer.a.len() != hv
            || layer.bias.len() != hv
            || layer.norm.len() != D
            || history.len() != 3 * channels
            || state.len() != inner * D
            || layer.output.rows.checked_mul(tokens) != Some(length)
            || layer.inputs.map(|m| m.rows) != [channels, inner, hv, hv]
        {
            return Err(Self::invalid_shape());
        }
        // The projections follow three rows of convolution history.
        // This also bounds the offsets into scratch, which holds only
        // the normalized QKV and two scalar factors per value head.
        let end = (channels + inner + 2 * hv).checked_mul(tokens).and_then(|n| n.checked_add(history.len()));
        if end.is_none_or(|n| n > u32::MAX as usize) {
            return Err(Self::invalid_shape());
        }
        let [qkv, gate, alpha, beta] = layer.inputs;
        let z = history.len() + tokens * channels;
        let ab = z + tokens * inner;
        let skip = std::ptr::null_mut();
        let qkv = self.job(qkv, columns, tokens, history.len(), skip)?;
        let gate = self.job(gate, columns, tokens, z, skip)?;
        let alpha = self.job(alpha, columns, tokens, ab, skip)?;
        let beta = self.job(beta, columns, tokens, ab + tokens * hv, skip)?;
        let projection = self.job(layer.output, inner, tokens, 0, skip)?;
        let delta = RawDelta {
            shape: DeltaShape {
                tokens: tokens as u32,
                key_heads: hk as u32,
                value_heads: hv as u32,
                eps: layer.eps,
                sigmoid_gate: u32::from(layer.sigmoid_gate),
            },
            conv: layer.conv.as_ptr(),
            a: layer.a.as_ptr(),
            bias: layer.bias.as_ptr(),
            norm: layer.norm.as_ptr(),
            history: history.as_mut_ptr(),
            state: state.as_mut_ptr(),
            input_norm: layer.block.as_ref().map_or(std::ptr::null(), |b| b.input_norm.as_ptr()),
            post_norm: layer.block.as_ref().map_or(std::ptr::null(), |b| b.post_norm.as_ptr()),
        };
        if let Some(block) = layer.block.as_ref() {
            let [g, u, d] = block.ffn;
            let count = g.rows.checked_mul(tokens).ok_or_else(Self::invalid_shape)?;
            if block.input_norm.len() != columns
                || block.post_norm.len() != columns
                || layer.output.rows != columns
                || !columns.is_multiple_of(4)
                || x.len() > u32::MAX as usize
                || g.rows != u.rows
                || d.rows != columns
                || count > u32::MAX as usize / 2
            {
                return Err(Self::invalid_shape());
            }
            let jobs = [
                qkv,
                gate,
                alpha,
                beta,
                projection,
                self.job(g, columns, tokens, 0, skip)?,
                self.job(u, columns, tokens, count, skip)?,
                self.job(d, g.rows, tokens, 0, skip)?,
            ];
            products.extend(jobs);
            Ok((delta, count))
        } else {
            products.extend([qkv, gate, alpha, beta, projection]);
            Ok((delta, 0))
        }
    }

    fn invalid_shape() -> String {
        "invalid Metal matrix product shape".into()
    }

    /// Bound the temporary copy of paged KV, including the causal tail.
    pub const ATTENTION_BYTES: usize = 64 << 20;

    /// Execute the complete layer, reading previous (key, value) pages
    /// as half bits. On success `appended` holds the new keys followed by
    /// the new values. Both outputs are unchanged on error.
    pub fn attention(
        &mut self,
        x: &[f32],
        tokens: usize,
        layer: Attention<'_>,
        previous: &[(&[u16], &[u16])],
        appended: &mut [u16],
        y: &mut [f32],
    ) -> Result<(), String> {
        let bad = Self::invalid_shape;
        let columns = Self::columns(x, tokens)?;
        let [q, k, v, o] = layer.matrices;
        let [gate, up, down] = layer.block.ffn;
        let width = layer.heads.checked_mul(256).ok_or_else(bad)?;
        let kv = layer.kv_heads.checked_mul(256).ok_or_else(bad)?;
        let end = layer.start.checked_add(tokens).ok_or_else(bad)?;
        let padded = end.checked_add(127).ok_or_else(bad)? / 128 * 128;
        let queries = tokens.next_multiple_of(16).checked_mul(width).and_then(|n| n.checked_mul(2)).ok_or_else(bad)?;
        let swiglu = gate.rows.checked_mul(tokens).ok_or_else(bad)?;
        if !self.tensors()
            || kv == 0
            || width == 0
            || !width.is_multiple_of(kv)
            || !columns.is_multiple_of(4)
            || x.len() != y.len()
            || !layer.eps.is_finite()
            || layer.eps <= 0.0
            || padded.checked_mul(kv).is_none_or(|n| n > Self::ATTENTION_BYTES / 4)
            || queries > i32::MAX as usize
            || x.len() > u32::MAX as usize
            || 2 * width != q.rows
            || k.rows != kv
            || v.rows != kv
            || o.rows != columns
            || layer.query_norm.len() != 256
            || layer.key_norm.len() != 256
            || layer.coefficients.len() != tokens * 32
            || layer.block.input_norm.len() != columns
            || layer.block.post_norm.len() != columns
            || gate.rows != up.rows
            || down.rows != columns
            || swiglu > u32::MAX as usize / 2
            || appended.len() != 2 * tokens * kv
        {
            return Err(bad());
        }
        let mut pages = Vec::new();
        pages.try_reserve_exact(previous.len()).map_err(|_| String::from("cannot stage Metal KV pages"))?;
        let mut left = layer.start * kv;
        for &(keys, values) in previous {
            if keys.is_empty() || keys.len() != values.len() || !keys.len().is_multiple_of(kv) || keys.len() > left {
                return Err(bad());
            }
            left -= keys.len();
            pages.push(Page { keys: keys.as_ptr(), values: values.as_ptr(), count: keys.len() });
        }
        if left != 0 {
            return Err(bad());
        }
        let raw = RawAttention {
            shape: AttentionShape {
                tokens: tokens as u32,
                start: layer.start as u32,
                heads: layer.heads as u32,
                kv_heads: layer.kv_heads as u32,
                eps: layer.eps,
            },
            query_norm: layer.query_norm.as_ptr(),
            key_norm: layer.key_norm.as_ptr(),
            coefficients: layer.coefficients.as_ptr(),
            input_norm: layer.block.input_norm.as_ptr(),
            post_norm: layer.block.post_norm.as_ptr(),
            pages: pages.as_ptr(),
            count: pages.len(),
            appended: appended.as_mut_ptr(),
        };
        let none = std::ptr::null_mut();
        let jobs = [
            self.job(q, columns, tokens, 0, none)?,
            self.job(k, columns, tokens, queries, none)?,
            self.job(v, columns, tokens, queries + tokens * kv, none)?,
            self.job(o, width, tokens, 0, none)?,
            self.job(gate, columns, tokens, 0, none)?,
            self.job(up, columns, tokens, swiglu, none)?,
            self.job(down, gate.rows, tokens, 0, y.as_mut_ptr())?,
        ];
        self.run(x, y.len(), &jobs, swiglu, -1.0, Some(Mixer::Attention(&raw)))
    }

    fn columns(x: &[f32], tokens: usize) -> Result<usize, String> {
        if tokens == 0
            || tokens > i32::MAX as usize
            || x.is_empty()
            || !x.len().is_multiple_of(tokens)
            || x.len() / tokens > i32::MAX as usize
        {
            return Err(Self::invalid_shape());
        }
        Ok(x.len() / tokens)
    }

    fn job(
        &self,
        p: Matrix<'_>,
        columns: usize,
        tokens: usize,
        output_at: usize,
        output: *mut f32,
    ) -> Result<RawProduct, String> {
        let bad = Self::invalid_shape;
        let (block, bytes): (usize, usize) = Self::layout(p.element_type).ok_or_else(bad)?;
        if !Arc::ptr_eq(&self.identity, &p.mapping.origin)
            || !columns.is_multiple_of(block)
            || (columns / block).checked_mul(bytes) != Some(p.row_bytes)
            || p.rows == 0
            || p.rows > i32::MAX as usize
            || p.rows
                .checked_mul(p.row_bytes)
                .and_then(|n| n.checked_add(p.offset))
                .is_none_or(|n| n > p.mapping.length)
        {
            return Err(bad());
        }
        Ok(RawProduct {
            weights: p.mapping.buffer.as_ptr(),
            output,
            element_type: p.element_type,
            shape: Shape {
                rows: u32::try_from(p.rows).map_err(|_| bad())?,
                columns: u32::try_from(columns).map_err(|_| bad())?,
                tokens: u32::try_from(tokens).map_err(|_| bad())?,
                row_bytes: u32::try_from(p.row_bytes).map_err(|_| bad())?,
                weights_at: p.offset as u64,
                output_at: output_at as u64,
            },
        })
    }

    fn run(
        &mut self,
        x: &[f32],
        length: usize,
        jobs: &[RawProduct],
        swiglu_values: usize,
        swiglu_limit: f32,
        mixer: Option<Mixer<'_>>,
    ) -> Result<(), String> {
        let mut error: [c_char; 4096] = [0; 4096];
        let layers = match mixer {
            Some(Mixer::Delta(group)) => group.len(),
            _ => 1,
        };
        if layers == 0 || !jobs.len().is_multiple_of(layers) {
            return Err(Self::invalid_shape());
        }
        let output_bytes: usize = length.checked_mul(std::mem::size_of::<f32>()).ok_or_else(Self::invalid_shape)?;
        // SAFETY: The caller validated shapes and offsets against the buffer
        // sizes, all mapped ranges outlive the synchronous call, and each
        // job's output is null or an exclusively borrowed slice of the
        // product's `rows * tokens` values. Attention reads the supplied
        // page spans and writes exactly two half matrices to appended.
        // All slices are alive for this call. A delta submission has
        // exclusive access to the state and history until the call
        // returns, with lengths checked against its head counts.
        let status: c_int = unsafe {
            ertlm_metal_run(
                self.context.as_ptr(),
                x.as_ptr(),
                std::mem::size_of_val(x),
                output_bytes,
                jobs.as_ptr(),
                jobs.len() / layers,
                swiglu_values,
                swiglu_limit,
                match mixer {
                    Some(Mixer::Delta(d)) => d.as_ptr(),
                    _ => std::ptr::null(),
                },
                match mixer {
                    Some(Mixer::Attention(a)) => a,
                    _ => std::ptr::null(),
                },
                layers,
                c_int::from(self.half_tiles),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status == 0 { Ok(()) } else { Err(Self::error(&error)) }
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // SAFETY: This context is uniquely owned and all its work has finished.
        unsafe { ertlm_metal_close(self.context.as_ptr()) }
    }
}

impl Mapping {
    /// Hint that a later submission will reuse this weight. Does nothing
    /// when the system could not create a residency set.
    pub fn request_residency(&self) {
        if let Some(set) = self.residency {
            // SAFETY: This mapping owns the set until drop.
            unsafe { ertlm_metal_refresh(set.as_ptr()) }
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: This is the matching release for the owned Metal buffer.
        let set = self.residency.map_or(std::ptr::null_mut(), NonNull::as_ptr);
        unsafe { ertlm_metal_unmap(self.buffer.as_ptr(), set) }
    }
}
