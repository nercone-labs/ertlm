#[cfg(target_arch = "x86_64")]
pub(crate) mod prefill;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rayon::prelude::*;

use ertlm_quant::{CPUFeatures, Dot, GGMLType, IntegerDot, Q8Activations, Q8Vector, Q16Vector, UnpackedRow};

use crate::backend::Activation;
use crate::errors::EngineError;
use crate::weights::{Matrix, Weights};

/// Matrix products on the CPU, spread over a thread pool of a chosen size.
///
/// A product over several tokens decodes each weight row once and uses it for
/// every token, so the cost of decoding quantized weights does not grow with
/// the number of tokens.
pub struct CPUKernels {
    pool: rayon::ThreadPool,
    dot: Dot,
    integer: IntegerDot,
    exact: bool,
    q16: bool,
    serial_work: usize,
}

/// Input to one or more matrix products. Quantized representations are
/// built on first use and shared by products reading the same vectors.
pub struct MatmulInput<'a> {
    pub x: &'a [f32],
    pub n: usize,
    // The public slice may be replaced between products. Keep the identity
    // of the input for which all of the cached representations were built.
    source: &'a [f32],
    columns: usize,
    /// Whether products may read the vectors quantized.
    quantizable: bool,
    q8: OnceLock<Q8Activations>,
    q16: OnceLock<Vec<Q16Vector>>,
    #[cfg(target_arch = "x86_64")]
    packed: OnceLock<Vec<f32>>,
}

impl MatmulInput<'_> {
    /// The vectors quantized to 8 bits, if these kernels use them.
    fn q8(&self) -> Option<&Q8Activations> {
        self.quantizable.then(|| self.q8.get_or_init(|| Q8Activations::quantize(self.x, self.columns)))
    }
}

// Up to fourteen proposals after a known token, below the normal
// threshold for a prompt projection. Match the single-token reduction
// even when a verification pass needs several register tiles.
pub(crate) const SHORT_TOKENS: usize = 15;

#[derive(Clone, Copy)]
enum Window<'a> {
    Bytes(&'a Q8Activations),
    Words(&'a [Q16Vector]),
}

impl Window<'_> {
    fn row(self, dot: &IntegerDot, ty: GGMLType, row: &[u8], scratch: &mut UnpackedRow, out: &mut [f32]) {
        for (i, values) in out.chunks_mut(4).enumerate() {
            let start = i * 4;
            macro_rules! products {
                ($n:literal) => {
                    match self {
                        Self::Bytes(x) => {
                            dot.short_row::<$n>(ty, row, std::array::from_fn(|t| x.vector(start + t)), scratch)
                        }
                        Self::Words(x) => dot.short_q16::<$n>(ty, row, std::array::from_fn(|t| &x[start + t]), scratch),
                    }
                };
            }
            match values.len() {
                1 => values.copy_from_slice(&products!(1)),
                2 => values.copy_from_slice(&products!(2)),
                3 => values.copy_from_slice(&products!(3)),
                _ => values.copy_from_slice(&products!(4)),
            }
        }
    }
}

/// A vector written by several workers at once, each at indices of its own.
pub(crate) struct SharedRows<'a> {
    pointer: *mut f32,
    len: usize,
    lifetime: std::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: the workers write disjoint indices (see `set`), and read only after
// a barrier that ends the writes.
unsafe impl Send for SharedRows<'_> {}
// SAFETY: as above.
unsafe impl Sync for SharedRows<'_> {}

impl<'a> SharedRows<'a> {
    pub(crate) fn new(values: &'a mut [f32]) -> SharedRows<'a> {
        SharedRows { pointer: values.as_mut_ptr(), len: values.len(), lifetime: std::marker::PhantomData }
    }

    /// # Safety
    /// No other worker reads or writes index `i` concurrently.
    unsafe fn set(&self, i: usize, value: f32) {
        assert!(i < self.len);
        // SAFETY: in bounds (checked), and exclusive by the caller's promise.
        unsafe { *self.pointer.add(i) = value };
    }

    /// # Safety
    /// Nothing writes the values while the slice lives.
    unsafe fn slice(&self) -> &[f32] {
        // SAFETY: the vector outlives the workers' use, and is not written now.
        unsafe { std::slice::from_raw_parts(self.pointer, self.len) }
    }

    /// Start of a column panel in the first row. The caller must keep
    /// writes within this range in every row and exclude other access.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn column_ptr(&self, panel: std::ops::Range<usize>, stride: usize, rows: usize) -> *mut f32 {
        assert!(!panel.is_empty() && panel.end <= stride && rows > 0 && rows.checked_mul(stride) == Some(self.len));
        self.pointer.wrapping_add(panel.start)
    }

    /// Transpose a row-major tile to its columns of the token-major output.
    ///
    /// # Safety
    /// The receiver's indices for `first..first + rows` belong to this
    /// worker alone for all tokens.
    pub(crate) unsafe fn transpose_tile(&self, first: usize, columns: usize, tokens: usize, tile: &[f32]) {
        let rows: usize = tile.len() / tokens;
        assert!(tile.len().is_multiple_of(tokens) && first + rows <= columns && self.len == tokens * columns);
        for t in 0..tokens {
            for r in 0..rows {
                // SAFETY: the caller owns these indices, and the sizes agree.
                unsafe { self.set(t * columns + first + r, tile[r * tokens + t]) };
            }
        }
    }
}

/// Workers that wait for each other between passes, spinning: the passes
/// last microseconds, shorter than a sleeping thread takes to wake.
struct SpinBarrier {
    arrived: AtomicUsize,
    generation: AtomicUsize,
    aborted: AtomicBool,
    workers: usize,
}

impl SpinBarrier {
    fn new(workers: usize) -> SpinBarrier {
        SpinBarrier {
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            workers,
        }
    }

    fn wait(&self) -> bool {
        if self.aborted.load(Ordering::Acquire) {
            return false;
        }
        let generation: usize = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.workers {
            self.arrived.store(0, Ordering::Relaxed);
            self.generation.fetch_add(1, Ordering::Release);
            return !self.aborted.load(Ordering::Acquire);
        }
        while self.generation.load(Ordering::Acquire) == generation && !self.aborted.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        !self.aborted.load(Ordering::Acquire)
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }

    /// Worker `me` of `workers`' part of the rows of several matrices
    /// (`rows[j]` each, numbered one after another): `(matrix, row)` pairs
    /// of a contiguous range, weighted by the estimated work per row.
    fn share<'a>(
        rows: &'a [usize],
        costs: &'a [usize],
        me: usize,
        workers: usize,
    ) -> impl Iterator<Item = (usize, usize)> + 'a {
        assert!(workers > me && rows.len() == costs.len());
        let total = rows
            .iter()
            .zip(costs)
            .try_fold(0usize, |sum, (&count, &cost)| {
                if cost == 0 {
                    return None;
                }
                sum.checked_add(count.checked_mul(cost)?)
            })
            .expect("valid total expert work");
        // A wrapped boundary would assign the same rows to two
        // writers. Compute the same floor even near usize::MAX.
        let boundary = |i: usize| match total.checked_mul(i) {
            Some(v) => v / workers,
            None => ((total as u128 * i as u128) / workers as u128) as usize,
        };
        let (start, end) = (boundary(me), boundary(me + 1));
        let mut base: usize = 0;
        rows.iter().zip(costs).enumerate().flat_map(move |(j, (&count, &cost))| {
            let first: usize = start.saturating_sub(base).div_ceil(cost).min(count);
            let last: usize = end.saturating_sub(base).div_ceil(cost).min(count);
            base += count * cost;
            (first..last).map(move |r| (j, r))
        })
    }
}

/// One expert of [`CPUKernels::swiglu_experts`]: its matrices, and `n`
/// input vectors of `gate.columns` values.
pub struct SwiGLUJob<'a> {
    pub gate: &'a Matrix,
    pub up: &'a Matrix,
    pub down: &'a Matrix,
    pub x: &'a [f32],
    pub n: usize,
}

/// Element-wise and per-vector operations of transformer layers.
pub struct Ops;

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

impl Yarn {
    /// The YaRN scaling that `<architecture>.rope.scaling.*` asks for, as
    /// llama.cpp reads it: none without a type or with type "none"; for
    /// "yarn", the factor (0 means 1), the original context (default: the
    /// model's context length), beta_fast and beta_slow (default 32 and 1),
    /// ext_factor (negative or missing means 1) and the attention factor
    /// `(1 + 0.1 ln factor) * attn_factor` when ext_factor is not 0 (with
    /// `yarn_log_multiplier` m, divided by `1 + 0.1 m ln factor`). Any other
    /// type, a factor without a type and invalid values are errors.
    pub fn read(w: &Weights) -> Result<Option<Yarn>, EngineError> {
        let yarn: Yarn = match w.get("rope.scaling.type") {
            // llama.cpp would apply a factor without a type as linear scaling.
            None if w
                .get("rope.scaling.factor")
                .and_then(ertlm_gguf::GGUFValue::as_f64)
                .is_some_and(|f| f != 0.0 && f != 1.0) =>
            {
                return Err(EngineError::Unsupported("a rope scaling factor without a scaling type".into()));
            }
            None => return Ok(None),
            Some(v) => match v.as_str() {
                Some("none") => return Ok(None),
                Some("yarn") => {
                    let optional = |key: &str, default: f64| -> Result<f64, EngineError> {
                        if w.get(key).is_some() { w.f64(key) } else { Ok(default) }
                    };
                    let original: usize = match w.get("rope.scaling.original_context_length") {
                        Some(_) => w.usize("rope.scaling.original_context_length")?,
                        None => w.usize("context_length")?,
                    };
                    let factor: f64 = match w.f64("rope.scaling.factor")? {
                        0.0 => 1.0,
                        f => f,
                    };
                    let ext_factor: f64 = match optional("rope.scaling.yarn_ext_factor", 1.0)? {
                        e if e < 0.0 => 1.0,
                        e => e,
                    };
                    let mscale = |m: f64| -> f64 { if factor <= 1.0 { 1.0 } else { 0.1 * m * factor.ln() + 1.0 } };
                    // As llama.cpp: without extrapolation the stored YaRN
                    // magnitude, otherwise HF's (mscale 1 assumed); both
                    // times the general attention factor.
                    let yarn_magnitude: f64 = if ext_factor == 0.0 {
                        optional("rope.scaling.yarn_attn_factor", 1.0)?
                    } else {
                        let log_multiplier: f64 = optional("rope.scaling.yarn_log_multiplier", 0.0)?;
                        let divisor: f64 = if log_multiplier != 0.0 { mscale(log_multiplier) } else { 1.0 };
                        mscale(1.0) / divisor
                    };
                    let magnitude: f64 = yarn_magnitude * optional("rope.scaling.attn_factor", 1.0)?;
                    Yarn {
                        factor,
                        original_context: original,
                        beta_fast: optional("rope.scaling.yarn_beta_fast", 32.0)?,
                        beta_slow: optional("rope.scaling.yarn_beta_slow", 1.0)?,
                        ext_factor,
                        magnitude,
                    }
                }
                other => return Err(EngineError::Unsupported(format!("rope scaling {other:?}"))),
            },
        };
        let y: &Yarn = &yarn;
        if !(y.factor > 0.0 && y.factor.is_finite())
            || y.original_context == 0
            || !(y.ext_factor >= 0.0 && y.ext_factor.is_finite())
            || !(y.magnitude > 0.0 && y.magnitude.is_finite())
            || !y.beta_fast.is_finite()
            || !y.beta_slow.is_finite()
        {
            return Err(EngineError::Invalid(format!("YaRN scaling {y:?}")));
        }
        Ok(Some(yarn))
    }
}

impl CPUKernels {
    /// The most work (weight values times tokens) a product does on the
    /// calling thread by default: under it, waking and feeding the workers
    /// costs more than they save. Measured on an Apple M5 (one token, 1024
    /// columns, Q8_0): 64 rows took 1.7 us alone against 8 to 23 through the
    /// workers, 2048 rows 40 against 18 to 36; generating with Qwen3.5 0.8B,
    /// limits from 2^16 to 2^19 ran alike and 2^21 15% slower.
    pub const SERIAL_WORK: usize = 1 << 17;
    /// The least work of one task of a product spread over the workers.
    const TASK_WORK: usize = 1 << 15;

    /// `threads` workers; 0 means one per physical core (see
    /// [`CPUKernels::physical_cores`]). Products of weight
    /// types that have an integer form use activations quantized to 8 bits;
    /// see [`CPUKernels::exact`].
    ///
    /// Panics if the workers cannot be started; see [`CPUKernels::build`].
    pub fn new(threads: usize) -> CPUKernels {
        CPUKernels::build(threads).expect("a thread pool can be built")
    }

    /// As [`CPUKernels::new`], with the failure to start the workers (more
    /// threads than the system allows, say) as an error.
    pub fn build(threads: usize) -> Result<CPUKernels, EngineError> {
        let threads: usize = if threads == 0 { CPUKernels::physical_cores() } else { threads };
        let pool: rayon::ThreadPool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("ertlm-cpu-{i}"))
            .build()
            .map_err(|e| EngineError::Request(format!("{threads} CPU threads cannot be started: {e}")))?;
        let features: CPUFeatures = CPUFeatures::detect();
        Ok(CPUKernels {
            pool,
            dot: Dot::new(features),
            integer: IntegerDot::new(features),
            exact: false,
            q16: false,
            serial_work: CPUKernels::SERIAL_WORK,
        })
    }

    /// With `exact`, every product uses f32 activations: slower, and closer
    /// to the model's own arithmetic.
    pub fn exact(mut self, exact: bool) -> CPUKernels {
        self.exact = exact;
        self
    }

    pub fn is_exact(&self) -> bool {
        self.exact
    }

    /// Use 16-bit activations for short integer products, with one
    /// scale per 32 elements. Long prompts retain f32 activations.
    /// Exact mode takes precedence over both choices.
    pub fn q16(mut self, enabled: bool) -> Self {
        self.q16 = enabled;
        self
    }

    /// Products of at most `work` weight values times tokens run on the
    /// calling thread (see [`CPUKernels::SERIAL_WORK`]; 0 sends every
    /// product to the workers). The results are the same either way.
    pub fn serial_work(mut self, work: usize) -> CPUKernels {
        self.serial_work = work;
        self
    }

    /// Prepare `x` (`n` vectors of `columns`) as the input of products.
    pub fn input<'a>(&self, x: &'a [f32], n: usize, columns: usize) -> MatmulInput<'a> {
        assert_eq!(n.checked_mul(columns), Some(x.len()), "input dimensions");
        let quantizable: bool = !self.exact && columns > 0 && columns.is_multiple_of(Q8Activations::BLOCK);
        MatmulInput {
            x,
            n,
            columns,
            source: x,
            quantizable,
            q8: OnceLock::new(),
            q16: OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            packed: OnceLock::new(),
        }
    }

    /// The CPU's physical cores (Linux: from sysfs; elsewhere, or when that
    /// cannot be read, the logical CPUs). The products are bound by memory
    /// bandwidth: a second thread on a core only competes for it (measured:
    /// 32 threads on 16 cores decode about 15% slower than 16).
    pub fn physical_cores() -> usize {
        let logical: usize = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let mut cores: Vec<String> = Vec::new();
        for cpu in 0..logical {
            let path: String = format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_cpus_list");
            match std::fs::read_to_string(&path) {
                Ok(list) => cores.push(list.trim().to_string()),
                Err(_) => return logical,
            }
        }
        cores.sort();
        cores.dedup();
        cores.len().clamp(1, logical)
    }

    /// Long Q8_0 prompts on a 16-core Ryzen can saturate memory well
    /// before the last four cores contribute useful work. Keep this
    /// heuristic off machines with wider vector instructions.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn compact_threads() -> usize {
        let available = Self::physical_cores();
        if available == 16 && CPUFeatures::detect().avx2_fma && !std::arch::is_x86_feature_detected!("avx512f") {
            let id = std::arch::x86_64::__cpuid(0);
            if id.ebx.to_le_bytes() == *b"Auth" && id.edx.to_le_bytes() == *b"enti" && id.ecx.to_le_bytes() == *b"cAMD"
            {
                return 12;
            }
        }
        available
    }

    /// Small per-token products saturate shared memory before every
    /// efficiency core is busy. Leave larger performance clusters room.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn compact_threads() -> usize {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                old: *mut c_void,
                len: *mut usize,
                new: *mut c_void,
                newlen: usize,
            ) -> c_int;
        }
        let available = Self::physical_cores();
        let mut count = 0u32;
        let mut len = size_of::<u32>();
        // SAFETY: a static terminated name and a writable u32 of the
        // supplied size. A null new value makes this a read-only query.
        let status = unsafe {
            sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&raw mut count).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if status == 0 && len == size_of::<u32>() && count > 0 {
            available.min((count as usize) * 2)
        } else {
            available
        }
    }

    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    pub fn dot(&self) -> &Dot {
        &self.dot
    }

    /// Run `f` inside the pool, so its parallel iterators use these workers.
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.install(f)
    }

    /// Rows per task, and whether the calling thread should do all the work.
    fn tasks(&self, m: &Matrix, n: usize) -> (usize, bool) {
        let row_work = m.columns.saturating_mul(n);
        if m.rows.saturating_mul(row_work) <= self.serial_work {
            return (m.rows.max(1), true);
        }
        // Short integer products on Apple Silicon finish unevenly
        // across the two core types. Give faster cores more tiles to
        // steal, while bounding scheduling overhead on narrow rows.
        let (tiles, work) = if cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && n <= SHORT_TOKENS
            && !self.exact
            && m.element_type.has_integer_dot()
        {
            if m.columns <= 2048 { (16, 2 * Self::TASK_WORK) } else { (24, Self::TASK_WORK) }
        } else {
            (4, Self::TASK_WORK)
        };
        let least = work.div_ceil(row_work.max(1));
        (m.rows.div_ceil(self.threads() * tiles).max(least).max(1), false)
    }

    /// `out[t] = m · x[t]` for each of the `n` tokens: `x` holds `n` vectors
    /// of `m.columns`, `out` receives `n` vectors of `m.rows`.
    pub fn matmul(&self, m: &Matrix, x: &[f32], n: usize, out: &mut [f32]) {
        let input: MatmulInput<'_> = self.input(x, n, m.columns);
        self.matmul_input(m, &input, out);
    }

    /// `out[t] = m · input[t]`, as [`CPUKernels::matmul`] with a prepared input.
    pub fn matmul_input(&self, m: &Matrix, input: &MatmulInput<'_>, out: &mut [f32]) {
        let (x, n): (&[f32], usize) = (input.x, input.n);
        assert_eq!(n.checked_mul(m.columns), Some(x.len()), "{}: input size", m.name);
        assert_eq!(n.checked_mul(m.rows), Some(out.len()), "{}: output size", m.name);
        if n == 0 || m.rows == 0 {
            return;
        }
        if !std::ptr::eq(input.x, input.source) || m.columns != input.columns {
            self.matmul(m, x, n, out);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if prefill::project(self, m, input, out) {
            return;
        }
        let (chunk, serial): (usize, bool) = self.tasks(m, n);
        if self.direct_q8(m, n) {
            self.matmul_q8_f32(m, x, n, out, chunk, serial);
            return;
        }
        if n <= SHORT_TOKENS && !self.exact && self.q16 && input.quantizable && m.element_type.has_integer_dot() {
            let inputs = input.q16.get_or_init(|| x.chunks_exact(m.columns).map(Q16Vector::quantize).collect());
            self.short_product(m, Window::Words(inputs), out, chunk, serial);
            return;
        }
        if !self.exact
            && !self.q16
            && m.element_type.has_integer_dot()
            && let Some(q8) = input.q8()
        {
            self.matmul_integer(m, q8, out, chunk, serial);
            return;
        }
        let dot: &Dot = &self.dot;
        if n == 1 {
            let rows = |(c, o): (usize, &mut [f32])| {
                for (k, value) in o.iter_mut().enumerate() {
                    *value = dot.row(m.element_type, m.row(c * chunk + k), x);
                }
            };
            if serial {
                rows((0, out));
            } else {
                self.pool.install(|| out.par_chunks_mut(chunk).enumerate().for_each(rows));
            }
            return;
        }
        let output = SharedRows::new(out);
        let init = || (vec![0.0; m.columns], vec![0.0; chunk * n]);
        let tile = |(decoded, scratch): &mut (Vec<f32>, Vec<f32>), c: usize| {
            let rows: usize = chunk.min(m.rows - c * chunk);
            let block = &mut scratch[..rows * n];
            for (k, values) in block.chunks_mut(n).enumerate() {
                m.decode_row(c * chunk + k, decoded);
                for (t, value) in values.iter_mut().enumerate() {
                    let v = &x[t * m.columns..(t + 1) * m.columns];
                    // Follow the single-token reduction in short windows.
                    // Even a tiny change in a decay factor can affect
                    // quantization in a later layer.
                    *value = if n <= SHORT_TOKENS {
                        let width = match m.element_type {
                            GGMLType::F32 | GGMLType::F16 | GGMLType::BF16 => 256,
                            other => other.layout().elements,
                        };
                        decoded.chunks(width).zip(v.chunks(width)).fold(0.0, |sum, (a, b)| sum + dot.f32(a, b))
                    } else {
                        dot.f32(decoded, v)
                    };
                }
            }
            // SAFETY: c identifies a disjoint row tile of the output.
            unsafe { output.transpose_tile(c * chunk, m.rows, n, block) };
        };
        if serial {
            tile(&mut init(), 0);
        } else {
            self.pool.install(|| (0..m.rows.div_ceil(chunk)).into_par_iter().for_each_init(init, tile));
        }
    }

    // On AVX2 the CPU can widen signed bytes and share them across a
    // short verification window as fast as reading quantized activations.
    fn direct_q8(&self, m: &Matrix, n: usize) -> bool {
        !self.exact && self.dot.features().avx2_fma && n > 0 && m.columns > 0 && m.element_type == GGMLType::Q8_0
    }

    fn matmul_q8_f32(&self, m: &Matrix, x: &[f32], n: usize, out: &mut [f32], chunk: usize, serial: bool) {
        let output = SharedRows::new(out);
        let tile = |c: usize| {
            let mut result = [0.0; 4];
            for r in c * chunk..((c + 1) * chunk).min(m.rows) {
                for (t0, batch) in x.chunks(4 * m.columns).enumerate() {
                    let start = t0 * 4;
                    let tile = &mut result[..(n - start).min(4)];
                    self.dot.q8_0_products(m.row(r), batch, tile);
                    for (t, &value) in tile.iter().enumerate() {
                        // SAFETY: c owns row r exclusively for each token.
                        unsafe { output.set((start + t) * m.rows + r, value) };
                    }
                }
            }
        };
        if serial {
            tile(0);
        } else {
            self.for_each(m.rows.div_ceil(chunk), tile);
        }
    }

    fn short_product(&self, m: &Matrix, inputs: Window<'_>, out: &mut [f32], chunk: usize, serial: bool) {
        let n = out.len() / m.rows;
        let output = SharedRows::new(out);
        let tile = |scratch: &mut UnpackedRow, i: usize| {
            let mut values = [0.0; SHORT_TOKENS];
            for r in i * chunk..m.rows.min((i + 1) * chunk) {
                inputs.row(&self.integer, m.element_type, m.row(r), scratch, &mut values[..n]);
                for (t, &value) in values[..n].iter().enumerate() {
                    // SAFETY: the tasks own disjoint row ranges for all n tokens.
                    unsafe { output.set(t * m.rows + r, value) };
                }
            }
        };
        if serial {
            tile(&mut UnpackedRow::default(), 0);
        } else {
            self.install(|| (0..m.rows.div_ceil(chunk)).into_par_iter().for_each_init(UnpackedRow::default, tile));
        }
    }

    fn matmul_integer(&self, m: &Matrix, q8: &Q8Activations, out: &mut [f32], chunk: usize, serial: bool) {
        let integer: &IntegerDot = &self.integer;
        let n: usize = q8.vectors();
        if n == 1 {
            let vector = q8.vector(0);
            let rows = |w: &mut UnpackedRow, (c, o): (usize, &mut [f32])| {
                for (k, value) in o.iter_mut().enumerate() {
                    *value = CPUKernels::row_dot(integer, m, c * chunk + k, &vector, w);
                }
            };
            if serial {
                rows(&mut UnpackedRow::default(), (0, out));
            } else {
                self.pool.install(|| out.par_chunks_mut(chunk).enumerate().for_each_init(UnpackedRow::default, rows));
            }
            return;
        }
        if n <= SHORT_TOKENS && integer.supports_short_row(m.element_type) {
            self.short_product(m, Window::Bytes(q8), out, chunk, serial);
            return;
        }
        // Rows four at a time, so each vector is read once per four rows.
        // (Unpacking larger tiles of rows to reuse vectors across them was
        // slower: an unpacked row with its scales takes about 12 KB at 5120
        // columns, so a tile big enough to help no longer fits L2.)
        let output = SharedRows::new(out);
        let init = || (std::array::from_fn::<_, 4, _>(|_| UnpackedRow::default()), vec![0.0; chunk * n]);
        let tile = |(w, scratch): &mut ([UnpackedRow; 4], Vec<f32>), c: usize| {
            let first: usize = c * chunk;
            let rows: usize = chunk.min(m.rows - first);
            let block = &mut scratch[..rows * n];
            let mut k: usize = 0;
            while k + 4 <= rows {
                for (i, w) in w.iter_mut().enumerate() {
                    integer.unpack_row(m.element_type, m.row(first + k + i), w);
                }
                for t in (0..n / 2 * 2).step_by(2) {
                    let values = integer.dot4_pair([&w[0], &w[1], &w[2], &w[3]], [&q8.vector(t), &q8.vector(t + 1)]);
                    for i in 0..4 {
                        block[(k + i) * n + t] = values[0][i];
                        block[(k + i) * n + t + 1] = values[1][i];
                    }
                }
                if !n.is_multiple_of(2) {
                    let t: usize = n - 1;
                    let values: [f32; 4] = integer.dot4([&w[0], &w[1], &w[2], &w[3]], &q8.vector(t));
                    for (i, value) in values.iter().enumerate() {
                        block[(k + i) * n + t] = *value;
                    }
                }
                k += 4;
            }
            while k < rows {
                integer.unpack_row(m.element_type, m.row(first + k), &mut w[0]);
                for t in 0..n {
                    block[k * n + t] = integer.dot(&w[0], &q8.vector(t));
                }
                k += 1;
            }
            // SAFETY: c identifies a disjoint row tile of the output.
            unsafe { output.transpose_tile(first, m.rows, n, block) };
        };
        if serial {
            tile(&mut init(), 0);
        } else {
            self.pool.install(|| (0..m.rows.div_ceil(chunk)).into_par_iter().for_each_init(init, tile));
        }
    }

    /// Row `r` of `m` (a type with an integer form) times `vector`; Q8_0
    /// rows are read in place, others unpacked into `w`.
    #[inline]
    fn row_dot(integer: &IntegerDot, m: &Matrix, r: usize, vector: &Q8Vector<'_>, w: &mut UnpackedRow) -> f32 {
        integer.row_with_scratch(m.element_type, m.row(r), vector, w)
    }

    /// Row `r` of `m` times every vector of `q8`, into `out[t]`.
    fn row_dots(integer: &IntegerDot, m: &Matrix, r: usize, q8: &Q8Activations, w: &mut UnpackedRow, out: &mut [f32]) {
        if out.len() == 1 {
            out[0] = integer.row_with_scratch(m.element_type, m.row(r), &q8.vector(0), w);
            return;
        }
        // Keep the order of accumulation identical to matmul_integer,
        // including when an expert receives only part of the window.
        if out.len() <= SHORT_TOKENS && integer.supports_short_row(m.element_type) {
            Window::Bytes(q8).row(integer, m.element_type, m.row(r), w, out);
            return;
        }
        if out.len() == 2 {
            let pair = integer.row_pair_with_scratch(m.element_type, m.row(r), [&q8.vector(0), &q8.vector(1)], w);
            out.copy_from_slice(&pair);
            return;
        }
        integer.unpack_row(m.element_type, m.row(r), w);
        for (t, o) in out.iter_mut().enumerate() {
            *o = integer.dot(w, &q8.vector(t));
        }
    }

    /// SwiGLU experts, each over its own inputs:
    /// `down(swiglu(gate x, up x))` for every vector `x` of a job, as
    /// [`CPUKernels::matmul`] would compute each product, but in one call
    /// of the pool for all jobs together: every worker takes an even share
    /// of the gate and up rows (applying swiglu at once), then of the down
    /// rows, with a spinning barrier between: a token's few experts are
    /// small, and waking the pool and spreading work costs more than one of
    /// them. `limit` as
    /// [`Ops::swiglu_limited`]. Returns each job's `n` output vectors.
    pub fn swiglu_experts(&self, jobs: &[SwiGLUJob<'_>], limit: Option<f32>) -> Vec<Vec<f32>> {
        for j in jobs {
            assert_eq!(j.n.checked_mul(j.gate.columns), Some(j.x.len()), "{}: input size", j.gate.name);
            assert!(j.up.rows == j.gate.rows && j.up.columns == j.gate.columns && j.down.columns == j.gate.rows);
            assert!(
                j.n.checked_mul(j.gate.rows).is_some() && j.n.checked_mul(j.down.rows).is_some(),
                "expert output dimensions"
            );
        }
        // The fused decode path distributes individual rows, while a
        // prompt panel reduces in column order. Reuse the standalone
        // projection dispatch for the entire set if a panel can be used.
        #[cfg(target_arch = "x86_64")]
        if jobs.iter().any(|j| [j.gate, j.up, j.down].iter().any(|m| prefill::eligible(self, m, j.n))) {
            return self.install(|| jobs.par_iter().map(|j| self.swiglu_expert(j, limit)).collect());
        }
        let integer: bool = jobs.iter().all(|j| {
            [j.gate, j.up, j.down].iter().all(|m| m.element_type.has_integer_dot())
                && j.gate.columns.is_multiple_of(Q8Activations::BLOCK)
                && j.down.columns.is_multiple_of(Q8Activations::BLOCK)
        });
        let direct = jobs.iter().all(|j| [j.gate, j.up, j.down].iter().all(|m| self.direct_q8(m, j.n)));
        let mixed = !direct && jobs.iter().any(|j| [j.gate, j.up, j.down].iter().any(|m| self.direct_q8(m, j.n)));
        if !direct && (self.exact || self.q16 || !integer || mixed) {
            return self.install(|| jobs.par_iter().map(|j| self.swiglu_expert(j, limit)).collect());
        }
        let quantize = |j: &SwiGLUJob<'_>| Q8Activations::quantize(j.x, j.gate.columns);
        // During single-token decode all routed experts read the same row.
        let shared_input =
            jobs.first().filter(|first| first.n == 1 && jobs.iter().all(|j| j.n == 1 && std::ptr::eq(j.x, first.x)));
        let inputs: Vec<Q8Activations> = match shared_input {
            _ if direct => Vec::new(),
            Some(first) => vec![quantize(first)],
            None if jobs.iter().map(|j| j.x.len()).sum::<usize>() >= 65536 => {
                self.install(|| jobs.par_iter().map(quantize).collect())
            }
            None => jobs.iter().map(quantize).collect(),
        };
        let mut hidden: Vec<Vec<f32>> = jobs.iter().map(|j| vec![0.0; j.n * j.gate.rows]).collect();
        let mut outputs: Vec<Vec<f32>> = jobs.iter().map(|j| vec![0.0; j.n * j.down.rows]).collect();
        let middles: Vec<OnceLock<Q8Activations>> =
            if direct { Vec::new() } else { jobs.iter().map(|_| OnceLock::new()).collect() };
        let hidden_rows: Vec<SharedRows<'_>> = hidden.iter_mut().map(|h| SharedRows::new(h)).collect();
        let output_rows: Vec<SharedRows<'_>> = outputs.iter_mut().map(|o| SharedRows::new(o)).collect();
        // Divide the work, not just the rows: a popular expert's row
        // computes one dot product for every token routed to it.
        let first: Vec<usize> = jobs.iter().map(|j| j.gate.rows).collect();
        let second: Vec<usize> = jobs.iter().map(|j| j.down.rows).collect();
        let costs: Vec<usize> = jobs.iter().map(|j| j.n.max(1)).collect();
        let widest: usize = jobs.iter().map(|j| j.n).max().unwrap_or(0);
        let integer: &IntegerDot = &self.integer;
        let barrier: SpinBarrier = SpinBarrier::new(self.threads());
        self.pool.broadcast(|context| {
            let work = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let (me, workers) = (context.index(), context.num_threads());
                let mut unpacked: UnpackedRow = UnpackedRow::default();
                // Keep small verification windows on the stack. The down
                // projection reuses the gate scratch after the second barrier.
                let mut local = [[0.0; 4]; 2];
                let mut heap;
                let (gate, up) = if widest <= 4 {
                    let [gate, up] = &mut local;
                    (&mut gate[..widest], &mut up[..widest])
                } else {
                    heap = vec![0.0; widest.checked_mul(2).expect("expert scratch size")];
                    heap.split_at_mut(widest)
                };
                // Pass 1: gate and up rows, and swiglu of each value at once.
                for (j, r) in SpinBarrier::share(&first, &costs, me, workers) {
                    let job: &SwiGLUJob<'_> = &jobs[j];
                    let (g, u) = (&mut gate[..job.n], &mut up[..job.n]);
                    if direct {
                        self.dot.q8_0_products(job.gate.row(r), job.x, g);
                        self.dot.q8_0_products(job.up.row(r), job.x, u);
                    } else {
                        let input = &inputs[if shared_input.is_some() { 0 } else { j }];
                        CPUKernels::row_dots(integer, job.gate, r, input, &mut unpacked, g);
                        CPUKernels::row_dots(integer, job.up, r, input, &mut unpacked, u);
                    }
                    for t in 0..job.n {
                        let value: f32 = match limit {
                            Some(l) => Ops::silu(g[t].min(l)) * u[t].clamp(-l, l),
                            None => Ops::silu(g[t]) * u[t],
                        };
                        // SAFETY: row r of job j belongs to this worker alone.
                        unsafe { hidden_rows[j].set(t * job.gate.rows + r, value) };
                    }
                }
                if !barrier.wait() {
                    return;
                }
                if !direct {
                    for (j, job) in jobs.iter().enumerate().skip(me).step_by(workers) {
                        // SAFETY: pass 1 is over (the barrier), so nothing writes these rows now.
                        let h: &[f32] = unsafe { hidden_rows[j].slice() };
                        let _ = middles[j].set(Q8Activations::quantize(h, job.down.columns));
                    }
                    if !barrier.wait() {
                        return;
                    }
                }
                // Pass 2: down rows.
                let values = gate;
                for (j, r) in SpinBarrier::share(&second, &costs, me, workers) {
                    let job: &SwiGLUJob<'_> = &jobs[j];
                    if direct {
                        // SAFETY: the first barrier ended all writes to this hidden vector.
                        let h = unsafe { hidden_rows[j].slice() };
                        self.dot.q8_0_products(job.down.row(r), h, &mut values[..job.n]);
                    } else {
                        let middle: &Q8Activations = middles[j].get().expect("quantized before the barrier");
                        CPUKernels::row_dots(integer, job.down, r, middle, &mut unpacked, &mut values[..job.n]);
                    }
                    for (t, value) in values[..job.n].iter().enumerate() {
                        // SAFETY: row r of job j belongs to this worker alone.
                        unsafe { output_rows[j].set(t * job.down.rows + r, *value) };
                    }
                }
            }));
            if let Err(payload) = work {
                // Release the other workers even when a row computation panics.
                barrier.abort();
                std::panic::resume_unwind(payload);
            }
        });
        outputs
    }

    /// One job of [`CPUKernels::swiglu_experts`], with the products as
    /// [`CPUKernels::matmul`] computes them.
    fn swiglu_expert(&self, j: &SwiGLUJob<'_>, limit: Option<f32>) -> Vec<f32> {
        let (ff, m) = (j.gate.rows, j.n);
        let prepared: MatmulInput<'_> = self.input(j.x, m, j.gate.columns);
        let (mut gate, mut up) = (vec![0.0; m * ff], vec![0.0; m * ff]);
        self.matmul_input(j.gate, &prepared, &mut gate);
        self.matmul_input(j.up, &prepared, &mut up);
        match limit {
            Some(l) => Ops::swiglu_limited(&mut gate, &up, l),
            None => Ops::swiglu(&mut gate, &up),
        }
        let mut y: Vec<f32> = vec![0.0; m * j.down.rows];
        self.matmul(j.down, &gate, m, &mut y);
        y
    }

    /// Run `f(i)` for every `i` in `0..count` on the pool.
    pub fn for_each(&self, count: usize, f: impl Fn(usize) + Sync + Send) {
        self.pool.install(|| (0..count).into_par_iter().for_each(f));
    }
}

impl Ops {
    /// The least `x` whose `e^x` is a normal f32 (`ln 2^-126`).
    pub const EXP_MIN: f32 = -87.33654;
    /// The largest `x` [`Ops::exp`] computes (`127.5 ln 2`); f32 itself reaches 88.72284.
    pub const EXP_MAX: f32 = 88.37626;
    const LN2_HIGH: f32 = 0.693_359_4;
    const LN2_LOW: f32 = -2.121_944_4e-4;

    /// Attention over half-precision cache rows with an optional sink logit.
    /// Keep a running softmax and numerator, processing tiles of cache rows
    /// so scratch space does not grow with the context length.
    pub fn attention_f16<'a>(
        dot: &Dot,
        query: &[f32],
        rows: impl Iterator<Item = (&'a [half::f16], &'a [half::f16])>,
        sink: Option<f32>,
        out: &mut [f32],
    ) {
        const TILE: usize = 64;
        let scale: f32 = (query.len() as f32).sqrt().recip();
        let mut rows = rows;
        let mut max: f32 = sink.unwrap_or(f32::NEG_INFINITY);
        let mut total: f32 = match sink {
            None | Some(f32::NEG_INFINITY) => 0.0,
            Some(s) if s.is_finite() => 1.0,
            Some(_) => f32::NAN,
        };
        let mut tile: [(&[half::f16], f32); TILE] = [(&[], 0.0); TILE];
        let mut seen: bool = false;
        out.fill(0.0);
        loop {
            let mut count: usize = 0;
            let mut next_max: f32 = max;
            for slot in &mut tile {
                let Some((key, value)) = rows.next() else { break };
                let score: f32 = dot.f32_f16(query, key) * scale;
                next_max = next_max.max(score);
                *slot = (value, score);
                count += 1;
            }
            if count == 0 {
                break;
            }
            seen = true;
            // A leading tile containing only masked logits has no mass.
            // Avoid -inf - -inf before a later tile supplies a finite maximum.
            if next_max == f32::NEG_INFINITY {
                if tile[..count].iter().any(|(_, score)| score.is_nan()) {
                    out.fill(f32::NAN);
                    return;
                }
                continue;
            }
            if next_max > max {
                let rescale: f32 = (max - next_max).exp();
                total *= rescale;
                out.iter_mut().for_each(|v| *v *= rescale);
                max = next_max;
            }
            // (The tile's weights in one loop, which the compiler makes
            // several at a time, then each row's values.)
            let mut weights: [f32; TILE] = [0.0; TILE];
            for (weight, (_, score)) in weights.iter_mut().zip(&tile[..count]) {
                *weight = Ops::exp(*score - max);
            }
            for (weight, (v, _)) in weights.iter().zip(&tile[..count]) {
                total += *weight;
                Dot::axpy_f16(out, *weight, v);
            }
        }
        if seen {
            out.iter_mut().for_each(|v| *v /= total);
        }
    }

    /// `target.copy_from_slice(source)` for data that will not be read again
    /// soon (copies into memory a device reads): with AVX2, through stores
    /// that bypass the caches, which saves reading the target first and
    /// copies about half again as fast from RAM.
    pub fn copy_streaming(target: &mut [u8], source: &[u8]) {
        assert_eq!(target.len(), source.len(), "copy sizes");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, and the slices have the same length.
            return unsafe { Ops::copy_streaming_avx2(target, source) };
        }
        target.copy_from_slice(source);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn copy_streaming_avx2(target: &mut [u8], source: &[u8]) {
        use std::arch::x86_64::*;
        // Streaming stores need 32-byte aligned targets: the unaligned head
        // and the tail are copied plainly.
        let head: usize = target.as_ptr().align_offset(32).min(target.len());
        target[..head].copy_from_slice(&source[..head]);
        let body: usize = (target.len() - head) / 32;
        // SAFETY: the body's 32-byte stores are aligned and inside `target`,
        // its loads inside `source` (same length).
        unsafe {
            let (t, s) = (target.as_mut_ptr().add(head), source.as_ptr().add(head));
            for i in 0..body {
                let v: __m256i = _mm256_loadu_si256(s.add(i * 32) as *const __m256i);
                _mm256_stream_si256(t.add(i * 32) as *mut __m256i, v);
            }
            _mm_sfence();
        }
        let tail: usize = head + body * 32;
        target[tail..].copy_from_slice(&source[tail..]);
    }

    /// `out = x / rms(x) * w`, with `rms(x) = sqrt(mean(x²) + eps)`.
    pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let scale: f32 = Ops::rms_scale(x, eps);
        for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
            *o = v * scale * g;
        }
    }

    /// `x = x / rms(x) * w` in place.
    pub fn rms_norm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
        let scale: f32 = Ops::rms_scale(x, eps);
        for (v, g) in x.iter_mut().zip(w) {
            *v = *v * scale * g;
        }
    }

    /// `1 / sqrt(mean(x²) + eps)`, accumulated in `f64`.
    pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
        let sum: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        (1.0 / (sum / x.len() as f64 + eps as f64).sqrt()) as f32
    }

    /// `x = x / sqrt(sum(x²) + eps)`.
    pub fn l2_normalize(x: &mut [f32], eps: f32) {
        let sum: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let scale: f32 = (1.0 / (sum + eps as f64).sqrt()) as f32;
        for v in x.iter_mut() {
            *v *= scale;
        }
    }

    /// `e^x` to within 2e-7 of its value, written with operations a compiler
    /// turns into vector instructions when it is called in a loop (the C
    /// library's `exp` is called once per value). Results under f32's
    /// smallest normal number (`x < -87.33654`) are 0 and those from
    /// `x > 88.37626` on are infinite; NaN stays NaN.
    #[inline(always)]
    pub fn exp(x: f32) -> f32 {
        // x = n ln 2 + r with |r| <= ln 2 / 2, so e^x = 2^n e^r.
        let bounded: f32 = x.clamp(Ops::EXP_MIN, Ops::EXP_MAX);
        let t: f32 = bounded * std::f32::consts::LOG2_E;
        // ARMv8 has vector round-to-nearest and fused multiply-add.
        // On other targets keep the loop free of libm calls.
        #[cfg(target_arch = "aarch64")]
        let n: i32 = t.round_ties_even() as i32;
        #[cfg(not(target_arch = "aarch64"))]
        let n: i32 = (t + 0.5f32.copysign(t)) as i32;
        let k: f32 = n as f32;
        // ln 2 in two parts, the first with few bits, so that `k * LN2_HIGH` is exact.
        let r: f32 = (bounded - k * Ops::LN2_HIGH) - k * Ops::LN2_LOW;
        // The Taylor series of e^r. Its next term is under 6e-9 here.
        #[cfg(target_arch = "aarch64")]
        let madd = |a: f32, b: f32| r.mul_add(a, b);
        #[cfg(not(target_arch = "aarch64"))]
        let madd = |a: f32, b: f32| r * a + b;
        let series = madd(1.0 / 5040.0, 1.0 / 720.0);
        let series = madd(series, 1.0 / 120.0);
        let series = madd(series, 1.0 / 24.0);
        let series = madd(series, 1.0 / 6.0);
        let series = madd(series, 0.5);
        let series = madd(madd(series, 1.0), 1.0);
        let power: f32 = f32::from_bits(((n + 127) as u32) << 23);
        let value: f32 = power * series;
        if x < Ops::EXP_MIN {
            0.0
        } else if x > Ops::EXP_MAX {
            f32::INFINITY
        } else {
            value
        }
    }

    /// `1 / (1 + e^-x)`, through [`Ops::exp`]: in a loop over values, several at a time.
    #[inline(always)]
    pub fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + Ops::exp(-x))
    }

    #[inline(always)]
    pub fn silu(x: f32) -> f32 {
        x * Ops::sigmoid(x)
    }

    /// `f(x)` for an [`Activation`].
    pub fn activate(x: f32, f: Activation) -> f32 {
        match f {
            Activation::Identity => x,
            Activation::SiLU => Ops::silu(x),
            Activation::Sigmoid => Ops::sigmoid(x),
        }
    }

    /// `sign(x) * sqrt(max(|x|, 1e-6))`, with `sign(0) = 0`.
    pub fn signed_sqrt(x: f32) -> f32 {
        if x == 0.0 { 0.0 } else { x.signum() * x.abs().max(1e-6).sqrt() }
    }

    /// `ln(1 + e^x)`, without overflow for large `x` (the same cut-off as PyTorch).
    pub fn softplus(x: f32) -> f32 {
        if x > 20.0 { x } else { x.exp().ln_1p() }
    }

    /// `gate = silu(gate) * up`, the gated unit of a SwiGLU feed-forward block.
    pub fn swiglu(gate: &mut [f32], up: &[f32]) {
        for (g, u) in gate.iter_mut().zip(up) {
            *g = Ops::silu(*g) * u;
        }
    }

    /// [`Ops::swiglu`] with DeepSeek V4's limit: `silu(min(gate, limit)) * clamp(up, -limit, limit)`.
    pub fn swiglu_limited(gate: &mut [f32], up: &[f32], limit: f32) {
        for (g, u) in gate.iter_mut().zip(up) {
            // (`min` would hide a NaN.)
            let gate: f32 = if *g > limit { limit } else { *g };
            *g = Ops::silu(gate) * u.clamp(-limit, limit);
        }
    }

    /// Softmax in place; returns nothing for an empty slice.
    pub fn softmax(x: &mut [f32]) {
        let max: f32 = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum: f32 = 0.0;
        for v in x.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in x.iter_mut() {
            *v /= sum;
        }
    }

    /// `y += a * x`.
    pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
        for (o, v) in y.iter_mut().zip(x) {
            *o += a * v;
        }
    }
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

#[cfg(test)]
mod tests {
    use super::SpinBarrier;

    #[test]
    fn expert_workers_partition_rows_and_balance_cost() {
        let rows = [13, 2, 0, 17, 3];
        let costs = [1, 20, 1, 7, 100];
        let total: usize = rows.iter().zip(costs).map(|(n, c)| n * c).sum();
        for workers in 1..=17 {
            let mut seen: Vec<Vec<bool>> = rows.iter().map(|n| vec![false; *n]).collect();
            for worker in 0..workers {
                let mut cost: usize = 0;
                for (j, r) in SpinBarrier::share(&rows, &costs, worker, workers) {
                    assert!(!seen[j][r], "row {j}:{r} assigned twice");
                    seen[j][r] = true;
                    cost += costs[j];
                }
                assert!(cost <= total.div_ceil(workers) + costs.iter().max().unwrap());
            }
            assert!(seen.iter().flatten().all(|seen| *seen));
        }
    }

    #[test]
    fn worker_boundaries_near_the_address_limit_still_cover_each_row_once() {
        let rows = [1, 1, 1, 1];
        let costs = [usize::MAX / 4; 4];
        let got: Vec<_> = (0..11).flat_map(|i| SpinBarrier::share(&rows, &costs, i, 11)).collect();
        assert_eq!(got, [(0, 0), (1, 0), (2, 0), (3, 0)]);
    }

    #[test]
    #[should_panic(expected = "valid total expert work")]
    fn worker_assignments_reject_an_impossible_cost_before_any_writes() {
        let _ = SpinBarrier::share(&[2, 1], &[usize::MAX / 2, 2], 0, 2);
    }

    #[test]
    fn abort_releases_waiting_workers() {
        let barrier = SpinBarrier::new(3);
        std::thread::scope(|scope| {
            let first = scope.spawn(|| barrier.wait());
            let second = scope.spawn(|| barrier.wait());
            barrier.abort();
            assert!(!first.join().unwrap());
            assert!(!second.join().unwrap());
        });
    }
}
