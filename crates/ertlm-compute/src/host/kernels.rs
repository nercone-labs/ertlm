#[cfg(target_arch = "x86_64")]
pub(crate) mod prefill;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ertlm_quant::{CPUFeatures, Dot, GGMLType, IntegerDot, Q8Activations, Q8Vector, Q16Vector, UnpackedRow};
use rayon::prelude::*;

use crate::error::ComputeError;
use crate::host::ops::Ops;
use crate::matrix::Matrix;

/// Matrix products on the CPU, spread over a thread pool of a chosen size.
///
/// A product over several tokens decodes each weight row once and uses it for
/// every token, so the cost of decoding quantized weights does not grow with
/// the number of tokens.
pub struct HostKernels {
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

/// One expert of [`HostKernels::swiglu_experts`]: its matrices, and `n`
/// input vectors of `gate.columns` values.
pub struct SwiGLUJob<'a> {
    pub gate: &'a Matrix,
    pub up: &'a Matrix,
    pub down: &'a Matrix,
    pub x: &'a [f32],
    pub n: usize,
}

impl HostKernels {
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
    /// [`HostKernels::physical_cores`]). Products of weight
    /// types that have an integer form use activations quantized to 8 bits;
    /// see [`HostKernels::exact`].
    ///
    /// Panics if the workers cannot be started; see [`HostKernels::build`].
    pub fn new(threads: usize) -> HostKernels {
        HostKernels::build(threads).expect("a thread pool can be built")
    }

    /// As [`HostKernels::new`], with the failure to start the workers (more
    /// threads than the system allows, say) as an error.
    pub fn build(threads: usize) -> Result<HostKernels, ComputeError> {
        let threads: usize = if threads == 0 { HostKernels::physical_cores() } else { threads };
        let pool: rayon::ThreadPool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("ertlm-cpu-{i}"))
            .build()
            .map_err(|e| ComputeError::Device(format!("{threads} CPU threads cannot be started: {e}")))?;
        let features: CPUFeatures = CPUFeatures::detect();
        Ok(HostKernels {
            pool,
            dot: Dot::new(features),
            integer: IntegerDot::new(features),
            exact: false,
            q16: false,
            serial_work: HostKernels::SERIAL_WORK,
        })
    }

    /// With `exact`, every product uses f32 activations: slower, and closer
    /// to the model's own arithmetic.
    pub fn exact(mut self, exact: bool) -> HostKernels {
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
    /// calling thread (see [`HostKernels::SERIAL_WORK`]; 0 sends every
    /// product to the workers). The results are the same either way.
    pub fn serial_work(mut self, work: usize) -> HostKernels {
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
    pub fn compact_threads() -> usize {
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
    pub fn compact_threads() -> usize {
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
    /// Run `f` on each item on the workers, for a thread that is none of them.
    /// `f` must not wait for other work of theirs.
    ///
    /// A parallel iterator's workers wait for each other, and one that waits
    /// takes other work meanwhile. If that is a pass of a model that waits for
    /// these very items, neither ever ends: the pass runs on top of the wait it
    /// needs to be over. Here only the calling thread waits.
    pub fn apart<T: Send>(&self, items: impl IntoIterator<Item = T>, f: impl Fn(T) + Sync) {
        let f = &f;
        self.pool.in_place_scope(|scope| {
            for item in items {
                scope.spawn(move |_| f(item));
            }
        });
    }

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

    /// `out[t] = m · input[t]`, as [`HostKernels::matmul`] with a prepared input.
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
                    *value = HostKernels::row_dot(integer, m, c * chunk + k, &vector, w);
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
    /// [`HostKernels::matmul`] would compute each product, but in one call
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
                        HostKernels::row_dots(integer, job.gate, r, input, &mut unpacked, g);
                        HostKernels::row_dots(integer, job.up, r, input, &mut unpacked, u);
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
                        HostKernels::row_dots(integer, job.down, r, middle, &mut unpacked, &mut values[..job.n]);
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

    /// One job of [`HostKernels::swiglu_experts`], with the products as
    /// [`HostKernels::matmul`] computes them.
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
