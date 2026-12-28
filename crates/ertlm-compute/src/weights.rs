//! Weight matrices: where each lies, how the device stores it, and products
//! of those that did not fit.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ertlm_device::{
    Device, DeviceBuffer, DeviceEvent, MemoryStatus, PinnedBuffer, PinnedSource, Product, Registration, SharedBuffer,
};
use ertlm_quant::GGMLType;

use crate::backend::{Backend, Tensor};
use crate::error::ComputeError;
use crate::matrix::Matrix;

/// A weight matrix in the memory the device reads, or left to the host
/// because the device has no room for it.
pub enum Weight {
    Device(DeviceMatrix),
    Host(Box<HostMatrix>),
}

/// A matrix the device does not hold: the processor computes its products for a
/// few tokens, and for more (see [`crate::DeviceOptions::copy_tokens`]) it is
/// copied to the device for the call, which takes the bus a fraction of the
/// time the host takes to compute them.
pub struct HostMatrix {
    /// How the device gets it (`None`: only the processor computes with it).
    /// Before `matrix`, which holds the model file's mapping: fields drop in
    /// order, and the memory is unpinned before the mapping can go.
    copy: Option<HostCopy>,
    /// It, where the processor reads it.
    memory: SharedBuffer,
    matrix: Matrix,
    /// The rows before those of `matrix`, if the device holds them (see
    /// [`crate::dense`]).
    front: Option<DeviceMatrix>,
}

/// The source of a [`HostMatrix`]'s copies to the device.
enum HostCopy {
    /// Its bytes in the model file, through staging memory.
    Staged,
    /// Its bytes in the model file, pinned there.
    File(Arc<Registration>, #[expect(dead_code, reason = "held for its drop")] PinnedShare),
    /// Its compacted form in pinned memory (see [`Backend::compacts`]).
    Compacted(PinnedBuffer, #[expect(dead_code, reason = "held for its drop")] PinnedShare),
}

/// Bytes counted in a shared total of pinned memory while held.
pub(crate) struct PinnedShare {
    total: Arc<AtomicUsize>,
    bytes: usize,
}

impl PinnedShare {
    pub fn new(total: &Arc<AtomicUsize>, bytes: usize) -> PinnedShare {
        total.fetch_add(bytes, Ordering::Relaxed);
        PinnedShare { total: Arc::clone(total), bytes }
    }
}

impl Drop for PinnedShare {
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Where a matrix starts in a buffer of the device, and how it is stored there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placement {
    pub offset: usize,
    pub element_type: GGMLType,
    pub rows: usize,
    pub columns: usize,
    pub row_bytes: usize,
}

impl Placement {
    /// `m` as it is in the model file.
    pub fn of_file(m: &Matrix, offset: usize) -> Placement {
        let Matrix { element_type, rows, columns, row_bytes, .. } = *m;
        Placement { offset, element_type, rows, columns, row_bytes }
    }

    pub fn bytes(&self) -> usize {
        self.rows * self.row_bytes
    }

    /// Whether its rows are whole blocks without gaps between them, as the
    /// kernels of experts read them.
    pub fn is_dense(&self) -> bool {
        self.element_type.row_bytes(self.columns as u64) == Some(self.row_bytes as u64)
    }
}

/// A matrix in memory of the device.
#[derive(Clone, Copy)]
pub(crate) struct MatrixRef<'a> {
    pub buffer: &'a DeviceBuffer,
    pub place: Placement,
}

impl MatrixRef<'_> {
    /// The product with the `n` rows of `x`, on the device that has them.
    pub fn product(&self, x: &DeviceBuffer, n: usize, out: &mut DeviceBuffer) -> Result<(), ComputeError> {
        let Placement { offset, element_type, rows, columns, row_bytes } = self.place;
        Ok(x.device().matmul_at(element_type, self.buffer, offset, rows, columns, row_bytes, x, n, out)?)
    }
}

/// A weight matrix with memory of its own on the device.
pub struct DeviceMatrix {
    buffer: SharedBuffer,
    place: Placement,
}

impl DeviceMatrix {
    pub(crate) fn view(&self) -> MatrixRef<'_> {
        MatrixRef { buffer: &self.buffer, place: self.place }
    }
}

impl Weight {
    /// Rows and columns, wherever the rows are.
    pub(crate) fn shape(&self) -> (usize, usize) {
        match self {
            Weight::Device(d) => (d.place.rows, d.place.columns),
            Weight::Host(h) => (h.matrix.rows + h.front.as_ref().map_or(0, |front| front.place.rows), h.matrix.columns),
        }
    }
}

impl Backend {
    /// What every address of a matrix read in place must be a multiple of,
    /// for the kernels' loads of whole words and floats.
    const IN_PLACE_ALIGNMENT: usize = 16;

    /// RAM left unpinned at least when memory is pinned by default.
    const UNPINNED_RAM: usize = 16 << 30;

    /// Whether the device reads the model file in place, in the host's memory.
    pub fn is_unified(&self) -> bool {
        self.options.in_place && self.device.info().unified_memory
    }

    /// Whether `m` is stored as Q8_0 on the device (never where the file is
    /// read in place).
    pub(crate) fn compacts(&self, m: &Matrix) -> bool {
        self.options.compact_weights
            && !self.is_unified()
            && !m.preserve_type
            && matches!(m.element_type, GGMLType::BF16 | GGMLType::F16)
            && m.columns.is_multiple_of(GGMLType::Q8_0.layout().elements)
            && m.bytes().len() > self.options.keep_bytes
    }

    /// `m` as the device stores it, `offset` bytes into some buffer.
    pub(crate) fn place(&self, m: &Matrix, offset: usize) -> Placement {
        let (element_type, row_bytes) = if self.compacts(m) {
            let layout = GGMLType::Q8_0.layout();
            (GGMLType::Q8_0, m.columns / layout.elements * layout.bytes)
        } else {
            return Placement::of_file(m, offset);
        };
        Placement { offset, element_type, rows: m.rows, columns: m.columns, row_bytes }
    }

    /// Bytes `m` takes on the device.
    pub(crate) fn device_bytes(&self, m: &Matrix) -> usize {
        self.place(m, 0).bytes()
    }

    /// Store `rows` of `m` in `out` as Q8_0.
    pub(crate) fn compact_rows(m: &Matrix, rows: Range<usize>, out: &mut [u8]) {
        let Some(row_bytes) = out.len().checked_div(rows.len()) else { return };
        let mut values = vec![0.0; m.columns];
        for (row, out) in rows.zip(out.chunks_mut(row_bytes)) {
            m.decode_row(row, &mut values);
            GGMLType::Q8_0.quantize(&values, out).expect("whole blocks checked by compacts");
        }
    }

    /// [`Backend::compact_rows`] of whole matrices, each into its memory.
    pub(crate) fn compact_all<'a>(&self, matrices: impl Iterator<Item = (&'a Matrix, &'a mut [u8])>) {
        /// Rows that a thread takes at once.
        const ROWS: usize = 64;
        let parts: Vec<(&Matrix, Range<usize>, &mut [u8])> = matrices
            .flat_map(|(m, out)| {
                let row_bytes = out.len() / m.rows;
                out.chunks_mut(ROWS * row_bytes).enumerate().map(move |(i, out)| {
                    let first = i * ROWS;
                    (m, first..first + out.len() / row_bytes, out)
                })
            })
            .collect();
        self.workers.each(parts, |(m, rows, out)| Backend::compact_rows(m, rows, out));
    }

    /// Write `m`, as [`Backend::place`] says, to its place in `buffer`.
    pub(crate) fn write_matrix(
        &self,
        buffer: &DeviceBuffer,
        place: &Placement,
        m: &Matrix,
    ) -> Result<(), ComputeError> {
        if !self.compacts(m) {
            return Ok(buffer.write_bytes_at(place.offset, m.bytes())?);
        }
        let mut data = vec![0; place.bytes()];
        self.compact_all(std::iter::once((m, data.as_mut_slice())));
        Ok(buffer.write_bytes_at(place.offset, &data)?)
    }

    /// `m` in memory the device reads: its place in the model file where that
    /// can be read, else a copy; `None` when that takes more than `room` bytes.
    pub(crate) fn device_matrix(&self, m: &Matrix, room: usize) -> Result<Option<DeviceMatrix>, ComputeError> {
        let place = self.place(m, 0);
        if self.is_unified()
            && let Some(buffer) = self.in_place(m.bytes(), m, room)?
        {
            return Ok(Some(DeviceMatrix { buffer, place }));
        }
        if place.bytes() > room.max(self.device.persistent_tail()) {
            return Ok(None);
        }
        let Some(buffer) = self.device.alloc_persistent(place.bytes(), room)? else { return Ok(None) };
        self.write_matrix(&buffer, &place, m)?;
        Ok(Some(DeviceMatrix { buffer: buffer.into(), place }))
    }

    /// `data`, which lies in the mapping of `m`, for the device to read in place.
    pub(crate) fn in_place(&self, data: &[u8], m: &Matrix, room: usize) -> Result<Option<SharedBuffer>, ComputeError> {
        // (The processor needs neither room nor aligned addresses.)
        let fits = data.len() <= room && (data.as_ptr() as usize).is_multiple_of(Backend::IN_PLACE_ALIGNMENT);
        if !fits && !self.device.is_processor() {
            return Ok(None);
        }
        // (Drivers that cannot use a file's memory get a copy.)
        let Ok(registration) = Backend::register(&self.device, data, m) else { return Ok(None) };
        Ok(registration.buffer(data)?)
    }

    /// `data`, which lies in the mapping of `m`, for the processor to read.
    pub(crate) fn for_processor(&self, data: &[u8], m: &Matrix) -> Result<SharedBuffer, ComputeError> {
        let processor = self.processor()?;
        match Backend::register(processor, data, m)?.buffer(data)? {
            Some(memory) => Ok(memory),
            None => Ok(processor.upload(data)?.into()),
        }
    }

    /// Let a device use `data`, which lies in the mapping of `m`.
    pub(crate) fn register(device: &Arc<Device>, data: &[u8], m: &Matrix) -> Result<Arc<Registration>, ComputeError> {
        let (map, _) = m.mapped_range();
        let inside = map.as_ptr_range().contains(&data.as_ptr()) && data.as_ptr_range().end <= map.as_ptr_range().end;
        if !inside {
            return Err(ComputeError::Invalid(format!("memory outside of the file of {}", m.name)));
        }
        // SAFETY: the data lies in the model file's mapping, which the
        // registration keeps mapped and nothing writes to.
        Ok(unsafe { device.register(data, Some(m.owner())) }?)
    }

    /// Whether to pin `bytes` more of the host's memory: as configured, or,
    /// by default, when at least [`Backend::UNPINNED_RAM`] and a quarter
    /// of the RAM stay unpinned. Never by default where the RAM's size is not
    /// known, nor on Apple's systems, whose GPUs read the RAM in place.
    pub(crate) fn pins(&self, bytes: usize) -> bool {
        self.options.pin_experts.unwrap_or_else(|| {
            let bytes = self.pinned.load(Ordering::Relaxed).saturating_add(bytes);
            let total = MemoryStatus::of_host().and_then(|status| usize::try_from(status.total).ok());
            cfg!(not(target_vendor = "apple"))
                && total.is_some_and(|total| total.saturating_sub(bytes) >= Backend::UNPINNED_RAM.max(total / 4))
        })
    }

    /// `m` left to the processor, behind the rows of `front`. Its memory is pinned
    /// for copies to the device when that is allowed (pages that another
    /// registration pinned already count again: the total errs towards
    /// pinning less).
    pub(crate) fn host_matrix(&self, m: Matrix, front: Option<DeviceMatrix>) -> Result<HostMatrix, ComputeError> {
        let memory = self.for_processor(m.bytes(), &m)?;
        Ok(HostMatrix { copy: self.host_copy(&m), memory, matrix: m, front })
    }

    fn host_copy(&self, m: &Matrix) -> Option<HostCopy> {
        let bytes = self.device_bytes(m);
        let share = || PinnedShare::new(&self.pinned, bytes);
        if self.compacts(m) {
            // (Compacting it for each copy would take longer than its product.)
            if !self.pins(bytes) {
                return None;
            }
            let mut buffer = self.device.pinned(bytes).ok()?;
            // SAFETY: nothing was copied from the new buffer yet.
            let memory = unsafe { buffer.as_mut_slice() }.ok()?;
            self.compact_all(std::iter::once((m, memory)));
            return Some(HostCopy::Compacted(buffer, share()));
        }
        let pinned = if self.pins(bytes) { Backend::register(&self.device, m.bytes(), m).ok() } else { None };
        Some(pinned.map_or(HostCopy::Staged, |registration| HostCopy::File(registration, share())))
    }

    /// A matrix left to the host, copied to the device for a call; `None`
    /// when the device has no memory for it. The copy waits for the work
    /// queued before it (its buffer may be memory that work frees), and work
    /// queued after waits for the copy.
    fn copied_matrix(&self, m: &Matrix, copy: &HostCopy) -> Result<Option<DeviceMatrix>, ComputeError> {
        let place = self.place(m, 0);
        let buffer = match self.device.alloc(place.bytes()) {
            Ok(buffer) => buffer,
            Err(error) if error.is_out_of_memory() => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let source = match copy {
            HostCopy::Staged => {
                buffer.write_bytes_at(0, m.bytes())?;
                return Ok(Some(DeviceMatrix { buffer: buffer.into(), place }));
            }
            HostCopy::File(registration, _) => PinnedSource::Registered(registration, m.bytes()),
            HostCopy::Compacted(pinned, _) => PinnedSource::Buffer(pinned, 0, place.bytes()),
        };
        let after: DeviceEvent = self.device.event()?;
        let copy = self.device.copy_pinned_batch(&buffer, &[(source, 0)], Some(&after))?;
        buffer.wait_for_copy(&copy)?;
        Ok(Some(DeviceMatrix { buffer: buffer.into(), place }))
    }

    /// The products of some rows of a matrix: values `first ..` of output
    /// rows of `rows` values.
    fn device_rows(
        &self,
        d: &DeviceMatrix,
        x: &Tensor,
        n: usize,
        first: usize,
        rows: usize,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        let place = &d.place;
        let product = Product { out_at: first, out_row: rows, ..Product::new(&d.buffer, place.rows, &mut out.buffer) };
        Ok(self.device.products(place.element_type, &mut [product], place.columns, place.row_bytes, &x.buffer, n)?)
    }

    /// See [`Backend::matmuls`].
    pub(crate) fn multiply(
        &self,
        x: &Tensor,
        n: usize,
        products: &mut [(&Weight, &mut Tensor)],
    ) -> Result<(), ComputeError> {
        for (w, out) in products.iter() {
            let (rows, columns) = w.shape();
            Backend::check(
                n > 0 && n.checked_mul(columns) == Some(x.len) && n.checked_mul(rows) == Some(out.len),
                "matrix product sizes",
            )?;
        }
        // The rows the processor computes need the input read back, which waits
        // for the work queued before: first of all, so that the device's
        // products run beside the processor's.
        let copies = |h: &HostMatrix| n >= self.options.copy_tokens && h.copy.is_some() && !self.device.is_processor();
        let on_host = |w: &Weight| matches!(w, Weight::Host(h) if !copies(h));
        let mut input = if products.iter().any(|(w, _)| on_host(w)) { Some(self.to_processor(x)?) } else { None };
        // Products of one element type and row size prepare their input once.
        type ProductKey = (GGMLType, usize, usize);
        let mut groups: Vec<(ProductKey, Vec<Product<'_>>)> = Vec::new();
        let mut hosts: Vec<(&HostMatrix, &mut Tensor, usize)> = Vec::new();
        for (w, out) in products.iter_mut() {
            match w {
                Weight::Device(d) => {
                    let key: ProductKey = (d.place.element_type, d.place.columns, d.place.row_bytes);
                    let product = Product::new(&d.buffer, d.place.rows, &mut out.buffer);
                    match groups.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, members)) => members.push(product),
                        None => groups.push((key, vec![product])),
                    }
                }
                Weight::Host(h) => {
                    let (rows, _) = w.shape();
                    if let Some(front) = &h.front {
                        self.device_rows(front, x, n, 0, rows, out)?;
                    }
                    // Its other rows wait until everything else is queued.
                    hosts.push((h, out, rows));
                }
            }
        }
        for ((element_type, columns, row_bytes), members) in &mut groups {
            self.device.products(*element_type, members, *columns, *row_bytes, &x.buffer, n)?;
        }
        for (h, out, rows) in hosts {
            let m = &h.matrix;
            let first: usize = rows - m.rows;
            if let Some(copy) = h.copy.as_ref().filter(|_| copies(h))
                && let Some(copied) = self.timed("matmuls:copied", || self.copied_matrix(m, copy))?
            {
                self.device_rows(&copied, x, n, first, rows, out)?;
                continue;
            }
            let input = match &mut input {
                Some(input) => input,
                input => input.insert(self.to_processor(x)?),
            };
            self.device.start()?;
            let processor = self.processor()?;
            let mut y = processor.alloc(n * m.rows * size_of::<f32>())?;
            let product = Product::new(&h.memory, m.rows, &mut y);
            processor.products(m.element_type, &mut [product], m.columns, m.row_bytes, input, n)?;
            let y = y.download_f32(n * m.rows)?;
            if m.rows == rows {
                out.buffer.write_f32_at(0, &y)?;
            } else {
                let part = self.device.upload_f32(&y)?;
                self.device.copy_columns((&part, m.rows, 0), (&mut out.buffer, rows, first), n, m.rows)?;
            }
        }
        Ok(())
    }

    /// The values of `x`, after the work queued so far, for the processor.
    fn to_processor(&self, x: &Tensor) -> Result<DeviceBuffer, ComputeError> {
        Ok(self.processor()?.upload_f32(&x.buffer.download_f32(x.len)?)?)
    }
}
