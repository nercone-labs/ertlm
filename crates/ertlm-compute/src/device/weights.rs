//! Weight matrices: where each lies, how the device stores it, and products
//! of those that did not fit.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ertlm_device::{
    Device, DeviceBuffer, DeviceEvent, MemoryStatus, PinnedBuffer, PinnedSource, Product, Registration, SharedBuffer,
};
use ertlm_quant::GGMLType;
use rayon::prelude::*;

use super::{DeviceBackend, DeviceTensor};
use crate::error::ComputeError;
use crate::host::kernels::HostKernels;
use crate::host::values::HostValues;
use crate::matrix::Matrix;

/// A weight matrix in the memory the device reads, or left to the host
/// because the device has no room for it.
pub enum DeviceWeight {
    Device(DeviceMatrix),
    Host(HostMatrix),
}

/// A matrix the device does not hold: the host computes its products for a
/// few tokens, and for more (see [`super::DeviceOptions::copy_tokens`]) it is
/// copied to the device for the call, which takes the bus a fraction of the
/// time the host takes to compute them.
pub struct HostMatrix {
    /// How the device gets it (`None`: it cannot, and the host computes it).
    /// Before `matrix`, which holds the model file's mapping: fields drop in
    /// order, and the memory is unpinned before the mapping can go.
    copy: Option<HostCopy>,
    matrix: Matrix,
    /// The rows before those of `matrix`, if the device holds them (see
    /// [`super::dense`]).
    front: Option<DeviceMatrix>,
}

/// The source of a [`HostMatrix`]'s copies to the device.
enum HostCopy {
    /// Its bytes in the model file, through staging memory.
    Staged,
    /// Its bytes in the model file, pinned there.
    File(Arc<Registration>, #[expect(dead_code, reason = "held for its drop")] PinnedShare),
    /// Its compacted form in pinned memory (see [`DeviceBackend::compacts`]).
    Compacted(PinnedBuffer, #[expect(dead_code, reason = "held for its drop")] PinnedShare),
}

/// Bytes counted in a shared total of pinned memory while held.
pub(super) struct PinnedShare {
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
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Placement {
    pub offset: usize,
    pub element_type: u32,
    pub rows: usize,
    pub columns: usize,
    pub row_bytes: usize,
}

impl Placement {
    pub fn bytes(&self) -> usize {
        self.rows * self.row_bytes
    }

    /// Whether its rows are whole blocks without gaps between them, as the
    /// kernels of experts read them.
    pub fn is_dense(&self) -> bool {
        Device::type_layout(self.element_type)
            .is_ok_and(|(elements, bytes)| self.row_bytes == self.columns / elements * bytes)
    }
}

/// A matrix in memory of the device.
#[derive(Clone, Copy)]
pub(super) struct MatrixRef<'a> {
    pub buffer: &'a DeviceBuffer,
    pub place: Placement,
}

/// A weight matrix with memory of its own on the device.
pub struct DeviceMatrix {
    buffer: SharedBuffer,
    place: Placement,
}

impl DeviceMatrix {
    pub(super) fn view(&self) -> MatrixRef<'_> {
        MatrixRef { buffer: &self.buffer, place: self.place }
    }
}

impl DeviceWeight {
    /// Rows and columns, wherever the rows are.
    pub(super) fn shape(&self) -> (usize, usize) {
        match self {
            DeviceWeight::Device(d) => (d.place.rows, d.place.columns),
            DeviceWeight::Host(h) => {
                (h.matrix.rows + h.front.as_ref().map_or(0, |front| front.place.rows), h.matrix.columns)
            }
        }
    }
}

impl DeviceBackend {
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
    pub(super) fn compacts(&self, m: &Matrix) -> bool {
        self.options.compact_weights
            && !self.is_unified()
            && !m.preserve_type
            && matches!(m.element_type, GGMLType::BF16 | GGMLType::F16)
            && m.columns.is_multiple_of(GGMLType::Q8_0.layout().elements)
            && m.bytes().len() > self.options.keep_bytes
    }

    /// `m` as the device stores it, `offset` bytes into some buffer.
    pub(super) fn place(&self, m: &Matrix, offset: usize) -> Placement {
        let (element_type, row_bytes) = if self.compacts(m) {
            let layout = GGMLType::Q8_0.layout();
            (GGMLType::Q8_0, m.columns / layout.elements * layout.bytes)
        } else {
            (m.element_type, m.row_bytes)
        };
        Placement { offset, element_type: element_type.id(), rows: m.rows, columns: m.columns, row_bytes }
    }

    /// Bytes `m` takes on the device.
    pub(super) fn device_bytes(&self, m: &Matrix) -> usize {
        self.place(m, 0).bytes()
    }

    /// Store `rows` of `m` in `out` as Q8_0, each worker with one decoded
    /// row at a time (`kernels`: in parallel).
    pub(super) fn compact_rows(m: &Matrix, rows: Range<usize>, out: &mut [u8], kernels: Option<&HostKernels>) {
        let Some(row_bytes) = out.len().checked_div(rows.len()) else { return };
        let quantize = |row: &mut Vec<f32>, (r, out): (usize, &mut [u8])| {
            m.decode_row(rows.start + r, row);
            GGMLType::Q8_0.quantize(row, out).expect("whole blocks checked by compacts");
        };
        match kernels {
            Some(kernels) => kernels.install(|| {
                out.par_chunks_mut(row_bytes).enumerate().for_each_init(|| vec![0.0; m.columns], quantize);
            }),
            None => {
                let mut row = vec![0.0; m.columns];
                out.chunks_mut(row_bytes).enumerate().for_each(|item| quantize(&mut row, item));
            }
        }
    }

    /// Write `m`, as [`DeviceBackend::place`] says, to its place in `buffer`.
    pub(super) fn write_matrix(
        &self,
        buffer: &DeviceBuffer,
        place: &Placement,
        m: &Matrix,
    ) -> Result<(), ComputeError> {
        if !self.compacts(m) {
            return Ok(buffer.write_bytes_at(place.offset, m.bytes())?);
        }
        let mut data = vec![0; place.bytes()];
        DeviceBackend::compact_rows(m, 0..m.rows, &mut data, Some(self.host.kernels()));
        Ok(buffer.write_bytes_at(place.offset, &data)?)
    }

    /// `m` in memory the device reads: its place in the model file where that
    /// can be read, else a copy; `None` when that takes more than `room` bytes.
    pub(super) fn device_matrix(&self, m: &Matrix, room: usize) -> Result<Option<DeviceMatrix>, ComputeError> {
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
    pub(super) fn in_place(&self, data: &[u8], m: &Matrix, room: usize) -> Result<Option<SharedBuffer>, ComputeError> {
        if data.len() > room || !(data.as_ptr() as usize).is_multiple_of(DeviceBackend::IN_PLACE_ALIGNMENT) {
            return Ok(None);
        }
        // (Drivers that cannot use a file's memory get a copy.)
        let Ok(registration) = self.register(data, m) else { return Ok(None) };
        Ok(registration.buffer(data)?)
    }

    /// Let the device use `data`, which lies in the mapping of `m`.
    pub(super) fn register(&self, data: &[u8], m: &Matrix) -> Result<Arc<Registration>, ComputeError> {
        let (map, _) = m.mapped_range();
        let inside = map.as_ptr_range().contains(&data.as_ptr()) && data.as_ptr_range().end <= map.as_ptr_range().end;
        if !inside {
            return Err(ComputeError::Invalid(format!("memory outside of the file of {}", m.name)));
        }
        // SAFETY: the data lies in the model file's mapping, which the
        // registration keeps mapped and nothing writes to.
        Ok(unsafe { self.device.register(data, Some(m.owner())) }?)
    }

    /// Whether to pin `bytes` more of the host's memory: as configured, or,
    /// by default, when at least [`DeviceBackend::UNPINNED_RAM`] and a quarter
    /// of the RAM stay unpinned. Never by default where the RAM's size is not
    /// known, nor on Apple's systems, whose GPUs read the RAM in place.
    pub(super) fn pins(&self, bytes: usize) -> bool {
        self.options.pin_experts.unwrap_or_else(|| {
            let bytes = self.pinned.load(Ordering::Relaxed).saturating_add(bytes);
            let total = MemoryStatus::of_host().and_then(|status| usize::try_from(status.total).ok());
            cfg!(not(target_vendor = "apple"))
                && total.is_some_and(|total| total.saturating_sub(bytes) >= DeviceBackend::UNPINNED_RAM.max(total / 4))
        })
    }

    /// `m` left to the host, behind the rows of `front`. Its memory is pinned
    /// for copies to the device when that is allowed (pages that another
    /// registration pinned already count again: the total errs towards
    /// pinning less).
    pub(super) fn host_matrix(&self, m: Matrix, front: Option<DeviceMatrix>) -> HostMatrix {
        HostMatrix { copy: self.host_copy(&m), matrix: m, front }
    }

    fn host_copy(&self, m: &Matrix) -> Option<HostCopy> {
        if !Device::supports_type(m.element_type.id()) {
            return None;
        }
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
            DeviceBackend::compact_rows(m, 0..m.rows, memory, Some(self.host.kernels()));
            return Some(HostCopy::Compacted(buffer, share()));
        }
        let pinned = if self.pins(bytes) { self.register(m.bytes(), m).ok() } else { None };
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
        self.device.copy_pinned_batch(&buffer, &[(source, 0)], Some(&after))?.wait_on_device()?;
        Ok(Some(DeviceMatrix { buffer: buffer.into(), place }))
    }

    /// The products of some rows of a matrix: values `first ..` of output
    /// rows of `rows` values.
    fn device_rows(
        &self,
        d: &DeviceMatrix,
        x: &DeviceTensor,
        n: usize,
        first: usize,
        rows: usize,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        let place = &d.place;
        let product = Product { out_at: first, out_row: rows, ..Product::new(&d.buffer, place.rows, &mut out.buffer) };
        Ok(self.device.products(place.element_type, &mut [product], place.columns, place.row_bytes, &x.buffer, n)?)
    }

    /// See [`crate::Backend::matmuls`].
    pub(super) fn multiply(
        &self,
        x: &DeviceTensor,
        n: usize,
        products: &mut [(&DeviceWeight, &mut DeviceTensor)],
    ) -> Result<(), ComputeError> {
        for (w, out) in products.iter() {
            let (rows, columns) = w.shape();
            DeviceBackend::check(
                n > 0 && n.checked_mul(columns) == Some(x.len) && n.checked_mul(rows) == Some(out.len),
                "matrix product sizes",
            )?;
        }
        // The rows the host computes need the input read back, which waits
        // for the work queued before: first of all, so that the device's
        // products run beside the host's.
        let copies = |h: &HostMatrix| n >= self.options.copy_tokens && h.copy.is_some();
        let on_host = |w: &DeviceWeight| matches!(w, DeviceWeight::Host(h) if !copies(h));
        let mut input: Option<Vec<f32>> =
            if products.iter().any(|(w, _)| on_host(w)) { Some(x.buffer.download_f32(x.len)?) } else { None };
        // Products of one element type and row size prepare their input once.
        type ProductKey = (u32, usize, usize);
        let mut groups: Vec<(ProductKey, Vec<Product<'_>>)> = Vec::new();
        let mut hosts: Vec<(&HostMatrix, &mut DeviceTensor, usize)> = Vec::new();
        for (w, out) in products.iter_mut() {
            match w {
                DeviceWeight::Device(d) => {
                    let key: ProductKey = (d.place.element_type, d.place.columns, d.place.row_bytes);
                    let product = Product::new(&d.buffer, d.place.rows, &mut out.buffer);
                    match groups.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, members)) => members.push(product),
                        None => groups.push((key, vec![product])),
                    }
                }
                DeviceWeight::Host(h) => {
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
            let values: &[f32] = match &mut input {
                Some(values) => values,
                input => input.insert(x.buffer.download_f32(x.len)?),
            };
            let mut y = HostValues::zeros(n * m.rows)?;
            self.device.start()?;
            self.host.kernels().matmul(m, values, n, &mut y);
            if m.rows == rows {
                out.buffer.write_f32_at(0, &y)?;
            } else {
                let part = self.device.upload_f32(&y)?;
                self.device.copy_columns((&part, m.rows, 0), (&mut out.buffer, rows, first), n, m.rows)?;
            }
        }
        Ok(())
    }

    /// The product of a matrix anywhere on the device.
    pub(super) fn matrix_product(
        &self,
        w: &MatrixRef<'_>,
        x: &DeviceTensor,
        n: usize,
        out: &mut DeviceTensor,
    ) -> Result<(), ComputeError> {
        let Placement { offset, element_type, rows, columns, row_bytes } = w.place;
        Ok(self.device.matmul_at(
            element_type,
            w.buffer,
            offset,
            rows,
            columns,
            row_bytes,
            &x.buffer,
            n,
            &mut out.buffer,
        )?)
    }
}
