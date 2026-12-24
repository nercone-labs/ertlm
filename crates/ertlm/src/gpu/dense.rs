//! Row placement for dense decoders slightly larger than device memory.
//! A small fraction of every large product can run on the host while the
//! device reads the rest. The input and each weight row cross the bus at
//! most once per batch. Larger spills retain whole-matrix placement.

use super::{DeviceMatrix, GGMLType, GPUBackend, GPUTensor, GPUWeight, HostMatrix, Matrix};
use crate::backend::Backend;
use crate::errors::EngineError;
use ertlm_gguf::GGUFTensorInfo;
use ertlm_gpu::{DeviceBuffer, RowScales};

pub(super) const PACKED_TOKENS: usize = 16;

pub(super) struct Scales {
    buffer: DeviceBuffer,
    ready: bool,
}

impl DeviceMatrix {
    /// K-quant prompts can decode directly in the matrix-core loop.
    /// The first pass writes scales in otherwise unused weight storage.
    /// Later passes can omit the separate scan of every weight. The
    /// stream orders the scan before reads even on a different host thread.
    pub(super) fn packed(
        &self,
        backend: &GPUBackend,
        tail: Option<(&DeviceBuffer, usize)>,
        x: &GPUTensor,
        n: usize,
        out: &mut GPUTensor,
    ) -> Result<bool, EngineError> {
        if !matches!(self.element_type, 12..=14) || !backend.gpu.matrix_cores() {
            return Ok(false);
        }
        let mut scales = self.scales.lock().unwrap_or_else(|e| e.into_inner());
        if scales.is_none() {
            let rows = self
                .rows
                .checked_add(tail.map_or(0, |(_, count)| count))
                .ok_or_else(|| EngineError::Invalid("packed row count overflow".into()))?;
            if let Some(buffer) = backend.gpu.try_persistent_tail(GPUBackend::tensor_bytes(rows)?)? {
                *scales = Some(Scales { buffer, ready: false });
            }
        }
        // Without persistent space, keep the original grouped dispatch
        // for a contiguous matrix. A split product uses temporary scales.
        if scales.is_none() && tail.is_none() {
            return Ok(false);
        }
        let io =
            scales.as_mut().map(|s| if s.ready { RowScales::Read(&s.buffer) } else { RowScales::Write(&mut s.buffer) });
        let done = backend.gpu.packed_matmul(
            self.element_type,
            (&self.buffer, self.rows),
            tail,
            self.columns,
            self.row_bytes,
            &x.buffer,
            n,
            &mut out.buffer,
            io,
        )?;
        if done && let Some(s) = scales.as_mut() {
            s.ready = true;
        }
        Ok(done)
    }
}

pub(super) struct Split {
    pub(super) front: DeviceMatrix,
    // The complete mapped matrix for short batches or lack of scratch.
    pub(super) full: Matrix,
}

/// Fraction of the eligible weight bytes to leave in host memory.
#[derive(Clone, Copy, Default)]
pub(super) struct Plan {
    host: u64,
    eligible: u64,
}

impl Plan {
    fn candidate(ty: GGMLType, rows: u64, columns: u64, bytes: u64) -> bool {
        matches!(ty, GGMLType::Q4_K | GGMLType::Q5_K | GGMLType::Q6_K)
            && bytes >= (1 << 20)
            && rows >= 512
            && columns >= 512
    }

    pub(super) fn new<'a>(tensors: impl Iterator<Item = &'a GGUFTensorInfo>, room: usize) -> Self {
        let mut total = 0u64;
        let mut eligible = 0u64;
        for t in tensors {
            total = total.saturating_add(t.bytes);
            if let &[columns, rows, ref outer @ ..] = t.dimensions.as_slice()
                && outer.iter().all(|&d| d == 1)
                && Self::candidate(t.element_type, rows, columns, t.bytes)
            {
                eligible = eligible.saturating_add(t.bytes);
            }
        }
        Self::fraction(total, eligible, room as u64)
    }

    fn fraction(total: u64, eligible: u64, room: u64) -> Self {
        let spill = total.saturating_sub(room);
        // If only a few matrices do not fit, a readback on every layer
        // would cost more than the CPU work saved. For large spills the
        // CPU cannot keep up. Allow some headroom for page rounding and
        // allocation tails, capped so the split stays below one fifth.
        if eligible == 0 || spill <= eligible / 50 || spill > eligible / 5 {
            return Self::default();
        }
        let slack = (eligible / 80).min(192 << 20);
        Self { host: spill.saturating_add(slack).min(eligible / 5), eligible }
    }

    fn first(self, rows: usize) -> usize {
        if self.host == 0 {
            return rows;
        }
        let on_host = (self.host as u128 * rows as u128).div_ceil(self.eligible as u128) as usize;
        // All but the final group use whole matrix-core tiles.
        (rows - on_host) / 128 * 128
    }

    // Only the dense loader may change the device layout. Expert slots,
    // copy rings and CPU pages all keep their original GGUF strides.
    fn tiled(backend: &GPUBackend, m: &Matrix) -> Result<Option<GPUWeight>, EngineError> {
        use rayon::prelude::*;
        const SCRATCH: usize = 32 << 20;
        if m.element_type != GGMLType::Q8_0
            || !(256..=SCRATCH / 17).contains(&m.columns)
            || !m.columns.is_multiple_of(256)
            || m.rows == 0
            || !m.rows.is_multiple_of(64)
            || m.row_bytes != m.columns / 32 * 34
            || !backend.gpu.matrix_cores()
        {
            return Ok(None);
        }
        let raw = m.bytes();
        let room = backend.room()?;
        if raw.len() > room.max(backend.gpu.persistent_tail()) {
            return Ok(None);
        }
        // Each tile is sixteen Q8_0 rows. Round the staging size down
        // to whole tiles, even for a multi-gigabyte vocabulary matrix.
        let width = 17 * m.columns;
        let size = (SCRATCH / width * width).min(raw.len());
        let mut tile = Vec::new();
        if tile.try_reserve_exact(size).is_err() {
            return Ok(None);
        }
        let Some(buffer) = backend.gpu.try_weight(raw.len(), room)? else { return Ok(None) };
        tile.resize(size, 0u8);
        let mut tiled_q8 = true;
        for (i, rows) in raw.chunks(size).enumerate() {
            let chunk = &mut tile[..rows.len()];
            let ok = backend.cpu.kernels().install(|| {
                rows.par_chunks_exact(width)
                    .zip(chunk.par_chunks_exact_mut(width))
                    .all(|(a, b)| ertlm_gpu::GPU::pack_q8_tile(m.columns, a, b))
            });
            if !ok {
                // Reuse the same allocation. A single extreme scale
                // switches the entire matrix back to native Q8_0 rows.
                buffer.write_bytes_at(0, raw)?;
                tiled_q8 = false;
                break;
            }
            buffer.write_bytes_at(i * size, chunk)?;
        }
        Ok(Some(GPUWeight::Device(DeviceMatrix {
            buffer,
            tiled_q8,
            scales: std::sync::Mutex::new(None),
            element_type: m.element_type.id(),
            rows: m.rows,
            columns: m.columns,
            row_bytes: m.row_bytes,
        })))
    }

    pub(super) fn place(self, backend: &GPUBackend, m: &Matrix) -> Result<GPUWeight, EngineError> {
        if let Some(weight) = Self::tiled(backend, m)? {
            return Ok(weight);
        }
        if self.host != 0 && Self::candidate(m.element_type, m.rows as u64, m.columns as u64, m.bytes().len() as u64) {
            let first = self.first(m.rows);
            if first > 0
                && first < m.rows
                && let Some(front) = backend.upload_weight(&m.rows_view(0..first), backend.room()?)?
            {
                let matrix = m.rows_view(first..m.rows);
                let (copy, pinned) = backend.host_copy(&matrix);
                let split = Some(Box::new(Split { front, full: m.clone() }));
                return Ok(GPUWeight::Host(HostMatrix { copy, pinned, matrix, split }));
            }
        }
        backend.weight(m)
    }
}

impl GPUWeight {
    /// A single-token projection writes its leading rows at offset zero.
    /// Longer products need the full output stride and are handled below.
    pub(super) fn device_part(&self, n: usize) -> Option<&DeviceMatrix> {
        match self {
            Self::Device(d) => Some(d),
            Self::Host(h) if n == 1 => h.split.as_ref().map(|s| &s.front),
            Self::Host(_) => None,
        }
    }

    pub(super) fn shape(&self) -> (usize, usize) {
        match self {
            Self::Device(d) => (d.rows, d.columns),
            Self::Host(h) => {
                let m = h.split.as_ref().map_or(&h.matrix, |s| &s.full);
                (m.rows, m.columns)
            }
        }
    }
}

impl GPUBackend {
    /// Batches too short to amortize packing into half rows still use
    /// the resident prefix. Give each partial product its natural stride,
    /// then assemble both spans directly in the output. A refused scratch
    /// allocation falls back to the complete mapped matrix.
    pub(super) fn short_split(
        &self,
        h: &HostMatrix,
        split: &Split,
        x: &GPUTensor,
        n: usize,
        out: &mut GPUTensor,
        host: &mut Option<Vec<f32>>,
    ) -> Result<bool, EngineError> {
        use ertlm_gpu::GPUError;
        let front = &split.front;
        let m = &h.matrix;
        let get = |rows: usize| -> Result<_, EngineError> {
            let bytes = Self::tensor_bytes(rows * n)?;
            match self.gpu.try_alloc(bytes) {
                Ok(span) => Ok(span),
                Err(e) if e.code == GPUError::OUT_OF_MEMORY => Ok(None),
                Err(e) => Err(e.into()),
            }
        };
        let Some(mut first) = get(front.rows)? else { return Ok(false) };
        let Some(buffer) = get(m.rows)? else { return Ok(false) };
        let mut last = GPUTensor { buffer, len: m.rows * n };
        let copy = h.copy.as_ref().filter(|_| n >= self.copy_tokens);
        if copy.is_none() && host.is_none() {
            *host = Some(x.buffer.download_f32(x.len)?);
        }
        self.gpu.matmul(
            front.element_type,
            &front.buffer,
            front.rows,
            front.columns,
            front.row_bytes,
            &x.buffer,
            n,
            &mut first,
        )?;
        let copied = match copy {
            Some(source) => self.copied_matmul(m, None, source, x, n, &mut last)?,
            None => false,
        };
        if !copied {
            if host.is_none() {
                *host = Some(x.buffer.download_f32(x.len)?);
            }
            let mut y = self.cpu.zeros(last.len)?;
            self.cpu.kernels().matmul(m, host.as_deref().expect("input downloaded"), n, &mut y);
            last.buffer.write_f32(&y)?;
        }
        self.gpu.copy_columns(&first, front.rows, 0, &mut out.buffer, split.full.rows, 0, n, front.rows)?;
        self.gpu.copy_columns(&last.buffer, m.rows, 0, &mut out.buffer, split.full.rows, front.rows, n, m.rows)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::Plan;

    #[test]
    fn split_only_for_moderate_spills_and_align_the_device_rows() {
        for (all, eligible, free) in [(0, 0, 0), (1000, 0, 1), (1000, 900, 1001), (1000, 900, 990), (1000, 900, 600)] {
            assert_eq!(Plan::fraction(all, eligible, free).first(1024), 1024);
        }
        let plan = Plan::fraction(1000, 900, 900);
        for n in [512, 513, 1024, 5120, 17408, 248320, usize::MAX] {
            let device = plan.first(n);
            assert!(device.is_multiple_of(128));
            assert!(device >= n / 2 && device < n);
            assert!(n - device >= n / 9);
        }
    }
}
