//! Row placement for dense decoders slightly larger than device memory.
//! A small fraction of every large product can run on the host while the
//! device reads the rest. The input and each weight row cross the bus at
//! most once per batch. Larger spills retain whole-matrix placement.

use super::{GGMLType, GPUBackend, GPUWeight, HostMatrix, Matrix};
use crate::backend::Backend;
use crate::errors::EngineError;
use ertlm_gguf::GGUFTensorInfo;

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
        // allocation tails. (Qwen3.6 27B on a 16 GB card, a quarter of it in
        // RAM: 7.5 tok/s with every large matrix split, 6.8 with whole ones
        // in RAM, for which the CPU and the GPU wait in turn.)
        if eligible == 0 || spill <= eligible / 50 || spill > eligible / 3 {
            return Self::default();
        }
        let slack = (eligible / 80).min(192 << 20);
        Self { host: spill.saturating_add(slack).min(eligible * 2 / 5), eligible }
    }

    fn first(self, rows: usize) -> usize {
        if self.host == 0 {
            return rows;
        }
        let on_host = (self.host as u128 * rows as u128).div_ceil(self.eligible as u128) as usize;
        // Whole tiles of the kernels for many tokens.
        (rows - on_host) / 128 * 128
    }

    pub(super) fn place(self, backend: &GPUBackend, m: &Matrix) -> Result<GPUWeight, EngineError> {
        if self.host != 0 && Self::candidate(m.element_type, m.rows as u64, m.columns as u64, m.bytes().len() as u64) {
            let first = self.first(m.rows);
            if first > 0
                && first < m.rows
                && let Some(front) = backend.device_matrix(&m.rows_view(0..first), backend.room()?)?
            {
                let matrix = m.rows_view(first..m.rows);
                let (copy, pinned) = backend.host_copy(&matrix);
                return Ok(GPUWeight::Host(HostMatrix { copy, pinned, matrix, front: Some(front) }));
            }
        }
        backend.weight(m)
    }
}

impl GPUWeight {
    /// Rows and columns, wherever the rows are.
    pub(super) fn shape(&self) -> (usize, usize) {
        match self {
            Self::Device(d) => (d.rows, d.columns),
            Self::Host(h) => (h.matrix.rows + h.front.as_ref().map_or(0, |front| front.rows), h.matrix.columns),
        }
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
