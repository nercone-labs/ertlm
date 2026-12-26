//! Where the matrices of experts lie in memory of the device.

use ertlm_device::{Device, DeviceBuffer, ExpertShape, ExpertWeights};

use crate::backend::Backend;
use crate::routing::ExpertMatrices;
use crate::weights::{MatrixRef, Placement};

/// The places of an expert's gate, up and down matrices in one buffer.
pub(super) type ExpertLayout = [Placement; 3];

/// The matrices of an expert, wherever the device holds them.
#[derive(Clone, Copy)]
pub(crate) struct ExpertParts<'a> {
    pub gate: MatrixRef<'a>,
    pub up: MatrixRef<'a>,
    pub down: MatrixRef<'a>,
}

impl<'a> ExpertParts<'a> {
    pub fn within(buffer: &'a DeviceBuffer, layout: &ExpertLayout) -> ExpertParts<'a> {
        let [gate, up, down] = layout.map(|place| MatrixRef { buffer, place });
        ExpertParts { gate, up, down }
    }

    /// The shape of an expert of these matrices, if they are laid out as the
    /// expert kernels read them (gate and up alike, rows of whole blocks).
    pub fn shape(&self) -> Option<ExpertShape> {
        let (gate, up, down) = (&self.gate.place, &self.up.place, &self.down.place);
        let shape = ExpertShape {
            hidden: gate.columns,
            ff: gate.rows,
            gate_type: gate.element_type,
            down_type: down.element_type,
        };
        let fits = Device::takes_experts(shape)
            && (up.rows, up.columns, up.element_type) == (gate.rows, gate.columns, gate.element_type)
            && (down.rows, down.columns) == (gate.columns, gate.rows)
            && [gate, up, down].iter().all(|place| place.is_dense());
        fits.then_some(shape)
    }

    pub fn weights(&self) -> ExpertWeights<'a> {
        ExpertWeights {
            gate: self.gate.buffer,
            up: self.up.buffer,
            down: self.down.buffer,
            offsets: [self.gate.place.offset, self.up.place.offset, self.down.place.offset],
        }
    }
}

impl Backend {
    /// Matrices of experts start at multiples of this, for the kernels'
    /// vector reads.
    const EXPERT_ALIGNMENT: usize = 256;

    /// The layout of an expert as the device stores it, `offset` bytes into
    /// a buffer, and where the next one can start.
    pub(super) fn expert_layout(&self, expert: &ExpertMatrices, offset: usize) -> (ExpertLayout, usize) {
        let mut at = offset;
        let mut layout = [self.place(expert.parts()[0], at); 3];
        for (part, m) in expert.distinct() {
            layout[part] = self.place(m, at);
            at = (at + layout[part].bytes()).next_multiple_of(Backend::EXPERT_ALIGNMENT);
        }
        if expert.gate.is_none() {
            layout[0] = layout[1];
        }
        (layout, at)
    }

    /// The layout of any of these experts and its bytes; `None` when they differ.
    pub(super) fn slot_layout(&self, experts: &[ExpertMatrices]) -> Option<(ExpertLayout, usize)> {
        let first = self.expert_layout(experts.first()?, 0);
        experts.iter().all(|expert| self.expert_layout(expert, 0) == first).then_some(first)
    }

    /// The layout of experts in one buffer, one after another, until `limit`
    /// bytes are reached, and the bytes.
    pub(super) fn packed_layout<'a>(
        &self,
        experts: impl Iterator<Item = &'a ExpertMatrices>,
        limit: usize,
    ) -> (Vec<ExpertLayout>, usize) {
        let mut layouts = Vec::new();
        let mut bytes = 0;
        for expert in experts {
            if bytes >= limit {
                break;
            }
            let (layout, end) = self.expert_layout(expert, bytes);
            layouts.push(layout);
            bytes = end;
        }
        (layouts, bytes)
    }
}
