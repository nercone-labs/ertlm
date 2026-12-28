//! What the tests of the kernels share. Every test runs on each GPU of the
//! machine and, with the feature `cpu`, on the kernels compiled for the
//! processor, so that they are checked on machines without a GPU too.
//! `MIBRI_BACKEND` limits them to one backend.

#![allow(dead_code)]

use std::sync::Arc;

use ertlm_device::{BackendKind, Device, DeviceKind, DeviceSettings};
use ertlm_quant::GGMLType;

pub struct Fixture {
    pub element_type: GGMLType,
    pub blocks: Vec<u8>,
    pub count: usize,
}

impl Fixture {
    /// ertlm-quant's random blocks of every type (see its ggml_reference.rs).
    pub fn all() -> Vec<Fixture> {
        let data: &[u8] = include_bytes!("../../../ertlm-quant/tests/data/ggml_dequant.bin");
        let word = |at: usize| -> u32 { u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) };
        let mut out: Vec<Fixture> = Vec::new();
        let mut at: usize = 0;
        while at < data.len() {
            let element_type: GGMLType = GGMLType::from_id(word(at)).unwrap();
            let (n_blocks, block_bytes, n_elements) =
                (word(at + 4) as usize, word(at + 8) as usize, word(at + 12) as usize);
            at += 16;
            out.push(Fixture { element_type, blocks: data[at..at + n_blocks * block_bytes].to_vec(), count: n_blocks });
            at += n_blocks * block_bytes + n_elements * 4;
        }
        out
    }

    /// [`Fixture::all`], and random bytes for the block types that it lacks (the
    /// wide floats have tests of their own).
    pub fn of_every_type() -> Vec<Fixture> {
        let mut out = Fixture::all();
        out.retain(|f| !f.element_type.is_integer());
        for element_type in GGMLType::ALL {
            let covered = out.iter().any(|f| f.element_type == element_type);
            if covered || element_type.is_integer() || element_type.layout().elements == 1 {
                continue;
            }
            let count = 8;
            let bytes = Fixture::random(count * element_type.layout().bytes, element_type as u64);
            let blocks = bytes.iter().map(|value| (value * 128.0) as i8 as u8).collect();
            out.push(Fixture { element_type, blocks, count });
        }
        out
    }

    /// A matrix of its blocks that have finite values only, and those values. `None` if there
    /// are no such blocks or they do not fill rows.
    pub fn matrix(&self, rows: usize, columns: usize) -> Option<(Vec<u8>, Vec<f32>)> {
        let layout = self.element_type.layout();
        let mut blocks: Vec<(&[u8], Vec<f32>)> = Vec::new();
        for bytes in self.blocks.chunks_exact(layout.bytes) {
            let mut values = vec![0.0; layout.elements];
            self.element_type.dequantize(bytes, &mut values).unwrap();
            if values.iter().all(|value| value.is_finite() && value.abs() < 1e4) {
                blocks.push((bytes, values));
            }
        }
        if blocks.is_empty() || !columns.is_multiple_of(layout.elements) {
            return None;
        }
        // (In another order in each row.)
        let count = rows * columns / layout.elements;
        let chosen = || (0..count).map(|i| &blocks[(i * 7 + i / 5) % blocks.len()]);
        Some((chosen().flat_map(|b| b.0.to_vec()).collect(), chosen().flat_map(|b| b.1.clone()).collect()))
    }

    /// Run `test` on every device.
    pub fn each(test: impl Fn(&Arc<Device>)) {
        Fixture::each_with(&[DeviceSettings::default()], test);
    }

    /// Run `test` on every device, opened with each of `settings`.
    pub fn each_with(settings: &[DeviceSettings], test: impl Fn(&Arc<Device>)) {
        let wanted = std::env::var("MIBRI_BACKEND").ok().and_then(|name| BackendKind::from_name(&name));
        let mut devices = mibri::Device::list();
        // (Drivers that draw on the processor are slow, and ErtLM never
        // opens them.)
        devices.retain(|info| info.kind != DeviceKind::Software);
        devices.retain(|info| wanted.is_none_or(|backend| info.backend == backend));
        assert!(
            std::env::var_os("ERTLM_REQUIRE_GPU").is_none() || devices.iter().any(|d| d.backend != BackendKind::CPU),
            "a GPU was required but none was found"
        );
        if devices.is_empty() {
            eprintln!("no device: skipping");
        }
        for info in devices {
            eprintln!("on {}: {}", info.backend, info.name);
            settings.iter().for_each(|settings| test(&Device::open(&info, settings.clone()).unwrap()));
        }
    }

    pub fn random(n: usize, seed: u64) -> Vec<f32> {
        let mut s: u64 = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
            })
            .collect()
    }
}
