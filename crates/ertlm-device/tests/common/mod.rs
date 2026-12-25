//! What the tests of the kernels share. Every test runs on each GPU of the
//! machine and, with the feature `cpu`, on the kernels compiled for the
//! processor, so that they are checked on machines without a GPU too.
//! `MIBRI_BACKEND` limits them to one backend.

#![allow(dead_code)]

use std::sync::Arc;

use ertlm_device::{BackendKind, Device, DeviceKind};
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

    /// Run `test` on every device.
    pub fn each(test: impl Fn(&Arc<Device>)) {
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
            test(&Device::open(&info, Default::default()).unwrap());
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
