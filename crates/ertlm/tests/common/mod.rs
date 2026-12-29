//! The device backends the models' tests run on.

#![allow(dead_code)]

pub mod engine;
pub mod files;
pub mod sequences;

use std::sync::Arc;

use ertlm::compute::{Device, DeviceInfo};
use ertlm::{Backend, DeviceChoice, DeviceOptions, KVType};

pub struct Devices;

impl Devices {
    /// The best GPU of the machine and the processor.
    pub fn all() -> Vec<DeviceInfo> {
        let processor = Device::processor().expect("the processor");
        let gpu = Device::list().into_iter().find(|info| info.backend != processor.backend);
        assert!(
            std::env::var_os("ERTLM_REQUIRE_GPU").is_none() || gpu.is_some(),
            "a GPU was required but none was found"
        );
        gpu.into_iter().chain([processor]).collect()
    }

    /// The processor; `exact`: with activations as they are.
    pub fn cpu(exact: bool) -> Arc<Backend> {
        let options = DeviceOptions { threads: Some(2), exact, kv_type: KVType::F16, ..DeviceOptions::default() };
        Arc::new(Backend::open(DeviceChoice::CPU, options).unwrap())
    }

    /// Run `test` on each with these options, but weights in their own types
    /// and nothing pinned unless asked for. A device that uses the host's
    /// memory runs it a second time with weights copied and moved as on a card.
    pub fn each(options: &DeviceOptions, test: impl Fn(&str, &Arc<Backend>)) {
        for info in Devices::all() {
            for in_place in [true, false] {
                if !in_place && !info.unified_memory {
                    continue;
                }
                let options = DeviceOptions {
                    compact_weights: false,
                    // (As llama.cpp's references were made.)
                    kv_type: KVType::F16,
                    pin_experts: options.pin_experts.or(Some(false)),
                    threads: Some(2),
                    exact: true,
                    in_place,
                    ..options.clone()
                };
                let backend = Backend::open_device(&info, options).unwrap();
                let name = format!("{} ({}, in place: {in_place})", info.name, info.backend);
                test(&name, &Arc::new(backend));
            }
        }
    }
}
