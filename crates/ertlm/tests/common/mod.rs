//! The device backends the models' tests run on.

#![allow(dead_code)]

use std::sync::Arc;

use ertlm::compute::{Device, DeviceInfo};
use ertlm::{AnyBackend, DeviceBackend, DeviceOptions, HostKernels};

pub struct Devices;

impl Devices {
    /// The best GPU of the machine and, with the feature `cpu`, the processor
    /// as a device, so that machines without a GPU run the same code.
    pub fn all() -> Vec<DeviceInfo> {
        let gpu = Device::list().into_iter().next();
        assert!(
            std::env::var_os("ERTLM_REQUIRE_GPU").is_none() || gpu.is_some(),
            "a GPU was required but none was found"
        );
        let devices: Vec<DeviceInfo> = gpu.into_iter().chain(Device::processor()).collect();
        if devices.is_empty() {
            eprintln!("no device: skipping");
        }
        devices
    }

    /// Run `test` on each with these options, but weights in their own types
    /// and nothing pinned unless asked for. A device that uses the host's
    /// memory runs it a second time with weights copied and moved as on a card.
    pub fn each(options: &DeviceOptions, test: impl Fn(&str, &AnyBackend)) {
        for info in Devices::all() {
            for in_place in [true, false] {
                if !in_place && !info.unified_memory {
                    continue;
                }
                let options = DeviceOptions {
                    compact_weights: false,
                    pin_experts: options.pin_experts.or(Some(false)),
                    in_place,
                    ..options.clone()
                };
                let backend = DeviceBackend::open(&info, HostKernels::new(2).exact(true), options).unwrap();
                let name = format!("{} ({}, in place: {in_place})", info.name, info.backend);
                test(&name, &AnyBackend::Device(Arc::new(backend)));
            }
        }
    }
}
