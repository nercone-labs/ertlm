//! The kernels that were compiled with the program: that a device finds them, and that they compute the same as others.

#[path = "../../ertlm-device/tests/common/mod.rs"]
mod common;
#[path = "../rehearsal.rs"]
mod rehearsal;

use std::sync::Arc;

use common::Fixture;
use ertlm_device::{BackendKind, Device, DeviceError, DeviceInfo, DeviceSettings, Engine, Engines};
use ertlm_kernels::KERNELS;
use ertlm_quant::GGMLType;
use rehearsal::Rehearsal;

struct Compiled;

impl Compiled {
    fn types() -> Vec<GGMLType> {
        match option_env!("ERTLM_KERNEL_TYPES") {
            Some(names) => names.split(',').filter_map(|name| GGMLType::from_name(name.trim())).collect(),
            None => Rehearsal::TYPES.to_vec(),
        }
    }

    /// The devices for which kernels were compiled, with these engines.
    fn devices(engines: Engines) -> Vec<Arc<Device>> {
        let wanted = option_env!("ERTLM_KERNEL_DEVICES").unwrap_or("cpu").split(',').map(str::trim);
        let backends: Vec<_> = wanted.filter_map(|name| BackendKind::from_name(name.split(':').next()?)).collect();
        let mut devices = Device::list();
        devices.retain(|info| backends.contains(&info.backend) && !KERNELS.kernels().is_empty());
        devices.retain(|info| info.backend != BackendKind::CPU || Compiled::is_for_this_processor());
        let has = |backend| devices.iter().any(|info| info.backend == backend);
        assert!(backends.iter().all(|backend| has(*backend) || *backend == BackendKind::CPU), "a GPU is missing");
        if devices.is_empty() {
            eprintln!("no kernels were compiled for a device of this machine: skipping");
        }
        let settings = DeviceSettings { engines, precompiled: vec![&KERNELS], ..DeviceSettings::default() };
        let open = |info: &DeviceInfo| {
            eprintln!("on {}: {}", info.backend, info.name);
            Device::open(info, settings.clone()).unwrap()
        };
        devices.iter().map(open).collect()
    }

    #[cfg(target_arch = "x86_64")]
    fn is_for_this_processor() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn is_for_this_processor() -> bool {
        true
    }
}

/// `n` products of a matrix of a type, whose sums are compared with those of the host.
fn check_products(device: &Arc<Device>, f: &Fixture, rows: usize, n: usize) -> Result<(), DeviceError> {
    let (columns, name) = (1024usize, f.element_type);
    let (bytes, values) = f.matrix(rows, columns).unwrap();
    let x = Fixture::random(n * columns, 9);
    let mut out = device.alloc(n * rows * 4)?;
    let (weights, input) = (device.upload(&bytes)?, device.upload_f32(&x)?);
    device.matmul(name, &weights, rows, columns, bytes.len() / rows, &input, n, &mut out)?;
    for (i, got) in out.download_f32(n * rows)?.into_iter().enumerate().step_by(37) {
        let (token, row) = (i / rows, i % rows);
        let pairs = values[row * columns..][..columns].iter().zip(&x[token * columns..][..columns]);
        let (sum, size) = pairs.fold((0.0f64, 0.0f64), |(sum, size), (a, b)| {
            (sum + f64::from(*a) * f64::from(*b), size + f64::from(a.abs()))
        });
        // (Inputs, none above 1, may be rounded to eight bits: by 1/254 at most.)
        let error = (f64::from(got) - sum).abs();
        assert!(error <= size / 254.0, "{name}, {n} tokens: token {token} row {row}: {got}, exactly {sum}");
    }
    Ok(())
}

/// Whatever the build script went through finds its kernels when it is done for real, on the
/// devices that this machine has: what it says about them was right.
#[test]
fn everything_that_was_rehearsed_is_there() {
    for device in Compiled::devices(Engines::only(Engine::Precompiled)) {
        Rehearsal::new(device).run(&Compiled::types()).unwrap();
    }
}

#[test]
fn every_type_computes_the_same_sums() {
    let mut fixtures = Fixture::of_every_type();
    // (Those of plain floats have numbers that are too small for matrix units of 16 bits.)
    fixtures.retain(|f| f.element_type.layout().elements > 1);
    for element_type in [GGMLType::F32, GGMLType::F16, GGMLType::BF16] {
        let count = 4096;
        let mut blocks = vec![0; count * element_type.layout().bytes];
        element_type.quantize(&Fixture::random(count, 5), &mut blocks).unwrap();
        fixtures.push(Fixture { element_type, blocks, count });
    }
    for device in Compiled::devices(Engines::only(Engine::Precompiled)) {
        for element_type in Compiled::types() {
            let f = fixtures.iter().find(|f| f.element_type == element_type).unwrap();
            for n in [1usize, 2, 3, 4, 5, 40, 70, 130, 300] {
                check_products(&device, f, 64, n).unwrap();
            }
            for n in 1..=4 {
                check_products(&device, f, 1024, n).unwrap();
            }
        }
    }
}

/// Where no code can be made, types that have no kernels are still right.
#[test]
fn other_types_are_interpreted_where_no_code_can_be_made() {
    let engines = Engines { jit: false, ..Engines::ALL };
    for device in Compiled::devices(engines).into_iter().filter(|device| device.is_processor()) {
        assert!(!device.is_exact());
        let others = |f: &Fixture| f.element_type == GGMLType::Q8_0 || !Rehearsal::TYPES.contains(&f.element_type);
        for f in Fixture::all().iter().filter(|f| !f.element_type.is_integer() && others(f)) {
            if f.matrix(16, 1024).is_none() {
                continue;
            }
            for n in [1usize, 3, 20] {
                check_products(&device, f, 16, n).unwrap();
            }
        }
    }
}
