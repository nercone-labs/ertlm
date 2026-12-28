//! The ways a processor runs kernels: compiled when they are first used, or gone
//! through step by step where a system lets programs make no code. (Those compiled with
//! the program are tested in ertlm-kernels.)

mod common;

use common::Fixture;
use ertlm_device::{Device, DeviceSettings, Engine, Engines};
use ertlm_quant::GGMLType;

/// Each engine alone gives the sums of every type, with few tokens and with many, and with
/// inputs that are rounded to eight bits and those that are not.
#[test]
fn every_engine_gives_the_exact_sum() {
    let (rows, columns) = (8usize, 256usize);
    let Some(info) = Device::processor() else { return };
    for (engine, exact) in [Engine::JIT, Engine::Interpreter].into_iter().flat_map(|e| [(e, false), (e, true)]) {
        let settings = DeviceSettings { engines: Engines::only(engine), exact, ..DeviceSettings::default() };
        let device = Device::open(&info, settings).unwrap();
        let probe = device.upload_f32(&[0.0; 40]).unwrap();
        if device.matmul(GGMLType::F32, &probe, 1, 40, 160, &probe, 1, &mut device.alloc(4).unwrap()).is_err() {
            eprintln!("{engine}: no code can be made here: skipping");
            continue;
        }
        for f in Fixture::all().into_iter().filter(|f| !f.element_type.is_integer()) {
            let Some((bytes, values)) = f.matrix(rows, columns) else { continue };
            let weights = device.upload(&bytes).unwrap();
            for n in [1usize, 2, 3, 4, 7, 20] {
                let x = Fixture::random(n * columns, 3);
                let (input, mut out) = (device.upload_f32(&x).unwrap(), device.alloc(n * rows * 4).unwrap());
                let row_bytes = bytes.len() / rows;
                device.matmul(f.element_type, &weights, rows, columns, row_bytes, &input, n, &mut out).unwrap();
                for (i, got) in out.download_f32(n * rows).unwrap().into_iter().enumerate() {
                    let (token, row) = (i / rows, i % rows);
                    let pairs = || values[row * columns..][..columns].iter().zip(&x[token * columns..][..columns]);
                    let sum: f64 = pairs().map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                    // (No input is above 1, and rounded to eight bits by 1/254 at most.)
                    let size: f64 = pairs().map(|(a, _)| f64::from(a.abs())).sum();
                    let most = if exact { 1e-5 * size + 1e-30 } else { size / 254.0 };
                    let error = (f64::from(got) - sum).abs();
                    let name = f.element_type;
                    assert!(error <= most, "{engine}, {name}, token {token} of {n}, row {row}: {got}, exactly {sum}");
                }
            }
        }
    }
}
