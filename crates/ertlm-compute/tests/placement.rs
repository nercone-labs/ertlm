//! Where weights lie changes no result. (All tests of a process share the
//! memory that devices count, so this has one of its own.)

use std::sync::Arc;

use ertlm_compute::{Backend, Device, DeviceInfo, DeviceOptions, Matrix, Weight};
use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFTensorInfo, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

struct Fixture;

impl Fixture {
    const ROWS: usize = 1024;
    const COLUMNS: usize = 2048;
    const MATRICES: usize = 5;

    fn values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let next = |_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        (0..count).map(next).collect()
    }

    /// Blocks of Q4_K with any codes and small scales.
    fn file() -> Arc<GGUFSplit> {
        let mut file = GGUFWriter::new();
        file.set("general.architecture", GGUFValue::String("test".into()));
        for i in 0..Fixture::MATRICES {
            let blocks = Fixture::ROWS * Fixture::COLUMNS / 256;
            let mut bytes: Vec<u8> =
                Fixture::values(blocks * 144, i as u64).iter().map(|v| ((v + 1.0) * 127.0) as u8).collect();
            for block in bytes.chunks_mut(144) {
                // 2^-10 for both.
                block[..4].copy_from_slice(&[0x00, 0x14, 0x00, 0x14]);
            }
            let shape = [Fixture::COLUMNS as u64, Fixture::ROWS as u64];
            file.tensor(&format!("{i}"), &shape, GGMLType::Q4_K, bytes).unwrap();
        }
        let path = std::env::temp_dir().join(format!("ertlm-placement-{}.gguf", std::process::id()));
        file.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
        let split = Arc::new(GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap());
        std::fs::remove_file(&path).unwrap();
        split
    }

    /// Weights copied as to a card, on any device, with room for `room` bytes.
    fn options(room: usize) -> DeviceOptions {
        const MEMORY: usize = 256 << 20;
        DeviceOptions {
            in_place: false,
            memory: Some(MEMORY),
            reserve: Some(MEMORY - room),
            ..DeviceOptions::default()
        }
    }
}

#[test]
fn products_do_not_depend_on_where_matrices_are() {
    let split = Fixture::file();
    let matrices: Vec<Matrix> = (0..Fixture::MATRICES)
        .map(|i| {
            let tensor = split.tensor(&format!("{i}")).unwrap();
            Matrix::new(&split, tensor, Fixture::COLUMNS, Fixture::ROWS).unwrap()
        })
        .collect();
    let infos: Vec<GGUFTensorInfo> =
        (0..Fixture::MATRICES).map(|i| split.tensor(&format!("{i}")).unwrap().info.clone()).collect();
    let bytes: usize = matrices.iter().map(|m| m.bytes().len()).sum();
    let mut devices: Vec<DeviceInfo> = Device::list();
    devices.retain(|info| info.backend != ertlm_compute::BackendKind::CPU);
    devices.truncate(1);
    devices.extend(Device::processor());
    for info in devices {
        // All fit, none does, and a fifth does not: then every matrix is split.
        let mut results: Vec<Vec<Vec<f32>>> = Vec::new();
        for (room, copy_tokens) in
            [(2 * bytes, 16), (0, 16), (0, usize::MAX), (bytes / 5 * 4, 16), (bytes / 5 * 4, usize::MAX)]
        {
            let options = DeviceOptions { copy_tokens, exact: true, ..Fixture::options(room) };
            let b = Backend::open_device(&info, options).unwrap();
            let place = b.dense_loader(infos.iter()).unwrap();
            let weights: Vec<Weight> = matrices.iter().map(|m| place(m).unwrap()).collect();
            let on_device = weights.iter().filter(|w| matches!(w, Weight::Device(_))).count();
            assert_eq!(on_device, if room > bytes { Fixture::MATRICES } else { 0 }, "{} with {room}", b.name());
            let mut of_room = Vec::new();
            for n in [1usize, 3, 40] {
                let x = b.tensor(&Fixture::values(n * Fixture::COLUMNS, n as u64)).unwrap();
                let mut out: Vec<_> = weights.iter().map(|_| b.output(n * Fixture::ROWS).unwrap()).collect();
                b.matmuls(&x, n, &mut weights.iter().zip(&mut out).collect::<Vec<_>>()).unwrap();
                of_room.push(out.iter().flat_map(|out| b.read(out).unwrap()).collect());
            }
            results.push(of_room);
        }
        let (first, others) = results.split_first().unwrap();
        for (i, other) in others.iter().enumerate() {
            for (a, b) in first.iter().zip(other) {
                let largest = a.iter().fold(0.0f32, |most, v| most.max(v.abs()));
                assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2e-3 * largest), "{}: case {i}", info.name);
            }
        }
    }
}
