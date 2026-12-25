use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::Duration;

use ertlm_device::{Device, DeviceInfo};
use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

use super::*;
use crate::backend::Backend;
use crate::device::DeviceOptions;
use crate::device::experts::copies::Copying;
use crate::host::HostBackend;
use crate::host::kernels::HostKernels;
use crate::operands::Gating;
use crate::routing::Routing;

struct Fixture;

impl Fixture {
    const HIDDEN: usize = 64;
    const FF: usize = 96;
    const EXPERTS: usize = 32;

    fn device() -> Option<DeviceInfo> {
        Device::list().into_iter().next().or_else(Device::processor)
    }

    /// Weights copied and moved as on a card, on any device.
    fn options() -> DeviceOptions {
        DeviceOptions {
            in_place: false,
            memory: Some(512 << 20),
            reserve: Some(64 << 20),
            kv_positions: Some(0),
            pin_experts: Some(false),
            expert_limit: Some(12),
            ..DeviceOptions::default()
        }
    }

    fn values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let next = |_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        (0..count).map(next).collect()
    }

    fn layers(count: usize) -> Vec<Vec<ExpertMatrices>> {
        let (hidden, ff, experts) = (Fixture::HIDDEN, Fixture::FF, Fixture::EXPERTS);
        let parts = [("gate", hidden, ff), ("up", hidden, ff), ("down", ff, hidden)];
        let mut file = GGUFWriter::new();
        file.set("general.architecture", GGUFValue::String("test".into()));
        for layer in 0..count {
            for (name, columns, rows) in parts {
                let values = Fixture::values(columns * rows * experts, (layer * 31 + name.len()) as u64);
                let bytes = values.iter().flat_map(|v| (v * 0.2).to_le_bytes()).collect();
                let shape = [columns as u64, (rows * experts) as u64];
                file.tensor(&format!("{layer}{name}"), &shape, GGMLType::F32, bytes).unwrap();
            }
        }
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let number = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("ertlm-experts-{}-{number}.gguf", std::process::id()));
        file.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
        let split = Arc::new(GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap());
        std::fs::remove_file(&path).unwrap();
        let expert = |layer: usize, e: usize| {
            let [gate, up, down] = parts.map(|(name, columns, rows)| {
                let tensor = split.tensor(&format!("{layer}{name}")).unwrap();
                Matrix::new(&split, tensor, columns, rows * experts).unwrap().rows_view(e * rows..(e + 1) * rows)
            });
            ExpertMatrices { gate, up, down }
        };
        (0..count).map(|layer| (0..experts).map(|e| expert(layer, e)).collect()).collect()
    }

    fn routing() -> Routing {
        Routing {
            experts: Fixture::EXPERTS,
            top_k: 4,
            gating: Gating::Softmax,
            normalize: true,
            normalize_epsilon: None,
            scale: 1.0,
            bias: None,
            swiglu_limit: None,
        }
    }
}

/// A copy ahead that failed is reported once. The next pass copies again.
#[test]
fn a_failed_copy_ahead_does_not_outlive_its_pass() {
    let Some(info) = Fixture::device() else { return };
    let n = DeviceBackend::PREFETCH_TOKENS;
    let options = DeviceOptions { expert_limit: Some(0), ..Fixture::options() };
    let b = DeviceBackend::open(&info, HostKernels::new(2), options).unwrap();
    let experts = b.experts(Fixture::layers(1)).unwrap().pop().unwrap();
    let (x, logits) = (b.zeros(n * Fixture::HIDDEN).unwrap(), b.zeros(n * Fixture::EXPERTS).unwrap());
    let mut out = b.zeros(n * Fixture::HIDDEN).unwrap();
    let mut pass = || b.moe(&x, n, &logits, None, &experts, &Fixture::routing(), None, &mut out);
    assert!(b.prepare_experts(&experts, n, false).unwrap());
    let failed = Copying::queued(Err(ComputeError::Device("no memory".into())));
    experts.prefetch.locked().as_mut().unwrap().copy = failed;
    assert!(pass().is_err());
    assert!(b.prepare_experts(&experts, n, false).unwrap());
    pass().unwrap();
}

/// A copy that panics is reported to those who wait for it, and the thread
/// goes on with the next one.
#[test]
fn a_panic_of_a_copy_is_an_error_of_that_copy() {
    let copier = Copier::new("test");
    let broken = copier.start(|| panic!("a bug")).unwrap();
    assert!(matches!(broken.wait_on_device(), Err(ComputeError::Device(_))));
    let next = copier.start(|| Err(ComputeError::Unsupported("reached".into()))).unwrap();
    assert_eq!(next.wait_on_device(), Err(ComputeError::Unsupported("reached".into())));
}

/// A pass that failed leaves the copy ahead of its next layer running. A
/// step that begins meanwhile, on the workers that make the copy, waits for
/// it and must not keep it from ending.
#[test]
fn a_step_on_the_workers_can_wait_for_a_copy_they_make() {
    let Some(info) = Fixture::device() else { return };
    let n = DeviceBackend::PREFETCH_TOKENS;
    let (done, finished) = channel();
    std::thread::spawn(move || {
        let options = DeviceOptions { expert_limit: Some(0), ..Fixture::options() };
        let b = DeviceBackend::open(&info, HostKernels::new(4), options).unwrap();
        let experts = b.experts(Fixture::layers(1)).unwrap().pop().unwrap();
        let (x, logits) = (b.zeros(n * Fixture::HIDDEN).unwrap(), b.zeros(n * Fixture::EXPERTS).unwrap());
        for round in 0..300 {
            b.host_kernels().install(|| b.prepare_experts(&experts, n, true)).unwrap();
            std::thread::sleep(Duration::from_micros(round % 30 * 10));
            b.host_kernels().install(|| {
                let mut out = b.zeros(n * Fixture::HIDDEN).unwrap();
                b.moe(&x, n, &logits, None, &experts, &Fixture::routing(), None, &mut out).unwrap();
            });
        }
        done.send(()).unwrap();
    });
    finished.recv_timeout(Duration::from_secs(120)).expect("the step and the copy wait for each other");
}

/// A layer whose missing experts were copied ahead gives none up until its
/// call: they would be neither in its slots nor in the copy.
#[test]
fn a_layer_copied_ahead_keeps_its_experts() {
    let Some(info) = Fixture::device() else { return };
    let b = DeviceBackend::open(&info, HostKernels::new(2), Fixture::options()).unwrap();
    let experts = b.experts(Fixture::layers(2)).unwrap();
    let n = DeviceBackend::PREFETCH_TOKENS;
    assert!(b.prepare_experts(&experts[1], n, true).unwrap());
    let held = experts[1].on_device();
    assert!(b.expert_caches.give_up(1 << 40) > 0);
    assert_eq!((experts[0].on_device(), experts[1].on_device()), (0, held));
    assert!(b.prepare_experts(&experts[1], n, false).unwrap());
    experts[1].prefetch.locked().take();
    assert!(b.expert_caches.give_up(1 << 40) > 0);
    assert_eq!(experts[1].on_device(), 0);
}

/// Whatever is on the device, copied ahead, moved, given up or left to the
/// host meanwhile, calls of several threads give what the host alone gives.
#[test]
fn concurrent_calls_equal_the_host_wherever_experts_are() {
    let Some(info) = Fixture::device() else { return };
    let layers = Fixture::layers(3);
    let host = HostBackend::new(HostKernels::new(2));
    let on_host = Backend::experts(&host, layers.clone()).unwrap();
    for pin in [false, true] {
        let options = DeviceOptions { pin_experts: Some(pin), ..Fixture::options() };
        let b = DeviceBackend::open(&info, HostKernels::new(4), options).unwrap();
        let experts = b.experts(layers.clone()).unwrap();
        let check = |thread: u64| {
            for step in 0..40u64 {
                let n = [1, 5, 70, 300][(step * 7 + thread) as usize % 4];
                for layer in 0..layers.len() {
                    let seed = thread * 1000 + step * 10 + layer as u64;
                    let x = Fixture::values(n * Fixture::HIDDEN, seed);
                    let logits: Vec<f32> =
                        Fixture::values(n * Fixture::EXPERTS, seed + 77).iter().map(|v| v * 3.0).collect();
                    let mut exact = host.zeros(x.len()).unwrap();
                    host.moe(&x, n, &logits, None, &on_host[layer], &Fixture::routing(), None, &mut exact).unwrap();
                    b.prepare_experts(&experts[layer], n, false).unwrap();
                    if let Some(next) = experts.get(layer + 1) {
                        b.prepare_experts(next, n, true).unwrap();
                    }
                    if seed.is_multiple_of(5) {
                        b.expert_caches.reclaim(0);
                    }
                    let mut out = b.zeros(x.len()).unwrap();
                    let (x, logits) = (b.tensor(&x).unwrap(), b.tensor(&logits).unwrap());
                    b.moe(&x, n, &logits, None, &experts[layer], &Fixture::routing(), None, &mut out).unwrap();
                    let got = b.read(&out).unwrap();
                    let close = got.iter().zip(&exact).all(|(a, b)| (a - b).abs() < 1e-3);
                    assert!(close, "pinned {pin}, thread {thread}, step {step}, layer {layer}, {n} tokens");
                }
            }
        };
        std::thread::scope(|scope| {
            let check = &check;
            for thread in 0..3 {
                scope.spawn(move || check(thread));
            }
        });
    }
}
