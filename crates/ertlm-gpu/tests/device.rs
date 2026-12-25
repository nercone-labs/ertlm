//! What GPUs opened on one device share. In a process of its own: other tests
//! would take memory of the device meanwhile.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::Fixture;
use ertlm_gpu::{GPU, GPUSettings};

/// Nothing a GPU keeps for itself keeps it alive, and what one takes of a
/// device is missing for another opened on it, until it is gone.
#[test]
fn a_gpu_goes_with_its_last_owner_and_shares_the_device() {
    Fixture::each(|gpu| {
        const SIZE: usize = 64 << 20;
        let limit = gpu.memory().1;
        let settings = || GPUSettings { memory: Some(limit), ..GPUSettings::default() };
        let first = GPU::open(gpu.info(), settings()).unwrap();
        let second = GPU::open(gpu.info(), settings()).unwrap();
        let before = second.memory().0;
        let target = first.alloc_exact(4 * SIZE).unwrap();
        // (Other programs may take or give a little meanwhile.)
        assert!(second.memory().0 + 4 * SIZE <= before + SIZE / 2);
        first.stream_behind(&target, &[0..5, 8..9], None, |_| ()).unwrap();
        let weak = Arc::downgrade(&first);
        drop((target, first));
        assert!(weak.upgrade().is_none(), "the GPU is kept alive by itself");
        // (A driver takes a moment to clear what it got back.)
        let start = Instant::now();
        while second.memory().0 + SIZE / 2 < before {
            assert!(start.elapsed() < Duration::from_secs(2), "the memory is not back");
            std::thread::sleep(Duration::from_millis(1));
        }
    });
}

/// A limit counts what queued work still uses of dropped buffers, and memory
/// of the host where the device has no other.
#[test]
fn a_limit_counts_all_that_is_in_use() {
    Fixture::each(|gpu| {
        const SIZE: usize = 64 << 20;
        let settings = GPUSettings { memory: Some(8 * SIZE), ..GPUSettings::default() };
        let gpu = GPU::open(gpu.info(), settings).unwrap();
        let before = gpu.available();
        let buffer = gpu.alloc_exact(2 * SIZE).unwrap();
        assert!(gpu.available() + 2 * SIZE <= before);
        drop(buffer);
        assert!(gpu.available() + 2 * SIZE <= before, "nobody waited for the work yet");
        gpu.synchronize().unwrap();
        assert!(gpu.available() + SIZE / 2 >= before);
        assert!(gpu.alloc_exact(16 * SIZE).is_err());
        let pinned = gpu.pinned(SIZE).unwrap();
        if gpu.info().unified_memory {
            assert!(gpu.available() + SIZE <= before);
        }
        drop(pinned);
    });
}
