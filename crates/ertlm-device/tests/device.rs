//! What several `Device`s opened on one piece of hardware share. In a process of its own: other tests
//! would take memory of the device meanwhile.

mod common;

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use common::Fixture;
use ertlm_device::{Device, DeviceSettings, PagePool};

/// The tests take turns: each counts what the hardware has.
static ALONE: Mutex<()> = Mutex::new(());

/// Nothing a `Device` keeps for itself keeps it alive, and what one takes of the
/// device is missing for another opened on it, until it is gone.
#[test]
fn a_gpu_goes_with_its_last_owner_and_shares_the_device() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const SIZE: usize = 64 << 20;
        let limit = device.memory().1;
        let settings = || DeviceSettings { memory: Some(limit), ..DeviceSettings::default() };
        let first = Device::open(device.info(), settings()).unwrap();
        let second = Device::open(device.info(), settings()).unwrap();
        let before = second.memory().0;
        let target = first.alloc_exact(4 * SIZE).unwrap();
        // (Other programs may take or give a little meanwhile.)
        assert!(second.memory().0 + 4 * SIZE <= before + SIZE / 2);
        first.stream_behind(&target, &[0..5, 8..9], None, |_| ()).unwrap();
        let weak = Arc::downgrade(&first);
        drop((target, first));
        assert!(weak.upgrade().is_none(), "the device is kept alive by itself");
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
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const SIZE: usize = 64 << 20;
        let settings = DeviceSettings { memory: Some(8 * SIZE), ..DeviceSettings::default() };
        let device = Device::open(device.info(), settings).unwrap();
        let before = device.available();
        let buffer = device.alloc_exact(2 * SIZE).unwrap();
        assert!(device.available() + 2 * SIZE <= before);
        drop(buffer);
        assert!(device.available() + 2 * SIZE <= before, "nobody waited for the work yet");
        device.synchronize().unwrap();
        assert!(device.available() + SIZE / 2 >= before);
        assert!(device.alloc_exact(16 * SIZE).is_err());
        let pinned = device.pinned(SIZE).unwrap();
        if device.info().unified_memory {
            assert!(device.available() + SIZE <= before);
        }
        drop(pinned);
    });
}

/// The limit holds when several threads allocate at once.
#[test]
fn a_limit_holds_for_threads_that_allocate_together() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const SIZE: usize = 16 << 20;
        let settings = DeviceSettings { memory: Some(4 * SIZE), ..DeviceSettings::default() };
        let device = Device::open(device.info(), settings).unwrap();
        for _ in 0..20 {
            let start = std::sync::Barrier::new(8);
            let held: Vec<_> = std::thread::scope(|scope| {
                let allocate = || {
                    start.wait();
                    device.alloc_exact(SIZE).ok()
                };
                let threads: Vec<_> = (0..8).map(|_| scope.spawn(allocate)).collect();
                threads.into_iter().filter_map(|thread| thread.join().unwrap()).collect()
            });
            assert!((1..=3).contains(&held.len()), "{} buffers within a limit of four less a margin", held.len());
            drop(held);
            device.synchronize().unwrap();
        }
    });
}

/// Memory dropped after a wait began counts until a later one, however many
/// threads were waiting.
#[test]
fn threads_that_wait_together_give_memory_back_once() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const SIZE: usize = 16 << 20;
        let settings = DeviceSettings { memory: Some(64 * SIZE), ..DeviceSettings::default() };
        let device = Device::open(device.info(), settings).unwrap();
        let before = device.available();
        for _ in 0..10 {
            let first = device.alloc_exact(SIZE).unwrap();
            let second = device.alloc_exact(SIZE).unwrap();
            drop(first);
            let start = std::sync::Barrier::new(4);
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    scope.spawn(|| {
                        start.wait();
                        device.synchronize().unwrap();
                    });
                }
            });
            assert!(device.available() + SIZE <= before, "memory that is held counts as free");
            drop(second);
            device.synchronize().unwrap();
            assert!(device.available() + SIZE / 2 >= before);
        }
    });
}

/// Pages that no cache uses give their memory back when asked, and those in
/// use stay as they are.
#[test]
fn a_pool_gives_unused_chunks_back() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const PAGE: usize = 8 << 20;
        let settings = DeviceSettings { memory: Some(1 << 30), ..DeviceSettings::default() };
        let device = Device::open(device.info(), settings).unwrap();
        let before = device.available();
        let pool = PagePool::new(&device, PAGE, 0).unwrap();
        let mut pages: Vec<_> = (0..12).map(|_| pool.page().unwrap()).collect();
        assert!(pages.iter().all(|page| page.on_device()));
        assert!(device.available() + 12 * PAGE <= before);
        assert_eq!(pool.trim(), 0);
        // Of three chunks of four pages one stays, for its last page.
        pages.truncate(1);
        assert_eq!(pool.trim(), 8 * PAGE);
        device.synchronize().unwrap();
        assert!(device.available() + 5 * PAGE >= before);
        drop(pages);
        assert_eq!(pool.trim(), 4 * PAGE);
        assert_eq!(pool.trim(), 0);
        assert!(pool.page().unwrap().on_device());
    });
}
