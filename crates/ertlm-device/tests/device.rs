//! What several `Device`s opened on one piece of hardware share. In a process of its own: other tests
//! would take memory of the device meanwhile.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use common::Fixture;
use ertlm_device::{BackendKind, Device, DeviceSettings, MemoryStatus, PagePool};

/// The tests take turns: each counts what the hardware has.
static ALONE: Mutex<()> = Mutex::new(());

/// Nothing a `Device` keeps for itself keeps it alive, and what one takes of the
/// device is missing for another opened on it, until it is gone.
#[test]
fn a_gpu_goes_with_its_last_owner_and_shares_the_device() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const SIZE: usize = 64 << 20;
        // (Memory of the host counts as taken there only once it is written to.)
        let (free, limit) = device.memory();
        let limit = if device.info().unified_memory { free / 2 } else { limit };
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

/// A device that uses the host's memory leaves what other programs hold of it.
#[test]
fn the_hosts_memory_is_free_as_far_as_nobody_holds_it() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        if ![BackendKind::CPU, BackendKind::Metal].contains(&device.info().backend) {
            return;
        }
        let Some(host) = MemoryStatus::of_host() else { return };
        // (Other programs may take or give a little meanwhile.)
        assert!(device.memory().0 as u64 <= host.available + (256 << 20));
        assert!(device.available() < device.memory().0);
    });
}

/// Cache pages stop at the floor, where a card goes on in memory of the host:
/// other work still finds memory.
#[test]
fn pages_leave_what_the_floor_keeps() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const FLOOR: usize = 96 << 20;
        let settings = DeviceSettings { memory: Some(512 << 20), ..DeviceSettings::default() };
        let device = Device::open(device.info(), settings).unwrap();
        let pool = PagePool::new(&device, 4 << 20, FLOOR).unwrap();
        let mut pages = Vec::new();
        for _ in 0..256 {
            match pool.page() {
                Ok(page) => pages.push(page),
                Err(error) => {
                    assert!(device.info().unified_memory && error.is_out_of_memory(), "{error}");
                    break;
                }
            }
        }
        assert!(pages.len() > 32 && pages[0].on_device());
        assert_eq!(pages.len() == 256, !device.info().unified_memory);
        assert!(device.available() >= FLOOR);
        assert!(device.alloc(FLOOR / 2).is_ok());
    });
}

/// Memory that one pool took and no page uses is there for the pages of another.
#[test]
fn pages_find_the_memory_that_other_pools_left_unused() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const FLOOR: usize = 32 << 20;
        let settings = DeviceSettings { memory: Some(512 << 20), ..DeviceSettings::default() };
        let device = Device::open(device.info(), settings).unwrap();
        let first = PagePool::new(&device, 4 << 20, FLOOR).unwrap();
        // (As many as it gets memory of the device for.)
        let filled: Vec<_> = (0..128).map_while(|_| first.page().ok().filter(|page| page.on_device())).collect();
        assert!(filled.len() > 64 && device.available() < FLOOR + (32 << 20));
        drop(filled);
        let unused = Arc::downgrade(&first);
        device.set_reclaim(Some(Box::new(move |_| {
            unused.upgrade().inspect(|pool| {
                pool.trim();
            });
        })));
        let second = PagePool::new(&device, 2 << 20, FLOOR).unwrap();
        assert_eq!(second.page().unwrap().on_device(), device.info().unified_memory);
    });
}

/// Nobody is asked to give memory up for what never fits, and for the rest only when
/// nothing else is left: what uploads went through goes first.
#[test]
fn memory_is_taken_from_others_last() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    Fixture::each(|device| {
        const LIMIT: usize = 512 << 20;
        let settings = DeviceSettings { memory: Some(LIMIT), ..DeviceSettings::default() };
        let device = Device::open(device.info(), settings).unwrap();
        let asked = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&asked);
        device.set_reclaim(Some(Box::new(move |_| {
            counter.fetch_add(1, Ordering::Relaxed);
        })));
        assert!(device.alloc_exact(LIMIT).is_err_and(|error| error.is_out_of_memory()));
        assert_eq!(asked.load(Ordering::Relaxed), 0);
        let room = device.available();
        let target = device.alloc(128 << 20).unwrap();
        target.write_bytes_at(0, &vec![1; 40 << 20]).unwrap();
        device.stream_behind(&target, &[0..5, Device::STREAM_PART..Device::STREAM_PART + 5], None, |_| ()).unwrap();
        drop(target);
        let whole = device.alloc_exact(room).unwrap();
        assert_eq!(asked.load(Ordering::Relaxed), 0);
        assert!(device.alloc_exact(room / 2).is_err());
        assert_eq!(asked.load(Ordering::Relaxed), 1);
        drop(whole);
        // Uploads go on.
        let target = device.alloc(4 << 20).unwrap();
        target.write_bytes_at(0, &vec![7; 4 << 20]).unwrap();
        assert!(target.download().unwrap().iter().all(|byte| *byte == 7));
    });
}
