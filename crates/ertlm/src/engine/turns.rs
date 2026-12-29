use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

/// A lock granted in the order it was asked for: the requests running at once
/// take one step each in turn.
pub(super) struct FairLock {
    tickets: Mutex<(u64, u64)>,
    turn: Condvar,
}

pub(super) struct FairGuard<'a> {
    lock: &'a FairLock,
}

/// One of the requests that `count` counts, while held.
pub(super) struct Running<'a> {
    count: &'a AtomicUsize,
}

impl<'a> Running<'a> {
    pub fn one_of(count: &'a AtomicUsize) -> Running<'a> {
        count.fetch_add(1, Ordering::Relaxed);
        Running { count }
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Ordering::Relaxed);
    }
}

impl FairLock {
    pub fn new() -> FairLock {
        FairLock { tickets: Mutex::new((0, 0)), turn: Condvar::new() }
    }

    /// Take a turn, and add the seconds it took to get it.
    pub fn lock_timed(&self, waited: &mut f64) -> FairGuard<'_> {
        let asked = Instant::now();
        let guard = self.lock();
        *waited += asked.elapsed().as_secs_f64();
        guard
    }

    pub fn lock(&self) -> FairGuard<'_> {
        let mut t = self.tickets.lock().unwrap_or_else(|e| e.into_inner());
        let mine: u64 = t.0;
        t.0 = t.0.wrapping_add(1);
        while t.1 != mine {
            t = self.turn.wait(t).unwrap_or_else(|e| e.into_inner());
        }
        FairGuard { lock: self }
    }
}

impl Drop for FairGuard<'_> {
    fn drop(&mut self) {
        let mut t = self.lock.tickets.lock().unwrap_or_else(|e| e.into_inner());
        t.1 = t.1.wrapping_add(1);
        self.lock.turn.notify_all();
    }
}
