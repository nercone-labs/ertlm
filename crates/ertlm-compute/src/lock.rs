use std::sync::{Mutex, MutexGuard, PoisonError};

/// Locks that outlive a panic of another thread: what this crate keeps
/// behind a lock is consistent between statements.
pub(crate) trait Locked<T> {
    fn locked(&self) -> MutexGuard<'_, T>;
}

impl<T> Locked<T> for Mutex<T> {
    fn locked(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
