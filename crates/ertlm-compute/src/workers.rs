use std::sync::Mutex;

use ertlm_device::Device;

use crate::lock::Locked;

/// Threads for what the host does itself, beside kernels: decoding rows,
/// routing tokens, writing weights to memory that a device copies from.
///
/// They start with each piece of work and end with it. That takes a tenth of a
/// millisecond, so work that is shorter should be done at once; and nobody can come
/// to wait for others in the middle of it.
#[derive(Clone, Debug)]
pub struct Workers {
    threads: usize,
}

impl Workers {
    /// As many as asked for, or one for each core.
    pub fn new(threads: Option<usize>) -> Workers {
        Workers { threads: threads.unwrap_or_else(Device::usual_threads).max(1) }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Calls `f` for every item, by several threads which take them in turn. A
    /// panic of one of them goes on here.
    pub fn each<T: Send>(&self, items: impl IntoIterator<Item = T, IntoIter: Send>, f: impl Fn(T) + Sync) {
        let items = items.into_iter();
        let count = items.size_hint().1.unwrap_or(usize::MAX).min(self.threads);
        if count <= 1 {
            return items.for_each(f);
        }
        let items = Mutex::new(items);
        let work = || {
            loop {
                let item = items.locked().next();
                let Some(item) = item else { return };
                f(item);
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..count {
                scope.spawn(work);
            }
            work();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_item_is_taken_once() {
        for threads in [1, 3, 64] {
            let workers = Workers::new(Some(threads));
            for count in [0usize, 1, 2, 100] {
                let mut values = vec![0usize; count];
                workers.each(values.iter_mut().enumerate(), |(i, value)| *value += i + 1);
                assert_eq!(values, (1..=count).collect::<Vec<_>>());
            }
        }
    }
}
