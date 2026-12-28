use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;
use std::time::Duration;

use crate::lock::Locked;

/// The calls of every operation and their time. Printed when dropped.
#[derive(Default)]
pub(crate) struct Profile {
    table: Mutex<HashMap<&'static str, (u64, Duration)>>,
}

impl Profile {
    pub fn add(&self, name: &'static str, time: Duration) {
        let mut table = self.table.locked();
        let (calls, total) = table.entry(name).or_default();
        *calls += 1;
        *total += time;
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        let table = self.table.locked();
        let mut rows: Vec<(&str, u64, f64)> =
            table.iter().map(|(name, (calls, time))| (*name, *calls, time.as_secs_f64())).collect();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        let total: f64 = rows.iter().map(|row| row.2).sum();
        // (Nobody may read it any more: that is no reason to panic while dropping.)
        let mut out = std::io::stderr().lock();
        let _ = writeln!(out, "{:24} {:>10} {:>10} {:>10} {:>6}", "operation", "calls", "seconds", "ms/call", "%");
        for (name, calls, seconds) in rows {
            let (each, share) = (seconds * 1e3 / calls as f64, 100.0 * seconds / total);
            let _ = writeln!(out, "{name:24} {calls:>10} {seconds:>10.3} {each:>10.3} {share:>6.1}");
        }
    }
}
