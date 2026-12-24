//! The benchmark harness: no dependencies, configured from the environment.
//!
//! | Variable | Default | |
//! |---|---|---|
//! | `ERTLM_BENCH_TIME` | `1` | Seconds each case is measured for |
//! | `ERTLM_BENCH_FORMAT` | `table` | `table`, or `json` (one object per line) |
//! | `ERTLM_BENCH_ONLY` | | Run only the cases whose `group/case` name contains this |
//! | `ERTLM_BENCH_DEVICE` | `cpu` | Where the model benchmarks run (`cpu`, `gpu`, `gpu:N`) |
//!
//! A case is a closure run repeatedly for the configured time after one
//! warm-up call. For short operations, each sample times a batch to
//! amortize clock granularity. Report median time per call across samples.

#![allow(dead_code)]

use std::hint::black_box;
use std::time::{Duration, Instant};

/// One benchmark program's cases.
pub struct Bench {
    group: String,
    time: Duration,
    json: bool,
    only: Option<String>,
}

/// How much work one call of a case does, for a rate.
#[derive(Clone, Copy)]
pub enum Work {
    None,
    Bytes(u64),
    Elements(u64),
    Tokens(u64),
}

impl Bench {
    pub fn new(group: &str) -> Bench {
        let time: f64 = std::env::var("ERTLM_BENCH_TIME").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
        Bench {
            group: group.to_string(),
            time: Duration::try_from_secs_f64(time.max(0.001)).unwrap_or(Duration::from_secs(1)),
            json: std::env::var("ERTLM_BENCH_FORMAT").is_ok_and(|f| f == "json"),
            only: std::env::var("ERTLM_BENCH_ONLY").ok().filter(|o| !o.is_empty()),
        }
    }

    /// Whether `case` is selected by `ERTLM_BENCH_ONLY`.
    pub fn wants(&self, case: &str) -> bool {
        self.only.as_ref().is_none_or(|o| format!("{}/{case}", self.group).contains(o.as_str()))
    }

    /// Time `f`, which does `work` per call.
    pub fn run<R>(&self, case: &str, work: Work, mut f: impl FnMut() -> R) {
        if !self.wants(case) {
            return;
        }
        // Individual row products can be shorter than two clock ticks.
        // Calibrate separately so that even the shortest measurements
        // contain at least three equally sized batches.
        let mut calls = 1usize;
        let target = (self.time / 20).min(Duration::from_micros(100));
        loop {
            let start = Instant::now();
            for _ in 0..calls {
                black_box(f());
            }
            if start.elapsed() >= target || calls >= 1 << 20 {
                break;
            }
            calls *= 2;
        }
        let mut samples: Vec<f64> = Vec::new();
        let started: Instant = Instant::now();
        while started.elapsed() < self.time || samples.len() < 3 {
            let t: Instant = Instant::now();
            for _ in 0..calls {
                black_box(f());
            }
            samples.push(t.elapsed().as_secs_f64() / calls as f64);
        }
        samples.sort_by(f64::total_cmp);
        let median: f64 = samples[samples.len() / 2];
        let (rate, unit): (f64, &str) = match work {
            Work::None => (0.0, ""),
            Work::Bytes(b) => (b as f64 / median / 1e9, "GB/s"),
            Work::Elements(e) => (e as f64 / median / 1e9, "G elements/s"),
            Work::Tokens(t) => (t as f64 / median, "tokens/s"),
        };
        if self.json {
            println!(
                "{{\"group\":\"{}\",\"case\":\"{case}\",\"median_seconds\":{median:e},\"samples\":{},\"calls_per_sample\":{calls},\"rate\":{rate},\"unit\":\"{unit}\"}}",
                self.group,
                samples.len()
            );
        } else if unit.is_empty() {
            println!("{:<10} {:<56} {:>12.6} ms", self.group, case, median * 1e3);
        } else {
            println!("{:<10} {:<56} {:>12.6} ms {:>10.2} {unit}", self.group, case, median * 1e3, rate);
        }
    }
}

/// Deterministic pseudo-random values.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    }

    pub fn values(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}
