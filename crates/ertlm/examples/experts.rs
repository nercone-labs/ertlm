//! Throughput of the CPU's routed experts (`CPUBackend::experts`) on one
//! layer of a real model: `count` experts, one token each, as a step of
//! generation computes the experts the GPU does not hold.
//!
//! `experts MODEL.gguf PREFIX HIDDEN FF EXPERTS COUNT THREADS`
//! (for example `blk.0.ffn 2048 512 256 6 12`)

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use ertlm::gguf::GGUFSplit;
use ertlm::moe::ExpertMatrices;
use ertlm::{CPUBackend, CPUKernels, Weights};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let number = |i: usize| -> usize { args[i].parse().expect("a number") };
    let split: Arc<GGUFSplit> = Arc::new(GGUFSplit::open(&PathBuf::from(&args[1])).expect("model"));
    let weights: Weights = Weights::new(split).expect("weights");
    let (hidden, ff, experts, count, threads) = (number(3), number(4), number(5), number(6), number(7));
    let all: Vec<ExpertMatrices> = ExpertMatrices::load(&weights, &args[2], hidden, ff, experts).expect("experts");
    let cpu: CPUBackend = CPUBackend::new(CPUKernels::new(threads));
    let x: Vec<f32> = (0..hidden).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
    let token: [(usize, usize); 1] = [(0, 0)];
    // Every expert once first: its pages mapped, as in a model that has run
    // (a first touch costs page faults that a running model does not pay).
    for e in &all {
        let _ = cpu.experts(&[(e, &token[..])], &x, None);
    }
    let repeats: usize = 50;
    let mut seconds: f64 = 0.0;
    for r in 0..repeats + 1 {
        // Different experts each time, as the routes of successive tokens
        // (none cached from the last call).
        let jobs: Vec<(&ExpertMatrices, &[(usize, usize)])> =
            (0..count).map(|i| (&all[(r * count + i) * 7 % experts], &token[..])).collect();
        let started: Instant = Instant::now();
        let _ = cpu.experts(&jobs, &x, None);
        if r > 0 {
            seconds += started.elapsed().as_secs_f64();
        }
    }
    let seconds: f64 = seconds / repeats as f64;
    let bytes: usize = all[0].bytes() * count;
    println!(
        "{count} experts of {} MB, 1 token, {threads} threads: {:.3} ms, {:.1} GB/s",
        all[0].bytes() >> 20,
        seconds * 1e3,
        bytes as f64 / seconds / 1e9
    );
}
