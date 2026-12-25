//! Throughput of `HostKernels::matmul` on one tensor of a real model, for a
//! number of tokens and threads.
//!
//! `matmul MODEL.gguf TENSOR TOKENS THREADS`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use ertlm::gguf::GGUFSplit;
use ertlm::{HostKernels, Matrix, Weights};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let split: Arc<GGUFSplit> = Arc::new(GGUFSplit::open(&PathBuf::from(&args[1])).expect("model"));
    let info = split.tensor(&args[2]).expect("tensor").info.clone();
    let (columns, rows) = (info.columns() as usize, info.rows() as usize);
    let weights: Weights = Weights::new(split).expect("weights");
    let m: Matrix = weights.matrix(&args[2], columns, rows).expect("matrix");
    let n: usize = args[3].parse().unwrap();
    let kernels: HostKernels = HostKernels::new(args[4].parse().unwrap());
    let x: Vec<f32> = (0..n * columns).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
    let mut out: Vec<f32> = vec![0.0; n * rows];
    kernels.matmul(&m, &x, n, &mut out);
    let repeats: usize = 5;
    let started: Instant = Instant::now();
    for _ in 0..repeats {
        kernels.matmul(&m, &x, n, &mut out);
    }
    let seconds: f64 = started.elapsed().as_secs_f64() / repeats as f64;
    println!(
        "{} {} {rows}x{columns}, {n} tokens, {} threads: {:.1} ms, {:.0} G multiply-adds/s, {:.1} GB/s of weights",
        args[2],
        m.element_type.name(),
        kernels.threads(),
        seconds * 1e3,
        (rows * columns * n) as f64 / seconds / 1e9,
        m.bytes().len() as f64 / seconds / 1e9
    );
}
