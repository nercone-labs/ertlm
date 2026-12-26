//! Throughput of a matrix product with one tensor of a real model, for a number
//! of tokens, on a device (`cpu`, `gpu`, …).
//!
//! `matmul MODEL.gguf TENSOR TOKENS DEVICE`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use ertlm::gguf::GGUFSplit;
use ertlm::{Backend, DeviceChoice, DeviceOptions, Matrix, Weights};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, tensor, tokens, device] = args.as_slice() else {
        eprintln!("usage: matmul MODEL.gguf TENSOR TOKENS DEVICE");
        std::process::exit(2);
    };
    let split: Arc<GGUFSplit> = Arc::new(GGUFSplit::open(&PathBuf::from(model)).expect("model"));
    let info = split.tensor(tensor).expect("tensor").info.clone();
    let (columns, rows) = (info.columns() as usize, info.rows() as usize);
    let weights: Weights = Weights::new(split).expect("weights");
    let m: Matrix = weights.matrix(tensor, columns, rows).expect("matrix");
    let n: usize = tokens.parse().expect("tokens");
    let choice: DeviceChoice = DeviceChoice::parse(device).expect("device");
    let backend: Backend = Backend::open(choice, DeviceOptions::default()).expect("device");
    let x: Vec<f32> = (0..n * columns).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
    let (weight, x) = (backend.weight(&m).expect("weight"), backend.tensor(&x).expect("input"));
    let mut out = backend.output(n * rows).expect("output");
    let mut run = |repeats: usize| -> f64 {
        let started: Instant = Instant::now();
        for _ in 0..repeats {
            backend.matmuls(&x, n, &mut [(&weight, &mut out)]).expect("product");
        }
        backend.finish_pass().expect("product");
        started.elapsed().as_secs_f64() / repeats as f64
    };
    run(3);
    let seconds: f64 = run(20);
    println!(
        "{tensor} {} {rows}x{columns}, {n} tokens on {}: {:.2} ms, {:.0} G multiply-adds/s, {:.1} GB/s of weights",
        m.element_type.name(),
        backend.name(),
        seconds * 1e3,
        (rows * columns * n) as f64 / seconds / 1e9,
        m.bytes().len() as f64 / seconds / 1e9
    );
}
