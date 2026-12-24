//! Single-thread throughput of the integer kernels on a real model's
//! tensors: unpacking each weight type, and dot products against 8-bit
//! activations.
//!
//! `kernels MODEL.gguf`

use std::path::PathBuf;
use std::time::Instant;

use ertlm::gguf::GGUFSplit;
use ertlm::quant::{GGMLType, IntegerDot, Q8Activations, UnpackedRow};

fn main() {
    let path: PathBuf = PathBuf::from(std::env::args().nth(1).expect("MODEL.gguf"));
    let split: GGUFSplit = GGUFSplit::open(&path).expect("model");
    let dot: IntegerDot = IntegerDot::default();
    println!("avx2: {}", dot.features().avx2_fma);
    let mut seen: Vec<GGMLType> = Vec::new();
    for tensor in split.tensors() {
        let t: GGMLType = tensor.info.element_type;
        let wanted: bool = match std::env::args().nth(2) {
            Some(prefix) => tensor.info.name.starts_with(&prefix),
            None => !seen.contains(&t),
        };
        if !t.has_integer_dot() || !wanted || tensor.info.dimensions.len() != 2 {
            continue;
        }
        seen.push(t);
        let columns: usize = tensor.info.columns() as usize;
        let row_bytes: usize = tensor.info.row_bytes() as usize;
        let data: &[u8] = tensor.data();
        let rows: usize = (data.len() / row_bytes).min((256 << 20) / row_bytes);
        let x: Vec<f32> = (0..columns).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
        let a: Q8Activations = Q8Activations::quantize(&x, columns);
        // Read the rows once first, so the timing excludes page faults.
        let warm: u64 = data[..rows * row_bytes].iter().step_by(64).map(|b| *b as u64).sum();
        std::hint::black_box(warm);
        let mut w: UnpackedRow = UnpackedRow::default();
        let started: Instant = Instant::now();
        for r in 0..rows {
            dot.unpack_row(t, &data[r * row_bytes..(r + 1) * row_bytes], &mut w);
        }
        let unpack: f64 = started.elapsed().as_secs_f64();
        let started: Instant = Instant::now();
        let mut sink: f32 = 0.0;
        for _ in 0..rows {
            sink += dot.dot(&w, &a.vector(0));
        }
        let dots: f64 = started.elapsed().as_secs_f64();
        println!(
            "{:7} ({}) unpack {:6.2} GB/s | dot {:6.1} G multiply-adds/s ({sink:.1})",
            t.name(),
            tensor.info.name,
            (rows * row_bytes) as f64 / unpack / 1e9,
            (rows * columns) as f64 / dots / 1e9
        );
    }
}
