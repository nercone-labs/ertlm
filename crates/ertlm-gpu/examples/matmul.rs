//! Time a matrix product: `matmul ROWS COLUMNS N [TYPE]` multiplies a random
//! matrix of ROWS x COLUMNS (ggml type id TYPE, default 8: Q8_0) by N vectors.

#[cfg(any(feature = "hip", feature = "cuda"))]
use std::sync::Arc;
#[cfg(any(feature = "hip", feature = "cuda"))]
use std::time::Instant;

#[cfg(any(feature = "hip", feature = "cuda"))]
use ertlm_gpu::{DeviceBuffer, GPU};

#[cfg(any(feature = "hip", feature = "cuda"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let number = |i: usize, default: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let (rows, columns, n, element_type) = (number(1, 4096), number(2, 2048), number(3, 2048), number(4, 8) as u32);
    let gpu: Arc<GPU> = GPU::open(0).unwrap();
    assert!(rows > 0 && columns > 0 && n > 0);
    let (elements, bytes) = match element_type {
        8 => (32usize, 34usize),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        1 | 30 => (1, 2),
        _ => panic!("type {element_type} is not timed here"),
    };
    assert!(columns.is_multiple_of(elements));
    let row_bytes: usize = columns / elements * bytes;
    let mut data: Vec<u8> = vec![0; rows * row_bytes];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i.wrapping_mul(2654435761) >> 13) as u8;
    }
    if matches!(element_type, 12..=14) {
        for block in data.chunks_exact_mut(bytes) {
            if element_type == 14 {
                block[208..].copy_from_slice(&0x1000u16.to_le_bytes());
            } else {
                block[..4].copy_from_slice(&[0, 0x14, 0, 0x18]);
            }
        }
    } else if element_type == 8 {
        // Small f16 scales (0x2000 = 2^-7) so that values stay finite.
        for block in data.chunks_mut(34) {
            block[0] = 0x00;
            block[1] = 0x20;
        }
    } else {
        for half in data.chunks_mut(2) {
            half[1] &= 0x3b;
        }
    }
    // Copies enough to overflow the GPU's caches, used in turn, so that
    // small matrices are timed from memory.
    let copies: usize = (256 << 20) / data.len() + 1;
    let ws: Vec<DeviceBuffer> = (0..copies).map(|_| gpu.upload(&data).unwrap()).collect();
    let x: Vec<f32> = (0..n * columns).map(|i| ((i * 31) % 997) as f32 / 997.0 - 0.5).collect();
    let xb: DeviceBuffer = gpu.upload_f32(&x).unwrap();
    let mut out: DeviceBuffer = gpu.zeros(n * rows * 4).unwrap();
    for round in 0..2 {
        let repeats: usize = if round == 0 { 1 } else { 10.max(copies) };
        gpu.synchronize().unwrap();
        let started: Instant = Instant::now();
        for i in 0..repeats {
            gpu.matmul(element_type, &ws[i % copies], rows, columns, row_bytes, &xb, n, &mut out).unwrap();
        }
        gpu.synchronize().unwrap();
        let seconds: f64 = started.elapsed().as_secs_f64() / repeats as f64;
        if round == 1 {
            println!(
                "type {element_type} {rows} x {columns} by {n}: {:.3} ms ({:.1} TFLOPS, {:.0} GB/s)",
                seconds * 1e3,
                2.0 * rows as f64 * columns as f64 * n as f64 / seconds / 1e12,
                data.len() as f64 / seconds / 1e9
            );
        }
    }
}

#[cfg(not(any(feature = "hip", feature = "cuda")))]
fn main() {
    eprintln!("built without a GPU platform: build with --features hip or --features cuda");
    std::process::exit(2);
}
