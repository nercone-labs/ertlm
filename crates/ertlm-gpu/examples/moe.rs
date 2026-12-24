//! Time routed experts: `moe EXPERTS N [TOP HIDDEN FF]` runs N tokens, each
//! routed to TOP of EXPERTS Q8_0 SwiGLU experts (HIDDEN -> FF -> HIDDEN).
//! With `ERTLM_COPY_MIB=M` set, each call runs alongside a copy of M MiB
//! from pinned host memory on the side stream (as experts are copied while
//! a model runs), and the copy's own time is printed too.

#[cfg(any(feature = "hip", feature = "cuda"))]
use std::sync::Arc;
#[cfg(any(feature = "hip", feature = "cuda"))]
use std::time::Instant;

#[cfg(any(feature = "hip", feature = "cuda"))]
use ertlm_gpu::{DeviceBuffer, ExpertJob, ExpertShape, GPU};

#[cfg(any(feature = "hip", feature = "cuda"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let number = |i: usize, default: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let (experts, n, top, hidden, ff) =
        (number(1, 256), number(2, 2048), number(3, 8), number(4, 2048), number(5, 512));
    let gpu: Arc<GPU> = GPU::open(0).unwrap();
    let blocks = |rows: usize, columns: usize, seed: usize| -> Vec<u8> {
        let mut data: Vec<u8> = vec![0; rows * columns / 32 * 34];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i + seed).wrapping_mul(2654435761) >> 13) as u8;
        }
        // Small f16 scales (0x2000 = 2^-7) so that values stay finite.
        for block in data.chunks_mut(34) {
            block[0] = 0x00;
            block[1] = 0x20;
        }
        data
    };
    let weights: Vec<[DeviceBuffer; 3]> = (0..experts)
        .map(|e| {
            [
                gpu.upload(&blocks(ff, hidden, 3 * e)).unwrap(),
                gpu.upload(&blocks(ff, hidden, 3 * e + 1)).unwrap(),
                gpu.upload(&blocks(hidden, ff, 3 * e + 2)).unwrap(),
            ]
        })
        .collect();
    // Token t picks experts (t * 7 + k * 31 + t / 3) % experts, k < top, distinct.
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); experts];
    let mut targets: Vec<Vec<usize>> = vec![Vec::new(); experts];
    for t in 0..n {
        let mut picked: Vec<usize> = Vec::with_capacity(top);
        let mut k: usize = 0;
        while picked.len() < top.min(experts) {
            let e: usize = (t * 7 + k * 31 + t / 3) % experts;
            k += 1;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        for (slot, e) in picked.into_iter().enumerate() {
            rows[e].push(t);
            targets[e].push(t * top + slot);
        }
    }
    let jobs: Vec<ExpertJob<'_>> = (0..experts)
        .filter(|e| !rows[*e].is_empty())
        .map(|e| ExpertJob {
            gate: &weights[e][0],
            up: &weights[e][1],
            down: &weights[e][2],
            offsets: [0, 0, 0],
            rows: &rows[e],
            targets: &targets[e],
        })
        .collect();
    let x: Vec<f32> = (0..n * hidden).map(|i| ((i * 31) % 997) as f32 / 997.0 - 0.5).collect();
    let xb: DeviceBuffer = gpu.upload_f32(&x).unwrap();
    let mut out: DeviceBuffer = gpu.zeros(n * top * hidden * 4).unwrap();
    let shape = ExpertShape { hidden, ff, gate_type: 8, down_type: 8 };
    let copy_bytes: usize =
        std::env::var("ERTLM_COPY_MIB").ok().and_then(|m| m.parse::<usize>().ok()).unwrap_or(0) << 20;
    let copy: Option<(ertlm_gpu::PinnedBuffer, DeviceBuffer)> =
        (copy_bytes > 0).then(|| (gpu.pinned(copy_bytes).unwrap(), gpu.zeros(copy_bytes).unwrap()));
    if let Some((source, target)) = &copy {
        gpu.synchronize().unwrap();
        let started: Instant = Instant::now();
        gpu.copy_behind(target, 0, source, 0, copy_bytes, None).unwrap().synchronize().unwrap();
        let seconds: f64 = started.elapsed().as_secs_f64();
        println!(
            "copy alone: {} MiB in {:.3} ms ({:.1} GB/s)",
            copy_bytes >> 20,
            seconds * 1e3,
            copy_bytes as f64 / seconds / 1e9
        );
    }
    for round in 0..2 {
        let repeats: usize = if round == 0 { 1 } else { 10 };
        gpu.synchronize().unwrap();
        let started: Instant = Instant::now();
        let mut copies: Vec<ertlm_gpu::GPUEvent> = Vec::new();
        for _ in 0..repeats {
            if let Some((source, target)) = &copy {
                copies.push(gpu.copy_behind(target, 0, source, 0, copy_bytes, None).unwrap());
            }
            gpu.moe_experts(shape, &jobs, &xb, n, None, &mut out, n * top).unwrap();
        }
        gpu.synchronize().unwrap();
        for c in copies {
            c.synchronize().unwrap();
        }
        let seconds: f64 = started.elapsed().as_secs_f64() / repeats as f64;
        if round == 1 {
            let flops: f64 = 2.0 * 3.0 * (n * top) as f64 * hidden as f64 * ff as f64;
            println!(
                "{experts} experts, {n} tokens x {top}, {hidden} -> {ff}: {:.3} ms ({:.1} TFLOPS)",
                seconds * 1e3,
                flops / seconds / 1e12
            );
        }
    }
}

#[cfg(not(any(feature = "hip", feature = "cuda")))]
fn main() {
    eprintln!("built without a GPU platform: build with --features hip or --features cuda");
    std::process::exit(2);
}
