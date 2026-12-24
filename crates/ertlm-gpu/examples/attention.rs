//! Time the paged attention: `attention HEADS KV_HEADS HEAD_DIM CONTEXT N
//! [f16|q8] [BLOCK TOP]` attends N new tokens after CONTEXT cached
//! positions; with BLOCK and TOP, each token keeps TOP blocks of BLOCK.

#[cfg(any(feature = "hip", feature = "cuda"))]
use std::sync::Arc;
#[cfg(any(feature = "hip", feature = "cuda"))]
use std::time::Instant;

#[cfg(any(feature = "hip", feature = "cuda"))]
use ertlm_gpu::{AttentionShape, BlockSelection, DeviceBuffer, GPU, KVType, PagePool, PagedKV};

#[cfg(any(feature = "hip", feature = "cuda"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let number = |i: usize, default: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let (heads, kv_heads, head_dim, context, n) =
        (number(1, 24), number(2, 4), number(3, 256), number(4, 8192), number(5, 1));
    let kv_type: KVType = if args.get(6).map(String::as_str) == Some("q8") { KVType::Q8 } else { KVType::F16 };
    let (block, top) = (number(7, 0), number(8, 0));
    let gpu: Arc<GPU> = GPU::open(0).unwrap();
    let width: usize = kv_heads * head_dim;
    let pool = PagePool::new(&gpu, kv_type.page_bytes(width).unwrap(), 1 << 30).unwrap();
    let mut cache: PagedKV = PagedKV::new(&pool, kv_type, width).unwrap();
    let chunk: usize = 4096;
    let mut filled: usize = 0;
    while filled < context + n {
        let rows: usize = chunk.min(context + n - filled);
        let values: Vec<f32> = (0..rows * width).map(|i| ((i * 7919 + filled) % 1000) as f32 / 1000.0 - 0.5).collect();
        let b: DeviceBuffer = gpu.upload_f32(&values).unwrap();
        cache.append(&b, &b, rows).unwrap();
        filled += rows;
    }
    let query_gate: Vec<f32> = (0..n * heads * 2 * head_dim).map(|i| ((i * 31) % 997) as f32 / 997.0 - 0.5).collect();
    let q: DeviceBuffer = gpu.upload_f32(&query_gate).unwrap();
    let mut out: DeviceBuffer = gpu.zeros(n * heads * head_dim * 4).unwrap();
    let selection: Option<BlockSelection> = (block > 0).then(|| {
        let mut counts: Vec<usize> = Vec::new();
        let mut lists: Vec<i32> = Vec::new();
        for t in 0..n {
            let visible: usize = (context + t + 1) / block;
            let kept: Vec<i32> =
                (0..visible).filter(|b| (b * 2654435761) % visible.max(1) < top).map(|b| b as i32).take(top).collect();
            counts.push(kept.len());
            lists.extend(kept.iter().copied().chain(std::iter::repeat(-1)).take(top));
        }
        BlockSelection::upload(&gpu, &counts, &lists, top, block, context).unwrap()
    });
    let shape = AttentionShape { n, start: context, heads, kv_heads, head_dim };
    let (device, host) = cache.pages();
    for round in 0..2 {
        let repeats: usize = if round == 0 { 1 } else { 10 };
        gpu.synchronize().unwrap();
        let started: Instant = Instant::now();
        for _ in 0..repeats {
            cache.attention(&q, shape, selection.as_ref(), &mut out).unwrap();
        }
        gpu.synchronize().unwrap();
        let seconds: f64 = started.elapsed().as_secs_f64() / repeats as f64;
        if round == 1 {
            let kv_bytes: f64 =
                (context + n) as f64 * width as f64 * 2.0 * if kv_type == KVType::F16 { 2.0 } else { 1.0625 };
            println!(
                "{kv_type:?} heads {heads}/{kv_heads} dim {head_dim} context {context} n {n}: {:.3} ms ({:.0} GB/s of cache, pages {device} device {host} host)",
                seconds * 1e3,
                kv_bytes / seconds / 1e9
            );
        }
    }
}

#[cfg(not(any(feature = "hip", feature = "cuda")))]
fn main() {
    eprintln!("built without a GPU platform: build with --features hip or --features cuda");
    std::process::exit(2);
}
