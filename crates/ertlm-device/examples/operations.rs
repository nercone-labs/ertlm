//! Measures operations at the sizes of common models on each GPU:
//!
//! ```bash
//! cargo run --release -p ertlm-device --example operations -- [BACKEND] [NAME]
//! ```
//!
//! `BACKEND` is one of `vulkan`, `cuda`, `hip` and `metal` (default: all),
//! and only operations whose name contains `NAME` run. The first call, which
//! compiles the kernels, is left out.

use std::sync::Arc;
use std::time::Instant;

use ertlm_device::{
    Activation, AttentionShape, BackendKind, DeltaNetArguments, DeltaNetShape, Device, DeviceBuffer, DeviceError,
    ExpertGate, ExpertJob, ExpertShape, ExpertWeights, GateActivation, KVType, PagePool, PagedKV,
};
use ertlm_quant::GGMLType;

/// Runs operations again and again on a GPU.
struct Bench {
    device: Arc<Device>,
    wanted: String,
}

impl Bench {
    const Q8_0: GGMLType = GGMLType::Q8_0;

    fn values(&self, count: usize) -> Result<DeviceBuffer, DeviceError> {
        let values: Vec<f32> = (0..count).map(|i| ((i * 7919) % 1000) as f32 * 0.002 - 1.0).collect();
        self.device.upload_f32(&values)
    }

    fn time(&self, name: &str, mut run: impl FnMut() -> Result<(), DeviceError>) -> Result<(), DeviceError> {
        if !name.contains(&self.wanted) {
            return Ok(());
        }
        let mut repeat = |times: usize| -> Result<f64, DeviceError> {
            let start = Instant::now();
            for _ in 0..times {
                run()?;
            }
            self.device.synchronize()?;
            Ok(start.elapsed().as_secs_f64() / times as f64)
        };
        repeat(1)?;
        // Many GPUs raise their clocks only after a second under load.
        let times = |seconds: f64, each: f64| (seconds / each).clamp(3.0, 50000.0) as usize;
        let each = repeat(3)?;
        let each = repeat(times(1.0, each))?;
        let times = times(0.15, each);
        println!("  {name:<40} {:>10.1} us", repeat(times)? * 1e6);
        Ok(())
    }

    fn elementwise(&self, n: usize) -> Result<(), DeviceError> {
        let (streams, hidden) = (4usize, 2048usize);
        let size = n * streams * hidden;
        let (y, weights, norm) = (self.values(size)?, self.values(n * streams)?, self.values(streams * hidden)?);
        let (mut x, mut out) = (self.values(size)?, self.values(size)?);
        self.time(&format!("add, {n} tokens"), || self.device.add(&mut x, &y, n * hidden))?;
        self.time(&format!("activate, {n} tokens"), || self.device.activate(&mut x, n * 320, 0.25, Activation::SiLU))?;
        self.time(&format!("rms_norm, {n} tokens"), || {
            self.device.rms_norm(&y, &norm, 1e-6, n * streams, hidden, streams, &mut out)
        })?;
        self.time(&format!("hyper_combine_norm, {n} tokens"), || {
            self.device.hyper_combine_norm(&mut x, &y, &weights, n, streams, hidden, &norm, 1e-6, &mut out)
        })
    }

    fn delta_net(&self, n: usize, value_heads: usize) -> Result<(), DeviceError> {
        let (key_heads, dim, taps) = (16usize, 128usize, 4usize);
        let channels = (2 * key_heads + value_heads) * dim;
        let (qkv, z) = (self.values(n * channels)?, self.values(n * value_heads * dim)?);
        let (alpha, beta) = (self.values(n * value_heads)?, self.values(n * value_heads)?);
        let (conv, norm) = (self.values(taps * channels)?, self.values(dim)?);
        let (a, dt_bias) = (self.device.upload_f32(&vec![-0.5; value_heads])?, self.values(value_heads)?);
        let mut history = self.device.zeros((taps - 1) * channels * 4)?;
        let mut state = self.device.zeros(value_heads * dim * dim * 4)?;
        let mut out = self.device.alloc(n * value_heads * dim * 4)?;
        self.time(&format!("delta_net, {n} tokens, {value_heads} heads"), || {
            let arguments = DeltaNetArguments {
                n,
                shape: DeltaNetShape {
                    key_heads,
                    value_heads,
                    key_dim: dim,
                    value_dim: dim,
                    conv_kernel: taps,
                    updates: 1,
                    decay_min: None,
                    eps: 1e-6,
                    gate: GateActivation::SiLU,
                },
                qkv: &qkv,
                z: &z,
                alpha: &alpha,
                beta: &beta,
                conv: &conv,
                a: &a,
                dt_bias: &dt_bias,
                norm: &norm,
            };
            self.device.delta_net(arguments, &mut history, &mut state, &mut out, None)
        })
    }

    fn attention(&self, n: usize, start: usize, [heads, kv_heads, head_dim]: [usize; 3]) -> Result<(), DeviceError> {
        let (width, positions) = (kv_heads * head_dim, start + n);
        let page = KVType::F16.page_bytes(width, false).ok_or_else(|| DeviceError::Argument("page size".into()))?;
        let mut cache = PagedKV::new(&PagePool::new(&self.device, page, 0)?, KVType::F16, width, false)?;
        let kv = self.values(positions * width)?;
        cache.append(&kv, &kv, positions)?;
        let query_gate = self.values(n * heads * 2 * head_dim)?;
        let mut out = self.device.alloc(n * heads * head_dim * 4)?;
        let shape = AttentionShape { n, start, heads, kv_heads, head_dim };
        self.time(&format!("attention, {n} of {positions}, {heads}/{kv_heads} heads of {head_dim}"), || {
            cache.attention(&query_gate, shape, None, &mut out)
        })
    }

    fn experts(&self, n: usize, count: usize, routed: usize) -> Result<(), DeviceError> {
        let (hidden, ff) = (2048usize, 512usize);
        let shape = ExpertShape { hidden, ff, gate_type: Bench::Q8_0, down_type: Bench::Q8_0 };
        let bytes = hidden * ff / 32 * 34;
        let weights = self.device.upload(&vec![0x11u8; count * 3 * bytes])?;
        // Each token goes to `routed` experts, one after another.
        let mut lists: Vec<(Vec<usize>, Vec<usize>)> = vec![Default::default(); count];
        for slot in 0..n * routed {
            let (rows, targets) = &mut lists[slot % count];
            rows.push(slot / routed);
            targets.push(slot);
        }
        let jobs: Vec<ExpertJob<'_>> = lists
            .iter()
            .enumerate()
            .filter(|(_, (rows, _))| !rows.is_empty())
            .map(|(e, (rows, targets))| {
                let offsets = [0, 1, 2].map(|part| (3 * e + part) * bytes);
                let weights = ExpertWeights { gate: &weights, up: &weights, down: &weights, offsets };
                ExpertJob { weights, rows, targets }
            })
            .collect();
        let x = self.values(n * hidden)?;
        let mut out = self.device.alloc(n * routed * hidden * 4)?;
        self.time(&format!("experts, {n} tokens, {routed} of {count}"), || {
            self.device.moe_experts(shape, &jobs, &x, n, ExpertGate::SwiGLU { limit: None }, &mut out, n * routed)
        })
    }

    fn copies(&self) -> Result<(), DeviceError> {
        const PIECE: usize = 1 << 20;
        let source = vec![0x11u8; 512 << 20];
        let target = self.device.alloc(source.len())?;
        self.time("write, 512 MiB", || target.write_bytes_at(0, &source))?;
        let pieces: Vec<_> = (0..source.len() / PIECE).map(|i| i * PIECE..(i + 1) * PIECE).collect();
        self.time("stream_behind, 512 MiB", || {
            let fill = |parts: &mut [(usize, &mut [u8])]| {
                parts.iter_mut().for_each(|(piece, part)| part.copy_from_slice(&source[pieces[*piece].clone()]));
            };
            self.device.stream_behind(&target, &pieces, None, fill)?.synchronize()
        })?;
        self.time("stream_behind, 512 MiB, filled by nothing", || {
            self.device.stream_behind(&target, &pieces, None, |_| ())?.synchronize()
        })
    }

    fn run(&self) -> Result<(), DeviceError> {
        self.copies()?;
        for n in [1usize, 2, 4096] {
            self.elementwise(n)?;
        }
        for (n, heads) in [(1usize, 16usize), (1, 32), (2, 32), (64, 32), (512, 16), (4096, 16), (4096, 32)] {
            self.delta_net(n, heads)?;
        }
        let (small, large) = ([8, 2, 256], [24, 4, 256]);
        for (n, start, shape) in [
            (1usize, 1024usize, small),
            (1, 16384, small),
            (1, 4096, large),
            (512, 0, small),
            (4096, 4096, small),
            (2048, 0, large),
        ] {
            self.attention(n, start, shape)?;
        }
        for (n, count) in [
            (1usize, 128usize),
            (2, 128),
            (4, 16),
            (8, 16),
            (8, 11),
            (8, 8),
            (64, 128),
            (512, 128),
            (1024, 128),
            (4096, 128),
        ] {
            self.experts(n, count, 8)?;
        }
        Ok(())
    }
}

fn main() -> Result<(), DeviceError> {
    let mut arguments = std::env::args().skip(1);
    let wanted = arguments.next().and_then(|name| BackendKind::from_name(&name));
    let name = arguments.next().unwrap_or_default();
    for info in Device::list().into_iter().filter(|info| wanted.is_none_or(|backend| info.backend == backend)) {
        println!("{}: {}", info.backend, info.name);
        Bench { device: Device::open(&info, Default::default())?, wanted: name.clone() }.run()?;
    }
    Ok(())
}
