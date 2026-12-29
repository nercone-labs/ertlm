//! Compares products of bytes with products of floats, for few tokens on the processor. (Bytes
//! were compiled with the program, floats only for the types that know nothing else.)
//!
//! ```bash
//! cargo run --release -p ertlm-kernels --example engines -- [ROWS] [COLUMNS] [TYPES] [TOKENS]
//! ```
//!
//! `TYPES` are ggml's names of element types with commas between them (default: all), and
//! `TOKENS` the numbers of tokens (default: `1,2,3,4`). From 5 on both are floats.

use std::time::Instant;

use ertlm_device::{Device, DeviceError, DeviceSettings};
use ertlm_kernels::KERNELS;
use ertlm_quant::GGMLType;

fn main() -> Result<(), DeviceError> {
    let mut arguments = std::env::args().skip(1).filter_map(|a| a.parse::<usize>().ok());
    let (rows, columns) = (arguments.next().unwrap_or(4096), arguments.next().unwrap_or(2048));
    let wanted: Option<Vec<GGMLType>> =
        std::env::args().nth(3).map(|names| names.split(',').filter_map(GGMLType::from_name).collect());
    let counts = std::env::args().nth(4).unwrap_or_else(|| "1,2,3,4".into());
    let counts: Vec<usize> = counts.split(',').filter_map(|count| count.parse().ok()).collect();
    let info = Device::processor().expect("a processor");
    let open = |exact| {
        let settings = DeviceSettings { exact, precompiled: vec![&KERNELS], ..DeviceSettings::default() };
        Device::open(&info, settings)
    };
    let devices = [open(false)?, open(true)?];
    println!("{}: {rows} x {columns}, us for bytes / floats", info.name);
    for element_type in GGMLType::ALL.into_iter().filter(|t| wanted.as_ref().is_none_or(|types| types.contains(t))) {
        let Some(row_bytes) = element_type.row_bytes(columns as u64).map(|bytes| bytes as usize) else { continue };
        let mut line = String::new();
        for tokens in counts.iter().copied() {
            let mut best = [f64::INFINITY; 2];
            for _ in 0..3 {
                for (device, best) in devices.iter().zip(&mut best) {
                    let weights = device.upload(&vec![0x11u8; rows * row_bytes])?;
                    let x = device.upload_f32(&vec![0.5; tokens * columns])?;
                    let mut out = device.alloc(tokens * rows * 4)?;
                    let mut run = |times: usize| -> Result<f64, DeviceError> {
                        let start = Instant::now();
                        for _ in 0..times {
                            device.matmul(element_type, &weights, rows, columns, row_bytes, &x, tokens, &mut out)?;
                            device.synchronize()?;
                        }
                        Ok(start.elapsed().as_secs_f64() / times as f64)
                    };
                    if run(1).is_err() {
                        continue;
                    }
                    let times = (0.04 / run(5)?).clamp(3.0, 5000.0) as usize;
                    *best = best.min(run(times)?);
                }
            }
            line += &format!("  {:>7.0} /{:>6.0} ({:.2})", best[0] * 1e6, best[1] * 1e6, best[1] / best[0]);
        }
        if !line.contains("inf") {
            println!("{:<8}{line}", element_type.name());
        }
    }
    Ok(())
}
