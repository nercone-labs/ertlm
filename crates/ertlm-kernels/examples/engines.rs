//! Compares products of bytes that are compiled at run time with products of floats that
//! were compiled with the program, for few tokens on the processor:
//!
//! ```bash
//! cargo run --release -p ertlm-kernels --example engines -- [ROWS] [COLUMNS]
//! ```

use std::time::Instant;

use ertlm_device::{Device, DeviceError, DeviceSettings};
use ertlm_kernels::KERNELS;
use ertlm_quant::GGMLType;

fn main() -> Result<(), DeviceError> {
    let mut arguments = std::env::args().skip(1).filter_map(|a| a.parse::<usize>().ok());
    let (rows, columns) = (arguments.next().unwrap_or(4096), arguments.next().unwrap_or(2048));
    let info = Device::processor().expect("a processor");
    let open = |exact| {
        let settings = DeviceSettings { exact, precompiled: vec![&KERNELS], ..DeviceSettings::default() };
        Device::open(&info, settings)
    };
    let devices = [open(false)?, open(true)?];
    println!("{}: {rows} x {columns}, us for bytes / floats", info.name);
    for element_type in GGMLType::ALL {
        let Some(row_bytes) = element_type.row_bytes(columns as u64).map(|bytes| bytes as usize) else { continue };
        let mut line = String::new();
        for tokens in 1..=4usize {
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
