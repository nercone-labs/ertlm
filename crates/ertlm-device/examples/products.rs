//! Measures matrix products on each device of the machine:
//!
//! ```bash
//! cargo run --release -p ertlm-device --example products -- [TYPE] [ROWS] [COLUMNS] [BACKEND]
//! ```
//!
//! `TYPE` is ggml's name of the element type (`q8_0`, `q4_k`), and
//! `BACKEND` one of `vulkan`, `cuda`, `hip`, `metal` and `cpu` (default: all).

use std::time::Instant;

use ertlm_device::{BackendKind, Device, DeviceError};
use ertlm_quant::GGMLType;

fn main() -> Result<(), DeviceError> {
    let element_type = std::env::args().nth(1).and_then(|name| GGMLType::from_name(&name)).unwrap_or(GGMLType::Q8_0);
    let mut arguments = std::env::args().skip(2).filter_map(|a| a.parse::<usize>().ok());
    let (rows, columns) = (arguments.next().unwrap_or(4096), arguments.next().unwrap_or(2048));
    let row_bytes = element_type.row_bytes(columns as u64).expect("columns that fill whole blocks") as usize;
    let wanted = std::env::args().nth(4).and_then(|name| BackendKind::from_name(&name));
    for info in Device::list().into_iter().filter(|info| wanted.is_none_or(|backend| info.backend == backend)) {
        let device = Device::open(&info, Default::default())?;
        println!("{}: {}, matrix units: {}", info.backend, info.name, device.matrix_cores());
        let weights = device.upload(&vec![0x11u8; rows * row_bytes])?;
        for tokens in [1usize, 2, 4, 8, 16, 32, 64, 256, 1024, 2048] {
            let x = device.upload_f32(&vec![0.5; tokens * columns])?;
            let mut out = device.alloc(tokens * rows * 4)?;
            let mut run = |times: usize| -> Result<f64, DeviceError> {
                let start = Instant::now();
                for _ in 0..times {
                    device.matmul(element_type, &weights, rows, columns, row_bytes, &x, tokens, &mut out)?;
                }
                device.synchronize()?;
                Ok(start.elapsed().as_secs_f64() / times as f64)
            };
            let first = run(1)?;
            // Many GPUs raise their clocks only after a second under load.
            let times = (0.3 / run(3)?).clamp(3.0, 20000.0) as usize;
            run(times)?;
            let seconds = run(times)?;
            println!(
                "  {tokens:>5} tokens: {:>9.1} us, {:>7.1} GB/s of weights, {:>8.1} GFLOPS (first {:.1} ms)",
                seconds * 1e6,
                (rows * row_bytes) as f64 / seconds * 1e-9,
                2.0 * (rows * columns * tokens) as f64 / seconds * 1e-9,
                first * 1e3
            );
        }
    }
    Ok(())
}
