//! Measures matrix products on each GPU of the machine:
//!
//! ```bash
//! cargo run --release -p ertlm-device --example products -- [TYPE] [ROWS] [COLUMNS] [BACKEND]
//! ```
//!
//! `TYPE` is ggml's number of the element type (8: Q8_0, 12: Q4_K), and
//! `BACKEND` one of `vulkan`, `cuda`, `hip` and `metal` (default: all).

use std::time::Instant;

use ertlm_device::{BackendKind, Device, DeviceError};

fn main() -> Result<(), DeviceError> {
    let mut arguments = std::env::args().skip(1).filter_map(|a| a.parse::<usize>().ok());
    let element_type = arguments.next().unwrap_or(8) as u32;
    let (rows, columns) = (arguments.next().unwrap_or(4096), arguments.next().unwrap_or(2048));
    let (elements, bytes) = Device::type_layout(element_type)?;
    let row_bytes = columns / elements * bytes;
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
            let times = (0.5 / run(3)?).clamp(3.0, 20000.0) as usize;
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
