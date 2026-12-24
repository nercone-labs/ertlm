//! Print the metadata and tensor directory of a GGUF file (or split).
//!
//!     cargo run --release -p ertlm-gguf --example inspect -- model.gguf [tensor-filter]
//!
//! With `ERTLM_SINGLE=1` only the named file is read, not the rest of its split.

use ertlm_gguf::{GGUFSplit, GGUFValue};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path: &str = args.get(1).ok_or("usage: inspect FILE [FILTER]")?;
    let filter: &str = args.get(2).map(String::as_str).unwrap_or("");
    let path: &std::path::Path = std::path::Path::new(path);
    let split: GGUFSplit =
        if std::env::var_os("ERTLM_SINGLE").is_some() { GGUFSplit::open_single(path)? } else { GGUFSplit::open(path)? };
    for (key, value) in split.metadata() {
        match value {
            GGUFValue::Array(a) if a.len() > 16 => println!("{key} = [{} × {:?}]", a.len(), a.element_type()),
            GGUFValue::Array(a) => {
                println!("{key} = {:?}", a.to_f64s().map(|v| format!("{v:?}")).unwrap_or(format!("{a:?}")))
            }
            GGUFValue::String(s) if s.len() > 120 => println!("{key} = <{} bytes of text>", s.len()),
            _ => println!("{key} = {value}"),
        }
    }
    let stats: bool = std::env::var_os("ERTLM_STATS").is_some();
    for t in split.tensors().filter(|t| t.info.name.contains(filter)) {
        print!("{:48} {:8} {:?}", t.info.name, t.info.element_type.name(), t.info.dimensions);
        if stats && t.info.elements() <= 1 << 24 {
            let mut values: Vec<f32> = vec![0.0; t.info.elements() as usize];
            t.info.element_type.dequantize(t.data(), &mut values)?;
            let mean: f64 = values.iter().map(|v| *v as f64).sum::<f64>() / values.len() as f64;
            let min: f32 = values.iter().copied().fold(f32::INFINITY, f32::min);
            let max: f32 = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            print!("  min {min:.4} mean {mean:.4} max {max:.4}  first {:?}", &values[..values.len().min(4)]);
        }
        println!();
    }
    println!("{} files, {:.2} GiB of tensors", split.files().len(), split.tensor_bytes() as f64 / (1u64 << 30) as f64);
    Ok(())
}
