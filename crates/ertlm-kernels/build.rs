//! Finds the kernels that models use, and compiles them for the devices that the program
//! is built for.

mod rehearsal;

use std::error::Error;

use ertlm_device::{Device, DeviceSettings};
use ertlm_quant::GGMLType;
use mibri::{Precompiler, Profile};
use rehearsal::Rehearsal;

type Fallible<T> = Result<T, Box<dyn Error>>;

/// What is compiled, as the environment says.
struct Wanted;

impl Wanted {
    /// The devices to compile for, of `cpu`, `metal` and `hip:ARCHITECTURE`.
    const DEVICES: &'static str = "ERTLM_KERNEL_DEVICES";
    /// The element types of weights, by ggml's names.
    const TYPES: &'static str = "ERTLM_KERNEL_TYPES";

    /// The words of a list with commas in a variable of the environment, if it is set.
    fn listed(variable: &str) -> Fallible<Option<Vec<String>>> {
        println!("cargo::rerun-if-env-changed={variable}");
        match std::env::var(variable) {
            Ok(list) => {
                let words = list.split(',').map(str::trim).filter(|word| !word.is_empty());
                Ok(Some(words.map(str::to_owned).collect()))
            }
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(error) => Err(format!("{variable}: {error}").into()),
        }
    }

    fn profile(device: &str) -> Fallible<Option<Profile>> {
        match device.split_once(':') {
            None if device == "cpu" => {
                // Without optimization they are slower than what is compiled when the program
                // runs, for size as well, and with little of it Rust's compiler is known to fail.
                if !["2", "3"].contains(&std::env::var("OPT_LEVEL")?.as_str()) {
                    return Ok(None);
                }
                // (On x86-64 the processors with AVX2 are the first. Others are older than 2013
                // and get their kernels when the program runs.)
                Ok(Precompiler::for_build_script()?.processors()?.into_iter().next())
            }
            // (The kernels do without the matrix units that some have.)
            None if device == "metal" => Ok(Some(Profile::metal(false))),
            Some(("hip", architecture)) => Ok(Some(Profile::hip(architecture)?)),
            _ => Err(format!(
                "{}: {device:?} is not one of cpu, metal and hip:ARCHITECTURE (such as hip:gfx1200)",
                Wanted::DEVICES
            )
            .into()),
        }
    }

    fn profiles() -> Fallible<Vec<Profile>> {
        let devices = Wanted::listed(Wanted::DEVICES)?.unwrap_or_else(|| vec!["cpu".to_owned()]);
        let profiles: Fallible<Vec<Option<Profile>>> = devices.iter().map(|device| Wanted::profile(device)).collect();
        Ok(profiles?.into_iter().flatten().collect())
    }

    fn types() -> Fallible<Vec<GGMLType>> {
        let Some(names) = Wanted::listed(Wanted::TYPES)? else { return Ok(Rehearsal::TYPES.to_vec()) };
        let of_name = |name: &String| {
            GGMLType::from_name(name).ok_or_else(|| format!("{}: no type {name:?}", Wanted::TYPES).into())
        };
        names.iter().map(of_name).collect()
    }
}

fn main() -> Fallible<()> {
    // (Changes of the kernels change this program, which then runs again.)
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=rehearsal.rs");
    let types = Wanted::types()?;
    let mut precompiler = Precompiler::for_build_script()?;
    for profile in Wanted::profiles()? {
        let (name, mut result) = (profile.info.name.clone(), Ok(()));
        precompiler.record(profile, |driver| {
            result = Device::with_driver(driver.clone(), &DeviceSettings::default())
                .and_then(|device| Rehearsal::new(device).run(&types));
            Ok(())
        })?;
        result.map_err(|error| format!("{name}: {error}"))?;
    }
    Ok(precompiler.finish()?)
}
