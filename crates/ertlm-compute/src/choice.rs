use std::fmt;

use ertlm_device::{BackendKind, Device, DeviceInfo};

use crate::error::ComputeError;

/// Which device to run on, as a user names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
    /// `auto`: the best GPU that opens, else the processor.
    Auto,
    /// `gpu`, the best GPU, or `gpu:N`, number N of all: the same card
    /// counts once for each interface that reaches it.
    GPU(usize),
    /// `cpu`; or `vulkan`, `cuda`, `hip` or `metal`, the best GPU through that
    /// interface, or `vulkan:N` and so on.
    Interface(BackendKind, usize),
}

impl DeviceChoice {
    pub const CPU: DeviceChoice = DeviceChoice::Interface(BackendKind::CPU, 0);

    /// The interfaces devices are reached through.
    pub const INTERFACES: [BackendKind; 5] =
        [BackendKind::CPU, BackendKind::Vulkan, BackendKind::CUDA, BackendKind::HIP, BackendKind::Metal];

    pub fn parse(text: &str) -> Result<DeviceChoice, String> {
        let unknown =
            || format!("unknown device {text:?} (auto, cpu, gpu, vulkan, cuda, hip or metal; :N for number N)");
        let (name, number) = match text.split_once(':') {
            Some((name, number)) => (name, Some(number.parse::<usize>().map_err(|_| unknown())?)),
            None => (text, None),
        };
        match (name, number) {
            ("auto", None) => Ok(DeviceChoice::Auto),
            ("cpu", Some(1..)) | ("auto", Some(_)) => Err(unknown()),
            ("gpu", number) => Ok(DeviceChoice::GPU(number.unwrap_or(0))),
            (name, number) => DeviceChoice::INTERFACES
                .into_iter()
                .find(|interface| DeviceChoice::name_of(*interface) == name)
                .map(|interface| DeviceChoice::Interface(interface, number.unwrap_or(0)))
                .ok_or_else(unknown),
        }
    }

    /// An interface's name as users write it.
    pub fn name_of(interface: BackendKind) -> String {
        interface.to_string().to_lowercase()
    }

    /// The devices it names on this machine, of which the first that opens is meant:
    /// one, except for [`DeviceChoice::Auto`]. An interface that is not asked for is
    /// left alone: its driver takes time and memory to load.
    pub(crate) fn find(self) -> Result<Vec<DeviceInfo>, ComputeError> {
        let is_gpu = |d: &&DeviceInfo| d.backend != BackendKind::CPU;
        if let DeviceChoice::Interface(interface, n) = self
            && let Some(info) = Device::list_of(interface).into_iter().nth(n)
        {
            return Ok(vec![info]);
        }
        let devices = Device::list();
        match self {
            DeviceChoice::Auto if !devices.is_empty() => return Ok(devices),
            DeviceChoice::GPU(n) => {
                if let Some(info) = devices.iter().filter(is_gpu).nth(n) {
                    return Ok(vec![info.clone()]);
                }
            }
            _ => {}
        }
        let names: Vec<String> = devices
            .iter()
            .filter(is_gpu)
            .map(|d| format!("{} ({})", d.name, DeviceChoice::name_of(d.backend)))
            .collect();
        let names = if names.is_empty() { "none".to_string() } else { names.join(", ") };
        Err(ComputeError::Unsupported(format!("there is no device {self}; GPUs with a driver here: {names}")))
    }
}

impl fmt::Display for DeviceChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            DeviceChoice::Auto => write!(f, "auto"),
            DeviceChoice::CPU => write!(f, "cpu"),
            DeviceChoice::GPU(n) => write!(f, "gpu:{n}"),
            DeviceChoice::Interface(interface, n) => write!(f, "{}:{n}", DeviceChoice::name_of(interface)),
        }
    }
}
