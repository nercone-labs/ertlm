use std::fmt;

use ertlm_device::{BackendKind, Device, DeviceInfo};

use crate::error::ComputeError;

/// Which device to run on, as a user names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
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
        let unknown = || format!("unknown device {text:?} (cpu, gpu, vulkan, cuda, hip or metal; :N for number N)");
        let (name, number) = match text.split_once(':') {
            Some((name, number)) => (name, Some(number.parse::<usize>().map_err(|_| unknown())?)),
            None => (text, None),
        };
        match (name, number) {
            ("cpu", Some(1..)) => Err(unknown()),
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

    /// Whether it is a GPU.
    pub fn is_gpu(self) -> bool {
        !matches!(self, DeviceChoice::Interface(BackendKind::CPU, _))
    }

    /// The device it names on this machine.
    pub(crate) fn find(self) -> Result<DeviceInfo, ComputeError> {
        let devices = Device::list();
        let is_gpu = |d: &&DeviceInfo| d.backend != BackendKind::CPU;
        let found = match self {
            DeviceChoice::GPU(n) => devices.iter().filter(is_gpu).nth(n),
            DeviceChoice::Interface(interface, n) => devices.iter().filter(|d| d.backend == interface).nth(n),
        };
        if let Some(info) = found {
            return Ok(info.clone());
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
            DeviceChoice::CPU => write!(f, "cpu"),
            DeviceChoice::GPU(n) => write!(f, "gpu:{n}"),
            DeviceChoice::Interface(interface, n) => write!(f, "{}:{n}", DeviceChoice::name_of(interface)),
        }
    }
}
