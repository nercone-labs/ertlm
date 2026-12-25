use std::fmt;
use std::sync::Arc;

use ertlm_device::{BackendKind, Device, DeviceInfo};

use crate::backend::Backend;
use crate::device::{DeviceBackend, DeviceOptions};
use crate::error::ComputeError;
use crate::host::HostBackend;
use crate::host::kernels::HostKernels;

/// A backend chosen at run time.
#[derive(Clone)]
pub enum AnyBackend {
    Host(Arc<HostBackend>),
    Device(Arc<DeviceBackend>),
}

/// Which device to run on, as a user names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
    /// `cpu`: the kernels written for the processor.
    CPU,
    /// `gpu`, the best GPU, or `gpu:N`, number N of all: the same card
    /// counts once for each interface that reaches it.
    GPU(usize),
    /// `vulkan`, `cuda`, `hip` or `metal`, the best GPU through that
    /// interface, or `vulkan:N` and so on. (`BackendKind::CPU`, which has no
    /// name for users, is the processor as a device: for tests.)
    Interface(BackendKind, usize),
}

impl DeviceChoice {
    /// The interfaces GPUs are reached through.
    pub const INTERFACES: [BackendKind; 4] =
        [BackendKind::Vulkan, BackendKind::CUDA, BackendKind::HIP, BackendKind::Metal];

    pub fn parse(text: &str) -> Result<DeviceChoice, String> {
        let unknown = || format!("unknown device {text:?} (cpu, gpu, vulkan, cuda, hip or metal; :N for number N)");
        let (name, number) = match text.split_once(':') {
            Some((name, number)) => (name, Some(number.parse::<usize>().map_err(|_| unknown())?)),
            None => (text, None),
        };
        match (name, number) {
            ("cpu", None) => Ok(DeviceChoice::CPU),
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
        self != DeviceChoice::CPU
    }

    /// The GPU it names on this machine.
    fn find(self) -> Result<DeviceInfo, ComputeError> {
        let devices = Device::list();
        let found = match self {
            DeviceChoice::CPU => None,
            DeviceChoice::GPU(n) => devices.get(n),
            DeviceChoice::Interface(interface, n) => devices.iter().filter(|d| d.backend == interface).nth(n),
        };
        let processor = || Device::processor().filter(|_| self == DeviceChoice::Interface(BackendKind::CPU, 0));
        if let Some(info) = found.cloned().or_else(processor) {
            return Ok(info);
        }
        let names: Vec<String> =
            devices.iter().map(|d| format!("{} ({})", d.name, DeviceChoice::name_of(d.backend))).collect();
        let names = if names.is_empty() { "none".to_string() } else { names.join(", ") };
        Err(ComputeError::Unsupported(format!("there is no device {self}; GPUs with a driver here: {names}")))
    }
}

impl fmt::Display for DeviceChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceChoice::CPU => write!(f, "cpu"),
            DeviceChoice::GPU(n) => write!(f, "gpu:{n}"),
            DeviceChoice::Interface(interface, n) => write!(f, "{}:{n}", DeviceChoice::name_of(*interface)),
        }
    }
}

impl AnyBackend {
    /// Open the chosen device. `kernels` compute on the processor, for a GPU
    /// what it does not hold; `options` say how a GPU places weights.
    pub fn open(
        choice: DeviceChoice,
        kernels: HostKernels,
        options: DeviceOptions,
    ) -> Result<AnyBackend, ComputeError> {
        if choice != DeviceChoice::CPU {
            return Ok(AnyBackend::Device(Arc::new(DeviceBackend::open(&choice.find()?, kernels, options)?)));
        }
        if options.kv_type != ertlm_device::KVType::F16 {
            return Err(ComputeError::Unsupported("the CPU keeps key/value caches as f16 only".into()));
        }
        Ok(AnyBackend::Host(Arc::new(HostBackend::new(kernels))))
    }

    /// The backend's name for messages.
    pub fn name(&self) -> String {
        match self {
            AnyBackend::Host(b) => b.name(),
            AnyBackend::Device(b) => b.name(),
        }
    }

    /// The processor's workers, which every backend uses for its work on the host.
    pub fn host_kernels(&self) -> &HostKernels {
        match self {
            AnyBackend::Host(b) => b.host_kernels(),
            AnyBackend::Device(b) => b.host_kernels(),
        }
    }
}
