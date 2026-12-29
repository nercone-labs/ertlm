//! Model files that something is wrong with.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ertlm::{Architectures, Backend, EngineError, Weights};
use ertlm_gguf::{GGUFArray, GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

use super::Devices;

/// The content of a model file, to change and write again.
#[derive(Clone)]
pub struct ModelFile {
    pub metadata: Vec<(String, GGUFValue)>,
    pub tensors: Vec<FileTensor>,
}

#[derive(Clone)]
pub struct FileTensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub element_type: GGMLType,
    pub data: Vec<u8>,
}

impl FileTensor {
    /// As many f32 as `dimensions` say, all `value`.
    pub fn filled(name: &str, dimensions: &[u64], value: f32) -> FileTensor {
        let count: u64 = dimensions.iter().product();
        let data = value.to_le_bytes().repeat(count as usize);
        FileTensor { name: name.into(), dimensions: dimensions.to_vec(), element_type: GGMLType::F32, data }
    }
}

impl ModelFile {
    pub fn read(bytes: &[u8]) -> ModelFile {
        let split = ModelFile::open(bytes);
        let tensors = split.tensors().map(|t| FileTensor {
            name: t.info.name.clone(),
            dimensions: t.info.dimensions.clone(),
            element_type: t.info.element_type,
            data: t.data().to_vec(),
        });
        ModelFile { metadata: split.metadata().to_vec(), tensors: tensors.collect() }
    }

    fn open(bytes: &[u8]) -> GGUFSplit {
        static FILES: AtomicUsize = AtomicUsize::new(0);
        let number = FILES.fetch_add(1, Ordering::Relaxed);
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-file-{}-{number}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default());
        std::fs::remove_file(&path).unwrap();
        split.unwrap()
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut writer = GGUFWriter::new();
        self.metadata.iter().for_each(|(key, value)| {
            writer.set(key, value.clone());
        });
        for t in &self.tensors {
            writer.tensor(&t.name, &t.dimensions, t.element_type, t.data.clone()).unwrap();
        }
        let mut bytes = Vec::new();
        writer.write_to(&mut bytes).unwrap();
        bytes
    }

    /// These contents with the value of `key` replaced, or without it.
    pub fn with(&self, key: &str, value: Option<GGUFValue>) -> ModelFile {
        let mut file = self.clone();
        file.metadata.retain(|(k, _)| k != key);
        file.metadata.extend(value.map(|value| (key.to_string(), value)));
        file
    }

    pub fn tensor(&mut self, name: &str) -> &mut FileTensor {
        self.tensors.iter_mut().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"))
    }

    /// Load the model on `device` and run some tokens in every way a sequence
    /// can be used: whether that worked, or why it was not loaded. A model that loads must run.
    pub fn runs(&self, device: &Arc<Backend>) -> Result<(), EngineError> {
        let weights = Weights::new(Arc::new(ModelFile::open(&self.bytes())))?;
        let model = Architectures::load(&weights, Arc::clone(device))?;
        let token = |i: u32| (i * 7 + 3) % model.info().vocabulary_size as u32;
        let mut sequence = Arc::clone(&model).new_sequence(64)?;
        sequence.enable_drafts(true);
        let mut run = || -> Result<(), EngineError> {
            sequence.advance(&[0, 1, 2, 3, 4, 5, 6, 7, 8].map(token))?;
            sequence.forward(&[token(9)])?;
            let mut copy = sequence.snapshot()?;
            if sequence.forward_tentative(&[10, 11, 12].map(token))?.is_some() {
                sequence.rewind(2)?;
            }
            sequence.draft(token(12), 2)?;
            sequence.forward(&[token(12)])?;
            copy.forward_all(&[10, 11, 12].map(token)).map(drop)
        };
        run().unwrap_or_else(|error| panic!("a model that loaded does not run: {error}"));
        Ok(())
    }

    /// Whatever stands in a value of the architecture's own metadata, or
    /// happened to a tensor, the file is refused, or its model runs.
    pub fn is_refused_or_runs(bytes: &[u8]) {
        let device = Devices::cpu(false);
        let file = ModelFile::read(bytes);
        file.runs(&device).unwrap();
        let general = |key: &str| key.starts_with("general.") || key.starts_with("tokenizer.");
        for (key, old) in file.metadata.iter().filter(|(key, _)| !general(key)) {
            let values = match old {
                GGUFValue::Array(old) => ModelFile::lists(old.len()),
                GGUFValue::F32(_) | GGUFValue::F64(_) => ModelFile::floats(),
                _ => ModelFile::integers(),
            };
            for value in values.into_iter().map(Some).chain([None]) {
                ModelFile::attempt(&file.with(key, value.clone()), &device, &format!("{key} = {value:?}"));
            }
        }
        for (i, tensor) in file.tensors.iter().enumerate() {
            let changed = |change: &dyn Fn(&mut FileTensor)| {
                let mut file = file.clone();
                change(&mut file.tensors[i]);
                file
            };
            let mut missing = file.clone();
            missing.tensors.remove(i);
            let turned = changed(&|t| t.dimensions.reverse());
            let empty = changed(&|t| {
                t.dimensions[0] = 0;
                t.data.clear();
            });
            let of = |value: f32| changed(&|t| *t = FileTensor::filled(&t.name, &t.dimensions, value));
            for (what, file) in [("missing", missing), ("turned", turned), ("empty", empty)] {
                ModelFile::attempt(&file, &device, &format!("{} {what}", tensor.name));
            }
            for value in [f32::NAN, 1e38].into_iter().filter(|_| tensor.element_type == GGMLType::F32) {
                ModelFile::attempt(&of(value), &device, &format!("{} filled with {value}", tensor.name));
            }
        }
    }

    /// The model of `bytes` loads with a tensor of any of the names `unused` besides, and with none of
    /// `unknown`, which the error names: weights that nothing computes with are a model of
    /// another kind.
    pub fn takes_only(bytes: &[u8], unused: &[&str], unknown: &[&str]) {
        let device = Devices::cpu(false);
        let with = |name: &str| {
            let mut file = ModelFile::read(bytes);
            file.tensors.push(FileTensor::filled(name, &[4], 1.0));
            file.runs(&device)
        };
        for name in unused {
            assert!(with(name).is_ok(), "{name}: {:?}", with(name));
        }
        for name in unknown {
            let refused = with(name);
            assert!(
                matches!(&refused, Err(EngineError::Unsupported(why)) if why.contains(name)),
                "{name}: {refused:?}"
            );
        }
    }

    fn attempt(&self, device: &Arc<Backend>, what: &str) {
        let run = std::panic::AssertUnwindSafe(|| self.runs(device).is_ok());
        assert!(std::panic::catch_unwind(run).is_ok(), "{what}");
        assert!(device.failure().is_none(), "{what}: the device failed");
    }

    fn integers() -> Vec<GGUFValue> {
        let integers = [0, 1, 3, 65, 1 << 20, (1 << 20) + 1, 1 << 40, u64::MAX].map(GGUFValue::U64);
        integers.into_iter().chain([GGUFValue::I64(-1), GGUFValue::String("x".into()), GGUFValue::Bool(true)]).collect()
    }

    fn floats() -> Vec<GGUFValue> {
        [f64::NAN, f64::INFINITY, 1e300, -1.0, 1e-300, 0.0].map(GGUFValue::F64).into()
    }

    fn lists(length: usize) -> Vec<GGUFValue> {
        let of = |value: u64| GGUFArray::U64(vec![value; length]);
        let lists = [of(0), of(1), of(4), of(u64::MAX), GGUFArray::U64(Vec::new())];
        let others = [GGUFArray::I32(vec![-1; length]), GGUFArray::F64(vec![f64::NAN; length])];
        lists.into_iter().chain(others).map(GGUFValue::Array).chain([GGUFValue::U64(1)]).collect()
    }
}
