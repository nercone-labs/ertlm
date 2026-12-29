use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use ertlm_compute::{ExpertMatrices, Matrix, Yarn};
use ertlm_gguf::{GGUFSplit, GGUFTensor, GGUFValue};
use ertlm_quant::GGMLType;

use crate::errors::EngineError;

/// A model file opened for inference: typed access to its metadata and
/// tensors, with every shape checked against what the caller expects.
///
/// Metadata keys are read under the architecture's prefix
/// (`<architecture>.block_count`), and a missing key is an error rather than a
/// guessed default.
/// Metadata values given in [`Weights::with_overrides`] replace the file's.
/// The tensors that were read are remembered, so that none is left out
/// unnoticed ([`Weights::check_unread`]).
#[derive(Clone)]
pub struct Weights {
    split: Arc<GGUFSplit>,
    architecture: String,
    overrides: Arc<HashMap<String, GGUFValue>>,
    /// The names of the tensors handed out so far.
    read: Arc<Mutex<HashSet<String>>>,
}

/// A metadata value that replaces, or adds to, the model file's: written
/// `KEY=TYPE:VALUE` with TYPE `int`, `float`, `bool` or `str` (llama.cpp's
/// `--override-kv`), e.g. `qwen35.rope.scaling.factor=float:4`.
#[derive(Clone, Debug, PartialEq)]
pub struct MetadataOverride {
    pub key: String,
    pub value: GGUFValue,
}

impl MetadataOverride {
    /// Parse `KEY=TYPE:VALUE` (see [`MetadataOverride`]).
    pub fn parse(text: &str) -> Result<MetadataOverride, EngineError> {
        let bad =
            |why: &str| EngineError::Request(format!("metadata override {text:?}: {why} (expected KEY=TYPE:VALUE)"));
        let (key, typed) = text.split_once('=').ok_or_else(|| bad("no '='"))?;
        let (kind, value) = typed.split_once(':').ok_or_else(|| bad("no ':' after the type"))?;
        if key.is_empty() || key.chars().any(char::is_whitespace) {
            return Err(bad("empty key or a key with spaces"));
        }
        let value: GGUFValue = match kind {
            "int" => GGUFValue::I64(value.parse().map_err(|_| bad("not an integer"))?),
            "float" => {
                let v: f64 = value.parse().map_err(|_| bad("not a number"))?;
                if !v.is_finite() {
                    return Err(bad("not a finite number"));
                }
                GGUFValue::F64(v)
            }
            "bool" => GGUFValue::Bool(match value {
                "true" => true,
                "false" => false,
                _ => return Err(bad("not true or false")),
            }),
            "str" => GGUFValue::String(value.to_string()),
            _ => return Err(bad("type is not int, float, bool or str")),
        };
        Ok(MetadataOverride { key: key.to_string(), value })
    }
}

impl Weights {
    pub fn new(split: Arc<GGUFSplit>) -> Result<Weights, EngineError> {
        let architecture: String = split
            .get("general.architecture")
            .and_then(GGUFValue::as_str)
            .ok_or_else(|| EngineError::Invalid("missing general.architecture".into()))?
            .to_string();
        Ok(Weights { split, architecture, overrides: Arc::default(), read: Arc::default() })
    }

    /// These weights with `overrides` in place of the file's values (a later
    /// override of a key wins). Only the architecture's own keys
    /// (`<architecture>.…`) are read through [`Weights`], so any other key is
    /// an error rather than an override that would do nothing.
    pub fn with_overrides(mut self, overrides: &[MetadataOverride]) -> Result<Weights, EngineError> {
        let prefix: String = format!("{}.", self.architecture);
        let mut map: HashMap<String, GGUFValue> = (*self.overrides).clone();
        for o in overrides {
            if !o.key.starts_with(&prefix) || o.key.len() == prefix.len() {
                return Err(EngineError::Request(format!(
                    "metadata override {}: only keys of the model's architecture ({prefix}…) can be overridden",
                    o.key
                )));
            }
            map.insert(o.key.clone(), o.value.clone());
        }
        self.overrides = Arc::new(map);
        Ok(self)
    }

    pub fn split(&self) -> &Arc<GGUFSplit> {
        &self.split
    }

    /// `general.architecture`.
    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    /// The value of `<architecture>.<key>`, if present (overridden, or in the file).
    pub fn get(&self, key: &str) -> Option<&GGUFValue> {
        let full: String = format!("{}.{key}", self.architecture);
        self.overrides.get(&full).or_else(|| self.split.get(&full))
    }

    /// `<architecture>.<key>` as an unsigned integer; missing is an error.
    pub fn usize(&self, key: &str) -> Result<usize, EngineError> {
        self.get(key)
            .and_then(GGUFValue::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| EngineError::Invalid(format!("missing or non-integer {}.{key}", self.architecture)))
    }

    /// `<architecture>.<key>` as a float; missing is an error.
    pub fn f64(&self, key: &str) -> Result<f64, EngineError> {
        self.get(key)
            .and_then(GGUFValue::as_f64)
            .ok_or_else(|| EngineError::Invalid(format!("missing or non-numeric {}.{key}", self.architecture)))
    }

    /// `<architecture>.<key>` as a finite float above 0 (or 0 too, with
    /// `zero`), as an `f32` too: what a norm's epsilon or a rope's base must
    /// be for the arithmetic to give numbers at all.
    pub fn positive(&self, key: &str, zero: bool) -> Result<f64, EngineError> {
        let value: f64 = self.finite(key)?;
        if value as f32 > 0.0 || (zero && value >= 0.0) { Ok(value) } else { Err(self.out_of_range(key, value)) }
    }

    /// `<architecture>.<key>` as a float that is finite as an `f32` too.
    pub fn finite(&self, key: &str) -> Result<f64, EngineError> {
        let value: f64 = self.f64(key)?;
        if (value as f32).is_finite() { Ok(value) } else { Err(self.out_of_range(key, value)) }
    }

    fn out_of_range(&self, key: &str, value: f64) -> EngineError {
        EngineError::Invalid(format!("{}.{key} = {value} is out of range", self.architecture))
    }

    /// `<architecture>.<key>` as a list of integers, if present.
    pub fn integers(&self, key: &str) -> Option<Vec<i64>> {
        self.get(key).and_then(GGUFValue::as_array).and_then(|a| a.to_i64s())
    }

    /// `<architecture>.<key>` as a list of unsigned integers (the full `u64`
    /// range); missing, or a negative or non-integer entry, is an error.
    pub fn unsigneds(&self, key: &str) -> Result<Vec<u64>, EngineError> {
        let missing = || EngineError::Invalid(format!("missing or non-integer list {}.{key}", self.architecture));
        let array: &ertlm_gguf::GGUFArray = self.get(key).and_then(GGUFValue::as_array).ok_or_else(missing)?;
        if let ertlm_gguf::GGUFArray::U64(v) = array {
            return Ok(v.clone());
        }
        let values: Vec<i64> = array.to_i64s().ok_or_else(missing)?;
        values.into_iter().map(|v| u64::try_from(v).map_err(|_| missing())).collect()
    }

    /// `<architecture>.<key>` as a finite `f32` for each of `layers` layers: one
    /// value for all, or a list with an entry per layer (or more).
    pub fn per_layer_f32(&self, key: &str, layers: usize) -> Result<Vec<f32>, EngineError> {
        if let Some(GGUFValue::Array(a)) = self.get(key) {
            let list: Vec<f64> = a
                .to_f64s()
                .ok_or_else(|| EngineError::Invalid(format!("{}.{key} is not a list of numbers", self.architecture)))?;
            if list.len() < layers {
                return Err(EngineError::Invalid(format!(
                    "{}.{key} has {} entries for {layers} layers",
                    self.architecture,
                    list.len()
                )));
            }
            let list: Vec<f32> = list[..layers].iter().map(|v| *v as f32).collect();
            return match list.iter().find(|v| !v.is_finite()) {
                Some(bad) => Err(self.out_of_range(key, *bad as f64)),
                None => Ok(list),
            };
        }
        Ok(vec![self.finite(key)? as f32; layers])
    }

    /// The integer tensor `name` of shape `[columns, rows]`, as `i64`s.
    pub fn integer_table(&self, name: &str, columns: usize, rows: usize) -> Result<Vec<i64>, EngineError> {
        let t: GGUFTensor<'_> = self.tensor(name)?;
        let dims: Vec<usize> = t.info.dimensions.iter().map(|d| *d as usize).collect();
        if dims != [columns, rows] {
            return Err(EngineError::Invalid(format!("{name} has shape {dims:?}, expected [{columns}, {rows}]")));
        }
        let data: &[u8] = t.data();
        let values: Vec<i64> = match t.info.element_type {
            GGMLType::I8 => data.iter().map(|b| *b as i8 as i64).collect(),
            GGMLType::I16 => data.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c) as i64).collect(),
            GGMLType::I32 => data.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as i64).collect(),
            GGMLType::I64 => data.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect(),
            other => return Err(EngineError::Invalid(format!("{name} has type {}, expected integers", other.name()))),
        };
        if values.len() != columns * rows {
            return Err(EngineError::Invalid(format!("{name}: {} values for [{columns}, {rows}]", values.len())));
        }
        Ok(values)
    }

    /// `<architecture>.<key>` for each of `layers` layers: one integer for all,
    /// or a list with an entry per layer (more entries are allowed, for layers
    /// that are not part of the main model).
    pub fn per_layer(&self, key: &str, layers: usize) -> Result<Vec<usize>, EngineError> {
        if let Some(GGUFValue::Array(_)) = self.get(key) {
            let list: Vec<u64> = self.unsigneds(key)?;
            if list.len() < layers {
                return Err(EngineError::Invalid(format!(
                    "{}.{key} has {} entries for {layers} layers",
                    self.architecture,
                    list.len()
                )));
            }
            return Ok(list[..layers].iter().map(|v| *v as usize).collect());
        }
        Ok(vec![self.usize(key)?; layers])
    }

    fn tensor(&self, name: &str) -> Result<GGUFTensor<'_>, EngineError> {
        let tensor = self.split.tensor(name);
        let tensor = tensor.ok_or_else(|| EngineError::Invalid(format!("missing tensor {name}")))?;
        self.read.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string());
        Ok(tensor)
    }

    /// An error that names the tensors of the file nobody read: a model computed
    /// without some of its weights answers, and answers wrongly. Those of the
    /// blocks `prediction` may be left out, which only guess what the model then
    /// checks, and those of which `unused` knows, given their block, that they
    /// change no answer.
    pub fn check_unread(
        &self,
        prediction: Range<usize>,
        unused: impl Fn(usize, &str) -> bool,
    ) -> Result<(), EngineError> {
        /// Tensors that the message names.
        const NAMED: usize = 5;
        let read = self.read.lock().unwrap_or_else(|e| e.into_inner());
        let left_out = |name: &str| Weights::block_of(name).is_some_and(|i| prediction.contains(&i) || unused(i, name));
        let names = self.split.tensors().map(|t| t.info.name.as_str());
        let unread: Vec<&str> = names.filter(|name| !read.contains(*name) && !left_out(name)).collect();
        if unread.is_empty() {
            return Ok(());
        }
        let more = if unread.len() > NAMED { ", …" } else { "" };
        Err(EngineError::Unsupported(format!(
            "{} tensors of the file that {} does not use: {}{more}",
            unread.len(),
            self.architecture,
            unread[..unread.len().min(NAMED)].join(", ")
        )))
    }

    /// The block that the tensor `name` belongs to (`blk.<block>.…`).
    pub fn block_of(name: &str) -> Option<usize> {
        name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
    }

    pub fn has(&self, name: &str) -> bool {
        self.split.tensor(name).is_some()
    }

    /// A GGUF writer can pad its shapes to GGML_MAX_DIMS. Only trailing unit
    /// dimensions can be omitted from a request's declared shape.
    fn matches_shape(dimensions: &[u64], shape: &[usize]) -> bool {
        // A tensor without dimensions is one element (a vector of one).
        let scalar: [u64; 1] = [1];
        let dimensions: &[u64] = if dimensions.is_empty() { &scalar } else { dimensions };
        let Some((axes, padding)) = dimensions.split_at_checked(shape.len()) else {
            return false;
        };
        axes.iter().zip(shape).all(|(&axis, &expected)| axis == expected as u64)
            && padding.iter().all(|&axis| axis == 1)
    }

    /// The matrix `name`, which must have `columns` inputs and `rows` outputs.
    /// A matrix of one row may also be stored as a vector (`[columns]`).
    pub fn matrix(&self, name: &str, columns: usize, rows: usize) -> Result<Matrix, EngineError> {
        let t: GGUFTensor<'_> = self.tensor(name)?;
        let dims: &[u64] = &t.info.dimensions;
        let as_vector: bool = rows == 1 && Self::matches_shape(dims, &[columns]);
        if !as_vector && !Self::matches_shape(dims, &[columns, rows]) {
            return Err(EngineError::Invalid(format!("{name} has shape {dims:?}, expected [{columns}, {rows}]")));
        }
        Ok(Matrix::new(&self.split, t, columns, rows)?)
    }

    /// The `count` matrices of a three-dimensional tensor `[columns, rows, count]`
    /// (the routed experts of a layer), each a view of `rows` rows.
    pub fn matrices(&self, name: &str, columns: usize, rows: usize, count: usize) -> Result<Vec<Matrix>, EngineError> {
        let t: GGUFTensor<'_> = self.tensor(name)?;
        let dims: &[u64] = &t.info.dimensions;
        if !Self::matches_shape(dims, &[columns, rows, count]) {
            return Err(EngineError::Invalid(format!(
                "{name} has shape {dims:?}, expected [{columns}, {rows}, {count}]"
            )));
        }
        let all: Matrix = Matrix::new(&self.split, t, columns, rows * count)?;
        Ok((0..count).map(|e| all.rows_view(e * rows..(e + 1) * rows)).collect())
    }

    /// The tensor `name`, of exactly `shape` (innermost first), decoded to `f32`.
    pub fn vector(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, EngineError> {
        self.vector_of(name, &[shape])
    }

    /// The tensor `name`, of one of `shapes`, decoded to `f32`. For tensors a
    /// converter may store flat or with their structure (`[a * b]` or `[a, b]`).
    pub fn vector_of(&self, name: &str, shapes: &[&[usize]]) -> Result<Vec<f32>, EngineError> {
        let t: GGUFTensor<'_> = self.tensor(name)?;
        let dims: &[u64] = &t.info.dimensions;
        if !shapes.iter().any(|shape| Self::matches_shape(dims, shape)) {
            return Err(EngineError::Invalid(format!("{name} has shape {dims:?}, expected one of {shapes:?}")));
        }
        // The shape is the tensor's own, so its values are in the file:
        // their count fits, though a sparse file may hold more than memory.
        let values: usize = t.info.elements() as usize;
        if values == 0 {
            return Err(EngineError::Invalid(format!("{name} is empty ({dims:?})")));
        }
        let mut out: Vec<f32> = Vec::new();
        out.try_reserve_exact(values)
            .map_err(|_| EngineError::Invalid(format!("{name}: no memory for its {values} values")))?;
        out.resize(values, 0.0);
        t.info.element_type.dequantize(t.data(), &mut out).map_err(|e| EngineError::Invalid(format!("{name}: {e}")))?;
        Ok(out)
    }

    /// The YaRN scaling that `<architecture>.rope.scaling.*` asks for, as
    /// llama.cpp reads it: none without a type or with type "none"; for
    /// "yarn", the factor (0 means 1), the original context (default: the
    /// model's context length), beta_fast and beta_slow (default 32 and 1),
    /// ext_factor (negative or missing means 1) and the attention factor
    /// `(1 + 0.1 ln factor) * attn_factor` when ext_factor is not 0 (with
    /// `yarn_log_multiplier` m, divided by `1 + 0.1 m ln factor`). Any other
    /// type, a factor without a type and invalid values are errors.
    pub fn yarn(&self) -> Result<Option<Yarn>, EngineError> {
        let w: &Weights = self;
        let yarn: Yarn = match w.get("rope.scaling.type") {
            // llama.cpp would apply a factor without a type as linear scaling.
            None if w
                .get("rope.scaling.factor")
                .and_then(ertlm_gguf::GGUFValue::as_f64)
                .is_some_and(|f| f != 0.0 && f != 1.0) =>
            {
                return Err(EngineError::Unsupported("a rope scaling factor without a scaling type".into()));
            }
            None => return Ok(None),
            Some(v) => match v.as_str() {
                Some("none") => return Ok(None),
                Some("yarn") => {
                    let optional = |key: &str, default: f64| -> Result<f64, EngineError> {
                        if w.get(key).is_some() { w.f64(key) } else { Ok(default) }
                    };
                    let original: usize = match w.get("rope.scaling.original_context_length") {
                        Some(_) => w.usize("rope.scaling.original_context_length")?,
                        None => w.usize("context_length")?,
                    };
                    let factor: f64 = match w.f64("rope.scaling.factor")? {
                        0.0 => 1.0,
                        f => f,
                    };
                    let ext_factor: f64 = match optional("rope.scaling.yarn_ext_factor", 1.0)? {
                        e if e < 0.0 => 1.0,
                        e => e,
                    };
                    let mscale = |m: f64| -> f64 { if factor <= 1.0 { 1.0 } else { 0.1 * m * factor.ln() + 1.0 } };
                    // As llama.cpp: without extrapolation the stored YaRN
                    // magnitude, otherwise HF's (mscale 1 assumed); both
                    // times the general attention factor.
                    let yarn_magnitude: f64 = if ext_factor == 0.0 {
                        optional("rope.scaling.yarn_attn_factor", 1.0)?
                    } else {
                        let log_multiplier: f64 = optional("rope.scaling.yarn_log_multiplier", 0.0)?;
                        let divisor: f64 = if log_multiplier != 0.0 { mscale(log_multiplier) } else { 1.0 };
                        mscale(1.0) / divisor
                    };
                    let magnitude: f64 = yarn_magnitude * optional("rope.scaling.attn_factor", 1.0)?;
                    Yarn {
                        factor,
                        original_context: original,
                        beta_fast: optional("rope.scaling.yarn_beta_fast", 32.0)?,
                        beta_slow: optional("rope.scaling.yarn_beta_slow", 1.0)?,
                        ext_factor,
                        magnitude,
                    }
                }
                other => return Err(EngineError::Unsupported(format!("rope scaling {other:?}"))),
            },
        };
        let y: &Yarn = &yarn;
        // As f32, in which the frequencies and what they rotate are computed.
        let positive = |value: f64| value as f32 > 0.0 && (value as f32).is_finite();
        if !(positive(y.factor) && positive(1.0 / y.factor))
            || y.original_context == 0
            || !(y.ext_factor == 0.0 || positive(y.ext_factor))
            || !positive(y.magnitude)
            || !y.beta_fast.is_finite()
            || !y.beta_slow.is_finite()
        {
            return Err(EngineError::Invalid(format!("YaRN scaling {y:?}")));
        }
        Ok(Some(yarn))
    }

    /// The experts `0..count` of the merged tensors `<prefix>_{gate,up,down}_exps.weight`,
    /// which hold `count` matrices each (`[columns, rows, count]`).
    pub fn experts(
        &self,
        prefix: &str,
        hidden: usize,
        feed_forward: usize,
        count: usize,
    ) -> Result<Vec<ExpertMatrices>, EngineError> {
        if self.has(&format!("{prefix}_gate_up_exps.weight")) {
            return Err(EngineError::Unsupported(format!("{prefix}_gate_up_exps.weight (merged expert gate and up)")));
        }
        let gate: Vec<Matrix> = self.matrices(&format!("{prefix}_gate_exps.weight"), hidden, feed_forward, count)?;
        let up: Vec<Matrix> = self.matrices(&format!("{prefix}_up_exps.weight"), hidden, feed_forward, count)?;
        let down: Vec<Matrix> = self.matrices(&format!("{prefix}_down_exps.weight"), feed_forward, hidden, count)?;
        Ok(gate
            .into_iter()
            .zip(up)
            .zip(down)
            .map(|((gate, up), down)| ExpertMatrices { gate: Some(gate), up, down })
            .collect())
    }
}
