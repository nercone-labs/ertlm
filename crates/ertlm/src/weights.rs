use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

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
#[derive(Clone)]
pub struct Weights {
    split: Arc<GGUFSplit>,
    architecture: String,
    overrides: Arc<HashMap<String, GGUFValue>>,
}

/// A metadata value that replaces, or adds to, the model file's: written
/// `KEY=TYPE:VALUE` with TYPE `int`, `float`, `bool` or `str` (llama.cpp's
/// `--override-kv`), e.g. `qwen35.rope.scaling.factor=float:4`.
#[derive(Clone, Debug, PartialEq)]
pub struct MetadataOverride {
    pub key: String,
    pub value: GGUFValue,
}

/// A two-dimensional tensor kept in the model file (memory-mapped, never
/// copied): `rows` rows of `columns` elements of `element_type`.
///
/// In GGUF a weight of a linear layer `y = W x` has its rows as outputs, so
/// `columns` is the input size and `rows` the output size.
#[derive(Clone)]
pub struct Matrix {
    split: Arc<GGUFSplit>,
    file: usize,
    range: Range<usize>,
    pub name: String,
    pub element_type: GGMLType,
    pub rows: usize,
    pub columns: usize,
    pub row_bytes: usize,
    /// Keep the GGUF format when placing a precision-sensitive projection.
    pub(crate) preserve_type: bool,
}

impl Matrix {
    /// The bytes of the whole matrix.
    pub fn bytes(&self) -> &[u8] {
        &self.split.files()[self.file].bytes()[self.range.clone()]
    }

    /// The whole mapping of the file the matrix is in, and the matrix's
    /// bytes in it (for what handles the memory itself: pinning it for a
    /// GPU, or telling whether matrices lie one after another).
    pub fn mapped_range(&self) -> (&[u8], Range<usize>) {
        (self.split.files()[self.file].bytes(), self.range.clone())
    }

    /// What keeps the file mapped, for a GPU to hold while it reads the
    /// matrix in place.
    #[cfg(feature = "gpu")]
    pub(crate) fn owner(&self) -> Arc<dyn std::any::Any + Send + Sync> {
        Arc::clone(&self.split) as Arc<dyn std::any::Any + Send + Sync>
    }

    /// The bytes of row `i`.
    pub fn row(&self, i: usize) -> &[u8] {
        &self.bytes()[i * self.row_bytes..(i + 1) * self.row_bytes]
    }

    /// Row `i` decoded to `f32`.
    pub fn decode_row(&self, i: usize, out: &mut [f32]) {
        // The row length was checked when the matrix was made, so this cannot fail.
        self.element_type.dequantize(self.row(i), out).expect("row length checked at load");
    }

    /// The rows `range` viewed as a matrix of their own (for merged tensors).
    pub fn rows_view(&self, range: Range<usize>) -> Matrix {
        assert!(range.end <= self.rows && range.start <= range.end);
        let start: usize = self.range.start + range.start * self.row_bytes;
        Matrix {
            split: Arc::clone(&self.split),
            file: self.file,
            range: start..start + range.len() * self.row_bytes,
            name: format!("{}[{}..{}]", self.name, range.start, range.end),
            element_type: self.element_type,
            rows: range.len(),
            columns: self.columns,
            row_bytes: self.row_bytes,
            preserve_type: self.preserve_type,
        }
    }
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
        Ok(Weights { split, architecture, overrides: Arc::new(HashMap::new()) })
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
    /// `zero`): what a norm's epsilon or a rope's base must be for the
    /// arithmetic to give numbers at all.
    pub fn positive(&self, key: &str, zero: bool) -> Result<f64, EngineError> {
        let value: f64 = self.f64(key)?;
        if value.is_finite() && (value > 0.0 || (zero && value == 0.0)) {
            Ok(value)
        } else {
            Err(EngineError::Invalid(format!("{}.{key} = {value} is out of range", self.architecture)))
        }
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

    /// `<architecture>.<key>` as a float for each of `layers` layers: one value
    /// for all, or a list with an entry per layer (or more).
    pub fn per_layer_f64(&self, key: &str, layers: usize) -> Result<Vec<f64>, EngineError> {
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
            return Ok(list[..layers].to_vec());
        }
        Ok(vec![self.f64(key)?; layers])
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
        self.split.tensor(name).ok_or_else(|| EngineError::Invalid(format!("missing tensor {name}")))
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
        self.view(name, t, columns, rows)
    }

    /// `t` (whose shape the caller checked) as a matrix of `rows` rows of `columns`.
    fn view(&self, name: &str, t: GGUFTensor<'_>, columns: usize, rows: usize) -> Result<Matrix, EngineError> {
        if t.info.element_type.is_integer() {
            return Err(EngineError::Unsupported(format!("{name} has integer type {}", t.info.element_type.name())));
        }
        // A GGUF tensor may be empty; no weight of a model is.
        if columns == 0 || rows == 0 {
            return Err(EngineError::Invalid(format!("{name} is empty ([{columns}, {rows}])")));
        }
        let file: usize = self
            .split
            .files()
            .iter()
            .position(|f| std::ptr::eq(f, t.file))
            .expect("a tensor's file belongs to its split");
        let start: usize = t.data().as_ptr() as usize - t.file.bytes().as_ptr() as usize;
        Ok(Matrix {
            split: Arc::clone(&self.split),
            file,
            preserve_type: false,
            range: start..start + t.data().len(),
            name: name.to_string(),
            element_type: t.info.element_type,
            rows,
            columns,
            row_bytes: t.info.row_bytes() as usize,
        })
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
        let all: Matrix = self.view(name, t, columns, rows * count)?;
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
}
