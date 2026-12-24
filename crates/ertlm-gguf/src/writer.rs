use std::io::Write;

use ertlm_quant::GGMLType;

use crate::errors::GGUFError;
use crate::file::{GGUFHeader, GGUFLimits, GGUFTensorInfo};
use crate::value::{GGUFArray, GGUFValue};

/// Builds a GGUF (version 3, little-endian) file: the inverse of
/// [`GGUFFile`](crate::GGUFFile).
#[derive(Default)]
pub struct GGUFWriter {
    metadata: Vec<(String, GGUFValue)>,
    tensors: Vec<(String, Vec<u64>, GGMLType, Vec<u8>)>,
}

impl GGUFWriter {
    pub fn new() -> GGUFWriter {
        GGUFWriter::default()
    }

    /// Add (or replace) a metadata entry.
    pub fn set(&mut self, key: &str, value: GGUFValue) -> &mut GGUFWriter {
        match self.metadata.iter_mut().find(|(k, _)| k == key) {
            Some(entry) => entry.1 = value,
            None => self.metadata.push((key.to_string(), value)),
        }
        self
    }

    /// Add a tensor. `dimensions` is innermost first; `data` must hold exactly
    /// the tensor's bytes.
    pub fn tensor(
        &mut self,
        name: &str,
        dimensions: &[u64],
        element_type: GGMLType,
        data: Vec<u8>,
    ) -> Result<&mut GGUFWriter, GGUFError> {
        // (A reader takes a tensor without dimensions as one element, as
        // ggml does; nothing writes one.)
        if dimensions.is_empty() || dimensions.len() > GGUFLimits::default().max_dimensions as usize {
            return Err(GGUFError::Invalid(format!("tensor {name}: {} dimensions", dimensions.len())));
        }
        if self.tensors.iter().any(|(existing, ..)| existing == name) {
            return Err(GGUFError::Invalid(format!("duplicate tensor {name}")));
        }
        let expected: u64 = GGUFTensorInfo::checked_size(name, dimensions, element_type)?;
        if expected != data.len() as u64 {
            return Err(GGUFError::Invalid(format!("tensor {name}: {} bytes, expected {expected}", data.len())));
        }
        self.tensors.push((name.to_string(), dimensions.to_vec(), element_type, data));
        Ok(self)
    }

    pub fn write_to(&self, out: &mut dyn Write) -> Result<(), GGUFError> {
        let io = |e: std::io::Error| GGUFError::IO("<writer>".into(), e);
        let alignment: u64 = GGUFHeader::checked_alignment(
            self.metadata.iter().find(|(k, _)| k == "general.alignment").map(|(_, value)| value),
        )?;
        let mut header: Vec<u8> = Vec::new();
        header.extend_from_slice(&GGUFHeader::MAGIC);
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            GGUFWriter::put_string(&mut header, key);
            header.extend_from_slice(&(value.value_type() as u32).to_le_bytes());
            GGUFWriter::put_value(&mut header, value)?;
        }
        let mut offset: u64 = 0;
        for (name, dimensions, element_type, data) in &self.tensors {
            GGUFWriter::put_string(&mut header, name);
            header.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
            for d in dimensions {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&element_type.id().to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
            offset = offset
                .checked_add(data.len() as u64)
                .and_then(|end| end.checked_next_multiple_of(alignment))
                .ok_or_else(|| GGUFError::Invalid("tensor data size overflows".into()))?;
        }
        out.write_all(&header).map_err(io)?;
        GGUFWriter::pad(out, header.len() as u64, alignment).map_err(io)?;
        for (_, _, _, data) in &self.tensors {
            out.write_all(data).map_err(io)?;
            GGUFWriter::pad(out, data.len() as u64, alignment).map_err(io)?;
        }
        Ok(())
    }

    fn pad(out: &mut dyn Write, length: u64, alignment: u64) -> std::io::Result<()> {
        const ZEROES: [u8; 4096] = [0; 4096];
        let mut remaining: u64 = (alignment - length % alignment) % alignment;
        while remaining != 0 {
            let chunk: usize = remaining.min(ZEROES.len() as u64) as usize;
            out.write_all(&ZEROES[..chunk])?;
            remaining -= chunk as u64;
        }
        Ok(())
    }

    fn put_string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn put_value(out: &mut Vec<u8>, value: &GGUFValue) -> Result<(), GGUFError> {
        match value {
            GGUFValue::U8(v) => out.push(*v),
            GGUFValue::I8(v) => out.push(*v as u8),
            GGUFValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
            GGUFValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
            GGUFValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GGUFValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GGUFValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GGUFValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GGUFValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GGUFValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GGUFValue::Bool(v) => out.push(*v as u8),
            GGUFValue::String(s) => GGUFWriter::put_string(out, s),
            GGUFValue::Array(a) => GGUFWriter::put_array(out, a, 0)?,
        }
        Ok(())
    }

    fn put_array(out: &mut Vec<u8>, array: &GGUFArray, depth: u32) -> Result<(), GGUFError> {
        if depth >= GGUFHeader::MAX_ARRAY_DEPTH {
            return Err(GGUFError::Invalid("arrays nested more than 4 deep".into()));
        }
        out.extend_from_slice(&(array.element_type() as u32).to_le_bytes());
        out.extend_from_slice(&(array.len() as u64).to_le_bytes());
        macro_rules! each {
            ($v:expr, $f:expr) => {
                for x in $v {
                    $f(out, x)
                }
            };
        }
        match array {
            GGUFArray::U8(v) => out.extend_from_slice(v),
            GGUFArray::I8(v) => each!(v, |o: &mut Vec<u8>, x: &i8| o.push(*x as u8)),
            GGUFArray::U16(v) => each!(v, |o: &mut Vec<u8>, x: &u16| o.extend_from_slice(&x.to_le_bytes())),
            GGUFArray::I16(v) => each!(v, |o: &mut Vec<u8>, x: &i16| o.extend_from_slice(&x.to_le_bytes())),
            GGUFArray::U32(v) => each!(v, |o: &mut Vec<u8>, x: &u32| o.extend_from_slice(&x.to_le_bytes())),
            GGUFArray::I32(v) => each!(v, |o: &mut Vec<u8>, x: &i32| o.extend_from_slice(&x.to_le_bytes())),
            GGUFArray::U64(v) => each!(v, |o: &mut Vec<u8>, x: &u64| o.extend_from_slice(&x.to_le_bytes())),
            GGUFArray::I64(v) => each!(v, |o: &mut Vec<u8>, x: &i64| o.extend_from_slice(&x.to_le_bytes())),
            GGUFArray::F32(v) => each!(v, |o: &mut Vec<u8>, x: &f32| o.extend_from_slice(&x.to_le_bytes())),
            GGUFArray::F64(v) => each!(v, |o: &mut Vec<u8>, x: &f64| o.extend_from_slice(&x.to_le_bytes())),
            GGUFArray::Bool(v) => each!(v, |o: &mut Vec<u8>, x: &bool| o.push(*x as u8)),
            GGUFArray::String(v) => each!(v, |o: &mut Vec<u8>, x: &String| GGUFWriter::put_string(o, x)),
            GGUFArray::Array(v) => {
                for inner in v {
                    GGUFWriter::put_array(out, inner, depth + 1)?;
                }
            }
        }
        Ok(())
    }
}
