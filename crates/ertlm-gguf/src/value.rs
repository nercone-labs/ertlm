use std::fmt;

/// The type tag of a GGUF metadata value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GGUFValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl GGUFValueType {
    pub fn from_id(id: u32) -> Option<GGUFValueType> {
        Some(match id {
            0 => GGUFValueType::U8,
            1 => GGUFValueType::I8,
            2 => GGUFValueType::U16,
            3 => GGUFValueType::I16,
            4 => GGUFValueType::U32,
            5 => GGUFValueType::I32,
            6 => GGUFValueType::F32,
            7 => GGUFValueType::Bool,
            8 => GGUFValueType::String,
            9 => GGUFValueType::Array,
            10 => GGUFValueType::U64,
            11 => GGUFValueType::I64,
            12 => GGUFValueType::F64,
            _ => return None,
        })
    }
}

/// A GGUF metadata value.
///
/// Arrays of one scalar type are kept in a typed vector, so a vocabulary of
/// 250,000 strings or a table of a million integers costs one allocation per
/// element at most and no tag per element.
#[derive(Clone, Debug, PartialEq)]
pub enum GGUFValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(GGUFArray),
}

/// A GGUF metadata array.
#[derive(Clone, Debug, PartialEq)]
pub enum GGUFArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    String(Vec<String>),
    /// An array of arrays (allowed by the format, used by no known model).
    Array(Vec<GGUFArray>),
}

impl GGUFValue {
    pub fn value_type(&self) -> GGUFValueType {
        match self {
            GGUFValue::U8(_) => GGUFValueType::U8,
            GGUFValue::I8(_) => GGUFValueType::I8,
            GGUFValue::U16(_) => GGUFValueType::U16,
            GGUFValue::I16(_) => GGUFValueType::I16,
            GGUFValue::U32(_) => GGUFValueType::U32,
            GGUFValue::I32(_) => GGUFValueType::I32,
            GGUFValue::U64(_) => GGUFValueType::U64,
            GGUFValue::I64(_) => GGUFValueType::I64,
            GGUFValue::F32(_) => GGUFValueType::F32,
            GGUFValue::F64(_) => GGUFValueType::F64,
            GGUFValue::Bool(_) => GGUFValueType::Bool,
            GGUFValue::String(_) => GGUFValueType::String,
            GGUFValue::Array(_) => GGUFValueType::Array,
        }
    }

    /// The value as an unsigned integer, if it is a non-negative integer of
    /// any width.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GGUFValue::U8(v) => Some(v as u64),
            GGUFValue::U16(v) => Some(v as u64),
            GGUFValue::U32(v) => Some(v as u64),
            GGUFValue::U64(v) => Some(v),
            GGUFValue::I8(v) => u64::try_from(v).ok(),
            GGUFValue::I16(v) => u64::try_from(v).ok(),
            GGUFValue::I32(v) => u64::try_from(v).ok(),
            GGUFValue::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as a signed integer, if it is an integer that fits.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            GGUFValue::I8(v) => Some(v as i64),
            GGUFValue::I16(v) => Some(v as i64),
            GGUFValue::I32(v) => Some(v as i64),
            GGUFValue::I64(v) => Some(v),
            GGUFValue::U8(v) => Some(v as i64),
            GGUFValue::U16(v) => Some(v as i64),
            GGUFValue::U32(v) => Some(v as i64),
            GGUFValue::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as a float, if it is a float or an integer.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            GGUFValue::F32(v) => Some(v as f64),
            GGUFValue::F64(v) => Some(v),
            GGUFValue::U64(v) => Some(v as f64),
            _ => self.as_i64().map(|v: i64| v as f64),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GGUFValue::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GGUFValue::String(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&GGUFArray> {
        match self {
            GGUFValue::Array(v) => Some(v),
            _ => None,
        }
    }
}

impl GGUFArray {
    pub fn len(&self) -> usize {
        match self {
            GGUFArray::U8(v) => v.len(),
            GGUFArray::I8(v) => v.len(),
            GGUFArray::U16(v) => v.len(),
            GGUFArray::I16(v) => v.len(),
            GGUFArray::U32(v) => v.len(),
            GGUFArray::I32(v) => v.len(),
            GGUFArray::U64(v) => v.len(),
            GGUFArray::I64(v) => v.len(),
            GGUFArray::F32(v) => v.len(),
            GGUFArray::F64(v) => v.len(),
            GGUFArray::Bool(v) => v.len(),
            GGUFArray::String(v) => v.len(),
            GGUFArray::Array(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The type of the elements.
    pub fn element_type(&self) -> GGUFValueType {
        match self {
            GGUFArray::U8(_) => GGUFValueType::U8,
            GGUFArray::I8(_) => GGUFValueType::I8,
            GGUFArray::U16(_) => GGUFValueType::U16,
            GGUFArray::I16(_) => GGUFValueType::I16,
            GGUFArray::U32(_) => GGUFValueType::U32,
            GGUFArray::I32(_) => GGUFValueType::I32,
            GGUFArray::U64(_) => GGUFValueType::U64,
            GGUFArray::I64(_) => GGUFValueType::I64,
            GGUFArray::F32(_) => GGUFValueType::F32,
            GGUFArray::F64(_) => GGUFValueType::F64,
            GGUFArray::Bool(_) => GGUFValueType::Bool,
            GGUFArray::String(_) => GGUFValueType::String,
            GGUFArray::Array(_) => GGUFValueType::Array,
        }
    }

    /// The elements as signed integers, if every element is an integer that
    /// fits (any integer element type). Bools count as 0 and 1.
    pub fn to_i64s(&self) -> Option<Vec<i64>> {
        Some(match self {
            GGUFArray::U8(v) => v.iter().map(|x: &u8| *x as i64).collect(),
            GGUFArray::I8(v) => v.iter().map(|x: &i8| *x as i64).collect(),
            GGUFArray::U16(v) => v.iter().map(|x: &u16| *x as i64).collect(),
            GGUFArray::I16(v) => v.iter().map(|x: &i16| *x as i64).collect(),
            GGUFArray::U32(v) => v.iter().map(|x: &u32| *x as i64).collect(),
            GGUFArray::I32(v) => v.iter().map(|x: &i32| *x as i64).collect(),
            GGUFArray::I64(v) => v.clone(),
            GGUFArray::U64(v) => v.iter().map(|x: &u64| i64::try_from(*x).ok()).collect::<Option<Vec<i64>>>()?,
            GGUFArray::Bool(v) => v.iter().map(|x: &bool| *x as i64).collect(),
            _ => return None,
        })
    }

    /// The elements as floats, if they are floats or integers. Bools count
    /// as 0 and 1.
    pub fn to_f64s(&self) -> Option<Vec<f64>> {
        macro_rules! floats {
            ($values:expr) => {
                $values.iter().map(|&value| value as f64).collect()
            };
        }
        Some(match self {
            GGUFArray::U8(v) => floats!(v),
            GGUFArray::I8(v) => floats!(v),
            GGUFArray::U16(v) => floats!(v),
            GGUFArray::I16(v) => floats!(v),
            GGUFArray::U32(v) => floats!(v),
            GGUFArray::I32(v) => floats!(v),
            GGUFArray::U64(v) => floats!(v),
            GGUFArray::I64(v) => floats!(v),
            GGUFArray::F32(v) => floats!(v),
            GGUFArray::F64(v) => v.clone(),
            GGUFArray::Bool(v) => v.iter().map(|&value| f64::from(u8::from(value))).collect(),
            GGUFArray::String(_) | GGUFArray::Array(_) => return None,
        })
    }

    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            GGUFArray::String(v) => Some(v),
            _ => None,
        }
    }
}

impl fmt::Display for GGUFValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GGUFValue::U8(v) => write!(f, "{v}"),
            GGUFValue::I8(v) => write!(f, "{v}"),
            GGUFValue::U16(v) => write!(f, "{v}"),
            GGUFValue::I16(v) => write!(f, "{v}"),
            GGUFValue::U32(v) => write!(f, "{v}"),
            GGUFValue::I32(v) => write!(f, "{v}"),
            GGUFValue::U64(v) => write!(f, "{v}"),
            GGUFValue::I64(v) => write!(f, "{v}"),
            GGUFValue::F32(v) => write!(f, "{v}"),
            GGUFValue::F64(v) => write!(f, "{v}"),
            GGUFValue::Bool(v) => write!(f, "{v}"),
            GGUFValue::String(v) => write!(f, "{v:?}"),
            GGUFValue::Array(a) => write!(f, "[{} × {:?}]", a.len(), a.element_type()),
        }
    }
}
