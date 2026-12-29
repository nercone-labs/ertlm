use std::collections::{HashMap, TryReserveError};
use std::fs::{File, Metadata};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use ertlm_quant::GGMLType;
use memmap2::Mmap;

use crate::errors::GGUFError;
use crate::value::{GGUFArray, GGUFValue, GGUFValueType};

/// Bounds on what a GGUF header may ask the reader to allocate. A file that
/// exceeds one is refused rather than trusted.
#[derive(Clone, Copy, Debug)]
pub struct GGUFLimits {
    /// Longest string (key, value or tensor name), in bytes.
    pub max_string_bytes: u64,
    /// Most elements of one metadata array. A 250K vocabulary with merges
    /// needs about 250K; n-gram hash tables may hold a few million integers.
    pub max_array_elements: u64,
    /// Most metadata entries.
    pub max_metadata_entries: u64,
    /// Most tensors in one file.
    pub max_tensors: u64,
    /// Most dimensions of one tensor (ggml's `GGML_MAX_DIMS`).
    pub max_dimensions: u32,
    /// Logical bytes of parsed metadata and tensor directories, including
    /// their indexes, across all shards opened as one model. Excludes the
    /// file mappings, allocator overhead and spare hash table capacity.
    /// A string array costs three machine words per string even when
    /// every string is empty, so header data can take several times its
    /// size in the file.
    pub max_header_memory: u64,
}

impl Default for GGUFLimits {
    fn default() -> GGUFLimits {
        GGUFLimits {
            max_string_bytes: 64 << 20,
            max_array_elements: 1 << 26,
            max_metadata_entries: 1 << 16,
            max_tensors: 1 << 20,
            max_dimensions: 4,
            max_header_memory: 1 << 30,
        }
    }
}

/// Shared by every header and the model-wide tensor index. The amount
/// charged is independent of the number of parsing calls.
#[derive(Default)]
pub(crate) struct HeaderMemory(u64);

impl HeaderMemory {
    pub(crate) fn charge(&mut self, count: usize, each: usize, limit: u64) -> Result<(), GGUFError> {
        let total = (count as u64).checked_mul(each as u64).and_then(|n| self.0.checked_add(n));
        match total {
            Some(n) if n <= limit => {
                self.0 = n;
                Ok(())
            }
            _ => Err(GGUFError::Limit { what: "header memory", value: total.unwrap_or(u64::MAX), limit }),
        }
    }
}

fn allocation_error(_: TryReserveError) -> GGUFError {
    GGUFError::Unsupported("unable to reserve memory for GGUF headers".into())
}

pub(crate) fn reserved<T>(n: usize) -> Result<Vec<T>, GGUFError> {
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(allocation_error)?;
    Ok(values)
}

fn index(n: usize) -> Result<HashMap<String, usize>, GGUFError> {
    let mut map = HashMap::new();
    map.try_reserve(n).map_err(allocation_error)?;
    Ok(map)
}

fn copy_text(text: &str) -> Result<String, GGUFError> {
    let mut owned = String::new();
    owned.try_reserve_exact(text.len()).map_err(allocation_error)?;
    owned.push_str(text);
    Ok(owned)
}

/// One tensor of a GGUF file.
#[derive(Clone, Debug, PartialEq)]
pub struct GGUFTensorInfo {
    pub name: String,
    /// Dimensions, innermost first (ggml's `ne`): a matrix of `rows` rows of
    /// `columns` elements is `[columns, rows]`.
    pub dimensions: Vec<u64>,
    pub element_type: GGMLType,
    /// Offset of the data from the start of the data section.
    pub offset: u64,
    /// Size of the data in bytes.
    pub bytes: u64,
}

impl GGUFTensorInfo {
    /// The bytes of a tensor of these dimensions, as ggml sizes it: no
    /// dimensions are one element, a dimension of 0 is no element, and the
    /// element count (taken in order) and the size must fit.
    pub(crate) fn checked_size(name: &str, dimensions: &[u64], element_type: GGMLType) -> Result<u64, GGUFError> {
        let overflow = || GGUFError::Invalid(format!("tensor {name}: size overflows"));
        let elements: u64 = dimensions.iter().try_fold(1u64, |n, &dim| n.checked_mul(dim)).ok_or_else(overflow)?;
        let columns: u64 = dimensions.first().copied().unwrap_or(1);
        let row_bytes: u64 = element_type.row_bytes(columns).ok_or_else(|| {
            GGUFError::Invalid(format!("tensor {name}: row of {columns} does not fit {element_type} blocks"))
        })?;
        // Whole rows: the elements are a multiple of the columns.
        let rows: u64 = elements.checked_div(columns).unwrap_or(0);
        row_bytes.checked_mul(rows).ok_or_else(overflow)
    }

    /// The number of elements (`u64::MAX` if it does not fit, which no
    /// tensor read from a file reaches: its size was checked).
    pub fn elements(&self) -> u64 {
        self.dimensions.iter().fold(1u64, |n, d| n.saturating_mul(*d))
    }

    /// Length of the innermost dimension.
    pub fn columns(&self) -> u64 {
        self.dimensions.first().copied().unwrap_or(1)
    }

    /// The product of every dimension but the innermost (saturating, as
    /// [`GGUFTensorInfo::elements`]).
    pub fn rows(&self) -> u64 {
        self.dimensions.iter().skip(1).fold(1u64, |n, d| n.saturating_mul(*d))
    }

    /// Bytes of one row (innermost dimension).
    pub fn row_bytes(&self) -> u64 {
        self.element_type.row_bytes(self.columns()).unwrap_or(0)
    }
}

/// The parsed header of a GGUF file: version, metadata and tensor directory.
#[derive(Clone, Debug)]
pub struct GGUFHeader {
    pub version: u32,
    metadata: Vec<(String, GGUFValue)>,
    metadata_index: HashMap<String, usize>,
    tensors: Vec<GGUFTensorInfo>,
    tensor_index: HashMap<String, usize>,
    /// Offset of the data section from the start of the file.
    pub data_offset: u64,
    pub alignment: u64,
}

/// A little-endian cursor over the header bytes. Every read is bounds-checked.
struct Cursor<'a, 'm> {
    bytes: &'a [u8],
    at: usize,
    limits: GGUFLimits,
    /// Bytes of memory the values parsed so far take (see
    /// [`GGUFLimits::max_header_memory`]).
    memory: &'m mut HeaderMemory,
}

impl<'a> Cursor<'a, '_> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], GGUFError> {
        let end: usize = self.at.checked_add(n).ok_or(GGUFError::Truncated)?;
        let slice: &'a [u8] = self.bytes.get(self.at..end).ok_or(GGUFError::Truncated)?;
        self.at = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GGUFError> {
        Ok(self.take(N)?.try_into().expect("take returns N bytes"))
    }

    fn u8(&mut self) -> Result<u8, GGUFError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, GGUFError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, GGUFError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn count(&mut self, limit: u64, what: &'static str) -> Result<usize, GGUFError> {
        let n: u64 = self.u64()?;
        let limit: u64 = limit.min(usize::MAX as u64);
        if n > limit {
            return Err(GGUFError::Limit { what, value: n, limit });
        }
        Ok(n as usize)
    }

    fn require_bytes(&self, bytes: usize) -> Result<(), GGUFError> {
        if bytes > self.bytes.len() - self.at { Err(GGUFError::Truncated) } else { Ok(()) }
    }

    /// Count `count` items of `each` bytes against the memory limit, before
    /// they are allocated.
    fn charge(&mut self, count: usize, each: usize) -> Result<(), GGUFError> {
        self.memory.charge(count, each, self.limits.max_header_memory)
    }

    fn string(&mut self) -> Result<String, GGUFError> {
        let n: usize = self.count(self.limits.max_string_bytes, "string length")?;
        self.charge(n, 1)?;
        let text: &str =
            std::str::from_utf8(self.take(n)?).map_err(|_| GGUFError::Invalid("string is not UTF-8".into()))?;
        copy_text(text)
    }

    fn value_type(&mut self) -> Result<GGUFValueType, GGUFError> {
        let id: u32 = self.u32()?;
        GGUFValueType::from_id(id).ok_or(GGUFError::Invalid(format!("unknown value type {id}")))
    }

    fn value(&mut self, value_type: GGUFValueType, depth: u32) -> Result<GGUFValue, GGUFError> {
        Ok(match value_type {
            GGUFValueType::U8 => GGUFValue::U8(self.u8()?),
            GGUFValueType::I8 => GGUFValue::I8(self.u8()? as i8),
            GGUFValueType::U16 => GGUFValue::U16(u16::from_le_bytes(self.array()?)),
            GGUFValueType::I16 => GGUFValue::I16(i16::from_le_bytes(self.array()?)),
            GGUFValueType::U32 => GGUFValue::U32(self.u32()?),
            GGUFValueType::I32 => GGUFValue::I32(i32::from_le_bytes(self.array()?)),
            GGUFValueType::U64 => GGUFValue::U64(self.u64()?),
            GGUFValueType::I64 => GGUFValue::I64(i64::from_le_bytes(self.array()?)),
            GGUFValueType::F32 => GGUFValue::F32(f32::from_le_bytes(self.array()?)),
            GGUFValueType::F64 => GGUFValue::F64(f64::from_le_bytes(self.array()?)),
            GGUFValueType::Bool => match self.u8()? {
                0 => GGUFValue::Bool(false),
                1 => GGUFValue::Bool(true),
                b => return Err(GGUFError::Invalid(format!("bool byte {b}"))),
            },
            GGUFValueType::String => GGUFValue::String(self.string()?),
            GGUFValueType::Array => GGUFValue::Array(self.array_value(depth)?),
        })
    }

    fn array_value(&mut self, depth: u32) -> Result<GGUFArray, GGUFError> {
        if depth >= GGUFHeader::MAX_ARRAY_DEPTH {
            return Err(GGUFError::Invalid("arrays nested more than 4 deep".into()));
        }
        let element_type: GGUFValueType = self.value_type()?;
        let n: usize = self.count(self.limits.max_array_elements, "array length")?;
        // Strings start with a length; arrays have both a type and a length.
        let minimum_width: usize = match element_type {
            GGUFValueType::U8 | GGUFValueType::I8 | GGUFValueType::Bool => 1,
            GGUFValueType::U16 | GGUFValueType::I16 => 2,
            GGUFValueType::U32 | GGUFValueType::I32 | GGUFValueType::F32 => 4,
            GGUFValueType::U64 | GGUFValueType::I64 | GGUFValueType::F64 | GGUFValueType::String => 8,
            GGUFValueType::Array => 12,
        };
        self.require_bytes(n.saturating_mul(minimum_width))?;
        self.charge(
            n,
            match element_type {
                GGUFValueType::String => std::mem::size_of::<String>(),
                GGUFValueType::Array => std::mem::size_of::<GGUFArray>(),
                _ => minimum_width,
            },
        )?;
        macro_rules! collect {
            ($variant:ident, $read:expr) => {{
                let mut v = reserved(n)?;
                for _ in 0..n {
                    v.push($read);
                }
                GGUFArray::$variant(v)
            }};
        }
        Ok(match element_type {
            GGUFValueType::U8 => {
                let mut v = reserved(n)?;
                v.extend_from_slice(self.take(n)?);
                GGUFArray::U8(v)
            }
            GGUFValueType::I8 => {
                let mut v = reserved(n)?;
                v.extend(self.take(n)?.iter().map(|b| *b as i8));
                GGUFArray::I8(v)
            }
            GGUFValueType::U16 => collect!(U16, u16::from_le_bytes(self.array()?)),
            GGUFValueType::I16 => collect!(I16, i16::from_le_bytes(self.array()?)),
            GGUFValueType::U32 => collect!(U32, self.u32()?),
            GGUFValueType::I32 => collect!(I32, i32::from_le_bytes(self.array()?)),
            GGUFValueType::U64 => collect!(U64, self.u64()?),
            GGUFValueType::I64 => collect!(I64, i64::from_le_bytes(self.array()?)),
            GGUFValueType::F32 => collect!(F32, f32::from_le_bytes(self.array()?)),
            GGUFValueType::F64 => collect!(F64, f64::from_le_bytes(self.array()?)),
            GGUFValueType::Bool => collect!(
                Bool,
                match self.u8()? {
                    0 => false,
                    1 => true,
                    b => return Err(GGUFError::Invalid(format!("bool byte {b}"))),
                }
            ),
            GGUFValueType::String => collect!(String, self.string()?),
            GGUFValueType::Array => collect!(Array, self.array_value(depth + 1)?),
        })
    }
}

impl GGUFHeader {
    /// The magic number at the start of every GGUF file.
    pub const MAGIC: [u8; 4] = *b"GGUF";
    /// Data alignment when `general.alignment` is absent.
    pub const DEFAULT_ALIGNMENT: u64 = 32;
    /// The versions this reader understands (2 and 3 differ only in that 3
    /// may be big-endian, which is refused).
    pub const VERSIONS: [u32; 2] = [2, 3];
    pub(crate) const MAX_ARRAY_DEPTH: u32 = 4;

    pub(crate) fn checked_alignment(value: Option<&GGUFValue>) -> Result<u64, GGUFError> {
        match value {
            None => Ok(GGUFHeader::DEFAULT_ALIGNMENT),
            // (The specification asks for a multiple of 8, and ggml for a power of two.)
            Some(GGUFValue::U32(a)) if a.is_power_of_two() && *a >= 8 => Ok(u64::from(*a)),
            Some(_) => Err(GGUFError::Invalid("general.alignment must be a uint32, a power of two from 8 on".into())),
        }
    }

    /// Parse the header at the start of `bytes`. `file_len` is the length of
    /// the whole file, against which tensor extents are checked.
    pub fn parse(bytes: &[u8], file_len: u64, limits: GGUFLimits) -> Result<GGUFHeader, GGUFError> {
        Self::parse_header(bytes, file_len, limits, &mut HeaderMemory::default())
    }

    fn parse_header(
        bytes: &[u8],
        file_len: u64,
        limits: GGUFLimits,
        memory: &mut HeaderMemory,
    ) -> Result<GGUFHeader, GGUFError> {
        let prefix: usize = bytes.len().min(usize::try_from(file_len).unwrap_or(usize::MAX));
        let mut c: Cursor = Cursor { bytes: &bytes[..prefix], at: 0, limits, memory };
        if c.array::<4>()? != GGUFHeader::MAGIC {
            return Err(GGUFError::Invalid("not a GGUF file (bad magic)".into()));
        }
        let version: u32 = c.u32()?;
        if !GGUFHeader::VERSIONS.contains(&version) {
            if GGUFHeader::VERSIONS.contains(&version.swap_bytes()) {
                return Err(GGUFError::Unsupported("big-endian GGUF".into()));
            }
            return Err(GGUFError::Unsupported(format!("GGUF version {version}")));
        }
        let n_tensors: usize = c.count(limits.max_tensors, "tensor count")?;
        let n_metadata: usize = c.count(limits.max_metadata_entries, "metadata count")?;
        // One key length, type and byte per metadata entry, and a name
        // length, dimension count, type and offset per tensor directory entry.
        let directory: usize = n_tensors.saturating_mul(24);
        c.require_bytes(n_metadata.saturating_mul(13).saturating_add(directory))?;
        // The entries themselves and their places in the indexes.
        c.charge(n_metadata, std::mem::size_of::<(String, GGUFValue)>() + std::mem::size_of::<(String, usize)>())?;
        c.charge(n_tensors, std::mem::size_of::<GGUFTensorInfo>() + std::mem::size_of::<(String, usize)>())?;

        let mut metadata: Vec<(String, GGUFValue)> = reserved(n_metadata)?;
        let mut metadata_index: HashMap<String, usize> = index(n_metadata)?;
        for _ in 0..n_metadata {
            let key: String = c.string()?;
            // Its key again in the index.
            c.charge(key.len(), 1)?;
            let value_type: GGUFValueType = c.value_type()?;
            // What is wrong with a value names its key.
            let value: GGUFValue = c.value(value_type, 0).map_err(|e| match e {
                GGUFError::Invalid(why) => GGUFError::Invalid(format!("metadata {key}: {why}")),
                other => other,
            })?;
            if metadata_index.insert(copy_text(&key)?, metadata.len()).is_some() {
                return Err(GGUFError::Invalid(format!("duplicate metadata key {key}")));
            }
            metadata.push((key, value));
        }

        let alignment: u64 =
            GGUFHeader::checked_alignment(metadata_index.get("general.alignment").map(|&i| &metadata[i].1))?;
        c.require_bytes(directory)?;

        let mut tensors: Vec<GGUFTensorInfo> = reserved(n_tensors)?;
        let mut tensor_index: HashMap<String, usize> = index(n_tensors)?;
        let mut next_offset: u64 = 0;
        for _ in 0..n_tensors {
            let name: String = c.string()?;
            let n_dims: u32 = c.u32()?;
            if n_dims > limits.max_dimensions {
                return Err(GGUFError::Invalid(format!("tensor {name}: {n_dims} dimensions")));
            }
            // Its name again in the index, and its dimensions.
            c.charge(name.len(), 1)?;
            c.charge(n_dims as usize, 8)?;
            c.require_bytes((n_dims as usize).saturating_mul(8).saturating_add(12))?;
            let mut dimensions: Vec<u64> = reserved(n_dims as usize)?;
            for _ in 0..n_dims {
                dimensions.push(c.u64()?);
            }
            let type_id: u32 = c.u32()?;
            let element_type: GGMLType = GGMLType::from_id(type_id)
                .ok_or_else(|| GGUFError::Unsupported(format!("tensor {name}: element type {type_id}")))?;
            let offset: u64 = c.u64()?;
            // Tensors lie one after another, each from a multiple of the
            // alignment on (ggml's rule): another offset is a damaged one,
            // which would give this tensor the bytes of others.
            if offset != next_offset {
                return Err(GGUFError::Invalid(format!("tensor {name}: offset {offset}, expected {next_offset}")));
            }
            let bytes: u64 = GGUFTensorInfo::checked_size(&name, &dimensions, element_type)?;
            next_offset = offset
                .checked_add(bytes)
                .and_then(|end: u64| end.checked_next_multiple_of(alignment))
                .ok_or_else(|| GGUFError::Invalid(format!("tensor {name}: size overflows")))?;
            if tensor_index.insert(copy_text(&name)?, tensors.len()).is_some() {
                return Err(GGUFError::Invalid(format!("duplicate tensor {name}")));
            }
            tensors.push(GGUFTensorInfo { name, dimensions, element_type, offset, bytes });
        }

        let data_offset: u64 = (c.at as u64).checked_next_multiple_of(alignment).ok_or(GGUFError::Truncated)?;
        for t in &tensors {
            let end: Option<u64> = data_offset.checked_add(t.offset).and_then(|s: u64| s.checked_add(t.bytes));
            if end.is_none_or(|e: u64| e > file_len) {
                return Err(GGUFError::Invalid(format!("tensor {} extends past the end of the file", t.name)));
            }
        }
        Ok(GGUFHeader { version, metadata, metadata_index, tensors, tensor_index, data_offset, alignment })
    }

    /// Metadata entries in file order.
    pub fn metadata(&self) -> &[(String, GGUFValue)] {
        &self.metadata
    }

    pub fn get(&self, key: &str) -> Option<&GGUFValue> {
        self.metadata_index.get(key).map(|&i: &usize| &self.metadata[i].1)
    }

    /// Tensors in file order.
    pub fn tensors(&self) -> &[GGUFTensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&GGUFTensorInfo> {
        self.tensor_index.get(name).map(|&i: &usize| &self.tensors[i])
    }
}

/// What tells one state of a file from another without reading it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileState {
    length: u64,
    /// `None` where the file system keeps no such time.
    modified: Option<SystemTime>,
    /// The device and the number of the file on it, where files have them.
    identity: Option<(u64, u64)>,
}

impl FileState {
    fn new(metadata: &Metadata) -> FileState {
        #[cfg(unix)]
        let identity: Option<(u64, u64)> = {
            use std::os::unix::fs::MetadataExt;
            Some((metadata.dev(), metadata.ino()))
        };
        #[cfg(not(unix))]
        let identity: Option<(u64, u64)> = None;
        FileState { length: metadata.len(), modified: metadata.modified().ok(), identity }
    }
}

/// A GGUF file, memory-mapped.
///
/// The mapping is read-only and shared; tensor data is never copied unless
/// the caller copies it. The file must not be written to while it is open:
/// what is written shows in the tensors, and reading past the end of a file
/// that was cut short ends the process. (`cp new.gguf model.gguf` does both.)
/// To put another model in its place, write that under another name and
/// rename it: the open file stays what it was. [`GGUFFile::check_unchanged`]
/// finds most changes.
pub struct GGUFFile {
    path: PathBuf,
    state: FileState,
    map: Mmap,
    header: GGUFHeader,
}

impl GGUFFile {
    pub fn open(path: &Path) -> Result<GGUFFile, GGUFError> {
        GGUFFile::open_with(path, GGUFLimits::default())
    }

    pub fn open_with(path: &Path, limits: GGUFLimits) -> Result<GGUFFile, GGUFError> {
        Self::open_header(path, limits, &mut HeaderMemory::default())
    }

    pub(crate) fn open_header(
        path: &Path,
        limits: GGUFLimits,
        memory: &mut HeaderMemory,
    ) -> Result<GGUFFile, GGUFError> {
        let file: File = File::open(path).map_err(|e| GGUFError::IO(path.to_path_buf(), e))?;
        let metadata: Metadata = file.metadata().map_err(|e| GGUFError::IO(path.to_path_buf(), e))?;
        let state: FileState = FileState::new(&metadata);
        // SAFETY: the mapping is read-only here, which is not enough: the
        // file must not change either, and no system lets a program forbid
        // that to others. Who opens a file is told so (see [`GGUFFile`]).
        // Against accidents every range is checked against the length of the
        // mapping, never one read from the file later, so that a file that
        // changes gives wrong numbers or a fault, and no access elsewhere.
        let map: Mmap = unsafe { Mmap::map(&file) }.map_err(|e| GGUFError::IO(path.to_path_buf(), e))?;
        if map.len() as u64 != state.length {
            return Err(GGUFError::Changed(path.to_path_buf()));
        }
        let header: GGUFHeader = GGUFHeader::parse_header(&map, map.len() as u64, limits, memory)
            .map_err(|e| GGUFError::File(path.to_path_buf(), Box::new(e)))?;
        Ok(GGUFFile { path: path.to_path_buf(), state, map, header })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &GGUFHeader {
        &self.header
    }

    /// An error if the file was written to since it was opened, by its
    /// length and the time of its last change.
    ///
    /// A file that is no longer at its path (removed, renamed, or another in
    /// its place) is no change: the mapping keeps the one that was opened.
    /// (Where files have no number to know them by, not on Unix, another
    /// file at the path is taken for a change.)
    /// This finds a change after it was made. It does not find one that
    /// restores both, nor keep a read from meeting one that comes later.
    pub fn check_unchanged(&self) -> Result<(), GGUFError> {
        let state: FileState = match std::fs::metadata(&self.path) {
            Ok(metadata) => FileState::new(&metadata),
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(GGUFError::IO(self.path.clone(), e)),
        };
        if state.identity == self.state.identity && state != self.state {
            return Err(GGUFError::Changed(self.path.clone()));
        }
        Ok(())
    }

    /// The whole mapped file.
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    /// The bytes of the file a tensor's data takes, if `info` lies inside
    /// the file (as every tensor of this file's own header does).
    fn extent(&self, info: &GGUFTensorInfo) -> Option<std::ops::Range<usize>> {
        let start: u64 = self.header.data_offset.checked_add(info.offset)?;
        let end: u64 = start.checked_add(info.bytes)?;
        (end <= self.map.len() as u64).then_some(start as usize..end as usize)
    }

    /// Read a described extent if it lies in this mapping's data section.
    /// This checks the byte range only. Use the file header for tensor identity.
    pub fn try_tensor_data(&self, info: &GGUFTensorInfo) -> Option<&[u8]> {
        self.map.get(self.extent(info)?)
    }

    /// The data of a tensor of this file.
    ///
    /// Panics if `info` describes bytes outside the file, which only an
    /// `info` that is not from this file's header can.
    pub fn tensor_data(&self, info: &GGUFTensorInfo) -> &[u8] {
        self.try_tensor_data(info)
            .unwrap_or_else(|| panic!("tensor {} is not a tensor of {}", info.name, self.path.display()))
    }

    /// Advise the kernel how a tensor will be read. An `info` that is not
    /// inside this file is an error, and no memory is advised.
    pub fn advise(&self, info: &GGUFTensorInfo, advice: memmap2::Advice) -> std::io::Result<()> {
        let extent: std::ops::Range<usize> = self.extent(info).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("tensor {} is outside the file", info.name))
        })?;
        #[cfg(unix)]
        {
            self.map.advise_range(advice, extent.start, extent.len())
        }
        #[cfg(not(unix))]
        {
            let _ = (extent, advice);
            Ok(())
        }
    }
}
