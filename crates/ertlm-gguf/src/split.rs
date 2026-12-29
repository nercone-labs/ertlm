use std::path::{Path, PathBuf};

use crate::errors::GGUFError;
use crate::file::{GGUFFile, GGUFLimits, GGUFTensorInfo, HeaderMemory, reserved};
use crate::value::GGUFValue;

/// A model stored as one GGUF file or as the shards of a split
/// (`name-00001-of-00003.gguf`, with `split.count` and `split.no` metadata, as
/// llama.cpp's `gguf-split` writes them).
///
/// Metadata comes from the first shard; tensors from every shard.
pub struct GGUFSplit {
    files: Vec<GGUFFile>,
    // The single-file case already has an index. For a split, sort the
    // locations by name without duplicating the names again.
    locations: Vec<(usize, usize)>,
    bytes: u64,
}

/// A tensor of a [`GGUFSplit`], with the shard it lives in.
#[derive(Clone, Copy)]
pub struct GGUFTensor<'a> {
    pub file: &'a GGUFFile,
    pub info: &'a GGUFTensorInfo,
}

impl<'a> GGUFTensor<'a> {
    pub fn data(&self) -> &'a [u8] {
        self.file.tensor_data(self.info)
    }
}

impl GGUFSplit {
    /// The split key holding the number of shards.
    pub const COUNT_KEY: &'static str = "split.count";
    /// The split key holding the (zero-based) shard number.
    pub const NUMBER_KEY: &'static str = "split.no";

    /// Open `path` and, if it is a shard of a split, the other shards beside
    /// it. `path` may name any shard. A file whose metadata says it is a
    /// shard but whose name does not is refused: open it under its shard
    /// name, or alone with [`GGUFSplit::open_single`].
    pub fn open(path: &Path) -> Result<GGUFSplit, GGUFError> {
        GGUFSplit::open_with(path, GGUFLimits::default())
    }

    /// Open only the file `path`, even if it is a shard of a split (its
    /// tensors alone).
    pub fn open_single(path: &Path) -> Result<GGUFSplit, GGUFError> {
        GGUFSplit::open_paths(&[path.to_path_buf()], GGUFLimits::default())
    }

    pub fn open_with(path: &Path, limits: GGUFLimits) -> Result<GGUFSplit, GGUFError> {
        let paths: Vec<PathBuf> = GGUFSplit::shard_paths(path)?;
        let split: GGUFSplit = GGUFSplit::open_paths(&paths, limits)?;
        // A shard under another name: its fellows cannot be found by name,
        // and without them the model would silently lack their tensors.
        if let ([only], Some(count)) = (paths.as_slice(), split.get(GGUFSplit::COUNT_KEY).and_then(GGUFValue::as_u64))
            && count > 1
        {
            return Err(GGUFError::Invalid(format!(
                "{} is one shard of {count} but is not named name-NNNNN-of-NNNNN.gguf, so the others cannot be found",
                only.display()
            )));
        }
        Ok(split)
    }

    /// Open the given shards, in order (one path for an unsplit file).
    /// All shards share the same [header budget](GGUFLimits::max_header_memory).
    pub fn open_paths(paths: &[PathBuf], limits: GGUFLimits) -> Result<GGUFSplit, GGUFError> {
        if paths.is_empty() {
            return Err(GGUFError::Invalid("no GGUF paths provided".into()));
        }
        let mut files: Vec<GGUFFile> = reserved(paths.len())?;
        let mut memory = HeaderMemory::default();
        let mut bytes = 0u64;
        let mut entries = 0usize;
        for (i, p) in paths.iter().enumerate() {
            let file: GGUFFile = GGUFFile::open_header(p, limits, &mut memory)?;
            if paths.len() > 1 {
                let count: Option<u64> = file.header().get(GGUFSplit::COUNT_KEY).and_then(GGUFValue::as_u64);
                let number: Option<u64> = file.header().get(GGUFSplit::NUMBER_KEY).and_then(GGUFValue::as_u64);
                if count != Some(paths.len() as u64) || number != Some(i as u64) {
                    return Err(GGUFError::Invalid(format!(
                        "{}: split metadata says shard {number:?} of {count:?}, expected {i} of {}",
                        p.display(),
                        paths.len()
                    )));
                }
                let n = file.header().tensors().len();
                memory.charge(n, std::mem::size_of::<(usize, usize)>(), limits.max_header_memory)?;
                entries = entries.checked_add(n).ok_or_else(|| GGUFError::Invalid("too many tensors".into()))?;
            }
            for t in file.header().tensors() {
                bytes = bytes
                    .checked_add(t.bytes)
                    .ok_or_else(|| GGUFError::Invalid("total tensor size overflows".into()))?;
            }
            files.push(file);
        }

        let mut locations = reserved(entries)?;
        if entries > 0 {
            for (f, file) in files.iter().enumerate() {
                locations.extend((0..file.header().tensors().len()).map(|i| (f, i)));
            }
            let name = |&(f, i): &(usize, usize)| files[f].header().tensors()[i].name.as_str();
            locations.sort_unstable_by(|a, b| name(a).cmp(name(b)));
            for pair in locations.windows(2) {
                if name(&pair[0]) == name(&pair[1]) {
                    return Err(GGUFError::Invalid(format!("tensor {} is in two shards", name(&pair[0]))));
                }
            }
        }
        Ok(GGUFSplit { files, locations, bytes })
    }

    /// The paths of every shard of the split `path` belongs to, in order; just
    /// `path` if its name is not that of a shard.
    pub fn shard_paths(path: &Path) -> Result<Vec<PathBuf>, GGUFError> {
        let name: &str = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let Some((prefix, number, count)) = GGUFSplit::parse_shard_name(name) else {
            return Ok(vec![path.to_path_buf()]);
        };
        if number == 0 || number > count {
            return Err(GGUFError::Invalid(format!("{name}: shard {number} of {count}")));
        }
        let directory: &Path = path.parent().unwrap_or(Path::new("."));
        Ok((1..=count).map(|n: u32| directory.join(format!("{prefix}-{n:05}-of-{count:05}.gguf"))).collect())
    }

    /// Split `name-00002-of-00005.gguf` into ("name", 2, 5).
    pub fn parse_shard_name(name: &str) -> Option<(&str, u32, u32)> {
        let stem: &str = name.strip_suffix(".gguf")?;
        let (rest, count) = stem.rsplit_once("-of-")?;
        let (prefix, number) = rest.rsplit_once('-')?;
        if number.len() != 5 || count.len() != 5 || !number.bytes().chain(count.bytes()).all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some((prefix, number.parse().ok()?, count.parse().ok()?))
    }

    pub fn files(&self) -> &[GGUFFile] {
        &self.files
    }

    /// An error if one of the files was written to since it was opened (see
    /// [`GGUFFile::check_unchanged`]).
    pub fn check_unchanged(&self) -> Result<(), GGUFError> {
        self.files.iter().try_for_each(GGUFFile::check_unchanged)
    }

    /// A metadata value of the first shard.
    pub fn get(&self, key: &str) -> Option<&GGUFValue> {
        self.files[0].header().get(key)
    }

    /// Metadata of the first shard, in file order.
    pub fn metadata(&self) -> &[(String, GGUFValue)] {
        self.files[0].header().metadata()
    }

    pub fn tensor(&self, name: &str) -> Option<GGUFTensor<'_>> {
        if let [file] = self.files.as_slice() {
            return Some(GGUFTensor { file, info: file.header().tensor(name)? });
        }
        let at = self
            .locations
            .binary_search_by(|&(f, i)| self.files[f].header().tensors()[i].name.as_str().cmp(name))
            .ok()?;
        let (f, t) = self.locations[at];
        let file: &GGUFFile = &self.files[f];
        Some(GGUFTensor { file, info: &file.header().tensors()[t] })
    }

    /// Every tensor, shard by shard, in file order.
    pub fn tensors(&self) -> impl Iterator<Item = GGUFTensor<'_>> {
        self.files
            .iter()
            .flat_map(|file: &GGUFFile| file.header().tensors().iter().map(move |info| GGUFTensor { file, info }))
    }

    /// Total bytes of tensor data.
    pub fn tensor_bytes(&self) -> u64 {
        self.bytes
    }
}
