//! The GGUF format, as specified in ggml's docs/gguf.md.

use ertlm_gguf::{GGUFArray, GGUFError, GGUFHeader, GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

struct Sample;

impl Sample {
    fn writer() -> GGUFWriter {
        let mut w: GGUFWriter = GGUFWriter::new();
        w.set("general.architecture", GGUFValue::String("test".into()))
            .set("test.block_count", GGUFValue::U32(2))
            .set("test.flag", GGUFValue::Bool(true))
            .set("test.ratio", GGUFValue::F32(0.25))
            .set("test.big", GGUFValue::U64(u64::MAX))
            .set("test.negative", GGUFValue::I64(-5))
            .set("test.layers", GGUFValue::Array(GGUFArray::I32(vec![0, 0, 4, 128])))
            .set("test.names", GGUFValue::Array(GGUFArray::String(vec!["a".into(), "ü".into(), String::new()])))
            .set("test.nested", GGUFValue::Array(GGUFArray::Array(vec![GGUFArray::U8(vec![1, 2])])));
        let values: Vec<f32> = (0..64).map(|i: i32| i as f32 * 0.5 - 7.0).collect();
        let mut q8: Vec<u8> = vec![0; 68];
        GGMLType::Q8_0.quantize(&values, &mut q8).unwrap();
        w.tensor("weight", &[32, 2], GGMLType::Q8_0, q8).unwrap();
        let f32s: Vec<u8> = (0..3).flat_map(|i: i32| (i as f32).to_le_bytes()).collect();
        w.tensor("bias", &[3], GGMLType::F32, f32s).unwrap();
        w
    }

    fn bytes() -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        Sample::writer().write_to(&mut out).unwrap();
        out
    }
}

#[test]
fn written_file_reads_back() {
    let bytes: Vec<u8> = Sample::bytes();
    let h: GGUFHeader = GGUFHeader::parse(&bytes, bytes.len() as u64, GGUFLimits::default()).unwrap();
    assert_eq!(h.version, 3);
    assert_eq!(h.alignment, 32);
    assert_eq!(h.data_offset % 32, 0, "data section is aligned");
    assert_eq!(h.get("test.block_count"), Some(&GGUFValue::U32(2)));
    assert_eq!(h.get("test.big").and_then(GGUFValue::as_u64), Some(u64::MAX));
    assert_eq!(h.get("test.big").and_then(GGUFValue::as_f64), Some(u64::MAX as f64));
    assert_eq!(h.get("test.negative").and_then(GGUFValue::as_u64), None);
    assert_eq!(h.get("test.negative").and_then(GGUFValue::as_i64), Some(-5));
    assert_eq!(h.get("test.layers").and_then(GGUFValue::as_array).unwrap().to_i64s(), Some(vec![0, 0, 4, 128]));
    let names = h.get("test.names").and_then(GGUFValue::as_array).unwrap().as_strings().unwrap();
    assert_eq!(names, ["a", "ü", ""]);
    assert_eq!(h.metadata()[0].0, "general.architecture", "metadata keeps file order");
    let weight = h.tensor("weight").unwrap();
    assert_eq!((weight.columns(), weight.rows(), weight.bytes), (32, 2, 68));
    let bias = h.tensor("bias").unwrap();
    assert_eq!(bias.offset % 32, 0, "every tensor offset is aligned");
    let start: usize = (h.data_offset + bias.offset) as usize;
    let data: &[u8] = &bytes[start..start + 12];
    assert_eq!(f32::from_le_bytes(data[8..12].try_into().unwrap()), 2.0);
}

#[test]
fn unsigned_arrays_convert_to_floats_across_the_full_range() {
    assert_eq!(GGUFArray::U64(vec![0, u64::MAX]).to_f64s(), Some(vec![0.0, u64::MAX as f64]));
    assert_eq!(GGUFArray::Bool(vec![false, true]).to_f64s(), Some(vec![0.0, 1.0]));
}

#[test]
fn custom_alignment_is_honoured() {
    let mut w: GGUFWriter = Sample::writer();
    w.set("general.alignment", GGUFValue::U32(64));
    let mut bytes: Vec<u8> = Vec::new();
    w.write_to(&mut bytes).unwrap();
    let h: GGUFHeader = GGUFHeader::parse(&bytes, bytes.len() as u64, GGUFLimits::default()).unwrap();
    assert_eq!(h.alignment, 64);
    assert_eq!(h.data_offset % 64, 0);
    assert!(h.tensors().iter().all(|t| t.offset % 64 == 0));
}

#[test]
fn writer_requires_valid_tensor_shapes_and_unique_names() {
    let mut writer: GGUFWriter = GGUFWriter::new();
    assert!(writer.tensor("weight", &[16, 2], GGMLType::Q8_0, vec![0; 34]).is_err());
    assert!(writer.tensor("weight", &[], GGMLType::F32, vec![0; 4]).is_err());
    assert!(writer.tensor("weight", &[1, 1, 1, 1, 1], GGMLType::F32, vec![0; 4]).is_err());
    assert!(writer.tensor("weight", &[u64::MAX, 2], GGMLType::F32, vec![]).is_err());
    writer.tensor("weight", &[1], GGMLType::F32, vec![0; 4]).unwrap();
    assert!(writer.tensor("weight", &[1], GGMLType::F32, vec![0; 4]).is_err());
}

#[test]
fn writer_validates_metadata_before_writing() {
    let mut writer: GGUFWriter = GGUFWriter::new();
    let mut bytes: Vec<u8> = Vec::new();
    for alignment in [GGUFValue::U32(0), GGUFValue::U32(3), GGUFValue::U32(4), GGUFValue::U32(24), GGUFValue::U64(64)] {
        writer.set("general.alignment", alignment);
        assert!(matches!(writer.write_to(&mut bytes), Err(GGUFError::Invalid(_))));
        assert!(bytes.is_empty());
    }
    writer.set("general.alignment", GGUFValue::U32(64));
    let array: GGUFArray = (0..4).fold(GGUFArray::U8(vec![]), |inner, _| GGUFArray::Array(vec![inner]));
    writer.set("test.nested", GGUFValue::Array(array));
    assert!(matches!(writer.write_to(&mut bytes), Err(GGUFError::Invalid(_))));
    assert!(bytes.is_empty());
}

/// The specification asks for a multiple of 8.
#[test]
fn reader_refuses_small_alignments() {
    let mut writer = Sample::writer();
    writer.set("general.alignment", GGUFValue::U32(64));
    let mut bytes: Vec<u8> = Vec::new();
    writer.write_to(&mut bytes).unwrap();
    let key = b"general.alignment";
    // (After the key comes the kind of the value, in four bytes.)
    let at = bytes.windows(key.len()).position(|window| window == key).unwrap() + key.len() + 4;
    let len = bytes.len() as u64;
    for (alignment, fits) in [(64u32, true), (0, false), (1, false), (4, false), (24, false)] {
        bytes[at..at + 4].copy_from_slice(&alignment.to_le_bytes());
        let parsed = GGUFHeader::parse(&bytes, len, GGUFLimits::default());
        assert_eq!(parsed.is_ok(), fits, "alignment {alignment}");
    }
}

#[test]
fn every_truncation_is_refused() {
    let bytes: Vec<u8> = Sample::bytes();
    let h: GGUFHeader = GGUFHeader::parse(&bytes, bytes.len() as u64, GGUFLimits::default()).unwrap();
    for cut in 0..h.data_offset as usize {
        let result = GGUFHeader::parse(&bytes[..cut], cut as u64, GGUFLimits::default());
        assert!(result.is_err(), "truncation at {cut} accepted");
    }
    // Tensor data shorter than the directory says.
    let bias = h.tensor("bias").unwrap();
    let short: u64 = h.data_offset + bias.offset + bias.bytes - 1;
    assert!(GGUFHeader::parse(&bytes, short, GGUFLimits::default()).is_err());
}

#[test]
fn bad_magic_version_and_endianness_are_refused() {
    let mut bytes: Vec<u8> = Sample::bytes();
    let len: u64 = bytes.len() as u64;
    bytes[0] = b'X';
    assert!(matches!(GGUFHeader::parse(&bytes, len, GGUFLimits::default()), Err(GGUFError::Invalid(_))));
    bytes[0] = b'G';
    bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(GGUFHeader::parse(&bytes, len, GGUFLimits::default()), Err(GGUFError::Unsupported(_))));
    bytes[4..8].copy_from_slice(&3u32.to_be_bytes());
    let e = GGUFHeader::parse(&bytes, len, GGUFLimits::default()).unwrap_err();
    assert!(e.to_string().contains("big-endian"), "{e}");
}

#[test]
fn limits_bound_allocations() {
    let bytes: Vec<u8> = Sample::bytes();
    let limits: GGUFLimits = GGUFLimits { max_array_elements: 2, ..GGUFLimits::default() };
    assert!(matches!(
        GGUFHeader::parse(&bytes, bytes.len() as u64, limits),
        Err(GGUFError::Limit { what: "array length", .. })
    ));
    // A huge declared count with no data behind it fails without allocating.
    let mut bytes: Vec<u8> = Sample::bytes();
    let len: u64 = bytes.len() as u64;
    bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(GGUFHeader::parse(&bytes, len, GGUFLimits::default()).is_err());
}

#[test]
fn shard_names() {
    assert_eq!(GGUFSplit::parse_shard_name("M-Q4-00002-of-00005.gguf"), Some(("M-Q4", 2, 5)));
    assert_eq!(GGUFSplit::parse_shard_name("model.gguf"), None);
    assert_eq!(GGUFSplit::parse_shard_name("x-2-of-5.gguf"), None);
    assert_eq!(GGUFSplit::parse_shard_name("x-00002-of-+0005.gguf"), None);
    let paths = GGUFSplit::shard_paths(std::path::Path::new("/m/a-00002-of-00002.gguf")).unwrap();
    assert_eq!(paths, [std::path::PathBuf::from("/m/a-00001-of-00002.gguf"), "/m/a-00002-of-00002.gguf".into()]);
}

#[test]
fn split_requires_at_least_one_file() {
    assert!(matches!(GGUFSplit::open_paths(&[], GGUFLimits::default()), Err(GGUFError::Invalid(_))));
}

#[test]
fn split_opens_every_shard() {
    let directory: std::path::PathBuf = std::env::temp_dir().join(format!("ertlm-gguf-split-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for n in 0..2u16 {
        let mut w: GGUFWriter = GGUFWriter::new();
        w.set("general.architecture", GGUFValue::String("test".into()))
            .set(GGUFSplit::COUNT_KEY, GGUFValue::U16(2))
            .set(GGUFSplit::NUMBER_KEY, GGUFValue::U16(n));
        w.tensor(&format!("t{n}"), &[1], GGMLType::F32, 1.5f32.to_le_bytes().to_vec()).unwrap();
        let mut f = std::fs::File::create(directory.join(format!("m-{:05}-of-00002.gguf", n + 1))).unwrap();
        w.write_to(&mut f).unwrap();
    }
    let split: GGUFSplit = GGUFSplit::open(&directory.join("m-00002-of-00002.gguf")).unwrap();
    assert_eq!(split.files().len(), 2);
    assert_eq!(split.tensor("t1").unwrap().data(), 1.5f32.to_le_bytes());
    assert_eq!(split.tensor_bytes(), 8);
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn the_header_memory_limit_bounds_what_all_values_take_together() {
    // Many empty strings: 8 bytes each in the file, three machine words each in memory.
    let mut w: GGUFWriter = GGUFWriter::new();
    for i in 0..8 {
        w.set(&format!("list.{i}"), GGUFValue::Array(GGUFArray::String(vec![String::new(); 1000])));
    }
    let mut bytes: Vec<u8> = Vec::new();
    w.write_to(&mut bytes).unwrap();
    let len: u64 = bytes.len() as u64;
    assert!(GGUFHeader::parse(&bytes, len, GGUFLimits::default()).is_ok());
    // Every item is within its own limit; together they exceed this one.
    let strings: u64 = 8 * 1000 * std::mem::size_of::<String>() as u64;
    let limits: GGUFLimits = GGUFLimits { max_header_memory: strings / 2, ..GGUFLimits::default() };
    assert!(matches!(GGUFHeader::parse(&bytes, len, limits), Err(GGUFError::Limit { what: "header memory", .. })));
    let limits: GGUFLimits = GGUFLimits { max_header_memory: strings * 2, ..GGUFLimits::default() };
    assert!(GGUFHeader::parse(&bytes, len, limits).is_ok());
}

#[test]
fn tensors_without_elements_and_without_dimensions_are_read_as_ggml_reads_them() {
    // A dimension of 0: no elements and no bytes.
    let mut w: GGUFWriter = GGUFWriter::new();
    w.tensor("empty", &[4, 0], GGMLType::F32, Vec::new()).unwrap();
    w.tensor("after", &[2], GGMLType::F32, vec![7; 8]).unwrap();
    let mut bytes: Vec<u8> = Vec::new();
    w.write_to(&mut bytes).unwrap();
    let h: GGUFHeader = GGUFHeader::parse(&bytes, bytes.len() as u64, GGUFLimits::default()).unwrap();
    let t = h.tensor("empty").unwrap();
    assert_eq!((t.elements(), t.rows(), t.bytes), (0, 0, 0));
    // An element count that does not fit is refused, wherever a 0 follows.
    let mut w: GGUFWriter = GGUFWriter::new();
    assert!(matches!(w.tensor("huge", &[1 << 40, 1 << 40, 0], GGMLType::F32, Vec::new()), Err(GGUFError::Invalid(_))));

    // No dimensions (written by hand: the writer makes none): one element.
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes()); // tensors
    bytes.extend_from_slice(&0u64.to_le_bytes()); // metadata entries
    bytes.extend_from_slice(&6u64.to_le_bytes());
    bytes.extend_from_slice(b"scalar");
    bytes.extend_from_slice(&0u32.to_le_bytes()); // dimensions
    bytes.extend_from_slice(&GGMLType::F32.id().to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes()); // offset
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&2.5f32.to_le_bytes());
    let h: GGUFHeader = GGUFHeader::parse(&bytes, bytes.len() as u64, GGUFLimits::default()).unwrap();
    let t = h.tensor("scalar").unwrap();
    assert_eq!((t.dimensions.len(), t.elements(), t.columns(), t.rows(), t.bytes), (0, 1, 1, 1, 4));
    // Its four bytes must be in the file.
    assert!(GGUFHeader::parse(&bytes[..bytes.len() - 1], bytes.len() as u64 - 1, GGUFLimits::default()).is_err());
}

#[test]
fn element_counts_saturate() {
    let info = ertlm_gguf::GGUFTensorInfo {
        name: "made by hand".into(),
        dimensions: vec![u64::MAX, 3, 5],
        element_type: GGMLType::F32,
        offset: 0,
        bytes: 0,
    };
    assert_eq!((info.elements(), info.rows()), (u64::MAX, 15));
}

#[test]
fn a_shard_under_another_name_is_refused_unless_opened_alone() {
    let directory: std::path::PathBuf = std::env::temp_dir().join(format!("ertlm-gguf-lone-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let mut w: GGUFWriter = GGUFWriter::new();
    w.set("general.architecture", GGUFValue::String("test".into()))
        .set(GGUFSplit::COUNT_KEY, GGUFValue::U16(3))
        .set(GGUFSplit::NUMBER_KEY, GGUFValue::U16(0));
    w.tensor("t0", &[1], GGMLType::F32, 1.5f32.to_le_bytes().to_vec()).unwrap();
    let path: std::path::PathBuf = directory.join("renamed.gguf");
    w.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
    let refused = GGUFSplit::open(&path).err().expect("a shard without its fellows");
    assert!(refused.to_string().contains("renamed.gguf") && refused.to_string().contains('3'), "{refused}");
    assert_eq!(GGUFSplit::open_single(&path).unwrap().files().len(), 1);
    // The smallest split has two parts.
    let mut w: GGUFWriter = GGUFWriter::new();
    w.set("general.architecture", GGUFValue::String("test".into()))
        .set(GGUFSplit::COUNT_KEY, GGUFValue::U16(2))
        .set(GGUFSplit::NUMBER_KEY, GGUFValue::U16(1));
    w.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
    assert!(GGUFSplit::open(&path).is_err());
    assert!(GGUFSplit::open_single(&path).is_ok());
    // A file that is whole opens under any name.
    let mut w: GGUFWriter = GGUFWriter::new();
    w.set("general.architecture", GGUFValue::String("test".into())).set(GGUFSplit::COUNT_KEY, GGUFValue::U16(1));
    w.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
    assert!(GGUFSplit::open(&path).is_ok());
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn errors_say_where() {
    // A metadata string that is not UTF-8: the error names its key.
    let mut w: GGUFWriter = GGUFWriter::new();
    w.set("some.key", GGUFValue::String("abcdefgh".into()));
    let mut bytes: Vec<u8> = Vec::new();
    w.write_to(&mut bytes).unwrap();
    let at: usize = bytes.windows(8).position(|w| w == b"abcdefgh").unwrap();
    bytes[at] = 0xFF;
    let error = GGUFHeader::parse(&bytes, bytes.len() as u64, GGUFLimits::default()).unwrap_err();
    assert!(matches!(error, GGUFError::Invalid(_)) && error.to_string().contains("some.key"), "{error}");
    // A file that cannot be parsed: the error names the file.
    let path: std::path::PathBuf = std::env::temp_dir().join(format!("ertlm-gguf-bad-{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let error = ertlm_gguf::GGUFFile::open(&path).err().expect("an invalid file");
    assert!(matches!(error, GGUFError::File(..)) && error.to_string().contains("ertlm-gguf-bad-"), "{error}");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_tensor_of_another_file_is_not_read_or_advised() {
    let path: std::path::PathBuf = std::env::temp_dir().join(format!("ertlm-gguf-extent-{}.gguf", std::process::id()));
    let mut w: GGUFWriter = GGUFWriter::new();
    w.tensor("t", &[2], GGMLType::F32, vec![1; 8]).unwrap();
    w.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
    let file = ertlm_gguf::GGUFFile::open(&path).unwrap();
    let own = file.header().tensor("t").unwrap().clone();
    assert_eq!(file.tensor_data(&own), [1; 8]);
    assert_eq!(file.try_tensor_data(&own), Some([1; 8].as_slice()));
    assert!(file.advise(&own, memmap2::Advice::Sequential).is_ok());
    // (The last one ends inside the file only if counted from the file's
    // start instead of the data's.)
    let (length, data): (u64, u64) = (file.bytes().len() as u64, file.header().data_offset);
    assert!(data > 0);
    for (offset, bytes) in [(0, 1 << 30), (u64::MAX - 3, 8), (1 << 40, 8), (0, length - data + 1)] {
        let foreign = ertlm_gguf::GGUFTensorInfo { offset, bytes, ..own.clone() };
        assert!(file.try_tensor_data(&foreign).is_none());
        assert!(file.advise(&foreign, memmap2::Advice::Sequential).is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| file.tensor_data(&foreign).len())).is_err());
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn all_shards_share_the_header_budget_and_keep_directory_order() {
    let root = std::env::temp_dir().join(format!("ertlm-gguf-budget-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let paths = [root.join("one.gguf"), root.join("two.gguf")];
    // Each file has 8 KiB of raw metadata plus a small directory.
    let one = GGUFLimits { max_header_memory: 12 << 10, ..GGUFLimits::default() };
    let write = |i: usize, names: [&str; 2]| {
        let mut w = GGUFWriter::new();
        w.set(GGUFSplit::COUNT_KEY, GGUFValue::U16(2))
            .set(GGUFSplit::NUMBER_KEY, GGUFValue::U16(i as u16))
            .set("bytes", GGUFValue::Array(GGUFArray::I8(vec![-100; 8192])));
        for (j, name) in names.iter().enumerate() {
            w.tensor(name, &[1], GGMLType::F32, vec![(2 * i + j) as u8; 4]).unwrap();
        }
        w.write_to(&mut std::fs::File::create(&paths[i]).unwrap()).unwrap();
    };
    write(0, ["z", "b"]);
    write(1, ["c", "a"]);
    for path in &paths {
        let split = GGUFSplit::open_paths(std::slice::from_ref(path), one).unwrap();
        assert_eq!(split.tensor_bytes(), 8);
        let first = split.tensors().next().unwrap();
        assert_eq!(split.tensor(&first.info.name).unwrap().data(), first.data());
        assert!(split.tensor("unknown").is_none());
        assert_eq!(split.get("bytes"), Some(&GGUFValue::Array(GGUFArray::I8(vec![-100; 8192]))));
    }
    match GGUFSplit::open_paths(&paths, one) {
        Err(GGUFError::File(path, cause)) => {
            assert_eq!(path, paths[1]);
            assert!(
                matches!(*cause, GGUFError::Limit { what:"header memory", limit, value } if limit==one.max_header_memory && value>limit)
            );
        }
        _ => panic!("expected a shared memory limit on the second shard"),
    }
    let two = GGUFLimits { max_header_memory: 24 << 10, ..one };
    let split = GGUFSplit::open_paths(&paths, two).unwrap();
    assert_eq!(split.tensor_bytes(), 16);
    assert_eq!(split.tensors().map(|t| t.info.name.as_str()).collect::<Vec<_>>(), ["z", "b", "c", "a"]);
    for (i, k) in ["z", "b", "c", "a"].iter().enumerate() {
        assert_eq!(split.tensor(k).unwrap().data(), [i as u8; 4]);
    }
    assert!(split.tensor("bb").is_none());
    drop(split);
    write(1, ["c", "z"]);
    assert!(matches!(GGUFSplit::open_paths(&paths,two),Err(GGUFError::Invalid(s)) if s.contains("two shards")));
    std::fs::remove_dir_all(root).unwrap();
}

/// ggml's reader takes the data of tensors only where its writer puts them:
/// each from the first multiple of the alignment after the one before.
#[test]
fn a_tensor_that_does_not_follow_the_one_before_is_refused() {
    for alignment in [8u32, 32, 128] {
        let mut w: GGUFWriter = GGUFWriter::new();
        w.set("general.alignment", GGUFValue::U32(alignment));
        for (name, bytes) in [("first", 3), ("second", 200), ("third", 1)] {
            w.tensor(name, &[bytes], GGMLType::I8, vec![1; bytes as usize]).unwrap();
        }
        let mut bytes: Vec<u8> = Vec::new();
        w.write_to(&mut bytes).unwrap();
        let parse = |bytes: &[u8]| GGUFHeader::parse(bytes, bytes.len() as u64, GGUFLimits::default());
        let step: u64 = u64::from(alignment);
        let expected: [u64; 3] = [0, step, step + 200u64.next_multiple_of(step)];
        let h: GGUFHeader = parse(&bytes).unwrap();
        assert_eq!(h.tensors().iter().map(|t| t.offset).collect::<Vec<u64>>(), expected);
        for (tensor, right) in h.tensors().iter().zip(expected) {
            // (After the name: the number of dimensions, one of them, the type.)
            let name: &[u8] = tensor.name.as_bytes();
            let at: usize = bytes.windows(name.len()).position(|w| w == name).unwrap() + name.len() + 4 + 8 + 4;
            assert_eq!(bytes[at..at + 8], right.to_le_bytes());
            for wrong in [0, step, 2 * step, right + 1, right.wrapping_sub(step), u64::MAX, u64::MAX - step + 1] {
                let mut damaged: Vec<u8> = bytes.clone();
                damaged[at..at + 8].copy_from_slice(&wrong.to_le_bytes());
                assert_eq!(parse(&damaged).is_ok(), wrong == right, "{} at {wrong}, not {right}", tensor.name);
            }
        }
    }
}

#[test]
fn a_file_written_to_while_open_is_found_and_one_replaced_by_renaming_stays() {
    let root: std::path::PathBuf = std::env::temp_dir().join(format!("ertlm-gguf-changed-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let (path, other) = (root.join("model.gguf"), root.join("other.gguf"));
    let written = |value: u8| -> Vec<u8> {
        let mut w: GGUFWriter = GGUFWriter::new();
        w.tensor("t", &[4], GGMLType::I8, vec![value; 4]).unwrap();
        let mut bytes: Vec<u8> = Vec::new();
        w.write_to(&mut bytes).unwrap();
        bytes
    };
    std::fs::write(&path, written(1)).unwrap();
    let split: GGUFSplit = GGUFSplit::open(&path).unwrap();
    assert!(split.check_unchanged().is_ok());
    assert!(std::fs::read(&path).is_ok() && split.check_unchanged().is_ok(), "reading changes nothing");

    #[cfg(unix)]
    {
        // Another file takes the name: the open one keeps its contents.
        std::fs::write(&other, written(2)).unwrap();
        std::fs::rename(&other, &path).unwrap();
        assert!(split.check_unchanged().is_ok());
        assert_eq!(split.tensor("t").unwrap().data(), [1; 4]);
        let split: GGUFSplit = GGUFSplit::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(split.check_unchanged().is_ok());
        assert_eq!(split.tensor("t").unwrap().data(), [2; 4]);
        std::fs::write(&path, written(1)).unwrap();
    }

    // Longer, and of the same length but of another time.
    let split: GGUFSplit = GGUFSplit::open(&path).unwrap();
    let mut longer: Vec<u8> = written(1);
    longer.push(0);
    std::fs::write(&path, &longer).unwrap();
    let error: GGUFError = split.check_unchanged().unwrap_err();
    assert!(matches!(&error, GGUFError::Changed(changed) if *changed == path), "{error}");
    assert!(error.to_string().contains("model.gguf"), "{error}");
    let file: ertlm_gguf::GGUFFile = ertlm_gguf::GGUFFile::open(&path).unwrap();
    let handle: std::fs::File = std::fs::File::options().write(true).open(&path).unwrap();
    handle.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5)).unwrap();
    assert!(matches!(file.check_unchanged(), Err(GGUFError::Changed(_))));
    drop((split, file));
    std::fs::remove_dir_all(&root).unwrap();
}
