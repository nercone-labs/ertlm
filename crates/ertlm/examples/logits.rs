//! Compare ErtLM's logits with a reference written by `tools/llama_logits.cpp`.
//!
//! ```text
//! logits MODEL.gguf REFERENCE.bin "text to tokenize"   (the ids go to ids.txt)
//! logits MODEL.gguf REFERENCE.bin                      (compare, ids from ids.txt)
//! logits --write MODEL.gguf NEW.bin                    (save prefill rows in reference format)
//! logits --compare REFERENCE.bin OURS.bin              (two saved runs with the same ids.txt)
//! ```
//!
//! The text is tokenized with specials recognised and the ids written to
//! `ids.txt`, to be fed to the reference. Each position is run one token at a
//! time (decode), then as one prompt (prefill). Set ERTLM_LOGITS_CHUNK to
//! split prefill into fixed-size chunks and bound the number of output rows
//! in memory. ERTLM_LOGITS_THREADS selects the CPU worker count. For each
//! position report top-1 agreement, maximum absolute error and KL(reference ‖ ErtLM).
//! Use --write with ERTLM_DEVICE=cpu ERTLM_EXACT=1 to isolate activation
//! quantization error against the same GGUF. This is a second diagnostic
//! alongside the independently implemented llama.cpp reference. Use
//! ERTLM_PREFILL_ONLY=1 to skip the autoregressive comparison.
//! ERTLM_CPU_Q16=1 selects the same CPU precision as --cpu-q16.
//! Teacher-forced scores use ids[i+1] after row i, excluding the last
//! prediction because there is no held-out continuation in ids.txt.

use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

use ertlm::gguf::GGUFSplit;
use ertlm::tokenizer::Tokenizer;
use ertlm::{Architectures, CPUKernels, Device, DeviceChoice, GPUOptions, Model, Sampler, Sequence, Weights};

// Stream the reference twice, retaining only a single vocabulary row.
// Validate the header against the actual model and ids before allocating.
struct Reference<R> {
    reader: R,
    bytes: Vec<u8>,
    row: Vec<f32>,
}

impl<R: Read + Seek> Reference<R> {
    fn new(mut reader: R, positions: usize, vocabulary: usize) -> Self {
        let len = reader.seek(SeekFrom::End(0)).expect("reference length");
        reader.rewind().expect("reference seek");
        let mut header = [0; 8];
        reader.read_exact(&mut header).expect("truncated reference header");
        let (rows, cols) = header.split_at(4);
        assert_eq!(u32::from_le_bytes(rows.try_into().unwrap()) as usize, positions, "reference position count");
        assert_eq!(u32::from_le_bytes(cols.try_into().unwrap()) as usize, vocabulary, "reference vocabulary size");
        let width = vocabulary.checked_mul(4).expect("reference row too large");
        let size = (width as u64).checked_mul(positions as u64).and_then(|n| n.checked_add(8));
        assert!(positions > 0 && vocabulary > 0 && size == Some(len), "invalid reference size");
        Self { reader, bytes: vec![0; width], row: vec![0.0; vocabulary] }
    }

    fn restart(&mut self) {
        self.reader.seek(SeekFrom::Start(8)).expect("reference seek");
    }

    fn next_row(&mut self) -> &[f32] {
        self.reader.read_exact(&mut self.bytes).expect("truncated reference row");
        for (value, bytes) in self.row.iter_mut().zip(self.bytes.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        &self.row
    }
}

#[derive(Default)]
struct Compare {
    rows: usize,
    matches: usize,
    total_kl: f64,
    worst: f64,
    scored: usize,
    correct: [usize; 2],
    nll: [f64; 2],
}

impl Compare {
    /// `ERTLM_DEVICE` (default cpu); the CPU is exact with `ERTLM_EXACT` set,
    /// and a GPU keeps 16-bit float matrices as they are with `ERTLM_GPU_FULL`.
    /// Set `ERTLM_METAL_F16` to allow f16 inputs for Q8_0, Q4_K, Q5_K and Q6_K tensor products on Metal 4.
    /// Use `ERTLM_GPU_KEEP_MIB` to exempt only matrices up to that size.
    fn device() -> Device {
        let exact: bool = std::env::var_os("ERTLM_EXACT").is_some();
        let choice: DeviceChoice =
            DeviceChoice::parse(&std::env::var("ERTLM_DEVICE").unwrap_or_else(|_| "cpu".into())).expect("ERTLM_DEVICE");
        let gpu: GPUOptions = GPUOptions {
            metal_f16: std::env::var_os("ERTLM_METAL_F16").is_some(),
            compact_weights: std::env::var_os("ERTLM_GPU_FULL").is_none(),
            keep_bytes: std::env::var("ERTLM_GPU_KEEP_MIB").map_or(0, |v| {
                v.parse::<usize>().ok().and_then(|mib| mib.checked_mul(1 << 20)).expect("ERTLM_GPU_KEEP_MIB")
            }),
            ..GPUOptions::default()
        };
        let threads = std::env::var("ERTLM_LOGITS_THREADS").map_or(0, |s| s.parse().expect("ERTLM_LOGITS_THREADS"));
        Device::open_with(
            choice,
            CPUKernels::new(threads).exact(exact).q16(std::env::var_os("ERTLM_CPU_Q16").is_some()),
            gpu,
        )
        .expect("device")
    }

    /// The normalizer is kept separate from the maximum. Adding a small
    /// log(sum) to an arbitrarily large logit would discard it completely.
    fn normalized(logits: &[f32], top: u32) -> impl Fn(f32) -> f64 {
        let max = f64::from(logits[top as usize]);
        let norm = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum::<f64>().ln();
        move |v| (f64::from(v) - max) - norm
    }

    fn report(&mut self, label: &str, reference: &[f32], ours: &[f32], next: Option<u32>) {
        assert_eq!(reference.len(), ours.len(), "{label} vocabulary size");
        assert!(reference.iter().chain(ours).all(|x| x.is_finite()), "{label} non-finite logits");
        let difference =
            reference.iter().zip(ours).map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs()).fold(0.0, f64::max);
        let (r, o) = (Sampler::argmax(reference), Sampler::argmax(ours));
        let lp = Self::normalized(reference, r);
        let lq = Self::normalized(ours, o);
        let kl = reference
            .iter()
            .zip(ours)
            .map(|(&a, &b)| {
                let p = lp(a);
                p.exp() * (p - lq(b))
            })
            .sum::<f64>();
        if let Some(id) = next {
            let i = id as usize;
            assert!(i < ours.len(), "{label} invalid next token {id}");
            self.correct[0] += usize::from(r == id);
            self.correct[1] += usize::from(o == id);
            self.nll[0] -= lp(reference[i]);
            self.nll[1] -= lq(ours[i]);
            self.scored += 1;
        }
        println!(
            "{label}: top-1 {r} vs {o} {} | max |diff| {difference:.4} | KL {kl:.7e}",
            if r == o { "ok" } else { "DIFFERENT" }
        );
        self.rows += 1;
        self.matches += usize::from(r == o);
        self.total_kl += kl;
        self.worst = self.worst.max(kl);
    }

    fn summary(&self, label: &str) {
        if self.scored > 0 {
            for (i, name) in ["reference", "candidate"].iter().enumerate() {
                let loss = self.nll[i] / self.scored as f64;
                println!(
                    "{name} over {label}: next token {}/{} | mean NLL {loss:.9} | perplexity {:.6}",
                    self.correct[i],
                    self.scored,
                    loss.exp()
                );
            }
        }
        println!("worst KL over {label}: {:.2e}", self.worst);
        println!(
            "top-1 matches over {label}: {}/{} | mean KL {:.7e}",
            self.matches,
            self.rows,
            self.total_kl / self.rows as f64
        );
    }
}

/// Only create new files. The comparator requires a complete header
/// and the exact number of rows, including after an interrupted write.
fn write_rows<W: Write>(mut out: W, model: Arc<dyn Model>, ids: &[u32], chunk: usize) {
    let width = model.info().vocabulary_size;
    let mut sequence = model.new_sequence(ids.len()).expect("sequence");
    for size in [ids.len(), width] {
        out.write_all(&u32::try_from(size).expect("dimension too large").to_le_bytes()).expect("header");
    }
    let mut bytes = vec![0; width.checked_mul(4).expect("row too large")];
    for batch in ids.chunks(chunk) {
        let all = sequence.forward_all(batch).expect("forward");
        assert_eq!(all.len(), batch.len(), "missing prompt rows");
        for row in all {
            assert_eq!(width, row.len(), "wrong logit width");
            assert!(row.iter().all(|x| x.is_finite()), "non-finite logits");
            for (dst, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(row) {
                *dst = v.to_le_bytes();
            }
            out.write_all(&bytes).expect("logits row");
        }
    }
    out.flush().expect("flush reference");
}

fn token_ids() -> Vec<u32> {
    let ids: Vec<u32> = std::fs::read_to_string("ids.txt")
        .expect("ids.txt")
        .split_whitespace()
        .map(|s| s.parse().expect("id"))
        .collect();
    assert!(!ids.is_empty(), "empty ids.txt");
    ids
}

fn compare_files(p: &str, q: &str) {
    let ids = token_ids();
    let mut file = std::fs::File::open(p).expect("reference file");
    let mut header = [0; 8];
    file.read_exact(&mut header).expect("reference header");
    let width = u32::from_le_bytes(header[4..].try_into().unwrap());
    assert!(u64::from(width) <= ertlm::gguf::GGUFLimits::default().max_array_elements, "vocabulary too large");
    assert!(ids.iter().all(|&id| id < width), "token outside vocabulary");
    let mut reference = Reference::new(file, ids.len(), width as usize);
    let mut candidate = Reference::new(std::fs::File::open(q).expect("candidate file"), ids.len(), width as usize);
    let mut compare = Compare::default();
    for i in 0..ids.len() {
        compare.report(&format!("prompt {i:3}"), reference.next_row(), candidate.next_row(), ids.get(i + 1).copied());
    }
    compare.summary("saved rows");
}

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|s| s == "--compare") {
        assert!(args.len() == 4, "usage: logits --compare REFERENCE.bin OURS.bin");
        return compare_files(&args[2], &args[3]);
    }
    let write = args.get(1).is_some_and(|s| s == "--write");
    if write {
        args.remove(1);
    }
    assert!(args.len() == 3 || (!write && args.len() == 4), "usage: logits [--write] MODEL REFERENCE [PROMPT]");
    let model_path: PathBuf = PathBuf::from(&args[1]);
    let split: Arc<GGUFSplit> = Arc::new(GGUFSplit::open(&model_path).expect("model"));
    if let Some(text) = args.get(3) {
        let tokenizer: Tokenizer = Tokenizer::from_gguf(&split).expect("tokenizer");
        let ids: Vec<u32> = tokenizer.encode_with_specials(text);
        let line: Vec<String> = ids.iter().map(u32::to_string).collect();
        std::fs::write("ids.txt", line.join(" ")).expect("ids.txt");
        println!("{} ids written to ids.txt", ids.len());
        return;
    }
    let ids = token_ids();
    let chunk = std::env::var("ERTLM_LOGITS_CHUNK").map_or(ids.len(), |s| s.parse().expect("ERTLM_LOGITS_CHUNK"));
    assert!(!ids.is_empty() && chunk > 0, "empty input or zero chunk length");
    let file = if write { None } else { Some(std::fs::File::open(&args[2]).expect("reference file")) };
    let weights: Weights = Weights::new(split).expect("weights");
    let model: Arc<dyn Model> = Architectures::load(&weights, &Compare::device()).expect("load");
    let Some(file) = file else {
        let out = std::fs::File::create_new(&args[2]).expect("new output file");
        write_rows(BufWriter::new(out), model, &ids, chunk);
        println!("wrote {} rows", ids.len());
        return;
    };
    let mut reference = Reference::new(file, ids.len(), model.info().vocabulary_size);
    if std::env::var_os("ERTLM_PREFILL_ONLY").is_none() {
        let mut sequence: Box<dyn Sequence> = Arc::clone(&model).new_sequence(ids.len()).expect("sequence");
        let mut comparison = Compare::default();
        for (i, id) in ids.iter().enumerate() {
            let ours: Vec<f32> = sequence.forward(&[*id]).expect("forward");
            comparison.report(&format!("position {i:3}"), reference.next_row(), &ours, ids.get(i + 1).copied());
        }
        comparison.summary("positions");
        drop(sequence);
        reference.restart();
    }
    let mut prompt: Box<dyn Sequence> = model.new_sequence(ids.len()).expect("sequence");
    let mut comparison = Compare::default();
    for batch in ids.chunks(chunk) {
        let all = prompt.forward_all(batch).expect("forward");
        assert_eq!(batch.len(), all.len(), "missing prompt rows");
        for ours in &all {
            let i = comparison.rows;
            comparison.report(&format!("prompt {i:3}"), reference.next_row(), ours, ids.get(i + 1).copied());
        }
    }
    if chunk >= ids.len() {
        comparison.summary("the prompt in one pass");
    } else {
        comparison.summary(&format!("the prompt in chunks of {chunk}"));
    }
}

#[test]
fn reference_reads_and_rewinds_little_endian_rows() {
    let bytes = [2u32, 1, 1.25f32.to_bits(), (-2.5f32).to_bits()].map(u32::to_le_bytes);
    let mut reference = Reference::new(std::io::Cursor::new(bytes.as_flattened()), 2, 1);
    for _ in 0..2 {
        assert_eq!(reference.next_row(), [1.25]);
        assert_eq!(reference.next_row(), [-2.5]);
        reference.restart();
    }
}

#[test]
#[should_panic(expected = "invalid reference size")]
fn reference_rejects_truncated_data() {
    let bytes = [2u32, 1, 0].map(u32::to_le_bytes);
    Reference::new(std::io::Cursor::new(bytes.as_flattened()), 2, 1);
}

#[test]
fn held_out_scores_are_shift_invariant_and_exclude_the_final_logit() {
    let mut c = Compare::default();
    let a = [0.0, 3.0f32.ln()];
    let b = [f32::MAX; 2];
    c.report("known", &a, &b, Some(1));
    c.report("last", &b, &b, None);
    assert_eq!(c.correct, [1, 0]);
    assert_eq!((c.rows, c.matches, c.scored), (2, 1, 1));
    assert!((c.nll[0] + 0.75f64.ln()).abs() < 1e-7);
    assert!((c.nll[1] - 2f64.ln()).abs() < 1e-12);
    let kl = 0.75 * 1.5f64.ln() + 0.25 * 0.5f64.ln();
    assert!((c.total_kl - kl).abs() < 1e-7);
}

#[test]
#[should_panic(expected = "non-finite logits")]
fn non_finite_rows_never_produce_a_score() {
    Compare::default().report("invalid", &[0.0], &[f32::NAN], None);
}
