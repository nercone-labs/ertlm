//! CPU kernels, one thread: unpacking weight rows, integer dot products
//! against 8-bit activations, exact f32 row products, and quantizing
//! activations.

#[path = "../../ertlm/benches/support/mod.rs"]
mod support;

use ertlm_compute::Ops;
use ertlm_quant::{Dot, GGMLType, IntegerDot, Q8Activations, UnpackedRow};
use half::f16;

use support::{Bench, Random, Work};

struct Rows;

impl Rows {
    const COLUMNS: usize = 4096;

    /// One row of `t`: quantized from random values where ErtLM encodes the
    /// type, else the random blocks of ertlm-quant's fixture repeated.
    fn row(t: GGMLType, seed: u64) -> Vec<u8> {
        let layout = t.layout();
        let bytes: usize = Rows::COLUMNS / layout.elements * layout.bytes;
        let values: Vec<f32> = Random(seed).values(Rows::COLUMNS, 1.0);
        let mut out: Vec<u8> = vec![0; bytes];
        if t.quantize(&values, &mut out).is_ok() {
            return out;
        }
        let fixture: &[u8] = include_bytes!("../../ertlm-quant/tests/data/ggml_dequant.bin");
        let word = |at: usize| -> u32 { u32::from_le_bytes(fixture[at..at + 4].try_into().unwrap()) };
        let mut at: usize = 0;
        while at < fixture.len() {
            let (id, blocks, block_bytes, elements) =
                (word(at), word(at + 4) as usize, word(at + 8) as usize, word(at + 12) as usize);
            let data: &[u8] = &fixture[at + 16..at + 16 + blocks * block_bytes];
            if id == t.id() {
                for (o, b) in out.iter_mut().zip(data.iter().cycle().skip(seed as usize % blocks * block_bytes)) {
                    *o = *b;
                }
                return out;
            }
            at += 16 + blocks * block_bytes + elements * 4;
        }
        panic!("no fixture blocks for {t}");
    }
}

fn main() {
    let bench: Bench = Bench::new("kernels");
    let integer: IntegerDot = IntegerDot::default();
    let dot: Dot = Dot::default();
    let x: Vec<f32> = Random(2).values(Rows::COLUMNS, 1.0);
    let a: Q8Activations = Q8Activations::quantize(&x, Rows::COLUMNS);
    let many: Q8Activations = Q8Activations::quantize(&Random(3).values(Rows::COLUMNS * 64, 1.0), Rows::COLUMNS);
    bench.run("quantize activations", Work::Elements(Rows::COLUMNS as u64), || {
        Q8Activations::quantize(&x, Rows::COLUMNS)
    });
    use GGMLType::*;
    for t in [Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL] {
        let row: Vec<u8> = Rows::row(t, 1);
        let mut w: UnpackedRow = UnpackedRow::default();
        bench.run(&format!("{} unpack", t.name()), Work::Bytes(row.len() as u64), || {
            integer.unpack_row(t, &row, &mut w);
            w.q[0]
        });
        integer.unpack_row(t, &row, &mut w);
        bench.run(&format!("{} integer dot", t.name()), Work::Elements(Rows::COLUMNS as u64), || {
            integer.dot(&w, &a.vector(0))
        });
        bench.run(&format!("{} unpack + dot", t.name()), Work::Elements(Rows::COLUMNS as u64), || {
            integer.unpack_row(t, &row, &mut w);
            integer.dot(&w, &a.vector(0))
        });
        bench.run(&format!("{} packed row", t.name()), Work::Elements(Rows::COLUMNS as u64), || {
            integer.row_with_scratch(t, &row, &a.vector(0), &mut w)
        });
        let unpacked: [UnpackedRow; 4] = std::array::from_fn(|i| {
            let mut w = UnpackedRow::default();
            integer.unpack_row(t, &Rows::row(t, i as u64 + 1), &mut w);
            w
        });
        let rows: [&UnpackedRow; 4] = [&unpacked[0], &unpacked[1], &unpacked[2], &unpacked[3]];
        bench.run(
            &format!("{} integer dot, 4 rows x 64 tokens", t.name()),
            Work::Elements(4 * 64 * Rows::COLUMNS as u64),
            || std::array::from_fn::<_, 64, _>(|v| integer.dot4(rows, &many.vector(v))),
        );
        bench.run(
            &format!("{} integer dot, 4 rows x 64 tokens (paired)", t.name()),
            Work::Elements(4 * 64 * Rows::COLUMNS as u64),
            || {
                std::array::from_fn::<_, 32, _>(|v| {
                    integer.dot4_pair(rows, [&many.vector(v * 2), &many.vector(v * 2 + 1)])
                })
            },
        );
        bench.run(&format!("{} exact row", t.name()), Work::Elements(Rows::COLUMNS as u64), || dot.row(t, &row, &x));
    }
    if bench.wants("attention 32768 rows (tiled)") || bench.wants("attention 32768 rows (materialized)") {
        let d: usize = 128;
        let n: usize = 32768;
        let q: Vec<f32> = Random(10).values(d, 1.0);
        let keys: Vec<f16> = Random(11).values(n * d, 1.0).into_iter().map(f16::from_f32).collect();
        let values: Vec<f16> = Random(12).values(n * d, 1.0).into_iter().map(f16::from_f32).collect();
        let scale: f32 = (d as f32).sqrt().recip();
        let work = Work::Elements((n * d * 2) as u64);
        bench.run("attention 32768 rows (materialized)", work, || {
            let mut scores: Vec<f32> = keys
                .chunks_exact(d)
                .map(|k| q.iter().zip(k).map(|(a, b)| a * b.to_f32()).sum::<f32>() * scale)
                .collect();
            Ops::softmax(&mut scores);
            let mut out = [0.0; 128];
            for (v, s) in values.chunks_exact(d).zip(scores) {
                for (o, v) in out.iter_mut().zip(v) {
                    *o += s * v.to_f32();
                }
            }
            out
        });
        bench.run("attention 32768 rows (tiled)", work, || {
            let mut out = [0.0; 128];
            Ops::attention_f16(&dot, &q, keys.chunks_exact(d).zip(values.chunks_exact(d)), None, &mut out);
            out
        });
    }
}
