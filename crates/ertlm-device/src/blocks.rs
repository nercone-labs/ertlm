//! ggml's element types, as kernels read them.
//!
//! Kernels take weights in runs of [`Run::LENGTH`] consecutive values, half of
//! which share one scale in every type. The layouts
//! follow ggml's reference decoders (`ggml-quants.c`), as ertlm-quant's
//! `codecs.rs` does on the host.

use ertlm_quant::{GGMLType, Tables};
use mibri::kernel::{Expr, Float, IntoValue, Language, Number, PointerValue, View};
use mibri::prelude::*;

use crate::error::DeviceError;

/// An element type that kernels decode: any but integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockFormat(GGMLType);

impl TryFrom<GGMLType> for BlockFormat {
    type Error = DeviceError;

    fn try_from(element_type: GGMLType) -> Result<BlockFormat, DeviceError> {
        if element_type.is_integer() {
            return Err(DeviceError::UnsupportedType(element_type));
        }
        Ok(BlockFormat(element_type))
    }
}

impl BlockFormat {
    pub const F32: BlockFormat = BlockFormat(GGMLType::F32);

    /// Values of a block.
    pub fn elements(self) -> usize {
        self.0.layout().elements
    }

    /// Bytes of a block.
    pub fn bytes(self) -> usize {
        self.0.layout().bytes
    }

    /// Bytes of a row of `columns` values, if they fill whole blocks.
    pub fn row_bytes(self, columns: usize) -> Result<usize, DeviceError> {
        let bytes = self.0.row_bytes(columns as u64).and_then(|bytes| usize::try_from(bytes).ok());
        bytes
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| DeviceError::argument(format!("{columns} values are not whole blocks of {}", self.0)))
    }

    /// What an address of the type's blocks is always a multiple of, for
    /// views into larger allocations.
    pub fn alignment(self) -> usize {
        match self.0 {
            GGMLType::F32 | GGMLType::F16 | GGMLType::BF16 | GGMLType::F64 => 16,
            GGMLType::Q8_0 => 2,
            _ => 1,
        }
    }

    /// Whether kernels need the [`Grids`] to decode the type.
    pub fn needs_grids(self) -> bool {
        matches!(
            self.0,
            GGMLType::IQ1_S
                | GGMLType::IQ1_M
                | GGMLType::IQ2_XXS
                | GGMLType::IQ2_XS
                | GGMLType::IQ2_S
                | GGMLType::IQ3_XXS
                | GGMLType::IQ3_S
        )
    }
}

/// The codebooks of the types whose codes stand for several values together, as
/// words of four codes in one buffer.
pub(crate) struct Grids;

impl Grids {
    const IQ2_XXS: u32 = 0;
    const IQ2_XS: u32 = Grids::IQ2_XXS + 2 * Tables::IQ2XXS_GRID.len() as u32;
    const IQ2_S: u32 = Grids::IQ2_XS + 2 * Tables::IQ2XS_GRID.len() as u32;
    const IQ3_XXS: u32 = Grids::IQ2_S + 2 * Tables::IQ2S_GRID.len() as u32;
    const IQ3_S: u32 = Grids::IQ3_XXS + Tables::IQ3XXS_GRID.len() as u32;
    /// The values (-1, 0 or 1) of IQ1_S and IQ1_M times eight less one, and
    /// after them plus one: both types move all values by an eighth.
    const IQ1: u32 = Grids::IQ3_S + Tables::IQ3S_GRID.len() as u32;
    const IQ1_WORDS: u32 = 2 * Tables::IQ1S_GRID.len() as u32;
    const WORDS: u32 = Grids::IQ1 + 2 * Grids::IQ1_WORDS;

    pub fn words() -> Vec<u32> {
        let halves = |grid: &[u64]| -> Vec<u32> { grid.iter().flat_map(|v| [*v as u32, (*v >> 32) as u32]).collect() };
        let moved = |by: i8| {
            let word = move |word: u32| u32::from_le_bytes(word.to_le_bytes().map(|v| (v as i8 * 8 + by) as u8));
            halves(&Tables::IQ1S_GRID).into_iter().map(word).collect::<Vec<u32>>()
        };
        [
            halves(&Tables::IQ2XXS_GRID),
            halves(&Tables::IQ2XS_GRID),
            halves(&Tables::IQ2S_GRID),
            Tables::IQ3XXS_GRID.to_vec(),
            Tables::IQ3S_GRID.to_vec(),
            moved(-1),
            moved(1),
        ]
        .concat()
    }
}

/// Consecutive values of a matrix's row inside a kernel.
pub(crate) struct Run;

impl Run {
    /// Values of a run.
    pub const LENGTH: usize = 32;
}

/// How the lanes of a subgroup divide runs between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Share {
    /// Each invocation holds all values of a run of its own. Graphics cards
    /// load the most at a time so.
    Runs,
    /// The lanes, so many, hold neighbouring values of one run. Processors
    /// load neighbours as one vector.
    Values(u32),
    /// Each of eight lanes holds four neighbouring codes of one run in a
    /// word, for products of integers.
    Words,
}

impl Share {
    /// The lanes that can share the values of a run at most: scales change
    /// every so many values.
    pub const MOST: usize = 16;
    /// The lanes that share a run's words.
    pub const WORDS: u32 = Run::LENGTH as u32 / 4;

    /// Which values of a run an invocation holds.
    fn places(self) -> Vec<Position> {
        match self {
            Share::Runs => (0..Run::LENGTH).map(|first| Position { first, lane: None }).collect(),
            Share::Values(lanes) => {
                assert!(lanes as usize <= Share::MOST, "{lanes} lanes cannot share a run");
                let lane = Some(Subgroup::lane());
                (0..Run::LENGTH).step_by(lanes as usize).map(|first| Position { first, lane }).collect()
            }
            Share::Words => unreachable!("words of codes are not single values"),
        }
    }

    /// The `count` places that an invocation holds of values that all lanes
    /// of a subgroup hold together, as many each.
    pub fn spread(self, count: u32) -> Vec<Expr<u32>> {
        let lane = Subgroup::lane();
        match self {
            Share::Values(lanes) => (0..count).map(|i| lane + i * lanes).collect(),
            Share::Runs | Share::Words => (0..count).map(|i| lane * count + i).collect(),
        }
    }
}

/// A value's place in its run: `first`, and the lane's number beyond it if
/// the lanes share the run. The first alone tells which sixteen values it
/// belongs to.
#[derive(Clone, Copy)]
struct Position {
    first: usize,
    lane: Option<Expr<u32>>,
}

impl Position {
    /// The place in the run, after `start`.
    fn after(self, start: impl IntoValue<u32>) -> Expr<u32> {
        let first = start.into_value() + self.first as u32;
        self.lane.map_or(first, |lane| first + lane)
    }
}

/// The values of a run that an invocation holds, each after its place.
pub(crate) struct RunValues(pub Vec<(Expr<u32>, Expr<f32>)>);

impl RunValues {
    /// Those of `values` from `start` on.
    pub fn load<S: Float>(share: Share, values: View<S>, start: Expr<u32>) -> RunValues {
        let places = share.places().into_iter();
        RunValues(places.map(|p| (p.after(0u32), values.at(p.after(start)).get().cast::<f32>())).collect())
    }

    pub fn zeros(share: Share) -> RunValues {
        Decoder::values(share, |_| 0.0f32.constant())
    }

    /// The sum of the products with the same values of another run.
    pub fn dot(&self, other: &RunValues) -> Expr<f32> {
        let mut products = self.0.iter().zip(&other.0).map(|((_, a), (_, b))| *a * *b);
        let first = products.next().expect("runs are not empty");
        products.fold(first, |sum, product| sum + product)
    }
}

/// Memory of a kernel read at any byte, whatever its alignment: devices load
/// words from multiples of four only.
#[derive(Clone, Copy)]
pub(crate) struct Bytes {
    address: Expr<u64>,
    /// Where the [`Grids`] are, for the types that need them.
    grids: Expr<u64>,
    /// Whether words may be loaded from any address, as on processors.
    anywhere: bool,
}

impl Bytes {
    /// # Safety
    ///
    /// Whatever is read must lie in a live buffer the invocation names, and
    /// `grids` be the address of the [`Grids`] if blocks are decoded that need
    /// them.
    pub unsafe fn at(address: Expr<u64>, grids: Expr<u64>) -> Bytes {
        Bytes { address, grids, anywhere: false }
    }

    /// The same for lanes that divide runs by `share`. (Only processors multiply
    /// words of codes.)
    fn shared(self, share: Share) -> Bytes {
        Bytes { anywhere: share == Share::Words, ..self }
    }

    pub fn skip(self, bytes: impl IntoValue<u32>) -> Bytes {
        Bytes { address: self.address + bytes.into_value().cast::<u64>(), ..self }
    }

    /// Word `index` of the [`Grids`].
    fn grid(self, index: Expr<u32>) -> Expr<u32> {
        // SAFETY: the caller of `at` vouches for them.
        let grids: View<u32> = unsafe { PointerValue::<u32>::from_address(self.grids).view(Grids::WORDS) };
        grids.at(index).get()
    }

    fn byte(self, offset: impl IntoValue<u32>) -> Expr<u32> {
        self.skip(offset).view::<u8>(1).at(0u32).get().cast::<u32>()
    }

    /// `length` elements. They start at a multiple of their size, but on processors anywhere.
    fn view<T: Number>(self, length: u32) -> View<T> {
        // SAFETY: the caller of `at` vouches for the bytes.
        unsafe { PointerValue::<T>::from_address(self.address).view(length) }
    }

    /// The `bytes` bytes from byte `offset` in words, the last of which they
    /// may fill in part (its other bits mean nothing). Only words that hold
    /// some of the bytes are loaded: the next one may lie beyond the buffer,
    /// in memory the device cannot read.
    fn words(self, offset: impl IntoValue<u32>, bytes: u32) -> Vec<Expr<u32>> {
        let count = bytes.div_ceil(4);
        if self.anywhere && bytes.is_multiple_of(4) {
            let words = self.skip(offset).view::<u32>(count);
            return (0..count).map(|i| words.at(i).get()).collect();
        }
        let start = self.address + offset.into_value().cast::<u64>();
        let within = (start & 3u64).cast::<u32>();
        // SAFETY: the caller of `at` vouches for the bytes; a word that holds
        // one of them lies in the same allocation, whose size is a multiple
        // of four.
        let words: View<u32> = unsafe { PointerValue::<u32>::from_address(start - (start & 3u64)).view(count + 1) };
        let last = (within + (bytes - 1)) >> 2u32;
        let loaded: Vec<Expr<u32>> =
            (0..=count).map(|i| if i < count { words.at(i).get() } else { words.at(last).get() }).collect();
        let shift = within << 3u32;
        // (Two shifts, as one by 32 is none.)
        loaded.windows(2).map(|pair| (pair[0] >> shift) | ((pair[1] << 1u32) << (31 - shift))).collect()
    }

    fn word(self, offset: impl IntoValue<u32>) -> Expr<u32> {
        self.words(offset, 4)[0]
    }

    fn half(self, offset: impl IntoValue<u32>) -> Expr<f32> {
        Decoder::half(self.word_of_half(offset))
    }

    /// The two bytes from `offset`, which may be the last of the buffer.
    fn word_of_half(self, offset: impl IntoValue<u32>) -> Expr<u32> {
        if self.anywhere {
            return self.skip(offset).view::<u16>(1).at(0u32).get().cast::<u32>();
        }
        let bytes = self.skip(offset).view::<u8>(2);
        bytes.at(0u32).get().cast::<u32>() | (bytes.at(1u32).get().cast::<u32>() << 8u32)
    }

    /// The 32 bytes from `offset`, a code each.
    fn codes(self, offset: impl IntoValue<u32>, share: Share) -> Codes {
        const COUNT: u32 = Run::LENGTH as u32;
        let parts = match share {
            Share::Runs => self.words(offset, COUNT),
            Share::Values(lanes) => {
                let bytes = self.skip(offset).view::<u8>(COUNT);
                let starts = (0..COUNT).step_by(lanes as usize);
                starts.map(|start| bytes.at(start + Subgroup::lane()).get().cast::<u32>()).collect()
            }
            Share::Words => vec![self.skip(offset).view::<u32>(COUNT / 4).at(Subgroup::lane()).get()],
        };
        Codes { parts, share }
    }

    /// The four-bit codes of the 16 bytes from `offset`: their low halves,
    /// then the high ones.
    fn nibbles(self, offset: impl IntoValue<u32>, share: Share) -> Codes {
        let halves = |bytes: Vec<Expr<u32>>| {
            let bits = |first: u32| bytes.iter().map(move |bytes| (*bytes >> first) & 0x0F0F_0F0Fu32);
            bits(0).chain(bits(4)).collect()
        };
        let parts = match share {
            Share::Runs => halves(self.words(offset, 16)),
            Share::Values(lanes) => {
                let bytes = self.skip(offset).view::<u8>(16);
                let starts = (0..16u32).step_by(lanes as usize);
                halves(starts.map(|start| bytes.at(start + Subgroup::lane()).get().cast::<u32>()).collect())
            }
            Share::Words => {
                let lane = Subgroup::lane();
                let bytes = self.skip(offset).view::<u32>(4).at(lane & 3u32).get();
                vec![(bytes >> (lane & 4u32)) & 0x0F0F_0F0Fu32]
            }
        };
        Codes { parts, share }
    }
}

/// The 32 codes of a run, of a byte each, as far as an invocation holds them:
/// four in each word, or, for lanes that share the values, one of the lane's
/// own in each.
struct Codes {
    parts: Vec<Expr<u32>>,
    share: Share,
}

impl Codes {
    /// What `f` makes of each word. It must treat all four bytes alike.
    fn map(&self, f: impl FnMut(Expr<u32>) -> Expr<u32>) -> Codes {
        Codes { parts: self.parts.iter().copied().map(f).collect(), share: self.share }
    }

    /// The bits of each byte from `first` on that `mask` (of one byte) has.
    fn bits(&self, first: impl IntoValue<u32>, mask: u8) -> Codes {
        let (first, mask) = (first.into_value(), u32::from_ne_bytes([mask; 4]));
        self.map(|word| (word >> first) & mask)
    }

    /// The codes with those of `high` above their lowest `bits` bits.
    fn below(&self, high: &Codes, bits: u32) -> Codes {
        let parts = self.parts.iter().zip(&high.parts).map(|(low, high)| *low | (*high << bits)).collect();
        Codes { parts, share: self.share }
    }

    /// Codes of one bit each, the lowest of `bits` first.
    fn single_bits(bits: Expr<u32>, share: Share) -> Codes {
        Codes::of_words(share, |word| Codes::spread((bits >> (word * 4)) & 15u32))
    }

    /// Four neighbouring bits, each to the lowest of a byte.
    fn spread(four: Expr<u32>) -> Expr<u32> {
        (four * 0x0020_4081u32) & 0x0101_0101u32
    }

    /// The codes whose words of four, eight of them, `word` gives.
    fn of_words(share: Share, word: impl Fn(Expr<u32>) -> Expr<u32>) -> Codes {
        let parts = match share {
            Share::Runs => (0..Share::WORDS).map(|i| word(i.constant())).collect(),
            Share::Words => vec![word(Subgroup::lane())],
            Share::Values(lanes) => {
                let lane = Subgroup::lane();
                let of_lanes = |first: u32| {
                    // The word that holds the lane's code is one of a few.
                    let words = (0..lanes.div_ceil(4)).map(|i| word((first / 4 + i).constant()));
                    let own = (0u32..)
                        .zip(words)
                        .reduce(|(_, all), (i, word)| (i, Language::lt(lane, i * 4).select::<u32>(all, word)));
                    let (_, own) = own.expect("a subgroup has lanes");
                    (own >> ((lane & 3u32) << 3u32)) & 0xFFu32
                };
                (0..Run::LENGTH as u32).step_by(lanes as usize).map(of_lanes).collect()
            }
        };
        Codes { parts, share }
    }

    /// Bytes from 1 to 127, those negated whose bit in `signs` is set.
    fn negated(bytes: Expr<u32>, signs: Expr<u32>) -> Expr<u32> {
        let ones = Codes::spread(signs & 15u32);
        (bytes ^ (ones * 255u32)) + ones
    }

    /// The entries of `table`, as signed bytes, that codes of four bits stand for.
    fn entries(&self, table: [i8; 16]) -> Codes {
        let word = |four: &[i8; 4]| u32::from_le_bytes(four.map(i8::cast_unsigned));
        let words: Vec<u32> = table.as_chunks::<4>().0.iter().map(word).collect();
        let entry = |code: Expr<u32>| {
            let low = Language::lt(code, 4u32).select::<u32>(words[0], words[1]);
            let high = Language::lt(code, 12u32).select::<u32>(words[2], words[3]);
            (Language::lt(code, 8u32).select::<u32>(low, high) >> ((code & 3u32) << 3u32)) & 0xFFu32
        };
        // (Lanes that share the values have one code in each word.)
        let count = if matches!(self.share, Share::Values(_)) { 1 } else { 4 };
        self.map(|word| {
            let of = |i: u32| entry((word >> (8 * i)) & 15u32) << (8 * i);
            (1..count).fold(of(0), |entries, i| entries | of(i))
        })
    }

    fn at(&self, at: Position) -> Expr<u32> {
        match self.share {
            Share::Values(lanes) => self.parts[at.first / lanes as usize],
            _ => (self.parts[at.first / 4] >> (8 * (at.first as u32 % 4))) & 0xFFu32,
        }
    }
}

/// A number for each half of a run.
type Halves = [Expr<f32>; 2];

/// A run whose values are `scale * code - minimum`, with a scale and a
/// minimum for each half of it.
pub(crate) struct CodedRun {
    codes: Codes,
    /// Whether the codes are signed bytes. Else they are below 128.
    signed: bool,
    scales: [Expr<f32>; 2],
    minimums: Option<[Expr<f32>; 2]>,
}

impl CodedRun {
    /// A run with one scale and minimum.
    fn new(codes: Codes, scale: Expr<f32>, minimum: Expr<f32>) -> CodedRun {
        CodedRun::moved(codes, [scale; 2], [minimum; 2])
    }

    fn moved(codes: Codes, scales: [Expr<f32>; 2], minimums: [Expr<f32>; 2]) -> CodedRun {
        CodedRun { codes, signed: false, scales, minimums: Some(minimums) }
    }

    /// A run of signed codes.
    fn signed(codes: Codes, scales: [Expr<f32>; 2]) -> CodedRun {
        CodedRun { codes, signed: true, scales, minimums: None }
    }

    fn values(&self) -> RunValues {
        self.scaled(self.scales, self.minimums)
    }

    fn scaled(&self, scales: Halves, minimums: Option<Halves>) -> RunValues {
        Decoder::values(self.codes.share, |at| {
            let (code, half) = (self.codes.at(at), at.first / 16);
            let code = if self.signed { Decoder::signed(code) } else { code.cast::<f32>() };
            match minimums {
                Some(minimums) => scales[half] * code - minimums[half],
                None => scales[half] * code,
            }
        })
    }
}

/// Eight runs of a row for products of integers, by eight lanes: the lanes share
/// the codes of a run, and what belongs to whole runs each has for one of them.
pub(crate) struct CodedRuns {
    runs: Vec<CodedRun>,
    scales: RunScales,
}

/// What the codes of eight runs are multiplied by, and the minimum taken away then:
/// each lane has those of one run.
enum RunScales {
    Whole {
        scale: Expr<f32>,
        minimum: Option<Expr<f32>>,
    },
    /// Those of both halves of the run.
    Halves {
        scales: Halves,
        minimums: Option<Halves>,
    },
}

impl CodedRuns {
    /// Values of eight runs.
    pub const VALUES: u32 = 8 * Run::LENGTH as u32;

    /// The values that the lane holds of each run.
    pub fn values(&self) -> Vec<RunValues> {
        let of_run = |value: Expr<f32>, run: usize| Subgroup::shuffle(value, run as u32);
        let runs = self.runs.iter().enumerate();
        let values = runs.map(|(i, run)| match &self.scales {
            RunScales::Whole { scale, minimum } => {
                let minimum = minimum.map(|minimum| [of_run(minimum, i); 2]);
                run.scaled([of_run(*scale, i); 2], minimum)
            }
            RunScales::Halves { scales, minimums } => {
                let minimums = minimums.map(|minimums| minimums.map(|minimum| of_run(minimum, i)));
                run.scaled(scales.map(|scale| of_run(scale, i)), minimums)
            }
        });
        values.collect()
    }

    /// Adds this lane's part of the product with an input to `sum`.
    pub fn add_dot(&self, sum: Expr<f32>, input: &CodedInputs) -> Expr<f32> {
        let of_run = |value: Expr<f32>, run: u32| Subgroup::shuffle(value, run);
        let of_half =
            |[first, second]: Halves| Language::lt(Subgroup::lane(), Share::WORDS / 2).select::<f32>(first, second);
        let products =
            (0u32..).zip(&self.runs).map(|(run, own)| (run, own.codes.parts[0].dot4_signed(input.codes(run))));
        let add = |sum: Expr<f32>, factor: &dyn Fn(u32) -> Expr<f32>| {
            products.clone().fold(sum, |sum, (run, product)| sum + product.cast::<f32>() * factor(run))
        };
        let units = input.units();
        match &self.scales {
            RunScales::Whole { scale, minimum } => {
                let factors = *scale * units;
                let sum = minimum.map_or(sum, |minimum| sum - minimum * input.sums());
                add(sum, &|run| of_run(factors, run))
            }
            RunScales::Halves { scales, minimums } => {
                let factors = scales.map(|scale| scale * units);
                let sum = minimums.map_or(sum, |minimums| {
                    let [first, second] = input.half_sums();
                    sum - (minimums[0] * first + minimums[1] * second)
                });
                add(sum, &|run| of_half(factors.map(|factor| of_run(factor, run))))
            }
        }
    }
}

/// Eight runs of an input row as signed bytes, for products of integers.
///
/// A row has its codes, four in a word; then a value for each run, the unit that
/// a code is multiplied by; then for each run the sum of its values as the codes
/// give them, and the sums of its two halves. All as if the row had a multiple
/// of eight runs, those after its end being zeros.
pub(crate) struct CodedInputs {
    pub x: View<f32>,
    pub start: Expr<u32>,
    pub columns: Expr<u32>,
    /// The number of the eight runs.
    pub eight: Expr<u32>,
}

impl CodedInputs {
    /// Values that a run takes.
    pub const RUN: usize = Share::WORDS as usize + 4;

    /// The runs of a row of `columns` values, with those of zeros.
    pub fn runs(columns: Expr<u32>) -> Expr<u32> {
        columns.div_ceil(CodedRuns::VALUES) * 8
    }

    /// Values from one row of `columns` to the next.
    pub fn stride(columns: Expr<u32>) -> Expr<u32> {
        CodedInputs::runs(columns) * CodedInputs::RUN as u32
    }

    /// The lane's four codes of the run.
    pub fn codes(&self, run: u32) -> Expr<u32> {
        let run = self.eight * 8 + run;
        self.x.at(self.start + run * Share::WORDS + Subgroup::lane()).get().bitcast::<u32>()
    }

    /// One of the values that each run has, that of the lane's run.
    fn of_run(&self, which: u32) -> Expr<f32> {
        let values = self.start + CodedInputs::runs(self.columns) * (Share::WORDS + which);
        self.x.at(values + self.eight * 8 + Subgroup::lane()).get()
    }

    pub fn units(&self) -> Expr<f32> {
        self.of_run(0)
    }

    pub fn sums(&self) -> Expr<f32> {
        self.of_run(1)
    }

    pub fn half_sums(&self) -> [Expr<f32>; 2] {
        [self.of_run(2), self.of_run(3)]
    }
}

/// How each type is decoded.
struct Decoder;

impl Decoder {
    /// The float with the low 16 bits of `bits`.
    fn half(bits: Expr<u32>) -> Expr<f32> {
        bits.cast::<u16>().bitcast::<f16>().cast::<f32>()
    }

    fn signed(byte: Expr<u32>) -> Expr<f32> {
        ((byte << 24u32).bitcast::<i32>() >> 24i32).cast::<f32>()
    }

    /// Entry `code` (0 to 15) of a table of sixteen signed bytes.
    fn lookup(table: [i8; 16], code: Expr<u32>) -> Expr<f32> {
        let half = |values: &[i8]| -> u64 {
            values.iter().enumerate().fold(0, |bits, (i, v)| bits | (u64::from(v.cast_unsigned()) << (8 * i)))
        };
        let (low, high) = (half(&table[..8]), half(&table[8..]));
        let bits = Language::lt(code, 8u32).select::<u64>(low, high);
        Decoder::signed((bits >> ((code & 7u32) << 3u32).cast::<u64>()).cast::<u32>() & 0xFFu32)
    }

    /// Seven signs, and the eighth that makes the number of set ones even.
    fn signs(seven: Expr<u32>) -> Expr<u32> {
        let seven = seven & 127u32;
        seven | ((seven.count_ones() & 1u32) << 7u32)
    }

    /// The nearest `f32` to the `f64` of these bits, low word first. (Not every
    /// device has `f64`.) Numbers too small for a normal `f32` become zero.
    fn narrowed(low: Expr<u32>, high: Expr<u32>) -> Expr<f32> {
        let exponent = ((high >> 20u32) & 0x7FFu32).cast::<i32>() - 1023 + 127;
        let mantissa = ((high & 0xF_FFFFu32) << 3u32) | (low >> 29u32);
        let rest = low & 0x1FFF_FFFFu32;
        let half = 0x1000_0000u32;
        let up = Language::gt(rest, half) | (Language::eq(rest, half) & Language::eq(mantissa & 1u32, 1u32));
        // (A mantissa that is rounded up too far makes the exponent greater.)
        let normal = (exponent.cast::<u32>() << 23u32) + mantissa + up.select::<u32>(1u32, 0u32);
        let is_nan = Language::eq(exponent, 0x7FF - 1023 + 127) & Language::ne(mantissa | rest, 0u32);
        let special = is_nan.select::<u32>(0x7FC0_0000u32, 0x7F80_0000u32);
        let bits = Language::lt(exponent, 1i32).select::<u32>(0u32, normal);
        let bits = Language::gt(exponent, 254i32).select::<u32>(special, bits);
        (bits | (high & 0x8000_0000u32)).bitcast::<f32>()
    }

    fn values(share: Share, mut value: impl FnMut(Position) -> Expr<f32>) -> RunValues {
        RunValues(share.places().into_iter().map(|at| (at.after(0u32), value(at))).collect())
    }

    /// The scale and minimum (6 bits each) of group `group` of 32 values of
    /// a Q4_K or Q5_K block.
    fn scale_and_minimum(block: Bytes, group: Expr<u32>) -> (Expr<f32>, Expr<f32>) {
        let shift = (group & 3u32) << 3u32;
        let words = block.words(4u32, 12);
        let part = |i: usize| (words[i] >> shift) & 0xFFu32;
        let (a, b, c) = (part(0), part(1), part(2));
        let low = Language::lt(group, 4u32);
        let scale = low.select::<u32>(a & 63u32, ((a >> 2u32) & 48u32) | (c & 15u32));
        let minimum = low.select::<u32>(b & 63u32, ((b >> 2u32) & 48u32) | (c >> 4u32));
        (scale.cast(), minimum.cast())
    }

    /// Those of group `lane` of a block.
    fn scales_and_minimums(block: Bytes) -> (Expr<f32>, Expr<f32>) {
        let (lane, is_low) = (Subgroup::lane(), Language::lt(Subgroup::lane(), 4u32));
        // (Bytes after the twelve are the block's, too.)
        let bytes = |offset: u32| block.skip(offset).view::<u8>(8).at(lane).get().cast::<u32>();
        let (first, last) = (bytes(4), Subgroup::shuffle(bytes(12), lane & 3u32));
        let part = |start: u32, high: Expr<u32>| {
            let own = Subgroup::shuffle(first, (lane & 3u32) + start);
            is_low.select::<u32>(own & 63u32, ((own >> 2u32) & 48u32) | high).cast::<f32>()
        };
        (part(0, last & 15u32), part(4, last >> 4u32))
    }

    /// The scale of run `run` of an IQ4_XS block.
    fn iq4_scale(block: Bytes, run: Expr<u32>) -> Expr<f32> {
        let low = (block.word(4u32) >> (run << 2u32)) & 15u32;
        let high = (block.word_of_half(2u32) >> (run << 1u32)) & 3u32;
        block.half(0u32) * ((low | (high << 4u32)).cast::<f32>() - 32.0)
    }

    /// The 6-bit scale (minus 32) of group `group` of 16 values of a Q3_K block.
    fn q3_scale(words: &[Expr<u32>], group: Expr<u32>) -> Expr<f32> {
        let quarter = group >> 2u32;
        let word = Language::eq(quarter & 1u32, 0u32).select::<u32>(words[0], words[1]);
        let low = (word >> ((quarter >> 1u32) << 2u32)) & 0x0F0F_0F0Fu32;
        let high = ((words[2] >> (quarter << 1u32)) & 0x0303_0303u32) << 4u32;
        let scale = ((low | high) >> ((group & 3u32) << 3u32)) & 0xFFu32;
        scale.cast::<f32>() - 32.0
    }
}

impl BlockFormat {
    /// Runs of a block, if it has that many values.
    fn runs(self) -> u32 {
        (self.elements() / Run::LENGTH) as u32
    }

    /// Whether the type's codes stand for the entries of a table.
    fn is_listed(self) -> bool {
        matches!(self.0, GGMLType::IQ4_NL | GGMLType::IQ4_XS | GGMLType::MXFP4 | GGMLType::NVFP4)
    }

    /// Whether processors take the type's runs as [`CodedRun`]s.
    pub(crate) fn is_coded(self) -> bool {
        self.elements() > 1 && !matches!(self.0, GGMLType::MXFP4 | GGMLType::NVFP4)
    }

    /// Values `run * 32 ..` of the row that starts at `row`.
    pub(crate) fn decode(self, row: Bytes, run: Expr<u32>, share: Share) -> RunValues {
        let row = row.shared(share);
        if self.elements() == 1 {
            return self.floats(row.skip(run * (Run::LENGTH * self.bytes()) as u32), share);
        }
        let block = row.skip(run / self.runs() * self.bytes() as u32);
        let run = run % self.runs();
        if self.is_listed() { self.listed(block, run, share) } else { self.coded(block, run, share).values() }
    }

    /// Value `index` of a row of plain floats.
    pub(crate) fn decode_one(self, row: Bytes, index: Expr<u32>) -> Expr<f32> {
        match self.0 {
            GGMLType::F32 => row.word(index * 4).bitcast::<f32>(),
            GGMLType::F64 => {
                let words = row.words(index * 8, 8);
                Decoder::narrowed(words[0], words[1])
            }
            GGMLType::BF16 => (row.word_of_half(index * 2) << 16u32).bitcast::<f32>(),
            _ => row.half(index * 2),
        }
    }

    fn floats(self, data: Bytes, share: Share) -> RunValues {
        const LENGTH: u32 = Run::LENGTH as u32;
        match (self.0, share) {
            (GGMLType::F64, _) => Decoder::values(share, |at| self.decode_one(data, at.after(0u32))),
            (GGMLType::F32, Share::Runs) => {
                let words = data.words(0u32, 4 * LENGTH);
                Decoder::values(share, |at| words[at.first].bitcast::<f32>())
            }
            (_, Share::Runs) => {
                let words = data.words(0u32, 2 * LENGTH);
                Decoder::values(share, |at| {
                    let word = words[at.first / 2];
                    let bits = if at.first.is_multiple_of(2) { word & 0xFFFFu32 } else { word >> 16u32 };
                    if self.0 == GGMLType::BF16 { (bits << 16u32).bitcast::<f32>() } else { Decoder::half(bits) }
                })
            }
            (GGMLType::F32, _) => RunValues::load(share, data.view::<f32>(LENGTH), 0u32.constant()),
            (GGMLType::BF16, _) => {
                let bits = data.view::<u16>(LENGTH);
                Decoder::values(share, |at| (bits.at(at.after(0u32)).get().cast::<u32>() << 16u32).bitcast::<f32>())
            }
            _ => RunValues::load(share, data.view::<f16>(LENGTH), 0u32.constant()),
        }
    }

    /// Run `run` of a block whose codes stand for the entries of a table.
    fn listed(self, block: Bytes, run: Expr<u32>, share: Share) -> RunValues {
        const IQ4: [i8; 16] = Tables::KVALUES_IQ4NL;
        const FP4: [i8; 16] = Tables::KVALUES_FP4;
        let of = |codes: Codes, table: [i8; 16], scales: [Expr<f32>; 2]| {
            Decoder::values(share, |at| Decoder::lookup(table, codes.at(at)) * scales[at.first / 16])
        };
        match self.0 {
            GGMLType::IQ4_NL => of(block.nibbles(2u32, share), IQ4, [block.half(0u32); 2]),
            GGMLType::IQ4_XS => of(block.nibbles(run * 16 + 8, share), IQ4, [Decoder::iq4_scale(block, run); 2]),
            GGMLType::NVFP4 => {
                // A scale (three bits of mantissa, four of exponent) for sixteen
                // values: the low halves of eight bytes, then the high ones.
                let codes = Codes::of_words(share, |word| {
                    let (group, own) = (run * 2 + (word >> 2u32), word & 3u32);
                    (block.word(group * 8 + (own & 1u32) * 4 + 4) >> ((own >> 1u32) << 2u32)) & 0x0F0F_0F0Fu32
                });
                let scales = [0u32, 1].map(|half| {
                    let byte = block.byte(run * 2 + half);
                    let (exponent, mantissa) = ((byte >> 3u32) & 15u32, (byte & 7u32).cast::<f32>());
                    let normal = (((exponent + 119) << 23u32).bitcast::<f32>()) * (1.0 + mantissa / 8.0);
                    let scale = Language::eq(exponent, 0u32).select::<f32>(mantissa * 2f32.powi(-10), normal);
                    Language::eq(byte, 0x7Fu32).select::<f32>(0.0, scale)
                });
                of(codes, FP4, scales)
            }
            _ => {
                // MXFP4: a shared exponent. The two smallest scales are
                // subnormal floats, which devices may take for zero, though
                // most values they give are not: those are scaled in two steps.
                let exponent = block.byte(0u32).cast::<i32>();
                let small = Language::lt(exponent, 2i32);
                let bits = small.select::<i32>((exponent + 99) << 23i32, (exponent - 1) << 23i32);
                let first = small.select::<f32>(2f32.powi(-100), 1.0f32);
                let scale = bits.bitcast::<f32>();
                let codes = block.nibbles(1u32, share);
                Decoder::values(share, |at| Decoder::lookup(FP4, codes.at(at)) * scale * first)
            }
        }
    }

    /// Run `run` of a block of codes with scales.
    fn coded(self, block: Bytes, run: Expr<u32>, share: Share) -> CodedRun {
        let codes = |offset: Expr<u32>| block.codes(offset, share);
        let (half, quarter) = (run >> 2u32, run & 3u32);
        let nibbles = |byte: Expr<u32>| [byte & 15u32, (byte >> 4u32) & 15u32];
        match self.0 {
            GGMLType::Q8_0 => CodedRun::signed(codes(2u32.constant()), [block.half(0u32); 2]),
            GGMLType::Q8_1 => CodedRun::signed(codes(4u32.constant()), [block.half(0u32); 2]),
            GGMLType::Q8_K => CodedRun::signed(codes(run * 32 + 4), [block.word(0u32).bitcast::<f32>(); 2]),
            GGMLType::Q4_0 => {
                let scale = block.half(0u32);
                CodedRun::new(block.nibbles(2u32, share), scale, scale * 8.0)
            }
            GGMLType::Q4_1 => CodedRun::new(block.nibbles(4u32, share), block.half(0u32), -block.half(2u32)),
            GGMLType::Q5_0 => {
                let (scale, high) = (block.half(0u32), Codes::single_bits(block.word(2u32), share));
                CodedRun::new(block.nibbles(6u32, share).below(&high, 4), scale, scale * 16.0)
            }
            GGMLType::Q5_1 => {
                let high = Codes::single_bits(block.word(4u32), share);
                CodedRun::new(block.nibbles(8u32, share).below(&high, 4), block.half(0u32), -block.half(2u32))
            }
            GGMLType::IQ4_NL => {
                CodedRun::signed(block.nibbles(2u32, share).entries(Tables::KVALUES_IQ4NL), [block.half(0u32); 2])
            }
            GGMLType::IQ4_XS => {
                let codes = block.nibbles(run * 16 + 8, share).entries(Tables::KVALUES_IQ4NL);
                CodedRun::signed(codes, [Decoder::iq4_scale(block, run); 2])
            }
            GGMLType::Q1_0 => {
                let scale = block.half(0u32);
                CodedRun::new(Codes::single_bits(block.word(run * 4 + 2), share), scale * 2.0, scale)
            }
            GGMLType::Q2_0 => {
                let (scale, words) = (block.half(0u32), block.words(run * 8 + 2, 8));
                let codes = Codes::of_words(share, |word| {
                    let of_half = Language::lt(word, 4u32).select::<u32>(words[0], words[1]);
                    let byte = (of_half >> ((word & 3u32) << 3u32)) & 0xFFu32;
                    (byte | (byte << 6u32) | (byte << 12u32) | (byte << 18u32)) & 0x0303_0303u32
                });
                CodedRun::new(codes, scale, scale)
            }
            GGMLType::Q4_K | GGMLType::Q5_K => {
                let (scale, minimum) = Decoder::scale_and_minimum(block, run);
                let data: u32 = if self.0 == GGMLType::Q4_K { 16 } else { 48 };
                let mut code = codes((run >> 1u32) * 32 + data).bits((run & 1u32) << 2u32, 0x0F);
                if self.0 == GGMLType::Q5_K {
                    code = code.below(&codes(16u32.constant()).bits(run, 0x01), 4);
                }
                CodedRun::new(code, block.half(0u32) * scale, block.half(2u32) * minimum)
            }
            GGMLType::Q6_K => {
                let low = codes(half * 64 + (quarter & 1u32) * 32).bits((quarter >> 1u32) << 2u32, 0x0F);
                let high = codes(half * 32 + 128).bits(quarter << 1u32, 0x03);
                let (scale, both) = (block.half(208u32), block.word_of_half(run * 2 + 192));
                let scales = [both & 0xFFu32, both >> 8u32].map(|s| scale * Decoder::signed(s));
                CodedRun::moved(low.below(&high, 4), scales, scales.map(|scale| scale * 32.0))
            }
            GGMLType::Q3_K => {
                // The third bit is stored inverted: where it is clear, 4 is taken away.
                let high = codes(0u32.constant()).bits(run, 0x01);
                let code = codes(half * 32 + 32).bits(quarter << 1u32, 0x03).below(&high, 2);
                let (scale, words) = (block.half(108u32), block.words(96u32, 12));
                let scales = [run * 2, run * 2 + 1].map(|sixteenth| scale * Decoder::q3_scale(&words, sixteenth));
                CodedRun::moved(code, scales, scales.map(|scale| scale * 4.0))
            }
            GGMLType::Q2_K => {
                let codes = codes(half * 32 + 16).bits(quarter << 1u32, 0x03);
                let (scale, minimum) = (block.half(80u32), block.half(82u32));
                let both = block.word_of_half(run * 2);
                let parts = [both & 0xFFu32, both >> 8u32].map(nibbles);
                CodedRun::moved(
                    codes,
                    parts.map(|[own, _]| scale * own.cast::<f32>()),
                    parts.map(|[_, own]| minimum * own.cast::<f32>()),
                )
            }
            GGMLType::TQ2_0 => {
                let scale = block.half(64u32);
                CodedRun::new(codes(half * 32).bits(quarter << 1u32, 0x03), scale, scale)
            }
            GGMLType::TQ1_0 => {
                let scale = block.half(52u32);
                CodedRun::new(Codes::of_words(share, |word| BlockFormat::trits(block, run, word)), scale, scale)
            }
            _ => self.gridded(block, run, share),
        }
    }

    /// Four digits (0 to 2) of a run of TQ1_0. A byte holds one digit each of five
    /// values that lie 32 apart in the first 160, and 16 apart in the next 80;
    /// the last 16 values are four digits of four bytes.
    fn trits(block: Bytes, run: Expr<u32>, word: Expr<u32>) -> Expr<u32> {
        const POWERS: u64 = u64::from_le_bytes([1, 3, 9, 27, 81, 243, 0, 0]);
        let (is_first, is_last) = (Language::lt(run, 5u32), Language::eq(run, 7u32) & Language::ge(word, 4u32));
        let near = is_last.select::<u32>(48u32, (word & 3u32) * 4 + 32);
        let offset = is_first.select::<u32>(word * 4, near);
        let digit = is_last.select::<u32>(word & 3u32, ((run - 5) << 1u32) + (word >> 2u32));
        let digit = is_first.select::<u32>(run, digit);
        let power = (POWERS.constant() >> (digit << 3u32).cast::<u64>()).cast::<u32>() & 0xFFu32;
        let bytes = block.word(offset);
        // Two bytes at a time, as the products need sixteen bits.
        let digits = |bytes: Expr<u32>| {
            let moved = ((bytes & 0x00FF_00FFu32) * power) & 0x00FF_00FFu32;
            ((moved * 3) >> 8u32) & 0x0003_0003u32
        };
        digits(bytes) | (digits(bytes >> 8u32) << 8u32)
    }

    /// Run `run` of a block whose codes are entries of the [`Grids`].
    fn gridded(self, block: Bytes, run: Expr<u32>, share: Share) -> CodedRun {
        let nibbles = |byte: Expr<u32>| [byte & 15u32, (byte >> 4u32) & 15u32];
        let pick = |words: &[Expr<u32>], i: Expr<u32>| Language::eq(i, 0u32).select::<u32>(words[0], words[1]);
        let byte_of = |words: &[Expr<u32>], i: Expr<u32>| (pick(words, i >> 2u32) >> ((i & 3u32) << 3u32)) & 0xFFu32;
        // Eight values have a code: `eight`, and `four` says which half.
        let split = |word: Expr<u32>| (word >> 1u32, word & 1u32);
        let scale = || block.half(0u32);
        let quarters = |scale: Expr<f32>, code: Expr<u32>| scale * (code.cast::<f32>() + 0.5) * 0.25;
        let signed = |grid: Expr<u32>, signs: Expr<u32>, four: Expr<u32>| {
            Codes::negated(block.grid(grid), signs >> (four << 2u32))
        };
        match self.0 {
            GGMLType::IQ2_XXS => {
                let words = block.words(run * 8 + 2, 8);
                let codes = Codes::of_words(share, |word| {
                    let (eight, four) = split(word);
                    let index = (words[0] >> (eight << 3u32)) & 0xFFu32;
                    signed(index * 2 + four + Grids::IQ2_XXS, Decoder::signs(words[1] >> (eight * 7)), four)
                });
                CodedRun::signed(codes, [quarters(scale(), words[1] >> 28u32); 2])
            }
            GGMLType::IQ2_XS => {
                let words = block.words(run * 8 + 2, 8);
                let codes = Codes::of_words(share, |word| {
                    let (eight, four) = split(word);
                    let code = (pick(&words, eight >> 1u32) >> ((eight & 1u32) << 4u32)) & 0xFFFFu32;
                    signed((code & 511u32) * 2 + four + Grids::IQ2_XS, Decoder::signs(code >> 9u32), four)
                });
                CodedRun::signed(codes, nibbles(block.byte(run + 66)).map(|own| quarters(scale(), own)))
            }
            GGMLType::IQ2_S => {
                let (low, signs, high) = (block.word(run * 4 + 2), block.word(run * 4 + 34), block.byte(run + 66));
                let codes = Codes::of_words(share, |word| {
                    let (eight, four) = split(word);
                    let shift = eight << 3u32;
                    let index = ((low >> shift) & 0xFFu32) | (((high >> (eight << 1u32)) & 3u32) << 8u32);
                    signed(index * 2 + four + Grids::IQ2_S, signs >> shift, four)
                });
                CodedRun::signed(codes, nibbles(block.byte(run + 74)).map(|own| quarters(scale(), own)))
            }
            GGMLType::IQ3_XXS => {
                let (words, more) = (block.words(run * 8 + 2, 8), block.word(run * 4 + 66));
                let codes = Codes::of_words(share, |word| {
                    let (eight, four) = split(word);
                    let index = byte_of(&words, word) + Grids::IQ3_XXS;
                    signed(index, Decoder::signs(more >> (eight * 7)), four)
                });
                CodedRun::signed(codes, [quarters(scale(), more >> 28u32) * 2.0; 2])
            }
            GGMLType::IQ3_S => {
                let (words, high) = (block.words(run * 8 + 2, 8), block.byte(run + 66));
                let signs = block.word(run * 4 + 74);
                let codes = Codes::of_words(share, |word| {
                    let (eight, four) = split(word);
                    let index = byte_of(&words, word) | (((high >> word) & 1u32) << 8u32);
                    signed(index + Grids::IQ3_S, signs >> (eight << 3u32), four)
                });
                let own = (block.byte((run >> 1u32) + 106) >> ((run & 1u32) << 2u32)) & 15u32;
                CodedRun::signed(codes, [scale() * (own * 2 + 1).cast::<f32>(); 2])
            }
            // IQ1_S and IQ1_M: values of -1, 0 and 1, moved by an eighth.
            is_s => {
                let is_s = is_s == GGMLType::IQ1_S;
                let low = block.word(run * 4 + if is_s { 2 } else { 0 });
                let high = block.word_of_half(run * 2 + if is_s { 34 } else { 32 });
                let codes = Codes::of_words(share, |word| {
                    let (eight, four) = split(word);
                    let more = high >> if is_s { eight * 3 } else { eight * 4 };
                    let index = ((low >> (eight << 3u32)) & 0xFFu32) | ((more & 7u32) << 8u32);
                    let is_down = if is_s { high >> 15u32 } else { more >> 3u32 } & 1u32;
                    block.grid(index * 2 + four + (1 - is_down) * Grids::IQ1_WORDS + Grids::IQ1)
                });
                let odd = |code: Expr<u32>| ((code & 7u32) * 2 + 1).cast::<f32>() * 0.125;
                if is_s {
                    return CodedRun::signed(codes, [scale() * odd(high >> 12u32); 2]);
                }
                let words = block.words(48u32, 8);
                let halves = [words[0] & 0xFFFFu32, words[0] >> 16u32, words[1] & 0xFFFFu32, words[1] >> 16u32];
                let bits = (halves[0] >> 12u32)
                    | ((halves[1] >> 8u32) & 0xF0u32)
                    | ((halves[2] >> 4u32) & 0xF00u32)
                    | (halves[3] & 0xF000u32);
                let own = pick(&words, run >> 2u32) >> (((run >> 1u32) & 1u32) << 4u32);
                let own = own >> ((run & 1u32) * 6);
                CodedRun::signed(codes, [own, own >> 3u32].map(|own| Decoder::half(bits) * odd(own)))
            }
        }
    }

    /// Eight runs, those of number `eight`, of the row at `row` of `columns` values,
    /// for eight lanes. Runs after its end repeat the last.
    pub(crate) fn eight_runs(self, row: Bytes, eight: Expr<u32>, columns: Expr<u32>, share: Share) -> CodedRuns {
        let blocks = 8 / self.runs();
        let row = row.shared(share);
        let block = |i: Expr<u32>| {
            let index = eight * blocks + i;
            // (The row has a whole number of blocks.)
            let index = if blocks == 1 { index } else { index.min(columns / self.elements() as u32 - 1) };
            row.skip(index * self.bytes() as u32)
        };
        let runs: Vec<CodedRun> = (0..8)
            .map(|run| self.coded(block((run / self.runs()).constant()), (run % self.runs()).constant(), share))
            .collect();
        let scales = match self.0 {
            GGMLType::Q4_K | GGMLType::Q5_K => {
                let block = block(0u32.constant());
                let (scale, minimum) = Decoder::scales_and_minimums(block);
                let (scale, minimum) = (block.half(0u32) * scale, block.half(2u32) * minimum);
                RunScales::Whole { scale, minimum: Some(minimum) }
            }
            // (Of the lane's run only the scales are used.)
            _ => {
                let lane = Subgroup::lane();
                let CodedRun { scales, minimums, .. } =
                    self.coded(block(lane / self.runs()), lane % self.runs(), share);
                if scales[0].id() == scales[1].id() {
                    RunScales::Whole { scale: scales[0], minimum: minimums.map(|[minimum, _]| minimum) }
                } else {
                    RunScales::Halves { scales, minimums }
                }
            }
        };
        CodedRuns { runs, scales }
    }
}
