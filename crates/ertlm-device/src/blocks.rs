//! ggml's element types, as kernels read them.
//!
//! Kernels take weights in runs of [`Run::LENGTH`] consecutive values, the
//! largest group that shares one scale in most of the types. The layouts
//! follow ggml's reference decoders (`ggml-quants.c`), as ertlm-quant's
//! `codecs.rs` does on the CPU.

use mibri::kernel::{Expr, Language, PointerValue, Vector, View};
use mibri::prelude::*;

use crate::error::DeviceError;

/// An element type the kernels decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum BlockFormat {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    IQ4_NL,
    MXFP4,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_XS,
}

impl BlockFormat {
    pub const ALL: [BlockFormat; 16] = [
        BlockFormat::F32,
        BlockFormat::F16,
        BlockFormat::BF16,
        BlockFormat::Q4_0,
        BlockFormat::Q4_1,
        BlockFormat::Q5_0,
        BlockFormat::Q5_1,
        BlockFormat::Q8_0,
        BlockFormat::IQ4_NL,
        BlockFormat::MXFP4,
        BlockFormat::Q2_K,
        BlockFormat::Q3_K,
        BlockFormat::Q4_K,
        BlockFormat::Q5_K,
        BlockFormat::Q6_K,
        BlockFormat::IQ4_XS,
    ];

    /// ggml's number of the type.
    pub const fn id(self) -> u32 {
        match self {
            BlockFormat::F32 => 0,
            BlockFormat::F16 => 1,
            BlockFormat::Q4_0 => 2,
            BlockFormat::Q4_1 => 3,
            BlockFormat::Q5_0 => 6,
            BlockFormat::Q5_1 => 7,
            BlockFormat::Q8_0 => 8,
            BlockFormat::Q2_K => 10,
            BlockFormat::Q3_K => 11,
            BlockFormat::Q4_K => 12,
            BlockFormat::Q5_K => 13,
            BlockFormat::Q6_K => 14,
            BlockFormat::IQ4_NL => 20,
            BlockFormat::IQ4_XS => 23,
            BlockFormat::BF16 => 30,
            BlockFormat::MXFP4 => 39,
        }
    }

    pub fn from_id(id: u32) -> Result<BlockFormat, DeviceError> {
        BlockFormat::ALL.into_iter().find(|format| format.id() == id).ok_or(DeviceError::UnsupportedType(id))
    }

    /// Values of a block.
    pub const fn elements(self) -> usize {
        match self {
            BlockFormat::F32 | BlockFormat::F16 | BlockFormat::BF16 => 1,
            BlockFormat::Q4_0
            | BlockFormat::Q4_1
            | BlockFormat::Q5_0
            | BlockFormat::Q5_1
            | BlockFormat::Q8_0
            | BlockFormat::IQ4_NL
            | BlockFormat::MXFP4 => 32,
            BlockFormat::Q2_K
            | BlockFormat::Q3_K
            | BlockFormat::Q4_K
            | BlockFormat::Q5_K
            | BlockFormat::Q6_K
            | BlockFormat::IQ4_XS => 256,
        }
    }

    /// Bytes of a block.
    pub const fn bytes(self) -> usize {
        match self {
            BlockFormat::F32 => 4,
            BlockFormat::F16 | BlockFormat::BF16 => 2,
            BlockFormat::Q4_0 | BlockFormat::IQ4_NL => 18,
            BlockFormat::Q4_1 => 20,
            BlockFormat::Q5_0 => 22,
            BlockFormat::Q5_1 => 24,
            BlockFormat::Q8_0 => 34,
            BlockFormat::MXFP4 => 17,
            BlockFormat::Q2_K => 84,
            BlockFormat::Q3_K => 110,
            BlockFormat::Q4_K => 144,
            BlockFormat::Q5_K => 176,
            BlockFormat::Q6_K => 210,
            BlockFormat::IQ4_XS => 136,
        }
    }

    /// Bytes of a row of `columns` values, if they fill whole blocks.
    pub fn row_bytes(self, columns: usize) -> Result<usize, DeviceError> {
        if columns == 0 || !columns.is_multiple_of(self.elements()) {
            return Err(DeviceError::argument(format!("{columns} values are not whole blocks of {self:?}")));
        }
        (columns / self.elements())
            .checked_mul(self.bytes())
            .ok_or_else(|| DeviceError::argument("a row's size overflows"))
    }

    /// What an address of the type's blocks is always a multiple of, for
    /// views into larger allocations.
    pub(crate) const fn alignment(self) -> usize {
        match self {
            BlockFormat::F32 | BlockFormat::F16 | BlockFormat::BF16 => 16,
            BlockFormat::Q8_0 => 2,
            _ => 1,
        }
    }
}

/// Consecutive values of a matrix's row inside a kernel.
pub(crate) struct Run;

impl Run {
    /// Values of a run.
    pub const LENGTH: usize = 32;
}

/// The values of a run.
pub(crate) type RunValues = Vector<Expr<f32>, { Run::LENGTH }>;

/// Memory of a kernel read at any byte, whatever its alignment: devices load
/// words from multiples of four only.
#[derive(Clone, Copy)]
pub(crate) struct Bytes {
    address: Expr<u64>,
}

impl Bytes {
    /// # Safety
    ///
    /// Whatever is read must lie in a live buffer the invocation names.
    pub unsafe fn at(address: Expr<u64>) -> Bytes {
        Bytes { address }
    }

    pub fn skip(self, bytes: Expr<u32>) -> Bytes {
        Bytes { address: self.address + bytes.cast::<u64>() }
    }

    /// The `N` words from byte `offset`.
    fn words<const N: usize>(self, offset: impl IntoValue<u32>) -> [Expr<u32>; N] {
        self.words_of::<N>(offset, 4 * N as u32)
    }

    /// The `bytes` bytes from byte `offset` in `N` words, the last of which
    /// they may fill in part (its other bits mean nothing). Only words that
    /// hold some of the bytes are loaded: the next one may lie beyond the
    /// buffer, in memory the device cannot read.
    fn words_of<const N: usize>(self, offset: impl IntoValue<u32>, bytes: u32) -> [Expr<u32>; N] {
        assert_eq!(bytes.div_ceil(4), N as u32, "{bytes} bytes in {N} words");
        let start = self.address + offset.into_value().cast::<u64>();
        let within = (start & 3u64).cast::<u32>();
        // SAFETY: the caller of `at` vouches for the bytes; a word that holds
        // one of them lies in the same allocation, whose size is a multiple
        // of four.
        let words: View<u32> = unsafe { PointerValue::<u32>::from_address(start - (start & 3u64)).view(N as u32 + 1) };
        let last = (within + (bytes - 1)) >> 2u32;
        let loaded: Vec<Expr<u32>> =
            (0..=N as u32).map(|i| if i < N as u32 { words.at(i).get() } else { words.at(last).get() }).collect();
        let shift = within << 3u32;
        // (Two shifts, as one by 32 is none.)
        std::array::from_fn(|i| (loaded[i] >> shift) | ((loaded[i + 1] << 1u32) << (31 - shift)))
    }

    fn word(self, offset: impl IntoValue<u32>) -> Expr<u32> {
        let [word] = self.words::<1>(offset);
        word
    }

    fn half(self, offset: impl IntoValue<u32>) -> Expr<f32> {
        Decoder::half(self.word_of_half(offset))
    }

    /// The two bytes from `offset`, which may be the last of the buffer.
    fn word_of_half(self, offset: impl IntoValue<u32>) -> Expr<u32> {
        let start = self.address + offset.into_value().cast::<u64>();
        // SAFETY: as in `words`.
        let bytes: View<u8> = unsafe { PointerValue::<u8>::from_address(start).view(2u32) };
        bytes.at(0u32).get().cast::<u32>() | (bytes.at(1u32).get().cast::<u32>() << 8u32)
    }
}

/// How each type is decoded.
struct Decoder;

impl Decoder {
    /// The float with the low 16 bits of `bits`.
    fn half(bits: Expr<u32>) -> Expr<f32> {
        bits.cast::<u16>().bitcast::<f16>().cast::<f32>()
    }

    fn byte(words: &[Expr<u32>], index: usize) -> Expr<u32> {
        (words[index / 4] >> (8 * (index as u32 % 4))) & 0xFFu32
    }

    fn signed(byte: Expr<u32>) -> Expr<f32> {
        ((byte << 24u32).bitcast::<i32>() >> 24i32).cast::<f32>()
    }

    /// The four-bit codes of a block of 32: the low halves of 16 bytes, then
    /// the high ones.
    fn nibbles(words: &[Expr<u32>; 4]) -> [Expr<u32>; 32] {
        std::array::from_fn(|i| {
            let shift = 8 * (i as u32 % 4) + if i < 16 { 0 } else { 4 };
            (words[i % 16 / 4] >> shift) & 15u32
        })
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

    const IQ4: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    const MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

    fn values(value: impl FnMut(usize) -> Expr<f32>) -> RunValues {
        Vector(std::array::from_fn(value))
    }

    /// The scale and minimum (6 bits each) of group `group` of 32 values of
    /// a Q4_K or Q5_K block.
    fn scale_and_minimum(block: Bytes, group: Expr<u32>) -> (Expr<f32>, Expr<f32>) {
        let shift = (group & 3u32) << 3u32;
        let [a, b, c] = block.words::<3>(4u32).map(|word| (word >> shift) & 0xFFu32);
        let low = Language::lt(group, 4u32);
        let scale = low.select::<u32>(a & 63u32, ((a >> 2u32) & 48u32) | (c & 15u32));
        let minimum = low.select::<u32>(b & 63u32, ((b >> 2u32) & 48u32) | (c >> 4u32));
        (scale.cast(), minimum.cast())
    }

    /// The 6-bit scale (minus 32) of group `group` of 16 values of a Q3_K block.
    fn q3_scale(words: &[Expr<u32>; 3], group: Expr<u32>) -> Expr<f32> {
        let quarter = group >> 2u32;
        let word = Language::eq(quarter & 1u32, 0u32).select::<u32>(words[0], words[1]);
        let low = (word >> ((quarter >> 1u32) << 2u32)) & 0x0F0F_0F0Fu32;
        let high = ((words[2] >> (quarter << 1u32)) & 0x0303_0303u32) << 4u32;
        let scale = ((low | high) >> ((group & 3u32) << 3u32)) & 0xFFu32;
        scale.cast::<f32>() - 32.0
    }
}

impl BlockFormat {
    /// Values `run * 32 ..` of the row that starts at `row`.
    pub(crate) fn decode(self, row: Bytes, run: Expr<u32>) -> RunValues {
        if self.elements() == 1 {
            return self.floats(row.skip(run * (Run::LENGTH * self.bytes()) as u32));
        }
        let runs = (self.elements() / Run::LENGTH) as u32;
        let block = row.skip(run / runs * self.bytes() as u32);
        if runs == 1 { self.block_of_32(block) } else { self.group_of_block(block, run % runs) }
    }

    /// Value `index` of a row of plain floats.
    pub(crate) fn decode_one(self, row: Bytes, index: Expr<u32>) -> Expr<f32> {
        match self {
            BlockFormat::F32 => row.word(index * 4).bitcast::<f32>(),
            BlockFormat::BF16 => (row.word_of_half(index * 2) << 16u32).bitcast::<f32>(),
            _ => row.half(index * 2),
        }
    }

    fn floats(self, data: Bytes) -> RunValues {
        match self {
            BlockFormat::F32 => Vector(data.words::<32>(0u32).map(|word| word.bitcast::<f32>())),
            _ => {
                let words = data.words::<16>(0u32);
                Decoder::values(|i| {
                    let bits = if i % 2 == 0 { words[i / 2] & 0xFFFFu32 } else { words[i / 2] >> 16u32 };
                    if self == BlockFormat::BF16 { (bits << 16u32).bitcast::<f32>() } else { Decoder::half(bits) }
                })
            }
        }
    }

    fn block_of_32(self, block: Bytes) -> RunValues {
        let fifth_bit = |bits: Expr<u32>, i: usize| ((bits >> i as u32) & 1u32) << 4u32;
        match self {
            BlockFormat::Q8_0 => {
                let words = block.words_of::<9>(0u32, self.bytes() as u32);
                let scale = Decoder::half(words[0] & 0xFFFFu32);
                Decoder::values(|i| Decoder::signed(Decoder::byte(&words, i + 2)) * scale)
            }
            BlockFormat::Q4_0 => {
                let (scale, codes) = (block.half(0u32), Decoder::nibbles(&block.words(2u32)));
                Decoder::values(|i| (codes[i].cast::<f32>() - 8.0) * scale)
            }
            BlockFormat::Q4_1 => {
                let (scale, minimum) = (block.half(0u32), block.half(2u32));
                let codes = Decoder::nibbles(&block.words(4u32));
                Decoder::values(|i| codes[i].cast::<f32>() * scale + minimum)
            }
            BlockFormat::Q5_0 => {
                let (scale, high) = (block.half(0u32), block.word(2u32));
                let codes = Decoder::nibbles(&block.words(6u32));
                Decoder::values(|i| ((codes[i] | fifth_bit(high, i)).cast::<f32>() - 16.0) * scale)
            }
            BlockFormat::Q5_1 => {
                let (scale, minimum, high) = (block.half(0u32), block.half(2u32), block.word(4u32));
                let codes = Decoder::nibbles(&block.words(8u32));
                Decoder::values(|i| (codes[i] | fifth_bit(high, i)).cast::<f32>() * scale + minimum)
            }
            BlockFormat::IQ4_NL => {
                let (scale, codes) = (block.half(0u32), Decoder::nibbles(&block.words(2u32)));
                Decoder::values(|i| Decoder::lookup(Decoder::IQ4, codes[i]) * scale)
            }
            _ => {
                // MXFP4: a shared exponent. The two smallest scales are
                // subnormal floats, which devices may take for zero, though
                // most values they give are not: those are scaled in two steps.
                let exponent = (block.word(0u32) & 0xFFu32).cast::<i32>();
                let codes = Decoder::nibbles(&block.words(1u32));
                let small = Language::lt(exponent, 2i32);
                let bits = small.select::<i32>((exponent + 99) << 23i32, (exponent - 1) << 23i32);
                let first = small.select::<f32>(2f32.powi(-100), 1.0f32);
                let scale = bits.bitcast::<f32>();
                Decoder::values(|i| Decoder::lookup(Decoder::MXFP4, codes[i]) * scale * first)
            }
        }
    }

    /// Values `group * 32 ..` of a block of 256.
    fn group_of_block(self, block: Bytes, group: Expr<u32>) -> RunValues {
        match self {
            BlockFormat::Q4_K | BlockFormat::Q5_K => {
                let (scale, minimum) = Decoder::scale_and_minimum(block, group);
                let (scale, minimum) = (block.half(0u32) * scale, block.half(2u32) * minimum);
                let data: u32 = if self == BlockFormat::Q4_K { 16 } else { 48 };
                let low = block.words::<8>((group >> 1u32) * 32 + data);
                let nibble = (group & 1u32) << 2u32;
                let mut codes = low.map(|word| (word >> nibble) & 0x0F0F_0F0Fu32);
                if self == BlockFormat::Q5_K {
                    let high = block.words::<8>(16u32);
                    codes = std::array::from_fn(|i| codes[i] | (((high[i] >> group) & 0x0101_0101u32) << 4u32));
                }
                Decoder::values(|i| scale * Decoder::byte(&codes, i).cast::<f32>() - minimum)
            }
            BlockFormat::Q6_K => {
                let (half, quarter) = (group >> 2u32, group & 3u32);
                let low = block.words::<8>(half * 64 + (quarter & 1u32) * 32);
                let high = block.words::<8>(half * 32 + 128);
                let codes: [Expr<u32>; 8] = std::array::from_fn(|i| {
                    ((low[i] >> ((quarter >> 1u32) << 2u32)) & 0x0F0F_0F0Fu32)
                        | (((high[i] >> (quarter << 1u32)) & 0x0303_0303u32) << 4u32)
                });
                let (scale, scales) = (block.half(208u32), block.word_of_half(group * 2 + 192));
                let scales = [scales & 0xFFu32, scales >> 8u32].map(|s| scale * Decoder::signed(s));
                Decoder::values(|i| scales[i / 16] * (Decoder::byte(&codes, i).cast::<f32>() - 32.0))
            }
            BlockFormat::Q3_K => {
                let (half, step) = (group >> 2u32, group & 3u32);
                let low = block.words::<8>(half * 32 + 32);
                let high = block.words::<8>(0u32);
                let scale = block.half(108u32);
                let words = block.words::<3>(96u32);
                let scales = [group * 2, group * 2 + 1].map(|sixteenth| scale * Decoder::q3_scale(&words, sixteenth));
                let codes: [Expr<u32>; 8] = std::array::from_fn(|i| {
                    // The third bit is stored inverted: where it is clear, 4 is taken away.
                    ((low[i] >> (step << 1u32)) & 0x0303_0303u32) | (((high[i] >> group) & 0x0101_0101u32) << 2u32)
                });
                Decoder::values(|i| scales[i / 16] * (Decoder::byte(&codes, i).cast::<f32>() - 4.0))
            }
            BlockFormat::Q2_K => {
                let (half, step) = (group >> 2u32, group & 3u32);
                let codes = block.words::<8>(half * 32 + 16).map(|w| (w >> (step << 1u32)) & 0x0303_0303u32);
                let (scale, minimum, both) = (block.half(80u32), block.half(82u32), block.word_of_half(group * 2));
                let parts = [both & 0xFFu32, both >> 8u32]
                    .map(|b| (scale * (b & 15u32).cast::<f32>(), minimum * (b >> 4u32).cast::<f32>()));
                Decoder::values(|i| parts[i / 16].0 * Decoder::byte(&codes, i).cast::<f32>() - parts[i / 16].1)
            }
            _ => {
                // IQ4_XS
                let codes = Decoder::nibbles(&block.words(group * 16 + 8));
                let low = (block.word(4u32) >> (group << 2u32)) & 15u32;
                let high = (block.word_of_half(2u32) >> (group << 1u32)) & 3u32;
                let scale = block.half(0u32) * ((low | (high << 4u32)).cast::<f32>() - 32.0);
                Decoder::values(|i| scale * Decoder::lookup(Decoder::IQ4, codes[i]))
            }
        }
    }
}
