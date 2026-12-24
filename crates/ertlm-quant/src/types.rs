use std::fmt;

/// A tensor element type of the ggml family, as GGUF files name them.
///
/// The numeric values are the type ids of the GGUF format and never change. Ids
/// that ggml has retired (4, 5, 31–33, 36–38) are not representable.
///
/// The variants keep ggml's spelling (`Q4_K`, `IQ2_XXS`) so that a name here
/// is the name in every GGUF tool and model card.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GGMLType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
}

/// The block layout of a [`GGMLType`]: how many elements one block holds and how
/// many bytes it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    pub elements: usize,
    pub bytes: usize,
}

impl GGMLType {
    /// Elements per super-block of the K-quants and i-quants (ggml's `QK_K`).
    pub const QK_K: usize = 256;

    /// Every type, in id order.
    pub const ALL: [GGMLType; 35] = [
        GGMLType::F32,
        GGMLType::F16,
        GGMLType::Q4_0,
        GGMLType::Q4_1,
        GGMLType::Q5_0,
        GGMLType::Q5_1,
        GGMLType::Q8_0,
        GGMLType::Q8_1,
        GGMLType::Q2_K,
        GGMLType::Q3_K,
        GGMLType::Q4_K,
        GGMLType::Q5_K,
        GGMLType::Q6_K,
        GGMLType::Q8_K,
        GGMLType::IQ2_XXS,
        GGMLType::IQ2_XS,
        GGMLType::IQ3_XXS,
        GGMLType::IQ1_S,
        GGMLType::IQ4_NL,
        GGMLType::IQ3_S,
        GGMLType::IQ2_S,
        GGMLType::IQ4_XS,
        GGMLType::I8,
        GGMLType::I16,
        GGMLType::I32,
        GGMLType::I64,
        GGMLType::F64,
        GGMLType::IQ1_M,
        GGMLType::BF16,
        GGMLType::TQ1_0,
        GGMLType::TQ2_0,
        GGMLType::MXFP4,
        GGMLType::NVFP4,
        GGMLType::Q1_0,
        GGMLType::Q2_0,
    ];

    /// The type with GGUF id `id`, or `None` for an id that is not (or no
    /// longer) a ggml type.
    pub fn from_id(id: u32) -> Option<GGMLType> {
        GGMLType::ALL.iter().copied().find(|t: &GGMLType| *t as u32 == id)
    }

    /// The type named `name` as ggml spells it (`"q4_K"`, `"iq2_xxs"`, `"bf16"`),
    /// compared without regard to case.
    pub fn from_name(name: &str) -> Option<GGMLType> {
        GGMLType::ALL.iter().copied().find(|t: &GGMLType| t.name().eq_ignore_ascii_case(name))
    }

    /// The GGUF type id.
    pub fn id(self) -> u32 {
        self as u32
    }

    /// The name ggml gives the type.
    pub fn name(self) -> &'static str {
        match self {
            GGMLType::F32 => "f32",
            GGMLType::F16 => "f16",
            GGMLType::Q4_0 => "q4_0",
            GGMLType::Q4_1 => "q4_1",
            GGMLType::Q5_0 => "q5_0",
            GGMLType::Q5_1 => "q5_1",
            GGMLType::Q8_0 => "q8_0",
            GGMLType::Q8_1 => "q8_1",
            GGMLType::Q2_K => "q2_K",
            GGMLType::Q3_K => "q3_K",
            GGMLType::Q4_K => "q4_K",
            GGMLType::Q5_K => "q5_K",
            GGMLType::Q6_K => "q6_K",
            GGMLType::Q8_K => "q8_K",
            GGMLType::IQ2_XXS => "iq2_xxs",
            GGMLType::IQ2_XS => "iq2_xs",
            GGMLType::IQ3_XXS => "iq3_xxs",
            GGMLType::IQ1_S => "iq1_s",
            GGMLType::IQ4_NL => "iq4_nl",
            GGMLType::IQ3_S => "iq3_s",
            GGMLType::IQ2_S => "iq2_s",
            GGMLType::IQ4_XS => "iq4_xs",
            GGMLType::I8 => "i8",
            GGMLType::I16 => "i16",
            GGMLType::I32 => "i32",
            GGMLType::I64 => "i64",
            GGMLType::F64 => "f64",
            GGMLType::IQ1_M => "iq1_m",
            GGMLType::BF16 => "bf16",
            GGMLType::TQ1_0 => "tq1_0",
            GGMLType::TQ2_0 => "tq2_0",
            GGMLType::MXFP4 => "mxfp4",
            GGMLType::NVFP4 => "nvfp4",
            GGMLType::Q1_0 => "q1_0",
            GGMLType::Q2_0 => "q2_0",
        }
    }

    /// The block layout, from ggml's `block_*` structures.
    pub fn layout(self) -> BlockLayout {
        let (elements, bytes): (usize, usize) = match self {
            GGMLType::F32 => (1, 4),
            GGMLType::F16 => (1, 2),
            GGMLType::BF16 => (1, 2),
            GGMLType::F64 => (1, 8),
            GGMLType::I8 => (1, 1),
            GGMLType::I16 => (1, 2),
            GGMLType::I32 => (1, 4),
            GGMLType::I64 => (1, 8),
            GGMLType::Q4_0 => (32, 2 + 16),
            GGMLType::Q4_1 => (32, 4 + 16),
            GGMLType::Q5_0 => (32, 2 + 4 + 16),
            GGMLType::Q5_1 => (32, 4 + 4 + 16),
            GGMLType::Q8_0 => (32, 2 + 32),
            GGMLType::Q8_1 => (32, 4 + 32),
            GGMLType::IQ4_NL => (32, 2 + 16),
            GGMLType::MXFP4 => (32, 1 + 16),
            GGMLType::NVFP4 => (64, 4 + 32),
            GGMLType::Q1_0 => (128, 2 + 16),
            GGMLType::Q2_0 => (64, 2 + 16),
            GGMLType::Q2_K => (256, 16 + 64 + 4),
            GGMLType::Q3_K => (256, 32 + 64 + 12 + 2),
            GGMLType::Q4_K => (256, 4 + 12 + 128),
            GGMLType::Q5_K => (256, 4 + 12 + 32 + 128),
            GGMLType::Q6_K => (256, 128 + 64 + 16 + 2),
            GGMLType::Q8_K => (256, 4 + 256 + 32),
            GGMLType::IQ2_XXS => (256, 2 + 64),
            GGMLType::IQ2_XS => (256, 2 + 64 + 8),
            GGMLType::IQ2_S => (256, 2 + 64 + 8 + 8),
            GGMLType::IQ3_XXS => (256, 2 + 96),
            GGMLType::IQ3_S => (256, 2 + 64 + 8 + 32 + 4),
            GGMLType::IQ1_S => (256, 2 + 32 + 16),
            GGMLType::IQ1_M => (256, 32 + 16 + 8),
            GGMLType::IQ4_XS => (256, 2 + 2 + 4 + 128),
            GGMLType::TQ1_0 => (256, 48 + 4 + 2),
            GGMLType::TQ2_0 => (256, 64 + 2),
        };
        BlockLayout { elements, bytes }
    }

    /// The bytes `elements` values take, or `None` if `elements` is not a whole
    /// number of blocks (or the size overflows).
    pub fn row_bytes(self, elements: u64) -> Option<u64> {
        let layout: BlockLayout = self.layout();
        if !elements.is_multiple_of(layout.elements as u64) {
            return None;
        }
        (elements / layout.elements as u64).checked_mul(layout.bytes as u64)
    }

    /// Bits per element, including the scales.
    pub fn bits_per_element(self) -> f64 {
        let layout: BlockLayout = self.layout();
        layout.bytes as f64 * 8.0 / layout.elements as f64
    }

    /// Whether the elements are integers (never weights to multiply).
    pub fn is_integer(self) -> bool {
        matches!(self, GGMLType::I8 | GGMLType::I16 | GGMLType::I32 | GGMLType::I64)
    }
}

impl fmt::Display for GGMLType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
