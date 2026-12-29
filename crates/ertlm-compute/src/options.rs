use std::path::PathBuf;

use ertlm_device::KVType;

/// How a [`Backend`](crate::Backend) places, stores and computes what a model needs.
#[derive(Clone, Debug)]
pub struct DeviceOptions {
    /// Bytes of GPU memory kept free for caches and work buffers when
    /// placing weights. `None` is [`DeviceOptions::DEFAULT_RESERVE`], or what
    /// an engine's passes need.
    pub reserve: Option<usize>,
    /// Store matrices of 16-bit floats (bf16, f16) as Q8_0 in GPU memory:
    /// roughly half the storage, with a shared quantization scale per block.
    /// Qwen4 residual-stream up-projections of rank <= 256 retain their source
    /// type. F32 and already quantized matrices also retain their source type.
    pub compact_weights: bool,
    /// Exempt each matrix up to this original size in bytes from compaction.
    /// Zero keeps the default memory budget. Applies to expert matrices too.
    pub keep_bytes: usize,
    /// Pin the routed experts' memory in the model file (page-locked RAM),
    /// so that the GPU copies them straight from it when they move into its
    /// memory or are computed there for a prompt: about 25 GB/s against the
    /// 15 GB/s of copying them through staging memory, and no CPU time.
    /// Pinned memory cannot be swapped or reclaimed while the model is
    /// loaded. `None` pins when what stays unpinned is at least 16 GiB and a
    /// quarter of the RAM (never on Apple's systems).
    pub pin_experts: Option<bool>,
    /// Tokens from which a product of a matrix left in RAM (no room on the
    /// GPU) is computed on the GPU, the matrix copied there for it; fewer
    /// are computed by the CPU, which reads the matrix from RAM faster than
    /// the bus copies it but computes far more slowly. The copies come
    /// from pinned memory under the same rule as the experts' (see
    /// `pin_experts`).
    pub copy_tokens: usize,
    /// Measure the time of every operation (each waits for the GPU before
    /// and after it, so the whole runs slower) and print a table to the
    /// standard error when the backend closes.
    pub profile: bool,
    /// How key/value caches store keys and values. Those whose widths Q8 cannot hold
    /// are F16 all the same.
    pub kv_type: KVType,
    /// Device memory that key/value cache pages leave free for work buffers:
    /// past it, pages go to pinned host memory, which the GPU reads across
    /// its bus (slower, but a long context does not run out of memory). A device that
    /// uses the host's memory has none beyond it, and this is half of [`ertlm_device::Device::margin`]
    /// at most there. (What the margin keeps free comes on top.)
    pub kv_floor: usize,
    /// Positions of key/value cache that routed experts leave device memory
    /// for (see [`crate::Backend::plan_kv_cache`]), at most half of the memory
    /// they could take: a long prompt reads its cache many times, from
    /// pinned host memory several times slower. Dense weights do not give
    /// way (each is read for every token). 0 leaves none; `None` is
    /// [`DeviceOptions::DEFAULT_KV_POSITIONS`], or an engine's context length.
    pub kv_positions: Option<usize>,
    /// Tokens of the longest pass (a prompt chunk). The reserve covers the
    /// temporaries of [`DeviceOptions::RESERVE_TOKENS`]; routed experts also leave
    /// the memory of the temporaries beyond that (within the same half of
    /// their room as the key/value cache). `None` is what the reserve
    /// covers, or an engine's longest pass.
    pub prefill_tokens: Option<usize>,
    /// The most bytes of the GPU's memory to take. `None` takes what is free.
    pub memory: Option<usize>,
    /// Threads of the processor (`None`: as many as it runs at once).
    pub threads: Option<usize>,
    /// Never round the inputs of the processor's products to eight bits, which it
    /// does for a few tokens because it is several times as fast.
    pub exact: bool,
    /// A directory for the kernels compiled for HIP, so that later runs need
    /// not compile them again. `None` writes nothing.
    pub cache: Option<PathBuf>,
    /// Read weights in the model file where the device uses the host's
    /// memory. Otherwise they are copied and moved as for a card with memory
    /// of its own, which is slower and needs the room twice, but runs the
    /// placement of cards on a machine that has none.
    pub in_place: bool,
    /// The most routed experts of one layer to hold on the device (`None`:
    /// as many as fit).
    pub expert_limit: Option<usize>,
}

impl DeviceOptions {
    /// Bytes of GPU memory kept free for caches and work buffers by default:
    /// what prompt passes of the default chunk (2048 tokens) need next to a
    /// model that fills the rest, with its prediction layer (measured with
    /// Qwen4 35B A3B on a 16 GB card: 2 GiB ran out of memory there).
    pub const DEFAULT_RESERVE: usize = 5 << 29;

    /// The same for a model without routed experts and passes of at most
    /// [`DeviceOptions::DENSE_PASS_TOKENS`]. Its weights are read whole for every
    /// token, so what the reserve keeps out of the device's memory costs
    /// most there.
    pub const DENSE_RESERVE: usize = 5 << 28;

    /// The longest pass [`DeviceOptions::DENSE_RESERVE`] covers: 1024 tokens
    /// and the tail merged into them.
    pub const DENSE_PASS_TOKENS: usize = 1024 + 128;

    /// Tokens from which a product of a matrix left in RAM is computed on
    /// the GPU by default (see [`DeviceOptions::copy_tokens`]): the CPU's
    /// products of one or a few tokens read the matrix at the RAM's speed,
    /// faster than the bus copies it; Qwen3.6 27B Q4_K_M (2.2 GB of it in
    /// RAM on a 16 GB card) read 2048-token prompts at 52.7 tok/s with
    /// every product of those matrices on the CPU, 199.5 with them copied.
    pub const DEFAULT_COPY_TOKENS: usize = 16;

    /// Tokens of the pass whose temporaries the default reserve was sized
    /// for (see [`DeviceOptions::prefill_tokens`]).
    pub const RESERVE_TOKENS: usize = 2048;

    /// Device memory key/value caches leave free by default: what the work
    /// buffers of a prompt pass need. Measured on Qwen4 35B A3B (16 GB card):
    /// passes of 4096 tokens ran at 64K and 256K contexts with this floor;
    /// adding their extra temporaries to it (640 MiB) put more of a 64K
    /// cache in host memory and slowed the prompt from 1274 to 913 tok/s.
    pub const DEFAULT_KV_FLOOR: usize = 3 << 29;

    /// Eight bits hold keys and values as well as sixteen do: with 1800 tokens of text the
    /// perplexity was 21.498 for 21.494 (Qwen3.5 0.8B), 8.109 for 8.116 (Qwen3.6
    /// 27B) and 5.971 for 5.983 (Qwen4 35B), the last of which differs as much
    /// between two ways to divide the prompt. They take half the memory, and answers
    /// after 25K tokens came at 8.5 instead of 7.1 tok/s (27B on a 16 GB card).
    pub const DEFAULT_KV_TYPE: KVType = KVType::Q8;

    /// Positions of key/value cache planned in device memory by default
    /// (the engine plans its context length instead).
    pub const DEFAULT_KV_POSITIONS: usize = 32768;
}

impl Default for DeviceOptions {
    fn default() -> DeviceOptions {
        DeviceOptions {
            reserve: None,
            compact_weights: true,
            keep_bytes: 0,
            pin_experts: None,
            copy_tokens: DeviceOptions::DEFAULT_COPY_TOKENS,
            profile: false,
            kv_type: DeviceOptions::DEFAULT_KV_TYPE,
            kv_floor: DeviceOptions::DEFAULT_KV_FLOOR,
            kv_positions: None,
            prefill_tokens: None,
            memory: None,
            threads: None,
            exact: false,
            cache: None,
            in_place: true,
            expert_limit: None,
        }
    }
}
