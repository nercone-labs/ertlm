//! Goes through the operations of `ertlm-device` as the models use them, so that a device
//! that notes kernels sees every one they need.
//!
//! A kernel is another one for other element types, other sizes of heads, and other
//! numbers of tokens as far as they are divided differently. What is missing here is
//! compiled when it is first used, or interpreted where a system lets no program make
//! code.
//!
//! The shapes are those of the `config.json` of the models that ErtLM is made for. With a
//! new model look at every `#[constant]` of the kernels that it takes, and at the options
//! that its architecture passes: what differs from here is missing without a word.

use std::sync::Arc;

use ertlm_device::{
    Activation, AttentionShape, AttentionSource, BlockSelection, Compression, DeltaNetArguments, DeltaNetShape, Device,
    DeviceBuffer, DeviceError, ExpertGate, ExpertJob, ExpertRouting, ExpertShape, ExpertWeights, GateActivation,
    Gating, HeadLayout, HeadNorm, KVType, KeyGroups, KeyQuery, NgramShape, PagePool, PagedIndexer, PagedKV, PagedKeys,
    Rotation, Turn,
};
use ertlm_quant::GGMLType;

/// The operations on a device.
pub struct Rehearsal {
    device: Arc<Device>,
}

type Done = Result<(), DeviceError>;

impl Rehearsal {
    /// The element types of weights that published files are made of.
    pub const TYPES: [GGMLType; 20] = [
        GGMLType::F32,
        GGMLType::F16,
        GGMLType::BF16,
        GGMLType::Q8_0,
        GGMLType::Q4_0,
        GGMLType::Q4_1,
        GGMLType::Q2_K,
        GGMLType::Q3_K,
        GGMLType::Q4_K,
        GGMLType::Q5_K,
        GGMLType::Q6_K,
        GGMLType::IQ4_NL,
        GGMLType::IQ4_XS,
        // Those of the experts of large models at two bits or so, which processors compute.
        GGMLType::IQ1_S,
        GGMLType::IQ1_M,
        GGMLType::IQ2_XXS,
        GGMLType::IQ2_XS,
        GGMLType::IQ2_S,
        GGMLType::IQ3_XXS,
        GGMLType::IQ3_S,
    ];

    /// Numbers of tokens that are divided differently: a few one by one, then as many as
    /// fill more and more tiles.
    const TOKENS: [usize; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512, 2048];

    /// On a device, which may be one that only notes kernels.
    pub fn new(device: Arc<Device>) -> Rehearsal {
        Rehearsal { device }
    }

    /// Everything, with weights of these types.
    pub fn run(&self, types: &[GGMLType]) -> Done {
        self.operations()?;
        self.states()?;
        self.attentions()?;
        types.iter().try_for_each(|element_type| self.weights(*element_type))?;
        self.device.synchronize()
    }

    /// What works with weights of a type.
    fn weights(&self, element_type: GGMLType) -> Done {
        self.products(element_type)?;
        self.experts(element_type)
    }

    /// What needs no weights and keeps nothing.
    fn operations(&self) -> Done {
        self.elementwise()?;
        self.heads()?;
        self.streams()?;
        self.routing()
    }

    /// Recurrent layers, and rows that are compressed.
    fn states(&self) -> Done {
        self.delta_nets()?;
        self.ngrams()?;
        self.compressions()
    }

    /// Attention, and the choice of what it reads.
    fn attentions(&self) -> Done {
        self.attention()?;
        self.sparse_attention()?;
        self.compressed_attention()
    }

    /// Memory for `count` values. (Nobody computes with them.)
    fn values(&self, count: usize) -> Result<DeviceBuffer, DeviceError> {
        self.device.alloc(count.max(1) * 4)
    }

    fn products(&self, element_type: GGMLType) -> Done {
        // Matrices of few rows divide them otherwise, and plain floats may have any width.
        let mut shapes = vec![(1024usize, 1024usize), (64, 1024)];
        if element_type.layout().elements == 1 {
            shapes.push((4, 40));
        }
        if !self.device.is_processor() {
            // As many lanes of a graphics card take a row as it has room for.
            shapes.extend([256, 320, 512, 2048].map(|columns| (1024, columns)));
        }
        for (rows, columns) in shapes {
            let Some(row_bytes) = element_type.row_bytes(columns as u64) else { continue };
            let row_bytes = row_bytes as usize;
            let weights = self.device.alloc_exact(rows * row_bytes)?;
            for n in Rehearsal::TOKENS {
                let (x, mut out) = (self.values(n * columns)?, self.values(n * rows)?);
                self.device.matmul(element_type, &weights, rows, columns, row_bytes, &x, n, &mut out)?;
            }
        }
        Ok(())
    }

    fn experts(&self, element_type: GGMLType) -> Done {
        self.experts_of(element_type, 1024, 512)?;
        if self.device.is_processor() { Ok(()) } else { self.experts_of(element_type, 1024, 1024) }
    }

    fn experts_of(&self, element_type: GGMLType, hidden: usize, ff: usize) -> Done {
        let shape = ExpertShape { hidden, ff, gate_type: element_type, down_type: element_type };
        if !Device::takes_experts(shape) {
            return Ok(());
        }
        let bytes = |values: usize| element_type.row_bytes(values as u64).unwrap_or(0) as usize;
        let (gate, down) = (bytes(hidden) * ff, bytes(ff) * hidden);
        let memory = self.device.alloc_exact(2 * gate + down)?;
        let weights = ExpertWeights { gate: &memory, up: &memory, down: &memory, offsets: [0, gate, 2 * gate] };
        let gate = ExpertGate::SwiGLU { limit: None };
        // Each expert gets a small part of a prompt.
        for n in [1usize, 2, 3, 4, 8, 32, 64, 128, 256] {
            if self.device.is_processor() && n > 128 {
                continue;
            }
            let rows: Vec<usize> = (0..n).collect();
            let (x, mut out) = (self.values(n * hidden)?, self.values(n * hidden)?);
            let jobs = [ExpertJob { weights, rows: &rows, targets: &rows }];
            self.device.moe_experts(shape, &jobs, &x, n, gate, &mut out, n)?;
        }
        Ok(())
    }

    fn routing(&self) -> Done {
        let (n, width) = (8usize, 1024usize);
        let gate = self.values(n)?;
        // Qwen4 and Qwen3.8 Flash Next, whose shared experts have a gate; DeepSeek V4 Flash
        // and Pro, and V4.1.
        for (experts, top_k, gating, normalize_epsilon, gate) in [
            (256usize, 8usize, Gating::Softmax, None, Some(&gate)),
            (512, 10, Gating::Softmax, None, Some(&gate)),
            (256, 6, Gating::SqrtSoftplus, None, None),
            (384, 6, Gating::SqrtSoftplus, None, None),
            (384, 6, Gating::SqrtSoftplus, Some(1e-20), None),
        ] {
            let (logits, bias) = (self.values(n * experts)?, self.values(experts)?);
            let routing = ExpertRouting {
                experts,
                top_k,
                gating,
                normalize: true,
                normalize_epsilon,
                scale: 1.0,
                bias: (gating == Gating::SqrtSoftplus).then_some(&bias),
                bias_on_logits: false,
            };
            let routes = self.device.moe_route(&logits, n, &routing, Some(gate))?;
            self.device.expert_lists(&routes)?;
            // (The lists are made for tiles of the size that the prompt fills.)
            for n in [512usize, 1024, 2048, 4096] {
                let (logits, gates) = (self.values(n * experts)?, self.values(n)?);
                let routes = self.device.moe_route(&logits, n, &routing, Some(gate.map(|_| &gates)))?;
                self.device.expert_lists(&routes)?;
            }
        }
        let (k, mut out) = (8usize, self.values(n * width)?);
        let (slots, weights) = (self.values(n * (k + 2) * width)?, self.values(n * (k + 1))?);
        for [shared, extra] in [[true, true], [true, false], [false, true], [false, false]] {
            self.device.moe_combine(&slots, &weights, shared, extra, n, k, width, &mut out)?;
        }
        let on_host = vec![0.0f32; width];
        for shared in [true, false] {
            let weights = vec![0.0f32; n * (k + usize::from(shared))];
            for host in [vec![None; n * k], vec![Some(&on_host[..]); n * k]] {
                self.device.moe_combine_rows(&slots, &weights, &host, shared, n, k, width, &mut out)?;
            }
        }
        let rows = self.device.upload_rows(&[0, 1], n)?;
        let (x, mut out) = (self.values(n * width)?, self.values(n * width)?);
        self.device.gather_rows(&x, &rows, width, &mut out)?;
        self.device.scatter_rows(&x, &rows, width, &mut out)
    }

    fn elementwise(&self) -> Done {
        let (n, width) = (64usize, 1024usize);
        let (y, weight, scales) = (self.values(n * width)?, self.values(width)?, self.values(n)?);
        let (mut x, mut out) = (self.values(n * width)?, self.values(n * width)?);
        self.device.zeros(64)?;
        self.device.add(&mut x, &y, n * width)?;
        for f in [Activation::Identity, Activation::SiLU, Activation::Sigmoid, Activation::ClampedSquare] {
            self.device.activate(&mut x, n * width, 1.0, f)?;
        }
        self.device.scale_rows(&mut x, &scales, n, width)?;
        self.device.swiglu(&mut x, &y, n * width, None)?;
        self.device.copy_columns((&y, width, 0), (&mut x, width, 0), n, width / 2)?;
        for width in [8usize, 16, 32, 64, 128, 256, 512, 1024] {
            self.device.rms_norm(&y, &weight, 1e-6, n, width, 1, &mut out)?;
            self.device.layer_norm(&mut x, &weight, &weight, 1e-6, n, width)?;
        }
        let logits = self.values(2 * 248_320)?;
        for (rows, columns) in [(1usize, 248_320usize), (2, 248_320), (1, 200)] {
            self.device.greedy(&logits, columns, &mut vec![None; rows])?;
        }
        Ok(())
    }

    fn heads(&self) -> Done {
        let n = 4usize;
        for width in [32usize, 64, 128, 256, 512] {
            let heads = 4usize;
            let layout = HeadLayout { n, heads, row: heads * width, stride: width, offset: 0, width };
            let (mut x, weight, table) =
                (self.values(n * heads * width)?, self.values(width)?, self.values(width / 2)?);
            for interleaved in [false, true] {
                let rotation =
                    Rotation { inverse_frequencies: &table, pairs: width / 2, offset: 0, interleaved, magnitude: 1.0 };
                for turn in [None, Some(Turn { rotation, start: 0, step: 1, inverse: false })] {
                    for norm in [HeadNorm::None, HeadNorm::Plain(1e-6), HeadNorm::Weighted(&weight, 1e-6)] {
                        if turn.is_some() || !matches!(norm, HeadNorm::None) {
                            self.device.heads(&mut x, layout, norm, turn)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn streams(&self) -> Done {
        let (n, streams, width) = (4usize, 4usize, 1024usize);
        let size = n * streams * width;
        let (x, block, weights) = (self.values(size)?, self.values(n * width)?, self.values(n * streams)?);
        let (norm, comb) = (self.values(streams * width)?, self.values(n * streams * streams)?);
        let (mut out, mut residual) = (self.values(size)?, self.values(size)?);
        self.device.hyper_mix(&x, &x, n, streams, width, &mut out)?;
        self.device.hyper_combine(&mut residual, &block, &weights, n, streams, width)?;
        self.device.hyper_combine_norm(&mut residual, &block, &weights, n, streams, width, &norm, 1e-6, &mut out)?;
        self.device.stream_mix(&x, &weights, n, streams, width, &mut out)?;
        self.device.stream_post(&block, &x, &weights, &comb, n, streams, width, &mut out)?;
        Ok(())
    }

    fn delta_nets(&self) -> Done {
        // Qwen3.5 to 3.8 with 16, 32 or 48 heads, Qwen4 with Qwen3.8 Flash Next, and Mistral 5.
        for (gate, updates, decay_min, value_dim) in [
            (GateActivation::SiLU, 1usize, None, 128usize),
            (GateActivation::Sigmoid, 1, None, 128),
            (GateActivation::SiLUFirst, 3, Some(-10.0f32), 64),
        ] {
            for value_heads in [16usize, 32, 48] {
                let (key_heads, key_dim) = (if updates == 1 { 16usize } else { value_heads }, 128usize);
                let shape = DeltaNetShape {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    conv_kernel: 4,
                    updates,
                    decay_min,
                    eps: 1e-6,
                    gate,
                };
                let channels = shape.channels();
                let (conv, norm) = (self.values(4 * channels)?, self.values(shape.norm_values())?);
                let per_head = self.values(value_heads)?;
                let mut history = self.values(3 * channels)?;
                let states = value_heads * key_dim * value_dim;
                let mut state = self.values(states)?;
                for (n, keeps_first) in [(1usize, false), (2, false), (2, true), (31, false), (64, false)] {
                    let (qkv, z) = (self.values(n * channels)?, self.values(n * value_heads * value_dim)?);
                    let gates = self.values(n * value_heads * updates)?;
                    let mut out = self.values(n * value_heads * value_dim)?;
                    let (mut h, mut s) = (self.values(3 * channels)?, self.values(states)?);
                    let arguments = DeltaNetArguments {
                        n,
                        shape,
                        qkv: &qkv,
                        z: &z,
                        alpha: &gates,
                        beta: &gates,
                        conv: &conv,
                        a: &per_head,
                        dt_bias: &per_head,
                        norm: &norm,
                    };
                    let first = keeps_first.then_some((&mut h, &mut s));
                    self.device.delta_net(arguments, &mut history, &mut state, &mut out, first)?;
                }
            }
        }
        Ok(())
    }

    fn ngrams(&self) -> Done {
        let (n, streams, width) = (4usize, 4usize, 1024usize);
        let shape = NgramShape { streams, width, conv_kernel: 4, dilation: 1, eps: 1e-6 };
        let size = n * streams * width;
        let (key, value, norm) = (self.values(size)?, self.values(n * width)?, self.values(streams * width)?);
        let conv = self.values(4 * streams * width)?;
        let (mut history, mut hidden) = (self.values(3 * streams * width)?, self.values(size)?);
        self.device.ngram_mix(n, shape, &key, &value, [&norm; 3], &conv, &mut history, &mut hidden)?;
        self.device.add_gated(n, [streams, width], &key, &value, &norm, 1e-6, &mut hidden)
    }

    /// A cache that holds `length` rows.
    fn cache(&self, kv_type: KVType, width: usize, tied: bool, length: usize) -> Result<PagedKV, DeviceError> {
        let page = kv_type.page_bytes(width, tied).ok_or_else(|| DeviceError::Argument("page".into()))?;
        let mut cache = PagedKV::new(&PagePool::new(&self.device, page, 0)?, kv_type, width, tied)?;
        let rows = self.values(length * width)?;
        cache.append(&rows, &rows, length)?;
        Ok(cache)
    }

    /// Gated attention over every position (Qwen).
    fn attention(&self) -> Done {
        let length = 1024usize;
        // (The last is the model of the benchmarks.)
        let heads = [(8usize, 2usize, 256usize), (24, 4, 256), (16, 2, 256), (24, 2, 256), (8, 2, 128)];
        for kv_type in [KVType::Q8, KVType::F16] {
            for (heads, kv_heads, head_dim) in heads {
                let mut cache = self.cache(kv_type, kv_heads * head_dim, false, length)?;
                for n in [1usize, 2, 64] {
                    let queries = self.values(2 * n * heads * head_dim)?;
                    let mut out = self.values(n * heads * head_dim)?;
                    let shape = AttentionShape { n, start: length - n, heads, kv_heads, head_dim };
                    cache.attention(&queries, shape, None, &mut out)?;
                }
            }
        }
        Ok(())
    }

    /// Attention over chosen blocks of positions, and the choice: Qwen4, and Qwen3.8 Flash
    /// Next with 24 heads.
    fn sparse_attention(&self) -> Done {
        let (kv_heads, head_dim, choosers, dim, block, top) = (2usize, 256usize, 4usize, 128usize, 4usize, 512usize);
        let table = self.values(dim / 2)?;
        let rotation =
            Rotation { inverse_frequencies: &table, pairs: dim / 2, offset: 0, interleaved: false, magnitude: 1.0 };
        // In long contexts little is chosen, which goes other ways.
        for length in [4096usize, 16384] {
            let pool = PagePool::new(&self.device, PagedKeys::page_bytes(dim), 0)?;
            let mut indexer = PagedIndexer::new(&pool, dim, block)?;
            let (raw, norm) = (self.values(length * dim)?, self.values(dim)?);
            indexer.append(&raw, length, &norm, 1e-6, rotation)?;
            for (kv_type, heads) in [(KVType::Q8, 16usize), (KVType::Q8, 24), (KVType::F16, 16), (KVType::F16, 24)] {
                let mut cache = self.cache(kv_type, kv_heads * head_dim, false, length)?;
                for n in [1usize, 2, 64] {
                    let queries = self.values(n * choosers * dim)?;
                    let selection = indexer.select(&queries, n, choosers, top)?;
                    let queries = self.values(2 * n * heads * head_dim)?;
                    let mut out = self.values(n * heads * head_dim)?;
                    let shape = AttentionShape { n, start: length - n, heads, kv_heads, head_dim };
                    cache.attention(&queries, shape, Some(&selection), &mut out)?;
                }
            }
        }
        Ok(())
    }

    /// Rows compressed to one: DeepSeek V4, whose places in a block have a bias, and V4.1.
    fn compressions(&self) -> Done {
        for (ratio, overlaps, biased) in [(4usize, true, true), (128, false, true), (2, false, false)] {
            let dim = 512usize;
            let shape = Compression { ratio, dim, overlaps };
            let values = self.values(shape.rows(2) * shape.width())?;
            let bias = self.values(ratio * shape.width())?;
            let mut out = self.values(2 * dim)?;
            self.device.compress(shape, 2, &values, Some(&values), biased.then_some(&bias), &mut out)?;
        }
        Ok(())
    }

    /// Attention over a window, compressed rows and sinks together, and the choice of rows
    /// by keys: DeepSeek V4 with 64 heads that choose, and V4.1 with 32, some of which
    /// choose among groups of keys.
    fn compressed_attention(&self) -> Done {
        let (heads, head_dim, dim, per_row, start) = (64usize, 512usize, 128usize, 4usize, 8190usize);
        for n in [1usize, 2] {
            let count = (start + n) / per_row;
            let mut keys = PagedKeys::new(&PagePool::new(&self.device, PagedKeys::page_bytes(dim), 0)?, dim)?;
            keys.append(&self.values(count * dim)?, count)?;
            let mut window = self.cache(KVType::Q8, head_dim, true, start + n)?;
            let mut rows = self.cache(KVType::Q8, head_dim, true, count)?;
            let (sinks, attended) = (self.values(heads)?, self.values(n * heads * head_dim)?);
            let mut out = self.values(n * heads * head_dim)?;
            let shape = AttentionShape { n, start, heads, kv_heads: 1, head_dim };
            let mut attend = |selection: Option<&BlockSelection>| {
                let window =
                    AttentionSource { cache: &mut window, per_row: 1, window: 128, selection: None, tails: false };
                let rows = AttentionSource { cache: &mut rows, per_row, window: usize::MAX, selection, tails: false };
                self.device.attention(&attended, false, Some(&sinks), shape, &mut [window, rows], &mut out)
            };
            attend(None)?;
            for heads in [64usize, 32] {
                let (queries, weights) = (self.values(n * heads * dim)?, self.values(n * heads)?);
                let (queries, weights) = (&queries, Some(&weights));
                let query = KeyQuery { queries, weights, n, start, heads, per_key: per_row, rows: 1, top: 512 };
                attend(Some(&keys.select(&query, KeyGroups::None)?.0))?;
                let (chosen, groups) = keys.select(&query, KeyGroups::Choose { size: 8, top: 128 })?;
                attend(Some(&chosen))?;
                if let Some(groups) = groups {
                    attend(Some(&keys.select(&query, KeyGroups::Among { size: 8, groups: &groups })?.0))?;
                }
            }
        }
        Ok(())
    }
}
