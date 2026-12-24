#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

struct Shape {
    uint32_t rows, columns, tokens, row_bytes;
    uint64_t weights_at, output_at;
};

// One product of a batch. Once the batch has run, its `rows * tokens` values
// are copied to `output`; null leaves them on the GPU (the fused SwiGLU's
// gate and up).
struct MetalProduct {
    void *weights;
    float *output;
    uint32_t type;
    Shape shape;
};

// One more than the largest ggml type id.
static const uint32_t TYPES = 40;
static const uint32_t Q8_0 = 8;
static const uint32_t Q6_K = 14;

enum Mode {
    Token, Vector, Single, Pair, Four, Tile, Half, Wide, WideHalf, LongFull, LongHalf,
    ShortHalf, MiddleFull, DeepFull, DeepHalf, Modes
};

struct MetalContext {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    bool tensors;
    id<MTLComputePipelineState> pipelines[Modes][TYPES];
    id<MTLComputePipelineState> swiglu, narrow;
    // A pipeline that could not be made is not tried again at every call.
    bool refused[Modes][TYPES];
    bool swiglu_refused, narrow_refused, delta_refused;
    bool attention_refused, block_refused;
    id<MTLComputePipelineState> delta[4], block[2], attention[2];
    id<MTLBuffer> kv;
    id<MTLBuffer> parameters[3];
    id<MTLBuffer> input, output, intermediate, overflow, narrowed;
};

static int fail(char *error, size_t length, NSError *detail, const char *fallback) {
    std::snprintf(error, length, "%s", detail.localizedDescription.UTF8String ?: fallback);
    return 1;
}

// No exception may leave an entry point: its caller is not Objective-C, and
// an exception that unwinds into it ends the process.
static int raised(char *error, size_t length, NSException *exception) {
    std::snprintf(error, length, "Metal raised %s: %s", exception.name.UTF8String ?: "an exception",
                  exception.reason.UTF8String ?: "no reason given");
    return 1;
}

// The kernels are written in Metal Shading Language 3.0 (macOS 13).
static MetalContext *open_device(
    id<MTLDevice> device, const char *shader, size_t bytes, bool tensors_allowed, char *error, size_t length
) API_AVAILABLE(macos(13.0)) {
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) {
        fail(error, length, nil, "unable to create a Metal command queue");
        return nullptr;
    }
    NSString *source = [[NSString alloc] initWithBytes:shader length:bytes encoding:NSUTF8StringEncoding];
    if (!source) {
        fail(error, length, nil, "the Metal kernels are not UTF-8 text");
        return nullptr;
    }
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_0;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *detail = nil;
    bool tensors = false;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        tensors = tensors_allowed && [device supportsFamily:MTLGPUFamilyApple10];
        if (tensors) options.languageVersion = MTLLanguageVersion4_0;
    }
#else
    (void)tensors_allowed;
#endif
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&detail];
    if (tensors && !library) {
        std::fprintf(stderr, "Metal 4 shader: %s\n", detail.localizedDescription.UTF8String);
        tensors = false;
        options.languageVersion = MTLLanguageVersion3_0;
        library = [device newLibraryWithSource:source options:options error:&detail];
    }
    if (!library) {
        fail(error, length, detail, "unable to compile Metal kernels");
        return nullptr;
    }
    MetalContext *context = new (std::nothrow) MetalContext{};
    if (!context) {
        fail(error, length, nil, "unable to allocate a Metal context");
        return nullptr;
    }
    context->device = device;
    context->queue = queue;
    context->library = library;
    context->tensors = tensors;
    return context;
}

extern "C" MetalContext *ertlm_metal_open(
    const char *shader, size_t bytes, int tensors_allowed, char *error, size_t length
) {
    @autoreleasepool {
        @try {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device || !device.hasUnifiedMemory || ![device supportsFamily:MTLGPUFamilyApple7]) {
                fail(error, length, nil, "Metal requires an Apple Silicon GPU");
                return nullptr;
            }
            if (@available(macOS 13.0, *)) {
                return open_device(device, shader, bytes, tensors_allowed != 0, error, length);
            }
            fail(error, length, nil, "Metal requires macOS 13 or later");
            return nullptr;
        } @catch (NSException *exception) {
            raised(error, length, exception);
            return nullptr;
        }
    }
}

extern "C" void ertlm_metal_close(MetalContext *context) {
    @autoreleasepool {
        @try {
            delete context;
        } @catch (NSException *exception) {
        }
    }
}

extern "C" size_t ertlm_metal_working_set(const MetalContext *context) {
    @try {
        return context->device.recommendedMaxWorkingSetSize;
    } @catch (NSException *exception) {
        return 0;
    }
}

// Whether products of 16 tokens and more run the Metal 4 tensor kernels.
extern "C" int ertlm_metal_tensors(const MetalContext *context) {
    return context->tensors ? 1 : 0;
}

extern "C" void *ertlm_metal_map(MetalContext *context, const void *pages, size_t length) {
    @autoreleasepool {
        @try {
            if (length > context->device.maxBufferLength) return nullptr;
            id<MTLBuffer> buffer = [context->device newBufferWithBytesNoCopy:const_cast<void *>(pages)
                length:length options:MTLResourceStorageModeShared deallocator:nil];
            return (__bridge_retained void *)buffer;
        } @catch (NSException *exception) {
            return nullptr;
        }
    }
}

// The hint owns the same immutable mapping as the registered buffer.
// Never extend its lifetime past unmap or depend on residency for correctness.
extern "C" void *ertlm_metal_residency(void *buffer) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            @try {
                id<MTLBuffer> allocation = (__bridge id<MTLBuffer>)buffer;
                MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
                desc.initialCapacity = 1;
                id<MTLResidencySet> set = [allocation.device newResidencySetWithDescriptor:desc error:nullptr];
                [set addAllocation:allocation];
                [set commit];
                [set requestResidency];
                return (__bridge_retained void *)set;
            } @catch (NSException *exception) {
            }
        }
    }
#endif
    return nullptr;
}

extern "C" void ertlm_metal_refresh(void *residency) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            @try {
                [(__bridge id<MTLResidencySet>)residency requestResidency];
            } @catch (NSException *exception) {
            }
        }
    }
#endif
}

extern "C" void ertlm_metal_unmap(void *buffer, void *residency) {
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            @try {
                id<MTLResidencySet> set = (__bridge_transfer id<MTLResidencySet>)residency;
                [set endResidency];
            } @catch (NSException *exception) {
            }
        }
#endif
        @try {
            CFBridgingRelease(buffer);
        } @catch (NSException *exception) {
        }
    }
}

static bool reserve(MetalContext *context, id<MTLBuffer> __strong &buffer, size_t bytes, size_t cap = SIZE_MAX) {
    if (buffer.length >= bytes) return true;
    const size_t limit = std::min<size_t>(context->device.maxBufferLength, cap);
    if (bytes > limit) return false;
    size_t target = std::max(bytes, std::min(limit, buffer.length * 2));
    id<MTLBuffer> grown = [context->device newBufferWithLength:target options:MTLResourceStorageModeShared];
    // (What was there stays usable when no larger one can be had.)
    if (!grown) return false;
    buffer = grown;
    return true;
}

static id<MTLComputePipelineState> pipeline(
    MetalContext *context, NSString *name, char *error, size_t error_length
) {
    id<MTLFunction> function = [context->library newFunctionWithName:name];
    NSError *detail = nil;
    id<MTLComputePipelineState> state = function
        ? [context->device newComputePipelineStateWithFunction:function error:&detail] : nil;
    if (!state || state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < 128) {
        fail(error, error_length, detail, "unable to create a Metal compute pipeline");
        return nil;
    }
    return state;
}

// Whether `values` values at `at` lie within `limit` values.
static bool within(uint64_t at, uint64_t values, uint64_t limit) {
    return at <= limit && values <= limit - at;
}

static bool packed_type(uint32_t type) {
    return type == Q8_0 || type == 12 || type == 13 || type == Q6_K;
}

static id<MTLComputePipelineState> product_pipeline(
    MetalContext *context, Mode mode, uint32_t type, char *error, size_t error_length
) {
    id<MTLComputePipelineState> __strong &state = context->pipelines[mode][type];
    if (state) return state;
    if (context->refused[mode][type]) {
        fail(error, error_length, nil, "a Metal compute pipeline could not be created earlier");
        return nil;
    }
    static const char *const kernels[Modes] = {
        "token_product", "vector_product", "packed_single", "packed_pair", "packed_four",
        "tile_product", "tensor_half", "wide_product", "wide_half", "long_full", "long_half",
        "short_half", "middle_full", "deep_full", "deep_half"
    };
    const char *kernel = mode == Tile && context->tensors ? "tensor_product" : kernels[mode];
    state = pipeline(context, [NSString stringWithFormat:@"%s_%u", kernel, type], error, error_length);
    if (!state) context->refused[mode][type] = true;
    return state;
}

// The strides within each tile must fit MPP's signed int offsets.
static bool wide_tile(const MetalProduct &job) {
    const Shape &s = job.shape;
    return packed_type(job.type) && s.tokens >= 16 && s.rows % 32 == 0 && s.columns % 64 == 0
           && s.rows <= INT32_MAX / 128 && s.columns <= INT32_MAX / 128 && s.output_at % 4 == 0;
}

static void narrow_input(MetalContext *context, id<MTLComputeCommandEncoder> encoder,
                         id<MTLBuffer> source, size_t values) {
    [encoder setComputePipelineState:context->narrow];
    [encoder setBuffer:source offset:0 atIndex:1];
    [encoder setBuffer:context->narrowed offset:0 atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(values / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static bool encode_product(
    MetalContext *context, id<MTLComputeCommandEncoder> encoder, const MetalProduct &job, bool half_tiles,
    id<MTLBuffer> input, bool narrowed, char *error, size_t error_length
) {
    Shape s = job.shape;
    const bool mixed = half_tiles && packed_type(job.type) && s.tokens >= 16;
    [encoder setBuffer:(__bridge id<MTLBuffer>)job.weights offset:0 atIndex:0];
    uint32_t bulk = 0;
    if (context->tensors && wide_tile(job) && (!mixed || narrowed)) {
        // Keep tile dimensions in sync with WIDE in ertlm_metal.metal.
        // A driver may refuse any of the specializations independently.
        auto launch = [&](Mode mode, uint32_t tokens, uint32_t depth, uint32_t rows,
                          uint32_t groups, uint32_t count) {
            if (!count || s.columns % depth || context->refused[mode][job.type]) return false;
            auto state = product_pipeline(context, mode, job.type, error, error_length);
            if (!state) return false;
            const MTLSize grid = MTLSizeMake((size_t(count) + tokens - 1) / tokens, s.rows / rows, 1);
            const size_t offset = size_t(bulk) * s.columns * (mixed ? sizeof(uint16_t) : sizeof(float));
            [encoder setBuffer:mixed ? context->narrowed : input offset:offset atIndex:1];
            [encoder setComputePipelineState:state];
            Shape tile = s;
            tile.tokens = count;
            [encoder setBytes:&tile length:sizeof(tile) atIndex:3];
            [encoder dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(groups * 32, 1, 1)];
            bulk += count;
            s.tokens -= count;
            s.output_at += size_t(count) * s.rows;
            return s.tokens == 0;
        };
        // Give Q8_0 more independent groups at small batch sizes.
        // A final group of 32 or fewer f32 tokens is cheaper on Tile.
        const uint32_t rem = s.tokens % 64;
        if (job.type == Q8_0 && s.tokens <= 192 && (mixed || !rem || rem > 32)
            && launch(mixed ? DeepHalf : DeepFull, 64, 256, 16, 2, s.tokens)) return true;
        // Finish a mostly full group in the same dispatch. f32
        // needs a higher threshold because each tile costs more.
        const uint32_t tail = s.tokens % 128;
        const uint32_t count = tail > (mixed ? 64u : 96u) ? s.tokens : s.tokens - tail;
        const uint32_t groups = mixed && (job.type == Q8_0 || job.type == Q6_K) ? 2 : 4;
        if (launch(mixed ? LongHalf : LongFull, 128, 128, 32, groups, count)) return true;
        if (mixed) {
            if (s.tokens <= 32 && launch(ShortHalf, 32, 128, 16, 1, s.tokens)) return true;
            if (launch(WideHalf, 64, 64, 32, 4, s.tokens)) return true;
        } else {
            const uint32_t total = rem > 32 ? s.tokens : s.tokens - rem;
            if (launch(MiddleFull, 64, 128, 32, 4, total)) return true;
            if (s.tokens > 32 && launch(Wide, 64, 64, 32, 2, total)) return true;
        }
    }
    // A tail uses the same precision as the rest of the prompt, including
    // tails shorter than the normal threshold for a tiled product.
    const Mode mode = mixed ? Half : bulk || s.tokens >= 16 ? Tile : s.tokens == 1 ? Token : Vector;
    // Two K-quant rows or one Q8_0 row per SIMD group. If an older
    // driver refuses a specialization, retain the generic product.
    const Mode narrow = s.tokens == 1 ? Single : s.tokens == 2 ? Pair : Four;
    auto state = mode < Tile && packed_type(job.type)
        ? product_pipeline(context, narrow, job.type, error, error_length) : nil;
    const bool packed = state != nil;
    if (!packed) state = product_pipeline(context, mode, job.type, error, error_length);
    if (!state) return false;
    const uint32_t rows = mode >= Tile ? 32 : packed && job.type != Q8_0 ? 8 : 4;
    const uint32_t tokens = mode >= Tile ? 32 : 4;
    [encoder setBuffer:input offset:size_t(bulk) * s.columns * sizeof(float) atIndex:1];
    [encoder setComputePipelineState:state];
    [encoder setBytes:&s length:sizeof(s) atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake((size_t(s.rows) + rows - 1) / rows,
                                                (size_t(s.tokens) + tokens - 1) / tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(mixed ? 64 : 128, 1, 1)];
    return true;
}

// Shapes here have four convolution taps and 128-wide heads. Only
// f32 scratch and inputs are visible to the recurrence.
struct DeltaShape {
    uint32_t n, key_heads, value_heads;
    float eps;
    uint32_t sigmoid_gate;
};

struct DeltaLayer {
    DeltaShape shape;
    const float *conv, *a, *bias, *norm;
    float *history, *state;
    const float *input_norm, *post_norm;
};

struct AttentionShape {
    uint32_t n, start, heads, kv_heads;
    float eps;
};

struct Page {
    const uint16_t *keys, *values;
    size_t count;
};

struct AttentionLayer {
    AttentionShape shape;
    const float *query_norm, *key_norm, *coefficients, *input_norm, *post_norm;
    const Page *pages;
    size_t count;
    uint16_t *appended;
};

struct MixerLayout {
    size_t layer = 0, layers = 1;
    // The last three raw projections are the next convolution history.
    // Shift each later layer's raw QKV left by exactly those three rows.
    // The remaining histories then flank the reusable range on both sides.
    size_t history_at() const { return (layers - layer - 1) * history; }
    MetalProduct shifted(MetalProduct job, size_t i) const {
        if (i < mixer && layers > 1) {
            job.shape.output_at += i ? (layers - 1) * history : history_at();
        }
        return job;
    }

    size_t mixer, tokens, keys_at, kv_size, kv_before, kv_append;
    float eps;
    size_t channels, inner, state, history, gate, ab, intermediate, parameters, scratch, values;
    size_t norm, width, residual;
    bool block;

    bool plan(const AttentionLayer &a, const MetalProduct *jobs, size_t count, size_t swiglu) {
        const auto &s = a.shape;
        tokens = s.n;
        eps = s.eps;
        mixer = 3;
        block = true;
        if (!tokens || !s.heads || !s.kv_heads || s.heads % s.kv_heads || count != 7 ||
            !swiglu || swiglu > UINT32_MAX / 2 || !a.input_norm || !a.post_norm || !a.coefficients ||
            !a.query_norm || !a.key_norm || !a.appended || (a.count && !a.pages)) return false;
        const size_t end = size_t(s.start) + tokens;
        const size_t q = size_t(s.heads) * 256, k = size_t(s.kv_heads) * 256;
        if (end > INT_MAX - 127 || q > INT_MAX / 2 || ((tokens + 15) / 16 * 16) * 2 * q > INT_MAX) return false;
        width = jobs[0].shape.columns;
        if (!width || width % 4 || tokens * width > UINT32_MAX) return false;
        keys_at = ((tokens + 15) / 16 * 16) * 2 * q;
        kv_size = ((end + 127) / 128 * 128) * k;
        kv_before = size_t(s.start) * k;
        kv_append = tokens * k;
        if (kv_size > (64u << 20) / (2 * sizeof(uint16_t))) return false;
        values = tokens * q;
        intermediate = keys_at + 2 * kv_append;
        residual = 512 + 64 * tokens + 2 * width;
        parameters = residual + width * tokens;
        scratch = 2 * swiglu;
        if (parameters > UINT32_MAX || intermediate > UINT32_MAX) return false;
        const size_t ff = jobs[4].shape.rows;
        if (ff * tokens != swiglu) return false;
        const size_t offsets[] = {0, keys_at, keys_at + kv_append, 0, 0, swiglu, 0};
        const size_t rows[] = {2 * q, k, k, width, ff, ff, width};
        const size_t columns[] = {width, width, width, q, width, width, ff};
        for (size_t i = 0; i < count; ++i) {
            const Shape &p = jobs[i].shape;
            if (p.tokens != tokens || p.output_at != offsets[i] || p.rows != rows[i] || p.columns != columns[i]
                || (i + 1 != count && jobs[i].output)) return false;
        }
        return true;
    }

    bool plan(const DeltaLayer &layer, const MetalProduct *jobs, size_t count, size_t swiglu) {
        const auto &s = layer.shape;
        const size_t n = s.n, hk = s.key_heads, hv = s.value_heads;
        mixer = 4;
        tokens = n;
        eps = s.eps;
        block = swiglu != 0;
        if (count != (block ? 8 : 5) || !n || !hk || !hv || hv % hk || hv > UINT32_MAX / (128 * 128))
            return false;
        channels = (2 * hk + hv) * 128;
        inner = hv * 128;
        state = hv * 128 * 128;
        history = channels * 3;
        gate = history + n * channels;
        values = n * inner;
        ab = gate + values;
        intermediate = ab + 2 * n * hv;
        // The gate reads float4, even with an odd number of heads.
        norm = (state + 4 * channels + 2 * hv + 3) & ~size_t(3);
        parameters = norm + 128;
        scratch = n * channels + 2 * n * hv;
        width = jobs[0].shape.columns;
        if (block) {
            if (!layer.input_norm || !layer.post_norm || !width || width % 4 || width * n > UINT32_MAX
                || swiglu > UINT32_MAX / 2 || jobs[4].shape.rows != width
                || jobs[5].shape.rows * n != swiglu || jobs[6].shape.rows * n != swiglu
                || jobs[5].shape.columns != width || jobs[6].shape.columns != width
                || jobs[7].shape.columns != jobs[5].shape.rows || jobs[7].shape.rows != width) return false;
            residual = parameters + 2 * width;
            parameters = residual + n * width;
            scratch = std::max(scratch, 2 * swiglu);
        }
        if (intermediate > UINT32_MAX || parameters > UINT32_MAX || jobs[4].shape.columns != inner) return false;
        const size_t offsets[] = { history, gate, ab, ab + n * hv, 0, 0, swiglu, 0 };
        const size_t rows[] = { channels, inner, hv, hv };
        for (size_t i = 0; i < count; ++i) {
            const Shape &p = jobs[i].shape;
            if (p.tokens != n || p.output_at != offsets[i]
                || (i < 4 && (p.rows != rows[i] || p.columns != width))
                || (i + 1 != count && jobs[i].output)) return false;
        }
        return true;
    }
};

// Upload only the visible prefix of a possibly shared page. The GPU
// always writes new rows into scratch, including during a precision retry.
static bool stage_attention(MetalContext *c, const AttentionLayer &a, const MixerLayout &d,
                            char *error, size_t length) {
    if (!c->tensors || c->attention_refused || !reserve(c, c->parameters[d.layer], d.parameters * sizeof(float))
        || !reserve(c, c->overflow, sizeof(uint32_t))
        || !reserve(c, c->kv, 2 * d.kv_size * sizeof(uint16_t))) {
        fail(error, length, nil, "Metal attention unavailable");
        return false;
    }
    NSString *const kernels[] = { @"attention_prepare", @"attention_prefill" };
    for (size_t i = 0; i < 2; ++i) {
        if (!c->attention[i]) c->attention[i] = pipeline(c, kernels[i], error, length);
        if (!c->attention[i]) {
            c->attention_refused = true;
            return false;
        }
    }
    auto params = static_cast<float *>(c->parameters[d.layer].contents);
    std::memcpy(params, a.query_norm, 256 * sizeof(float));
    std::memcpy(params + 256, a.key_norm, 256 * sizeof(float));
    std::memcpy(params + 512, a.coefficients, 64 * d.tokens * sizeof(float));
    auto kv = static_cast<uint16_t *>(c->kv.contents);
    size_t used = 0;
    for (size_t i = 0; i < a.count; ++i) {
        const auto &p = a.pages[i];
        if (!p.keys || !p.values || p.count > d.kv_before - used) {
            fail(error, length, nil, "invalid Metal KV page");
            return false;
        }
        std::memcpy(kv + used, p.keys, p.count * sizeof(uint16_t));
        std::memcpy(kv + d.kv_size + used, p.values, p.count * sizeof(uint16_t));
        used += p.count;
    }
    if (used != d.kv_before) {
        fail(error, length, nil, "incomplete Metal KV prefix");
        return false;
    }
    // A masked value still participates in the matrix product. Never
    // multiply a zero probability by an uninitialized or stale NaN.
    const size_t end = used + d.kv_append;
    std::fill(kv + end, kv + d.kv_size, uint16_t(0));
    std::fill(kv + d.kv_size + end, kv + 2 * d.kv_size, uint16_t(0));
    auto q = static_cast<float *>(c->intermediate.contents);
    std::fill(q + 2 * d.values, q + d.keys_at, 0.0f);
    return true;
}

static void encode_attention(MetalContext *c, id<MTLComputeCommandEncoder> enc,
                             const AttentionShape &s, const MixerLayout &d) {
    [enc setComputePipelineState:c->attention[0]];
    [enc setBuffer:c->intermediate offset:0 atIndex:0];
    [enc setBuffer:c->parameters[d.layer] offset:0 atIndex:1];
    [enc setBuffer:c->kv offset:0 atIndex:2];
    [enc setBuffer:c->kv offset:d.kv_size * sizeof(uint16_t) atIndex:3];
    [enc setBytes:&s length:sizeof(s) atIndex:4];
    [enc setBuffer:c->overflow offset:0 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(d.tokens * (s.heads + s.kv_heads) * 32, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:c->attention[1]];
    [enc setBuffer:c->kv offset:0 atIndex:1];
    [enc setBuffer:c->kv offset:d.kv_size * sizeof(uint16_t) atIndex:2];
    [enc setBuffer:c->input offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((d.tokens + 15) / 16, s.heads, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Both mixers share the input and post-mixer norms and residual adds.
static bool stage_block(MetalContext *c, const float *input_norm, const float *post_norm,
                        const MixerLayout &d, char *error, size_t length) {
    if (c->block_refused) {
        fail(error, length, nil, "Metal block unavailable");
        return false;
    }
    NSString *const kernels[] = { @"delta_norm", @"delta_add" };
    for (size_t i = 0; i < 2; ++i) {
        if (!c->block[i]) c->block[i] = pipeline(c, kernels[i], error, length);
        if (!c->block[i]) {
            c->block_refused = true;
            return false;
        }
    }
    auto dst = static_cast<float *>(c->parameters[d.layer].contents) + d.residual - 2 * d.width;
    std::memcpy(dst, input_norm, d.width * sizeof(float));
    std::memcpy(dst + d.width, post_norm, d.width * sizeof(float));
    return true;
}

static bool stage_delta(MetalContext *c, const DeltaLayer &layer, const MixerLayout &d,
                        char *error, size_t length) {
    const size_t limit = d.layer ? 32u << 20 : SIZE_MAX;
    if (c->delta_refused || !reserve(c, c->parameters[d.layer], d.parameters * sizeof(float), limit)) {
        fail(error, length, nil, "Metal Gated DeltaNet unavailable");
        return false;
    }
    NSString *const kernels[] = { @"delta_prepare", @"delta_factors", @"delta_head", @"delta_gate" };
    for (size_t i = 0; i < 4; ++i) {
        if (!c->delta[i]) c->delta[i] = pipeline(c, kernels[i], error, length);
        if (!c->delta[i]) {
            c->delta_refused = true;
            return false;
        }
    }
    auto dst = static_cast<float *>(c->parameters[d.layer].contents);
    const size_t heads = layer.shape.value_heads;
    std::memcpy(dst, layer.state, d.state * sizeof(float));
    dst += d.state;
    std::memcpy(dst, layer.conv, 4 * d.channels * sizeof(float));
    dst += 4 * d.channels;
    std::memcpy(dst, layer.a, heads * sizeof(float));
    std::memcpy(dst + heads, layer.bias, heads * sizeof(float));
    auto norm = static_cast<float *>(c->parameters[d.layer].contents) + d.norm;
    std::memcpy(norm, layer.norm, 128 * sizeof(float));
    std::memcpy(static_cast<float *>(c->intermediate.contents) + d.history_at(), layer.history,
                d.history * sizeof(float));
    return true;
}

// The previous products no longer need the original input, so reuse it
// for the normalized output of the recurrence. The output buffer is
// temporary storage for the prepared QKV and per-token factors.
static void encode_delta(MetalContext *c, id<MTLComputeCommandEncoder> enc,
                         const DeltaShape &s, const MixerLayout &d) {
    const size_t qkv = size_t(s.n) * d.channels;
    const size_t rates = d.state + 4 * d.channels;
    [enc setComputePipelineState:c->delta[0]];
    [enc setBuffer:c->intermediate offset:d.history_at() * sizeof(float) atIndex:0];
    [enc setBuffer:c->parameters[d.layer] offset:d.state * sizeof(float) atIndex:1];
    [enc setBuffer:c->output offset:0 atIndex:2];
    [enc setBytes:&s length:sizeof(s) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(qkv / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:c->delta[1]];
    [enc setBuffer:c->intermediate offset:d.ab * sizeof(float) atIndex:0];
    [enc setBuffer:c->parameters[d.layer] offset:rates * sizeof(float) atIndex:1];
    [enc setBuffer:c->output offset:qkv * sizeof(float) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(size_t(s.n) * s.value_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:c->delta[2]];
    [enc setBuffer:c->output offset:0 atIndex:0];
    [enc setBuffer:c->output offset:qkv * sizeof(float) atIndex:1];
    [enc setBuffer:c->parameters[d.layer] offset:0 atIndex:2];
    [enc setBuffer:c->input offset:0 atIndex:3];
    [enc setBytes:&s length:sizeof(s) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(size_t(s.value_heads) * 512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:c->delta[3]];
    [enc setBuffer:c->intermediate offset:d.gate * sizeof(float) atIndex:0];
    [enc setBuffer:c->parameters[d.layer] offset:d.norm * sizeof(float) atIndex:1];
    [enc setBuffer:c->input offset:0 atIndex:2];
    [enc setBytes:&s length:sizeof(s) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(d.values / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


// In a full block the two norms share the same residual span. The
// first produces the input to the mixer. The second adds the mixer's
// output to the residual before normalizing it for the feed-forward net.
static void encode_norm(MetalContext *c, id<MTLComputeCommandEncoder> enc,
                        const MixerLayout &d, bool add) {
    struct { uint32_t width; float eps; uint32_t add; } shape = {uint32_t(d.width), d.eps, uint32_t(add)};
    const size_t weight = d.residual - (add ? d.width : 2 * d.width);
    [enc setComputePipelineState:c->block[0]];
    [enc setBuffer:c->parameters[d.layer] offset:d.residual * sizeof(float) atIndex:0];
    [enc setBuffer:c->parameters[d.layer] offset:weight * sizeof(float) atIndex:1];
    [enc setBuffer:c->output offset:0 atIndex:2];
    [enc setBytes:&shape length:sizeof(shape) atIndex:3];
    [enc setBuffer:c->input offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(d.tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void encode_residual(MetalContext *c, id<MTLComputeCommandEncoder> enc,
                            const MixerLayout &d) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:c->block[1]];
    [enc setBuffer:c->parameters[d.layer] offset:d.residual * sizeof(float) atIndex:0];
    [enc setBuffer:c->input offset:0 atIndex:1];
    if (d.layer + 1 < d.layers) {
        [enc setBuffer:c->parameters[d.layer + 1] offset:d.residual * sizeof(float) atIndex:2];
    } else {
        [enc setBuffer:c->output offset:0 atIndex:2];
    }
    [enc dispatchThreads:MTLSizeMake(size_t(d.tokens) * d.width / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


// Run `jobs` over the `input_bytes` of `input` in one command buffer, and
// wait for it. Their results take `output_bytes` together, each at its
// `output_at`. With `swiglu_values`, the three jobs are a gate and an up
// projection of that many values each, kept on the GPU, and the down
// projection of their SwiGLU. With a DeltaLayer, the four input
// projections stay on the GPU through the recurrence and final projection.
// An AttentionLayer uses three projections before attention. Either
// mixer can share its command buffer with a complete residual block.
extern "C" int ertlm_metal_run(
    MetalContext *context, const float *input, size_t input_bytes, size_t output_bytes,
    const MetalProduct *products, size_t count, size_t swiglu_values, float swiglu_limit,
    const DeltaLayer *deltas, const AttentionLayer *attention, size_t layers, int allow_half,
    char *error, size_t error_length
) {
    @autoreleasepool {
        // The encoder while commands are written to it: Metal ends the
        // process when one is let go of without `endEncoding`, which an
        // exception between the two would otherwise do.
        id<MTLComputeCommandEncoder> encoding = nil;
        @try {
            if (!layers || layers > 3 || (layers > 1 && (!deltas || !swiglu_values || count != 8))) {
                return fail(error, error_length, nil, "invalid Metal layer count");
            }
            const auto *delta = deltas;
            const auto *jobs = products;
            const bool has_mixer = delta || attention;
            const bool fused = swiglu_values != 0 || has_mixer;
            if (swiglu_values && ((!has_mixer && count != 3) || swiglu_values > SIZE_MAX / (2 * sizeof(float)))) {
                return fail(error, error_length, nil, "invalid Metal SwiGLU batch");
            }
            MixerLayout d{};
            if (delta && (!d.plan(*delta, jobs, count, swiglu_values)
                || d.width * delta->shape.n != input_bytes / sizeof(float)
                || (d.block && input_bytes != output_bytes))) {
                return fail(error, error_length, nil, "invalid Metal Gated DeltaNet batch");
            }
            if (attention && (delta || !d.plan(*attention, jobs, count, swiglu_values)
                || d.width * d.tokens != input_bytes / sizeof(float) || input_bytes != output_bytes)) {
                return fail(error, error_length, nil, "invalid Metal attention batch");
            }
            if (layers > 1) {
                for (size_t l = 1; l < layers; ++l) {
                    MixerLayout next{};
                    if (!next.plan(deltas[l], products + l * count, count, swiglu_values)
                        || next.width != d.width || next.tokens != d.tokens || d.eps != next.eps
                        || d.channels != next.channels || d.inner != next.inner) {
                        return fail(error, error_length, nil, "inconsistent Metal layer shapes");
                    }
                }
                d.layers = layers;
                const size_t extra = (layers - 1) * d.history;
                if (d.intermediate + extra > UINT32_MAX || d.parameters + d.history > (8u << 20)) {
                    return fail(error, error_length, nil, "Metal layer group too large");
                }
                d.gate += extra;
                d.ab += extra;
                d.intermediate += extra;
            }
            const size_t final_index = fused ? count - 1 : count;
            const size_t inner_values = has_mixer ? d.intermediate : swiglu_values * 2;
            const size_t final_values = swiglu_values ? swiglu_values : d.values;
            bool half_tiles = false, narrow_first = false, narrow_final = false, narrow_mixer = false;
            // Every range a kernel reads or writes lies within its buffer.
            for (d.layer = 0; d.layer < layers; ++d.layer) {
                jobs = products + d.layer * count;
                for (size_t i = 0; i < count; ++i) {
                    const MetalProduct job = d.shifted(jobs[i], i);
                    const Shape &s = job.shape;
                    const bool inner = has_mixer ? i < d.mixer : fused && i < final_index;
                    const bool mixer = has_mixer && i == d.mixer;
                    const bool pair = d.block && (i == d.mixer + 1 || i == d.mixer + 2);
                    if (wide_tile(job)) {
                        if (mixer) narrow_mixer = true;
                        else if (i == final_index) narrow_final = true;
                        else narrow_first = true;
                    }
                    half_tiles |= packed_type(job.type) && s.tokens >= 16;
                    const uint64_t outputs = inner ? inner_values : pair ? 2 * swiglu_values : output_bytes / sizeof(float);
                    const uint64_t inputs = mixer ? d.values : i == final_index ? final_values : input_bytes / sizeof(float);
                    id<MTLBuffer> weights = (__bridge id<MTLBuffer>)job.weights;
                    if (job.type >= TYPES || !weights || s.rows == 0 || s.tokens == 0
                        || !within(s.output_at, uint64_t(s.rows) * s.tokens, outputs)
                        || uint64_t(s.tokens) * s.columns > inputs
                        || !within(s.weights_at, uint64_t(s.rows) * s.row_bytes, weights.length)
                        || (inner && job.output)) {
                        return fail(error, error_length, nil, "invalid Metal matrix product");
                    }
                }
            }
            if (!reserve(context, context->input, std::max(input_bytes, d.values * sizeof(float)))
                || !reserve(context, context->output, std::max(output_bytes, d.scratch * sizeof(float)))
                || (fused && !reserve(context, context->intermediate, inner_values * sizeof(float)))) {
                return fail(error, error_length, nil, "unable to allocate Metal activation buffers");
            }
            for (d.layer = 0; d.layer < layers; ++d.layer) {
                delta = deltas ? deltas + d.layer : nullptr;
                if (delta && !stage_delta(context, *delta, d, error, error_length)) return 1;
                if (attention && !stage_attention(context, *attention, d, error, error_length)) return 1;
                if (d.block && !stage_block(context, delta ? delta->input_norm : attention->input_norm,
                                            delta ? delta->post_norm : attention->post_norm, d, error, error_length)) return 1;
            }
            if (swiglu_values && !context->swiglu) {
                if (context->swiglu_refused) {
                    return fail(error, error_length, nil, "a Metal compute pipeline could not be created earlier");
                }
                context->swiglu = pipeline(context, @"swiglu_pair", error, error_length);
                if (!context->swiglu) {
                    context->swiglu_refused = true;
                    return 1;
                }
            }
            // Losing an optional pipeline or its flag must not disable f32 Metal.
            half_tiles = half_tiles && allow_half && context->tensors
                         && reserve(context, context->overflow, sizeof(uint32_t));
            // The final product may reuse the narrowing buffer only
            // after all readers of the first input finish.
            const size_t input_values = input_bytes / sizeof(float);
            const size_t values = std::max({narrow_first ? input_values : 0, narrow_final ? final_values : 0,
                                            narrow_mixer ? d.values : 0});
            bool narrow = half_tiles && values && !context->narrow_refused && values / 4 <= UINT32_MAX
                          && reserve(context, context->narrowed, values * sizeof(uint16_t));
            if (narrow && !context->narrow) {
                context->narrow = pipeline(context, @"narrow_input", error, error_length);
                if (!context->narrow) {
                    context->narrow_refused = true;
                    narrow = false;
                }
            }
            if (half_tiles || attention) std::memset(context->overflow.contents, 0, sizeof(uint32_t));
            if (d.block) {
                auto residual = static_cast<float *>(context->parameters[0].contents) + d.residual;
                std::memcpy(residual, input, input_bytes);
            } else {
                std::memcpy(context->input.contents, input, input_bytes);
            }
            id<MTLCommandBuffer> command = [context->queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!encoder) return fail(error, error_length, nil, "unable to create a Metal command encoder");
            encoding = encoder;

            for (d.layer = 0; d.layer < layers; ++d.layer) {
                jobs = products + d.layer * count;
                delta = deltas ? deltas + d.layer : nullptr;
                if (d.layer) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (half_tiles) [encoder setBuffer:context->overflow offset:0 atIndex:4];
                if (d.block) encode_norm(context, encoder, d, false);
                id<MTLBuffer> input_buffer = context->input;
                bool narrowed = narrow && narrow_first;
                if (narrowed) narrow_input(context, encoder, input_buffer, input_values);
                [encoder setBuffer:fused ? context->intermediate : context->output offset:0 atIndex:2];
                for (size_t i = 0; i < count; ++i) {
                    if (has_mixer && i == d.mixer) {
                        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        if (delta) encode_delta(context, encoder, delta->shape, d);
                        else encode_attention(context, encoder, attention->shape, d);
                        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        if (half_tiles) [encoder setBuffer:context->overflow offset:0 atIndex:4];
                        narrowed = narrow && narrow_mixer;
                        if (narrowed) narrow_input(context, encoder, input_buffer, d.values);
                        [encoder setBuffer:context->output offset:0 atIndex:2];
                    } else if (d.block && i == d.mixer + 1) {
                        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        encode_norm(context, encoder, d, true);
                        narrowed = narrow && narrow_first;
                        if (narrowed) narrow_input(context, encoder, input_buffer, input_values);
                        // Save the convolution history in the intermediate
                        // buffer until the whole command is known to be valid.
                        [encoder setBuffer:context->output offset:0 atIndex:2];
                    } else if (i == final_index) {
                        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        input_buffer = d.block ? context->output : context->intermediate;
                        [encoder setComputePipelineState:context->swiglu];
                        [encoder setBuffer:input_buffer offset:0 atIndex:0];
                        [encoder setBytes:&swiglu_values length:sizeof(swiglu_values) atIndex:1];
                        [encoder setBytes:&swiglu_limit length:sizeof(swiglu_limit) atIndex:2];
                        [encoder dispatchThreads:MTLSizeMake(swiglu_values, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        narrowed = narrow && narrow_final;
                        if (narrowed) narrow_input(context, encoder, input_buffer, final_values);
                        [encoder setBuffer:d.block ? context->input : context->output offset:0 atIndex:2];
                    }
                    if (!encode_product(context, encoder, d.shifted(jobs[i], i), half_tiles, input_buffer, narrowed, error, error_length)) {
                        encoding = nil;
                        [encoder endEncoding];
                        if (half_tiles && context->refused[Half][jobs[i].type]) {
                            return ertlm_metal_run(context, input, input_bytes, output_bytes, products, count,
                                                   swiglu_values, swiglu_limit, deltas, attention, layers, 0, error, error_length);
                        }
                        return 1;
                    }
                }
                if (d.block) encode_residual(context, encoder, d);
            }
            encoding = nil;
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                return fail(error, error_length, command.error, "Metal command failed");
            }
            // No host output has been published. Replay the whole batch
            // (including a fused down projection) at most once in f32.
            if ((half_tiles || attention) && *static_cast<const uint32_t *>(context->overflow.contents)) {
                if (!half_tiles) return fail(error, error_length, nil, "Metal attention produced a non-finite KV pair");
                return ertlm_metal_run(context, input, input_bytes, output_bytes, products, count, swiglu_values,
                                       swiglu_limit, deltas, attention, layers, 0, error, error_length);
            }
            // Straight to where each result goes: nothing is written there
            // unless the whole batch ran.
            const float *results = static_cast<const float *>(context->output.contents);
            if (delta) {
                // The retry above starts from the original history and
                // state. Resolve every Metal pointer before committing.
                const float *states[3]{};
                for (size_t l = 0; l < layers; ++l)
                    states[l] = static_cast<const float *>(context->parameters[l].contents);
                const float *raw = static_cast<const float *>(context->intermediate.contents);
                for (size_t l = 0; l < layers; ++l) {
                    std::memcpy(deltas[l].state, states[l], d.state * sizeof(float));
                    std::memcpy(deltas[l].history, raw + d.gate - (l + 1) * d.history, d.history * sizeof(float));
                }
            } else if (attention) {
                const auto *new_keys = static_cast<const uint16_t *>(context->kv.contents) + d.kv_before;
                std::memcpy(attention->appended, new_keys, d.kv_append * sizeof(uint16_t));
                std::memcpy(attention->appended + d.kv_append, new_keys + d.kv_size, d.kv_append * sizeof(uint16_t));
            }
            // Only the final layer can own a destination on the host.
            jobs = products + (layers - 1) * count;
            for (size_t i = 0; i < count; ++i) {
                const Shape &s = jobs[i].shape;
                if (jobs[i].output) {
                    std::memcpy(jobs[i].output, results + s.output_at, size_t(s.rows) * s.tokens * sizeof(float));
                }
            }
            return 0;
        } @catch (NSException *exception) {
            @try {
                [encoding endEncoding];
            } @catch (NSException *) {
            }
            return raised(error, error_length, exception);
        }
    }
}
