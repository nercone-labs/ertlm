struct Shape {
    uint rows;
    uint columns;
    uint tokens;
    uint row_bytes;
    ulong weights_at;
    ulong output_at;
};

template <int T>
inline float weight(const device uint8_t *row, uint col) {
    return decode<T>(row + (col / Layout<T>::elements) * Layout<T>::bytes, col % Layout<T>::elements);
}

inline uchar4 bytes4(const device uint8_t *p) { return uchar4(p[0], p[1], p[2], p[3]); }

// Four adjacent columns of the same quantization block share the scale
// and sub-block fields. Read bytes individually: a GGUF row may be unaligned.
template <int T>
inline float4 block4(const device uint8_t *b, uint e) {
    if (T == TYPE_Q8_0) {
        const device int8_t *q = (const device int8_t *)(b + 2 + e);
        return load_f16(b) * float4(q[0], q[1], q[2], q[3]);
    }
    // Block fields can start at an odd address in a mapping.
    uint group = e / 32, lane = e % 32;
    if (T == TYPE_Q4_K || T == TYPE_Q5_K) {
        int scale, minimum;
        scale_min_k4(group, b + 4, scale, minimum);
        uchar4 qs = bytes4(b + (T == TYPE_Q4_K ? 16 : 48) + group / 2 * 32 + lane);
        qs = group % 2 ? qs >> 4 : qs & 15;
        if (T == TYPE_Q5_K) qs |= ((bytes4(b + 16 + lane) >> group) & 1) << 4;
        return (load_f16(b) * float(scale)) * float4(qs) - (load_f16(b + 2) * float(minimum));
    }
    uint h = e / 128, quarter = group % 4;
    uchar4 low = bytes4(b + h * 64 + (quarter % 2) * 32 + lane);
    low = quarter < 2 ? low & 15 : low >> 4;
    uchar4 high = (bytes4(b + 128 + h * 32 + lane) >> (2 * quarter)) & 3;
    int scale = (int8_t)b[192 + e / 16];
    return (load_f16(b + 208) * float(scale)) * (float4(low | (high << 4)) - 32.0f);
}

template <int T>
inline float4 weight4(const device uint8_t *row, uint col) {
    constexpr uint size = Layout<T>::elements;
    return block4<T>(row + ulong(col / size) * Layout<T>::bytes, col % size);
}

// Each SIMD group owns one output row and accumulates up to four tokens
// together, sharing its decoded weights.
template <int T>
kernel void vector_product(
    const device uint8_t *weights [[buffer(0)]], const device float *x [[buffer(1)]],
    device float *output [[buffer(2)]], constant Shape &s [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint row = group.x * 4 + simd;
    if (row >= s.rows) return;
    const device uint8_t *w = weights + s.weights_at + ulong(row) * s.row_bytes;
    float4 sum = 0;
    uint start = group.y * 4;
    for (uint column = lane; column < s.columns; column += 32) {
        const float value = weight<T>(w, column);
        for (uint k = 0; k < 4; ++k) {
            if (start + k < s.tokens) sum[k] = fma(value, x[ulong(start + k) * s.columns + column], sum[k]);
        }
    }
    for (uint k = 0; k < 4; ++k) {
        float result = simd_sum(sum[k]);
        if (lane == 0 && start + k < s.tokens) {
            output[s.output_at + ulong(start + k) * s.rows + row] = result;
        }
    }
}

// Four SIMD groups cover a 32x32 output tile, with four 8x8
// accumulators per group. Decode each weight once for 32 input rows.
template <int T>
kernel void tile_product(
    const device uint8_t *weights [[buffer(0)]], const device float *x [[buffer(1)]],
    device float *output [[buffer(2)]], constant Shape &s [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float x_tile[32 * 32];
    threadgroup float w_tile[32 * 32];
    threadgroup float result[32 * 32];
    uint row_start = group.x * 32;
    uint tok_start = group.y * 32;
    uint row_offset = (simd % 2) * 16;
    uint tok_offset = (simd / 2) * 16;
    simdgroup_float8x8 sums[2][2];
    for (uint m = 0; m < 2; ++m)
        for (uint r = 0; r < 2; ++r)
            sums[m][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint start = 0; start < s.columns; start += 32) {
        for (uint i = tid; i < 32 * 32; i += 128) {
            uint col = start + i % 32;
            uint row = row_start + i / 32;
            uint tok = tok_start + i / 32;
            x_tile[i] = (tok < s.tokens && col < s.columns) ? x[ulong(tok) * s.columns + col] : 0;
            w_tile[i] = (row < s.rows && col < s.columns)
                ? weight<T>(weights + s.weights_at + ulong(row) * s.row_bytes, col) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 a[2], b[2];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a[i], x_tile + (tok_offset + i * 8) * 32 + k, 32);
                simdgroup_load(b[i], w_tile + (row_offset + i * 8) * 32 + k, 32, ulong2(0), true);
            }
            #pragma unroll
            for (uint m = 0; m < 2; ++m) {
                #pragma unroll
                for (uint r = 0; r < 2; ++r) simdgroup_multiply_accumulate(sums[m][r], a[m], b[r], sums[m][r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint m = 0; m < 2; ++m) {
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            simdgroup_store(sums[m][r], result + (tok_offset + m * 8) * 32 + row_offset + r * 8, 32);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += 128) {
        uint row = row_start + i % 32;
        uint tok = tok_start + i / 32;
        if (row < s.rows && tok < s.tokens) output[s.output_at + ulong(tok) * s.rows + row] = result[i];
    }
}

#if __METAL_VERSION__ >= 400
// Apple family 10 and newer can accelerate tensor operations. Accumulate
// in f32 in both modes. Only the opt-in half path narrows the input tiles.
template <int T, typename Scalar, uint Groups>
kernel void tensor_product(
    const device uint8_t *weights [[buffer(0)]], const device float *x [[buffer(1)]],
    device float *output [[buffer(2)]], constant Shape &s [[buffer(3)]],
    device atomic_uint *overflow [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    threadgroup Scalar x_tile[32 * 32], w_tile[32 * 32];
    threadgroup float out_tile[32 * 32];
    using Tile = tensor<threadgroup Scalar, extents<int, 32, 32>, tensor_inline>;
    Tile a(x_tile, extents<int, 32, 32>{}), b(w_tile, extents<int, 32, 32>{});
    matmul2d<matmul2d_descriptor(32, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<Groups>> matmul;
    auto acc = matmul.template get_destination_cooperative_tensor<Tile, Tile, float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    uint row_start = group.x * 32;
    uint tok_start = group.y * 32;
    for (uint start = 0; start < s.columns; start += 32) {
        if (T == TYPE_Q8_0 || T == TYPE_Q4_K || T == TYPE_Q5_K || T == TYPE_Q6_K) {
            // A lane loads four consecutive values from one quantization
            // block. Its scale can be unaligned and is read just once.
            for (uint i = tid * 4; i < 32 * 32; i += Groups * 32 * 4) {
                uint col = start + i % 32;
                uint row = row_start + i / 32;
                uint tok = tok_start + i / 32;
                float4 v = 0, u = 0;
                if (tok < s.tokens) {
                    u = *(const device float4 *)(x + ulong(tok) * s.columns + col);
                }
                if (row < s.rows) {
                    v = weight4<T>(weights + s.weights_at + ulong(row) * s.row_bytes, col);
                }
                if (sizeof(Scalar) == sizeof(half)
                    && (!all(abs(v) <= 65504.0f) || !all(abs(u) <= 65504.0f))) {
                    atomic_store_explicit(overflow, 1u, memory_order_relaxed);
                }
                #pragma unroll
                for (uint k = 0; k < 4; ++k) {
                    x_tile[i + k] = u[k];
                    w_tile[i + k] = v[k];
                }
            }
        } else {
            for (uint i = tid; i < 32 * 32; i += Groups * 32) {
                uint col = start + i % 32;
                uint row = row_start + i / 32;
                uint tok = tok_start + i / 32;
                x_tile[i] = tok < s.tokens && col < s.columns ? x[ulong(tok) * s.columns + col] : 0;
                w_tile[i] = row < s.rows && col < s.columns
                    ? weight<T>(weights + s.weights_at + ulong(row) * s.row_bytes, col) : 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        matmul.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    using Result = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>;
    acc.store(Result(out_tile, extents<int, 32, 32>{}));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += Groups * 32) {
        uint row = row_start + i % 32;
        uint tok = tok_start + i / 32;
        if (row < s.rows && tok < s.tokens) output[s.output_at + ulong(tok) * s.rows + row] = out_tile[i];
    }
}

// One conversion per input, shared by every projection and output tile.
// The original input stays live for the tail and any f32 retry.
kernel void narrow_input(const device float4 *x [[buffer(1)]], device half4 *packed [[buffer(2)]],
                         device atomic_uint *overflow [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float4 v = x[i];
    if (!all(abs(v) <= 65504.0f)) atomic_store_explicit(overflow, 1u, memory_order_relaxed);
    packed[i] = half4(v);
}

template <int T, typename Scalar, uint Groups, uint M, uint K, uint R>
kernel void wide_product(
    const device uint8_t *weights [[buffer(0)]], const device Scalar *x [[buffer(1)]],
    device float *output [[buffer(2)]], constant Shape &s [[buffer(3)]],
    device atomic_uint *overflow [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    constexpr bool mixed = sizeof(Scalar) == sizeof(half);
    constexpr uint size = Layout<T>::elements;
    constexpr bool paired = T == TYPE_Q4_K || T == TYPE_Q5_K;
    using V = vec<Scalar, 4>;
    threadgroup V decoded[R * K / 4];
    uint first = group.y * R;
    uint token = group.x * M;
    // The last tile may be partial. MPP zero-fills missing inputs
    // and bounds the store to this many tokens, including when a
    // second projection starts immediately after this one.
    int visible = int(min(M, s.tokens - token));
    // MPP expects a mutable view for the read-only left operand.
    auto a = tensor(const_cast<device Scalar *>(x) + ulong(token) * s.columns,
                    dextents<int, 2>(int(s.columns), visible), array<int, 2>({1, int(s.columns)}));
    auto b = tensor((threadgroup Scalar *)decoded, extents<int, K, R>{});
    matmul2d<matmul2d_descriptor(M, R, K, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<Groups>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    bool representable = true;
    for (uint start = 0; start < s.columns; start += K) {
        // Each lane owns 16 values from one block. For Q4_K and Q5_K
        // the low and high nibbles of a byte are 32 columns apart.
        // Assign the same lane both halves and reuse the block fields.
        for (uint i = tid * 16; i < R * K; i += Groups * 32 * 16) {
            uint row = first + i / K;
            uint pos = paired ? i / 64 * 64 + (i / 2) % 32 : i;
            uint col = start + pos % K;
            auto b = weights + s.weights_at + ulong(row) * s.row_bytes + ulong(col / size) * Layout<T>::bytes;
            #pragma unroll
            for (uint j = 0; j < 16; j += 4) {
                uint at = paired ? (j / 8) * 32 + j % 8 : j;
                float4 v = block4<T>(b, col % size + at);
                if (mixed) representable &= all(abs(v) <= 65504.0f);
                decoded[(pos + at) / 4] = V(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto panel = a.slice(int(start), 0);
        mm.run(panel, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto y = tensor(output + s.output_at + ulong(token) * s.rows + first,
                    dextents<int, 2>(R, visible), array<int, 2>({1, int(s.rows)}));
    if (mixed && !representable) atomic_store_explicit(overflow, 1u, memory_order_relaxed);
    acc.store(y);
}
#endif

// Pack work by quantization group. The neighboring nibbles of Q4_K
// and Q5_K encode two groups of 32, and Q6_K shares high bits across
// four groups. Each lane reads S consecutive values from each group.
// Access the weight bytes individually even for an odd GGUF offset.
template <int T, uint N>
kernel void packed_product(
    const device uint8_t *weights [[buffer(0)]], const device float *x [[buffer(1)]],
    device float *output [[buffer(2)]], constant Shape &s [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint rows = T == TYPE_Q8_0 ? 1 : 2;
    constexpr uint groups = T == TYPE_Q8_0 ? 1 : T == TYPE_Q6_K ? 4 : 2;
    constexpr uint S = N == 4 ? (T == TYPE_Q8_0 ? 8 : 4) : (T == TYPE_Q8_0 ? 16 : 8);
    constexpr uint lanes = 32 / S;
    constexpr uint elements = Layout<T>::elements;
    constexpr uint sections = elements / (32 * groups);
    constexpr uint per_block = lanes * sections;
    uint first = (group.x * 4 + simd) * rows;
    if (first >= s.rows) return;
    uint j = lane % lanes * S;
    uint section = lane / lanes % sections;
    float sums[rows][N] = {};
    for (uint block = lane / per_block; block < s.columns / elements; block += 32 / per_block) {
        uint col = block * elements + section * 32 * groups + j;
        #pragma unroll
        for (uint r = 0; r < rows; ++r) {
            if (first + r >= s.rows) continue;
            const device uint8_t *b = weights + s.weights_at + ulong(first + r) * s.row_bytes
                + ulong(block) * Layout<T>::bytes;
            #pragma unroll
            for (uint i = 0; i < S; i += 4) {
                uchar4 low = 0, second = 0, upper = 0;
                if (T == TYPE_Q4_K || T == TYPE_Q5_K) {
                    low = bytes4(b + (T == TYPE_Q4_K ? 16 : 48) + section * 32 + j + i);
                    if (T == TYPE_Q5_K) upper = bytes4(b + 16 + j + i);
                }
                if (T == TYPE_Q6_K) {
                    low = bytes4(b + section * 64 + j + i);
                    second = bytes4(b + section * 64 + 32 + j + i);
                    upper = bytes4(b + 128 + section * 32 + j + i);
                }
                #pragma unroll
                for (uint a = 0; a < groups; ++a) {
                    float4 value;
                    if (T == TYPE_Q8_0) {
                        value = load_f16(b) * float4(as_type<char4>(bytes4(b + 2 + j + i)));
                    } else if (T == TYPE_Q6_K) {
                        uchar4 q = a % 2 ? second : low;
                        q = a < 2 ? q & 15 : q >> 4;
                        q |= ((upper >> (2 * a)) & 3) << 4;
                        int scale = (int8_t)b[192 + section * 8 + a * 2 + (j + i) / 16];
                        value = (load_f16(b + 208) * float(scale)) * (float4(q) - 32.0f);
                    } else {
                        uint index = 2 * section + a;
                        uchar4 q = a ? low >> 4 : low & 15;
                        if (T == TYPE_Q5_K) q |= ((upper >> index) & 1) << 4;
                        int scale, minimum;
                        scale_min_k4(index, b + 4, scale, minimum);
                        value = (load_f16(b) * float(scale)) * float4(q) - (load_f16(b + 2) * float(minimum));
                    }
                    #pragma unroll
                    for (uint t = 0; t < N; ++t) {
                        uint token = group.y * N + t;
                        if (token >= s.tokens) continue;
                        const device float *activation = x + ulong(token) * s.columns + col + i + 32 * a;
                        sums[r][t] += dot(value, *(const device float4 *)activation);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < rows; ++r) {
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            float v = simd_sum(sums[r][t]);
            uint token = group.y * N + t;
            if (lane == 0 && first + r < s.rows && token < s.tokens) {
                output[s.output_at + ulong(token) * s.rows + first + r] = v;
            }
        }
    }
}

#define SHORT_KERNEL(NAME, T, N) \
    template [[host_name(NAME #T)]] kernel void packed_product<T, N>( \
        const device uint8_t *, const device float *, device float *, constant Shape &, uint2, uint, uint)
#define SHORT_PRODUCTS(T) SHORT_KERNEL("packed_single_", T, 1); \
    SHORT_KERNEL("packed_pair_", T, 2); SHORT_KERNEL("packed_four_", T, 4)
SHORT_PRODUCTS(8);
SHORT_PRODUCTS(12);
SHORT_PRODUCTS(13);
SHORT_PRODUCTS(14);


// Single-token decode has one SIMD reduction per row. Q8_0 accumulates
// four integer weight values with a shared block scale per lane.
template <int T>
kernel void token_product(
    const device uint8_t *weights [[buffer(0)]], const device float *x [[buffer(1)]],
    device float *output [[buffer(2)]], constant Shape &s [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint row = group * 4 + simd;
    if (row >= s.rows) return;
    const device uint8_t *w = weights + s.weights_at + ulong(row) * s.row_bytes;
    float sum = 0;
    if (T == TYPE_Q8_0) {
        for (uint c = lane * 4; c < s.columns; c += 128) {
            const device uint8_t *block = w + (c / 32) * 34;
            const device int8_t *q = (const device int8_t *)(block + 2 + c % 32);
            float4 a = float4(x[c], x[c + 1], x[c + 2], x[c + 3]);
            float4 b = float4(q[0], q[1], q[2], q[3]);
            sum = fma(load_f16(block), dot(a, b), sum);
        }
    } else if (T == TYPE_Q4_K || T == TYPE_Q5_K || T == TYPE_Q6_K) {
        for (uint c = lane * 4; c < s.columns; c += 128) {
            float4 a = *(const device float4 *)(x + c);
            sum += dot(a, weight4<T>(w, c));
        }
    } else {
        for (uint c = lane; c < s.columns; c += 32) sum = fma(weight<T>(w, c), x[c], sum);
    }
    float value = simd_sum(sum);
    if (lane == 0) output[s.output_at + row] = value;
}

#define TOKEN(ID) \
    template [[host_name("token_product_" #ID)]] kernel void token_product<ID>( \
        const device uint8_t *, const device float *, device float *, constant Shape &, uint, uint, uint)

#define PRODUCT(K, ID) \
    template [[host_name(#K "_" #ID)]] kernel void K<ID>( \
        const device uint8_t *, const device float *, device float *, constant Shape &, uint2, uint, uint)
#if __METAL_VERSION__ >= 400
#define TENSOR(NAME, ID, SCALAR, GROUPS) \
    template [[host_name(NAME)]] kernel void tensor_product<ID, SCALAR, GROUPS>( \
        const device uint8_t *, const device float *, device float *, constant Shape &, device atomic_uint *, uint2, uint, uint)
#define WIDE(NAME, ID, SCALAR, GROUPS, M, K, R) \
    template [[host_name(NAME)]] kernel void wide_product<ID, SCALAR, GROUPS, M, K, R>( \
        const device uint8_t *, const device SCALAR *, device float *, constant Shape &, device atomic_uint *, uint2, uint)
#define PACKED(ID) TENSOR("tensor_half_" #ID, ID, half, 2); \
    WIDE("short_half_" #ID, ID, half, 1, 32, 128, 16); \
    WIDE("middle_full_" #ID, ID, float, 4, 64, 128, 32); \
    WIDE("wide_product_" #ID, ID, float, 2, 64, 64, 32); \
    WIDE("wide_half_" #ID, ID, half, 4, 64, 64, 32); \
    WIDE("long_full_" #ID, ID, float, 4, 128, 128, 32); \
    WIDE("long_half_" #ID, ID, half, ((ID == 8 || ID == 14) ? 2 : 4), 128, 128, 32)
WIDE("deep_full_8", 8, float, 2, 64, 256, 16);
WIDE("deep_half_8", 8, half, 2, 64, 256, 16);
PACKED(8);
PACKED(12);
PACKED(13);
PACKED(14);
#define PRODUCTS(ID) TOKEN(ID); PRODUCT(vector_product, ID); PRODUCT(tile_product, ID); TENSOR("tensor_product_" #ID, ID, float, 4)
#else
#define PRODUCTS(ID) TOKEN(ID); PRODUCT(vector_product, ID); PRODUCT(tile_product, ID)
#endif
PRODUCTS(0);
PRODUCTS(1);
PRODUCTS(2);
PRODUCTS(3);
PRODUCTS(6);
PRODUCTS(7);
PRODUCTS(8);
PRODUCTS(10);
PRODUCTS(11);
PRODUCTS(12);
PRODUCTS(13);
PRODUCTS(14);
PRODUCTS(20);
PRODUCTS(23);
PRODUCTS(30);
PRODUCTS(39);

// Gate and up occupy adjacent ranges. The down projection reuses the gate
// range as input after the elementwise activation.
kernel void swiglu_pair(device float *values [[buffer(0)]], constant ulong &length [[buffer(1)]],
                        constant float &limit [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= length) return;
    float gate = values[i];
    float up = values[length + i];
    if (limit >= 0) {
        gate = min(gate, limit);
        up = clamp(up, -limit, limit);
    }
    values[i] = (gate / (1.0f + exp(-gate))) * up;
}
