#if __METAL_VERSION__ >= 400
// Qwen3.5 grouped attention. All 256 channels participate in RMSNorm.
// The first 64 also rotate in NEOX order, with coefficients supplied
// by the same Rope instance that the host path uses.
struct AttentionShape {
    uint n, start, heads, kv_heads;
    float eps;
};

kernel void attention_prepare(
    device float *projected [[buffer(0)]], device const float *params [[buffer(1)]],
    device half *keys [[buffer(2)]], device half *values [[buffer(3)]],
    constant AttentionShape &s [[buffer(4)]], device atomic_uint *invalid [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint group = tid / 32, t = group / (s.heads + s.kv_heads);
    uint h = group % (s.heads + s.kv_heads);
    bool key = h >= s.heads;
    uint first_key = ((s.n + 15) / 16 * 16) * s.heads * 512;
    uint kv = key ? t * s.kv_heads + h - s.heads : 0;
    uint first = key ? first_key + kv * 256 : (t * s.heads + h) * 512;
    device float *x = projected + first + lane;
    float a[8], sum = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        a[i] = x[32 * i];
        sum = fma(a[i], a[i], sum);
    }
    float scale = rsqrt(simd_sum(sum) * (1.0f / 256) + s.eps);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) a[i] *= scale * params[(key ? 256 : 0) + 32 * i + lane];
    float2 c = ((device const float2 *)(params + 512))[32 * t + lane];
    float first_pair = a[0];
    a[0] = first_pair * c.y - a[1] * c.x;
    a[1] = first_pair * c.x + a[1] * c.y;
    if (key) {
        uint dst = (s.start * s.kv_heads + kv) * 256 + lane;
        device const float *v = x + s.n * s.kv_heads * 256;
        // Even a masked value passes through the PV product. Avoid
        // contaminating earlier tokens with a later non-finite half.
        bool fits = true;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            half k = half(a[i]), value = half(v[32 * i]);
            fits &= isfinite(k) && isfinite(value);
            keys[dst + 32 * i] = k;
            values[dst + 32 * i] = value;
        }
        if (!fits) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
    } else {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) x[32 * i] = a[i];
    }
}

// The views are mutable as required by MPP. Only the output is written.
// A 16-query group consumes the visible prefix in tiles of 128 positions.
// Scores, running maximum, normalizer, probabilities and output stay f32.
kernel void attention_prefill(
    device float *queries [[buffer(0)]], device half *keys [[buffer(1)]],
    device half *values [[buffer(2)]], device float *output [[buffer(3)]],
    constant AttentionShape &s [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    constexpr int D = 256, M = 16, B = 128, G = 4;
    threadgroup float scores[M * B];
    threadgroup float high[M], mass[M], rescale[M];
    uint t = group.x * M, h = group.y, kv = h / (s.heads / s.kv_heads);
    int qstep = 2 * D * s.heads, kstep = D * s.kv_heads;
    int padded = int((s.n + s.start + B - 1) / B * B);
    auto q = tensor(queries + t * qstep + h * D * 2, dextents<int, 2>(D, M), array<int, 2>({1, qstep}));
    auto k = tensor(keys + kv * D, dextents<int, 2>(D, padded), array<int, 2>({1, kstep}));
    auto v = tensor(values + kv * D, dextents<int, 2>(D, padded), array<int, 2>({1, kstep}));
    auto p = tensor(scores, dextents<int, 2>(B, M));
    matmul2d<matmul2d_descriptor(M, B, D, false, true, false), execution_simdgroups<G>> qk;
    matmul2d<matmul2d_descriptor(M, D, B, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<G>> pv;
    auto acc = pv.template get_destination_cooperative_tensor<decltype(p), decltype(v), float>();
    for (ushort j = 0; j < acc.get_capacity(); ++j) acc[j] = 0;
    for (uint b = 0; b < s.start + min(t + M, s.n); b += B) {
        auto panel = k.slice(0, int(b));
        qk.run(q, panel, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A single SIMD group owns each row until the next tile.
        for (uint r = simd; r < M; r += G) {
            threadgroup float *z = scores + r * B;
            float a[B / 32], m = -INFINITY;
            #pragma unroll
            for (uint j = 0; j < B / 32; ++j) {
                uint i = lane + 32 * j;
                a[j] = b + i <= s.start + t + r ? z[i] * (1.0f / 16) : -INFINITY;
                m = max(m, a[j]);
            }
            m = simd_max(m);
            if (b) m = max(m, high[r]);
            float c = b ? exp(high[r] - m) : 0.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < B / 32; ++j) {
                float w = exp(a[j] - m);
                sum += w;
                z[lane + 32 * j] = w;
            }
            sum = simd_sum(sum);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) {
                high[r] = m;
                mass[r] = b ? mass[r] * c + sum : sum;
                rescale[r] = c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b) {
            for (ushort j = 0; j < acc.get_capacity(); ++j) {
                if (acc.is_valid_element(j)) acc[j] *= rescale[acc.get_multidimensional_index(j)[1]];
            }
        }
        auto tile = v.slice(0, int(b));
        pv.run(p, tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort j = 0; j < acc.get_capacity(); ++j) {
        if (!acc.is_valid_element(j)) continue;
        auto index = acc.get_multidimensional_index(j);
        uint col = index[0], r = index[1];
        if (t + r < s.n) {
            uint at = (t + r) * qstep + h * D * 2;
            float g = queries[at + D + col];
            output[at / 2 + col] = (acc[j] / mass[r]) / (1.0f + exp(-g));
        }
    }
}
#endif
