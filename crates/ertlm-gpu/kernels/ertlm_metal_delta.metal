// A fused Gated DeltaNet submission. Shapes are restricted to four
// convolution taps and 128-wide keys and values. Projected inputs,
// state, decay, update and normalized outputs all remain f32.
struct DeltaShape {
    uint n, key_heads, value_heads;
    float eps;
    uint sigmoid_gate;
};

inline float inverse_norm(float4 x, float factor, float eps) {
    float sum = simd_sum(dot(x, x));
    if (isfinite(sum)) return rsqrt(sum * factor + eps);
    // Avoid a spurious zero if a finite input squared overflows.
    float4 a = abs(x);
    float m = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
    float4 unit = x / m;
    return rsqrt(simd_sum(dot(unit, unit)) * factor + (eps / m) / m) / m;
}

// Each SIMD group convolves a complete query, key or value head.
// Three rows of unmodified history precede the current projections.
kernel void delta_prepare(
    const device float4 *raw [[buffer(0)]], const device float4 *taps [[buffer(1)]],
    device float4 *qkv [[buffer(2)]], constant DeltaShape &s [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    uint heads = s.key_heads * 2 + s.value_heads;
    uint head = index / 32 % heads;
    float4 x = 0;
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        x += taps[index % (heads * 32) + i * heads * 32] * raw[index + i * heads * 32];
    x *= 1.0f / (1.0f + exp(-x));
    if (head < 2 * s.key_heads) {
        x *= inverse_norm(x, 1.0f, 1e-6f);
        if (head < s.key_heads) x *= rsqrt(128.0f);
    }
    qkv[index] = x;
}

kernel void delta_factors(
    const device float *ab [[buffer(0)]], const device float *params [[buffer(1)]],
    device float2 *factors [[buffer(2)]], constant DeltaShape &s [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    uint h = i % s.value_heads;
    float dt = ab[i] + params[s.value_heads + h];
    // Compensate for rounding in 1 + u, including a sum that rounds
    // to exactly one. Preserve the CPU softplus cut-off.
    float step = dt;
    if (dt <= 20.0f) {
        float u = exp(dt), sum = 1.0f + u;
        step = sum == 1.0f ? u : log(sum) * (u / (sum - 1.0f));
    }
    factors[i] = float2(exp(params[h] * step), 1.0f / (1.0f + exp(-ab[i + s.n * s.value_heads])));
}

// Eight lanes share a pair of value columns. Keep the state in
// registers for all tokens. Only the two dot products need shuffles.
inline float sum_eight(float x) {
    x += simd_shuffle_xor(x, 1);
    x += simd_shuffle_xor(x, 2);
    return x + simd_shuffle_xor(x, 4);
}

kernel void delta_head(
    const device float *qkv [[buffer(0)]],
    const device float2 *factors [[buffer(1)]],
    device float *state [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant DeltaShape &s [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    constexpr uint D = 128;
    uint h = index / 512;
    uint lane = index % 8;
    uint j = index / 8 % 64 * 2;
    uint channels = (2 * s.key_heads + s.value_heads) * D;
    uint q = (h % s.key_heads) * D + lane * 4;
    auto column = state + h * D * D + (lane * 4) * D + j;
    float4 tile[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            tile[i][0][k] = column[(i * 32 + k) * D];
            tile[i][1][k] = column[(i * 32 + k) * D + 1];
        }
    }
    for (uint t = 0; t < s.n; ++t) {
        auto row = qkv + t * channels;
        uint at = t * s.value_heads + h;
        float2 f = factors[at];
        float2 acc = 0;
        float4 key[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            key[i] = *(device const float4 *)(row + q + s.key_heads * D + i * 32);
            #pragma unroll
            for (uint v = 0; v < 2; ++v) {
                tile[i][v] *= f.x;
                acc[v] += dot(tile[i][v], key[i]);
            }
        }
        float2 target = *(device const float2 *)(row + (s.key_heads * 2 + h) * D + j);
        float2 update = (target - float2(sum_eight(acc.x), sum_eight(acc.y))) * f.y;
        acc = 0;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            float4 query = *(device const float4 *)(row + q + i * 32);
            #pragma unroll
            for (uint v = 0; v < 2; ++v) {
                tile[i][v] += key[i] * update[v];
                acc[v] += dot(tile[i][v], query);
            }
        }
        float2 value = float2(sum_eight(acc.x), sum_eight(acc.y));
        if (lane == 0) *(device float2 *)(out + at * D + j) = value;
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            column[(i * 32 + k) * D] = tile[i][0][k];
            column[(i * 32 + k) * D + 1] = tile[i][1][k];
        }
    }
}

kernel void delta_gate(
    const device float4 *gate [[buffer(0)]], const device float4 *norm [[buffer(1)]],
    device float4 *out [[buffer(2)]], constant DeltaShape &s [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    float4 z = gate[i];
    float4 g = 1.0f / (1.0f + exp(-z));
    if (!s.sigmoid_gate) g *= z;
    float4 x = out[i];
    out[i] = x * inverse_norm(x, 1.0f / 128.0f, s.eps) * norm[i % 32] * g;
}

// One SIMD group owns a complete row. Each lane rereads only the
// residuals it wrote. The weights and all residual vectors are aligned.
struct ResidualShape {
    uint width;
    float eps;
    uint add;
};

kernel void delta_norm(
    device float4 *residual [[buffer(0)]], const device float4 *weight [[buffer(1)]],
    const device float4 *update [[buffer(2)]], constant ResidualShape &s [[buffer(3)]],
    device float4 *normalized [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint count = s.width / 4, base = t * count;
    float sum = 0.0f;
    for (uint i = lane; i < count; i += 32) {
        float4 v = residual[base + i];
        if (s.add) {
            v += update[base + i];
            residual[base + i] = v;
        }
        sum += dot(v, v);
    }
    float total = simd_sum(sum);
    float scale = rsqrt(total / float(s.width) + s.eps);
    if (!isfinite(total)) {
        // A finite activation can have a square that overflows f32.
        float4 peak = 0;
        for (uint i = lane; i < count; i += 32)
            peak = max(peak, abs(residual[base + i]));
        float m = simd_max(max(max(peak.x, peak.y), max(peak.z, peak.w)));
        sum = 0;
        for (uint i = lane; i < count; i += 32) {
            float4 reduced = residual[base + i] / m;
            sum += dot(reduced, reduced);
        }
        scale = rsqrt(simd_sum(sum) / float(s.width) + (s.eps / m) / m) / m;
    }
    for (uint i = lane; i < count; i += 32)
        normalized[base + i] = residual[base + i] * scale * weight[i];
}

kernel void delta_add(
    const device float4 *residual [[buffer(0)]], const device float4 *update [[buffer(1)]],
    device float4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]
) {
    out[i] = residual[i] + update[i];
}
