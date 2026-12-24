// Q8_0 experts can move between a CPU worker, a cache slot and a
// temporary GPU copy. For a short job follow the AVX2 row products
// (Dot::q8_0_products) and x86 Ops::exp at every rounding point.
// Eight lanes per row give 16 independent rows in a 128-thread block.
//
// An ordinary multiply followed by an add may contract under HIP even
// with __fmul_rn. The explicit zero add makes each polynomial product
// round before the next addition.
__device__ __forceinline__ float expert_product(float a, float b) {
    return fmaf(a, b, 0.0f);
}

__device__ __forceinline__ float expert_exp(float x) {
    if (x < -87.33654f) return 0.0f;
    if (x > 88.37626f) return INFINITY;
    if (isnan(x)) return x;
    float t = expert_product(x, 1.4426950408889634f);
    int n = (int)__fadd_rn(t, copysignf(0.5f, t));
    float r = __fadd_rn(__fadd_rn(x, expert_product(n, -0.6933594f)), expert_product(n, 2.1219444e-4f));
    float z = __fadd_rn(expert_product(r, 1.f / 5040.f), 1.f / 720.f);
    z = __fadd_rn(expert_product(r, z), 1.f / 120.f);
    z = __fadd_rn(expert_product(r, z), 1.f / 24.f);
    z = __fadd_rn(expert_product(r, z), 1.f / 6.f);
    z = __fadd_rn(expert_product(r, z), 0.5f);
    z = __fadd_rn(expert_product(r, z), 1.f);
    z = __fadd_rn(expert_product(r, z), 1.f);
    return __uint_as_float((unsigned)(n + 127) << 23) * z;
}

__device__ __forceinline__ float expert_gate(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    return g * __fdiv_rn(1.0f, 1.0f + expert_exp(-g)) * u;
}

template <int N, bool GATE>
__global__ __launch_bounds__(128) void q8_expert_kernel(
    const ErtlmGpuExpertJob *jobs, const float *input, int columns, int rows, size_t stride,
    float limit, float *out
) {
    constexpr int MATRICES = GATE ? 2 : 1;
    const int lane = threadIdx.x % 8;
    const int row = blockIdx.x * 16 + threadIdx.x / 8;
    const auto &job = jobs[blockIdx.y];
    const uint8_t *weights[MATRICES] = {(const uint8_t *)(GATE ? job.gate : job.down)};
    if constexpr (GATE) weights[1] = (const uint8_t *)job.up;
    const float *x[N];
#pragma unroll
    for (int t = 0; t < N; ++t) {
        // Padded lanes must participate in every shuffle. Never read
        // an index or activation from an unpopulated slot.
        const size_t index = GATE ? job.rows[t < job.count ? t : 0]
                                  : (size_t)blockIdx.y * ERTLM_GPU_EXPERT_TOKENS + t;
        x[t] = input + index * columns;
    }
    float sums[MATRICES][N] = {};
    for (int c = 0; c < columns; c += 32) {
        float values[N][4] = {};
#pragma unroll
        for (int t = 0; t < N; ++t) if (t < job.count) {
#pragma unroll
            for (int i = 0; i < 4; ++i) values[t][i] = x[t][c + lane + 8 * i];
        }
#pragma unroll
        for (int m = 0; m < MATRICES; ++m) {
            const uint8_t *p = weights[m] + (size_t)row * stride + (size_t)(c / 32) * 34;
            float d = __half2float(__ushort_as_half(*(const unsigned short *)p));
            const int8_t *q = (const int8_t *)(p + 2);
            float w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = q[lane + 8 * i];
#pragma unroll
            for (int t = 0; t < N; ++t) {
                float dot = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) dot = fmaf(w[i], values[t][i], dot);
                sums[m][t] = fmaf(dot, d, sums[m][t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        float total[MATRICES];
#pragma unroll
        for (int m = 0; m < MATRICES; ++m) {
            total[m] = sums[m][t];
#pragma unroll
            for (int mask = 4; mask; mask >>= 1) total[m] += ERTLM_SHFL_XOR(total[m], mask);
        }
        if (lane == 0 && t < job.count) {
            const size_t index = GATE ? (size_t)blockIdx.y * ERTLM_GPU_EXPERT_TOKENS + t : job.targets[t];
            float value = total[0];
            if constexpr (GATE) value = expert_gate(total[0], total[1], limit);
            out[index * rows + row] = value;
        }
    }
}

// ExpertLayout verifies each address, size and two-byte alignment.
// The dispatcher additionally checks complete blocks and groups of rows.
template <bool GATE>
static int q8_experts(ErtlmGpu *c, const ErtlmGpuExpertJob *jobs, int count, int n, const float *x,
                      int columns, int rows, size_t stride, float limit, float *out) {
    static_assert(ERTLM_GPU_EXPERT_TOKENS == 8);
    const dim3 grid(rows / 16, count);
#define RUN_Q8(N) q8_expert_kernel<N, GATE><<<grid, 128, 0, c->stream>>>(jobs, x, columns, rows, stride, limit, out)
    if (n == 1) RUN_Q8(1);
    else if (n == 2) RUN_Q8(2);
    else if (n <= 4) RUN_Q8(4);
    else RUN_Q8(8);
#undef RUN_Q8
    LAUNCHED();
    return 0;
}
