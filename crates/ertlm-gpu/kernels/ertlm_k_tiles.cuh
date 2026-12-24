// Split the output rows into bands. Only the current band is expanded.
// Each block decodes sixteen rows by 64 columns. Four warps then read
// one 16 x 16 fragment each in mma.m16n8k16 lane order. A ragged last
// fragment repeats the last valid row and the product masks those stores.
template <int T>
__global__ __launch_bounds__(128) void k_pack_fragments(
    const uint8_t *weights, size_t stride, WeightTail tail, const float *scale,
    int first, int count, int columns, uint4 *output
) {
    __shared__ __align__(16) unsigned tile[16][32];
    const int r = threadIdx.x / 8, c = threadIdx.x % 8 * 8;
    const int row = first + min((int)blockIdx.y * 16 + r, count - 1);
    const int col = blockIdx.x * 64 + c;
    const uint8_t *base = tail.row(weights, row, stride);
    float v[8];
    decode8<T>(base + (size_t)(col / Layout<T>::elements) * Layout<T>::bytes, col % Layout<T>::elements, v);
    const float inverse = 1.0f / scale[row];
    unsigned p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        p[i] = (unsigned)__half_as_ushort(__float2half(v[2 * i] * inverse)) |
               ((unsigned)__half_as_ushort(__float2half(v[2 * i + 1] * inverse)) << 16);
    *(uint4 *)&tile[r][c / 2] = make_uint4(p[0], p[1], p[2], p[3]);
    __syncthreads();
    const int g = threadIdx.x % 32 / 4, j = threadIdx.x / 32 * 8 + threadIdx.x % 4;
    const size_t at = (size_t)blockIdx.y * 2 * columns + (size_t)blockIdx.x * 128 + threadIdx.x;
    output[at] = make_uint4(tile[g][j], tile[g + 8][j], tile[g][j + 4], tile[g + 8][j + 4]);
}

// A warp holds the whole output tile in f32 registers. Consecutive
// blocks revisit a small set of weight fragments across token tiles.
__global__ __launch_bounds__(32) void k_fragment_mma(
    const uint4 *__restrict__ weights, const uint2 *__restrict__ x,
    const float *__restrict__ w_scale, const float *__restrict__ x_scale, float *__restrict__ out,
    int first, int count, int rows, int columns, int n
) {
#if defined(ERTLM_MMA_SM80)
    constexpr int R = 4, T = 4, U = 2, G = 4;
    const size_t block = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned group = (unsigned)(block / (G * gridDim.y)) * G;
    const unsigned offset = (unsigned)(block - (size_t)group * gridDim.y);
    const unsigned width = min((unsigned)G, gridDim.x - group);
    const int row0 = (group + offset % width) * R, token0 = (offset / width) * T;
    // The final block repeats valid fragments in unused lanes. Only
    // stores are masked, so the warp always executes MMA in lockstep.
    const int lane = threadIdx.x, g = lane / 4, q = lane % 4;
    float acc[R][T][4] = {};
    const uint4 *a[R];
    const uint2 *b[T];
#pragma unroll
    for (int i = 0; i < R; ++i)
        a[i] = weights + (size_t)min(row0 + i, (count - 1) / 16) * 2 * columns + lane;
#pragma unroll
    for (int j = 0; j < T; ++j)
        b[j] = x + (size_t)min(token0 + j, (n - 1) / 8) * 2 * columns + lane;
    for (int k = 0; k < columns / 16; k += U) {
        uint4 w[U][R];
        uint2 y[U][T];
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int i = 0; i < R; ++i) w[u][i] = a[i][(size_t)(k + u) * 32];
#pragma unroll
            for (int j = 0; j < T; ++j) y[u][j] = b[j][(size_t)(k + u) * 32];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int i = 0; i < R; ++i) {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    auto &v = acc[i][j];
                    const uint4 aij = w[u][i];
                    const uint2 bij = y[u][j];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                                 : "r"(aij.x), "r"(aij.y), "r"(aij.z), "r"(aij.w), "r"(bij.x), "r"(bij.y));
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int row = (row0 + i) * 16 + g + 8 * (e / 2);
                int token = (token0 + j) * 8 + 2 * q + e % 2;
                if (row < count && token < n) {
                    int r = row + first;
                    out[(size_t)token * rows + r] = acc[i][j][e] * x_scale[token] * w_scale[r];
                }
            }
        }
    }
#endif
}

// The staging area holds a whole number of 64-row tiles and fits
// in the existing temporary cache. Keep the launch grid within the
// CUDA y limit even for long, narrow projections.
static int k_tile_rows(int rows, int columns, int n) {
    if (n < 96 || n > 65535 * 32 || columns <= 0 || columns > (1 << 20) || columns % 256 != 0) return 0;
    constexpr int bytes = 192 << 20;
    const int limit = bytes / (2 * columns) / 64 * 64;
    return rows > limit ? limit : (rows + 15) / 16 * 16;
}

// Scratch and row scales already belong to the current launch. Keep
// the weight bands on one stream so each product consumes a band before
// the next pack overwrites it.
template <int T>
static gpuError_t k_tiled_product(
    ErtlmGpu *c, const uint8_t *w, int rows, int columns, size_t stride, HalfRows inputs, int n, float *out,
    WeightTail tail, const float *scale, uint4 *scratch, int capacity
) {
    for (int first = 0; first < rows;) {
        const int count = rows - first < capacity ? rows - first : capacity;
        dim3 pack(columns / 64, (count + 15) / 16);
        k_pack_fragments<T><<<pack, 128, 0, c->stream>>>(
            w, stride, tail, scale, first, count, columns, scratch);
        gpuError_t error = gpuGetLastError();
        if (error != gpuSuccess) return error;
        dim3 grid((count + 63) / 64, (n + 31) / 32);
        k_fragment_mma<<<grid, 32, 0, c->stream>>>(
            scratch, (const uint2 *)inputs.h, scale, inputs.scale, out, first, count, rows, columns, n);
        error = gpuGetLastError();
        if (error != gpuSuccess) return error;
        first += count;
    }
    return gpuSuccess;
}
