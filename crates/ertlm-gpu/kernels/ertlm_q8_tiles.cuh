// Q8_0 dense products. A tile has sixteen rows. For each eight
// columns it stores sixteen runs of eight codes in WMMA lane order.
// The half scales follow the codes, one per row per 32 columns. Scales
// were multiplied by 1024 at upload to normalize even the smallest
// nonzero GGML half. See GPU::pack_q8_tile for the exact byte order.
#if defined(ERTLM_WMMA_GFX12) || defined(ERTLM_MMA_SM80)
struct Q8Tile {
    const uint2 *codes;
    const unsigned short *scales;

    __device__ __forceinline__ Q8Tile(const uint8_t *base, int tile, int columns) {
        const uint8_t *group = base + (size_t)tile * columns * 17;
        codes = (const uint2 *)group;
        scales = (const unsigned short *)(group + (size_t)columns * 16);
    }

#if defined(ERTLM_WMMA_GFX12)
    // Each even (then odd) byte is a biased code. Putting it in the
    // mantissa of 1024 gives 1024 + (q + 128), exactly representable.
    __device__ __forceinline__ wmma_half8 integers(int section, int row) const {
        uint2 q = codes[section * 16 + row];
        unsigned pairs[4] = {(q.x & 0xff00ffu) | 0x64006400, ((q.x >> 8) & 0xff00ffu) | 0x64006400,
                             (q.y & 0xff00ffu) | 0x64006400, ((q.y >> 8) & 0xff00ffu) | 0x64006400};
        wmma_half8 h;
        __builtin_memcpy(&h, pairs, sizeof(h));
        return h - (_Float16)1152;
    }

    __device__ __forceinline__ _Float16 scale(int section, int row) const {
        return ((const _Float16 *)scales)[(section / 4) * 16 + row];
    }
#endif
};
#endif

// Sixteen rows per block. For each row each lane group computes the
// same partial sums as the original 32-lane vector product. Perform
// the first butterfly stage in registers, then transpose the sums.
template <int N>
__global__ __launch_bounds__(256) void q8_tile_vec(MatvecProducts p, int columns, const float *x, int n) {
#if defined(ERTLM_WMMA_GFX12) || defined(ERTLM_MMA_SM80)
    int r0 = blockIdx.x * 16;
    int idx = 0;
    while (idx + 1 < p.count && r0 >= p.start[idx + 1]) ++idx;
    int rows = p.start[idx + 1] - p.start[idx];
    r0 -= p.start[idx];
    float *out = p.out[idx];
    Q8Tile tile(p.weights[idx], r0 / 16, columns);
    int row = threadIdx.x % 16, lane = threadIdx.x / 16;
    float sums[N][2] = {};
    for (int c = 0; c < columns / 8; c += 32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int j = c + i * 16 + lane;
#if defined(ERTLM_WMMA_GFX12)
            float scale = (float)tile.scale(j, row) * (1.0f / 1024);
            wmma_float8 values = __builtin_convertvector(tile.integers(j, row), wmma_float8) * scale;
#else
            float scale = __half2float(__ushort_as_half(tile.scales[(j / 4) * 16 + row])) * (1.0f / 1024);
            uint2 codes = tile.codes[j * 16 + row];
            float values[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned word = e < 4 ? codes.x : codes.y;
                unsigned shift = (e % 2) * 16 + (e / 2 % 2) * 8;
                values[e] = (float)((int)((word >> shift) & 255) - 128) * scale;
            }
#endif
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t >= n) continue;
                const float *src = x + (size_t)t * columns + (size_t)j * 8;
#if defined(ERTLM_WMMA_GFX12)
                wmma_float8 v = *(const wmma_float8 *)src;
#else
                float4 a = *(const float4 *)src, b = *(const float4 *)(src + 4);
                float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#endif
#pragma unroll
                for (int e = 0; e < 8; ++e) sums[t][i] += values[e] * v[e];
            }
        }
    }
    __shared__ float parts[N][16][17];
#pragma unroll
    for (int t = 0; t < N; ++t) parts[t][row][lane] = sums[t][0] + sums[t][1];
    __syncthreads();
#pragma unroll
    for (int t = 0; t < N; ++t) {
        float s = parts[t][lane][row];
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) s += ERTLM_SHFL_XOR(s, mask);
        if (row == 0 && t < n) out[(size_t)t * rows + r0 + lane] = s;
    }
#endif
}

// One wave handles R weight tiles and T tiles of inputs. The readers
// and matrix instructions use the very same layout. No shared memory
// or block barriers are needed. An incomplete token group repeats its
// final input while packing and never writes outside the real output.
template <int R, int T, int U>
__global__ __launch_bounds__(64) void q8_tile_gemm(MatvecProducts p, int columns, const unsigned short *x,
                                                   const float *scale, int n) {
#if defined(ERTLM_WMMA_GFX12)
    int lane = threadIdx.x % 32, row = lane % 16;
    int r0 = blockIdx.x * (R * 32);
    int idx = 0;
    while (idx + 1 < p.count && r0 >= p.start[idx + 1]) ++idx;
    int rows = p.start[idx + 1] - p.start[idx];
    const uint8_t *w = p.weights[idx];
    float *out = p.out[idx];
    int tile0 = (r0 - p.start[idx]) / 16 + (threadIdx.x / 32) * R;
    int token0 = blockIdx.y * T * 16;
    const wmma_half8 *b = (const wmma_half8 *)x + (size_t)token0 * (columns / 8) + lane;
    wmma_float8 acc[R][T] = {};
    for (int k = 0; k < columns / 16; k += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int section = 2 * (k + u) + lane / 16;
#pragma unroll
            for (int i = 0; i < R; ++i) {
                Q8Tile tile(w, tile0 + i, columns);
                wmma_half8 a = tile.integers(section, row) * tile.scale(section, row);
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    wmma_half8 v = b[(size_t)j * 2 * columns + (size_t)(k + u) * 32];
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, v, acc[i][j]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            int t = token0 + 16 * j + row;
            if (t < n) {
                int r = (tile0 + i) * 16 + 8 * (lane / 16);
                *(wmma_float8 *)(out + (size_t)t * rows + r) = acc[i][j] * scale[t];
            }
        }
    }
#endif
}


// CUDA mma.m16n8k16. Use the same weight bytes as the RDNA 4
// product. Four adjacent lanes read pairs from rows g and g+8 and
// from the two consecutive eight-column sections of one K step.
#if defined(ERTLM_MMA_SM80)
__device__ __forceinline__ unsigned q8_pair(unsigned packed, unsigned shift, unsigned scale) {
    const unsigned v = ((packed >> shift) & 0x00ff00ffu) | 0x64006400u;
    unsigned codes, value;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(codes) : "r"(v), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(value) : "r"(codes), "r"(scale));
    return value;
}
#endif

template <int R, int T, int U>
__global__ __launch_bounds__(64) void q8_tile_mma(MatvecProducts p, int columns, const unsigned short *x,
                                                   const float *scale, int n) {
#if defined(ERTLM_MMA_SM80)
    const int lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
    // Products are multiples of 64 rows. Each warp stays within
    // its own product even for a partially occupied final block.
    unsigned first = (blockIdx.x * 2 + threadIdx.x / 32) * (R * 16);
    if (first >= (unsigned)p.start[p.count]) return;
    int idx = 0;
    while (idx + 1 < p.count && first >= (unsigned)p.start[idx + 1]) ++idx;
    const int rows = p.start[idx + 1] - p.start[idx];
    float *out = p.out[idx];
    const int tile = (first - p.start[idx]) / 16;
    const int token0 = blockIdx.y * (T * 8);
    const unsigned *h = (const unsigned *)x + (size_t)token0 * (columns / 2) + lane;
    float accum[R][T][4] = {};
    for (int z = 0; z < columns / 16; z += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int k = z + u;
            uint2 b[T];
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const unsigned *part = h + (size_t)j * columns * 4 + (size_t)k * 64;
                b[j] = make_uint2(part[0], part[32]);
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                Q8Tile w(p.weights[idx], tile + i, columns);
                const unsigned *codes = (const unsigned *)w.codes + (size_t)64 * k + 2 * g + q / 2;
                const unsigned short *d = w.scales + (k / 2) * 16 + g;
                unsigned lo = (unsigned)d[0] * 0x10001u, hi = (unsigned)d[8] * 0x10001u;
                unsigned shift = (q % 2) * 8;
                unsigned a0 = q8_pair(codes[0], shift, lo);
                unsigned a1 = q8_pair(codes[16], shift, hi);
                unsigned a2 = q8_pair(codes[32], shift, lo);
                unsigned a3 = q8_pair(codes[48], shift, hi);
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    auto &v = accum[i][j];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[j].x), "r"(b[j].y));
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            int t = token0 + j * 8 + 2 * q + e % 2;
            if (t >= n) continue;
#pragma unroll
            for (int i = 0; i < R; ++i) {
                int row = (tile + i) * 16 + g + 8 * (e / 2);
                out[(size_t)t * rows + row] = accum[i][j][e] * scale[t];
            }
        }
    }
#endif
}

int ertlm_gpu_q8_tiles(ErtlmGpu *c, int count, const void *const *weights, const int *rows, float *const *out,
                       int columns, const float *x, int n) {
    CHECK(gpuSetDevice(c->device));
    if (!(c->wmma || c->mma) || !x || !rows || !out || !weights || count <= 0 || count > MATVEC_PRODUCTS || columns <= 0 ||
        columns > INT_MAX / 2 || columns % 256 != 0 || n <= 0 || (uintptr_t)x % 32 != 0)
        return ERTLM_GPU_ERROR_ARGUMENT;
    MatvecProducts p = {};
    p.count = count;
    int total = 0;
    for (int k = 0; k < count; ++k) {
        if (rows[k] <= 0 || rows[k] % 64 != 0 || total > INT_MAX - rows[k] || !weights[k] || !out[k] ||
            (uintptr_t)weights[k] % 8 != 0 || (uintptr_t)out[k] % 32 != 0) return ERTLM_GPU_ERROR_ARGUMENT;
        total += rows[k];
        p.weights[k] = static_cast<const uint8_t *>(weights[k]);
        p.out[k] = out[k];
        p.start[k + 1] = total;
    }
    if (n >= 9 && n <= 65535 * 8) {
#if defined(ERTLM_HIP)
        const bool few = total <= 2048;
        const int batch = n <= (few ? 128 : 96) ? 32 : n <= (few ? 512 : 320) ? 64 : 128;
#else
        const bool few = total <= 2048;
        const int batch = few && n <= 48 ? 8 : n <= (few ? 160 : 80) ? 16
            : n < 512 || (size_t)n * total < (3u << 20) ? 32 : 64;
#endif
        const int blocks = (n + batch - 1) / batch, padded = blocks * batch;
        HalfRows buf{};
        int error = HalfRows::alloc(c, padded, columns, &buf);
        if (error == 0) {
            half_rows_kernel<TYPE_F32, HalfLayout::Q8Tiles><<<padded, 256, 0, c->stream>>>(
                (const uint8_t *)x, columns, (size_t)columns * 4, buf.h, buf.scale, WeightTail{}, n);
            gpuError_t launched = gpuGetLastError();
            if (launched == gpuSuccess) {
#if defined(ERTLM_HIP)
                // A short or narrow matrix needs more independent
                // workgroups. Wider waves amortize each decode over
                // more inputs once there are enough groups to run.
                if (batch == 32) {
                    q8_tile_gemm<1, 2, 4><<<dim3(total / 32, blocks), 64, 0, c->stream>>>(p, columns, buf.h, buf.scale, n);
                } else if (batch == 64) {
                    q8_tile_gemm<2, 4, 4><<<dim3(total / 64, blocks), 64, 0, c->stream>>>(p, columns, buf.h, buf.scale, n);
                } else {
                    q8_tile_gemm<2, 8, 2><<<dim3(total / 64, blocks), 64, 0, c->stream>>>(p, columns, buf.h, buf.scale, n);
                }
#else
                if (batch == 8) {
                    q8_tile_mma<2, 1, 4><<<dim3(total / 64, blocks), 64, 0, c->stream>>>(p, columns, buf.h, buf.scale, n);
                } else if (batch == 16) {
                    q8_tile_mma<2, 2, 4><<<dim3(total / 64, blocks), 64, 0, c->stream>>>(p, columns, buf.h, buf.scale, n);
                } else {
                    dim3 grid(((unsigned)total + 127) / 128, blocks);
                    if (batch == 32) q8_tile_mma<4, 4, 2><<<grid, 64, 0, c->stream>>>(p, columns, buf.h, buf.scale, n);
                    else q8_tile_mma<4, 8, 1><<<grid, 64, 0, c->stream>>>(p, columns, buf.h, buf.scale, n);
                }
#endif
                launched = gpuGetLastError();
            }
            int released = buf.free(c);
            return launched == gpuSuccess ? released : (int)launched;
        }
        if (error != (int)gpuErrorOOM) return error;
        (void)gpuGetLastError();
    }
    // No scratch needed. Split the batch rather than fail under pressure.
    while (n > 0) {
        int take = min(n, 8);
#define VEC(N) q8_tile_vec<N><<<total / 16, 256, 0, c->stream>>>(p, columns, x, take)
        if (take == 1) VEC(1);
        else if (take == 2) VEC(2);
        else if (take == 3) VEC(3);
        else if (take == 4) VEC(4);
        else VEC(8);
#undef VEC
        LAUNCHED();
        n -= take;
        x += (size_t)take * columns;
        for (int k = 0; k < count; ++k) p.out[k] += (size_t)take * rows[k];
    }
    return 0;
}
