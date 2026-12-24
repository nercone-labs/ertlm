// ErtLM's GPU kernels. Compiled by hipcc with ERTLM_HIP defined, or by nvcc
// with ERTLM_CUDA defined; the few differences are in the macros below.
//
// The ggml block formats decoded here follow ggml's reference decoders
// (ggml-quants.c), as ertlm-quant's codecs.rs does on the CPU.

#include "ertlm_gpu.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <pthread.h>

#if defined(ERTLM_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define gpuError_t hipError_t
#define gpuSuccess hipSuccess
#define gpuStream_t hipStream_t
#define gpuGetErrorString hipGetErrorString
#define gpuGetLastError hipGetLastError
#define gpuGetDeviceCount hipGetDeviceCount
#define gpuSetDevice hipSetDevice
#define gpuDeviceProp hipDeviceProp_t
#define gpuGetDeviceProperties hipGetDeviceProperties
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuStreamDestroy hipStreamDestroy
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuMemGetInfo hipMemGetInfo
#define gpuMemPool_t hipMemPool_t
#define gpuDeviceGetDefaultMemPool hipDeviceGetDefaultMemPool
#define gpuMemPoolSetAttribute hipMemPoolSetAttribute
#define gpuMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemcpyKind hipMemcpyKind
#define gpuMemsetAsync hipMemsetAsync
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define gpuEvent_t hipEvent_t
#define gpuEventCreateWithFlags hipEventCreateWithFlags
#define gpuEventDisableTiming hipEventDisableTiming
#define gpuEventRecord hipEventRecord
#define gpuEventSynchronize hipEventSynchronize
#define gpuEventDestroy hipEventDestroy
#define gpuEventQuery hipEventQuery
#define gpuErrorNotReady hipErrorNotReady
#define gpuErrorOOM hipErrorOutOfMemory
#define gpuStreamWaitEvent hipStreamWaitEvent
#define gpuHostAlloc(pointer, bytes) hipHostMalloc((pointer), (bytes), hipHostMallocDefault)
// The staging memory: coherent (fine-grained), since kernels read and write
// it (copy_pinned) and the host refills it, so the GPU must not keep it in
// its caches between dispatches (HIP's default memory it may). Not for
// other pinned memory: the GPU's reads of fine-grained memory are not
// cached, which made generation after a 1M prompt read the indexer's keys
// (held in pinned memory) over PCIe at a fraction of the bus's speed: 1.46
// tok/s against 17.5.
#define gpuStagingAlloc(pointer, bytes) hipHostMalloc((pointer), (bytes), hipHostMallocCoherent)
#define gpuHostGetDevicePointer hipHostGetDevicePointer
#define gpuHostFree hipHostFree
#define ERTLM_SHFL_XOR(value, mask) __shfl_xor((value), (mask), 32)
#define ERTLM_SHFL_UP(value, delta) __shfl_up((value), (delta), 32)
#define ERTLM_SHFL(value, lane) __shfl((value), (lane), 32)
#define gpuFuncSetAttribute hipFuncSetAttribute
#define gpuFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#elif defined(ERTLM_CUDA)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define gpuError_t cudaError_t
#define gpuSuccess cudaSuccess
#define gpuStream_t cudaStream_t
#define gpuGetErrorString cudaGetErrorString
#define gpuGetLastError cudaGetLastError
#define gpuGetDeviceCount cudaGetDeviceCount
#define gpuSetDevice cudaSetDevice
#define gpuDeviceProp cudaDeviceProp
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define gpuStreamCreateWithFlags cudaStreamCreateWithFlags
#define gpuStreamNonBlocking cudaStreamNonBlocking
#define gpuStreamDestroy cudaStreamDestroy
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuMemGetInfo cudaMemGetInfo
#define gpuMemPool_t cudaMemPool_t
#define gpuDeviceGetDefaultMemPool cudaDeviceGetDefaultMemPool
#define gpuMemPoolSetAttribute cudaMemPoolSetAttribute
#define gpuMemPoolAttrReleaseThreshold cudaMemPoolAttrReleaseThreshold
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemcpyKind cudaMemcpyKind
#define gpuMemsetAsync cudaMemsetAsync
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define gpuEvent_t cudaEvent_t
#define gpuEventCreateWithFlags cudaEventCreateWithFlags
#define gpuEventDisableTiming cudaEventDisableTiming
#define gpuEventRecord cudaEventRecord
#define gpuEventSynchronize cudaEventSynchronize
#define gpuEventDestroy cudaEventDestroy
#define gpuEventQuery cudaEventQuery
#define gpuErrorNotReady cudaErrorNotReady
#define gpuErrorOOM cudaErrorMemoryAllocation
#define gpuStreamWaitEvent cudaStreamWaitEvent
#define gpuHostAlloc(pointer, bytes) cudaMallocHost((pointer), (bytes))
#define gpuStagingAlloc(pointer, bytes) cudaMallocHost((pointer), (bytes))
#define gpuHostGetDevicePointer cudaHostGetDevicePointer
#define gpuHostFree cudaFreeHost
#define ERTLM_SHFL_XOR(value, mask) __shfl_xor_sync(0xffffffffu, (value), (mask), 32)
#define ERTLM_SHFL_UP(value, delta) __shfl_up_sync(0xffffffffu, (value), (delta), 32)
#define ERTLM_SHFL(value, lane) __shfl_sync(0xffffffffu, (value), (lane), 32)
#define gpuFuncSetAttribute cudaFuncSetAttribute
#define gpuFuncAttributeMaxDynamicSharedMemorySize cudaFuncAttributeMaxDynamicSharedMemorySize
#else
#error "define ERTLM_HIP or ERTLM_CUDA"
#endif

// Pinned host memory that transfers go through: a ring of STAGING_BYTES.
// Each copy queued from it holds its range until its event completes; a new
// copy waits only for the older copies whose ranges it would overwrite.
#define STAGING_BYTES ((size_t)64 << 20)
#define STAGING_CHUNK (STAGING_BYTES / 4)
#define STAGING_COPIES 64

struct StagedCopy {
    size_t start, end;
};

// Holds a mutex for the scope it is declared in.
struct Locked {
    pthread_mutex_t *mutex;
    explicit Locked(pthread_mutex_t *m) : mutex(m) { pthread_mutex_lock(mutex); }
    ~Locked() { pthread_mutex_unlock(mutex); }
};

// Sizes of device allocations by address: an open-addressing table with
// linear probing (deletion shifts the following entries back).
struct AllocationTable {
    void **keys;
    size_t *values;
    size_t capacity, count;

    static size_t slot(const void *key, size_t capacity) {
        uint64_t h = (uint64_t)(uintptr_t)key;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return (size_t)h & (capacity - 1);
    }

    // Returns false when memory for the table runs out.
    bool put(void *key, size_t value) {
        if (2 * (count + 1) > capacity) {
            size_t grown = capacity == 0 ? 1024 : 2 * capacity;
            void **k = (void **)calloc(grown, sizeof(void *));
            size_t *v = (size_t *)calloc(grown, sizeof(size_t));
            if (k == NULL || v == NULL) {
                free(k);
                free(v);
                return false;
            }
            for (size_t i = 0; i < capacity; ++i) {
                if (keys[i] == NULL) continue;
                size_t j = slot(keys[i], grown);
                while (k[j] != NULL) j = (j + 1) & (grown - 1);
                k[j] = keys[i];
                v[j] = values[i];
            }
            free(keys);
            free(values);
            keys = k;
            values = v;
            capacity = grown;
        }
        size_t j = slot(key, capacity);
        while (keys[j] != NULL && keys[j] != key) j = (j + 1) & (capacity - 1);
        if (keys[j] == NULL) ++count;
        keys[j] = key;
        values[j] = value;
        return true;
    }

    // The value of `key`, or 0 if it is not held.
    size_t get(const void *key) const {
        if (capacity == 0 || key == NULL) return 0;
        for (size_t j = slot(key, capacity);; j = (j + 1) & (capacity - 1)) {
            if (keys[j] == NULL) return 0;
            if (keys[j] == key) return values[j];
        }
    }

    void remove(const void *key) {
        if (capacity == 0 || key == NULL) return;
        size_t j = slot(key, capacity);
        while (keys[j] != key) {
            if (keys[j] == NULL) return;
            j = (j + 1) & (capacity - 1);
        }
        keys[j] = NULL;
        --count;
        // Move back the entries of the run after j that belong before it.
        for (size_t k = (j + 1) & (capacity - 1); keys[k] != NULL; k = (k + 1) & (capacity - 1)) {
            size_t home = slot(keys[k], capacity);
            bool between = j <= k ? (j < home && home <= k) : (j < home || home <= k);
            if (between) continue;
            keys[j] = keys[k];
            values[j] = values[k];
            keys[k] = NULL;
            j = k;
        }
    }

    void release() {
        free(keys);
        free(values);
        keys = NULL;
        values = NULL;
        capacity = count = 0;
    }
};

// Released device blocks kept for reuse, by size class.
struct BlockCache {
    struct Bucket {
        size_t size;
        void **blocks;
        size_t count, capacity;
    };
    Bucket *buckets;
    size_t bucket_count, bucket_capacity;
    // Bytes of the blocks held.
    size_t bytes;

    // The size class of an allocation of `bytes`: a power of two up to
    // 1 MiB (at least 512 bytes), above that the next multiple of an eighth
    // of the power of two below (at most 12.5% more than asked).
    static size_t size_class(size_t bytes) {
        if (bytes <= 512) return 512;
        size_t power = 1;
        while (power < bytes && power < ((size_t)1 << 62)) power <<= 1;
        if (power <= ((size_t)1 << 20)) return power;
        size_t step = (power >> 1) / 8;
        return (bytes + step - 1) / step * step;
    }

    Bucket *bucket(size_t size, bool make) {
        for (size_t i = 0; i < bucket_count; ++i)
            if (buckets[i].size == size) return &buckets[i];
        if (!make) return NULL;
        if (bucket_count == bucket_capacity) {
            size_t grown = bucket_capacity == 0 ? 32 : 2 * bucket_capacity;
            Bucket *b = (Bucket *)realloc(buckets, grown * sizeof(Bucket));
            if (b == NULL) return NULL;
            buckets = b;
            bucket_capacity = grown;
        }
        buckets[bucket_count] = Bucket{size, NULL, 0, 0};
        return &buckets[bucket_count++];
    }

    // A held block of `size`, or NULL.
    void *take(size_t size) {
        Bucket *b = bucket(size, false);
        if (b == NULL || b->count == 0) return NULL;
        bytes -= size;
        return b->blocks[--b->count];
    }

    // Keep `block` of `size`; false when memory for the list runs out.
    bool keep(void *block, size_t size) {
        Bucket *b = bucket(size, true);
        if (b == NULL) return false;
        if (b->count == b->capacity) {
            size_t grown = b->capacity == 0 ? 16 : 2 * b->capacity;
            void **g = (void **)realloc(b->blocks, grown * sizeof(void *));
            if (g == NULL) return false;
            b->blocks = g;
            b->capacity = grown;
        }
        b->blocks[b->count++] = block;
        bytes += size;
        return true;
    }
};

struct ErtlmGpu {
    int device;
    gpuStream_t stream;
    // The device has the matrix instructions of wmma_gemm_kernel (RDNA 4).
    bool wmma;
    // CUDA's int8 matrix instructions (ERTLM_MMA_SM80; compute capability 8.0 or later).
    bool mma;
    // The device grants delta_chunk_kernel its shared memory.
    bool delta_chunk;
    // Its compute units (multiprocessors).
    int units;
    // Guards the staging ring: a context may be used from several threads.
    pthread_mutex_t lock;
    uint8_t *staging;
    // The staging memory as kernels address it (NULL: the platform gives no
    // such address, and downloads go through the copy engine only).
    uint8_t *staging_device;
    size_t head;
    StagedCopy copies[STAGING_COPIES];
    gpuEvent_t events[STAGING_COPIES];
    int first, count;
    // Uploads behind the main stream's back (ertlm_gpu_upload_behind): their
    // own stream, and pinned memory in two halves used in turn.
    pthread_mutex_t side_lock;
    gpuStream_t side;
    uint8_t *side_staging;
    gpuEvent_t side_events[2];
    bool side_used[2];
    int side_next;
    // Memory freed while work queued before may still use it: released at
    // the next point where the host has waited for the main stream.
    pthread_mutex_t free_lock;
    void **pending;
    size_t pending_count, pending_capacity;
    // Under free_lock: the size class of every allocation (live or cached),
    // and the released ones kept for reuse (see ertlm_gpu_alloc).
    AllocationTable sizes;
    BlockCache cache;
};

#define SIDE_BYTES ((size_t)16 << 20)
// The most bytes of temporaries kept for reuse (see ertlm_gpu_free). A
// prompt pass of 4096 tokens has temporaries of tens of megabytes each
// (activations quantized, the experts' scratch rows) that 256 MiB did not
// hold: they were freed and allocated again in every layer, 1594 frees in a
// 16K Qwen4 35B prompt, each a wait for the device during which no work was
// queued. 1 GiB: 8K prompts 1837 to 1977 tok/s, 64K 1755 to 1913, 256K
// 1357 to 1525 (4 GiB measured the same). An allocation that finds no
// memory gives the kept blocks back first (ertlm_gpu_alloc).
#define CACHE_BYTES ((size_t)1 << 30)

// On failure the error is returned and also cleared from the thread's "last
// error", which would otherwise be reported again by the next launch.
#define CHECK(expression)                                                                                              \
    do {                                                                                                               \
        gpuError_t error_ = (expression);                                                                              \
        if (error_ != gpuSuccess) {                                                                                    \
            (void)gpuGetLastError();                                                                                   \
            return (int)error_;                                                                                        \
        }                                                                                                              \
    } while (0)

#define LAUNCHED() CHECK(gpuGetLastError())

// As LAUNCHED, for a launch that reads temporary memory: on failure `first`
// and `second` (either may be NULL) are freed before the error is returned.
#define LAUNCHED_FREEING(c, first, second)                                                                             \
    do {                                                                                                               \
        gpuError_t error_ = gpuGetLastError();                                                                         \
        if (error_ != gpuSuccess) {                                                                                    \
            if ((first) != NULL) ertlm_gpu_free((c), (first));                                                         \
            if ((second) != NULL) ertlm_gpu_free((c), (second));                                                       \
            return (int)error_;                                                                                        \
        }                                                                                                              \
    } while (0)

// ---------------------------------------------------------------------------
// Element types (ggml type ids) and their decoders.
// ---------------------------------------------------------------------------

#include "ertlm_blocks.h"

// Eight consecutive elements within .. within + 7 of block b (within a
// multiple of 8): the block's scales are read once. The generic version
// decodes element by element; the common types have their own.
template <int T> __device__ __forceinline__ void decode8(const uint8_t *b, int within, float *v) {
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = decode<T>(b, within + k);
}

// The types of one element per block: eight consecutive elements from `b`,
// which is 16-byte aligned (32 for f32; see Vector8).
template <> __device__ __forceinline__ void decode8<TYPE_F32>(const uint8_t *b, int, float *v) {
    float4 a = ((const float4 *)b)[0], c = ((const float4 *)b)[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = c.x, v[5] = c.y, v[6] = c.z, v[7] = c.w;
}

template <> __device__ __forceinline__ void decode8<TYPE_BF16>(const uint8_t *b, int, float *v) {
    uint4 q = *(const uint4 *)b;
    uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = __uint_as_float(w[i] << 16);
        v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

template <> __device__ __forceinline__ void decode8<TYPE_F16>(const uint8_t *b, int, float *v) {
    uint4 q = *(const uint4 *)b;
    uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = __half2float(__ushort_as_half((unsigned short)(w[i] & 0xFFFF)));
        v[2 * i + 1] = __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
    }
}

// Whether rows of `columns` elements at `w`, `row_bytes` apart, can be read
// eight elements at a time. Q8_0's vector loads and QBlock::read require
// an even address at the start of every row, including padded rows.
template <int T> static bool vector8(const void *w, int columns, size_t row_bytes) {
    if (T == TYPE_Q8_0) return columns % 32 == 0 && ((uintptr_t)w | row_bytes) % 2 == 0;
    if (Layout<T>::elements > 1) return columns % 8 == 0;
    size_t align = 8 * Layout<T>::bytes;
    return columns % 8 == 0 && row_bytes % align == 0 && (uintptr_t)w % align == 0;
}

template <> __device__ __forceinline__ void decode8<TYPE_Q8_0>(const uint8_t *b, int within, float *v) {
    // A block is 2-byte aligned: its values are read 16 bits at a time.
    const unsigned short *h = (const unsigned short *)b;
    float d = __half2float(__ushort_as_half(h[0]));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned short pair = h[1 + within / 2 + k];
        v[2 * k] = (float)(int8_t)(pair & 0xFF) * d;
        v[2 * k + 1] = (float)(int8_t)(pair >> 8) * d;
    }
}

template <> __device__ __forceinline__ void decode8<TYPE_Q4_0>(const uint8_t *b, int within, float *v) {
    float d = load_f16(b);
    int shift = within < 16 ? 0 : 4;
    const uint8_t *qs = b + 2 + (within % 16);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = (float)(((qs[k] >> shift) & 0xF) - 8) * d;
}

// Read four packed bytes together without promising 32-bit alignment.
// Q6_K in particular has a stride of 210 bytes. The device compilers can
// lower a constant-size copy to the loads supported at this address.
__device__ __forceinline__ unsigned packed_word(const uint8_t *p) {
    unsigned word;
    memcpy(&word, p, sizeof(word));
    return word;
}

// One word holds four codes in separate bytes. Mask after shifting the
// whole word so neighbouring codes cannot contribute any bits.
template <int T> __device__ __forceinline__ void decode_k8(const uint8_t *b, int within, float *v) {
    int group = within / 32, lane = within % 32, j = group % 4;
    unsigned a = b[4 + j], c = b[8 + j], z = b[12 + j];
    unsigned scale = group < 4 ? a & 63 : ((a >> 2) & 48) | (z & 15);
    unsigned minimum = group < 4 ? c & 63 : ((c >> 2) & 48) | (z >> 4);
    float d = load_f16(b) * (float)scale, m = load_f16(b + 2) * (float)minimum;
    const uint8_t *qs = b + (T == TYPE_Q4_K ? 16 : 48) + (group / 2) * 32 + lane;
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        unsigned q = (packed_word(qs + i) >> (4 * (group & 1))) & 0x0f0f0f0fu;
        if (T == TYPE_Q5_K) q |= ((packed_word(b + 16 + lane + i) >> group) & 0x01010101u) << 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[i + j] = d * (float)((q >> (8 * j)) & 255u) - m;
    }
}

template <> __device__ __forceinline__ void decode8<TYPE_Q4_K>(const uint8_t *b, int within, float *v) {
    decode_k8<TYPE_Q4_K>(b, within, v);
}

template <> __device__ __forceinline__ void decode8<TYPE_Q5_K>(const uint8_t *b, int within, float *v) {
    decode_k8<TYPE_Q5_K>(b, within, v);
}

template <> __device__ __forceinline__ void decode8<TYPE_Q6_K>(const uint8_t *b, int within, float *v) {
    int n = within / 128, quarter = (within / 32) % 4, lane = within % 32;
    const uint8_t *ql = b + n * 64 + (quarter & 1) * 32 + lane, *qh = b + 128 + n * 32 + lane;
    float d = load_f16(b + 208) * (float)(int8_t)b[192 + within / 16];
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        unsigned lo = (packed_word(ql + i) >> (4 * (quarter / 2))) & 0x0f0f0f0fu;
        unsigned hi = (packed_word(qh + i) >> (2 * quarter)) & 0x03030303u;
        unsigned q = lo | (hi << 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[i + j] = d * (float)((int)((q >> (8 * j)) & 255u) - 32);
    }
}

template <> __device__ __forceinline__ void decode8<TYPE_IQ4_XS>(const uint8_t *b, int within, float *v) {
    int ib = within / 32, j = within % 32;
    uint16_t scales_h = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
    int low = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF;
    int high = ((scales_h >> (2 * ib)) & 3) << 4;
    float d = load_f16(b) * (float)((low | high) - 32);
    int shift = j < 16 ? 0 : 4;
    const uint8_t *qs = b + 8 + ib * 16 + (j % 16);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = d * (float)KVALUES_IQ4NL[(qs[k] >> shift) & 0xF];
}

// Calls f.template operator()<T>() with the compile-time type of `type`.
#define FOR_EACH_TYPE(X)                                                                                               \
    X(TYPE_F32) X(TYPE_F16) X(TYPE_BF16) X(TYPE_Q4_0) X(TYPE_Q4_1) X(TYPE_Q5_0) X(TYPE_Q5_1) X(TYPE_Q8_0)              \
        X(TYPE_IQ4_NL) X(TYPE_Q2_K) X(TYPE_Q3_K) X(TYPE_Q4_K) X(TYPE_Q5_K) X(TYPE_Q6_K) X(TYPE_IQ4_XS) X(TYPE_MXFP4)

// ---------------------------------------------------------------------------
// Decoding and matrix products.
// ---------------------------------------------------------------------------

template <int T> __global__ void dequantize_kernel(const uint8_t *w, size_t blocks, float *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = blocks * Layout<T>::elements;
    if (i >= total) return;
    size_t block = i / Layout<T>::elements;
    out[i] = decode<T>(w + block * Layout<T>::bytes, (int)(i % Layout<T>::elements));
}

// Products for a few tokens (decoding): one warp per row; lanes take runs of
// eight consecutive elements, so neighbouring lanes read neighbouring bytes.
// N tokens at once share each decoded weight.
#define MATVEC_WARPS 4
#define MATVEC_MAX_TOKENS 8

// Several products of one input share a launch: their rows are numbered
// one after another (product k has rows start[k] .. start[k + 1]).
#define MATVEC_PRODUCTS 8
struct MatvecProducts {
    const uint8_t *weights[MATVEC_PRODUCTS];
    float *out[MATVEC_PRODUCTS];
    int start[MATVEC_PRODUCTS + 1];
    int count;
};

// Waves per SIMD that an mmq_tile kernel is compiled for on AMD GPUs (the
// compiler then keeps to the registers that leave room for them; by itself
// it took nearly twice what the experts' kernels need, and ran fewer at
// once). CUDA has no such bound per SIMD: nothing there.
#if defined(ERTLM_HIP)
#define MMQ_WAVES(waves) __attribute__((amdgpu_waves_per_eu(waves)))
#else
#define MMQ_WAVES(waves)
#endif
// The largest second dimension of a grid (both platforms).
#define GRID_Y_MAX 65535
// Columns per step of mmq_tile (int8 matrix-core products).
#define MMQ_K 64
#define MMQ_PAD 16
// Threads of a block of mmq_tile's kernels.
#define MMQ_THREADS 256

// Products of one input with up to MATVEC_PRODUCTS matrices of one type for
// many tokens, in one launch: product k has rows[k] rows, which are rows
// row_start[k] .. of all, and row tiles tile_start[k] .. of all.
struct GemmProducts {
    const uint8_t *weights[MATVEC_PRODUCTS];
    float *out[MATVEC_PRODUCTS];
    int rows[MATVEC_PRODUCTS];
    int row_start[MATVEC_PRODUCTS + 1];
    int tile_start[MATVEC_PRODUCTS + 1];
    int count;
};

// SPLIT warps share a row, each taking every SPLIT-th run of columns (for
// few rows of many columns, which would otherwise leave the GPU idle).
// Copy `bytes` between device memory and pinned host memory that kernels can
// address, by the shader cores: downloads so, which then do not queue
// behind the copy engine's transfers (expert uploads on the side stream; see
// ertlm_gpu_download_many), and on HIP every copy to or from pinned memory
// (see copy_pinned). 16 bytes at a time when both ends and the size allow.
__global__ void copy_kernel(const uint8_t *from, uint8_t *to, size_t bytes) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t first = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool wide = ((uintptr_t)from % 16 == 0) && ((uintptr_t)to % 16 == 0) && bytes % 16 == 0;
    if (wide) {
        for (size_t i = first; i < bytes / 16; i += stride) ((uint4 *)to)[i] = ((const uint4 *)from)[i];
        return;
    }
    // Both ends equally misaligned: bytes up to a 16-byte boundary, then 16
    // at a time, then the rest; else byte by byte.
    size_t head = (16 - (uintptr_t)from % 16) % 16;
    if ((uintptr_t)from % 16 == (uintptr_t)to % 16 && bytes >= head + 16) {
        size_t body = (bytes - head) / 16;
        for (size_t i = first; i < head; i += stride) to[i] = from[i];
        const uint4 *f = (const uint4 *)(from + head);
        uint4 *t = (uint4 *)(to + head);
        for (size_t i = first; i < body; i += stride) t[i] = f[i];
        for (size_t i = head + body * 16 + first; i < bytes; i += stride) to[i] = from[i];
    } else {
        for (size_t i = first; i < bytes; i += stride) to[i] = from[i];
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

template <int T, int N, int RUN, int SPLIT, bool HYPER = false>
__global__ void matvec_kernel(MatvecProducts p, int columns, size_t row_bytes, const float *x, int n) {
    __shared__ float partial[MATVEC_WARPS][N];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = blockIdx.x * (MATVEC_WARPS / SPLIT) + warp / SPLIT;
    int part = warp % SPLIT;
    bool active = row < p.start[p.count];
    int k = 0;
    while (k + 1 < p.count && row >= p.start[k + 1]) ++k;
    float sums[N];
#pragma unroll
    for (int t = 0; t < N; ++t) sums[t] = 0.0f;
    if (active) {
        const uint8_t *weights = p.weights[k] + (size_t)(row - p.start[k]) * row_bytes;
        for (int start = (part * 32 + lane) * RUN; start < columns; start += 32 * RUN * SPLIT) {
            const uint8_t *block = weights + (size_t)(start / Layout<T>::elements) * Layout<T>::bytes;
            int within = start % Layout<T>::elements;
            float values[8];
            if (RUN == 8) {
                decode8<T>(block, within, values);
            } else {
                values[0] = decode<T>(block, within);
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t < n) {
                    const float *xs = x + (size_t)t * columns + start;
#pragma unroll
                    for (int e = 0; e < RUN; ++e) sums[t] += values[e] * xs[e];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t)
        for (int mask = 16; mask > 0; mask >>= 1) sums[t] += ERTLM_SHFL_XOR(sums[t], mask);
    if (SPLIT > 1) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < N; ++t) partial[warp][t] = sums[t];
        }
        __syncthreads();
        if (part != 0) return;
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float s = 0.0f;
            for (int q = 0; q < SPLIT; ++q) s += partial[warp + q][t];
            sums[t] = s;
        }
    }
    if (!active || lane != 0) return;
    int rows = p.start[k + 1] - p.start[k];
#pragma unroll
    for (int t = 0; t < N; ++t) {
        if (t < n) {
            float value = sums[t];
            if (HYPER) {
                value *= 1.0f / (float)(p.start[2] - p.start[1]);
                if (k == 0) value = silu(value);
            }
            p.out[k][(size_t)t * rows + (row - p.start[k])] = value;
        }
    }
}

// As matvec_kernel with one warp per R rows: each run of the inputs is read
// once for the R rows, which saves most of the reading of the inputs when
// there are several tokens (every row reads all of them).
template <int T, int N, int RUN, int R>
__global__ void matvec_rows_kernel(MatvecProducts p, int columns, size_t row_bytes, const float *x, int n) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int first = (blockIdx.x * MATVEC_WARPS + warp) * R;
    int total = p.start[p.count];
    const uint8_t *weights[R];
    int product[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = min(first + r, total - 1);
        int k = 0;
        while (k + 1 < p.count && row >= p.start[k + 1]) ++k;
        product[r] = k;
        weights[r] = p.weights[k] + (size_t)(row - p.start[k]) * row_bytes;
    }
    float sums[R][N];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < N; ++t) sums[r][t] = 0.0f;
    if (first < total) {
        for (int start = lane * RUN; start < columns; start += 32 * RUN) {
            float xs[N][RUN];
#pragma unroll
            for (int t = 0; t < N; ++t)
#pragma unroll
                for (int e = 0; e < RUN; ++e) xs[t][e] = t < n ? x[(size_t)t * columns + start + e] : 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t *block = weights[r] + (size_t)(start / Layout<T>::elements) * Layout<T>::bytes;
                int within = start % Layout<T>::elements;
                float values[8];
                if (RUN == 8) {
                    decode8<T>(block, within, values);
                } else {
                    values[0] = decode<T>(block, within);
                }
#pragma unroll
                for (int t = 0; t < N; ++t)
#pragma unroll
                    for (int e = 0; e < RUN; ++e) sums[r][t] += values[e] * xs[t][e];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < N; ++t)
            for (int mask = 16; mask > 0; mask >>= 1) sums[r][t] += ERTLM_SHFL_XOR(sums[r][t], mask);
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = first + r, k = product[r];
        if (row >= total) continue;
        int rows = p.start[k + 1] - p.start[k];
#pragma unroll
        for (int t = 0; t < N; ++t)
            if (t < n) p.out[k][(size_t)t * rows + (row - p.start[k])] = sums[r][t];
    }
}

// Products for many tokens (prompts): 128 rows x 128 tokens per block, 32
// columns per step, weights decoded into shared memory; each of 256 threads
// computes 8 x 8 results.
#define TILE 128
#define TILE_K 32
#define MICRO 8

template <int T>
__global__ void gemm_kernel(const uint8_t *w, int rows, int columns, size_t row_bytes, const float *x, int n,
                            float *out) {
    __shared__ float ws[TILE][TILE_K + 1];
    __shared__ float xs[TILE][TILE_K + 1];
    int row0 = blockIdx.x * TILE, token0 = blockIdx.y * TILE;
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    float acc[MICRO][MICRO];
#pragma unroll
    for (int i = 0; i < MICRO; ++i)
#pragma unroll
        for (int j = 0; j < MICRO; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < columns; k0 += TILE_K) {
        // Weights: runs of eight elements (one decode8 each) when the type
        // has blocks; element by element otherwise.
        if (Layout<T>::elements > 1) {
            for (int i = threadIdx.x; i < TILE * TILE_K / 8; i += blockDim.x) {
                int r = i / (TILE_K / 8), k = (i % (TILE_K / 8)) * 8;
                int row = row0 + r, column = k0 + k;
                float values[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row < rows && column < columns) {
                    const uint8_t *block =
                        w + (size_t)row * row_bytes + (size_t)(column / Layout<T>::elements) * Layout<T>::bytes;
                    // This fallback also handles odd byte offsets/strides.
                    if constexpr (T == TYPE_Q8_0) {
                        float d = load_f16(block);
#pragma unroll
                        for (int j = 0; j < 8; ++j) values[j] = d * (float)(int8_t)block[2 + column % 32 + j];
                    } else {
                        decode8<T>(block, column % Layout<T>::elements, values);
                    }
                }
                for (int j = 0; j < 8; ++j) ws[r][k + j] = values[j];
            }
        } else {
            for (int i = threadIdx.x; i < TILE * TILE_K; i += blockDim.x) {
                int r = i / TILE_K, k = i % TILE_K;
                int row = row0 + r, column = k0 + k;
                ws[r][k] = (row < rows && column < columns) ? decode<T>(w + (size_t)row * row_bytes + (size_t)column * Layout<T>::bytes, 0) : 0.0f;
            }
        }
        for (int i = threadIdx.x; i < TILE * TILE_K; i += blockDim.x) {
            int r = i / TILE_K, k = i % TILE_K;
            int token = token0 + r, column = k0 + k;
            xs[r][k] = (token < n && column < columns) ? x[(size_t)token * columns + column] : 0.0f;
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < TILE_K; ++k) {
            float a[MICRO], b[MICRO];
            // Rows ty, ty + 16, ...: neighbouring threads read neighbouring rows.
#pragma unroll
            for (int i = 0; i < MICRO; ++i) a[i] = ws[ty + 16 * i][k];
#pragma unroll
            for (int j = 0; j < MICRO; ++j) b[j] = xs[tx + 16 * j][k];
#pragma unroll
            for (int i = 0; i < MICRO; ++i)
#pragma unroll
                for (int j = 0; j < MICRO; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < MICRO; ++i) {
        int row = row0 + ty + 16 * i;
        for (int j = 0; j < MICRO; ++j) {
            int token = token0 + tx + 16 * j;
            if (row < rows && token < n) out[(size_t)token * rows + row] = acc[i][j];
        }
    }
}

// Products for many tokens on matrix cores (RDNA 4: gfx1200, gfx1201):
// 128 rows x 64 tokens per block of eight waves, 32 columns per step. The
// weights are decoded to f16 in shared memory and the activations rounded
// to f16 (as llama.cpp's BLAS path does); products accumulate in f32.
// Each wave computes 32 rows x 32 tokens as 2 x 2 tiles of 16 x 16.
//
// The registers of a 16 x 16 x 16 product (wave32, gfx12): lane l holds
// for A (rows x k) row l % 16 at k = 8 (l / 16) .. +8; for B (k x tokens)
// token l % 16 at the same k; for the result token l % 16 at rows
// 8 (l / 16) .. +8.
#define WMMA_ROWS 128
#define WMMA_TOKENS 64
// Tokens of a block of the dense int8 products (mmq_gemm_kernel) of at
// least MMQ_DENSE_ROWS rows: 128 on RDNA 4, where a block's weights then
// serve twice the tokens (measured on an RX 9060 XT by 4096 tokens:
// 12288 x 2048 5.04 to 4.59 ms, 8192 x 2048 3.43 to 3.11, 2048 x 4096 1.99
// to 1.80, 4096 x 14336 by 512 1.80 to 1.57; llama.cpp's int8 kernel, for
// reference, 46 TFLOPS on the last, 38 for these blocks); CUDA's mmq_tile
// takes WMMA_TOKENS.
#define MMQ_DENSE_ROWS 1024
#if defined(ERTLM_CUDA)
#define MMQ_DENSE_TOKENS WMMA_TOKENS
#else
#define MMQ_DENSE_TOKENS 128
#endif
#define WMMA_K 32
#define WMMA_PAD 8

// The power of 2 (as its exponent) that a row of largest magnitude m is
// divided by to be held as f16 on the matrix cores: its largest magnitude
// then lies in [2^13, 2^14), so that no value overflows f16 and the large
// ones keep f16's precision, however large or small the row. 0 for a row of
// zeros or one holding infinities or NaN (which stay as they are). A row
// below about 2^-114 would need a factor past f32's range (its values
// infinite, its zeros NaN): it is scaled as far as f32 goes.
__device__ __forceinline__ int half_exponent(float m) {
    int exponent = 0;
    if (m > 0.0f && m < INFINITY) frexpf(m / 16384.0f, &exponent);
    return exponent < -100 ? -100 : exponent;
}

// The largest magnitude of `columns` values at row (a multiple of 4,
// 16-byte aligned), over one block of 256 threads (in every thread).
__device__ float block_row_max(const float *row, int columns) {
    __shared__ float most[8];
    float m = 0.0f;
    for (int c = threadIdx.x * 4; c < columns; c += 256 * 4) {
        float4 v = *(const float4 *)(row + c);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) m = fmaxf(m, ERTLM_SHFL_XOR(m, mask));
    if (threadIdx.x % 32 == 0) most[threadIdx.x / 32] = m;
    __syncthreads();
    m = most[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, most[i]);
    return m;
}

// scale[r] = 2^half_exponent of row r of x (rows of `columns` f32, a
// multiple of 4, 16-byte aligned): one block of 256 threads per row.
__global__ __launch_bounds__(256) void row_scale_kernel(const float *x, int columns, float *scale) {
    float m = block_row_max(x + (size_t)blockIdx.x * columns, columns);
    if (threadIdx.x == 0) scale[blockIdx.x] = ldexpf(1.0f, half_exponent(m));
}

// CUDA's int8 matrix instructions (mma.sync m16n8k32, sm_80 and later),
// which the Q8_0 products (mmq_tile) use there.
#if defined(ERTLM_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define ERTLM_MMA_SM80 1
#endif

#if defined(ERTLM_HIP) && (defined(__gfx1200__) || defined(__gfx1201__))
#define ERTLM_WMMA_GFX12 1
typedef _Float16 wmma_half8 __attribute__((ext_vector_type(8)));
typedef float wmma_float8 __attribute__((ext_vector_type(8)));
#endif

// Whether the code the device runs holds the kernels of its matrix
// instructions. Their bodies are compiled only for the architectures that
// have the instructions (the two macros above), but a device also runs code
// compiled for an older one, and a kernel without its body does nothing and
// reports nothing: what the device could do does not say what the host may
// launch (see ertlm_gpu_create).
__global__ void matrix_kernels_probe(int *compiled) {
#if defined(ERTLM_MMA_SM80) || defined(ERTLM_WMMA_GFX12)
    *compiled = 1;
#else
    *compiled = 0;
#endif
}

#if defined(ERTLM_WMMA_GFX12)
// One block's tile: MATS matrices of `rows` rows of `columns` values (one
// row size), rows row0 .. +128, against up to 64 input vectors (`input(t)`
// gives vector t, or NULL past the last), each multiplied by `inverse(t)` as
// it is converted to f16 (see half_exponent; 1 where it is known to fit);
// `store(t, r, values)` receives the MATS results of row r for vector t
// (still multiplied by it).
template <int T, int MATS, typename Input, typename Inverse, typename Store>
__device__ __forceinline__ void wmma_tile(const uint8_t *const *w, int rows, int columns, size_t row_bytes, int row0,
                                          Input input, Inverse inverse, Store store) {
    __shared__ __attribute__((aligned(16))) _Float16 ws[MATS][WMMA_ROWS][WMMA_K + WMMA_PAD];
    __shared__ __attribute__((aligned(16))) _Float16 xs[WMMA_TOKENS][WMMA_K + WMMA_PAD];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int warp_rows = (warp % 4) * 32, warp_tokens = (warp / 4) * 32;
    wmma_float8 acc[MATS][2][2];
#pragma unroll
    for (int m = 0; m < MATS; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) acc[m][i][j] = (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < columns; k0 += WMMA_K) {
        for (int i = threadIdx.x; i < MATS * WMMA_ROWS * WMMA_K / 8; i += blockDim.x) {
            int m = i / (WMMA_ROWS * WMMA_K / 8), rest = i % (WMMA_ROWS * WMMA_K / 8);
            int r = rest / (WMMA_K / 8), k = (rest % (WMMA_K / 8)) * 8;
            int row = row0 + r, column = k0 + k;
            float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (row < rows) {
                const uint8_t *block =
                    w[m] + (size_t)row * row_bytes + (size_t)(column / Layout<T>::elements) * Layout<T>::bytes;
                decode8<T>(block, column % Layout<T>::elements, v);
            }
            wmma_half8 h;
#pragma unroll
            for (int e = 0; e < 8; ++e) h[e] = (_Float16)v[e];
            *(wmma_half8 *)&ws[m][r][k] = h;
        }
        for (int i = threadIdx.x; i < WMMA_TOKENS * WMMA_K / 8; i += blockDim.x) {
            int t = i / (WMMA_K / 8), k = (i % (WMMA_K / 8)) * 8;
            const float *row = input(t);
            wmma_half8 h = (wmma_half8){0, 0, 0, 0, 0, 0, 0, 0};
            if (row != NULL) {
                const float4 *p = (const float4 *)(row + k0 + k);
                float4 a = p[0], b = p[1];
                float s = inverse(t);
                h = (wmma_half8){(_Float16)(a.x * s), (_Float16)(a.y * s), (_Float16)(a.z * s), (_Float16)(a.w * s),
                                 (_Float16)(b.x * s), (_Float16)(b.y * s), (_Float16)(b.z * s), (_Float16)(b.w * s)};
            }
            *(wmma_half8 *)&xs[t][k] = h;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < WMMA_K; kk += 16) {
            int k = kk + 8 * (lane / 16);
            wmma_half8 b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = *(const wmma_half8 *)&xs[warp_tokens + j * 16 + lane % 16][k];
#pragma unroll
            for (int m = 0; m < MATS; ++m)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    wmma_half8 a = *(const wmma_half8 *)&ws[m][warp_rows + i * 16 + lane % 16][k];
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        acc[m][i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[j], acc[m][i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int t = warp_tokens + j * 16 + lane % 16;
            int first = row0 + warp_rows + i * 16 + 8 * (lane / 16);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float values[MATS];
#pragma unroll
                for (int m = 0; m < MATS; ++m) values[m] = acc[m][i][j][e];
                if (first + e < rows) store(t, first + e, values);
            }
        }
}
#endif

// A row of activations quantized for mmq_tile: `columns` int8 values and an
// f32 scale per 32 (NULL: a row of zeros).
struct QRow {
    const int8_t *q;
    const float *d;
};

// x (n rows of `columns` f32, a multiple of 32) as int8 values q (n rows of
// `columns`) with an f32 scale d per 32 (n rows of columns / 32), the scale
// being the largest magnitude over 127, values rounded to the nearest (ties
// to even) as the CPU's 8-bit activations. Four threads
// per 32 values.
__global__ void quantize_rows_kernel(const float *x, size_t values, int8_t *q, float *d) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    bool in = i < values;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (in) {
        const float4 *p = (const float4 *)(x + i);
        float4 a = p[0], b = p[1];
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(v[e]));
    amax = fmaxf(amax, ERTLM_SHFL_XOR(amax, 1));
    amax = fmaxf(amax, ERTLM_SHFL_XOR(amax, 2));
    float scale = amax / 127.0f, inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
    unsigned packed[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        // Ties to even, and NaN as 0, as the CPU's quantization.
        float r = rintf(v[e] * inverse);
        int q = r == r ? (int)r : 0;
        packed[e / 4] |= ((unsigned)q & 0xffu) << (8 * (e % 4));
    }
    if (!in) return;
    *(uint2 *)(q + i) = make_uint2(packed[0], packed[1]);
    if (i % 32 == 0) d[i / 32] = scale;
}

#if defined(ERTLM_WMMA_GFX12)
typedef int wmma_int2 __attribute__((ext_vector_type(2)));
typedef int wmma_int8 __attribute__((ext_vector_type(8)));
#endif

// wmma_tile for Q8_0 weights on the int8 matrix cores (as llama.cpp's MMQ):
// the weights' int8 values go to shared memory as they are; the activations
// come quantized (QRow: int8 values with an f32 scale per 32, see
// quantize_rows_kernel), and each 32 columns' int32 products are scaled by
// the weight's and the activation's scales. 64 columns per step.

// A Q8_0 block (an f16 scale, then 32 int8 values: 34 bytes) read with
// 4-byte loads. Blocks are at least 2-byte aligned, so the values start on
// a multiple of 4 or 2 bytes past one; both take the same instructions
// (neighbouring threads read neighbouring blocks, which alternate): eight
// words from the multiple of 4 at or below the values, shifted by 0 or 16
// bits, and in the second case the last 2 bytes from a 2-byte read. Never
// reads past the block's 34 bytes.
struct QBlock {
    uint4 low, high;  // the 32 values
    float d;          // the scale

    __device__ static QBlock zero() {
        QBlock q;
        q.low = make_uint4(0, 0, 0, 0);
        q.high = make_uint4(0, 0, 0, 0);
        q.d = 0.0f;
        return q;
    }

    __device__ static QBlock read(const uint8_t *block) {
        const uint8_t *values = block + 2;
        const unsigned *words = (const unsigned *)((uintptr_t)values & ~(uintptr_t)3);
        unsigned shift = (unsigned)((uintptr_t)values & 3) * 8;
        unsigned w[9];
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = words[k];
        // Read whether or not it is needed (the block's last 2 bytes): a
        // read under a condition is compiled as a branch around it with a
        // wait for every read in flight (measured: the dense products 10%
        // slower).
        unsigned tail = *(const unsigned short *)(block + 32);
        w[8] = shift != 0 ? tail : 0u;
        unsigned v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = (unsigned)((((unsigned long long)w[k + 1] << 32) | w[k]) >> shift);
        QBlock q;
        q.low = make_uint4(v[0], v[1], v[2], v[3]);
        q.high = make_uint4(v[4], v[5], v[6], v[7]);
        unsigned short scale = *(const unsigned short *)block;
        __half h;
        memcpy(&h, &scale, sizeof(h));
        q.d = __half2float(h);
        return q;
    }
};

// Shared memory of mmq_tile: the steps' weights and activations, and after
// the last step the results of MMQ_STAGE_TOKENS tokens at a time (rows
// padded by MMQ_STAGE_PAD floats against bank conflicts), in the same bytes.
#define MMQ_STAGE_TOKENS 16
#define MMQ_STAGE_PAD 4
template <int MATS, int TOKENS>
union alignas(16) MMQShared {
    struct {
        int8_t wq[MATS][WMMA_ROWS][MMQ_K + MMQ_PAD];
        float wd[MATS][MMQ_K / 32][WMMA_ROWS];
        int8_t xq[TOKENS][MMQ_K + MMQ_PAD];
        float xd[TOKENS][MMQ_K / 32];
    } steps;
    float results[MATS][MMQ_STAGE_TOKENS][WMMA_ROWS + MMQ_STAGE_PAD];
};

// The staged results of tokens first .. first + MMQ_STAGE_TOKENS - 1 (see
// MMQShared) to `store`, rows below `rows` only: thread i of the block takes
// rows i, i + MMQ_THREADS, ... of the tile counted token by token, so that
// neighbouring threads store neighbouring rows of one token.
template <int MATS, typename Store>
__device__ __forceinline__ void mmq_store_results(const float (&results)[MATS][MMQ_STAGE_TOKENS][WMMA_ROWS + MMQ_STAGE_PAD],
                                                  int first, int rows, int row0, Store &store) {
    for (int i = threadIdx.x; i < MMQ_STAGE_TOKENS * WMMA_ROWS; i += MMQ_THREADS) {
        int t = i / WMMA_ROWS, r = i % WMMA_ROWS;
        if (row0 + r >= rows) continue;
        float values[MATS];
#pragma unroll
        for (int m = 0; m < MATS; ++m) values[m] = results[m][t][r];
        store(first + t, row0 + r, values);
    }
}

#if defined(ERTLM_WMMA_GFX12)
template <int MATS, bool AHEAD, bool BLOCKS, int TOKENS = WMMA_TOKENS, typename Input, typename Store>
__device__ __forceinline__ void mmq_tile(const uint8_t *const *w, int rows, int columns, size_t row_bytes, int row0,
                                         Input input, Store store) {
    __shared__ MMQShared<MATS, TOKENS> shared;
    auto &wq = shared.steps.wq;
    auto &wd = shared.steps.wd;
    auto &xq = shared.steps.xq;
    auto &xd = shared.steps.xd;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // Each of the 8 waves: 32 rows by TOKENS / 2 tokens, TJ tiles of 16.
    constexpr int TJ = TOKENS / 32;
    int warp_rows = (warp % 4) * 32, warp_tokens = (warp / 4) * (TOKENS / 2);
    int half = lane / 16;
    wmma_float8 acc[MATS][2][TJ];
#pragma unroll
    for (int m = 0; m < MATS; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < TJ; ++j) acc[m][i][j] = (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0};
    // With AHEAD, each step's weights and activations are read into
    // registers while the step before computes (one block of MMQ_THREADS
    // threads), then stored to shared memory: the reads' latency hides
    // behind the matrix instructions instead of stalling every step. It
    // takes registers: worth it where the kernel has them to spare (the
    // experts' gate and up products gained 3%, their down products
    // nothing). Weights are read a whole block per item with BLOCKS (fewer,
    // wider loads), else in runs of 8 values (each load instruction of a
    // wave covers fewer rows; once faster for the experts' down matrices,
    // while their results were stored a value per thread, now slower).
    constexpr int W_PER_ROW = BLOCKS ? MMQ_K / 32 : MMQ_K / 8;
    constexpr int W_RUNS = MATS * WMMA_ROWS * W_PER_ROW / MMQ_THREADS;
    constexpr int X_RUNS = TOKENS * (MMQ_K / 8) / MMQ_THREADS;
    // Item i of a step, read from memory and put in shared memory: a whole
    // Q8_0 block of weights (32 values and the scale; MMQ_K / 32 per row of
    // each matrix), and a run of 8 activations (MMQ_K / 8 per token).
    // A weight item: a block (BLOCKS) or the run `within` of one (its
    // values in low.x and low.y).
    auto read_weights = [&](int i, int k0, int blocks, QBlock &q) {
        int m = i / (WMMA_ROWS * W_PER_ROW), rest = i % (WMMA_ROWS * W_PER_ROW);
        int r = rest / W_PER_ROW, item = rest % W_PER_ROW;
        int b = BLOCKS ? item : item / 4, within = BLOCKS ? 0 : (item % 4) * 8;
        int row = row0 + r;
        q = QBlock::zero();
        if (row < rows && b < blocks) {
            const uint8_t *block = w[m] + (size_t)row * row_bytes + (size_t)(k0 / 32 + b) * 34;
            if (BLOCKS) {
                q = QBlock::read(block);
            } else {
                const unsigned short *h = (const unsigned short *)(block + 2 + within);
                q.low.x = (unsigned)h[0] | ((unsigned)h[1] << 16);
                q.low.y = (unsigned)h[2] | ((unsigned)h[3] << 16);
                q.d = __half2float(*(const __half *)block);
            }
        }
    };
    auto put_weights = [&](int i, const QBlock &q) {
        int m = i / (WMMA_ROWS * W_PER_ROW), rest = i % (WMMA_ROWS * W_PER_ROW);
        int r = rest / W_PER_ROW, item = rest % W_PER_ROW;
        int b = BLOCKS ? item : item / 4, within = BLOCKS ? 0 : (item % 4) * 8;
        if (BLOCKS) {
            *(uint4 *)&wq[m][r][b * 32] = q.low;
            *(uint4 *)&wq[m][r][b * 32 + 16] = q.high;
        } else {
            *(uint2 *)&wq[m][r][b * 32 + within] = make_uint2(q.low.x, q.low.y);
        }
        if (within == 0) wd[m][b][r] = q.d;
    };
    auto read_inputs = [&](int i, int k0, int blocks, uint2 &q, float &d) {
        int t = i / (MMQ_K / 8), run = i % (MMQ_K / 8), b = run / 4, within = (run % 4) * 8;
        QRow row = input(t);
        q = make_uint2(0, 0);
        d = 0.0f;
        if (row.q != NULL && b < blocks) {
            q = *(const uint2 *)(row.q + k0 + b * 32 + within);
            d = row.d[k0 / 32 + b];
        }
    };
    auto put_inputs = [&](int i, uint2 q, float d) {
        int t = i / (MMQ_K / 8), run = i % (MMQ_K / 8), b = run / 4, within = (run % 4) * 8;
        *(uint2 *)&xq[t][b * 32 + within] = q;
        if (within == 0) xd[t][b] = d;
    };
    // AHEAD: the next step's runs, read while this step computes.
    QBlock w_next[AHEAD ? W_RUNS : 1];
    uint2 x_next[AHEAD ? X_RUNS : 1];
    float xd_next[AHEAD ? X_RUNS : 1];
    auto read_ahead = [&](int k0) {
        int blocks = min(MMQ_K / 32, (columns - k0) / 32);
#pragma unroll
        for (int u = 0; u < (AHEAD ? W_RUNS : 0); ++u) read_weights(threadIdx.x + u * MMQ_THREADS, k0, blocks, w_next[u]);
#pragma unroll
        for (int u = 0; u < (AHEAD ? X_RUNS : 0); ++u) read_inputs(threadIdx.x + u * MMQ_THREADS, k0, blocks, x_next[u], xd_next[u]);
    };
    if (AHEAD) read_ahead(0);
    for (int k0 = 0; k0 < columns; k0 += MMQ_K) {
        int blocks = min(MMQ_K / 32, (columns - k0) / 32);
        if (AHEAD) {
#pragma unroll
            for (int u = 0; u < W_RUNS; ++u) put_weights(threadIdx.x + u * MMQ_THREADS, w_next[u]);
#pragma unroll
            for (int u = 0; u < X_RUNS; ++u) put_inputs(threadIdx.x + u * MMQ_THREADS, x_next[u], xd_next[u]);
        } else {
            // Straight into shared memory (fewer registers).
            for (int i = threadIdx.x; i < MATS * WMMA_ROWS * W_PER_ROW; i += MMQ_THREADS) {
                QBlock q;
                read_weights(i, k0, blocks, q);
                put_weights(i, q);
            }
            for (int i = threadIdx.x; i < TOKENS * (MMQ_K / 8); i += MMQ_THREADS) {
                uint2 q;
                float d;
                read_inputs(i, k0, blocks, q, d);
                put_inputs(i, q, d);
            }
        }
        __syncthreads();
        if (AHEAD && k0 + MMQ_K < columns) read_ahead(k0 + MMQ_K);
        for (int b = 0; b < blocks; ++b) {
            wmma_int2 bq[TJ][2];
            float dx[TJ];
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                int t = warp_tokens + j * 16 + lane % 16;
                dx[j] = xd[t][b];
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) bq[j][kk] = *(const wmma_int2 *)&xq[t][b * 32 + kk * 16 + 8 * half];
            }
#pragma unroll
            for (int m = 0; m < MATS; ++m)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int r = warp_rows + i * 16;
                    wmma_int2 aq[2];
#pragma unroll
                    for (int kk = 0; kk < 2; ++kk)
                        aq[kk] = *(const wmma_int2 *)&wq[m][r + lane % 16][b * 32 + kk * 16 + 8 * half];
                    float dw[8];
                    *(float4 *)&dw[0] = *(const float4 *)&wd[m][b][r + 8 * half];
                    *(float4 *)&dw[4] = *(const float4 *)&wd[m][b][r + 8 * half + 4];
#pragma unroll
                    for (int j = 0; j < TJ; ++j) {
                        wmma_int8 product = (wmma_int8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                        for (int kk = 0; kk < 2; ++kk)
                            product = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aq[kk], true, bq[j][kk],
                                                                                       product, false);
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[m][i][j][e] += (float)product[e] * (dw[e] * dx[j]);
                    }
                }
        }
        __syncthreads();
    }
    // The results, MMQ_STAGE_TOKENS tokens at a time, through shared memory
    // (the steps' buffers, free after the loop's last barrier): stored by
    // the waves holding them, then handed to `store` with neighbouring
    // threads on neighbouring rows of a token, so that a wave's stores
    // cover whole cache lines instead of a line per thread.
    for (int group = 0; group < TOKENS / MMQ_STAGE_TOKENS; ++group) {
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
            if (warp_tokens / 16 + j != group) continue;
#pragma unroll
            for (int m = 0; m < MATS; ++m)
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        shared.results[m][lane % 16][warp_rows + i * 16 + 8 * half + e] = acc[m][i][j][e];
        }
        __syncthreads();
        mmq_store_results<MATS>(shared.results, group * MMQ_STAGE_TOKENS, rows, row0, store);
        __syncthreads();
    }
}
#elif defined(ERTLM_MMA_SM80)
// mmq_tile on CUDA's int8 matrix instructions: the same tile, shared-memory
// layout, loading and scaling as the RDNA 4 version above (without reading
// ahead); each warp's 32 rows by 32 tokens are 2 x 4 products of 16 x 8
// (mma.sync m16n8k32: in lane l, group g = l / 4 and q = l % 4, A holds
// rows g and g + 8 at columns 4q.. and 16 + 4q.., B tokens g at the same
// columns, and the result rows g and g + 8 at tokens 2q and 2q + 1).
// Blocks of WMMA_TOKENS tokens only.
template <int MATS, bool AHEAD, bool BLOCKS, int TOKENS = WMMA_TOKENS, typename Input, typename Store>
__device__ __forceinline__ void mmq_tile(const uint8_t *const *w, int rows, int columns, size_t row_bytes, int row0,
                                         Input input, Store store) {
    static_assert(TOKENS == WMMA_TOKENS, "CUDA's mmq_tile takes blocks of WMMA_TOKENS tokens");
    __shared__ MMQShared<MATS, TOKENS> shared;
    auto &wq = shared.steps.wq;
    auto &wd = shared.steps.wd;
    auto &xq = shared.steps.xq;
    auto &xd = shared.steps.xd;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int warp_rows = (warp % 4) * 32, warp_tokens = (warp / 4) * 32;
    int group = lane / 4, quad = lane % 4;
    float acc[MATS][2][4][4];
#pragma unroll
    for (int m = 0; m < MATS; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[m][i][j][e] = 0.0f;
    constexpr int W_PER_ROW = BLOCKS ? MMQ_K / 32 : MMQ_K / 8;
    constexpr int W_RUNS = MATS * WMMA_ROWS * W_PER_ROW / MMQ_THREADS;
    constexpr int X_RUNS = WMMA_TOKENS * (MMQ_K / 8) / MMQ_THREADS;
    // Item i of a step, read from memory and put in shared memory: a whole
    // Q8_0 block of weights (32 values and the scale; MMQ_K / 32 per row of
    // each matrix), and a run of 8 activations (MMQ_K / 8 per token).
    // A weight item: a block (BLOCKS) or the run `within` of one (its
    // values in low.x and low.y).
    auto read_weights = [&](int i, int k0, int blocks, QBlock &q) {
        int m = i / (WMMA_ROWS * W_PER_ROW), rest = i % (WMMA_ROWS * W_PER_ROW);
        int r = rest / W_PER_ROW, item = rest % W_PER_ROW;
        int b = BLOCKS ? item : item / 4, within = BLOCKS ? 0 : (item % 4) * 8;
        int row = row0 + r;
        q = QBlock::zero();
        if (row < rows && b < blocks) {
            const uint8_t *block = w[m] + (size_t)row * row_bytes + (size_t)(k0 / 32 + b) * 34;
            if (BLOCKS) {
                q = QBlock::read(block);
            } else {
                const unsigned short *h = (const unsigned short *)(block + 2 + within);
                q.low.x = (unsigned)h[0] | ((unsigned)h[1] << 16);
                q.low.y = (unsigned)h[2] | ((unsigned)h[3] << 16);
                q.d = __half2float(*(const __half *)block);
            }
        }
    };
    auto put_weights = [&](int i, const QBlock &q) {
        int m = i / (WMMA_ROWS * W_PER_ROW), rest = i % (WMMA_ROWS * W_PER_ROW);
        int r = rest / W_PER_ROW, item = rest % W_PER_ROW;
        int b = BLOCKS ? item : item / 4, within = BLOCKS ? 0 : (item % 4) * 8;
        if (BLOCKS) {
            *(uint4 *)&wq[m][r][b * 32] = q.low;
            *(uint4 *)&wq[m][r][b * 32 + 16] = q.high;
        } else {
            *(uint2 *)&wq[m][r][b * 32 + within] = make_uint2(q.low.x, q.low.y);
        }
        if (within == 0) wd[m][b][r] = q.d;
    };
    auto read_inputs = [&](int i, int k0, int blocks, uint2 &q, float &d) {
        int t = i / (MMQ_K / 8), run = i % (MMQ_K / 8), b = run / 4, within = (run % 4) * 8;
        QRow row = input(t);
        q = make_uint2(0, 0);
        d = 0.0f;
        if (row.q != NULL && b < blocks) {
            q = *(const uint2 *)(row.q + k0 + b * 32 + within);
            d = row.d[k0 / 32 + b];
        }
    };
    auto put_inputs = [&](int i, uint2 q, float d) {
        int t = i / (MMQ_K / 8), run = i % (MMQ_K / 8), b = run / 4, within = (run % 4) * 8;
        *(uint2 *)&xq[t][b * 32 + within] = q;
        if (within == 0) xd[t][b] = d;
    };
    for (int k0 = 0; k0 < columns; k0 += MMQ_K) {
        int blocks = min(MMQ_K / 32, (columns - k0) / 32);
        for (int i = threadIdx.x; i < MATS * WMMA_ROWS * W_PER_ROW; i += MMQ_THREADS) {
            QBlock q;
            read_weights(i, k0, blocks, q);
            put_weights(i, q);
        }
        for (int i = threadIdx.x; i < WMMA_TOKENS * (MMQ_K / 8); i += MMQ_THREADS) {
            uint2 q;
            float d;
            read_inputs(i, k0, blocks, q, d);
            put_inputs(i, q, d);
        }
        __syncthreads();
        for (int b = 0; b < blocks; ++b) {
            int k = b * 32 + quad * 4;
            unsigned bq[4][2];
            float dx[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int t = warp_tokens + j * 8;
                bq[j][0] = *(const unsigned *)&xq[t + group][k];
                bq[j][1] = *(const unsigned *)&xq[t + group][k + 16];
                dx[j][0] = xd[t + 2 * quad][b];
                dx[j][1] = xd[t + 2 * quad + 1][b];
            }
#pragma unroll
            for (int m = 0; m < MATS; ++m)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int r = warp_rows + i * 16 + group;
                    unsigned a0 = *(const unsigned *)&wq[m][r][k], a1 = *(const unsigned *)&wq[m][r + 8][k];
                    unsigned a2 = *(const unsigned *)&wq[m][r][k + 16], a3 = *(const unsigned *)&wq[m][r + 8][k + 16];
                    float d0 = wd[m][b][r], d1 = wd[m][b][r + 8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                            "{%8, %9}, {%0, %1, %2, %3};"
                            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bq[j][0]), "r"(bq[j][1]));
                        acc[m][i][j][0] += (float)c0 * (d0 * dx[j][0]);
                        acc[m][i][j][1] += (float)c1 * (d0 * dx[j][1]);
                        acc[m][i][j][2] += (float)c2 * (d1 * dx[j][0]);
                        acc[m][i][j][3] += (float)c3 * (d1 * dx[j][1]);
                    }
                }
        }
        __syncthreads();
    }
    // The results through shared memory, as in the RDNA 4 version.
    for (int stage = 0; stage < TOKENS / MMQ_STAGE_TOKENS; ++stage) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (warp_tokens / 16 + j / 2 != stage) continue;
#pragma unroll
            for (int m = 0; m < MATS; ++m)
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        shared.results[m][(j % 2) * 8 + 2 * quad + (e & 1)]
                                      [warp_rows + i * 16 + group + (e >= 2 ? 8 : 0)] = acc[m][i][j][e];
        }
        __syncthreads();
        mmq_store_results<MATS>(shared.results, stage * MMQ_STAGE_TOKENS, rows, row0, store);
        __syncthreads();
    }
}
#endif

template <int T>
__global__ __launch_bounds__(256) void wmma_gemm_kernel(const uint8_t *w, int rows, int columns, size_t row_bytes,
                                                        const float *x, const float *x_scale, int n, float *out) {
#if defined(ERTLM_WMMA_GFX12)
    int token0 = blockIdx.y * WMMA_TOKENS;
    const uint8_t *weights[1] = {w};
    wmma_tile<T, 1>(
        weights, rows, columns, row_bytes, blockIdx.x * WMMA_ROWS,
        [&](int t) -> const float * { return token0 + t < n ? x + (size_t)(token0 + t) * columns : NULL; },
        [&](int t) -> float { return 1.0f / x_scale[token0 + t]; },
        [&](int t, int r, const float *v) {
            if (token0 + t < n) out[(size_t)(token0 + t) * rows + r] = v[0] * x_scale[token0 + t];
        });
#endif
}

template <int T, int N, int RUN, int SPLIT, bool HYPER = false>
static void launch_matvec_as(ErtlmGpu *c, const MatvecProducts &p, int columns, size_t row_bytes, const float *x,
                             int n) {
    int rows = p.start[p.count];
    dim3 grid((rows + MATVEC_WARPS / SPLIT - 1) / (MATVEC_WARPS / SPLIT));
    matvec_kernel<T, N, RUN, SPLIT, HYPER><<<grid, 32 * MATVEC_WARPS, 0, c->stream>>>(p, columns, row_bytes, x, n);
}

// Rows per warp of matvec_rows_kernel, used from this many rows (with fewer,
// too few warps would be left to fill the GPU). Measured on an RX 9060 XT:
// 4 rows per warp read a 540 MB matrix at 312 GB/s against 269 for one, and
// halve the time of two tokens; 2 and 8 rows were slower.
#define MATVEC_ROWS 4
#define MATVEC_ROWS_FROM 2048

// The warps per row: more for few rows of many columns, which would
// otherwise leave most of the GPU idle (measured on an RX 9060 XT: one warp
// per row is best from about 512 rows, or for rows of under 2048 values).
static int matvec_split(int rows, int columns) {
    if (columns >= 2048 && rows < 128) return 4;
    if (columns >= 4096 && rows < 512) return 2;
    return 1;
}

template <int T, int N, int RUN>
static void launch_matvec_run(ErtlmGpu *c, const MatvecProducts &p, int columns, size_t row_bytes, const float *x,
                              int n) {
    int rows = p.start[p.count];
    if (rows >= MATVEC_ROWS_FROM) {
        // One K-quant block fills a warp. For a single input it is
        // cheaper to keep more rows in flight than to reuse that input.
        constexpr bool k_quant = T == TYPE_Q4_K || T == TYPE_Q5_K || T == TYPE_Q6_K;
        constexpr int r = N == 1 && k_quant ? 1 : MATVEC_ROWS;
        dim3 grid((rows + MATVEC_WARPS * r - 1) / (MATVEC_WARPS * r));
        matvec_rows_kernel<T, N, RUN, r><<<grid, 32 * MATVEC_WARPS, 0, c->stream>>>(p, columns, row_bytes, x, n);
        return;
    }
    switch (matvec_split(rows, columns)) {
    case 4: launch_matvec_as<T, N, RUN, 4>(c, p, columns, row_bytes, x, n); break;
    case 2: launch_matvec_as<T, N, RUN, 2>(c, p, columns, row_bytes, x, n); break;
    default: launch_matvec_as<T, N, RUN, 1>(c, p, columns, row_bytes, x, n); break;
    }
}

// Products of few tokens with short Q8_0 rows (at most MATVEC_SHORT_BLOCKS
// blocks): G lanes a row, each taking whole blocks, so that a row's sums
// need log2(G) exchanges instead of matvec_rows_kernel's 5 (which, with one
// pass over a row of 256 values, took most of its time: 8192 x 256 read at
// 86 GB/s).
#define MATVEC_SHORT_BLOCKS 16
template <int N, int G>
__device__ __forceinline__ void short_q8_dot(const uint8_t *weights, int columns, const float *x, int n, int sub,
                                              float (&sums)[N]) {
#pragma unroll
    for (int t = 0; t < N; ++t) sums[t] = 0.0f;
    int blocks = columns / 32;
    for (int b = sub; b < blocks; b += G) {
        QBlock q = QBlock::read(weights + (size_t)b * Layout<TYPE_Q8_0>::bytes);
        unsigned w[8] = {q.low.x, q.low.y, q.low.z, q.low.w, q.high.x, q.high.y, q.high.z, q.high.w};
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t < n) {
                const float4 *xs = (const float4 *)(x + (size_t)t * columns + b * 32);
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 v = xs[i];
                    s += (float)(int8_t)(w[i] & 0xFF) * v.x + (float)(int8_t)((w[i] >> 8) & 0xFF) * v.y +
                         (float)(int8_t)((w[i] >> 16) & 0xFF) * v.z + (float)(int8_t)(w[i] >> 24) * v.w;
                }
                sums[t] += s * q.d;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t)
        for (int mask = G / 2; mask > 0; mask >>= 1) sums[t] += ERTLM_SHFL_XOR(sums[t], mask);
}

template <int N, int G>
__global__ __launch_bounds__(32 * MATVEC_WARPS) void matvec_q8_short_kernel(MatvecProducts p, int columns,
                                                                            size_t row_bytes, const float *x, int n) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = (blockIdx.x * MATVEC_WARPS + warp) * (32 / G) + lane / G;
    int sub = lane % G;
    int total = p.start[p.count];
    bool active = row < total;
    int r = active ? row : total - 1;
    int k = 0;
    while (k + 1 < p.count && r >= p.start[k + 1]) ++k;
    const uint8_t *weights = p.weights[k] + (size_t)(r - p.start[k]) * row_bytes;
    float sums[N];
    short_q8_dot<N, G>(weights, columns, x, n, sub, sums);
    if (!active || sub != 0) return;
    int rows = p.start[k + 1] - p.start[k];
#pragma unroll
    for (int t = 0; t < N; ++t)
        if (t < n) p.out[k][(size_t)t * rows + (r - p.start[k])] = sums[t];
}

template <int N>
static void launch_matvec_short(ErtlmGpu *c, const MatvecProducts &p, int columns, size_t row_bytes, const float *x,
                                int n) {
    int rows = p.start[p.count], blocks = columns / 32;
#define SHORT(G)                                                                                                       \
    matvec_q8_short_kernel<N, G><<<(rows + MATVEC_WARPS * (32 / G) - 1) / (MATVEC_WARPS * (32 / G)), 32 * MATVEC_WARPS, \
                                   0, c->stream>>>(p, columns, row_bytes, x, n)
    if (blocks <= 4) SHORT(4);
    else if (blocks <= 8) SHORT(8);
    else SHORT(16);
#undef SHORT
}

// Whether matvec_q8_short_kernel takes these products.
static bool matvec_short(int type, int columns, const float *x, int n) {
    return type == TYPE_Q8_0 && columns % 32 == 0 && columns / 32 <= MATVEC_SHORT_BLOCKS && n <= 4 &&
           (uintptr_t)x % 16 == 0;
}

template <int T>
static int launch_matvec(ErtlmGpu *c, const MatvecProducts &p, int columns, size_t row_bytes, const float *x, int n) {
    bool v8 = true;
    for (int k = 0; k < p.count; ++k) v8 = v8 && vector8<T>(p.weights[k], columns, row_bytes);
    if (v8 && matvec_short(T, columns, x, n)) {
        switch (n) {
        case 1: launch_matvec_short<1>(c, p, columns, row_bytes, x, n); break;
        case 2: launch_matvec_short<2>(c, p, columns, row_bytes, x, n); break;
        default: launch_matvec_short<4>(c, p, columns, row_bytes, x, n); break;
        }
        LAUNCHED();
        return 0;
    }
    // Kernels for 1 to 4 tokens exactly, and up to 8.
    if (v8) {
        switch (n) {
        case 1: launch_matvec_run<T, 1, 8>(c, p, columns, row_bytes, x, n); break;
        case 2: launch_matvec_run<T, 2, 8>(c, p, columns, row_bytes, x, n); break;
        case 3: launch_matvec_run<T, 3, 8>(c, p, columns, row_bytes, x, n); break;
        case 4: launch_matvec_run<T, 4, 8>(c, p, columns, row_bytes, x, n); break;
        default: launch_matvec_run<T, MATVEC_MAX_TOKENS, 8>(c, p, columns, row_bytes, x, n); break;
        }
    } else if (n == 1) {
        launch_matvec_run<T, 1, 1>(c, p, columns, row_bytes, x, n);
    } else {
        launch_matvec_run<T, MATVEC_MAX_TOKENS, 1>(c, p, columns, row_bytes, x, n);
    }
    LAUNCHED();
    return 0;
}

static int launch_mmq(ErtlmGpu *c, const GemmProducts &p, int columns, size_t row_bytes, const float *x, int n);

// Device memory for this file's own temporaries (freed with
// ertlm_gpu_free): a block kept from an earlier one of the same size class
// when there is one (see ertlm_gpu_free), else a new allocation.
static int temporary_alloc(ErtlmGpu *c, size_t bytes, void **pointer) {
    CHECK(gpuSetDevice(c->device));
    size_t size = BlockCache::size_class(bytes);
    {
        Locked guard(&c->free_lock);
        void *block = c->cache.take(size);
        if (block != NULL) {
            *pointer = block;
            return 0;
        }
    }
    // Only publish a valid allocation. In particular, an unsuccessful
    // driver retry must not leave a pointer for a partial cleanup.
    void *block = NULL;
    int error = ertlm_gpu_alloc(c, size, &block);
    if (error != 0) return error;
    *pointer = block;
    bool recorded;
    {
        Locked guard(&c->free_lock);
        recorded = c->sizes.put(*pointer, size);
    }
    if (!recorded) {
        (void)gpuFree(*pointer);
        *pointer = NULL;
        return ERTLM_GPU_ERROR_ARGUMENT;
    }
    return 0;
}

// Rows of activations quantized for mmq_tile, in temporary memory: `rows`
// rows of `columns` values (a multiple of 32) from x.
struct QuantizedRows {
    int8_t *q;
    float *d;

    // Quantize; on success the caller frees them (QuantizedRows::free).
    static int make(ErtlmGpu *c, const float *x, size_t rows, int columns, QuantizedRows *out) {
        size_t values = rows * (size_t)columns;
        out->q = NULL;
        out->d = NULL;
        int error = temporary_alloc(c, values > 0 ? values : 1, (void **)&out->q);
        if (error != 0) return error;
        error = temporary_alloc(c, values > 0 ? values / 32 * sizeof(float) : 4, (void **)&out->d);
        if (error != 0) {
            ertlm_gpu_free(c, out->q);
            return error;
        }
        if (values == 0) return 0;
        size_t threads = values / 8;
        quantize_rows_kernel<<<(unsigned)((threads + 255) / 256), 256, 0, c->stream>>>(x, values, out->q, out->d);
        LAUNCHED_FREEING(c, out->q, out->d);
        return 0;
    }

    int free(ErtlmGpu *c) {
        int a = ertlm_gpu_free(c, q), b = ertlm_gpu_free(c, d);
        return a != 0 ? a : b;
    }
};

// ---------------------------------------------------------------------------
// f16 matrix-core products of many tokens, for the weight types other than
// Q8_0 (which the int8 kernel takes): each weight is decoded once per call
// for all tokens, or directly into shared memory on RDNA 4 for packed
// K quants. Both paths use the same scale and rounding. Weights and
// activations are rows of f16, each divided by a power of 2 that brings its
// largest magnitude into [2^13, 2^14) (so that no value overflows f16 and
// the large ones keep f16's precision, however large or small the row);
// the product's sums are f32.
// ---------------------------------------------------------------------------

// Columns per step and minimum number of tokens. The CUDA path has
// no direct f16 tile for short batches, so converting the rows pays
// earlier. One vector per lane per input keeps that path's staging small.
#if defined(ERTLM_CUDA)
#define MMH_K 16
#define MMH_TOKENS 64
#else
#define MMH_K 64
#define MMH_TOKENS 256
#endif
// Tokens of a tile of mmh_gemm_kernel (each wave takes 32 rows of half of
// them): f16 weights are read once per tile of tokens, twice the bytes of
// Q8_0's, so the tile is twice wmma_tile's (64 tokens: 2.99 ms for 4096 x
// 2048 by 4096 tokens).
#define MMH_TOKENS_TILE 128

// Optionally, rows starting at first live in a second allocation.
// A split projection keeps its resident pages in place during prefill.
// The selection and the row offset are independent of the reduction loop.
struct WeightTail {
    const uint8_t *data;
    int first;

    __device__ __forceinline__ const uint8_t *row(const uint8_t *base, int r, size_t stride) const {
        return data && r >= first ? data + (size_t)(r - first) * stride : base + (size_t)r * stride;
    }
};

// Row r of `rows` of `columns` values of type T (row_bytes apart) as f16
// values h (r * columns ..), divided by scale[r] = 2^half_exponent.
// One block of 256 threads per row; columns a multiple of 8. With h
// omitted, keep just the scales for decoding directly inside the GEMM.
enum class HalfLayout { Rows, Q8Tiles, KTiles };
template <int T, HalfLayout L = HalfLayout::Rows>
__global__ __launch_bounds__(256) void half_rows_kernel(const uint8_t *x, int columns, size_t row_bytes,
                                                        unsigned short *h, float *scale, WeightTail tail, int used) {
    __shared__ float most[8];
    constexpr bool tiled = L != HalfLayout::Rows;
    int index = tiled ? min((int)blockIdx.x, used - 1) : (int)blockIdx.x;
    const uint8_t *row = tail.row(x, index, row_bytes);
    auto decode_run = [&](int c, float *v) {
        decode8<T>(row + (size_t)(c / Layout<T>::elements) * Layout<T>::bytes, c % Layout<T>::elements, v);
    };
    float m = 0.0f;
    for (int c = threadIdx.x * 8; c < columns; c += 256 * 8) {
        float v[8];
        decode_run(c, v);
#pragma unroll
        for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(v[e]));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) m = fmaxf(m, ERTLM_SHFL_XOR(m, mask));
    if (threadIdx.x % 32 == 0) most[threadIdx.x / 32] = m;
    __syncthreads();
    m = most[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, most[i]);
    int exponent = half_exponent(m);
    // The tiled Q8 product folds the inverse of its constant 2^10
    // weight factor into this output scale.
    if (threadIdx.x == 0) scale[blockIdx.x] = ldexpf(1.0f, L == HalfLayout::Q8Tiles ? exponent - 10 : exponent);
    if (h == NULL) return;
    float inverse = ldexpf(1.0f, -exponent);
    // A native fragment groups eight tokens for CUDA or sixteen
    // for RDNA 4. Each store contributes eight K values.
#if defined(ERTLM_CUDA)
    constexpr int width = 8;
#else
    constexpr int width = 16;
#endif
    constexpr int run = L == HalfLayout::KTiles ? 16 : 8;
    unsigned short *out = tiled ? h + (size_t)(blockIdx.x / width) * columns * width + (blockIdx.x % width) * run
                                : h + (size_t)blockIdx.x * columns;
    for (int c = threadIdx.x * 8; c < columns; c += 256 * 8) {
        float v[8];
        if constexpr (L == HalfLayout::KTiles) {
            // Each m16n8k16 B fragment takes two pairs, eight K values
            // apart, per lane. Interleave them for a single uint2 load.
            static_assert(T == TYPE_F32 && width == 8, "CUDA K-tile inputs");
            const float *src = (const float *)row + (c / 16) * 16 + (c / 8 % 2) * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[2 * i] = src[8 * (i % 2) + 2 * (i / 2)];
                v[2 * i + 1] = src[8 * (i % 2) + 2 * (i / 2) + 1];
            }
        } else {
            decode_run(c, v);
        }
        unsigned packed[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            packed[e] = (unsigned)__half_as_ushort(__float2half(v[2 * e] * inverse)) |
                        ((unsigned)__half_as_ushort(__float2half(v[2 * e + 1] * inverse)) << 16);
        size_t at = tiled ? (size_t)(c / run) * run * width + c % run : (size_t)c;
        *(uint4 *)(out + at) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
}

// Rows of f16 values (as their bits) and their scales (half_rows_kernel),
// in temporary memory.
struct HalfRows {
    unsigned short *h;
    float *scale;
    bool borrowed;

    // Temporary memory for `rows` rows of `columns`.
    static int alloc(ErtlmGpu *c, int rows, int columns, HalfRows *out, float *save = NULL) {
        out->borrowed = save != NULL;
        out->h = NULL;
        out->scale = NULL;
        if (columns != 0) {
            int error = temporary_alloc(c, (size_t)rows * columns * 2, (void **)&out->h);
            if (error != 0) return error;
        }
        if (save) {
            out->scale = save;
            return 0;
        }
        int error = temporary_alloc(c, (size_t)rows * sizeof(float), (void **)&out->scale);
        if (error != 0 && out->h != NULL) {
            int released = ertlm_gpu_free(c, out->h);
            out->h = NULL;
            if (released) return released;
        }
        return error;
    }

    // Fill them from `rows` rows of type T (row_bytes apart).
    template <int T> void fill(ErtlmGpu *c, const uint8_t *x, int rows, int columns, size_t row_bytes,
                               WeightTail tail = {}) {
        half_rows_kernel<T><<<(unsigned)rows, 256, 0, c->stream>>>(x, columns, row_bytes, h, scale, tail, 0);
    }

    int free(ErtlmGpu *c) {
        int a = h ? ertlm_gpu_free(c, h) : 0, b = borrowed || !scale ? 0 : ertlm_gpu_free(c, scale);
        return a != 0 ? a : b;
    }
};

#include "ertlm_q8_tiles.cuh"

// A barrier of the block that orders only its shared memory: unlike
// __syncthreads, it does not wait for the reads of global memory in flight,
// so that reads issued ahead (into registers) stay in flight across it.
__device__ __forceinline__ void shared_barrier() {
#if defined(ERTLM_HIP)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// out = x w' for f16 rows (HalfRows) on the f16 matrix cores: a block's tile
// is 128 rows of w by MMH_TOKENS_TILE tokens of x. Each step's weights
// and activations are read into registers while the step before computes
// (rows past the last read the last row, tokens past the last the first:
// their results are not stored), then stored to shared memory; the
// barriers order shared memory only, so that those reads stay in flight.
template <int T, int K, int TOKENS>
__global__ __launch_bounds__(MMQ_THREADS) void mmh_gemm_kernel(
    const void *weights, size_t row_bytes, const float *w_scale, int rows, int columns,
    const unsigned short *x, const float *x_scale, int n, float *out, WeightTail tail) {
#if defined(ERTLM_WMMA_GFX12) || defined(ERTLM_MMA_SM80)
    // Visit all token tiles for four adjacent weight tiles before moving
    // on. The weights then usually stay in L2. A short last group takes
    // exactly its own tiles, including when the entire grid is smaller.
    size_t block = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
    unsigned first_row = (unsigned)(block / (4u * gridDim.y)) * 4u;
    unsigned in_group = (unsigned)(block - (size_t)first_row * gridDim.y);
    unsigned width = min(4u, gridDim.x - first_row);
    int row0 = (first_row + in_group % width) * WMMA_ROWS;
    int token0 = (in_group / width) * TOKENS;
#endif
#if defined(ERTLM_WMMA_GFX12)
    __shared__ __attribute__((aligned(16))) _Float16 ws[WMMA_ROWS][K + 8];
    __shared__ __attribute__((aligned(16))) _Float16 xs[TOKENS][K + 8];
    constexpr int W_ITEMS = WMMA_ROWS * (K / 8) / MMQ_THREADS;
    constexpr int X_ITEMS = TOKENS * (K / 8) / MMQ_THREADS;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int warp_rows = (warp % 4) * 32, warp_tokens = (warp / 4) * (TOKENS / 2);
    constexpr int TT = TOKENS / 32;  // token tiles of 16 per wave
    wmma_float8 acc[2][TT];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TT; ++j) acc[i][j] = (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0};
    wmma_half8 w_next[W_ITEMS];
    uint4 x_next[X_ITEMS];
    // Compute these once for the whole row. Taking the reciprocal of
    // the power-of-two scale is exact, including at the supported limits.
    float inverse[W_ITEMS];
    if constexpr (T != TYPE_F16) {
#pragma unroll
        for (int u = 0; u < W_ITEMS; ++u) {
            int r = (threadIdx.x + u * MMQ_THREADS) / (K / 8);
            inverse[u] = 1.0f / w_scale[min(row0 + r, rows - 1)];
        }
    }
    auto read = [&](int k0) {
#pragma unroll
        for (int u = 0; u < W_ITEMS; ++u) {
            int i = threadIdx.x + u * MMQ_THREADS, r = i / (K / 8), c = (i % (K / 8)) * 8;
            int row = min(row0 + r, rows - 1);
            if constexpr (T == TYPE_F16) {
                const auto *w = static_cast<const unsigned short *>(weights);
                w_next[u] = *(const wmma_half8 *)(w + (size_t)row * columns + k0 + c);
            } else {
                const uint8_t *base = tail.row(static_cast<const uint8_t *>(weights), row, row_bytes);
                const uint8_t *block = base + (size_t)(k0 / 256) * Layout<T>::bytes;
                float v[8];
                decode8<T>(block, k0 % 256 + c, v);
#pragma unroll
                for (int j = 0; j < 8; ++j) w_next[u][j] = (_Float16)(v[j] * inverse[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < X_ITEMS; ++u) {
            int i = threadIdx.x + u * MMQ_THREADS, t = i / (K / 8), c = (i % (K / 8)) * 8;
            int token = token0 + t < n ? token0 + t : 0;
            x_next[u] = *(const uint4 *)(x + (size_t)token * columns + k0 + c);
        }
    };
    read(0);
    for (int k0 = 0; k0 < columns; k0 += K) {
#pragma unroll
        for (int u = 0; u < W_ITEMS; ++u) {
            int i = threadIdx.x + u * MMQ_THREADS;
            *(wmma_half8 *)&ws[i / (K / 8)][(i % (K / 8)) * 8] = w_next[u];
        }
#pragma unroll
        for (int u = 0; u < X_ITEMS; ++u) {
            int i = threadIdx.x + u * MMQ_THREADS;
            *(uint4 *)&xs[i / (K / 8)][(i % (K / 8)) * 8] = x_next[u];
        }
        shared_barrier();
        if (k0 + K < columns) read(k0 + K);
#pragma unroll
        for (int kk = 0; kk < K; kk += 16) {
            int k = kk + 8 * (lane / 16);
            wmma_half8 b[TT];
#pragma unroll
            for (int j = 0; j < TT; ++j) b[j] = *(const wmma_half8 *)&xs[warp_tokens + j * 16 + lane % 16][k];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma_half8 a = *(const wmma_half8 *)&ws[warp_rows + i * 16 + lane % 16][k];
#pragma unroll
                for (int j = 0; j < TT; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[j], acc[i][j]);
            }
        }
        shared_barrier();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TT; ++j) {
            int token = token0 + warp_tokens + j * 16 + lane % 16;
            int first = row0 + warp_rows + i * 16 + 8 * (lane / 16);
            if (token >= n) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (first + e < rows)
                    out[(size_t)token * rows + first + e] = acc[i][j][e] * x_scale[token] * w_scale[first + e];
        }
#elif defined(ERTLM_MMA_SM80)
    // The same tile and loading on CUDA's f16 matrix instructions (mma.sync
    // m16n8k16): each warp's 32 rows by TOKENS / 2 tokens are 2 x
    // (TOKENS / 16) products of 16 x 8 (lane l, g = l / 4, q = l %
    // 4: A rows g and g + 8 at columns 2q.. and 2q + 8.., B token g at the
    // same columns, the result rows g and g + 8 at tokens 2q and 2q + 1).
    __shared__ __align__(16) unsigned short ws[WMMA_ROWS][K + 8];
    __shared__ __align__(16) unsigned short xs[TOKENS][K + 8];
    constexpr int W_ITEMS = WMMA_ROWS * (K / 8) / MMQ_THREADS;
    constexpr int X_ITEMS = TOKENS * (K / 8) / MMQ_THREADS;
    constexpr int TN = TOKENS / 16;  // token tiles of 8 per warp
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
    int warp_rows = (warp % 4) * 32, warp_tokens = (warp / 4) * (TOKENS / 2);
    float acc[2][TN][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    const auto *w = static_cast<const unsigned short *>(weights);
    uint4 w_next[W_ITEMS], x_next[X_ITEMS];
    float inverse[W_ITEMS];
    if constexpr (T != TYPE_F16) {
#pragma unroll
        for (int u = 0; u < W_ITEMS; ++u) {
            int r = (threadIdx.x + u * MMQ_THREADS) / (K / 8);
            inverse[u] = 1.0f / w_scale[min(row0 + r, rows - 1)];
        }
    }
    auto read = [&](int k0) {
#pragma unroll
        for (int u = 0; u < W_ITEMS; ++u) {
            int i = threadIdx.x + u * MMQ_THREADS, r = i / (K / 8), c = (i % (K / 8)) * 8;
            int row = min(row0 + r, rows - 1);
            if constexpr (T == TYPE_F16) {
                w_next[u] = *(const uint4 *)(w + (size_t)row * columns + k0 + c);
            } else {
                const uint8_t *base = tail.row(static_cast<const uint8_t *>(weights), row, row_bytes);
                const uint8_t *block = base + (size_t)(k0 / 256) * Layout<T>::bytes;
                float v[8];
                decode8<T>(block, k0 % 256 + c, v);
                unsigned packed[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    packed[j] = (unsigned)__half_as_ushort(__float2half(v[2 * j] * inverse[u])) |
                                ((unsigned)__half_as_ushort(__float2half(v[2 * j + 1] * inverse[u])) << 16);
                w_next[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            }
        }
#pragma unroll
        for (int u = 0; u < X_ITEMS; ++u) {
            int i = threadIdx.x + u * MMQ_THREADS, t = i / (K / 8), c = (i % (K / 8)) * 8;
            int token = token0 + t < n ? token0 + t : 0;
            x_next[u] = *(const uint4 *)(x + (size_t)token * columns + k0 + c);
        }
    };
    read(0);
    for (int k0 = 0; k0 < columns; k0 += K) {
#pragma unroll
        for (int u = 0; u < W_ITEMS; ++u) {
            int i = threadIdx.x + u * MMQ_THREADS;
            *(uint4 *)&ws[i / (K / 8)][(i % (K / 8)) * 8] = w_next[u];
        }
#pragma unroll
        for (int u = 0; u < X_ITEMS; ++u) {
            int i = threadIdx.x + u * MMQ_THREADS;
            *(uint4 *)&xs[i / (K / 8)][(i % (K / 8)) * 8] = x_next[u];
        }
        shared_barrier();
        if (k0 + K < columns) read(k0 + K);
#pragma unroll
        for (int kk = 0; kk < K; kk += 16) {
            int k = kk + 2 * q;
            unsigned b[TN][2];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                b[j][0] = *(const unsigned *)&xs[warp_tokens + j * 8 + g][k];
                b[j][1] = *(const unsigned *)&xs[warp_tokens + j * 8 + g][k + 8];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r = warp_rows + i * 16 + g;
                unsigned a0 = *(const unsigned *)&ws[r][k], a1 = *(const unsigned *)&ws[r + 8][k];
                unsigned a2 = *(const unsigned *)&ws[r][k + 8], a3 = *(const unsigned *)&ws[r + 8][k + 8];
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                        "{%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[j][0]), "r"(b[j][1]));
            }
        }
        shared_barrier();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int row = row0 + warp_rows + i * 16 + g + (e >= 2 ? 8 : 0);
                int token = token0 + warp_tokens + j * 8 + 2 * q + (e & 1);
                if (token < n && row < rows)
                    out[(size_t)token * rows + row] = acc[i][j][e] * x_scale[token] * w_scale[row];
            }
#endif
}

// launch_mmh's answer when its temporary memory cannot be had (nothing
// launched): the caller takes a kernel that needs none.
#define MMH_NO_MEMORY (-1)

// The packed path keeps only the per-row scale and the input matrix in
// temporary memory. A 17408 x 5120 projection saves 170 MiB of scratch.
template <int T> static constexpr bool mmh_packed() {
    return T == TYPE_Q4_K || T == TYPE_Q5_K || T == TYPE_Q6_K;
}

template <int T, int K, int TOKENS>
static void mmh_product(ErtlmGpu *c, const void *w, size_t row_bytes, const float *scale, int rows, int columns,
                        HalfRows inputs, int n, float *out, WeightTail tail = {}) {
    dim3 grid(1 + (rows - 1) / WMMA_ROWS, 1 + (n - 1) / TOKENS);
    mmh_gemm_kernel<T, K, TOKENS><<<grid, MMQ_THREADS, 0, c->stream>>>(
        w, row_bytes, scale, rows, columns, inputs.h, inputs.scale, n, out, tail);
}

#if defined(ERTLM_CUDA)
#include "ertlm_k_tiles.cuh"
#endif

template <int T>
static int launch_mmh(ErtlmGpu *c, const uint8_t *w, int rows, int columns, size_t row_bytes, const float *x, int n,
                      float *out, WeightTail tail = {}, const float *saved = NULL, float *save = NULL) {
    HalfRows weights{}, inputs{};
    constexpr bool packed = mmh_packed<T>();
    const bool reuse = packed && saved != NULL;
    int input_rows = n;
    void *tiles = NULL;
#if defined(ERTLM_CUDA)
    // A K tile needs padded input rows. Its optional weight buffer is
    // separate, so a failed allocation can use the direct packed kernel.
    const int band = packed && c->mma ? k_tile_rows(rows, columns, n) : 0;
    if (band) input_rows = (n + 7) / 8 * 8;
#endif
    int error = reuse ? 0 : HalfRows::alloc(c, rows, packed ? 0 : columns, &weights, save);
    if (!error) error = HalfRows::alloc(c, input_rows, columns, &inputs);
#if defined(ERTLM_CUDA)
    if (!error && band) {
        error = temporary_alloc(c, (size_t)band * columns * 2, &tiles);
        if (error == (int)gpuErrorOOM) {
            (void)gpuGetLastError();
            error = 0;
        }
    }
#endif
    if (error) {
        int a = weights.free(c), b = inputs.free(c);
        if (error != (int)gpuErrorOOM) return error;
        (void)gpuGetLastError();
        if (a || b) return a ? a : b;
        return MMH_NO_MEMORY;
    }
    gpuError_t launched = gpuSuccess;
    if (!reuse) {
        weights.fill<T>(c, w, rows, columns, row_bytes, tail);
        launched = gpuGetLastError();
    }
    const float *scales = reuse ? saved : weights.scale;
#if defined(ERTLM_CUDA)
    if constexpr (packed) {
        if (tiles && launched == gpuSuccess) {
            half_rows_kernel<TYPE_F32, HalfLayout::KTiles><<<input_rows, 256, 0, c->stream>>>(
                (const uint8_t *)x, columns, (size_t)columns * 4, inputs.h, inputs.scale, WeightTail{}, n);
            launched = gpuGetLastError();
            if (launched == gpuSuccess)
                launched = k_tiled_product<T>(c, w, rows, columns, row_bytes, inputs, n, out,
                                              tail, scales, (uint4 *)tiles, band);
        }
    }
#endif
    if (!tiles && launched == gpuSuccess) {
        inputs.fill<TYPE_F32>(c, (const uint8_t *)x, n, columns, (size_t)columns * 4);
        launched = gpuGetLastError();
    }
    if (!tiles && launched == gpuSuccess) {
        if (weights.h != NULL) {
            mmh_product<TYPE_F16, MMH_K, MMH_TOKENS_TILE>(
                c, weights.h, row_bytes, scales, rows, columns, inputs, n, out);
        } else if constexpr (mmh_packed<T>()) {
#if defined(ERTLM_CUDA)
            mmh_product<T, 32, 64>(c, w, row_bytes, scales, rows, columns, inputs, n, out, tail);
#else
            // Skip the unused half of the last tile at the crossover.
            // With whole 256-token tiles the extra reuse pays for more
            // registers on Q4_K and, for longer batches, Q6_K.
            if (n <= 32) {
                mmh_product<T, 64, 32>(c, w, row_bytes, scales, rows, columns, inputs, n, out, tail);
            } else if (n <= 64) {
                mmh_product<T, 64, 64>(c, w, row_bytes, scales, rows, columns, inputs, n, out, tail);
            } else if (T == TYPE_Q4_K && n % 256 == 0) {
                mmh_product<T, 32, 256>(c, w, row_bytes, scales, rows, columns, inputs, n, out, tail);
            } else if (T == TYPE_Q6_K && n >= 512 && n % 256 == 0) {
                mmh_product<T, 64, 256>(c, w, row_bytes, scales, rows, columns, inputs, n, out, tail);
            } else {
                mmh_product<T, 64, 128>(c, w, row_bytes, scales, rows, columns, inputs, n, out, tail);
            }
#endif
        }
        launched = gpuGetLastError();
    }
    int released = tiles ? ertlm_gpu_free(c, tiles) : 0;
    int a = weights.free(c), b = inputs.free(c);
    if (launched != gpuSuccess) return (int)launched;
    if (released) return released;
    return a ? a : b;
}

template <int T>
static int launch_matmul(ErtlmGpu *c, const uint8_t *w, int rows, int columns, size_t row_bytes, const float *x,
                         int n, float *out) {
    if (n <= MATVEC_MAX_TOKENS) {
        MatvecProducts p;
        p.weights[0] = w;
        p.out[0] = out;
        p.start[0] = 0;
        p.start[1] = rows;
        p.count = 1;
        return launch_matvec<T>(c, p, columns, row_bytes, x, n);
    }
    if (T == TYPE_Q8_0 && (c->wmma || c->mma) && vector8<T>(w, columns, row_bytes) && (uintptr_t)x % 32 == 0) {
        GemmProducts p;
        p.weights[0] = w;
        p.out[0] = out;
        p.rows[0] = rows;
        p.row_start[0] = 0;
        p.row_start[1] = rows;
        p.tile_start[0] = 0;
        p.tile_start[1] = (rows + WMMA_ROWS - 1) / WMMA_ROWS;
        p.count = 1;
        return launch_mmq(c, p, columns, row_bytes, x, n);
    }
    // F32 projections include routers and sparse index scores. A half
    // conversion can flip the selected experts or blocks even though
    // each individual score would be within a GEMM tolerance.
    if (T != TYPE_F32 && T != TYPE_Q8_0 && (c->wmma || c->mma) && n >= (mmh_packed<T>() ? 16 : MMH_TOKENS) &&
        columns % MMH_K == 0 &&
        vector8<T>(w, columns, row_bytes) && (uintptr_t)x % 32 == 0) {
        int error = launch_mmh<T>(c, w, rows, columns, row_bytes, x, n, out);
        if (error != MMH_NO_MEMORY) return error;
    }
    if (T != TYPE_F32 && c->wmma && columns % WMMA_K == 0 && vector8<T>(w, columns, row_bytes) && (uintptr_t)x % 32 == 0) {
        float *scale = NULL;
        int error = temporary_alloc(c, (size_t)n * sizeof(float), (void **)&scale);
        if (error != 0) return error;
        row_scale_kernel<<<(unsigned)n, 256, 0, c->stream>>>(x, columns, scale);
        dim3 grid((rows + WMMA_ROWS - 1) / WMMA_ROWS, (n + WMMA_TOKENS - 1) / WMMA_TOKENS);
        wmma_gemm_kernel<T><<<grid, 256, 0, c->stream>>>(w, rows, columns, row_bytes, x, scale, n, out);
        LAUNCHED_FREEING(c, scale, NULL);
        return ertlm_gpu_free(c, scale);
    }
    dim3 grid((rows + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    gemm_kernel<T><<<grid, 256, 0, c->stream>>>(w, rows, columns, row_bytes, x, n, out);
    LAUNCHED();
    return 0;
}

// ---------------------------------------------------------------------------
// Element-wise and per-row operations.
// ---------------------------------------------------------------------------

// Sort a score by its IEEE-754 encoding. Merge the two signed zeros
// and exclude NaNs and negative infinity, even on devices that flush
// subnormal floating point operations. A zero key means no choice.
__device__ __forceinline__ uint32_t score_key(float value) {
    uint32_t bits = __float_as_uint(value);
    uint32_t mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u || bits == 0xff800000u) return 0;
    return mag != 0 && (bits >> 31) ? ~bits : mag | 0x80000000u;
}

struct Winner {
    uint32_t score, id;

    __device__ void consider(uint32_t key, uint32_t token) {
        if (key > score || (key == score && token < id)) {
            score = key;
            id = token;
        }
    }
    __device__ void reduce() {
#pragma unroll
        for (int step = 16; step; step >>= 1) {
            uint32_t other = ERTLM_SHFL_XOR(score, step);
            uint32_t token = ERTLM_SHFL_XOR(id, step);
            consider(other, token);
        }
    }
};

// One or more blocks per row. A second pass merges at most 256 partial
// results, so only the selected ids cross the device boundary.
template <bool MERGE>
__global__ void greedy_kernel(const float *logits, int columns, int groups, Winner *partial, uint32_t *ids) {
    __shared__ Winner warp[8];
    size_t row = blockIdx.y;
    unsigned tid = threadIdx.x;
    Winner best{0, UINT32_MAX};
    if (MERGE) {
        if (tid < groups) best = partial[row * groups + tid];
    } else {
        const float *v = logits + row * columns;
        for (unsigned col = blockIdx.x * 256 + tid; col < columns; col += 256 * groups)
            best.consider(score_key(v[col]), col);
    }
    best.reduce();
    if (tid % 32 == 0) warp[tid / 32] = best;
    __syncthreads();
    if (tid < 32) {
        best = tid < 8 ? warp[tid] : Winner{0, UINT32_MAX};
        best.reduce();
        if (tid == 0) {
            if (MERGE || groups == 1) ids[row] = best.score == 0 ? UINT32_MAX : best.id;
            else partial[row * groups + blockIdx.x] = best;
        }
    }
}

// Routed experts (decoding): one block row per job, one warp per output row.
// The weights of a job are read once for all of its (up to eight) tokens.

// The N sums of one weight row with xs[t] (t < n), in every lane of the warp.
template <int T, int N>
__device__ __forceinline__ void warp_row_dots(const uint8_t *weights, int columns, const float *const *xs, int n,
                                              float *sums) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int t = 0; t < N; ++t) sums[t] = 0.0f;
    // Expert matrices are whole buffers of whole rows (checked by the caller),
    // so every type reads runs of eight.
    const int run = 8;
    for (int start = lane * run; start < columns; start += 32 * run) {
        const uint8_t *block = weights + (size_t)(start / Layout<T>::elements) * Layout<T>::bytes;
        int within = start % Layout<T>::elements;
        float values[8];
        if (run == 8) {
            decode8<T>(block, within, values);
        } else {
            values[0] = decode<T>(block, within);
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t < n) {
                const float *x = xs[t] + start;
#pragma unroll
                for (int k = 0; k < run; ++k) sums[t] += values[k] * x[k];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t)
        for (int mask = 16; mask > 0; mask >>= 1) sums[t] += ERTLM_SHFL_XOR(sums[t], mask);
}

__device__ __forceinline__ float swiglu_value(float g, float u, float limit) {
    if (limit > 0.0f) return silu(fminf(g, limit)) * fminf(fmaxf(u, -limit), limit);
    return silu(g) * u;
}

// Routed experts over many tokens (prompts) on matrix cores: one block per
// tile of an expert's tokens (up to 64, `tiles`) and 128 rows. Tokens are
// sorted by expert: sorted token i reads input row rows[i] and its result
// goes to output row targets[i]; `experts` holds three weight pointers per
// expert. The first kernel computes gate and up together and writes
// swiglu(gate, up) to scratch row i; the second applies down.
struct ExpertTile {
    int expert;
    int first;
    int count;
};

// The bounds of a list of `tiles` tiles over the `sorted` tokens sorted by
// expert, and which of them to run: `live` (on the GPU, made there with the
// list: see ertlm_gpu_expert_lists) or every tile. The kernels take the
// tiles in turn (block row b: tiles b, b + gridDim.y, ...), so a launch need not
// know how many there are. Tiles naming no expert below `experts`, holding no
// tokens or reaching past the sorted tokens are skipped, rows past `x_rows`
// read as zeros and targets past `out_rows` are not written: a list made on
// the GPU, which the host does not see, cannot take a kernel outside its
// buffers.
struct ExpertList {
    int experts;
    int sorted;
    int x_rows;
    int out_rows;
    int tiles;
    const int *live;

    __device__ int count() const { return live != NULL ? min(*live, tiles) : tiles; }

    __device__ bool holds(const ExpertTile &tile) const {
        return tile.expert >= 0 && tile.expert < experts && tile.count > 0 && tile.first >= 0 &&
               tile.first <= sorted - tile.count;
    }

    __device__ bool input(int row) const { return row >= 0 && row < x_rows; }

    __device__ bool output(int target) const { return target >= 0 && target < out_rows; }
};

template <int T>
__global__ __launch_bounds__(256) void wmma_moe_gate_up_kernel(const uint64_t *experts, const ExpertTile *tiles,
                                                               ExpertList list, const int *rows, const float *x,
                                                               int hidden, int ff, size_t row_bytes, float limit,
                                                               float *scratch) {
#if defined(ERTLM_WMMA_GFX12)
    int count = list.count();
    for (int index = blockIdx.y; index < count; index += gridDim.y) {
        ExpertTile tile = tiles[index];
        if (!list.holds(tile)) continue;
        const uint8_t *weights[2] = {(const uint8_t *)experts[3 * tile.expert],
                                     (const uint8_t *)experts[3 * tile.expert + 1]};
        wmma_tile<T, 2>(
            weights, ff, hidden, row_bytes, blockIdx.x * WMMA_ROWS,
            [&](int t) -> const float * {
                int row = t < tile.count ? rows[tile.first + t] : -1;
                return list.input(row) ? x + (size_t)row * hidden : NULL;
            },
            [](int) -> float { return 1.0f; },
            [&](int t, int r, const float *v) {
                if (t < tile.count) scratch[(size_t)(tile.first + t) * ff + r] = swiglu_value(v[0], v[1], limit);
            });
    }
#endif
}

template <int T>
__global__ __launch_bounds__(256) void wmma_moe_down_kernel(const uint64_t *experts, const ExpertTile *tiles,
                                                            ExpertList list, const int *targets, const float *scratch,
                                                            int hidden, int ff, size_t row_bytes, float *out) {
#if defined(ERTLM_WMMA_GFX12)
    int count = list.count();
    for (int index = blockIdx.y; index < count; index += gridDim.y) {
        ExpertTile tile = tiles[index];
        if (!list.holds(tile)) continue;
        const uint8_t *weights[1] = {(const uint8_t *)experts[3 * tile.expert + 2]};
        wmma_tile<T, 1>(
            weights, hidden, ff, row_bytes, blockIdx.x * WMMA_ROWS,
            [&](int t) -> const float * { return t < tile.count ? scratch + (size_t)(tile.first + t) * ff : NULL; },
            [](int) -> float { return 1.0f; },
            [&](int t, int r, const float *v) {
                int target = t < tile.count ? targets[tile.first + t] : -1;
                if (list.output(target)) out[(size_t)target * hidden + r] = v[0];
            });
    }
#endif
}

// wmma_gemm_kernel for Q8_0 weights on the int8 matrix cores, for the
// products p in one launch; x quantized by quantize_rows_kernel.
template <int TOKENS>
__global__ __launch_bounds__(MMQ_THREADS) void mmq_gemm_kernel(GemmProducts p, int columns, size_t row_bytes,
                                                       const int8_t *xq, const float *xd, int n) {
#if defined(ERTLM_WMMA_GFX12) || defined(ERTLM_MMA_SM80)
    int tile = blockIdx.x, k = 0;
    while (k + 1 < p.count && tile >= p.tile_start[k + 1]) ++k;
    int rows = p.rows[k], token0 = blockIdx.y * TOKENS;
    float *out = p.out[k];
    const uint8_t *weights[1] = {p.weights[k]};
    mmq_tile<1, true, true, TOKENS>(
        weights, rows, columns, row_bytes, (tile - p.tile_start[k]) * WMMA_ROWS,
        [&](int t) -> QRow {
            int token = token0 + t;
            if (token >= n) return QRow{NULL, NULL};
            return QRow{xq + (size_t)token * columns, xd + (size_t)token * (columns / 32)};
        },
        [&](int t, int r, const float *v) {
            if (token0 + t < n) out[(size_t)(token0 + t) * rows + r] = v[0];
        });
#endif
}

// wmma_moe_gate_up_kernel and wmma_moe_down_kernel for Q8_0 experts on the
// int8 matrix cores, from x and scratch quantized by quantize_rows_kernel.
__global__ __launch_bounds__(MMQ_THREADS) MMQ_WAVES(8) void mmq_moe_gate_up_kernel(const uint64_t *experts, const ExpertTile *tiles,
                                                              ExpertList list, const int *rows, const int8_t *xq,
                                                              const float *xd, int hidden, int ff, size_t row_bytes,
                                                              float limit, float *scratch) {
#if defined(ERTLM_WMMA_GFX12) || defined(ERTLM_MMA_SM80)
    int count = list.count();
    for (int index = blockIdx.y; index < count; index += gridDim.y) {
        ExpertTile tile = tiles[index];
        if (!list.holds(tile)) continue;
        const uint8_t *weights[2] = {(const uint8_t *)experts[3 * tile.expert],
                                     (const uint8_t *)experts[3 * tile.expert + 1]};
        mmq_tile<2, true, true>(
            weights, ff, hidden, row_bytes, blockIdx.x * WMMA_ROWS,
            [&](int t) -> QRow {
                int row = t < tile.count ? rows[tile.first + t] : -1;
                if (!list.input(row)) return QRow{NULL, NULL};
                return QRow{xq + (size_t)row * hidden, xd + (size_t)row * (hidden / 32)};
            },
            [&](int t, int r, const float *v) {
                if (t < tile.count) scratch[(size_t)(tile.first + t) * ff + r] = swiglu_value(v[0], v[1], limit);
            });
    }
#endif
}

__global__ __launch_bounds__(MMQ_THREADS) MMQ_WAVES(12) void mmq_moe_down_kernel(const uint64_t *experts, const ExpertTile *tiles,
                                                           ExpertList list, const int *targets, const int8_t *sq,
                                                           const float *sd, int hidden, int ff, size_t row_bytes,
                                                           float *out) {
#if defined(ERTLM_WMMA_GFX12) || defined(ERTLM_MMA_SM80)
    int count = list.count();
    for (int index = blockIdx.y; index < count; index += gridDim.y) {
        ExpertTile tile = tiles[index];
        if (!list.holds(tile)) continue;
        const uint8_t *weights[1] = {(const uint8_t *)experts[3 * tile.expert + 2]};
        mmq_tile<1, false, true>(
            weights, hidden, ff, row_bytes, blockIdx.x * WMMA_ROWS,
            [&](int t) -> QRow {
                if (t >= tile.count) return QRow{NULL, NULL};
                size_t row = (size_t)(tile.first + t);
                return QRow{sq + row * ff, sd + row * (ff / 32)};
            },
            [&](int t, int r, const float *v) {
                int target = t < tile.count ? targets[tile.first + t] : -1;
                if (list.output(target)) out[(size_t)target * hidden + r] = v[0];
            });
    }
#endif
}

// Preserve the two-warp reduction selected by the standalone products.
// Apply the two pointwise operations before storing the results.
int ertlm_gpu_hyper_down_q8(ErtlmGpu *c, const float *x, int n, int columns, size_t row_bytes,
                            const void *down, int rank, float *low, const void *inject, int streams,
                            float *weights, int *done) {
    *done = 0;
    if (n < 1 || n > 4 || rank < 1 || rank >= 512 || streams < 1 || streams >= 512 ||
        columns < 4096 || columns > 65536 || columns % 32 != 0 || row_bytes != (size_t)(columns / 32) * 34 ||
        matvec_split(rank + streams, columns) != 2) return 0;
    CHECK(gpuSetDevice(c->device));
    MatvecProducts p = {};
    p.count = 2;
    p.start[1] = rank;
    p.start[2] = rank + streams;
    p.weights[0] = (const uint8_t *)down;
    p.weights[1] = (const uint8_t *)inject;
    p.out[0] = low;
    p.out[1] = weights;
    switch (n) {
        case 1: launch_matvec_as<TYPE_Q8_0, 1, 8, 2, true>(c, p, columns, row_bytes, x, n); break;
        case 2: launch_matvec_as<TYPE_Q8_0, 2, 8, 2, true>(c, p, columns, row_bytes, x, n); break;
        case 3: launch_matvec_as<TYPE_Q8_0, 3, 8, 2, true>(c, p, columns, row_bytes, x, n); break;
        default: launch_matvec_as<TYPE_Q8_0, 4, 8, 2, true>(c, p, columns, row_bytes, x, n); break;
    }
    LAUNCHED();
    *done = 1;
    return 0;
}

// A hyper-connection's mix after its up product (ertlm_gpu_hyper_up_mix):
// out[t, h] = mean_s(normed[t, s, h] * sigmoid(gate[t, s, h])), gate[t, s]
// being rows s * width .. of `up` times x[t]. The S streams' rows are S
// matrices of one mmq_tile, whose store then has every stream of (t, h):
// the gate (S * width floats a token) is never written and read back.
template <int S>
__global__ __launch_bounds__(MMQ_THREADS) void mmq_up_mix_kernel(const uint8_t *up, int width, int columns,
                                                                 size_t row_bytes, const int8_t *xq, const float *xd,
                                                                 int n, const float *normed, float *out) {
#if defined(ERTLM_WMMA_GFX12) || defined(ERTLM_MMA_SM80)
    int token0 = blockIdx.y * WMMA_TOKENS;
    const uint8_t *weights[S];
#pragma unroll
    for (int s = 0; s < S; ++s) weights[s] = up + (size_t)s * width * row_bytes;
    mmq_tile<S, true, true>(
        weights, width, columns, row_bytes, blockIdx.x * WMMA_ROWS,
        [&](int t) -> QRow {
            int token = token0 + t;
            if (token >= n) return QRow{NULL, NULL};
            return QRow{xq + (size_t)token * columns, xd + (size_t)token * (columns / 32)};
        },
        [&](int t, int r, const float *v) {
            int token = token0 + t;
            if (token >= n) return;
            const float *x = normed + (size_t)token * S * width + r;
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < S; ++s) sum += x[(size_t)s * width] * sigmoid(v[s]);
            out[(size_t)token * width + r] = sum / (float)S;
        });
#endif
}

// Four short rows fit in a warp. Each group of eight lanes computes one
// stream's gate with exactly the standalone matvec's reduction order. Lane
// zero consumes all four gates without an intermediate allocation or launch.
template <int N>
__global__ void short_up_mix_kernel(const uint8_t *up, int width, int columns, size_t row_bytes, const float *x,
                                    int n, const float *normed, float *out) {
    int lane = threadIdx.x % 32;
    int h = blockIdx.x * MATVEC_WARPS + threadIdx.x / 32;
    if (h >= width) return;
    size_t row = (size_t)(lane / 8) * width + h;
    float sums[N];
    short_q8_dot<N, 8>(up + row * row_bytes, columns, x, n, lane % 8, sums);
#pragma unroll
    for (int t = 0; t < N; ++t) {
        if (t >= n) break;
        float gates[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) gates[s] = ERTLM_SHFL_XOR(sums[t], s * 8);
        if (lane == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) sum += normed[(size_t)(4 * t + s) * width + h] * sigmoid(gates[s]);
            out[(size_t)t * width + h] = sum * 0.25f;
        }
    }
}

int ertlm_gpu_hyper_up_mix(ErtlmGpu *c, int type, const void *up, int width, int columns, size_t row_bytes,
                           const float *x, int n, int streams, const float *normed, float *out, int *done) {
    CHECK(gpuSetDevice(c->device));
    *done = 0;
    if (width <= 0 || columns <= 0 || n <= 0 || streams <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    if (type != TYPE_Q8_0 || !vector8<TYPE_Q8_0>(up, columns, row_bytes)) return 0;
    if (streams == 4 && columns > 128 && columns <= 256 && matvec_short(type, columns, x, n)) {
        unsigned grid = ((unsigned)width + MATVEC_WARPS - 1) / MATVEC_WARPS;
#define MIX(N) short_up_mix_kernel<N><<<grid, 32 * MATVEC_WARPS, 0, c->stream>>>(                                     \
        (const uint8_t *)up, width, columns, row_bytes, x, n, normed, out)
        if (n == 1) MIX(1);
        else if (n == 2) MIX(2);
        else MIX(4);
#undef MIX
        LAUNCHED();
        *done = 1;
        return 0;
    }
    // Four streams take 50.6 KB of shared memory (S matrices' tiles), past
    // CUDA's 48 KB of static shared memory a block: CUDA mixes two only.
#if defined(ERTLM_CUDA)
    bool four = false;
#else
    bool four = true;
#endif
    if (!(c->wmma || c->mma) || n <= MATVEC_MAX_TOKENS ||
        (uintptr_t)x % 32 != 0 || (streams != 2 && !(streams == 4 && four)))
        return 0;
    QuantizedRows quantized;
    int error = QuantizedRows::make(c, x, (size_t)n, columns, &quantized);
    if (error != 0) return error;
    dim3 grid((width + WMMA_ROWS - 1) / WMMA_ROWS, (n + WMMA_TOKENS - 1) / WMMA_TOKENS);
#if !defined(ERTLM_CUDA)
    if (streams == 4)
        mmq_up_mix_kernel<4><<<grid, MMQ_THREADS, 0, c->stream>>>((const uint8_t *)up, width, columns, row_bytes,
                                                                  quantized.q, quantized.d, n, normed, out);
    else
#endif
        mmq_up_mix_kernel<2><<<grid, MMQ_THREADS, 0, c->stream>>>((const uint8_t *)up, width, columns, row_bytes,
                                                                  quantized.q, quantized.d, n, normed, out);
    LAUNCHED_FREEING(c, quantized.q, quantized.d);
    *done = 1;
    return quantized.free(c);
}

// Products of many tokens on the int8 matrix cores (see mmq_gemm_kernel),
// with x quantized once for all of them. Splitting the columns of products
// with few rows (as a hyper-connection's mixing weights, 260 rows of 8192)
// into parts added up afterwards was measured no faster at any shape tried.
static int launch_mmq(ErtlmGpu *c, const GemmProducts &p, int columns, size_t row_bytes, const float *x, int n) {
    QuantizedRows quantized;
    int error = QuantizedRows::make(c, x, (size_t)n, columns, &quantized);
    if (error != 0) return error;
    // Products of many rows in blocks of MMQ_DENSE_TOKENS tokens; of few
    // rows in WMMA_TOKENS, for enough blocks to fill the GPU (260 x 8192
    // by 4096 tokens: 1.26 ms in blocks of 64, 1.63 in blocks of 128).
    if (p.row_start[p.count] >= MMQ_DENSE_ROWS) {
        dim3 grid(p.tile_start[p.count], (n + MMQ_DENSE_TOKENS - 1) / MMQ_DENSE_TOKENS);
        mmq_gemm_kernel<MMQ_DENSE_TOKENS><<<grid, MMQ_THREADS, 0, c->stream>>>(p, columns, row_bytes, quantized.q,
                                                                               quantized.d, n);
    } else {
        dim3 grid(p.tile_start[p.count], (n + WMMA_TOKENS - 1) / WMMA_TOKENS);
        mmq_gemm_kernel<WMMA_TOKENS><<<grid, MMQ_THREADS, 0, c->stream>>>(p, columns, row_bytes, quantized.q,
                                                                          quantized.d, n);
    }
    LAUNCHED_FREEING(c, quantized.q, quantized.d);
    return quantized.free(c);
}


// scratch[job, t] = swiglu(gate x[rows[t]], up x[rows[t]]).
template <int T, int N>
__global__ void moe_gate_up_kernel(const ErtlmGpuExpertJob *jobs, const float *x, int hidden, int ff,
                                   size_t row_bytes, float limit, float *scratch) {
    const ErtlmGpuExpertJob &job = jobs[blockIdx.y];
    int row = blockIdx.x * MATVEC_WARPS + threadIdx.x / 32;
    if (row >= ff) return;
    const float *xs[N];
#pragma unroll
    for (int t = 0; t < N; ++t) xs[t] = x + (size_t)job.rows[t < job.count ? t : 0] * hidden;
    float g[N], u[N];
    warp_row_dots<T, N>((const uint8_t *)job.gate + (size_t)row * row_bytes, hidden, xs, job.count, g);
    warp_row_dots<T, N>((const uint8_t *)job.up + (size_t)row * row_bytes, hidden, xs, job.count, u);
    if (threadIdx.x % 32 != 0) return;
#pragma unroll
    for (int t = 0; t < N; ++t) {
        if (t < job.count)
            scratch[((size_t)blockIdx.y * ERTLM_GPU_EXPERT_TOKENS + t) * ff + row] = swiglu_value(g[t], u[t], limit);
    }
}

// out[targets[t]] = down scratch[job, t].
template <int T, int N>
__global__ void moe_down_kernel(const ErtlmGpuExpertJob *jobs, const float *scratch, int hidden, int ff,
                                size_t row_bytes, float *out) {
    const ErtlmGpuExpertJob &job = jobs[blockIdx.y];
    int row = blockIdx.x * MATVEC_WARPS + threadIdx.x / 32;
    if (row >= hidden) return;
    const float *xs[N];
#pragma unroll
    for (int t = 0; t < N; ++t) xs[t] = scratch + ((size_t)blockIdx.y * ERTLM_GPU_EXPERT_TOKENS + t) * ff;
    float y[N];
    warp_row_dots<T, N>((const uint8_t *)job.down + (size_t)row * row_bytes, ff, xs, job.count, y);
    if (threadIdx.x % 32 != 0) return;
#pragma unroll
    for (int t = 0; t < N; ++t) {
        if (t < job.count) out[(size_t)job.targets[t] * hidden + row] = y[t];
    }
}

#include "ertlm_q8_experts.cuh"

template <int T>
static int launch_moe_gate_up(ErtlmGpu *c, const ErtlmGpuExpertJob *jobs, int count, int max_count, const float *x,
                              int hidden, int ff, size_t row_bytes, float limit, float *scratch) {
    if constexpr (T == TYPE_Q8_0) {
        if (hidden % 32 == 0 && ff % 16 == 0 && row_bytes == (size_t)hidden / 32 * 34)
            return q8_experts<true>(c, jobs, count, max_count, x, hidden, ff, row_bytes, limit, scratch);
    }
    dim3 grid((ff + MATVEC_WARPS - 1) / MATVEC_WARPS, count);
    dim3 block(32 * MATVEC_WARPS);
    if (max_count == 1)
        moe_gate_up_kernel<T, 1><<<grid, block, 0, c->stream>>>(jobs, x, hidden, ff, row_bytes, limit, scratch);
    else
        moe_gate_up_kernel<T, ERTLM_GPU_EXPERT_TOKENS>
            <<<grid, block, 0, c->stream>>>(jobs, x, hidden, ff, row_bytes, limit, scratch);
    LAUNCHED();
    return 0;
}

template <int T>
static int launch_moe_down(ErtlmGpu *c, const ErtlmGpuExpertJob *jobs, int count, int max_count,
                           const float *scratch, int hidden, int ff, size_t row_bytes, float *out) {
    if constexpr (T == TYPE_Q8_0) {
        if (ff % 32 == 0 && hidden % 16 == 0 && row_bytes == (size_t)ff / 32 * 34)
            return q8_experts<false>(c, jobs, count, max_count, scratch, ff, hidden, row_bytes, 0.0f, out);
    }
    dim3 grid((hidden + MATVEC_WARPS - 1) / MATVEC_WARPS, count);
    dim3 block(32 * MATVEC_WARPS);
    if (max_count == 1)
        moe_down_kernel<T, 1><<<grid, block, 0, c->stream>>>(jobs, scratch, hidden, ff, row_bytes, out);
    else
        moe_down_kernel<T, ERTLM_GPU_EXPERT_TOKENS>
            <<<grid, block, 0, c->stream>>>(jobs, scratch, hidden, ff, row_bytes, out);
    LAUNCHED();
    return 0;
}


// Sum over the block (blockDim.x a multiple of 32, at most 1024).
__device__ float block_sum(float value) {
    __shared__ float partial[32];
    for (int mask = 16; mask > 0; mask >>= 1) value += ERTLM_SHFL_XOR(value, mask);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) partial[warp] = value;
    __syncthreads();
    float total = 0.0f;
    int warps = blockDim.x / 32;
    for (int i = 0; i < warps; ++i) total += partial[i];
    return total;
}

// One block per group of `width` values; a row of `groups` groups reads one
// part of `weight` per group.
__global__ void rms_norm_kernel(const float *x, const float *weight, float eps, int width, int groups, float *out) {
    const float *row = x + (size_t)blockIdx.x * width;
    float *target = out + (size_t)blockIdx.x * width;
    const float *w = weight + (size_t)(blockIdx.x % groups) * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += row[i] * row[i];
    float scale = rsqrtf(block_sum(sum) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) target[i] = row[i] * scale * w[i];
}

// x = f(scale * x): 0 identity, 1 silu, 2 sigmoid.
__global__ void activate_kernel(float *x, size_t length, float scale, int f) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) return;
    float v = scale * x[i];
    x[i] = f == 1 ? silu(v) : f == 2 ? sigmoid(v) : v;
}

__global__ void scale_rows_kernel(float *x, const float *s, size_t width, size_t length) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length) x[i] *= s[i / width];
}

// out[t, i] = mean_s(normed[t, s, i] * sigmoid(gate[t, s, i])).
__global__ void hyper_mix_kernel(const float *normed, const float *gate, int n, int streams, int width, float *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * width) return;
    size_t t = i / width, d = i % width;
    float sum = 0.0f;
    for (int s = 0; s < streams; ++s) {
        size_t at = (t * streams + s) * width + d;
        sum += normed[at] * sigmoid(gate[at]);
    }
    out[i] = sum / (float)streams;
}

// residual[t, s, i] += block[t, i] * 2 * sigmoid(weights[t, s]).
__global__ void hyper_combine_kernel(float *residual, const float *block, const float *weights, int n, int streams,
                                     int width) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * streams * width) return;
    size_t d = i % width, ts = i / width, t = ts / streams;
    residual[i] += block[t * width + d] * 2.0f * sigmoid(weights[ts]);
}

// hyper_combine_kernel, then out = rms_norm of each (token, stream) row of
// the residual with its part of `norm` (as rms_norm_kernel with `streams`
// groups): one block per row, which is read once.
__global__ void hyper_combine_norm_kernel(float *residual, const float *block, const float *weights, int streams,
                                          int width, const float *norm, float eps, float *out) {
    size_t ts = blockIdx.x, t = ts / streams;
    float *row = residual + ts * width;
    const float *add = block + t * width;
    const float *w = norm + (size_t)(ts % streams) * width;
    float *target = out + ts * width;
    float gain = 2.0f * sigmoid(weights[ts]);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = row[i] + add[i] * gain;
        row[i] = v;
        sum += v * v;
    }
    float scale = rsqrtf(block_sum(sum) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) target[i] = row[i] * scale * w[i];
}

// N-gram embedding, step 1: one block per (token, stream). The gate of the
// stream from the normalized key and query, then the gated value.
__global__ void ngram_gate_kernel(const float *key, const float *hidden, const float *value, const float *key_norm,
                                  const float *query_norm, int streams, int width, float eps, float *gated) {
    int t = blockIdx.x / streams, s = blockIdx.x % streams;
    size_t at = ((size_t)t * streams + s) * width;
    const float *k = key + at, *q = hidden + at;
    const float *nk = key_norm + (size_t)s * width, *nq = query_norm + (size_t)s * width;
    float kk = 0.0f, qq = 0.0f, kq = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        kk += k[i] * k[i];
        qq += q[i] * q[i];
        kq += k[i] * nk[i] * q[i] * nq[i];
    }
    kk = block_sum(kk);
    __syncthreads();
    qq = block_sum(qq);
    __syncthreads();
    kq = block_sum(kq);
    float dot = kq * rsqrtf(kk / (float)width + eps) * rsqrtf(qq / (float)width + eps) * rsqrtf((float)width);
    float signed_sqrt = dot == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    float g = sigmoid(signed_sqrt);
    for (int i = threadIdx.x; i < width; i += blockDim.x) gated[at + i] = value[(size_t)t * width + i] * g;
}

// Step 2: the convolution's input, rms_norm(gated) per (token, stream), into
// row `rows + t` of `inputs` (whose first rows are the history).
__global__ void ngram_norm_kernel(const float *gated, const float *conv_norm, int streams, int width, float eps,
                                  int rows, float *inputs) {
    int t = blockIdx.x / streams, s = blockIdx.x % streams;
    size_t channels = (size_t)streams * width;
    const float *g = gated + (size_t)t * channels + (size_t)s * width;
    float *target = inputs + ((size_t)rows + t) * channels + (size_t)s * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += g[i] * g[i];
    float scale = rsqrtf(block_sum(sum) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) target[i] = g[i] * scale * conv_norm[(size_t)s * width + i];
}

// Step 3: hidden += gated + silu(sum_k conv[k, c] * inputs[t + k * dilation, c]).
__global__ void ngram_conv_kernel(const float *inputs, const float *gated, const float *conv, int n, int channels,
                                  int taps, int dilation, float *hidden) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * channels) return;
    size_t t = i / channels, c = i % channels;
    float sum = 0.0f;
    for (int k = 0; k < taps; ++k) sum += conv[(size_t)k * channels + c] * inputs[(t + (size_t)k * dilation) * channels + c];
    hidden[i] += gated[i] + silu(sum);
}

// Mixtures of experts: rows gathered to an expert's input, its output rows
// scattered to their (token, slot), and the slots summed in slot order.
__global__ void gather_rows_kernel(const float *x, const int *rows, int count, int width, float *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)count * width) return;
    out[i] = x[(size_t)rows[i / width] * width + i % width];
}

__global__ void scatter_rows_kernel(const float *y, const int *rows, int count, int width, float *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)count * width) return;
    out[(size_t)rows[i / width] * width + i % width] = y[i];
}

template <bool MIXED>
__global__ void moe_combine_kernel(const float *slots, const float *weights, int shared, int host, int n, int k,
                                   int width, float *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * width) return;
    size_t t = i / width, d = i % width;
    float sum = 0.0f;
    for (int s = 0; s < k; ++s) {
        float w = weights[t * k + s];
        if (w == 0.0f) continue;
        const float *row = slots + (t * k + s) * width;
        if constexpr (MIXED) {
            size_t routes = (size_t)n * k;
            const float *indices = weights + routes + (shared ? n : 0);
            unsigned id = __float_as_uint(indices[t * k + s]);
            if (id) row = indices + routes + (size_t)(id - 1) * width;
        }
        sum += w * row[d];
    }
    size_t extra = (size_t)n * k;
    if (shared) {
        sum += weights[extra + t] * slots[(extra + t) * width + d];
        extra += n;
    }
    if (host) sum += slots[(extra + t) * width + d];
    out[i] = sum;
}

// Experts and chosen experts per token that moe_route_kernel handles at
// most: a warp keeps a token's scores in registers, EXPERTS / 32 per lane,
// and lane s keeps the token's slot s.
#define ROUTE_MAX_EXPERTS 1024
#define ROUTE_MAX_TOP_K 32

// Whether score a of expert ia comes before score b of expert ib in a
// route: the higher score, then the lower index; NaN last (as the CPU's
// Routing::better).
__device__ __forceinline__ bool route_before(float a, int ia, float b, int ib) {
    bool a_nan = a != a, b_nan = b != b;
    if (a_nan != b_nan) return b_nan;
    if (!a_nan && a != b) return a > b;
    return ia < ib;
}

// One warp per token: the gated scores of its `experts` logits, the `k`
// best (by score plus bias) in order, and their weights (normalized and
// scaled), as the CPU's Routing::route. ids and weights get n rows of k;
// with `shared`, weights[n * k + t] gets the shared expert's weight (the
// sigmoid of shared_logits[t], or 1 without them).
__global__ void moe_route_kernel(const float *logits, int n, int experts, int k, int gating, int normalize,
                                 float epsilon, int has_epsilon, float scale, const float *bias,
                                 const float *shared_logits, int shared, int *ids, float *weights) {
    constexpr int PER_LANE = ROUTE_MAX_EXPERTS / 32;
    int t = (int)(((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32), lane = threadIdx.x % 32;
    if (t >= n) return;
    const float *row = logits + (size_t)t * experts;
    float score[PER_LANE];
    float top = -INFINITY;
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) {
        int e = lane + 32 * j;
        score[j] = e < experts ? row[e] : -INFINITY;
        top = fmaxf(top, score[j]);
    }
    if (gating == ERTLM_GPU_GATING_SOFTMAX) {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, ERTLM_SHFL_XOR(top, mask));
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < PER_LANE; ++j) {
            score[j] = lane + 32 * j < experts ? expf(score[j] - top) : 0.0f;
            sum += score[j];
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) sum += ERTLM_SHFL_XOR(sum, mask);
#pragma unroll
        for (int j = 0; j < PER_LANE; ++j) score[j] /= sum;
    } else {
#pragma unroll
        for (int j = 0; j < PER_LANE; ++j) {
            float v = score[j];
            score[j] = gating == ERTLM_GPU_GATING_SIGMOID ? sigmoid(v) : sqrtf(v > 20.0f ? v : log1pf(expf(v)));
        }
    }
    // Experts past the last are never chosen.
    unsigned taken = 0;
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j)
        if (lane + 32 * j >= experts) taken |= 1u << j;
    int my_expert = 0;
    float my_weight = 0.0f;
    for (int slot = 0; slot < k; ++slot) {
        // The lane's best untaken expert, then the warp's (-1: none).
        float best = 0.0f;
        int index = -1;
#pragma unroll
        for (int j = 0; j < PER_LANE; ++j) {
            int e = lane + 32 * j;
            float choice = score[j] + (bias != NULL && e < experts ? bias[e] : 0.0f);
            bool open = ((taken >> j) & 1u) == 0;
            if (open && (index < 0 || route_before(choice, e, best, index))) {
                best = choice;
                index = e;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float other = ERTLM_SHFL_XOR(best, mask);
            int other_index = ERTLM_SHFL_XOR(index, mask);
            if (other_index >= 0 && (index < 0 || route_before(other, other_index, best, index))) {
                best = other;
                index = other_index;
            }
        }
        // The owner of the expert marks it and hands over its score.
        float chosen = 0.0f;
#pragma unroll
        for (int j = 0; j < PER_LANE; ++j)
            if (index == lane + 32 * j) {
                taken |= 1u << j;
                chosen = score[j];
            }
        chosen = ERTLM_SHFL(chosen, index % 32);
        if (lane == slot) {
            my_expert = index;
            my_weight = chosen;
        }
    }
    if (normalize) {
        // Summed in the route's order, as the CPU.
        float sum = 0.0f;
        for (int slot = 0; slot < k; ++slot) sum += ERTLM_SHFL(my_weight, slot);
        sum = has_epsilon ? sum + epsilon : fmaxf(sum, 6.103515625e-05f);  // 2^-14
        my_weight /= sum;
    }
    if (scale != 1.0f) my_weight *= scale;
    if (lane < k) {
        ids[(size_t)t * k + lane] = my_expert;
        weights[(size_t)t * k + lane] = my_weight;
    }
    if (shared && lane == 0) weights[(size_t)n * k + t] = shared_logits != NULL ? sigmoid(shared_logits[t]) : 1.0f;
}

// One block: the `items` slots of ids (n rows of k experts, each below
// `experts`) sorted by expert, sorted slot p reading token rows[p] and
// writing targets[p] (its slot), and tiles of at most `tile_tokens` sorted
// slots of one expert (ExpertTile triples, in order of expert), max_tiles at
// most, their number in *live. The slots of an expert are in no particular
// order (each one's row is computed on its own). Slots naming no expert are
// left out.
__global__ __launch_bounds__(1024) void expert_lists_kernel(const int *ids, int items, int k, int experts,
                                                            int tile_tokens, int max_tiles, int *rows, int *targets,
                                                            int *tiles, int *live) {
    __shared__ int count[ROUTE_MAX_EXPERTS];
    __shared__ int next[ROUTE_MAX_EXPERTS];  // the first sorted slot, then the next free one
    __shared__ int first_tile[ROUTE_MAX_EXPERTS];
    __shared__ int tile_count;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) count[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < items; i += blockDim.x) {
        int e = ids[i];
        if (e >= 0 && e < experts) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int at = 0, tile = 0;
        for (int e = 0; e < experts; ++e) {
            next[e] = at;
            first_tile[e] = tile;
            at += count[e];
            tile += (count[e] + tile_tokens - 1) / tile_tokens;
        }
        tile_count = min(tile, max_tiles);
        *live = tile_count;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x)
        for (int j = 0; j * tile_tokens < count[e]; ++j) {
            int tile = first_tile[e] + j;
            if (tile >= max_tiles) break;
            tiles[3 * tile] = e;
            tiles[3 * tile + 1] = next[e] + j * tile_tokens;
            tiles[3 * tile + 2] = min(tile_tokens, count[e] - j * tile_tokens);
        }
    __syncthreads();
    for (int i = threadIdx.x; i < items; i += blockDim.x) {
        int e = ids[i];
        if (e < 0 || e >= experts) continue;
        int p = atomicAdd(&next[e], 1);
        rows[p] = i / k;
        targets[p] = i;
    }
}

__global__ void add_kernel(float *x, const float *y, size_t length) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length) x[i] += y[i];
}

// limit <= 0: no limit.
__global__ void swiglu_kernel(float *gate, const float *up, size_t length, float limit) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) return;
    if (limit > 0.0f) {
        gate[i] = silu(fminf(gate[i], limit)) * fminf(fmaxf(up[i], -limit), limit);
    } else {
        gate[i] = silu(gate[i]) * up[i];
    }
}

// out[t, i] = sum_s w[t, s] * x[t, s, i].
__global__ void stream_mix_kernel(const float *x, const float *w, int n, int streams, int width, float *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * width) return;
    size_t t = i / width, d = i % width;
    float sum = 0.0f;
    for (int s = 0; s < streams; ++s) sum += w[t * streams + s] * x[(t * streams + s) * width + d];
    out[i] = sum;
}

// out[t, d, i] = post[t, d] * block[t, i] + sum_s comb[t, d, s] * x[t, s, i].
__global__ void stream_post_kernel(const float *block, const float *x, const float *post, const float *comb, int n,
                                   int streams, int width, float *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * streams * width) return;
    size_t k = i % width, td = i / width, t = td / streams;
    float sum = post[td] * block[t * width + k];
    for (int s = 0; s < streams; ++s) sum += comb[td * streams + s] * x[(t * streams + s) * width + k];
    out[i] = sum;
}

__global__ void copy_columns_kernel(const float *src, size_t src_row, size_t src_at, float *dst, size_t dst_row,
                                    size_t dst_at, int n, int width) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * width) return;
    size_t t = i / width, k = i % width;
    dst[t * dst_row + dst_at + k] = src[t * src_row + src_at + k];
}

// One block per (token, head): normalize the head's `width` values (norm 0:
// none, 1: plain, 2: with weight), then rotate rope_pairs pairs from
// rope_offset (pairs i, i + rope_pairs, or 2i, 2i + 1 when interleaved) by
// sign * position * inverse_frequencies[i], scaling them by `scale`.
__global__ void heads_kernel(float *x, int heads, int row, int stride, int offset, int width, int norm,
                             const float *weight, float eps, const float *inverse_frequencies, int rope_pairs,
                             int rope_offset, int interleaved, float sign, float scale, int start) {
    int t = blockIdx.x / heads, h = blockIdx.x % heads;
    float *head = x + (size_t)t * row + (size_t)h * stride + offset;
    if (norm != 0) {
        float sum = 0.0f;
        for (int i = threadIdx.x; i < width; i += blockDim.x) sum += head[i] * head[i];
        float scale = rsqrtf(block_sum(sum) / (float)width + eps);
        __syncthreads();
        for (int i = threadIdx.x; i < width; i += blockDim.x) head[i] = head[i] * scale * (norm == 2 ? weight[i] : 1.0f);
        __syncthreads();
    }
    for (int i = threadIdx.x; i < rope_pairs; i += blockDim.x) {
        float angle = (float)(start + t) * inverse_frequencies[i];
        float s, c;
        sincosf(angle, &s, &c);
        s *= sign * scale;
        c *= scale;
        int a_at = rope_offset + (interleaved ? 2 * i : i);
        int b_at = rope_offset + (interleaved ? 2 * i + 1 : i + rope_pairs);
        float a = head[a_at], b = head[b_at];
        head[a_at] = a * c - b * s;
        head[b_at] = a * s + b * c;
    }
}

// ---------------------------------------------------------------------------
// Attention.
// ---------------------------------------------------------------------------
//
// Keys and values live in paged caches: a cache of `width` values per
// position (kv_heads * head_dim) is a table of pages, each a pointer the GPU
// can read (device memory, or pinned host memory read across the bus), page
// i holding positions i * KV_PAGE .. + KV_PAGE. A page of KV_F16 holds the
// keys (f16, KV_PAGE rows of width) then the values; a page of KV_Q8 holds
// the keys then the values as int8, then the keys' scales then the values'
// (f16, one per 32 values of a row): value = scale * int8, as ggml's Q8_0.
//
// Every attention computes in the log2 domain: queries are scaled by
// log2(e) / sqrt(head_dim) and probabilities are exp2 of the scores.

#define KV_PAGE ERTLM_GPU_KV_PAGE
#define LOG2E 1.4426950408889634f

__host__ __device__ __forceinline__ size_t kv_page_bytes(int kv_type, int width) {
    size_t values = (size_t)KV_PAGE * width;
    return kv_type == ERTLM_GPU_KV_F16 ? 4 * values : 2 * values + 2 * (values / 32) * 2;
}

// Value c of the keys (part 0) or values (part 1) of position p.
template <int KV>
__device__ __forceinline__ float kv_load(const uint64_t *pages, int width, int p, int part, int c) {
    const uint8_t *page = (const uint8_t *)pages[p / KV_PAGE];
    size_t at = ((size_t)part * KV_PAGE + p % KV_PAGE) * width + c;
    if (KV == ERTLM_GPU_KV_F16) return __half2float(((const __half *)page)[at]);
    const __half *scales = (const __half *)(page + 2 * (size_t)KV_PAGE * width);
    return __half2float(scales[at / 32]) * (float)((const int8_t *)page)[at];
}

// Eight consecutive values from c (a multiple of 8) as f16.
template <int KV>
__device__ __forceinline__ uint4 kv_load8_half(const uint64_t *pages, int width, int p, int part, int c) {
    const uint8_t *page = (const uint8_t *)pages[p / KV_PAGE];
    size_t at = ((size_t)part * KV_PAGE + p % KV_PAGE) * width + c;
    if (KV == ERTLM_GPU_KV_F16) return *(const uint4 *)(page + 2 * at);
    const __half *scales = (const __half *)(page + 2 * (size_t)KV_PAGE * width);
    float d = __half2float(scales[at / 32]);
    uint2 raw = *(const uint2 *)(page + at);
    const int8_t *q = (const int8_t *)&raw;
    uint4 result;
    __half *h = (__half *)&result;
#pragma unroll
    for (int e = 0; e < 8; ++e) h[e] = __float2half(d * (float)q[e]);
    return result;
}

// Write n rows of keys and values (f32) at positions start .. start + n.
// f16: one thread per value. Q8: one warp per group of 32 values, as
// ggml's quantize_row_q8_0_ref.
__global__ void kv_write_f16_kernel(const float *keys, const float *values, int n, int width, int start,
                                    const uint64_t *pages) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t length = (size_t)n * width;
    if (i >= 2 * length) return;
    int part = i >= length;
    size_t j = part ? i - length : i;
    int t = (int)(j / width), c = (int)(j % width), p = start + t;
    uint8_t *page = (uint8_t *)pages[p / KV_PAGE];
    size_t at = ((size_t)part * KV_PAGE + p % KV_PAGE) * width + c;
    ((__half *)page)[at] = __float2half((part ? values : keys)[j]);
}

__global__ void kv_write_q8_kernel(const float *keys, const float *values, int n, int width, int start,
                                   const uint64_t *pages) {
    size_t group = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    size_t groups = (size_t)n * width / 32;
    if (group >= 2 * groups) return;
    int part = group >= groups;
    size_t j = (part ? group - groups : group) * 32 + lane;
    int t = (int)(j / width), c = (int)(j % width), p = start + t;
    float x = (part ? values : keys)[j];
    float amax = fabsf(x);
    for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, ERTLM_SHFL_XOR(amax, mask));
    float d = amax / 127.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t *page = (uint8_t *)pages[p / KV_PAGE];
    size_t at = ((size_t)part * KV_PAGE + p % KV_PAGE) * width + c;
    ((int8_t *)page)[at] = (int8_t)roundf(x * id);
    if (lane == 0) ((__half *)(page + 2 * (size_t)KV_PAGE * width))[at / 32] = __float2half(d);
}

// Copy `bytes` (a multiple of 16) between any memory the GPU can read and
// write (device or pinned host memory), by a kernel.
__global__ void copy16_kernel(uint4 *destination, const uint4 *source, size_t count) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
        destination[i] = source[i];
}

// Which positions a token attends to. Without counts, every position up to
// its own. With them, the `block`-sized blocks listed for it (counts[t] block
// numbers, ascending, at blocks[t * width ..]) and then its own incomplete
// block (positions (p + 1) / block * block ..= p).
struct AttentionSelection {
    const int *counts;
    const int *blocks;
    int width;
    int block;
};

__device__ __forceinline__ int attention_items(const AttentionSelection s, int t, int p) {
    if (s.counts == NULL) return p + 1;
    return s.counts[t] * s.block + p - (p + 1) / s.block * s.block + 1;
}

__device__ __forceinline__ int attention_position(const AttentionSelection s, int t, int p, int i) {
    if (s.counts == NULL) return i;
    int chosen = s.counts[t] * s.block;
    if (i < chosen) return s.blocks[(size_t)t * s.width + i / s.block] * s.block + i % s.block;
    return (p + 1) / s.block * s.block + i - chosen;
}

// C consecutive values from c (a multiple of C) of the keys (part 0) or
// values (part 1) of position p, read in one load where the type allows.
template <int KV, int C>
__device__ __forceinline__ void kv_load_run(const uint64_t *pages, int width, int p, int part, int c, float *out) {
    const uint8_t *page = (const uint8_t *)pages[p / KV_PAGE];
    size_t at = ((size_t)part * KV_PAGE + p % KV_PAGE) * width + c;
    if (KV == ERTLM_GPU_KV_F16) {
        const __half *h = (const __half *)page + at;
        if (C % 8 == 0) {
#pragma unroll
            for (int i = 0; i < C; i += 8) {
                uint4 raw = *(const uint4 *)(h + i);
                const __half *x = (const __half *)&raw;
#pragma unroll
                for (int e = 0; e < 8; ++e) out[i + e] = __half2float(x[e]);
            }
        } else if (C == 4) {
            uint2 raw = *(const uint2 *)h;
            const __half *x = (const __half *)&raw;
#pragma unroll
            for (int e = 0; e < 4; ++e) out[e] = __half2float(x[e]);
        } else {
#pragma unroll
            for (int e = 0; e < C; ++e) out[e] = __half2float(h[e]);
        }
    } else {
        const __half *scales = (const __half *)(page + 2 * (size_t)KV_PAGE * width);
        const int8_t *q = (const int8_t *)page + at;
        if (C % 8 == 0) {
#pragma unroll
            for (int i = 0; i < C; i += 8) {
                float d = __half2float(scales[(at + i) / 32]);
                uint2 raw = *(const uint2 *)(q + i);
                const int8_t *x = (const int8_t *)&raw;
#pragma unroll
                for (int e = 0; e < 8; ++e) out[i + e] = d * (float)x[e];
            }
        } else {
#pragma unroll
            for (int e = 0; e < C; ++e) out[e] = __half2float(scales[(at + e) / 32]) * (float)q[e];
        }
    }
}

// Attention of few tokens over many positions (flash decoding): a block per
// (split, key/value head and up to G of its query heads, token). Split s
// takes its share of the token's positions; each warp of the block takes
// every eighth of them and keeps its own online softmax, so that warps never
// wait for each other until they merge at the end. A warp reads a whole key
// and value row per position (lane l the C values from C l), which all G
// query heads of the key/value head share. Each split writes its
// unnormalized output, running maximum and sum to `part` (or, as the only
// split, the gated result to `out`); attention_combine_kernel merges splits.
#define SPLIT_THREADS 256
#define SPLIT_WARPS (SPLIT_THREADS / 32)

template <int D> struct SplitShape {
    // Values per lane: the fewest that divide D among at most 32 lanes.
    static constexpr int values(int c) { return D % c == 0 && D / c <= 32 ? c : values(c + 1); }
    static const int C = values(1);
    static const int LANES = D / C;
    // Query heads per block.
    static const int G = D <= 256 ? 8 : 4;
};

// Query heads per block of attention_split_kernel for head_dim.
static int split_group(int head_dim) { return head_dim <= 256 ? 8 : 4; }

template <int D, int KV>
__global__ __launch_bounds__(SPLIT_THREADS) void attention_split_kernel(const float *query_gate, const uint64_t *pages,
                                                                         int start, int heads, int kv_heads,
                                                                         AttentionSelection selection, int splits,
                                                                         float *part, float *out) {
    constexpr int C = SplitShape<D>::C, LANES = SplitShape<D>::LANES, GMAX = SplitShape<D>::G;
    __shared__ float maxima[SPLIT_WARPS][GMAX], sums[SPLIT_WARPS][GMAX];
    __shared__ float merged[GMAX][D];
    int group = heads / kv_heads, chunks = (group + GMAX - 1) / GMAX;
    int kv = blockIdx.y / chunks, h0 = kv * group + (blockIdx.y % chunks) * GMAX;
    int G = min(GMAX, (kv + 1) * group - h0);
    int s = blockIdx.x, t = blockIdx.z, p = start + t;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    bool active = lane < LANES;
    int column = kv * D + (active ? lane * C : 0);
    int width = kv_heads * D;
    const float scale = rsqrtf((float)D) * LOG2E;
    float q[GMAX][C];
#pragma unroll
    for (int g = 0; g < GMAX; ++g)
#pragma unroll
        for (int i = 0; i < C; ++i)
            q[g][i] = g < G && active ? query_gate[((size_t)t * heads + h0 + g) * 2 * D + lane * C + i] * scale : 0.0f;
    float acc[GMAX][C], highest[GMAX], total[GMAX];
#pragma unroll
    for (int g = 0; g < GMAX; ++g) {
        highest[g] = -INFINITY;
        total[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < C; ++i) acc[g][i] = 0.0f;
    }
    for (int i = threadIdx.x; i < GMAX * D; i += SPLIT_THREADS) merged[i / D][i % D] = 0.0f;
    int items = attention_items(selection, t, p);
    int per = (items + splits - 1) / splits;
    int begin = min(items, s * per), end = min(items, begin + per);
    for (int item = begin + warp; item < end; item += SPLIT_WARPS) {
        int position = attention_position(selection, t, p, item);
        float k[C], v[C];
        kv_load_run<KV, C>(pages, width, position, 0, column, k);
        kv_load_run<KV, C>(pages, width, position, 1, column, v);
#pragma unroll
        for (int g = 0; g < GMAX; ++g) {
            if (g >= G) continue;
            float score = 0.0f;
#pragma unroll
            for (int i = 0; i < C; ++i) score += q[g][i] * k[i];
            for (int mask = 16; mask > 0; mask >>= 1) score += ERTLM_SHFL_XOR(score, mask);
            if (score > highest[g]) {
                float correction = exp2f(highest[g] - score);
                highest[g] = score;
                total[g] *= correction;
#pragma unroll
                for (int i = 0; i < C; ++i) acc[g][i] *= correction;
            }
            float weight = exp2f(score - highest[g]);
            total[g] += weight;
#pragma unroll
            for (int i = 0; i < C; ++i) acc[g][i] += weight * v[i];
        }
    }
    // Merge the warps: each rescales to the block's maximum and adds, one
    // warp after another so that the sum is the same on every run.
    if (lane == 0)
#pragma unroll
        for (int g = 0; g < GMAX; ++g) {
            maxima[warp][g] = highest[g];
            sums[warp][g] = total[g];
        }
    __syncthreads();
    float scales[GMAX];
#pragma unroll
    for (int g = 0; g < GMAX; ++g) {
        float block_max = -INFINITY;
        for (int w = 0; w < SPLIT_WARPS; ++w) block_max = fmaxf(block_max, maxima[w][g]);
        scales[g] = highest[g] == -INFINITY ? 0.0f : exp2f(highest[g] - block_max);
    }
    for (int w = 0; w < SPLIT_WARPS; ++w) {
        if (warp == w && active)
#pragma unroll
            for (int g = 0; g < GMAX; ++g)
#pragma unroll
                for (int i = 0; i < C; ++i) merged[g][lane * C + i] += acc[g][i] * scales[g];
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < GMAX; ++g) {
        if (g >= G) continue;
        float block_max = -INFINITY;
        for (int w = 0; w < SPLIT_WARPS; ++w) block_max = fmaxf(block_max, maxima[w][g]);
        if (warp == 0 && lane == 0) {
            float sum = 0.0f;
            for (int w = 0; w < SPLIT_WARPS; ++w)
                if (maxima[w][g] != -INFINITY) sum += sums[w][g] * exp2f(maxima[w][g] - block_max);
            highest[g] = block_max;
            total[g] = sum;
        }
    }
    __syncthreads();
    if (warp == 0 && lane == 0)
        for (int g = 0; g < G; ++g) {
            maxima[0][g] = highest[g];
            sums[0][g] = total[g];
        }
    __syncthreads();
    for (int i = threadIdx.x; i < G * D; i += SPLIT_THREADS) {
        int g = i / D, d = i % D;
        size_t row = (size_t)t * heads + h0 + g;
        if (splits == 1) {
            float gate = query_gate[row * 2 * D + D + d];
            out[row * D + d] = (sums[0][g] > 0.0f ? merged[g][d] / sums[0][g] : 0.0f) * sigmoid(gate);
        } else {
            float *own = part + (row * splits + s) * (D + 2);
            own[d] = merged[g][d];
            if (d == 0) {
                own[D] = maxima[0][g];
                own[D + 1] = sums[0][g];
            }
        }
    }
}

// Merge the splits of the attention kernels: a block per (token, head).
__global__ void attention_combine_kernel(const float *part, const float *query_gate, int D, int splits, float *out) {
    size_t row = blockIdx.x;
    const float *base = part + row * splits * (D + 2);
    float highest = -INFINITY;
    for (int s = 0; s < splits; ++s) highest = fmaxf(highest, base[s * (D + 2) + D]);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float numerator = 0.0f, denominator = 0.0f;
        for (int s = 0; s < splits; ++s) {
            float m = base[s * (D + 2) + D];
            if (m == -INFINITY) continue;
            float w = exp2f(m - highest);
            numerator += w * base[s * (D + 2) + d];
            denominator += w * base[s * (D + 2) + D + 1];
        }
        float gate = query_gate[row * 2 * D + D + d];
        out[row * D + d] = (denominator > 0.0f ? numerator / denominator : 0.0f) * sigmoid(gate);
    }
}

// The bits of a selection: per token `words` words, bit b set when block b
// is listed for it. One block per token.
__global__ void selection_mask_kernel(const int *counts, const int *blocks, int width, int words, unsigned *mask) {
    int t = blockIdx.x;
    unsigned *own = mask + (size_t)t * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) own[i] = 0;
    __syncthreads();
    const int *list = blocks + (size_t)t * width;
    for (int i = threadIdx.x; i < counts[t]; i += blockDim.x) atomicOr(&own[list[i] / 32], 1u << (list[i] % 32));
}

// The blocks some token of a group attends to, for the matrix kernel's list
// mode: group g is tokens g * queries .. (g + 1) * queries - 1 (of n, at
// positions start + t); its list, at list + g * stride, holds in order the
// blocks whose bits (see selection_mask_kernel) any of them has, and the
// blocks of their own incomplete blocks (positions (p + 1) / block * block
// to p), and counts[g] says how many. One block of 256 threads per group.
#define GROUP_LIST_THREADS 256
__global__ __launch_bounds__(GROUP_LIST_THREADS) void group_blocks_kernel(const unsigned *mask, int words, int n,
                                                                         int queries, int start, int block, int stride,
                                                                         int *list, int *counts) {
    __shared__ int offsets[GROUP_LIST_THREADS];
    int g = blockIdx.x;
    int t0 = g * queries, t1 = min(n, t0 + queries) - 1;
    // Incomplete blocks: from the first token's to the last token's.
    int tail_first = (start + t0 + 1) / block, tail_last = (start + t1) / block;
    int per = (words + GROUP_LIST_THREADS - 1) / GROUP_LIST_THREADS;
    int w0 = threadIdx.x * per, w1 = min(words, w0 + per);
    auto bits = [&](int w) -> unsigned {
        unsigned word = 0;
        for (int t = t0; t <= t1; ++t) word |= mask[(size_t)t * words + w];
        for (int b = max(w * 32, tail_first); b <= min(w * 32 + 31, tail_last); ++b) word |= 1u << (b - w * 32);
        return word;
    };
    int own = 0;
    for (int w = w0; w < w1; ++w) own += __popc(bits(w));
    offsets[threadIdx.x] = own;
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
        for (int i = 0; i < GROUP_LIST_THREADS; ++i) {
            int c = offsets[i];
            offsets[i] = total;
            total += c;
        }
        counts[g] = min(total, stride);
    }
    __syncthreads();
    int at = offsets[threadIdx.x];
    int *out = list + (size_t)g * stride;
    for (int w = w0; w < w1; ++w) {
        unsigned word = bits(w);
        while (word != 0) {
            int b = __ffs(word) - 1;
            word &= word - 1;
            if (at < stride) out[at] = w * 32 + b;
            ++at;
        }
    }
}

#if defined(ERTLM_WMMA_GFX12)
// Position p's row of keys (part 0) or values (part 1) in an f16 cache.
__device__ __forceinline__ const _Float16 *kv_half_row(const uint64_t *pages, int width, int p, int part) {
    const _Float16 *page = (const _Float16 *)pages[p / KV_PAGE];
    return page + ((size_t)part * KV_PAGE + p % KV_PAGE) * width;
}

// The operand of global_load_tr_b128_v8f16: eight f16 in global memory.
typedef __fp16 Half8Vector __attribute__((__vector_size__(16)));
typedef __attribute__((address_space(1))) Half8Vector GlobalHalf8;
#endif

// Attention of many tokens on matrix cores (RDNA 4), for head sizes D of 128
// and 256. A block of eight row groups of sixteen rows takes `queries`
// consecutive tokens and every query head of one key/value head (rows =
// queries * group, at most 128); a row group is one wave, or for D = 256
// two waves that each take half of the dimensions and add their partial
// scores in shared memory. Each key and value read from the cache serves
// all of them. Per 16 positions, a wave computes the transposed scores
// S' = K Q' (positions x rows), so that the probabilities P' are already
// laid out as the second operand of O' += V' P' (D x rows); the online
// softmax then reduces over the eight positions of a lane and the other
// half of the wave. Keys and values are staged in shared memory as f16;
// queries and probabilities are rounded to f16, sums and outputs are f32.
//
// With `mask` (see selection_mask_kernel), a token attends to the blocks
// of `block` positions whose bits are set and to its own incomplete block;
// a tile of 16 positions that no token of the block attends to is skipped.
// With `list` as well (see group_blocks_kernel; block divides 16), the
// tiles are not the positions in order but the listed blocks of the
// block's tokens, 16 / block at a time, so that a sparse selection costs
// what its blocks cost, not the whole context.
// Split z of `splits` takes its share of the tiles (see the split kernel
// for `part`).
// Waves that share the head dimensions of one row group of the kernel below:
// two for D = 256, so that a wave keeps queries and outputs for D / 2
// dimensions in registers instead of spilling them.
template <int D> struct WMMAAttentionShape {
    static const int PARTS = D > 128 ? 2 : 1;
    static const int THREADS = 256 * PARTS;
};

template <int D, int KV>
__global__ __launch_bounds__(WMMAAttentionShape<D>::THREADS) void wmma_attention_kernel(
    const float *query_gate, const uint64_t *pages, int n, int start, int heads, int kv_heads, int queries,
    const unsigned *mask, int mask_words, int block, const int *list, const int *list_counts, int list_stride,
    int splits, float *part, float *out) {
#if defined(ERTLM_WMMA_GFX12)
    constexpr int PARTS = WMMAAttentionShape<D>::PARTS, DP = D / PARTS, TILES = DP / 16;
    __shared__ __attribute__((aligned(16))) _Float16 ks[16][D + 8];
    // Values transposed (dimension x position), so that a lane reads its
    // eight positions of a dimension in one load.
    __shared__ __attribute__((aligned(16))) _Float16 vt_s[D][16 + 8];
    // Partial scores of each part, summed by both waves of a row group.
    __shared__ float partial[PARTS > 1 ? 8 : 1][PARTS][32][8];
    int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    int share = wave % PARTS, rank = wave / PARTS, d0 = share * DP;
    int group = heads / kv_heads, rows = queries * group;
    int kv = blockIdx.y, s = blockIdx.z;
    int q = lane % 16, half = lane / 16;
    int row = rank * 16 + q;
    int t0 = blockIdx.x * queries, t = t0 + row / group;
    bool query = row < rows && t < n;
    int h = kv * group + row % group;
    int p = start + t;
    const float *qg = query_gate + ((size_t)(query ? t : 0) * heads + (query ? h : 0)) * 2 * D;
    const float scale = rsqrtf((float)D) * LOG2E;
    wmma_half8 qf[TILES];
#pragma unroll
    for (int i = 0; i < TILES; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
            qf[i][e] = query ? (_Float16)(qg[d0 + i * 16 + 8 * half + e] * scale) : (_Float16)0.0f;
    wmma_float8 o[TILES];
#pragma unroll
    for (int i = 0; i < TILES; ++i) o[i] = (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0};
    float running_max = -INFINITY, running_sum = 0.0f;
    int width = kv_heads * D;
    int last = start + min(t0 + queries - 1, n - 1);
    const int *own_list = list != NULL ? list + (size_t)blockIdx.x * list_stride : NULL;
    int listed = list != NULL ? list_counts[blockIdx.x] : 0;
    int tiles = list != NULL ? (listed * block + 15) / 16 : last / 16 + 1;
    int per = (tiles + splits - 1) / splits;
    int tile_end = min(tiles, (s + 1) * per);
    int tail = mask != NULL ? (p + 1) / block * block : 0;
    // The position of a tile's row r: in order, or (list mode) the r-th
    // position of its listed blocks; -1 past the end of the list.
    auto position_of = [&](int tile, int r) -> int {
        if (list == NULL) return tile * 16 + r;
        int i = tile * 16 + r, entry = i / block;
        return entry < listed ? own_list[entry] * block + i % block : -1;
    };
    for (int tile = s * per; tile < tile_end; ++tile) {
        int p0 = tile * 16;
        bool need = query && (list != NULL || p0 <= p);
        if (mask != NULL && list == NULL && need) {
            bool any = p0 + 15 >= tail;
            for (int b = p0 / block; !any && b <= (p0 + 15) / block && b < tail / block; ++b)
                any = (mask[(size_t)t * mask_words + b / 32] >> (b % 32)) & 1u;
            need = any;
        }
        if (!__syncthreads_or(need)) continue;
        for (int i = threadIdx.x; i < 16 * D / 8; i += blockDim.x) {
            int r = i / (D / 8), c = (i % (D / 8)) * 8, position = position_of(tile, r);
            uint4 k = make_uint4(0, 0, 0, 0), v = make_uint4(0, 0, 0, 0);
            if (position >= 0 && position <= last) {
                k = kv_load8_half<KV>(pages, width, position, 0, kv * D + c);
                v = kv_load8_half<KV>(pages, width, position, 1, kv * D + c);
            }
            *(uint4 *)&ks[r][c] = k;
            const _Float16 *vh = (const _Float16 *)&v;
#pragma unroll
            for (int e = 0; e < 8; ++e) vt_s[c + e][r] = vh[e];
        }
        __syncthreads();
        wmma_float8 sc = (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < TILES; ++i)
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                *(const wmma_half8 *)&ks[q][d0 + i * 16 + 8 * half], qf[i], sc);
        if (PARTS > 1) {
#pragma unroll
            for (int e = 0; e < 8; ++e) partial[rank][share][lane][e] = sc[e];
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float total = 0.0f;
#pragma unroll
                for (int j = 0; j < PARTS; ++j) total += partial[rank][j][lane][e];
                sc[e] = total;
            }
        }
        // sc[e]: position p0 + 8 half + e for this lane's row.
        float tile_max = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int position = position_of(tile, 8 * half + e);
            bool seen = query && position >= 0 && position <= p;
            if (mask != NULL && seen && position < tail) {
                int b = position / block;
                seen = (mask[(size_t)t * mask_words + b / 32] >> (b % 32)) & 1u;
            }
            sc[e] = seen ? sc[e] : -INFINITY;
            tile_max = fmaxf(tile_max, sc[e]);
        }
        tile_max = fmaxf(tile_max, ERTLM_SHFL_XOR(tile_max, 16));
        float new_max = fmaxf(running_max, tile_max);
        float correction = new_max == -INFINITY ? 1.0f : exp2f(running_max - new_max);
        float sum = 0.0f;
        wmma_half8 pf;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float probability = sc[e] == -INFINITY ? 0.0f : exp2f(sc[e] - new_max);
            sum += probability;
            pf[e] = (_Float16)probability;
        }
        sum += ERTLM_SHFL_XOR(sum, 16);
        running_sum = running_sum * correction + sum;
        running_max = new_max;
#pragma unroll
        for (int i = 0; i < TILES; ++i)
            o[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                *(const wmma_half8 *)&vt_s[d0 + i * 16 + q][8 * half], pf, o[i] * correction);
        __syncthreads();
    }
    if (!query) return;
    size_t target = (size_t)t * heads + h;
    if (splits == 1) {
#pragma unroll
        for (int i = 0; i < TILES; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                int d = d0 + i * 16 + 8 * half + e;
                out[target * D + d] = (running_sum > 0.0f ? o[i][e] / running_sum : 0.0f) * sigmoid(qg[D + d]);
            }
        return;
    }
    float *own = part + (target * splits + s) * (D + 2);
#pragma unroll
    for (int i = 0; i < TILES; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) own[d0 + i * 16 + 8 * half + e] = o[i][e];
    if (half == 0 && share == 0) {
        own[D] = running_max;
        own[D + 1] = running_sum;
    }
#endif
}

// wmma_attention_kernel's list mode for one row group of 16 rows: 16 / group
// tokens (2 for 8 heads per key head) with their own list, the union of
// their blocks. The fewer the tokens, the smaller the union (16 tokens'
// is about 8.6 times one token's selection at 128K), but the fewer rows
// share each key read. As in Strata's gfx12 prompt attention, a block is
// one row group whose waves own 64 of the D dimensions each: keys go from
// memory straight into the matrix operands (a lane's eight dimensions of
// one key are contiguous), each wave's slice of the values goes through
// shared memory transposed, and the waves add their partial scores there.
// About 7 KiB of shared memory for D = 256, so that many blocks share a
// compute unit.
template <int D> struct WMMAListShape {
    static const int PARTS = D / 64;
    static const int THREADS = 32 * PARTS;
};

template <int D, int KV>
__global__ __launch_bounds__(WMMAListShape<D>::THREADS) void wmma_list_attention_kernel(
    const float *query_gate, const uint64_t *pages, int n, int start, int heads, int kv_heads, int queries,
    const unsigned *mask, int mask_words, int block, const int *list, const int *list_counts, int list_stride,
    int splits, float *part, float *out) {
#if defined(ERTLM_WMMA_GFX12)
    constexpr int PARTS = WMMAListShape<D>::PARTS, DP = 64, TILES = DP / 16;
    __shared__ __attribute__((aligned(16))) _Float16 vt_s[KV == ERTLM_GPU_KV_F16 ? 1 : PARTS][DP][16 + 8];
    __shared__ float partial[PARTS][32][8];
    int lane = threadIdx.x % 32, share = threadIdx.x / 32, d0 = share * DP;
    int group = heads / kv_heads, rows = queries * group;
    int kv = blockIdx.y, s = blockIdx.z;
    int q = lane % 16, half = lane / 16;
    int t0 = blockIdx.x * queries, t = t0 + q / group;
    bool query = q < rows && t < n;
    int h = kv * group + q % group;
    int p = start + t;
    const float *qg = query_gate + ((size_t)(query ? t : 0) * heads + (query ? h : 0)) * 2 * D;
    const float scale = rsqrtf((float)D) * LOG2E;
    wmma_half8 qf[TILES];
#pragma unroll
    for (int i = 0; i < TILES; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
            qf[i][e] = query ? (_Float16)(qg[d0 + i * 16 + 8 * half + e] * scale) : (_Float16)0.0f;
    wmma_float8 o[TILES];
#pragma unroll
    for (int i = 0; i < TILES; ++i) o[i] = (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0};
    float running_max = -INFINITY, running_sum = 0.0f;
    int width = kv_heads * D;
    int last = start + min(t0 + queries - 1, n - 1);
    const int *own_list = list + (size_t)blockIdx.x * list_stride;
    int listed = list_counts[blockIdx.x];
    int tiles = (listed * block + 15) / 16;
    int per = (tiles + splits - 1) / splits;
    int tile_end = min(tiles, (s + 1) * per);
    int tail = (p + 1) / block * block;
    // The r-th position of the listed blocks; -1 past the end of the list.
    auto position_of = [&](int tile, int r) -> int {
        int i = tile * 16 + r, entry = i / block;
        return entry < listed ? own_list[entry] * block + i % block : -1;
    };
    // A tile's reads, one tile ahead: this lane's key (row q of the matrix
    // operand, eight of this wave's dimensions at a time), the same
    // position's values (its quarter of the wave's slice), the position
    // and, bit j for token t0 + j, whether that token selected its block.
    // f16 values come transposed straight into the matrix operand
    // (global_load_tr_b128: lane L gets element L % 8 of the eight rows
    // lanes 8 (L / 8) .. + 7 point at), so lane S points at the tile's
    // position 8 (S / 16) + S % 8, at dimensions 8 ((S / 8) % 2) of each 16;
    // q8 values go through shared memory, a quarter of the slice per lane.
    constexpr bool TRANSPOSED = KV == ERTLM_GPU_KV_F16;
    int value_row = 8 * (lane / 16) + lane % 8, value_column = 8 * ((lane / 8) % 2);
    uint4 k_next[TILES], v_next[DP / 16];
    int position_next = -1;
    unsigned chosen_next = 0;
    auto fetch = [&](int tile) {
        int position = position_of(tile, q);
        bool present = position >= 0 && position <= last;
#pragma unroll
        for (int i = 0; i < TILES; ++i)
            k_next[i] = present ? kv_load8_half<KV>(pages, width, position, 0, kv * D + d0 + i * 16 + 8 * half)
                                : make_uint4(0, 0, 0, 0);
        if constexpr (TRANSPOSED) {
            // A row past the list reads the last position (multiplied by
            // a probability of 0).
            int at = position_of(tile, value_row);
            at = at >= 0 && at <= last ? at : last;
            const _Float16 *values = kv_half_row(pages, width, at, 1) + kv * D + d0 + value_column;
#pragma unroll
            for (int u = 0; u < DP / 16; ++u)
                v_next[u] = __builtin_bit_cast(
                    uint4, __builtin_amdgcn_global_load_tr_b128_v8f16((GlobalHalf8 *)(values + u * 16)));
        } else {
#pragma unroll
            for (int u = 0; u < DP / 16; ++u)
                v_next[u] = present ? kv_load8_half<KV>(pages, width, position, 1,
                                                        kv * D + d0 + (half * (DP / 16) + u) * 8)
                                    : make_uint4(0, 0, 0, 0);
        }
        unsigned chosen = 0;
        if (present)
            for (int j = 0; j < queries && t0 + j < n; ++j) {
                int b = position / block;
                chosen |= ((mask[(size_t)(t0 + j) * mask_words + b / 32] >> (b % 32)) & 1u) << j;
            }
        position_next = present ? position : -1;
        chosen_next = chosen;
    };
    if (s * per < tile_end) fetch(s * per);
    for (int tile = s * per; tile < tile_end; ++tile) {
        uint4 k[TILES], v[DP / 16];
#pragma unroll
        for (int i = 0; i < TILES; ++i) k[i] = k_next[i];
#pragma unroll
        for (int u = 0; u < DP / 16; ++u) v[u] = v_next[u];
        int position = position_next;
        unsigned chosen = chosen_next;
        if (tile + 1 < tile_end) fetch(tile + 1);
        wmma_float8 sc = (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < TILES; ++i)
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const wmma_half8 *)&k[i], qf[i], sc);
        if constexpr (!TRANSPOSED) {
#pragma unroll
            for (int u = 0; u < DP / 16; ++u) {
                int c = (half * (DP / 16) + u) * 8;
                const _Float16 *vh = (const _Float16 *)&v[u];
#pragma unroll
                for (int e = 0; e < 8; ++e) vt_s[share][c + e][q] = vh[e];
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) partial[share][lane][e] = sc[e];
        shared_barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float total = 0.0f;
#pragma unroll
            for (int j = 0; j < PARTS; ++j) total += partial[j][lane][e];
            sc[e] = total;
        }
        // sc[e]: the tile's position 8 half + e (lane 8 half + e read it)
        // for this lane's row.
        float tile_max = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int at = ERTLM_SHFL(position, 8 * half + e);
            unsigned bits = ERTLM_SHFL(chosen, 8 * half + e);
            bool seen = query && at >= 0 && at <= p && (at >= tail || ((bits >> (t - t0)) & 1u));
            sc[e] = seen ? sc[e] : -INFINITY;
            tile_max = fmaxf(tile_max, sc[e]);
        }
        tile_max = fmaxf(tile_max, ERTLM_SHFL_XOR(tile_max, 16));
        float new_max = fmaxf(running_max, tile_max);
        float correction = new_max == -INFINITY ? 1.0f : exp2f(running_max - new_max);
        float sum = 0.0f;
        wmma_half8 pf;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float probability = sc[e] == -INFINITY ? 0.0f : exp2f(sc[e] - new_max);
            sum += probability;
            pf[e] = (_Float16)probability;
        }
        sum += ERTLM_SHFL_XOR(sum, 16);
        running_sum = running_sum * correction + sum;
        running_max = new_max;
#pragma unroll
        for (int i = 0; i < TILES; ++i) {
            wmma_half8 vf = TRANSPOSED ? __builtin_bit_cast(wmma_half8, v[i])
                                       : *(const wmma_half8 *)&vt_s[share][i * 16 + q][8 * half];
            o[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, o[i] * correction);
        }
        shared_barrier();
    }
    if (!query) return;
    size_t target = (size_t)t * heads + h;
    if (splits == 1) {
#pragma unroll
        for (int i = 0; i < TILES; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                int d = d0 + i * 16 + 8 * half + e;
                out[target * D + d] = (running_sum > 0.0f ? o[i][e] / running_sum : 0.0f) * sigmoid(qg[D + d]);
            }
        return;
    }
    float *own = part + (target * splits + s) * (D + 2);
#pragma unroll
    for (int i = 0; i < TILES; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) own[d0 + i * 16 + 8 * half + e] = o[i][e];
    if (half == 0 && share == 0) {
        own[D] = running_max;
        own[D + 1] = running_sum;
    }
#endif
}

// wmma_list_attention_kernel on CUDA's f16 matrix instructions (mma.sync
// m16n8k16, compute capability 8.0 and later): one block per row group of 16
// rows (16 / group tokens) with their list of blocks; warp w of D / 64 owns
// dimensions 64w .. 64w + 63 for Q K' (partial scores, added up in shared
// memory) and P V. Per 16 positions, the scores' result fragments (rows g
// and g + 8 at positions 2q, 2q + 1 of each 8, g = lane / 4, q = lane % 4)
// are already P's first-operand fragments; keys and values go through
// shared memory as f16. Without `list`, the positions are taken in order
// (the 16-token kernel's dense mode, with or without `mask`), for 16 rows a
// block instead of its 128.
template <int D> struct MMAListShape {
    static const int PARTS = D / 64;
    static const int THREADS = 32 * PARTS;
};

template <int D, int KV>
__global__ __launch_bounds__(MMAListShape<D>::THREADS) void mma_list_attention_kernel(
    const float *query_gate, const uint64_t *pages, int n, int start, int heads, int kv_heads, int queries,
    const unsigned *mask, int mask_words, int block, const int *list, const int *list_counts, int list_stride,
    int splits, float *part, float *out) {
#if defined(ERTLM_MMA_SM80)
    constexpr int PARTS = MMAListShape<D>::PARTS, KS = 4, NT = 8;
    __shared__ __align__(16) unsigned short ks[16][D + 8];
    __shared__ __align__(16) unsigned short vs[16][D + 8];
    __shared__ float partial[PARTS][16][16 + 1];
    __shared__ int positions[16];
    int lane = threadIdx.x % 32, w = threadIdx.x / 32, g = lane / 4, q = lane % 4, d0 = w * 64;
    int group = heads / kv_heads, rows = queries * group;
    int kv = blockIdx.y, s = blockIdx.z, t0 = blockIdx.x * queries;
    auto pack = [](float a, float b) -> unsigned {
        return (unsigned)__half_as_ushort(__float2half(a)) | ((unsigned)__half_as_ushort(__float2half(b)) << 16);
    };
    // This lane's rows: g and g + 8.
    bool rq[2];
    int rpos[2], rtok[2];
    const float *qg[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = g + 8 * r, tt = t0 + row / group;
        rq[r] = row < rows && tt < n;
        rtok[r] = tt;
        rpos[r] = start + tt;
        qg[r] = query_gate + ((size_t)(rq[r] ? tt : 0) * heads + (rq[r] ? kv * group + row % group : 0)) * 2 * D;
    }
    const float scale = rsqrtf((float)D) * LOG2E;
    unsigned qa[KS][4];
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        int d = d0 + 16 * kk + 2 * q;
        auto at = [&](int r, int dd) -> float { return rq[r] ? qg[r][dd] * scale : 0.0f; };
        qa[kk][0] = pack(at(0, d), at(0, d + 1));
        qa[kk][1] = pack(at(1, d), at(1, d + 1));
        qa[kk][2] = pack(at(0, d + 8), at(0, d + 9));
        qa[kk][3] = pack(at(1, d + 8), at(1, d + 9));
    }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = 0.0f;
    float most[2] = {-INFINITY, -INFINITY}, total[2] = {0.0f, 0.0f};
    int width = kv_heads * D;
    int last = start + min(t0 + queries - 1, n - 1);
    const int *own_list = list != NULL ? list + (size_t)blockIdx.x * list_stride : NULL;
    int listed = list != NULL ? list_counts[blockIdx.x] : 0;
    int tiles = list != NULL ? (listed * block + 15) / 16 : last / 16 + 1;
    int per = (tiles + splits - 1) / splits;
    int tile_end = min(tiles, (s + 1) * per);
    auto position_of = [&](int tile, int r) -> int {
        if (list == NULL) return tile * 16 + r;
        int i = tile * 16 + r, entry = i / block;
        return entry < listed ? own_list[entry] * block + i % block : -1;
    };
    for (int tile = s * per; tile < tile_end; ++tile) {
        for (int i = threadIdx.x; i < 16 * D / 8; i += blockDim.x) {
            int r = i / (D / 8), c = (i % (D / 8)) * 8, position = position_of(tile, r);
            uint4 k = make_uint4(0, 0, 0, 0), v = make_uint4(0, 0, 0, 0);
            if (position >= 0 && position <= last) {
                k = kv_load8_half<KV>(pages, width, position, 0, kv * D + c);
                v = kv_load8_half<KV>(pages, width, position, 1, kv * D + c);
            }
            *(uint4 *)&ks[r][c] = k;
            *(uint4 *)&vs[r][c] = v;
        }
        if (threadIdx.x < 16) {
            int position = position_of(tile, threadIdx.x);
            positions[threadIdx.x] = position >= 0 && position <= last ? position : -1;
        }
        __syncthreads();
        float c[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) c[j][e] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < KS; ++kk) {
                unsigned b0 = *(const unsigned *)&ks[8 * j + g][d0 + 16 * kk + 2 * q];
                unsigned b1 = *(const unsigned *)&ks[8 * j + g][d0 + 16 * kk + 2 * q + 8];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                    "{%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                    : "r"(qa[kk][0]), "r"(qa[kk][1]), "r"(qa[kk][2]), "r"(qa[kk][3]), "r"(b0), "r"(b1));
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) partial[w][g + 8 * (e / 2)][8 * j + 2 * q + e % 2] = c[j][e];
        }
        __syncthreads();
        // The whole scores, the mask, and the online softmax per row.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int tail = mask != NULL ? (rpos[r] + 1) / block * block : 0;
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = 8 * j + 2 * q + e;
                    float value = 0.0f;
#pragma unroll
                    for (int p = 0; p < PARTS; ++p) value += partial[p][g + 8 * r][col];
                    int position = positions[col];
                    bool seen = rq[r] && position >= 0 && position <= rpos[r];
                    if (seen && mask != NULL && position < tail) {
                        int b = position / block;
                        seen = (mask[(size_t)rtok[r] * mask_words + b / 32] >> (b % 32)) & 1u;
                    }
                    c[j][2 * r + e] = seen ? value : -INFINITY;
                    m = fmaxf(m, c[j][2 * r + e]);
                }
            m = fmaxf(m, ERTLM_SHFL_XOR(m, 1));
            m = fmaxf(m, ERTLM_SHFL_XOR(m, 2));
            float new_most = fmaxf(most[r], m);
            float correction = new_most == -INFINITY ? 1.0f : exp2f(most[r] - new_most);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float probability = c[j][2 * r + e] == -INFINITY ? 0.0f : exp2f(c[j][2 * r + e] - new_most);
                    c[j][2 * r + e] = probability;
                    sum += probability;
                }
            sum += ERTLM_SHFL_XOR(sum, 1);
            sum += ERTLM_SHFL_XOR(sum, 2);
            total[r] = total[r] * correction + sum;
            most[r] = new_most;
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                o[i][2 * r] *= correction;
                o[i][2 * r + 1] *= correction;
            }
        }
        unsigned pa0 = pack(c[0][0], c[0][1]), pa1 = pack(c[0][2], c[0][3]);
        unsigned pa2 = pack(c[1][0], c[1][1]), pa3 = pack(c[1][2], c[1][3]);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            int d = d0 + 8 * i + g;
            unsigned b0 = (unsigned)vs[2 * q][d] | ((unsigned)vs[2 * q + 1][d] << 16);
            unsigned b1 = (unsigned)vs[2 * q + 8][d] | ((unsigned)vs[2 * q + 9][d] << 16);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                "{%8, %9}, {%0, %1, %2, %3};"
                : "+f"(o[i][0]), "+f"(o[i][1]), "+f"(o[i][2]), "+f"(o[i][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!rq[r]) continue;
        int row = g + 8 * r;
        size_t target = (size_t)rtok[r] * heads + kv * group + row % group;
        if (splits == 1) {
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int d = d0 + 8 * i + 2 * q + e;
                    out[target * D + d] =
                        (total[r] > 0.0f ? o[i][2 * r + e] / total[r] : 0.0f) * sigmoid(qg[r][D + d]);
                }
            continue;
        }
        float *own = part + (target * splits + s) * (D + 2);
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) own[d0 + 8 * i + 2 * q + e] = o[i][2 * r + e];
        if (w == 0 && q == 0) {
            own[D] = most[r];
            own[D + 1] = total[r];
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Block-sparse attention's choice of blocks (Qwen4's QSA).
// ---------------------------------------------------------------------------
//
// A block's key is `dim` f32 values; the keys live in pages of
// ERTLM_GPU_INDEX_PAGE blocks (see ertlm_gpu_index_blocks).

#define INDEX_PAGE ERTLM_GPU_INDEX_PAGE

__device__ __forceinline__ const float *index_key(const uint64_t *pages, int dim, int b) {
    return (const float *)pages[b / INDEX_PAGE] + (size_t)(b % INDEX_PAGE) * dim;
}

// One block per new block key: the mean of its members' raw keys (raw row
// i is position raw_from + i), RMS-normalized with `norm`, rotated to the
// block's first position. One thread per value (dim at most 1024).
__global__ void index_blocks_kernel(const float *raw, int raw_from, int first_block, int dim, int block,
                                    const float *norm, float eps, const float *inverse_frequencies, int rope_pairs,
                                    int rope_offset, int interleaved, float magnitude, const uint64_t *pages) {
    extern __shared__ float key[];
    int b = first_block + blockIdx.x, d = threadIdx.x;
    float value = 0.0f;
    if (d < dim) {
        for (int p = b * block; p < (b + 1) * block; ++p) value += raw[(size_t)(p - raw_from) * dim + d];
        value /= (float)block;
    }
    float scale = rsqrtf(block_sum(d < dim ? value * value : 0.0f) / (float)dim + eps);
    if (d < dim) key[d] = value * scale * norm[d];
    __syncthreads();
    float *target = (float *)pages[b / INDEX_PAGE] + (size_t)(b % INDEX_PAGE) * dim;
    if (d < dim) target[d] = key[d];
    __syncthreads();
    if (d < rope_pairs) {
        float s, c;
        sincosf((float)(b * block) * inverse_frequencies[d], &s, &c);
        s *= magnitude;
        c *= magnitude;
        int a_at = rope_offset + (interleaved ? 2 * d : d);
        int b_at = rope_offset + (interleaved ? 2 * d + 1 : d + rope_pairs);
        float x = key[a_at], y = key[b_at];
        target[a_at] = x * c - y * s;
        target[b_at] = x * s + y * c;
    }
}

// scores[t * stride + b] = sum_h relu(queries[t, h] . key[b]) / sqrt(dim)
// for the visible blocks b of tokens first .. first + count (token t at
// position start + t sees (start + t + 1) / block blocks). A warp per block
// key, INDEX_TOKENS tokens per block of threads, whose queries it keeps in
// shared memory.
#define INDEX_TOKENS 4
__global__ __launch_bounds__(256) void index_scores_kernel(const float *queries, int first, int count, int start,
                                                           int heads, int dim, int block, const uint64_t *pages,
                                                           float *scores, size_t stride) {
    extern __shared__ float qs[];
    int t0 = first + blockIdx.y * INDEX_TOKENS;
    int tokens = min(INDEX_TOKENS, first + count - t0);
    int row = heads * dim;
    for (int i = threadIdx.x; i < tokens * row; i += blockDim.x) qs[i] = queries[(size_t)t0 * row + i];
    __syncthreads();
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int b = blockIdx.x * (blockDim.x / 32) + warp;
    int visible = (start + t0 + tokens) / block;
    if (b >= visible) return;
    const float *key = index_key(pages, dim, b);
    const float scale = rsqrtf((float)dim);
    for (int k = 0; k < tokens; ++k) {
        if (b >= (start + t0 + k + 1) / block) continue;
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const float *q = qs + (size_t)k * row + (size_t)h * dim;
            float dot = 0.0f;
            for (int d = lane; d < dim; d += 32) dot += q[d] * key[d];
            for (int mask = 16; mask > 0; mask >>= 1) dot += ERTLM_SHFL_XOR(dot, mask);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0) scores[(size_t)(t0 + k - first) * stride + b] = total * scale;
    }
}

// index_scores_kernel as a tiled f32 product, for at most INDEX_TILE heads:
// a block of threads takes INDEX_TILE query rows (INDEX_TILE / heads tokens
// of all heads) against INDEX_TILE block keys, 32 dimensions at a time in
// shared memory, each thread 4 x 4 dot products; then sums each token's
// heads. About ten times the warp-per-key kernel, which spends most of its
// time reducing across lanes.
#define INDEX_TILE 64
// Key tiles of a block of wmma_index_scores_kernel, and the most dimensions
// of its keys (its queries are held in registers).
#define INDEX_KEY_TILES 8
#define INDEX_QUERY_DIMS 128
__global__ __launch_bounds__(256) void index_scores_tiled_kernel(const float *queries, int first, int count, int start,
                                                                 int heads, int dim, int block, const uint64_t *pages,
                                                                 float *scores, size_t stride) {
    __shared__ float qs[32][INDEX_TILE + 1];
    __shared__ float ks[32][INDEX_TILE + 1];
    __shared__ float sc[INDEX_TILE][INDEX_TILE + 1];
    int per = INDEX_TILE / heads;
    int t0 = first + blockIdx.y * per;
    int tokens = min(per, first + count - t0);
    int rows = tokens * heads;
    int b0 = blockIdx.x * INDEX_TILE;
    int visible = (start + t0 + tokens) / block;
    if (b0 >= visible) return;
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int d0 = 0; d0 < dim; d0 += 32) {
        for (int i = threadIdx.x; i < 32 * INDEX_TILE; i += blockDim.x) {
            int r = i / 32, d = i % 32;
            bool in = d0 + d < dim;
            qs[d][r] = r < rows && in ? queries[((size_t)t0 * heads + r) * dim + d0 + d] : 0.0f;
            int b = b0 + r;
            ks[d][r] = b < visible && in ? index_key(pages, dim, b)[d0 + d] : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int d = 0; d < 32; ++d) {
            float q[4], k[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) q[i] = qs[d][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) k[j] = ks[d][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += q[i] * k[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[ty + 16 * i][tx + 16 * j] = acc[i][j];
    __syncthreads();
    const float scale = rsqrtf((float)dim);
    for (int i = threadIdx.x; i < tokens * INDEX_TILE; i += blockDim.x) {
        int k = i / INDEX_TILE, c = i % INDEX_TILE, b = b0 + c, t = t0 + k;
        if (b >= (start + t + 1) / block) continue;
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) total += fmaxf(sc[k * heads + h][c], 0.0f);
        scores[(size_t)(t - first) * stride + b] = total * scale;
    }
}

// index_scores_tiled_kernel on the matrix cores (gfx12): tiles of
// INDEX_TILE query rows by INDEX_TILE block keys, INDEX_KEY_TILES key tiles
// a block, 32 dimensions at a time. Each value is split into two f16
// halves, x = high + low, and a product is high*high + high*low + low*high
// summed in f32: three matrix products with close to f32's precision (f16
// alone, one product, picks other blocks than the exact scores where two
// are close). Each of the 8 waves takes one 16-row slice of the queries
// against two 16-key slices; a wave's queries are read and split once, into
// registers, for all the block's key tiles (a block of one key tile spent
// most of its time reading and splitting them again, and starting). Keys of
// at most INDEX_QUERY_DIMS dimensions.
__global__ __launch_bounds__(256) void wmma_index_scores_kernel(const float *queries, int first, int count, int start,
                                                                int heads, int dim, int block, const uint64_t *pages,
                                                                float *scores, size_t stride) {
#if defined(ERTLM_WMMA_GFX12)
    // [0]: the high halves, [1]: the low ones.
    __shared__ __attribute__((aligned(16))) _Float16 ks[2][INDEX_TILE][32 + 8];
    __shared__ float sc[INDEX_TILE][INDEX_TILE + 1];
    int per = INDEX_TILE / heads;
    int t0 = first + blockIdx.y * per;
    int tokens = min(per, first + count - t0);
    int rows = tokens * heads;
    int visible = (start + t0 + tokens) / block;
    int first_key = blockIdx.x * INDEX_TILE * INDEX_KEY_TILES;
    if (first_key >= visible) return;
    int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    int n = lane % 16, half = lane / 16;
    int slice = wave / 2, key_slice = (wave % 2) * 2;
    // Row slice * 16 + n of the queries, dimensions 16 k + 8 half .. + 7.
    constexpr int STEPS = INDEX_QUERY_DIMS / 16;
    wmma_half8 qh[STEPS], ql[STEPS];
    int r = slice * 16 + n;
#pragma unroll
    for (int k = 0; k < STEPS; ++k) {
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < rows && 16 * k < dim) {
            const float *q = queries + ((size_t)t0 * heads + r) * dim + 16 * k + 8 * half;
            *(float4 *)&v[0] = *(const float4 *)q;
            *(float4 *)&v[4] = *(const float4 *)(q + 4);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            qh[k][e] = (_Float16)v[e];
            ql[k][e] = (_Float16)(v[e] - (float)qh[k][e]);
        }
    }
    const float scale = rsqrtf((float)dim);
    // Each step's keys (32 dimensions of a key tile, KEY_ITEMS runs of 4 a
    // thread) are read while the step before computes.
    constexpr int KEY_ITEMS = INDEX_TILE * 8 / 256;
    float4 next[KEY_ITEMS];
    auto read_keys = [&](int b0, int d0) {
#pragma unroll
        for (int u = 0; u < KEY_ITEMS; ++u) {
            int i = threadIdx.x + u * 256, row = i / 8, d = (i % 8) * 4;
            next[u] = b0 + row < visible ? *(const float4 *)&index_key(pages, dim, b0 + row)[d0 + d]
                                         : make_float4(0, 0, 0, 0);
        }
    };
    read_keys(first_key, 0);
    for (int tile = 0; tile < INDEX_KEY_TILES; ++tile) {
        int b0 = first_key + tile * INDEX_TILE;
        if (b0 >= visible) break;
        wmma_float8 acc[2] = {(wmma_float8){0, 0, 0, 0, 0, 0, 0, 0}, (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0}};
#pragma unroll
        for (int d0 = 0; d0 < INDEX_QUERY_DIMS; d0 += 32) {
            if (d0 >= dim) break;
#pragma unroll
            for (int u = 0; u < KEY_ITEMS; ++u) {
                int i = threadIdx.x + u * 256, row = i / 8, d = (i % 8) * 4;
                const float kv[4] = {next[u].x, next[u].y, next[u].z, next[u].w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    _Float16 kh = (_Float16)kv[e];
                    ks[0][row][d + e] = kh, ks[1][row][d + e] = (_Float16)(kv[e] - (float)kh);
                }
            }
            __syncthreads();
            if (d0 + 32 < dim) read_keys(b0, d0 + 32);
            else if (tile + 1 < INDEX_KEY_TILES && b0 + INDEX_TILE < visible) read_keys(b0 + INDEX_TILE, 0);
#pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 16) {
                wmma_half8 bh = qh[(d0 + k0) / 16], bl = ql[(d0 + k0) / 16];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma_half8 ah = *(const wmma_half8 *)&ks[0][(key_slice + j) * 16 + n][k0 + 8 * half];
                    wmma_half8 al = *(const wmma_half8 *)&ks[1][(key_slice + j) * 16 + n][k0 + 8 * half];
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(al, bh, acc[j]);
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ah, bl, acc[j]);
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ah, bh, acc[j]);
                }
            }
            __syncthreads();
        }
        // acc[j][e]: key (key_slice + j) * 16 + 8 half + e of query row slice * 16 + n.
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) sc[slice * 16 + n][(key_slice + j) * 16 + 8 * half + e] = acc[j][e];
        __syncthreads();
        for (int i = threadIdx.x; i < tokens * INDEX_TILE; i += blockDim.x) {
            int k = i / INDEX_TILE, c = i % INDEX_TILE, b = b0 + c, t = t0 + k;
            if (b >= (start + t + 1) / block) continue;
            float total = 0.0f;
            for (int h = 0; h < heads; ++h) total += fmaxf(sc[k * heads + h][c], 0.0f);
            scores[(size_t)(t - first) * stride + b] = total * scale;
        }
        __syncthreads();
    }
#endif
}

// wmma_index_scores_kernel on CUDA's f16 matrix instructions (mma.sync
// m16n8k16, sm_80 and later): the same tiles and split halves; each of the
// 8 warps takes one 16-row slice of the queries against four 8-key slices.
// In lane l, with g = l / 4 and q = l % 4, A holds rows g and g + 8,
// columns 2q, 2q + 1 and those + 8; B columns g, rows 2q, 2q + 1 and those
// + 8; the result rows g and g + 8, columns 2q and 2q + 1.
__global__ __launch_bounds__(256) void mma_index_scores_kernel(const float *queries, int first, int count, int start,
                                                               int heads, int dim, int block, const uint64_t *pages,
                                                               float *scores, size_t stride) {
#if defined(ERTLM_MMA_SM80)
    __shared__ __attribute__((aligned(16))) __half qs[2][INDEX_TILE][32 + 8];
    __shared__ __attribute__((aligned(16))) __half ks[2][INDEX_TILE][32 + 8];
    __shared__ float sc[INDEX_TILE][INDEX_TILE + 1];
    int per = INDEX_TILE / heads;
    int t0 = first + blockIdx.y * per;
    int tokens = min(per, first + count - t0);
    int rows = tokens * heads;
    int b0 = blockIdx.x * INDEX_TILE;
    int visible = (start + t0 + tokens) / block;
    if (b0 >= visible) return;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int g = lane / 4, q = lane % 4;
    int slice = warp / 2, key0 = (warp % 2) * 32;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    for (int d0 = 0; d0 < dim; d0 += 32) {
        for (int i = threadIdx.x; i < INDEX_TILE * 8; i += blockDim.x) {
            int r = i / 8, d = (i % 8) * 4;
            float4 qv4 = make_float4(0, 0, 0, 0), kv4 = make_float4(0, 0, 0, 0);
            if (r < rows && d0 + d + 3 < dim) qv4 = *(const float4 *)&queries[((size_t)t0 * heads + r) * dim + d0 + d];
            if (b0 + r < visible && d0 + d + 3 < dim) kv4 = *(const float4 *)&index_key(pages, dim, b0 + r)[d0 + d];
            const float qv[4] = {qv4.x, qv4.y, qv4.z, qv4.w}, kv[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                __half qh = __float2half(qv[e]), kh = __float2half(kv[e]);
                qs[0][r][d + e] = qh, qs[1][r][d + e] = __float2half(qv[e] - __half2float(qh));
                ks[0][r][d + e] = kh, ks[1][r][d + e] = __float2half(kv[e] - __half2float(kh));
            }
        }
        __syncthreads();
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            int k = k0 + 2 * q, r = slice * 16 + g;
            unsigned a[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                a[h][0] = *(const unsigned *)&qs[h][r][k];
                a[h][1] = *(const unsigned *)&qs[h][r + 8][k];
                a[h][2] = *(const unsigned *)&qs[h][r][k + 8];
                a[h][3] = *(const unsigned *)&qs[h][r + 8][k + 8];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = key0 + j * 8 + g;
                unsigned b[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    b[h][0] = *(const unsigned *)&ks[h][c][k];
                    b[h][1] = *(const unsigned *)&ks[h][c][k + 8];
                }
                // high * low, low * high, then high * high (as on gfx12).
                const int pairs[3][2] = {{0, 1}, {1, 0}, {0, 0}};
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    int ha = pairs[p][0], hb = pairs[p][1];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                        "{%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                        : "r"(a[ha][0]), "r"(a[ha][1]), "r"(a[ha][2]), "r"(a[ha][3]), "r"(b[hb][0]), "r"(b[hb][1]));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = slice * 16 + g, c = key0 + j * 8 + 2 * q;
        sc[r][c] = acc[j][0], sc[r][c + 1] = acc[j][1];
        sc[r + 8][c] = acc[j][2], sc[r + 8][c + 1] = acc[j][3];
    }
    __syncthreads();
    const float scale = rsqrtf((float)dim);
    for (int i = threadIdx.x; i < tokens * INDEX_TILE; i += blockDim.x) {
        int k = i / INDEX_TILE, c = i % INDEX_TILE, b = b0 + c, t = t0 + k;
        if (b >= (start + t + 1) / block) continue;
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) total += fmaxf(sc[k * heads + h][c], 0.0f);
        scores[(size_t)(t - first) * stride + b] = total * scale;
    }
#endif
}

// The order of floats as unsigned integers (as total_cmp orders them).
__device__ __forceinline__ unsigned order_key(float f) {
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive prefix sum over a block of 256 threads; *total gets the sum.
__device__ int block_scan_256(int value, int *total) {
    __shared__ int warps_sum[8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int inclusive = value;
    for (int delta = 1; delta < 32; delta <<= 1) {
        int other = ERTLM_SHFL_UP(inclusive, delta);
        if (lane >= delta) inclusive += other;
    }
    __syncthreads();
    if (lane == 31) warps_sum[warp] = inclusive;
    __syncthreads();
    int before = 0, all = 0;
    for (int w = 0; w < 8; ++w) {
        if (w < warp) before += warps_sum[w];
        all += warps_sum[w];
    }
    *total = all;
    return before + inclusive - value;
}

// The threshold of a top-`need` selection among `count` keys key(i) (every
// thread of a block of exactly 256 calls it; need at most count):
// *threshold gets the need-th largest key and *equal how many of the keys
// equal to it are kept (the earliest). A radix selection, four passes of
// eight bits, each pass's digit found by a scan of its 256 counts (one
// thread walking them made the selection twice as slow); histogram: 256
// ints of shared memory.
template <typename Key>
__device__ void top_threshold(Key key, int count, int need, int *histogram, unsigned *threshold, int *equal) {
    __shared__ unsigned shared_prefix;
    __shared__ int shared_need;
    unsigned prefix = 0, mask = 0;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) histogram[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            unsigned k = key(i);
            if ((k & mask) == prefix) atomicAdd(&histogram[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        // Thread i takes digit 255 - i: the keys of higher digits come
        // before it in the scan, and the digit that reaches `need` is kept.
        int digit = 255 - (int)threadIdx.x, here = histogram[digit], all;
        int above = block_scan_256(here, &all);
        if (above < need && above + here >= need) {
            shared_prefix = prefix | ((unsigned)digit << shift);
            shared_need = need - above;
        }
        __syncthreads();
        prefix = shared_prefix;
        need = shared_need;
        mask |= 255u << shift;
    }
    *threshold = prefix;
    *equal = need;
}

// The kept entries of a selection (see top_threshold) in order: of the
// `count` keys key(i), those above `threshold` and the first `equal` equal
// to it, their index(i) to list[0 ..]; returns how many.
template <typename Key, typename Index>
__device__ int top_list(Key key, Index index, int count, unsigned threshold, int equal, int *list) {
    int taken = 0, equal_before = 0;
    for (int i0 = 0; i0 < count; i0 += blockDim.x) {
        int i = i0 + threadIdx.x;
        unsigned k = i < count ? key(i) : 0;
        int same = i < count && k == threshold;
        int sames;
        int rank = equal_before + block_scan_256(same, &sames);
        int keep = i < count && (k > threshold || (same && rank < equal));
        int kept;
        int slot = taken + block_scan_256(keep, &kept);
        if (keep) list[slot] = index(i);
        taken += kept;
        equal_before += sames;
    }
    return taken;
}

// Candidates of index_top_kernel held in shared memory, and its sample: runs
// of INDEX_TOP_RUN consecutive blocks, one every INDEX_TOP_EVERY blocks or
// more (at most INDEX_TOP_HELD samples), whose INDEX_TOP_MARGIN times
// expected rank gives the floor of the candidates.
#define INDEX_TOP_HELD 2048
#define INDEX_TOP_RUN 32
#define INDEX_TOP_EVERY 1024
#define INDEX_TOP_MARGIN 2

// For each token of first .. first + count: its `top` best blocks by
// score, ties going to the earlier block, in ascending order, or every
// visible block when it has no more than `top`. Writes counts[t] and
// lists[t * top ..]. One block of 256 threads per token. The scores are
// read once where they can be: a row of at most INDEX_TOP_HELD blocks goes
// to shared memory whole; a longer one is sampled (one run of
// INDEX_TOP_RUN blocks in INDEX_TOP_EVERY or more, a thirty-second of its
// reads), the sample's key of rank INDEX_TOP_MARGIN times the top's
// expected share becomes a floor, and the blocks at or above it go to
// shared memory in order. When at least `top` blocks reach the floor,
// every kept block is among them and the selection runs there; else (or
// when more than INDEX_TOP_HELD reach it) it runs on the whole row, four
// passes and a last one. The same blocks either way.
__global__ __launch_bounds__(256) void index_top_kernel(const float *scores, size_t stride, int first, int start,
                                                        int block, int top, int *counts, int *lists) {
    __shared__ int histogram[256];
    __shared__ unsigned held_key[INDEX_TOP_HELD];
    __shared__ int held_block[INDEX_TOP_HELD];
    int t = first + blockIdx.x;
    int visible = (start + t + 1) / block;
    int *list = lists + (size_t)t * top;
    if (visible <= top) {
        for (int i = threadIdx.x; i < visible; i += blockDim.x) list[i] = i;
        if (threadIdx.x == 0) counts[t] = visible;
        return;
    }
    const float *row = scores + (size_t)blockIdx.x * stride;
    // The candidates in held_key and held_block, in order; -1: none.
    int held = -1;
    if (visible <= INDEX_TOP_HELD) {
        for (int b = threadIdx.x; b < visible; b += blockDim.x) {
            held_key[b] = order_key(row[b]);
            held_block[b] = b;
        }
        held = visible;
    } else {
        constexpr int RUNS = INDEX_TOP_HELD / INDEX_TOP_RUN;
        int every = max(INDEX_TOP_EVERY, (visible + RUNS - 1) / RUNS);
        every = (every + INDEX_TOP_RUN - 1) / INDEX_TOP_RUN * INDEX_TOP_RUN;
        int samples = visible / every * INDEX_TOP_RUN;
        int rank = (int)(((long long)INDEX_TOP_MARGIN * top * samples + visible - 1) / visible) + 1;
        if (rank <= samples) {
            for (int i = threadIdx.x; i < samples; i += blockDim.x)
                held_key[i] = order_key(row[(i / INDEX_TOP_RUN) * every + i % INDEX_TOP_RUN]);
            __syncthreads();
            unsigned floor_key;
            int unused;
            top_threshold([&](int i) { return held_key[i]; }, samples, rank, histogram, &floor_key, &unused);
            int found = 0;
            for (int b0 = 0; b0 < visible; b0 += blockDim.x) {
                int b = b0 + threadIdx.x;
                unsigned key = b < visible ? order_key(row[b]) : 0;
                int keep = b < visible && key >= floor_key;
                int kept;
                int slot = found + block_scan_256(keep, &kept);
                if (keep && slot < INDEX_TOP_HELD) {
                    held_key[slot] = key;
                    held_block[slot] = b;
                }
                found += kept;
            }
            if (found >= top && found <= INDEX_TOP_HELD) held = found;
        }
    }
    __syncthreads();
    unsigned threshold;
    int equal, taken;
    if (held >= 0) {
        auto key = [&](int i) { return held_key[i]; };
        top_threshold(key, held, top, histogram, &threshold, &equal);
        taken = top_list(key, [&](int i) { return held_block[i]; }, held, threshold, equal, list);
    } else {
        auto key = [&](int b) { return order_key(row[b]); };
        top_threshold(key, visible, top, histogram, &threshold, &equal);
        taken = top_list(key, [](int b) { return b; }, visible, threshold, equal, list);
    }
    if (threadIdx.x == 0) counts[t] = taken;
}

// ---------------------------------------------------------------------------
// Gated DeltaNet.
// ---------------------------------------------------------------------------

// out[t][c] = silu(sum_j conv[j][c] * input(t + j)[c]), where input(i) is
// history row i for i < taps - 1 and qkv row i - (taps - 1) after.
__global__ void conv_silu_kernel(const float *qkv, const float *history, const float *conv, int n, int channels,
                                 int taps, float *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * channels) return;
    int t = (int)(i / channels), c = (int)(i % channels);
    float sum = 0.0f;
    for (int j = 0; j < taps; ++j) {
        int r = t + j;
        float input = r < taps - 1 ? history[(size_t)r * channels + c] : qkv[(size_t)(r - (taps - 1)) * channels + c];
        sum += conv[(size_t)j * channels + c] * input;
    }
    out[i] = silu(sum);
}

// The last taps - 1 inputs become the history: one thread per channel.
__global__ void conv_history_kernel(const float *qkv, float *history, int n, int channels, int taps,
                                    float *first_history) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    for (int i = 0; i < taps - 1; ++i) {
        // At iteration i, every row above i is still the old history.
        if (first_history) {
            first_history[(size_t)i * channels + c] = i + 1 < taps - 1 ? history[(size_t)(i + 1) * channels + c] : qkv[c];
        }
        size_t r = (size_t)n + i;
        float value = r < (size_t)(taps - 1) ? history[r * channels + c] : qkv[(r - (taps - 1)) * channels + c];
        history[(size_t)i * channels + c] = value;
    }
}

// L2-normalize each query and key head (one block per token and head);
// queries are also scaled by 1 / sqrt(key_dim).
__global__ void qk_norm_kernel(float *x, int channels, int key_heads, int key_dim) {
    int t = blockIdx.x / (2 * key_heads), head = blockIdx.x % (2 * key_heads);
    float *v = x + (size_t)t * channels + (size_t)head * key_dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < key_dim; i += blockDim.x) sum += v[i] * v[i];
    float scale = rsqrtf(block_sum(sum) + 1e-6f);
    if (head < key_heads) scale *= rsqrtf((float)key_dim);
    __syncthreads();
    for (int i = threadIdx.x; i < key_dim; i += blockDim.x) v[i] *= scale;
}

// One block per value head; thread (j, part) holds rows part * ROWS ..
// of column j of the head's key_dim x value_dim state, so the four parts of a
// column are neighbouring lanes and reduce with shuffles.
#define DELTA_PARTS 4

template <int ROWS, bool PAIR>
__global__ void delta_rule_kernel(const float *x, const float *alpha, const float *beta, const float *a,
                                  const float *dt_bias, int n, int channels, int key_heads, int value_heads,
                                  int value_dim, float *state, float *out, float *first_state) {
    extern __shared__ float shared[];
    const int key_dim = ROWS * DELTA_PARTS;
    float *q = shared, *k = shared + key_dim;
    int h = blockIdx.x, kh = h % key_heads;
    int j = threadIdx.x / DELTA_PARTS, part = threadIdx.x % DELTA_PARTS;
    bool active = j < value_dim;
    float *s = state + (size_t)h * key_dim * value_dim;
    float rows[ROWS];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) rows[i] = active ? s[(size_t)(part * ROWS + i) * value_dim + j] : 0.0f;
    for (int t = 0; t < (PAIR ? 2 : n); ++t) {
        const float *row = x + (size_t)t * channels;
        for (int i = threadIdx.x; i < key_dim; i += blockDim.x) {
            q[i] = row[kh * key_dim + i];
            k[i] = row[(key_heads + kh) * key_dim + i];
        }
        __syncthreads();
        // softplus with PyTorch's cut-off, as Ops::softplus on the CPU.
        float x_dt = alpha[(size_t)t * value_heads + h] + dt_bias[h];
        float softplus = x_dt > 20.0f ? x_dt : log1pf(expf(x_dt));
        float decay = expf(a[h] * softplus);
        float b = 1.0f / (1.0f + expf(-beta[(size_t)t * value_heads + h]));
        float memory = 0.0f;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            rows[i] *= decay;
            memory += rows[i] * k[part * ROWS + i];
        }
        memory += ERTLM_SHFL_XOR(memory, 1);
        memory += ERTLM_SHFL_XOR(memory, 2);
        float v = active ? row[2 * key_heads * key_dim + h * value_dim + j] : 0.0f;
        float delta = (v - memory) * b;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            rows[i] += k[part * ROWS + i] * delta;
            o += rows[i] * q[part * ROWS + i];
        }
        // Capture the only shorter prefix a two-token check can keep.
        // The updated column still lives in registers.
        if (PAIR && t == 0 && active) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                first_state[((size_t)h * key_dim + part * ROWS + i) * value_dim + j] = rows[i];
        }
        o += ERTLM_SHFL_XOR(o, 1);
        o += ERTLM_SHFL_XOR(o, 2);
        if (active && part == 0) out[((size_t)t * value_heads + h) * value_dim + j] = o;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
        if (active) s[(size_t)(part * ROWS + i) * value_dim + j] = rows[i];
}

// The delta rule over many tokens, a chunk of DELTA_CHUNK tokens at a time
// (the chunkwise form of Yang et al., "Gated Delta Networks", 2024): within
// a chunk, with g_t the sum of the log decays up to token t, S the state at
// the chunk's start, and for s < t M[t][s] = beta_t exp(g_t - g_s) k_t.k_s,
//   d = (I + M)^-1 diag(beta) (V - diag(exp g) K S)      (the updates)
//   o_t = exp(g_t) S'q_t + sum_{s<=t} exp(g_t - g_s) (q_t.k_s) d_s
//   S <- exp(g_C) S + sum_s exp(g_C - g_s) k_s d_s'
// which equals the token-by-token recurrence of delta_rule_kernel; decays
// enter only as exponentials of differences, which cannot overflow. One
// block per value head; two threads hold column j of the state in
// registers, half of its rows each, the halves in different warps so that
// a warp's lanes read the same keys and queries (broadcast). (One thread
// per column, or chunks of 32, did not fit the registers and spilled.)
#define DELTA_CHUNK 16
// The most values of a value head (two threads each).
#define DELTA_CHUNK_VALUES 128
// Calls of at least this many tokens take the chunked kernel.
#define DELTA_CHUNKED_FROM 64

// The shared memory of delta_chunk_kernel<KD>: 61 KB for KD = 128, past the
// 48 KB that CUDA allows a kernel to declare statically (HIP allows 64), so
// it is dynamic shared memory of this layout on both platforms. Rows padded
// by four values (16-byte reads stay aligned; reads of one value of several
// rows fall in different banks).
template <int KD> struct DeltaShared {
    static const int C = DELTA_CHUNK, V = DELTA_CHUNK_VALUES, W = KD + 4;
    __attribute__((aligned(16))) float ks[C][W];
    __attribute__((aligned(16))) float qs[C][W];
    float m[C][C + 1], p[C][C + 1], tri[C][C + 1];
    // V - exp(g) K S, then (in place) the updates d; and each half's shares
    // of K S and Q S.
    float rd[C][V], shares_k[2][C][V], shares_q[2][C][V];
    float g[C], bt[C];
};

template <int KD>
__global__ __launch_bounds__(2 * DELTA_CHUNK_VALUES) void delta_chunk_kernel(const float *x, const float *alpha,
                                                                             const float *beta, const float *a,
                                                                             const float *dt_bias, int n, int channels,
                                                                             int key_heads, int value_heads,
                                                                             int value_dim, float *state, float *out) {
    constexpr int C = DELTA_CHUNK, V = DELTA_CHUNK_VALUES, R = KD / 2, W = KD + 4;
    extern __shared__ __attribute__((aligned(16))) unsigned char delta_shared[];
    DeltaShared<KD> &shared = *reinterpret_cast<DeltaShared<KD> *>(delta_shared);
    auto &ks = shared.ks;
    auto &qs = shared.qs;
    auto &m = shared.m;
    auto &p = shared.p;
    auto &tri = shared.tri;
    auto &rd = shared.rd;
    auto &shares_k = shared.shares_k;
    auto &shares_q = shared.shares_q;
    auto &g = shared.g;
    auto &bt = shared.bt;
    int h = blockIdx.x, kh = h % key_heads;
    // Thread (part, j): rows part * R .. of column j; the two parts are
    // different warps, so a warp's lanes read the same keys (broadcast).
    int part = threadIdx.x / V, j = threadIdx.x % V;
    bool active = j < value_dim;
    float *s = state + (size_t)h * KD * value_dim;
    float S[R];
#pragma unroll
    for (int i = 0; i < R; ++i) S[i] = active ? s[(size_t)(part * R + i) * value_dim + j] : 0.0f;
    for (int c0 = 0; c0 < n; c0 += C) {
        int len = min(C, n - c0);
        for (int e = threadIdx.x; e < C * KD; e += blockDim.x) {
            int t = e / KD, i = e % KD;
            const float *row = x + (size_t)(c0 + t) * channels;
            qs[t][i] = t < len ? row[kh * KD + i] : 0.0f;
            ks[t][i] = t < len ? row[(key_heads + kh) * KD + i] : 0.0f;
        }
        if (threadIdx.x < 32) {
            int t = threadIdx.x;
            float log_decay = 0.0f, b = 0.0f;
            if (t < len) {
                // softplus with PyTorch's cut-off, as in delta_rule_kernel.
                float x_dt = alpha[(size_t)(c0 + t) * value_heads + h] + dt_bias[h];
                float softplus = x_dt > 20.0f ? x_dt : log1pf(expf(x_dt));
                log_decay = a[h] * softplus;
                b = 1.0f / (1.0f + expf(-beta[(size_t)(c0 + t) * value_heads + h]));
            }
            // Prefix sums of the log decays across the first warp.
            float sum = log_decay;
            for (int offset = 1; offset < 32; offset <<= 1) {
                float other = ERTLM_SHFL_UP(sum, offset);
                if (t >= offset) sum += other;
            }
            if (t < C) {
                g[t] = sum;
                bt[t] = b;
            }
        }
        __syncthreads();
        for (int e = threadIdx.x; e < C * C; e += blockDim.x) {
            int t = e / C, u = e % C;
            float kk = 0.0f, qk = 0.0f;
            if (u <= t) {
                for (int i = 0; i < KD; i += 4) {
                    float4 a4 = *(const float4 *)&ks[t][i], b4 = *(const float4 *)&ks[u][i];
                    float4 q4 = *(const float4 *)&qs[t][i];
                    kk += a4.x * b4.x + a4.y * b4.y + a4.z * b4.z + a4.w * b4.w;
                    qk += q4.x * b4.x + q4.y * b4.y + q4.z * b4.z + q4.w * b4.w;
                }
            }
            float ratio = u <= t ? expf(g[t] - g[u]) : 0.0f;
            m[t][u] = u < t ? bt[t] * ratio * kk : 0.0f;
            p[t][u] = u <= t ? ratio * qk : 0.0f;
        }
        __syncthreads();
        // (I + M)^-1, lower triangular with a unit diagonal: forward
        // substitution, one column per lane of the first warp.
        if (threadIdx.x < C) {
            int col = threadIdx.x;
            for (int t = 0; t < C; ++t) {
                float v = t == col ? 1.0f : 0.0f;
                for (int u = col; u < t; ++u) v -= m[t][u] * tri[u][col];
                tri[t][col] = t >= col ? v : 0.0f;
            }
        }
        // K S and Q S of this column, over this thread's rows (one token at
        // a time: unrolled over the tokens, the loads took too many registers).
#pragma unroll 1
        for (int t = 0; t < C; ++t) {
            float kS = 0.0f, qS = 0.0f;
#pragma unroll
            for (int i = 0; i < R; i += 4) {
                float4 k4 = *(const float4 *)&ks[t][part * R + i], q4 = *(const float4 *)&qs[t][part * R + i];
                kS += k4.x * S[i] + k4.y * S[i + 1] + k4.z * S[i + 2] + k4.w * S[i + 3];
                qS += q4.x * S[i] + q4.y * S[i + 1] + q4.z * S[i + 2] + q4.w * S[i + 3];
            }
            shares_k[part][t][j] = kS;
            shares_q[part][t][j] = qS;
        }
        __syncthreads();
        if (part == 0) {
#pragma unroll 1
            for (int t = 0; t < C; ++t) {
                float v =
                    active && t < len ? x[(size_t)(c0 + t) * channels + 2 * key_heads * KD + h * value_dim + j] : 0.0f;
                rd[t][j] = v - expf(g[t]) * (shares_k[0][t][j] + shares_k[1][t][j]);
            }
            // The updates, in place: d_t needs r_u for u <= t only, so the
            // tokens are taken last first.
#pragma unroll 1
            for (int t = C - 1; t >= 0; --t) {
                float sum = 0.0f;
                for (int u = 0; u <= t; ++u) sum += tri[t][u] * bt[u] * rd[u][j];
                rd[t][j] = sum;
            }
#pragma unroll 1
            for (int t = 0; t < len; ++t) {
                float sum = expf(g[t]) * (shares_q[0][t][j] + shares_q[1][t][j]);
                for (int u = 0; u <= t; ++u) sum += p[t][u] * rd[u][j];
                if (active) out[((size_t)(c0 + t) * value_heads + h) * value_dim + j] = sum;
            }
        }
        __syncthreads();
        float last = g[len - 1], keep = expf(last);
#pragma unroll
        for (int i = 0; i < R; ++i) S[i] *= keep;
#pragma unroll 1
        for (int t = 0; t < len; ++t) {
            float w = expf(last - g[t]) * rd[t][j];
#pragma unroll
            for (int i = 0; i < R; i += 4) {
                float4 k4 = *(const float4 *)&ks[t][part * R + i];
                S[i] += k4.x * w;
                S[i + 1] += k4.y * w;
                S[i + 2] += k4.z * w;
                S[i + 3] += k4.w * w;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
        if (active) s[(size_t)(part * R + i) * value_dim + j] = S[i];
}

// delta_chunk_kernel with the state's products on the matrix cores (gfx12),
// for heads of 128 key and 128 value dimensions. Wave w of 8 holds columns
// 16w .. 16w + 15 of the state, all 128 rows, in the matrix result's layout
// (8 tiles of 16 x 16, f32), which is also the layout of the second operand:
// K S, Q S, d = tb (V - exp(g) K S) (tb = (I + M)^-1 diag(beta)),
// o = exp(g) Q S + p d and S <- exp(g_C) S + Kw' d are all products within
// the wave. Each operand is split into two f16 halves, x = high + low, and a
// product is high*high + high*low + low*high summed in f32 (close to f32:
// the state carries its rounding from chunk to chunk). The chunk's small
// matrices are computed as in delta_chunk_kernel.
template <int KD>
__global__ __launch_bounds__(256) void delta_chunk_wmma_kernel(const float *x, const float *alpha, const float *beta,
                                                               const float *a, const float *dt_bias, int n,
                                                               int channels, int key_heads, int value_heads,
                                                               float *state, float *out) {
#if defined(ERTLM_WMMA_GFX12)
    constexpr int C = DELTA_CHUNK, W = KD + 4, VD = 128, KT = KD / 16;
    __shared__ __attribute__((aligned(16))) float ks[C][W];
    __shared__ __attribute__((aligned(16))) float qs[C][W];
    __shared__ float m[C][C + 1], p[C][C + 1], tri[C][C + 1], g[C], bt[C];
    int h = blockIdx.x, kh = h % key_heads;
    int wave = threadIdx.x / 32, lane = threadIdx.x % 32, row = lane % 16, half = lane / 16;
    int column = wave * 16 + row;  // this lane's state column in the result layout
    float *s = state + (size_t)h * KD * VD;
    // S[kt][e]: state row kt * 16 + 8 half + e, column `column`.
    wmma_float8 S[KT];
#pragma unroll
    for (int kt = 0; kt < KT; ++kt)
#pragma unroll
        for (int e = 0; e < 8; ++e) S[kt][e] = s[(size_t)(kt * 16 + 8 * half + e) * VD + column];
    auto split = [](const float *v, wmma_half8 &high, wmma_half8 &low) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            _Float16 hv = (_Float16)v[e];
            high[e] = hv;
            low[e] = (_Float16)(v[e] - (float)hv);
        }
    };
    // c + a b in close to f32 (a's and b's halves).
    auto product = [](wmma_half8 ah, wmma_half8 al, wmma_half8 bh, wmma_half8 bl, wmma_float8 c) {
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(al, bh, c);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ah, bl, c);
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ah, bh, c);
    };
    for (int c0 = 0; c0 < n; c0 += C) {
        int len = min(C, n - c0);
        for (int e = threadIdx.x; e < C * KD; e += blockDim.x) {
            int t = e / KD, i = e % KD;
            const float *r = x + (size_t)(c0 + t) * channels;
            qs[t][i] = t < len ? r[kh * KD + i] : 0.0f;
            ks[t][i] = t < len ? r[(key_heads + kh) * KD + i] : 0.0f;
        }
        if (threadIdx.x < 32) {
            int t = threadIdx.x;
            float log_decay = 0.0f, b = 0.0f;
            if (t < len) {
                // softplus with PyTorch's cut-off, as in delta_rule_kernel.
                float x_dt = alpha[(size_t)(c0 + t) * value_heads + h] + dt_bias[h];
                float softplus = x_dt > 20.0f ? x_dt : log1pf(expf(x_dt));
                log_decay = a[h] * softplus;
                b = 1.0f / (1.0f + expf(-beta[(size_t)(c0 + t) * value_heads + h]));
            }
            float sum = log_decay;
            for (int offset = 1; offset < 32; offset <<= 1) {
                float other = ERTLM_SHFL_UP(sum, offset);
                if (t >= offset) sum += other;
            }
            if (t < C) {
                g[t] = sum;
                bt[t] = b;
            }
        }
        __syncthreads();
        for (int e = threadIdx.x; e < C * C; e += blockDim.x) {
            int t = e / C, u = e % C;
            float kk = 0.0f, qk = 0.0f;
            if (u <= t) {
                for (int i = 0; i < KD; i += 4) {
                    float4 a4 = *(const float4 *)&ks[t][i], b4 = *(const float4 *)&ks[u][i];
                    float4 q4 = *(const float4 *)&qs[t][i];
                    kk += a4.x * b4.x + a4.y * b4.y + a4.z * b4.z + a4.w * b4.w;
                    qk += q4.x * b4.x + q4.y * b4.y + q4.z * b4.z + q4.w * b4.w;
                }
            }
            float ratio = u <= t ? expf(g[t] - g[u]) : 0.0f;
            m[t][u] = u < t ? bt[t] * ratio * kk : 0.0f;
            p[t][u] = u <= t ? ratio * qk : 0.0f;
        }
        __syncthreads();
        if (threadIdx.x < C) {
            int col = threadIdx.x;
            for (int t = 0; t < C; ++t) {
                float v = t == col ? 1.0f : 0.0f;
                for (int u = col; u < t; ++u) v -= m[t][u] * tri[u][col];
                tri[t][col] = t >= col ? v : 0.0f;
            }
        }
        __syncthreads();
        // K S and Q S: tokens (rows) by this wave's 16 columns.
        wmma_float8 kS = (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0}, qS = kS;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            wmma_half8 sh, sl, ah, al;
            float sv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) sv[e] = S[kt][e];
            split(sv, sh, sl);
            split(&ks[row][kt * 16 + 8 * half], ah, al);
            kS = product(ah, al, sh, sl, kS);
            split(&qs[row][kt * 16 + 8 * half], ah, al);
            qS = product(ah, al, sh, sl, qS);
        }
        // r = V - exp(g) K S, then d = tb r (token 8 half + e, this column).
        float r[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int t = 8 * half + e;
            float v = t < len ? x[(size_t)(c0 + t) * channels + 2 * key_heads * KD + h * VD + column] : 0.0f;
            r[e] = v - expf(g[t]) * kS[e];
        }
        wmma_half8 rh, rl, th, tl;
        split(r, rh, rl);
        float tbv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) tbv[e] = tri[row][8 * half + e] * bt[8 * half + e];
        split(tbv, th, tl);
        wmma_float8 d = product(th, tl, rh, rl, (wmma_float8){0, 0, 0, 0, 0, 0, 0, 0});
        // o = exp(g) Q S + p d.
        float dv[8], pv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            dv[e] = d[e];
            pv[e] = p[row][8 * half + e];
        }
        wmma_half8 dh, dl, ph, pl;
        split(dv, dh, dl);
        split(pv, ph, pl);
        wmma_float8 o = qS;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] *= expf(g[8 * half + e]);
        o = product(ph, pl, dh, dl, o);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int t = 8 * half + e;
            if (t < len) out[((size_t)(c0 + t) * value_heads + h) * VD + column] = o[e];
        }
        // S <- exp(g_C) S + Kw' d, Kw[t] = exp(g_C - g_t) k_t.
        float last = g[len - 1], keep = expf(last);
        float wv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int t = 8 * half + e;
            wv[e] = t < len ? expf(last - g[t]) : 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            float kv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) kv[e] = ks[8 * half + e][kt * 16 + row] * wv[e];
            wmma_half8 kh2, kl2;
            split(kv, kh2, kl2);
            S[kt] = product(kh2, kl2, dh, dl, S[kt] * keep);
        }
        __syncthreads();
    }
#pragma unroll
    for (int kt = 0; kt < KT; ++kt)
#pragma unroll
        for (int e = 0; e < 8; ++e) s[(size_t)(kt * 16 + 8 * half + e) * VD + column] = S[kt][e];
#endif
}

// out[t, h] = rms_norm(out[t, h]) * norm * act(z[t, h]), one block per
// (token, head).
__global__ void gated_norm_kernel(float *out, const float *z, const float *norm, float eps, int value_dim, int gate) {
    float *v = out + (size_t)blockIdx.x * value_dim;
    const float *g = z + (size_t)blockIdx.x * value_dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < value_dim; i += blockDim.x) sum += v[i] * v[i];
    float scale = rsqrtf(block_sum(sum) / (float)value_dim + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < value_dim; i += blockDim.x) {
        float activation = gate == 0 ? silu(g[i]) : sigmoid(g[i]);
        v[i] = v[i] * scale * norm[i] * activation;
    }
}

// ---------------------------------------------------------------------------
// The C interface.
// ---------------------------------------------------------------------------

static int round_up_32(int x) { return (x + 31) / 32 * 32; }
static int block_for(int width) { return width >= 256 ? 256 : round_up_32(width < 32 ? 32 : width); }

extern "C" {

const char *ertlm_gpu_error_string(int code) {
    if (code == ERTLM_GPU_ERROR_UNSUPPORTED_TYPE) return "element type not supported by the GPU kernels";
    if (code == ERTLM_GPU_ERROR_ARGUMENT) return "invalid argument";
    return gpuGetErrorString((gpuError_t)code);
}

const char *ertlm_gpu_platform(void) {
#if defined(ERTLM_HIP)
    return "hip";
#else
    return "cuda";
#endif
}

int ertlm_gpu_device_count(int *count) {
    CHECK(gpuGetDeviceCount(count));
    return 0;
}

int ertlm_gpu_device_name(int device, char *name, size_t length) {
    gpuDeviceProp properties;
    CHECK(gpuGetDeviceProperties(&properties, device));
    if (length == 0) return ERTLM_GPU_ERROR_ARGUMENT;
    strncpy(name, properties.name, length - 1);
    name[length - 1] = '\0';
    return 0;
}

}  // extern "C"

// (Outside the C interface: a helper with C++ linkage.)
// The memory whose frees wait (see ertlm_gpu_free), taken from the context
// before the host waits for the main stream and given back to the device
// after. Taken before, not after: a free that another thread adds while the
// host waits may follow work the wait did not cover. With `with_kept`, the
// blocks kept for this file's temporaries are taken too (for the same
// reason: one freed during the wait may still be in use), and everything
// goes back to the device; without, the temporaries among the waiting
// blocks are kept if there is room for them now. What is not released (the
// wait failed) is freed again, to wait for the next time.
struct WaitingFrees {
    ErtlmGpu *c;
    void **blocks;
    size_t count;
    bool all;

    WaitingFrees(ErtlmGpu *context, bool with_kept) : c(context), blocks(NULL), count(0), all(with_kept) {
        Locked guard(&c->free_lock);
        size_t kept = 0;
        if (all)
            for (size_t i = 0; i < c->cache.bucket_count; ++i) kept += c->cache.buckets[i].count;
        if (kept > 0) {
            void **grown = (void **)realloc(c->pending, (c->pending_count + kept) * sizeof(void *));
            if (grown != NULL) {
                c->pending = grown;
                for (size_t i = 0; i < c->cache.bucket_count; ++i) {
                    BlockCache::Bucket *b = &c->cache.buckets[i];
                    while (b->count > 0) c->pending[c->pending_count++] = b->blocks[--b->count];
                }
                c->cache.bytes = 0;
            }
            // (Without memory for the list, the kept blocks stay kept.)
        }
        blocks = c->pending;
        count = c->pending_count;
        c->pending = NULL;
        c->pending_count = 0;
        c->pending_capacity = 0;
    }

    ~WaitingFrees() {
        for (size_t i = 0; i < count; ++i) (void)ertlm_gpu_free(c, blocks[i]);
        free(blocks);
    }

    // Give the blocks back: the host has waited for the main stream since
    // they were taken.
    int release() {
        int error = 0;
        for (size_t i = 0; i < count; ++i) {
            bool kept;
            {
                Locked guard(&c->free_lock);
                size_t size = c->sizes.get(blocks[i]);
                kept = !all && size != 0 && c->cache.bytes + size <= CACHE_BYTES && c->cache.keep(blocks[i], size);
                if (!kept) c->sizes.remove(blocks[i]);
            }
            if (kept) continue;
            gpuError_t e = gpuFree(blocks[i]);
            if (e != gpuSuccess && error == 0) error = (int)e;
        }
        free(blocks);
        blocks = NULL;
        count = 0;
        (void)gpuGetLastError();
        return error;
    }
};

extern "C" {

int ertlm_gpu_create(int device, ErtlmGpu **context) {
    CHECK(gpuSetDevice(device));
    ErtlmGpu *c = (ErtlmGpu *)calloc(1, sizeof(ErtlmGpu));
    if (c == NULL) return ERTLM_GPU_ERROR_ARGUMENT;
    if (pthread_mutex_init(&c->lock, NULL) != 0) {
        free(c);
        return ERTLM_GPU_ERROR_ARGUMENT;
    }
    if (pthread_mutex_init(&c->side_lock, NULL) != 0) {
        pthread_mutex_destroy(&c->lock);
        free(c);
        return ERTLM_GPU_ERROR_ARGUMENT;
    }
    if (pthread_mutex_init(&c->free_lock, NULL) != 0) {
        pthread_mutex_destroy(&c->side_lock);
        pthread_mutex_destroy(&c->lock);
        free(c);
        return ERTLM_GPU_ERROR_ARGUMENT;
    }
    c->device = device;
    c->wmma = false;
    c->mma = false;
    c->units = 0;
    {
        gpuDeviceProp properties;
        if (gpuGetDeviceProperties(&properties, device) == gpuSuccess) c->units = properties.multiProcessorCount;
        (void)gpuGetLastError();
    }
#if defined(ERTLM_CUDA)
    {
        gpuDeviceProp properties;
        if (gpuGetDeviceProperties(&properties, device) == gpuSuccess) c->mma = properties.major >= 8;
        (void)gpuGetLastError();
    }
#endif
#if defined(ERTLM_HIP)
    {
        gpuDeviceProp properties;
        if (gpuGetDeviceProperties(&properties, device) == gpuSuccess)
            c->wmma = strncmp(properties.gcnArchName, "gfx1200", 7) == 0 || strncmp(properties.gcnArchName, "gfx1201", 7) == 0;
        (void)gpuGetLastError();
    }
#endif
    c->staging = NULL;
    c->head = 0;
    c->first = 0;
    c->count = 0;
    int created = 0;
    gpuError_t error = gpuStreamCreateWithFlags(&c->stream, gpuStreamNonBlocking);
    if (error == gpuSuccess) error = gpuStagingAlloc((void **)&c->staging, STAGING_BYTES);
    c->staging_device = NULL;
    if (error == gpuSuccess && gpuHostGetDevicePointer((void **)&c->staging_device, c->staging, 0) != gpuSuccess) {
        (void)gpuGetLastError();
        c->staging_device = NULL;
    }
    // (Each count is of the events made: one that failed is not destroyed.)
    while (error == gpuSuccess && created < STAGING_COPIES) {
        error = gpuEventCreateWithFlags(&c->events[created], gpuEventDisableTiming);
        if (error == gpuSuccess) ++created;
    }
    if (error == gpuSuccess) error = gpuStreamCreateWithFlags(&c->side, gpuStreamNonBlocking);
    if (error == gpuSuccess) error = gpuStagingAlloc((void **)&c->side_staging, SIDE_BYTES);
    int side_created = 0;
    while (error == gpuSuccess && side_created < 2) {
        error = gpuEventCreateWithFlags(&c->side_events[side_created], gpuEventDisableTiming);
        if (error == gpuSuccess) ++side_created;
    }
    if (error != gpuSuccess) {
        for (int i = 0; i < side_created; ++i) (void)gpuEventDestroy(c->side_events[i]);
        if (c->side_staging != NULL) (void)gpuHostFree(c->side_staging);
        if (c->side != NULL) (void)gpuStreamDestroy(c->side);
        for (int i = 0; i < created; ++i) (void)gpuEventDestroy(c->events[i]);
        if (c->staging != NULL) (void)gpuHostFree(c->staging);
        if (c->stream != NULL) (void)gpuStreamDestroy(c->stream);
        pthread_mutex_destroy(&c->free_lock);
        pthread_mutex_destroy(&c->side_lock);
        pthread_mutex_destroy(&c->lock);
        free(c);
        (void)gpuGetLastError();
        return (int)error;
    }
    (void)gpuGetLastError();
    // The matrix kernels are launched only if the code this device runs has
    // them (see matrix_kernels_probe); a probe that cannot run counts as no.
    if (c->mma || c->wmma) {
        int *flag = NULL;
        bool compiled = false;
        if (gpuMalloc((void **)&flag, sizeof(int)) == gpuSuccess) {
            *(int *)c->staging = 0;
            matrix_kernels_probe<<<1, 1, 0, c->stream>>>(flag);
            bool copied = gpuGetLastError() == gpuSuccess &&
                          gpuMemcpyAsync(c->staging, flag, sizeof(int), gpuMemcpyDeviceToHost, c->stream) == gpuSuccess;
            // Whatever was queued has run before the memory it writes goes
            // (a stream that cannot be waited for keeps it: freed under a
            // kernel that may yet write it, it would be another's by then).
            bool waited = gpuStreamSynchronize(c->stream) == gpuSuccess;
            compiled = copied && waited && *(int *)c->staging == 1;
            if (waited) (void)gpuFree(flag);
        }
        (void)gpuGetLastError();
        if (!compiled) c->mma = c->wmma = false;
    }
    // Whether the device grants delta_chunk_kernel its shared memory is
    // asked once, here: asked before each launch, a refusal came after the
    // call had begun to change its buffers.
    c->delta_chunk = gpuFuncSetAttribute((const void *)delta_chunk_kernel<128>,
                                         gpuFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)sizeof(DeltaShared<128>)) == gpuSuccess;
    (void)gpuGetLastError();
    *context = c;
    return 0;
}

void ertlm_gpu_destroy(ErtlmGpu *c) {
    if (c == NULL) return;
    // Errors cannot be reported from here; everything is released either way.
    (void)gpuSetDevice(c->device);
    {
        WaitingFrees waiting(c, true);
        (void)gpuStreamSynchronize(c->stream);
        (void)gpuStreamSynchronize(c->side);
        (void)waiting.release();
    }
    free(c->pending);
    for (size_t i = 0; i < c->cache.bucket_count; ++i) free(c->cache.buckets[i].blocks);
    free(c->cache.buckets);
    c->sizes.release();
    for (int i = 0; i < STAGING_COPIES; ++i) (void)gpuEventDestroy(c->events[i]);
    for (int i = 0; i < 2; ++i) (void)gpuEventDestroy(c->side_events[i]);
    (void)gpuHostFree(c->staging);
    (void)gpuHostFree(c->side_staging);
    (void)gpuStreamDestroy(c->stream);
    (void)gpuStreamDestroy(c->side);
    pthread_mutex_destroy(&c->free_lock);
    pthread_mutex_destroy(&c->side_lock);
    pthread_mutex_destroy(&c->lock);
    free(c);
    (void)gpuGetLastError();
}

int ertlm_gpu_memory(ErtlmGpu *c, size_t *free_bytes, size_t *total_bytes) {
    CHECK(gpuSetDevice(c->device));
    CHECK(gpuMemGetInfo(free_bytes, total_bytes));
    return 0;
}

// Allocations are plain (the stream-ordered allocator of ROCm 7.2 was seen
// to crash, rather than fail, when the memory ran out); frees wait in a
// list until the host has waited for the main stream (WaitingFrees), which
// gives them the stream order: the work queued before a free has run. When
// an allocation fails, the frees waiting and the blocks kept for this
// file's temporaries (temporary_alloc) go back to the device first.
int ertlm_gpu_alloc(ErtlmGpu *c, size_t bytes, void **pointer) {
    CHECK(gpuSetDevice(c->device));
    gpuError_t error = gpuMalloc(pointer, bytes == 0 ? 1 : bytes);
    if (error != gpuSuccess) {
        (void)gpuGetLastError();
        WaitingFrees waiting(c, true);
        CHECK(gpuStreamSynchronize(c->stream));
        int released = waiting.release();
        if (released != 0) return released;
        CHECK(gpuMalloc(pointer, bytes == 0 ? 1 : bytes));
    }
    return 0;
}

// A temporary of this file (temporary_alloc) is kept for the next one of
// its size at once, up to CACHE_BYTES: everything that uses it was queued
// on the main stream before this call, and what the next one is used for
// will be queued after, so the stream's order keeps them apart without the
// host waiting for anything. (Kept only once the host had waited, the
// temporaries of a pass that reads nothing back were each a new allocation,
// and none came back before the pass ended.) Any other memory, and a
// temporary there is no room to keep, waits for the driver's free.
int ertlm_gpu_free(ErtlmGpu *c, void *pointer) {
    Locked guard(&c->free_lock);
    size_t size = c->sizes.get(pointer);
    if (size != 0 && c->cache.bytes + size <= CACHE_BYTES && c->cache.keep(pointer, size)) return 0;
    if (c->pending_count == c->pending_capacity) {
        size_t capacity = c->pending_capacity == 0 ? 64 : 2 * c->pending_capacity;
        void **grown = (void **)realloc(c->pending, capacity * sizeof(void *));
        if (grown == NULL) return ERTLM_GPU_ERROR_ARGUMENT;
        c->pending = grown;
        c->pending_capacity = capacity;
    }
    c->pending[c->pending_count++] = pointer;
    return 0;
}

// A range of `bytes` of the staging ring for a new copy, waiting for the
// older copies that hold it. Called with the lock held.
static int staging_reserve(ErtlmGpu *c, size_t bytes, size_t *offset) {
    size_t need = (bytes + 255) / 256 * 256;
    size_t at = c->head + need > STAGING_BYTES ? 0 : c->head;
    while (c->count > 0) {
        bool overlaps = c->count == STAGING_COPIES;
        for (int i = 0; i < c->count && !overlaps; ++i) {
            const StagedCopy &p = c->copies[(c->first + i) % STAGING_COPIES];
            overlaps = p.start < at + need && at < p.end;
        }
        if (!overlaps) break;
        CHECK(gpuEventSynchronize(c->events[c->first]));
        c->first = (c->first + 1) % STAGING_COPIES;
        c->count -= 1;
    }
    c->head = at + need;
    *offset = at;
    return 0;
}

// Mark the range at `offset` as held by the copy just queued.
static int staging_hold(ErtlmGpu *c, size_t offset, size_t bytes) {
    int slot = (c->first + c->count) % STAGING_COPIES;
    c->copies[slot].start = offset;
    c->copies[slot].end = offset + (bytes + 255) / 256 * 256;
    CHECK(gpuEventRecord(c->events[slot], c->stream));
    c->count += 1;
    return 0;
}

// Blocks of copy_kernel for copies over PCIe: enough reads in flight for the
// bus, few enough that the work queued beside them keeps the GPU. Measured
// on an RX 9060 XT (Qwen4 35B, prompt tok/s against the copy engine's 1487
// at 2K, 1958 at 8K, 2005 at 64K): 8 blocks 1456, 1958, 1976; 12 blocks
// 1494, 1941, 1966; 16 blocks 1489 and 1983 at 8K; 64 blocks 1263 and 1658
// (the copies take the GPU from the products). Four reads in flight a
// thread instead of one: 1160 and 1730 at any count.
#define PCIE_COPY_BLOCKS 12u

static unsigned pcie_copy_blocks(size_t bytes) {
    size_t wanted = (bytes / 16 + 255) / 256;
    return wanted < 1 ? 1u : wanted > PCIE_COPY_BLOCKS ? PCIE_COPY_BLOCKS : (unsigned)wanted;
}

// Copy between device memory and pinned host memory (`kind`: which way), in
// `stream`'s order. On HIP by copy_kernel, not the copy engines: ROCr 7.2.1
// (and its development branch, read on 2026-12-21) reads past the end of a
// vector when it looks for a free SDMA engine while an engine's read pointer
// is in the last 7 bytes of its ring (BlitSdma::PendingBytes indexes
// bytes_written_ with the offset rounded up to 8 bytes), which builds with
// _GLIBCXX_ASSERTIONS (Fedora's ROCm) abort on: three times in a day of long
// prompts, in expert copies. Memory the platform gives no device address
// for goes through the copy engine.
static gpuError_t copy_pinned(gpuStream_t stream, void *to, const void *from, size_t bytes, gpuMemcpyKind kind) {
    if (bytes == 0) return gpuSuccess;
#if defined(ERTLM_HIP)
    void *host = kind == gpuMemcpyHostToDevice ? (void *)from : to;
    void *mapped = NULL;
    if (hipHostGetDevicePointer(&mapped, host, 0) == hipSuccess && mapped != NULL) {
        const uint8_t *source = kind == gpuMemcpyHostToDevice ? (const uint8_t *)mapped : (const uint8_t *)from;
        uint8_t *target = kind == gpuMemcpyHostToDevice ? (uint8_t *)to : (uint8_t *)mapped;
        copy_kernel<<<pcie_copy_blocks(bytes), 256, 0, stream>>>(source, target, bytes);
        return gpuGetLastError();
    }
    (void)gpuGetLastError();
#endif
    return gpuMemcpyAsync(to, from, bytes, kind, stream);
}

// After the stream is idle, no copy holds any range.
static int staging_drained(ErtlmGpu *c) {
    c->first = 0;
    c->count = 0;
    return 0;
}

int ertlm_gpu_upload(ErtlmGpu *c, void *device, const void *host, size_t bytes) {
    CHECK(gpuSetDevice(c->device));
    Locked guard(&c->lock);
    for (size_t done = 0; done < bytes; done += STAGING_CHUNK) {
        size_t chunk = bytes - done < STAGING_CHUNK ? bytes - done : STAGING_CHUNK;
        size_t offset = 0;
        int error = staging_reserve(c, chunk, &offset);
        if (error != 0) return error;
        memcpy(c->staging + offset, (const uint8_t *)host + done, chunk);
        CHECK(copy_pinned(c->stream, (uint8_t *)device + done, c->staging + offset, chunk, gpuMemcpyHostToDevice));
        error = staging_hold(c, offset, chunk);
        if (error != 0) return error;
    }
    return 0;
}

int ertlm_gpu_download_many(ErtlmGpu *c, int count, void *const *hosts, const void *const *devices,
                            const size_t *bytes) {
    CHECK(gpuSetDevice(c->device));
    if (count < 0 || count > ERTLM_GPU_DOWNLOADS) return ERTLM_GPU_ERROR_ARGUMENT;
    Locked guard(&c->lock);
    // Small transfers share one wait; larger ones go afterwards, in chunks.
    size_t offsets[ERTLM_GPU_DOWNLOADS];
    bool small[ERTLM_GPU_DOWNLOADS];
    size_t batched = 0;
    for (int i = 0; i < count; ++i) {
        small[i] = bytes[i] <= STAGING_CHUNK / 4 && batched + bytes[i] <= STAGING_CHUNK;
        if (!small[i]) continue;
        int error = staging_reserve(c, bytes[i], &offsets[i]);
        if (error != 0) return error;
        // Through the shader cores where the platform allows it: a copy on
        // the copy engine waits for the expert uploads queued before it.
        if (c->staging_device != NULL) {
            unsigned blocks = (unsigned)((bytes[i] / 16 + 255) / 256);
            blocks = blocks < 1 ? 1 : blocks > 1024 ? 1024 : blocks;
            copy_kernel<<<blocks, 256, 0, c->stream>>>((const uint8_t *)devices[i],
                                                               c->staging_device + offsets[i], bytes[i]);
            CHECK(gpuGetLastError());
        } else {
            CHECK(copy_pinned(c->stream, c->staging + offsets[i], devices[i], bytes[i], gpuMemcpyDeviceToHost));
        }
        error = staging_hold(c, offsets[i], bytes[i]);
        if (error != 0) return error;
        batched += bytes[i];
    }
    {
        WaitingFrees waiting(c, false);
        CHECK(gpuStreamSynchronize(c->stream));
        staging_drained(c);
        for (int i = 0; i < count; ++i) {
            if (small[i]) memcpy(hosts[i], c->staging + offsets[i], bytes[i]);
        }
        int released = waiting.release();
        if (released != 0) return released;
    }
    c->head = 0;
    for (int i = 0; i < count; ++i) {
        if (small[i]) continue;
        for (size_t done = 0; done < bytes[i]; done += STAGING_CHUNK) {
            size_t chunk = bytes[i] - done < STAGING_CHUNK ? bytes[i] - done : STAGING_CHUNK;
            CHECK(copy_pinned(c->stream, c->staging, (const uint8_t *)devices[i] + done, chunk, gpuMemcpyDeviceToHost));
            CHECK(gpuStreamSynchronize(c->stream));
            memcpy((uint8_t *)hosts[i] + done, c->staging, chunk);
        }
    }
    return 0;
}

int ertlm_gpu_download(ErtlmGpu *c, void *host, const void *device, size_t bytes) {
    return ertlm_gpu_download_many(c, 1, &host, &device, &bytes);
}

int ertlm_gpu_copy(ErtlmGpu *c, void *destination, const void *source, size_t bytes) {
    CHECK(gpuSetDevice(c->device));
    CHECK(gpuMemcpyAsync(destination, source, bytes, gpuMemcpyDeviceToDevice, c->stream));
    return 0;
}

int ertlm_gpu_zero(ErtlmGpu *c, void *device, size_t bytes) {
    CHECK(gpuSetDevice(c->device));
    CHECK(gpuMemsetAsync(device, 0, bytes, c->stream));
    return 0;
}

int ertlm_gpu_release_pool(ErtlmGpu *c) {
    CHECK(gpuSetDevice(c->device));
    WaitingFrees waiting(c, true);
    CHECK(gpuStreamSynchronize(c->stream));
    return waiting.release();
}

int ertlm_gpu_synchronize(ErtlmGpu *c) {
    CHECK(gpuSetDevice(c->device));
    Locked guard(&c->lock);
    WaitingFrees waiting(c, false);
    CHECK(gpuStreamSynchronize(c->stream));
    staging_drained(c);
    return waiting.release();
}

int ertlm_gpu_event_create(ErtlmGpu *c, void **event) {
    CHECK(gpuSetDevice(c->device));
    gpuEvent_t e;
    CHECK(gpuEventCreateWithFlags(&e, gpuEventDisableTiming));
    *event = (void *)e;
    return 0;
}

void ertlm_gpu_event_destroy(ErtlmGpu *c, void *event) {
    (void)gpuSetDevice(c->device);
    (void)gpuEventDestroy((gpuEvent_t)event);
    // (A failure that is not reported must not be found by the next launch.)
    (void)gpuGetLastError();
}

int ertlm_gpu_event_record(ErtlmGpu *c, void *event) {
    CHECK(gpuSetDevice(c->device));
    CHECK(gpuEventRecord((gpuEvent_t)event, c->stream));
    return 0;
}

int ertlm_gpu_event_record_behind(ErtlmGpu *c, void *event) {
    CHECK(gpuSetDevice(c->device));
    // (Without side_lock, which guards the staging halves and is held by an
    // upload for as long as it waits for one: the event has to follow what
    // the caller itself put on the stream, and that is there already.)
    CHECK(gpuEventRecord((gpuEvent_t)event, c->side));
    return 0;
}

int ertlm_gpu_event_query(ErtlmGpu *c, void *event, int *done) {
    CHECK(gpuSetDevice(c->device));
    gpuError_t error = gpuEventQuery((gpuEvent_t)event);
    if (error == gpuErrorNotReady) {
        (void)gpuGetLastError();
        *done = 0;
        return 0;
    }
    CHECK(error);
    *done = 1;
    return 0;
}

int ertlm_gpu_upload_behind(ErtlmGpu *c, void *device, const void *host, size_t bytes, void *after, void *done) {
    CHECK(gpuSetDevice(c->device));
    Locked guard(&c->side_lock);
    if (after != NULL) CHECK(gpuStreamWaitEvent(c->side, (gpuEvent_t)after, 0));
    const size_t half = SIDE_BYTES / 2;
    for (size_t copied = 0; copied < bytes; copied += half) {
        size_t chunk = bytes - copied < half ? bytes - copied : half;
        int h = c->side_next;
        c->side_next = 1 - h;
        // The half's previous copy must be done before it is overwritten.
        if (c->side_used[h]) CHECK(gpuEventSynchronize(c->side_events[h]));
        memcpy(c->side_staging + h * half, (const uint8_t *)host + copied, chunk);
        CHECK(copy_pinned(c->side, (uint8_t *)device + copied, c->side_staging + h * half, chunk,
                          gpuMemcpyHostToDevice));
        CHECK(gpuEventRecord(c->side_events[h], c->side));
        c->side_used[h] = true;
    }
    if (done != NULL) CHECK(gpuEventRecord((gpuEvent_t)done, c->side));
    return 0;
}

int ertlm_gpu_host_alloc(ErtlmGpu *c, size_t bytes, void **pointer) {
    CHECK(gpuSetDevice(c->device));
    CHECK(gpuHostAlloc(pointer, bytes == 0 ? 1 : bytes));
    return 0;
}

void ertlm_gpu_host_free(ErtlmGpu *c, void *pointer) {
    (void)gpuSetDevice(c->device);
    (void)gpuHostFree(pointer);
    (void)gpuGetLastError();
}

int ertlm_gpu_host_register(ErtlmGpu *c, void *pointer, size_t bytes) {
    CHECK(gpuSetDevice(c->device));
#if defined(ERTLM_HIP)
    CHECK(hipHostRegister(pointer, bytes, hipHostRegisterDefault));
#else
    CHECK(cudaHostRegister(pointer, bytes, cudaHostRegisterReadOnly));
#endif
    return 0;
}

int ertlm_gpu_synchronize_copies(ErtlmGpu *c) {
    CHECK(gpuSetDevice(c->device));
    CHECK(gpuStreamSynchronize(c->side));
    CHECK(gpuStreamSynchronize(c->stream));
    return 0;
}

int ertlm_gpu_host_unregister(ErtlmGpu *c, void *pointer) {
    CHECK(gpuSetDevice(c->device));
    // Copies from the memory may still be running: they finish first.
    CHECK(gpuStreamSynchronize(c->side));
    CHECK(gpuStreamSynchronize(c->stream));
#if defined(ERTLM_HIP)
    CHECK(hipHostUnregister(pointer));
#else
    CHECK(cudaHostUnregister(pointer));
#endif
    return 0;
}

int ertlm_gpu_copy_pinned_batch(ErtlmGpu *c, const ErtlmPinnedTransfer *transfers, size_t count,
                               void *after, void *done) {
    CHECK(gpuSetDevice(c->device));
    Locked guard(&c->side_lock);
    if (after != NULL) CHECK(gpuStreamWaitEvent(c->side, (gpuEvent_t)after, 0));
    for (size_t i = 0; i < count; ++i) {
        const ErtlmPinnedTransfer &copy = transfers[i];
        CHECK(copy_pinned(c->side, copy.device, copy.pinned, copy.bytes, gpuMemcpyHostToDevice));
    }
    if (done != NULL) CHECK(gpuEventRecord((gpuEvent_t)done, c->side));
    return 0;
}

int ertlm_gpu_wait_event(ErtlmGpu *c, void *event) {
    CHECK(gpuSetDevice(c->device));
    CHECK(gpuStreamWaitEvent(c->stream, (gpuEvent_t)event, 0));
    return 0;
}

int ertlm_gpu_event_synchronize(ErtlmGpu *c, void *event) {
    CHECK(gpuSetDevice(c->device));
    CHECK(gpuEventSynchronize((gpuEvent_t)event));
    return 0;
}

int ertlm_gpu_supports_type(int type) {
    switch (type) {
#define SUPPORTED(T) case T:
        FOR_EACH_TYPE(SUPPORTED)
#undef SUPPORTED
        return 1;
    default: return 0;
    }
}

int ertlm_gpu_type_layout(int type, int *elements, int *bytes) {
    switch (type) {
#define CASE(T)                                                                                                        \
    case T:                                                                                                            \
        *elements = Layout<T>::elements;                                                                               \
        *bytes = Layout<T>::bytes;                                                                                     \
        return 0;
        FOR_EACH_TYPE(CASE)
#undef CASE
    default: return ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    }
}

int ertlm_gpu_dequantize(ErtlmGpu *c, int type, const void *weights, size_t blocks, float *out) {
    CHECK(gpuSetDevice(c->device));
    switch (type) {
#define CASE(T)                                                                                                        \
    case T: {                                                                                                          \
        size_t total = blocks * Layout<T>::elements;                                                                   \
        if (total == 0) return 0;                                                                                      \
        dequantize_kernel<T><<<(unsigned)((total + 255) / 256), 256, 0, c->stream>>>((const uint8_t *)weights,       \
                                                                                      blocks, out);                   \
        LAUNCHED();                                                                                                    \
        return 0;                                                                                                      \
    }
        FOR_EACH_TYPE(CASE)
#undef CASE
    default: return ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    }
}

int ertlm_gpu_greedy(ErtlmGpu *c, const float *logits, int rows, int columns, int groups,
                     void *partial, uint32_t *ids) {
    if (rows < 1 || rows > 65535 || columns < 1 || groups < 1 || groups > 256 || (groups > 1 && !partial))
        return ERTLM_GPU_ERROR_ARGUMENT;
    static_assert(sizeof(Winner) == 8, "size of a partial greedy result");
    CHECK(gpuSetDevice(c->device));
    Winner *work = static_cast<Winner *>(partial);
    greedy_kernel<false><<<dim3(groups, rows), 256, 0, c->stream>>>(logits, columns, groups, work, ids);
    LAUNCHED();
    if (groups > 1) {
        greedy_kernel<true><<<dim3(1, rows), 256, 0, c->stream>>>(logits, columns, groups, work, ids);
        LAUNCHED();
    }
    return 0;
}

int ertlm_gpu_matmul(ErtlmGpu *c, int type, const void *weights, int rows, int columns, size_t row_bytes,
                     const float *x, int n, float *out) {
    CHECK(gpuSetDevice(c->device));
    if (rows <= 0 || columns <= 0 || n <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    switch (type) {
#define CASE(T)                                                                                                        \
    case T:                                                                                                            \
        if (columns % Layout<T>::elements != 0 || (Layout<T>::elements > 1 && columns % 8 != 0))                       \
            return ERTLM_GPU_ERROR_ARGUMENT;                                                                           \
        return launch_matmul<T>(c, (const uint8_t *)weights, rows, columns, row_bytes, x, n, out);
        FOR_EACH_TYPE(CASE)
#undef CASE
    default: return ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    }
}

int ertlm_gpu_split_matmul(ErtlmGpu *c, int type, const void *front, int first, const void *back, int rows,
                           int columns, size_t row_bytes, const float *x, int n, float *out,
                           const float *scales, float *save_scales, int *done) {
    CHECK(gpuSetDevice(c->device));
    if (first <= 0 || first > rows || (first < rows && !back) || !front || columns <= 0 || n <= 0 ||
        (scales && save_scales)) return ERTLM_GPU_ERROR_ARGUMENT;
    *done = 0;
    if (!(c->wmma || c->mma) || n < 16 || columns % 256 != 0 || (uintptr_t)x % 32 != 0) return 0;
    WeightTail tail{static_cast<const uint8_t *>(back), first};
    int error;
    switch (type) {
#define SPLIT(T)                                                                                                      \
    case T:                                                                                                           \
        error = launch_mmh<T>(c, static_cast<const uint8_t *>(front), rows, columns, row_bytes, x, n, out, tail,       \
                              scales, save_scales);                                                                    \
        break
        SPLIT(TYPE_Q4_K);
        SPLIT(TYPE_Q5_K);
        SPLIT(TYPE_Q6_K);
#undef SPLIT
    default: return 0;
    }
    if (error == MMH_NO_MEMORY) return 0;
    if (error == 0) *done = 1;
    return error;
}

int ertlm_gpu_moe_experts(ErtlmGpu *c, int gate_type, int down_type, const ErtlmGpuExpertJob *jobs, int count,
                          int max_count, const float *x, int hidden, int ff, size_t gate_row_bytes,
                          size_t down_row_bytes, float limit, float *scratch, float *out) {
    CHECK(gpuSetDevice(c->device));
    if (count < 0 || max_count < 1 || max_count > ERTLM_GPU_EXPERT_TOKENS || hidden <= 0 || ff <= 0)
        return ERTLM_GPU_ERROR_ARGUMENT;
    if (count == 0) return 0;
    if (count > 65535) return ERTLM_GPU_ERROR_ARGUMENT;
    int error = ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    switch (gate_type) {
#define CASE(T)                                                                                                        \
    case T:                                                                                                            \
        if (hidden % Layout<T>::elements != 0 || hidden % 8 != 0) return ERTLM_GPU_ERROR_ARGUMENT;                      \
        error = launch_moe_gate_up<T>(c, jobs, count, max_count, x, hidden, ff, gate_row_bytes, limit, scratch);       \
        break;
        FOR_EACH_TYPE(CASE)
#undef CASE
    default: break;
    }
    if (error != 0) return error;
    error = ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    switch (down_type) {
#define CASE(T)                                                                                                        \
    case T:                                                                                                            \
        if (ff % Layout<T>::elements != 0 || ff % 8 != 0) return ERTLM_GPU_ERROR_ARGUMENT;                              \
        error = launch_moe_down<T>(c, jobs, count, max_count, scratch, hidden, ff, down_row_bytes, out);               \
        break;
        FOR_EACH_TYPE(CASE)
#undef CASE
    default: break;
    }
    return error;
}

int ertlm_gpu_matmuls(ErtlmGpu *c, int type, int count, const void *const *weights, const int *rows, float *const *out,
                      int columns, size_t row_bytes, const float *x, int n) {
    CHECK(gpuSetDevice(c->device));
    if (count <= 0 || count > MATVEC_PRODUCTS || columns <= 0 || n <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    bool mmq = n > MATVEC_MAX_TOKENS && type == TYPE_Q8_0 && (c->wmma || c->mma) && (uintptr_t)x % 32 == 0;
    for (int k = 0; k < count && mmq; ++k) mmq = vector8<TYPE_Q8_0>(weights[k], columns, row_bytes);
    if (mmq) {
        GemmProducts p;
        p.count = count;
        p.row_start[0] = 0;
        p.tile_start[0] = 0;
        for (int k = 0; k < count; ++k) {
            if (rows[k] <= 0 || p.row_start[k] > INT32_MAX - rows[k]) return ERTLM_GPU_ERROR_ARGUMENT;
            p.weights[k] = (const uint8_t *)weights[k];
            p.out[k] = out[k];
            p.rows[k] = rows[k];
            p.row_start[k + 1] = p.row_start[k] + rows[k];
            p.tile_start[k + 1] = p.tile_start[k] + (rows[k] + WMMA_ROWS - 1) / WMMA_ROWS;
        }
        return launch_mmq(c, p, columns, row_bytes, x, n);
    }
    if (n > MATVEC_MAX_TOKENS) {
        for (int k = 0; k < count; ++k) {
            int error = ertlm_gpu_matmul(c, type, weights[k], rows[k], columns, row_bytes, x, n, out[k]);
            if (error != 0) return error;
        }
        return 0;
    }
    MatvecProducts p;
    p.count = count;
    p.start[0] = 0;
    for (int k = 0; k < count; ++k) {
        if (rows[k] <= 0 || p.start[k] > INT32_MAX - rows[k]) return ERTLM_GPU_ERROR_ARGUMENT;
        p.weights[k] = (const uint8_t *)weights[k];
        p.out[k] = out[k];
        p.start[k + 1] = p.start[k] + rows[k];
    }
    switch (type) {
#define CASE(T)                                                                                                        \
    case T:                                                                                                            \
        if (columns % Layout<T>::elements != 0 || (Layout<T>::elements > 1 && columns % 8 != 0))                       \
            return ERTLM_GPU_ERROR_ARGUMENT;                                                                           \
        return launch_matvec<T>(c, p, columns, row_bytes, x, n);
        FOR_EACH_TYPE(CASE)
#undef CASE
    default: return ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    }
}

int ertlm_gpu_matrix_cores(ErtlmGpu *c, int *available) {
    *available = c->wmma || c->mma ? 1 : 0;
    return 0;
}

int ertlm_gpu_tiled_experts(ErtlmGpu *c, int gate_type, int down_type, int *available) {
    *available = c->wmma || (c->mma && gate_type == TYPE_Q8_0 && down_type == TYPE_Q8_0) ? 1 : 0;
    return 0;
}

int ertlm_gpu_moe_experts_tiled(ErtlmGpu *c, int gate_type, int down_type, const uint64_t *experts, int expert_count,
                                const int *tiles, int tile_count, const int *live, const int *rows, const int *targets,
                                const float *x, int x_rows, int hidden, int ff, size_t gate_row_bytes,
                                size_t down_row_bytes, float limit, float *scratch, int scratch_rows, float *out,
                                int out_rows) {
    CHECK(gpuSetDevice(c->device));
    int tiled = 0;
    ertlm_gpu_tiled_experts(c, gate_type, down_type, &tiled);
    if (!tiled) return ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    if (expert_count < 0 || tile_count < 0 || x_rows < 0 || scratch_rows < 0 || out_rows < 0 || hidden <= 0 ||
        ff <= 0 || hidden % WMMA_K != 0 || ff % WMMA_K != 0)
        return ERTLM_GPU_ERROR_ARGUMENT;
    {
        // Rows are whole blocks of their types, as ertlm_gpu_moe_experts requires.
        int gate_elements = 0, down_elements = 0, block_bytes = 0;
        int error = ertlm_gpu_type_layout(gate_type, &gate_elements, &block_bytes);
        if (error == 0) error = ertlm_gpu_type_layout(down_type, &down_elements, &block_bytes);
        if (error != 0) return error;
        if (hidden % gate_elements != 0 || ff % down_elements != 0) return ERTLM_GPU_ERROR_ARGUMENT;
    }
    if (tile_count == 0) return 0;
    const ExpertTile *t = (const ExpertTile *)tiles;
    ExpertList list = {expert_count, scratch_rows, x_rows, out_rows, tile_count, live};
    // Blocks per row of tiles: every tile when the host knows them all, else
    // enough to fill the device (each block takes the tiles in turn), at
    // most GRID_Y_MAX. A row of tiles is the grid's first dimension, so that
    // the blocks of a tile of tokens run together and read its inputs from
    // the cache (one of them from memory), as they read the expert's weights.
    auto across = [&](int row_tiles) -> unsigned {
        int blocks = tile_count;
        if (live != NULL) blocks = min(blocks, 8 * (c->units > 0 ? c->units : 32) / (row_tiles > 0 ? row_tiles : 1));
        return (unsigned)max(1, min(blocks, GRID_Y_MAX));
    };
    int up_rows = (ff + WMMA_ROWS - 1) / WMMA_ROWS, down_rows = (hidden + WMMA_ROWS - 1) / WMMA_ROWS;
    int error = ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    if (gate_type == TYPE_Q8_0) {
        QuantizedRows quantized;
        error = QuantizedRows::make(c, x, (size_t)x_rows, hidden, &quantized);
        if (error != 0) return error;
        dim3 grid(up_rows, across(up_rows));
        mmq_moe_gate_up_kernel<<<grid, MMQ_THREADS, 0, c->stream>>>(experts, t, list, rows, quantized.q, quantized.d,
                                                                    hidden, ff, gate_row_bytes, limit, scratch);
        LAUNCHED_FREEING(c, quantized.q, quantized.d);
        error = quantized.free(c);
        if (error != 0) return error;
        gate_type = -1;
    }
    switch (gate_type) {
    case -1: error = 0; break;
#define CASE(T)                                                                                                        \
    case T: {                                                                                                          \
        dim3 grid(up_rows, across(up_rows));                                                                           \
        wmma_moe_gate_up_kernel<T><<<grid, 256, 0, c->stream>>>(experts, t, list, rows, x, hidden, ff, gate_row_bytes, \
                                                                limit, scratch);                                       \
        LAUNCHED();                                                                                                    \
        error = 0;                                                                                                     \
        break;                                                                                                         \
    }
        FOR_EACH_TYPE(CASE)
#undef CASE
    default: break;
    }
    if (error != 0) return error;
    if (down_type == TYPE_Q8_0) {
        QuantizedRows quantized;
        error = QuantizedRows::make(c, scratch, (size_t)scratch_rows, ff, &quantized);
        if (error != 0) return error;
        dim3 grid(down_rows, across(down_rows));
        mmq_moe_down_kernel<<<grid, MMQ_THREADS, 0, c->stream>>>(experts, t, list, targets, quantized.q, quantized.d,
                                                                 hidden, ff, down_row_bytes, out);
        LAUNCHED_FREEING(c, quantized.q, quantized.d);
        return quantized.free(c);
    }
    error = ERTLM_GPU_ERROR_UNSUPPORTED_TYPE;
    switch (down_type) {
#define CASE(T)                                                                                                        \
    case T: {                                                                                                          \
        dim3 grid(down_rows, across(down_rows));                                                                       \
        wmma_moe_down_kernel<T><<<grid, 256, 0, c->stream>>>(experts, t, list, targets, scratch, hidden, ff,           \
                                                             down_row_bytes, out);                                     \
        LAUNCHED();                                                                                                    \
        error = 0;                                                                                                     \
        break;                                                                                                         \
    }
        FOR_EACH_TYPE(CASE)
#undef CASE
    default: break;
    }
    return error;
}

int ertlm_gpu_rms_norm(ErtlmGpu *c, const float *x, const float *weight, float eps, int rows, int width, float *out) {
    return ertlm_gpu_group_rms_norm(c, x, weight, eps, rows, width, 1, out);
}

int ertlm_gpu_group_rms_norm(ErtlmGpu *c, const float *x, const float *weight, float eps, int rows, int width,
                             int groups, float *out) {
    CHECK(gpuSetDevice(c->device));
    if (rows <= 0 || width <= 0 || groups <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    rms_norm_kernel<<<rows, block_for(width), 0, c->stream>>>(x, weight, eps, width, groups, out);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_stream_mix(ErtlmGpu *c, const float *x, const float *w, int n, int streams, int width, float *out) {
    CHECK(gpuSetDevice(c->device));
    if (n <= 0 || streams <= 0 || width <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t length = (size_t)n * width;
    stream_mix_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(x, w, n, streams, width, out);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_stream_post(ErtlmGpu *c, const float *block, const float *x, const float *post, const float *comb, int n,
                          int streams, int width, float *out) {
    CHECK(gpuSetDevice(c->device));
    if (n <= 0 || streams <= 0 || width <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t length = (size_t)n * streams * width;
    stream_post_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(block, x, post, comb, n, streams,
                                                                              width, out);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_copy_columns(ErtlmGpu *c, const float *src, size_t src_row, size_t src_at, float *dst, size_t dst_row,
                           size_t dst_at, int n, int width) {
    CHECK(gpuSetDevice(c->device));
    if (n < 0 || width < 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t length = (size_t)n * width;
    if (length == 0) return 0;
    copy_columns_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(src, src_row, src_at, dst, dst_row,
                                                                               dst_at, n, width);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_activate(ErtlmGpu *c, float *x, size_t length, float scale, int f) {
    CHECK(gpuSetDevice(c->device));
    if (f < 0 || f > 2) return ERTLM_GPU_ERROR_ARGUMENT;
    if (length == 0) return 0;
    activate_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(x, length, scale, f);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_scale_rows(ErtlmGpu *c, float *x, const float *s, size_t rows, size_t width) {
    CHECK(gpuSetDevice(c->device));
    size_t length = rows * width;
    if (length == 0) return 0;
    scale_rows_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(x, s, width, length);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_hyper_mix(ErtlmGpu *c, const float *normed, const float *gate, int n, int streams, int width,
                        float *out) {
    CHECK(gpuSetDevice(c->device));
    if (n <= 0 || streams <= 0 || width <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t length = (size_t)n * width;
    hyper_mix_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(normed, gate, n, streams, width, out);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_hyper_combine(ErtlmGpu *c, float *residual, const float *block, const float *weights, int n,
                            int streams, int width) {
    CHECK(gpuSetDevice(c->device));
    if (n <= 0 || streams <= 0 || width <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t length = (size_t)n * streams * width;
    hyper_combine_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(residual, block, weights, n, streams,
                                                                                width);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_hyper_combine_norm(ErtlmGpu *c, float *residual, const float *block, const float *weights, int n,
                                 int streams, int width, const float *norm, float eps, float *out) {
    CHECK(gpuSetDevice(c->device));
    if (n <= 0 || streams <= 0 || width <= 0 || (size_t)n * streams > INT32_MAX) return ERTLM_GPU_ERROR_ARGUMENT;
    hyper_combine_norm_kernel<<<(unsigned)(n * streams), block_for(width), 0, c->stream>>>(residual, block, weights,
                                                                                         streams, width, norm, eps, out);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_ngram_mix(ErtlmGpu *c, int n, int streams, int width, int taps, int dilation, float eps,
                        const float *key, const float *value, const float *key_norm, const float *query_norm,
                        const float *conv_norm, const float *conv, float *history, float *gated, float *inputs,
                        float *hidden) {
    CHECK(gpuSetDevice(c->device));
    if (n <= 0 || streams <= 0 || width <= 0 || taps < 1 || dilation < 1) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t channels = (size_t)streams * width;
    size_t rows = (size_t)(taps - 1) * dilation;
    // (The kernels take these as int.)
    if (channels > INT_MAX || rows > INT_MAX || (size_t)n * streams > INT_MAX) return ERTLM_GPU_ERROR_ARGUMENT;
    ngram_gate_kernel<<<n * streams, block_for(width), 0, c->stream>>>(key, hidden, value, key_norm, query_norm,
                                                                       streams, width, eps, gated);
    LAUNCHED();
    if (rows > 0) CHECK(gpuMemcpyAsync(inputs, history, rows * channels * 4, gpuMemcpyDeviceToDevice, c->stream));
    ngram_norm_kernel<<<n * streams, block_for(width), 0, c->stream>>>(gated, conv_norm, streams, width, eps,
                                                                       (int)rows, inputs);
    LAUNCHED();
    size_t length = (size_t)n * channels;
    ngram_conv_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(inputs, gated, conv, n, (int)channels,
                                                                               taps, dilation, hidden);
    LAUNCHED();
    if (rows > 0)
        CHECK(gpuMemcpyAsync(history, inputs + (size_t)n * channels, rows * channels * 4, gpuMemcpyDeviceToDevice,
                             c->stream));
    return 0;
}

int ertlm_gpu_gather_rows(ErtlmGpu *c, const float *x, const int *rows, int count, int width, float *out) {
    CHECK(gpuSetDevice(c->device));
    if (count < 0 || width <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t length = (size_t)count * width;
    if (length == 0) return 0;
    gather_rows_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(x, rows, count, width, out);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_scatter_rows(ErtlmGpu *c, const float *y, const int *rows, int count, int width, float *out) {
    CHECK(gpuSetDevice(c->device));
    if (count < 0 || width <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t length = (size_t)count * width;
    if (length == 0) return 0;
    scatter_rows_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(y, rows, count, width, out);
    LAUNCHED();
    return 0;
}

static int combine_experts(ErtlmGpu *c, const float *slots, const float *weights, int shared, int host, int n, int k,
                           int width, float *out, bool mixed) {
    CHECK(gpuSetDevice(c->device));
    if (n <= 0 || k <= 0 || width <= 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t blocks = ((size_t)n * width + 255) / 256;
    if (blocks > INT32_MAX) return ERTLM_GPU_ERROR_ARGUMENT;
    if (mixed)
        moe_combine_kernel<true><<<(unsigned)blocks, 256, 0, c->stream>>>(slots, weights, shared != 0, 0, n, k, width, out);
    else
        moe_combine_kernel<false><<<(unsigned)blocks, 256, 0, c->stream>>>(slots, weights, shared != 0, host != 0,
                                                                        n, k, width, out);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_moe_combine(ErtlmGpu *c, const float *slots, const float *weights, int shared, int host, int n, int k,
                          int width, float *out) {
    return combine_experts(c, slots, weights, shared, host, n, k, width, out, false);
}

int ertlm_gpu_moe_combine_rows(ErtlmGpu *c, const float *slots, const float *weights, int shared, int n, int k,
                               int width, float *out) {
    return combine_experts(c, slots, weights, shared, 0, n, k, width, out, true);
}

int ertlm_gpu_moe_route(ErtlmGpu *c, const float *logits, int n, int experts, int top_k, int gating, int normalize,
                        float epsilon, int has_epsilon, float scale, const float *bias, const float *shared_logits,
                        int shared, int *ids, float *weights) {
    CHECK(gpuSetDevice(c->device));
    if (n < 0 || experts <= 0 || experts > ROUTE_MAX_EXPERTS || top_k <= 0 || top_k > experts ||
        top_k > ROUTE_MAX_TOP_K)
        return ERTLM_GPU_ERROR_ARGUMENT;
    if (gating != ERTLM_GPU_GATING_SOFTMAX && gating != ERTLM_GPU_GATING_SIGMOID &&
        gating != ERTLM_GPU_GATING_SQRT_SOFTPLUS)
        return ERTLM_GPU_ERROR_ARGUMENT;
    if (n == 0) return 0;
    const int warps = 8;
    moe_route_kernel<<<(unsigned)((n + warps - 1) / warps), 32 * warps, 0, c->stream>>>(
        logits, n, experts, top_k, gating, normalize != 0, epsilon, has_epsilon != 0, scale, bias, shared_logits,
        shared != 0, ids, weights);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_expert_lists_max(int items, int experts) {
    if (items <= 0 || experts <= 0) return 0;
    // The tiles of an expert of c slots number ceil(c / 64) <= c / 64 + 1,
    // and at most min(experts, items) experts have slots.
    return items / WMMA_TOKENS + (experts < items ? experts : items);
}

int ertlm_gpu_expert_lists(ErtlmGpu *c, const int *ids, int n, int k, int experts, int max_tiles, int *rows,
                           int *targets, int *tiles, int *live) {
    CHECK(gpuSetDevice(c->device));
    if (n < 0 || k <= 0 || experts <= 0 || experts > ROUTE_MAX_EXPERTS || n > INT32_MAX / k)
        return ERTLM_GPU_ERROR_ARGUMENT;
    int items = n * k;
    if (max_tiles < ertlm_gpu_expert_lists_max(items, experts)) return ERTLM_GPU_ERROR_ARGUMENT;
    expert_lists_kernel<<<1, 1024, 0, c->stream>>>(ids, items, k, experts, WMMA_TOKENS, max_tiles, rows, targets,
                                                   tiles, live);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_add(ErtlmGpu *c, float *x, const float *y, size_t length) {
    CHECK(gpuSetDevice(c->device));
    if (length == 0) return 0;
    add_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(x, y, length);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_swiglu(ErtlmGpu *c, float *gate, const float *up, size_t length, float limit) {
    CHECK(gpuSetDevice(c->device));
    if (length == 0) return 0;
    swiglu_kernel<<<(unsigned)((length + 255) / 256), 256, 0, c->stream>>>(gate, up, length, limit);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_heads(ErtlmGpu *c, float *x, int n, int heads, int row, int stride, int offset, int width, int norm,
                    const float *weight, float eps, const float *inverse_frequencies, int rope_pairs, int rope_offset,
                    int interleaved, float magnitude, int inverse, int start) {
    CHECK(gpuSetDevice(c->device));
    // (The grid is an int, and so are the sums: compared without adding.)
    if (n <= 0 || heads <= 0 || width <= 0 || norm < 0 || norm > 2 || (norm == 2 && weight == NULL) || rope_pairs < 0 ||
        rope_offset < 0 || rope_offset > width || rope_pairs > (width - rope_offset) / 2 || !(magnitude > 0.0f) ||
        isinf(magnitude) || (size_t)n * heads > INT_MAX)
        return ERTLM_GPU_ERROR_ARGUMENT;
    heads_kernel<<<n * heads, block_for(width), 0, c->stream>>>(x, heads, row, stride, offset, width, norm, weight, eps,
                                                                inverse_frequencies, rope_pairs, rope_offset,
                                                                interleaved != 0, inverse ? -1.0f : 1.0f,
                                                                inverse ? 1.0f / magnitude : magnitude, start);
    LAUNCHED();
    return 0;
}

size_t ertlm_gpu_kv_page_bytes(int kv_type, int width) {
    if ((kv_type != ERTLM_GPU_KV_F16 && kv_type != ERTLM_GPU_KV_Q8) || width <= 0 ||
        (kv_type == ERTLM_GPU_KV_Q8 && width % 32 != 0))
        return 0;
    return kv_page_bytes(kv_type, width);
}

int ertlm_gpu_kv_write(ErtlmGpu *c, int kv_type, int width, const uint64_t *pages, int start, int n,
                       const float *keys, const float *values) {
    CHECK(gpuSetDevice(c->device));
    if (ertlm_gpu_kv_page_bytes(kv_type, width) == 0 || n < 0 || start < 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t length = (size_t)n * width;
    if (length == 0) return 0;
    if (kv_type == ERTLM_GPU_KV_F16)
        kv_write_f16_kernel<<<(unsigned)((2 * length + 255) / 256), 256, 0, c->stream>>>(keys, values, n, width, start,
                                                                                         pages);
    else
        kv_write_q8_kernel<<<(unsigned)((2 * length + 255) / 256), 256, 0, c->stream>>>(keys, values, n, width, start,
                                                                                        pages);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_copy_any(ErtlmGpu *c, void *destination, const void *source, size_t bytes) {
    CHECK(gpuSetDevice(c->device));
    if (bytes % 16 != 0 || ((uintptr_t)destination | (uintptr_t)source) % 16 != 0) return ERTLM_GPU_ERROR_ARGUMENT;
    size_t count = bytes / 16;
    if (count == 0) return 0;
    unsigned blocks = (unsigned)((count + 255) / 256 < 4096 ? (count + 255) / 256 : 4096);
    copy16_kernel<<<blocks, 256, 0, c->stream>>>((uint4 *)destination, (const uint4 *)source, count);
    LAUNCHED();
    return 0;
}

}  // extern "C"

template <int KV>
static void launch_split_attention(ErtlmGpu *c, int head_dim, dim3 grid, const float *query_gate,
                                   const uint64_t *pages, int start, int heads, int kv_heads,
                                   AttentionSelection selection, int splits, float *part, float *out) {
#define SPLIT(D)                                                                                                       \
    case D:                                                                                                            \
        attention_split_kernel<D, KV><<<grid, SPLIT_THREADS, 0, c->stream>>>(query_gate, pages, start, heads,        \
                                                                             kv_heads, selection, splits, part, out); \
        break;
    switch (head_dim) {
        SPLIT(8)
        SPLIT(16)
        SPLIT(32)
        SPLIT(64)
        SPLIT(80)
        SPLIT(96)
        SPLIT(128)
        SPLIT(192)
        SPLIT(256)
        SPLIT(512)
    }
#undef SPLIT
}

#if defined(ERTLM_HIP)
template <int KV>
static void launch_wmma_list_attention(ErtlmGpu *c, int head_dim, dim3 grid, const float *query_gate,
                                       const uint64_t *pages, int n, int start, int heads, int kv_heads, int queries,
                                       const unsigned *mask, int words, int block, const int *list,
                                       const int *list_counts, int list_stride, int splits, float *part, float *out) {
    if (head_dim == 128)
        wmma_list_attention_kernel<128, KV><<<grid, WMMAListShape<128>::THREADS, 0, c->stream>>>(
            query_gate, pages, n, start, heads, kv_heads, queries, mask, words, block, list, list_counts, list_stride,
            splits, part, out);
    else
        wmma_list_attention_kernel<256, KV><<<grid, WMMAListShape<256>::THREADS, 0, c->stream>>>(
            query_gate, pages, n, start, heads, kv_heads, queries, mask, words, block, list, list_counts, list_stride,
            splits, part, out);
}

template <int KV>
static void launch_wmma_attention(ErtlmGpu *c, int head_dim, dim3 grid, const float *query_gate,
                                  const uint64_t *pages, int n, int start, int heads, int kv_heads, int queries,
                                  const unsigned *mask, int words, int block, const int *list, const int *list_counts,
                                  int list_stride, int splits, float *part, float *out) {
    if (head_dim == 128)
        wmma_attention_kernel<128, KV><<<grid, WMMAAttentionShape<128>::THREADS, 0, c->stream>>>(
            query_gate, pages, n, start, heads, kv_heads, queries, mask, words, block, list, list_counts, list_stride,
            splits, part, out);
    else
        wmma_attention_kernel<256, KV><<<grid, WMMAAttentionShape<256>::THREADS, 0, c->stream>>>(
            query_gate, pages, n, start, heads, kv_heads, queries, mask, words, block, list, list_counts, list_stride,
            splits, part, out);
}
#endif

#if defined(ERTLM_CUDA)
template <int KV>
static void launch_mma_list_attention(ErtlmGpu *c, int head_dim, dim3 grid, const float *query_gate,
                                      const uint64_t *pages, int n, int start, int heads, int kv_heads, int queries,
                                      const unsigned *mask, int words, int block, const int *list,
                                      const int *list_counts, int list_stride, int splits, float *part, float *out) {
    if (head_dim == 128)
        mma_list_attention_kernel<128, KV><<<grid, MMAListShape<128>::THREADS, 0, c->stream>>>(
            query_gate, pages, n, start, heads, kv_heads, queries, mask, words, block, list, list_counts, list_stride,
            splits, part, out);
    else
        mma_list_attention_kernel<256, KV><<<grid, MMAListShape<256>::THREADS, 0, c->stream>>>(
            query_gate, pages, n, start, heads, kv_heads, queries, mask, words, block, list, list_counts, list_stride,
            splits, part, out);
}
#endif

extern "C" {

int ertlm_gpu_paged_attention(ErtlmGpu *c, const float *query_gate, int kv_type, const uint64_t *pages, int n,
                              int start, int heads, int kv_heads, int head_dim, const int *counts, const int *blocks,
                              int blocks_width, int block, float *out) {
    CHECK(gpuSetDevice(c->device));
    bool split_dim = head_dim == 8 || head_dim == 16 || head_dim == 32 || head_dim == 64 || head_dim == 80 || head_dim == 96 ||
                     head_dim == 128 || head_dim == 192 || head_dim == 256 || head_dim == 512;
    if (n <= 0 || start < 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || !split_dim ||
        ertlm_gpu_kv_page_bytes(kv_type, kv_heads * head_dim) == 0 ||
        (counts != NULL && (blocks == NULL || blocks_width <= 0 || block <= 0)))
        return ERTLM_GPU_ERROR_ARGUMENT;
    AttentionSelection selection = {counts, blocks, blocks_width, block};
    int group = heads / kv_heads;
    long positions = (long)start + n;
    // Enough blocks for every compute unit to hold a few.
    long target = 4L * (c->units > 0 ? c->units : 32);
    float *part = NULL;
    int splits = 1;
    // A selection of small blocks touches nearly every 16-position tile of
    // the matrix kernel's query groups, which then costs as much as reading
    // everything (measured, 16/2/256, 2048 tokens, 512 blocks of 4: 33 ms at
    // 8K and 204 ms at 256K positions, against 36 ms at every context for
    // the split kernel, which reads only each token's blocks). For such a
    // sparse selection the matrix kernel goes through a list of the blocks
    // its tokens chose instead (list mode), when the blocks tile 16.
    bool sparse = counts != NULL && 4L * ((long)blocks_width * block + block) < positions;
    bool listed = sparse && block <= 16 && 16 % block == 0;
    // On CUDA the matrix kernel takes one row group of 16 rows a block
    // (mma_list_attention_kernel), in list mode or in order.
    bool matrix = (c->wmma && group <= 128 && (!sparse || listed)) || (c->mma && 16 % group == 0 && (!sparse || listed));
    if (matrix && n >= 16 && (head_dim == 128 || head_dim == 256)) {
        // List mode with one row group per block when a token's heads tile
        // its 16 rows (wmma_list_attention_kernel, 2 tokens per block for 8
        // heads per key head): the union of 16 tokens' blocks grows with the
        // context while each token selects the same number. Qwen4 35B
        // prompts, 16 against 2 tokens per block: 8K 1805 / 1808 tok/s, 32K
        // 1675 / 1841, 64K 1544 / 1761, 128K 1326 / 1641, 256K 1179 / 1357.
        bool rowwise = (listed || !c->wmma) && 16 % group == 0;
        int queries = rowwise ? 16 / group : 128 / group;
        dim3 grid((n + queries - 1) / queries, kv_heads, 1);
        // List mode: at most every listed block of every token of a group
        // and their incomplete blocks.
        long list_stride = 0;
        if (listed) {
            long all = (positions + block - 1) / block;
            long most = (long)queries * blocks_width + (queries + block - 1) / block + 1;
            list_stride = all < most ? all : most;
        }
        long tiles = listed ? (list_stride * block + 15) / 16 : (positions + 15) / 16;
        long blocks_xy = (long)grid.x * grid.y;
        splits = (int)((target + blocks_xy - 1) / blocks_xy);
        long most = tiles / 16 > 1 ? tiles / 16 : 1;
        if (splits > most) splits = (int)most;
        if (splits > 64) splits = 64;
        if (splits < 1) splits = 1;
        grid.z = splits;
        unsigned *mask = NULL;
        int words = 0;
        if (counts != NULL) {
            // Every block a position lies in, the last incomplete one too
            // (list mode lists it from the mask's words).
            words = (int)(((positions + block - 1) / block + 31) / 32);
            if (words < 1) words = 1;
            int error = temporary_alloc(c, (size_t)n * words * sizeof(unsigned), (void **)&mask);
            if (error != 0) return error;
            selection_mask_kernel<<<n, 256, 0, c->stream>>>(counts, blocks, blocks_width, words, mask);
            LAUNCHED_FREEING(c, mask, NULL);
        }
        // List mode: per group its count, then its list.
        int *list = NULL;
        if (listed) {
            int error = temporary_alloc(c, (size_t)grid.x * (list_stride + 1) * sizeof(int), (void **)&list);
            if (error != 0) {
                ertlm_gpu_free(c, mask);
                return error;
            }
            group_blocks_kernel<<<grid.x, GROUP_LIST_THREADS, 0, c->stream>>>(mask, words, n, queries, start, block,
                                                                              (int)list_stride, list + grid.x, list);
            gpuError_t launched = gpuGetLastError();
            if (launched != gpuSuccess) {
                ertlm_gpu_free(c, mask);
                ertlm_gpu_free(c, list);
                return (int)launched;
            }
        }
        if (splits > 1) {
            int error = temporary_alloc(c, (size_t)n * heads * splits * (head_dim + 2) * sizeof(float), (void **)&part);
            if (error != 0) {
                if (mask != NULL) ertlm_gpu_free(c, mask);
                if (list != NULL) ertlm_gpu_free(c, list);
                return error;
            }
        }
        const int *list_counts = list, *lists = list != NULL ? list + grid.x : NULL;
#if defined(ERTLM_CUDA)
        if (kv_type == ERTLM_GPU_KV_F16)
            launch_mma_list_attention<ERTLM_GPU_KV_F16>(c, head_dim, grid, query_gate, pages, n, start, heads,
                                                        kv_heads, queries, mask, words, block, lists, list_counts,
                                                        (int)list_stride, splits, part, out);
        else
            launch_mma_list_attention<ERTLM_GPU_KV_Q8>(c, head_dim, grid, query_gate, pages, n, start, heads,
                                                       kv_heads, queries, mask, words, block, lists, list_counts,
                                                       (int)list_stride, splits, part, out);
#else
        if (rowwise && kv_type == ERTLM_GPU_KV_F16)
            launch_wmma_list_attention<ERTLM_GPU_KV_F16>(c, head_dim, grid, query_gate, pages, n, start, heads,
                                                         kv_heads, queries, mask, words, block, lists, list_counts,
                                                         (int)list_stride, splits, part, out);
        else if (rowwise)
            launch_wmma_list_attention<ERTLM_GPU_KV_Q8>(c, head_dim, grid, query_gate, pages, n, start, heads,
                                                        kv_heads, queries, mask, words, block, lists, list_counts,
                                                        (int)list_stride, splits, part, out);
        else if (kv_type == ERTLM_GPU_KV_F16)
            launch_wmma_attention<ERTLM_GPU_KV_F16>(c, head_dim, grid, query_gate, pages, n, start, heads, kv_heads,
                                                    queries, mask, words, block, lists, list_counts, (int)list_stride,
                                                    splits, part, out);
        else
            launch_wmma_attention<ERTLM_GPU_KV_Q8>(c, head_dim, grid, query_gate, pages, n, start, heads, kv_heads,
                                                   queries, mask, words, block, lists, list_counts, (int)list_stride,
                                                   splits, part, out);
#endif
        gpuError_t launched = gpuGetLastError();
        if (launched != gpuSuccess) {
            if (list != NULL) ertlm_gpu_free(c, list);
            if (mask != NULL) ertlm_gpu_free(c, mask);
            if (part != NULL) ertlm_gpu_free(c, part);
            return (int)launched;
        }
        int freed = list != NULL ? ertlm_gpu_free(c, list) : 0;
        int freed_mask = mask != NULL ? ertlm_gpu_free(c, mask) : 0;
        if (freed != 0 || freed_mask != 0) {
            if (part != NULL) ertlm_gpu_free(c, part);
            return freed != 0 ? freed : freed_mask;
        }
    } else {
        int chunks = (group + split_group(head_dim) - 1) / split_group(head_dim);
        dim3 grid(1, kv_heads * chunks, n);
        long items = counts != NULL ? (long)blocks_width * block + block : positions;
        long blocks_xy = (long)grid.y * grid.z;
        splits = (int)((target + blocks_xy - 1) / blocks_xy);
        long most = (items + 255) / 256;
        if (splits > most) splits = (int)most;
        if (splits > 128) splits = 128;
        if (splits < 1) splits = 1;
        grid.x = splits;
        if (splits > 1) {
            int error = temporary_alloc(c, (size_t)n * heads * splits * (head_dim + 2) * sizeof(float), (void **)&part);
            if (error != 0) return error;
        }
        if (kv_type == ERTLM_GPU_KV_F16)
            launch_split_attention<ERTLM_GPU_KV_F16>(c, head_dim, grid, query_gate, pages, start, heads, kv_heads,
                                                     selection, splits, part, out);
        else
            launch_split_attention<ERTLM_GPU_KV_Q8>(c, head_dim, grid, query_gate, pages, start, heads, kv_heads,
                                                    selection, splits, part, out);
        LAUNCHED_FREEING(c, part, NULL);
    }
    if (splits > 1) {
        attention_combine_kernel<<<n * heads, block_for(head_dim), 0, c->stream>>>(part, query_gate, head_dim, splits,
                                                                                   out);
        LAUNCHED_FREEING(c, part, NULL);
        return ertlm_gpu_free(c, part);
    }
    return 0;
}

int ertlm_gpu_index_blocks(ErtlmGpu *c, const float *raw, int raw_from, int first_block, int count, int dim, int block,
                           const float *norm, float eps, const float *inverse_frequencies, int rope_pairs,
                           int rope_offset, int interleaved, float magnitude, const uint64_t *pages) {
    CHECK(gpuSetDevice(c->device));
    if (count < 0 || dim <= 0 || dim > 1024 || block <= 0 || first_block < 0 || raw_from < 0 ||
        (long long)first_block * block < raw_from || rope_pairs < 0 || rope_offset < 0 || rope_pairs > dim ||
        rope_offset > dim - 2 * rope_pairs || !(magnitude > 0.0f) || isinf(magnitude))
        return ERTLM_GPU_ERROR_ARGUMENT;
    if (count == 0) return 0;
    index_blocks_kernel<<<count, round_up_32(dim), dim * sizeof(float), c->stream>>>(
        raw, raw_from, first_block, dim, block, norm, eps, inverse_frequencies, rope_pairs, rope_offset, interleaved,
        magnitude, pages);
    LAUNCHED();
    return 0;
}

int ertlm_gpu_index_select(ErtlmGpu *c, const float *queries, int n, int start, int heads, int dim, int block,
                           int top, const uint64_t *pages, int *selection) {
    CHECK(gpuSetDevice(c->device));
    bool tiled = heads <= INDEX_TILE;
    if (n <= 0 || start < 0 || heads <= 0 || dim <= 0 || block <= 0 || top <= 0 ||
        (!tiled && (size_t)INDEX_TOKENS * heads * dim * sizeof(float) > 48 * 1024))
        return ERTLM_GPU_ERROR_ARGUMENT;
    int *counts = selection, *lists = selection + n;
    size_t most = (size_t)(start + n) / block;
    // Scores of as many tokens at a time as 64 MiB holds.
    size_t stride = most > 0 ? most : 1;
    int per = (int)((size_t)(16 << 20) / stride);
    if (per < 1) per = 1;
    if (per > n) per = n;
    float *scores = NULL;
    int error = temporary_alloc(c, (size_t)per * stride * sizeof(float), (void **)&scores);
    if (error != 0) return error;
    for (int first = 0; first < n; first += per) {
        int count = per < n - first ? per : n - first;
        int visible = (start + first + count) / block;
        if (visible > top && tiled) {
            int tokens = INDEX_TILE / heads;
            dim3 grid((visible + INDEX_TILE - 1) / INDEX_TILE, (count + tokens - 1) / tokens);
            if (c->wmma && dim % 32 == 0 && dim <= INDEX_QUERY_DIMS) {
                int span = INDEX_TILE * INDEX_KEY_TILES;
                dim3 wide((visible + span - 1) / span, grid.y);
                wmma_index_scores_kernel<<<wide, 256, 0, c->stream>>>(queries, first, count, start, heads, dim, block,
                                                                      pages, scores, stride);
            } else if (c->mma && dim % 32 == 0)
                mma_index_scores_kernel<<<grid, 256, 0, c->stream>>>(queries, first, count, start, heads, dim, block,
                                                                     pages, scores, stride);
            else
                index_scores_tiled_kernel<<<grid, 256, 0, c->stream>>>(queries, first, count, start, heads, dim,
                                                                       block, pages, scores, stride);
            LAUNCHED_FREEING(c, scores, NULL);
        } else if (visible > top) {
            dim3 grid((visible + 7) / 8, (count + INDEX_TOKENS - 1) / INDEX_TOKENS);
            index_scores_kernel<<<grid, 256, (size_t)INDEX_TOKENS * heads * dim * sizeof(float), c->stream>>>(
                queries, first, count, start, heads, dim, block, pages, scores, stride);
            LAUNCHED_FREEING(c, scores, NULL);
        }
        index_top_kernel<<<count, 256, 0, c->stream>>>(scores, stride, first, start, block, top, counts, lists);
        LAUNCHED_FREEING(c, scores, NULL);
    }
    return ertlm_gpu_free(c, scores);
}

int ertlm_gpu_delta_net(ErtlmGpu *c, int n, int key_heads, int value_heads, int key_dim, int value_dim,
                        int conv_kernel, float eps, int gate, const float *qkv, const float *z, const float *alpha,
                        const float *beta, const float *conv, const float *a, const float *dt_bias, const float *norm,
                        float *history, float *state, float *scratch, float *out) {
    return ertlm_gpu_delta_net_checkpoint(c, n, key_heads, value_heads, key_dim, value_dim, conv_kernel, eps, gate,
                                         qkv, z, alpha, beta, conv, a, dt_bias, norm, history, state, scratch, out,
                                         nullptr, nullptr);
}

int ertlm_gpu_delta_net_checkpoint(ErtlmGpu *c, int n, int key_heads, int value_heads, int key_dim, int value_dim,
                        int conv_kernel, float eps, int gate, const float *qkv, const float *z, const float *alpha,
                        const float *beta, const float *conv, const float *a, const float *dt_bias, const float *norm,
                        float *history, float *state, float *scratch, float *out,
                        float *first_history, float *first_state) {
    CHECK(gpuSetDevice(c->device));
    // Everything is checked before the first launch: a rejected call changes nothing.
    if ((first_history == nullptr) != (first_state == nullptr) || (first_state && n != 2))
        return ERTLM_GPU_ERROR_ARGUMENT;
    bool supported_key_dim =
        key_dim == 8 || key_dim == 16 || key_dim == 32 || key_dim == 64 || key_dim == 128 || key_dim == 256;
    if (n <= 0 || key_heads <= 0 || value_heads <= 0 || value_dim <= 0 || value_heads % key_heads != 0 ||
        conv_kernel < 1 || value_dim > 1024 / DELTA_PARTS || !supported_key_dim || (gate != 0 && gate != 1))
        return ERTLM_GPU_ERROR_ARGUMENT;
    // (The channels and the grids, which the kernels take as int.)
    size_t wide = (size_t)2 * key_heads * key_dim + (size_t)value_heads * value_dim;
    if (wide > INT_MAX || (size_t)n * 2 * key_heads > INT_MAX || (size_t)n * value_heads > INT_MAX)
        return ERTLM_GPU_ERROR_ARGUMENT;
    int channels = (int)wide;
    size_t total = (size_t)n * channels;
    conv_silu_kernel<<<(unsigned)((total + 255) / 256), 256, 0, c->stream>>>(qkv, history, conv, n, channels,
                                                                             conv_kernel, scratch);
    LAUNCHED();
    if (conv_kernel > 1) {
        conv_history_kernel<<<(unsigned)(((size_t)channels + 255) / 256), 256, 0, c->stream>>>(qkv, history, n, channels,
                                                                                               conv_kernel, first_history);
        LAUNCHED();
    }
    qk_norm_kernel<<<n * 2 * key_heads, block_for(key_dim), 0, c->stream>>>(scratch, channels, key_heads, key_dim);
    LAUNCHED();
    if (n >= DELTA_CHUNKED_FROM && key_dim == 128 && value_dim == 128 && c->wmma) {
        delta_chunk_wmma_kernel<128><<<value_heads, 256, 0, c->stream>>>(scratch, alpha, beta, a, dt_bias, n, channels,
                                                                         key_heads, value_heads, state, out);
        LAUNCHED();
        gated_norm_kernel<<<n * value_heads, block_for(value_dim), 0, c->stream>>>(out, z, norm, eps, value_dim, gate);
        LAUNCHED();
        return 0;
    }
    // (Where the device does not grant the chunked kernel its shared
    // memory, the kernel that takes a token at a time runs the pass.)
    if (n >= DELTA_CHUNKED_FROM && key_dim == 128 && value_dim <= DELTA_CHUNK_VALUES && c->delta_chunk) {
        const int bytes = (int)sizeof(DeltaShared<128>);
        delta_chunk_kernel<128><<<value_heads, 2 * DELTA_CHUNK_VALUES, bytes, c->stream>>>(
            scratch, alpha, beta, a, dt_bias, n, channels, key_heads, value_heads, value_dim, state, out);
        LAUNCHED();
        gated_norm_kernel<<<n * value_heads, block_for(value_dim), 0, c->stream>>>(out, z, norm, eps, value_dim, gate);
        LAUNCHED();
        return 0;
    }
    int threads = round_up_32(value_dim * DELTA_PARTS);
    size_t shared = (size_t)2 * key_dim * sizeof(float);
    switch (key_dim) {
#define RUN_DELTA(K, PAIR)                                                                                             \
    delta_rule_kernel<K / DELTA_PARTS, PAIR><<<value_heads, threads, shared, c->stream>>>(                             \
        scratch, alpha, beta, a, dt_bias, n, channels, key_heads, value_heads, value_dim, state, out, first_state)
#define DELTA(K)                                                                                                       \
    case K:                                                                                                            \
        if (first_state) { RUN_DELTA(K, true); } else { RUN_DELTA(K, false); }                                        \
        break;
        DELTA(8)
        DELTA(16)
        DELTA(32)
        DELTA(64)
        DELTA(128)
        DELTA(256)
#undef DELTA
#undef RUN_DELTA
    default: return ERTLM_GPU_ERROR_ARGUMENT;
    }
    LAUNCHED();
    gated_norm_kernel<<<n * value_heads, block_for(value_dim), 0, c->stream>>>(out, z, norm, eps, value_dim, gate);
    LAUNCHED();
    return 0;
}

} // extern "C"
