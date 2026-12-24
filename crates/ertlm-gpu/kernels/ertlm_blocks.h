// ggml block formats shared by the CUDA, HIP and Metal kernels.
#ifndef ERTLM_BLOCKS_H
#define ERTLM_BLOCKS_H

#ifdef __METAL_VERSION__
#define ERTLM_CONSTANT constant
#define ERTLM_INLINE inline
#define ERTLM_DEVICE device
#define ERTLM_THREAD thread
#define ERTLM_F16_BITS(b) float(as_type<half>(b))
#define ERTLM_F32_BITS(b) as_type<float>(b)
#else
#define ERTLM_CONSTANT __constant__
#define ERTLM_INLINE __device__ __forceinline__
#define ERTLM_DEVICE
#define ERTLM_THREAD
#define ERTLM_F16_BITS(b) __half2float(__ushort_as_half(b))
#define ERTLM_F32_BITS(b) __uint_as_float(b)
#endif

enum GGMLType {
    TYPE_F32 = 0,
    TYPE_F16 = 1,
    TYPE_Q4_0 = 2,
    TYPE_Q4_1 = 3,
    TYPE_Q5_0 = 6,
    TYPE_Q5_1 = 7,
    TYPE_Q8_0 = 8,
    TYPE_Q2_K = 10,
    TYPE_Q3_K = 11,
    TYPE_Q4_K = 12,
    TYPE_Q5_K = 13,
    TYPE_Q6_K = 14,
    TYPE_IQ4_NL = 20,
    TYPE_IQ4_XS = 23,
    TYPE_BF16 = 30,
    TYPE_MXFP4 = 39,
};

ERTLM_CONSTANT int8_t KVALUES_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

ERTLM_INLINE float load_f16(const ERTLM_DEVICE uint8_t *p) {
    unsigned short bits = (unsigned short)(p[0] | (p[1] << 8));
    return ERTLM_F16_BITS(bits);
}

ERTLM_INLINE float load_bf16(const ERTLM_DEVICE uint8_t *p) {
    uint32_t bits = ((uint32_t)p[0] | ((uint32_t)p[1] << 8)) << 16;
    return ERTLM_F32_BITS(bits);
}

ERTLM_INLINE uint32_t load_u32(const ERTLM_DEVICE uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// ggml's get_scale_min_k4.
ERTLM_INLINE void scale_min_k4(int j, const ERTLM_DEVICE uint8_t *q, ERTLM_THREAD int &scale, ERTLM_THREAD int &min) {
    if (j < 4) {
        scale = q[j] & 63;
        min = q[j + 4] & 63;
    } else {
        scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// The 6-bit scale (minus 32) of group g of a Q3_K block.
ERTLM_INLINE int q3_k_scale(const ERTLM_DEVICE uint8_t *b, int g) {
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t a0 = load_u32(b + 96), a1 = load_u32(b + 100), tmp = load_u32(b + 104);
    uint32_t word;
    switch (g / 4) {
    case 0: word = (a0 & kmask2) | ((tmp & kmask1) << 4); break;
    case 1: word = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4); break;
    case 2: word = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4); break;
    default: word = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4); break;
    }
    return (int)(int8_t)((word >> (8 * (g % 4))) & 0xFF) - 32;
}

template <int T> struct Layout;
template <> struct Layout<TYPE_F32> { enum { elements = 1, bytes = 4 }; };
template <> struct Layout<TYPE_F16> { enum { elements = 1, bytes = 2 }; };
template <> struct Layout<TYPE_BF16> { enum { elements = 1, bytes = 2 }; };
template <> struct Layout<TYPE_Q4_0> { enum { elements = 32, bytes = 18 }; };
template <> struct Layout<TYPE_Q4_1> { enum { elements = 32, bytes = 20 }; };
template <> struct Layout<TYPE_Q5_0> { enum { elements = 32, bytes = 22 }; };
template <> struct Layout<TYPE_Q5_1> { enum { elements = 32, bytes = 24 }; };
template <> struct Layout<TYPE_Q8_0> { enum { elements = 32, bytes = 34 }; };
template <> struct Layout<TYPE_IQ4_NL> { enum { elements = 32, bytes = 18 }; };
template <> struct Layout<TYPE_Q2_K> { enum { elements = 256, bytes = 84 }; };
template <> struct Layout<TYPE_Q3_K> { enum { elements = 256, bytes = 110 }; };
template <> struct Layout<TYPE_Q4_K> { enum { elements = 256, bytes = 144 }; };
template <> struct Layout<TYPE_Q5_K> { enum { elements = 256, bytes = 176 }; };
template <> struct Layout<TYPE_Q6_K> { enum { elements = 256, bytes = 210 }; };
template <> struct Layout<TYPE_IQ4_XS> { enum { elements = 256, bytes = 136 }; };

// Element e of block b.
template <int T> ERTLM_INLINE float decode(const ERTLM_DEVICE uint8_t *b, int e);

template <> ERTLM_INLINE float decode<TYPE_F32>(const ERTLM_DEVICE uint8_t *b, int) {
    return ERTLM_F32_BITS(load_u32(b));
}
template <> ERTLM_INLINE float decode<TYPE_F16>(const ERTLM_DEVICE uint8_t *b, int) { return load_f16(b); }
template <> ERTLM_INLINE float decode<TYPE_BF16>(const ERTLM_DEVICE uint8_t *b, int) { return load_bf16(b); }

template <> ERTLM_INLINE float decode<TYPE_Q4_0>(const ERTLM_DEVICE uint8_t *b, int e) {
    int q = e < 16 ? (b[2 + e] & 0xF) : (b[2 + e - 16] >> 4);
    return (float)(q - 8) * load_f16(b);
}
template <> ERTLM_INLINE float decode<TYPE_Q4_1>(const ERTLM_DEVICE uint8_t *b, int e) {
    int q = e < 16 ? (b[4 + e] & 0xF) : (b[4 + e - 16] >> 4);
    return (float)q * load_f16(b) + load_f16(b + 2);
}
template <> ERTLM_INLINE float decode<TYPE_Q5_0>(const ERTLM_DEVICE uint8_t *b, int e) {
    uint32_t qh = load_u32(b + 2);
    int q = e < 16 ? ((b[6 + e] & 0xF) | (((qh >> e) << 4) & 0x10))
                   : ((b[6 + e - 16] >> 4) | ((qh >> (e - 16 + 12)) & 0x10));
    return (float)(q - 16) * load_f16(b);
}
template <> ERTLM_INLINE float decode<TYPE_Q5_1>(const ERTLM_DEVICE uint8_t *b, int e) {
    uint32_t qh = load_u32(b + 4);
    int q = e < 16 ? ((b[8 + e] & 0xF) | (((qh >> e) << 4) & 0x10))
                   : ((b[8 + e - 16] >> 4) | ((qh >> (e - 16 + 12)) & 0x10));
    return (float)q * load_f16(b) + load_f16(b + 2);
}
template <> ERTLM_INLINE float decode<TYPE_Q8_0>(const ERTLM_DEVICE uint8_t *b, int e) {
    return (float)(int8_t)b[2 + e] * load_f16(b);
}
template <> ERTLM_INLINE float decode<TYPE_IQ4_NL>(const ERTLM_DEVICE uint8_t *b, int e) {
    int q = e < 16 ? (b[2 + e] & 0xF) : (b[2 + e - 16] >> 4);
    return load_f16(b) * (float)KVALUES_IQ4NL[q];
}
template <> ERTLM_INLINE float decode<TYPE_Q4_K>(const ERTLM_DEVICE uint8_t *b, int e) {
    int chunk = e / 64, c = e % 64, l = c % 32;
    int q = c < 32 ? (b[16 + chunk * 32 + l] & 0xF) : (b[16 + chunk * 32 + l] >> 4);
    int scale, min;
    scale_min_k4(chunk * 2 + (c >= 32), b + 4, scale, min);
    return load_f16(b) * (float)scale * (float)q - load_f16(b + 2) * (float)min;
}
template <> ERTLM_INLINE float decode<TYPE_Q5_K>(const ERTLM_DEVICE uint8_t *b, int e) {
    int chunk = e / 64, c = e % 64, l = c % 32;
    int high = c < 32 ? ((b[16 + l] >> (2 * chunk)) & 1) : ((b[16 + l] >> (2 * chunk + 1)) & 1);
    int q = (c < 32 ? (b[48 + chunk * 32 + l] & 0xF) : (b[48 + chunk * 32 + l] >> 4)) + 16 * high;
    int scale, min;
    scale_min_k4(chunk * 2 + (c >= 32), b + 4, scale, min);
    return load_f16(b) * (float)scale * (float)q - load_f16(b + 2) * (float)min;
}
template <> ERTLM_INLINE float decode<TYPE_Q6_K>(const ERTLM_DEVICE uint8_t *b, int e) {
    int n = e / 128, r = e % 128, quarter = r / 32, l = r % 32;
    const ERTLM_DEVICE uint8_t *ql = b + n * 64, *qh = b + 128 + n * 32;
    int low = quarter == 0 ? (ql[l] & 0xF) : quarter == 1 ? (ql[l + 32] & 0xF) : quarter == 2 ? (ql[l] >> 4) : (ql[l + 32] >> 4);
    int q = low | (((qh[l] >> (2 * quarter)) & 3) << 4);
    int scale = (int8_t)b[192 + n * 8 + l / 16 + 2 * quarter];
    return load_f16(b + 208) * (float)scale * (float)(q - 32);
}
template <> ERTLM_INLINE float decode<TYPE_Q3_K>(const ERTLM_DEVICE uint8_t *b, int e) {
    int n = e / 128, r = e % 128, step = r / 32, i = r % 32;
    int low = (b[32 + n * 32 + i] >> (2 * step)) & 3;
    int high = (b[i] >> (n * 4 + step)) & 1 ? 0 : 4;
    return load_f16(b + 108) * (float)q3_k_scale(b, e / 16) * (float)(low - high);
}
template <> ERTLM_INLINE float decode<TYPE_Q2_K>(const ERTLM_DEVICE uint8_t *b, int e) {
    int n = e / 128, r = e % 128, step = r / 32, i = r % 32;
    int q = (b[16 + n * 32 + i] >> (2 * step)) & 3;
    int sc = b[e / 16];
    return load_f16(b + 80) * (float)(sc & 0xF) * (float)q - load_f16(b + 82) * (float)(sc >> 4);
}
template <> ERTLM_INLINE float decode<TYPE_IQ4_XS>(const ERTLM_DEVICE uint8_t *b, int e) {
    int ib = e / 32, j = e % 32;
    uint16_t scales_h = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
    int low = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF;
    int high = ((scales_h >> (2 * ib)) & 3) << 4;
    int q = j < 16 ? (b[8 + ib * 16 + j] & 0xF) : (b[8 + ib * 16 + j - 16] >> 4);
    return load_f16(b) * (float)((low | high) - 32) * (float)KVALUES_IQ4NL[q];
}

template <> struct Layout<TYPE_MXFP4> { enum { elements = 32, bytes = 17 }; };

ERTLM_CONSTANT int8_t KVALUES_MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

template <> ERTLM_INLINE float decode<TYPE_MXFP4>(const ERTLM_DEVICE uint8_t *b, int e) {
    uint32_t exp = b[0];
    uint32_t bits = exp < 2 ? 0x00200000u << exp : (exp - 1) << 23;
    int q = (b[1 + (e & 15)] >> ((e / 16) * 4)) & 15;
    return ERTLM_F32_BITS(bits) * float(KVALUES_MXFP4[q]);
}

#undef ERTLM_CONSTANT
#undef ERTLM_INLINE
#undef ERTLM_DEVICE
#undef ERTLM_THREAD
#undef ERTLM_F16_BITS
#undef ERTLM_F32_BITS

#endif
