#include "hip/hip_runtime.h"
// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta

#include "basalt/kernels/pdl.hpp"

#include "wmma.cuh"

#include <type_traits>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const hipError_t e = hipGetLastError(); e != hipSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + hipGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffffffffffULL, v, o);
    return v;
}

// The smallest power of two at least amax / 448 (0 for 0): the release's FP8 row scale.
__device__ __forceinline__ float pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __hip_cvt_float_to_fp8(x, __HIP_SATFINITE, __HIP_E4M3);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
#if defined(M5_WMMA_RDNA3)
    return __uint_as_float((c & 0x80u) << 24 | (c & 0x7fu) << 20) * 0x1p120f;   // RDNA3 has no conversion of its own
#else
    __hip_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
#endif
}

// A warp's 128 values (4 a lane, lane + 32 i) as E4M3 under a power-of-two scale; returns the scale.
__device__ float fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__device__ float int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = warp_max(a) / 127.0f;
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * inv)));
    return s;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    bk::pdl_wait();
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // round to nearest even
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale, uint8_t* __restrict__ idx,
                                   int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
        uint8_t* row = idx + (size_t) pos[r] * cs;
        const float sc = fp8_group(v, row, lane);
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = sc;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

// m16n8k32 e4m3 x e4m3 -> f32 on the block-scaled MMA with both scales 2^0: the products exact, the sums the tensor core's.
__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(BASALT_ROCM)
    // ROCm: the block-scale m16n8k32 product in software. Lane (g = lane / 4, t = lane % 4) holds A rows g and
    // g + 8 at k = 4t..4t+3 (a[0], a[1]) and k = 16 + 4t..16 + 4t+3 (a[2], a[3]), and B column g at the same k in
    // b0/b1; this lane's outputs are columns 2t and 2t + 1, whose B elements sit in lanes 8t + s and 8t + 4 + s, fetched
    // by shuffle with the other three lanes' k of the same rows and columns. Scales are 2^0, so the products are the exact E4M3 values' products.
    const int t = (int) (threadIdx.x & 3);
    const int g = (int) ((threadIdx.x & 31) >> 2);
#pragma unroll
    for (int s = 0; s < 4; ++s) {   // the lanes that hold the other k of this lane's rows and columns
    const uint32_t w0 = __shfl_sync(0xffffffffffffffffULL, a[0], 4 * g + s), w1 = __shfl_sync(0xffffffffffffffffULL, a[1], 4 * g + s);
    const uint32_t w2 = __shfl_sync(0xffffffffffffffffULL, a[2], 4 * g + s), w3 = __shfl_sync(0xffffffffffffffffULL, a[3], 4 * g + s);
    const uint32_t b00 = __shfl_sync(0xffffffffffffffffULL, b0, 8 * t + s);
    const uint32_t b01 = __shfl_sync(0xffffffffffffffffULL, b0, 8 * t + 4 + s);
    const uint32_t b10 = __shfl_sync(0xffffffffffffffffULL, b1, 8 * t + s);
    const uint32_t b11 = __shfl_sync(0xffffffffffffffffULL, b1, 8 * t + 4 + s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a0 = from_e4m3((uint8_t) (w0 >> (8 * i)));
        const float a1 = from_e4m3((uint8_t) (w1 >> (8 * i)));
        const float a2 = from_e4m3((uint8_t) (w2 >> (8 * i)));
        const float a3 = from_e4m3((uint8_t) (w3 >> (8 * i)));
        const float x00 = from_e4m3((uint8_t) (b00 >> (8 * i)));
        const float x01 = from_e4m3((uint8_t) (b01 >> (8 * i)));
        const float x10 = from_e4m3((uint8_t) (b10 >> (8 * i)));
        const float x11 = from_e4m3((uint8_t) (b11 >> (8 * i)));
        c[0] = fmaf(a0, x00, fmaf(a2, x10, c[0]));
        c[1] = fmaf(a0, x01, fmaf(a2, x11, c[1]));
        c[2] = fmaf(a1, x00, fmaf(a3, x10, c[2]));
        c[3] = fmaf(a1, x01, fmaf(a3, x11, c[3]));
    }
    }
#else
    constexpr unsigned short z = 0;
    (void) z;
    ::volta::unported(__FILE__, __LINE__);  /* basalt-volta: hand port: mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m1 */
#endif
}

// grid (key tiles, row groups): kScoreRows rows (kIdxHeads A rows each, row-major (row, head)) against kScoreKeys keys,
// a warp kScoreRows / kScoreWarps rows. Every (row, head, key) dot is one row of A against one column of B over the same
// four k steps, so a row's scores do not depend on the rows beside it.
constexpr int kIdxHeads = 4;
#if defined(BASALT_GFX11)
constexpr int kScoreKeys = 64, kScoreWarps = 8,   // the codes widened to FP16 in shared memory: twice the bytes
#else
constexpr int kScoreKeys = 128, kScoreWarps = 8,
#endif
              kScoreRows = kScoreWarps * 16 / kIdxHeads;
constexpr int kScoreLd = kIdxDim + 16;   // smem bytes a row: 36 words, so a fragment's 32 loads hit 32 banks
__global__ void __launch_bounds__(kScoreWarps * 32) idx_scores_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                                                      const uint8_t* __restrict__ idx, int64_t cs,
                                                                      float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    const int r0 = blockIdx.y * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kScoreKeys;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;   // the most keys a scored row of the group has
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
#if defined(M5_WMMA_RDNA3)
    // An E4M3 code's bits are an FP16's of the value by 2^-8, zero and the subnormals too. Chunk c (8 values) of a row lies with the
    // same chunk of its 15 neighbours, each chunk's rows turned by 4 more, so that no two lanes of a read or a write share a bank.
    constexpr int kChunks = kIdxDim / 8;
    __shared__ __align__(16) uint4 sa[kChunks * kScoreRows * kIdxHeads];
    __shared__ __align__(16) uint4 sb[kChunks * kScoreKeys];
    __shared__ float sks[kScoreKeys];
    const auto place = [](int c, int r, int n) { return c * n + (r & ~15) + ((r + 4 * c) & 15); };
    const auto half2_of = [](uint32_t w) {
        const uint32_t t = (w & 0xffu) | (w & 0xff00u) << 8;
        return (t & 0x00800080u) << 8 | (t & 0x007f007fu) << 7;
    };
    __syncthreads();
    if (key0 >= s_n) return;
    for (int i = threadIdx.x; i < kScoreRows * kIdxHeads * kChunks; i += kScoreWarps * 32) {
        const int ar = i / kChunks, c = i % kChunks;
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + ar / kIdxHeads < rows) {
            const float* p = qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 8 * c;
            const float4 u = *reinterpret_cast<const float4*>(p), v = *reinterpret_cast<const float4*>(p + 4);
            const auto two = [&](float x, float y) { return half2_of((uint32_t) to_e4m3(x) | (uint32_t) to_e4m3(y) << 8); };
            w = make_uint4(two(u.x, u.y), two(u.z, u.w), two(v.x, v.y), two(v.z, v.w));
        }
        sa[place(c, ar, kScoreRows * kIdxHeads)] = w;
    }
    for (int i = threadIdx.x; i < kScoreKeys * kChunks; i += kScoreWarps * 32) {
        const int kk = i / kChunks, c = i % kChunks;
        uint2 w = make_uint2(0u, 0u);
        if (key0 + kk < s_n) w = *reinterpret_cast<const uint2*>(idx + (size_t) (key0 + kk) * cs + 8 * c);
        sb[place(c, kk, kScoreKeys)] = make_uint4(half2_of(w.x), half2_of(w.x >> 16), half2_of(w.y), half2_of(w.y >> 16));
    }
    if (threadIdx.x < kScoreKeys)
        sks[threadIdx.x] = key0 + threadIdx.x < s_n ? *reinterpret_cast<const float*>(idx + (size_t) (key0 + threadIdx.x) * cs + kIdxDim) : 0.f;
    __syncthreads();
#else
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kScoreKeys][kScoreLd];
    __shared__ float sks[kScoreKeys];
    __syncthreads();
    if (key0 >= s_n) return;
    for (int i = threadIdx.x; i < kScoreRows * kIdxHeads * kIdxDim / 4; i += kScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    for (int i = threadIdx.x; i < kScoreKeys * (kIdxDim / 4 + 1); i += kScoreWarps * 32) {
        const int kk = i / (kIdxDim / 4 + 1), c = i % (kIdxDim / 4 + 1);
        const int64_t key = key0 + kk;
        const uint32_t w = key < s_n ? *reinterpret_cast<const uint32_t*>(idx + (size_t) key * cs + 4 * c) : 0u;
        if (c < kIdxDim / 4) *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = w;
        else sks[kk] = __uint_as_float(w);
    }
    __syncthreads();
#endif
#if defined(M5_WMMA)
    // The E4M3 products on the WMMA units (RDNA3: as FP16, laid out above), 16 A rows (four query rows' heads) x 16 keys a tile. Lane l holds row
    // (key) l & 15's bytes 8 (l >> 4) .. + 7 of each 16, and gets key l & 15's sums with A rows 8 (l >> 4) .. + 7.
    if (r0 + warp * (16 / kIdxHeads) >= rows) return;
    using v8f_t = float __attribute__((ext_vector_type(8)));
    using v2i_t = int __attribute__((vector_size(8)));
    const int id16 = lane & 15, hi = lane >> 4;
    v8f_t sum[kScoreKeys / 16];
#pragma unroll
    for (int j = 0; j < kScoreKeys / 16; ++j) sum[j] = v8f_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(M5_WMMA_RDNA3)
    const auto row = [&](const uint4* p, int c, int r, int n) {
        struct P { uint4 a, b; } v = {p[place(c, r, n)], p[place(c + 1, r, n)]};
        return __builtin_bit_cast(WmH16, v);
    };
#pragma unroll
    for (int k16 = 0; k16 < kIdxDim / 16; ++k16) {
        asm volatile("" ::: "memory");
        const WmH16 af = row(sa, 2 * k16, warp * 16 + (lane >> 1), kScoreRows * kIdxHeads);   // wmma.cuh: A's row r in lane 2 r, or 2 r + 1 from row 8
#pragma unroll
        for (int j = 0; j < kScoreKeys / 16; ++j) sum[j] = wm_mul(af, row(sb, 2 * k16, j * 16 + id16, kScoreKeys), sum[j]);
    }
#else
#pragma unroll
    for (int k16 = 0; k16 < kIdxDim / 16; ++k16) {
        const v2i_t af = *reinterpret_cast<const v2i_t*>(&sa[warp * 16 + id16][k16 * 16 + hi * 8]);
#pragma unroll
        for (int j = 0; j < kScoreKeys / 16; ++j)
            sum[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                af, *reinterpret_cast<const v2i_t*>(&sb[j * 16 + id16][k16 * 16 + hi * 8]), sum[j]);
    }
#endif
#if defined(M5_WMMA_RDNA3)
#pragma unroll
    for (int j = 0; j < kScoreKeys / 16; ++j) sum[j] *= 65536.f;
#endif
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + warp * (16 / kIdxHeads) + 2 * hi + half;
        if (r >= rows || (int64_t) pos[r] + 1 <= top_k) continue;
        const int64_t n = (int64_t) pos[r] + 1;
        const float* qr = qw + (size_t) r * kIdxHeads;
        const float w0 = qr[0], w1 = qr[1], w2 = qr[2], w3 = qr[3];
#pragma unroll
        for (int j = 0; j < kScoreKeys / 16; ++j) {
            const int kk = j * 16 + id16;
            const float v = (w0 * fmaxf(sum[j][4 * half], 0.0f) + w1 * fmaxf(sum[j][4 * half + 1], 0.0f)) +
                            (w2 * fmaxf(sum[j][4 * half + 2], 0.0f) + w3 * fmaxf(sum[j][4 * half + 3], 0.0f));
            if (key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
        }
    }
#else
    const int g = lane >> 2, t = lane & 3;
    float acc[kScoreKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    // A row g of the warp's tile is (row warp * 4 + g / 4, head g % 4), row g + 8 the row two further on: the heads of a
    // row are the lanes 4 apart, summed by two shuffles.
    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + warp * (16 / kIdxHeads) + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
                v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
                const int kk = j * 8 + 2 * t + e;
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
#endif
}

__device__ __forceinline__ uint32_t order_key(float f);

// idx_scores_kernel for a prompt chunk's rows on RDNA3, the same products in the same order: a wave keeps its four rows' codes (16 A
// rows) in registers while the block goes through its span of the keys, a stage of kSpanKeys at a time in two buffers, one barrier a
// stage. Grid (span, group of kSpanRows rows).
constexpr int kSpanKeys = 64, kSpanWaves = 16, kSpanRows = kSpanWaves * 16 / kIdxHeads;
// What a span's scores become: all of them stored; a sample's, every n-th key's, stored side by side (span: of the sample's `ld` keys);
// or only those over the row's bar, listed (idx_short_list).
enum class SpanEnd { All, Sample, List };
constexpr int kCandidates = 5120;
struct ShortList {
    float* bar;        // [rows]
    uint32_t* count;   // [rows]
    uint32_t* runs;    // [rows][runs_ld]: of a row's kSpanKeys keys those listed, where << 8 | how many
    uint2* keys;       // [rows][kCandidates]: score, position
    int runs_ld;
};
template <SpanEnd END>
__global__ void __launch_bounds__(kSpanWaves * 32) idx_scores_span_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                          const int32_t* __restrict__ pos, int rows, int top_k,
                                                                          const uint8_t* __restrict__ idx, int64_t cs, int span,
                                                                          float* __restrict__ scores, int64_t ld, const ShortList list) {
#if defined(M5_WMMA_RDNA3)
    constexpr int kChunks = kIdxDim / 8, kTiles = kSpanKeys / 16;
    __shared__ __align__(16) uint4 sb[2][kChunks * kSpanKeys];
    __shared__ float sks[2][kSpanKeys];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, id16 = lane & 15, hi = lane >> 4;
    const int r0 = blockIdx.y * kSpanRows, mine = r0 + wave * (16 / kIdxHeads);
    const auto place = [](int c, int r, int n) { return c * n + (r & ~15) + ((r + 4 * c) & 15); };   // as idx_scores_kernel's
    const auto half2_of = [](uint32_t w) {
        const uint32_t t = (w & 0xffu) | (w & 0xff00u) << 8;
        return (t & 0x00800080u) << 8 | (t & 0x007f007fu) << 7;
    };
    const auto fence = [] { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); };   // shared memory only
    const auto keys_of = [&](int r) { const int n = r < rows ? pos[r] + 1 : 0; return n > top_k ? n : 0; };
    int end = 0;   // the most keys a scored row of the group has
#pragma unroll
    for (int i = 0; i < kSpanRows / 32; ++i) end = max(end, keys_of(r0 + lane + 32 * i));
#pragma unroll
    for (int o = 16; o; o >>= 1) end = max(end, __shfl_xor_sync(0xffffffffffffffffULL, end, o));
    int jump = 1;
    if constexpr (END == SpanEnd::Sample) {
        int least = end;   // keys that every row has
#pragma unroll
        for (int i = 0; i < kSpanRows / 32; ++i) least = min(least, r0 + lane + 32 * i < rows ? pos[r0 + lane + 32 * i] + 1 : end);
#pragma unroll
        for (int o = 16; o; o >>= 1) least = min(least, __shfl_xor_sync(0xffffffffffffffffULL, least, o));
        jump = __builtin_amdgcn_readfirstlane(max(least / (int) ld, 1));
        end = end > 0 ? (int) ld : 0;
    }
    const int first = blockIdx.x * span, last = end - 1;
    end = min(end, first + span);
    if (first >= end) return;
    const bool live = mine < rows;
    // the wave's codes (wmma.cuh: A's row r in lane 2 r, or 2 r + 1 from row 8), and the rows the lane's half has: n keys, weights
    WmH16 af[kIdxDim / 16];
    int n[2][2];
    float wt[2][4];
    {
        const int ar = mine * kIdxHeads + (lane >> 1);
        const bool there = ar < rows * kIdxHeads;
#pragma unroll
        for (int k = 0; k < kIdxDim / 16; ++k) {
            uint32_t v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 f = there ? *reinterpret_cast<const float4*>(qf + (size_t) ar * kIdxDim + 16 * k + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
                v[2 * i] = half2_of((uint32_t) to_e4m3(f.x) | (uint32_t) to_e4m3(f.y) << 8);
                v[2 * i + 1] = half2_of((uint32_t) to_e4m3(f.z) | (uint32_t) to_e4m3(f.w) << 8);
            }
            af[k] = __builtin_bit_cast(WmH16, v);
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int u = 0; u < 2; ++u) n[b][u] = keys_of(mine + 2 * u + b);
            const int r = mine + 2 * hi + b;
#pragma unroll
            for (int h = 0; h < 4; ++h) wt[b][h] = r < rows ? qw[(size_t) r * kIdxHeads + h] * 65536.f : 0.f;   // the codes' scales
        }
    }
    float bar[2] = {0.f, 0.f};   // the rows the lane's half has
    if constexpr (END == SpanEnd::List)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            if (mine + 2 * hi + b < rows) bar[b] = list.bar[mine + 2 * hi + b];
    uint4 kv;
    float ks = 0.f;
    const auto key_at = [&](int k) {   // a sample's keys at uneven distances: text has periods
        k = min(k, last);
        if constexpr (END == SpanEnd::Sample) return k * jump + (int) (((uint32_t) k * 2654435769u >> 16) % (uint32_t) jump);
        return k;
    };
    const auto load = [&](int k0) {
        kv = *reinterpret_cast<const uint4*>(idx + (size_t) key_at(k0 + (tid >> 3)) * cs + 16 * (tid & 7));
        if (tid < kSpanKeys) ks = *reinterpret_cast<const float*>(idx + (size_t) key_at(k0 + tid) * cs + kIdxDim);
    };
    const auto put = [&](int buf) {
        const int c = 2 * (tid & 7), k = tid >> 3;
        sb[buf][place(c, k, kSpanKeys)] = make_uint4(half2_of(kv.x), half2_of(kv.x >> 16), half2_of(kv.y), half2_of(kv.y >> 16));
        sb[buf][place(c + 1, k, kSpanKeys)] = make_uint4(half2_of(kv.z), half2_of(kv.z >> 16), half2_of(kv.w), half2_of(kv.w >> 16));
        if (tid < kSpanKeys) sks[buf][tid] = ks;
    };
    load(first);
    put(0);
    fence();
    int buf = 0;
    for (int k0 = first; k0 < end; k0 += kSpanKeys, buf ^= 1) {
        load(k0 + kSpanKeys);
        if (live) {
            WmF8 sum[kTiles];
#pragma unroll
            for (int j = 0; j < kTiles; ++j) sum[j] = WmF8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < kIdxDim / 16; ++k) {
#pragma unroll
                for (int j0 = 0; j0 < kTiles; j0 += 2) {
                    struct P { uint4 a, b; } b[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        b[j] = {sb[buf][place(2 * k, (j0 + j) * 16 + id16, kSpanKeys)], sb[buf][place(2 * k + 1, (j0 + j) * 16 + id16, kSpanKeys)]};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        sum[j0 + j] = wm_mul(af[k], __builtin_bit_cast(WmH16, b[j]), sum[j0 + j]);
                        asm volatile("" : "+v"(sum[j0 + j]));   // in place
                    }
                }
            }
            float v[kTiles][2];
#pragma unroll
            for (int j = 0; j < kTiles; ++j) {
                const float sc = sks[buf][j * 16 + id16];
#pragma unroll
                for (int b = 0; b < 2; ++b)
                    v[j][b] = ((wt[b][0] * fmaxf(sum[j][4 * b], 0.0f) + wt[b][1] * fmaxf(sum[j][4 * b + 1], 0.0f)) +
                               (wt[b][2] * fmaxf(sum[j][4 * b + 2], 0.0f) + wt[b][3] * fmaxf(sum[j][4 * b + 3], 0.0f))) * sc;
            }
            if constexpr (END == SpanEnd::List) {
                // the keys over the bars: a half-wave's 16 of a tile for each of its two rows
                unsigned over[kTiles][2];
                int got[4] = {0, 0, 0, 0};
#pragma unroll
                for (int j = 0; j < kTiles; ++j)
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        over[j][b] = __ballot_sync(0xffffffffu, v[j][b] >= bar[b] && k0 + 16 * j + id16 < n[b][hi]);
                        got[b] += __popc(over[j][b] & 0xffffu), got[2 + b] += __popc(over[j][b] >> 16);
                    }
                // lane r < 4 takes row r's places
                const int c = lane == 0 ? got[0] : lane == 1 ? got[1] : lane == 2 ? got[2] : lane == 3 ? got[3] : 0;
                uint32_t at = 0;
                if (c) at = atomicAdd(&list.count[mine + lane], (uint32_t) c);
                if (lane < 4 && mine + lane < rows) list.runs[(size_t) (mine + lane) * list.runs_ld + k0 / kSpanKeys] = at << 8 | (uint32_t) c;
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint32_t a0 = __shfl_sync(0xffffffffffffffffULL, at, b), a1 = __shfl_sync(0xffffffffffffffffULL, at, 2 + b);
                    uint32_t to = hi ? a1 : a0;
#pragma unroll
                    for (int j = 0; j < kTiles; ++j) {
                        const unsigned m = hi ? over[j][b] >> 16 : over[j][b] & 0xffffu;
                        const uint32_t k = to + __popc(m & ((1u << id16) - 1u));
                        if ((m >> id16 & 1u) && k < (uint32_t) kCandidates)
                            list.keys[(size_t) (mine + 2 * hi + b) * kCandidates + k] = make_uint2(order_key(v[j][b]), (uint32_t) (k0 + 16 * j + id16));
                        to += __popc(m);
                    }
                }
            } else {
                // whole lines: the lanes' halves trade tiles, so that a store has 32 keys of one row
#pragma unroll
                for (int j = 0; j < kTiles; j += 2)
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const uint32_t give = __float_as_uint(hi ? v[j][b] : v[j + 1][b]);
                        const float got = __uint_as_float(__builtin_amdgcn_permlanex16(give, give, 0x76543210u, 0xfedcba98u, false, false));
                        const int k = k0 + 16 * j + lane;
                        if constexpr (END == SpanEnd::Sample) {
                            if (mine + b < rows) scores[(size_t) (mine + b) * ld + k] = hi ? got : v[j][b];
                            if (mine + 2 + b < rows) scores[(size_t) (mine + 2 + b) * ld + k] = hi ? v[j + 1][b] : got;
                            continue;
                        }
                        if (k < n[b][0]) scores[(size_t) (mine + b) * ld + k] = hi ? got : v[j][b];
                        if (k < n[b][1]) scores[(size_t) (mine + 2 + b) * ld + k] = hi ? v[j + 1][b] : got;
                    }
            }
        }
        put(buf ^ 1);
        fence();
    }
#endif
}

// An orderable key of a score: a larger score, a larger key.
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The top_k keys of a row: the threshold by a radix select (8 bits a pass), then the keys above it and the first ties in
// position order. A short row is one block's work. A long row among few is split in two stages so that more blocks work
// on it: each block takes the top_k of its chunk of the row, and one block takes the top_k of those candidates. A key
// among the row's top_k is among the top_k of its own chunk, and the candidates stay in position order, so both ways give
// the same keys in the same order.
constexpr int kTopThreads = 1024;
constexpr int kTopChunkKeys = 32768;   // the keys of a chunk, at least
constexpr int kTopMaxChunks = 64;

struct TopShared {
    uint32_t hist[256];
    uint32_t prefix, want;
    int warp_cnt[kTopThreads / 32];
    int wt[kTopThreads / 32];
    int base;
};

// The `take` elements of the n that rank first (a larger key first, the lower index on a tie): out(rank, i) for each, ranks
// in index order. elem(i, key) gives an element's key, or false for a hole.
#if defined(BASALT_ROCM)
// A wave's search of a histogram from its bin `last` down: the first bin at which the bins so far hold `want` (bin 0 if none does), and
// what that bin still has to give. EACH bins a lane; one thread reading them in turn would take as long as the rest of a pass.
template <int EACH>
__device__ __forceinline__ void find_bin(const uint32_t* hist, int last, uint32_t want, uint32_t& bin, uint32_t& left) {
    const int lane = threadIdx.x & 31;
    uint32_t c[EACH], mine = 0;
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int d = last - EACH * lane - i;
        c[i] = d > 0 ? hist[d] : 0u;
        mine += c[i];
    }
    uint32_t upto = mine;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, upto, o);
        if (lane >= o) upto += v;
    }
    const unsigned there = __ballot_sync(0xffffffffu, upto >= want);
    uint32_t acc = upto - mine, b = 0;
    bool found = false;
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        if (!found && acc + c[i] >= want) found = true, b = (uint32_t) (last - EACH * lane - i);
        if (!found) acc += c[i];
    }
    const int src = there ? __ffs(there) - 1 : 31;
    bin = __shfl_sync(0xffffffffffffffffULL, there ? b : 0u, src);
    left = want - __shfl_sync(0xffffffffffffffffULL, acc, src);
}

// RDNA4: a wave takes a run of the keys, so the output positions need one exchange between the waves instead of several a
// 1024 keys; the bits every key shares are skipped, whose histogram pass would put all keys in one bin. Up to 16384 keys stay in
// registers after one read.
// T: the block's threads. ROUGH: no out, and sm.prefix comes back with the key's top two digits only, the rest 0.
template <int T = kTopThreads, bool ROUGH = false, class Elem, class Out>
__device__ __forceinline__ void top_select(TopShared& sm, int64_t n, uint32_t take, Elem elem, Out out) {
    constexpr int kWaves = T / 32;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int64_t per = (n + T - 1) / T * 32, lo = w * per, hi = min(lo + per, n);
    constexpr int kHeld = 16;
    const bool held = per <= 32 * kHeld;
    uint32_t key[kHeld];
    unsigned ok = 0;   // the keys of `key` that are there
    const auto load = [&](int64_t b) {
        ok = 0;
#pragma unroll
        for (int h = 0; h < kHeld; ++h) {
            const int64_t i = b + lane + 32 * h;
            if (i < hi && elem(i, key[h])) ok |= 1u << h;
        }
    };
    uint32_t all = ~0u, any = 0;
    for (int64_t b = lo; b < hi; b += 32 * kHeld) {
        load(b);
#pragma unroll
        for (int h = 0; h < kHeld; ++h)
            if (ok >> h & 1u) all &= key[h], any |= key[h];
    }
    for (int o = 16; o; o >>= 1) {
        all &= __shfl_xor_sync(0xffffffffffffffffULL, all, o);
        any |= __shfl_xor_sync(0xffffffffffffffffULL, any, o);
    }
    if (lane == 0) sm.hist[w] = all, sm.hist[kWaves + w] = any;
    __syncthreads();
    for (int j = 0; j < kWaves; ++j) all &= sm.hist[j], any |= sm.hist[kWaves + j];
    __syncthreads();
    int top = 32 - __clz(all ^ any);   // the bits below `top` differ among the keys
    uint32_t mask = top == 32 ? 0u : ~0u << top, pre = any & mask;
    uint32_t want = take;   // keys still to take at or below the prefix
    for (int pass = 0; top > 0 && !(ROUGH && pass == 2); ++pass) {
        const int bits = min(8, top), shift = top - bits;
        const uint32_t digit = (1u << bits) - 1u;
        if (threadIdx.x < 256) sm.hist[threadIdx.x] = 0;
        __syncthreads();
        for (int64_t b = lo; b < hi; b += 32 * kHeld) {
            if (!held) load(b);
#pragma unroll
            for (int h = 0; h < kHeld; ++h)
                if ((ok >> h & 1u) && (key[h] & mask) == pre) atomicAdd(&sm.hist[(key[h] >> shift) & digit], 1u);
        }
        __syncthreads();
        if (w == 0) {
            uint32_t d, left;
            find_bin<8>(sm.hist, (int) digit, want, d, left);
            if (lane == 0) sm.prefix = pre | d << shift, sm.want = left;
        }
        __syncthreads();
        pre = sm.prefix;
        want = sm.want;
        mask |= digit << shift;
        top = shift;
        __syncthreads();
    }
    if constexpr (ROUGH) {
        sm.prefix = pre;
        return;
    }
    // pre: the threshold key (left in sm.prefix); want: the ties to take (the lowest indices first)
    const uint32_t thr = pre;
    if (threadIdx.x == 0) sm.prefix = pre;
    int na = 0, nt = 0;
    for (int64_t b = lo; b < hi; b += 32 * kHeld) {
        if (!held) load(b);
#pragma unroll
        for (int h = 0; h < kHeld; ++h)
            if (ok >> h & 1u) na += key[h] > thr, nt += key[h] == thr;
    }
    for (int o = 16; o; o >>= 1) {
        na += __shfl_xor_sync(0xffffffffffffffffULL, na, o);
        nt += __shfl_xor_sync(0xffffffffffffffffULL, nt, o);
    }
    if (lane == 0) sm.warp_cnt[w] = na, sm.wt[w] = nt;
    __syncthreads();
    int ba = 0, bt = 0;   // the keys above the threshold, and the ties, before this wave's next 32
    for (int j = 0; j < w; ++j) ba += sm.warp_cnt[j], bt += sm.wt[j];
    const unsigned lt = (1u << lane) - 1u;
    for (int64_t b = lo; b < hi; b += 32 * kHeld) {
        if (!held) load(b);
#pragma unroll
        for (int h = 0; h < kHeld; ++h) {
            const bool there = ok >> h & 1u, above = there && key[h] > thr, tie = there && key[h] == thr;
            const unsigned ab = __ballot_sync(0xffffffffu, above), tb = __ballot_sync(0xffffffffu, tie);
            const int mt = bt + __popc(tb & lt);
            if (above || (tie && mt < (int) want)) out(ba + __popc(ab & lt) + min(mt, (int) want), b + lane + 32 * h);
            ba += __popc(ab);
            bt += __popc(tb);
        }
    }
    __syncthreads();
}
#else
template <class Elem, class Out>
__device__ __forceinline__ void top_select(TopShared& sm, int64_t n, uint32_t take, Elem elem, Out out) {
    uint32_t pre = 0, mask = 0;
    uint32_t want = take;   // keys still to take at or below the prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += kTopThreads) sm.hist[i] = 0;
        __syncthreads();
        for (int64_t i = threadIdx.x; i < n; i += kTopThreads) {
            uint32_t k;
            if (elem(i, k) && (k & mask) == pre) atomicAdd(&sm.hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + sm.hist[d] >= want) break;
                acc += sm.hist[d];
            }
            sm.prefix = pre | ((uint32_t) d << shift);
            sm.want = want - acc;
        }
        __syncthreads();
        pre = sm.prefix;
        want = sm.want;
        mask |= 255u << shift;
        __syncthreads();
    }
    // pre: the threshold key; want: the ties to take (the lowest indices first)
    const uint32_t thr = pre;
    if (threadIdx.x == 0) sm.base = 0;
    __syncthreads();
    int ties_taken = 0;   // block-uniform
    for (int64_t c0 = 0; c0 < n; c0 += kTopThreads) {
        const int64_t i = c0 + threadIdx.x;
        uint32_t k = 0;
        const bool valid = i < n && elem(i, k);
        const bool above = valid && k > thr, tie = valid && k == thr;
        // the ties before this one in the chunk
        const unsigned tb = __ballot_sync(0xffffffffu, tie);
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
        if (lane == 0) sm.wt[w] = __popc(tb);
        __syncthreads();
        int before_t = 0, all_t = 0;
        for (int j = 0; j < kTopThreads / 32; ++j) {
            if (j < w) before_t += sm.wt[j];
            all_t += sm.wt[j];
        }
        const unsigned lt = (1u << lane) - 1u;
        const int my_t = ties_taken + before_t + __popc(tb & lt);
        const bool keep = above || (tie && my_t < (int) want);
        const unsigned kb = __ballot_sync(0xffffffffu, keep);
        __syncthreads();
        if (lane == 0) sm.warp_cnt[w] = __popc(kb);
        __syncthreads();
        int before = 0, total = 0;
        for (int j = 0; j < kTopThreads / 32; ++j) {
            if (j < w) before += sm.warp_cnt[j];
            total += sm.warp_cnt[j];
        }
        if (keep) out(sm.base + before + __popc(kb & lt), i);
        ties_taken += all_t;
        __syncthreads();
        if (threadIdx.x == 0) sm.base += total;
        __syncthreads();
    }
}
#endif

// Block per scored row, the row whole.
__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopShared sm;
    top_select(
        sm, n, (uint32_t) top_k, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; },
        [&](int rank, int64_t i) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

#if defined(BASALT_ROCM)
// idx_topk_kernel for rows past what its threads hold, whose passes would each read the row again: a sample gives a bar that somewhat
// more than top_k keys should clear, one read of the row collects those, and top_select takes the top_k of them - the row's, as no key
// under the bar can be one. Too few or too many over the bar: the row's own passes, as before.
constexpr int kSampleBins = 1024;
__global__ void __launch_bounds__(kTopThreads) idx_topk_long_kernel(const float* __restrict__ scores, int64_t ld,
                                                                    const int32_t* __restrict__ pos, int top_k,
                                                                    int32_t* __restrict__ sel) {
    constexpr int kWaves = kTopThreads / 32, kRun = 16, kMaxRuns = 32;
    const int r = blockIdx.x, n = pos[r] + 1, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    int32_t* o = sel + (size_t) r * top_k;
    __shared__ TopShared sm;
    __shared__ uint32_t ck[kCandidates];
    __shared__ int32_t cp[kCandidates];
    __shared__ uint16_t order[kCandidates];   // the candidates' places in position order
    __shared__ int filled;
    const auto whole = [&] {
        top_select(
            sm, n, (uint32_t) top_k, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; },
            [&](int rank, int64_t i) { o[rank] = (int32_t) i; });
    };
    const int per = (n + kTopThreads - 1) / kTopThreads * 32, lo = w * per, hi = min(lo + per, n);
    const int runs = (per + 32 * kRun - 1) / (32 * kRun);
    if (runs < 2 || runs > kMaxRuns) { whole(); return; }
    // the bar: from kRun lines of 32 keys a wave, spread over its keys
    float x[kRun], most = -INFINITY, least = INFINITY;
    int seen = 0;
#pragma unroll
    for (int h = 0; h < kRun; ++h) {
        const int i = lo + per / 32 * h / kRun * 32 + lane;
        x[h] = i < hi ? s[i] : -INFINITY;
        if (i < hi) most = fmaxf(most, x[h]), least = fminf(least, x[h]), ++seen;
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        most = fmaxf(most, __shfl_xor_sync(0xffffffffffffffffULL, most, d)), least = fminf(least, __shfl_xor_sync(0xffffffffffffffffULL, least, d));
        seen += __shfl_xor_sync(0xffffffffffffffffULL, seen, d);
    }
    ck[threadIdx.x] = 0;
    if (lane == 0) sm.hist[w] = __float_as_uint(most), sm.hist[kWaves + w] = __float_as_uint(least), sm.hist[2 * kWaves + w] = seen;
    if (threadIdx.x == 0) filled = 0;
    __syncthreads();
    most = __uint_as_float(sm.hist[lane]), least = __uint_as_float(sm.hist[kWaves + lane]), seen = (int) sm.hist[2 * kWaves + lane];
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        most = fmaxf(most, __shfl_xor_sync(0xffffffffffffffffULL, most, d)), least = fminf(least, __shfl_xor_sync(0xffffffffffffffffULL, least, d));
        seen += __shfl_xor_sync(0xffffffffffffffffULL, seen, d);
    }
    const float step = (most - least) / kSampleBins, inv = step > 0.f ? 1.f / step : 0.f;
#pragma unroll
    for (int h = 0; h < kRun; ++h)
        if (x[h] >= least) atomicAdd(&ck[min((int) ((x[h] - least) * inv), kSampleBins - 1)], 1u);
    __syncthreads();
    // the highest bin edge that leaves the aim's share of the sample over it: between top_k and the room, nearer top_k
    const int aim = (int) ((int64_t) (top_k + (kCandidates - top_k) * 3 / 8) * seen / n);
    if (w == 0) {
        uint32_t edge, left;
        find_bin<kSampleBins / 32>(ck, kSampleBins - 1, (uint32_t) max(aim, 1), edge, left);
        if (lane == 0) sm.prefix = __float_as_uint(edge > 0 ? least + edge * step : -INFINITY);
    }
    __syncthreads();
    const float bar = __uint_as_float(sm.prefix);
    // one read: a run of kRun * 32 keys at a time, its keys over the bar in position order from a place of its own
    int total = 0;
    uint32_t at = 0;   // lane j: run j's place and count
    for (int b = lo, j = 0; b < hi; b += 32 * kRun, ++j) {
#pragma unroll
        for (int h = 0; h < kRun; ++h) {
            const int i = b + lane + 32 * h;
            x[h] = i < hi ? s[i] : -INFINITY;
        }
        unsigned m[kRun];
        int c = 0;
#pragma unroll
        for (int h = 0; h < kRun; ++h) m[h] = __ballot_sync(0xffffffffu, x[h] >= bar && b + lane + 32 * h < hi), c += __popc(m[h]);
        if (c == 0) continue;
        int p = 0;
        if (lane == 0) p = atomicAdd(&filled, c);
        p = __shfl_sync(0xffffffffffffffffULL, p, 0);
        if (lane == j) at = (uint32_t) min(p, 0xffff) << 16 | (uint32_t) c;
        total += c;
        if (p + c > kCandidates) continue;   // no room: `filled` tells
#pragma unroll
        for (int h = 0; h < kRun; ++h) {
            if (m[h] >> lane & 1u) {
                const int q = p + __popc(m[h] & ((1u << lane) - 1u));
                ck[q] = order_key(x[h]), cp[q] = b + lane + 32 * h;
            }
            p += __popc(m[h]);
        }
    }
    if (lane == 0) sm.warp_cnt[w] = total;
    __syncthreads();
    const int got = filled;
    if (got < top_k || got > kCandidates) { __syncthreads(); whole(); return; }
    int base = 0;
    for (int j = 0; j < w; ++j) base += sm.warp_cnt[j];
    for (int j = 0; j < runs; ++j) {
        const uint32_t v = __shfl_sync(0xffffffffffffffffULL, at, j);
        const int p = v >> 16, c = v & 0xffffu;
        for (int i = lane; i < c; i += 32) order[base + i] = (uint16_t) (p + i);
        base += c;
    }
    __syncthreads();
    top_select(
        sm, got, (uint32_t) top_k, [&](int64_t i, uint32_t& k) { k = ck[order[i]]; return true; },
        [&](int rank, int64_t i) { o[rank] = cp[order[i]]; });
}

constexpr int kListThreads = 512;
// idx_short_list's bar of a row: the sample's `aim`-th score, as that share of all the row's keys is over it.
__global__ void __launch_bounds__(kListThreads) idx_bar_kernel(const float* __restrict__ sample, int n, const int32_t* __restrict__ pos, int top_k, const ShortList list) {
    const int r = blockIdx.x, keys = pos[r] + 1;
    if (keys <= kCandidates) {   // the list has room for them all
        if (threadIdx.x == 0) list.bar[r] = -INFINITY, list.count[r] = 0;
        return;
    }
    // somewhat more than top_k keys over the bar: between top_k and the room, nearer top_k
    const int aim = max((int) ((int64_t) (top_k + (kCandidates - top_k) * 3 / 8) * n / keys), 1);
    const float* s = sample + (size_t) r * n;
    __shared__ TopShared sm;
    top_select<kListThreads, true>(
        sm, n, (uint32_t) aim, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; }, [](int, int64_t) {});
    if (threadIdx.x == 0) {
        const uint32_t k = sm.prefix;
        list.bar[r] = __uint_as_float(k & 0x80000000u ? k ^ 0x80000000u : ~k);
        list.count[r] = 0;
    }
}

// A row's top_k from its keys' own scores, those of idx_scores_span_kernel to the bit, each computed once: 64 keys a wave a step, and the
// keys over the threshold so far join the best ones in position order, cut back to top_k when the room runs out.
__device__ __forceinline__ void top_of_row(TopShared& sm, uint32_t* ck, int32_t* cp, uint16_t* order, const float* __restrict__ qf,
                                           const float* __restrict__ qw, int r, int n, int top_k, const uint8_t* __restrict__ idx, int64_t cs, int32_t* o) {
#if defined(M5_WMMA_RDNA3)
    constexpr int kWaves = kListThreads / 32, kStep = kWaves * kSpanKeys;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, id16 = lane & 15;
    const auto half2_of = [](uint32_t v) {
        const uint32_t t = (v & 0xffu) | (v & 0xff00u) << 8;
        return (t & 0x00800080u) << 8 | (t & 0x007f007fu) << 7;
    };
    WmH16 af[kIdxDim / 16];
    float wt[4];
#pragma unroll
    for (int k = 0; k < kIdxDim / 16; ++k) {
        uint32_t v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = (lane >> 1) < kIdxHeads ? *reinterpret_cast<const float4*>(qf + ((size_t) r * kIdxHeads + (lane >> 1)) * kIdxDim + 16 * k + 4 * i)
                                                     : make_float4(0.f, 0.f, 0.f, 0.f);
            v[2 * i] = half2_of((uint32_t) to_e4m3(f.x) | (uint32_t) to_e4m3(f.y) << 8);
            v[2 * i + 1] = half2_of((uint32_t) to_e4m3(f.z) | (uint32_t) to_e4m3(f.w) << 8);
        }
        af[k] = __builtin_bit_cast(WmH16, v);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) wt[h] = qw[(size_t) r * kIdxHeads + h] * 65536.f;
    int have = 0;        // block-uniform, as is the threshold
    uint32_t over = 0;   // keys at most this have top_k before them
    bool full = false;
    const auto cut = [&] {
        top_select<kListThreads>(
            sm, have, (uint32_t) top_k, [&](int64_t i, uint32_t& k) { k = ck[i]; return true; },
            [&](int rank, int64_t i) { order[rank] = (uint16_t) i; });
        over = sm.prefix, full = true;
    };
    for (int k0 = 0; k0 < n; k0 += kStep) {
        uint32_t key[kSpanKeys / 16];
        unsigned m[kSpanKeys / 16];
        int c = 0;
#pragma unroll
        for (int j = 0; j < kSpanKeys / 16; ++j) {
            const int at = k0 + w * kSpanKeys + 16 * j + id16;
            const uint8_t* kr = idx + (size_t) min(at, n - 1) * cs;
            WmF8 sum{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < kIdxDim / 16; ++k) {
                const uint4 v = *reinterpret_cast<const uint4*>(kr + 16 * k);
                struct P { uint4 a, b; } b{make_uint4(half2_of(v.x), half2_of(v.x >> 16), half2_of(v.y), half2_of(v.y >> 16)),
                                           make_uint4(half2_of(v.z), half2_of(v.z >> 16), half2_of(v.w), half2_of(v.w >> 16))};
                sum = wm_mul(af[k], __builtin_bit_cast(WmH16, b), sum);
            }
            const float sc = *reinterpret_cast<const float*>(kr + kIdxDim);
            key[j] = order_key(((wt[0] * fmaxf(sum[0], 0.0f) + wt[1] * fmaxf(sum[1], 0.0f)) + (wt[2] * fmaxf(sum[2], 0.0f) + wt[3] * fmaxf(sum[3], 0.0f))) * sc);
            m[j] = __ballot_sync(0xffffffffu, lane < 16 && at < n && (!full || key[j] > over));
            c += __popc(m[j]);
        }
        if (lane == 0) sm.warp_cnt[w] = c;
        __syncthreads();
        int to = have;
        for (int j = 0; j < kWaves; ++j) {
            const int v = sm.warp_cnt[j];
            to += j < w ? v : 0, have += v;
        }
#pragma unroll
        for (int j = 0; j < kSpanKeys / 16; ++j) {
            if (m[j] >> lane & 1u) {
                const int q = to + __popc(m[j] & ((1u << lane) - 1u));
                ck[q] = key[j], cp[q] = k0 + w * kSpanKeys + 16 * j + id16;
            }
            to += __popc(m[j]);
        }
        __syncthreads();
        if (have + kStep > kCandidates && k0 + kStep < n) {
            cut();
            uint32_t a[kCandidates / kListThreads];
            int32_t b[kCandidates / kListThreads];
#pragma unroll
            for (int j = 0; j < kCandidates / kListThreads; ++j) {
                const int i = tid + kListThreads * j;
                if (i < top_k) a[j] = ck[order[i]], b[j] = cp[order[i]];
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kCandidates / kListThreads; ++j) {
                const int i = tid + kListThreads * j;
                if (i < top_k) ck[i] = a[j], cp[i] = b[j];
            }
            have = top_k;
            __syncthreads();
        }
    }
    cut();
    for (int i = tid; i < top_k; i += kListThreads) o[i] = cp[order[i]];
#endif
}

// The top_k of a row's list, which are the row's: no key under the bar can be one. A list that came out too short or too long for its
// room: the row's keys are scored here instead.
__global__ void __launch_bounds__(kListThreads) idx_list_topk_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                    const int32_t* __restrict__ pos, int top_k,
                                                                    const uint8_t* __restrict__ idx, int64_t cs, const ShortList list,
                                                                    int32_t* __restrict__ sel) {
    constexpr int kWaves = kListThreads / 32, kMost = 8;
    const int r = blockIdx.x, n = pos[r] + 1, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (n <= top_k) return;
    int32_t* o = sel + (size_t) r * top_k;
    __shared__ TopShared sm;
    __shared__ uint32_t ck[kCandidates];
    __shared__ int32_t cp[kCandidates];
    __shared__ uint16_t order[kCandidates];   // the list's places in position order
    const int got = (int) list.count[r], runs = (n + kSpanKeys - 1) / kSpanKeys, per = (runs + kListThreads - 1) / kListThreads;
    if (got < top_k || got > kCandidates || per > kMost) {
        top_of_row(sm, ck, cp, order, qf, qw, r, n, top_k, idx, cs, o);
        return;
    }
    const uint2* keys = list.keys + (size_t) r * kCandidates;
#pragma unroll
    for (int j = 0; j < kCandidates / kListThreads; ++j) {
        const int i = tid + kListThreads * j;
        if (i < got) {
            const uint2 v = keys[i];
            ck[i] = v.x, cp[i] = (int32_t) v.y;
        }
    }
    // a thread has `per` runs in a row: where its first goes is what the runs before it hold
    uint32_t run[kMost];
    int mine = 0;
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int i = tid * per + j;
        run[j] = j < per && i < runs ? list.runs[(size_t) r * list.runs_ld + i] : 0u;
        mine += run[j] & 0xffu;
    }
    int upto = mine;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int v = __shfl_up_sync(0xffffffffu, upto, d);
        if (lane >= d) upto += v;
    }
    if (lane == 31) sm.warp_cnt[w] = upto;
    __syncthreads();
    int base = upto - mine;
    for (int j = 0; j < w; ++j) base += sm.warp_cnt[j];
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int from = run[j] >> 8, c = run[j] & 0xffu;
        for (int i = 0; i < c; ++i) order[base + i] = (uint16_t) (from + i);
        base += c;
    }
    __syncthreads();
    top_select<kListThreads>(
        sm, got, (uint32_t) top_k, [&](int64_t i, uint32_t& k) { k = ck[order[i]]; return true; },
        [&](int rank, int64_t i) { o[rank] = cp[order[i]]; });
}
#endif

// Grid (chunk, row): the top of the chunk's keys, as (key, position) in position order, and how many there are.
__global__ void __launch_bounds__(kTopThreads) idx_topk_chunk_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, uint64_t* __restrict__ cand,
                                                                     int* __restrict__ count) {
    bk::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * chunk;
    if (n <= top_k || c0 >= n) return;
    const int64_t m = min((int64_t) chunk, n - c0);
    const uint32_t take = (uint32_t) min((int64_t) top_k, m);
    const float* s = scores + (size_t) r * ld + c0;
    uint64_t* o = cand + ((size_t) r * chunks + c) * top_k;
    if (threadIdx.x == 0) count[(size_t) r * chunks + c] = (int) take;
    __shared__ TopShared sm;
    top_select(
        sm, m, take, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; },
        [&](int rank, int64_t i) { o[rank] = ((uint64_t) order_key(s[i]) << 32) | (uint32_t) (c0 + i); });
}

// Block per scored row: the top_k of the chunks' candidates.
__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, const uint64_t* __restrict__ cand,
                                                                     const int* __restrict__ count,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const uint64_t* cr = cand + (size_t) r * chunks * top_k;
    const int* nr = count + (size_t) r * chunks;
    __shared__ TopShared sm;
    top_select(
        sm, (int64_t) used * top_k, (uint32_t) top_k,
        [&](int64_t i, uint32_t& k) {
            const int c = (int) (i / top_k), j = (int) (i - (int64_t) c * top_k);
            if (j >= nr[c]) return false;
            k = (uint32_t) (cr[i] >> 32);
            return true;
        },
        [&](int rank, int64_t i) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

// grid (chunk, row): the chunk's kAttnChunk keys of the row in tiles of kAttnKeys on the BF16 tensor cores, online
// softmax per head; the chunk's max, sum and unnormalised output per head into the scratch. A row's chunks depend on
// its own query and keys alone, so a row computes the same bits in any window.
constexpr int kAttnThreads = 256;
constexpr int kAttnKeys = 32;
constexpr int kAttnChunk = 64;
constexpr int kAttnSlice = 128;           // rows a scratch holds
constexpr int kKvLd = kSdsaHeadDim + 8;   // bf16 a staged row: 528 B, so ldmatrix's 8 rows hit 32 banks
constexpr int kPLd = kAttnKeys + 8;

struct Part {
    float m, l;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __hip_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    ::volta::ldmatrix_x2<false>((r0), (r1), (smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    ::volta::ldmatrix_x2<true>((r0), (r1), (smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    ::volta::ldmatrix_x4<false>((r[0]), (r[1]), (r[2]), (r[3]), (smem_u32(p)));
}
// m16n8k16 bf16 x bf16 -> f32
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    ::volta::mma_16816_f32<true>((c[0]), (c[1]), (c[2]), (c[3]), (uint32_t) (a[0]), (uint32_t) (a[1]), (uint32_t) (a[2]), (uint32_t) (a[3]), (uint32_t) (b0), (uint32_t) (b1), (c[0]), (c[1]), (c[2]), (c[3]));
}
// Four elements of a cache row from element i (a multiple of 4) as BF16, exact: codes widen, BF16 rows copy.
__device__ __forceinline__ uint2 kv_bf16x4(const uint8_t* row, int part, int i, KvFmt f) {
    if (f == KvFmt::Bf16) return *reinterpret_cast<const uint2*>(row + 2 * ((size_t) part * kSdsaHeadDim + i));
    const uint32_t c4 = *reinterpret_cast<const uint32_t*>(row + part * kSdsaHeadDim + i);
    float x[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t c = (uint8_t) (c4 >> (8 * b));
        x[b] = f == KvFmt::Fp8 ? from_e4m3(c) : (float) (int8_t) c;
    }
    return make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

struct AttnSmem {
    __hip_bfloat16 k[kAttnKeys][kKvLd];   // the tile's key codes, BF16
    __hip_bfloat16 v[kAttnKeys][kKvLd];   // its value codes
    __hip_bfloat16 p[2][kSdsaMaxHeads][kPLd];   // per value group: probability x value scale
    float s[2][kSdsaMaxHeads][kAttnKeys];      // per key group: the scaled partial dots
    float ks[2][kAttnKeys], vs[2][kAttnKeys];   // per group: key, value scales
    float m[kSdsaMaxHeads], l[kSdsaMaxHeads], alpha[kSdsaMaxHeads];
};

// Warps 0-3 take dims 0-127 (scale group 0), 4-7 dims 128-255: in the dots a warp the keys 8 (w % 4) .. +8 over its
// group's dims; in the output a warp its group's dims 32 (w % 4) .. +32.
__global__ void __launch_bounds__(kAttnThreads) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                              const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                                                              int heads, int top_k, float scale,
                                                              const uint8_t* __restrict__ cache0,
                                                              const uint8_t* const* __restrict__ row_cache, int64_t cs, int fmt,
                                                              int chunks, Part* __restrict__ parts, float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const int r = r0 + blockIdx.y, c = blockIdx.x, rs = blockIdx.y;
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r] : cache0;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int64_t k0 = (int64_t) c * kAttnChunk;
    if (k0 >= nk) return;
    const int64_t k1 = min(nk, k0 + kAttnChunk);
    const KvFmt f = (KvFmt) fmt;
    const size_t rb = (size_t) cs;
    __shared__ __align__(16) AttnSmem sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    // the warp's query fragments over its group's dims, BF16, in registers for the chunk
    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (threadIdx.x < kSdsaMaxHeads) {
        sm.m[threadIdx.x] = -INFINITY;
        sm.l[threadIdx.x] = 0.f;
    }
    float o[4][4] = {};
    for (int64_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        const int nt = (int) min((int64_t) kAttnKeys, k1 - t0);
        // stage: a thread 4 elements of a key or value row at a time, the lanes along a row
        for (int i = threadIdx.x; i < kAttnKeys * 2 * (kSdsaHeadDim / 4); i += kAttnThreads) {
            const int kk = i / (2 * (kSdsaHeadDim / 4)), part = (i / (kSdsaHeadDim / 4)) & 1, e = 4 * (i % (kSdsaHeadDim / 4));
            uint2 w = make_uint2(0u, 0u);
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                w = kv_bf16x4(cache + (size_t) key * rb, part, e, f);
            }
            *reinterpret_cast<uint2*>(part ? &sm.v[kk][e] : &sm.k[kk][e]) = w;
        }
        if (threadIdx.x < kAttnKeys * 4) {
            const int kk = threadIdx.x >> 2, j = threadIdx.x & 3;   // j: key group 0, 1, value group 0, 1
            float sc = 0.f;
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                sc = f == KvFmt::Bf16 ? 1.f : reinterpret_cast<const float*>(cache + (size_t) key * rb + 2 * kSdsaHeadDim)[j];
            }
            (j < 2 ? sm.ks[j] : sm.vs[j - 2])[kk] = sc;
        }
        __syncthreads();
        // the dots: (16 heads) x (8 keys) over the group's 128 dims, scaled by the keys' group scales
        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.k[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();
        // softmax: a head per 16 lanes, 2 keys a lane
        {
            const int h = threadIdx.x >> 4, kp = (threadIdx.x & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = h < heads && kp + e < nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                ps += pv;
                sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffffffffffULL, ps, o2);
            __syncwarp();
            if ((threadIdx.x & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        __syncthreads();
        // the outputs: (16 heads) x (the warp's 32 dims) += P' x V over the tile's keys
        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.v[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < heads) *reinterpret_cast<float2*>(outs + (pi + g) * kSdsaHeadDim + d) = make_float2(o[j][0], o[j][1]);
        if (g + 8 < heads) *reinterpret_cast<float2*>(outs + (pi + g + 8) * kSdsaHeadDim + d) = make_float2(o[j][2], o[j][3]);
    }
    if (threadIdx.x < heads) parts[pi + threadIdx.x] = {sm.m[threadIdx.x], sm.l[threadIdx.x]};
}

// A cache row's four elements from element i as they lie (codes, or BF16 pairs), and as BF16 (exact): the prompt
// kernel's loads ahead of their conversion.
__device__ __forceinline__ uint2 kv_raw4(const uint8_t* row, int part, int i, KvFmt f) {
    if (f == KvFmt::Bf16) return *reinterpret_cast<const uint2*>(row + 2 * ((size_t) part * kSdsaHeadDim + i));
    return make_uint2(*reinterpret_cast<const uint32_t*>(row + part * kSdsaHeadDim + i), 0u);
}
__device__ __forceinline__ uint2 raw_bf16x4(uint2 w, KvFmt f) {
    if (f == KvFmt::Bf16) return w;
    float x[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t c = (uint8_t) (w.x >> (8 * b));
        x[b] = f == KvFmt::Fp8 ? from_e4m3(c) : (float) (int8_t) c;
    }
    return make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

// A prompt chunk's attention: a block per row over all its keys (tiles of kAttnKeys, the math of attend_kernel's tiles in
// one online softmax), the next tile's cache rows loaded into registers while the tile before computes, the output
// normalised in place (no chunk scratch, no merge).
constexpr int kRowItems = kAttnKeys * 2 * (kSdsaHeadDim / 4) / kAttnThreads;   // staged 4-element pieces a thread a tile
__global__ void __launch_bounds__(kAttnThreads) attend_rows_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                   const int32_t* __restrict__ pos,
                                                                   const int32_t* __restrict__ sel, int heads, int top_k,
                                                                   float scale, const uint8_t* __restrict__ cache, int64_t cs,
                                                                   int fmt, float* __restrict__ out, int r0) {
    const int r = r0 + blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const KvFmt f = (KvFmt) fmt;
    const size_t rb = (size_t) cs;
    const int32_t* rsel = n > top_k ? sel + (size_t) r * top_k : nullptr;
    __shared__ __align__(16) AttnSmem sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    // this thread's staged pieces: keys kk0 + 2 j, part `part`, elements e..e+3; and one scale (threads below 128)
    const int kk0 = threadIdx.x / (2 * (kSdsaHeadDim / 4)), part = (threadIdx.x / (kSdsaHeadDim / 4)) & 1,
              e = 4 * (threadIdx.x % (kSdsaHeadDim / 4));
    const int skk = threadIdx.x >> 2, sj = threadIdx.x & 3;
    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (threadIdx.x < kSdsaMaxHeads) {
        sm.m[threadIdx.x] = -INFINITY;
        sm.l[threadIdx.x] = 0.f;
    }
    uint2 raw[kRowItems];
    float sraw = 0.f;
    auto fetch = [&](int64_t t0) {
        const int nt = (int) min((int64_t) kAttnKeys, nk - t0);
#pragma unroll
        for (int j = 0; j < kRowItems; ++j) {
            const int kk = kk0 + 2 * j;
            raw[j] = make_uint2(0u, 0u);
            if (kk < nt) {
                const int64_t key = rsel ? (int64_t) rsel[t0 + kk] : t0 + kk;
                raw[j] = kv_raw4(cache + (size_t) key * rb, part, e, f);
            }
        }
        if (threadIdx.x < kAttnKeys * 4) {
            sraw = 0.f;
            if (skk < nt) {
                const int64_t key = rsel ? (int64_t) rsel[t0 + skk] : t0 + skk;
                sraw = f == KvFmt::Bf16 ? 1.f : reinterpret_cast<const float*>(cache + (size_t) key * rb + 2 * kSdsaHeadDim)[sj];
            }
        }
    };
    float o[4][4] = {};
    if (nk > 0) fetch(0);
    for (int64_t t0 = 0; t0 < nk; t0 += kAttnKeys) {
        const int nt = (int) min((int64_t) kAttnKeys, nk - t0);
        __syncthreads();   // the tile before is done with the staging
#pragma unroll
        for (int j = 0; j < kRowItems; ++j) {
            const int kk = kk0 + 2 * j;
            *reinterpret_cast<uint2*>(part ? &sm.v[kk][e] : &sm.k[kk][e]) = raw_bf16x4(raw[j], f);
        }
        if (threadIdx.x < kAttnKeys * 4) (sj < 2 ? sm.ks[sj] : sm.vs[sj - 2])[skk] = sraw;
        __syncthreads();
        if (t0 + kAttnKeys < nk) fetch(t0 + kAttnKeys);   // in flight while this tile computes
        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.k[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();
        {
            const int h = threadIdx.x >> 4, kp = (threadIdx.x & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
                sv[e2] = h < heads && kp + e2 < nt ? (sm.s[0][h][kp + e2] + sm.s[1][h][kp + e2]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e2]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
                const float pv = sv[e2] == -INFINITY ? 0.f : expf(sv[e2] - mn);
                ps += pv;
                sm.p[0][h][kp + e2] = __float2bfloat16_rn(pv * sm.vs[0][kp + e2]);
                sm.p[1][h][kp + e2] = __float2bfloat16_rn(pv * sm.vs[1][kp + e2]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffffffffffULL, ps, o2);
            __syncwarp();
            if ((threadIdx.x & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        __syncthreads();
        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.v[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
    }
    __syncthreads();
    const float l0 = sm.l[g], l1 = g + 8 < kSdsaMaxHeads ? sm.l[g + 8] : 1.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < heads)
            *reinterpret_cast<float2*>(out + ((size_t) r * heads + g) * kSdsaHeadDim + d) = make_float2(o[j][0] / l0, o[j][1] / l0);
        if (g + 8 < heads)
            *reinterpret_cast<float2*>(out + ((size_t) r * heads + g + 8) * kSdsaHeadDim + d) =
                make_float2(o[j][2] / l1, o[j][3] / l1);
    }
}

#if defined(BASALT_ROCM)
// attend_rows_kernel on the BF16 matrix units (wmma.cuh): a row is a block of two waves, wave g the dims of scale group g. Tiles of
// 16 keys: each wave its group's dots, the two parts summed through shared memory, then both take the same online softmax
// and each its group's output. A lane of the dots' product holds one key's dims; the output's sums run over keys, so the
// values turn over in shared memory (rows 8 bytes past 128: the 16 lanes' writes fall on different banks).
template <KvFmt FMT>
__global__ void __launch_bounds__(64) attend_rows_wmma_kernel(const float* __restrict__ q, int64_t ld_q,
                                                              const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                                                              int heads, int top_k, float scale,
                                                              const uint8_t* __restrict__ cache, int64_t cs,
                                                              float* __restrict__ out) {
#if defined(M5_WMMA)
    using F8 = float __attribute__((ext_vector_type(8)));
    using B8 = __bf16 __attribute__((ext_vector_type(8)));
    using U4 = uint32_t __attribute__((ext_vector_type(4)));
    constexpr int kChunks = kSdsaHeadDim / 2 / 16;   // a group's dims in products of 16
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31, id = lane & 15, hi = lane >> 4;
    const int64_t n = (int64_t) pos[r] + 1;
    const int nk = (int) (n > top_k ? top_k : n);
    const int32_t* rsel = n > top_k ? sel + (size_t) r * top_k : nullptr;
    __shared__ __align__(16) float ss[2][8][32];
    __shared__ __align__(16) uint16_t sp[2][16][16];
    __shared__ __align__(16) uint8_t sv[2][16][kSdsaHeadDim / 2 + 8];
    const F8 zero{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    // the query: head `id`, 8 dims a chunk
    decltype(wm_a(B8{})) qa[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const float* p = q + (size_t) r * ld_q + (size_t) id * kSdsaHeadDim + g * (kSdsaHeadDim / 2) + c * 16 + hi * 8;
        U4 w{0u, 0u, 0u, 0u};
        if (id < heads) {
            const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
            w = U4{pack_bf16(a.x, a.y), pack_bf16(a.z, a.w), pack_bf16(b.x, b.y), pack_bf16(b.z, b.w)};
        }
        qa[c] = wm_a(__builtin_bit_cast(B8, w));
    }
    struct Raw {
        uint2 k[kChunks], v[kChunks];
        float ks, vs;
        bool on;
    };
    const auto key_at = [&](int t0) { return t0 + id < nk ? (rsel ? rsel[t0 + id] : t0 + id) : -1; };
    const auto fetch = [&](Raw& w, int key) {
        w.on = key >= 0;
        w.ks = w.vs = 0.f;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) w.k[c] = w.v[c] = make_uint2(0u, 0u);
        if (key < 0) return;
        const uint8_t* row = cache + (size_t) key * (size_t) cs;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const int e = g * (kSdsaHeadDim / 2) + c * 16 + hi * 8;
            w.k[c] = *reinterpret_cast<const uint2*>(row + e);
            w.v[c] = *reinterpret_cast<const uint2*>(row + kSdsaHeadDim + e);
        }
        const float* sc = reinterpret_cast<const float*>(row + 2 * kSdsaHeadDim);
        w.ks = sc[g], w.vs = sc[2 + g];
    };
    const auto widen = [](uint32_t c) { return FMT == KvFmt::Fp8 ? from_e4m3((uint8_t) c) : (float) (int8_t) c; };
    const auto max16 = [](float x) {
#pragma unroll
        for (int o = 8; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, o));
        return x;
    };
    const auto sum16 = [](float x) {
#pragma unroll
        for (int o = 8; o; o >>= 1) x += __shfl_xor_sync(0xffffffffffffffffULL, x, o);
        return x;
    };
    F8 o[kChunks], m, l = zero;   // o[c][i]: head 8 hi + i, dim 16 c + id of the group
#pragma unroll
    for (int c = 0; c < kChunks; ++c) o[c] = zero;
#pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = -INFINITY;
    Raw cur, next;
    fetch(cur, key_at(0));
    int ahead = key_at(16);
    for (int t0 = 0; t0 < nk; t0 += 16) {
        if (t0 + 16 < nk) {   // in flight while this tile computes
            fetch(next, ahead);
            ahead = key_at(t0 + 32);
        }
        F8 dot = zero;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const uint2 k = cur.k[c];
            const U4 w{pack_bf16(widen(k.x & 0xffu), widen((k.x >> 8) & 0xffu)), pack_bf16(widen((k.x >> 16) & 0xffu), widen(k.x >> 24)),
                       pack_bf16(widen(k.y & 0xffu), widen((k.y >> 8) & 0xffu)), pack_bf16(widen((k.y >> 16) & 0xffu), widen(k.y >> 24))};
            dot = wm_mul(qa[c], wm_b(__builtin_bit_cast(B8, w)), dot);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[g][i][lane] = dot[i] *= cur.ks;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) *reinterpret_cast<uint2*>(&sv[g][id][c * 16 + hi * 8]) = cur.v[c];
        __syncthreads();
        bool turn = false;
        F8 a;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = ss[g ^ 1][i][lane];
            const float s = cur.on && 8 * hi + i < heads ? (g ? other + dot[i] : dot[i] + other) * scale : -INFINITY;
            const float mn = fmaxf(m[i], max16(s));
            a[i] = m[i] == mn ? 1.f : m[i] == -INFINITY ? 0.f : expf(m[i] - mn);
            const float p = s == -INFINITY ? 0.f : expf(s - mn);
            l[i] = l[i] * a[i] + sum16(p);
            turn |= a[i] != 1.f;
            m[i] = mn;
            sp[g][8 * hi + i][id] = (uint16_t) (pack_bf16(p * cur.vs, 0.f) & 0xffffu);
        }
        __syncthreads();   // the other wave has read ss; the turned rows are down
        if (__any_sync(0xffffffffu, turn)) {
#pragma unroll
            for (int c = 0; c < kChunks; ++c)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[c][i] *= a[i];
        }
        const uint2 p0 = *reinterpret_cast<const uint2*>(&sp[g][id][8 * hi]), p1 = *reinterpret_cast<const uint2*>(&sp[g][id][8 * hi + 4]);
        const auto pa = wm_a(__builtin_bit_cast(B8, (U4{p0.x, p0.y, p1.x, p1.y})));
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = widen(sv[g][8 * hi + k][16 * c + id]);
            const U4 w{pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]), pack_bf16(v[4], v[5]), pack_bf16(v[6], v[7])};
            o[c] = wm_mul(pa, wm_b(__builtin_bit_cast(B8, w)), o[c]);
        }
        cur = next;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 8 * hi + i;
        if (h >= heads) break;
#pragma unroll
        for (int c = 0; c < kChunks; ++c)
            out[((size_t) r * heads + h) * kSdsaHeadDim + g * (kSdsaHeadDim / 2) + 16 * c + id] = o[c][i] / l[i];
    }
#endif
}

// attend_rows_wmma_kernel for RDNA3: a row is a block of 8 waves and takes 64 keys a step. Wave (kt, g) multiplies key tile kt by the
// dims of scale group g, every 16 lanes take one head's softmax over the 64, and wave w the dims 16 w and 128 + 16 w of the output.
// The operands are FP16, which holds the codes exactly (converted in pairs). The values turn over as 4 x 4 bytes in registers, so that a lane leaves and
// reads whole words. Word kq (keys 4 kq .. + 3) of dim d lies at kq ^ (d >> 4 & 7), the 16 lanes' words on different banks.
template <KvFmt FMT>
__global__ void __launch_bounds__(256) attend_rows_r3_kernel(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                                             const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                                             const uint8_t* __restrict__ cache, int64_t cs, float* __restrict__ out) {
#if defined(M5_WMMA_RDNA3)
    static_assert(kSdsaHeadDim == 256 && kSdsaMaxHeads <= 16);
    using F8 = float __attribute__((ext_vector_type(8)));
    using H2 = _Float16 __attribute__((ext_vector_type(2)));
    using H4 = _Float16 __attribute__((ext_vector_type(4)));
    using U4 = uint32_t __attribute__((ext_vector_type(4)));
    using U8 = uint32_t __attribute__((ext_vector_type(8)));
    constexpr int kKeys = 64, kPs = kKeys + 8;
    constexpr float kUp = 256.f;   // the weights times the values' scale stay normal FP16 numbers
    const int tid = threadIdx.x, lane = tid & 31, ln = lane & 15, hi = lane >> 4, wave = tid >> 5, kt = wave & 3, g = wave >> 2;
    const int r = blockIdx.x, sh = tid >> 4, kq = tid >> 4, vc = tid & 15;
    const int64_t n = (int64_t) pos[r] + 1;
    const int nk = (int) (n > top_k ? top_k : n);
    const int32_t* rsel = n > top_k ? sel + (size_t) r * top_k : nullptr;
    __shared__ __align__(16) uint32_t vt[kSdsaHeadDim][kKeys / 4];
    __shared__ __align__(16) float ss[2][16][kKeys];
    __shared__ __align__(16) _Float16 ph[2][16][kPs];
    __shared__ float vscale[2][kKeys], turn[16], total[16];
    const auto fence = [] { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); };   // shared memory only
    const auto global16 = [](const void* p) { return *(const __attribute__((address_space(1))) U4*) p; };
    const auto half4 = [](uint32_t w) {   // four codes to FP16: an int8 by way of 1024 + 128 + c, whose last place is 1
        uint2 o;
        if constexpr (FMT == KvFmt::Fp8) {
            typedef short S2 __attribute__((ext_vector_type(2)));
            const auto sra = [](uint32_t x) { return __builtin_bit_cast(uint32_t, (S2) (__builtin_bit_cast(S2, x) >> (S2) ((short) 1))) & 0xbfffbfffu; };
            o.x = sra(__builtin_amdgcn_perm(w, w, 0x010c000cu)), o.y = sra(__builtin_amdgcn_perm(w, w, 0x030c020cu));
        } else {
            const uint32_t u = w ^ 0x80808080u;
            const H2 off{(_Float16) -1152.f, (_Float16) -1152.f};
            o.x = __builtin_bit_cast(uint32_t, __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u)) + off);
            o.y = __builtin_bit_cast(uint32_t, __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u)) + off);
        }
        return o;
    };
    constexpr float kCode = FMT == KvFmt::Fp8 ? 256.f : 1.f;   // an E4M3 code lands 2^-8 small
    const auto wide = [&](U4 w) {
        const uint2 a = half4(w[0]), b = half4(w[1]), c = half4(w[2]), d = half4(w[3]);
        return __builtin_bit_cast(WmH16, (U8{a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y}));
    };
    const auto across = [](float v, auto o) {   // the lane o away in the 16
        return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | decltype(o)::value, 0xf, 0xf, false));
    };
    // the query and the weights round to BF16 first, as attend_kernel's do: a prompt's rows and a decoded one's get the same sums
    const auto bf = [](float v) {
        const uint32_t u = __float_as_uint(v);
        return (_Float16) __uint_as_float((u + 0x7FFFu + (u >> 16 & 1u)) & 0xFFFF0000u);
    };
    struct Q { WmH16 v; } qa[8];   // head ln, 16 dims each
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float* p = q + (size_t) r * ld_q + (size_t) min(ln, heads - 1) * kSdsaHeadDim + g * 128 + c * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 a = *reinterpret_cast<const float4*>(p + 4 * i);
            qa[c].v[4 * i] = bf(a.x), qa[c].v[4 * i + 1] = bf(a.y);
            qa[c].v[4 * i + 2] = bf(a.z), qa[c].v[4 * i + 3] = bf(a.w);
        }
    }
    struct K { U4 c[8]; float s; } k;
    struct V { U4 c[4]; float s[2]; } v;
    const auto row_of = [&](int j) {   // past the last key: that one's row, its weight 0
        j = min(j, nk - 1);
        return cache + (size_t) (rsel ? rsel[j] : j) * (size_t) cs;
    };
    const auto load_k = [&](int t0) {
        const uint8_t* row = row_of(t0 + kt * 16 + ln);
#pragma unroll
        for (int c = 0; c < 8; ++c) k.c[c] = global16(row + g * 128 + c * 16);
        k.s = reinterpret_cast<const float*>(row + 2 * kSdsaHeadDim)[g];
        // the values' scales: a lane a key, both groups
        if (g == 0) {
            const float2 s = *reinterpret_cast<const float2*>(row + 2 * kSdsaHeadDim + 8);
            v.s[0] = s.x, v.s[1] = s.y;
        }
    };
    const auto load_v = [&](int t0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) v.c[j] = global16(row_of(t0 + 4 * kq + j) + kSdsaHeadDim + vc * 16);
    };
    F8 o[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[0][i] = o[1][i] = 0.f;
    float m = -INFINITY, l = 0.f;
    load_k(0), load_v(0);
    for (int t0 = 0; t0 < nk; t0 += kKeys) {
        F8 dot{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            dot = wm_mul(qa[c].v, wide(k.c[c]), dot);
            asm volatile("" : "+v"(dot));   // the sums stay in their registers: the compiler would take new ones
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[g][2 * i + hi][kt * 16 + ln] = dot[i] * (k.s * kCode);
        if (g == 0 && hi == 0) vscale[0][kt * 16 + ln] = v.s[0] * (kCode * kUp), vscale[1][kt * 16 + ln] = v.s[1] * (kCode * kUp);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t a = v.c[0][w], b = v.c[1][w], c = v.c[2][w], d = v.c[3][w];
            const uint32_t l0 = __builtin_amdgcn_perm(b, a, 0x05010400u), l1 = __builtin_amdgcn_perm(d, c, 0x05010400u);
            const uint32_t h0 = __builtin_amdgcn_perm(b, a, 0x07030602u), h1 = __builtin_amdgcn_perm(d, c, 0x07030602u);
            const int at = kq ^ (vc & 7), dim = vc * 16 + 4 * w;
            vt[dim][at] = __builtin_amdgcn_perm(l1, l0, 0x05040100u), vt[dim + 1][at] = __builtin_amdgcn_perm(l1, l0, 0x07060302u);
            vt[dim + 2][at] = __builtin_amdgcn_perm(h1, h0, 0x05040100u), vt[dim + 3][at] = __builtin_amdgcn_perm(h1, h0, 0x07060302u);
        }
        if (t0 + kKeys < nk) load_k(t0 + kKeys), load_v(t0 + kKeys);   // in flight while this step computes
        fence();
        {
            const int k0 = 4 * vc;
            const float4 s0 = *reinterpret_cast<const float4*>(&ss[0][sh][k0]), s1 = *reinterpret_cast<const float4*>(&ss[1][sh][k0]);
            const float4 e0 = *reinterpret_cast<const float4*>(&vscale[0][k0]), e1 = *reinterpret_cast<const float4*>(&vscale[1][k0]);
            float s[4] = {(s0.x + s1.x) * scale, (s0.y + s1.y) * scale, (s0.z + s1.z) * scale, (s0.w + s1.w) * scale};
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = t0 + k0 + i < nk ? s[i] : -INFINITY;
            float mn = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
            mn = fmaxf(mn, across(mn, std::integral_constant<int, 8>{})), mn = fmaxf(mn, across(mn, std::integral_constant<int, 4>{}));
            mn = fmaxf(mn, across(mn, std::integral_constant<int, 2>{})), mn = fmaxf(mn, across(mn, std::integral_constant<int, 1>{}));
            mn = fmaxf(mn, m);
            const float a = t0 == 0 ? 0.f : expf(m - mn);
            float p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) p[i] = expf(s[i] - mn);
            float t = (p[0] + p[1]) + (p[2] + p[3]);
            t += across(t, std::integral_constant<int, 8>{}), t += across(t, std::integral_constant<int, 4>{});
            t += across(t, std::integral_constant<int, 2>{}), t += across(t, std::integral_constant<int, 1>{});
            l = l * a + t, m = mn;
            if (vc == 0) turn[sh] = a;
            *reinterpret_cast<H4*>(&ph[0][sh][k0]) = H4{bf(p[0] * e0.x), bf(p[1] * e0.y), bf(p[2] * e0.z), bf(p[3] * e0.w)};
            *reinterpret_cast<H4*>(&ph[1][sh][k0]) = H4{bf(p[0] * e1.x), bf(p[1] * e1.y), bf(p[2] * e1.z), bf(p[3] * e1.w)};
        }
        fence();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = turn[2 * i + hi];
            o[0][i] *= a, o[1][i] *= a;
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                struct P { uint2 w[4]; } pa;
#pragma unroll
                for (int i = 0; i < 4; ++i) pa.w[i] = *reinterpret_cast<const uint2*>(&ph[j][ln][4 * ((4 * ks + i) ^ wave)]);
                const U4 b = *reinterpret_cast<const U4*>(&vt[128 * j + 16 * wave + ln][4 * ks]);
                o[j] = wm_mul(__builtin_bit_cast(WmH16, pa), wide(b), o[j]);
                asm volatile("" : "+v"(o[j]));
            }
        fence();
    }
    if (vc == 0) total[sh] = l;
    fence();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 2 * i + hi;
        if (h >= heads) break;
        const float inv = 1.f / (total[h] * kUp);
        float* d = out + ((size_t) r * heads + h) * kSdsaHeadDim + 16 * wave + ln;
        d[0] = o[0][i] * inv, d[128] = o[1][i] * inv;
    }
#endif
}
#endif

// Grid (head, row), a thread a dim: the head's chunks merged in order.
__global__ void __launch_bounds__(kSdsaHeadDim) merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunks,
                                                             const Part* __restrict__ parts, const float* __restrict__ outs,
                                                             float* __restrict__ out, int r0) {
    bk::pdl_wait();
    const int h = blockIdx.x, heads = gridDim.x, rs = blockIdx.y, r = r0 + rs, d = threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, parts[((size_t) rs * chunks + c) * kSdsaMaxHeads + h].m);
    float L = 0.f, O = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
        const float a = expf(parts[pi].m - M);
        L += parts[pi].l * a;
        O += outs[pi * kSdsaHeadDim + d] * a;
    }
    out[((size_t) r * heads + h) * kSdsaHeadDim + d] = O / L;
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_kernel, dim3(rows), dim3(128), 0, (hipStream_t) stream, k, v, ld, pos, c.kv, kv_stride(c), (int) c.fmt);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (hipStream_t) stream, q, kw, ld_kw,
        k_norm, k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 heads");
#if defined(BASALT_ROCM)
    if (::volta::is_gfx11() && rows >= kSpanRows / 2) {
        const int span = max_keys > 16384 ? 4096 : 2048;
        const dim3 spans((unsigned) ((max_keys + span - 1) / span), (unsigned) ((rows + kSpanRows - 1) / kSpanRows));
        idx_scores_span_kernel<SpanEnd::All><<<spans, kSpanWaves * 32, 0, (hipStream_t) stream>>>(qf, qw, pos, rows, top_k, c.idx, idx_stride(c), span,
                                                                                    scores, ld, ShortList{});
        check("idx_scores");
        return;
    }
#endif
    const dim3 grid((unsigned) ((max_keys + kScoreKeys - 1) / kScoreKeys), (unsigned) ((rows + kScoreRows - 1) / kScoreRows));
    bk::launch_pdl(idx_scores_kernel, dim3(grid), dim3(kScoreWarps * 32), 0, (hipStream_t) stream, qf, qw, pos, rows,
        top_k, c.idx, idx_stride(c), scores, ld);
    check("idx_scores");
}

static int multiprocessors() {
    static const int sms = [] {
        int dev = 0, n = 0;
        hipGetDevice(&dev);
        hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev);
        return std::max(n, 1);
    }();
    return sms;
}

// The chunks a call's rows are split into: one when the rows already fill the card. Splitting is only chosen when the
// call's blocks, rows times chunks, fit the card's multiprocessors, so the scratch below bounds every call.
static int top_chunks(int rows, int64_t max_keys) {
    const int64_t by_keys = (max_keys + kTopChunkKeys - 1) / kTopChunkKeys;
    return (int) std::max<int64_t>(1, std::min<int64_t>({by_keys, multiprocessors() / std::max(rows, 1), kTopMaxChunks}));
}

size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys) {
    const int64_t by_keys = std::min<int64_t>((max_keys + kTopChunkKeys - 1) / kTopChunkKeys, kTopMaxChunks);
    if (by_keys < 2) return 0;   // any row count: a batch's segments, fewer rows each, split under its sizing
    const int64_t blocks = std::min<int64_t>(multiprocessors(), (int64_t) rows * by_keys);
    return (size_t) blocks * (top_k * sizeof(uint64_t) + sizeof(int)) + 256;
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const hipStream_t st = (hipStream_t) stream;
    const int chunks = top_chunks(rows, max_keys);
#if defined(BASALT_ROCM)
    if (chunks < 2 && max_keys > 16384) {
        bk::launch_pdl(idx_topk_long_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        check("idx_topk");
        return;
    }
#endif
    if (chunks < 2) {
        bk::launch_pdl(idx_topk_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
    } else {
        const int chunk = (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024);
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
        bk::launch_pdl(idx_topk_chunk_kernel, dim3((unsigned) chunks, (unsigned) rows), dim3(kTopThreads), 0, st, scores, ld,
                       pos, top_k, chunk, chunks, cand, count);
        bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                       (const uint64_t*) cand, (const int*) count, sel);
    }
    check("idx_topk");
}

// The bytes idx_short_list takes for a row, 0 where it does not serve: RDNA3, with keys enough that a sample tells.
static int64_t list_sample(int64_t max_keys) { return std::min<int64_t>(16384, std::max<int64_t>(2048, (max_keys / 32 + 511) / 512 * 512)); }
size_t idx_short_list_bytes(int64_t max_keys) {
#if defined(BASALT_ROCM)
    if (::volta::is_gfx11() && max_keys >= 8192 && max_keys <= 8 * kListThreads * kSpanKeys)
        return 16 + ((size_t) (max_keys + kSpanKeys - 1) / kSpanKeys + 4) * 4 + std::max<size_t>(kCandidates * sizeof(uint2), list_sample(max_keys) * 4);
#endif
    (void) max_keys;
    return 0;
}

void idx_short_list(const float* qf, const float* qw, const int32_t* pos, int rows, int top_k, const SdsaCache& c, int64_t max_keys, void* scratch,
                    int32_t* sel, void* stream) {
#if defined(BASALT_ROCM)
    if (rows <= 0 || max_keys <= top_k) return;
    const hipStream_t st = (hipStream_t) stream;
    const int64_t n = list_sample(max_keys);
    ShortList l{};
    uint8_t* at = static_cast<uint8_t*>(scratch);
    l.keys = reinterpret_cast<uint2*>(at);   // the sample's scores first: done with before the list is written
    float* sample = reinterpret_cast<float*>(at);
    at += (size_t) rows * std::max<size_t>(kCandidates * sizeof(uint2), (size_t) n * 4);
    l.runs_ld = (int) ((max_keys + kSpanKeys - 1) / kSpanKeys + 3) / 4 * 4;
    l.runs = reinterpret_cast<uint32_t*>(at), at += (size_t) rows * l.runs_ld * 4;
    l.bar = reinterpret_cast<float*>(at), at += (size_t) rows * 4;
    l.count = reinterpret_cast<uint32_t*>(at);
    const unsigned groups = (unsigned) (rows + kSpanRows - 1) / kSpanRows;
    constexpr int kPart = 512;
    idx_scores_span_kernel<SpanEnd::Sample><<<dim3((unsigned) (n / kPart), groups), kSpanWaves * 32, 0, st>>>(qf, qw, pos, rows, top_k, c.idx,
                                                                                                             idx_stride(c), kPart, sample, n, l);
    idx_bar_kernel<<<(unsigned) rows, kListThreads, 0, st>>>(sample, (int) n, pos, top_k, l);
    const int span = max_keys > 16384 ? 4096 : 2048;
    idx_scores_span_kernel<SpanEnd::List><<<dim3((unsigned) ((max_keys + span - 1) / span), groups), kSpanWaves * 32, 0, st>>>(
        qf, qw, pos, rows, top_k, c.idx, idx_stride(c), span, nullptr, 0, l);
    idx_list_topk_kernel<<<(unsigned) rows, kListThreads, 0, st>>>(qf, qw, pos, top_k, c.idx, idx_stride(c), l, sel);
    check("idx_short_list");
#endif
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

#if defined(BASALT_ROCM)
static bool attend_rows_wmma(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                             float scale, const SdsaCache& c, float* out, hipStream_t st) {
    if (!(::volta::is_gfx12() || ::volta::is_gfx11()) || c.fmt == KvFmt::Bf16) return false;
    if (::volta::is_gfx11()) {
        if (c.fmt == KvFmt::Fp8)
            attend_rows_r3_kernel<KvFmt::Fp8><<<(unsigned) rows, 256, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale, c.kv, kv_stride(c), out);
        else
            attend_rows_r3_kernel<KvFmt::Int8><<<(unsigned) rows, 256, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale, c.kv, kv_stride(c), out);
        return true;
    }
    if (c.fmt == KvFmt::Fp8)
        attend_rows_wmma_kernel<KvFmt::Fp8><<<(unsigned) rows, 64, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale, c.kv, kv_stride(c), out);
    else
        attend_rows_wmma_kernel<KvFmt::Int8><<<(unsigned) rows, 64, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale, c.kv, kv_stride(c), out);
    return true;
}
#endif

void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend_rows: too many heads");
#if defined(BASALT_ROCM)
    // without matrix units attend_rows_wmma_kernel has no body; attend_rows_kernel takes the cache format itself
    if (attend_rows_wmma(q, ld_q, pos, sel, rows, heads, top_k, scale, c, out, (hipStream_t) stream)) {
        check("sdsa_attend_rows");
        return;
    }
#endif
    attend_rows_kernel<<<(unsigned) rows, kAttnThreads, 0, (hipStream_t) stream>>>(q, ld_q, pos, sel, heads, top_k, scale, c.kv,
                                                                                    kv_stride(c), (int) c.fmt, out, 0);
    check("sdsa_attend_rows");
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const hipStream_t st = (hipStream_t) stream;
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        bk::launch_pdl(attend_kernel, dim3((unsigned) chunks, (unsigned) n), dim3(kAttnThreads), 0, st, q, ld_q, pos,
            sel, heads, top_k, scale, c.kv, row_kv, kv_stride(c), (int) c.fmt, chunks, parts, outs, r0);
        bk::launch_pdl(merge_kernel, dim3((unsigned) heads, (unsigned) n), dim3(kSdsaHeadDim), 0, st, pos, top_k, chunks,
            parts, outs, out, r0);
    }
    check("sdsa_attend");
}

}  // namespace basalt::models::mistral5
