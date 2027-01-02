#include "hip/hip_runtime.h"
// src/models/hy4flash/kernels/wmma.cuh - Hy4-flash's prompt kernels on RDNA's matrix units (FP16 operands, FP32 sums, wave32): the
// attention of a chunk of rows over an fp16 or FP8 cache, and the indexer's scores of a chunk of rows.  A product's operands come
// straight from shared memory or registers in the units' own layout, so no lane passes values to another around it.
#pragma once

#include "basalt/kernels/mma_f16.cuh"
#include "basalt/models/hy4flash/kernels.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(BASALT_ROCM) && (defined(BASALT_GFX11) || defined(BASALT_GFX12))
#define HY4_WMMA 1

namespace basalt::models::hy4flash {
namespace {

#if defined(__HIP_DEVICE_COMPILE__)
using hw_f8 = float __attribute__((ext_vector_type(8)));
using hw_h2 = _Float16 __attribute__((ext_vector_type(2)));
// A lane's operand is its whole row of 16 on RDNA3 and half of it on RDNA4, where the upper lanes take the upper half; its eight
// results are every other row on RDNA3 and eight adjacent ones on RDNA4.  Lane l holds column l & 15 of a result.
#if defined(__gfx1200__) || defined(__gfx1201__)
constexpr int HW_W = 8;
using hw_op = _Float16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ hw_f8 hw_mul(hw_op a, hw_op b, hw_f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
#else
constexpr int HW_W = 16;
using hw_op = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ hw_f8 hw_mul(hw_op a, hw_op b, hw_f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
#endif
constexpr int HW_STEP = 16 / HW_W;   // operands in a row of 16
__device__ __forceinline__ int hw_row(int hi, int e) { return HW_W == 8 ? 8 * hi + e : 2 * e + hi; }

template <int X>
__device__ __forceinline__ uint32_t hw_xor16(uint32_t v) {   // v of the lane X away (xor) in its half of the wave
    return (uint32_t) __builtin_amdgcn_update_dpp((int) v, (int) v, 0x160 + X, 0xf, 0xf, true);   // row_xmask:X
}
__device__ __forceinline__ float hw_sum16(float x) {
    x += __uint_as_float(hw_xor16<1>(__float_as_uint(x)));
    x += __uint_as_float(hw_xor16<2>(__float_as_uint(x)));
    x += __uint_as_float(hw_xor16<4>(__float_as_uint(x)));
    x += __uint_as_float(hw_xor16<8>(__float_as_uint(x)));
    return x;
}
template <int X>
__device__ __forceinline__ hw_h2 hw_max2(hw_h2 h) {
    return __builtin_elementwise_max(h, __builtin_bit_cast(hw_h2, hw_xor16<X>(__builtin_bit_cast(uint32_t, h))));
}
__device__ __forceinline__ float hw_exp2(float x) {
    float y;
    asm("v_exp_f32_e32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}
// two E4M3 codes (bytes 0, 1 or 2, 3 of v) as an fp16 pair times sc, where sc is the codes' power-of-two scale times 2^8: the bits
// under fp16's bias are the value times 2^-8, subnormals included, so the product is exact
template <int HI>
__device__ __forceinline__ uint32_t hw_codes(uint32_t v, hw_h2 sc) {
    const uint32_t x = __builtin_amdgcn_perm(0u, v, HI ? 0x030C020Cu : 0x010C000Cu);
    const uint32_t f = ((x >> 1) & 0x3F803F80u) | (x & 0x80008000u);
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(hw_h2, f) * sc);
}
#endif

// ---- attention -----------------------------------------------------------------------------------------------------------
// Block (32 heads, row), eight waves: waves 4 g .. 4 g + 3 take heads 16 g .. 16 g + 15, each a quarter of the 576 key values for the
// scores and a quarter of the 512 latent values for the sums.  16 cells at a time; the four waves add their part scores up in the
// same order and run the same softmax, so what they weigh the latent with is the same.
constexpr int kHwHeads = 32, kHwLd = 584;   // a 16-byte pad: a column of rows spreads over the banks
struct AttendWmmaSmem {
    union {   // the scaled queries on their way to the waves' registers, then the walk
        alignas(16) uint16_t q[kHwHeads * kHwLd];
        struct {
            alignas(16) uint16_t k[16 * kHwLd];      // [cell][value]
            alignas(16) uint16_t vt[512 * 16];       // [latent value][cell]
            alignas(16) float part[8][32 * 8];       // a wave's quarter scores
            alignas(16) uint16_t p[8][16 * 16];      // a wave's probabilities: [head][cell]
        };
    };
};
static_assert(sizeof(AttendWmmaSmem) <= 65536, "a work group's shared memory");

template <class C>
__global__ void __launch_bounds__(256, 1)
    attend_wmma_kernel(const float* __restrict__ qcur, const C* __restrict__ cache, const int32_t* __restrict__ firsts,
                       const int32_t* __restrict__ counts, const int32_t* __restrict__ cells, int cells_stride,
                       const int32_t* __restrict__ fill, const float* __restrict__ sinks, int heads, float scale, int ring,
                       float* __restrict__ o_lat) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr bool F8 = std::is_same_v<C, uint8_t>;
    constexpr float kLog2e = 1.4426950408889634f;
    __shared__ AttendWmmaSmem s;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, id16 = lane & 15, hi = lane >> 4;
    const int quarter = w & 3, pair = w >> 2, part16 = HW_W == 8 ? 8 * hi : 0;
    const int row = blockIdx.y, h0 = blockIdx.x * kHwHeads;
    const int n = counts[row], first = firsts[row], n_tiles = (n + 15) >> 4;
    const int32_t* const list = cells && !(fill && fill[row] > 0) ? cells + (size_t) row * cells_stride : nullptr;
    const hw_f8 zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    hw_op qv[9];
    {
        const float* const qg = qcur + ((size_t) row * heads + h0) * 576;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int k = 0; k < 18; ++k) {
                const int h = 4 * w + i, d = 32 * k + lane;
                s.q[h * kHwLd + d] = __half_as_ushort(__float2half_rn(qg[h * 576 + d] * scale));
            }
        __syncthreads();
        const hw_op* const qr = reinterpret_cast<const hw_op*>(s.q + (pair * 16 + id16) * kHwLd + quarter * 144 + part16);
#pragma unroll
        for (int g = 0; g < 9; ++g) qv[g] = qr[g * HW_STEP];
    }

    // A lane reads 32 latent values of one cell, and half the lanes eight rope values; a tile's reads go out an iteration ahead.
    const int c = (t >> 3) & 15, b = t & 7, unit = b + 8 * (t >> 7);
    const bool rope = t < 128;
    struct Raw {
        uint4 v[F8 ? 2 : 4];
        uint4 r;
        float sc;
    };
    auto load = [&](int tile, Raw& x) {
        const int j = tile * 16 + c;
        const bool in = j < n;
        const size_t cell = !in ? 0 : list ? list[j] : ring ? (first + j) % ring : first + j;
        const uint8_t* const at = reinterpret_cast<const uint8_t*>(cache) + cell * (F8 ? kFp8RowBytes : 576 * 2);
        const uint4* const v = reinterpret_cast<const uint4*>(at + unit * (F8 ? 32 : 64));
#pragma unroll
        for (int i = 0; i < (F8 ? 2 : 4); ++i) x.v[i] = in ? v[i] : make_uint4(0u, 0u, 0u, 0u);
        x.r = in && rope ? reinterpret_cast<const uint4*>(at + (F8 ? 528 : 1024))[b] : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (F8) x.sc = in ? reinterpret_cast<const float*>(at + 512)[unit >> 2] : 0.f;
    };
    auto latent = [&](const Raw& x, uint32_t (&u)[16]) {
        if constexpr (F8) {
            const _Float16 f = (_Float16) fminf(x.sc * 256.f, 32768.f);
            const hw_h2 sc = {f, f};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t wd[4] = {x.v[i].x, x.v[i].y, x.v[i].z, x.v[i].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    u[8 * i + 2 * k] = hw_codes<0>(wd[k], sc);
                    u[8 * i + 2 * k + 1] = hw_codes<1>(wd[k], sc);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u[4 * i] = x.v[i].x;
                u[4 * i + 1] = x.v[i].y;
                u[4 * i + 2] = x.v[i].z;
                u[4 * i + 3] = x.v[i].w;
            }
        }
    };
    auto stage_k = [&](const Raw& x) {
        uint32_t u[16];
        latent(x, u);
        uint4* const d = reinterpret_cast<uint4*>(s.k + c * kHwLd + 32 * unit);
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = make_uint4(u[4 * i], u[4 * i + 1], u[4 * i + 2], u[4 * i + 3]);
        if (rope) {
            using basalt::kernels::mma_f16::bf2_to_h2;
            uint4* const at = reinterpret_cast<uint4*>(s.k + c * kHwLd + 512 + 8 * b);
            if constexpr (F8) *at = make_uint4(bf2_to_h2(x.r.x), bf2_to_h2(x.r.y), bf2_to_h2(x.r.z), bf2_to_h2(x.r.w));
            else *at = x.r;
        }
    };
    auto stage_v = [&](const Raw& x) {   // two cells' values of a latent value a word; the cells' lanes take its even and odd values
        uint32_t u[16];
        latent(x, u);
        const int odd = c & 1;
        const uint32_t sel = odd ? 0x03020706u : 0x05040100u;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const uint32_t v = __builtin_amdgcn_perm(hw_xor16<8>(u[m]), u[m], sel);
            *reinterpret_cast<uint32_t*>(s.vt + (32 * unit + 2 * m + odd) * 16 + (c & ~1)) = v;
        }
    };

    // the running softmax, in base 2, a lane a cell; the sink is its first element, in column 0's sum
    hw_f8 o[8];
    float m[8], l[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        o[e] = zero8;
        m[e] = sinks[h0 + pair * 16 + hw_row(hi, e)] * kLog2e;
        l[e] = id16 == 0 ? 1.f : 0.f;
    }

    Raw cur, next;
    load(0, cur);
    __syncthreads();   // the queries are in registers
    stage_k(cur);
    load(1, next);
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < n_tiles; ++j) {
        stage_v(cur);   // the last tile's sums are done
        hw_f8 sc = zero8;
        {
            const hw_op* const kr = reinterpret_cast<const hw_op*>(s.k + id16 * kHwLd + quarter * 144 + part16);
#pragma unroll
            for (int g = 0; g < 9; ++g) sc = hw_mul(qv[g], kr[g * HW_STEP], sc);
            *reinterpret_cast<hw_f8*>(s.part[w] + lane * 8) = sc;
        }
        __syncthreads();   // the keys' products are done; the latent and the part scores are in
        cur = next;
        if (j + 1 < n_tiles) {
            stage_k(cur);
            load(j + 2, next);
        }
        hw_f8 x = *reinterpret_cast<const hw_f8*>(s.part[4 * pair] + lane * 8);
#pragma unroll
        for (int i = 1; i < 4; ++i) x += *reinterpret_cast<const hw_f8*>(s.part[4 * pair + i] + lane * 8);
        const bool in = j * 16 + id16 < n;
        float ps[8], al[8];
        bool rescale = false;
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
            const float x0 = in ? x[e] * kLog2e : -INFINITY, x1 = in ? x[e + 1] * kLog2e : -INFINITY;
            hw_h2 top = {(_Float16) x0, (_Float16) x1};
            top = hw_max2<1>(top);
            top = hw_max2<2>(top);
            top = hw_max2<4>(top);
            top = hw_max2<8>(top);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float nm = fmaxf(m[e + i], (float) top[i]), pe = hw_exp2((i ? x1 : x0) - nm);
                rescale |= nm != m[e + i];
                al[e + i] = m[e + i] - nm;
                m[e + i] = nm;
                ps[e + i] = pe;
                s.p[w][hw_row(hi, e + i) * 16 + id16] = __half_as_ushort(__float2half_rn(pe));
            }
        }
        if (__any_sync(0xffffffffu, rescale)) {   // a new maximum: the sums so far scale down
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float f = hw_exp2(al[e]);
                l[e] *= f;
#pragma unroll
                for (int g = 0; g < 8; ++g) o[g][e] *= f;
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) l[e] += ps[e];
        __syncwarp();
        const hw_op pa = *reinterpret_cast<const hw_op*>(s.p[w] + id16 * 16 + part16);
        const hw_op* const vr = reinterpret_cast<const hw_op*>(s.vt + (quarter * 128 + id16) * 16 + part16);
#pragma unroll
        for (int g = 0; g < 8; ++g) o[g] = hw_mul(pa, vr[16 * g * HW_STEP], o[g]);
        __syncthreads();   // the sums are done and the next keys are in
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float inv = 1.f / hw_sum16(l[e]);
        float* const out = o_lat + ((size_t) row * heads + h0 + pair * 16 + hw_row(hi, e)) * 512 + quarter * 128 + id16;
#pragma unroll
        for (int g = 0; g < 8; ++g) out[16 * g] = o[g][e] * inv;
    }
#else
    (void) qcur; (void) cache; (void) firsts; (void) counts; (void) cells; (void) cells_stride; (void) fill; (void) sinks; (void) heads;
    (void) scale; (void) ring; (void) o_lat;
#endif
}

// ---- the indexer's scores --------------------------------------------------------------------------------------------------
// Block (p_blk pooled keys, eight rows), a wave a row: the keys pass through shared memory 64 at a time, once for the eight rows.  A
// query is an fp16 high part and the rest of it, both against the same keys, so the scores keep fp32's order.
constexpr int kHwKeys = 64;
__global__ void __launch_bounds__(256, 1) scores_wmma_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                            const uint16_t* __restrict__ pooled, const int32_t* __restrict__ meta, int rows,
                                                            int p_blk, int stride, float* __restrict__ scores) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) uint16_t ks[kHwKeys][136];   // a 16-byte pad
    __shared__ __align__(16) uint16_t qs[8][16 * 16];     // a wave's 16 heads, 16 values at a time
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, id16 = lane & 15, hi = lane >> 4, part16 = HW_W == 8 ? 8 * hi : 0;
    const int row0 = (int) blockIdx.y * 8, row = row0 + wv, p0 = (int) blockIdx.x * p_blk;
    int most = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        if (row0 + r < rows) most = max(most, meta[(row0 + r) * 3]);
    if (p0 >= most) return;
    const int p1 = min(p0 + p_blk, most), n_pool = row < rows ? meta[row * 3] : 0;
    const bool mine = p0 < n_pool;
    hw_op qh[8], ql[8];
    float wr[8];
    {
        const int r = mine ? row : row0;   // every lane of a wave takes part in its products
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float v[8], rest[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // heads i and i + 8, a lane a value
                const int h = 8 * hi + i;
                v[i] = q[((size_t) r * 16 + h) * 128 + 16 * g + id16];
                const __half f = __float2half_rn(v[i]);
                rest[i] = v[i] - __half2float(f);
                qs[wv][h * 16 + id16] = __half_as_ushort(f);
            }
            __syncwarp();
            qh[g] = *reinterpret_cast<const hw_op*>(qs[wv] + id16 * 16 + part16);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 8; ++i) qs[wv][(8 * hi + i) * 16 + id16] = __half_as_ushort(__float2half_rn(rest[i]));
            __syncwarp();
            ql[g] = *reinterpret_cast<const hw_op*>(qs[wv] + id16 * 16 + part16);
            __syncwarp();
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) wr[e] = w[(size_t) r * 16 + hw_row(hi, e)];
    }
    const hw_f8 zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 raw[4];   // 32 values of a key
    auto load = [&](int p) {
        const int key = p + (t >> 2);
        const uint4* const at = reinterpret_cast<const uint4*>(pooled + (size_t) (key < most ? key : 0) * 128 + 32 * (t & 3));
#pragma unroll
        for (int i = 0; i < 4; ++i) raw[i] = key < most ? at[i] : make_uint4(0u, 0u, 0u, 0u);
    };
    load(p0);
#pragma unroll 1
    for (int p = p0; p < p1; p += kHwKeys) {
        uint4* const d = reinterpret_cast<uint4*>(ks[t >> 2] + 32 * (t & 3));
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = raw[i];
        if (p + kHwKeys < p1) load(p + kHwKeys);
        __syncthreads();
        if (p < n_pool) {
#pragma unroll 1
            for (int k = 0; k < kHwKeys; k += 16) {
                const hw_op* const kr = reinterpret_cast<const hw_op*>(ks[k + id16] + part16);
                hw_f8 a = zero8, r = zero8;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const hw_op kv = kr[g * HW_STEP];
                    a = hw_mul(qh[g], kv, a);
                    r = hw_mul(ql[g], kv, r);
                }
                float sum = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) sum += wr[e] * fmaxf(a[e] + r[e], 0.f);
                sum += __shfl_xor_sync(0xffffffffu, sum, 16);
                if (hi == 0 && p + k + id16 < n_pool) scores[(size_t) row * stride + p + k + id16] = sum;
            }
        }
        __syncthreads();
    }
#else
    (void) q; (void) w; (void) pooled; (void) meta; (void) rows; (void) p_blk; (void) stride; (void) scores;
#endif
}

}  // namespace
}  // namespace basalt::models::hy4flash
#endif
