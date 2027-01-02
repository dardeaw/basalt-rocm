#include "hip/hip_runtime.h"
// src/kernels/cuda/gfx12_decode.cuh - ROCm (RDNA4): the decode window's MXFP8 matrices and MXFP4 experts.
//
// A 32-lane wave takes 4 J weight rows: 8 lanes a row, each reading its own 16 codes (MXFP8) or its own 17-byte block
// (MXFP4) straight from global memory, the reads of all J row groups in flight before their arithmetic. No shared memory
// and no barrier: a wave streams its rows, and an activation block is read once for the 4 J rows. The products are the
// formats' own (codes and int8 activations exact, a block's sum scaled by both scales); only the order the FP32 block sums
// are added in differs from the CUDA kernels.
#pragma once
#if defined(BASALT_ROCM)

#include "basalt/kernels/iq_kernels.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

// the INT8 dot product, byte permute and lane exchanges below are RDNA3's too
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define G12_DOT 1
#endif

namespace basalt::kernels {
namespace {

typedef uint32_t G12U4 __attribute__((ext_vector_type(4), aligned(1)));   // 16 bytes at any address

__device__ __forceinline__ G12U4 g12_load16(const void* p) { return *(const __attribute__((address_space(1))) G12U4*) p; }

// The sum over the 8 lanes of a lane's group.
__device__ __forceinline__ float g12_sum8(float x) {
#if defined(G12_DOT)
    const auto swap = [](float v, auto m) {
        return __uint_as_float((uint32_t) __builtin_amdgcn_update_dpp((int) __float_as_uint(v), (int) __float_as_uint(v),
                                                                      0x160 + decltype(m)::value, 0xf, 0xf, true));
    };
    x += swap(x, std::integral_constant<int, 4>{});
    x += swap(x, std::integral_constant<int, 2>{});
    x += swap(x, std::integral_constant<int, 1>{});
#else
    for (int m = 4; m; m >>= 1) x += __shfl_xor_sync(0xffffffffffffffffULL, x, m);
#endif
    return x;
}

// Four E4M3 codes as FP32.
__device__ __forceinline__ void g12_e4m3x4(uint32_t w, float* v) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0), hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
    v[0] = lo[0], v[1] = lo[1], v[2] = hi[0], v[3] = hi[1];
#else
#pragma unroll
    for (int i = 0; i < 4; ++i, w >>= 8) v[i] = __uint_as_float((w & 0x80u) << 24 | (w & 0x7Fu) << 20) * 0x1p120f;
#endif
}

// Four E2M1 codes (the bytes' low nibbles) as int8 at twice their value: 0 1 2 3 4 6 8 12, and their negatives.
__device__ __forceinline__ uint32_t g12_e2m1x2(uint32_t x) {
    const uint32_t i = x & 0x07070707u, n = x >> 3 & 0x01010101u, neg = (n << 8) - n;
#if defined(G12_DOT)
    const uint32_t p = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, i), m = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, i);
#else
    uint32_t p = 0, m = 0;
    for (int b = 0; b < 32; b += 8) {
        const uint32_t v = (0x0C08060403020100ull >> (8 * (i >> b & 7))) & 0xffu;
        p |= v << b, m |= (0u - v & 0xffu) << b;
    }
#endif
    return (m & neg) | (p & ~neg);
}

__device__ __forceinline__ int g12_dot4(uint32_t a, uint32_t b, int c) {
#if defined(G12_DOT)
    return (int) __builtin_amdgcn_sudot4(true, a, true, b, (uint32_t) c, false);
#else
    for (int s = 0; s < 32; s += 8) c += (int) (int8_t) (a >> s) * (int) (int8_t) (b >> s);
    return c;
#endif
}

__device__ __forceinline__ float g12_scale(uint32_t s) { return __uint_as_float(s << 23); }   // UE8M0

// The sum over a wave: each group of 8 lanes', then the groups'.
__device__ __forceinline__ float g12_sum32(float x) {
    x = g12_sum8(x);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 8);
    return x + __shfl_xor_sync(0xffffffffffffffffULL, x, 16);
}

#if defined(BASALT_GFX11)
// RDNA3: E4M3 codes as FP16 pairs of 2^-8 their value (every code exact, the subnormals as FP16's own) and int8 activations as
// FP16 pairs, for the FP32 dot product of two: a third of the operations of a product at a time.
typedef _Float16 G11H2 __attribute__((ext_vector_type(2)));
typedef short G11S2 __attribute__((ext_vector_type(2)));
constexpr float kG11Codes = 256.0f;
__device__ __forceinline__ G11H2 g11_code_pair(uint32_t t) {   // the codes in the halves' high bytes
    const G11S2 h = __builtin_bit_cast(G11S2, t) >> (short) 1;
    return __builtin_bit_cast(G11H2, __builtin_bit_cast(uint32_t, h) & 0xBF80BF80u);
}
__device__ __forceinline__ void g11_codes(uint32_t w, G11H2* v) {   // 4 codes
    v[0] = g11_code_pair(__builtin_amdgcn_perm(0u, w, 0x010C000Cu)), v[1] = g11_code_pair(__builtin_amdgcn_perm(0u, w, 0x030C020Cu));
}
__device__ __forceinline__ void g11_acts(uint32_t x, G11H2* v) {   // 4 int8: 1024 + (x + 128) in the code bits, less 1152
    const uint32_t u = x ^ 0x80808080u;
    const G11H2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    v[0] = __builtin_bit_cast(G11H2, __builtin_amdgcn_perm(0x64u, u, 0x04010400u)) + off;
    v[1] = __builtin_bit_cast(G11H2, __builtin_amdgcn_perm(0x64u, u, 0x04030402u)) + off;
}
#endif

// y[c][r] = MXFP8 row r . Q8_1 column c, for 4 J rows a block and NC columns. AHEAD: a 128-K block's reads go out before the
// block before it is computed, which three columns and more need: their arithmetic outlasts a read. WIDE (n_in a multiple of
// 512): a wave takes J rows, its 4 lane groups a row's 4 consecutive blocks, so a row streams in order and the cache lines two
// blocks share are read once.
template <int NC, int J, bool AHEAD, bool WIDE>
__global__ void __launch_bounds__(32) g12_mxfp8_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                            float* __restrict__ Y, int n_in, int n_out, int ncols) {
    struct Read {
        G12U4 w[J], xi[NC];
        uint32_t sw[J], d[NC];
    };
    const int lane = threadIdx.x & 31, q = lane & 7, rl = lane >> 3;
    constexpr int RS = WIDE ? 1 : 4;   // rows a step of j
    const int row0 = (int) blockIdx.x * RS * J + (WIDE ? 0 : rl), col0 = (int) blockIdx.y * NC;
    const int nb = n_in / (WIDE ? 512 : 128);
    const size_t rb = (size_t) (n_in / 128) * 132, xw = (size_t) (n_in / 128) * 36;
    float acc[J][NC];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[j][c] = 0.0f;
    const auto read = [&](Read& k, int step) {
        const int b = WIDE ? 4 * step + rl : step;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const uint8_t* p = W + (size_t) (row0 + RS * j) * rb + (size_t) b * 132;
            k.w[j] = g12_load16(p + 4 + 16 * q);
            k.sw[j] = p[q >> 1];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint32_t* p = X + (size_t) min(col0 + c, ncols - 1) * xw + 9 * (4 * b + (q >> 1));
            k.xi[c] = g12_load16(p + 1 + 4 * (q & 1));
            k.d[c] = *reinterpret_cast<const uint16_t*>(p);
        }
    };
#if defined(BASALT_GFX11)
    const auto add = [&](const Read& k) {
        G11H2 x[NC][8];
        float d[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            d[c] = kG11Codes * __half2float(__ushort_as_half((uint16_t) k.d[c]));
#pragma unroll
            for (int i = 0; i < 4; ++i) g11_acts(k.xi[c][i], x[c] + 2 * i);
        }
#pragma unroll
        for (int j = 0; j < J; ++j) {
            G11H2 v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) g11_codes(k.w[j][i], v + 2 * i);
            const float s = g12_scale(k.sw[j]);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_fdot2(v[i], x[c][i], t, false);
                acc[j][c] = fmaf(s * d[c], t, acc[j][c]);
            }
        }
    };
#else
    const auto add = [&](const Read& k) {
        float x[NC][16];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float d = __half2float(__ushort_as_half((uint16_t) k.d[c]));
#pragma unroll
            for (int i = 0; i < 16; ++i) x[c][i] = (float) (int8_t) (k.xi[c][i >> 2] >> (8 * (i & 3))) * d;
        }
#pragma unroll
        for (int j = 0; j < J; ++j) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) g12_e4m3x4(k.w[j][i], v + 4 * i);
            const float s = g12_scale(k.sw[j]);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float t = v[0] * x[c][0];
#pragma unroll
                for (int i = 1; i < 16; ++i) t = fmaf(v[i], x[c][i], t);
                acc[j][c] = fmaf(s, t, acc[j][c]);
            }
        }
    };
#endif
    if constexpr (AHEAD) {
        Read k0, k1;
        read(k0, 0);
        int b = 1;
        for (; b + 1 < nb; b += 2) {
            read(k1, b);
            add(k0);
            read(k0, b + 1);
            add(k1);
        }
        if (b < nb) {
            read(k1, b);
            add(k0);
            add(k1);
        } else {
            add(k0);
        }
    } else {
        for (int b = 0; b < nb; ++b) {
            Read k;
            read(k, b);
            add(k);
        }
    }
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = WIDE ? g12_sum32(acc[j][c]) : g12_sum8(acc[j][c]);
            if ((WIDE ? lane : q) == 0 && col0 + c < ncols) Y[(size_t) (col0 + c) * n_out + row0 + RS * j] = v;
        }
}

// Listed rows, 8 a block: column c's rows list[c * cap + i], i < count[c], into Y[c * cap + i], the bits of
// g12_mxfp8_mmvq_kernel (the same sums in the same order).
template <bool WIDE>
__global__ void __launch_bounds__(32) g12_mxfp8_mmvq_rows_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X, int n_in,
                                                                 const int* __restrict__ list, const int* __restrict__ count, int cap,
                                                                 float* __restrict__ Y) {
    constexpr int J = WIDE ? 8 : 2, RS = WIDE ? 1 : 4;
    const int lane = threadIdx.x & 31, q = lane & 7, rl = lane >> 3, col = blockIdx.y, i0 = (int) blockIdx.x * 8 + (WIDE ? 0 : rl);
    if ((int) blockIdx.x * 8 >= count[col]) return;
    const int nb = n_in / 128;
    const size_t rb = (size_t) nb * 132;
    const uint8_t* w[J];
    float acc[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        w[j] = W + (size_t) list[(size_t) col * cap + i0 + RS * j] * rb;
        acc[j] = 0.0f;
    }
    const uint32_t* x0 = X + (size_t) col * nb * 36;
    for (int b = WIDE ? rl : 0; b < nb; b += WIDE ? 4 : 1) {
        const uint32_t* xp = x0 + 9 * (4 * b + (q >> 1));
        const G12U4 xi = g12_load16(xp + 1 + 4 * (q & 1));
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(xp)));
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const uint8_t* p = w[j] + (size_t) b * 132;
            const G12U4 c = g12_load16(p + 4 + 16 * q);
#if defined(BASALT_GFX11)
            G11H2 v[8], x[8];
            float t = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) g11_codes(c[i], v + 2 * i), g11_acts(xi[i], x + 2 * i);
#pragma unroll
            for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_fdot2(v[i], x[i], t, false);
            acc[j] = fmaf(g12_scale(p[q >> 1]) * (kG11Codes * d), t, acc[j]);
#else
            float v[16], t = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) g12_e4m3x4(c[i], v + 4 * i);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float x = (float) (int8_t) (xi[i >> 2] >> (8 * (i & 3))) * d;
                t = i == 0 ? v[0] * x : fmaf(v[i], x, t);
            }
            acc[j] = fmaf(g12_scale(p[q >> 1]), t, acc[j]);
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float v = WIDE ? g12_sum32(acc[j]) : g12_sum8(acc[j]);
        if ((WIDE ? lane : q) == 0) Y[(size_t) col * cap + i0 + RS * j] = v;
    }
}

inline void g12_mxfp8_mmvq(const uint8_t* w, const uint32_t* x, float* y, int n_in, int n_out, int ncols, hipStream_t s) {
    const auto go = [&](auto nc, auto j, auto ahead) {
        constexpr int NC = decltype(nc)::value, J = decltype(j)::value;
        if (n_in % 512 == 0) {
            g12_mxfp8_mmvq_kernel<NC, 2, decltype(ahead)::value, true><<<dim3((unsigned) (n_out / 2), (unsigned) ((ncols + NC - 1) / NC)),
                                                                          32, 0, s>>>(w, x, y, n_in, n_out, ncols);
            return;
        }
        g12_mxfp8_mmvq_kernel<NC, J, decltype(ahead)::value, false><<<dim3((unsigned) (n_out / (4 * J)), (unsigned) ((ncols + NC - 1) / NC)), 32, 0,
                                                              s>>>(w, x, y, n_in, n_out, ncols);
    };
    constexpr std::integral_constant<int, 2> j2{};
    constexpr std::integral_constant<int, 4> j4{};
    if (ncols == 1) go(std::integral_constant<int, 1>{}, j2, std::false_type{});
    else if (ncols == 2) go(std::integral_constant<int, 2>{}, j2, std::false_type{});
    else if (ncols == 3) go(std::integral_constant<int, 3>{}, j2, std::true_type{});
    else if (ncols == 4) go(std::integral_constant<int, 4>{}, j2, std::true_type{});
    else if (n_out <= 3072) go(std::integral_constant<int, 8>{}, j2, std::false_type{});
    else go(std::integral_constant<int, 8>{}, j4, std::false_type{});
}

// The dots of 16 MXFP4 rows (4 a lane group) of NB 32-value blocks at `w` with NC activation rows; lane q == 0 of a row's
// group gets the sums.
template <int NB, int NC>
__device__ __forceinline__ void g12_mxfp4_rows(const uint8_t* w, size_t rb, const uint8_t* const (&x)[NC], int q, int rl,
                                               float (&acc)[4][NC]) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[j][c] = 0.0f;
    for (int b = q; b < NB; b += 8) {
        G12U4 u[4], x0[NC], x1[NC];
        uint32_t su[4];
        float d[NC];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t* p = w + (size_t) (4 * j + rl) * rb + (size_t) b * 17;
            u[j] = g12_load16(p + 1);
            su[j] = *p;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint8_t* p = x[c] + (size_t) b * 36;
            x0[c] = g12_load16(p + 4), x1[c] = g12_load16(p + 20);
            d[c] = 0.5f * __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));   // the codes are doubled
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int s[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo = g12_e2m1x2(u[j][i]), hi = g12_e2m1x2(u[j][i] >> 4);
#pragma unroll
                for (int c = 0; c < NC; ++c) s[c] = g12_dot4(hi, x1[c][i], g12_dot4(lo, x0[c][i], s[c]));
            }
            const float sc = g12_scale(su[j]);
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[j][c] = fmaf(sc * d[c], (float) s[c], acc[j][c]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[j][c] = g12_sum8(acc[j][c]);
}

// The up rows (DOWN false: `ent` the entries' token rows in xq, out gate / up [entry][n_ff]) or the down rows (`ent` the
// entries' pairs, xq [entry], out [pair][n_embd]) of the window's experts on the card, 16 rows a block.
template <int NB, bool DOWN>
__global__ void __launch_bounds__(32) g12_mxfp4_expert_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent, const uint8_t* __restrict__ xq,
                                                              NativeExpertLayout L, float* __restrict__ gate,
                                                              float* __restrict__ out) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int lane = threadIdx.x & 31, q = lane & 7, rl = lane >> 3;
    const int R0 = 16 * (int) blockIdx.x;
    const bool second = !DOWN && R0 >= L.n_ff;
    const int r0 = second ? R0 - (int) L.n_ff : R0;
    const size_t rb = DOWN ? L.d_row : L.gu_row, ld = DOWN ? L.n_embd : L.n_ff;
    const size_t off = (DOWN ? L.down_off : second ? L.up_off : 0) + (size_t) r0 * rb;
    float* dst = DOWN || second ? out : gate;
    const auto run = [&](const uint8_t* w, int e, int n, auto nc) {
        constexpr int NC = decltype(nc)::value;
        const uint8_t* x[NC];
        float acc[4][NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int i = e + min(c, n - 1);
            x[c] = xq + (size_t) (DOWN ? i : ent[i]) * NB * 36;
        }
        g12_mxfp4_rows<NB, NC>(w, rb, x, q, rl, acc);
        if (q != 0) return;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= n) break;
            float* o = dst + (size_t) (DOWN ? ent[e + c] : e + c) * ld + r0 + rl;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[4 * j] = acc[j][c];
        }
    };
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* w = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + off;
        const int e1 = grp_start[g + 1];
        for (int e = grp_start[g]; e < e1; e += 4) {
            const int n = min(4, e1 - e);
            if (n == 1) run(w, e, n, std::integral_constant<int, 1>{});
            else if (n == 2) run(w, e, n, std::integral_constant<int, 2>{});
            else run(w, e, n, std::integral_constant<int, 4>{});
        }
    }
}

}  // namespace
}  // namespace basalt::kernels

#endif