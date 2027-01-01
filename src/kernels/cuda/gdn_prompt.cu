#include "hip/hip_runtime.h"
// src/kernels/cuda/gdn_prompt.cu - the prompt path's GDN (include/basalt/kernels/gdn_prompt.hpp): gates, conv, and the
// gated delta rule in chunks of 16 tokens on the tensor cores.
// Per chunk and key head, gdn_prepare_kernel convolves q/k and builds the L2-normalized BF16 q/k packet, and per value
// head the within-chunk solve (I + L)^-1 diag(beta), the decayed q.k products and the cumulative decays;
// gdn_chunk_kernel then convolves the values and carries the FP32 state across the chunks: prediction K S and history
// Q S (TF32 / BF16 MMA), the residual through the solve, the output, and S = decay S + K^T diag(suffix) Delta.
// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/gdn_prompt.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta
#include "basalt/prefill/i8_rows.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

// RDNA3 (gfx11): native f16 WMMA path for the recurrence (16-column-per-warp geometry, same C layout as gfx12).
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define GDN_R3 1
#endif

namespace basalt::kernels {
namespace {

constexpr int S = 128, HK = 16;
// the value-head counts this file runs, and the qkv channels they give
template <int HV> __host__ __device__ constexpr int conv_channels() { return 2 * HK * S + HV * S; }
constexpr int CK = 16;     // tokens per chunk
constexpr int NTH = 256;   // threads of the prepare kernel
constexpr float kLog2E = 1.4426950408889634f;

// q/k of one key head and chunk; shared by the key head's value heads
struct alignas(256) QkChunk {
    __hip_bfloat16 q[CK * S];
    __hip_bfloat16 k[CK * S];
};
// With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i).
struct alignas(256) Control {
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];   // exp(G_i)
    float suffix[CK];   // exp(G_last - G_i)
#ifdef BASALT_VOLTA
    // basalt-volta: flags[0] != 0 when the key head's q/k packet of this chunk holds FP16 codes of q, k times 2^14 (every
    // BF16 value exactly representable, checked); 0 when it holds the BF16 values (the emulated path reads them)
    uint32_t flags[4];
    uint32_t pad[28];
#else
    uint32_t pad[32];
#endif
};
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 2304, "packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }
__host__ __device__ constexpr int square_index(int row, int col) { return row * CK + (col ^ (((row >> 1) & 3) * 4)); }
// a 16 x 16 matrix in TF32 MMA A-fragment order: lane (row % 8, col % 8 / 2) holds, per 8 columns, (row, even col),
// (row + 8, even col), (row, odd col), (row + 8, odd col) as one 16-byte word (ninfer's control_fragment_index)
__host__ __device__ constexpr int fragment_index(int row, int col) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(GDN_R3)
    return row * CK + col;   // the gfx12 / gfx11 WMMA kernels read row-major; the portable matrix_x reads fragment layout
#else
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
#endif
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) {
    float y;
#if defined(BASALT_ROCM) && defined(__HIP_DEVICE_COMPILE__)
    // Single-instruction hardware exp2 (matches PTX ex2.approx.ftz.f32; avoids ROCm exp2f subnormal wrapper).
    // Verified on gfx1151: exact on 0, -0, -1, -100, -150, -inf -> 0.
    asm("v_exp_f32_e32 %0, %1" : "=v"(y) : "v"(x));
#else
    y = exp2f(x);
#endif
    return y;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    (out) = ::volta::cvt_bf16x2_f32((__float_as_uint(hi)), (__float_as_uint(lo)));
    return out;
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    ::volta::ldmatrix_x2<false>((r0), (r1), (a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    ::volta::ldmatrix_x4<false>((r0), (r1), (r2), (r3), (a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    ::volta::ldmatrix_x4<true>((r0), (r1), (r2), (r3), (a));
}
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(GDN_R3)
using gdn_f8_t = float __attribute__((ext_vector_type(8)));
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
using gdn_s8_t = short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gdn_f8_t gdn_wmma_bf16(gdn_s8_t a, gdn_s8_t b, gdn_f8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
// Gather 16x8 state/delta tile held in Volta acc layout (g = lane>>2, t = lane&3: rows g, g+8; cols 2t, 2t+1)
// into gfx1201 WMMA B fragment (lane l holds col c=l&15, k=8*(l>>4)+0..7).
__device__ __forceinline__ gdn_s8_t gdn_pack_b_wmma(const float (&s)[4], int lane) {
    const uint32_t p0 = pack_bf16x2(s[0], s[1]);
    const uint32_t p1 = pack_bf16x2(s[2], s[3]);
    const int c = lane & 15, hi = lane >> 4;
    const int src_t = (c >> 1) & 3;
    gdn_s8_t bf;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w0 = __shfl_sync(0xffffffffffffffffULL, p0, i * 4 + src_t);
        const uint32_t w1 = __shfl_sync(0xffffffffffffffffULL, p1, i * 4 + src_t);
        const uint32_t w = hi ? w1 : w0;
        const uint32_t b16 = (c < 8) ? ((c & 1) ? (w >> 16) : (w & 0xffffu)) : 0u;
        bf[i] = static_cast<short>(b16);
    }
    return bf;
}
// Scatter gfx1201 WMMA C fragment (lane l holds col c=l&15, rows 8*(l>>4)+0..7) back to Volta acc layout.
__device__ __forceinline__ void gdn_extract_c_wmma(gdn_f8_t v, float (&out)[4], int lane) {
    const int g = lane >> 2, t = lane & 3;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a0 = __shfl_sync(0xffffffffffffffffULL, v[i], 2 * t);
        const float a1 = __shfl_sync(0xffffffffffffffffULL, v[i], 2 * t + 1);
        const float a2 = __shfl_sync(0xffffffffffffffffULL, v[i], 16 + 2 * t);
        const float a3 = __shfl_sync(0xffffffffffffffffULL, v[i], 16 + 2 * t + 1);
        if (g == i) { r0 = a0; r1 = a1; r2 = a2; r3 = a3; }
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}
#endif
#if defined(GDN_R3)
// RDNA3 (gfx11) f16 WMMA (v_wmma_f32_16x16x16_f16): 16 halfs per lane.  A: participating lane (bit0 == bit4) holds
// the 16 k values of row lane>>1; B: lane L holds the 16 k values of column L&15; C: lane L element e is row
// 8*(L>>4) + e, column L&15 (the same C layout as the gfx12 path).
using gdn_h16_t = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ gdn_f8_t gdn_wmma_r3(gdn_h16_t a, gdn_h16_t b, gdn_f8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ gdn_f8_t gdn_zero8() { return gdn_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; }
__device__ __forceinline__ gdn_h16_t gdn_h16_from(uint4 lo, uint4 hi) {
    struct P { uint4 a, b; } p = {lo, hi};
    return __builtin_bit_cast(gdn_h16_t, p);
}
__device__ __forceinline__ uint4 gdn_shfl_xor16(uint4 v) {
    return make_uint4(__shfl_xor_sync(0xffffffffffffffffULL, v.x, 16), __shfl_xor_sync(0xffffffffffffffffULL, v.y, 16),
                      __shfl_xor_sync(0xffffffffffffffffULL, v.z, 16), __shfl_xor_sync(0xffffffffffffffffULL, v.w, 16));
}
// two values rounded to BF16 (as the BF16 products round them), times a power of two, as an FP16 pair; the FP16 grid is
// finer than BF16's over the normal range, so the code is exact except for values below FP16's normal range, whose
// rounding error is at most 2^-25 of the column scale (2^-40 of the column's largest |value|)
__device__ __forceinline__ unsigned gdn_pack_f16s(float x0, float x1, float sc0, float sc1) {
    const float b0 = __bfloat162float(__float2bfloat16_rn(x0)), b1 = __bfloat162float(__float2bfloat16_rn(x1));
    const __half2 h = __floats2half2_rn(b0 * sc0, b1 * sc1);
    return *reinterpret_cast<const unsigned*>(&h);
}
#endif

__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    ::volta::mma_16816_f32<true>((c[0]), (c[1]), (c[2]), (c[3]), (uint32_t) (a0), (uint32_t) (a1), (uint32_t) (a2), (uint32_t) (a3), (uint32_t) (b0), (uint32_t) (b1), (c[0]), (c[1]), (c[2]), (c[3]));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    ::volta::mma_1688_tf32((c[0]), (c[1]), (c[2]), (c[3]), (uint32_t) (a0), (uint32_t) (a1), (uint32_t) (a2), (uint32_t) (a3), (uint32_t) (b0), (uint32_t) (b1), (c[0]), (c[1]), (c[2]), (c[3]));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    ::volta::cp_async((smem_addr(dst)), (const void*) (src), 16, (bytes));
}
// FP32 or BF16 activations (a dense prompt chunk passes BF16 rows, a caller on the FP32 path FP32)
__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __hip_bfloat16* p) { return __bfloat162float(*p); }

// The 4-tap causal conv + SiLU of one channel at token t from its inputs t-3 .. t (the history before the call's first
// token), rounded as the activations are stored: the conv runs inside the kernels that read its output.
__device__ __forceinline__ float round_as(float v, const float*) { return v; }
__device__ __forceinline__ float round_as(float v, const __hip_bfloat16*) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <class In>
__device__ __forceinline__ float conv_silu(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return round_as(s / (1.0f + __expf(-s)), (const In*) nullptr);
}

template <int G> struct PrepareShared {
    QkChunk qk;
    Control control[G];
    float gram[2][CK * CK];   // K K^T and Q K^T before the decays
    float prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    float inv[G][CK * CK];   // (I + L)^-1, square layout
    float sumsq[NTH / 32][CK];   // the q (warps 0 .. 3) and k (4 .. 7) rows' squares, per warp
#ifdef BASALT_VOLTA
    // basalt-volta: the FP16 codes of q, k times 2^14 (the packet the recurrence reads when every one is exact), in qk's
    // layout: the Gram products take them straight to the tensor cores
    alignas(16) __half hq[CK * S];
    __half hk[CK * S];
#endif
};

// Block (chunk, key head): a thread per q/k channel of the head for the conv and norm.  The q/k conv, norm and Gram
// products once per key head, then the control of each of its value heads (qh, qh + 16, ...).
template <class In, int HV>
__global__ void __launch_bounds__(NTH, 2) gdn_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv,
                                                             const float* __restrict__ conv_w,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float eps, int T,
                                                             QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
    constexpr int C = conv_channels<HV>(), G = HV / HK;
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = chunk * CK, length = min(CK, T - start);
#ifdef BASALT_VOLTA
    bool inexact = false;
#endif
    // the conv: thread = channel (q for warps 0 .. 3, k for 4 .. 7), sliding down the chunk's rows
    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    const auto input = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? ld1(qkv + (int64_t) (start + r) * C + ch) : 0.0f;
        v[r] = r < length ? conv_silu<In>(x0, x1, x2, x, w) : 0.0f;
        x0 = x1; x1 = x2; x2 = x;
    }
    // each row's L2 norm over the head's 128 channels: warp sums, then the four warps of q (k)
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < S ? 0 : 4;
        __hip_bfloat16* dst = tid < S ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv = rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + eps);
            const __hip_bfloat16 b = __float2bfloat16_rn(v[r] * inv);
            dst[vector_index(r, col)] = b;
#ifdef BASALT_VOLTA
            // exact as FP16 after the power-of-two prescale 2^14 (x * 2^14 is exact in FP32; the FP16 code must give it back)
            const float xs = __bfloat162float(b) * 16384.0f;
            const __half hc = __float2half_rn(xs);
            inexact |= __half2float(hc) != xs;
            (tid < S ? sm.hq : sm.hk)[vector_index(r, col)] = hc;
#endif
        }
    }
    if (tid < 32)
#pragma unroll
        for (int j = 0; j < G; ++j) {
#ifdef BASALT_VOLTA
            if (tid < 28) sm.control[j].pad[tid] = 0;
            else sm.control[j].flags[tid - 28] = 0;
#else
            sm.control[j].pad[tid] = 0;
#endif
        }
    // the decays of value head qh + 16 j, lanes 16 j .. 16 j + 15
    if (tid < CK * G) {
        const int j = tid / CK, i = tid % CK, head = qh + j * HK;
        const int live = min(32, CK * G - 32 * warp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t off = (int64_t) (start + i) * HV + head;
        float g = i < length ? gate[off] : 0.0f;
        sm.beta[j][i] = i < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        sm.control[j].prefix[i] = ex2(g * kLog2E);
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2((last - g) * kLog2E);
    }
#if defined(__gfx1200__) || defined(__gfx1201__)
    (void) inexact;
    __syncthreads();
    const bool f16_packet = false;
    if (tid < G) sm.control[tid].flags[0] = 0u;
#elif defined(BASALT_VOLTA)
#ifdef GDN_R3
    // gfx11: the packet always holds the 2^14-scaled FP16 codes (q/k are L2-normalized, |x| <= 1, so no overflow;
    // values below FP16's normal range round within 2^-40 of the row's largest |value|)
    (void) inexact;
    __syncthreads();
    const bool f16_packet = true;
#else
    const bool f16_packet = __syncthreads_or(inexact) == 0;
#endif
    if (tid < G) sm.control[tid].flags[0] = f16_packet ? 1u : 0u;
#else
    __syncthreads();
#endif
    // K K^T (warp 0) and Q K^T (warp 1) from the BF16 q/k the recurrence reads
#ifdef BASALT_VOLTA
    // basalt-volta: from their exact FP16 codes on the tensor cores (m8n8k4: products exact, FP32 sums truncating as the
    // owner approved), the sums times 2^-28 (exact); the emulated BF16 products when a code is not exact.  Quad pair qp
    // of lane (hf, qp, li) takes rows hf * 8 + (qp & 1) * 4 + li of A and of K a k4 step (src/prefill/i8_gemm.cu's map).
    if (f16_packet) {
        if (tid < 64) {
            const __half* a = tid < 32 ? sm.hk : sm.hq;
#if defined(GDN_R3)
            // gfx11: the FP16 codes on the native f16 WMMA (16x16x16, f32 sums), times 2^-28
            const __half* b = sm.hk;
            const int hi = lane >> 4, id16 = lane & 15;
            const bool apart = (((lane ^ (lane >> 4)) & 1) == 0);
            const int arow = lane >> 1;
            gdn_f8_t acc = gdn_zero8();
#pragma unroll
            for (int off = 0; off < S; off += 16) {
                gdn_h16_t af = gdn_h16_from(make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0));
                if (apart) {
                    const int ia = vector_index(arow, off);
                    af = gdn_h16_from(*reinterpret_cast<const uint4*>(a + ia), *reinterpret_cast<const uint4*>(a + (ia ^ 8)));
                }
                const int ib = vector_index(id16, off);
                const gdn_h16_t bf =
                    gdn_h16_from(*reinterpret_cast<const uint4*>(b + ib), *reinterpret_cast<const uint4*>(b + (ib ^ 8)));
                acc = gdn_wmma_r3(af, bf, acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
                sm.gram[warp][(8 * hi + i) * CK + id16] = acc[i] * (1.0f / 268435456.0f);
#else
            const int qp = (lane >> 2) & 3, hf = lane >> 4, li = lane & 3;
            const int ra = hf * 8 + (qp & 1) * 4 + li, rb = hf * 8 + (qp >> 1) * 4 + li;
            float acc[8] = {};
#pragma unroll
            for (int k0 = 0; k0 < S; k0 += 4) {
                const uint2 x = *reinterpret_cast<const uint2*>(a + vector_index(ra, k0));
                const uint2 y = *reinterpret_cast<const uint2*>(sm.hk + vector_index(rb, k0));
                ::volta_hmma::hmma884(acc, x.x, x.y, y.x, y.y);
            }
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                const int r = hf * 8 + (qp & 1) * 4 + (lane & 1) + (x & 2), c = ((x >> 2) & 1) * 8 + (qp >> 1) * 4 + (lane & 2) + (x & 1);
                sm.gram[warp][r * CK + c] = acc[x] * (1.0f / 268435456.0f);
            }
#endif
        }
    } else
#endif
    if (tid < 64) {
#if defined(__gfx1200__) || defined(__gfx1201__)
        const __hip_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        const int id16 = lane & 15, hi = lane >> 4;
        gdn_f8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            const gdn_s8_t af = *reinterpret_cast<const gdn_s8_t*>(a + vector_index(id16, off + 8 * hi));
            const gdn_s8_t bf = *reinterpret_cast<const gdn_s8_t*>(sm.qk.k + vector_index(id16, off + 8 * hi));
            acc = gdn_wmma_bf16(af, bf, acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sm.gram[warp][(8 * hi + i) * CK + id16] = acc[i];
#else
        const __hip_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1], smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n], af[0], af[1], af[2], af[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                sm.gram[warp][r * CK + c] = acc[n][i];
            }
#endif
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        // no exponential above the diagonal: the gate sums can be large negatives
        const float decay = r >= c ? ex2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[fragment_index(r, c)] = r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f;
    }
    __syncthreads();
    // forward substitution for (I + L)^-1, warp j for value head j, one column per lane
    if (warp < G) {
        const int c = lane & 15;
        const float* lower = sm.lower[warp];
        float* solve = sm.inv[warp];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v = fmaf(-lower[r * CK + j], solve[square_index(j, c)], v);
            if (lane < 16) solve[square_index(r, c)] = v;
            __syncwarp();
        }
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        sm.control[j].solve[fragment_index(r, c)] = sm.inv[j][square_index(r, c)] * sm.beta[j][c];
    }
    __syncthreads();
    const int chunks = (T + CK - 1) / CK;
    constexpr int CW = (int) (sizeof(Control) / 16);
    for (int e = tid; e < G * CW; e += NTH) {
        const int j = e / CW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[e % CW] =
            reinterpret_cast<const uint4*>(&sm.control[j])[e % CW];
    }
    uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
    const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#ifdef BASALT_VOLTA
    if (f16_packet) {   // the codes the norm stored (hq then hk: the packet's q then k)
        static_assert(sizeof(sm.hq) + sizeof(sm.hk) == sizeof(QkChunk), "");
        const uint4* hq4 = reinterpret_cast<const uint4*>(sm.hq);
        const uint4* hk4 = reinterpret_cast<const uint4*>(sm.hk);
        constexpr int NQ = (int) (sizeof(sm.hq) / 16);
#pragma unroll
        for (int i = tid; i < (int) (sizeof(QkChunk) / 16); i += NTH) qd[i] = i < NQ ? hq4[i] : hk4[i - NQ];
        return;
    }
#endif
#pragma unroll
    for (int i = tid; i < (int) (sizeof(QkChunk) / 16); i += NTH) qd[i] = qs4[i];
}

// ---------------------------------------------------------------- the recurrence
// Block (value head, DV-column stripe): DV / 8 consumer warps, warp w owning value columns 8 w .. 8 w + 7 of the
// stripe and all 128 key rows of the state in its MMA accumulators, and one producer warp that streams the chunks
// through a ring of stages (the q/k and control packets by cp.async, the values through the conv).  A consumer never
// waits on another: the state goes from accumulator to MMA operand by movmatrix transposes and the 16 x 16 products
// gather their operand rows by shuffles, so a chunk has no block barrier.  The stripe width comes from a cost model
// of the 5090 (pick_stripe).  Pipeline, warp-local state and stripe cost model adapted from ninfer (Neroued and
// contributors), src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/chunk_recurrence.cuh and
// recurrence/rtx5090/plan.cpp, Apache-2.0: see THIRD_PARTY_LICENSES.
#if defined(BASALT_ROCM)
constexpr int ST = 2;   // double-buffered ring stages (leaves room in 64 KiB LDS for FP32 state -> 0 B spill!)
#else
constexpr int ST = 4;   // ring stages
#endif
struct alignas(16) QkTile {
    __hip_bfloat16 q[CK * S];
    __hip_bfloat16 k[CK * S];
};
struct alignas(16) ControlTile {   // Control without its padding
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];
    float suffix[CK];
#ifdef BASALT_VOLTA
    uint32_t flags[4];
#endif
};
#ifdef BASALT_VOLTA
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == 2192, "tile sizes");
#else
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == 2176, "tile sizes");
#endif
template <class In, int DV> struct alignas(16) Stage {
    QkTile qk;
    ControlTile control;
    In value[CK * DV];   // the stripe's conv inputs, [token][column] swizzled by value_index
#ifdef BASALT_ROCM   // not the device's macro: the host sizes the shared memory from this struct
    alignas(16) __hip_bfloat16 k_t[S * CK];   // K^T[key][t] for ds_load_b128 in step2
#endif
};
template <class In, int DV> struct ChunkShared {
#ifdef BASALT_ROCM   // the barriers first: they stay under 32 KiB
    uint64_t full[ST], empty[ST];
    Stage<In, DV> stage[ST];
#else
    Stage<In, DV> stage[ST];
    uint64_t full[ST], empty[ST];
#endif
};
// a warp's float2 reads of 8 rows x its 8 columns spread over the banks
template <int DV> __device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (DV >= 32) return row * DV + (col ^ ((row & 3) * 8));
    else if constexpr (DV == 16) return row * DV + (col ^ (((row >> 1) & 1) * 8));
    else return row * DV + col;
}

__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    ::volta::mbar_init((smem_addr(b)), (count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
    ::volta::mbar_wait_parity((smem_addr(b)), (parity));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    ::volta::mbar_arrive((smem_addr(b)));
}
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
    ::volta::mbar_arrive((smem_addr(b)));
}
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    v = ::volta::movmatrix_trans(pair);  // basalt-volta
    return v;
}
// The 8 x 8 transpose of an accumulator pair, FP32 kept: the two 16-bit halves move separately.  Lane (g, t) holding
// X[g][2t], X[g][2t+1] gets X[2t][g] (lo) and X[2t+1][g] (hi).
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = movmatrix_t(__byte_perm(a, b, 0x5410)), high = movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}

__device__ __forceinline__ void load_bf16_a(const __hip_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __hip_bfloat16* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] x X[16 x 8], X in accumulator layout (lane (g, t): rows g and g + 8, columns 2t and 2t + 1),
// M in TF32 A-fragment order (fragment_index).  The B operand is X transposed with FP32 kept, the inner coordinate in
// the order 2t, 2t + 1 that M's fragments follow.
__device__ __forceinline__ void matrix_x(float (&acc)[4], const float* m, const float (&x)[4], int lane) {
#ifdef BASALT_VOLTA
    // basalt-volta: on the CUDA cores, the emulated TF32 MMA's arithmetic bit for bit (TF32 operands, FP32 fmaf in the
    // order of M's columns 0 .. 15), without the transposes and the MMA emulation's shuffles: lane (g, t) gathers
    // X[j][2t], X[j][2t + 1] for all 16 rows j and reads rows g, g + 8 of M as 16-byte fragment words.
    const int g = lane >> 2, t = lane & 3;
#pragma unroll 1
    for (int cb = 0; cb < 2; ++cb) {
        const float xlo = cb == 0 ? x[0] : x[2];
        const float xhi = cb == 0 ? x[1] : x[3];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int j0 = 2 * p, j1 = 2 * p + 1;
            const float xs00 = ::volta::tf32(__float_as_uint(__shfl_sync(0xffffffffffffffffULL, xlo, j0 * 4 + t)));
            const float xs01 = ::volta::tf32(__float_as_uint(__shfl_sync(0xffffffffffffffffULL, xhi, j0 * 4 + t)));
            const float xs10 = ::volta::tf32(__float_as_uint(__shfl_sync(0xffffffffffffffffULL, xlo, j1 * 4 + t)));
            const float xs11 = ::volta::tf32(__float_as_uint(__shfl_sync(0xffffffffffffffffULL, xhi, j1 * 4 + t)));
            const float4 f = *reinterpret_cast<const float4*>(m + (cb * 32 + g * 4 + p) * 4);
            const float r0 = ::volta::tf32(__float_as_uint(f.x)), r8 = ::volta::tf32(__float_as_uint(f.y));
            const float s0 = ::volta::tf32(__float_as_uint(f.z)), s8 = ::volta::tf32(__float_as_uint(f.w));
            acc[0] = fmaf(r0, xs00, acc[0]); acc[1] = fmaf(r0, xs01, acc[1]);
            acc[2] = fmaf(r8, xs00, acc[2]); acc[3] = fmaf(r8, xs01, acc[3]);
            acc[0] = fmaf(s0, xs10, acc[0]); acc[1] = fmaf(s0, xs11, acc[1]);
            acc[2] = fmaf(s8, xs10, acc[2]); acc[3] = fmaf(s8, xs11, acc[3]);
        }
    }
#else
    float lo0, hi0, lo1, hi1;
    transpose_fp32(x[0], x[1], lo0, hi0);
    transpose_fp32(x[2], x[3], lo1, hi1);
    const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4), a1 = *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
    mma_tf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0), __float_as_uint(hi0));
    mma_tf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1), __float_as_uint(hi1));
#endif
}

#ifdef BASALT_VOLTA
// ---- basalt-volta: the consumer's BF16 products on Volta's tensor cores (mma.sync.m8n8k4, HMMA.884).
// Exactness: every operand is a BF16 value (8 significant bits) times a power of two, coded in FP16 (11 bits), so the
// codes are the values exactly when they fall in FP16's range: q/k carry 2^14 (checked per chunk in the prepare kernel,
// the packet's flags[0]), the state and Delta a power of two per value column from the column's largest |value| (checked
// per element: the FP16 code times the inverse power must give the BF16 value back).  The tensor core multiplies codes
// exactly and adds in FP32 (truncating, owner-approved); the sums are scaled back by the inverse powers, exact in FP32.
// A warp whose column does not fit (more than ~32 binades of spread, NaN/Inf) takes the emulated BF16 products for that
// product of that chunk, with the same operand values (the FP16 q/k codes decode back to the BF16 values exactly).
__device__ __forceinline__ float pow2f(int e) { return __uint_as_float((unsigned) (127 + e) << 23); }   // |e| <= 126
// the column's power of two: its largest |BF16 value| (bits of the largest |FP32| before rounding) lands in [2^15, 2^16)
__device__ __forceinline__ int col_shift(unsigned max_abs_bits) {
    const unsigned b = (unsigned) __bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float(max_abs_bits))) << 16;
    if (b == 0) return 0;
    const int eb = (int) (b >> 23);
    if (eb == 0) return 100;
    return min(100, max(-100, 15 - (eb - 127)));
}
__device__ __forceinline__ unsigned abs_bits(float x) { return __float_as_uint(x) & 0x7fffffffu; }
// x0, x1 rounded to BF16 as pack_bf16x2 does, times the column powers, as an FP16 pair; bad when not exact
__device__ __forceinline__ unsigned pack_f16s(float x0, float x1, float sc0, float sc1, float inv0, float inv1, bool& bad) {
    const float b0 = __bfloat162float(__float2bfloat16_rn(x0)), b1 = __bfloat162float(__float2bfloat16_rn(x1));
    const __half2 h = __floats2half2_rn(b0 * sc0, b1 * sc1);
    bad |= (__low2float(h) * inv0 != b0) | (__high2float(h) * inv1 != b1);
    return *reinterpret_cast<const unsigned*>(&h);
}
// an FP16 q/k code pair back to the BF16 pair it codes (exact)
__device__ __forceinline__ unsigned f16q_to_bf16(unsigned u) {
    const __half2 h = *reinterpret_cast<const __half2*>(&u);
    const float lo = __low2float(h) * (1.0f / 16384.0f), hi = __high2float(h) * (1.0f / 16384.0f);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}
__device__ __forceinline__ void f16q_to_bf16(unsigned (&a)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = f16q_to_bf16(a[i]);
}
// K S and Q S of one 16-key tile, A straight from the FP16 packet: lane (g, t) is the m8n8k4 A row of token
// g + 8 (t / 2) and reads its 16 codes as two 16-byte words; instruction s takes k = 2s, 2s + 1 (word s of the first)
// and 2 (s ^ 1) + 8, + 9 (word s ^ 1 of the second), as volta_hmma's m16n8k16 form does.  The B shuffles serve both.
__device__ __forceinline__ unsigned word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void hmma_dual(float (&c1)[4], float (&c2)[4], const uint4& k_lo, const uint4& k_hi,
                                          const uint4& q_lo, const uint4& q_hi, unsigned b0, unsigned b1, int lane) {
    const int t = lane & 3, h = lane >> 4;
    const uint32_t odd = t & 1;
    const int nb = ((t & 1) + 4 * (t >> 1) + 2 * h) * 4;
    float x[8] = {c1[0], c1[1], c1[2], c1[3], c1[0], c1[1], c1[2], c1[3]};
    float y[8] = {c2[0], c2[1], c2[2], c2[3], c2[0], c2[1], c2[2], c2[3]};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t y0 = __shfl_sync(0xffffffffffffffffULL, b0, nb + s), y1 = __shfl_sync(0xffffffffffffffffULL, b1, nb + (s ^ 1));
        ::volta_hmma::hmma884(x, word(k_lo, s), word(k_hi, s ^ 1), y0, y1);
        ::volta_hmma::hmma884(y, word(q_lo, s), word(q_hi, s ^ 1), y0, y1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c1[i] = ::volta_hmma::self(odd, x[4 + i], x[i]);
        c2[i] = ::volta_hmma::self(odd, y[4 + i], y[i]);
    }
}
// K^T Delta of one 16-key tile into u (zeroed): lane (g, t) is the A row of key key0 + g + 8 (t / 2), its 16 token codes
// read as halves down the packet's column and paired; k order as hmma_dual's.
__device__ __forceinline__ void hmma_kt(float (&u)[4], const __half* k, int key, unsigned b0, unsigned b1, int lane) {
    const int t = lane & 3, h = lane >> 4;
    const uint32_t odd = t & 1;
    const int nb = ((t & 1) + 4 * (t >> 1) + 2 * h) * 4;
    const unsigned short* kk = reinterpret_cast<const unsigned short*>(k);
    unsigned a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        a[i] = (unsigned) kk[vector_index(2 * i, key)] | ((unsigned) kk[vector_index(2 * i + 1, key)] << 16);
    float x[8] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t y0 = __shfl_sync(0xffffffffffffffffULL, b0, nb + s), y1 = __shfl_sync(0xffffffffffffffffULL, b1, nb + (s ^ 1));
        ::volta_hmma::hmma884(x, a[s], a[4 + (s ^ 1)], y0, y1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] = ::volta_hmma::self(odd, x[4 + i], x[i]);
}
// the column maxima of a lane's columns 2t, 2t + 1 over the warp's rows (lanes g = 0 .. 7)
__device__ __forceinline__ void col_max(unsigned& m0, unsigned& m1) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        m0 = max(m0, (unsigned) __shfl_xor_sync(0xffffffffffffffffULL, m0, o));
        m1 = max(m1, (unsigned) __shfl_xor_sync(0xffffffffffffffffULL, m1, o));
    }
}
#endif

// The producer only copies: the q/k and control packets and the stripe's raw value rows (zero past T).
template <class In, int HV, int DV>
__device__ __forceinline__ void produce(ChunkShared<In, DV>& sm, const In* __restrict__ qkv, const QkChunk* __restrict__ qk,
                                        const Control* __restrict__ ctl, int head, int vstart, int chunks, int T, int lane) {
    constexpr int C = conv_channels<HV>();
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);   // 16-byte pieces a row, values a piece
    const QkChunk* qsrc = qk + (int64_t) (head % HK) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + 2 * HK * S + head * S + vstart;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        Stage<In, DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(QkTile) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs + i, 16);
#pragma unroll
        for (int i = lane; i < CK * PER_ROW; i += 32) {
            const int row = i / PER_ROW, col = (i % PER_ROW) * EL, t = chunk * CK + row;
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < T ? t : 0) * C + col, t < T ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}
#ifdef BASALT_VOLTA
// basalt-volta: the producer without cp.async.  The emulated cp.async is a load then a shared store behind a memory
// clobber, so the loads of a chunk ran one global latency after another; here each lane issues a batch of 16-byte
// loads before storing any, and the lanes' 32 arrivals on the full barrier are one update after a warp sync.
template <class In, int HV, int DV>
__device__ __forceinline__ void produce_volta(ChunkShared<In, DV>& sm, const In* __restrict__ qkv, const QkChunk* __restrict__ qk,
                                              const Control* __restrict__ ctl, int head, int vstart, int chunks, int T, int lane) {
    constexpr int C = conv_channels<HV>();
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);
    constexpr int NQ = (int) (sizeof(QkTile) / 16), NC = (int) (sizeof(ControlTile) / 16), NV = CK * PER_ROW;
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int N = NQ + NC + NV, PER = (N + 31) / 32, B = 4;
#else
    constexpr int N = NQ + NC + NV, PER = (N + 31) / 32, B = 8;
#endif
    const QkChunk* qsrc = qk + (int64_t) (head % HK) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + 2 * HK * S + head * S + vstart;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        Stage<In, DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int b0 = 0; b0 < PER; b0 += B) {
            uint4 v[B];
#pragma unroll
            for (int j = 0; j < B; ++j) {
                const int i = lane + 32 * (b0 + j);
                v[j] = make_uint4(0, 0, 0, 0);
                if (b0 + j < PER && i < N) {
                    if (i < NQ) v[j] = __ldg(qs + i);
                    else if (i < NQ + NC) v[j] = __ldg(cs + (i - NQ));
                    else {
                        const int k = i - NQ - NC, row = k / PER_ROW, col = (k % PER_ROW) * EL, t = chunk * CK + row;
                        if (t < T) v[j] = __ldg(reinterpret_cast<const uint4*>(vsrc + (int64_t) t * C + col));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < B; ++j) {
                const int i = lane + 32 * (b0 + j);
                if (b0 + j < PER && i < N) {
                    if (i < NQ) qd[i] = v[j];
                    else if (i < NQ + NC) cd[i - NQ] = v[j];
                    else {
                        const int k = i - NQ - NC, row = k / PER_ROW, col = (k % PER_ROW) * EL;
                        *reinterpret_cast<uint4*>(st.value + value_index<DV>(row, col)) = v[j];
                    }
                }
            }
        }
#if defined(GDN_R3) || defined(__gfx1200__) || defined(__gfx1201__)
        __syncwarp();
        {
            const int cb = lane & 15, hi = lane >> 4;
            const uint32_t sel = hi ? 0x07060302u : 0x05040100u;
            uint32_t* ktd = reinterpret_cast<uint32_t*>(st.k_t);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int row = 2 * p + hi;
                const uint4 v = *reinterpret_cast<const uint4*>(st.qk.k + vector_index(row, cb * 8));
                const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t o = __shfl_xor_sync(0xffffffffffffffffULL, w[j], 16);
                    const uint32_t a = hi ? o : w[j];
                    const uint32_t b = hi ? w[j] : o;
                    const int key = cb * 8 + 2 * j + hi;
                    ktd[key * (CK / 2) + p] = __builtin_amdgcn_perm(b, a, sel);
                }
            }
        }
#endif
        __threadfence_block();
        __syncwarp();
        if (lane == 0) ::volta::mbar_update(smem_addr(&sm.full[slot]), 32, 0);
    }
}
#endif

__device__ __forceinline__ float2 ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ld2(const __hip_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(p)); }

// The consumers convolve their own values: lane (g, t) the rows g and g + 8 of its columns 2t, 2t + 1, from the rows
// g - 3 .. g and g + 5 .. g + 8; the rows before the chunk are the previous chunk's 13 .. 15 (lanes g = 5 .. 7 keep
// their row g + 8), or the history before the first.
template <class In, int HV, int DV>
__device__ __forceinline__ void consume(ChunkShared<In, DV>& sm, float* __restrict__ state, const float* __restrict__ hist,
                                        const float* __restrict__ conv_w, __hip_bfloat16* __restrict__ y, int head, int vstart,
                                        int chunks, int T, int warp, int lane) {
    constexpr int MT = S / 16;   // key tiles
#if defined(__gfx1200__) || defined(__gfx1201__)
    // GFX12 16-column-per-warp WMMA path:
    // Each consumer warp owns 16 value columns (id16 = lane & 15) and 8 rows per half-warp (hi = lane >> 4).
    // State st[MT] (64 VGPRs/lane) stays in exact WMMA B/C layout across chunks: 0 LDS state traffic, 100% WMMA util.
    const int id16 = lane & 15, hi = lane >> 4, rbase = 8 * hi;
    const size_t rs = (size_t) HV * S;
    const float scale = rsqrtf((float) S);
    const int col = warp * 16 + id16;
    const int v_wmma = head * S + vstart + col;
    gdn_f8_t st[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            st[m][i] = state[(size_t) (m * 16 + rbase + i) * rs + v_wmma];
    }
    const int ch = 2 * HK * S + head * S + vstart + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    float prev0 = hist[ch * 3 + 0];
    float prev1 = hist[ch * 3 + 1];
    float prev2 = hist[ch * 3 + 2];
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        mbar_wait(&sm.full[slot], (chunk / ST) & 1);
        const Stage<In, DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;
        gdn_f8_t pv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        gdn_f8_t hv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int m = 0; m < MT; ++m) {
            const gdn_s8_t ka = *reinterpret_cast<const gdn_s8_t*>(sg.qk.k + vector_index(id16, m * 16 + rbase));
            const gdn_s8_t qa = *reinterpret_cast<const gdn_s8_t*>(sg.qk.q + vector_index(id16, m * 16 + rbase));
            const __hip_bfloat162 b0 = __floats2bfloat162_rn(st[m][0], st[m][1]);
            const __hip_bfloat162 b1 = __floats2bfloat162_rn(st[m][2], st[m][3]);
            const __hip_bfloat162 b2 = __floats2bfloat162_rn(st[m][4], st[m][5]);
            const __hip_bfloat162 b3 = __floats2bfloat162_rn(st[m][6], st[m][7]);
            const uint4 u = make_uint4(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
                                       *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
            const gdn_s8_t bf = *reinterpret_cast<const gdn_s8_t*>(&u);
            pv = gdn_wmma_bf16(ka, bf, pv);
            hv = gdn_wmma_bf16(qa, bf, hv);
        }
        float x0, x1, x2;
        if (hi == 0) {
            x0 = prev0; x1 = prev1; x2 = prev2;
        } else {
            x0 = ld1(sg.value + value_index<DV>(5, col));
            x1 = ld1(sg.value + value_index<DV>(6, col));
            x2 = ld1(sg.value + value_index<DV>(7, col));
        }
        float r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = ld1(sg.value + value_index<DV>(rbase + i, col));
            const float vi = (chunk * CK + rbase + i < T) ? conv_silu<In>(x0, x1, x2, x, w) : 0.0f;
            x0 = x1; x1 = x2; x2 = x;
            r[i] = vi - p.prefix[rbase + i] * pv[i];
        }
        if (hi == 0) {
            prev0 = ld1(sg.value + value_index<DV>(13, col));
            prev1 = ld1(sg.value + value_index<DV>(14, col));
            prev2 = ld1(sg.value + value_index<DV>(15, col));
        }
        // Delta = solve R (lower-triangular 16x16, row-major)
        float r_lo[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) r_lo[k] = __shfl_xor_sync(0xffffffffffffffffULL, r[k], 16);
        float d[8];
        if (hi == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* srow = p.solve + i * CK;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k <= i; ++k) acc = fmaf(srow[k], r[k], acc);
                d[i] = acc;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* srow = p.solve + (8 + i) * CK;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) acc = fmaf(srow[k], r_lo[k], acc);
#pragma unroll
                for (int k = 0; k <= i; ++k) acc = fmaf(srow[8 + k], r[k], acc);
                d[i] = acc;
            }
        }
        // out = diag(prefix) Q S + mqk Delta (lower-triangular 16x16, row-major)
        float d_lo[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) d_lo[k] = __shfl_xor_sync(0xffffffffffffffffULL, d[k], 16);
        if (hi == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* mrow = p.mqk + i * CK;
                float acc = hv[i] * p.prefix[i];
#pragma unroll
                for (int k = 0; k <= i; ++k) acc = fmaf(mrow[k], d[k], acc);
                const int t0 = chunk * CK + i;
                if (t0 < T) y[((int64_t) t0 * HV + head) * S + vstart + col] = __float2bfloat16_rn(acc * scale);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* mrow = p.mqk + (8 + i) * CK;
                float acc = hv[i] * p.prefix[8 + i];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc = fmaf(mrow[k], d_lo[k], acc);
#pragma unroll
                for (int k = 0; k <= i; ++k) acc = fmaf(mrow[8 + k], d[k], acc);
                const int t0 = chunk * CK + 8 + i;
                if (t0 < T) y[((int64_t) t0 * HV + head) * S + vstart + col] = __float2bfloat16_rn(acc * scale);
            }
        }
        // S = decay S + K^T diag(suffix) Delta
        const __hip_bfloat162 db0 = __floats2bfloat162_rn(d[0] * p.suffix[rbase + 0], d[1] * p.suffix[rbase + 1]);
        const __hip_bfloat162 db1 = __floats2bfloat162_rn(d[2] * p.suffix[rbase + 2], d[3] * p.suffix[rbase + 3]);
        const __hip_bfloat162 db2 = __floats2bfloat162_rn(d[4] * p.suffix[rbase + 4], d[5] * p.suffix[rbase + 5]);
        const __hip_bfloat162 db3 = __floats2bfloat162_rn(d[6] * p.suffix[rbase + 6], d[7] * p.suffix[rbase + 7]);
        const uint4 dbu = make_uint4(*reinterpret_cast<const unsigned*>(&db0), *reinterpret_cast<const unsigned*>(&db1),
                                     *reinterpret_cast<const unsigned*>(&db2), *reinterpret_cast<const unsigned*>(&db3));
        const gdn_s8_t db = *reinterpret_cast<const gdn_s8_t*>(&dbu);
        const float decay = p.prefix[CK - 1];
        const short* kt = reinterpret_cast<const short*>(sg.k_t);
#pragma unroll 2
        for (int m = 0; m < MT; ++m) {
            const gdn_s8_t ka = *reinterpret_cast<const gdn_s8_t*>(kt + (m * 16 + id16) * CK + rbase);
            st[m] = gdn_wmma_bf16(ka, db, st[m] * decay);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            state[(size_t) (m * 16 + rbase + i) * rs + v_wmma] = st[m][i];
    }
#elif defined(GDN_R3)
    // RDNA3 (gfx11): 16 value columns per warp, native f16 WMMA (same geometry and C layout as the GFX12 path).
    // The q/k packet carries 2^14-scaled FP16 codes of the BF16 q/k values; the state and Delta take one power of two
    // per value column (from the column's largest |value|).  Every BF16 value is exact in FP16 after that scaling
    // (FP16 has 10 mantissa bits to BF16's 7); values under FP16's normal range round within 2^-40 of the column's
    // largest |value|.  The tensor core multiplies the codes exactly and sums in FP32; the inverse powers are exact.
    const int id16 = lane & 15, hi = lane >> 4, rbase = 8 * hi;
    const size_t rs = (size_t) HV * S;
    const float scale = rsqrtf((float) S);
    const int col = warp * 16 + id16;
    const int v_wmma = head * S + vstart + col;
    gdn_f8_t s0, s1, s2, s3, s4, s5, s6, s7;
#define LOAD_S(dst, m_) do { \
    for (int i_ = 0; i_ < 8; ++i_) dst[i_] = state[(size_t) ((m_) * 16 + rbase + i_) * rs + v_wmma]; \
} while (0)
    static_assert(MT == 8, "GDN_R3 expects S=128 (MT=8)");
    LOAD_S(s0, 0); LOAD_S(s1, 1); LOAD_S(s2, 2); LOAD_S(s3, 3);
    LOAD_S(s4, 4); LOAD_S(s5, 5); LOAD_S(s6, 6); LOAD_S(s7, 7);
#undef LOAD_S
    const int ch = 2 * HK * S + head * S + vstart + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    float prev0 = hist[ch * 3 + 0];
    float prev1 = hist[ch * 3 + 1];
    float prev2 = hist[ch * 3 + 2];
    const bool a_part = (((lane ^ (lane >> 4)) & 1) == 0);
    const int a_tok = lane >> 1;   // A row (token in the chunk) of a participating lane
    const gdn_h16_t h16_zero = gdn_h16_from(make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0));
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        mbar_wait(&sm.full[slot], (chunk / ST) & 1);
        const Stage<In, DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;
        float pv[8], hv[8];
        // pred = K S, hist = Q S (f32 WMMA over the 128 keys in 16-key tiles)
        {
            unsigned mx = 0;
#define MX_S(sv) do { for (int i_ = 0; i_ < 8; ++i_) mx = max(mx, abs_bits(sv[i_])); } while (0)
            MX_S(s0); MX_S(s1); MX_S(s2); MX_S(s3);
            MX_S(s4); MX_S(s5); MX_S(s6); MX_S(s7);
#undef MX_S
            mx = max(mx, (unsigned) __shfl_xor_sync(0xffffffffffffffffULL, mx, 16));
            const int ec = col_shift(mx);
            const float sc = pow2f(ec);
            gdn_f8_t pacc = gdn_zero8(), hacc = gdn_zero8();
            const _Float16* kp = reinterpret_cast<const _Float16*>(sg.qk.k);
            const _Float16* qp = reinterpret_cast<const _Float16*>(sg.qk.q);
            auto step1 = [&](const gdn_f8_t& smv, int m) {
                uint32_t wq[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) wq[i] = gdn_pack_f16s(smv[2 * i], smv[2 * i + 1], sc, sc);
                const uint4 own = make_uint4(wq[0], wq[1], wq[2], wq[3]);
                const uint4 part = gdn_shfl_xor16(own);
                const gdn_h16_t bf = gdn_h16_from(hi ? part : own, hi ? own : part);
                const int idx = vector_index(a_tok, m * 16);
                gdn_h16_t ka = h16_zero, qa = h16_zero;
                if (a_part) {
                    ka = gdn_h16_from(*reinterpret_cast<const uint4*>(kp + idx), *reinterpret_cast<const uint4*>(kp + (idx ^ 8)));
                    qa = gdn_h16_from(*reinterpret_cast<const uint4*>(qp + idx), *reinterpret_cast<const uint4*>(qp + (idx ^ 8)));
                }
                pacc = gdn_wmma_r3(ka, bf, pacc);
                hacc = gdn_wmma_r3(qa, bf, hacc);
                asm volatile("" : "+v"(pacc), "+v"(hacc) : : "memory");
            };
            step1(s0, 0); step1(s1, 1); step1(s2, 2); step1(s3, 3);
            step1(s4, 4); step1(s5, 5); step1(s6, 6); step1(s7, 7);
            const float un = pow2f(-14 - ec);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pv[i] = pacc[i] * un;
                hv[i] = hacc[i] * un;
            }
        }
        // the values: the conv of rows rbase .. rbase + 7
        float x0, x1, x2;
        if (hi == 0) {
            x0 = prev0; x1 = prev1; x2 = prev2;
        } else {
            x0 = ld1(sg.value + value_index<DV>(5, col));
            x1 = ld1(sg.value + value_index<DV>(6, col));
            x2 = ld1(sg.value + value_index<DV>(7, col));
        }
        float r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = ld1(sg.value + value_index<DV>(rbase + i, col));
            const float vi = (chunk * CK + rbase + i < T) ? conv_silu<In>(x0, x1, x2, x, w) : 0.0f;
            x0 = x1; x1 = x2; x2 = x;
            r[i] = vi - p.prefix[rbase + i] * pv[i];
        }
        if (hi == 0) {
            prev0 = ld1(sg.value + value_index<DV>(13, col));
            prev1 = ld1(sg.value + value_index<DV>(14, col));
            prev2 = ld1(sg.value + value_index<DV>(15, col));
        }
        // Delta = solve R (lower-triangular 16x16, row-major)
        float r_lo[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) r_lo[k] = __shfl_xor_sync(0xffffffffffffffffULL, r[k], 16);
        float d[8];
        if (hi == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* srow = p.solve + i * CK;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k <= i; ++k) acc = fmaf(srow[k], r[k], acc);
                d[i] = acc;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* srow = p.solve + (8 + i) * CK;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) acc = fmaf(srow[k], r_lo[k], acc);
#pragma unroll
                for (int k = 0; k <= i; ++k) acc = fmaf(srow[8 + k], r[k], acc);
                d[i] = acc;
            }
        }
        // out = diag(prefix) Q S + mqk Delta (lower-triangular 16x16, row-major)
        float d_lo[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) d_lo[k] = __shfl_xor_sync(0xffffffffffffffffULL, d[k], 16);
        if (hi == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* mrow = p.mqk + i * CK;
                float acc = hv[i] * p.prefix[i];
#pragma unroll
                for (int k = 0; k <= i; ++k) acc = fmaf(mrow[k], d[k], acc);
                const int t0 = chunk * CK + i;
                if (t0 < T) y[((int64_t) t0 * HV + head) * S + vstart + col] = __float2bfloat16_rn(acc * scale);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* mrow = p.mqk + (8 + i) * CK;
                float acc = hv[i] * p.prefix[8 + i];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc = fmaf(mrow[k], d_lo[k], acc);
#pragma unroll
                for (int k = 0; k <= i; ++k) acc = fmaf(mrow[8 + k], d[k], acc);
                const int t0 = chunk * CK + 8 + i;
                if (t0 < T) y[((int64_t) t0 * HV + head) * S + vstart + col] = __float2bfloat16_rn(acc * scale);
            }
        }
        // S = decay S + K^T diag(suffix) Delta
        {
            const float decay = p.prefix[CK - 1];
            float dx[8];
            unsigned mx = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dx[i] = d[i] * p.suffix[rbase + i];
                mx = max(mx, abs_bits(dx[i]));
            }
            mx = max(mx, (unsigned) __shfl_xor_sync(0xffffffffffffffffULL, mx, 16));
            const int ed = col_shift(mx);
            const float scd = pow2f(ed);
            uint32_t wq[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) wq[i] = gdn_pack_f16s(dx[2 * i], dx[2 * i + 1], scd, scd);
            const uint4 own = make_uint4(wq[0], wq[1], wq[2], wq[3]);
            const uint4 part = gdn_shfl_xor16(own);
            const gdn_h16_t db = gdn_h16_from(hi ? part : own, hi ? own : part);
            const float un = pow2f(-14 - ed);
            const _Float16* kt = reinterpret_cast<const _Float16*>(sg.k_t);
            auto step2 = [&](gdn_f8_t& sv, int m) {
                gdn_h16_t ka = h16_zero;
                if (a_part) {
                    const int key = m * 16 + (lane >> 1);
                    const _Float16* kpt = kt + key * CK;
                    ka = gdn_h16_from(*reinterpret_cast<const uint4*>(kpt), *reinterpret_cast<const uint4*>(kpt + 8));
                }
                const gdn_f8_t u = gdn_wmma_r3(ka, db, gdn_zero8());
#pragma unroll
                for (int e = 0; e < 8; ++e) sv[e] = fmaf(u[e], un, sv[e] * decay);
                asm volatile("" : "+v"(sv) : : "memory");
            };
            step2(s0, 0); step2(s1, 1); step2(s2, 2); step2(s3, 3);
            step2(s4, 4); step2(s5, 5); step2(s6, 6); step2(s7, 7);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
    }
#define STORE_S(sv, m_) do { \
    for (int i_ = 0; i_ < 8; ++i_) state[(size_t) ((m_) * 16 + rbase + i_) * rs + v_wmma] = sv[i_]; \
} while (0)
    STORE_S(s0, 0); STORE_S(s1, 1); STORE_S(s2, 2); STORE_S(s3, 3);
    STORE_S(s4, 4); STORE_S(s5, 5); STORE_S(s6, 6); STORE_S(s7, 7);
#undef STORE_S
#else
    const int g = lane / 4, t = lane & 3;
    const size_t rs = (size_t) HV * S;   // state row stride: state[key][value head][value]
    const float scale = rsqrtf((float) S);
    const int col = warp * 8 + t * 2;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int id16_s = lane & 15, hi_s = lane >> 4;
    const int v_wmma = head * S + vstart + warp * 8 + id16_s;
    if (id16_s < 8) {
#pragma unroll 1
        for (int m = 0; m < MT; ++m) {
            float* dst_s = sm.st_lds[warp][m][hi_s][id16_s];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                dst_s[i] = state[(size_t) (m * 16 + 8 * hi_s + i) * rs + v_wmma];
        }
    }
#else
    float st[MT][4];   // S[key][value] tiles as MMA accumulators
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = head * S + vstart + col;
        const float2 a = *reinterpret_cast<const float2*>(state + key * rs + v);
        const float2 b = *reinterpret_cast<const float2*>(state + (key + 8) * rs + v);
        st[m][0] = a.x; st[m][1] = a.y; st[m][2] = b.x; st[m][3] = b.y;
    }
#endif
    const int ch = 2 * HK * S + head * S + vstart + col;
    float w0[4], w1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { w0[i] = conv_w[ch * 4 + i]; w1[i] = conv_w[(ch + 1) * 4 + i]; }
    float2 last = g >= 5 ? make_float2(hist[ch * 3 + g - 5], hist[(ch + 1) * 3 + g - 5]) : make_float2(0.0f, 0.0f);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        float2 prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            prev[i] = make_float2(__shfl_sync(0xffffffffffffffffULL, last.x, (5 + i) * 4 + t), __shfl_sync(0xffffffffffffffffULL, last.y, (5 + i) * 4 + t));
        mbar_wait(&sm.full[slot], (chunk / ST) & 1);
        const Stage<In, DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;
        float hist_acc[4] = {}, pred[4] = {};
        // pred = K S and hist = Q S (BF16 MMA, the state rounded to BF16 as their shared B operand)
#if defined(__gfx1200__) || defined(__gfx1201__)
        {
            gdn_f8_t pv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            gdn_f8_t hv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
            for (int m = 0; m < MT; ++m) {
                const gdn_s8_t ka = *reinterpret_cast<const gdn_s8_t*>(sg.qk.k + vector_index(id16_s, m * 16 + 8 * hi_s));
                const gdn_s8_t qa = *reinterpret_cast<const gdn_s8_t*>(sg.qk.q + vector_index(id16_s, m * 16 + 8 * hi_s));
                gdn_s8_t bf = {0, 0, 0, 0, 0, 0, 0, 0};
                if (id16_s < 8) {
                    const float4* sp = reinterpret_cast<const float4*>(sm.st_lds[warp][m][hi_s][id16_s]);
                    const float4 f0 = sp[0], f1 = sp[1];
                    const __hip_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    const __hip_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
                    const __hip_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
                    const __hip_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
                    const uint4 u = make_uint4(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
                                               *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
                    bf = *reinterpret_cast<const gdn_s8_t*>(&u);
                }
                pv = gdn_wmma_bf16(ka, bf, pv);
                hv = gdn_wmma_bf16(qa, bf, hv);
            }
            gdn_extract_c_wmma(pv, pred, lane);
            gdn_extract_c_wmma(hv, hist_acc, lane);
        }
#else
#ifdef BASALT_VOLTA
        const bool f16_packet = p.flags[0] != 0;
        bool emulate = !f16_packet;
        if (f16_packet) {
            unsigned m0 = 0, m1 = 0;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                m0 = max(m0, max(abs_bits(st[m][0]), abs_bits(st[m][2])));
                m1 = max(m1, max(abs_bits(st[m][1]), abs_bits(st[m][3])));
            }
            col_max(m0, m1);
            const int e0 = col_shift(m0), e1 = col_shift(m1);
            const float sc0 = pow2f(e0), sc1 = pow2f(e1), inv0 = pow2f(-e0), inv1 = pow2f(-e1);
            bool bad = false;
            const int arow = g + 8 * (t >> 1);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 k_lo = *reinterpret_cast<const uint4*>(sg.qk.k + vector_index(arow, m * 16));
                const uint4 k_hi = *reinterpret_cast<const uint4*>(sg.qk.k + vector_index(arow, m * 16 + 8));
                const uint4 q_lo = *reinterpret_cast<const uint4*>(sg.qk.q + vector_index(arow, m * 16));
                const uint4 q_hi = *reinterpret_cast<const uint4*>(sg.qk.q + vector_index(arow, m * 16 + 8));
                const unsigned b0 = movmatrix_t(pack_f16s(st[m][0], st[m][1], sc0, sc1, inv0, inv1, bad));
                const unsigned b1 = movmatrix_t(pack_f16s(st[m][2], st[m][3], sc0, sc1, inv0, inv1, bad));
                hmma_dual(pred, hist_acc, k_lo, k_hi, q_lo, q_hi, b0, b1, lane);
            }
            emulate = __any_sync(0xffffffffu, bad);
            if (!emulate) {
                const float u0 = pow2f(-14 - e0), u1 = pow2f(-14 - e1);
                pred[0] *= u0; pred[1] *= u1; pred[2] *= u0; pred[3] *= u1;
                hist_acc[0] *= u0; hist_acc[1] *= u1; hist_acc[2] *= u0; hist_acc[3] *= u1;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) pred[i] = hist_acc[i] = 0.0f;
            }
        }
        if (emulate)
#endif
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            load_bf16_a(sg.qk.k, m * 16, lane, ka);
            load_bf16_a(sg.qk.q, m * 16, lane, qa);
#ifdef BASALT_VOLTA
            if (f16_packet) { f16q_to_bf16(ka); f16q_to_bf16(qa); }
#endif
            const unsigned b0 = movmatrix_t(pack_bf16x2(st[m][0], st[m][1]));
            const unsigned b1 = movmatrix_t(pack_bf16x2(st[m][2], st[m][3]));
            mma_bf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
            mma_bf16(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
        }
#endif
        // the values: the conv of rows g and g + 8
        float2 x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g - 3 + i;
            x[i] = row >= 0 ? ld2(sg.value + value_index<DV>(row, col)) : row == -3 ? prev[0] : row == -2 ? prev[1] : prev[2];
            x[4 + i] = ld2(sg.value + value_index<DV>(g + 5 + i, col));
        }
        last = x[7];
        const bool live0 = chunk * CK + g < T, live1 = chunk * CK + g + 8 < T;
        const float v00 = live0 ? conv_silu<In>(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
        const float v01 = live0 ? conv_silu<In>(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
        const float v10 = live1 ? conv_silu<In>(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
        const float v11 = live1 ? conv_silu<In>(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;
        // residual R = V - diag(prefix) K S
        const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                            v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
        // Delta = solve R
        float d[4] = {};
        matrix_x(d, p.solve, r, lane);
        // out = diag(prefix) Q S + mqk Delta
        hist_acc[0] *= p.prefix[g]; hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8]; hist_acc[3] *= p.prefix[g + 8];
        matrix_x(hist_acc, p.mqk, d, lane);
        {
            const int t0 = chunk * CK + g;
            __hip_bfloat16* o = y + ((int64_t) t0 * HV + head) * S + vstart + col;
            if (t0 < T) *reinterpret_cast<__hip_bfloat162*>(o) = __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
            if (t0 + 8 < T)
                *reinterpret_cast<__hip_bfloat162*>(o + (int64_t) 8 * HV * S) = __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
        }
        // S = decay S + K^T diag(suffix) Delta; the state stays FP32, Delta goes to BF16 for this product only
#if defined(__gfx1200__) || defined(__gfx1201__)
        {
            const float dx[4] = {d[0] * p.suffix[g], d[1] * p.suffix[g], d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]};
            const gdn_s8_t db = gdn_pack_b_wmma(dx, lane);
            const float decay = p.prefix[CK - 1];
            const short* kk = reinterpret_cast<const short*>(sg.qk.k);
#pragma unroll 2
            for (int m = 0; m < MT; ++m) {
                gdn_s8_t ka;
                const int key = m * 16 + id16_s;
#pragma unroll
                for (int i = 0; i < 8; ++i) ka[i] = kk[vector_index(8 * hi_s + i, key)];
                gdn_f8_t cur = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (id16_s < 8) {
                    const float4* sp = reinterpret_cast<const float4*>(sm.st_lds[warp][m][hi_s][id16_s]);
                    const float4 f0 = sp[0], f1 = sp[1];
                    cur = gdn_f8_t{f0.x * decay, f0.y * decay, f0.z * decay, f0.w * decay,
                                   f1.x * decay, f1.y * decay, f1.z * decay, f1.w * decay};
                }
                cur = gdn_wmma_bf16(ka, db, cur);
                if (id16_s < 8) {
                    float4* dp = reinterpret_cast<float4*>(sm.st_lds[warp][m][hi_s][id16_s]);
                    dp[0] = make_float4(cur[0], cur[1], cur[2], cur[3]);
                    dp[1] = make_float4(cur[4], cur[5], cur[6], cur[7]);
                }
            }
        }
#else
#ifdef BASALT_VOLTA
        bool emulate_s = !f16_packet;
        if (f16_packet) {
            const float x0 = d[0] * p.suffix[g], x1 = d[1] * p.suffix[g], x2 = d[2] * p.suffix[g + 8], x3 = d[3] * p.suffix[g + 8];
            unsigned m0 = max(abs_bits(x0), abs_bits(x2)), m1 = max(abs_bits(x1), abs_bits(x3));
            col_max(m0, m1);
            const int e0 = col_shift(m0), e1 = col_shift(m1);
            const float sc0 = pow2f(e0), sc1 = pow2f(e1), inv0 = pow2f(-e0), inv1 = pow2f(-e1);
            bool bad = false;
            const unsigned hb0 = movmatrix_t(pack_f16s(x0, x1, sc0, sc1, inv0, inv1, bad));
            const unsigned hb1 = movmatrix_t(pack_f16s(x2, x3, sc0, sc1, inv0, inv1, bad));
            emulate_s = __any_sync(0xffffffffu, bad);
            if (!emulate_s) {
                const float u0 = pow2f(-14 - e0), u1 = pow2f(-14 - e1), decay = p.prefix[CK - 1];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    float u[4];
                    hmma_kt(u, reinterpret_cast<const __half*>(sg.qk.k), m * 16 + g + 8 * (t >> 1), hb0, hb1, lane);
                    st[m][0] = fmaf(u[0], u0, st[m][0] * decay); st[m][1] = fmaf(u[1], u1, st[m][1] * decay);
                    st[m][2] = fmaf(u[2], u0, st[m][2] * decay); st[m][3] = fmaf(u[3], u1, st[m][3] * decay);
                }
            }
        }
        if (emulate_s) {
#endif
        const unsigned db0 = movmatrix_t(pack_bf16x2(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned db1 = movmatrix_t(pack_bf16x2(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay; st[m][1] *= decay; st[m][2] *= decay; st[m][3] *= decay;
            unsigned af[4];
            load_bf16_at(sg.qk.k, m * 16, lane, af);
#ifdef BASALT_VOLTA
            if (f16_packet) f16q_to_bf16(af);
#endif
            mma_bf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
        }
#ifdef BASALT_VOLTA
        }
#endif
#endif
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
    }
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (id16_s < 8) {
#pragma unroll 1
        for (int m = 0; m < MT; ++m) {
            const float* src_s = sm.st_lds[warp][m][hi_s][id16_s];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                state[(size_t) (m * 16 + 8 * hi_s + i) * rs + v_wmma] = src_s[i];
        }
    }
#else
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = head * S + vstart + col;
        *reinterpret_cast<float2*>(state + key * rs + v) = make_float2(st[m][0], st[m][1]);
        *reinterpret_cast<float2*>(state + (key + 8) * rs + v) = make_float2(st[m][2], st[m][3]);
    }
#endif
#endif
}

template <class In, int HV, int DV>
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(GDN_R3)
__global__ void __launch_bounds__((DV / 16 + 1) * 32, 1) gdn_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist,
#else
__global__ void __launch_bounds__((DV / 8 + 1) * 32) gdn_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist,
#endif
                                                                     const In* __restrict__ qkv,
                                                                     const float* __restrict__ conv_w,
                                                                     const QkChunk* __restrict__ qk,
                                                                     const Control* __restrict__ ctl,
                                                                     __hip_bfloat16* __restrict__ y, int T) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(GDN_R3)
    constexpr int NC = DV / 16;   // consumer warps (16 value cols/warp on GFX12 / gfx11 WMMA)
#else
    constexpr int NC = DV / 8;   // consumer warps
#endif
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<In, DV>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (T + CK - 1) / CK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mbar_init(&sm.full[i], 32);   // the producer's cp.async arrivals
            mbar_init(&sm.empty[i], NC);
        }
        ::volta::fence_async();
    }
    __syncthreads();
#ifdef BASALT_VOLTA
    if (warp == NC) produce_volta<In, HV, DV>(sm, qkv, qk, ctl, head, vstart, chunks, T, lane);
#else
    if (warp == NC) produce<In, HV, DV>(sm, qkv, qk, ctl, head, vstart, chunks, T, lane);
#endif
    else consume<In, HV, DV>(sm, state, hist, conv_w, y, head, vstart, chunks, T, warp, lane);
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// The output norm rmsnorm(o) * gamma * act(z) over each head's 128 columns, a block per token over all its heads, for
// the out projection.  A warp takes a head at a time, lane l holding columns l, l + 32, l + 64 and l + 96; the sum of
// squares adds the four 32-column warp sums in order.  E4M3: rounded straight to E4M3, scale amax / 448 per token, codes
// v * (448 / amax) rounded to nearest even and saturated (prefill::fp8::quantize's rows, bitwise).  Bf16: rounded to
// BF16 (yn16) with the token's largest |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).  Half: into
// the FP16 copy (y16) and the FP32 rows (yn), either may be null.  I8: the token's row of an i8_gemm plane
// (prefill/i8_rows.cuh), the codes at codes + t * HV * S and the scale at scales[t].
// Bf16AsHalf: Bf16's values as FP16 rows (yn16; held at FP16's range), for a product that reads FP16.
enum class NormOut { E4M3, I8, Bf16, Half, Bf16AsHalf };
constexpr int kNormWarps = 16;
template <class In, NormOut Out, int HV>
__global__ void __launch_bounds__(kNormWarps * 32) gdn_out_norm_token_kernel(const In* __restrict__ z,
                                                                            const float* __restrict__ gamma, float eps,
                                                                            const __hip_bfloat16* __restrict__ y,
                                                                            uint8_t* __restrict__ codes,
                                                                            float* __restrict__ scales,
                                                                            __hip_bfloat16* __restrict__ yn16,
                                                                            float* __restrict__ rowmax, uint16_t* __restrict__ y16,
                                                                            float* __restrict__ yn, GdnGate act) {
    constexpr bool Keep = Out == NormOut::E4M3 || Out == NormOut::I8;   // the values kept for a rounding by the token amax
    __shared__ float red[kNormWarps];
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[kNormHeads][4];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t base = (size_t) t * HV * S + (size_t) head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffffffffffULL, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = ld1(z + base + col);
            const float val = oc[k] * inv * gamma[col] * (act == GdnGate::Silu ? zv * sigm(zv) : sigm(zv));
            if constexpr (Out == NormOut::Half) {
                if (y16) y16[base + col] = __half_as_ushort(__float2half_rn(val));
                if (yn) yn[base + col] = val;
            } else if constexpr (Keep) {
                v[i][k] = Out == NormOut::I8 ? prefill::i8::round_f16(val) : val;   // I8: the FP16 rows' rounding
                m = fmaxf(m, fabsf(v[i][k]));
            } else {
                const __hip_bfloat16 bv = __float2bfloat16_rn(val);
                const float bf = __bfloat162float(bv);
                if constexpr (Out == NormOut::Bf16AsHalf)
                    reinterpret_cast<uint16_t*>(yn16)[base + col] =
                        __half_as_ushort(__float2half_rn(isnan(bf) ? bf : fminf(fmaxf(bf, -65504.0f), 65504.0f)));
                else
                    yn16[base + col] = bv;
                m = fmaxf(m, fabsf(bf));
            }
        }
    }
    if constexpr (Out != NormOut::Half) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, o));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNormWarps; ++i) amax = fmaxf(amax, red[i]);
        if constexpr (Out == NormOut::I8) {
            if (threadIdx.x == 0) scales[t] = prefill::i8::row_scale(amax);
            const float q = prefill::i8::row_inv(amax);
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                int8_t* row = reinterpret_cast<int8_t*>(codes) + (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k) row[lane + 32 * k] = prefill::i8::code(v[i][k], q);
            }
        } else if constexpr (Out == NormOut::E4M3) {
            if (threadIdx.x == 0) scales[t] = amax / 448.0f;
            const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                uint8_t* row = codes + (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    row[lane + 32 * k] = (uint8_t) __hip_cvt_float_to_fp8(v[i][k] * q, __HIP_SATFINITE, __HIP_E4M3);
            }
        } else {
            if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
        }
    }
}

// ---------------------------------------------------------------- gates and conv
template <int HV>
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = 1.0f / (1.0f + __expf(-ab[t * 2 * HV + HV + h]));
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
template <class In, int HV>
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const In* __restrict__ qkv, int64_t T) {
    constexpr int C = conv_channels<HV>();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? ld1(qkv + t * C + c) : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(e));
        std::abort();
    }
}

// The recurrence's stripe width: the fewest estimated nanoseconds over the chunks.  Per width the blocks an SM holds
// (shared memory) and the time per 16-token chunk with one block on an SM and with two (they compete), measured on
// the 5090; blocks past what the SMs hold run in further waves.  The model is ninfer's (recurrence/rtx5090/plan.cpp).
struct StripeCost {
    int width, resident;
    double one_ns, full_ns;
};
constexpr StripeCost kStripes[] = {{8, 2, 463, 621}, {16, 2, 486, 812}, {32, 2, 530, 912}, {64, 1, 884, 884}};
int pick_stripe(int v_heads, int sms) {
#ifdef BASALT_ROCM
    if (v_heads * 2 >= sms) return 64;
    if (v_heads * 4 >= sms) return 32;
    return 16;
#endif
    int best = 64;
    double lowest = 1e300;
    for (const StripeCost& c : kStripes) {
        const int64_t blocks = (int64_t) v_heads * (S / c.width), capacity = (int64_t) sms * c.resident;
        const int64_t waves = blocks / capacity, rest = blocks % capacity;
        double ns = (double) waves * c.full_ns;
        if (rest) {
            ns += c.one_ns;
            if (rest > sms) ns += (double) (rest - sms) / sms * (c.full_ns - c.one_ns);
        }
        if (ns < lowest) { lowest = ns; best = c.width; }
    }
    return best;
}

// the shared-memory opt-in is per device (a layer split runs this on several, from different threads)
template <class In, int HV, int DV> void launch_chunk(float* state, const float* hist, const In* qkv, const float* conv_w,
                                                      const QkChunk* qk, const Control* ctl, __hip_bfloat16* y, int T, int dev,
                                                      hipStream_t s) {
    static std::atomic<bool> attr[64];
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(&gdn_chunk_kernel<In, HV, DV>), hipFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(ChunkShared<In, DV>)) != hipSuccess) {
            basalt::log::error("basalt", "gdn_recurrence: shared-memory opt-in failed");
            std::abort();
        }
        attr[dev].store(true, std::memory_order_release);
    }
#if defined(BASALT_ROCM)
    const int nthreads = (::volta::is_gfx12() || ::volta::is_gfx11()) ? (DV / 16 + 1) * 32 : (DV / 8 + 1) * 32;
#else
    const int nthreads = (DV / 8 + 1) * 32;
#endif
    gdn_chunk_kernel<In, HV, DV><<<HV * (S / DV), nthreads, sizeof(ChunkShared<In, DV>), s>>>(state, hist, qkv, conv_w,
                                                                                                qk, ctl, y, T);
}

}  // namespace

bool gdn_prompt_supported(int state, int k_heads, int v_heads, int conv_taps) {
    return state == S && k_heads == HK && (v_heads == 48 || v_heads == 32) && conv_taps == 4;
}

template <int HV> void gates_impl(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T > 0) gdn_gates_kernel<HV><<<(unsigned) ((T * HV + 255) / 256), 256, 0, (hipStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream, int v_heads) {
    if (v_heads == 32) gates_impl<32>(ab, dt, ssm_a, gate, beta, T, stream);
    else gates_impl<48>(ab, dt, ssm_a, gate, beta, T, stream);
}

uint64_t gdn_work_bytes(int64_t T, int v_heads) {
    const int64_t chunks = (T + CK - 1) / CK;
    return (uint64_t) chunks * (HK * sizeof(QkChunk) + (uint64_t) v_heads * sizeof(Control));
}

namespace {
template <class In, int HV>
void recurrence_impl(float* state, float* history, const In* qkv, const float* conv_w, const float* gate,
                     const float* beta, const In* z, const float* gamma, float eps, void* work, __hip_bfloat16* y, uint16_t* y16,
                     int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale,
                     uint16_t* yn16 = nullptr, float* rowmax = nullptr, int8_t* yq = nullptr, float* yq_scale = nullptr, bool yn16_half = false) {
    if (T > 0) {
        constexpr int C = conv_channels<HV>();
        const hipStream_t s = (hipStream_t) stream;
        const int chunks = (int) ((T + CK - 1) / CK);
        QkChunk* qk = static_cast<QkChunk*>(work);
        Control* ctl = reinterpret_cast<Control*>(qk + (int64_t) HK * chunks);
        gdn_prepare_kernel<In, HV><<<(unsigned) (HK * chunks), NTH, 0, s>>>(history, qkv, conv_w, gate, beta, eps, (int) T,
                                                                            qk, ctl);
        static std::atomic<int> sms[64];
        int dev = 0;
        hipGetDevice(&dev);
        if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "gdn_recurrence: device %d out of range", dev); std::abort(); }
        int n = sms[dev].load(std::memory_order_relaxed);
        if (!n) {
            hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev);
            sms[dev].store(n, std::memory_order_relaxed);
        }
        switch (pick_stripe(HV, n)) {
#ifndef BASALT_ROCM
        case 8: launch_chunk<In, HV, 8>(state, history, qkv, conv_w, qk, ctl, y, (int) T, dev, s); break;
#endif
        case 16: launch_chunk<In, HV, 16>(state, history, qkv, conv_w, qk, ctl, y, (int) T, dev, s); break;
        case 32: launch_chunk<In, HV, 32>(state, history, qkv, conv_w, qk, ctl, y, (int) T, dev, s); break;
        default: launch_chunk<In, HV, 64>(state, history, qkv, conv_w, qk, ctl, y, (int) T, dev, s); break;
        }
        // the history after the chunk, once both kernels have read the one before it
        gdn_conv_hist_kernel<In, HV><<<C / 128, 128, 0, s>>>(history, qkv, T);
        constexpr unsigned NT = kNormWarps * 32;
        if (yq)
            gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, reinterpret_cast<uint8_t*>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act);
        else if (y8)
            gdn_out_norm_token_kernel<In, NormOut::E4M3, HV><<<(unsigned) T, NT, 0, s>>>(z, gamma, eps, y, y8, y8_scale, nullptr,
                                                                                    nullptr, nullptr, nullptr, act);
        else if (yn16 && yn16_half)
            gdn_out_norm_token_kernel<In, NormOut::Bf16AsHalf, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, nullptr, nullptr, reinterpret_cast<__hip_bfloat16*>(yn16), rowmax, nullptr, nullptr, act);
        else if (yn16)
            gdn_out_norm_token_kernel<In, NormOut::Bf16, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, nullptr, nullptr, reinterpret_cast<__hip_bfloat16*>(yn16), rowmax, nullptr, nullptr, act);
        else if (y16 || yn)
            gdn_out_norm_token_kernel<In, NormOut::Half, HV><<<(unsigned) T, NT, 0, s>>>(z, gamma, eps, y, nullptr, nullptr,
                                                                                    nullptr, nullptr, y16, yn, act);
    }
    check("gdn_recurrence");
}

}  // namespace

void gdn_recurrence(float* state, float* history, const float* qkv, const float* conv_w, const float* gate,
                    const float* beta, const float* z, const float* gamma, float eps, void* work, void* y, uint16_t* y16,
                    int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale, int v_heads, int8_t* yq,
                    float* yq_scale) {
    if (v_heads == 32)
        recurrence_impl<float, 32>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__hip_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                   y8_scale, nullptr, nullptr, yq, yq_scale);
    else
        recurrence_impl<float, 48>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__hip_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                   y8_scale, nullptr, nullptr, yq, yq_scale);
}
void gdn_recurrence_bf16(float* state, float* history, const uint16_t* qkv, const float* conv_w, const float* gate,
                         const float* beta, const uint16_t* z, const float* gamma, float eps, void* work, void* y, int64_t T,
                         void* stream, GdnGate act, uint8_t* y8, float* y8_scale, uint16_t* yn16, float* rowmax, int v_heads,
                         int8_t* yq, float* yq_scale, bool yn16_half) {
    const auto* qb = reinterpret_cast<const __hip_bfloat16*>(qkv);
    const auto* zb = reinterpret_cast<const __hip_bfloat16*>(z);
    if (v_heads == 32)
        recurrence_impl<__hip_bfloat16, 32>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__hip_bfloat16*>(y), nullptr, T, stream, act,
                                           nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale, yn16_half);
    else
        recurrence_impl<__hip_bfloat16, 48>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__hip_bfloat16*>(y), nullptr, T, stream, act,
                                           nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale, yn16_half);
}

void gdn_prompt_warm() {
    hipFuncAttributes a;
    (void) hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gdn_gates_kernel<32>));
    (void) hipGetLastError();
}
}  // namespace basalt::kernels
