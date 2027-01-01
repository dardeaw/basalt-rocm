// src/kernels/cuda/window_gemm_small_r3.cuh - wgemm's products of up to eight rows on gfx11, for a drafter's blocks
// (Call::small).  window_gemm.cuh stages the weights in shared memory, which lets few of its blocks run at once on these
// cards; here every lane keeps the 16 K values of its own of all the rows in registers and walks eight matrix rows over
// them, so the matrices are read at memory speed.  A block is 32 matrix rows by four K segments, a warp eight rows of one
// segment.  The sums are made in another order than window_gemm.cuh's, so a target's products do not take it.
#pragma once

#if defined(BASALT_GFX11)

#include "basalt/kernels/nvfp4_planes.hpp"

namespace basalt::kernels::wgemm::detail {

struct SmallArgs {
    const uint8_t* w[kMaxMatrices];
    const uint8_t* sp[kMaxMatrices];
    const float* scale[kMaxMatrices];
    float* y[kMaxMatrices];
    uint16_t* y16[kMaxMatrices];
    int64_t ld_y[kMaxMatrices];
    int block0[kMaxMatrices + 1];   // the matrix's first block
    int n, T, epi;
    int64_t K;
    const uint16_t* act;
};

constexpr int kSmallRows = 32, kSmallSegs = 4, kSmallT = 8, kSmallK = 2048;

__device__ __forceinline__ float dot2_bf16(unsigned a, unsigned b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef __bf16 V2 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(V2, a), __builtin_bit_cast(V2, b), c, false);
#else
    (void) a; (void) b;
    return c;
#endif
}
// the four E2M1 codes in the low nibbles of m's bytes as bf16: codes 0 and 1 in h0, 2 and 3 in h1
__device__ __forceinline__ void e2m1x4_bf16(unsigned m, unsigned& h0, unsigned& h1) {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned mag = m & 0x07070707u;
    const unsigned lo = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, mag);
    const unsigned hi = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, mag) | ((m & 0x08080808u) << 4);
    h0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    h1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
#else
    h0 = h1 = m;
#endif
}
__device__ __forceinline__ float ue4m3(unsigned b) {
    return b < 8u ? (float) b * 0.001953125f : __uint_as_float((b << 20) + 0x3C000000u);
}

template <int F, int TT>
__global__ void __launch_bounds__(512) wgemm_small_kernel(const SmallArgs a) {
    constexpr bool kFp4 = F == (int) Format::Nvfp4;
    constexpr int RW = 8, V = RW * TT;   // a warp's rows and its sums
    __shared__ float part[kSmallSegs][kSmallRows][TT];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, seg = warp % kSmallSegs, rb = warp / kSmallSegs;
    int mi = 0;
    while (mi + 1 < a.n && (int) blockIdx.x >= a.block0[mi + 1]) ++mi;
    const int64_t K = a.K, blk = (int64_t) blockIdx.x - a.block0[mi], row0 = blk * kSmallRows + rb * RW;
    const int iters = (int) (K / kSmallK);
    float v[V];
#pragma unroll
    for (int i = 0; i < V; ++i) v[i] = 0.0f;
    for (int it = 0; it < iters; ++it) {
        const int64_t k0 = ((int64_t) seg * iters + it) * 512 + lane * 16;
        uint4 wv[RW][kFp4 ? 1 : 2];
        float sc[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if constexpr (kFp4) {
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(a.w[mi] + (row0 + r) * (K / 2) + k0 / 2));
                wv[r][0].x = q.x;
                wv[r][0].y = q.y;
                sc[r] = ue4m3(__ldg(a.sp[mi] + nvfp4p::scale_index(row0 + r, k0 / 16, K)));
            } else {
                const uint4* p = reinterpret_cast<const uint4*>(a.w[mi] + ((row0 + r) * K + k0) * 2);
                wv[r][0] = __ldg(p);
                wv[r][1] = __ldg(p + 1);
            }
        }
        unsigned x[TT][8];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const uint4* p = reinterpret_cast<const uint4*>(a.act + (int64_t) min(t, a.T - 1) * K + k0);
            const uint4 p0 = p[0], p1 = p[1];
            const unsigned q[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (kFp4) {   // the codes' order: a byte's low nibbles first, then its high ones
                    x[t][2 * i] = (q[2 * i] & 0xffffu) | (q[2 * i + 1] << 16);
                    x[t][2 * i + 1] = (q[2 * i] >> 16) | (q[2 * i + 1] & 0xffff0000u);
                } else {
                    x[t][2 * i] = q[2 * i];
                    x[t][2 * i + 1] = q[2 * i + 1];
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            unsigned h[8];
            if constexpr (kFp4) {
                e2m1x4_bf16(wv[r][0].x & 0x0f0f0f0fu, h[0], h[2]);
                e2m1x4_bf16((wv[r][0].x >> 4) & 0x0f0f0f0fu, h[1], h[3]);
                e2m1x4_bf16(wv[r][0].y & 0x0f0f0f0fu, h[4], h[6]);
                e2m1x4_bf16((wv[r][0].y >> 4) & 0x0f0f0f0fu, h[5], h[7]);
            } else {
                h[0] = wv[r][0].x; h[1] = wv[r][0].y; h[2] = wv[r][0].z; h[3] = wv[r][0].w;
                h[4] = wv[r][1].x; h[5] = wv[r][1].y; h[6] = wv[r][1].z; h[7] = wv[r][1].w;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float s = kFp4 ? 0.0f : v[r * TT + t];
#pragma unroll
                for (int i = 0; i < 8; ++i) s = dot2_bf16(h[i], x[t][i], s);
                v[r * TT + t] = kFp4 ? fmaf(s, sc[r], v[r * TT + t]) : s;
            }
        }
    }
    // the warp's V sums: each step halves what a lane holds, until one is left
    int count = V, base = 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if (count > 1) {
            const int half = count / 2;
            const bool up = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < V / 2; ++i)
                if (i < half) {
                    const float p = v[i], q = v[i + half];
                    const float send = basalt_pick(up, p, q), keep = basalt_pick(up, q, p);
                    v[i] = keep + __shfl_xor_sync(0xffffffffU, send, o);
                }
            base += up ? half : 0;
            count = half;
        } else {
            v[0] += __shfl_xor_sync(0xffffffffU, v[0], o);
        }
    }
    constexpr int kLeft = V > 32 ? V / 32 : 1;
#pragma unroll
    for (int i = 0; i < kLeft; ++i) part[seg][rb * RW + (base + i) / TT][(base + i) % TT] = v[i];
    __syncthreads();
    const int r = tid / TT, t = tid % TT;
    if (r >= kSmallRows || t >= a.T) return;
    const float sum = ((part[0][r][t] + part[1][r][t]) + (part[2][r][t] + part[3][r][t])) * (a.scale[mi] ? *a.scale[mi] : 1.0f);
    const int64_t at = (int64_t) t * a.ld_y[mi] + blk * kSmallRows + r;
    if (a.epi == (int) Epilogue::AddBf16) {
        uint16_t* d = a.y16[mi] + at;
        *d = __bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(__ushort_as_bfloat16(*d)) + sum));
    } else if (a.epi == (int) Epilogue::Add) {
        a.y[mi][at] += sum;
    } else {
        a.y[mi][at] = sum;
    }
}

// runs the call here when its shape fits; false: the caller's path
inline bool gemm_small(const Call& c, const void* act, int T, hipStream_t s) {
    static const bool on = [] { const char* e = std::getenv("BASALT_GFX11_DRAFT_GEMM"); return !e || std::atoi(e) != 0; }();
    if (!on || !c.small || T < 1 || T > kSmallT || c.K % kSmallK != 0 || c.epi == Epilogue::SwiGLU || c.act_out ||
        c.n < 1 || c.n > kMaxMatrices || (c.fmt != Format::Nvfp4 && c.fmt != Format::Bf16))
        return false;
    SmallArgs a{};
    int b = 0;
    for (int i = 0; i < c.n; ++i) {
        const Matrix& m = c.m[i];
        if (m.rows % (c.fmt == Format::Nvfp4 ? 128 : kSmallRows) != 0 || ((uintptr_t) m.w & 15) != 0 || m.row_scales) return false;
        a.w[i] = m.w;
        a.sp[i] = m.scales ? m.scales : m.w + m.rows * (c.K / 2);
        a.scale[i] = m.scale;
        a.y[i] = m.y;
        a.y16[i] = m.y16;
        a.ld_y[i] = m.ld_y;
        a.block0[i] = b;
        b += (int) (m.rows / kSmallRows);
    }
    a.block0[c.n] = b;
    a.n = c.n;
    a.T = T;
    a.epi = (int) c.epi;
    a.K = c.K;
    a.act = static_cast<const uint16_t*>(act);
    constexpr int N4 = (int) Format::Nvfp4, B16 = (int) Format::Bf16;
    void (*fn)(SmallArgs) = c.fmt == Format::Nvfp4
        ? (T > 4 ? wgemm_small_kernel<N4, 8> : T > 2 ? wgemm_small_kernel<N4, 4> : wgemm_small_kernel<N4, 2>)
        : (T > 4 ? wgemm_small_kernel<B16, 8> : T > 2 ? wgemm_small_kernel<B16, 4> : wgemm_small_kernel<B16, 2>);
    launch_pdl(fn, dim3((unsigned) b), dim3(512), (size_t) 0, s, a);
    return true;
}

}  // namespace basalt::kernels::wgemm::detail

#endif