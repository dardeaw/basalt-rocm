#include "hip/hip_runtime.h"
// src/prefill/q8_gemm_wmma_gfx12.cuh - the Q8 plane product on the INT8 WMMA of RDNA4 and RDNA3, included by q8_gemm.cu inside its
// namespace. The dp4a kernel's arithmetic: each 32-value block's exact int32 sum (two 16x16x16 products),
// widened exactly to fp32, then acc = fmaf(sum * w_scale, a_scale, acc) block by block in K order, and its epilogue, so
// the stored bits are the same. A block: 128 tokens x 128 rows, 8 waves of 32 tokens x 64 rows, K in 64-value stages
// through two buffers (i8_gemm.cu's volta_gemm_128_kernel), a stage's block scales beside them.
#pragma once

constexpr int WQ_B = 128, WQ_K = 64, WQ_NT = 256;

__global__ void __launch_bounds__(WQ_NT) wmma_q8_gemm_kernel(const __grid_constant__ VArgs p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || (defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__))
    __shared__ __align__(16) unsigned char sa[2][WQ_B * WQ_K];
    __shared__ __align__(16) unsigned char sw_[2][WQ_B * WQ_K];
    __shared__ __align__(16) float ssa[2][2][WQ_B];
    __shared__ __align__(16) float ssw[2][2][WQ_B];
    // A lane's operand is its half of a row of 16 on RDNA4 and the whole row on RDNA3; its eight results are adjacent
    // tokens on RDNA4 and every other one on RDNA3.
#if defined(BASALT_GFX11)
    using op_t = int __attribute__((ext_vector_type(4)));
    constexpr int OP_HI = 0, TK_HI = 1, TK_E = 2;
#define WQ_WMMA __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32
#else
    using op_t = int __attribute__((ext_vector_type(2)));
    constexpr int OP_HI = 8, TK_HI = 8, TK_E = 1;
#define WQ_WMMA __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12
#endif
    using v8i_t = int __attribute__((ext_vector_type(8)));
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int id16 = lane & 15, hi = lane >> 4;

    // the dp4a kernel's raster: VG row tiles a group, every token tile of the group before the next group
    const int gsz = VG * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * VG <= p.total_tiles ? VG : (p.total_tiles - grp * VG);
    const int rt = grp * VG + rem % rg, tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg sg = p.seg[si];
    const int8_t* W = p.w[si];
    const int row0 = (rt - sg.tile0) * WQ_B, tok0 = tt * WQ_B;
    const int64_t K = p.K;

    // a thread's loads a stage: two 16-byte chunks of tokens, two of rows, one token scale, one row scale
    const int r0 = tid >> 2, c0 = tid & 3, r1 = r0 + WQ_B / 2;
    const int s0 = r0 * WQ_K + ((c0 ^ ((r0 >> 1) & 3)) << 4), s1 = r1 * WQ_K + ((c0 ^ ((r1 >> 1) & 3)) << 4);
    const bool ta0 = tok0 + r0 < p.ntok, ta1 = tok0 + r1 < p.ntok, wa0 = row0 + r0 < sg.rows, wa1 = row0 + r1 < sg.rows;
    // the codes K apart a row, or in panels (q8_gemm.hpp): 64 apart, the next stage a panel's rows further
    const int64_t ld = p.panel ? WQ_K : K;
    const int ka = p.panel ? min(WQ_B, p.ntok - tok0) : 1;
    const int8_t *a0p = p.a + (int64_t) tok0 * K + r0 * ld + c0 * 16, *a1p = a0p + WQ_B / 2 * ld;
    // the weights as planes, or the Q8_0 blocks themselves: 34 bytes, the FP16 scale before the 32 codes
    const bool blk = sg.w_scale == nullptr;
    const int64_t lw = blk ? (K >> 5) * 34 : K;
    const int kw = blk ? 68 : WQ_K;
    const int8_t *w0p = W + (int64_t) (row0 + r0) * lw + (blk ? (c0 >> 1) * 34 + 2 + (c0 & 1) * 16 : c0 * 16), *w1p = w0p + WQ_B / 2 * lw;
    const int skb = tid >> 7, sx = tid & 127;
    const int8_t* wsp = blk ? W + (int64_t) (row0 + sx) * lw + skb * 34
                            : reinterpret_cast<const int8_t*>(sg.w_scale + (int64_t) skb * sg.w_sc_ld + row0 + sx);
    const int64_t kws = blk ? 68 : 4 * (int64_t) sg.w_sc_ld;
    const bool wsa = !blk || row0 + sx < sg.rows;   // both planes are padded to 128
    uint4 ra0, ra1, rw0, rw1;
    float rsa, rsw;
    const auto fetch = [&](int64_t k) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        ra0 = ta0 ? __ldg(reinterpret_cast<const uint4*>(a0p + k * ka)) : z;
        ra1 = ta1 ? __ldg(reinterpret_cast<const uint4*>(a1p + k * ka)) : z;
        rw0 = wa0 ? __ldg(reinterpret_cast<const uint4*>(w0p + (k >> 6) * kw)) : z;
        rw1 = wa1 ? __ldg(reinterpret_cast<const uint4*>(w1p + (k >> 6) * kw)) : z;
        const int64_t kb = (k >> 5) + skb;
        rsa = __ldg(p.a_scale + kb * p.a_sc_ld + tok0 + sx);
        rsw = wsa ? __half2float(*reinterpret_cast<const __half*>(wsp + (k >> 6) * kws)) : 0.0f;
    };
    const auto put = [&](int b) {
        *reinterpret_cast<uint4*>(sa[b] + s0) = ra0;
        *reinterpret_cast<uint4*>(sa[b] + s1) = ra1;
        *reinterpret_cast<uint4*>(sw_[b] + s0) = rw0;
        *reinterpret_cast<uint4*>(sw_[b] + s1) = rw1;
        ssa[b][skb][sx] = rsa;
        ssw[b][skb][sx] = rsw;
    };

    const int wm = wave & 3, wn = wave >> 2;
    const int ar = wm * 32 + id16, wr = wn * 64 + id16, tk8 = wm * 32 + TK_HI * hi;
    const int swz = (id16 >> 1) & 3;   // the tiles' first rows are multiples of 16: one swizzle for all
    float acc[2][4][8];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[m][n][e] = 0.0f;

    fetch(0);
    put(0);
    __syncthreads();
    if (WQ_K < K) fetch(WQ_K);
    // the products start from the bits of 1.5 * 2^23, so an int32 sum n reads back as the float 12582912 + n (exact here)
    constexpr int WQ_BIAS = 0x4B400000;
    const v8i_t bias = {WQ_BIAS, WQ_BIAS, WQ_BIAS, WQ_BIAS, WQ_BIAS, WQ_BIAS, WQ_BIAS, WQ_BIAS};
    for (int64_t k0 = 0; k0 < K; k0 += WQ_K) {
        const int b = (int) ((k0 >> 6) & 1);
#pragma unroll 1   // both blocks' operands at once do not fit the registers (RDNA3 spilled 181)
        for (int kb = 0; kb < 2; ++kb) {
            op_t a[2][2];
            float da[2][8];
            const int o0 = (((2 * kb) ^ swz) << 4) + OP_HI * hi, o1 = (((2 * kb + 1) ^ swz) << 4) + OP_HI * hi;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                a[m][0] = *reinterpret_cast<const op_t*>(sa[b] + (ar + 16 * m) * WQ_K + o0);
                a[m][1] = *reinterpret_cast<const op_t*>(sa[b] + (ar + 16 * m) * WQ_K + o1);
#pragma unroll
                for (int e = 0; e < 8; ++e) da[m][e] = ssa[b][kb][tk8 + 16 * m + TK_E * e];
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const op_t w0 = *reinterpret_cast<const op_t*>(sw_[b] + (wr + 16 * n) * WQ_K + o0);
                const op_t w1 = *reinterpret_cast<const op_t*>(sw_[b] + (wr + 16 * n) * WQ_K + o1);
                const float dw = ssw[b][kb][wr + 16 * n], db = -12582912.0f * dw;   // exact: dw is an FP16 value
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    v8i_t c = WQ_WMMA(true, a[m][0], true, w0, bias, false);
                    c = WQ_WMMA(true, a[m][1], true, w1, c, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[m][n][e] = fmaf(fmaf(__int_as_float(c[e]), dw, db), da[m][e], acc[m][n][e]);
                }
            }
        }
        if (k0 + WQ_K < K) {
            put(b ^ 1);
            __syncthreads();
            if (k0 + 2 * WQ_K < K) fetch(k0 + 2 * WQ_K);
        }
    }

#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int r = row0 + wr + 16 * n;
        if (r < sg.rows) {
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int tk = tok0 + tk8 + 16 * m + TK_E * e;
                    if (tk < p.ntok) {
                        if (p.epi == (int) Epilogue::StoreBF16) {
                            reinterpret_cast<__hip_bfloat16*>(sg.dst)[(int64_t) tk * sg.ld + r] = __float2bfloat16_rn(acc[m][n][e]);
                        } else {
                            float* o = sg.dst + (int64_t) tk * sg.ld + r;
                            *o = p.epi == (int) Epilogue::Add ? __fadd_rn(*o, acc[m][n][e]) : acc[m][n][e];
                        }
                    }
                }
        }
    }
#undef WQ_WMMA
#else
    (void) p;
#endif
}

// 96 tokens or more; BASALT_Q8_DP4A=1 keeps the dp4a kernel
bool wmma_q8_takes(int64_t rows) {
    static const bool off = [] {
        const char* e = std::getenv("BASALT_Q8_DP4A");
        return e != nullptr && *e != '\0' && *e != '0';
    }();
    return !off && rows >= 96 && (::volta::is_gfx12() || ::volta::is_gfx11());   // the WMMA kernel is an empty stub elsewhere
}