#include "hip/hip_runtime.h"
// src/prefill/q8_gemm_f16_gfx11.cuh - FP16 rows against Q8_0 blocks on the FP16 WMMA of RDNA3, included by q8_gemm.cu
// inside its namespace. That WMMA has the INT8 one's rate and sums the whole K extent in FP32, so there is no scale to
// fold per 32 values and nothing to quantize: a code times its block's scale is rounded once to FP16. A block: 256 rows
// x 128 tokens, 8 waves of 32 rows x 128 tokens, K in 64-value stages. A thread loads and widens one row and trades it
// with the lane of the other half, so only the activations go through shared memory (16 KiB).
#pragma once

constexpr int FQ_R = 256, FQ_T = 128, FQ_K = 64, FQ_G = 4;   // FQ_G: token tiles that share a run over the row tiles

__global__ void __launch_bounds__(256) wmma_q8_f16_kernel(const __grid_constant__ VArgs p, const uint16_t* __restrict__ x) {
#if defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    using h16_t = __fp16 __attribute__((__vector_size__(32)));
    using f8_t = float __attribute__((ext_vector_type(8)));
    using h2_t = _Float16 __attribute__((ext_vector_type(2)));
    constexpr int NT = FQ_T / 16, NA = FQ_T * 8 / 256;
    __shared__ __align__(16) uint4 sa[FQ_T * 8];   // a token's eight 16-byte chunks, permuted by row pair
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, id16 = lane & 15, hi = lane >> 4;

    const int gsz = FQ_G * p.total_tiles, grp = (int) blockIdx.x / gsz, rem = (int) blockIdx.x - grp * gsz;
    const int rg = min(FQ_G, p.tok_tiles - grp * FQ_G);
    const int tt = grp * FQ_G + rem % rg, rt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg sg = p.seg[si];
    const int row0 = (rt - sg.tile0) * FQ_R, tok0 = tt * FQ_T, row = row0 + tid;
    const int64_t K = p.K;

    const bool live = row < sg.rows;
    const int8_t* wp = p.w[si] + (int64_t) (live ? row : (int) sg.rows - 1) * ((K >> 5) * 34);
    const uint4* ap[NA];
    int as[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int c = tid + i * 256, t = c >> 3, k = c & 7;
        ap[i] = tok0 + t < p.ntok ? reinterpret_cast<const uint4*>(x + (int64_t) (tok0 + t) * K + k * 8) : nullptr;
        as[i] = t * 8 + (k ^ ((t >> 1) & 7));
    }
    uint4 ra[NA], rw[4];
    uint32_t rs[2];
    const auto fetch = [&](int64_t s) {
#pragma unroll
        for (int i = 0; i < NA; ++i) ra[i] = ap[i] != nullptr ? __ldg(ap[i] + s * 8) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int8_t* bp = wp + (2 * s + b) * 34;   // the FP16 scale, then 32 codes
            rs[b] = live ? *reinterpret_cast<const uint16_t*>(bp) : 0u;
            __builtin_memcpy(&rw[2 * b], bp + 2, 16);
            __builtin_memcpy(&rw[2 * b + 1], bp + 18, 16);
        }
    };

    f8_t acc[2][NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[0][n] = acc[1][n] = f8_t{0, 0, 0, 0, 0, 0, 0, 0};
    const h2_t magic = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    const int64_t ns = K / FQ_K;
    fetch(0);
    for (int64_t s = 0; s < ns; ++s) {
#pragma unroll
        for (int i = 0; i < NA; ++i) sa[as[i]] = ra[i];
        // a code as an FP16: 0x64xx is 1024 + xx, xx the code + 128
        uint32_t own[4][8];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const h2_t d = __builtin_bit_cast(h2_t, rs[g >> 1] * 0x10001u);
            const uint32_t q[4] = {rw[g].x, rw[g].y, rw[g].z, rw[g].w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t u = __builtin_amdgcn_perm(0x64646464u, q[i >> 1] ^ 0x80808080u, (i & 1) ? 0x04030402u : 0x04010400u);
                own[g][i] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2_t, u) + magic) * d);
            }
        }
        __syncthreads();
        if (s + 1 < ns) fetch(s + 1);
        __builtin_amdgcn_sched_barrier(0);   // the loads stay ahead of the products
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t w0[8], w1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t o = own[g][i];
                const uint32_t q = __builtin_amdgcn_permlanex16(o, o, 0x76543210u, 0xfedcba98u, false, false);
                w0[i] = hi ? q : o;
                w1[i] = hi ? o : q;
            }
            h16_t a0, a1;
            __builtin_memcpy(&a0, w0, 32);
            __builtin_memcpy(&a1, w1, 32);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int t = n * 16 + id16, z = (t >> 1) & 7;
                const uint4 v[2] = {sa[t * 8 + ((g * 2) ^ z)], sa[t * 8 + ((g * 2 + 1) ^ z)]};
                h16_t b;
                __builtin_memcpy(&b, v, 32);
                acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][n]);
                acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][n]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int tk = tok0 + n * 16 + id16;
        if (tk >= p.ntok) continue;
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = row0 + wave * 32 + m * 16 + 2 * e + hi;
                if (r >= sg.rows) continue;
                const float v = acc[m][n][e];
                if (p.epi == (int) Epilogue::StoreBF16) {
                    reinterpret_cast<__hip_bfloat16*>(sg.dst)[(int64_t) tk * sg.ld + r] = __float2bfloat16_rn(v);
                } else {
                    float* o = sg.dst + (int64_t) tk * sg.ld + r;
                    *o = p.epi == (int) Epilogue::Add ? __fadd_rn(*o, v) : v;
                }
            }
    }
#else
    (void) p; (void) x;
#endif
}
