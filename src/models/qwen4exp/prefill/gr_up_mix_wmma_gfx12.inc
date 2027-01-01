#include "hip/hip_runtime.h"
// src/models/qwen4exp/prefill/gr_up_mix_wmma_gfx12.inc - gr_up_mix on the BF16 WMMA of RDNA4 and RDNA3, included by kernels_body_hc.inc
// (per shape).  gr_up_mix_kernel's tiles and arithmetic: 128 tokens x 32 columns d of the four streams.  A wave takes 32
// tokens x 16 columns, one 16-row tile a stream, so a thread ends with all four gates of its 16 tokens at one column and
// mixes them without another trip through shared memory.  K in 32-value stages through two buffers.
constexpr int GW_BM = 128, GW_BD = 32, GW_K = 32, GW_NT = 256;
static_assert(HC == 4 && N % GW_BD == 0 && LR % GW_K == 0, "gr_up_mix wmma tiles");
template <class RT>
__global__ void __launch_bounds__(GW_NT) gr_up_mix_wmma_kernel(const uint16_t* __restrict__ lo16,
                                                               const uint16_t* __restrict__ w_up, const RT* __restrict__ R,
                                                               const float* __restrict__ rs, const float* __restrict__ w,
                                                               float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                                               uint16_t* __restrict__ mixed_h, int64_t T) {
#if defined(__gfx1200__) || defined(__gfx1201__) || (defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__))
    // the operands and the results' rows as in q8_gemm_wmma_gfx12.cuh
#if defined(BASALT_GFX11)
    using op_t = short __attribute__((ext_vector_type(16)));
    constexpr int OP_HI = 0, TK_HI = 1, TK_E = 2;
#define GW_WMMA __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32
#else
    using op_t = short __attribute__((ext_vector_type(8)));
    constexpr int OP_HI = 8, TK_HI = 8, TK_E = 1;
#define GW_WMMA __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12
#endif
    using v8f_t = float __attribute__((ext_vector_type(8)));
    __shared__ __align__(32) uint16_t sa[2][GW_BM * GW_K];
    __shared__ __align__(32) uint16_t sb[2][HC * GW_BD * GW_K];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, id16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 3, wn = wave >> 2;
    const int64_t t0 = (int64_t) blockIdx.y * GW_BM;
    const int d0 = (int) blockIdx.x * GW_BD;
    // a thread's loads a stage: a 16-byte chunk of two token rows and of two weight rows (stream row / 32, column row % 32)
    const int r0 = tid >> 2, r1 = r0 + 64, ch = (tid & 3) * 8;
    const bool ok0 = t0 + r0 < T, ok1 = t0 + r1 < T;
    const uint16_t *a0 = lo16 + (t0 + r0) * LR + ch, *a1 = lo16 + (t0 + r1) * LR + ch;
    const uint16_t *b0 = w_up + (int64_t) ((r0 >> 5) * N + d0 + (r0 & 31)) * LR + ch,
                   *b1 = w_up + (int64_t) ((r1 >> 5) * N + d0 + (r1 & 31)) * LR + ch;
    uint4 ra0, ra1, rb0, rb1;
    const auto fetch = [&](int k) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        ra0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(a0 + k)) : z;
        ra1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(a1 + k)) : z;
        rb0 = __ldg(reinterpret_cast<const uint4*>(b0 + k));
        rb1 = __ldg(reinterpret_cast<const uint4*>(b1 + k));
    };
    const auto put = [&](int b) {
        *reinterpret_cast<uint4*>(sa[b] + r0 * GW_K + ch) = ra0;
        *reinterpret_cast<uint4*>(sa[b] + r1 * GW_K + ch) = ra1;
        *reinterpret_cast<uint4*>(sb[b] + r0 * GW_K + ch) = rb0;
        *reinterpret_cast<uint4*>(sb[b] + r1 * GW_K + ch) = rb1;
    };
    v8f_t acc[2][HC];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int c = 0; c < HC; ++c) acc[m][c] = v8f_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fetch(0);
    put(0);
    __syncthreads();
    if (GW_K < LR) fetch(GW_K);
    for (int k0 = 0; k0 < LR; k0 += GW_K) {
        const int b = (k0 / GW_K) & 1;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 16 + hi * OP_HI;
            op_t a[2];
#pragma unroll
            for (int m = 0; m < 2; ++m)
                a[m] = *reinterpret_cast<const op_t*>(sa[b] + (wm * 32 + 16 * m + id16) * GW_K + ko);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const op_t bw = *reinterpret_cast<const op_t*>(sb[b] + (c * GW_BD + wn * 16 + id16) * GW_K + ko);
#pragma unroll
                for (int m = 0; m < 2; ++m) acc[m][c] = GW_WMMA(a[m], bw, acc[m][c]);
            }
        }
        if (k0 + GW_K < LR) {
            put(b ^ 1);
            __syncthreads();
            if (k0 + 2 * GW_K < LR) fetch(k0 + 2 * GW_K);
        }
    }
    const int d = d0 + wn * 16 + id16;
    float wc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) wc[c] = w[c * N + d];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t t = t0 + wm * 32 + 16 * m + TK_HI * hi + TK_E * e;
            if (t >= T) continue;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                s = fmaf(rv(R[t * D + c * N + d]) * rs[t * HC + c] * wc[c], sigm(acc[m][c][e]), s);
            s /= (float) HC;
            const int64_t i = t * N + d;
            if (mixed) mixed[i] = s;
            if (mixed16) mixed16[i] = bf(s);
            if (mixed_h) mixed_h[i] = hf(s);
        }
#undef GW_WMMA
#else
    (void) lo16; (void) w_up; (void) R; (void) rs; (void) w; (void) mixed; (void) mixed16; (void) mixed_h; (void) T;
#endif
}

// RDNA3, many tokens: 256 tokens x 32 columns.  A thread keeps its token's 64 values in registers and trades them with
// the lane of the other half, so only the weights' 128 rows (four streams x 32 columns) go through shared memory.  The
// products add up in the kernel above's order: the same bits.
constexpr int GX_BM = 256, GX_R = HC * GW_BD;
template <class RT>
__global__ void __launch_bounds__(256) gr_up_mix_wide_kernel(const uint16_t* __restrict__ lo16,
                                                             const uint16_t* __restrict__ w_up, const RT* __restrict__ R,
                                                             const float* __restrict__ rs, const float* __restrict__ w,
                                                             float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                                             uint16_t* __restrict__ mixed_h, int64_t T) {
#if defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    using op_t = short __attribute__((ext_vector_type(16)));
    using v8f_t = float __attribute__((ext_vector_type(8)));
    static_assert(LR % 64 == 0 && GX_R == 128, "gr_up_mix wide tiles");
    constexpr int NA = GX_R * 8 / 256;
    __shared__ __align__(16) uint4 sw[GX_R * 8];   // a row's eight 16-byte pieces, permuted by row pair
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, id16 = lane & 15, hi = lane >> 4;
    const int64_t t0 = (int64_t) blockIdx.y * GX_BM, tok = t0 + tid;
    const int d0 = (int) blockIdx.x * GW_BD;
    const uint4* const xp = tok < T ? reinterpret_cast<const uint4*>(lo16 + tok * LR) : nullptr;
    const uint4* wp[NA];
    int at[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int c = tid + i * 256, r = c >> 3, k = c & 7;
        wp[i] = reinterpret_cast<const uint4*>(w_up + (int64_t) ((r >> 5) * N + d0 + (r & 31)) * LR + k * 8);
        at[i] = r * 8 + (k ^ ((r >> 1) & 7));
    }
    uint4 rx[8], rw[NA];
    const auto fetch = [&](int s) {
#pragma unroll
        for (int i = 0; i < 8; ++i) rx[i] = xp != nullptr ? __ldg(xp + s * 8 + i) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < NA; ++i) rw[i] = __ldg(wp[i] + s * 8);
    };
    v8f_t acc[2][HC * 2];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < HC * 2; ++n) acc[m][n] = v8f_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    constexpr int NS = LR / 64;
    fetch(0);
#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
#pragma unroll
        for (int i = 0; i < NA; ++i) sw[at[i]] = rw[i];
        uint4 own[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) own[i] = rx[i];
        __syncthreads();
        if (s + 1 < NS) fetch(s + 1);
        __builtin_amdgcn_sched_barrier(0);   // the loads stay ahead of the products
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t o[8] = {own[2 * g].x, own[2 * g].y, own[2 * g].z, own[2 * g].w,
                                   own[2 * g + 1].x, own[2 * g + 1].y, own[2 * g + 1].z, own[2 * g + 1].w};
            uint32_t u0[8], u1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = __builtin_amdgcn_permlanex16(o[i], o[i], 0x76543210u, 0xfedcba98u, false, false);
                u0[i] = hi ? q : o[i];
                u1[i] = hi ? o[i] : q;
            }
            op_t a0, a1;
            __builtin_memcpy(&a0, u0, 32);
            __builtin_memcpy(&a1, u1, 32);
#pragma unroll
            for (int n = 0; n < HC * 2; ++n) {
                const int r = n * 16 + id16, z = (r >> 1) & 7;
                const uint4 v[2] = {sw[r * 8 + ((g * 2) ^ z)], sw[r * 8 + ((g * 2 + 1) ^ z)]};
                op_t b;
                __builtin_memcpy(&b, v, 32);
                acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b, acc[0][n]);
                acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b, acc[1][n]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int d = d0 + h * 16 + id16;
        float wc[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) wc[c] = w[c * N + d];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int64_t t = t0 + wave * 32 + 16 * m + 2 * e + hi;
                if (t >= T) continue;
                float s = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c)
                    s = fmaf(rv(R[t * D + c * N + d]) * rs[t * HC + c] * wc[c], sigm(acc[m][c * 2 + h][e]), s);
                s /= (float) HC;
                const int64_t i = t * N + d;
                if (mixed) mixed[i] = s;
                if (mixed16) mixed16[i] = bf(s);
                if (mixed_h) mixed_h[i] = hf(s);
            }
    }
#else
    (void) lo16; (void) w_up; (void) R; (void) rs; (void) w; (void) mixed; (void) mixed16; (void) mixed_h; (void) T;
#endif
}
