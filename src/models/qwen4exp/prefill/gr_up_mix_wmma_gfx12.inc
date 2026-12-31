#include "hip/hip_runtime.h"
// src/models/qwen4exp/prefill/gr_up_mix_wmma_gfx12.inc - gr_up_mix on RDNA4's BF16 WMMA, included by kernels_body_hc.inc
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
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8s_t = short __attribute__((ext_vector_type(8)));
    using v8f_t = float __attribute__((ext_vector_type(8)));
    __shared__ __align__(16) uint16_t sa[2][GW_BM * GW_K];
    __shared__ __align__(16) uint16_t sb[2][HC * GW_BD * GW_K];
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
            const int ko = kh * 16 + hi * 8;
            v8s_t a[2];
#pragma unroll
            for (int m = 0; m < 2; ++m)
                a[m] = *reinterpret_cast<const v8s_t*>(sa[b] + (wm * 32 + 16 * m + id16) * GW_K + ko);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const v8s_t bw = *reinterpret_cast<const v8s_t*>(sb[b] + (c * GW_BD + wn * 16 + id16) * GW_K + ko);
#pragma unroll
                for (int m = 0; m < 2; ++m) acc[m][c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[m], bw, acc[m][c]);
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
            const int64_t t = t0 + wm * 32 + 16 * m + 8 * hi + e;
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
#else
    (void) lo16; (void) w_up; (void) R; (void) rs; (void) w; (void) mixed; (void) mixed16; (void) mixed_h; (void) T;
#endif
}
