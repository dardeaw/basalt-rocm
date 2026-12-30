#include "hip/hip_runtime.h"
// src/models/qwen4exp/kernels/hc_fp8_mix_wide_gfx12.cuh - gfx12: the hyper-connection read of a wide window (the draft
// layer reading a prompt, hundreds of tokens a call) on the prompt path's FP8 WMMA product.  hc_fp8_mix_volta.cuh's down and
// up kernels are shaped for the few tokens of a verify window; a wide one spends most of its time in their scalar sums.
// The arithmetic is the prompt path's (one E4M3 scale a token row, products finished in BF16), so a token's bits here are
// not a verify window's: only windows of kWideColumns tokens and more come here, and no verify window is that wide.
#pragma once

#include "volta/fp8_hmma_volta.cuh"

#include "hc_fp8_mix_volta.cuh"

namespace basalt::kernels {
namespace {
namespace hcw {

constexpr int kWideColumns = 64;
constexpr int kUpSlice = 192;   // tokens an up product: its FP32 rows stay inside the read's scratch

// a token's normalized row as E4M3 codes with one scale (the combine's codes carry one a K segment)
__global__ void __launch_bounds__(256) encode_rows(const Bf* __restrict__ z, std::uint8_t* __restrict__ codes,
                                                   float* __restrict__ scales) {
    constexpr int kPer = G::kTotal / 256;
    const int tid = threadIdx.x, lane = tid % 32;
    const std::int64_t at = (std::int64_t) blockIdx.x * G::kTotal + tid * kPer;
    float v[kPer];
    float mx = 0.F;
#pragma unroll
    for (int i = 0; i < kPer; i += 8) {
        const Bf16x8Pack b = load_vec<Bf16x8Pack>(z + at + i);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 x = __bfloat1622float2(b.pair[p]);
            v[i + 2 * p] = x.x;
            v[i + 2 * p + 1] = x.y;
            mx = fmaxf(mx, fmaxf(fabsf(x.x), fabsf(x.y)));
        }
    }
    __shared__ float maxima[8];
    mx = warp_max(mx);
    if (lane == 0) maxima[tid / 32] = mx;
    __syncthreads();
    float top = maxima[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) top = fmaxf(top, maxima[i]);
    const float scale = top / 448.F, inverse = scale > 0 ? 1.F / scale : 0.F;
    if (tid == 0) scales[blockIdx.x] = scale;
#pragma unroll
    for (int i = 0; i < kPer; i += 8) {
        alignas(8) std::uint16_t bits[4];
#pragma unroll
        for (int p = 0; p < 4; ++p)
            bits[p] = __hip_cvt_float2_to_fp8x2(make_float2(v[i + 2 * p] * inverse, v[i + 2 * p + 1] * inverse),
                                               __HIP_SATFINITE, __HIP_E4M3);
        store_vec(codes + at + i, load_vec<uint2>(bits));
    }
}

// the down product's rows: SiLU, their E4M3 codes and scale, and the injection dots (finish_small_down's sums)
__global__ void __launch_bounds__(256) finish_down(const float* __restrict__ lo, std::uint8_t* __restrict__ codes,
                                                   float* __restrict__ scales, const float* __restrict__ partials,
                                                   float* inject_out) {
    const int tid = threadIdx.x, lane = tid % 32;
    const std::int64_t t = blockIdx.x;
    static_assert(G::kRank == 256);
    const float v = silu(lo[t * G::kRank + tid] * .25F);
    __shared__ float maxima[8];
    const float mx = warp_max(fabsf(v));
    if (lane == 0) maxima[tid / 32] = mx;
    __syncthreads();
    float top = maxima[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) top = fmaxf(top, maxima[i]);
    const float scale = top > 0 ? top / 448.F : 0.F, inverse = scale > 0 ? 1.F / scale : 0.F;
    if (tid == 0) scales[t] = scale;
    codes[t * G::kRank + tid] = (std::uint8_t) __hip_cvt_float_to_fp8(v * inverse, __HIP_SATFINITE, __HIP_E4M3);
    if (inject_out != nullptr && tid < G::kStreams) {
        float dot = 0;
#pragma unroll
        for (int p = 0; p < hcv::kParts; ++p) dot += partials[(t * hcv::kParts + p) * G::kStreams + tid];
        inject_out[t * G::kStreams + tid] = dot;
    }
}

// the up product's gates over the normalized rows, and the mean of the streams
__global__ void __launch_bounds__(256) mix_rows(const float* __restrict__ gated, const Bf* __restrict__ z,
                                                float* __restrict__ mixed) {
    constexpr int H = G::kWidth;
    const std::int64_t t = blockIdx.x;
    for (int f = threadIdx.x * 4; f < H; f += 256 * 4) {
        float sum[4] = {0.F, 0.F, 0.F, 0.F};
#pragma unroll
        for (int s = 0; s < G::kStreams; ++s) {
            const std::int64_t at = t * G::kTotal + s * H + f;
            const float4 g = load_vec<float4>(gated + at);
            const float w[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[i] += sigmoid(w[i]) * __bfloat162float(z[at + i]);
        }
        store_vec(mixed + t * H + f, make_float4(sum[0] * .25F, sum[1] * .25F, sum[2] * .25F, sum[3] * .25F));
    }
}

}  // namespace hcw
}  // namespace
}  // namespace basalt::kernels