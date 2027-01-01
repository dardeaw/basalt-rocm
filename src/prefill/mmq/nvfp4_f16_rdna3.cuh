#include "hip/hip_runtime.h"
// src/prefill/mmq/nvfp4_f16_rdna3.cuh - NVFP4 experts against FP16 rows on the FP16 WMMA of RDNA3, included by moe_mmq.cu
// after volta_hmma_nvfp4.cuh. The WMMA has the INT8 one's rate and sums the whole K extent in FP32: no scale to fold per
// 16 values and no activations to quantize, and a weight times its scale is exact in FP16. A block: 256 weight rows x 64
// rows of one expert, 8 waves of 32 weight rows, K in 64-value stages. A thread loads and widens one weight row and trades
// it with the lane of the other half; only the activations go through shared memory (8 KiB).
#pragma once

namespace nvfp4_f16_r3 {

constexpr int R = 256, T = 64;   // weight rows, activation rows

static inline bool covers(const int64_t w_rows, const int64_t w_cols) { return w_rows % R == 0 && w_cols % 64 == 0; }

// Rows [n][2 n_ff] of gate then up, FP16 times kGuScale, to h = silu(g) * u (the tails as in swiglu_clamped_quantize) in
// place over the gate half: FP16 times a power of two a row that puts the row's largest value in [2^9, 2^10), its inverse
// in `scale`. One row a block, four values a thread.
__global__ void swiglu_kernel(uint16_t * __restrict__ gu, float * __restrict__ scale, const int n_ff,
                              const float4 * __restrict__ tails, const int32_t * __restrict__ bounds, const int n) {
#if defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    __shared__ float top[32];
    const int tid = threadIdx.x, r = blockIdx.x;
    float sg = 1.0f / basalt::prefill::mmq::kGuScale, su = sg, sd = 1.0f;
    if (tails != nullptr) {
        int e = 0, end = n;
        while (end - e > 1) {
            const int m = (e + end) >> 1;
            if (bounds[m] <= r) e = m; else end = m;
        }
        const float4 t = tails[e];
        sg *= t.x;
        su *= t.y;
        sd = t.z;
    }
    uint16_t * const row = gu + (size_t) r * 2 * n_ff;
    const uint2 g = reinterpret_cast<const uint2 *>(row)[tid], u = reinterpret_cast<const uint2 *>(row + n_ff)[tid];
    const auto half4 = [](const uint2 v) {   // what passed FP16's range is held at its end
        const auto f = [](const float x) { return fmaxf(fminf(x, 65504.0f), -65504.0f); };
        const float2 a = __half22float2(__builtin_bit_cast(__half2, v.x)), b = __half22float2(__builtin_bit_cast(__half2, v.y));
        return make_float4(f(a.x), f(a.y), f(b.x), f(b.y));
    };
    const float4 gf = half4(g), uf = half4(u);
    const auto act = [&](const float a, const float b) {
        const float x = a * sg;
        return x / (1.0f + __expf(-x)) * (b * su) * sd;
    };
    const float h[4] = {act(gf.x, uf.x), act(gf.y, uf.y), act(gf.z, uf.z), act(gf.w, uf.w)};
    float m = fmaxf(fmaxf(fabsf(h[0]), fabsf(h[1])), fmaxf(fabsf(h[2]), fabsf(h[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if ((tid & 31) == 0) top[tid >> 5] = m;
    __syncthreads();
    for (int w = 0; w < (int) blockDim.x / 32; ++w) m = fmaxf(m, top[w]);
    int ex = 0;
    if (m > 0.0f && m < 3e38f) ex = min(max(9 - ilogbf(m), -120), 120);
    const float up = ldexpf(1.0f, ex);
    const __half2 a = __floats2half2_rn(h[0] * up, h[1] * up), b = __floats2half2_rn(h[2] * up, h[3] * up);
    reinterpret_cast<uint2 *>(row)[tid] = make_uint2(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b));
    if (tid == 0) scale[r] = ldexpf(1.0f, -ex);
#else
    (void) gu; (void) scale; (void) n_ff; (void) tails; (void) bounds; (void) n;
#endif
}

// OUT 1: BF16 rows (times act_scale of the activation row, where given), 2: FP16 rows times kGuScale. Slots as in
// volta_hmma_nvfp4: expert e's start at e + bounds[e] / T.
template <bool PTRS, int OUT>
__launch_bounds__(256)
static __global__ void kernel(const char * __restrict__ x, const uint16_t * __restrict__ act, const int act_ld,
                              const int32_t * __restrict__ src, const float * __restrict__ act_scale,
                              const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
                              uint16_t * __restrict__ dst, const int n_experts, const int bpr, const int stride,
                              const int64_t expert_blocks, const int slot_base) {
#if defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    using h16_t = __fp16 __attribute__((__vector_size__(32)));
    using f8_t = float __attribute__((ext_vector_type(8)));
    using h2_t = _Float16 __attribute__((ext_vector_type(2)));
    using v4u_t = uint32_t __attribute__((ext_vector_type(4)));
    struct alignas(4) Block { uint32_t w[9]; };   // four scale bytes, then 64 codes: groups of 16, low nibbles first
    constexpr int NT = T / 16, NA = T * 8 / 256;
    __shared__ __align__(16) uint4 sa[T * 8];
    __shared__ int ids[T];
    __shared__ float as_[T];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, id16 = lane & 15, hi = lane >> 4;

    const int slot = (int) blockIdx.y + slot_base;
    int ex = 0, end = n_experts;
    while (end - ex > 1) {
        const int m = (ex + end) >> 1;
        if (m + bounds[m] / T <= slot) ex = m; else end = m;
    }
    const int first = bounds[ex], jt = slot - ex - first / T, count = bounds[ex + 1] - first - jt * T;
    if (jt < 0 || count <= 0) return;
    const int c0 = first + jt * T, r0 = (int) blockIdx.x * R, nt = min(NT, (count + 15) >> 4);
    if (tid < min(count, T)) {
        ids[tid] = ids_dst[c0 + tid];
        as_[tid] = act_scale != nullptr ? act_scale[c0 + tid] : 1.0f;
    }
    const char * xe;
    if constexpr (PTRS) xe = reinterpret_cast<const char * const *>(x)[ex];
    else xe = x + (size_t) ex * expert_blocks * sizeof(Block);
    const Block * const wp = reinterpret_cast<const Block *>(xe) + (size_t) (r0 + tid) * bpr;

    const uint4 * ap[NA];
    int at[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int c = tid + i * 256, t = c >> 3, k = c & 7;
        ap[i] = t < count ? reinterpret_cast<const uint4 *>(act + (int64_t) (src ? src[c0 + t] : c0 + t) * act_ld + k * 8) : nullptr;
        at[i] = t * 8 + (k ^ ((t >> 1) & 7));
    }
    uint4 ra[NA];
    Block rw;
    const auto fetch = [&](const int s) {
#pragma unroll
        for (int i = 0; i < NA; ++i) ra[i] = ap[i] != nullptr ? __ldg(ap[i] + s * 8) : make_uint4(0, 0, 0, 0);
        rw = wp[s];
    };
    f8_t acc[2][NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[0][n] = acc[1][n] = f8_t{0, 0, 0, 0, 0, 0, 0, 0};
    fetch(0);
    for (int s = 0; s < bpr; ++s) {
#pragma unroll
        for (int i = 0; i < NA; ++i) sa[at[i]] = ra[i];
        uint32_t own[4][8];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sb = __half_as_ushort(volta_hmma_nvfp4::scale_f16((rw.w[0] >> (8 * g)) & 0xFFu));
            const h2_t d = __builtin_bit_cast(h2_t, sb * 0x10001u);
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // twice an E2M1 code as the high byte of its FP16: scale_f16 is half the scale
                const uint32_t c = rw.w[1 + 2 * g + (q & 1)] >> (q >= 2 ? 4 : 0);
                const uint32_t b = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, c & 0x07070707u) | ((c & 0x08080808u) << 4);
                own[g][2 * q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2_t, __builtin_amdgcn_perm(0u, b, 0x010c000cu)) * d);
                own[g][2 * q + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2_t, __builtin_amdgcn_perm(0u, b, 0x030c020cu)) * d);
            }
        }
        __syncthreads();
        if (s + 1 < bpr) fetch(s + 1);
        __builtin_amdgcn_sched_barrier(0);   // the loads stay ahead of the products
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t w0[8], w1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t o = own[g][i], q = __builtin_amdgcn_permlanex16(o, o, 0x76543210u, 0xfedcba98u, false, false);
                w0[i] = hi ? q : o;
                w1[i] = hi ? o : q;
            }
            h16_t a0, a1;
            __builtin_memcpy(&a0, w0, 32);
            __builtin_memcpy(&a1, w1, 32);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n >= nt) continue;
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

    // a lane holds every other row of its column: four values traded with the other half make a run of eight
    const auto swap16 = [](const float v) {
        const uint32_t u = __builtin_bit_cast(uint32_t, v);
        return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    };
    const auto f16_pair = [](const float a, const float b) { return __builtin_bit_cast(uint32_t, __floats2half2_rn(a, b)); };
    const auto bf_up = [](const float v) { const uint32_t u = __builtin_bit_cast(uint32_t, v); return u + 0x7fffu + ((u >> 16) & 1u); };
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        if (n >= nt) continue;
        const int c = n * 16 + id16;
        const bool live = c < count;
        const int64_t o = live ? (int64_t) ids[c] * stride : 0;
        const float f = OUT == 2 ? basalt::prefill::mmq::kGuScale : live ? as_[c] : 0.0f;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            v4u_t w;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float lo = acc[m][n][e], up = acc[m][n][e + 4], got = swap16(hi ? lo : up), own = hi ? up : lo;
                const float even = (hi ? got : own) * f, odd = (hi ? own : got) * f;
                w[e] = OUT == 1 ? (bf_up(even) >> 16) | (bf_up(odd) & 0xffff0000u) : f16_pair(even, odd);
            }
            if (live) *reinterpret_cast<v4u_t *>(dst + o + r0 + wave * 32 + m * 16 + 8 * hi) = w;
        }
    }
#else
    (void) x; (void) act; (void) act_ld; (void) src; (void) act_scale; (void) ids_dst; (void) bounds; (void) dst;
    (void) n_experts; (void) bpr; (void) stride; (void) expert_blocks; (void) slot_base;
#endif
}

static inline void launch(const basalt::prefill::mmq::Product & p, hipStream_t st) {
    const int64_t base = p.slot_rows > 0 ? p.slot_row0 / T : 0;
    const int64_t last = p.slot_rows > 0 ? (p.slot_row0 + p.slot_rows - 1) / T : p.total_rows / T;
    const dim3 grid((unsigned) (p.w_rows / R), (unsigned) (last - base + p.n + 1), 1);
    const char * x = p.w_ptrs != nullptr ? (const char *) p.w_ptrs : (const char *) p.w;
    const auto go = [&](auto k) {
        k<<<grid, 256, 0, st>>>(x, p.x16, (int) p.x16_ld, p.xq_ids, p.x16_scale, p.ids, p.bounds, reinterpret_cast<uint16_t *>(p.dst),
                                p.n, (int) (p.w_cols / 64), (int) p.ld_dst, (int64_t) (p.expert_bytes / 36), (int) base);
    };
    if (p.w_ptrs != nullptr) {
        if (p.dst_f16) go(kernel<true, 2>); else go(kernel<true, 1>);
    } else {
        if (p.dst_f16) go(kernel<false, 2>); else go(kernel<false, 1>);
    }
}

}  // namespace nvfp4_f16_r3
