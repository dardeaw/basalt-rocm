#pragma once
// GFX12 (RDNA4) native INT8 WMMA kernel for GGML_TYPE_Q8_0 x block_q8_1_mmq (dense & MoE).
// Uses __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12 directly on Q8_0 int8 weights and Q8_1_mmq int8 activations
// with 128x128x64 swizzled LDS tiles (18,944 B <= 32 KiB -> 2 blocks/CU, 0 scratch spill).

#ifdef BASALT_ROCM
#include "mmq.cuh"
#include <hip/hip_fp16.h>
#include <cstring>

namespace gfx12_wmma_q8_0 {

constexpr int kBM = 128, kBN = 128, kBK = 64;
constexpr int kThreads = 256;
constexpr int kWarpsM = 2, kWarpsN = 4, kMI = 4, kNI = 2;

static inline bool covers(const int64_t w_rows, const int64_t w_cols, const int n_experts) {
#if defined(BASALT_ROCM) && !defined(BASALT_GFX12) && !defined(BASALT_GFX11)
    // the kernel is a stub off RDNA3/3.5/4: the portable path runs
    return false;
#endif
    return w_rows > 0 && (w_rows % kBM == 0) && w_cols > 0 && (w_cols % 128 == 0) && n_experts >= 1 && n_experts <= 32;
}

template <bool has_x_ptrs, bool has_bounds>
__launch_bounds__(kThreads, 2)
static __global__ void kernel(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                              const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                              const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v2i_t = int __attribute__((ext_vector_type(2)));
    using v8i_t = int __attribute__((ext_vector_type(8)));
    using v8f_t = float __attribute__((ext_vector_type(8)));

    __shared__ __align__(16) unsigned char As[kBM * kBK];   // 8,192 B
    __shared__ __align__(16) unsigned char Bs[kBN * kBK];   // 8,192 B
    __shared__ __align__(16) float sA[2 * kBM];             // 1,024 B
    __shared__ __align__(16) float sB[2 * kBN];             // 1,024 B
    __shared__ __align__(16) int ids[kBN];                  //   512 B

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int expert = 0, first = 0, count = 0, row0 = 0;
    if constexpr (has_bounds) {
        const int slot = blockIdx.y;
        const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
        expert = __popc(__ballot_sync(0xffffffffu, lane < n_experts && slot > lane + endb / kBN));
        if (expert >= n_experts) return;
        first = expert_bounds[expert];
        const int jt = slot - expert - first / kBN;
        count = expert_bounds[expert + 1] - first - jt * kBN;
        if (jt < 0 || count <= 0) return;
        row0 = first + jt * kBN;
    } else {
        const int jt = blockIdx.y;
        row0 = jt * kBN;
        count = ncols_y - row0;
        if (count <= 0) return;
    }
    const int ncnt = min(count, kBN);
    const int it = blockIdx.x;

    if (tid < kBN && tid < ncnt) ids[tid] = ids_dst ? ids_dst[row0 + tid] : (row0 + tid);

    const uint8_t * xe = has_x_ptrs
        ? reinterpret_cast<const uint8_t * const *>(x)[expert]
        : (reinterpret_cast<const uint8_t *>(x) + (size_t) expert * stride_channel_x * sizeof(block_q8_0));
    const uint8_t * xrow0 = xe + (size_t) it * kBM * bpr * sizeof(block_q8_0);

    // Weight loader: 256 threads = 128 rows x 2 block_q8_0 (32 values each -> 64 values/step)
    const int wr = tid >> 1, wsb = tid & 1;
    const uint8_t * w_ptr = xrow0 + ((size_t) wr * bpr + wsb) * sizeof(block_q8_0);
    const int w_swz0 = wr * kBK + (((2 * wsb + 0) ^ ((wr >> 1) & 3)) << 4);
    const int w_swz1 = wr * kBK + (((2 * wsb + 1) ^ ((wr >> 1) & 3)) << 4);

    // Activation loader: 256 threads x 2 uint4 = 512 uint4 = 128 cols x 64 bytes
    const int br0 = tid >> 2, br1 = (tid + kThreads) >> 2, c16 = tid & 3;
    const int a_swz0 = br0 * kBK + ((c16 ^ ((br0 >> 1) & 3)) << 4);
    const int a_swz1 = br1 * kBK + ((c16 ^ ((br1 >> 1) & 3)) << 4);
    const uint8_t * ab = reinterpret_cast<const uint8_t *>(y) + (size_t) row0 * sizeof(block_q8_1_mmq);
    const size_t aoff0 = (size_t) min(br0, ncnt - 1) * sizeof(block_q8_1_mmq);
    const size_t aoff1 = (size_t) min(br1, ncnt - 1) * sizeof(block_q8_1_mmq);
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);

    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int id16 = lane & 15, hi = lane >> 4;
    const int a_row0 = wm * 16 * kMI + id16;
    const int b_row0 = wn * 16 * kNI + id16;
    const int aswz = (a_row0 >> 1) & 3;
    const int bswz = (b_row0 >> 1) & 3;
    const int c_row = wm * 16 * kMI + 8 * hi;
    const int c_col = wn * 16 * kNI + id16;
    const bool active = wn * 16 * kNI < ncnt;

    v8f_t sum[kMI][kNI];
    const v8f_t zero8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const v8i_t zero8i = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) sum[mi][ni] = zero8f;

    const int nsteps = bpr >> 1;  // each step = 2 block_q8_0 = 64 elements
    for (int s = 0; s < nsteps; ++s) {
        // Load 1 block_q8_0 (2B half + 32B int8) per thread
        const uint8_t * wp = w_ptr + (size_t) (2 * s) * sizeof(block_q8_0);
        uint16_t dh;
        std::memcpy(&dh, wp, 2);
        uint4 wq0, wq1;
        std::memcpy(&wq0, wp + 2, 16);
        std::memcpy(&wq1, wp + 18, 16);

        // Load 2 activation uint4 + scales
        const size_t step_off = (size_t) (s >> 1) * a_kb_stride;
        const int half64 = s & 1;
        const int sub_off = 16 + 64 * half64 + 16 * c16;
        const uint8_t * ap0 = ab + aoff0 + step_off;
        const uint8_t * ap1 = ab + aoff1 + step_off;
        const uint4 aq0 = __ldg(reinterpret_cast<const uint4 *>(ap0 + sub_off));
        const uint4 aq1 = __ldg(reinterpret_cast<const uint4 *>(ap1 + sub_off));
        float as0 = 0.f, as1 = 0.f;
        if (c16 < 2) {
            as0 = __ldg(reinterpret_cast<const float *>(ap0) + 2 * half64 + c16);
            as1 = __ldg(reinterpret_cast<const float *>(ap1) + 2 * half64 + c16);
        }

        if (s > 0) __syncthreads();
        *reinterpret_cast<uint4 *>(As + w_swz0) = wq0;
        *reinterpret_cast<uint4 *>(As + w_swz1) = wq1;
        sA[wsb * kBM + wr] = __half2float(*reinterpret_cast<const __half *>(&dh));
        *reinterpret_cast<uint4 *>(Bs + a_swz0) = aq0;
        *reinterpret_cast<uint4 *>(Bs + a_swz1) = aq1;
        if (c16 < 2) {
            sB[c16 * kBN + br0] = as0;
            sB[c16 * kBN + br1] = as1;
        }
        __syncthreads();

        if (active) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int k16_0 = 2 * b, k16_1 = 2 * b + 1;
                const int a_off0 = ((k16_0 ^ aswz) << 4) + (hi << 3);
                const int a_off1 = ((k16_1 ^ aswz) << 4) + (hi << 3);
                const int b_off0 = ((k16_0 ^ bswz) << 4) + (hi << 3);
                const int b_off1 = ((k16_1 ^ bswz) << 4) + (hi << 3);
                v2i_t fb0[kNI], fb1[kNI];
                float db[kNI];
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    fb0[ni] = *reinterpret_cast<const v2i_t *>(Bs + (b_row0 + 16 * ni) * kBK + b_off0);
                    fb1[ni] = *reinterpret_cast<const v2i_t *>(Bs + (b_row0 + 16 * ni) * kBK + b_off1);
                    db[ni] = sB[b * kBN + c_col + 16 * ni];
                }
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi) {
                    const v2i_t fa0 = *reinterpret_cast<const v2i_t *>(As + (a_row0 + 16 * mi) * kBK + a_off0);
                    const v2i_t fa1 = *reinterpret_cast<const v2i_t *>(As + (a_row0 + 16 * mi) * kBK + a_off1);
                    const float * da_ptr = sA + b * kBM + c_row + 16 * mi;
#pragma unroll
                    for (int ni = 0; ni < kNI; ++ni) {
                        v8i_t blk = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, fb0[ni], zero8i, false);
                        blk = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, fb1[ni], blk, false);
                        const float sbn = db[ni];
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            sum[mi][ni][e] = __fmaf_rn((float) blk[e], da_ptr[e] * sbn, sum[mi][ni][e]);
                    }
                }
            }
        }
    }

    float * d = dst + it * kBM;
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
        const int c = c_col + 16 * ni;
        if (c < ncnt) {
            const int64_t o = (int64_t) ids[c] * stride_col_dst;
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e) d[o + c_row + 16 * mi + e] = sum[mi][ni][e];
        }
    }
#elif defined(BASALT_ROCM) && defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    // Native RDNA3/3.5 (gfx1100-gfx1151) INT8 WMMA for Q8_0 x Q8_1_mmq (18,944 B LDS -> 2 blocks/WGP).
    using v4i_t = int __attribute__((ext_vector_type(4)));
    using v8i_t = int __attribute__((ext_vector_type(8)));
    using v8f_t = float __attribute__((ext_vector_type(8)));

    __shared__ __align__(16) unsigned char As[kBM * kBK];   // 8,192 B
    __shared__ __align__(16) unsigned char Bs[kBN * kBK];   // 8,192 B
    __shared__ __align__(16) float sA[2 * kBM];             // 1,024 B
    __shared__ __align__(16) float sB[2 * kBN];             // 1,024 B
    __shared__ __align__(16) int ids[kBN];                  //   512 B

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int expert = 0, first = 0, count = 0, row0 = 0;
    if constexpr (has_bounds) {
        const int slot = blockIdx.y;
        const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
        expert = __popc(__ballot_sync(0xffffffffu, lane < n_experts && slot > lane + endb / kBN));
        if (expert >= n_experts) return;
        first = expert_bounds[expert];
        const int jt = slot - expert - first / kBN;
        count = expert_bounds[expert + 1] - first - jt * kBN;
        if (jt < 0 || count <= 0) return;
        row0 = first + jt * kBN;
    } else {
        const int jt = blockIdx.y;
        row0 = jt * kBN;
        count = ncols_y - row0;
        if (count <= 0) return;
    }
    const int ncnt = min(count, kBN);
    const int it = blockIdx.x;
    if (tid < kBN && tid < ncnt) ids[tid] = ids_dst ? ids_dst[row0 + tid] : (row0 + tid);

    const uint8_t * xe = has_x_ptrs
        ? reinterpret_cast<const uint8_t * const *>(x)[expert]
        : (reinterpret_cast<const uint8_t *>(x) + (size_t) expert * stride_channel_x * sizeof(block_q8_0));
    const uint8_t * xrow0 = xe + (size_t) it * kBM * bpr * sizeof(block_q8_0);

    const int wr = tid >> 1, wsb = tid & 1;
    const uint8_t * w_ptr = xrow0 + ((size_t) wr * bpr + wsb) * sizeof(block_q8_0);
    const int w_swz0 = wr * kBK + (((2 * wsb + 0) ^ ((wr >> 1) & 3)) << 4);
    const int w_swz1 = wr * kBK + (((2 * wsb + 1) ^ ((wr >> 1) & 3)) << 4);

    const int br0 = tid >> 2, br1 = (tid + kThreads) >> 2, c16 = tid & 3;
    const int a_swz0 = br0 * kBK + ((c16 ^ ((br0 >> 1) & 3)) << 4);
    const int a_swz1 = br1 * kBK + ((c16 ^ ((br1 >> 1) & 3)) << 4);
    const uint8_t * ab = reinterpret_cast<const uint8_t *>(y) + (size_t) row0 * sizeof(block_q8_1_mmq);
    const size_t aoff0 = (size_t) min(br0, ncnt - 1) * sizeof(block_q8_1_mmq);
    const size_t aoff1 = (size_t) min(br1, ncnt - 1) * sizeof(block_q8_1_mmq);
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);

    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int id16 = lane & 15, hi = lane >> 4;
    const int a_row0 = wm * 16 * kMI + id16;
    const int b_row0 = wn * 16 * kNI + id16;
    const int aswz = (a_row0 >> 1) & 3;
    const int bswz = (b_row0 >> 1) & 3;
    const int c_row = wm * 16 * kMI + hi;
    const int c_col = wn * 16 * kNI + id16;
    const bool active = wn * 16 * kNI < ncnt;

    v8f_t sum[kMI][kNI];
    const v8f_t zero8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const v8i_t zero8i = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) sum[mi][ni] = zero8f;

    const int nsteps = bpr >> 1;
    for (int s = 0; s < nsteps; ++s) {
        const uint8_t * wp = w_ptr + (size_t) (2 * s) * sizeof(block_q8_0);
        uint16_t dh;
        std::memcpy(&dh, wp, 2);
        uint4 wq0, wq1;
        std::memcpy(&wq0, wp + 2, 16);
        std::memcpy(&wq1, wp + 18, 16);

        const size_t step_off = (size_t) (s >> 1) * a_kb_stride;
        const int half64 = s & 1;
        const int sub_off = 16 + 64 * half64 + 16 * c16;
        const uint8_t * ap0 = ab + aoff0 + step_off;
        const uint8_t * ap1 = ab + aoff1 + step_off;
        const uint4 aq0 = __ldg(reinterpret_cast<const uint4 *>(ap0 + sub_off));
        const uint4 aq1 = __ldg(reinterpret_cast<const uint4 *>(ap1 + sub_off));
        float as0 = 0.f, as1 = 0.f;
        if (c16 < 2) {
            as0 = __ldg(reinterpret_cast<const float *>(ap0) + 2 * half64 + c16);
            as1 = __ldg(reinterpret_cast<const float *>(ap1) + 2 * half64 + c16);
        }

        if (s > 0) __syncthreads();
        *reinterpret_cast<uint4 *>(As + w_swz0) = wq0;
        *reinterpret_cast<uint4 *>(As + w_swz1) = wq1;
        sA[wsb * kBM + wr] = __half2float(*reinterpret_cast<const __half *>(&dh));
        *reinterpret_cast<uint4 *>(Bs + a_swz0) = aq0;
        *reinterpret_cast<uint4 *>(Bs + a_swz1) = aq1;
        if (c16 < 2) {
            sB[c16 * kBN + br0] = as0;
            sB[c16 * kBN + br1] = as1;
        }
        __syncthreads();

        if (active) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int k16_0 = 2 * b, k16_1 = 2 * b + 1;
                const int a_off0 = (k16_0 ^ aswz) << 4;
                const int a_off1 = (k16_1 ^ aswz) << 4;
                const int b_off0 = (k16_0 ^ bswz) << 4;
                const int b_off1 = (k16_1 ^ bswz) << 4;
                v4i_t fb0[kNI], fb1[kNI];
                float db[kNI];
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    fb0[ni] = *reinterpret_cast<const v4i_t *>(Bs + (b_row0 + 16 * ni) * kBK + b_off0);
                    fb1[ni] = *reinterpret_cast<const v4i_t *>(Bs + (b_row0 + 16 * ni) * kBK + b_off1);
                    db[ni] = sB[b * kBN + c_col + 16 * ni];
                }
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi) {
                    const v4i_t fa0 = *reinterpret_cast<const v4i_t *>(As + (a_row0 + 16 * mi) * kBK + a_off0);
                    const v4i_t fa1 = *reinterpret_cast<const v4i_t *>(As + (a_row0 + 16 * mi) * kBK + a_off1);
                    const float * da_ptr = sA + b * kBM + c_row + 16 * mi;
#pragma unroll
                    for (int ni = 0; ni < kNI; ++ni) {
                        v8i_t blk = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, fb0[ni], zero8i, false);
                        blk = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, fb1[ni], blk, false);
                        const float sbn = db[ni];
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            sum[mi][ni][e] = __fmaf_rn((float) blk[e], da_ptr[2 * e] * sbn, sum[mi][ni][e]);
                    }
                }
            }
        }
    }

    float * d = dst + it * kBM;
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
        const int c = c_col + 16 * ni;
        if (c < ncnt) {
            const int64_t o = (int64_t) ids[c] * stride_col_dst;
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e) d[o + c_row + 16 * mi + 2 * e] = sum[mi][ni][e];
        }
    }
#else
    (void) x; (void) y; (void) ids_dst; (void) expert_bounds; (void) dst;
    (void) n_experts; (void) bpr; (void) ncols_y; (void) stride_col_dst; (void) stride_channel_x;
#endif
}

static inline void launch(const char * x, const char * const * x_ptrs, const int * y, const int32_t * ids_dst,
                          const int32_t * expert_bounds, float * dst, const int64_t nrows_x, const int64_t ncols_x,
                          const int n_experts, const int64_t ncols_y, const int64_t stride_col_dst,
                          const int64_t stride_channel_x, hipStream_t stream) {
    const int bpr = (int) (ncols_x / 32);
    const int gy = expert_bounds ? (int) (ncols_y / kBN + n_experts) : (int) ((ncols_y + kBN - 1) / kBN);
    const dim3 grid((unsigned) (nrows_x / kBM), (unsigned) gy, 1);
    const char * xp = x_ptrs ? (const char *) x_ptrs : x;
    if (x_ptrs) {
        if (expert_bounds)
            kernel<true, true><<<grid, kThreads, 0, stream>>>(xp, y, ids_dst, expert_bounds, dst, n_experts, bpr,
                                                              (int) ncols_y, (int) stride_col_dst, stride_channel_x);
        else
            kernel<true, false><<<grid, kThreads, 0, stream>>>(xp, y, ids_dst, expert_bounds, dst, n_experts, bpr,
                                                               (int) ncols_y, (int) stride_col_dst, stride_channel_x);
    } else {
        if (expert_bounds)
            kernel<false, true><<<grid, kThreads, 0, stream>>>(xp, y, ids_dst, expert_bounds, dst, n_experts, bpr,
                                                               (int) ncols_y, (int) stride_col_dst, stride_channel_x);
        else
            kernel<false, false><<<grid, kThreads, 0, stream>>>(xp, y, ids_dst, expert_bounds, dst, n_experts, bpr,
                                                                (int) ncols_y, (int) stride_col_dst, stride_channel_x);
    }
}

}  // namespace gfx12_wmma_q8_0
#endif
