#pragma once
// src/prefill/mmq/nvfp4_wmma_rdna3.cuh - basalt ROCm (gfx11 / RDNA3): the NVFP4 expert products on the native
// 16x16x16 int8 WMMA (v_wmma_i32_16x16x16_iu8_w32_...), replacing the dp4a dot of the MMQ kernel.
//
// The math is the MMQ NVFP4 path's, bit for bit: each 16-value weight group's exact int32 sum C = sum_k w_k * a_k
// comes from one WMMA (the hardware int8 dot is the same exact integer sum dp4a produced), and the float
// accumulation is the dp4a kernel's expression with the same operand order:
//   t  = fmaf(__int_as_float(C0 + 0x4B400000), dA0, -12582912.0f * dA0)
//   C1 = __int_as_float(C1 + 0x4B400000) - 12582912.0f
//   sum += dB * (C1 * dA1 + t)
// (dA: the UE4M3 weight scale decoded by ggml_cuda_mmq_nvfp4_scale; dB: the q8_1_mmq 32-value activation scale).
// The activations are the MMQ q8_1_mmq layout already quantized into p.xq (block_q8_1_mmq: 16 bytes of 4 float
// scales, then 128 int8 values in value order, blocks in column-major order k * total_rows + row).
//
// Fragment layouts (RDNA3 ISA): A lane L holds row (L%16), 16 int8 k values; B lane L holds column (L%16), 16 int8
// k values; both halves carry replicas.  C lane L, element e is row 2e + (L>>4), column (L&15).
#include "hip/hip_runtime.h"
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include "basalt/prefill/moe_mmq.hpp"

#if defined(BASALT_ROCM) && defined(__HIPCC__)
#include "mmq.cuh"

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define NVFP4_WMMA_R3_DEV 1
#endif

namespace nvfp4_wmma_r3 {

using w4i = int __attribute__((ext_vector_type(4)));
using w8i = int __attribute__((ext_vector_type(8)));

static_assert(sizeof(w4i) == 16, "v4i is 16 bytes");

static __device__ __forceinline__ w8i wmma_i8(const w4i& a, const w4i& b) {
    const w8i z = {0, 0, 0, 0, 0, 0, 0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, z, false);
}

// Hardware byte permute (V_PERM_B32).  ROCm's __byte_perm is a union with dynamic byte indexing, which the compiler
// turns into private-memory (scratch) stores and loads per lookup; the MMQ's get_int_from_table_16 calls it 8 times
// per 8 codes, and every call used to stall on scratch.  The kernel decodes the kvalues_fp4 table directly instead.
static __device__ __forceinline__ uint32_t vperm_hw(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(sel));
    return r;
}

// 4 NVFP4 codes in the low nibble of each byte of c (bit 3 = sign) -> the 4 doubled E2M1 int8 values of kvalues_fp4
// {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} (indices 0..7 positive, 8..15 negative).
static __device__ __forceinline__ uint32_t decode4(uint32_t c) {
    const uint32_t sel = c & 0x07070707u;
    const uint32_t sign = (c & 0x08080808u) >> 1;   // byte 0x04 where negative
    const uint32_t pos = vperm_hw(0x0C080604u, 0x03020100u, sel);
    const uint32_t neg = vperm_hw(0xF4F8FAFCu, 0xFDFEFF00u, sel);
    const uint32_t mask = vperm_hw(0xFFFFFFFFu, 0x00000000u, sign);
    return pos ^ ((pos ^ neg) & mask);
}

// 16 NVFP4 values from two 4-byte code words (sub-block bytes b0..b7 of block_nvfp4: byte j low nibble value j and
// high nibble value j + 8): byte k of the returned v4i is the k-th value's doubled E2M1 code, in value order k=0..15.
static __device__ __forceinline__ w4i i8x16_decode(uint32_t q0, uint32_t q1) {
    const uint32_t d0 = decode4(q0 & 0x0F0F0F0Fu);
    const uint32_t d1 = decode4(q1 & 0x0F0F0F0Fu);
    const uint32_t d2 = decode4((q0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t d3 = decode4((q1 >> 4) & 0x0F0F0F0Fu);
    const w4i w = {(int) d0, (int) d1, (int) d2, (int) d3};
    return w;
}

static __device__ __forceinline__ w4i load_w4(const uint8_t* p) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const w4i v = {(int) u.x, (int) u.y, (int) u.z, (int) u.w};
    return v;
}

// One CTA: 64 weight rows x 128 token rows, 256 threads (8 warps).  Warp w owns m_tile = w & 3 (16 weight rows) and
// n_half = w >> 2 (4 of the 8 16-token tiles), so its 4x8 f32 accumulators are 32 floats a lane.  The 128 token rows'
// q8_1_mmq blocks (128 values, 144 bytes each) are staged into 18 KiB of shared memory per 128-value K block.
__global__ void __launch_bounds__(256, 2) nvfp4_wmma_kernel(
        const uint8_t* __restrict__ w, const uint8_t* const* __restrict__ w_ptrs, const int32_t* __restrict__ xq,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ bounds, float* __restrict__ dst, int w_rows,
        int w_cols, int total_rows, int ld_dst, size_t expert_bytes, int max_rows) {
#if defined(NVFP4_WMMA_R3_DEV)
    (void) w_rows; (void) max_rows;
    const int e = blockIdx.z;
    const int row_lo = bounds[e], row_hi = bounds[e + 1];
    if (row_lo >= row_hi) return;
    const int tok_start = row_lo + (int) blockIdx.y * 128;
    if (tok_start >= row_hi) return;
    const int m_base = (int) blockIdx.x * 64;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m_tile = warp & 3, nq = warp >> 2;
    const int col = lane & 15, h = lane >> 4;
    const size_t w_row_bytes = (size_t) (w_cols / 64) * 36;
    const uint8_t* const wbase = w_ptrs != nullptr ? w_ptrs[e] : w + (size_t) e * expert_bytes;
    const int arow = m_base + m_tile * 16 + (lane & 15);
    const uint8_t* const wrow = wbase + (size_t) arow * w_row_bytes;
    // dynamic shared (the caller passes 128 * 144 bytes): keeps the kernel's LDS accounting at its true 18 KiB
    extern __shared__ __align__(16) unsigned char smem_y[];
    uint8_t* const ystage = smem_y;
    const int kblocks = w_cols / 128;
    const uint8_t* const yb = reinterpret_cast<const uint8_t*>(xq);
    const int64_t R = total_rows;
    float sum[4][8];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int r = 0; r < 8; ++r) sum[t][r] = 0.0f;
    for (int kb = 0; kb < kblocks; ++kb) {
        // stage the 128 tokens' 128-value q8_1_mmq blocks (144 bytes each) for this K block
        __syncthreads();
        for (int idx = tid; idx < 128 * 9; idx += 256) {
            const int ts = idx / 9, ch = idx - ts * 9;
            const int tokrow = tok_start + ts;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (tokrow < row_hi) v = *reinterpret_cast<const uint4*>(yb + ((size_t) kb * R + tokrow) * 144 + ch * 16);
            *reinterpret_cast<uint4*>(ystage + ts * 144 + ch * 16) = v;
        }
        __syncthreads();
        const int g_base = kb * 8;
#pragma unroll 1
        for (int kb32 = 0; kb32 < 4; ++kb32) {
            const int g0 = g_base + kb32 * 2;
            const int blk64 = g0 >> 2, sb0 = g0 & 3;
            const uint8_t* const wb = wrow + (size_t) blk64 * 36;
            const float dA0_own = ggml_cuda_mmq_nvfp4_scale(wb[sb0]);
            const float dA1_own = ggml_cuda_mmq_nvfp4_scale(wb[sb0 + 1]);
            const uint8_t* const cptr = wb + 4 + sb0 * 8;
            const uint32_t q0 = *reinterpret_cast<const uint32_t*>(cptr + 0);
            const uint32_t q1 = *reinterpret_cast<const uint32_t*>(cptr + 4);
            const uint32_t q2 = *reinterpret_cast<const uint32_t*>(cptr + 8);
            const uint32_t q3 = *reinterpret_cast<const uint32_t*>(cptr + 12);
            const w4i A0 = i8x16_decode(q0, q1);
            const w4i A1 = i8x16_decode(q2, q3);
            float dA0e[8], dA1e[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int src = 2 * r + h;
                dA0e[r] = __shfl_sync(0xffffffffu, dA0_own, src);
                dA1e[r] = __shfl_sync(0xffffffffu, dA1_own, src);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int nt = nq * 4 + t;
                const int ts = nt * 16 + col;
                const uint8_t* const tb = ystage + ts * 144;
                const w4i B0 = load_w4(tb + 16 + kb32 * 32);
                const w4i B1 = load_w4(tb + 16 + kb32 * 32 + 16);
                const float dB = reinterpret_cast<const float*>(tb)[kb32];
                const w8i C0 = wmma_i8(A0, B0);
                const w8i C1 = wmma_i8(A1, B1);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float t0 = fmaf((float) C0[r], dA0e[r], 0.0f);
                    const float C1f = (float) C1[r];
                    sum[t][r] += dB * (C1f * dA1e[r] + t0);
                }
            }
        }
    }
    // write back: output row = weight row, token row = ids[tokrow] (an identity map in the prefill path)
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int nt = nq * 4 + t;
        const int tokrow = tok_start + nt * 16 + col;
        if (tokrow >= row_hi) continue;
        const int64_t drows = ids != nullptr ? (int64_t) ids[tokrow] : (int64_t) tokrow;
        float* const out = dst + drows * ld_dst + m_base + m_tile * 16;
#pragma unroll
        for (int r = 0; r < 8; ++r) out[2 * r + h] = sum[t][r];
    }
#else
    (void) w; (void) w_ptrs; (void) xq; (void) ids; (void) bounds; (void) dst; (void) w_rows; (void) w_cols;
    (void) total_rows; (void) ld_dst; (void) expert_bytes; (void) max_rows;
#endif
}

static inline bool rdna3_wmma_ok() {
    static int state[16] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) { (void) hipGetLastError(); return false; }
    int s = state[dev];
    if (s == 0) {
        hipDeviceProp_t p{};
        bool ok = hipGetDeviceProperties(&p, dev) == hipSuccess;
        if (!ok) (void) hipGetLastError();
        else {
            const char* a = p.gcnArchName;
            ok = a[0] == 'g' && a[1] == 'f' && a[2] == 'x' && a[3] == '1' && a[4] == '1';
        }
        s = ok ? 1 : 2;
        state[dev] = s;
    }
    return s == 1;
}

static inline bool can_run(const basalt::prefill::mmq::Product& p) {
    if (!rdna3_wmma_ok()) return false;
    if ((p.w == nullptr && p.w_ptrs == nullptr) || p.xq == nullptr || p.bounds == nullptr || p.dst == nullptr) return false;
    if (p.n <= 0 || p.n > 65535) return false;
    if (p.max_rows < 64) return false;   // tiny chunks: a 128-token tile would mostly be padding
    if (p.w_rows <= 0 || p.w_rows % 64 != 0) return false;
    if (p.w_cols <= 0 || p.w_cols % 128 != 0) return false;
    const int64_t rb = (p.w_cols / 64) * 36;
    if (rb % 4 != 0 || (p.w_ptrs == nullptr && p.expert_bytes % 4 != 0)) return false;
    if (((uintptr_t) p.w & 15) != 0 || ((uintptr_t) p.xq & 15) != 0) return false;
    if (p.ld_dst <= 0 || p.total_rows <= 0 || p.max_rows <= 0) return false;
    if (p.max_rows > 65535 * 128) return false;
    static const bool off = [] { const char* e = std::getenv("BASALT_NVFP4_GENERIC"); return e && e[0] != '\0' && e[0] != '0'; }();
    return !off;
}

static inline void launch(const basalt::prefill::mmq::Product& p, void* stream) {
    const dim3 grid((unsigned) (p.w_rows / 64), (unsigned) ((p.max_rows + 127) / 128), (unsigned) p.n);
    nvfp4_wmma_kernel<<<grid, 256, 128 * 144, (hipStream_t) stream>>>(
        (const uint8_t*) p.w, (const uint8_t* const*) p.w_ptrs, (const int32_t*) p.xq, p.ids, p.bounds, p.dst,
        (int) p.w_rows, (int) p.w_cols, (int) p.total_rows, (int) p.ld_dst, p.expert_bytes, (int) p.max_rows);
}

}  // namespace nvfp4_wmma_r3
#endif
