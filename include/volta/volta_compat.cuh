#include "hip/hip_runtime.h"
// src/volta/volta_compat.cuh - basalt-volta: software forms of the sm_75+/sm_80+ warp instructions Basalt's kernels
// write as inline PTX, for Tesla V100 (sm_70). tools/volta/rewrite_asm.py replaces each such asm statement with a call
// here. These forms are for correctness first: each one gives the instruction's result (integer forms exactly, the
// f16/bf16/tf32 products with FP32 sums in a fixed order), and the hot kernels get hand-written Volta versions later.
//
// Fragment layouts follow the PTX ISA (mma.m16n8k16 / m16n8k32 / m16n8k8, ldmatrix.m8n8): g = lane / 4, t = lane % 4.
#pragma once
#include "basalt/kernels/pick.cuh"
// BASALT_VOLTA (CUDA sm_70) or BASALT_ROCM (AMD HIP): both reuse the same pure-software emulation of the
// Blackwell-only instructions; only the low-level primitives below differ per backend (see rocm/rocm_compat.cuh).
#if (defined(BASALT_VOLTA) || defined(BASALT_ROCM)) && (defined(__HIPCC__) || defined(__HIPCC__))
#if defined(BASALT_ROCM) && defined(__HIPCC__)
#include "rocm/rocm_compat.cuh"
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
namespace volta {
using shared_addr = ::volta::shared_addr;  // const char* under HIP
}
#else
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
namespace volta {
using shared_addr = uint32_t;  // a 32-bit shared-window offset under CUDA
}
#endif
#include <stdint.h>
#include <cstdio>

namespace volta {

#if defined(BASALT_ROCM) && defined(__HIPCC__)
// HIP's full-warp shuffle mask is 64-bit (wave32 uses the low 32 bits); CUDA's is 32-bit.
constexpr unsigned long long kFull = 0xffffffffffffffffULL;
#else
constexpr unsigned kFull = 0xffffffffu;
#endif

// a full-warp xor shuffle that takes the CUDA-style 32-bit mask and widens it for HIP
template <class V>
__device__ __forceinline__ V shfl_xor_u32(unsigned mask, V v, int o) {
#if defined(BASALT_ROCM) && defined(__HIPCC__)
    return __shfl_xor_sync((unsigned long long) mask, v, o);
#else
    return __shfl_xor_sync(mask, v, o);
#endif
}

// shuffle a shared address across the warp: a 32-bit window offset on CUDA, the pointer's bits on HIP
// (HIP's __shfl_sync has no const char* overload, so go through the integer type of the same width)
template <class A>
__device__ __forceinline__ A shfl_addr(A a, int src) {
#if defined(BASALT_ROCM) && defined(__HIPCC__)
    unsigned long long bits = (unsigned long long) (uintptr_t) a;
    return (A) (uintptr_t) __shfl_sync(kFull, bits, src);
#else
    return (A) __shfl_sync(kFull, (uint32_t) a, src);
#endif
}

// the lane within the warp (threadIdx.x & 31 is wrong when blockDim.x is not a multiple of 32, e.g. dim3(16, 8))
#if defined(BASALT_ROCM) && defined(__HIPCC__)
// wave32 on gfx11/gfx12: the lane is the thread's linearised index within the wave. hipGetLaneIndex is not exposed on
// every ROCm version, so compute it from the thread id with the same (x + y*bdx + z*bdx*bdy) mapping the hardware uses.
__device__ __forceinline__ int lane_id() {
    const unsigned l = hipThreadIdx_x + hipThreadIdx_y * hipBlockDim_x + hipThreadIdx_z * hipBlockDim_x * hipBlockDim_y;
    return (int) (l & 31u);
}
#else
__device__ __forceinline__ int lane_id() {
    unsigned l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return (int) l;
}
#endif

// an instruction with no portable form yet: stop the kernel with the place to port
static __device__ __noinline__ void unported(const char* file, int line) {
    printf("basalt-volta: unported instruction at %s:%d\n", file, line);
#if defined(BASALT_ROCM) && defined(__HIPCC__)
    __builtin_trap();
#else
    __trap();
#endif
}

// ---- shared-memory access by shared address (uint32_t window offset on CUDA, const char* pointer on HIP) -----------
#if defined(BASALT_ROCM) && defined(__HIPCC__)
__device__ __forceinline__ uint32_t lds32(shared_addr a) { return *(const uint32_t*) a; }
__device__ __forceinline__ uint16_t lds16(shared_addr a) { return *(const uint16_t*) a; }
// HIP has no shared-window offset: a shared address is the pointer itself.
__device__ __forceinline__ shared_addr saddr(shared_addr a) { return a; }
__device__ __forceinline__ shared_addr saddr(const void* p) { return (const char*) p; }
__device__ __forceinline__ shared_addr saddr(uint32_t a) { return from_lds32(a); }
__device__ __forceinline__ shared_addr saddr(uint64_t a) {
    return (a >> 32) ? (const char*) (uintptr_t) a : from_lds32((uint32_t) a);
}
#else
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint16_t lds16(uint32_t a) {
    uint16_t v;
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t saddr(uint32_t a) { return a; }
// a 64-bit value is a generic address unless it is already a shared-window offset (a size_t from __cvta_generic_to_shared)
__device__ __forceinline__ uint32_t saddr(uint64_t a) {
    return __isShared((const void*) a) ? (uint32_t) __cvta_generic_to_shared((const void*) a) : (uint32_t) a;
}
__device__ __forceinline__ uint32_t saddr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
#endif
// dp4a: four packed i8/iu8 products accumulated into a signed running sum. CUDA uses the hardware instruction;
// HIP gets the portable form from rocm/rocm_compat.cuh (included above under BASALT_ROCM).
#if !defined(BASALT_ROCM) || !defined(__HIPCC__)
template <bool AU8>
__device__ __forceinline__ int dp4a(int a, int b, int c) {
    int d;
    if (AU8) asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    else asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
#endif
// round-to-nearest-even f32 -> bf16 bit pattern, and a packed (low, high) bf16x2 word. This is bit-identical to
// cvt.rn.bf16x2.f32 / __floats2bfloat162_rn and avoids the CUDA-only __hip_bfloat162 type so it also builds on HIP.
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);  // RN-even; overflow into the exponent is the correct rounding
    return (uint16_t) (rounded >> 16);
}
__device__ __forceinline__ uint32_t bf16x2_pack(float lo, float hi) {
    return (uint32_t) f32_to_bf16_bits(lo) | ((uint32_t) f32_to_bf16_bits(hi) << 16);
}

// ---- cp.async: a synchronous copy. commit/wait are no-ops: the data is in shared memory when the call returns, and the
// kernels' own __syncthreads after the wait still orders it for the other threads.
__device__ __forceinline__ void cp_async(shared_addr dst, const void* src, int bytes, int src_bytes) {
    // dst and src are aligned to `bytes` by the instruction's own contract
    if (bytes == 16) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (src_bytes >= 16) {
            v = *(const uint4*) src;
        } else if (src_bytes > 0) {
            const uint8_t* s = (const uint8_t*) src;
            alignas(16) uint8_t b[16] = {};
            for (int i = 0; i < src_bytes; ++i) b[i] = s[i];
            v = *(const uint4*) b;
        }
#if defined(BASALT_ROCM) && defined(__HIPCC__)
        st_shared_4x32(dst, v.x, v.y, v.z, v.w);
#else
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
    } else if (bytes == 8) {
        uint2 v = make_uint2(0, 0);
        if (src_bytes >= 8) {
            v = *(const uint2*) src;
        } else if (src_bytes > 0) {
            const uint8_t* s = (const uint8_t*) src;
            alignas(8) uint8_t b[8] = {};
            for (int i = 0; i < src_bytes; ++i) b[i] = s[i];
            v = *(const uint2*) b;
        }
#if defined(BASALT_ROCM) && defined(__HIPCC__)
        st_shared_2x32(dst, v.x, v.y);
#else
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(dst), "r"(v.x), "r"(v.y) : "memory");
#endif
    } else {
        uint32_t v = 0;
        if (src_bytes >= 4) {
            v = *(const uint32_t*) src;
        } else if (src_bytes > 0) {
            const uint8_t* s = (const uint8_t*) src;
            for (int i = 0; i < src_bytes; ++i) v |= (uint32_t) s[i] << (8 * i);
        }
#if defined(BASALT_ROCM) && defined(__HIPCC__)
        st_shared_32(dst, v);
#else
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(dst), "r"(v) : "memory");
#endif
    }
}
template <class D, class S>
__device__ __forceinline__ void cp_async(D dst, S src, int bytes) {
    cp_async(saddr(dst), (const void*) src, bytes, bytes);
}
template <class D, class S, class Z>
__device__ __forceinline__ void cp_async(D dst, S src, int bytes, Z src_bytes) {
    cp_async(saddr(dst), (const void*) src, bytes, (int) src_bytes);
}
__device__ __forceinline__ void cp_async_commit() {}
__device__ __forceinline__ void cp_async_wait() { __threadfence_block(); }

// ---- ldmatrix.m8n8.b16: lanes 8m..8m+7 give the row addresses of matrix m. Plain form: lane l receives row l/4,
// columns 2(l%4), 2(l%4)+1 of each matrix. Transposed: elements (2(l%4), l/4) and (2(l%4)+1, l/4).
template <bool TRANS>
__device__ __forceinline__ uint32_t ldm_one(shared_addr my_addr, int m) {
    const int l = lane_id();
    if (!TRANS) {
        const shared_addr row = shfl_addr(my_addr, m * 8 + l / 4);
        return lds32(row + 4 * (l % 4));
    }
    const shared_addr r0 = shfl_addr(my_addr, m * 8 + 2 * (l % 4));
    const shared_addr r1 = shfl_addr(my_addr, m * 8 + 2 * (l % 4) + 1);
    const uint32_t lo = lds16(r0 + 2 * (l / 4));
    const uint32_t hi = lds16(r1 + 2 * (l / 4));
    return lo | (hi << 16);
}
template <bool TRANS, class R, class A>
__device__ __forceinline__ void ldmatrix_x1(R& r0, A a) {
    const shared_addr s = saddr(a);
    r0 = ldm_one<TRANS>(s, 0);
}
template <bool TRANS, class R, class A>
__device__ __forceinline__ void ldmatrix_x2(R& r0, R& r1, A a) {
    const shared_addr s = saddr(a);
    r0 = ldm_one<TRANS>(s, 0);
    r1 = ldm_one<TRANS>(s, 1);
}
template <bool TRANS, class R, class A>
__device__ __forceinline__ void ldmatrix_x4(R& r0, R& r1, R& r2, R& r3, A a) {
    const shared_addr s = saddr(a);
    r0 = ldm_one<TRANS>(s, 0);
    r1 = ldm_one<TRANS>(s, 1);
    r2 = ldm_one<TRANS>(s, 2);
    r3 = ldm_one<TRANS>(s, 3);
}

// ---- element decoders --------------------------------------------------------------------------------------------
__device__ __forceinline__ float lo_f16(uint32_t v) { return __half2float(__ushort_as_half((unsigned short) (v & 0xffff))); }
__device__ __forceinline__ float hi_f16(uint32_t v) { return __half2float(__ushort_as_half((unsigned short) (v >> 16))); }
__device__ __forceinline__ float lo_bf16(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi_bf16(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ int s8_at(uint32_t v, int i) { return (int) (int8_t) (v >> (8 * i)); }

// ---- mma.m16n8k16, f16/bf16 inputs, f32 accumulators: D = A(16x16) B(16x8) + C ------------------------------------
// A: a0 (g, 2t..), a1 (g+8, 2t..), a2 (g, 2t+8..), a3 (g+8, 2t+8..). B: b0 (k 2t.., col g), b1 (k 2t+8.., col g).
// C/D: c0,c1 (g, 2t, 2t+1), c2,c3 (g+8, 2t, 2t+1).
#if defined(BASALT_ROCM) && defined(BASALT_GFX11)
// Paired RDNA3/3.5 (gfx1100/1101/1102/1103/1150/1151) helper: executes two m16n8k16 sharing A in one wave32 WMMA.
template <bool BF16>
__device__ __forceinline__ void mma_161616_pair_f32(float* c0, float* c1, const uint32_t* a,
                                                    uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11) {
#ifdef __HIP_DEVICE_COMPILE__
    const int l = lane_id(), id16 = l & 15, g = l >> 2, t = l & 3;
    const int r = id16 & 7;
    uint32_t aw[8], bw[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int src = r * 4 + q;
        const uint32_t ta0 = __shfl_sync(kFull, a[0], src), ta1 = __shfl_sync(kFull, a[1], src);
        const uint32_t ta2 = __shfl_sync(kFull, a[2], src), ta3 = __shfl_sync(kFull, a[3], src);
        const uint32_t tb00 = __shfl_sync(kFull, b00, src), tb01 = __shfl_sync(kFull, b01, src);
        const uint32_t tb10 = __shfl_sync(kFull, b10, src), tb11 = __shfl_sync(kFull, b11, src);
        aw[q]     = (id16 < 8) ? ta0 : ta1;
        aw[q + 4] = (id16 < 8) ? ta2 : ta3;
        bw[q]     = (id16 < 8) ? tb00 : tb10;
        bw[q + 4] = (id16 < 8) ? tb01 : tb11;
    }
    using v8f_t = float __attribute__((ext_vector_type(8)));
    const v8f_t z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f_t vd;
    if constexpr (BF16) {
        using v16s_t = short __attribute__((ext_vector_type(16)));
        vd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            *reinterpret_cast<const v16s_t*>(aw), *reinterpret_cast<const v16s_t*>(bw), z);
    } else {
        using v16h_t = _Float16 __attribute__((ext_vector_type(16)));
        vd = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            *reinterpret_cast<const v16h_t*>(aw), *reinterpret_cast<const v16h_t*>(bw), z);
    }
    const int s0 = (2 * t) + 16 * (g & 1);
    const int s1 = (2 * t + 1) + 16 * (g & 1);
    const int s2 = (2 * t + 8) + 16 * (g & 1);
    const int s3 = (2 * t + 9) + 16 * (g & 1);
    float r00=0, r01=0, r02=0, r03=0, r10=0, r11=0, r12=0, r13=0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float v0a = __shfl_sync(kFull, vd[e],     s0);
        const float v0b = __shfl_sync(kFull, vd[e],     s1);
        const float v0c = __shfl_sync(kFull, vd[e],     s2);
        const float v0d = __shfl_sync(kFull, vd[e],     s3);
        const float v1a = __shfl_sync(kFull, vd[e + 4], s0);
        const float v1b = __shfl_sync(kFull, vd[e + 4], s1);
        const float v1c = __shfl_sync(kFull, vd[e + 4], s2);
        const float v1d = __shfl_sync(kFull, vd[e + 4], s3);
        if ((g >> 1) == e) {
            r00 = v0a; r01 = v0b; r02 = v1a; r03 = v1b;
            r10 = v0c; r11 = v0d; r12 = v1c; r13 = v1d;
        }
    }
    c0[0] += r00; c0[1] += r01; c0[2] += r02; c0[3] += r03;
    c1[0] += r10; c1[1] += r11; c1[2] += r12; c1[3] += r13;
#else
    (void) c0; (void) c1; (void) a; (void) b00; (void) b01; (void) b10; (void) b11;
#endif
}
#endif

template <bool BF16>
__device__ __forceinline__ void mma_16816_f32_emu(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                              float c2, float c3) {
#if defined(BASALT_ROCM) && defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    // RDNA3/3.5 (gfx1100/1101/1102/1103/1150/1151): execute m16n8k16 on native wave32 WMMA.
    // All __shfl_sync calls stay unconditional so every lane participates cleanly.
    const int l = lane_id(), id16 = l & 15, g = l >> 2, t = l & 3;
    const int r = id16 & 7;
    uint32_t aw[8], bw[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int src = r * 4 + q;
        const uint32_t ta0 = __shfl_sync(kFull, a0, src), ta1 = __shfl_sync(kFull, a1, src);
        const uint32_t ta2 = __shfl_sync(kFull, a2, src), ta3 = __shfl_sync(kFull, a3, src);
        const uint32_t tb0 = __shfl_sync(kFull, b0, src), tb1 = __shfl_sync(kFull, b1, src);
        aw[q]     = (id16 < 8) ? ta0 : ta1;
        aw[q + 4] = (id16 < 8) ? ta2 : ta3;
        bw[q]     = (id16 < 8) ? tb0 : 0u;
        bw[q + 4] = (id16 < 8) ? tb1 : 0u;
    }
    using v8f_t = float __attribute__((ext_vector_type(8)));
    const v8f_t z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f_t vd;
    if constexpr (BF16) {
        using v16s_t = short __attribute__((ext_vector_type(16)));
        vd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            *reinterpret_cast<const v16s_t*>(aw), *reinterpret_cast<const v16s_t*>(bw), z);
    } else {
        using v16h_t = _Float16 __attribute__((ext_vector_type(16)));
        vd = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            *reinterpret_cast<const v16h_t*>(aw), *reinterpret_cast<const v16h_t*>(bw), z);
    }
    const int s0 = (2 * t) + 16 * (g & 1);
    const int s1 = (2 * t + 1) + 16 * (g & 1);
    float r00 = 0.f, r01 = 0.f, r10 = 0.f, r11 = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float v0a = __shfl_sync(kFull, vd[e],     s0);
        const float v0b = __shfl_sync(kFull, vd[e],     s1);
        const float v1a = __shfl_sync(kFull, vd[e + 4], s0);
        const float v1b = __shfl_sync(kFull, vd[e + 4], s1);
        if ((g >> 1) == e) { r00 = v0a; r01 = v0b; r10 = v1a; r11 = v1b; }
    }
    d0 = c0 + r00;
    d1 = c1 + r01;
    d2 = c2 + r10;
    d3 = c3 + r11;
#else
    const int l = lane_id(), g = l >> 2, t = l & 3;
    float s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const uint32_t A0 = __shfl_sync(kFull, a0, la), A1 = __shfl_sync(kFull, a1, la);
        const uint32_t A2 = __shfl_sync(kFull, a2, la), A3 = __shfl_sync(kFull, a3, la);
        const uint32_t B00 = __shfl_sync(kFull, b0, lb0), B01 = __shfl_sync(kFull, b1, lb0);
        const uint32_t B10 = __shfl_sync(kFull, b0, lb1), B11 = __shfl_sync(kFull, b1, lb1);
        // k = 2q, 2q+1 (from a0/a1, b0) and k = 2q+8, 2q+9 (from a2/a3, b1)
#define VOLTA_LO(x) (BF16 ? lo_bf16(x) : lo_f16(x))
#define VOLTA_HI(x) (BF16 ? hi_bf16(x) : hi_f16(x))
        s0 = fmaf(VOLTA_LO(A0), VOLTA_LO(B00), s0); s0 = fmaf(VOLTA_HI(A0), VOLTA_HI(B00), s0);
        s1 = fmaf(VOLTA_LO(A0), VOLTA_LO(B10), s1); s1 = fmaf(VOLTA_HI(A0), VOLTA_HI(B10), s1);
        s2 = fmaf(VOLTA_LO(A1), VOLTA_LO(B00), s2); s2 = fmaf(VOLTA_HI(A1), VOLTA_HI(B00), s2);
        s3 = fmaf(VOLTA_LO(A1), VOLTA_LO(B10), s3); s3 = fmaf(VOLTA_HI(A1), VOLTA_HI(B10), s3);
        s0 = fmaf(VOLTA_LO(A2), VOLTA_LO(B01), s0); s0 = fmaf(VOLTA_HI(A2), VOLTA_HI(B01), s0);
        s1 = fmaf(VOLTA_LO(A2), VOLTA_LO(B11), s1); s1 = fmaf(VOLTA_HI(A2), VOLTA_HI(B11), s1);
        s2 = fmaf(VOLTA_LO(A3), VOLTA_LO(B01), s2); s2 = fmaf(VOLTA_HI(A3), VOLTA_HI(B01), s2);
        s3 = fmaf(VOLTA_LO(A3), VOLTA_LO(B11), s3); s3 = fmaf(VOLTA_HI(A3), VOLTA_HI(B11), s3);
#undef VOLTA_LO
#undef VOLTA_HI
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
#endif
}
// f16 accumulators (packed pairs): computed in FP32 and rounded once, as the instruction's result is
template <class R>
__device__ __forceinline__ void mma_16816_f16acc_emu(R& d0, R& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1, uint32_t c0, uint32_t c1) {
    float e0, e1, e2, e3;
    mma_16816_f32_emu<false>(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1, lo_f16(c0), hi_f16(c0), lo_f16(c1), hi_f16(c1));
    const __half2 x = __floats2half2_rn(e0, e1), y = __floats2half2_rn(e2, e3);
    d0 = *(const uint32_t*) &x;
    d1 = *(const uint32_t*) &y;
}

// ---- mma.m16n8k8 tf32 (f32 registers): a0 (g, t), a1 (g+8, t), a2 (g, t+4), a3 (g+8, t+4); b0 (k t, col g), b1 (k t+4)
__device__ __forceinline__ float tf32(uint32_t v) { return __uint_as_float(v & 0xffffe000u); }
__device__ __forceinline__ void mma_1688_tf32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                              float c2, float c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    float s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const float A0 = tf32(__shfl_sync(kFull, a0, la)), A1 = tf32(__shfl_sync(kFull, a1, la));
        const float A2 = tf32(__shfl_sync(kFull, a2, la)), A3 = tf32(__shfl_sync(kFull, a3, la));
        const float B00 = tf32(__shfl_sync(kFull, b0, lb0)), B01 = tf32(__shfl_sync(kFull, b1, lb0));
        const float B10 = tf32(__shfl_sync(kFull, b0, lb1)), B11 = tf32(__shfl_sync(kFull, b1, lb1));
        s0 = fmaf(A0, B00, s0); s1 = fmaf(A0, B10, s1); s2 = fmaf(A1, B00, s2); s3 = fmaf(A1, B10, s3);
        s0 = fmaf(A2, B01, s0); s1 = fmaf(A2, B11, s1); s2 = fmaf(A3, B01, s2); s3 = fmaf(A3, B11, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}

// ---- integer mma, exact: m16n8k32 s8/u8 (a0 (g, 4t..), a1 (g+8, 4t..), a2 (g, 4t+16..), a3 (g+8, 4t+16..);
// b0 (k 4t.., col g), b1 (k 4t+16..)), and m16n8k16 s8 (a0 (g, 4t..), a1 (g+8, 4t..); b0 (k 4t.., col g)).
template <bool AU8>
__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
    return dp4a<AU8>((int) a, (int) b, c);
}
template <bool AU8, class S>
__device__ __forceinline__ void mma_16832_s32(S& d0, S& d1, S& d2, S& d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                              uint32_t a3, uint32_t b0, uint32_t b1, int c0, int c1, int c2, int c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    int s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const uint32_t A0 = __shfl_sync(kFull, a0, la), A1 = __shfl_sync(kFull, a1, la);
        const uint32_t A2 = __shfl_sync(kFull, a2, la), A3 = __shfl_sync(kFull, a3, la);
        const uint32_t B00 = __shfl_sync(kFull, b0, lb0), B01 = __shfl_sync(kFull, b1, lb0);
        const uint32_t B10 = __shfl_sync(kFull, b0, lb1), B11 = __shfl_sync(kFull, b1, lb1);
        s0 = dot4<AU8>(A0, B00, s0); s1 = dot4<AU8>(A0, B10, s1); s2 = dot4<AU8>(A1, B00, s2); s3 = dot4<AU8>(A1, B10, s3);
        s0 = dot4<AU8>(A2, B01, s0); s1 = dot4<AU8>(A2, B11, s1); s2 = dot4<AU8>(A3, B01, s2); s3 = dot4<AU8>(A3, B11, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}
template <class S>
__device__ __forceinline__ void mma_16816_s32(S& d0, S& d1, S& d2, S& d3, uint32_t a0, uint32_t a1, uint32_t b0,
                                              int c0, int c1, int c2, int c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    int s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const uint32_t A0 = __shfl_sync(kFull, a0, la), A1 = __shfl_sync(kFull, a1, la);
        const uint32_t B0 = __shfl_sync(kFull, b0, lb0), B1 = __shfl_sync(kFull, b0, lb1);
        s0 = dp4a<false>((int) A0, (int) B0, s0); s1 = dp4a<false>((int) A0, (int) B1, s1);
        s2 = dp4a<false>((int) A1, (int) B0, s2); s3 = dp4a<false>((int) A1, (int) B1, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}

// ---- conversions --------------------------------------------------------------------------------------------------
// E2M1s sign, exponent and mantissa bits placed in f16s fields are the value / 2^14 (the subnormal 0.5 included):
// exact, and no table (a runtime-indexed table lives in local memory)
__device__ __forceinline__ uint32_t e2m1_f16bits(uint32_t n) { return ((n & 7u) << 9) | ((n & 8u) << 12); }
__device__ __forceinline__ float e2m1_val(uint32_t n) {  // n: 4-bit code
    return __half2float(__ushort_as_half((unsigned short) e2m1_f16bits(n))) * 16384.0f;
}
__device__ __forceinline__ float e4m3_val(uint32_t b) {  // b: 8-bit code, OCP E4M3 (NaN 0x7f/0xff); exact via f16
    // E4M3's bits shifted into f16's fields are the value / 256 (normals and subnormals alike); NaN kept as NaN
    const uint32_t u = (b & 0xffu) << 8;
    const uint32_t m = (u >> 1) & 0x3f80u, nan = (m + 0x0080u) & 0x4000u;
    const unsigned short r = (unsigned short) ((u & 0x8000u) | m | nan);
    return __half2float(__ushort_as_half(r)) * 256.0f;
}

// m16n8k32 E4M3 x E4M3 -> f32 (same fragment layout as the s8 form). Each product of two E4M3 values is exact in
// f32; the sum is f32, as on the tensor core (whose internal add order is unspecified).
__device__ __forceinline__ float dot4_e4m3(uint32_t a, uint32_t b, float acc) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf(e4m3_val((a >> (8 * i)) & 0xff), e4m3_val((b >> (8 * i)) & 0xff), acc);
    return acc;
}
__device__ __forceinline__ void mma_16832_e4m3_f32_emu(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                                   uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0,
                                                   float c1, float c2, float c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    float s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const uint32_t A0 = __shfl_sync(kFull, a0, la), A1 = __shfl_sync(kFull, a1, la);
        const uint32_t A2 = __shfl_sync(kFull, a2, la), A3 = __shfl_sync(kFull, a3, la);
        const uint32_t B00 = __shfl_sync(kFull, b0, lb0), B01 = __shfl_sync(kFull, b1, lb0);
        const uint32_t B10 = __shfl_sync(kFull, b0, lb1), B11 = __shfl_sync(kFull, b1, lb1);
        s0 = dot4_e4m3(A0, B00, s0); s1 = dot4_e4m3(A0, B10, s1); s2 = dot4_e4m3(A1, B00, s2); s3 = dot4_e4m3(A1, B10, s3);
        s0 = dot4_e4m3(A2, B01, s0); s1 = dot4_e4m3(A2, B11, s1); s2 = dot4_e4m3(A3, B01, s2); s3 = dot4_e4m3(A3, B11, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}
// cvt.rn.f16x2.e2m1x2 d, b8: the low nibble to the low half
__device__ __forceinline__ uint32_t cvt_f16x2_e2m1x2(uint32_t b) {
    const uint32_t bits = e2m1_f16bits(b & 0xfu) | (e2m1_f16bits((b >> 4) & 0xfu) << 16);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(16384.0f));
    return *(const uint32_t*) &h;
}
__device__ __forceinline__ uint32_t cvt_bf16x2_e2m1x2(uint32_t b) {
    return bf16x2_pack(e2m1_val(b & 0xf), e2m1_val((b >> 4) & 0xf));
}
__device__ __forceinline__ uint32_t cvt_f16x2_e4m3x2(uint32_t b) {
    const __half2 h = __floats2half2_rn(e4m3_val(b & 0xff), e4m3_val((b >> 8) & 0xff));
    return *(const uint32_t*) &h;
}
__device__ __forceinline__ uint32_t cvt_bf16x2_e4m3x2(uint32_t b) {
    return bf16x2_pack(e4m3_val(b & 0xff), e4m3_val((b >> 8) & 0xff));
}
// NVFP4's UE4M3 scale as |e4m3(low byte)| in both f16 halves, NaN (0x7f) as 0 (expert_tile.cuh's ue4m3_f16x2)
__device__ __forceinline__ uint32_t ue4m3_f16x2(uint32_t x) {
    float v = fabsf(e4m3_val(x & 0xff));
    if (!(v == v)) v = 0.f;
    const __half2 h = __floats2half2_rn(v, v);
    return *(const uint32_t*) &h;
}
// bf16x2 product, rounded once to bf16 (bf16 x bf16 is exact in f32, so this matches mul.rn.bf16x2)
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    return bf16x2_pack(lo_bf16(a) * lo_bf16(b), hi_bf16(a) * hi_bf16(b));
}
// cvt.rn.bf16x2.f32 d, hi, lo
__device__ __forceinline__ uint32_t cvt_bf16x2_f32(float hi, float lo) {
    return bf16x2_pack(lo, hi);
}
// the same with the operands as bit patterns (asm "r" operands: cvt.rn.bf16x2.f32 d, %r_hi, %r_lo)
__device__ __forceinline__ uint32_t cvt_bf16x2_f32(uint32_t hi, uint32_t lo) {
    return cvt_bf16x2_f32(__uint_as_float(hi), __uint_as_float(lo));
}
// cvt.rna.tf32.f32 d, a (sm_80): nearest, ties away from zero, low 13 bits zero; NaN -> canonical NaN
__device__ __forceinline__ uint32_t cvt_rna_tf32_f32(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffffffu;
    return (u + 0x1000u) & 0xffffe000u;
}
// movmatrix.sync.aligned.m8n8.trans.b16 d, a (sm_75): lane l holds row l/4, columns 2(l%4).. of the transpose
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t a) {
    const int l = lane_id(), r = l >> 2, c = 2 * (l & 3);
    const uint32_t x0 = __shfl_sync(kFull, a, c * 4 + (r >> 1));
    const uint32_t x1 = __shfl_sync(kFull, a, (c + 1) * 4 + (r >> 1));
    const int sh = (r & 1) * 16;
    return ((x0 >> sh) & 0xffffu) | (((x1 >> sh) & 0xffffu) << 16);
}
// cvt.rn.satfinite.e2m1x2.f32 d(b8), hi, lo: round to nearest even on the e2m1 grid, saturate to +-6
__device__ __forceinline__ uint32_t f32_to_e2m1(float x) {
    const uint32_t s = (x < 0.f || (x == 0.f && signbit(x))) ? 8u : 0u;
    float a = fabsf(x);
    if (!(a == a)) return 0x7u | s;  // NaN saturates to max (satfinite)
    const float grid[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    uint32_t best = 7;
    if (a < 6.f) {
        best = 0;
        for (uint32_t i = 1; i < 8; ++i) {
            const float mid = 0.5f * (grid[i - 1] + grid[i]);
            if (a > mid || (a == mid && (i & 1) == 0)) best = i;
        }
    }
    return best | s;
}
__device__ __forceinline__ uint32_t cvt_e2m1x2_f32(float hi, float lo) { return f32_to_e2m1(lo) | (f32_to_e2m1(hi) << 4); }

// ---- __reduce_*_sync (sm_80): butterfly reductions over the mask's lanes (full warps in Basalt's callers) -----------
__device__ __forceinline__ unsigned reduce_add(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += shfl_xor_u32(mask, v, o);
    return v;
}
__device__ __forceinline__ int reduce_add(unsigned mask, int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += shfl_xor_u32(mask, v, o);
    return v;
}
__device__ __forceinline__ unsigned reduce_max(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, (unsigned) shfl_xor_u32(mask, v, o));
    return v;
}
__device__ __forceinline__ int reduce_max(unsigned mask, int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, shfl_xor_u32(mask, v, o));
    return v;
}
__device__ __forceinline__ unsigned reduce_min(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, (unsigned) shfl_xor_u32(mask, v, o));
    return v;
}
__device__ __forceinline__ int reduce_min(unsigned mask, int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, shfl_xor_u32(mask, v, o));
    return v;
}
__device__ __forceinline__ unsigned reduce_or(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v |= shfl_xor_u32(mask, v, o);
    return v;
}
__device__ __forceinline__ unsigned reduce_and(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v &= shfl_xor_u32(mask, v, o);
    return v;
}


// ---- mbarrier and bulk copies, in software. The 8-byte barrier word: bits 0-15 arrivals still expected this phase,
// 16-31 the count it was made with, 32-62 transaction bytes outstanding (mod 2^31), 63 the current phase. A bulk copy
// is done by the thread that issues it, synchronously, and then completes its bytes on the barrier.
#if defined(BASALT_ROCM) && defined(__HIPCC__)
__device__ __forceinline__ unsigned long long* mbar_ptr(shared_addr a) { return (unsigned long long*) a; }
#else
__device__ __forceinline__ unsigned long long* mbar_ptr(uint32_t a) {
    return (unsigned long long*) __cvta_shared_to_generic((size_t) a);
}
#endif
template <class A>
__device__ __forceinline__ void mbar_init(A bar, unsigned count) {
    volatile unsigned long long* p = mbar_ptr(saddr(bar));
    *p = (unsigned long long) (count & 0xffff) | ((unsigned long long) (count & 0xffff) << 16);
}
template <class A>
__device__ __forceinline__ void mbar_update(A bar, unsigned arrivals, int tx_delta) {
    unsigned long long* p = mbar_ptr(saddr(bar));
    __threadfence_block();
    unsigned long long old = *(volatile unsigned long long*) p, nw;
    do {
        const unsigned pend = (unsigned) (old & 0xffff) - arrivals;
        const unsigned init = (unsigned) ((old >> 16) & 0xffff);
        const unsigned tx = ((unsigned) ((old >> 32) & 0x7fffffff) + (unsigned) tx_delta) & 0x7fffffff;
        const unsigned long long ph = old >> 63;
        if ((pend & 0xffff) == 0 && tx == 0)
            nw = ((ph ^ 1ull) << 63) | ((unsigned long long) init << 16) | init;
        else
            nw = (ph << 63) | ((unsigned long long) tx << 32) | ((unsigned long long) init << 16) | (pend & 0xffff);
        const unsigned long long seen = atomicCAS(p, old, nw);
        if (seen == old) break;
        old = seen;
    } while (true);
}
template <class A> __device__ __forceinline__ void mbar_arrive(A bar) { mbar_update(saddr(bar), 1, 0); }
template <class A, class N> __device__ __forceinline__ void mbar_arrive_expect_tx(A bar, N bytes) {
    mbar_update(saddr(bar), 1, (int) bytes);
}
template <class A, class N> __device__ __forceinline__ void mbar_expect_tx(A bar, N bytes) {
    mbar_update(saddr(bar), 0, (int) bytes);
}
// true once the phase of parity `par` has completed (the barrier has moved on to the other parity)
template <class A, class P> __device__ __forceinline__ unsigned mbar_try_wait_parity(A bar, P par) {
    const unsigned long long v = *(volatile unsigned long long*) mbar_ptr(saddr(bar));
    const unsigned done = (unsigned) (v >> 63) != ((unsigned) par & 1u);
    if (done) __threadfence_block();
    return done;
}
template <class A, class P> __device__ __forceinline__ void mbar_wait_parity(A bar, P par) {
    while (!mbar_try_wait_parity(bar, par)) {}
}
template <class D, class S, class N, class B>
__device__ __forceinline__ void bulk_g2s(D dst, S src, N bytes, B bar) {
    const shared_addr d = saddr(dst);
    const char* s = (const char*) src;
    const unsigned n = (unsigned) bytes;
    unsigned i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint4 v = *(const uint4*) (s + i);
#if defined(BASALT_ROCM) && defined(__HIPCC__)
        st_shared_4x32(d + i, v.x, v.y, v.z, v.w);
#else
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(d + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
    }
    for (; i < n; i += 4) {
        const uint32_t v = *(const uint32_t*) (s + i);
#if defined(BASALT_ROCM) && defined(__HIPCC__)
        st_shared_32(d + i, v);
#else
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(d + i), "r"(v) : "memory");
#endif
    }
    mbar_update(saddr(bar), 0, -(int) n);
}
__device__ __forceinline__ void fence_async() { __threadfence_block(); }

}  // namespace volta

// ---- dispatch: native HMMA.884 forms (volta_hmma.cuh, CUDA only) unless BASALT_VOLTA_EMU_MMA=1 (debug) or on ROCm,
// where there is no CUDA HMMA and the pure shuffle+FMA emulation is the portable path.
#if !(defined(BASALT_ROCM) && defined(__HIPCC__))
#include "volta/volta_hmma.cuh"
#endif
namespace volta {
#if (defined(BASALT_VOLTA_EMU_MMA) && BASALT_VOLTA_EMU_MMA) || (defined(BASALT_ROCM) && defined(__HIPCC__))
template <bool BF16, class... A> __device__ __forceinline__ void mma_16816_f32(A&&... a) { mma_16816_f32_emu<BF16>(a...); }
template <class R, class... A> __device__ __forceinline__ void mma_16816_f16acc(R& d0, R& d1, A&&... a) { mma_16816_f16acc_emu(d0, d1, a...); }
template <class... A> __device__ __forceinline__ void mma_16832_e4m3_f32(A&&... a) { mma_16832_e4m3_f32_emu(a...); }
#else
template <bool BF16, class... A> __device__ __forceinline__ void mma_16816_f32(A&&... a) { ::volta_hmma::mma_16816_f32<BF16>(a...); }
template <class R, class... A> __device__ __forceinline__ void mma_16816_f16acc(R& d0, R& d1, A&&... a) { ::volta_hmma::mma_16816_f16acc(d0, d1, a...); }
template <class... A> __device__ __forceinline__ void mma_16832_e4m3_f32(A&&... a) { ::volta_hmma::mma_16832_e4m3_f32(a...); }
#endif
}  // namespace volta

#if (defined(BASALT_ROCM) && defined(__HIPCC__)) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
#define __reduce_add_sync(m, v) ::volta::reduce_add((m), (v))
#define __reduce_max_sync(m, v) ::volta::reduce_max((m), (v))
#define __reduce_min_sync(m, v) ::volta::reduce_min((m), (v))
#define __reduce_or_sync(m, v) ::volta::reduce_or((m), (v))
#define __reduce_and_sync(m, v) ::volta::reduce_and((m), (v))
#endif

#endif  // BASALT_VOLTA && __HIPCC__
