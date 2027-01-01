#include "hip/hip_runtime.h"
// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta

#include <type_traits>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {
namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 block_mxfp8 = 4 x k32 MMA)
#if defined(BASALT_ROCM)
constexpr int kThreads = 512;                    // 16 waves: 4 (tokens) x 4 (weight rows)
#else
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
#endif
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBlockBytes = 132;                 // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
#if defined(BASALT_ROCM)
constexpr int kSmemBytes = 0;   // the ROCm product's stage is static: 70656 B would pass the 64 KiB a workgroup has
#else
constexpr int kSmemBytes = kNS * (kAStage + kBStage);   // 70656 B (< 99 KiB)
#endif
// MXFP4 weights (ggml block_mxfp4: a UE8M0 scale, then 16 bytes of E2M1 pairs, value j low nibble of byte j and value
// j + 16 its high nibble): a stage's 4 blocks a row land raw, and the MMA takes them as E2M1 (kind::mxf8f6f4 with B
// in E2M1, a code in bits 5..2 of its byte): the k32 step's b0 (values 4t..4t+3) and b1 (values 16+4t..16+4t+3) are the
// low and high nibbles of the same 4 bytes, each moved into place by a shift and a mask.
constexpr int kB4Block = 17;
constexpr int kB4Row = 4 * kB4Block;                      // 68 B a row a stage
constexpr int kB4Stage = kBR * kB4Row;                    // 8704 B
constexpr int kNS4 = 2;
#if defined(BASALT_ROCM)
constexpr int kSmemBytes4 = 0;
#else
constexpr int kSmemBytes4 = kNS4 * (kAStage + kB4Stage);   // 51200 B
#endif

void ck(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, hipGetErrorString(e));
        std::exit(1);
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    ::volta::ldmatrix_x4<false>((r0), (r1), (r2), (r3), (addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    ::volta::cp_async((smem_addr(dst)), (const void*) (src), 4);
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    ::volta::cp_async((smem_addr(dst)), (const void*) (src), 16);
}
__device__ __forceinline__ void cp_commit() { ::volta::cp_async_commit(); ::volta::cp_async_wait(); }
template <int N> __device__ __forceinline__ void cp_wait() { ::volta::cp_async_commit(); ::volta::cp_async_wait(); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

// B's type: E4M3, or E2M1 (a code in bits 5..2 of each byte, the rest zero).
template <int KS, bool BF4 = false>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    if constexpr (BF4)
        ::volta::unported(__FILE__, __LINE__);  /* basalt-volta: hand port: mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m1 */
    else
        ::volta::unported(__FILE__, __LINE__);  /* basalt-volta: hand port: mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m1 */
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + kBT - 1) / kBT;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    r = tanhf(x);  /* basalt-volta: tanh.approx is sm_75+ */
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    t = x * __uint_as_float(0xBFB8AA3Bu);
    e = exp2f(t);
    d = e + 1.0f;
    r = 1.0f / (d);
    return r;
}

// GELU in its tanh form, as the decode path's grouped experts
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, m));

    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }

    const uint16_t p0 = (uint16_t) __hip_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __HIP_SATFINITE, __HIP_E4M3);
    const uint16_t p1 = (uint16_t) __hip_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __HIP_SATFINITE, __HIP_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffffffffffULL, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffffffffffULL, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffffffffffULL, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffffffffffULL, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// One warp processes 128 contiguous elements of a row via vectorized float4 / uint2 loads.
// `first` / `end` (device): only rows [*first, *end), block x being row *first + x; null: rows [0, rows).
// `ids` (device, optional): row r reads row ids[r] of x.
template <typename T>
__global__ void quantize_mxfp8_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                      const int32_t* __restrict__ first, const int32_t* __restrict__ end,
                                      const int32_t* __restrict__ ids) {
    const int gpr = (int) (cols >> 7);   // 128-element groups per row
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= (end ? (int64_t) *end : rows) || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const int64_t src = ids ? (int64_t) ids[r] : r;

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + src * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + src * ld + col);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    store_mxfp8_4(v, r, cols, g, lane, codes, scales);
}

// The clamped SwiGLU of the prompt path's dense FFN (llama.cpp's MMQ quantizer's clamped_swiglu_val, fast exp), each row's
// n_ff values then quantized as quantize_mxfp8_kernel quantizes a row: gate [rows][2 n_ff] (gate, then up) when up is
// null, else gate and up [rows][n_ff].
__global__ void swiglu_clamped_mxfp8_kernel(const float* __restrict__ gate, const float* __restrict__ up, int64_t rows,
                                            int64_t n_ff, float limit, uint8_t* __restrict__ codes,
                                            uint8_t* __restrict__ scales) {
    const int gpr = (int) (n_ff >> 7);
    const int64_t r = blockIdx.x;
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const float4 gv = *reinterpret_cast<const float4*>(gate + r * (up ? n_ff : 2 * n_ff) + col);
    const float4 uv = up ? *reinterpret_cast<const float4*>(up + r * n_ff + col)
                         : *reinterpret_cast<const float4*>(gate + r * 2 * n_ff + n_ff + col);
    const auto h = [limit](float gx, float ux) {
        gx = fminf(gx, limit);
        ux = fminf(fmaxf(ux, -limit), limit);
        return __fdiv_rn(gx, 1.0f + __expf(-gx)) * ux;
    };
    store_mxfp8_4(make_float4(h(gv.x, uv.x), h(gv.y, uv.y), h(gv.z, uv.z), h(gv.w, uv.w)), r, n_ff, g, lane, codes, scales);
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half;
    float gate_softcap, up_softcap;
    bool gelu;
    uint8_t* mx_codes;   // the plain product's squared-ReLU rows as MXFP8 planes (codes, then scales), in place of dst
    uint8_t* mx_scales;
    float relu2_cap;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

#if defined(BASALT_ROCM)
// ROCm (gfx12): the products on the FP8 WMMA units, 16 tokens x 16 weight rows x 16 K an instruction. A stage of 128 K
// lands in static shared memory as E4M3 codes (MXFP4 widened as it lands), one buffer, since the loads are synchronous.
// Lane l gives row l & 15's bytes 8 (l >> 4) .. + 7 of each 16 K and gets tokens 8 (l >> 4) .. + 7 x weight row l & 15.
// The unit has no block scales: each 32-K block is summed on its own, then scaled. The tokens' scales wait in shared memory
// as FP32, a block of 32 K a row: held in registers they push the sums out to scratch memory.
using F8 = float __attribute__((ext_vector_type(8)));
using I2 = int __attribute__((vector_size(8)));
typedef float F8L __attribute__((ext_vector_type(8), aligned(16)));   // F8 in shared memory
typedef uint32_t U4 __attribute__((ext_vector_type(4), aligned(1)));   // MXFP4's 17-byte blocks: any byte address

__device__ __forceinline__ U4 load16(const uint8_t* p) { return *(const __attribute__((address_space(1))) U4*) p; }

__device__ __forceinline__ F8 wmma_fp8(I2 a, I2 b, F8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    ::volta::unported(__FILE__, __LINE__);
    return c;
#endif
}

// Four E2M1 codes, one in each byte's low nibble, as E4M3: 0, 0.5 (0x30), then 1 (0x38) and up in steps of 4.
__device__ __forceinline__ uint32_t e2m1_to_e4m3(uint32_t x) {
    const uint32_t u = x & 0x07070707u;
    const uint32_t ge1 = ((u + 0x07070707u) >> 3) & 0x01010101u, ge2 = ((u + 0x06060606u) >> 3) & 0x01010101u;
    return ((x & 0x08080808u) << 4) | ((u << 2) + ge1 * 0x2Cu + (ge2 << 2));
}

// A UE8M0 scale, byte i of w (0: the zero block's).
__device__ __forceinline__ float ue8m0(uint32_t w, int i) { return __uint_as_float(((w >> (8 * i)) & 0xFFu) << 23); }

// Where 8 codes of a stage lie in shared memory: chunk c (codes 8 c .. 8 c + 7) of row r. A lane of a product reads a chunk of
// its own row, so a tile's 16 rows of one chunk are neighbours (16 x 8 bytes: each of the 32 banks once). Rows of 128 codes
// put all 16 lanes on one bank, an eighth of the speed or less. The rows of a pair of chunks are turned by 4 against the pair
// before, which spreads the writes, a row's chunks at a time, the same way.
__device__ __forceinline__ int chunk_at(int c, int r) { return c * kBT + (r & ~15) + ((r + 4 * (c >> 1)) & 15); }

#if defined(BASALT_GFX11)
// RDNA3 has no FP8 products: the codes become FP16 as a stage lands, once each, and run on the FP16 units with FP32 sums.
// An E4M3 code moved into FP16's fields is its value times 2^-8, below FP16's normal range too (both formats' subnormals step
// alike); an E2M1 code is exact as it is. FP16 takes twice the room, so a stage is 64 K, two blocks of 32. An activation row's
// codes land times their block's scale over the row's largest, so the sums need the weights' scales alone and the row's at the
// end: exact down to FP16's last step, 2^-25 of the row's largest block.
using H16 = _Float16 __attribute__((ext_vector_type(16)));
constexpr int kBK3 = 64, kChunks3 = kBK3 / 8;
constexpr float kE4m3Scale = 256.f;   // 1 / the scale of a code moved into FP16

__device__ __forceinline__ F8 wmma_f16(H16 a, H16 b, F8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return c;
#endif
}
__device__ __forceinline__ uint32_t perm_bytes(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    return sel;
#endif
}
// The codes of bytes 0, 1 (2, 3) of w as the high bytes of two FP16s.
__device__ __forceinline__ uint32_t high_lo(uint32_t w) { return perm_bytes(w, w, 0x010C000Cu); }
__device__ __forceinline__ uint32_t high_hi(uint32_t w) { return perm_bytes(w, w, 0x030C020Cu); }
// Two E4M3 codes in the high bytes to FP16 x 2^-8: the exponent and mantissa one bit down, the sign in place.
__device__ __forceinline__ uint32_t e4m3_f16(uint32_t x) {
    typedef short S2 __attribute__((ext_vector_type(2)));
    const S2 y = __builtin_bit_cast(S2, x) >> (short) 1;
    return __builtin_bit_cast(uint32_t, y) & 0xBF80BF80u;
}
// 2^-d twice, as FP16s.
__device__ __forceinline__ uint32_t pow2_f16x2(int d) { return (d < 15 ? (uint32_t) (15 - d) << 10 : d < 25 ? 1u << (24 - d) : 0u) * 0x00010001u; }
__device__ __forceinline__ uint4 mul_f16(uint4 x, uint32_t f) {
    typedef _Float16 H2 __attribute__((ext_vector_type(2)));
    const H2 g = __builtin_bit_cast(H2, f);
    const auto m = [&](uint32_t v) { return __builtin_bit_cast(uint32_t, __builtin_bit_cast(H2, v) * g); };
    return make_uint4(m(x.x), m(x.y), m(x.z), m(x.w));
}
__device__ __forceinline__ uint4 e4m3x8_f16(uint32_t w0, uint32_t w1) {
    return make_uint4(e4m3_f16(high_lo(w0)), e4m3_f16(high_hi(w0)), e4m3_f16(high_lo(w1)), e4m3_f16(high_hi(w1)));
}
// Eight E2M1 codes, one in each byte's low nibble, as FP16: the high bytes of 0, .5, 1, 1.5, 2, 3, 4, 6 from a table.
__device__ __forceinline__ uint4 e2m1x8_f16(uint32_t w0, uint32_t w1) {
    const auto hb = [](uint32_t w) { return perm_bytes(0x46444240u, 0x3E3C3800u, w & 0x07070707u) | ((w & 0x08080808u) << 4); };
    const uint32_t h0 = hb(w0), h1 = hb(w1);
    return make_uint4(high_lo(h0), high_hi(h0), high_lo(h1), high_hi(h1));
}
#endif

template <bool GATHER, bool SWIGLU, bool W4>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    static_assert(kBT == kBR && kBK == 128, "chunk_at's layout");
#if defined(BASALT_GFX11)
    __shared__ __align__(16) uint4 ac[kChunks3 * kBT];   // [chunk of 8 K][row]: a tile's 16 rows of one chunk are neighbours
    __shared__ __align__(16) uint4 bc[kChunks3 * kBR];
    __shared__ int32_t as[kBT];   // a row's largest block scale
    __shared__ __align__(16) float bs[2][kBR];
#else
    __shared__ __align__(16) uint2 ac[(kBK / 8) * kBT];
    __shared__ __align__(16) uint2 bc[(kBK / 8) * kBR];
    __shared__ __align__(16) float as[4][kBT];
    __shared__ __align__(4) uint8_t bs[kBR][4];
#endif
    __shared__ int32_t tok_s[kBT];

    const int y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, up = a.n;
    while (up - lo > 1) {
        const int mid = (lo + up) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else up = mid;
    }
    const int j = lo, rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j], first = (y - a.blk_off[lo]) * kBT;
    if (first >= cnt) return;
    const int n_rows = min(kBT, cnt - first);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * (W4 ? kB4Row : kBlockBytes);
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;
    const int tid = threadIdx.x;
    if constexpr (GATHER) {
        if (tid < n_rows) tok_s[tid] = a.ids[brow0 + tid];
        __syncthreads();
    }

    constexpr int kPairs = 512 / kThreads, kWarpsN = 4 / kPairs;   // a warp's pairs of weight tiles, the warps side by side
    const int lane = tid & 31, warp = tid >> 5, id16 = lane & 15, hi = lane >> 4;
    const int warp_m = warp / kWarpsN, base_m = warp_m * 32 + hi * 8, warp_n0 = (warp % kWarpsN) * kPairs;
    const int mts = min(2, (n_rows - warp_m * 32 + 15) >> 4);   // this warp's token tiles with rows in them
    F8 accs[kPairs][2][2];
#pragma unroll
    for (int p = 0; p < kPairs; ++p)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) accs[p][mt][0] = accs[p][mt][1] = F8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#if defined(BASALT_GFX11)
    // A stage's reads go out to registers before the stage ahead of it is computed, and land once that is done: a lane
    // kReads times 16 codes of an activation row and 16 of a weight row.
    constexpr int kReads = 512 / kThreads;
    const int q4 = tid & 3;
    struct Stage {
        U4 a[kReads], b[kReads];
        int as[kReads];
        uint32_t bs[kReads];
    };
    static_assert(kThreads >= kBT, "a lane one row's scales");
    if (tid < n_rows) {
        const size_t src = GATHER ? tok_s[tid] : brow0 + tid;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(a.a_scales + src * (size_t) (a.w_cols >> 5));
        uint32_t m = 0u;
        for (int i = 0; i < nkt; ++i) {
            const uint32_t v = p[i];
            m = max(m, max(max(v & 0xFFu, (v >> 8) & 0xFFu), max((v >> 16) & 0xFFu, v >> 24)));
        }
        as[tid] = (int) m;
    }
    __syncthreads();
    int row_max[kReads];
#pragma unroll
    for (int n = 0; n < kReads; ++n) row_max[n] = as[(tid + n * kThreads) >> 2];
    const auto read = [&](Stage& s, int ks) {   // ks: the stage, 64 K
#pragma unroll
        for (int n = 0; n < kReads; ++n) {
            const int row4 = (tid + n * kThreads) >> 2;
            s.a[n] = s.b[n] = U4{0u, 0u, 0u, 0u}, s.bs[n] = 0u, s.as[n] = 0;
            if (row4 < n_rows) {
                const size_t src = GATHER ? tok_s[row4] : brow0 + row4;
                s.a[n] = load16(a.a_codes + src * (size_t) a.w_cols + (size_t) ks * kBK3 + (q4 << 4));
                s.as[n] = a.a_scales[src * (size_t) (a.w_cols >> 5) + (size_t) ks * 2 + (q4 >> 1)];
            }
            const uint8_t* row = w_src + (size_t) b_row<SWIGLU>(rb, row4, a.half) * row_bytes;
            if constexpr (W4) {   // lane q4: bytes 8 (q4 & 1) .. + 7 of block q4 >> 1
                typedef uint32_t U2 __attribute__((ext_vector_type(2), aligned(1)));
                const uint8_t* src = row + ((size_t) ks * 2 + (q4 >> 1)) * kB4Block;
                const U2 x = *(const __attribute__((address_space(1))) U2*) (src + 1 + 8 * (q4 & 1));
                s.b[n][0] = x[0], s.b[n][1] = x[1];
                if ((q4 & 1) == 0) s.bs[n] = *src;
            } else {
                const uint8_t* src = row + (size_t) (ks >> 1) * kBlockBytes;
                s.b[n] = load16(src + 4 + (ks & 1) * kBK3 + (q4 << 4));
                if (q4 == 0) s.bs[n] = *reinterpret_cast<const uint16_t*>(src + 2 * (ks & 1));
            }
        }
    };
    const auto scale = [](uint32_t b, float f) { return b == 0xFFu ? 0.f : ue8m0(b, 0) * f; };
    const auto land = [&](const Stage& s) {
#pragma unroll
        for (int n = 0; n < kReads; ++n) {
            const int row4 = (tid + n * kThreads) >> 2;
            const uint32_t f = pow2_f16x2(row_max[n] - s.as[n]);
            ac[2 * q4 * kBT + row4] = mul_f16(e4m3x8_f16(s.a[n][0], s.a[n][1]), f);
            ac[(2 * q4 + 1) * kBT + row4] = mul_f16(e4m3x8_f16(s.a[n][2], s.a[n][3]), f);
            if constexpr (W4) {
                const int c = 4 * (q4 >> 1) + (q4 & 1);
                bc[c * kBR + row4] = e2m1x8_f16(s.b[n][0], s.b[n][1]), bc[(c + 2) * kBR + row4] = e2m1x8_f16(s.b[n][0] >> 4, s.b[n][1] >> 4);
                if ((q4 & 1) == 0) bs[q4 >> 1][row4] = scale(s.bs[n], 1.f);
            } else {
                bc[2 * q4 * kBR + row4] = e4m3x8_f16(s.b[n][0], s.b[n][1]), bc[(2 * q4 + 1) * kBR + row4] = e4m3x8_f16(s.b[n][2], s.b[n][3]);
                if (q4 == 0) bs[0][row4] = scale(s.bs[n] & 0xFFu, kE4m3Scale), bs[1][row4] = scale(s.bs[n] >> 8, kE4m3Scale);
            }
        }
    };
    // The unit takes row 8 hi + e of the left side from lane 2 e + hi + 16 hi, whole rows of 16 K, and the right side's row l & 15
    // from lane l: its sums land as the FP8 unit's do. The left side's other lanes are not read, so they load nothing.
    const int a_row = warp_m * 32 + 8 * hi + (id16 >> 1);
    const bool a_lane = ((lane ^ hi) & 1) == 0;
    const auto nr = [&](int t) {   // weight tile t's row of this lane
        const int wn = warp_n0 + (t >> 1);
        return (SWIGLU ? wn * 16 + (t & 1) * 64 : wn * 32 + (t & 1) * 16) + id16;
    };
    const auto row16 = [](const uint4* p, int at, int ld) {
        struct P { uint4 lo, up; } x = {p[at], p[at + ld]};
        return __builtin_bit_cast(H16, x);
    };
    constexpr int kNT = 2 * kPairs;
    Stage next;
    read(next, 0);
    for (int ks = 0, n = 2 * nkt; ks < n; ++ks) {
        land(next);
        __syncthreads();
        if (ks + 1 < n) read(next, ks + 1);
        const auto tiles = [&](auto full) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                F8 s[2][kNT];
#pragma unroll
                for (int t = 0; t < kNT; ++t) s[0][t] = s[1][t] = F8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int c = (4 * b + 2 * k) * kBT;
                    H16 x[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        uint4 lo, up;
                        asm("" : "=v"(lo), "=v"(up));
                        if (a_lane) lo = ac[c + a_row + 16 * mt], up = ac[c + kBT + a_row + 16 * mt];
                        struct P { uint4 lo, up; } v = {lo, up};
                        x[mt] = __builtin_bit_cast(H16, v);
                    }
#pragma unroll
                    for (int t = 0; t < kNT; ++t) {
                        const H16 y = row16(bc, c + nr(t), kBR);
                        s[0][t] = wmma_f16(x[0], y, s[0][t]);
                        if (decltype(full)::value || mts > 1) s[1][t] = wmma_f16(x[1], y, s[1][t]);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (!decltype(full)::value && mt >= mts) break;
#pragma unroll
                    for (int t = 0; t < kNT; ++t) {
                        const float f = bs[b][nr(t)];
                        F8& o = accs[t >> 1][mt][t & 1];
#pragma unroll
                        for (int i = 0; i < 8; ++i) o[i] = fmaf(s[mt][t][i], f, o[i]);
                    }
                }
            }
        };
        if (mts == 2) tiles(std::true_type{});
        else if (mts > 0) tiles(std::false_type{});
        __syncthreads();
    }
#else
    const int warp_n = warp_n0, nr0 = (SWIGLU ? warp_n * 16 : warp_n * 32) + id16, nr1 = nr0 + (SWIGLU ? 64 : 16);
    F8 (&acc)[2][2] = accs[0];
    // A stage's reads go out to registers before the stage ahead of it is computed, and land once that is done.
    constexpr int kAReads = kBT * 8 / kThreads, kBReads = kBR * (W4 ? 4 : 8) / kThreads;
    struct Stage {
        U4 a[kAReads], b[kBReads];
        uint32_t as, bs[kBReads];
    };
    const auto read = [&](Stage& s, int kt) {
#pragma unroll
        for (int n = 0; n < kAReads; ++n) {
            const int i = tid + n * kThreads, r = i >> 3;
            if (r >= n_rows) break;
            const size_t src = GATHER ? tok_s[r] : brow0 + r;
            s.a[n] = load16(a.a_codes + src * (size_t) a.w_cols + (size_t) kt * kBK + ((i & 7) << 4));
        }
        if (tid < n_rows) {
            const size_t src = GATHER ? tok_s[tid] : brow0 + tid;
            s.as = *reinterpret_cast<const uint32_t*>(a.a_scales + src * (size_t) (a.w_cols >> 5) + (size_t) kt * 4);
        }
#pragma unroll
        for (int n = 0; n < kBReads; ++n) {
            const int i = tid + n * kThreads;
            if constexpr (W4) {
                const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, i >> 2, a.half) * row_bytes + (size_t) kt * kB4Row + (i & 3) * kB4Block;
                s.b[n] = load16(src + 1);
                s.bs[n] = *src;
            } else {
                const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, i >> 3, a.half) * row_bytes + (size_t) kt * kBlockBytes;
                s.b[n] = load16(src + 4 + ((i & 7) << 4));
                if ((i & 7) == 0) s.bs[n] = *reinterpret_cast<const uint32_t*>(src);
            }
        }
    };
    const auto land = [&](const Stage& s) {
#pragma unroll
        for (int n = 0; n < kAReads; ++n) {
            const int i = tid + n * kThreads, r = i >> 3, at = chunk_at((i & 7) * 2, r);
            if (r >= n_rows) break;
            ac[at] = make_uint2(s.a[n][0], s.a[n][1]), ac[at + kBT] = make_uint2(s.a[n][2], s.a[n][3]);
        }
        if (tid < n_rows)
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) as[ks][tid] = ue8m0(s.as, ks);
#pragma unroll
        for (int n = 0; n < kBReads; ++n) {
            const int i = tid + n * kThreads;
            const U4 x = s.b[n];
            if constexpr (W4) {
                const int row = i >> 2, b = i & 3, at0 = chunk_at(4 * b, row), at1 = chunk_at(4 * b + 2, row);
                bs[row][b] = (uint8_t) s.bs[n];
                bc[at0] = make_uint2(e2m1_to_e4m3(x[0]), e2m1_to_e4m3(x[1]));
                bc[at0 + kBR] = make_uint2(e2m1_to_e4m3(x[2]), e2m1_to_e4m3(x[3]));
                bc[at1] = make_uint2(e2m1_to_e4m3(x[0] >> 4), e2m1_to_e4m3(x[1] >> 4));
                bc[at1 + kBR] = make_uint2(e2m1_to_e4m3(x[2] >> 4), e2m1_to_e4m3(x[3] >> 4));
            } else {
                const int row = i >> 3, at = chunk_at((i & 7) * 2, row);
                bc[at] = make_uint2(x[0], x[1]), bc[at + kBR] = make_uint2(x[2], x[3]);
                if ((i & 7) == 0) *reinterpret_cast<uint32_t*>(bs[row]) = s.bs[n];
            }
        }
    };
    Stage next;
    read(next, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        land(next);
        __syncthreads();
        if (kt + 1 < nkt) read(next, kt + 1);
        const auto tiles = [&](auto full) {   // full: every one of the warp's token tiles has rows
            const uint32_t v0 = *reinterpret_cast<const uint32_t*>(bs[nr0]), v1 = *reinterpret_cast<const uint32_t*>(bs[nr1]);
            const uint32_t sb0 = v0 & ~__vcmpeq4(v0, 0xffffffffu), sb1 = v1 & ~__vcmpeq4(v1, 0xffffffffu);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                asm volatile("" ::: "memory");   // all 4 blocks' loads ahead of the first product do not fit the registers
                // chunk_at of chunks 4 ks + hi and 4 ks + 2 + hi, a tile's first row and the turned lane apart
                const int c0 = (4 * ks + hi) * kBT + ((id16 + 8 * ks) & 15), c1 = (4 * ks + 2 + hi) * kBT + ((id16 + 8 * ks + 4) & 15);
                const int n0 = nr0 - id16, n1 = nr1 - id16;
                const I2 b00 = *reinterpret_cast<const I2*>(&bc[n0 + c0]), b01 = *reinterpret_cast<const I2*>(&bc[n0 + c1]);
                const I2 b10 = *reinterpret_cast<const I2*>(&bc[n1 + c0]), b11 = *reinterpret_cast<const I2*>(&bc[n1 + c1]);
                const float f0 = ue8m0(sb0, ks), f1 = ue8m0(sb1, ks);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (!decltype(full)::value && mt >= mts) break;
                    const int m0 = (warp >> 2) * 32 + mt * 16;
                    const I2 a0 = *reinterpret_cast<const I2*>(&ac[m0 + c0]), a1 = *reinterpret_cast<const I2*>(&ac[m0 + c1]);
                    const F8 fa = *reinterpret_cast<const F8L*>(&as[ks][base_m + mt * 16]);
                    const F8 zero{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const F8 s0 = wmma_fp8(a1, b01, wmma_fp8(a0, b00, zero));
                    const F8 s1 = wmma_fp8(a1, b11, wmma_fp8(a0, b10, zero));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[mt][0][i] = fmaf(s0[i] * fa[i], f0, acc[mt][0][i]);
                        acc[mt][1][i] = fmaf(s1[i] * fa[i], f1, acc[mt][1][i]);
                    }
                }
            }
        };
        if (mts == 2) tiles(std::true_type{});
        else if (mts > 0) tiles(std::false_type{});
        __syncthreads();
    }
#endif
    if (mts <= 0) return;

    const auto put = [&](int64_t row, int col, float v) {
        if (a.dst_f16) *reinterpret_cast<_Float16*>(a.dst_f16 + row * a.ld_dst + col) = (_Float16) v;
        else a.dst[row * a.ld_dst + col] = v;
    };
#pragma unroll
    for (int p = 0; p < kPairs; ++p)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int warp_n = warp_n0 + p;
        const F8 (&acc)[2][2] = accs[p];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = base_m + mt * 16 + i;
            if (lr >= n_rows) continue;   // every lane of the row's group alike
            const int64_t row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
            float v0 = acc[mt][0][i], v1 = acc[mt][1][i];
#if defined(BASALT_GFX11)
            const float fa = ue8m0((uint32_t) as[lr], 0) * kE4m3Scale;
            v0 *= fa, v1 *= fa;
#endif
            if constexpr (SWIGLU) {
                const float cg = a.gate_softcap, cu = a.up_softcap;
                float v;
                if (a.gelu) {
                    v = gelu_tanh(v0) * v1;
                } else {
                    const float g = cg > 0.0f ? cg * fast_tanh(v0 * (1.0f / cg)) : v0;
                    const float u = cu > 0.0f ? cu * fast_tanh(v1 * (1.0f / cu)) : v1;
                    v = g * fast_sigmoid(v0) * u;
                }
                put(row, rb * 64 + warp_n * 16 + id16, v);
            } else if (a.mx_codes) {   // the warp's 32 columns are one MXFP8 block of the row
                const float cap = a.relu2_cap;
                v0 = fmaxf(cap * tanhf(v0 / cap), 0.0f), v1 = fmaxf(cap * tanhf(v1 / cap), 0.0f);
                v0 *= v0, v1 *= v1;
                float amax = fmaxf(v0, v1);
#pragma unroll
                for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, m));
                uint8_t sb = 0u;
                float inv = 0.0f;
                if (amax > 0.0f) {
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                    e = max(-127, min(127, e));
                    sb = (uint8_t) (e + 127);
                    inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                }
                const int64_t F = (int64_t) gridDim.x * kBR;
                const uint16_t c = (uint16_t) __hip_cvt_float2_to_fp8x2(make_float2(v0 * inv, v1 * inv), __HIP_SATFINITE, __HIP_E4M3);
                uint8_t* o = a.mx_codes + row * F + rb * kBR + warp_n * 32 + id16;
                o[0] = (uint8_t) c, o[16] = (uint8_t) (c >> 8);
                if (id16 == 0) a.mx_scales[row * (F >> 5) + rb * (kBR / 32) + warp_n] = sb;
            } else {
                put(row, rb * kBR + warp_n * 32 + id16, v0);
                put(row, rb * kBR + warp_n * 32 + 16 + id16, v1);
            }
        }
    }
}
#else
template <bool GATHER, bool SWIGLU, bool W4>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half) {
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + (W4 ? kNS4 : kNS) * kAStage + stage * (W4 ? kB4Stage : kBStage);
    const int n_rows = ntiles * kTileTokens;
    for (int i = threadIdx.x; i < n_rows * 8; i += kThreads) {
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa(r, q << 4), a_codes + (size_t) src_row * (size_t) w_cols + (size_t) kt * kBK + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async4(as + kACodeBytes + r * 4, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    if constexpr (W4) {
        for (int i = threadIdx.x; i < kBR * (kB4Row / 4); i += kThreads) {
            const int row = i / (kB4Row / 4), w = i - row * (kB4Row / 4);
            cp_async4(bs + row * kB4Row + 4 * w,
                      w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kB4Row + 4 * w);
        }
    } else {
        for (int i = threadIdx.x; i < kBR * 9; i += kThreads) {
            const int row = i / 9, part = i - row * 9;
            const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBlockBytes;
            const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
            cp_async16(bs + row * kBRowStride + part * 16, src_al + part * 16);
        }
    }
}

template <bool GATHER, bool SWIGLU, bool W4>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBT];

    const int y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = y - a.blk_off[lo];
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int ntiles = min(kBlockTiles, (cnt - first + kTileTokens - 1) / kTileTokens);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * (W4 ? kB4Row : kBlockBytes);
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = W4 ? 0u : (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    float acc[4][4][4] = {};

    constexpr int NS = W4 ? kNS4 : kNS;
#pragma unroll
    for (int s0 = 0; s0 < NS - 1; ++s0) {
        if (s0 < nkt)
            load_stage<GATHER, SWIGLU, W4>(s0, s0, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes, a.a_scales, a.w_cols,
                                       w_src, row_bytes, rb, a.half);
        cp_commit();
    }

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, SWIGLU, W4>((kt + NS - 1) % NS, kt + NS - 1, smem, tok_s, ntiles, brow0, cnt, first,
                                       a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
        cp_wait<NS - 1>();
        __syncthreads();

        if (live) {
            const int st = kt % NS;
            const uint8_t* as = smem + st * kAStage;
            const uint8_t* bs = smem + NS * kAStage + st * (W4 ? kB4Stage : kBStage);
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kACodeBytes);

            unsigned sfa[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) sfa[mt] = asc[warp_m * 64 + mt * 16 + sfa_row];

            unsigned sfb[4];
            const uint8_t* bp[4];
            const unsigned kt_pad = W4 ? 0u : (unsigned) (kt * kBlockBytes);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                unsigned v;
                if constexpr (W4) {   // the row's 4 raw blocks: their scales at 0, 17, 34, 51
                    const uint8_t* p = bs + sr * kB4Row;
                    bp[r] = p;
                    v = (unsigned) p[0] | (unsigned) p[kB4Block] << 8 | (unsigned) p[2 * kB4Block] << 16 |
                        (unsigned) p[3 * kB4Block] << 24;
                } else {
                    const int pad = (int) ((b_base_mod16[r] + kt_pad) & 15u);
                    const uint8_t* p = bs + sr * kBRowStride + pad;
                    bp[r] = p + 4;
                    v = *reinterpret_cast<const uint32_t*>(p);
                }
                sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
            }

            auto step = [&]<int KS>() {
                unsigned af[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          smem_addr(as + swa(warp_m * 64 + mt * 16 + a_row, KS * 32 + a_col)));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    unsigned b0, b1;
                    if constexpr (W4) {   // bytes 4t..4t+3 of block KS's pairs (from a 4-byte-aligned row: funnel two words)
                        constexpr int kOff = (KS * kB4Block + 1) & 3;
                        const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + KS * kB4Block + 1 - kOff + 4 * tig);
                        const uint32_t x = kOff ? __funnelshift_r(w[0], w[1], 8 * kOff) : w[0];
                        b0 = (x & 0x0F0F0F0Fu) << 2;   // E2M1 codes where the MMA reads them: bits 5..2
                        b1 = (x >> 2) & 0x3C3C3C3Cu;
                    } else {
                        const uint8_t* q = bp[r] + KS * 32;
                        b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                        b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
                    }
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) mma_mxfp8<KS, W4>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (!live) return;

    const int base_m = warp_m * 64 + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else if (a.mx_codes) {
        // A warp's 32 columns of a row are one MXFP8 block, spread over the 4 lanes of its group (8 values each):
        // the block's amax over those lanes, then each lane's codes, and lane 0 of the group the scale (the same
        // codes and scale as relu2 followed by quantize_tokens).
        const float cap = a.relu2_cap;
        const int64_t F = (int64_t) gridDim.x * kBR;
        const int blk = rb * (kBR / 32) + warp_n;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float c = fmaxf(cap * tanhf(acc[mt][r][2 * h + e] / cap), 0.0f);
                        v[2 * r + e] = c * c;
                        amax = fmaxf(amax, v[2 * r + e]);
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 2));
                if (!row_live) continue;
                uint8_t sb = 0u;
                float inv = 0.0f;
                if (amax > 0.0f) {
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                    e = max(-127, min(127, e));
                    sb = (uint8_t) (e + 127);
                    inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                }
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                uint8_t* row = a.mx_codes + out_row * F + rb * kBR + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<uint16_t*>(row + r * 8) = (uint16_t) __hip_cvt_float2_to_fp8x2(
                        make_float2(v[2 * r] * inv, v[2 * r + 1] * inv), __HIP_SATFINITE, __HIP_E4M3);
                if (tig == 0) a.mx_scales[out_row * (F >> 5) + blk] = sb;
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}
#endif

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: plan_blocks n=%d", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (hipStream_t) stream>>>(bounds, n, blk_off);
    ck("plan_blocks");
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (hipStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_tokens");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<uint16_t><<<grid, threads, 0, (hipStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_f16");
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) max_rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (hipStream_t) stream>>>(
        x, act_rows, cols, ld, codes, codes + scale_off(act_rows, cols), first, end, nullptr);
    ck("quantize_range");
}

void quantize_rows(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_rows cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (hipStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, ids);
    ck("quantize_rows");
}

void swiglu_clamped_quantize(const float* gate, const float* up, int64_t rows, int64_t n_ff, float limit, void* act,
                             void* stream) {
    if (rows <= 0) return;
    if (n_ff % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: swiglu_clamped_quantize n_ff %lld", (long long) n_ff);
        std::exit(1);
    }
    const int gpr = (int) (n_ff >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    swiglu_clamped_mxfp8_kernel<<<grid, threads, 0, (hipStream_t) stream>>>(gate, up, rows, n_ff, limit, codes,
                                                                             codes + scale_off(rows, n_ff));
    ck("swiglu_clamped_quantize");
}

namespace {
__global__ void write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}
}  // namespace

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill mxfp8: write_table n=%d", t.n);
        std::exit(1);
    }
    write_table_kernel<<<1, kTableMax, 0, (hipStream_t) stream>>>(t, dst);
    ck("write_table");
}

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    hipGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (hipFuncSetAttribute(reinterpret_cast<const void*>(fn), hipFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != hipSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_kernel<true, true, false>);
        opt(gemm_kernel<false, true, false>);
        opt(gemm_kernel<true, false, false>);
        opt(gemm_kernel<false, false, false>);
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(&gemm_kernel<true, false, true>), hipFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                hipSuccess ||
            hipFuncSetAttribute(reinterpret_cast<const void*>(&gemm_kernel<false, false, true>), hipFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                hipSuccess) {
            basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    if (p.relu2_act) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: the squared-ReLU planes take the plain product");
            std::exit(1);
        }
        a.mx_codes = static_cast<uint8_t*>(p.relu2_act);
        a.mx_scales = a.mx_codes + scale_off(p.relu2_rows, p.w_rows);
        a.relu2_cap = p.relu2_cap;
    }
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    hipStream_t s = (hipStream_t) stream;
    if (p.w_mxfp4) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: MXFP4 weights take the plain product");
            std::exit(1);
        }
        if (p.ids) gemm_kernel<true, false, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
        else       gemm_kernel<false, false, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
    }
    else if (p.ids && p.swiglu)  gemm_kernel<true, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_kernel<false, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
