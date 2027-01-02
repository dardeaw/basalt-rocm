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
#include "mxfp8_put.cuh"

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

// Each block's expert, first row, row count (0: no such block) and place among the expert's rows.
__global__ void block_table_kernel(const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off, int n, int blocks,
                                   int4* __restrict__ at) {
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= blocks) return;
    int lo = 0;
    for (int step = 512; step; step >>= 1)   // n <= 1024
        if (lo + step < n && blk_off[lo + step] <= y) lo += step;
    const int cnt = bounds[lo + 1] - bounds[lo], first = (y - blk_off[lo]) * kBT;
    at[y] = make_int4(lo, bounds[lo], first < cnt ? cnt : 0, first);
}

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
    // gemm_r3_kernel, one matrix for every row: this many token blocks run next to each other on one weight tile, whose rows they
    // share in the caches, then on the next tile, and only then come the next token blocks (0: every weight tile, a token block at
    // a time, which reads the whole matrix again for each). The values do not depend on it.
    int panel = 0;
    int w_rows = 0, rows = 0;
    const int4* blk_at = nullptr;   // block_table_kernel's, for many experts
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
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
// RDNA3 has no FP8 products, and takes a row's 16 values from one lane. The codes land widened to FP16, which holds both formats
// exactly by a power of two (an E4M3 value by 2^-8, an E2M1 value by 2^-14: the codes' own bits, moved), 64 K at a time; the
// products are then as exact as RDNA4's, their sums FP32.
#define MX_R3 1
using H16 = _Float16 __attribute__((ext_vector_type(16)));
constexpr int kR3Chunks = 8;   // a landing's K, in chunks of 8 values

// Codes to FP16, two at a time: each code to the top of a half by a byte permute, then an arithmetic shift of the halves puts the
// exponent in place and a mask clears the sign's copies.
__device__ __forceinline__ uint32_t r3_sra(uint32_t x, int n, uint32_t mask) {
    typedef short S2 __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(uint32_t, (S2) (__builtin_bit_cast(S2, x) >> (S2) ((short) n))) & mask;
}
__device__ __forceinline__ uint2 r3_e4m3x4(uint32_t w) {
    return make_uint2(r3_sra(__builtin_amdgcn_perm(w, w, 0x010c000cu), 1, 0xbfffbfffu), r3_sra(__builtin_amdgcn_perm(w, w, 0x030c020cu), 1, 0xbfffbfffu));
}
__device__ __forceinline__ uint2 r3_e2m1x4(uint32_t w) {   // the bytes' high nibbles
    return make_uint2(r3_sra(__builtin_amdgcn_perm(w, w, 0x010c000cu), 3, 0x8e008e00u), r3_sra(__builtin_amdgcn_perm(w, w, 0x030c020cu), 3, 0x8e008e00u));
}
__device__ __forceinline__ uint4 r3_cat(uint2 a, uint2 b) { return make_uint4(a.x, a.y, b.x, b.y); }
__device__ __forceinline__ uint4 r3_e4m3x8(uint32_t a, uint32_t b) { return r3_cat(r3_e4m3x4(a), r3_e4m3x4(b)); }
__device__ __forceinline__ uint4 r3_e2m1x8(uint32_t a, uint32_t b) { return r3_cat(r3_e2m1x4(a), r3_e2m1x4(b)); }
// chunk c of row r: a row's chunks on different banks, a chunk's 16 neighbouring rows side by side
__device__ __forceinline__ int r3_at(int c, int r) { return c * kBT + (r & ~15) + ((r + 4 * c) & 15); }
// A wave's reads: at[c & 3] is where its lane's row of chunk c lies in the wave's first tile, the rest a constant the instruction
// holds. Every address on its own would stay in a register through the loop.
__device__ __forceinline__ H16 r3_row(const uint4* p, const int (&at)[4], int c, int tile) {
    struct P { uint4 a, b; } v = {p[at[c & 3] + (c * kBT + tile)], p[at[(c + 1) & 3] + ((c + 1) * kBT + tile)]};
    return __builtin_bit_cast(H16, v);
}
#endif
// ROCm (gfx12): the products on the FP8 WMMA units, 16 tokens x 16 weight rows x 16 K an instruction. A stage of 128 K
// lands in static shared memory as E4M3 codes (MXFP4 widened as it lands), one buffer, since the loads are synchronous.
// Lane l gives row l & 15's bytes 8 (l >> 4) .. + 7 of each 16 K and gets tokens 8 (l >> 4) .. + 7 x weight row l & 15.
// The unit has no block scales: each 32-K block is summed on its own, then scaled. The tokens' scales wait in shared memory
// as FP32, a block of 32 K a row: held in registers they push the sums out to scratch memory.
using F8 = float __attribute__((ext_vector_type(8)));
using I2 = int __attribute__((vector_size(8)));
typedef float F8L __attribute__((ext_vector_type(8), aligned(16)));   // F8 in shared memory
typedef uint32_t U4 __attribute__((ext_vector_type(4), aligned(1)));   // MXFP4's 17-byte blocks: any byte address

template <class T> __device__ __forceinline__ T load_global(const void* p) { return *(const __attribute__((address_space(1))) T*) p; }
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

template <bool GATHER, bool SWIGLU, bool W4>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    static_assert(kBT == kBR && kBK == 128, "chunk_at's layout");
#if defined(MX_R3)
    __shared__ __align__(16) uint4 ac[kR3Chunks * kBT];
    __shared__ __align__(16) uint4 bc[kR3Chunks * kBR];
#else
    __shared__ __align__(16) uint2 ac[(kBK / 8) * kBT];
    __shared__ __align__(16) uint2 bc[(kBK / 8) * kBR];
#endif
    __shared__ __align__(16) float as[4][kBT];
    __shared__ __align__(4) uint8_t bs[kBR][4];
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

    const int lane = tid & 31, warp = tid >> 5, id16 = lane & 15, hi = lane >> 4;
    const int base_m = (warp >> 2) * 32 + hi * 8, warp_n = warp & 3;
    const int mts = min(2, (n_rows - (warp >> 2) * 32 + 15) >> 4);   // this warp's token tiles with rows in them
    const int nr0 = (SWIGLU ? warp_n * 16 : warp_n * 32) + id16, nr1 = nr0 + (SWIGLU ? 64 : 16);
    F8 acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) acc[mt][0] = acc[mt][1] = F8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#if defined(MX_R3)
    // A stage is 64 K: a lane's 16 codes of a token row, and 16 of a weight row (MXFP4: 8 bytes of a block, 16 codes). Its reads go out
    // to registers before the stage ahead of it is computed, and land, widened, once that is done.
    struct Stage {
        U4 a, b;
        uint32_t as, bs;
    };
    static_assert(kThreads == kBT * 4);
    const int lr = tid >> 2, lq = tid & 3;
    const auto read = [&](Stage& s, int h) {
        const int kt = h >> 1, half = h & 1;
        if (lr < n_rows) {
            const size_t src = GATHER ? tok_s[lr] : brow0 + lr;
            s.a = load16(a.a_codes + src * (size_t) a.w_cols + (size_t) h * 64 + (lq << 4));
            if (lq == 0) s.as = load_global<uint16_t>(a.a_scales + src * (size_t) (a.w_cols >> 5) + (size_t) h * 2);
        }
        const uint8_t* row = w_src + (size_t) b_row<SWIGLU>(rb, lr, a.half) * row_bytes;
        if constexpr (W4) {
            const uint8_t* src = row + (size_t) kt * kB4Row + (2 * half + (lq >> 1)) * kB4Block;
            typedef uint32_t U2 __attribute__((ext_vector_type(2), aligned(1)));
            const U2 x = load_global<U2>(src + 1 + 8 * (lq & 1));
            s.b[0] = x[0], s.b[1] = x[1];
            if ((lq & 1) == 0) s.bs = load_global<uint8_t>(src);
        } else {
            const uint8_t* src = row + (size_t) kt * kBlockBytes;
            s.b = load16(src + 4 + 64 * half + (lq << 4));
            if (lq == 0) s.bs = load_global<uint16_t>(src + 2 * half);
        }
    };
    const auto land = [&](const Stage& s) {
        if (lr < n_rows) {
            ac[r3_at(2 * lq, lr)] = r3_e4m3x8(s.a[0], s.a[1]);
            ac[r3_at(2 * lq + 1, lr)] = r3_e4m3x8(s.a[2], s.a[3]);
            if (lq == 0)
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) as[kb][lr] = ue8m0(s.as, kb) * (W4 ? 0x1p22f : 0x1p16f);
        }
        if constexpr (W4) {
            const int c = 4 * (lq >> 1) + (lq & 1);
            bc[r3_at(c, lr)] = r3_e2m1x8(s.b[0] << 4, s.b[1] << 4);
            bc[r3_at(c + 2, lr)] = r3_e2m1x8(s.b[0], s.b[1]);
            if ((lq & 1) == 0) bs[lr][lq >> 1] = (uint8_t) s.bs;
        } else {
            bc[r3_at(2 * lq, lr)] = r3_e4m3x8(s.b[0], s.b[1]);
            bc[r3_at(2 * lq + 1, lr)] = r3_e4m3x8(s.b[2], s.b[3]);
            if (lq == 0) *reinterpret_cast<uint16_t*>(bs[lr]) = (uint16_t) s.bs;
        }
    };
#else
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
#endif
    Stage next;
    read(next, 0);
#if defined(MX_R3)
    int at_a[4], at_b[4];   // A: row r in lane 2 r, or 2 r + 1 from row 8
#pragma unroll
    for (int k = 0; k < 4; ++k) at_a[k] = (warp >> 2) * 32 + (((lane >> 1) + 4 * k) & 15), at_b[k] = nr0 - id16 + ((id16 + 4 * k) & 15);
    for (int h = 0; h < 2 * nkt; ++h) {
        {
            land(next);
            __syncthreads();
            if (h + 1 < 2 * nkt) read(next, h + 1);
            const uint32_t v0 = *reinterpret_cast<const uint16_t*>(bs[nr0]), v1 = *reinterpret_cast<const uint16_t*>(bs[nr1]);
            const uint32_t sb0 = v0 & ~__vcmpeq4(v0, 0xffffffffu), sb1 = v1 & ~__vcmpeq4(v1, 0xffffffffu);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {   // the 32-K blocks, each summed on its own
                asm volatile("" ::: "memory");
                const int c = 4 * kb, ks = kb;
                const H16 b00 = r3_row(bc, at_b, c, 0), b01 = r3_row(bc, at_b, c + 2, 0), b10 = r3_row(bc, at_b, c, SWIGLU ? 64 : 16), b11 = r3_row(bc, at_b, c + 2, SWIGLU ? 64 : 16);
                const float f0 = ue8m0(sb0, ks), f1 = ue8m0(sb1, ks);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (mt >= mts) break;
                    const H16 a0 = r3_row(ac, at_a, c, mt * 16), a1 = r3_row(ac, at_a, c + 2, mt * 16);
                    const F8 fa = *reinterpret_cast<const F8L*>(&as[ks][base_m + mt * 16]);
                    const F8 zero{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const auto mul = [](H16 x, H16 y, F8 z) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, z); };
                    const F8 s0 = mul(a1, b01, mul(a0, b00, zero));
                    const F8 s1 = mul(a1, b11, mul(a0, b10, zero));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[mt][0][i] = fmaf(s0[i] * fa[i], f0, acc[mt][0][i]);
                        acc[mt][1][i] = fmaf(s1[i] * fa[i], f1, acc[mt][1][i]);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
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
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = base_m + mt * 16 + i;
            if (lr >= n_rows) continue;   // every lane of the row's group alike
            const int64_t row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
            float v0 = acc[mt][0][i], v1 = acc[mt][1][i];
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
// RDNA3's plain product: 16 waves take 128 tokens by 16 weight rows each. The weights stay in registers: a wave reads its own 16 rows
// straight from memory, a block of 32 K ahead, widens them once and multiplies every token tile by them. Only the tokens' rows go through
// shared memory, 64 K at a time in two buffers, so a stage costs one barrier. Both sides' block scales go into the FP16 values, powers
// of two that leave the codes exact; a weight row's are taken against its own first blocks', put back when the sums are done.
// Two blocks share a WGP (8 waves a SIMD hide the reads' waits), which takes at most 192 VGPRs: each epilogue is a kernel of its own, and
// addresses are 32-bit offsets from uniform bases.
enum class R3End { Store, Conv, Relu2 };
// ONE: one matrix for every row, which needs no search of the plan, and every tile of a last block is multiplied, used or not.
template <bool ONE, bool GATHER, bool W4, R3End END>
__global__ __launch_bounds__(512, 1) void gemm_r3_kernel(const GemmArgs a, const ConvOut cv) {
#if defined(MX_R3)
    constexpr int kN = 512, NW = kN / 32, kCols = NW * 16, kK = 64, kStride = kK + 8;   // 8 values of padding turn each row's banks against the row before
    __shared__ __align__(16) uint4 lds[END == R3End::Relu2 ? 2560 : 2 * kBT * kStride / 8];
    _Float16* const xs = reinterpret_cast<_Float16*>(lds);   // [2][kBT][kStride]
    int bx = blockIdx.x, y = blockIdx.y;
    if (a.panel > 0) {
        const int cols = gridDim.x, id = y * cols + bx, p0 = id / (a.panel * cols) * a.panel, wide = min(a.panel, (int) gridDim.y - p0);
        const int in = id - p0 * cols;
        bx = in / wide, y = p0 + in % wide;
    }
    int lo = 0, row0 = 0, cnt = a.rows, first = y * kBT;
    if constexpr (!ONE) {
        // What the tables hold is the same for every lane, which the compiler cannot tell: it would keep it all in VGPRs and the way
        // through the kernel, and with it a second copy of the sums, per lane. No loop here for the same reason.
        const auto same = [](int v) { return (int) __builtin_amdgcn_readfirstlane(v); };
        if (a.blk_at) {
            const int4 v = a.blk_at[y];
            lo = same(v.x), row0 = same(v.y), cnt = same(v.z), first = same(v.w);
        } else {
#pragma unroll
            for (int step = 512; step; step >>= 1)   // n <= 1024
                lo += lo + step < a.n && same(a.blk_off[min(lo + step, a.n)]) <= y ? step : 0;
            row0 = same(a.bounds[lo]), cnt = same(a.bounds[lo + 1]) - row0, first = (y - same(a.blk_off[lo])) * kBT;
        }
    }
    if (first >= cnt) return;
    const int n_rows = min(kBT, cnt - first), brow0 = row0 + first, nc = a.w_cols / kK;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, hi = lane >> 4;
    const auto fence = [] { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); };   // shared memory only

    const int q = tid & 3, row = brow0 + min(tid >> 2, n_rows - 1);
    const uint32_t src = GATHER ? a.ids[row] : row;
    const uint32_t code0 = src * (uint32_t) a.w_cols + q * 16, scale0 = src * (uint32_t) (a.w_cols >> 5) + (q >> 1);
    const int at = (tid >> 2) * kStride + q * 16;
    const int c0 = bx * kCols, col = c0 + wave * 16 + ln;
    constexpr int kRowBlock = W4 ? kB4Row : kBlockBytes;
    const uint8_t* wb = a.base + (size_t) lo * a.stride + a.w_off;
    if (a.blobs) {
        const uint64_t v = a.blobs[lo];
        wb = (const uint8_t*) ((uint64_t) __builtin_amdgcn_readfirstlane((uint32_t) (v >> 32)) << 32 | (uint32_t) __builtin_amdgcn_readfirstlane((uint32_t) v)) + a.w_off;
    }
    const uint32_t w0 = (uint32_t) min(col, a.w_rows - 1) * (uint32_t) (a.w_cols / kBK * kRowBlock);

    const auto half4 = [](uint4 v, uint32_t f) {   // 8 values times a scale's FP16 bits
        typedef _Float16 H8 __attribute__((ext_vector_type(8)));
        const _Float16 s = __builtin_bit_cast(_Float16, (uint16_t) f);
        return __builtin_bit_cast(uint4, __builtin_bit_cast(H8, v) * (H8{s, s, s, s, s, s, s, s}));
    };
    const auto pow2 = [](int e) { return (uint32_t) min(max(e, 0), 30) << 10; };   // FP16's exponent field

    U4 av;
    uint32_t sv;
    const auto load_a = [&](int c) {
        c = min(c, nc - 1);
        av = load16(a.a_codes + code0 + c * kK), sv = load_global<uint8_t>(a.a_scales + scale0 + c * 2);
    };
    const auto store_a = [&](int from) {   // a stage's rows from this row of shared memory on
        const uint32_t f = pow2((int) sv - 127 + 8 + 15);
        uint4* o = reinterpret_cast<uint4*>(xs + from * kStride + at);
        o[0] = half4(r3_e4m3x8(av[0], av[1]), f), o[1] = half4(r3_e4m3x8(av[2], av[3]), f);
    };
    struct WB { U4 q[W4 ? 1 : 2]; uint32_t e; };
    const auto load_w = [&](int b, WB& x) {   // a row's block of 32 K
        b = min(b, 2 * nc - 1);
        const uint8_t* s = wb + w0 + (W4 ? b * kB4Block : (b >> 2) * kBlockBytes);
        if constexpr (W4) x.q[0] = load16(s + 1), x.e = load_global<uint8_t>(s);
        else x.q[0] = load16(s + 4 + (b & 3) * 32), x.q[1] = load16(s + 20 + (b & 3) * 32), x.e = load_global<uint8_t>(s + (b & 3));
    };
    // The row's own exponent: its first 4 blocks' largest. A code of a block up to 2^11 larger (MXFP4: 2^8) or 2^10 (2^16) smaller is exact.
    constexpr int kUp = W4 ? 7 : 3;
    int bias = 0;
    const uint32_t first4 = W4 ? 0 : load_global<uint32_t>(wb + w0);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int e = W4 ? load_global<uint8_t>(wb + w0 + b * kB4Block) : first4 >> (8 * b) & 255;
        bias = max(bias, e == 255 ? 0 : e);
    }
    if (bias == 0) bias = 115;

    F8 acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = F8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    struct Frag { H16 v; };
    typedef _Float16 H16L __attribute__((ext_vector_type(16), aligned(16)));
    const auto block = [&](int from, int k, const WB& x, auto tiles) {
        constexpr int T = decltype(tiles)::value;
        struct P { uint4 a, b; };
        Frag b0, b1;
        if constexpr (W4) {
            // E2M1 has 8 magnitudes, and each times the block's power of two is an FP16 value whose low byte is 0: a byte table of the
            // high ones, 4 codes a look-up. Exact where the code 1 (0.5, exponent field f) is normal; below that the block is 0.
            const int f = min((int) x.e - bias + kUp + 15, 30) - 5;
            uint32_t t = (uint32_t) f << 2;
            t |= t << 8, t |= t << 16;
            const bool none = f < 1 || x.e == 255 || x.e == 0;
            const uint32_t lo4 = none ? 0u : (t & 0xffffff00u) + 0x06040000u, hi4 = none ? 0u : t + 0x0e0c0a08u;
            const auto four = [&](uint32_t mag, uint32_t sign) {   // the magnitudes in the bytes' low 3 bits, the signs in their top bit
                const uint32_t v = __builtin_amdgcn_perm(hi4, lo4, mag & 0x07070707u), y = (v & 0x7f7f7f7fu) | (sign & 0x80808080u);
                return make_uint2(__builtin_amdgcn_perm(y, y, 0x010c000cu), __builtin_amdgcn_perm(y, y, 0x030c020cu));
            };
            const U4 c = x.q[0];
            b0.v = __builtin_bit_cast(H16, (P{r3_cat(four(c[0], c[0] << 4), four(c[1], c[1] << 4)), r3_cat(four(c[2], c[2] << 4), four(c[3], c[3] << 4))}));
            b1.v = __builtin_bit_cast(H16, (P{r3_cat(four(c[0] >> 4, c[0]), four(c[1] >> 4, c[1])), r3_cat(four(c[2] >> 4, c[2]), four(c[3] >> 4, c[3]))}));
        } else {
            const uint32_t f = x.e == 255 || x.e == 0 ? 0u : pow2((int) x.e - bias + kUp + 15);
            b0.v = __builtin_bit_cast(H16, (P{half4(r3_e4m3x8(x.q[0][0], x.q[0][1]), f), half4(r3_e4m3x8(x.q[0][2], x.q[0][3]), f)}));
            b1.v = __builtin_bit_cast(H16, (P{half4(r3_e4m3x8(x.q[1][0], x.q[1][1]), f), half4(r3_e4m3x8(x.q[1][2], x.q[1][3]), f)}));
        }
#pragma unroll
        for (int m = 0; m < T; m += 2) {   // two token tiles at a time: one's reads and products hide the other's wait
            Frag a0[2], a1[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (m + u >= T) break;
                const _Float16* p = xs + (from + (m + u) * 16 + ln) * kStride + k;
                a0[u].v = *reinterpret_cast<const H16L*>(p), a1[u].v = *reinterpret_cast<const H16L*>(p + 16);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u)
                if (m + u < T) acc[m + u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0[u].v, b0.v, acc[m + u]);
#pragma unroll
            for (int u = 0; u < 2; ++u)
                if (m + u < T) acc[m + u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1[u].v, b1.v, acc[m + u]);
#pragma unroll   // the sums stay where they are: left alone the compiler writes them to new registers, 64 more
            for (int u = 0; u < 2; ++u)
                if (m + u < T) asm volatile("" : "+v"(acc[m + u]));
        }
    };
    const auto stages = [&](auto tiles) {
        WB wa, wc;
        load_w(0, wa), load_w(1, wc), load_a(0);
        store_a(0);
        fence();
        for (int c = 0; c < nc; ++c) {
            load_a(c + 1);
            block((c & 1) * kBT, 0, wa, tiles);
            load_w(2 * c + 2, wa);
            block((c & 1) * kBT, 32, wc, tiles);
            load_w(2 * c + 3, wc);
            store_a(((c + 1) & 1) * kBT);
            fence();
        }
    };
    // Up to 64 rows: most of the time is the weights' way here. The rows leave shared memory for kAhead stages at once and the sums leave
    // registers for as many of the weights', so that the card's memory always has the next ones to fetch.
    const auto ahead = [&](auto tiles, auto depth) {
        constexpr int kAhead = decltype(depth)::value, kFew = kBT / kAhead;
        WB w[kAhead][2];
        U4 in[kAhead];
        uint32_t ins[kAhead];
        const auto rows_of = [&](int c) {
#pragma unroll
            for (int u = 0; u < kAhead; ++u) load_a(c + u), in[u] = av, ins[u] = sv;
        };
        const auto put = [&](int half) {
            if (tid < 4 * kFew)
#pragma unroll
                for (int u = 0; u < kAhead; ++u) av = in[u], sv = ins[u], store_a(half * kBT + u * kFew);
            fence();
        };
        rows_of(0);
#pragma unroll
        for (int u = 0; u < kAhead; ++u) load_w(2 * u, w[u][0]), load_w(2 * u + 1, w[u][1]);
        put(0);
        int half = 0;
#pragma unroll 1
        for (int c = 0; c < nc; c += kAhead) {
            const bool more = c + kAhead < nc;
            if (more) rows_of(c + kAhead);   // first, so that they wait for none of the weights
#pragma unroll
            for (int u = 0; u < kAhead; ++u) {
                const int from = half * kBT + u * kFew;
                block(from, 0, w[u][0], tiles);
                block(from, 32, w[u][1], tiles);
                if (more) load_w(2 * (c + kAhead + u), w[u][0]), load_w(2 * (c + kAhead + u) + 1, w[u][1]);
            }
            half ^= 1;
            if (more) put(half);
            else fence();   // what comes next writes over the rows
        }
    };
    // a loop of its own for each size of a last block
    const bool deep = !ONE && nc % 4 == 0;
    using D2 = std::integral_constant<int, 2>;
    using D4 = std::integral_constant<int, 4>;
    if (n_rows > 96) stages(std::integral_constant<int, 8>{});
    else if (n_rows > 64) stages(std::integral_constant<int, 6>{});
    else if (!deep) {
        if (n_rows > 32) stages(std::integral_constant<int, 4>{});
        else stages(std::integral_constant<int, 2>{});
    } else if (n_rows > 48) ahead(std::integral_constant<int, 4>{}, D2{});
    else if (n_rows > 32) ahead(std::integral_constant<int, 3>{}, D2{});
    else if (n_rows > 16) ahead(std::integral_constant<int, 2>{}, D4{});
    else ahead(std::integral_constant<int, 1>{}, D4{});
    const float back = __uint_as_float((uint32_t) max(1, bias + (W4 ? 4 : 8) - kUp) << 23);
    const auto across = [](float v, auto o) {   // the lane o away in the row's 16
        return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | decltype(o)::value, 0xf, 0xf, false));
    };
    const auto out_row = [&](int r) { return a.dst_ids ? (int64_t) a.dst_ids[brow0 + r] : (int64_t) (brow0 + r); };
    float* const sq = reinterpret_cast<float*>(lds);
    if constexpr (END == R3End::Conv) {
        // Column col's rows 2 q + hi are this lane's, the ones between its partner's in the other half. From the last row up, so that
        // a row's result takes its input's place once no row needs that. sq: a row's sum of squares by wave, then its 128s' scales.
        const float4 cw = *reinterpret_cast<const float4*>(cv.w + 4 * (size_t) col);
        float* const raw = a.dst + (size_t) brow0 * a.ld_dst + col;
        const bool norm = c0 + (wave >> 3) * 128 < cv.norm_cols;
        const auto other = [](float v) {
            return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
        };
#pragma unroll
        for (int m = 7; m >= 0; --m) {
            if (m * 16 >= n_rows) continue;
#pragma unroll
            for (int i = 7; i >= 0; --i) {
                const int p = 8 * m + i, r = 2 * p + hi, q1 = max(p - 1, 0), q2 = max(p - 2, 0);
                const float x0 = acc[m][i] * back, b1 = acc[q1 >> 3][q1 & 7] * back, b2 = acc[q2 >> 3][q2 & 7] * back;
                const float p0 = other(x0), p1 = other(b1), p2 = other(b2);
                if (r < n_rows && (r < 3 || r >= n_rows - 3)) raw[(size_t) r * a.ld_dst] = x0;
                const float y = fmaf(x0, cw.w, fmaf(hi ? p0 : p1, cw.z, fmaf(b1, cw.y, (hi ? p1 : p2) * cw.x)));
                float v = y * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-1.44269504f * y));
                acc[m][i] = v;
                if (norm) {
                    v *= v;
                    v += across(v, std::integral_constant<int, 8>{}), v += across(v, std::integral_constant<int, 4>{});
                    v += across(v, std::integral_constant<int, 2>{}), v += across(v, std::integral_constant<int, 1>{});
                    if (ln == 0) sq[r * NW + wave] = v;
                }
            }
        }
        float* const scale = sq + 32 * kCols;
        if (c0 < cv.norm_cols) {
            fence();
            if (tid < 2 * kBT) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) s += sq[(tid >> 1) * NW + (tid & 1) * 8 + k];
                scale[tid] = 1.0f / sqrtf(s + 1e-6f);
            }
        }
        // Out by way of shared memory, 32 rows at a time, so that a wave writes whole lines: 16 columns a wave are half of one.
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h * 32 >= n_rows) break;
            fence();
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = m * 16 + 2 * i + hi;
                    const float v = acc[2 * h + m][i];
                    sq[r * kCols + wave * 16 + ln] = norm ? v * scale[2 * (32 * h + r) + (wave >> 3)] : v;
                }
            fence();
#pragma unroll
            for (int k = 0; k < 32 * kCols / 4 / kN; ++k) {
                const int f = tid + k * kN, r = f / (kCols / 4), c = f % (kCols / 4) * 4, t = 32 * h + r;
                if (t >= 3 && t < n_rows) *reinterpret_cast<float4*>(cv.out + (size_t) (brow0 + t) * cv.cols + c0 + c) = *reinterpret_cast<const float4*>(&sq[r * kCols + c]);
            }
        }
    } else if constexpr (END == R3End::Relu2) {   // a row's 32 columns, two waves', are one MXFP8 block
        const float cap = a.relu2_cap, icap = 1.0f / cap;
        const auto tanh_pos = [](float x) {   // x >= 0: a rational function, within a few FP32 steps of tanhf
            x = fminf(x, 7.90533f);
            const float q = x * x;
            float n = fmaf(q, -2.76076847742355e-16f, 2.00018790482477e-13f);
            n = fmaf(n, q, -8.60467152213735e-11f), n = fmaf(n, q, 5.12229709037114e-08f), n = fmaf(n, q, 1.48572235717979e-05f);
            n = fmaf(n, q, 6.37261928875436e-04f), n = fmaf(n, q, 4.89352455891786e-03f);
            float d = fmaf(q, 1.19825839466702e-06f, 1.18534705686654e-04f);
            d = fmaf(d, q, 2.26843463243900e-03f), d = fmaf(d, q, 4.89352518554385e-03f);
            return x * n * __builtin_amdgcn_rcpf(d);
        };
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m * 16 >= n_rows) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = cap * tanh_pos(fmaxf(acc[m][i] * back, 0.0f) * icap);
                v *= v;
                acc[m][i] = v;
                v = fmaxf(v, across(v, std::integral_constant<int, 8>{})), v = fmaxf(v, across(v, std::integral_constant<int, 4>{}));
                v = fmaxf(v, across(v, std::integral_constant<int, 2>{})), v = fmaxf(v, across(v, std::integral_constant<int, 1>{}));
                if (ln == 0) sq[(m * 16 + 2 * i + hi) * NW + wave] = v;
            }
        }
        fence();
        // The codes cross shared memory to leave as 16 bytes of a row a lane: written from here they would go out a byte a lane. A lane
        // has one column and every other row of a tile: 4 such rows' codes make its word, 4 columns' words turn into 4 rows' words.
        uint32_t* cw = reinterpret_cast<uint32_t*>(sq + kBT * NW);   // [32 row groups][column]
        static_assert((kBT * NW + 32 * kCols) * 4 <= 2560 * 16);
        const auto group = [](int m, int q, int h) { return (m * 4 + q * 2 + h) * kCols; };
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m * 16 >= n_rows) break;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t word = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = m * 16 + 2 * (4 * q + i) + hi;
                    const float amax = fmaxf(sq[r * NW + wave], sq[r * NW + (wave ^ 1)]);
                    // the smallest power of two that holds the block's largest value in 448, then E4M3 to even, subnormals too
                    const int sb = max((int) ((__float_as_uint(amax) + 0x1FFFFFu) >> 23) - 8, 0);
                    const uint32_t u = __float_as_uint(acc[m][4 * q + i] * __uint_as_float((uint32_t) (134 - sb) << 23));
                    word |= ((u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20) << (8 * i);
                    if (ln == 0 && !(wave & 1) && r < n_rows && col < a.w_rows) a.mx_scales[out_row(r) * (int64_t) (a.w_rows >> 5) + (col >> 5)] = (uint8_t) sb;
                }
                cw[group(m, q, hi) + wave * 16 + ln] = word;
            }
        }
        fence();
        const int c16 = (tid & (kCols / 16 - 1)) * 16, g0 = tid / (kCols / 16);   // kN lanes: 32 row groups by kCols / 16 pieces, each once
        static_assert(kN == 32 * (kCols / 16));
        const int gm = g0 >> 2, gq = (g0 >> 1) & 1, gh = g0 & 1;
        if (gm * 16 < n_rows && c0 + c16 < a.w_rows) {
            uint4 out[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 x = *reinterpret_cast<const uint4*>(&cw[group(gm, gq, gh) + c16 + 4 * c]);   // 4 columns, a word of 4 rows each
                const uint32_t l0 = __builtin_amdgcn_perm(x.y, x.x, 0x05010400u), l1 = __builtin_amdgcn_perm(x.w, x.z, 0x05010400u);
                const uint32_t h0 = __builtin_amdgcn_perm(x.y, x.x, 0x07030602u), h1 = __builtin_amdgcn_perm(x.w, x.z, 0x07030602u);
                reinterpret_cast<uint32_t*>(&out[0])[c] = __builtin_amdgcn_perm(l1, l0, 0x05040100u);
                reinterpret_cast<uint32_t*>(&out[1])[c] = __builtin_amdgcn_perm(l1, l0, 0x07060302u);
                reinterpret_cast<uint32_t*>(&out[2])[c] = __builtin_amdgcn_perm(h1, h0, 0x05040100u);
                reinterpret_cast<uint32_t*>(&out[3])[c] = __builtin_amdgcn_perm(h1, h0, 0x07060302u);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = gm * 16 + 2 * (4 * gq + i) + gh;
                if (r < n_rows) *reinterpret_cast<uint4*>(a.mx_codes + out_row(r) * a.w_rows + c0 + c16) = out[i];
            }
        }
    } else {
        if (col >= a.w_rows) return;
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = m * 16 + 2 * i + hi;
                if (r >= n_rows) continue;
                const int64_t o = out_row(r) * a.ld_dst + col;
                const float v = acc[m][i] * back;
                if (a.dst_f16) *reinterpret_cast<_Float16*>(a.dst_f16 + o) = (_Float16) v;
                else a.dst[o] = v;
            }
    }
#else
    (void) a, (void) cv;
    ::volta::unported(__FILE__, __LINE__);
#endif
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

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream, void* blk_at, int64_t blocks) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: plan_blocks n=%d", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (hipStream_t) stream>>>(bounds, n, blk_off);
    if (blk_at) block_table_kernel<<<(unsigned) ((blocks + 255) / 256), 256, 0, (hipStream_t) stream>>>(bounds, blk_off, n, (int) blocks, (int4*) blk_at);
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

bool conv_fits(int64_t w_rows, const ConvOut& c) {
#if defined(BASALT_ROCM)
    return ::volta::is_gfx11() && w_rows % 128 == 0 && c.cols % 256 == 0 && c.norm_cols % 128 == 0 && c.cols <= w_rows;
#else
    (void) w_rows, (void) c;
    return false;
#endif
}

void run(const Product& p, void* stream, const ConvOut* conv) {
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
    a.blk_at = (const int4*) p.blk_at;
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
    if (conv && (p.swiglu || !conv_fits(p.w_rows, *conv))) {
        basalt::log::error("basalt", "prefill mxfp8: no fused convolution for this product");
        std::exit(1);
    }
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    hipStream_t s = (hipStream_t) stream;
#if defined(BASALT_ROCM)
    if (::volta::is_gfx11() && !p.swiglu) {
        const ConvOut cv = conv ? *conv : ConvOut{};
        a.w_rows = (int) p.w_rows, a.rows = (int) p.act_rows;
        const dim3 g((unsigned) ((p.w_rows + 255) / 256), (unsigned) p.blocks);
        if (p.n == 1 && !p.ids && !p.w_mxfp4) {
            a.panel = 16;
            if (conv) {   // the columns past the convolution's are only stored
                const unsigned cols = (unsigned) (cv.cols / 256);
                gemm_r3_kernel<true, false, false, R3End::Conv><<<dim3(cols, g.y), 512, 0, s>>>(a, cv);
                if (cv.cols < p.w_rows) {
                    a.w_off += (size_t) cv.cols * (size_t) (a.w_cols / kBK * kBlockBytes), a.w_rows -= cv.cols, a.dst += cv.cols;
                    gemm_r3_kernel<true, false, false, R3End::Store><<<dim3(g.x - cols, g.y), 512, 0, s>>>(a, cv);
                }
            } else if (a.mx_codes) gemm_r3_kernel<true, false, false, R3End::Relu2><<<g, 512, 0, s>>>(a, cv);
            else gemm_r3_kernel<true, false, false, R3End::Store><<<g, 512, 0, s>>>(a, cv);
            ck("run");
            return;
        }
        const auto go = [&](auto gather, auto w4) {
            constexpr bool G = decltype(gather)::value, W4 = decltype(w4)::value;
            if (a.mx_codes) gemm_r3_kernel<false, G, W4, R3End::Relu2><<<g, 512, 0, s>>>(a, cv);
            else gemm_r3_kernel<false, G, W4, R3End::Store><<<g, 512, 0, s>>>(a, cv);
        };
        if (p.w_mxfp4) p.ids ? go(std::true_type{}, std::true_type{}) : go(std::false_type{}, std::true_type{});
        else p.ids ? go(std::true_type{}, std::false_type{}) : go(std::false_type{}, std::false_type{});
        ck("run");
        return;
    }
#endif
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
