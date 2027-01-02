#include "hip/hip_runtime.h"
// src/kernels/cuda/head_bound.cu - see include/basalt/kernels/head_bound.hpp.
#include "basalt/kernels/head_bound.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "gfx12_decode.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
#if defined(BASALT_ROCM)
namespace {

constexpr int kTile = 32;             // rows a block scores
constexpr double kRounding = 4e-5;    // of both sums, relative to |w| |x|
constexpr float kMargin = 1e-4f;      // of the bound's own arithmetic

// The copy: codes [n][n_in / 2] (word i of a 16-value half: values 4 i .. + 3 of its first 8 in the low nibbles, of its last 8 in
// the high ones, each + 8), a byte's scale per 32 values, a bound a row.
struct Copy {
    const uint8_t* q;
    const uint8_t* d;
    const float* c;
};
size_t codes_bytes(int n_in, int64_t n) { return (size_t) n * (n_in / 2); }
size_t scales_bytes(int n_in, int64_t n) { return (size_t) n * (n_in / 32); }
Copy copy_of(const void* p, int n_in, int64_t n) {
    const auto* b = (const uint8_t*) p;
    return {b, b + codes_bytes(n_in, n), (const float*) (b + codes_bytes(n_in, n) + scales_bytes(n_in, n))};
}

// A scale's byte: 0, or a float's 5 low exponent bits and 3 high mantissa bits, from 2^-25 up.
constexpr uint32_t kScaleBase = (uint32_t) (127 - 25) << 3;
__device__ __forceinline__ float scale_of(uint32_t b) { return b ? __uint_as_float((b + kScaleBase) << 20) : 0.0f; }
__device__ __forceinline__ uint8_t scale_byte(float s) {   // the smallest that is no less than s
    if (!(s > 0)) return 0;
    const int b = (int) ((__float_as_uint(s) + 0xFFFFFu) >> 20) - (int) kScaleBase;
    return (uint8_t) min(max(b, 1), 255);
}

struct Found {
    int top[kBoundCols][16];          // the copy's best row, 16 times
    float top_y[kBoundCols][16];
    float norm[kBoundCols];           // |x|, rounded up
    int one[kBoundCols];              // 1: top's count
    int count[kBoundCols];
    int list[kBoundCols][kBoundCap];
    float y[kBoundCols][kBoundCap];
};

__global__ void __launch_bounds__(32) head_bound_pack_kernel(const uint8_t* __restrict__ w, int n_in, uint8_t* __restrict__ q,
                                                             uint8_t* __restrict__ d, float* __restrict__ c) {
    const size_t row = (size_t) blockIdx.y * gridDim.x + blockIdx.x;
    const int groups = n_in / 32;
    double e2 = 0, n8 = 0, n4 = 0;
    for (int g = threadIdx.x; g < groups; g += 32) {
        const uint8_t* blk = w + (row * (n_in / 128) + (g >> 2)) * 132;
        const float s = g12_scale(blk[g & 3]);
        float v[32], mx = 0;
        for (int i = 0; i < 8; ++i) g12_e4m3x4(*reinterpret_cast<const uint32_t*>(blk + 4 + 32 * (g & 3) + 4 * i), v + 4 * i);
        for (int i = 0; i < 32; ++i) v[i] *= s, mx = fmaxf(mx, fabsf(v[i]));
        const uint8_t dh = scale_byte(mx / 7.5f);
        const float ds = scale_of(dh);
        int code[32];
        for (int i = 0; i < 32; ++i) {
            code[i] = ds > 0 ? min(7, max(-8, (int) rintf(v[i] / ds))) : 0;
            const double a = v[i], b = (double) ds * code[i];
            e2 += (a - b) * (a - b), n8 += a * a, n4 += b * b;
        }
        uint8_t* o = q + row * (n_in / 2) + 16 * g;
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i < 8; ++i) o[8 * h + i] = (uint8_t) ((code[16 * h + i] + 8) | (code[16 * h + 8 + i] + 8) << 4);
        d[row * groups + g] = dh;
    }
    for (int m = 16; m; m >>= 1) {
        e2 += __shfl_xor_sync(0xffffffffffffffffULL, e2, m);
        n8 += __shfl_xor_sync(0xffffffffffffffffULL, n8, m);
        n4 += __shfl_xor_sync(0xffffffffffffffffULL, n4, m);
    }
    if (threadIdx.x == 0) c[row] = (float) ((sqrt(e2) + kRounding * (sqrt(n8) + sqrt(n4))) * 1.0001);
}

__device__ __forceinline__ uint32_t sum4(uint32_t x) {   // the sum of 4 signed bytes
    return (uint32_t) g12_dot4(0x01010101u, x, 0);
}

// A wave takes 4 rows, lane l the 16-value half l of every 512 values; `best`: a block's largest score and its row.
// STEPS of those: all are asked for before the first is used, since the time is the memory's.
template <int NC, int STEPS>
__global__ void __launch_bounds__(256) head_bound_score_kernel(Copy m, const uint32_t* __restrict__ X, int n_in, int n,
                                                               float* __restrict__ Y, float2* __restrict__ best) {
    __shared__ float2 sh[8][NC];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row0 = (int) blockIdx.x * kTile + 4 * wave, groups = n_in / 32;
    float acc[4][NC];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    uint2 ws[STEPS][4];
    uint8_t scs[STEPS][4];
#pragma unroll
    for (int t = 0; t < STEPS; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int off = lane + 32 * t;
            ws[t][r] = *reinterpret_cast<const uint2*>(m.q + (size_t) (row0 + r) * (n_in / 2) + 8 * off);
            scs[t][r] = m.d[(size_t) (row0 + r) * groups + (off >> 1)];
        }
#pragma unroll
    for (int t = 0; t < STEPS; ++t) {
        asm volatile("" ::: "memory");   // a step's columns are read in their step: all of them at once do not fit the registers
        const int off = lane + 32 * t;
        const uint2 (&w)[4] = ws[t];
        const uint8_t (&sc)[4] = scs[t];
        G12U4 x[NC];
        float d[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint32_t* p = X + (size_t) c * groups * 9 + 9 * (off >> 1);
            x[c] = g12_load16(p + 1 + 4 * (off & 1));
            d[c] = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
        }
        int o[NC];   // the codes' 8 too many
#pragma unroll
        for (int c = 0; c < NC; ++c) o[c] = -8 * (int) (sum4(x[c][0]) + sum4(x[c][1]) + sum4(x[c][2]) + sum4(x[c][3]));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t v[4] = {w[r].x & 0x0F0F0F0Fu, w[r].y & 0x0F0F0F0Fu, w[r].x >> 4 & 0x0F0F0F0Fu, w[r].y >> 4 & 0x0F0F0F0Fu};
            const float ds = scale_of(sc[r]);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int y = o[c];
#pragma unroll
                for (int i = 0; i < 4; ++i) y = g12_dot4(v[i], x[c][i], y);
                acc[r][c] = fmaf(ds * d[c], (float) y, acc[r][c]);
                asm volatile("" : "+v"(acc[r][c]));   // one sum after another: the compiler would spread them over more registers
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float2 b = {-INFINITY, 0.0f};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float v = g12_sum32(acc[r][c]);
            if (lane == 0) Y[(size_t) c * n + row0 + r] = v;
            if (v > b.x) b = {v, __int_as_float(row0 + r)};
        }
        if (lane == 0) sh[wave][c] = b;
    }
    __syncthreads();
    const int c = threadIdx.x;
    if (c >= NC) return;
    float2 b = sh[0][c];
    for (int i = 1; i < 8; ++i)
        if (sh[i][c].x > b.x) b = sh[i][c];
    best[(size_t) c * gridDim.x + blockIdx.x] = b;
}

// The larger value, on a tie the lower row.
struct Best {
    float v = -INFINITY;
    int i = INT32_MAX;
    __device__ __forceinline__ void take(float w, int j) {
        if (w > v || (w == v && j < i)) v = w, i = j;
    }
};
__device__ __forceinline__ Best block_best(Best b, Best* sh) {   // 256 threads; thread 0 gets it
    for (int m = 16; m; m >>= 1) b.take(__shfl_xor_sync(0xffffffffffffffffULL, b.v, m), __shfl_xor_sync(0xffffffffffffffffULL, b.i, m));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = b;
    __syncthreads();
    if (threadIdx.x == 0)
        for (int w = 1; w < 8; ++w) b.take(sh[w].v, sh[w].i);
    return b;
}

__global__ void __launch_bounds__(256) head_bound_peak_kernel(const float2* __restrict__ best, int tiles, const uint32_t* __restrict__ X,
                                                              int n_in, Found* __restrict__ f) {
    __shared__ float nr[8];
    __shared__ unsigned char raw[8 * sizeof(Best)];
    const int c = blockIdx.x, groups = n_in / 32;
    float s = 0.0f;
    for (int g = threadIdx.x; g < groups; g += 256) {
        const uint32_t* p = X + (size_t) c * groups * 9 + 9 * g;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
        int t = 0;
        for (int i = 1; i <= 8; ++i) t = g12_dot4(p[i], p[i], t);
        s = fmaf(d * d, (float) t, s);
    }
    s = g12_sum32(s);
    if ((threadIdx.x & 31) == 0) nr[threadIdx.x >> 5] = s;
    Best b;
    for (int i = threadIdx.x; i < tiles; i += 256) {
        const float2 v = best[(size_t) c * tiles + i];
        b.take(v.x, __float_as_int(v.y));
    }
    b = block_best(b, reinterpret_cast<Best*>(raw));
    if (threadIdx.x != 0) return;
    for (int w = 1; w < 8; ++w) s += nr[w];
    f->norm[c] = sqrtf(s) * 1.0001f;
    for (int i = 0; i < 16; ++i) f->top[c][i] = b.i == INT32_MAX ? 0 : b.i;
    f->one[c] = 1, f->count[c] = 0;
}

__global__ void __launch_bounds__(256) head_bound_select_kernel(const float* __restrict__ Y, const float* __restrict__ bound, int n,
                                                                Found* __restrict__ f) {
    const int c = blockIdx.y;
    const float nx = f->norm[c], at = f->top_y[c][0];
    for (int i = (int) blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float a = Y[(size_t) c * n + i];
        if (a + bound[i] * nx + kMargin * (1.0f + fabsf(a)) < at) continue;   // a NaN stays
        const int k = atomicAdd(&f->count[c], 1);
        if (k < kBoundCap) f->list[c][k] = i;
    }
}

__global__ void __launch_bounds__(256) head_bound_pick_kernel(const Found* __restrict__ f, int32_t* __restrict__ pick) {
    __shared__ unsigned char raw[8 * sizeof(Best)];
    const int c = blockIdx.x, n = f->count[c];
    Best b;
    if (n <= kBoundCap)
        for (int i = threadIdx.x; i < n; i += 256) b.take(f->y[c][i], f->list[c][i]);
    b = block_best(b, reinterpret_cast<Best*>(raw));
    if (threadIdx.x == 0) pick[c] = b.i == INT32_MAX ? -1 : b.i;
}

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e == hipSuccess) return;
    basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(e));
    std::exit(1);
}

}  // namespace

bool head_bound_supported(int n_in, int64_t n_rows) { return (n_in == 3072 || n_in == 4096) && n_rows % kTile == 0; }

size_t head_bound_bytes(int n_in, int64_t n) { return codes_bytes(n_in, n) + scales_bytes(n_in, n) + (size_t) n * 4; }

size_t head_bound_scratch_bytes(int64_t n_rows) { return sizeof(Found) + (size_t) (n_rows / kTile) * kBoundCols * sizeof(float2); }

void head_bound_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* copy, void* stream) {
    const Copy m = copy_of(copy, n_in, n_rows);
    head_bound_pack_kernel<<<dim3(kTile, (unsigned) (n_rows / kTile)), 32, 0, (hipStream_t) stream>>>(
        (const uint8_t*) head_mxfp8, n_in, (uint8_t*) m.q, (uint8_t*) m.d, (float*) m.c);
    check("head_bound_pack");
}

void head_bound_top1(const void* copy, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows, int ncols,
                     float* scores, void* scratch, int32_t* pick, void* stream) {
    const Copy m = copy_of(copy, n_in, n_rows);
    const hipStream_t s = (hipStream_t) stream;
    const int n = (int) n_rows, tiles = n / kTile;
    Found* f = (Found*) scratch;
    float2* best = (float2*) (f + 1);
    const auto* x = (const uint32_t*) x_q8_1;
    const auto go = [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        if (n_in == 3072) head_bound_score_kernel<NC, 6><<<(unsigned) tiles, 256, 0, s>>>(m, x, n_in, n, scores, best);
        else head_bound_score_kernel<NC, 8><<<(unsigned) tiles, 256, 0, s>>>(m, x, n_in, n, scores, best);
    };
    if (ncols == 1) go(std::integral_constant<int, 1>{});
    else if (ncols == 2) go(std::integral_constant<int, 2>{});
    else if (ncols == 3) go(std::integral_constant<int, 3>{});
    else if (ncols == 4) go(std::integral_constant<int, 4>{});
    else if (ncols == 5) go(std::integral_constant<int, 5>{});
    else if (ncols == 6) go(std::integral_constant<int, 6>{});
    else if (ncols == 7) go(std::integral_constant<int, 7>{});
    else go(std::integral_constant<int, 8>{});
    head_bound_peak_kernel<<<(unsigned) ncols, 256, 0, s>>>(best, tiles, x, n_in, f);
    native_mxfp8_mmvq_rows(head_mxfp8, x, n_in, f->top[0], f->one, 16, ncols, f->top_y[0], s);
    head_bound_select_kernel<<<dim3((unsigned) ((n + 1023) / 1024), (unsigned) ncols), 256, 0, s>>>(scores, m.c, n, f);
    native_mxfp8_mmvq_rows(head_mxfp8, x, n_in, f->list[0], f->count, kBoundCap, ncols, f->y[0], s);
    head_bound_pick_kernel<<<(unsigned) ncols, 256, 0, s>>>(f, pick);
    check("head_bound_top1");
}
#endif

}  // namespace basalt::kernels
