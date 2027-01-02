#include "hip/hip_runtime.h"
// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (basalt/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta

#include "basalt/kernels/pdl.hpp"
#if !defined(BASALT_ROCM)
#include <cuda_pipeline.h>
#endif
#include "q8_1_put.cuh"
#include "wmma.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const hipError_t e = hipGetLastError(); e != hipSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + hipGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffffffffffULL, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// The table may sit in host memory (a read there is one round trip over the bus), so a thread issues all its row's loads
// before its first store, kUnroll values at a time.
__global__ void __launch_bounds__(kThreads) embed_streams_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                                  int width, int copies, float* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    float* o = out + (size_t) r * copies * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width) {
                const float v = __uint_as_float((uint32_t) b[u] << 16);
                for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads) replicate_kernel(const float* __restrict__ x, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = x[(size_t) r * width + i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) o[(size_t) s * width + i] = v;
    }
}

__global__ void relu2_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n, float cap) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
        y[i] = v * v;
    }
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = a[i] + b[i];
}

__global__ void bf16_lo_kernel(const float* __restrict__ x, uint16_t* __restrict__ hl, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float hi = __uint_as_float((uint32_t) hl[i] << 16);
        hl[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i] - hi));
    }
}

constexpr int kMaxSlots = 16;   // latent_combine's slots a row at most

__global__ void __launch_bounds__(kThreads) latent_combine_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                   int k, int width, const float* __restrict__ norm,
                                                                   float eps, float* __restrict__ out) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    // the slots' loads unrolled (k <= kMaxSlots), so they are in flight together; the sum keeps its slot order
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) o[i] = o[i] * inv * norm[i];
}

__global__ void __launch_bounds__(kThreads) mtp_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                                                               const float* __restrict__ we, const float* __restrict__ wh,
                                                               float eps, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    const float* er = e + (size_t) r * width;
    const float* hr = h + (size_t) r * width;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        se += er[i] * er[i];
        sh += hr[i] * hr[i];
    }
    const float ie = 1.0f / sqrtf(block_sum(se) / (float) width + eps);
    const float ih = 1.0f / sqrtf(block_sum(sh) / (float) width + eps);
    float* o = out + (size_t) r * 2 * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        o[i] = er[i] * ie * we[i];
        o[width + i] = hr[i] * ih * wh[i];
    }
}

// ---- the DeltaProduct

__global__ void gdp_conv_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                const float* __restrict__ state, int rows, int cols, int taps, float* __restrict__ out,
                                float* __restrict__ in_copy) {
    bk::pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int t = r - (taps - 1) + j;   // the input j taps back
        const float x = t >= 0 ? proj[(size_t) t * ld + c] : state[(size_t) (taps - 1 + t) * cols + c];
        acc += w[(size_t) c * taps + j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    out[(size_t) r * cols + c] = acc / (1.0f + expf(-acc));
}

// Thread per (channel, layer): the layer's last taps - 1 inputs after `rows` more rows (before the call: the state's).
__global__ void gdp_conv_commit_kernel(const float* __restrict__ in, int64_t ld, int64_t in_stride, float* __restrict__ state,
                                       int64_t state_stride, int rows, int cols, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float* src = in + (size_t) blockIdx.y * in_stride;
    float* st = state + (size_t) blockIdx.y * state_stride;
    float keep[8];
    const int n = taps - 1;
    for (int i = 0; i < n; ++i) {   // the inputs at rows - n + i (before the call: the state's)
        const int t = rows - n + i;
        keep[i] = t >= 0 ? src[(size_t) t * ld + c] : st[(size_t) (n + t) * cols + c];
    }
    for (int i = 0; i < n; ++i) st[(size_t) i * cols + c] = keep[i];
}

// A row's DeltaProduct inputs made ready for the scan, in place: each head's q and each step's k L2-normed (a warp a
// vector, 4 values a lane, the reduction order the scan's own norms had), the decay input to the decay and the step
// inputs to their betas.
constexpr int kPrepThreads = 256;
__global__ void __launch_bounds__(kPrepThreads) gdp_prep_kernel(float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab,
                                                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                int heads, int n) {
    bk::pdl_wait();
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qc = heads * kGdpK, kc = heads * n * kGdpK, cols = qc + kc + heads * n * kGdpV;
    float* cr = conv + (size_t) r * cols;
    for (int vec = warp; vec < heads * (1 + n); vec += kPrepThreads / 32) {   // q of each head, then k of each (head, step)
        float* x = cr + (size_t) vec * kGdpK;
        float v[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            ss += v[i] * v[i];
        }
        const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane + 32 * i] = v[i] * inv;
    }
    float* abr = ab + (size_t) r * ld_ab;
    for (int i = threadIdx.x; i < heads * (1 + n); i += kPrepThreads) {
        const float x = abr[i];
        abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
    }
}

// gdp_conv and gdp_prep of a window's rows in one launch: a block a 128-column vector of a row (its channels' convolution;
// a q or k vector then L2-normed by warp 0 in gdp_prep's lane order, so the bits are the two calls'), the row's last
// block its decay and betas.
// Row r of a window (proj, state, out, in_copy and ab its own; the raw decay inputs and betas at ab_in, prepared into
// ab): the block's vector `vec`.
constexpr int kMaxTaps = 9;   // gdp_conv's taps at most

// The block's channel's taps (vector `vec`, thread t its column): weights, read before pdl_wait.
__device__ __forceinline__ void conv_taps(const float* __restrict__ w, int cols, int taps, int vec, float (&wt)[kMaxTaps]) {
    const int c = vec * kGdpK + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j) wt[j] = j < taps && c < cols ? w[(size_t) c * taps + j] : 0.f;
}

__device__ __forceinline__ void conv_prep_row(const float* __restrict__ proj, int64_t ld, const float (&wt)[kMaxTaps],
                                              const float* __restrict__ state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int vec, float* v) {
    const int t = threadIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {   // the decay and the betas
        const float* abi = ab_in + (size_t) r * ld_ab;
        float* abr = ab + (size_t) r * ld_ab;
        for (int i = t; i < heads * (1 + n); i += kGdpK) {
            const float x = abi[i];
            abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int tt = r - (taps - 1) + j;
        const float x = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (taps - 1 + tt) * cols + c];
        acc += wt[j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    float y = acc / (1.0f + expf(-acc));
    if (vec < heads * (1 + n)) {   // q of each head, then k of each (head, step): L2-normed
        v[t] = y;
        __syncthreads();
        if (t < 32) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
            ss = warp_sum(ss);
            if (t == 0) v[0] = 1.0f / sqrtf(ss + 1e-6f);   // after every lane has read v
        }
        __syncthreads();
        y = y * v[0];
    }
    out[(size_t) r * cols + c] = y;
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                              const float* __restrict__ w, const float* __restrict__ state,
                                                              int cols, int taps, float* __restrict__ out,
                                                              float* __restrict__ in_copy, float* __restrict__ ab,
                                                              int64_t ld_ab, const float* __restrict__ a_log,
                                                              const float* __restrict__ dt_bias, int heads, int n) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    conv_prep_row(proj, ld, wt, state, cols, taps, out, in_copy, ab, ab, ld_ab, a_log, dt_bias, heads, n, blockIdx.y, blockIdx.x, v);
}

// gdp_conv_prep for a prompt chunk: a block a 128-column vector of kConvRows consecutive rows, the convolution's taps
// sliding in registers (a window's row loads taps - 1 inputs the row before loaded too), the same sums and norms as
// conv_prep_row's (the bits of gdp_conv_prep_kernel).
constexpr int kConvRows = 8;
constexpr int kConvRowsFrom = 256;   // rows from which gdp_conv_prep runs kConvRows rows a block
template <int TAPS>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                                                   const float* __restrict__ state, int cols, float* __restrict__ out,
                                                                   float* __restrict__ in_copy, float* __restrict__ ab, int64_t ld_ab,
                                                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                   int heads, int n, int rows) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x, nvec = cols / kGdpK;
    const int r0 = blockIdx.y * kConvRows, r1 = min(r0 + kConvRows, rows);
    if (vec == nvec) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = t; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float wt[TAPS], xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) {
        const int tt = r0 - (TAPS - 1) + j;
        xs[j] = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (TAPS - 1 + tt) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = proj[(size_t) r * ld + c];
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
        if (in_copy) in_copy[(size_t) r * cols + c] = xs[TAPS - 1];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y = y * inv_s;
        }
        out[(size_t) r * cols + c] = y;
    }
}

// What a product with its convolution fused leaves of gdp_conv_prep: each tile's first taps - 1 rows, from the raw rows it kept.
template <int TAPS>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_edges_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                                                   const float* __restrict__ state, int cols, float* __restrict__ out,
                                                                   int heads, int n, int rows, int tile) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x;
    const int r0 = blockIdx.y * tile, r1 = min(r0 + TAPS - 1, rows);
    const int c = vec * kGdpK + t;
    float wt[TAPS], xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) {
        const int tt = r0 - (TAPS - 1) + j;
        xs[j] = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (TAPS - 1 + tt) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = proj[(size_t) r * ld + c];
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y = y * inv_s;
        }
        out[(size_t) r * cols + c] = y;
    }
}

// .. and the decays and the betas of every row.
__global__ void __launch_bounds__(256) gdp_decays_kernel(float* __restrict__ ab, int64_t ld_ab, const float* __restrict__ a_log,
                                                         const float* __restrict__ dt_bias, int heads, int n, int rows) {
    const int w = heads * (1 + n), at = blockIdx.x * 256 + threadIdx.x, r = at / w, i = at % w;
    if (r >= rows) return;
    float& x = ab[(size_t) r * ld_ab + i];
    x = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
}

// A batch window's rows, each segment's on its own session's state and records (layer offsets `off`): a block resolves
// its row's segment, then runs the row as its own window's.
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_segs_kernel(const float* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w, int cols, int taps,
                                                                   const float* __restrict__ ab_in, int64_t ld_ab,
                                                                   const float* __restrict__ a_log,
                                                                   const float* __restrict__ dt_bias, int heads, int n,
                                                                   const GdpSeg* __restrict__ segs, int nseg, GdpOff off) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    const int rg = blockIdx.y;
    int k = 0;
    while (k + 1 < nseg && rg >= segs[k + 1].row0) ++k;
    const GdpSeg sg = segs[k];
    conv_prep_row(proj + (size_t) sg.row0 * ld, ld, wt, sg.conv_state + off.conv_state, cols, taps, sg.rec_conv + off.rec,
                  sg.rec_in + off.rec, ab_in + (size_t) sg.row0 * ld_ab, sg.rec_ab + off.ab, ld_ab, a_log, dt_bias, heads, n,
                  rg - sg.row0, blockIdx.x, v);
}

// The inputs of one row for one (head, value row) warp, in registers.
template <int N>
struct ScanRow {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void scan_load(ScanRow<N>& x, const float* __restrict__ cr, const float* __restrict__ abr, int heads,
                                          int h, int v, int lane) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
        x.v[j] = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
        x.beta[j] = abr[heads + h * N + j];
    }
    x.decay = abr[h];
}

// A warp per (head, value row): the row of the state in registers (4 values a lane), the rows of the call in order, the
// next row's inputs loaded while this one runs.
constexpr int kScanWarps = 8;
template <int N>
__device__ __forceinline__ void scan_rows(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                          const float* __restrict__ state, float* __restrict__ state_out, int rows, int heads,
                                          float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * kScanWarps + (threadIdx.x >> 5);   // head * kGdpV + v
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int cols = heads * kGdpK + heads * N * kGdpK + heads * N * kGdpV;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    ScanRow<N> cur, nxt;
    scan_load<N>(cur, conv, ab, heads, h, v, lane);
    for (int r = 0; r < rows; ++r) {
        if (r + 1 < rows) scan_load<N>(nxt, conv + (size_t) (r + 1) * cols, ab + (size_t) (r + 1) * ld_ab, heads, h, v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
        cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) orow[lane + 32 * i] = s[i];
}

template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                   float* __restrict__ out) {
    bk::pdl_wait();
    scan_rows<N>(conv, ab, ld_ab, state, state_out, rows, heads, out);
}

// A window's kept rows into every layer's state (blockIdx.y), in place.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_layers_kernel(const float* __restrict__ conv, int64_t conv_stride,
                                                                          const float* __restrict__ ab, int64_t ab_stride, int64_t ld_ab,
                                                                          float* state, int rows, int heads) {
    bk::pdl_wait();
    float* st = state + (size_t) blockIdx.y * heads * kGdpV * kGdpK;
    scan_rows<N>(conv + (size_t) blockIdx.y * conv_stride, ab + (size_t) blockIdx.y * ab_stride, ld_ab, st, st, rows, heads, nullptr);
}

// A batch window's segments (blockIdx.y), each its rows on its own session's records and state as its own window's.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_segs_kernel(int64_t ld_ab, int heads, float* __restrict__ out,
                                                                        const GdpSeg* __restrict__ segs, GdpOff off) {
    bk::pdl_wait();
    const GdpSeg sg = segs[blockIdx.y];
    scan_rows<N>(sg.rec_conv + off.rec, sg.rec_ab + off.ab, ld_ab, sg.state + off.state, sg.state_win + off.state, sg.rows,
                 heads, out + (size_t) sg.row0 * heads * kGdpV);
}


// MV values summed over the warp together (MV a power of two at most 16): each stage swaps half of a lane's values with its
// partner's, so a stage costs half the shuffles of the one before, then the last sums over the lanes left; value j ends in
// every lane as the sum of all lanes' x[j]. The values' sums associate in this order, not warp_sum's.
template <int MV>
__device__ __forceinline__ void warp_sum_multi(float (&x)[MV], int lane) {
    constexpr int L = MV == 2 ? 1 : MV == 4 ? 2 : MV == 8 ? 3 : 4;
    int off = 16;
#pragma unroll
    for (int c = MV / 2; c >= 1; c >>= 1, off >>= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < c; ++i) {
            const float keep = hi ? x[i + c] : x[i];
            const float send = hi ? x[i] : x[i + c];
            x[i] = keep + __shfl_xor_sync(0xffffffffffffffffULL, send, off);
        }
    }
#pragma unroll
    for (; off >= 1; off >>= 1) x[0] += __shfl_xor_sync(0xffffffffffffffffULL, x[0], off);
    float r[MV];
#pragma unroll
    for (int j = 0; j < MV; ++j) {
        int src = 0;
#pragma unroll
        for (int t = 0; t < L; ++t) src |= ((j >> (L - 1 - t)) & 1) << (4 - t);
        r[j] = __shfl_sync(0xffffffffffffffffULL, x[0], src);
    }
#pragma unroll
    for (int j = 0; j < MV; ++j) x[j] = r[j];
}

__host__ __device__ constexpr int constexpr_pow2(int n) { return n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }

// A warp per (row, head): the inner products k_i . k_j (i < j) and k_j . q of the prepared rows, to the tail of the row's ab.
template <int N>
__global__ void __launch_bounds__(256) gdp_gram_kernel(const float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab, int heads) {
    constexpr int G = N * (N - 1) / 2 + N, MV = constexpr_pow2(G);
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const int qc = heads * kGdpK;
    const float* cr = conv + (size_t) r * (qc + heads * N * kGdpK + heads * N * kGdpV);
    float q[4], k[N][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
    float x[MV];
#pragma unroll
    for (int g = 0; g < MV; ++g) x[g] = 0.f;
    int g = 0;
#pragma unroll
    for (int a = 0; a < N; ++a)
#pragma unroll
        for (int b = a + 1; b < N; ++b, ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[g] += k[a][i] * k[b][i];
#pragma unroll
    for (int j = 0; j < N; ++j, ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[g] += k[j][i] * q[i];
    warp_sum_multi<MV>(x, lane);
    if (lane < 16) {
        const float* abr = ab + (size_t) r * ld_ab;
        float v = 0.f;   // decay, betas, inner products, zero
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float c = t == 0 ? abr[h] : t <= N ? abr[heads + h * N + t - 1] : t <= N + G ? x[t - 1 - N] : 0.f;
            v = lane == t ? c : v;
        }
        ab[(size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * 16 + lane] = v;
    }
}

// gdp_scan_kernel's recurrence for a prompt slice: a row's dots of the state with k_0..k_{n-1} and q are taken together
// before the row's steps (the state before the steps, decayed after the sum), the steps' coupling is the inner products
// of gdp_gram: step j sees k_j . s + sum_{i<j} d_i (k_i . k_j), and the output is q . s + sum_j d_j (k_j . q).
// A state row (kGdpK values) is spread over 8 lanes, 16 values each (4 float4 chunks, chunk c of lane p at c * 8 + p), a warp
// holds 4 value rows, a block 4 warps: 16 value rows of one head. A fifth warp feeds them: a lane copies each row's q, k's,
// record and the block's v values to a ring of kScanStages rows in shared memory with bulk copies and an mbarrier a row, the
// consumers' arrivals on a second one freeing the slot; the consumers' per-row reads are shared-memory ones and their 8
// lanes' dots are summed in 3 shuffle steps.
constexpr int kScanStages = 8;
constexpr int kScanRec = 16;    // a row's decay, betas and inner products
constexpr int kScanBlkWarps = 4;
constexpr int kScanRowsWarp = 4;
constexpr int kScanBlkRows = kScanBlkWarps * kScanRowsWarp;   // value rows of a block

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    ::volta::mbar_init((su32(b)), (n));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    ::volta::mbar_arrive_expect_tx((su32(b)), (bytes));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    ::volta::mbar_arrive((su32(b)));
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        (done) = ::volta::mbar_try_wait_parity((su32(b)), (parity));
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    ::volta::bulk_g2s((su32(dst)), (const void*) (src), (bytes), (su32(b)));
}

template <int N>
__global__ void __launch_bounds__((kScanBlkWarps + 1) * 32) gdp_scan_prompt_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                                   float* __restrict__ out) {
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * kScanBlkRows;   // a staged row's floats
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * RS);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 1), mbar_init(empty + i, kScanBlkWarps);
        ::volta::fence_async();
    }
    __syncthreads();
    if (wl == kScanBlkWarps) {   // the producer: one lane
        if (lane != 0) return;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            float* dst = stage + (size_t) sl * RS;
            const float* cr = conv + (size_t) r * cols;
            mbar_expect(full + sl, RS * 4);
            bulk_copy(dst, cr + (size_t) h * kGdpK, kGdpK * 4, full + sl);
            bulk_copy(dst + kGdpK, cr + qc + (size_t) h * N * kGdpK, N * kGdpK * 4, full + sl);
            bulk_copy(dst + REC, ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec, kScanRec * 4, full + sl);
            for (int j = 0; j < N; ++j)
                bulk_copy(dst + VOFF + j * kScanBlkRows, cr + qc + kc + ((size_t) h * N + j) * kGdpV + v0, kScanBlkRows * 4, full + sl);
        }
        return;
    }
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
        mbar_wait(full + sl, (r / kScanStages) & 1);
        const float* row = stage + (size_t) sl * RS;
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffffffffffULL, x[j], off);
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (row[VOFF + j * kScanBlkRows + vl] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

#if defined(BASALT_ROCM)
// ROCm (RDNA3, RDNA4): the same recurrence, a lane a value row: a lane holds its state row whole (kGdpK registers), so no dot is
// summed over lanes and nothing is staged. The head's q and k's lie 16 values across a lane row, and each multiply-add
// broadcasts one of them itself (DPP row_share). Scalar loads would share them too, but the scalar registers hold so few
// that a row's loads go one after another, each waited on.
// a += x[lane L of the lane row] * s
template <int L>
__device__ __forceinline__ void fmac_share(float& a, float x, float s) {
#if defined(M5_WMMA)
    // as an instruction: from builtins the broadcasts come out as moves of their own, and spill
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(x), "v"(s), "n"(L));
#endif
}
template <class F, int... I>
__device__ __forceinline__ void each_lane(std::integer_sequence<int, I...>, F f) {
    (f(std::integral_constant<int, I>{}), ...);
}

template <int N>
__global__ void __launch_bounds__(kGdpV) gdp_scan_lanes_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                               int64_t ld_ab, const float* __restrict__ state,
                                                               float* __restrict__ state_out, int rows, int heads,
                                                               float* __restrict__ out) {
    typedef float F16 __attribute__((ext_vector_type(16)));
    typedef const __attribute__((address_space(4))) float* Uniform;
    typedef const __attribute__((address_space(4))) F16* Uniform16;
    constexpr int kAhead = 8, kChunks = kGdpK / 16;   // rows prefetched to the cache, 16 values a chunk
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && kGdpK % 16 == 0, "a row's record and cache lines");
    const std::make_integer_sequence<int, 16> lanes;
    const int v = threadIdx.x, h = blockIdx.x, l16 = v & 15;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const size_t cols = (size_t) qc + kc + (size_t) heads * N * kGdpV;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[kGdpK];
#pragma unroll
    for (int i = 0; i < kGdpK; i += 4) {
        const float4 x = *reinterpret_cast<const float4*>(srow + i);
        s[i] = x.x, s[i + 1] = x.y, s[i + 2] = x.z, s[i + 3] = x.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    const float* q0 = conv + (size_t) h * kGdpK;
    const float* k0 = conv + qc + (size_t) h * N * kGdpK;
    const float* v0 = conv + qc + kc + (size_t) h * N * kGdpV + v;
    const float* a0 = ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec;
#if defined(BASALT_GFX11)
    // no prefetch instruction: a row's values are read into registers of their own while the row before is computed
    float kv[N + 1][kChunks], val[N], kv1[N + 1][kChunks], val1[N];
    const auto load1 = [&](int r) {
        const size_t at = (size_t) min(r, rows - 1) * cols;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
#pragma unroll
            for (int j = 0; j < N; ++j) kv1[j][c] = k0[at + j * kGdpK + 16 * c + l16];
            kv1[N][c] = q0[at + 16 * c + l16];
        }
#pragma unroll
        for (int j = 0; j < N; ++j) val1[j] = v0[at + (size_t) j * kGdpV];
    };
    const auto step1 = [&] {
#pragma unroll
        for (int j = 0; j <= N; ++j)
#pragma unroll
            for (int c = 0; c < kChunks; ++c) kv[j][c] = kv1[j][c];
#pragma unroll
        for (int j = 0; j < N; ++j) val[j] = val1[j];
    };
#else
    float kv[N + 1][kChunks], val[N];   // the row's k's then q, and this lane's v's
#endif
    const auto load = [&](int r) {      // a row past the last: the last's again
        const size_t at = (size_t) min(r, rows - 1) * cols;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
#pragma unroll
            for (int j = 0; j < N; ++j) kv[j][c] = k0[at + j * kGdpK + 16 * c + l16];
            kv[N][c] = q0[at + 16 * c + l16];
        }
#pragma unroll
        for (int j = 0; j < N; ++j) val[j] = v0[at + (size_t) j * kGdpV];
    };
    const auto fetch = [&](int r) {
        if (r >= rows) return;
#if defined(__gfx1200__) || defined(__gfx1201__)
        __builtin_amdgcn_s_prefetch_data((Uniform) (uintptr_t) (q0 + (size_t) r * cols), kGdpK / 16 - 1);
        __builtin_amdgcn_s_prefetch_data((Uniform) (uintptr_t) (k0 + (size_t) r * cols), N * kGdpK / 16 - 1);
#endif
    };
    load(0);
#pragma unroll
    for (int r = 1; r < kAhead; ++r) fetch(r);
    for (int r = 0; r < rows; ++r) {
#if defined(BASALT_GFX11)
        load1(r + 1);
#endif
        const F16 sc = *(Uniform16) (uintptr_t) (a0 + (size_t) r * ld_ab);
        float x[N + 1], y[N + 1];   // the even and the odd values' sums
#pragma unroll
        for (int j = 0; j <= N; ++j) x[j] = y[j] = 0.f;
#pragma unroll
        for (int c = 0; c < kChunks; ++c)
            each_lane(lanes, [&](auto at) {
                constexpr int i = decltype(at)::value;
#pragma unroll
                for (int j = 0; j <= N; ++j) fmac_share<i>(i & 1 ? y[j] : x[j], kv[j][c], s[16 * c + i]);
            });
#pragma unroll
        for (int j = 0; j <= N; ++j) x[j] += y[j];
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (val[j] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
#pragma unroll
            for (int i = 0; i < 16; ++i) s[16 * c + i] *= decay;
#pragma unroll
            for (int j = 0; j < N; ++j)
                each_lane(lanes, [&](auto at) {
                    constexpr int i = decltype(at)::value;
                    fmac_share<i>(s[16 * c + i], kv[j][c], d[j]);
                });
        }
#if defined(BASALT_GFX11)
        step1();
#else
        fetch(r + kAhead);
        load(r + 1);
#endif
    }
#pragma unroll
    for (int i = 0; i < kGdpK; i += 4) *reinterpret_cast<float4*>(orow + i) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
}

// gdp_scan_prompt for three steps a row, 32 rows at a time on the matrix units (a blocked compact-WY step). Of a chunk's 96 k's
// and 32 q's: X = KQ . S and the Gram matrix are FP16 products with FP32 sums; the steps' d's then come from the triangular system
// their coupling makes, 16 a tile, each tile solved in FP32 and taken off the ones below; S gains D^T K in one product. S stays FP32
// between chunks. A block a head: wave w holds row tile w & 7 of X and of S (16 k's, q's or key columns) for 32 value rows.
constexpr int kWyRows = 32, kWyK = 3 * kWyRows, kWyThreads = 512, kWyLd = kGdpK + 8;   // kWyLd: no two rows on one LDS bank
// The WY kernel's matrix step takes the matrix units (wmma.cuh), which RDNA3 and RDNA4 have.
inline bool gdp_wy_fits(int rows, const GdpShape& s) { return (::volta::is_gfx12() || ::volta::is_gfx11()) && s.n == 3 && kGdpK == 128 && kGdpV == 64 && rows >= kWyRows; }

typedef _Float16 WyH8 __attribute__((ext_vector_type(8)));
typedef float WyF8 __attribute__((ext_vector_type(8)));
typedef float WyF8u __attribute__((ext_vector_type(8), aligned(16)));
__device__ __forceinline__ WyF8 wy_mm(WyH8 a, WyH8 b, WyF8 c) {
#if defined(M5_WMMA)
    return wm_mul(wm_a(a), wm_b(b), c);
#else
    return c;
#endif
}
__device__ __forceinline__ float wy_other_half(float x) {   // the lane 16 away
#if defined(M5_WMMA)
    return __uint_as_float(__builtin_amdgcn_permlanex16(0u, __float_as_uint(x), 0x76543210u, 0xfedcba98u, false, false));
#else
    return x;
#endif
}
// x, as a value the compiler does not know: what is computed from it stays in the loop it is in, not in registers around it
__device__ __forceinline__ int wy_opaque(int x) {
#if defined(M5_WMMA)
    asm volatile("" : "+v"(x));
#endif
    return x;
}
// x in its 4 registers now: left to itself the compiler keeps the 8 FP32 values it came from until x is read. RDNA3 needs them:
// 24 heads on 20 WGPs are two rounds unless two blocks fit a WGP, at most 192 registers a wave.
__device__ __forceinline__ WyH8 wy_packed(WyH8 x) {
#if defined(M5_WMMA_RDNA3)
    typedef int I4 __attribute__((ext_vector_type(4)));
    I4 v = __builtin_bit_cast(I4, x);
    asm volatile("" : "+v"(v));
    return __builtin_bit_cast(WyH8, v);
#else
    return x;
#endif
}
// Rows O .. O + 7 of a tile's unit triangular system, L's row a in lane a of the lane row: r becomes d.
template <int O>
__device__ __forceinline__ void wy_solve8(float (&r)[8], const float (&nl)[8], const float (&beta)[8]) {
    each_lane(std::make_integer_sequence<int, 8>{}, [&](auto at) {
        constexpr int j = decltype(at)::value;
        r[j] *= beta[j];
        each_lane(std::make_integer_sequence<int, 7 - j>{}, [&](auto below) {
            constexpr int a = j + 1 + decltype(below)::value;
            fmac_share<O + a>(r[a], nl[j], r[j]);
        });
    });
}

__global__ void __launch_bounds__(kWyThreads) gdp_scan_wy_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                 int64_t ld_ab, const float* __restrict__ state,
                                                                 float* __restrict__ state_out, int rows, int heads,
                                                                 float* __restrict__ out) {
    constexpr float kIn = 1.f / 64, kOut = 64.f;   // the state's scale in FP16
    __shared__ __align__(16) _Float16 kq[kWyK + kWyRows][kWyLd];
    __shared__ __align__(16) _Float16 sd[kGdpV][kWyLd];       // S, then D: a value row a row
    __shared__ __align__(16) float gsel[kWyRows][kWyK + 4];   // [i][b]: the decays after k b's row up to row i multiplied, 0 for a k past row i; [i][kWyK]: 0 .. i's
    __shared__ float bs[kWyK];
    const int self = threadIdx.x, id = self, wave = id >> 5, lane = id & 31, ln = lane & 15, hh = lane >> 4, h = blockIdx.x;
    const int rt = wave & 7, v0 = (wave >> 3) * 32 + ln, row0 = rt * 16 + 8 * hh;
    const int qc = heads * kGdpK, kc = heads * 3 * kGdpK;
    const size_t cols = (size_t) qc + kc + (size_t) heads * 3 * kGdpV;
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    const int chunks = (rows + kWyRows - 1) / kWyRows;
    WyF8 s[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float* p = state + ((size_t) h * kGdpV + v0 + 16 * c) * kGdpK + row0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s[c][i] = p[i] * kIn;
    }
    float4 nk[8];
    float nv[2][8], ng, nb;
    // chunk c's inputs into registers. A row past the last: the last's again, with no decay and betas of 0, so it changes nothing.
    const auto at = [](const float* base, int i) { return reinterpret_cast<const float*>(reinterpret_cast<const char*>(base) + (uint32_t) i * 4u); };
    const auto load = [&](int c) {
        const int id = wy_opaque(self), wave = id >> 5, lane = id & 31, ln = lane & 15, hh = lane >> 4;
        const int rt = wave & 7, v0 = (wave >> 3) * 32 + ln, row0 = rt * 16 + 8 * hh;
        const int k3 = row0 / 3, k1 = row0 % 3;
        const int t0 = c * kWyRows, last = rows - 1, cl = (int) cols, la = (int) ld_ab;
        const float* q0 = conv + (size_t) h * kGdpK;
        const float* v00 = conv + qc + kc + (size_t) h * 3 * kGdpV;
        const int kh = qc + h * 2 * kGdpK;   // a k's place after a q's
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = wave + 16 * j, u = r / 3;
            nk[j] = *reinterpret_cast<const float4*>(at(q0, min(t0 + (j < 6 ? u : r - kWyK), last) * cl + (j < 6 ? kh + (r - 3 * u) * kGdpK : 0) + lane * 4));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = k1 + i, u = e / 3;
            const int o = min(t0 + k3 + u, last) * cl + (e - 3 * u) * kGdpV + v0;
            nv[0][i] = *at(v00, o), nv[1][i] = *at(v00, o + 16);
        }
        ng = t0 + lane <= last ? *at(ab, min(t0 + lane, last) * la + h) : 1.f;
        const int b = id % kWyK, tb = t0 + b / 3;
        nb = tb <= last ? *at(ab, min(tb, last) * la + heads + h * 3 + b % 3) : 0.f;
    };
    // the running product of x over the lanes
    const auto scan = [&](float x) {
#if defined(M5_WMMA)
        const uint32_t one = __float_as_uint(1.f);
        x *= __uint_as_float(__builtin_amdgcn_update_dpp(one, __float_as_uint(x), 0x111, 0xf, 0xf, false));   // row_shr
        x *= __uint_as_float(__builtin_amdgcn_update_dpp(one, __float_as_uint(x), 0x112, 0xf, 0xf, false));
        x *= __uint_as_float(__builtin_amdgcn_update_dpp(one, __float_as_uint(x), 0x114, 0xf, 0xf, false));
        x *= __uint_as_float(__builtin_amdgcn_update_dpp(one, __float_as_uint(x), 0x118, 0xf, 0xf, false));
        const float low = __uint_as_float(__builtin_amdgcn_permlanex16(0u, __float_as_uint(x), 0xffffffffu, 0xffffffffu, false, false));
        x *= hh ? low : 1.f;
#endif
        return x;
    };
    load(0);
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
        const int id = wy_opaque(self), wave = id >> 5, lane = id & 31, ln = lane & 15, hh = lane >> 4;
        const int rt = wave & 7, v0 = (wave >> 3) * 32 + ln, row0 = rt * 16 + 8 * hh;
        const int k3 = row0 / 3, k1 = row0 % 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = id + j * kWyThreads;
            _Float16* p = &kq[e >> 5][(e & 31) * 4];
            typedef _Float16 H4 __attribute__((ext_vector_type(4)));
            *reinterpret_cast<H4*>(p) = H4{(_Float16) nk[j].x, (_Float16) nk[j].y, (_Float16) nk[j].z, (_Float16) nk[j].w};
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) *reinterpret_cast<WyH8*>(&sd[v0 + 16 * k][row0]) = __builtin_convertvector(s[k], WyH8);
        if (id < kWyK) bs[id] = nb;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int tb = 2 * wave + k;
            const float f = scan(lane > tb ? ng : 1.f);
#pragma unroll
            for (int j = 0; j < 3; ++j) gsel[lane][3 * tb + j] = lane >= tb ? f : 0.f;
        }
        const float all = scan(ng);
        if (wave == 0) gsel[lane][kWyK] = all;
        float val[2][8];
#pragma unroll
        for (int i = 0; i < 8; ++i) val[0][i] = nv[0][i] * kIn, val[1][i] = nv[1][i] * kIn;
        __syncthreads();
        // X, then r = v - decay . x (a q's row: v = 0), less the coupling below: what is left of a q's row is minus its output
        const int a = rt * 16 + ln, ta = a < kWyK ? a / 3 : a - kWyK;
        float r[2][8], nl[8], beta[8];
        {
            WyF8 x[2] = {};
#pragma unroll 1
            for (int kb = 0; kb < kGdpK; kb += 16) {
                const WyH8 mine = *reinterpret_cast<const WyH8*>(&kq[rt * 16 + ln][kb + 8 * hh]);
#pragma unroll
                for (int k = 0; k < 2; ++k) x[k] = wy_mm(mine, *reinterpret_cast<const WyH8*>(&sd[v0 + 16 * k][kb + 8 * hh]), x[k]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = row0 + i;
                const float dec = gsel[rt < 6 ? k3 + (k1 + i) / 3 : e - kWyK][kWyK];
                r[0][i] = (rt < 6 ? val[0][i] : 0.f) - dec * x[0][i], r[1][i] = (rt < 6 ? val[1][i] : 0.f) - dec * x[1][i];
                beta[i] = bs[min(e, kWyK - 1)];
                nl[i] = 0.f;
            }
        }
        // every wave has read S: the tiles solved below land on its place
#if defined(M5_WMMA_RDNA3)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");   // shared memory only: the next values stay on their way
#else
        __syncthreads();
#endif
        // the coupling, this tile's rows of the Gram matrix by the decays between, laid out as the left side of the products below
        WyH8 g[6];
#pragma unroll
        for (int p = 0; p < 6; ++p) {
            WyF8 gr = {};
            if (p <= rt)
#pragma unroll 1
                for (int kb = 0; kb < kGdpK; kb += 16)
                    gr = wy_mm(*reinterpret_cast<const WyH8*>(&kq[p * 16 + ln][kb + 8 * hh]), *reinterpret_cast<const WyH8*>(&kq[rt * 16 + ln][kb + 8 * hh]), gr);
            const WyF8 dec = *reinterpret_cast<const WyF8u*>(&gsel[ta][p * 16 + 8 * hh]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float w = -dec[i] * gr[i];   // on and above a diagonal tile's diagonal: never read
                g[p][i] = (_Float16) w;
                nl[i] = p == rt ? w : nl[i];
            }
            g[p] = wy_packed(g[p]);
#if defined(M5_WMMA_RDNA3)
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(nl[i]));
#endif
        }
        if (c + 1 < chunks) load(c + 1);   // only now: the products above need the registers
#pragma unroll 1
        for (int p = 0; p < 6; ++p) {
            if (rt == p) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    float d[8], u[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) d[i] = r[k][i], u[i] = 0.f;
                    wy_solve8<0>(d, nl, beta);
                    each_lane(std::make_integer_sequence<int, 8>{}, [&](auto at) {
                        constexpr int j = decltype(at)::value;
#pragma unroll
                        for (int i = 0; i < 8; ++i) fmac_share<8 + j>(u[j], nl[i], d[i]);
                    });
#pragma unroll
                    for (int i = 0; i < 8; ++i) u[i] = r[k][i] + wy_other_half(u[i]);
                    wy_solve8<8>(u, nl, beta);
                    WyH8 o;
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[i] = (_Float16) (hh ? u[i] : d[i]);
                    *reinterpret_cast<WyH8*>(&sd[v0 + 16 * k][p * 16 + 8 * hh]) = o;
                }
            }
            __syncthreads();
            if (rt > p) {
                WyH8 l = g[0];
#pragma unroll
                for (int i = 1; i < 6; ++i) l = p == i ? g[i] : l;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    WyF8 y;
#pragma unroll
                    for (int i = 0; i < 8; ++i) y[i] = r[k][i];
                    y = wy_mm(l, *reinterpret_cast<const WyH8*>(&sd[v0 + 16 * k][p * 16 + 8 * hh]), y);
#pragma unroll
                    for (int i = 0; i < 8; ++i) r[k][i] = y[i];
                }
            }
        }
        if (rt >= 6 && out) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tr = c * kWyRows + row0 - kWyK + i;
                if (tr < rows) {
                    float* p = out + ((size_t) tr * heads + h) * kGdpV + v0;
                    p[0] = -r[0][i] * (qscale * kOut), p[16] = -r[1][i] * (qscale * kOut);
                }
            }
        }
        const float total = gsel[kWyRows - 1][kWyK];
        s[0] *= total, s[1] *= total;
#pragma unroll 1
        for (int p = 0; p < 6; ++p) {
            WyH8 kt;
            const WyF8 dec = *reinterpret_cast<const WyF8u*>(&gsel[kWyRows - 1][p * 16 + 8 * hh]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kt[i] = (_Float16) ((float) kq[p * 16 + 8 * hh + i][rt * 16 + ln] * dec[i]);
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) s[k] = wy_mm(kt, *reinterpret_cast<const WyH8*>(&sd[v0 + 16 * k][p * 16 + 8 * hh]), s[k]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float* p = state_out + ((size_t) h * kGdpV + v0 + 16 * k) * kGdpK + row0;
#pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = s[k][i] * kOut;
    }
}
#endif

// A warp per (row, head): kGdpV values, 2 a lane.
__global__ void gdp_gate_norm_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, float* __restrict__ y,
                                     Q81* __restrict__ yq) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};   // the norm's weights, read before the wait
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const float* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[lane + 32 * i];
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    float* yr = y + ((size_t) r * heads + h) * kGdpV;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        yr[lane + 32 * i] = v;
        if (yq) q8_1_put(v, yq, ((int64_t) r * heads + h) * kGdpV + lane + 32 * i);
    }
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

#if defined(BASALT_ROCM)
// y = x . w^T on the BF16 matrix units (wmma.cuh), FP32 sums: a block 128 rows x 128 outputs, 64 K a stage through shared memory (8
// values of 16 neighbouring rows side by side, a lane its own row's: no two lanes of a read on one bank), the next
// stage's reads in flight while a stage computes. Waves: 2 (64 rows) x 4 (32 outputs). Product z of a batch starts b.sw, b.sx and
// b.sy values on.
constexpr int kGemmBlock = 128, kGemmStage = 64, kGemmChunks = kGemmStage / 8;
__global__ void __launch_bounds__(256) bf16_gemm_kernel(const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, int n_out,
                                                        int K, int rows, float* __restrict__ y, int64_t ld_y, bool accumulate, Bf16Batch b) {
#if defined(M5_WMMA)
    using F8 = float __attribute__((ext_vector_type(8)));
    using B8 = __bf16 __attribute__((ext_vector_type(8)));
    typedef __bf16 B8L __attribute__((ext_vector_type(8), aligned(16)));
    w += blockIdx.z * b.sw, x += blockIdx.z * b.sx, y += blockIdx.z * b.sy;
    constexpr int kReads = kGemmBlock * kGemmChunks / 256;
    __shared__ __align__(16) uint4 xs[kGemmChunks * kGemmBlock];
    __shared__ __align__(16) uint4 ws[kGemmChunks * kGemmBlock];
    const int col0 = blockIdx.x * kGemmBlock, row0 = blockIdx.y * kGemmBlock, tid = threadIdx.x;
    const int lane = tid & 31, id = lane & 15, hi = lane >> 4, warp = tid >> 5, wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    const int nr = min(kGemmBlock, rows - row0), nc = min(kGemmBlock, n_out - col0);
    const int mts = min(4, (nr - wm + 15) >> 4);
    // chunk c of row r, turned by 4 rows a chunk so that a row's chunks are written to different banks
    const auto at = [](int c, int r) { return c * kGemmBlock + (r & ~15) + ((r + 4 * c) & 15); };
    struct Stage {
        uint4 x[kReads], w[kReads];
    };
    const auto read = [&](Stage& s, int k0) {
#pragma unroll
        for (int j = 0; j < kReads; ++j) {
            const int i = tid + 256 * j, r = i / kGemmChunks, c = i % kGemmChunks;
            s.x[j] = s.w[j] = make_uint4(0u, 0u, 0u, 0u);
            if (r < nr) s.x[j] = *reinterpret_cast<const uint4*>(x + (size_t) (row0 + r) * b.ld_x + k0 + 8 * c);
            if (r < nc) s.w[j] = *reinterpret_cast<const uint4*>(w + (size_t) (col0 + r) * b.ld_w + k0 + 8 * c);
        }
    };
    F8 acc[4][2];
#pragma unroll
    for (int m = 0; m < 4; ++m) acc[m][0] = acc[m][1] = F8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    Stage next;
    read(next, 0);
    for (int k0 = 0; k0 < K; k0 += kGemmStage) {
#pragma unroll
        for (int j = 0; j < kReads; ++j) {
            const int i = tid + 256 * j, a = at(i % kGemmChunks, i / kGemmChunks);
            xs[a] = next.x[j], ws[a] = next.w[j];
        }
        __syncthreads();
        if (k0 + kGemmStage < K) read(next, k0 + kGemmStage);
#pragma unroll
        for (int ks = 0; ks < kGemmStage / 16; ++ks) {
            asm volatile("" ::: "memory");   // every step's loads ahead of the first product do not fit the registers
            const int c = 2 * ks + hi, t = c * kGemmBlock + ((id + 4 * c) & 15);
            const auto b0 = wm_b((B8) *reinterpret_cast<const B8L*>(&ws[wn + t])), b1 = wm_b((B8) *reinterpret_cast<const B8L*>(&ws[wn + 16 + t]));
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= mts) break;
                const auto a = wm_a((B8) *reinterpret_cast<const B8L*>(&xs[wm + 16 * m + t]));
                acc[m][0] = wm_mul(a, b0, acc[m][0]);
                acc[m][1] = wm_mul(a, b1, acc[m][1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wm + 16 * m + 8 * hi + i;
            if (r >= nr) continue;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = wn + 16 * j + id;
                if (c >= nc) continue;
                float* d = y + (size_t) (row0 + r) * ld_y + col0 + c;
                *d = accumulate ? *d + acc[m][j][i] : acc[m][j][i] * b.scale;
            }
        }
#endif
}

// bf16_gemm_kernel for RDNA3 (the plan of prefill/moe_mxfp8.cu's gemm_r3_kernel): 16 waves of 16 outputs by 128 rows. A wave reads its
// own 16 weight rows straight from memory, 32 K ahead, and keeps them in registers for all 8 row tiles; only x goes through shared
// memory, 64 K a stage in two buffers, one barrier a stage.
// BT: a block's rows, 128, or 64 where the blocks would be too few to fill the card.
template <int BT>
__global__ void __launch_bounds__(512) bf16_gemm_r3_kernel(const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, int n_out,
                                                           int K, int rows, float* __restrict__ y, int64_t ld_y, bool accumulate) {
#if defined(M5_WMMA_RDNA3)
    using F8 = float __attribute__((ext_vector_type(8)));
    using B16 = __bf16 __attribute__((ext_vector_type(16)));
    typedef __bf16 B16L __attribute__((ext_vector_type(16), aligned(16)));
    constexpr int kLd = kGemmStage + 8, kReads = BT * kGemmChunks / 512, kPanel = 8;   // kLd: neighbouring rows' banks apart
    __shared__ __align__(16) uint16_t xs[2][BT * kLd];
    const int tid = threadIdx.x, lane = tid & 31, ln = lane & 15, hi = lane >> 4, wave = tid >> 5;
    // kPanel blocks of rows go through the same weights side by side, then through the next (moe_mxfp8.cu's GemmArgs::panel)
    const int cols = gridDim.x, in0 = blockIdx.y * cols + blockIdx.x, p0 = in0 / (kPanel * cols) * kPanel, wide = min(kPanel, (int) gridDim.y - p0);
    const int in = in0 - p0 * cols;
    const int row0 = (p0 + in % wide) * BT, col = in / wide * 256 + wave * 16 + ln, nr = min(BT, rows - row0), nc = K / kGemmStage;
    const auto fence = [] { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); };   // shared memory only
    const auto global16 = [](const uint16_t* p) { return *(const __attribute__((address_space(1))) uint4*) p; };
    const uint16_t* wr = w + (size_t) min(col, n_out - 1) * K;
    const uint16_t* px[kReads];
    int at[kReads];
#pragma unroll
    for (int j = 0; j < kReads; ++j) {
        const int i = tid + 512 * j, r = i / kGemmChunks, c = i % kGemmChunks;
        px[j] = x + (size_t) (row0 + min(r, nr - 1)) * K + 8 * c, at[j] = r * kLd + 8 * c;
    }
    struct W2 { struct P { uint4 a, b; } q[2]; };
    uint4 xv[kReads];
    const auto load_x = [&](int c) {
        c = min(c, nc - 1);
#pragma unroll
        for (int j = 0; j < kReads; ++j) xv[j] = global16(px[j] + c * kGemmStage);
    };
    const auto put_x = [&](int buf) {
#pragma unroll
        for (int j = 0; j < kReads; ++j) *reinterpret_cast<uint4*>(&xs[buf][at[j]]) = xv[j];
    };
    const auto load_w = [&](int b, W2& o) {
        const uint16_t* p = wr + min(b, 2 * nc - 1) * 32;
        o.q[0].a = global16(p), o.q[0].b = global16(p + 8), o.q[1].a = global16(p + 16), o.q[1].b = global16(p + 24);
    };
    constexpr int T = BT / 16;
    F8 acc[T];
#pragma unroll
    for (int m = 0; m < T; ++m) acc[m] = F8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const auto block = [&](int buf, int k, const W2& o) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const B16 b = __builtin_bit_cast(B16, o.q[h]);
#pragma unroll
            for (int m0 = 0; m0 < T; m0 += 2) {   // two tiles at a time: one's read hides behind the other's product
                struct Frag { B16 v; } a[2];
#pragma unroll
                for (int u = 0; u < 2; ++u) a[u].v = *reinterpret_cast<const B16L*>(&xs[buf][((m0 + u) * 16 + ln) * kLd + k + 16 * h]);
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    acc[m0 + u] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[u].v, b, acc[m0 + u]);
                    asm volatile("" : "+v"(acc[m0 + u]));   // in place: left alone the compiler takes new registers
                }
            }
        }
    };
    W2 w0, w1;
    load_w(0, w0), load_w(1, w1), load_x(0);
    put_x(0);
    fence();
    for (int c = 0; c < nc; ++c) {
        load_x(c + 1);
        block(c & 1, 0, w0);
        load_w(2 * c + 2, w0);
        block(c & 1, 32, w1);
        load_w(2 * c + 3, w1);
        put_x((c + 1) & 1);
        fence();
    }
    if (col >= n_out) return;
#pragma unroll
    for (int m = 0; m < T; ++m) {
        if (m * 16 >= nr) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = m * 16 + 2 * i + hi;
            if (r >= nr) continue;
            float* d = y + (size_t) (row0 + r) * ld_y + col;
            *d = accumulate ? *d + acc[m][i] : acc[m][i];
        }
    }
#endif
}
#endif

}  // namespace

#if defined(BASALT_ROCM)
bool bf16_gemm(const uint16_t* w, int n_out, int K, const uint16_t* x, int rows, float* y, int64_t ld_y, bool accumulate,
               void* stream) {
    return bf16_gemm_batch(w, n_out, K, x, rows, y, ld_y, accumulate, Bf16Batch{1, K, K, 0, 0, 0, 1.f}, stream);
}

bool bf16_gemm_batch(const uint16_t* w, int n_out, int K, const uint16_t* x, int rows, float* y, int64_t ld_y, bool accumulate,
                     const Bf16Batch& b, void* stream) {
    if (K <= 0 || K % kGemmStage != 0) return false;
    if (rows <= 0 || n_out <= 0) return true;
    // without matrix units bf16_gemm_kernel has no body: say no and let the caller use hipBLAS
    if (!(::volta::is_gfx12() || ::volta::is_gfx11())) return false;
    const dim3 grid((unsigned) (n_out + kGemmBlock - 1) / kGemmBlock, (unsigned) (rows + kGemmBlock - 1) / kGemmBlock, (unsigned) b.count);
    if (::volta::is_gfx11() && b.count == 1 && b.ld_w == K && b.ld_x == K && b.scale == 1.f) {
        const unsigned wide = (unsigned) (n_out + 255) / 256;
        if (wide * grid.y >= 160) bf16_gemm_r3_kernel<128><<<dim3(wide, grid.y), 512, 0, (hipStream_t) stream>>>(w, x, n_out, K, rows, y, ld_y, accumulate);
        else bf16_gemm_r3_kernel<64><<<dim3(wide, (unsigned) (rows + 63) / 64), 512, 0, (hipStream_t) stream>>>(w, x, n_out, K, rows, y, ld_y, accumulate);
    }
    else bf16_gemm_kernel<<<grid, 256, 0, (hipStream_t) stream>>>(w, x, n_out, K, rows, y, ld_y, accumulate, b);
    check("bf16_gemm");
    return true;
}
#endif

void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (hipStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams");
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (hipStream_t) stream>>>(table, tokens, width, 1, out);
    check("embed_rows");
}

void replicate_streams(const float* x, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    replicate_kernel<<<rows, kThreads, 0, (hipStream_t) stream>>>(x, width, streams);
    check("replicate_streams");
}

void relu2(const float* x, float* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(relu2_kernel, dim3(elems_grid(n)), dim3(256), 0, (hipStream_t) stream, x, y, n, cap);
    check("relu2");
}

void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine: more than 16 slots a row");
    bk::launch_pdl(latent_combine_kernel, dim3(rows), dim3(kThreads), 0, (hipStream_t) stream, e, w, k, width, norm,
        eps, out);
    check("latent_combine");
}

void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream) {
    if (n <= 0) return;
    bf16_lo_kernel<<<elems_grid(n), 256, 0, (hipStream_t) stream>>>(x, hi_lo, n);
    check("bf16_lo");
}

void add(const float* a, const float* b, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(add_kernel, dim3(elems_grid(n)), dim3(256), 0, (hipStream_t) stream, a, b, y, n);
    check("add");
}

void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream) {
    if (rows <= 0) return;
    mtp_concat_kernel<<<rows, kThreads, 0, (hipStream_t) stream>>>(e, h, we, wh, eps, width, out);
    check("mtp_concat");
}

void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_kernel, dim3((unsigned) ((cols + 255) / 256), (unsigned) rows), dim3(256), 0,
        (hipStream_t) stream, proj, ld, w, state, rows, cols, s.conv, out, in_copy);
    check("gdp_conv");
}

void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (hipStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit");
}

void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    if (rows >= kConvRowsFrom) {   // a prompt chunk's rows: a block a vector of kConvRows rows, the same bits
        const dim3 grid((unsigned) (cols / kGdpK + 1), (unsigned) ((rows + kConvRows - 1) / kConvRows));
        const auto go = [&](auto kernel) {
            bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, (hipStream_t) stream, proj, ld, w, state, cols, out, in_copy, ab, ld_ab, a_log,
                           dt_bias, s.heads, s.n, rows);
        };
        switch (s.conv) {
        case 2: go(gdp_conv_prep_rows_kernel<2>); break;
        case 3: go(gdp_conv_prep_rows_kernel<3>); break;
        case 4: go(gdp_conv_prep_rows_kernel<4>); break;
        case 5: go(gdp_conv_prep_rows_kernel<5>); break;
        case 6: go(gdp_conv_prep_rows_kernel<6>); break;
        case 7: go(gdp_conv_prep_rows_kernel<7>); break;
        case 8: go(gdp_conv_prep_rows_kernel<8>); break;
        default: go(gdp_conv_prep_rows_kernel<9>); break;
        }
    } else {
        bk::launch_pdl(gdp_conv_prep_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                       (hipStream_t) stream, proj, ld, w, state, cols, s.conv, out, in_copy, ab, ld_ab, a_log, dt_bias,
                       s.heads, s.n);
    }
    check("gdp_conv_prep");
}

void gdp_conv_prep_edges(const float* proj, int64_t ld, const float* w, const float* state, int rows, int tile, const GdpShape& s,
                         float* out, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream) {
    if (rows <= 0) return;
    if (s.conv != 4) throw std::runtime_error("mistral5 gdp_conv_prep_edges: 4 taps");
    const hipStream_t st = (hipStream_t) stream;
    gdp_conv_prep_edges_kernel<4><<<dim3((unsigned) (s.conv_cols() / kGdpK), (unsigned) ((rows + tile - 1) / tile)), kGdpK, 0, st>>>(
        proj, ld, w, state, s.conv_cols(), out, s.heads, s.n, rows, tile);
    gdp_decays_kernel<<<(unsigned) (((int64_t) rows * s.heads * (1 + s.n) + 255) / 256), 256, 0, st>>>(ab, ld_ab, a_log, dt_bias, s.heads, s.n, rows);
    check("gdp_conv_prep_edges");
}

void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_segs_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (hipStream_t) stream, proj, ld, w, cols, s.conv, ab_in, ld_ab, a_log, dt_bias, s.heads, s.n, segs, nseg, off);
    check("gdp_conv_prep_segs");
}

void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream) {
    if (nseg <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps), (unsigned) nseg);
    const hipStream_t st = (hipStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_scan_segs_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 2: bk::launch_pdl(gdp_scan_segs_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 3: bk::launch_pdl(gdp_scan_segs_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 4: bk::launch_pdl(gdp_scan_segs_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan_segs");
}

void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_prep_kernel, dim3(rows), dim3(kPrepThreads), 0, (hipStream_t) stream, conv, ab, ld_ab, a_log,
        dt_bias, s.heads, s.n);
    check("gdp_prep");
}

void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps));
    const hipStream_t st = (hipStream_t) stream;
    switch (s.n) {
    case 1:
        bk::launch_pdl(gdp_scan_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 2:
        bk::launch_pdl(gdp_scan_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 3:
        bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 4:
        bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan");
}

void gdp_scan_layers(const float* conv, int64_t conv_stride, const float* ab, int64_t ab_stride, int64_t ld_ab, float* state,
                     int layers, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const dim3 grid((unsigned) ((s.heads * kGdpV + kScanWarps - 1) / kScanWarps), (unsigned) layers), blk(kScanWarps * 32);
    const hipStream_t st = (hipStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_scan_layers_kernel<1>, grid, blk, 0, st, conv, conv_stride, ab, ab_stride, ld_ab, state, rows, s.heads); break;
    case 2: bk::launch_pdl(gdp_scan_layers_kernel<2>, grid, blk, 0, st, conv, conv_stride, ab, ab_stride, ld_ab, state, rows, s.heads); break;
    case 3: bk::launch_pdl(gdp_scan_layers_kernel<3>, grid, blk, 0, st, conv, conv_stride, ab, ab_stride, ld_ab, state, rows, s.heads); break;
    case 4: bk::launch_pdl(gdp_scan_layers_kernel<4>, grid, blk, 0, st, conv, conv_stride, ab, ab_stride, ld_ab, state, rows, s.heads); break;
    default: throw std::runtime_error("mistral5 gdp_scan_layers: 1 to 4 Householder steps");
    }
    check("gdp_scan_layers");
}

void gdp_gram(const float* conv, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
#if defined(BASALT_ROCM)
    if (gdp_wy_fits(rows, s)) return;   // gdp_scan_prompt takes its own
#endif
    const dim3 grid((unsigned) ((s.heads + 7) / 8), (unsigned) rows), blk(256);
    const hipStream_t st = (hipStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_gram_kernel<1>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 2: bk::launch_pdl(gdp_gram_kernel<2>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 3: bk::launch_pdl(gdp_gram_kernel<3>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 4: bk::launch_pdl(gdp_gram_kernel<4>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    default: throw std::runtime_error("mistral5 gdp_gram: 1 to 4 Householder steps");
    }
    check("gdp_gram");
}

void gdp_scan_prompt(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const hipStream_t st = (hipStream_t) stream;
#if defined(BASALT_ROCM)
    if ((::volta::is_gfx12() || ::volta::is_gfx11())) {
        if (gdp_wy_fits(rows, s)) {
            bk::launch_pdl(gdp_scan_wy_kernel, dim3((unsigned) s.heads), dim3(kWyThreads), 0, st, conv, ab, ld_ab, state, state_out, rows,
                           s.heads, out);
            check("gdp_scan_prompt");
            return;
        }
        const auto go = [&](auto n) {
            bk::launch_pdl(gdp_scan_lanes_kernel<decltype(n)::value>, dim3((unsigned) s.heads), dim3(kGdpV), 0, st, conv, ab, ld_ab, state,
                           state_out, rows, s.heads, out);
        };
        switch (s.n) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        default: throw std::runtime_error("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
        }
        check("gdp_scan_prompt");
        return;
    }
    // Other cards: gdp_scan_prompt_kernel, the portable one the CUDA build uses. Its shared memory is 9-23 KiB (8 stages of
    // kGdpK * (1 + n) + kScanRec + n * kScanBlkRows floats), well inside the 64 KiB a block may take.
#endif
    const dim3 grid((unsigned) (s.heads * (kGdpV / kScanBlkRows)));
    const auto go = [&](auto kernel, int n) {
        const size_t smem = (size_t) kScanStages * (kGdpK * (1 + n) + kScanRec + n * kScanBlkRows) * sizeof(float) + 2 * kScanStages * 8;
        bk::launch_pdl(kernel, grid, dim3((kScanBlkWarps + 1) * 32), smem, st, conv, ab, ld_ab, state, state_out, rows, s.heads, out);
    };
    switch (s.n) {
    case 1: go(gdp_scan_prompt_kernel<1>, 1); break;
    case 2: go(gdp_scan_prompt_kernel<2>, 2); break;
    case 3: go(gdp_scan_prompt_kernel<3>, 3); break;
    case 4: go(gdp_scan_prompt_kernel<4>, 4); break;
    default: throw std::runtime_error("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
    }
    check("gdp_scan_prompt");
}

void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* yq, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_kernel, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
        (hipStream_t) stream, x, gate, ld, w, eps, s.heads, y, static_cast<Q81*>(yq));
    check("gdp_gate_norm");
}

}  // namespace basalt::models::mistral5
