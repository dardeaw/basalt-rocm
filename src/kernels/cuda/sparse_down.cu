#include "hip/hip_runtime.h"
// src/kernels/cuda/sparse_down.cu - see include/basalt/kernels/sparse_down.hpp.
#include "basalt/kernels/sparse_down.hpp"
#include "basalt/log.hpp"
#include "gfx12_decode.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
#if defined(BASALT_ROCM)
namespace {

constexpr int kLanes = 32;

__device__ __forceinline__ uint32_t uni(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }

// A uniform word through the scalar cache: an input's codes do not queue behind the weights' reads.
__device__ __forceinline__ uint32_t sld(const void* p) { return *(const __attribute__((address_space(4))) uint32_t*) p; }

// Bit i: byte i of v is not zero.
__device__ __forceinline__ uint32_t nonzero4(uint32_t v) {
    const uint32_t m = ((((v & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | v) >> 7) & 0x01010101u;
    return (m * 0x01020408u) >> 24 & 15u;
}

// 8 waves' partial sums of a row in g12_sum8's order.
__device__ __forceinline__ float sum_slots(const float* s, int stride) {
    const auto v = [&](int i) { return s[i * stride]; };
    return ((v(0) + v(4)) + (v(2) + v(6))) + ((v(1) + v(5)) + (v(3) + v(7)));
}

// ---- MXFP8: 32 columns a block, [n_out] scales then [32][n_out] codes ----

__global__ void __launch_bounds__(256) sparse_mxfp8_pack_kernel(const uint8_t* __restrict__ w, int n_in, int n_out,
                                                                uint8_t* __restrict__ cols) {
    const int b = blockIdx.x;   // a 32-column block
    const size_t rb = (size_t) (n_in / 128) * 132;
    uint8_t* o = cols + (size_t) b * 33 * n_out;
    for (int i = threadIdx.x; i < 33 * n_out; i += blockDim.x) {
        const int t = i / n_out - 1, r = i % n_out;
        const uint8_t* p = w + (size_t) r * rb + (size_t) (b >> 2) * 132;
        o[i] = t < 0 ? p[b & 3] : p[4 + 32 * (b & 3) + t];
    }
}

// Block (x, g): 128 rows, 4 a lane, of the 128-column blocks g, g + 4, ...; wave q: columns 16 q .. + 15 of each (the lanes of the
// row-major kernel). P: [c][4][n_out] the sums of the 4 g.
template <int NC>
__global__ void __launch_bounds__(256) sparse_mxfp8_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                                float* __restrict__ P, int n_in, int n_out) {
    __shared__ float sh[8][128];
    struct Read {
        uint32_t need, s, w[16];
        float x[NC][16];
    };
    const int lane = threadIdx.x & 31, q = (int) uni(threadIdx.x >> 5), nb = n_in / 128;
    const int r0 = (int) blockIdx.x * 128 + 4 * lane;
    const size_t bs = (size_t) 33 * n_out, xw = (size_t) nb * 36;
    float acc[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[c][r] = 0.0f;
    const auto read = [&](Read& k, int b) {
        k.need = 0;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint32_t* p = X + (size_t) c * xw + 9 * (4 * b + (q >> 1));
            const float d = __half2float(__ushort_as_half((uint16_t) sld(p)));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t u = sld(p + 1 + 4 * (q & 1) + i);
                k.need |= nonzero4(u) << (4 * i);
#pragma unroll
                for (int l = 0; l < 4; ++l) k.x[c][4 * i + l] = (float) (int8_t) (u >> (8 * l)) * d;
            }
        }
        if (k.need == 0) return;
        const uint8_t* p = W + (size_t) (4 * b + (q >> 1)) * bs + r0;
        k.s = *reinterpret_cast<const uint32_t*>(p);
        p += (size_t) (1 + 16 * (q & 1)) * n_out;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (k.need >> i & 1u) k.w[i] = *reinterpret_cast<const uint32_t*>(p + (size_t) i * n_out);
    };
    const auto add = [&](const Read& k, float (&a)[NC][4]) {
        if (k.need == 0) return;
        float t[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < 4; ++r) t[c][r] = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (!(k.need >> i & 1u)) continue;
            float v[4];
            g12_e4m3x4(k.w[i], v);
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int r = 0; r < 4; ++r) t[c][r] = fmaf(v[r], k.x[c][i], t[c][r]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float s = g12_scale(k.s >> (8 * r) & 255u);
#pragma unroll
            for (int c = 0; c < NC; ++c) a[c][r] = fmaf(s, t[c][r], a[c][r]);
        }
    };
    Read k;
    for (int b = blockIdx.y; b < nb; b += 4) {
        read(k, b);
        add(k, acc);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sh[q][4 * lane + r] = acc[c][r];
        __syncthreads();
        if (threadIdx.x < 128)
            P[(size_t) (4 * c + blockIdx.y) * n_out + (size_t) blockIdx.x * 128 + threadIdx.x] = sum_slots(&sh[0][threadIdx.x], 128);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) sparse_mxfp8_sum_kernel(const float* __restrict__ P, float* __restrict__ Y, int n_out) {
    for (int r = (int) blockIdx.x * 256 + threadIdx.x; r < n_out; r += gridDim.x * 256) {
        const auto v = [&](int g) { return P[(size_t) (4 * blockIdx.y + g) * n_out + r]; };
        Y[(size_t) blockIdx.y * n_out + r] = (v(0) + v(1)) + (v(2) + v(3));
    }
}

// ---- MXFP4 experts: 32 columns a block, [n_embd] scales then [32][n_embd / 2] code pairs (rows r, r + 1 a byte) ----

__global__ void __launch_bounds__(256) sparse_expert_pack_kernel(const unsigned long long* __restrict__ tab, size_t down_off,
                                                                 size_t d_row, int n_out, int nb, size_t stride,
                                                                 uint8_t* __restrict__ cols) {
    const int e = blockIdx.y, b = blockIdx.x;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(tab[e]) + down_off + (size_t) b * 17;
    uint8_t* o = cols + (size_t) e * stride + (size_t) b * 17 * n_out;
    const int half = n_out / 2;
    for (int i = threadIdx.x; i < 17 * n_out; i += blockDim.x) {
        if (i < n_out) {
            o[i] = w[(size_t) i * d_row];
            continue;
        }
        const int t = (i - n_out) / half, r = 2 * ((i - n_out) % half), sh = t < 16 ? 0 : 4;
        const uint8_t *p = w + (size_t) r * d_row + 1 + (t & 15), *p1 = p + d_row;
        o[i] = (uint8_t) ((*p >> sh & 15) | (*p1 >> sh & 15) << 4);
    }
    (void) nb;
}

typedef short S2 __attribute__((ext_vector_type(2)));

// Block (x, g): 256 rows of each of group g's entries, 8 a lane; wave q: the 32-column blocks q, q + 8, ... An entry at a time:
// two entries' inputs share few columns, and more registers would leave fewer waves.
__global__ void __launch_bounds__(256) sparse_expert_down_kernel(const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const int32_t* __restrict__ ent, const uint8_t* __restrict__ xq,
                                                                 const uint8_t* __restrict__ cols, size_t stride,
                                                                 const int32_t* __restrict__ ids, int n_out, int NB,
                                                                 float* __restrict__ out) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ float sh[8][256];
    struct Read {
        uint32_t need, s[2], w[32], x[8];
        float d;
    };
    const int lane = threadIdx.x & 31, q = (int) uni(threadIdx.x >> 5), R0 = (int) blockIdx.x * 256;
    const size_t bs = (size_t) 17 * n_out;
    const auto read = [&](Read& k, const uint8_t* W, const uint8_t* X, int b) {
        const uint8_t* x = X + (size_t) b * 36;
        k.d = 0.5f * __half2float(__ushort_as_half((uint16_t) sld(x)));   // the codes are doubled
        k.need = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            k.x[i] = sld(x + 4 + 4 * i);
            k.need |= nonzero4(k.x[i]) << (4 * i);
        }
        if (k.need == 0) return;
        const uint8_t* p = W + (size_t) b * bs;
        const uint32_t* s = reinterpret_cast<const uint32_t*>(p + R0 + 8 * lane);
        k.s[0] = s[0], k.s[1] = s[1];
        p += n_out + R0 / 2 + 4 * lane;
#pragma unroll
        for (int i = 0; i < 32; ++i)
            if (k.need >> i & 1u) k.w[i] = *reinterpret_cast<const uint32_t*>(p + (size_t) i * (n_out / 2));
    };
    const auto add = [&](const Read& k, float (&acc)[8]) {
        if (k.need == 0) return;
        int s[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) s[r] = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // 16 columns' products of at most 12 x 127 fit in 16 bits
            S2 t[4] = {S2{0, 0}, S2{0, 0}, S2{0, 0}, S2{0, 0}};
#pragma unroll
            for (int i = 16 * h; i < 16 * h + 16; ++i) {
                if (!(k.need >> i & 1u)) continue;
                const uint32_t lo = g12_e2m1x2(k.w[i]), hi = g12_e2m1x2(k.w[i] >> 4);   // rows 0 2 4 6, rows 1 3 5 7
                const S2 a = __builtin_bit_cast(S2, lo), b = __builtin_bit_cast(S2, hi);
                const S2 v[4] = {(S2) (a << (short) 8) >> (short) 8, (S2) (b << (short) 8) >> (short) 8, a >> (short) 8,
                                 b >> (short) 8};   // rows (0 4) (1 5) (2 6) (3 7)
                const short x = (short) (int8_t) (k.x[i >> 2] >> (8 * (i & 3)));
#pragma unroll
                for (int j = 0; j < 4; ++j) t[j] += v[j] * S2{x, x};
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) s[j] += t[j][0], s[j + 4] += t[j][1];
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = fmaf(g12_scale(k.s[r >> 2] >> (8 * (r & 3)) & 255u) * k.d, (float) s[r], acc[r]);
    };
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const uint8_t* W = cols + (size_t) ids[ent[e0]] * stride;
        for (int e = e0; e < e1; ++e) {
            const uint8_t* X = xq + (size_t) e * NB * 36;
            float acc[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            Read k[2];   // the reads of two blocks go out together
            for (int b = q; b < NB; b += 16) {   // NB is a multiple of 16
                read(k[0], W, X, b);
                read(k[1], W, X, b + 8);
                add(k[0], acc);
                add(k[1], acc);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) sh[q][8 * lane + r] = acc[r];
            __syncthreads();
            out[(size_t) ent[e] * n_out + R0 + threadIdx.x] = sum_slots(&sh[0][threadIdx.x], 256);
            __syncthreads();
        }
    }
}

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e == hipSuccess) return;
    basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(e));
    std::exit(1);
}

}  // namespace

static size_t part_at(int n_in, int n_out) { return (((size_t) 33 * n_out * (n_in / 32)) + 255) & ~(size_t) 255; }   // the sums' scratch, behind the columns
size_t sparse_mxfp8_bytes(int n_in, int n_out) { return part_at(n_in, n_out) + (size_t) 4 * kSparseCols * n_out * 4; }

void sparse_mxfp8_pack(const void* weights, int n_in, int n_out, void* cols, void* stream) {
    sparse_mxfp8_pack_kernel<<<(unsigned) (n_in / 32), 256, 0, (hipStream_t) stream>>>((const uint8_t*) weights, n_in, n_out,
                                                                                       (uint8_t*) cols);
    check("sparse_mxfp8_pack");
}

void sparse_mxfp8_mmvq(const void* cols, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    for (; ncols > kSparseCols; ncols -= kSparseCols) {
        sparse_mxfp8_mmvq(cols, x_q8_1, y, n_in, n_out, kSparseCols, stream);
        x_q8_1 = (const uint8_t*) x_q8_1 + (size_t) kSparseCols * (n_in / 32) * 36, y += (size_t) kSparseCols * n_out;
    }
    float* part = (float*) ((uint8_t*) const_cast<void*>(cols) + part_at(n_in, n_out));
    const auto go = [&](auto nc) {
        sparse_mxfp8_mmvq_kernel<decltype(nc)::value><<<dim3((unsigned) (n_out / 128), 4), 256, 0, (hipStream_t) stream>>>(
            (const uint8_t*) cols, (const uint32_t*) x_q8_1, part, n_in, n_out);
    };
    if (ncols == 1) go(std::integral_constant<int, 1>{});
    else if (ncols == 2) go(std::integral_constant<int, 2>{});
    else if (ncols == 3) go(std::integral_constant<int, 3>{});
    else go(std::integral_constant<int, 4>{});
    sparse_mxfp8_sum_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) ncols), 256, 0, (hipStream_t) stream>>>(part, y, n_out);
    check("sparse_mxfp8_mmvq");
}

bool sparse_expert_usable(const NativeExpertLayout& L) {
    return L.d_type == 39 && L.relu2_cap > 0.0f && L.n_ff % 512 == 0 && L.n_embd % 256 == 0;
}

size_t sparse_expert_bytes(const NativeExpertLayout& L) { return (size_t) 17 * L.n_embd * (L.n_ff / 32); }

void sparse_expert_pack(const NativeExpertLayout& L, const unsigned long long* tab, int n_expert, void* cols, void* stream) {
    const int nb = (int) (L.n_ff / 32);
    sparse_expert_pack_kernel<<<dim3((unsigned) nb, (unsigned) n_expert), 256, 0, (hipStream_t) stream>>>(
        tab, L.down_off, L.d_row, (int) L.n_embd, nb, sparse_expert_bytes(L), (uint8_t*) cols);
    check("sparse_expert_pack");
}

void sparse_expert_down(const NativeExpertLayout& L, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                        int64_t grid_groups, const void* hq, float* out, void* stream) {
    sparse_expert_down_kernel<<<dim3((unsigned) (L.n_embd / 256), (unsigned) grid_groups), 256, 0, (hipStream_t) stream>>>(
        grp_start, n_groups, ent_dst, (const uint8_t*) hq, (const uint8_t*) L.down_cols, sparse_expert_bytes(L), L.pair_ids,
        (int) L.n_embd, (int) (L.n_ff / 32), out);
    check("sparse_expert_down");
}
#endif

}  // namespace basalt::kernels
