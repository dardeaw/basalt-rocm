#include "hip/hip_runtime.h"
// include/basalt/kernels/sparse_down.hpp - a decode window's products after a squared ReLU, whose inputs are mostly zero
// (ROCm): a copy of the matrix by columns, of which a product reads only the columns some input row needs. The results are
// the bits of the row-major kernels (gfx12_decode.cuh).
#pragma once

#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

inline constexpr int kSparseCols = 4;   // input rows of one launch: more leave too few columns out

/// An MXFP8 matrix [n_out][n_in] by columns: n_in a multiple of 512, n_out of 128.
size_t sparse_mxfp8_bytes(int n_in, int n_out);
void sparse_mxfp8_pack(const void* weights, int n_in, int n_out, void* cols, void* stream);
/// y[c * n_out + r] = native_mxfp8_mmvq's, kSparseCols rows a launch.
void sparse_mxfp8_mmvq(const void* cols, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// The down rows of an MXFP4 expert by columns (n_ff a multiple of 512, n_embd of 256).
bool sparse_expert_usable(const NativeExpertLayout& L);
size_t sparse_expert_bytes(const NativeExpertLayout& L);
/// Experts [0, n_expert) of a layer's device table `tab` (every one on the card) into cols + e * sparse_expert_bytes.
void sparse_expert_pack(const NativeExpertLayout& L, const unsigned long long* tab, int n_expert, void* cols, void* stream);
/// The down products of native_expert_grouped out of L.down_cols (the layer's copies), L.pair_ids a pair's expert.
void sparse_expert_down(const NativeExpertLayout& L, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                        int64_t grid_groups, const void* hq, float* out, void* stream);

}  // namespace basalt::kernels
