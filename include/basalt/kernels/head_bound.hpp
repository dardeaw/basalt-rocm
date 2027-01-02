#include "hip/hip_runtime.h"
// include/basalt/kernels/head_bound.hpp - the argmax of an MXFP8 head without reading all of it (ROCm): a 4-bit copy of its
// rows scores every token, a bound on each row's error keeps the tokens that can still be the largest, and those are scored by
// native_mxfp8_mmvq_rows. The pick is the full head's (the lowest id on a tie).
//
// The bound: |w . x - w4 . x| <= |w - w4| |x| (Cauchy-Schwarz), |w - w4| stored a row with a margin for the rounding of both
// sums. The threshold is the exact logit of the best token of the copy.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

inline constexpr int kBoundCols = 8;      // activation rows of one call
inline constexpr int kBoundCap = 16384;    // candidates a row; past them its pick is -1 and the caller runs the full head

/// n_in 3072 or 4096, n_rows a multiple of 32.
bool head_bound_supported(int n_in, int64_t n_rows);
size_t head_bound_bytes(int n_in, int64_t n_rows);
size_t head_bound_scratch_bytes(int64_t n_rows);
void head_bound_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* copy, void* stream);
/// pick[c] for c < ncols q8_1 columns; `scores` holds ncols * n_rows floats of scratch.
void head_bound_top1(const void* copy, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows, int ncols,
                     float* scores, void* scratch, int32_t* pick, void* stream);

}  // namespace basalt::kernels
