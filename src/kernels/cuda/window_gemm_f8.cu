// src/kernels/cuda/window_gemm_f8.cu - the decode window products against FP8 E4M3 (window_gemm_sliced.cuh), BF16 and Q8
// matrices (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"
#include "window_gemm_sliced.cuh"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int RS = 64, CH = 128, MW = 1;
#ifdef BASALT_GFX11
// RDNA3 LDS opt-in is 64 KiB: ST=4 would need 64 KiB exactly (rejected by hipOccupancy).
constexpr int ST = 3;
#else
constexpr int ST = 4;
#endif
}

template <int KW, int NT> Kernel make_sliced() {
    // the stages change only the overlap, never the sums: two where few wide blocks stream short slices
    constexpr int KB = 1, SST = KW == 8 && NT <= 2 ? 2 : 1;
    using SC = SlicedCfg<KW, KB, NT, SST>;
    Kernel k;
    k.fn = wgemm_sliced_kernel<KW, KB, NT, SST>;
    k.threads = SC::kThreads;
    k.smem = SC::kSmem;
    k.rs = 16;
    k.ch = SC::kGroupK;
    return k;
}

const Kernel& f8(int kw, int nt) {
    static const Kernel k[3][4] = {{make_sliced<2, 1>(), make_sliced<2, 2>(), make_sliced<2, 4>(), make_sliced<2, 8>()},
                                   {make_sliced<4, 1>(), make_sliced<4, 2>(), make_sliced<4, 4>(), make_sliced<4, 8>()},
                                   {make_sliced<8, 1>(), make_sliced<8, 2>(), make_sliced<8, 4>(), make_sliced<8, 8>()}};
#ifdef BASALT_GFX11
// KW=8 stages need 73 KiB LDS, over the RDNA3 64 KiB opt-in.
    kw = kw > 4 ? 4 : kw;
#endif
    return k[kw > 4 ? 2 : kw > 2 ? 1 : 0][nt > 4 ? 3 : nt > 2 ? 2 : nt > 1 ? 1 : 0];
}

const Kernel& bf16(int nt) {
    constexpr int B = (int) Format::Bf16;
#ifdef BASALT_GFX11
    // RDNA3 LDS opt-in is 64 KiB: NM=2 would need 128 KiB and hipOccupancy rejects it.
    static const Kernel k1 = make_kernel<B, RS, 1, CH, ST, 1, MW>();
    return k1;
#else
    static const Kernel k1 = make_kernel<B, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<B, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<B, RS, 1, CH, ST, 2, MW, 2>(), k8 = make_kernel<B, RS, 1, CH, ST, 2, MW, 4>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
#endif
}

const Kernel& q8(int nt) {
    constexpr int Q = (int) Format::Q8;
#ifdef BASALT_GFX11
    // RDNA3 LDS opt-in is 64 KiB: NM=2 would need 128 KiB and hipOccupancy rejects it.
    static const Kernel k1 = make_kernel<Q, RS, 1, CH, ST, 1, MW>();
    return k1;
#else
    static const Kernel k1 = make_kernel<Q, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<Q, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<Q, RS, 1, CH, ST, 2, MW, 2>(), k8 = make_kernel<Q, RS, 1, CH, ST, 2, MW, 4>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
#endif
}

}  // namespace basalt::kernels::wgemm::detail
