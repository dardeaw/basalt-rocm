// src/kernels/cuda/window_gemm_f8.cu - the decode window products against FP8 E4M3 (window_gemm_sliced.cuh), BF16 and Q8
// matrices (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"
#include "window_gemm_sliced.cuh"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int RS = 64, CH = 128, ST = 4, MW = 1;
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
    // gfx1100 (RDNA3) caps dynamic shared memory per block at 64 KiB: make_sliced<8, 8> needs 72 KiB and its
    // occupancy query fails there. The row sums are identical across the NT column, so step columns down.
    static const int max_smem = [] {
        int dev = 0, v = 1 << 30;
        if (hipGetDevice(&dev) == hipSuccess) hipDeviceGetAttribute(&v, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
        return v;
    }();
    const int row = kw > 4 ? 2 : kw > 2 ? 1 : 0;
    int col = nt > 4 ? 3 : nt > 2 ? 2 : nt > 1 ? 1 : 0;
    while (col > 0 && k[row][col].smem > max_smem) --col;
    return k[row][col];
}

const Kernel& bf16(int nt) {
    constexpr int B = (int) Format::Bf16;
    // gfx1100 (RDNA3) gives a workgroup 64 KiB of LDS: the 4-stage build asks for exactly 64 KiB of dynamic
    // shared, and the kernel's static shared (last, xchg) pushes the total over the allowance, which the
    // runtime rejects. Three stages (48 KiB dynamic) fits; only the staging overlap shrinks.
    static const bool tight_smem = [] {
        int dev = 0, v = 1 << 30;
        if (hipGetDevice(&dev) == hipSuccess) hipDeviceGetAttribute(&v, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
        return v <= ST * RS * 2 * CH;
    }();
    static const Kernel k1 = make_kernel<B, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<B, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<B, RS, 1, CH, ST, 2, MW, 2>(), k8 = make_kernel<B, RS, 1, CH, ST, 2, MW, 4>();
    static const Kernel s1 = make_kernel<B, RS, 1, CH, 3, 1, MW>(), s2 = make_kernel<B, RS, 1, CH, 3, 2, MW>(),
                        s4 = make_kernel<B, RS, 1, CH, 3, 2, MW, 2>(), s8 = make_kernel<B, RS, 1, CH, 3, 2, MW, 4>();
    if (tight_smem) return nt > 4 ? s8 : nt > 2 ? s4 : nt > 1 ? s2 : s1;
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& q8(int nt) {
    constexpr int Q = (int) Format::Q8;
    static const Kernel k1 = make_kernel<Q, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<Q, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<Q, RS, 1, CH, ST, 2, MW, 2>(), k8 = make_kernel<Q, RS, 1, CH, ST, 2, MW, 4>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
