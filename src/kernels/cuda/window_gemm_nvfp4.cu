// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

const Kernel& nvfp4(int nt) {
    static const Kernel k1 = make_kernel<F, 64, 1, CH, ST, 1, MW>(), k2 = make_kernel<F, 64, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<F, 64, 1, CH, ST, 4, MW>(), k8 = make_kernel<F, 64, 1, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_sm121(int nt) {
    // 13,824 B smem (4 blocks/SM on sm_121 vs 2 for CH=256, ST=4), eliminating 48/64-tile wave tails on 48 SMs.
    static const Kernel k1 = make_kernel<F, 64, 1, 128, 3, 1, MW>(), k2 = make_kernel<F, 64, 1, 128, 3, 2, MW>(),
                        k4 = make_kernel<F, 64, 1, 128, 3, 4, MW>(), k8 = make_kernel<F, 64, 1, 128, 3, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_swiglu(int nt) {
    static const Kernel k1 = make_kernel<F, 32, 2, CH, ST, 1, MW>(), k2 = make_kernel<F, 32, 2, CH, ST, 2, MW>(),
                        k4 = make_kernel<F, 32, 2, CH, ST, 4, MW>(), k8 = make_kernel<F, 32, 2, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
