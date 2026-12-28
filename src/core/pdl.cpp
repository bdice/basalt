// src/core/pdl.cpp - which kernels can start before the one ahead of them has finished (kernels/pdl.hpp).
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

namespace basalt::kernels {

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
bool pdl_kernel_ok(const void* func) {
    struct Entry {
        const void* func;
        int dev;
        bool ok;
    };
    static thread_local Entry cache[64]{};
    const size_t idx = ((reinterpret_cast<uintptr_t>(func) >> 4) ^ (reinterpret_cast<uintptr_t>(func) >> 10)) & 63u;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cache[idx].func == func && cache[idx].dev == dev) return cache[idx].ok;
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, bool> known;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock(mu);
        const auto key = std::make_pair(func, dev);
        const auto it = known.find(key);
        if (it != known.end()) {
            ok = it->second;
        } else {
            int major = 0;
            cudaFuncAttributes fa{};
            ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9;
            if (ok) {
                if (cudaFuncGetAttributes(&fa, func) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                } else {
                    ok = fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
                }
            }
            known[key] = ok;
        }
    }
    cache[idx] = {func, dev, ok};
    return ok;
}
#endif

}  // namespace basalt::kernels
