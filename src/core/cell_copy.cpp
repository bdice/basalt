// src/core/cell_copy.cpp - a plan of cell copies run on the card (cell_copy.hpp).
#include "basalt/core/cell_copy.hpp"

namespace basalt::core {

void CellCopyPlan::add_stream(int device, cudaStream_t stream) {
    for (const Stream& s : streams_)
        if (s.device == device && s.stream == stream) return;
    streams_.push_back({device, stream});
}

void CellCopyPlan::rows(void* to, const void* from, size_t row_bytes, int64_t positions, int64_t to_pitch, int64_t from_pitch,
                        int device, cudaStream_t to_stream, cudaStream_t from_stream) {
    spans_.push_back({to, from, {row_bytes, positions, to_pitch, from_pitch}, device, to_stream});
    add_stream(device, to_stream);
    add_stream(device, from_stream);
}

void CellCopyPlan::contiguous(void* to, const void* from, size_t bytes, int device, cudaStream_t to_stream, cudaStream_t from_stream) {
    rows(to, from, bytes, bytes == 0 ? 0 : 1, 0, 0, device, to_stream, from_stream);
}

bool CellCopyPlan::valid(std::string& err) const {
    for (const Stream& s : streams_)
        if (s.device < 0) {
            err = "a positional cache copy has no device";
            return false;
        }
    for (const Span& s : spans_)
        if (!s.layout.valid(s.to, s.from)) {
            err = "a positional cache copy has invalid or overlapping rows";
            return false;
        }
    return true;
}

bool CellCopyPlan::drain(std::string& err) const {
    bool ok = true;
    for (const Stream& s : streams_) {
        const OnDevice on(s.device);
        const cudaError_t e = selected(s.device);
        const cudaError_t waited = e == cudaSuccess ? cudaStreamSynchronize(s.stream) : e;
        if (waited != cudaSuccess) {
            if (ok) err = "draining positional caches: " + std::string(cudaGetErrorString(waited));
            ok = false;
        }
    }
    return ok;
}

bool CellCopyPlan::copy(std::string& err) const {
    if (!valid(err)) return false;
    bool ok = true;
#if CUDART_VERSION >= 13000
    // Batch independent contiguous D2D spans sharing the same (device, stream) into one cudaMemcpyBatchAsync call
    // with default flags (keep SM D2D bandwidth rather than forcing PreferOverlapWithCompute CE).
    std::vector<void*> b_dst;
    std::vector<const void*> b_src;
    std::vector<size_t> b_sz;
    int b_dev = -1;
    cudaStream_t b_stream = nullptr;
    const auto flush_batch = [&]() -> bool {
        if (b_dst.empty()) return true;
        const OnDevice on(b_dev);
        cudaError_t e = selected(b_dev);
        if (e == cudaSuccess) {
            if (b_dst.size() == 1) {
                e = cudaMemcpyAsync(b_dst[0], b_src[0], b_sz[0], cudaMemcpyDeviceToDevice, b_stream);
            } else {
                cudaMemcpyAttributes attr{};
                attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                size_t attr_idx = 0;
                e = cudaMemcpyBatchAsync(b_dst.data(), b_src.data(), b_sz.data(), b_dst.size(), &attr, &attr_idx, 1, b_stream);
            }
        }
        b_dst.clear();
        b_src.clear();
        b_sz.clear();
        if (e != cudaSuccess) {
            err = "copying positional caches: " + std::string(cudaGetErrorString(e));
            ok = false;
            return false;
        }
        return true;
    };
#endif
    for (const Span& s : spans_) {
        if (s.layout.positions == 0) continue;
        const size_t to_pitch = s.layout.pitch(s.layout.to_pitch), from_pitch = s.layout.pitch(s.layout.from_pitch);
#if CUDART_VERSION >= 13000
        if (to_pitch == s.layout.row_bytes && from_pitch == s.layout.row_bytes) {
            if (!b_dst.empty() && (s.device != b_dev || s.stream != b_stream)) {
                if (!flush_batch()) break;
            }
            b_dev = s.device;
            b_stream = s.stream;
            b_dst.push_back(s.to);
            b_src.push_back(s.from);
            b_sz.push_back((size_t) s.layout.positions * s.layout.row_bytes);
            continue;
        }
        if (!flush_batch()) break;
#endif
        const OnDevice on(s.device);
        cudaError_t e = selected(s.device);
        if (e == cudaSuccess) {
            if (to_pitch == s.layout.row_bytes && from_pitch == s.layout.row_bytes)
                e = cudaMemcpyAsync(s.to, s.from, (size_t) s.layout.positions * s.layout.row_bytes,
                                    cudaMemcpyDeviceToDevice, s.stream);
            else
                e = cudaMemcpy2DAsync(s.to, to_pitch, s.from, from_pitch, s.layout.row_bytes,
                                      (size_t) s.layout.positions, cudaMemcpyDeviceToDevice, s.stream);
        }
        if (e != cudaSuccess) {
            err = "copying positional caches: " + std::string(cudaGetErrorString(e));
            ok = false;
            break;
        }
    }
#if CUDART_VERSION >= 13000
    if (ok) (void) flush_batch();
#endif
    std::string waited;
    if (!drain(waited)) {
        if (ok) err = std::move(waited);
        ok = false;
    }
    return ok;
}

cudaError_t CellCopyPlan::selected(int device) {
    int current = -1;
    const cudaError_t e = cudaGetDevice(&current);
    return e != cudaSuccess ? e : current == device ? cudaSuccess : cudaErrorInvalidDevice;
}

}  // namespace basalt::core
