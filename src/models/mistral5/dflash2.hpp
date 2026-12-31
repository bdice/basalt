// src/models/mistral5/dflash2.hpp - DFlash 2 parallel block drafter for Mistral 5 Nano.
//
// Reads a packed DFlash 2 section (`meta.dflash2` + `dflash2` section, either inside the main .basalt pack or from a
// standalone sidecar pack pointed to by MISTRAL5_DFLASH2). Verification stays 100% exact on the target model (0 ULP).
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Geometry;
struct Mx8;

struct Dflash2Config {
    int layers = 0;
    int block = 16;
    int mask_id = 0;
    int window = 2048;
    int n_head = 16;
    int n_kv = 2;
    int head_dim = 128;
    int ff = 6144;
    int conv_group = 16;
    int rank = 256;
    int top_k = 32;
    float theta = 100000.0f;
    float eps = 1e-6f;
    bool causal = true;
    std::vector<int> targets;   ///< target sublayer indices (e.g. [5, 21, 39, 57, 72])
};

class Dflash2Model {
public:
    struct Mat {
        const uint8_t* w = nullptr;
        const float* scale = nullptr;
        kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        const float *attn_norm = nullptr, *post_norm = nullptr;
        const float *q_norm = nullptr, *k_norm = nullptr;
        const float *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring {
        uint16_t* k = nullptr;
        uint16_t* v = nullptr;
    };

    Dflash2Model() = default;
    ~Dflash2Model();
    Dflash2Model(const Dflash2Model&) = delete;
    Dflash2Model& operator=(const Dflash2Model&) = delete;

    /// Loads DFlash 2 weights from a standalone sidecar .basalt file or from a section inside `main_file`.
    bool load_file(const std::string& path, const Geometry& g, std::string& err);
    bool load_from(const core::ModelFile& file, const Geometry& g, std::string& err);

    const Dflash2Config& cfg() const { return c_; }
    int block() const { return c_.block; }
    int max_drafts() const { return c_.block - 1; }
    int cap() const { return cap_; }
    int n_embd() const { return n_embd_; }
    int n_targets() const { return (int) c_.targets.size(); }

    /// Maps a Mistral 5 sublayer index (0..71, or 72 for final readout) to tap slot 0..NT-1, or -1.
    int tap_slot(int layer) const;

    /// Allocates one session's FP16 KV rings + window tap buffer + deferred staging buffer.
    static constexpr int kStageCap = 256;
    bool init_session_rings(std::vector<Ring>& rings, uint16_t*& taps_win, uint16_t*& taps_stage, int max_win_rows,
                            std::vector<void*>& bufs, std::string& err) const;

    /// Packs `rows` rows of FP32 or BF16 activations into tap slot `slot` of `dst_taps` (`[rows_cap][NT][E]` BF16).
    void tap_f32(uint16_t* dst_taps, int dst_row0, int slot, const float* src_f32, int rows, cudaStream_t s) const;
    void tap_bf16(uint16_t* dst_taps, int dst_row0, int slot, const uint16_t* src_bf16, int rows, cudaStream_t s) const;

    /// Shared prompt-tail tap staging buffer (`[kPromptCap][NT][E]` BF16).
    static constexpr int kPromptCap = 2048;
    uint16_t* prompt_taps() const { return taps_prompt_; }

    /// Commits `rows` rows of concatenated BF16 taps `[rows][NT * E]` into `rings` at positions `[pos0, pos0 + rows)`.
    void commit(const uint16_t* taps_bf16, int rows, int64_t pos0, const std::vector<Ring>& rings, cudaStream_t s) const;

    /// Runs one B-token DFlash 2 parallel draft block after `anchor` at `pos`, writing `B-1` draft ids & confidences
    /// into pinned host buffers (`h_ids()`, `h_conf()`). Captures a CUDA graph into `graph` when `min_pos` permits.
    bool draft_begin(int32_t anchor, int64_t pos, int64_t min_pos, const std::vector<Ring>& rings,
                     const uint16_t* embd_dev, const void* head_screen, const Mx8& draft_head,
                     const int32_t* draft_map, const kernels::CandidateDraw& draw,
                     core::CapturedGraph& graph, bool& graph_warm, bool& graph_disabled,
                     cudaStream_t s, std::string& err) const;

    const int32_t* h_ids() const { return h_ids_; }
    const float* h_conf() const { return h_conf_; }

private:
    void* dev(size_t bytes, bool& ok);
    void gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              cudaStream_t s) const;

    Dflash2Config c_;
    int n_embd_ = 0;
    int n_vocab_ = 0;
    int cap_ = 0;
    int att_cells_ = 0;

    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;
    Mat fc_{};
    Mat sel_h_{};
    const float* hidden_norm_ = nullptr;
    const float* norm_ = nullptr;
    const uint16_t* pred_ = nullptr;
    const uint16_t* succ_ = nullptr;
    std::vector<Layer> L_;

    // Shared single-stream scratch (one call at a time on Model::stream()).
    uint16_t* taps_prompt_ = nullptr;
    void* act_ = nullptr;
    float* x_ = nullptr;
    float* xn_ = nullptr;
    float* dyn_ = nullptr;
    float* q_ = nullptr;
    float* qo_ = nullptr;
    float* kb_ = nullptr;
    float* vb_ = nullptr;
    float* tmp_ = nullptr;
    float* g_ = nullptr;
    float* u_ = nullptr;
    float* att_scr_ = nullptr;
    float* selh_ = nullptr;
    void* hq_ = nullptr;
    float* lp_ = nullptr;
    void* screen_scr_ = nullptr;
    int32_t* tok_ = nullptr;   ///< [B + 3 * B] (tokens then 3*B positions)
    int32_t* commit_pos_ = nullptr;   ///< [3 * kCommitChunk]
    int32_t* ids_ = nullptr;
    float* conf_ = nullptr;
    kernels::wgemm::Workspace ws_{};

    int32_t* h_meta_ = nullptr;        ///< pinned [B + 3 * B]
    int32_t* h_commit_pos_ = nullptr;  ///< pinned [3 * kCommitChunk]
    int32_t* h_ids_ = nullptr;         ///< pinned [B - 1]
    float* h_conf_ = nullptr;          ///< pinned [B - 1]

    static constexpr int kCommitChunk = 64;
};

}  // namespace basalt::models::mistral5
