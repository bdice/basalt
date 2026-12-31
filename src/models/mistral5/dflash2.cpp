// src/models/mistral5/dflash2.cpp - DFlash 2 parallel block drafter for Mistral 5 Nano.
#include "models/mistral5/dflash2.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/model.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

namespace {

int json_int(const core::Json& m, const char* k, bool& ok) {
    const core::Json* v = m.get(k);
    if (!v || v->type != core::Json::Type::Int || v->u > (uint64_t) INT_MAX) {
        ok = false;
        return 0;
    }
    return v->neg ? -(int) v->u : (int) v->u;
}

bool json_span(const core::Json* t, uint64_t want, uint64_t sec_bytes, uint64_t& off) {
    if (!t || !t->is_object()) return false;
    const core::Json* o = t->get("offset");
    const core::Json* b = t->get("bytes");
    if (!o || !b || o->type != core::Json::Type::Int || b->type != core::Json::Type::Int || o->neg || b->neg)
        return false;
    if (b->u != want || o->u > sec_bytes || sec_bytes - o->u < want) return false;
    off = o->u;
    return true;
}

}  // namespace

Dflash2Model::~Dflash2Model() {
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_commit_pos_) cudaFreeHost(h_commit_pos_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
}

void* Dflash2Model::dev(size_t bytes, bool& ok) {
    void* p = core::device_take(allocs_, bytes, ok);
    if (!p) (void) cudaGetLastError();
    return p;
}

int Dflash2Model::tap_slot(int layer) const {
    for (size_t i = 0; i < c_.targets.size(); ++i)
        if (c_.targets[i] == layer) return (int) i;
    return -1;
}

bool Dflash2Model::load_file(const std::string& path, const Geometry& g, std::string& err) {
    core::ModelFile mf;
    if (!mf.open(path, err)) return false;
    if (!mf.load_meta(err)) return false;
    return load_from(mf, g, err);
}

bool Dflash2Model::load_from(const core::ModelFile& file, const Geometry& g, std::string& err) {
    const core::FileRange sec = file.range("dflash2");
    if (sec.empty()) {
        err = "dflash2: file has no dflash2 section";
        return false;
    }
    const core::Json* d = file.meta().get("dflash2");
    if (!d || !d->is_object()) {
        err = "dflash2: file has no meta.dflash2";
        return false;
    }
    bool ok = true;
    c_.layers = json_int(*d, "layers", ok);
    c_.block = json_int(*d, "block", ok);
    c_.mask_id = json_int(*d, "mask_token_id", ok);
    c_.window = json_int(*d, "window", ok);
    c_.n_head = json_int(*d, "heads", ok);
    c_.n_kv = json_int(*d, "kv_heads", ok);
    c_.head_dim = json_int(*d, "head_dim", ok);
    c_.ff = json_int(*d, "ff", ok);
    c_.conv_group = json_int(*d, "conv_group", ok);
    c_.rank = json_int(*d, "rank", ok);
    c_.top_k = json_int(*d, "top_k", ok);
    const core::Json* th = d->get("rope_theta");
    const core::Json* eps = d->get("eps");
    const core::Json* causal = d->get("causal");
    const core::Json* t = d->get("target_layers");
    if (!ok || !th || !eps || !causal || !t || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a required setting";
        return false;
    }
    c_.theta = (float) th->num();
    c_.eps = (float) eps->num();
    c_.causal = causal->b;
    c_.targets.clear();
    for (const core::Json& x : t->items) c_.targets.push_back((int) x.u);
    if (c_.layers < 1 || c_.block < 2 || c_.block > 32 || c_.head_dim != 128 || c_.n_kv < 1 ||
        c_.n_head % c_.n_kv != 0 || g.n_embd % c_.conv_group != 0 || c_.top_k < 1 ||
        c_.top_k > bk::kLogprobMaxTop || c_.rank < 1 || c_.window < 1 || c_.targets.empty()) {
        err = "dflash2: unsupported drafter shape";
        return false;
    }

    const core::Json* tens = d->get("tensors");
    if (!tens || !tens->is_object()) {
        err = "dflash2: meta.dflash2 has no tensor table";
        return false;
    }

    n_embd_ = g.n_embd;
    n_vocab_ = g.n_vocab;
    cap_ = c_.window + 64;
    const int64_t N = n_embd_;
    const int64_t NT = (int64_t) c_.targets.size();
    const int64_t AQ = (int64_t) c_.n_head * c_.head_dim;
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const int64_t groups = N / c_.conv_group;

    std::vector<uint8_t> host((size_t) sec.bytes);
    if (!core::read_range_at(sec, 0, host.data(), sec.bytes, err)) return false;

    w_ = static_cast<uint8_t*>(dev((size_t) sec.bytes, ok));
    if (!ok || cudaMemcpy(w_, host.data(), (size_t) sec.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2: out of device memory for weights";
        return false;
    }

    auto find_as = [&](const std::string& name, int64_t elems, uint64_t& off, std::string& type) -> bool {
        const core::Json* tj = tens->get(name);
        const core::Json* ty = tj ? tj->get("type") : nullptr;
        type = (ty && ty->is_string()) ? ty->s : "BF16";
        const uint64_t want = type == "BF16"           ? (uint64_t) elems * 2
                              : type == "NVFP4_PLANES" ? (uint64_t) elems / 64 * 36
                                                       : 0;
        if (want == 0 || !json_span(tj, want, sec.bytes, off)) {
            err = "dflash2: tensor " + name + " missing or wrong size/type";
            return false;
        }
        return true;
    };
    auto find_bf16 = [&](const std::string& name, int64_t elems, uint64_t& off) -> bool {
        std::string type;
        if (!find_as(name, elems, off, type)) return false;
        if (type != "BF16") {
            err = "dflash2: tensor " + name + " is not BF16";
            return false;
        }
        return true;
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        if (!err.empty() || !find_bf16(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const auto* src = reinterpret_cast<const uint16_t*>(host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bk::f32_from_bf16(src[i]);
        float* dp = static_cast<float*>(dev((size_t) elems * 4, ok));
        if (!ok || cudaMemcpy(dp, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory for f32 norm";
            return nullptr;
        }
        return dp;
    };
    auto mat = [&](const std::string& name, int64_t rows, int64_t K) -> Mat {
        Mat m;
        uint64_t off = 0;
        std::string type;
        if (!err.empty() || !find_as(name, rows * K, off, type)) return m;
        m.w = w_ + off;
        if (type == "BF16") {
            m.fmt = wg::Format::Bf16;
            return m;
        }
        if (type == "NVFP4_PLANES") {
            const core::Json* sc = tens->get(name)->get("scale");
            if (!sc || !sc->is_number() || !bk::nvfp4p::fits(rows, K)) {
                err = "dflash2: NVFP4 tensor " + name + " lacks scale or bad shape";
                return m;
            }
            const float sv = (float) sc->num();
            float* dp = static_cast<float*>(dev(sizeof(float), ok));
            if (!ok || cudaMemcpy(dp, &sv, sizeof sv, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory for nvfp4 scale";
                return m;
            }
            m.scale = dp;
            m.fmt = wg::Format::Nvfp4;
            return m;
        }
        err = "dflash2: unsupported weight type " + type;
        return m;
    };

    fc_ = mat("fc.weight", N, N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = mat("candidate_selector.hidden_projection.weight", c_.rank, N);
    uint64_t pred_off = 0, succ_off = 0;
    if (!err.empty() || !find_bf16("candidate_selector.predecessor_codebook", (int64_t) n_vocab_ * c_.rank, pred_off) ||
        !find_bf16("candidate_selector.successor_codebook", (int64_t) n_vocab_ * c_.rank, succ_off))
        return false;
    pred_ = reinterpret_cast<const uint16_t*>(w_ + pred_off);
    succ_ = reinterpret_cast<const uint16_t*>(w_ + succ_off);

    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        D.q = mat(p + "self_attn.q_proj.weight", AQ, N);
        D.k = mat(p + "self_attn.k_proj.weight", KV, N);
        D.v = mat(p + "self_attn.v_proj.weight", KV, N);
        D.o = mat(p + "self_attn.o_proj.weight", N, AQ);
        D.gate = mat(p + "mlp.gate_proj.weight", c_.ff, N);
        D.up = mat(p + "mlp.up_proj.weight", c_.ff, N);
        D.down = mat(p + "mlp.down_proj.weight", N, c_.ff);
        D.conv_a = mat(p + "attention_conv.kernel_projection.weight", 4 * groups, N);
        D.conv_f = mat(p + "mlp_conv.kernel_projection.weight", 4 * groups, N);
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
    }
    if (!err.empty()) return false;

    // Shared scratch buffers
    const int B = c_.block;
    const int64_t act_elems = std::max<int64_t>((int64_t) kCommitChunk * N * NT,
                                                (int64_t) B * std::max({N, AQ, (int64_t) c_.ff}));
    const int64_t kv_rows = std::max<int64_t>(B, kCommitChunk);
    taps_prompt_ = static_cast<uint16_t*>(dev((size_t) kPromptCap * (size_t) NT * (size_t) N * 2, ok));
    act_ = dev((size_t) act_elems * 2, ok);
    x_ = static_cast<float*>(dev((size_t) std::max(B, kCommitChunk) * (size_t) N * 4, ok));
    xn_ = static_cast<float*>(dev((size_t) std::max(B, kCommitChunk) * (size_t) N * 4, ok));
    dyn_ = static_cast<float*>(dev((size_t) B * (size_t) (4 * groups) * 4, ok));
    q_ = static_cast<float*>(dev((size_t) B * (size_t) AQ * 4, ok));
    qo_ = static_cast<float*>(dev((size_t) B * (size_t) AQ * 4, ok));
    kb_ = static_cast<float*>(dev((size_t) kv_rows * (size_t) KV * 4, ok));
    vb_ = static_cast<float*>(dev((size_t) kv_rows * (size_t) KV * 4, ok));
    tmp_ = static_cast<float*>(dev((size_t) B * (size_t) N * 4, ok));
    g_ = static_cast<float*>(dev((size_t) B * (size_t) c_.ff * 4, ok));
    u_ = static_cast<float*>(dev((size_t) B * (size_t) c_.ff * 4, ok));
    att_cells_ = cap_ + B;
    att_scr_ = static_cast<float*>(dev(bk::gqa_decode_scratch_floats(att_cells_, B, c_.n_head, c_.head_dim) * 4, ok));
    selh_ = static_cast<float*>(dev((size_t) B * (size_t) c_.rank * 4, ok));
    hq_ = dev((size_t) (B - 1) * (size_t) (N / 32) * 36, ok);
    lp_ = static_cast<float*>(dev((size_t) (B - 1) * (size_t) bk::kLogprobStride * 4, ok));
    screen_scr_ = dev(bk::mx_screen_multi_scratch_bytes(n_vocab_, std::min(B - 1, 8)), ok);
    tok_ = static_cast<int32_t*>(dev((size_t) (4 * B) * 4, ok));
    commit_pos_ = static_cast<int32_t*>(dev((size_t) (3 * kCommitChunk) * 4, ok));
    ids_ = static_cast<int32_t*>(dev((size_t) (B - 1) * 4, ok));
    conf_ = static_cast<float*>(dev((size_t) (B - 1) * 4, ok));

    // Size wgemm workspace across every projection shape we run.
    size_t pf = 0, tn = 0;
    auto need_ws = [&](const Mat& m, int64_t rows, int64_t K, int n_mats) {
        wg::Call cl;
        cl.fmt = m.fmt;
        cl.K = K;
        cl.n = n_mats;
        for (int i = 0; i < n_mats; ++i) cl.m[i] = {m.w, rows, m.scale, nullptr, rows};
        size_t p = 0, tk = 0;
        wg::workspace_need(cl, p, tk);
        pf = std::max(pf, p);
        tn = std::max(tn, tk);
    };
    need_ws(fc_, N, N * NT, 1);
    need_ws(L_[0].q, AQ, N, 3);
    need_ws(L_[0].o, N, AQ, 1);
    need_ws(L_[0].gate, c_.ff, N, 2);
    need_ws(L_[0].down, N, c_.ff, 1);
    need_ws(L_[0].conv_a, 4 * groups, N, 1);
    need_ws(sel_h_, c_.rank, N, 1);
    const size_t groups_max = (size_t) ((std::max(B, kCommitChunk) + wg::kRows - 1) / wg::kRows);
    ws_.partial_floats = pf * groups_max;
    ws_.tickets_n = tn * groups_max;
    ws_.partial = static_cast<float*>(dev(std::max<size_t>(ws_.partial_floats, 1) * 4, ok));
    ws_.tickets = static_cast<int32_t*>(dev(std::max<size_t>(ws_.tickets_n, 1) * 4, ok));
    if (ok && ws_.tickets_n > 0) cudaMemset(ws_.tickets, 0, ws_.tickets_n * 4);

    if (ok) {
        ok = cudaHostAlloc((void**) &h_meta_, (size_t) (4 * B) * 4, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc((void**) &h_commit_pos_, (size_t) (3 * kCommitChunk) * 4, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc((void**) &h_ids_, (size_t) (B - 1) * 4, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc((void**) &h_conf_, (size_t) (B - 1) * 4, cudaHostAllocDefault) == cudaSuccess;
    }
    if (!ok || cudaDeviceSynchronize() != cudaSuccess) {
        err = "dflash2: out of memory allocating drafter scratch";
        return false;
    }
    basalt::log::info("basalt mistral5",
                      "dflash2 loaded: %d layers, block=%d, window=%d, heads=%d/%d, ff=%d, top_k=%d, rank=%d (%.1f MiB weights)",
                      c_.layers, c_.block, c_.window, c_.n_head, c_.n_kv, c_.ff, c_.top_k, c_.rank,
                      (double) sec.bytes / 1048576.0);
    return true;
}

bool Dflash2Model::init_session_rings(std::vector<Ring>& rings, uint16_t*& taps_win, uint16_t*& taps_stage,
                                      int max_win_rows, std::vector<void*>& bufs, std::string& err) const {
    const uint64_t one = (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2;
    const uint64_t ring_bytes = (uint64_t) c_.layers * 2 * one;
    const uint64_t row_bytes = (uint64_t) n_targets() * (uint64_t) n_embd_ * 2;
    const uint64_t tap_bytes = (uint64_t) max_win_rows * row_bytes;
    const uint64_t stage_bytes = (uint64_t) kStageCap * row_bytes;
    bool ok = true;
    uint8_t* rp = static_cast<uint8_t*>(core::device_take(bufs, (size_t) ring_bytes, ok));
    taps_win = static_cast<uint16_t*>(core::device_take(bufs, (size_t) tap_bytes, ok));
    taps_stage = static_cast<uint16_t*>(core::device_take(bufs, (size_t) stage_bytes, ok));
    if (!ok || cudaMemset(rp, 0, (size_t) ring_bytes) != cudaSuccess) {
        err = "dflash2: out of memory for session rings";
        return false;
    }
    rings.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers; ++l) {
        rings[(size_t) l].k = reinterpret_cast<uint16_t*>(rp + (size_t) (2 * l) * one);
        rings[(size_t) l].v = reinterpret_cast<uint16_t*>(rp + (size_t) (2 * l + 1) * one);
    }
    return true;
}

void Dflash2Model::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                        int T, cudaStream_t s) const {
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {
        wg::Call cl;
        cl.fmt = w[i0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws_, s);
    }
}

void Dflash2Model::tap_f32(uint16_t* dst_taps, int dst_row0, int slot, const float* src_f32, int rows,
                           cudaStream_t s) const {
    if (rows <= 0 || slot < 0 || slot >= n_targets()) return;
    const int E = n_embd_;
    const int NT = n_targets();
    uint16_t* dst = dst_taps + ((size_t) dst_row0 * NT + slot) * E;
    pack_tap_f32_to_bf16(src_f32, dst, rows, E, (int64_t) NT * E, s);
}

void Dflash2Model::tap_bf16(uint16_t* dst_taps, int dst_row0, int slot, const uint16_t* src_bf16, int rows,
                            cudaStream_t s) const {
    if (rows <= 0 || slot < 0 || slot >= n_targets()) return;
    const int E = n_embd_;
    const int NT = n_targets();
    uint16_t* dst = dst_taps + ((size_t) dst_row0 * NT + slot) * E;
    cudaMemcpy2DAsync(dst, (size_t) NT * E * 2, src_bf16, (size_t) E * 2, (size_t) E * 2, (size_t) rows,
                      cudaMemcpyDeviceToDevice, s);
}

void Dflash2Model::commit(const uint16_t* taps_bf16, int rows, int64_t pos0, const std::vector<Ring>& rings,
                          cudaStream_t s) const {
    if (rows <= 0) return;
    const int64_t N = n_embd_;
    const int64_t NT = n_targets();
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    bk::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;

    for (int off = 0; off < rows; off += kCommitChunk) {
        const int n = std::min(kCommitChunk, rows - off);
        const int64_t p = pos0 + off;
        for (int t = 0; t < n; ++t) {
            const int32_t pt = (int32_t) (p + t);
            h_commit_pos_[3 * t + 0] = pt;
            h_commit_pos_[3 * t + 1] = pt;
            h_commit_pos_[3 * t + 2] = pt;
        }
        cudaMemcpyAsync(commit_pos_, h_commit_pos_, (size_t) (3 * n) * 4, cudaMemcpyHostToDevice, s);
        const uint16_t* tr = taps_bf16 + (size_t) off * (size_t) (NT * N);
        const bk::PdlScope pdl(true, true);
        {
            const Mat* w[1] = {&fc_};
            const int64_t r[1] = {N};
            float* y[1] = {x_};
            gemm(w, r, y, 1, N * NT, tr, n, s);
        }
        wg::norm_pack(x_, hidden_norm_, c_.eps, N, n, act_, nullptr, s);
        for (int l = 0; l < c_.layers; ++l) {
            const Mat* w[2] = {&L_[(size_t) l].k, &L_[(size_t) l].v};
            const int64_t r[2] = {KV, KV};
            float* y[2] = {kb_, vb_};
            gemm(w, r, y, 2, N, act_, n, s);
            bk::attn_qk_prepare(nullptr, kb_, vb_, nullptr, L_[(size_t) l].k_norm, c_.eps, rope, commit_pos_, n, 0,
                                c_.n_kv, nullptr, rings[(size_t) l].k, rings[(size_t) l].v, p, s, c_.head_dim, false,
                                cap_);
        }
        if (off + n < rows) cudaStreamSynchronize(s);   // reuse pinned h_commit_pos_ safely on multi-chunk prompt tail
    }
}

bool Dflash2Model::draft_begin(int32_t anchor, int64_t pos, int64_t min_pos, const std::vector<Ring>& rings,
                               const uint16_t* embd_dev, const void* head_screen, const Mx8& draft_head,
                               const int32_t* draft_map, const bk::CandidateDraw& draw,
                               core::CapturedGraph& graph, bool& graph_warm, bool& graph_disabled,
                               cudaStream_t s, std::string& err) const {
    const int B = c_.block;
    const int D1 = B - 1;
    const int64_t N = n_embd_;
    const int64_t AQ = (int64_t) c_.n_head * c_.head_dim;
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);

    for (int t = 0; t < B; ++t) {
        h_meta_[t] = (t == 0) ? anchor : c_.mask_id;
        const int32_t pt = (int32_t) (pos + t);
        h_meta_[B + 3 * t + 0] = pt;
        h_meta_[B + 3 * t + 1] = pt;
        h_meta_[B + 3 * t + 2] = pt;
    }
    cudaMemcpyAsync(tok_, h_meta_, (size_t) (4 * B) * 4, cudaMemcpyHostToDevice, s);
    const int32_t* pos3 = tok_ + B;

    auto emit_body = [&](bool use_pos_dev) {
        embed_rows(embd_dev, tok_, B, (int) N, x_, s);

        bk::WindowSegs segs;
        segs.n = 1;
        segs.row0[0] = 0;
        segs.row0[1] = B;

        bk::RopeSpec rope;
        rope.rot = c_.head_dim;
        rope.theta = c_.theta;

        const bk::PdlScope pdl(true, true);
        for (int l = 0; l < c_.layers; ++l) {
            const Layer& D = L_[(size_t) l];
            if (l == 0) wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
            {
                const Mat* w[1] = {&D.conv_a};
                const int64_t r[1] = {4LL * groups};
                float* y[1] = {dyn_};
                gemm(w, r, y, 1, N, act_, B, s);
            }
            bk::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, B, N, c_.conv_group, s, &segs);
            {
                const Mat* w[3] = {&D.q, &D.k, &D.v};
                const int64_t r[3] = {AQ, KV, KV};
                float* y[3] = {q_, kb_, vb_};
                gemm(w, r, y, 3, N, act_, B, s);
            }
            const Ring& rg = rings[(size_t) l];
            bk::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_,
                                rg.k, rg.v, use_pos_dev ? 0 : pos, s, c_.head_dim, false, cap_,
                                use_pos_dev ? pos3 : nullptr);
            bk::GqaWindowSeg gs{};
            gs.k_cache = rg.k;
            gs.v_cache = rg.v;
            gs.pos0 = use_pos_dev ? 0 : pos;
            gs.T = B;
            gs.hi = use_pos_dev ? B : pos + B;
            gs.window = c_.window;
            gs.cap = cap_;
            gs.causal = c_.causal;
            gs.min_pos = use_pos_dev ? 0 : std::clamp<int64_t>(min_pos, 0, pos);
            gs.pos_dev = use_pos_dev ? pos3 : nullptr;
            bk::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s,
                                     true, static_cast<uint16_t*>(act_));
            {
                const Mat* w[1] = {&D.o};
                const int64_t r[1] = {N};
                float* y[1] = {tmp_};
                gemm(w, r, y, 1, AQ, act_, B, s);
            }
            bk::dyn_conv2_add_norm_pack(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, D.post_norm,
                                        c_.eps, act_, xn_, B, N, c_.conv_group, 0, s, &segs);
            {
                const Mat* w[1] = {&D.conv_f};
                const int64_t r[1] = {4LL * groups};
                float* y[1] = {dyn_};
                gemm(w, r, y, 1, N, act_, B, s);
            }
            bk::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, B, N, c_.conv_group, s, &segs);
            {
                const Mat* w[2] = {&D.gate, &D.up};
                const int64_t r[2] = {c_.ff, c_.ff};
                float* y[2] = {g_, u_};
                gemm(w, r, y, 2, N, act_, B, s);
            }
            bk::swiglu_bf16(g_, u_, act_, B, c_.ff, c_.ff, s);
            {
                const Mat* w[1] = {&D.down};
                const int64_t r[1] = {N};
                float* y[1] = {tmp_};
                gemm(w, r, y, 1, c_.ff, act_, B, s);
            }
            bk::dyn_conv2_add_norm_pack(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_,
                                        (l + 1 < c_.layers) ? L_[(size_t) l + 1].attn_norm : norm_, c_.eps, act_, xn_,
                                        B, N, c_.conv_group, 0, s, &segs);
        }

        // Candidate selector hidden projection for rows 1..B-1
        {
            const uint16_t* act1 = static_cast<const uint16_t*>(act_) + N;
            const Mat* w[1] = {&sel_h_};
            const int64_t r[1] = {c_.rank};
            float* y[1] = {selh_};
            gemm(w, r, y, 1, N, act1, D1, s);
        }

        // Screened exact top-k logprobs over target draft head for rows 1..B-1
        bk::native_quantize_q8_1(xn_ + N, hq_, (int) N, D1, s);
        bk::mx_screen_top32_multi(head_screen, draft_head.w, hq_, (int) N, draft_head.rows, D1, c_.top_k, draft_map,
                                  screen_scr_, lp_, s);

        // Rank-256 bilinear candidate path walk
        bk::candidate_path(lp_, bk::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_,
                           draw, s);
    };

    const bool can_graph = !graph_disabled && (min_pos == 0 || pos >= min_pos + c_.window) && draw.temperature <= 0.0f;
    if (can_graph && graph.valid()) {
        if (!graph.launch(s, err)) return false;
    } else if (can_graph && graph_warm) {
        core::CapturedGraph gr;
        const core::CaptureRun ran = core::capture_or_direct(
            gr, s, [&] { emit_body(true); },
            [&](std::string& e) { return core::capture_dropped(s, e); }, err);
        if (ran == core::CaptureRun::Failed) return false;
        if (ran == core::CaptureRun::Captured) graph = std::move(gr);
        else graph_disabled = true;
    } else {
        emit_body(false);
        if (can_graph) graph_warm = true;
    }

    cudaMemcpyAsync(h_ids_, ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    return true;
}

}  // namespace basalt::models::mistral5
