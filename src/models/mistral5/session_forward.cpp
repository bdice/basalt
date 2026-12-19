// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <cmath>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

// A batch window's tokens, positions and slot tables to the card for general segments.
// When `record` is true and segs[i].rows > 1, GDP state writes go to gs_win_ and raw conv / prepared ab inputs are
// recorded into rec_in_ / rec_ab_ so settle() can roll back rejected draft rows identically to single-slot decode_window.
void Session::stage_segs(Work& w, const int32_t* tokens, const int64_t* pos, int rows, Session* const* slots, const Seg* segs,
                         int nseg) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[w.R + i] = (int32_t) pos[i];
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    uint8_t* h = btab_h_ + (size_t) slot * btab_.bytes;
    const auto at = [&](const void* dev) { return h + ((const uint8_t*) dev - btab_.base); };
    Seg* hs = (Seg*) at(btab_.segs);
    float** hc = (float**) at(btab_.gconv);
    float** hg = (float**) at(btab_.gstate);
    float** hgo = (float**) at(btab_.gstate_out);
    float** hri = (float**) at(btab_.grecin);
    float** hra = (float**) at(btab_.grecab);
    SdsaCache* hk = (SdsaCache*) at(btab_.caches);
    const GdpShape& gs = g_.gdp;
    const size_t cc = (size_t) gs.conv_cols(), abw = (size_t) gs.heads * (1 + gs.n), sf = (size_t) gs.heads * kGdpV * kGdpK;
    for (int i = 0; i < nseg; ++i) {
        hs[i] = segs[i];
        const bool rec = segs[i].rows > 1 && slots[i]->rec_ready_;
        for (int l = 0; l < g_.gdp_layers(); ++l) {
            const size_t idx = (size_t) l * kBatchRows + i;
            hc[idx] = slots[i]->gconv_ + (size_t) l * (gs.conv - 1) * cc;
            hg[idx] = slots[i]->gs_ + (size_t) l * sf;
            hgo[idx] = rec ? slots[i]->gs_win_ + (size_t) l * sf : hg[idx];
            hri[idx] = rec ? slots[i]->rec_in_ + (size_t) l * kRows * cc : nullptr;
            hra[idx] = rec ? slots[i]->rec_ab_ + (size_t) l * kRows * abw : nullptr;
        }
        for (int l = 0; l < g_.sdsa_layers(); ++l) hk[(size_t) l * kBatchRows + i] = slots[i]->caches_[(size_t) l];
    }
    cudaMemcpyAsync(btab_.base, h, btab_.bytes, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

void Session::stage_draft_caches(Session* const* slots, int n) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    uint8_t* h = btab_h_ + (size_t) slot * btab_.bytes;
    const auto at = [&](const void* dev) { return h + ((const uint8_t*) dev - btab_.base); };
    Seg* hs = (Seg*) at(btab_.segs);
    SdsaCache* hm = (SdsaCache*) at(btab_.mtp_caches);
    for (int i = 0; i < n; ++i) {
        hs[i] = Seg{i, 1};
        hm[i] = slots[i]->mtp_cache_;
    }
    cudaMemcpyAsync(btab_.base, h, btab_.bytes, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

// A batch window's tokens and positions (one row a slot, or one segment of all `rows` for prompt_window) and its slot tables.
void Session::stage_rows(Work& w, const int32_t* tokens, const int64_t* pos, int rows, Session* const* slots, int nseg) {
    Seg segs[kBatchRows];
    const int count = nseg ? nseg : rows;
    for (int i = 0; i < count; ++i) segs[i] = nseg ? Seg{0, rows} : Seg{i, 1};
    // prompt_window keeps rows in place (no records)
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[w.R + i] = (int32_t) pos[i];
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    uint8_t* h = btab_h_ + (size_t) slot * btab_.bytes;
    const auto at = [&](const void* dev) { return h + ((const uint8_t*) dev - btab_.base); };
    Seg* hs = (Seg*) at(btab_.segs);
    float** hc = (float**) at(btab_.gconv);
    float** hg = (float**) at(btab_.gstate);
    float** hgo = (float**) at(btab_.gstate_out);
    float** hri = (float**) at(btab_.grecin);
    float** hra = (float**) at(btab_.grecab);
    SdsaCache* hk = (SdsaCache*) at(btab_.caches);
    const GdpShape& gs = g_.gdp;
    const size_t cc = (size_t) gs.conv_cols(), sf = (size_t) gs.heads * kGdpV * kGdpK;
    for (int i = 0; i < count; ++i) {
        hs[i] = segs[i];
        for (int l = 0; l < g_.gdp_layers(); ++l) {
            const size_t idx = (size_t) l * kBatchRows + i;
            hc[idx] = slots[i]->gconv_ + (size_t) l * (gs.conv - 1) * cc;
            hg[idx] = slots[i]->gs_ + (size_t) l * sf;
            hgo[idx] = hg[idx];
            hri[idx] = nullptr;
            hra[idx] = nullptr;
        }
        for (int l = 0; l < g_.sdsa_layers(); ++l) hk[(size_t) l * kBatchRows + i] = slots[i]->caches_[(size_t) l];
    }
    cudaMemcpyAsync(btab_.base, h, btab_.bytes, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

// A prompt's rows (up to kPromptWindow) at pos0 as one batch window of one segment: the products and the experts read their
// weights once for all the rows, which windows of kRows rows do once for each sixteen. The rows are kept as they go, as
// those of a window that gives no picks are with several slots and no drafter.
bool Session::prompt_window(const int32_t* tokens, int rows, int64_t pos0, std::string& err) {
    Work& bw = m_.batch()->w;
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return false;
    int64_t pos[kBatchRows];
    for (int i = 0; i < rows; ++i) pos[i] = pos0 + i;
    Session* self = this;
    stage_rows(bw, tokens, pos, rows, &self, 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    seg_n_ = 1;
    seg_max_ = rows;
    in_batch_ = true;
    try {
        embed_streams(m_.embedding(), bw.io, rows, g_.n_embd, bw.streams, stream_);
        body(bw, rows, 0, keys_of(pos0 + rows - 1), false, &self);
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    in_batch_ = false;
    seg_n_ = seg_max_ = 0;
    ex->issue_copies();
    ex->end_window(rows, stream_);
    win_pos_ = pos0;
    win_rows_ = rows;
    win_in_place_ = true;
    win_tok_.assign(tokens, tokens + rows);
    return ok && check(err) && !ex->failed(err);
}

GdpSlots Session::batch_gdp(int state, int rows) const {
    GdpSlots g;
    g.segs = btab_.segs;
    g.conv_state = btab_.gconv + (size_t) state * kBatchRows;
    g.state = btab_.gstate + (size_t) state * kBatchRows;
    g.state_out = btab_.gstate_out + (size_t) state * kBatchRows;
    g.rec_in = btab_.grecin + (size_t) state * kBatchRows;
    g.rec_ab = btab_.grecab + (size_t) state * kBatchRows;
    g.nseg = seg_n_ ? seg_n_ : rows;
    g.max_rows = seg_n_ ? seg_max_ : 1;
    return g;
}

SdsaRows Session::batch_sdsa(int layer, int rows) const {
    SdsaRows r;
    r.segs = btab_.segs;
    r.caches = layer < 0 ? btab_.mtp_caches : btab_.caches + (size_t) layer * kBatchRows;
    r.nseg = seg_n_ ? seg_n_ : rows;
    r.max_rows = seg_n_ ? seg_max_ : 1;
    return r;
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= kRows): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err) {
    // A window of one row cannot be partly kept, and with several slots and no drafter nor can one that gives no picks (a
    // prompt's rows; nothing drafts, so a position inside it is never asked for): those are kept as they go and a later
    // position inside them is refused (settle). The records of any other window are taken at its first one, before anything
    // of the window runs; with no room for them the window fails.
    const bool whole = rows == 1 || (lean_ && !m_.mtp() && head == 0);
    if (!whole && !ensure_records(err)) return false;
    whole_ = whole;
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return false;
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    try {
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true);
        } else {
            const uint64_t gs_par = (gs_ == gs_alt_) ? 1 : 0;
            const uint64_t key = ((uint64_t) keys << 17) | (gs_par << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph did not fit
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true);
            } else {
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true);
                    ok = gr.end(stream_, err) && gr.launch(stream_, err);
                }
                if (ok) {
                    graphs_.emplace(key, std::move(gr));
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph did not fit: nothing ran, so run it uncaptured
                    cudaGetLastError();
                    err.clear();
                    graphs_.clear();
                    nocapture_.insert(key);
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true);
                    ok = true;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->issue_copies();
    ex->end_window(rows, stream_);
    win_pos_ = pos0;
    win_rows_ = rows;
    win_in_place_ = whole;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (m.q4 && !prompt_rows(rows) && rows <= 8) {
        if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
        bk::native_q4_0_mmvq(m.q4, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    if (m.fp4) {
        if (prompt_rows(rows)) {
            prompt_->fp4(m, x, rows, y, stream_);
            return;
        }
        if (quantize) bk::wgemm::pack(x, m.K, m.K, rows, w.wgemm_act, stream_);
        bk::wgemm::Call c;
        c.fmt = bk::wgemm::Format::Nvfp4;
        c.K = m.K;
        c.n = 1;
        c.m[0].w = m.fp4;
        c.m[0].rows = m.rows;
        c.m[0].scale = m.fp4_scale;
        c.m[0].y = y;
        c.m[0].ld_y = m.rows;
        bk::wgemm::gemm(c, w.wgemm_act, rows, w.wgemm_ws, stream_);
        return;
    }
    if (prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    if (rows > kRows && w.xp) {   // a batch window of more than one tile of columns: one pass over the activations, then the product reads them packed
        bk::native_mxfp8_pack_act(w.xq, w.xp, (int) m.K, rows, stream_);
        bk::native_mxfp8_mmvq_packed(m.w, w.xp, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::mx8_relu2(Work& w, const Mx8& m, float* x, int rows, float* y) {
    if (m.fp4 && !prompt_rows(rows)) {
        relu2_bf16(x, w.wgemm_act, (int64_t) rows * m.K, g_.clamp, stream_);
        mx8(w, m, x, rows, y, false);
        return;
    }
    if (rows > kRows || m.fp4) {
        relu2(x, x, (int64_t) rows * m.K, g_.clamp, stream_);
        mx8(w, m, x, rows, y);
        return;
    }
    relu2_q8_1(x, w.xq, rows, (int) m.K, g_.clamp, stream_);
    mx8(w, m, x, rows, y, false);
}

// The drafts' logits: from the model's Q4_0 copy of the head when it built one and the window is narrow (the 4-bit product's
// time grows with its columns faster than the full head's, which stays flat to a full tile, so a wide window keeps the
// full head), else from the full head. The verify path and the prompt call mx8 with the full head.
void Session::draft_head(Work& w, const float* x, int rows, float* y) {
    const Mx8& h = m_.head();
    const void* q4 = h.q4 ? h.q4 : m_.draft_head_q4();
    if (q4 && rows <= 8) {
        bk::native_quantize_q8_1(x, w.xq, (int) h.K, rows, stream_);
        bk::native_q4_0_mmvq(q4, w.xq, y, (int) h.K, (int) h.rows, rows, stream_);
        return;
    }
    mx8(w, h, x, rows, y);
}

void Session::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go; a batch window's row i (`slots`) is kept as it goes in slots[i]'s state.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, Session* const* slots) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const int64_t abw_pad = (abw + 15) / 16 * 16;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    mx8(w, b.gdp.in, w.xa, rows, w.proj);
    const bool rec = window && !whole_;   // a window kept whole moves the states on as a prompt slice's rows do
    const bool pad_ab = !rec && !slots && prompt_rows(rows);
    const int64_t ld_ab = pad_ab ? abw_pad : abw;
    float* ab = rec ? rec_ab_ + (size_t) b.state * kRows * abw : w.ab;
    bf16(b.gdp.ab.w, ld_ab, E, w.xa, rows, ab, ld_ab);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (rec) {
        float* in = rec_in_ + (size_t) b.state * kRows * cc;
        float* conv = w.conv;   // not kept: a partly kept window makes it again from `in` (settle)
        cudaMemcpy2DAsync(in, (size_t) cc * 4, w.proj, (size_t) P * 4, (size_t) cc * 4, (size_t) rows, cudaMemcpyDeviceToDevice, stream_);
        gdp_conv(in, cc, b.gdp.conv, cst, rows, s, conv, stream_);
        gdp_prep(conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, rows, s, stream_);   // the records keep the prepared rows
        gdp_scan(conv, ab, abw, st, gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);
    } else if (slots) {   // each segment its own slot's states, all rows in one launch a step
        const GdpSlots gs = batch_gdp(b.state, rows);
        gdp_conv(w.proj, P, b.gdp.conv, gs, rows, s, w.conv, stream_);
        gdp_conv_commit(w.proj, P, gs, rows, s, stream_);
        gdp_prep(w.conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, rows, s, stream_);
        gdp_record_ab(ab, abw, gs, s, stream_);
        gdp_scan(w.conv, ab, abw, gs, rows, s, w.go, stream_);
    } else {
        gdp_conv_prep(w.proj, P, b.gdp.conv, cst, ab, ld_ab, b.gdp.a_log, b.gdp.dt_bias, rows, s, w.conv, stream_);
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, stream_);
        gdp_scan(w.conv, ab, ld_ab, st, st, rows, s, w.go, stream_);
    }
    if (b.gdp.out.fp4 && !prompt_rows(rows)) {
        gdp_gate_norm_bf16(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.wgemm_act, stream_);
        mx8(w, b.gdp.out, w.gn, rows, w.upd, false);
    } else if (rows > kRows || b.gdp.out.fp4) {
        gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, stream_);
        mx8(w, b.gdp.out, w.gn, rows, w.upd);
    } else {
        gdp_gate_norm_q8_1(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.xq, stream_);
        mx8(w, b.gdp.out, w.gn, rows, w.upd, false);
    }
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, Session* const* slots, int layer) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    mx8(w, s.qkv, x, rows, w.proj);
    const SdsaRows cr = slots ? batch_sdsa(layer, rows) : SdsaRows(c);   // a batch window: row i its slot's cache
    kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, cr, stream_);
    bf16(s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const int heads = keys_only ? 0 : g_.idx_heads;
    idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, heads, head_scale, cr, w.qf, w.qw, stream_);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. With `slots` (a batch
// window), row i attends over layer `layer` of slots[i]'s cache.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, Session* const* slots, int layer) {
    sdsa_keys(w, s, c, x, rows, pos, false, slots, layer);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const SdsaRows cr = slots ? batch_sdsa(layer, rows) : SdsaRows(c);
    const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(keys, 1)));
    for (int r0 = 0; r0 < rows; r0 += pass) {   // the scores' scratch holds a pass
        const int n = std::min(pass, rows - r0);
        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, cr, keys, w.scores, keys,
                   stream_);
        idx_topk(w.scores, keys, pos + r0, n, g_.top_k, keys, w.sel, w.attn_scr, stream_);
        sdsa_attend(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, cr, keys, w.attn_scr,
                    w.att + (size_t) r0 * qd, stream_);
    }
    mx8(w, s.out, w.att, rows, out);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (prompt_rows(rows)) {
        prompt_->bf16(mw.router.w, g_.n_expert, E, x, rows, w.rlog, g_.n_expert, stream_);
        bk::router_select(w.rlog, mw.bias, rows, ra, w.ids, w.rw, stream_);
    } else {
        bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, stream_);
    }
    if (mw.lat_down.q.w || mw.lat_down.q.fp4) mx8(w, mw.lat_down.q, x, rows, w.lat);
    else bf16(mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    if (prompt_rows(rows)) {   // a prompt chunk: every expert on the card or staged
        prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
    } else {
        decode_experts(w, mw, rows, ring);
    }
}

void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (!prompt_rows(rows) && ring && m_.experts()->off_card()) m_.experts()->merge(mw.layer, rows, w.ids, w.ex_rows, stream_);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    if (mw.lat_up.q.w || mw.lat_up.q.fp4) mx8(w, mw.lat_up.q, w.latn, rows, out);
    else bf16(mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

void Session::moe_decode_aux(Work& w, const MoeWeights& mw, const float* x, int rows, float* out) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    cudaStream_t aux = aux_stream_;
    auto run_lat = [&](const Bf16& p, const float* in, int64_t n_out, int64_t K, float* dst) {
        if (p.q.w && !p.q.fp4) {
            bk::native_quantize_q8_1(in, w.aux_xq, (int) K, rows, aux);
            if (rows > kRows && w.aux_xp) {
                bk::native_mxfp8_pack_act(w.aux_xq, w.aux_xp, (int) K, rows, aux);
                bk::native_mxfp8_mmvq_packed(p.q.w, w.aux_xp, dst, (int) K, (int) n_out, rows, aux);
            } else {
                bk::native_mxfp8_mmvq(p.q.w, w.aux_xq, dst, (int) K, (int) n_out, rows, aux);
            }
        } else {
            bk::bf16_gemv_fp32_mmvf_multi(in, K, p.w, dst, n_out, K, n_out, rows, aux);
        }
    };
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, aux);
    run_lat(mw.lat_down, x, LT, E, w.lat);
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, aux);
    TierExperts& ex = *m_.experts();
    bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, aux);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, aux);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, aux);
    run_lat(mw.lat_up, w.latn, E, LT, out);
}

// A window's experts: the card's from the tier's table, those off it rung through the doorbell (merged by moe_finish).
void Session::decode_experts(Work& w, const MoeWeights& mw, int rows, bool ring) {
    const int LT = g_.n_latent, k = g_.n_used;
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    if (off) ex.ring(mw.layer, rows, w.lat, w.ids, stream_);
    bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out) {
    mx8(w, mw.sh_up, x, rows, w.ffh);
    mx8_relu2(w, mw.sh_down, w.ffh, rows, out);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into w.hn (and the session's tap with `window`), the head over the last `head` rows into the logits.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, Session* const* slots) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    static const bool shortcut_overlap = [] {
        const char* e = std::getenv("MISTRAL5_SHORTCUT_OVERLAP");
        return !e || e[0] != '0';
    }();
    static const bool decode_overlap = [] {
        const char* e = std::getenv("MISTRAL5_DECODE_OVERLAP");
        return !e || e[0] != '0';
    }();
    const bool is_prompt = prompt_rows(rows);
    const bool use_prompt_aux = shortcut_overlap && is_prompt && !slots;
    const bool use_decode_aux =
        decode_overlap && !is_prompt && !m_.experts()->off_card() && w.aux_xq != nullptr && aux_stream_ != nullptr;
    for (const BlockWeights& b : m_.blocks()) {
        if (b.b.kind == Kind::Mlp) {
            if (!is_prompt && b.up.fp4 && !b.up.q4) {
                read_norm_bf16(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.wgemm_act, stream_);
                mx8(w, b.up, w.xf, rows, w.ffh, false);
            } else {
                read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_);
                mx8(w, b.up, w.xf, rows, w.ffh);
            }
            mx8_relu2(w, b.down, w.ffh, rows, w.upd);
            write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_);
            continue;
        }
        const bool layer_decode_aux =
            use_decode_aux && b.moe.layer >= 0 && !b.moe.lat_down.q.fp4 && !b.moe.lat_up.q.fp4;
        if (b.moe.layer >= 0) {
            // the routed experts' input and the mixer's are two reads of the same streams: one launch for both
            read_norm2(w.streams, b.moe.read, b.moe.norm, w.xr, b.attn.read, b.attn_norm, w.xa, eps, rows, E, stream_);
            if (use_prompt_aux) {
                cudaStream_t aux = prompt_->aux_stream();
                cudaEventRecord(prompt_->fork_ev(), stream_);
                cudaStreamWaitEvent(aux, prompt_->fork_ev(), 0);
                bk::RouterArgs ra;
                ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale,
                ra.gate = bk::RouterGate::Sigmoid;
                prompt_->aux_bf16(b.moe.router.w, g_.n_expert, E, w.xr, rows, w.rlog, g_.n_expert);
                bk::router_select(w.rlog, b.moe.bias, rows, ra, w.ids, w.rw, aux);
                if (b.moe.lat_down.q.w) prompt_->aux_mx8(b.moe.lat_down.q, w.xr, rows, w.lat);
                else prompt_->aux_bf16(b.moe.lat_down.w, g_.n_latent, E, w.xr, rows, w.lat, g_.n_latent);
                prompt_->experts(b.moe.layer, w.lat, w.ids, rows, w.ex_rows, aux);
                latent_combine(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, b.moe.lat_norm, eps, w.latn, aux);
                if (b.moe.lat_up.q.w) prompt_->aux_mx8(b.moe.lat_up.q, w.latn, rows, w.routed);
                else prompt_->aux_bf16(b.moe.lat_up.w, E, g_.n_latent, w.latn, rows, w.routed, E);
                cudaEventRecord(prompt_->join_ev(), aux);
            } else if (layer_decode_aux) {
                cudaEventRecord(aux_fork_, stream_);
                cudaStreamWaitEvent(aux_stream_, aux_fork_, 0);
                moe_decode_aux(w, b.moe, w.xr, rows, w.routed);
                cudaEventRecord(aux_join_, aux_stream_);
            } else {
                moe_start(w, b.moe, w.xr, rows, true);
            }
        } else {
            read_norm(w.streams, b.attn.read, b.attn_norm, eps, rows, E, w.xa, stream_);
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, slots);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, slots, b.state);
        if (b.moe.layer < 0) {
            write_streams(w.streams, w.upd, b.attn.write, b.attn.retain, g_.max_forget, rows, E, stream_);
            continue;
        }
        if (is_prompt) {
            write_and_read_norm(w.streams, w.upd, b.attn.write, b.attn.retain, g_.max_forget, b.ffn.read, b.ffn_norm, eps, rows,
                                E, w.xf, nullptr, stream_);
            shared_expert(w, b.moe, w.xf, rows, w.upd);
        } else {
            write_streams(w.streams, w.upd, b.attn.write, b.attn.retain, g_.max_forget, rows, E, stream_);
            if (b.moe.sh_up.fp4 && !b.moe.sh_up.q4) {
                read_norm_bf16(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.wgemm_act, stream_);
                mx8(w, b.moe.sh_up, w.xf, rows, w.ffh, false);
                mx8_relu2(w, b.moe.sh_down, w.ffh, rows, w.upd);
            } else {
                read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_);
                shared_expert(w, b.moe, w.xf, rows, w.upd);
            }
        }
        if (use_prompt_aux) cudaStreamWaitEvent(stream_, prompt_->join_ev(), 0);
        else if (layer_decode_aux) cudaStreamWaitEvent(stream_, aux_join_, 0);
        else moe_finish(w, b.moe, rows, true, w.routed);
        write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_, w.routed);
    }
    read_norm(w.streams, m_.readout(), m_.output_norm(), eps, rows, E, w.hn, stream_);
    if (window) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head > 0) mx8(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, slots ? m_.batch()->logits : logits_);
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t on) {
    const cudaStream_t st = on ? on : stream_;
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;
    bk::sample_tokens(head_logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
