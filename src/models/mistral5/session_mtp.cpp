// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.ffh, stream_);
        mx8(w, mt.eh, w.ffh, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int n) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_rows(ds_.x, mt.moe.norm, 1, E, eps, w.xr, stream_);
        bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, m_.context(), w.upd);
        add(ds_.x, w.upd, ds_.res, E, stream_);
        bk::rms_norm_rows(ds_.res, mt.ffn_norm, 1, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, 1, w.upd);
        moe(w, mt.moe, w.xr, 1, true, w.routed);
        add(w.routed, w.upd, w.upd, E, stream_);
        add(w.upd, ds_.res, w.upd, E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, 1, E, eps, w.hn, stream_);
        draft_head(w, w.hn, 1, ds_.logits);
        bk::sample_tokens(ds_.logits, 1, g_.n_vocab, nullptr, 0, greedy, ds_.io + kMaxDrafts + 1 + j, stream_);
        bk::row_logprobs(ds_.logits, 1, g_.n_vocab, ds_.io + kMaxDrafts + 1 + j, 0, ds_.lp + (size_t) j * bk::kLogprobStride,
                         ds_.lp_scr, stream_);
    }
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    ds_.pending = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context()) return {};
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (stale_ || !settle(pos, err)) return {};   // the next window reports what is wrong
    if (mtp_next_ != pos - 1) return {};          // no state for the row before the anchor
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    try {
        auto it = ds_.graphs.find(n);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (ds_.direct.insert(n).second) {
            draft_chain(n);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            draft_chain(n);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            ds_.graphs.emplace(n, std::move(gr));
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.batch_owner = nullptr;
    ds_.pending = n;
    return {};
}

// Batched MTP chain over `rows` slots simultaneously: shares MTP weights and Q4_0 draft head across all active slots.
void Session::draft_chain_batch(int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    BatchScratch& bs = *m_.batch();
    Work& w = bs.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    float* const x = w.streams;
    float* const res = w.streams + (size_t) rows * E;
    Session* self = this;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    static const bool decode_overlap = [] {
        const char* e = std::getenv("MISTRAL5_DECODE_OVERLAP");
        return !e || e[0] != '0';
    }();
    const bool use_aux = decode_overlap && !m_.experts()->off_card() && w.aux_xq != nullptr && aux_stream_ != nullptr &&
                         !mt.moe.lat_down.q.fp4 && !mt.moe.lat_up.q.fp4;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = bs.draft_pos + (size_t) j * kBatchRows;
        const int32_t* tok = bs.draft_tok + (size_t) j * kBatchRows;
        int32_t* tok_out = bs.draft_tok + (size_t) (j + 1) * kBatchRows;
        float* lp_out = bs.draft_lp + (size_t) j * kBatchRows * bk::kLogprobStride;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? bs.draft_hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, w.ffh, stream_);
        mx8(w, mt.eh, w.ffh, rows, x);
        bk::rms_norm_rows(x, mt.moe.norm, rows, E, eps, w.xr, stream_);
        bk::rms_norm_rows(x, mt.attn_norm, rows, E, eps, w.xa, stream_);
        if (use_aux) {
            cudaEventRecord(aux_fork_, stream_);
            cudaStreamWaitEvent(aux_stream_, aux_fork_, 0);
            moe_decode_aux(w, mt.moe, w.xr, rows, w.routed);
            cudaEventRecord(aux_join_, aux_stream_);
        }
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, &self, -1);
        add(x, w.upd, res, (int64_t) rows * E, stream_);
        bk::rms_norm_rows(res, mt.ffn_norm, rows, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, rows, w.upd);
        if (use_aux) cudaStreamWaitEvent(stream_, aux_join_, 0);
        else moe(w, mt.moe, w.xr, rows, true, w.routed);
        add(w.routed, w.upd, w.upd, (int64_t) rows * E, stream_);
        add(w.upd, res, w.upd, (int64_t) rows * E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, rows, E, eps, w.hn, stream_);
        draft_head(w, w.hn, rows, bs.logits);
        bk::sample_tokens(bs.logits, rows, g_.n_vocab, nullptr, 0, greedy, tok_out, stream_);
        bk::row_logprobs(bs.logits, rows, g_.n_vocab, tok_out, 0, lp_out, bs.draft_lp_scr, stream_);
    }
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    Session* ss[kBatchRows];
    bool batch_ok = count >= 2 && count <= kBatchRows && m_.batch() != nullptr && peers[0] == this;
    for (int i = 0; batch_ok && i < count; ++i) {
        ss[i] = dynamic_cast<Session*>(peers[i]);
        batch_ok = ss[i] != nullptr && &ss[i]->m_ == &m_;
        for (int j = 0; batch_ok && j < i; ++j) batch_ok = ss[j] != ss[i];
    }
    if (!batch_ok) return model::ModelSession::draft_batch(peers, anchors, pos, n, count);

    struct Active {
        Session* s;
        int32_t anchor;
        int64_t pos;
        int n;
    };
    Active act[kBatchRows];
    Session* act_ss[kBatchRows];
    Session* hist_ss[kBatchRows];
    int32_t hist_tok[kBatchRows];
    int32_t hist_pos[kBatchRows];
    int B = 0, max_n = 0, nh = 0;
    int64_t last_pos = 0;
    std::string err;
    BatchScratch& bs = *m_.batch();
    const int E = g_.n_embd;
    for (int i = 0; i < count; ++i) {
        Session& s = *ss[i];
        s.ds_.pending = 0;
        const int cap_n = batch_spec_cap_ > 0 && count >= 3 ? std::max(0, batch_spec_cap_ - 1) : kMaxDrafts;
        const int ni = std::min({n[i], m_.drafts(), kMaxDrafts, cap_n});
        if (ni < 1 || pos[i] < 1 || pos[i] + ni > m_.context()) continue;
        if (!s.prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (s.stale_) continue;
        // If another stream had work queued on s.stream_, wait before touching s's buffers on this->stream_
        if (&s != this && s.win_rows_ == 0 && cudaStreamSynchronize(s.stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: the drafter settle failed"};
        int kept = 0;
        if (!s.settle_gdp(pos[i], err, stream_, bs.w, kept)) continue;
        if (kept > 0) {
            const int64_t from = std::max(s.mtp_next_, s.win_pos_ - 1), to = s.win_pos_ + kept - 1;
            const int add_h = from < to ? (int) (to - from) : 0;
            if (nh + add_h > kBatchRows) {
                // Rare overflow fallback: flush via single-slot settle on s.stream_
                if (cudaStreamSynchronize(stream_) != cudaSuccess)
                    return {model::Status::Error, "mistral5: the drafter settle failed"};
                if (!s.settle(pos[i], err) || cudaStreamSynchronize(s.stream_) != cudaSuccess) continue;
            } else {
                for (int64_t p = from; p < to; ++p) {
                    const float* h_src = p == s.win_pos_ - 1 ? s.h_last_ : s.tap_ + (size_t) (p - s.win_pos_) * E;
                    cudaMemcpyAsync(bs.draft_hin + (size_t) nh * E, h_src, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                    hist_tok[nh] = s.win_tok_[(size_t) (p + 1 - s.win_pos_)];
                    hist_pos[nh] = (int32_t) p;
                    hist_ss[nh] = &s;
                    ++nh;
                }
                cudaMemcpyAsync(s.h_last_, s.tap_ + (size_t) (kept - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                s.mtp_next_ = to;
                s.win_pos_ = pos[i];
                s.win_rows_ = 0;
                s.win_in_place_ = false;
            }
        }
        if (s.mtp_next_ != pos[i] - 1) continue;
        act[B] = Active{&s, anchors[i], pos[i], ni};
        act_ss[B] = &s;
        ++B;
        if (ni > max_n) max_n = ni;
        last_pos = std::max(last_pos, pos[i] - 1 + ni - 1);
    }
    if (nh > 0) {
        // Batched MTP cache update across all active slots in ONE pass through mt.eh + mt.sdsa.qkv + mt.sdsa.idx_kw!
        const MtpWeights& mt = *m_.mtp();
        Work& bw = bs.w;
        const int slot = (int) (stage_n_++ % kStage);
        core::window_sync::host_sync(stage_ev_[slot]);
        int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
        for (int i = 0; i < nh; ++i) {
            io[i] = hist_tok[i];
            io[bw.R + i] = hist_pos[i];
        }
        cudaMemcpyAsync(bw.io, io, (size_t) 2 * bw.R * 4, cudaMemcpyHostToDevice, stream_);
        uint8_t* h = btab_h_ + (size_t) slot * btab_.bytes;
        Seg* hs = (Seg*) (h + ((const uint8_t*) btab_.segs - btab_.base));
        SdsaCache* hm = (SdsaCache*) (h + ((const uint8_t*) btab_.mtp_caches - btab_.base));
        for (int i = 0; i < nh; ++i) {
            hs[i] = Seg{i, 1};
            hm[i] = hist_ss[i]->mtp_cache_;
        }
        cudaMemcpyAsync(btab_.segs, hs, (size_t) nh * sizeof(Seg), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(btab_.mtp_caches, hm, (size_t) nh * sizeof(SdsaCache), cudaMemcpyHostToDevice, stream_);
        cudaEventRecord(stage_ev_[slot], stream_);
        const auto run_hist = [&] {
            embed_rows(m_.embedding(), bw.io, nh, E, bw.xr, stream_);
            mtp_concat(bw.xr, bs.draft_hin, mt.enorm, mt.hnorm, g_.rms_eps, nh, E, bw.ffh, stream_);
            mx8(bw, mt.eh, bw.ffh, nh, bw.xf);
            bk::rms_norm_rows(bw.xf, mt.attn_norm, nh, E, g_.rms_eps, bw.xa, stream_);
            seg_n_ = nh;
            seg_max_ = 1;
            in_batch_ = true;
            try {
                sdsa_keys(bw, mt.sdsa, mtp_cache_, bw.xa, nh, bw.io + bw.R, true, hist_ss, -1);
            } catch (...) {
                in_batch_ = false;
                seg_n_ = seg_max_ = 0;
                throw;
            }
            in_batch_ = false;
            seg_n_ = seg_max_ = 0;
        };
        auto hit = mtp_hist_graphs_.find((uint64_t) nh);
        if (hit != mtp_hist_graphs_.end()) {
            if (!hit->second.launch(stream_, err)) return {model::Status::Error, "mistral5: " + err};
        } else {
            core::CapturedGraph gr;
            if (gr.begin(stream_, err)) {
                run_hist();
                if (gr.end(stream_, err) && gr.launch(stream_, err)) {
                    mtp_hist_graphs_.emplace((uint64_t) nh, std::move(gr));
                } else {
                    cudaGetLastError();
                    err.clear();
                    run_hist();
                }
            } else {
                cudaGetLastError();
                err.clear();
                run_hist();
            }
        }
    }
    if (B == 0) return {};
    if (B == 1) {
        if (act[0].s != this && cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: the drafter sync failed"};
        return act[0].s->draft_begin(act[0].anchor, act[0].pos, act[0].n);
    }

    stage_draft_caches(act_ss, B);
    for (int i = 0; i < B; ++i) {
        cudaMemcpyAsync(bs.draft_hin + (size_t) i * E, act[i].s->h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
        bs.draft_tok_h[i] = act[i].anchor;
        for (int j = 0; j < max_n; ++j)
            bs.draft_pos_h[(size_t) j * kBatchRows + i] = (int32_t) std::min<int64_t>(act[i].pos - 1 + j, m_.context() - 1);
    }
    cudaMemcpyAsync(bs.draft_pos, bs.draft_pos_h, (size_t) max_n * kBatchRows * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(bs.draft_tok, bs.draft_tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};

    const int64_t keys = keys_of(last_pos);
    const std::vector<uint64_t> key{(uint64_t) keys, (uint64_t) B, (uint64_t) max_n};
    bool ok = true;
    const auto run = [&] {
        seg_n_ = B;
        seg_max_ = 1;
        in_batch_ = true;
        try {
            draft_chain_batch(B, max_n, keys);
        } catch (...) {
            in_batch_ = false;
            seg_n_ = seg_max_ = 0;
            throw;
        }
        in_batch_ = false;
        seg_n_ = seg_max_ = 0;
    };
    try {
        auto it = draft_batch_graphs_.find(key);
        if (it != draft_batch_graphs_.end()) {
            ok = it->second.launch(stream_, err);
        } else if (draft_batch_direct_.insert(key).second || draft_batch_nocapture_.count(key) != 0) {
            run();
        } else {
            if (draft_batch_graphs_.size() >= 64) draft_batch_graphs_.clear();
            core::CapturedGraph gr;
            ok = gr.begin(stream_, err);
            if (ok) {
                run();
                ok = gr.end(stream_, err) && gr.launch(stream_, err);
            }
            if (ok) {
                draft_batch_graphs_.emplace(key, std::move(gr));
            } else if (gr.status() == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                err.clear();
                draft_batch_graphs_.clear();
                draft_batch_nocapture_.insert(key);
                run();
                ok = true;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (!ok) return {model::Status::Error, "mistral5: the drafter: " + err};

    cudaMemcpyAsync(bs.draft_tok_h + kBatchRows, bs.draft_tok + kBatchRows, (size_t) max_n * kBatchRows * 4,
                    cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(bs.draft_lp_h, bs.draft_lp, (size_t) max_n * kBatchRows * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost,
                    stream_);
    if (!check(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    ds_.batch_synced = false;
    for (int i = 0; i < B; ++i) {
        Session& s = *act[i].s;
        s.ds_.batch_owner = this;
        s.ds_.batch_slot = i;
        s.ds_.pending = act[i].n;
    }
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    if (ds_.batch_owner != nullptr) {
        Session* owner = ds_.batch_owner;
        if (!owner->ds_.batch_synced) {
            if (core::window_sync::host_sync(owner->stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: the drafter failed"};
            std::string err;
            if (m_.experts()->failed(err) || !owner->check(err))
                return {model::Status::Error, "mistral5: the drafter: " + err};
            owner->ds_.batch_synced = true;
        }
        BatchScratch& bs = *m_.batch();
        const int slot = ds_.batch_slot;
        n = std::min(ds_.pending, max_n);
        for (int j = 0; j < n; ++j) {
            ids[j] = bs.draft_tok_h[(size_t) (j + 1) * kBatchRows + slot];
            conf[j] = std::exp(bs.draft_lp_h[((size_t) j * kBatchRows + slot) * bk::kLogprobStride]);
        }
        ds_.batch_owner = nullptr;
        ds_.pending = 0;
        return {};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        conf[i] = std::exp(ds_.lp_h[(size_t) i * bk::kLogprobStride]);
    }
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::mistral5
