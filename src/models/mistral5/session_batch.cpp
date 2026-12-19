// src/models/mistral5/session_batch.cpp - the decode windows of several sessions as one batch: a row a slot, the products
// and the experts reading their weights once for all the rows, each slot's caches and states read and written by its own
// row.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/window_sync.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace bk = basalt::kernels;

namespace basalt::models::mistral5 {

// The windows reqs[0..n) of the distinct sessions[0..n) (this one first), each of 1..kRows tokens (total <= kBatchRows),
// as one forward over all rows run on this session's scratch and stream. A slot's result does not depend on the other
// slots, so each slot ends identically to its own decode_window (including GDP rollback records when n_tokens > 1).
model::Result Session::decode_batch(model::ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) {
    Session* ss[kBatchRows];
    int total_rows = 0, max_seg = 0;
    bool batch_ok = n >= 2 && n <= kBatchRows && m_.batch() != nullptr && sessions[0] == this;
    for (int i = 0; batch_ok && i < n; ++i) {
        ss[i] = dynamic_cast<Session*>(sessions[i]);
        const int t = reqs[i].n_tokens;
        batch_ok = ss[i] != nullptr && &ss[i]->m_ == &m_ && t >= 1 && t <= kRows && total_rows + t <= kBatchRows;
        for (int j = 0; batch_ok && j < i; ++j) batch_ok = ss[j] != ss[i];
        total_rows += t;
        if (t > max_seg) max_seg = t;
    }
    if (!batch_ok) return model::ModelSession::decode_batch(sessions, reqs, n);

    std::string err;
    int32_t tokens[kBatchRows];
    int64_t pos[kBatchRows];
    Seg segs[kBatchRows];
    Work& bw = m_.batch()->w;
    float* const lg = m_.batch()->logits;
    int64_t last = 0;
    int row0 = 0;
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        const model::DecodeRequest& r = reqs[i];
        const int t = r.n_tokens;
        if (s.stale_ && r.pos > 0) return stale();
        if (r.pos + t > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
        if (!s.prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (t > 1 && !s.ensure_records(err)) return {model::Status::Error, "mistral5: " + err};
        s.stale_ = true;   // until the window is in
        if (!s.settle(r.pos, err) || core::window_sync::host_sync(s.stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the window failed") : err)};
        segs[i] = Seg{row0, t};
        for (int k = 0; k < t; ++k) {
            tokens[row0 + k] = r.tokens[k];
            pos[row0 + k] = r.pos + k;
        }
        row0 += t;
        last = std::max(last, r.pos + t - 1);
    }

    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return {model::Status::Error, "mistral5: " + err};
    stage_segs(bw, tokens, pos, total_rows, ss, segs, n);
    const int64_t keys = keys_of(last);
    lookups_ += (int64_t) total_rows * g_.n_used * g_.n_moe;
    const std::vector<uint64_t> key{(uint64_t) keys, (uint64_t) total_rows, (uint64_t) n, (uint64_t) max_seg};
    bool ok = true;
    const auto run = [&] {
        embed_streams(m_.embedding(), bw.io, total_rows, g_.n_embd, bw.streams, stream_);
        seg_n_ = n;
        seg_max_ = max_seg;
        in_batch_ = true;
        try {
            body(bw, total_rows, total_rows, keys, false, ss);
        } catch (...) {
            in_batch_ = false;
            seg_n_ = seg_max_ = 0;
            throw;
        }
        in_batch_ = false;
        seg_n_ = seg_max_ = 0;
    };
    try {
        auto it = batch_graphs_.find(key);
        if (it != batch_graphs_.end()) {
            ok = it->second.launch(stream_, err);
        } else if (batch_direct_.insert(key).second || batch_nocapture_.count(key) != 0) {
            run();
        } else {
            if (batch_graphs_.size() >= 64) batch_graphs_.clear();
            core::CapturedGraph gr;
            ok = gr.begin(stream_, err);
            if (ok) {
                run();
                ok = gr.end(stream_, err) && gr.launch(stream_, err);
            }
            if (ok) {
                batch_graphs_.emplace(key, std::move(gr));
            } else if (gr.status() == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                err.clear();
                batch_graphs_.clear();
                batch_nocapture_.insert(key);
                run();
                ok = true;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->issue_copies();
    ex->end_window(total_rows, stream_);
    if (!ok || !check(err) || ex->failed(err)) return {model::Status::Error, "mistral5: " + err};

    // each slot's rows of the window: its states for the drafter, its logits (aliased zero-copy in bs.logits), its picks
    const size_t V = (size_t) g_.n_vocab;
    bool want[kBatchRows];
    bk::SamplerParams shared;
    bk::SamplerParams own[kBatchRows];
    bool all_greedy = n >= 2;
    bool one_call = n >= 2;
    for (int i = 0; i < n; ++i) {
        const model::DecodeRequest& r = reqs[i];
        const bool w_i = r.row_tokens || r.next_token || r.logits;
        const bool no_hist = r.history == nullptr || r.history_len <= 0;
        const bool is_greedy = w_i && no_hist && ss[i]->draws_.bias() == nullptr &&
                               (r.sampling == nullptr || r.sampling->greedy || r.sampling->temperature <= 0.0f);
        all_greedy = all_greedy && is_greedy;
        if (one_call) {
            one_call = w_i && r.sampling != nullptr && no_hist;
            if (one_call) {
                own[i] = *r.sampling;
                own[i].logit_bias = ss[i]->draws_.bias();
                one_call = bk::sampler_rows_batchable(own[i]) && bk::sampler_list_len(own[i].top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
                           (i == 0 || bk::sampler_rows_share(own[0], own[i]));
            }
        }
    }
    const bool batch_pick = all_greedy || one_call;
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        const model::DecodeRequest& r = reqs[i];
        const int r0 = segs[i].row0, t = segs[i].rows;
        cudaMemcpyAsync(s.tap_, bw.hn + (size_t) r0 * g_.n_embd, (size_t) t * g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        want[i] = r.row_tokens || r.next_token || r.logits;
        s.head_logits_ = lg + (size_t) r0 * V;
        if (!want[i] || batch_pick) continue;
        if (!s.draw(r, 0, t, err, stream_)) return {model::Status::Error, "mistral5: " + err};
    }
    BatchScratch& bs = *m_.batch();
    if (all_greedy) {
        bk::SamplerParams greedy;
        greedy.greedy = true;
        greedy.temperature = 0.0f;
        for (int i = 0; i < n; ++i) {
            ss[i]->history_len_ = 0;
            ss[i]->sampling_ = greedy;
        }
        bk::sample_tokens(lg, total_rows, g_.n_vocab, nullptr, 0, greedy, bs.picks, stream_);
        if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total_rows * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: the pick failed"};
    } else if (one_call) {
        uint64_t ids[2 * kBatchRows] = {};
        for (int i = 0; i < n; ++i) {
            const int r0 = segs[i].row0, t = segs[i].rows;
            for (int k = 0; k < t; ++k) {
                ids[r0 + k] = own[i].seed;
                ids[kBatchRows + r0 + k] = own[i].counter + (uint64_t) k;
            }
            ss[i]->history_len_ = 0;
            ss[i]->sampling_ = own[i];
        }
        shared = own[0];
        shared.row_seeds = bs.draw_ids;
        shared.row_counters = bs.draw_ids + kBatchRows;
        if (cudaMemcpyAsync(bs.draw_ids, ids, 2 * kBatchRows * 8, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            return {model::Status::Error, "mistral5: the pick failed"};
        }
        bk::sample_tokens(lg, total_rows, g_.n_vocab, nullptr, 0, shared, bs.picks, stream_);
        if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total_rows * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: the pick failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
    if (batch_pick)
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < segs[i].rows; ++k) ss[i]->pick_h_[k] = bs.picks_h[segs[i].row0 + k];
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        const model::DecodeRequest& r = reqs[i];
        const int t = segs[i].rows;
        s.hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) s.hist_.size()));
        s.hist_.insert(s.hist_.end(), r.tokens, r.tokens + t);
        s.head_rows_ = want[i] ? t : 0;
        s.win_pos_ = r.pos;
        s.win_rows_ = t;
        s.win_in_place_ = t == 1;
        s.win_tok_.assign(r.tokens, r.tokens + t);
        if (!want[i]) continue;
        if (r.row_tokens) std::copy(s.pick_h_, s.pick_h_ + t, r.row_tokens);
        if (r.next_token) *r.next_token = s.pick_h_[t - 1];
        if (r.logits &&
            core::device_copy(r.logits, s.head_logits_ + (size_t) (t - 1) * V, V * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    for (int i = 0; i < n; ++i) ss[i]->stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
