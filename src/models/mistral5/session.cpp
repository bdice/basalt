// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows, make_session and
// session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

size_t q8_bytes(int64_t rows, int64_t K) { return (size_t) rows * (size_t) (K / 32) * 36; }

int64_t proj_width(const Geometry& g) {
    return std::max<int64_t>((int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), (int64_t) g.n_head * g.head_dim + 2 * g.head_dim);
}

// The forward's scratch of `R` rows through `a` (bytes -> pointer). `context`: the keys an attention row reads at most.
template <class A>
void lay_work(Work& w, const Geometry& g, int R, int64_t context, A&& a) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    const int win = R > kBatchRows ? kRows : R;   // the rows of a window (a prompt's Work sizes its window parts for a session's own)
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    w.streams = f((int64_t) R * kStreams * E);
    w.xa = f(R * E), w.xr = f(R * E), w.xf = f(R * E), w.upd = f(R * E), w.routed = f(R * E), w.hn = f(R * E);
    w.proj = f(R * proj_width(g));
    w.conv = f((int64_t) R * g.gdp.conv_cols());
    w.ab = f((int64_t) R * (((int64_t) g.gdp.heads * (1 + g.gdp.n) + 15) / 16 * 16));
    w.go = f((int64_t) R * g.gdp.out_cols()), w.gn = f((int64_t) R * g.gdp.out_cols());
    w.xln = f(R * E), w.iq = f((int64_t) R * g.idx_heads * g.idx_dim), w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qf = f((int64_t) R * g.idx_heads * g.idx_dim), w.qw = f((int64_t) R * kIdxMaxHeads);
    w.att = f((int64_t) R * g.n_head * g.head_dim);
    const int64_t wide = std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * E});
    w.ffh = f(R * wide);
    w.xq = a(q8_bytes(R, wide));
    w.xp = R > kRows && R <= kBatchRows ? a(bk::native_mxfp8_packed_bytes((int) ((wide + 127) / 128 * 128), R)) : nullptr;
    if (R <= kBatchRows) {
        const int64_t aux_k = std::max<int64_t>(E, g.n_latent);
        w.aux_xq = a(q8_bytes(R, aux_k));
        w.aux_xp = R > kRows ? a(bk::native_mxfp8_packed_bytes((int) ((aux_k + 127) / 128 * 128), R)) : nullptr;
    }
    if (R <= kBatchRows) {
        w.wgemm_act = a(bk::wgemm::act_bytes(wide));
        size_t pf = 0, tk = 0;
        const std::pair<int64_t, int64_t> shapes[] = {
            {g.n_vocab, E},
            {g.gdp.conv_cols() + g.gdp.out_cols(), E},
            {g.n_ff, E},
            {E, g.n_ff},
            {g.n_ff_exp, E},
            {E, g.n_ff_exp},
            {g.n_latent, E},
            {E, g.n_latent},
            {E, E},
            {E, 2 * E},
        };
        for (const auto& [nr, nk] : shapes) {
            if (nr % 128 != 0 || nk % 256 != 0) continue;
            bk::wgemm::Call c;
            c.fmt = bk::wgemm::Format::Nvfp4;
            c.K = nk;
            c.n = 1;
            c.m[0].rows = nr;
            size_t p1 = 0, t1 = 0;
            bk::wgemm::workspace_need(c, p1, t1);
            pf = std::max(pf, p1);
            tk = std::max(tk, t1);
        }
        w.wgemm_ws.partial = pf ? (float*) a(pf * sizeof(float)) : nullptr;
        w.wgemm_ws.tickets = tk ? (int32_t*) a(tk * sizeof(int32_t)) : nullptr;
        w.wgemm_ws.partial_floats = pf;
        w.wgemm_ws.tickets_n = tk;
    }
    w.rlog = f((int64_t) R * g.n_expert), w.rw = f(P), w.lat = f((int64_t) R * g.n_latent), w.latn = f((int64_t) R * g.n_latent);
    w.ids = (int32_t*) a((size_t) P * 4);
    w.exq = a(q8_bytes(R, g.n_latent));
    w.ex_ptr = (unsigned long long*) a((size_t) P * 8);
    w.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
    w.ex_ng = (int32_t*) a(4);
    w.ex_dst = (int32_t*) a((size_t) P * 4);
    w.ex_tok = (int32_t*) a((size_t) P * 4);
    {
        bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
        bk::native_expert_gateless(L, g.clamp);
        w.ex_scr = a(bk::native_expert_scratch_bytes(L, (int64_t) win * g.n_used));   // windows only
    }
    w.ex_rows = f(P * g.n_latent);
    // a window's passes are its rows; a prompt slice's as many rows as 64 MiB of scores hold (up to 1,024)
    w.score_cap = std::max<int64_t>((int64_t) win * context, R > kBatchRows ? (int64_t) 1 << 24 : 0);
    w.pass = R <= kBatchRows ? R : (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    w.scores = f(w.score_cap);
    w.sel = (int32_t*) a((size_t) w.pass * g.top_k * 4);
    // Top-k completes before attention consumes its selected indices on the same stream.
    w.attn_scr = a(std::max(attn_scratch_bytes(w.pass, g.n_head, g.top_k, context),
                            idx_topk_scratch_bytes(w.pass, g.top_k, context)));
    w.io = (int32_t*) a((size_t) 2 * R * 4);
}

// A session's own buffers beside its window scratch: the caches, the DeltaProduct states and records, the logits.
struct Own {
    std::vector<SdsaCache> caches;
    SdsaCache mtp;
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_ab = nullptr;
    float *logits = nullptr, *lp = nullptr, *tap = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
};

// What a multi-row window records for a partly kept window: the state after its rows, and each layer's inputs of the
// convolution and prepared decay inputs of its rows.
template <class A>
void lay_records(Own& o, const Geometry& g, A&& a) {
    const int64_t cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n), ng = g.gdp_layers();
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    o.gs_win = f(ng * sf);
    o.rec_in = f(ng * kRows * cc), o.rec_ab = f(ng * kRows * ab);
}

template <class A>
void lay_own(Own& o, const Geometry& g, int64_t context, KvFmt kv, bool mtp, bool records, A&& a) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols();
    const int ng = g.gdp_layers(), ns = g.sdsa_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    o.caches.assign((size_t) ns, SdsaCache{});
    for (SdsaCache& c : o.caches) {
        c.fmt = kv;
        c.kv = (uint8_t*) a((size_t) context * kv_row_bytes(kv));
        c.idx = (uint8_t*) a((size_t) context * kIdxRowBytes);
    }
    if (mtp) {
        o.mtp.fmt = KvFmt::Bf16;
        o.mtp.kv = (uint8_t*) a((size_t) context * kv_row_bytes(KvFmt::Bf16));
        o.mtp.idx = (uint8_t*) a((size_t) context * kIdxRowBytes);
    }
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gconv = f((int64_t) ng * (g.gdp.conv - 1) * cc);
    if (records) lay_records(o, g, a);
    o.logits = f((int64_t) kRows * g.n_vocab);
    o.lp = f((int64_t) bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (int64_t) kRows * bk::kLogprobStride);
    o.tap = f(kRows * E), o.h_last = f(E);
    o.pick = (int32_t*) a(4 * 32);
}

// The MTP chain's own scratch (one row).
template <class A>
void lay_drafts(Drafts& d, const Geometry& g, int64_t context, A&& a) {
    lay_work(d.w, g, 1, context, a);
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    d.hin = f(E), d.cat = f(2 * E), d.x = f(E), d.res = f(E), d.logits = f(g.n_vocab);
    d.lp = f((int64_t) kMaxDrafts * bk::kLogprobStride), d.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab));
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);   // positions [kMaxDrafts], the anchor, the drafts [kMaxDrafts]
}

}  // namespace

bool work_layout(Work& w, const Geometry& g, int R, int64_t context, std::vector<void*>* bufs, uint64_t* bytes) {
    bool ok = true;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        if (!bufs) {
            sum += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
            return mark;
        }
        return core::device_take(*bufs, b, ok);
    });
    if (bytes) *bytes = sum;
    if (bufs && ok && w.wgemm_ws.tickets) cudaMemset(w.wgemm_ws.tickets, 0, w.wgemm_ws.tickets_n * sizeof(int32_t));
    if (!ok) cudaGetLastError();
    return ok;
}

uint64_t session_bytes(const Geometry& g, int64_t context, KvFmt kv, bool mtp, bool records) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, kRows, context, count);
    Own o;
    lay_own(o, g, context, kv, mtp, records, count);
    if (mtp) {
        Drafts d;
        lay_drafts(d, g, context, count);
    }
    return sum + PromptPath::bytes(g, context) + (128ull << 20);   // and the graphs
}

uint64_t record_bytes(const Geometry& g) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    Own o;
    lay_records(o, g, [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    });
    return sum;
}

BatchScratch::~BatchScratch() {
    for (void* p : bufs) cudaFree(p);
    if (picks_h != nullptr) cudaFreeHost(picks_h);
    if (draft_pos_h != nullptr) cudaFreeHost(draft_pos_h);
    if (draft_tok_h != nullptr) cudaFreeHost(draft_tok_h);
    if (draft_lp_h != nullptr) cudaFreeHost(draft_lp_h);
}

uint64_t batch_scratch_bytes(const Geometry& g, int64_t context) {
    Work w;
    uint64_t bytes = 0;
    work_layout(w, g, kBatchRows, context, nullptr, &bytes);
    bytes += core::cuda_malloc_bytes((size_t) kBatchRows * g.n_vocab * 4);
    bytes += core::cuda_malloc_bytes((size_t) kBatchRows * g.n_embd * 4);
    bytes += core::cuda_malloc_bytes((size_t) (2 * kMaxDrafts + 1) * kBatchRows * 4);
    bytes += core::cuda_malloc_bytes((size_t) kMaxDrafts * kBatchRows * bk::kLogprobStride * 4);
    bytes += core::cuda_malloc_bytes((size_t) bk::row_logprobs_scratch_floats(kBatchRows, g.n_vocab) * 4);
    return bytes + (128ull << 20);   // and the graphs
}

bool batch_scratch_init(BatchScratch& b, const Geometry& g, int64_t context, std::string& err) {
    bool ok = work_layout(b.w, g, kBatchRows, context, &b.bufs, nullptr);
    if (ok) b.logits = (float*) core::device_take(b.bufs, (size_t) kBatchRows * g.n_vocab * 4, ok);
    if (ok) {
        b.draw_ids = (uint64_t*) core::device_take(b.bufs, (size_t) kBatchRows * (2 * 8 + 4), ok);
        if (ok) b.picks = (int32_t*) (b.draw_ids + 2 * kBatchRows);
    }
    if (ok) b.draft_hin = (float*) core::device_take(b.bufs, (size_t) kBatchRows * g.n_embd * 4, ok);
    if (ok) {
        b.draft_pos = (int32_t*) core::device_take(b.bufs, (size_t) (2 * kMaxDrafts + 1) * kBatchRows * 4, ok);
        if (ok) b.draft_tok = b.draft_pos + (size_t) kMaxDrafts * kBatchRows;
    }
    if (ok) b.draft_lp = (float*) core::device_take(b.bufs, (size_t) kMaxDrafts * kBatchRows * bk::kLogprobStride * 4, ok);
    if (ok)
        b.draft_lp_scr =
            (float*) core::device_take(b.bufs, (size_t) bk::row_logprobs_scratch_floats(kBatchRows, g.n_vocab) * 4, ok);
    if (ok && cudaHostAlloc((void**) &b.picks_h, kBatchRows * 4, cudaHostAllocDefault) != cudaSuccess) {
        b.picks_h = nullptr;
        ok = false;
    }
    if (ok && cudaHostAlloc((void**) &b.draft_pos_h, (size_t) kMaxDrafts * kBatchRows * 4, cudaHostAllocDefault) != cudaSuccess) {
        b.draft_pos_h = nullptr;
        ok = false;
    }
    if (ok &&
        cudaHostAlloc((void**) &b.draft_tok_h, (size_t) (kMaxDrafts + 1) * kBatchRows * 4, cudaHostAllocDefault) != cudaSuccess) {
        b.draft_tok_h = nullptr;
        ok = false;
    }
    if (ok && cudaHostAlloc((void**) &b.draft_lp_h, (size_t) kMaxDrafts * kBatchRows * bk::kLogprobStride * 4,
                            cudaHostAllocDefault) != cudaSuccess) {
        b.draft_lp_h = nullptr;
        ok = false;
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the batch window's scratch";
    }
    return ok;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (aux_stream_) cudaStreamSynchronize(aux_stream_);
    if (prompt_ != nullptr && m_.open_prompt() == prompt_) m_.set_open_prompt(nullptr);
    delete prompt_;
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (aux_fork_) cudaEventDestroy(aux_fork_);
    if (aux_join_) cudaEventDestroy(aux_join_);
    graphs_.clear();
    batch_graphs_.clear();
    draft_batch_graphs_.clear();
    settle_graphs_.clear();
    mtp_hist_graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    if (aux_stream_) cudaStreamDestroy(aux_stream_);
    if (stream_) cudaStreamDestroy(stream_);
}

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// The records of a window that may be partly kept, in one block (all or none), taken when the first one runs.
bool Session::ensure_records(std::string& err) {
    if (rec_ready_) return true;
    constexpr size_t kAlign = 256;
    alignas(16) static uint8_t mark[16];
    size_t total = 0;
    Own o;
    lay_records(o, g_, [&](size_t b) -> void* {
        total += (std::max<size_t>(b, 16) + kAlign - 1) / kAlign * kAlign;
        return mark;
    });
    bool ok = true;
    uint8_t* base = (uint8_t*) alloc(total, ok);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the window's records";
        return false;
    }
    size_t at = 0;
    lay_records(o, g_, [&](size_t b) -> void* {
        void* p = base + at;
        at += (std::max<size_t>(b, 16) + kAlign - 1) / kAlign * kAlign;
        return p;
    });
    gs_win_ = o.gs_win, gs_alt_ = o.gs_win, rec_in_ = o.rec_in, rec_ab_ = o.rec_ab;
    rec_ready_ = true;
    return true;
}

bool Session::work_init(Work& w, int R, std::string& err) {
    bool ok = true;
    lay_work(w, g_, R, m_.context(), [&](size_t b) { return alloc(b, ok); });
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
    }
    return ok;
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&aux_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&aux_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    if (!work_init(w_, kRows, err)) return false;
    bool ok = true;
    const auto a = [&](size_t b) { return alloc(b, ok); };
    Own o;
    lean_ = m_.batch() != nullptr;   // several sessions: the window's records when a multi-row window needs them
    rec_ready_ = !lean_;
    lay_own(o, g_, m_.context(), m_.kv_fmt(), m_.mtp() != nullptr, rec_ready_, a);
    if (m_.mtp()) lay_drafts(ds_, g_, m_.context(), a);
    {   // the batch window's tables: segments, then each layer's pointers of each segment, aligned for the pointers
        const size_t gl = (size_t) g_.gdp_layers(), sl = (size_t) g_.sdsa_layers();
        const size_t seg_bytes = (kBatchRows * sizeof(Seg) + 7) / 8 * 8;
        btab_.bytes = seg_bytes + 5 * gl * kBatchRows * sizeof(float*) + (sl + 1) * kBatchRows * sizeof(SdsaCache);
        btab_.base = (uint8_t*) a(btab_.bytes);
        btab_.segs = (Seg*) btab_.base;
        btab_.gconv = (float**) (btab_.base + seg_bytes);
        btab_.gstate = btab_.gconv + gl * kBatchRows;
        btab_.gstate_out = btab_.gstate + gl * kBatchRows;
        btab_.grecin = btab_.gstate_out + gl * kBatchRows;
        btab_.grecab = btab_.grecin + gl * kBatchRows;
        btab_.caches = (SdsaCache*) (btab_.grecab + gl * kBatchRows);
        btab_.mtp_caches = btab_.caches + sl * kBatchRows;
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session's caches";
        return false;
    }
    caches_ = o.caches;
    mtp_cache_ = o.mtp;
    gs_ = o.gs, gs_win_ = o.gs_win, gs_alt_ = o.gs_win, gconv_ = o.gconv, rec_in_ = o.rec_in, rec_ab_ = o.rec_ab;
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    logits_ = o.logits, head_logits_ = o.logits, lp_ = o.lp, tap_ = o.tap, h_last_ = o.h_last, pick_ = o.pick;
    // every cache zeroed once: a key the indexer scores is always written before it is read, the zeros keep a stray read
    // finite
    for (const SdsaCache& c : caches_) {
        cudaMemsetAsync(c.kv, 0, (size_t) m_.context() * kv_row_bytes(c.fmt), stream_);
        cudaMemsetAsync(c.idx, 0, (size_t) m_.context() * kIdxRowBytes, stream_);
    }
    if (mtp_cache_.kv) {
        cudaMemsetAsync(mtp_cache_.kv, 0, (size_t) m_.context() * kv_row_bytes(KvFmt::Bf16), stream_);
        cudaMemsetAsync(mtp_cache_.idx, 0, (size_t) m_.context() * kIdxRowBytes, stream_);
    }
    if (w_.wgemm_ws.tickets) cudaMemsetAsync(w_.wgemm_ws.tickets, 0, w_.wgemm_ws.tickets_n * sizeof(int32_t), stream_);
    if (ds_.w.wgemm_ws.tickets) cudaMemsetAsync(ds_.w.wgemm_ws.tickets, 0, ds_.w.wgemm_ws.tickets_n * sizeof(int32_t), stream_);
    cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
    cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, stream_);
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) kStage * 2 * kBatchRows * 4 + 32 * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 2 * kBatchRows;
    if (cudaHostAlloc(&h, (size_t) kStage * btab_.bytes, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the batch tables";
        return false;
    }
    pinned_.push_back(h);
    btab_h_ = (uint8_t*) h;
    if (m_.mtp()) {
        if (cudaHostAlloc(&h, 64 * 4 + (size_t) kMaxDrafts * bk::kLogprobStride * 4, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the drafter's staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) h + 64;
    }
    draws_.init(g_.n_vocab, [this](size_t bytes) {
        bool k = true;
        return alloc(bytes, k);
    });
    prompt_ = new PromptPath(m_, *this);
    if (!prompt_->init(err)) return false;
    if (const char* env = std::getenv("MISTRAL5_BATCH_SPEC"); env && env[0] >= '1' && env[0] <= '9')
        batch_spec_cap_ = std::atoi(env);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session's setup failed";
        return false;
    }
    return true;
}

size_t Session::running_bytes() const {
    const size_t conv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    const size_t mtp_b = m_.mtp() ? (size_t) g_.n_embd * 4 : 0;
    return sizeof(int64_t) + gs_floats_ * 4 + conv_b + mtp_b;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "mistral5: checkpoint position past the context"};
    if (save) {
        if (stale_) return stale();
        std::string err;
        if (!prompt_end(err) || !settle(pos, err))
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("cannot settle for checkpoint") : err)};
    }
    st.head.resize(sizeof(int64_t));
    if (save) std::memcpy(st.head.data(), &mtp_next_, sizeof(int64_t));
    const size_t conv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, conv_b});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "mistral5: restored position past the context"};
    if (head) std::memcpy(&mtp_next_, head, sizeof(int64_t));
    else mtp_next_ = pos - 1;
    win_pos_ = pos;
    win_rows_ = 0;
    win_in_place_ = true;
    head_rows_ = 0;
    ds_.pending = 0;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    stale_ = false;
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    size_t n = (size_t) g_.sdsa_layers() * (size_t) positions * (kv_row_bytes(m_.kv_fmt()) + kIdxRowBytes);
    if (mtp_cache_.kv) n += (size_t) positions * (kv_row_bytes(KvFmt::Bf16) + kIdxRowBytes);
    return n;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: stream sync failed"};
    kv.clear();
    const auto pack = [&](const SdsaCache& c, int fmt_tag) -> bool {
        const size_t kb = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t ib = (size_t) positions * kIdxRowBytes;
        core::ConversationKv out;
        out.format = fmt_tag;
        out.page_size = 1;
        out.cells = positions;
        out.heads = 1;
        out.head_dim = (int) kv_row_bytes(c.fmt);
        out.k.resize_for_overwrite(kb);
        out.v.resize_for_overwrite(ib);
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::device_copy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        if (!down(c.kv, out.k) || !down(c.idx, out.v)) return false;
        kv.push_back(std::move(out));
        return true;
    };
    const int tag = m_.kv_fmt() == KvFmt::Int8 ? 1 : 0;
    for (const SdsaCache& c : caches_)
        if (!pack(c, tag)) return {model::Status::Error, "mistral5: reading SDSA cache failed"};
    if (mtp_cache_.kv && !pack(mtp_cache_, 2)) return {model::Status::Error, "mistral5: reading MTP cache failed"};
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: stream sync failed"};
    const size_t need = caches_.size() + (mtp_cache_.kv ? 1 : 0);
    if (kv.size() != need) return {model::Status::Error, "mistral5: parked conversation has other caches"};
    const auto unpack = [&](const core::ConversationKv& in, const SdsaCache& c, int fmt_tag) -> bool {
        const size_t kb = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t ib = (size_t) positions * kIdxRowBytes;
        if (in.format != fmt_tag || in.cells != positions || in.k.size() < kb || in.v.size() < ib) return false;
        const auto up = [&](const core::ConversationBuffer& from, void* dev, size_t total) {
            return from.visit(0, total, [&](const uint8_t* p, size_t n, size_t at) {
                return core::device_copy((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        return up(in.k, c.kv, kb) && up(in.v, c.idx, ib);
    };
    const int tag = m_.kv_fmt() == KvFmt::Int8 ? 1 : 0;
    for (size_t i = 0; i < caches_.size(); ++i)
        if (!unpack(kv[i], caches_[i], tag)) return {model::Status::Error, "mistral5: restoring SDSA cache failed"};
    if (mtp_cache_.kv && !unpack(kv.back(), mtp_cache_, 2))
        return {model::Status::Error, "mistral5: restoring MTP cache failed"};
    return {};
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    auto* src = dynamic_cast<Session*>(&from);
    if (src == nullptr || &src->m_ != &m_) return {model::Status::Error, "mistral5: source session is another model"};
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: copy positions past the context"};
    if (src == this || positions == 0) return {};
    if (cudaStreamSynchronize(src->stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: source stream sync failed"};
    for (size_t i = 0; i < caches_.size(); ++i) {
        const size_t kb = (size_t) positions * kv_row_bytes(caches_[i].fmt);
        const size_t ib = (size_t) positions * kIdxRowBytes;
        if (cudaMemcpyAsync(caches_[i].kv, src->caches_[i].kv, kb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(caches_[i].idx, src->caches_[i].idx, ib, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying SDSA cells failed"};
    }
    if (mtp_cache_.kv && src->mtp_cache_.kv) {
        const size_t kb = (size_t) positions * kv_row_bytes(KvFmt::Bf16);
        const size_t ib = (size_t) positions * kIdxRowBytes;
        if (cudaMemcpyAsync(mtp_cache_.kv, src->mtp_cache_.kv, kb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(mtp_cache_.idx, src->mtp_cache_.idx, ib, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying MTP cells failed"};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: cell copy sync failed"};
    return {};
}

int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

bool Session::settle_gdp(int64_t pos, std::string& err, cudaStream_t on, Work& w, int& kept_out) {
    kept_out = 0;
    if (pos == 0) {
        win_rows_ = 0;
        win_in_place_ = false;
        mtp_next_ = 0;
        cudaMemsetAsync(gs_, 0, gs_floats_ * 4, on);
        cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, on);
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    if (win_in_place_ && kept != win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable: the window before it was kept whole";
        return false;
    }
    const int n = (int) kept;
    kept_out = n;
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    if (win_in_place_) {
        // already in place
    } else if (n == win_rows_) {
        if (gs_win_) std::swap(gs_, gs_win_);
        gdp_conv_commit(rec_in_, cc, (int64_t) kRows * cc, gconv_, g_.gdp_layers(), n, gs, on);
    } else {
        const uint64_t gs_par = (gs_ == gs_alt_) ? 1 : 0;
        const std::vector<uint64_t> skey{(uint64_t) (&w == &w_ ? 0 : 1), gs_par, (uint64_t) n};
        const auto run_rb = [&] {
            cudaMemsetAsync(w.ab, 0, (size_t) n * abw * 4, on);
            for (const BlockWeights& b : m_.blocks())
                if (b.b.kind == Kind::Gdp) {
                    float* conv = w.conv;
                    gdp_conv(rec_in_ + (size_t) b.state * kRows * cc, cc, b.gdp.conv, gconv_ + (size_t) b.state * (gs.conv - 1) * cc,
                             n, gs, conv, on);
                    gdp_prep(conv, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, n, gs, on);
                    gdp_scan(conv, rec_ab_ + (size_t) b.state * kRows * abw, abw, gs_ + (size_t) b.state * sf,
                             gs_ + (size_t) b.state * sf, n, gs, nullptr, on);
                }
            gdp_conv_commit(rec_in_, cc, (int64_t) kRows * cc, gconv_, g_.gdp_layers(), n, gs, on);
        };
        auto it = settle_graphs_.find(skey);
        if (it != settle_graphs_.end()) {
            if (!it->second.launch(on, err)) return false;
        } else {
            core::CapturedGraph gr;
            if (gr.begin(on, err)) {
                run_rb();
                if (gr.end(on, err) && gr.launch(on, err)) {
                    settle_graphs_.emplace(skey, std::move(gr));
                } else {
                    cudaGetLastError();
                    err.clear();
                    run_rb();
                }
            } else {
                cudaGetLastError();
                err.clear();
                run_rb();
            }
        }
    }
    return true;
}

// The last window's first `kept` rows (its position says how many) into the kept DeltaProduct states, and the MTP
// block's caches of the positions whose next token is now known.
bool Session::settle(int64_t pos, std::string& err) {
    int n = 0;
    if (!settle_gdp(pos, err, stream_, w_, n)) return false;
    if (pos == 0 || win_rows_ == 0) return true;
    if (m_.mtp()) {
        // the rows whose next token is known: the row before the window (h_last_) and the kept rows but the last
        const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;   // [from, to)
        if (from < to) {
            std::vector<int32_t> next;
            for (int64_t i = from; i < to; ++i) next.push_back(win_tok_[(size_t) (i + 1 - win_pos_)]);
            const float* h = tap_ + (size_t) (from - win_pos_) * g_.n_embd;
            if (from == win_pos_ - 1) {   // the row before the window first: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, from, 1, next.data(), ds_.w.hn, err)) return false;
                if (to - from > 1 && !mtp_history(w_, from + 1, (int) (to - from - 1), next.data() + 1, tap_, err)) return false;
            } else if (!mtp_history(w_, from, (int) (to - from), next.data(), h, err)) {
                return false;
            }
        }
        cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        mtp_next_ = to;
    }
    win_pos_ = pos;
    win_rows_ = 0;
    win_in_place_ = false;
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::mistral5
