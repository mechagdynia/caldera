// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mxfp4_col.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <cmath>
#include <cstdlib>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
bool beside_fusion_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_BESIDE_FUSION");
        return e && e[0] == '1';
    }();
    return on;
}
}  // namespace

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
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
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true);
        } else if (ex->prefetch_enabled()) {
            // Lookahead prefetch issues host-side predict() and dynamic per-layer overlay tables: run direct.
            embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true);
        } else {
            const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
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
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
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
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, const BesideArgs* beside,
                  bool* beside_ran) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    mx8(w, b.gdp.in, w.xa, rows, w.proj, !xq);
    const bool batch = !segs_.empty();
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * kRows * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window && !batch) {
        float* in = rec_in_ + (size_t) b.state * kRows * cc;
        float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
        if (gdp_decode_fused(w.xa, E, b.gdp.ab.w, w.proj, P, b.gdp.conv, cst, b.gdp.a_log, b.gdp.dt_bias, b.gdp.norm,
                             g_.rms_eps, st, gs_win_ + (size_t) b.state * sf, in, conv, ab, abw, rows, s, w.gn,
                             prompt_rows(rows) ? nullptr : w.xq, stream_)) {
            mx8(w, b.gdp.out, w.gn, rows, w.upd, prompt_rows(rows));
            return;
        }
    }
    bf16(b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * kRows * cc;
            float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            const bool fused = beside && gdp_scan_beside(conv, ab, abw, st, gs_win_ + (size_t) b.state * sf, rows, s,
                                                         w.go, *beside, stream_);
            if (beside_ran) *beside_ran = fused;
            if (!fused) gdp_scan(conv, ab, abw, st, gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);
        }
    } else {
        gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
        gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, prompt_rows(rows) ? nullptr : w.xq, stream_);
    mx8(w, b.gdp.out, w.gn, rows, w.upd, prompt_rows(rows));
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state, const BesideArgs* beside, bool* beside_ran) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    mx8(w, s.qkv, x, rows, w.proj, !xq);
    bf16(s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        kv_store(w.proj + (size_t) r0 * ld + qd, w.proj + (size_t) r0 * ld + qd + g_.head_dim, ld, pos + r0, n, sc, stream_);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_);
    };
    if (segs_.empty() || state == -1) {
        const bool fused = beside && !keys_only &&
                           sdsa_prep_beside(w.proj + qd, w.proj + qd + g_.head_dim, ld, w.iq, w.kw, kwr, s.k_norm,
                                            s.k_norm_b, g_.idx_eps, pos, rows, H, head_scale, c, w.qf, w.qw, *beside,
                                            stream_);
        if (beside_ran) *beside_ran = fused;
        if (!fused) keys_of_rows(c, 0, rows);
    } else {
        for (const Seg& sg : segs_) keys_of_rows(seg_cache(sg, state), sg.row0, sg.rows);
    }
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, bool xq, int state, const BesideArgs* beside, bool* beside_ran) {
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state, beside, beside_ran);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !prompt_rows(rows);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
        for (int r0 = row0; r0 < row0 + nrows; r0 += pass) {   // the scores' scratch holds a pass
            const int n = std::min(pass, row0 + nrows - r0);
            if (!idx_scores_topk_filtered(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H,
                                          g_.top_k, sc, kb, w.scores, w.score_cap, w.sel, stream_)) {
                idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc, kb,
                           w.scores, kb, stream_);
                idx_topk(w.scores, kb, pos + r0, n, g_.top_k, kb, w.sel, w.top_scr, stream_);
            }
            if (use_q8)
                sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb,
                                 w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_);
            else   // a prompt chunk: a block per row, no chunk scratch
                sdsa_attend_rows(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc,
                                 w.att + (size_t) r0 * qd, stream_);
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else {
        // each segment's indexer picks into its rows of w.sel, then one attention over every row, each on its own
        // session's cache (the batch's row table): a row's chunks and merge are what its own window's are
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache(sg, state);
            // the scores scratch holds score_cap floats: chunk the segment's rows so rows * keys fits it
            const int spass = (int) std::max<int64_t>(1, std::min<int64_t>(sg.rows, w.score_cap / std::max<int64_t>(sg.keys, 1)));
            for (int64_t off = 0; off < sg.rows; off += spass) {
                const int n = (int) std::min<int64_t>(spass, sg.rows - off);
                const int64_t r0 = sg.row0 + off;
                if (!idx_scores_topk_filtered(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H,
                                              g_.top_k, sc, sg.keys, w.scores, w.score_cap,
                                              w.sel + (size_t) r0 * g_.top_k, stream_)) {
                    idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k,
                               sc, sg.keys, w.scores, sg.keys, stream_);
                    idx_topk(w.scores, sg.keys, pos + r0, n, g_.top_k, sg.keys, w.sel + (size_t) r0 * g_.top_k, w.top_scr,
                             stream_);
                }
            }
            most = std::max(most, sg.keys);
        }
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        sdsa_attend_q8_1(w.proj, ld, pos, w.sel, rows, g_.n_head, g_.top_k, scale, c0, most, w.attn_scr, w.xq, stream_,
                         m_.batch().row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
    }
    mx8(w, s.out, w.att, rows, out, !use_q8);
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
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    ra.bias_in_logit_space = g_.router_bias_in_logit_space;
    if (prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        prompt_->route(x, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, stream_);
        prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
    } else {
        const int32_t* ids = moe_route(w, mw, x, rows, ring);
        decode_own(w, mw, rows, ids);
    }
}

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm,
                         const unsigned long long* eff_tab) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (!prompt_rows(rows) && ring && m_.experts()->off_card())
        m_.experts()->merge(mw.layer, rows, w.ex_rows, stream_, warm ? warm->w : nullptr,
                            warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0, eff_tab);
    else if (!prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    bf16(mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
const int32_t* Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring,
                                  const unsigned long long* eff_tab) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    ra.bias_in_logit_space = g_.router_bias_in_logit_space;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    int32_t* ids = off ? ex.choices(mw.layer) : w.ids;
    bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, ids, w.rw, stream_);
    bf16(mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    if (ring) ex.peer_send(mw.layer, rows, w.lat, ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, stream_, eff_tab);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, ids, stream_);
    }
    return ids;
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows, const int32_t* ids,
                         const unsigned long long* eff_tab) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts();
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);   // the card's own: after the doorbell, which the CPU waits on
    bk::moe_plan(ids, rows, k, g_.n_expert, eff_tab ? eff_tab : ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst,
                 w.ex_tok, stream_);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    L.down_by_cols = ex.down_by_cols();
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq) {
    if (prompt_rows(rows)) {
        prompt_->mlp(mw.sh_up, mw.sh_down, x, rows, out, stream_);
        return;
    }
    mx8(w, mw.sh_up, x, rows, w.ffh, !xq);
    glu(w, w.ffh, (int64_t) rows * mw.sh_up.rows);
    mx8(w, mw.sh_down, w.ffh, rows, out, false);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into the session's tap for a window or w.hn for a prompt, the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    void* xq = prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
    const bool fork = !prompt_rows(rows);
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const auto step = [&](StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
        pend = {};
    };
    const auto capture_taps = [&](size_t bi) {
        const MtpSidecarDevice* sc = m_.sidecar();
        if (!sc || !sc->taps_block((int) bi)) return;
        // Flush deferred residual write so w.streams reflects the true post-block output of block `bi`.
        step({}, {}, 0);
        for (int t = 0; t < sc->n_taps(); ++t) {
            if (sc->tap_layer(t) != (int) bi) continue;
            if (window && segs_.empty() && sidecar_taps_) {
                for (int r = 0; r < rows; ++r) {
                    cudaMemcpyAsync(sidecar_taps_ + ((size_t) t * kRows + (size_t) r) * E,
                                    w.streams + (size_t) r * kStreams * E, (size_t) E * 4,
                                    cudaMemcpyDeviceToDevice, stream_);
                }
            } else if (!window && sidecar_h_last_ && rows > 0) {
                // Prefill chunk: capture the last row's post-block state for the first draft after prefill.
                cudaMemcpyAsync(sidecar_h_last_ + (size_t) t * E,
                                w.streams + (size_t) (rows - 1) * kStreams * E, (size_t) E * 4,
                                cudaMemcpyDeviceToDevice, stream_);
            }
        }
    };
    const auto& blocks = m_.blocks();
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    for (size_t bi = first; bi < end; ++bi) {
        const BlockWeights& b = blocks[bi];
        if (b.b.kind == Kind::Mlp) {
            step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
            if (prompt_rows(rows)) {
                prompt_->mlp(b.up, b.down, w.xf, rows, w.upd, stream_);
            } else {
                mx8(w, b.up, w.xf, rows, w.ffh, !xq);
                glu(w, w.ffh, (int64_t) rows * b.up.rows);
                mx8(w, b.down, w.ffh, rows, w.upd, false);
            }
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
            capture_taps(bi);
            continue;
        }
        const unsigned long long* eff_tab = nullptr;
        const bool use_beside = fork && b.moe.layer >= 0 && segs_.empty() && rows >= 1 && rows <= 4 &&
                                beside_fusion_enabled() && m_.experts()->down_by_cols() &&
                                bk::mxfp4_down_col_fits(g_.n_latent, g_.n_ff_exp);
        BesideArgs beside_args{};
        bool beside_ran = false;
        const int32_t* routed_ids = nullptr;
        if (b.moe.layer >= 0) {
            step({b.moe.read, b.moe.norm, w.xr, nullptr}, {b.attn.read, b.attn_norm, w.xa, xq}, 2);
            if (fork) {   // the card's own experts beside the mixer
                // The router, the latent projection and what leaves the card go first, on this stream: the mixer's first
                // product fills every SM for a while, and a kernel forked behind it waits for that. The route ends with
                // the doorbell when experts are off the card, otherwise with the latent projection, a
                // kernel that calls pdl_wait before it reads or writes anything; the product's own pdl_wait therefore
                // still covers everything before it
                eff_tab = m_.experts()->active_tab(b.moe.layer, stream_, side_);
                routed_ids = moe_route(w, b.moe, w.xr, rows, true, eff_tab);
                if (use_beside) {
                    bk::native_quantize_q8_1(w.lat, w.exq, g_.n_latent, rows, stream_);
                    bk::moe_plan(routed_ids, rows, g_.n_used, g_.n_expert, eff_tab, w.ex_ptr,
                                 w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
                    beside_args = BesideArgs{w.ex_ptr, w.ex_start, w.ex_ng, w.ex_tok, w.exq, w.ex_scr, rows,
                                             g_.n_used, g_.n_latent, g_.n_ff_exp, g_.clamp};
                } else {
                    cudaEventRecord(fork_ev_, stream_);
                    cudaStreamWaitEvent(side_, fork_ev_, 0);
                    std::swap(stream_, side_);
                    {
                        const bk::PdlScope pdl(true, true);
                        decode_own(w, b.moe, rows, routed_ids, eff_tab);
                    }
                    m_.experts()->release_prefetch_bank(b.moe.layer, stream_);
                    std::swap(stream_, side_);
                    cudaEventRecord(join_ev_, side_);
                }
            } else {
                moe(w, b.moe, w.xr, rows, true, w.routed);   // release the expert rows for the mixer
            }
        } else {
            step({b.attn.read, b.attn_norm, w.xa, xq}, {}, 1);
        }
        if (b.b.kind == Kind::Gdp)
            gdp(w, b, rows, window, xq != nullptr, use_beside ? &beside_args : nullptr, &beside_ran);
        else
            sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state,
                 use_beside ? &beside_args : nullptr, &beside_ran);
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (b.moe.layer < 0) {
            capture_taps(bi);
            continue;
        }
        step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
        shared_expert(w, b.moe, w.xf, rows, w.upd, xq != nullptr);
        if (fork) {
            if (use_beside) {
                if (beside_ran) {
                    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, g_.n_latent, g_.n_ff_exp);
                    bk::native_expert_gateless(L, g_.clamp);
                    const int pairs = rows * g_.n_used;
                    bk::mxfp4_down_col(w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_scr, L.down_off,
                                       std::min(pairs, g_.n_expert), w.ex_rows, stream_);
                } else {
                    decode_own(w, b.moe, rows, routed_ids, eff_tab);
                }
                m_.experts()->release_prefetch_bank(b.moe.layer, stream_);
            } else {
                cudaStreamWaitEvent(stream_, join_ev_, 0);
            }
            if (pred_.enabled && segs_.empty() && rows <= kRows && m_.experts()->prefetch_enabled()) {
                const BlockWeights* next_moe = nullptr;
                for (size_t nj = bi + 1; nj < blocks.size(); ++nj) {
                    if (blocks[nj].moe.layer >= 0) {
                        next_moe = &blocks[nj];
                        break;
                    }
                }
                if (next_moe && next_moe->moe.layer < (int) pred_.ev.size()) {
                    const int k = g_.n_used, LT = g_.n_latent;
                    latent_combine(w.ex_rows, w.rw, rows, k, LT, b.moe.lat_norm, eps, pred_.latn, stream_, routed_ids,
                                   eff_tab);
                    bf16(b.moe.lat_up.w, E, LT, pred_.latn, rows, pred_.upd, E);
                    stream_peek2_read(w.streams, nullptr, nullptr, nullptr, w.upd, pred_.upd, b.ffn.write, b.ffn.retain,
                                      g_.max_forget, {next_moe->moe.read, next_moe->moe.norm, pred_.xr, nullptr}, eps,
                                      rows, E, stream_);
                    bk::RouterArgs ra;
                    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale;
                    ra.gate = bk::RouterGate::Sigmoid;
                    ra.bias_in_logit_space = g_.router_bias_in_logit_space;
                    bk::router_bf16(pred_.xr, next_moe->moe.router.w, next_moe->moe.bias, rows, ra, pred_.rlog,
                                    pred_.ids, pred_.rw, stream_);
                    int32_t* h_dst = pred_.h_ids + (size_t) next_moe->moe.layer * kRows * k;
                    cudaMemcpyAsync(h_dst, pred_.ids, (size_t) rows * k * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    stream_);
                    const cudaEvent_t ev = pred_.ev[(size_t) next_moe->moe.layer];
                    cudaEventRecord(ev, stream_);
                    m_.experts()->predict(next_moe->moe.layer, ev, h_dst, rows * k);
                }
            }
            const BlockWeights* nb = bi + 1 < blocks.size() ? &blocks[bi + 1] : nullptr;
            const Mx8* warm = !nb ? nullptr : nb->b.kind == Kind::Gdp ? &nb->gdp.in : nb->b.kind == Kind::Mlp ? &nb->up : &nb->sdsa.qkv;
            moe_finish(w, b.moe, rows, true, w.routed, warm, eff_tab);
        }
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
        capture_taps(bi);
    }
    if (only_block >= 0) {
        step({}, {}, 0);   // commit the pending residual before another chunk reuses the scratch
        return;
    }
    float* hn = window && segs_.empty() ? tap_ : w.hn;
    step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1);
    if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
        for (const Seg& sg : segs_)
            cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
        if (head > 0) mx8(w, m_.head(), w.hn, rows, m_.batch().logits);
        return;
    }
    if (head > 0) mx8(w, m_.head(), hn + (size_t) (rows - head) * E, head, logits_);
}

bool Session::prepare_sampling(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) {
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
                return false;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;
    return true;
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) {
    if (!prepare_sampling(r, t0, rows, st, err)) return nullptr;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
