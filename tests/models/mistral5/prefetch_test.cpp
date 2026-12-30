// tests/models/mistral5/prefetch_test.cpp - CPU unit tests for Shortcut-MoE lookahead prefetch:
// 1) stream_peek2_read CPU reference math (2-step residual + read without mutating streams)
// 2) PrefetchPlanner parity-bank state machine (bank alternation, dedup, stale drop, capacity clamp, zero resident eviction)
#include "models/mistral5/prefetch_queue.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace basalt::models::mistral5;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Reference 1-step stream_step (mutates streams in place, optional read).
void ref_stream_step(std::vector<float>& streams, const float* u, const float* u2,
                     const float* wr_l, const float* ret_l, float max_forget,
                     const float* rd_l, const float* norm, float eps, int rows, int W,
                     float* out) {
    constexpr int S = 3;
    float wr[S] = {}, ret[S] = {}, f[S] = {};
    if (wr_l) {
        for (int s = 0; s < S; ++s) {
            wr[s] = 2.0f * sigmoid(wr_l[s]);
            ret[s] = 1.0f - max_forget * sigmoid(-ret_l[s]);
        }
    }
    if (rd_l) {
        for (int s = 0; s < S; ++s) f[s] = sigmoid(rd_l[s]);
    }
    for (int r = 0; r < rows; ++r) {
        float* xr = streams.data() + (size_t) r * S * W;
        if (wr_l) {
            for (int i = 0; i < W; ++i) {
                const float upd = u[(size_t) r * W + i] + (u2 ? u2[(size_t) r * W + i] : 0.0f);
                for (int s = 0; s < S; ++s) xr[(size_t) s * W + i] = xr[(size_t) s * W + i] * ret[s] + upd * wr[s];
            }
        }
        if (rd_l && out) {
            std::vector<float> o((size_t) W, 0.0f);
            float ss = 0.0f;
            for (int i = 0; i < W; ++i) {
                float t = 0.0f;
                for (int s = 0; s < S; ++s) t += f[s] * xr[(size_t) s * W + i];
                o[(size_t) i] = t;
                ss += t * t;
            }
            const float inv = 1.0f / std::sqrt(ss / (float) W + eps);
            for (int i = 0; i < W; ++i) out[(size_t) r * W + i] = o[(size_t) i] * inv * norm[i];
        }
    }
}

// Reference read-only stream_peek2_read (never mutates streams).
void ref_stream_peek2_read(const std::vector<float>& streams,
                           const float* u0, const float* w0, const float* r0,
                           const float* u1, const float* u1b, const float* w1, const float* r1,
                           float max_forget, const float* rd_l, const float* norm, float eps,
                           int rows, int W, float* out) {
    constexpr int S = 3;
    float wr0[S] = {}, ret0[S] = {}, wr1[S] = {}, ret1[S] = {}, f[S] = {};
    if (w0) {
        for (int s = 0; s < S; ++s) {
            wr0[s] = 2.0f * sigmoid(w0[s]);
            ret0[s] = 1.0f - max_forget * sigmoid(-r0[s]);
        }
    }
    if (w1) {
        for (int s = 0; s < S; ++s) {
            wr1[s] = 2.0f * sigmoid(w1[s]);
            ret1[s] = 1.0f - max_forget * sigmoid(-r1[s]);
        }
    }
    for (int s = 0; s < S; ++s) f[s] = sigmoid(rd_l[s]);
    for (int r = 0; r < rows; ++r) {
        const float* xr = streams.data() + (size_t) r * S * W;
        std::vector<float> o((size_t) W, 0.0f);
        float ss = 0.0f;
        for (int i = 0; i < W; ++i) {
            const float v0 = w0 ? u0[(size_t) r * W + i] : 0.0f;
            const float v1 = w1 ? (u1[(size_t) r * W + i] + (u1b ? u1b[(size_t) r * W + i] : 0.0f)) : 0.0f;
            float t = 0.0f;
            for (int s = 0; s < S; ++s) {
                float xs = xr[(size_t) s * W + i];
                if (w0) xs = xs * ret0[s] + v0 * wr0[s];
                if (w1) xs = xs * ret1[s] + v1 * wr1[s];
                t += f[s] * xs;
            }
            o[(size_t) i] = t;
            ss += t * t;
        }
        const float inv = 1.0f / std::sqrt(ss / (float) W + eps);
        for (int i = 0; i < W; ++i) out[(size_t) r * W + i] = o[(size_t) i] * inv * norm[i];
    }
}

void test_peek2_math() {
    const int rows = 4, W = 256;
    const float mf = 0.35f, eps = 1e-5f;
    std::vector<float> st((size_t) rows * 3 * W);
    std::vector<float> u0((size_t) rows * W), u1((size_t) rows * W), u1b((size_t) rows * W), norm((size_t) W);
    for (size_t i = 0; i < st.size(); ++i) st[i] = std::sin((float) (i + 1) * 0.13f);
    for (size_t i = 0; i < u0.size(); ++i) {
        u0[i] = std::cos((float) (i + 3) * 0.07f);
        u1[i] = std::sin((float) (i + 5) * 0.11f);
        u1b[i] = std::cos((float) (i + 7) * 0.05f);
    }
    for (int i = 0; i < W; ++i) norm[(size_t) i] = 0.7f + 0.3f * std::sin((float) i * 0.19f);
    const float w0[3] = {-0.4f, 0.2f, 0.8f}, r0[3] = {0.3f, -0.5f, 0.1f};
    const float w1[3] = {0.5f, -0.3f, 0.2f}, r1[3] = {-0.2f, 0.6f, -0.1f};
    const float rdl[3] = {0.1f, -0.2f, 0.4f};

    // Compare read-only peek2 against 2 sequential mutating stream_step calls.
    std::vector<float> st_copy = st;
    std::vector<float> ref_out((size_t) rows * W, 0.0f), peek_out((size_t) rows * W, 0.0f);
    ref_stream_step(st_copy, u0.data(), nullptr, w0, r0, mf, nullptr, nullptr, eps, rows, W, nullptr);
    ref_stream_step(st_copy, u1.data(), u1b.data(), w1, r1, mf, rdl, norm.data(), eps, rows, W, ref_out.data());
    ref_stream_peek2_read(st, u0.data(), w0, r0, u1.data(), u1b.data(), w1, r1, mf, rdl, norm.data(), eps, rows, W,
                          peek_out.data());
    for (size_t i = 0; i < ref_out.size(); ++i)
        check(std::fabs(ref_out[i] - peek_out[i]) < 1e-6f, "peek2 matches 2x stream_step");

    // Also test write0=nullptr (post-mixer streams already committed, applying only FFN write1).
    std::vector<float> st_copy2 = st;
    ref_stream_step(st_copy2, u1.data(), u1b.data(), w1, r1, mf, rdl, norm.data(), eps, rows, W, ref_out.data());
    ref_stream_peek2_read(st, nullptr, nullptr, nullptr, u1.data(), u1b.data(), w1, r1, mf, rdl, norm.data(), eps, rows,
                          W, peek_out.data());
    for (size_t i = 0; i < ref_out.size(); ++i)
        check(std::fabs(ref_out[i] - peek_out[i]) < 1e-6f, "peek2 (write0=null) matches 1x stream_step");
}

void test_prefetch_planner() {
    constexpr int kLayers = 6;
    constexpr int kExperts = 32;
    constexpr int kStage = 4;
    PrefetchPlanner pl(kLayers, kExperts, kStage);

    // Resident map (const snapshot to verify zero mutation/eviction).
    std::vector<uint8_t> on_card((size_t) kLayers * kExperts, 0);
    std::vector<uint8_t> on_peer((size_t) kLayers * kExperts, 0);
    std::vector<uint8_t> has_blob((size_t) kLayers * kExperts, 1);
    for (int l = 0; l < kLayers; ++l) {
        on_card[(size_t) l * kExperts + 0] = 1;
        on_card[(size_t) l * kExperts + 1] = 1;
        on_peer[(size_t) l * kExperts + 2] = 1;
        has_blob[(size_t) l * kExperts + 3] = 0;   // file-only / unavailable
    }
    const std::vector<uint8_t> on_card_before = on_card;

    // 1) Layer 0 predicts layer 1 (bank 1): deduplication, skipping resident/peer/no-blob, capacity clamp to kStage=4.
    pl.consume(0);
    const int32_t preds1[] = {0, 1, 2, 3, -1, 99, 5, 6, 5, 7, 8, 9, 10};
    PrefetchPlan p1 = pl.plan(1, preds1, (int) (sizeof(preds1) / sizeof(preds1[0])), on_card.data(), on_peer.data(),
                              has_blob.data());
    check(p1.layer == 1 && p1.bank == 1 && p1.count == kStage, "layer 1 plan uses bank 1 and clamps to kStage");
    check(p1.experts[0] == 5 && p1.experts[1] == 6 && p1.experts[2] == 7 && p1.experts[3] == 8,
          "layer 1 plan deduplicates and skips resident/peer/invalid");
    check(p1.slots[0] == 0 && p1.slots[1] == 1 && p1.slots[2] == 2 && p1.slots[3] == 3, "contiguous bank slots");
    pl.commit_staged(p1);
    check(pl.bank_ready_for(1), "bank 1 ready for layer 1");
    check(!pl.bank_ready_for(0) && !pl.bank_ready_for(2), "other layers not ready");
    check(pl.is_staged(1, 5) && pl.is_staged(1, 8) && !pl.is_staged(1, 9) && !pl.is_staged(1, 0),
          "staged mask matches planned experts");

    // 2) Duplicate prediction for same layer 1 is dropped.
    PrefetchPlan p1_dup = pl.plan(1, preds1, 13, on_card.data(), on_peer.data(), has_blob.data());
    check(p1_dup.count == 0, "duplicate prediction for layer 1 dropped");

    // 3) Layer 1 arrives, predicts layer 2 (bank 0) while bank 1 remains intact for layer 1!
    pl.consume(1);
    const int32_t preds2[] = {11, 12, 11};
    PrefetchPlan p2 = pl.plan(2, preds2, 3, on_card.data(), on_peer.data(), has_blob.data());
    check(p2.layer == 2 && p2.bank == 0 && p2.count == 2, "layer 2 targets bank 0");
    check(p2.experts[0] == 11 && p2.experts[1] == 12, "layer 2 deduped experts");
    pl.commit_staged(p2);
    check(pl.bank_ready_for(1) && pl.is_staged(1, 5), "bank 1 still intact while bank 0 stages layer 2");
    check(pl.bank_ready_for(2) && pl.is_staged(2, 11), "bank 0 ready for layer 2");

    // 4) Stale prediction for already-consumed layer 1 is dropped.
    PrefetchPlan stale = pl.plan(1, preds1, 13, on_card.data(), on_peer.data(), has_blob.data());
    check(stale.count == 0, "stale prediction dropped");

    // 5) Out-of-range layer is dropped.
    PrefetchPlan oob = pl.plan(kLayers, preds2, 3, on_card.data(), on_peer.data(), has_blob.data());
    check(oob.count == 0, "out-of-range layer dropped");

    // 6) Reset clears all banks and expected_layer.
    pl.reset();
    check(!pl.bank_ready_for(1) && !pl.bank_ready_for(2) && pl.expected_layer() == 0, "reset clears state");
    check(on_card == on_card_before, "resident slot array never mutated");

    // 7) Regression: stale commit_staged() rejection & launch-time snapshot isolation (TOCTOU fix).
    pl.activate_layer(0);
    // Plan for layer 1 before layer 1 activates, then activate layer 1 BEFORE commit arrives.
    PrefetchPlan late_p1 = pl.plan(1, preds1, 13, on_card.data(), on_peer.data(), has_blob.data());
    check(late_p1.count == kStage, "late plan built before layer 1 activation");
    const bool l1_used_overlay = pl.activate_layer(1);
    check(!l1_used_overlay, "layer 1 launched without overlay when commit not yet landed");
    check(!pl.commit_staged(late_p1), "stale commit_staged() rejected after layer 1 activated");
    check(!pl.is_launched_staged(1, 5), "serve() snapshot for layer 1 stays false after rejected commit");

    // Layer 2 commits BEFORE activation, then layer 4 reuses bank 0 while layer 2's doorbell snapshot is read.
    PrefetchPlan p2_ok = pl.plan(2, preds2, 3, on_card.data(), on_peer.data(), has_blob.data());
    check(pl.commit_staged(p2_ok), "in-time commit_staged() for layer 2 succeeds");
    check(pl.activate_layer(2), "layer 2 activates with overlay");
    check(pl.is_launched_staged(2, 11) && pl.is_launched_staged(2, 12), "layer 2 snapshot has staged experts");
    // Advance to layer 3 and stage layer 4 into bank 0 (overwriting bank 0's live staged_mask_).
    pl.activate_layer(3);
    const int32_t preds4[] = {20, 21};
    PrefetchPlan p4 = pl.plan(4, preds4, 2, on_card.data(), on_peer.data(), has_blob.data());
    check(p4.bank == 0 && pl.commit_staged(p4), "layer 4 reuses bank 0");
    // Layer 2's launch-time snapshot MUST remain intact despite bank 0 reuse!
    check(pl.is_launched_staged(2, 11) && pl.is_launched_staged(2, 12) && !pl.is_launched_staged(2, 20),
          "launch-time snapshot immune to subsequent bank reuse");
}

}  // namespace

int main() {
    test_peek2_math();
    test_prefetch_planner();
    std::printf("mistral5_prefetch_test: ok\n");
    return 0;
}
