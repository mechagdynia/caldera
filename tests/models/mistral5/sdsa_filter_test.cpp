// tests/models/mistral5/sdsa_filter_test.cpp - CPU verification of the exact sampled-threshold filtered SDSA
// top-k algorithm (lower-bound invariant, >= lb filtering, lower-index tie-break, ascending key_idx output,
// mixed depths, overflow-fallback contract, and BASALT_SDSA_FILTER decode-only/opt-in gating).
#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

uint32_t order_key(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

std::vector<int32_t> dense_topk_ref(const std::vector<float>& scores, int n, int top_k) {
    std::vector<int32_t> idx((size_t) n);
    for (int i = 0; i < n; ++i) idx[(size_t) i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const uint32_t ka = order_key(scores[(size_t) a]);
        const uint32_t kb = order_key(scores[(size_t) b]);
        return ka != kb ? (ka > kb) : (a < b);
    });
    idx.resize((size_t) top_k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

// Mirrors the 4-stage GPU filtered pipeline:
//   1) strided sample (step = min_n >= sample ? min_n / sample : 1)
//   2) exact k-th largest order_key in sample -> lb
//   3) contiguous splits emitting (order_key, key_idx) for order_key >= lb in strictly ascending key_idx order
//   4) exact radix/tie-break selection over concatenated sorted splits (or overflow -> false -> dense fallback)
bool filtered_topk_sim(const std::vector<float>& scores, int n, int min_n_in_tile, int top_k, int sample, int splits,
                       int per_split, std::vector<int32_t>& out, uint32_t& out_lb, size_t& out_survivors) {
    const int step = (min_n_in_tile >= sample) ? (min_n_in_tile / sample) : 1;
    std::vector<uint32_t> sk((size_t) sample, 0u);
    for (int j = 0; j < sample; ++j) {
        const int key = j * step;
        sk[(size_t) j] = (key < n) ? order_key(scores[(size_t) key]) : order_key(-std::numeric_limits<float>::infinity());
    }
    std::nth_element(sk.begin(), sk.begin() + (top_k - 1), sk.end(), std::greater<uint32_t>());
    const uint32_t lb = sk[(size_t) (top_k - 1)];
    out_lb = lb;

    const int split_keys = (n + splits - 1) / splits;
    std::vector<std::vector<std::pair<uint32_t, int32_t>>> lanes((size_t) splits);
    bool overflow = false;
    size_t total = 0;
    for (int sp = 0; sp < splits; ++sp) {
        const int k0 = sp * split_keys;
        const int k1 = std::min(k0 + split_keys, n);
        for (int key = k0; key < k1; ++key) {
            const uint32_t k = order_key(scores[(size_t) key]);
            if (k >= lb) {
                if ((int) lanes[(size_t) sp].size() < per_split) {
                    lanes[(size_t) sp].push_back({k, (int32_t) key});
                } else {
                    overflow = true;
                }
            }
        }
        total += lanes[(size_t) sp].size();
    }
    out_survivors = total;
    if (overflow || (int) total < top_k) return false;

    // Concatenate splits: guaranteed strictly ascending key_idx order.
    std::vector<std::pair<uint32_t, int32_t>> cand;
    cand.reserve(total);
    for (int sp = 0; sp < splits; ++sp) {
        for (const auto& e : lanes[(size_t) sp]) cand.push_back(e);
    }
    for (size_t i = 1; i < cand.size(); ++i) {
        if (cand[i].second <= cand[i - 1].second) {
            std::fprintf(stderr, "sdsa_filter_test: candidate list not strictly ascending\n");
            std::exit(1);
        }
    }

    // Exact threshold + tie count (mirrors idx_cand_topk_kernel + emit_4x_ordered).
    std::vector<uint32_t> keys(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) keys[i] = cand[i].first;
    std::nth_element(keys.begin(), keys.begin() + (top_k - 1), keys.end(), std::greater<uint32_t>());
    const uint32_t thr = keys[(size_t) (top_k - 1)];
    int above = 0;
    for (uint32_t k : keys)
        if (k > thr) ++above;
    const int want_ties = top_k - above;

    out.clear();
    out.reserve((size_t) top_k);
    int ties_taken = 0;
    for (const auto& e : cand) {
        if (e.first > thr) {
            out.push_back(e.second);
        } else if (e.first == thr && ties_taken < want_ties) {
            out.push_back(e.second);
            ++ties_taken;
        }
    }
    return (int) out.size() == top_k;
}

void run_case(const char* name, const std::vector<float>& scores, int min_n_in_tile, int top_k, int sample,
              int splits, int per_split, bool expect_overflow) {
    const int n = (int) scores.size();
    const auto ref = dense_topk_ref(scores, n, top_k);
    std::vector<int32_t> got;
    uint32_t lb = 0;
    size_t survivors = 0;
    const bool ok = filtered_topk_sim(scores, n, min_n_in_tile, top_k, sample, splits, per_split, got, lb, survivors);
    if (expect_overflow) {
        if (ok) {
            std::fprintf(stderr, "FAIL %s: expected overflow fallback, but succeeded\n", name);
            std::exit(1);
        }
        return;
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: unexpected overflow (survivors=%zu)\n", name, survivors);
        std::exit(1);
    }
    if (got != ref) {
        std::fprintf(stderr, "FAIL %s: filtered selection differs from dense reference\n", name);
        std::exit(1);
    }
}

void test_filter_mode_gating() {
    using basalt::models::mistral5::SdsaFilterMode;
    using basalt::models::mistral5::parse_sdsa_filter_mode;
    using basalt::models::mistral5::sdsa_filter_allows_rows;

    auto check = [](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL %s\n", msg);
            std::exit(1);
        }
    };

    // Default (unset / empty / "1" / unrecognized) -> DecodeOnly (rows <= 8).
    for (const char* v : {(const char*) nullptr, "", "1", "decode"}) {
        const SdsaFilterMode m = parse_sdsa_filter_mode(v);
        check(m == SdsaFilterMode::DecodeOnly, "default parses to DecodeOnly");
        check(!sdsa_filter_allows_rows(m, 0), "DecodeOnly rejects rows=0");
        check(!sdsa_filter_allows_rows(m, -1), "DecodeOnly rejects rows<0");
        check(sdsa_filter_allows_rows(m, 1), "DecodeOnly allows rows=1");
        check(sdsa_filter_allows_rows(m, 4), "DecodeOnly allows rows=4");
        check(sdsa_filter_allows_rows(m, 8), "DecodeOnly allows rows=8");
        check(!sdsa_filter_allows_rows(m, 9), "DecodeOnly rejects rows=9");
        check(!sdsa_filter_allows_rows(m, 32), "DecodeOnly rejects rows=32");
        check(!sdsa_filter_allows_rows(m, 64), "DecodeOnly rejects rows=64");
    }

    // "0" -> Off (disabled for all rows).
    {
        const SdsaFilterMode m = parse_sdsa_filter_mode("0");
        check(m == SdsaFilterMode::Off, "0 parses to Off");
        check(!sdsa_filter_allows_rows(m, 1), "Off rejects rows=1");
        check(!sdsa_filter_allows_rows(m, 8), "Off rejects rows=8");
        check(!sdsa_filter_allows_rows(m, 32), "Off rejects rows=32");
    }

    // "2" or "all" -> All (decode + wide prompt chunks).
    for (const char* v : {"2", "all"}) {
        const SdsaFilterMode m = parse_sdsa_filter_mode(v);
        check(m == SdsaFilterMode::All, "2/all parses to All");
        check(!sdsa_filter_allows_rows(m, 0), "All rejects rows=0");
        check(sdsa_filter_allows_rows(m, 1), "All allows rows=1");
        check(sdsa_filter_allows_rows(m, 8), "All allows rows=8");
        check(sdsa_filter_allows_rows(m, 9), "All allows rows=9");
        check(sdsa_filter_allows_rows(m, 32), "All allows rows=32");
        check(sdsa_filter_allows_rows(m, 64), "All allows rows=64");
    }
}

}  // namespace

int main() {
    test_filter_mode_gating();

    constexpr int kTop = 2048, kSample = 8192, kSplits = 8;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    // 1. Random 40,000 keys (normal long-context case: ~10k survivors, <25% of dense).
    {
        std::vector<float> s(40000);
        for (float& x : s) x = dist(rng);
        run_case("random_40k", s, 40000, kTop, kSample, kSplits, 4096, false);
    }
    // 2. Heavy boundary ties (only 16 distinct integer values across 40,000 keys).
    {
        std::vector<float> s(40000);
        for (float& x : s) x = (float) (rng() % 16);
        run_case("heavy_ties_40k", s, 40000, kTop, kSample, kSplits, 8192, false);
    }
    // 3. Signed zeros (-0.0f vs +0.0f) and negatives.
    {
        std::vector<float> s(36000);
        for (float& x : s) {
            const unsigned r = rng() % 5;
            x = r == 0 ? -0.0f : r == 1 ? +0.0f : dist(rng);
        }
        run_case("signed_zeros_36k", s, 36000, kTop, kSample, kSplits, 8192, false);
    }
    // 4. Mixed-depth tile (another row in same block has min_n_in_tile = 4096 < sample).
    {
        std::vector<float> s(36000);
        for (float& x : s) x = dist(rng);
        run_case("mixed_depth_step1", s, 4096, kTop, kSample, kSplits, 8192, false);
    }
    // 5. Adversarial all-equal distribution with tight per_split -> must trigger overflow cleanly.
    {
        std::vector<float> s(40000, 1.0f);
        run_case("adversarial_overflow", s, 40000, kTop, kSample, kSplits, 512, true);
    }
    // 6. Adversarial all-equal distribution with sufficient per_split -> exact lower-index 0..2047.
    {
        std::vector<float> s(40000, 1.0f);
        run_case("all_equal_exact", s, 40000, kTop, kSample, kSplits, 6000, false);
    }

    std::printf("sdsa_filter_test: ok (gating + 6 cases passed)\n");
    return 0;
}
