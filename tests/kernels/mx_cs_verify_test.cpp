// tests/kernels/mx_cs_verify_test.cpp - CPU unit tests for the lossless 2-stage Cauchy-Schwarz bit-plane lm_head verifier:
// 1) f32_to_f16_round_up never rounds down
// 2) pack_val_row 64-bit ordering (negative/zero/positive floats + lowest-row tie-breaking)
// 3) Cauchy-Schwarz bound soundness across random, outlier, and near-zero vectors
// 4) End-to-end 2-stage CPU verifier matches brute-force exact argmax across adversarial ties & tight margins
#include "basalt/kernels/mx_cs_verify.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace basalt::kernels;

using CsVerifyTop1 = bool (MxCsHead::*)(const void*, int, int32_t*, const MxCsScratch&, void*) const;
static_assert(std::is_same_v<decltype(&MxCsHead::verify_top1), CsVerifyTop1>);
static_assert(!std::is_copy_constructible_v<MxCsScratch> && std::is_move_constructible_v<MxCsScratch>);

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_session_scratch_ownership() {
    MxCsScratch first, second;
    check(!first.valid() && !second.valid(), "each session starts with unallocated CS scratch");
    MxCsScratch moved(std::move(first));
    check(!first.valid() && !moved.valid() && !second.valid(), "CS scratch has move-only session ownership");
}

void test_f16_round_up() {
    const float vals[] = {0.0f, 1e-12f, 1e-7f, 6.0e-8f, 1e-5f, 1e-3f, 0.1f, 0.33333334f,
                          1.0f, 1.0001f, 7.5f, 123.456f, 4095.9f, 65503.5f, 65504.0f, 70000.0f};
    for (float v : vals) {
        const uint16_t h = f32_to_f16_round_up(v);
        const float back = cs_f16_to_f32(h);
        check(back >= v, "f32_to_f16_round_up never rounds down");
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1000.0f);
    for (int i = 0; i < 10000; ++i) {
        const float v = dist(rng);
        const float back = cs_f16_to_f32(f32_to_f16_round_up(v));
        check(back >= v, "random f32_to_f16_round_up >= v");
    }
}

void test_pack_val_row_ordering() {
    // Strictly increasing floats must produce strictly increasing packed keys.
    const float vals[] = {-1e6f, -10.5f, -0.001f, 0.0f, 0.001f, 1.0f, 42.25f, 1e6f};
    for (size_t i = 0; i + 1 < sizeof(vals) / sizeof(vals[0]); ++i) {
        check(pack_val_row(vals[i], 0) < pack_val_row(vals[i + 1], 999999u),
              "larger float always beats smaller float regardless of row");
    }
    // Exact tie: lowest row index must win (higher 64-bit packed key).
    check(pack_val_row(3.14f, 5) > pack_val_row(3.14f, 6), "lowest row wins positive tie");
    check(pack_val_row(-3.14f, 0) > pack_val_row(-3.14f, 100), "lowest row wins negative tie");
    check(pack_val_row(0.0f, 17) > pack_val_row(0.0f, 18), "lowest row wins zero tie");
    check(unpack_row(pack_val_row(2.5f, 123456u)) == 123456u, "unpack_row round-trip");
}

void test_cs_soundness_and_exact_argmax() {
    constexpr int V = 256;
    constexpr int K = 256;   // 8 groups x 32 dims
    constexpr int T = 8;
    std::mt19937 rng(12345);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<float> W((size_t) V * K), X((size_t) T * K);
    for (float& v : W) v = norm(rng);
    for (float& v : X) v = norm(rng);

    // Inject adversarial cases:
    // 1) Huge outlier in row 37.
    W[37 * K + 19] = 15.0f;
    // 2) Exact tie between rows 12 and 205 (copy row 12 into row 205; row 12 must win on tie).
    for (int i = 0; i < K; ++i) W[205 * K + i] = W[12 * K + i];
    // 3) Near-zero activation token t=6.
    for (int i = 0; i < K; ++i) X[6 * K + i] = 1e-6f * norm(rng);
    // 4) Tight margin: row 100 matches row 12 almost identically except +1e-3 on dim 0 for token t=7.
    for (int i = 0; i < K; ++i) {
        W[100 * K + i] = W[12 * K + i];
        X[7 * K + i] = W[12 * K + i];
    }
    W[100 * K + 0] += 0.05f;
    X[7 * K + 0] = std::fabs(X[7 * K + 0]) + 1.0f;

    // Brute-force exact argmax (lowest row wins ties).
    std::vector<int32_t> ref_ids(T, -1);
    for (int t = 0; t < T; ++t) {
        uint64_t best = 0;
        for (int r = 0; r < V; ++r) {
            float dot = 0.0f;
            for (int i = 0; i < K; ++i) dot += W[(size_t) r * K + i] * X[(size_t) t * K + i];
            best = std::max(best, pack_val_row(dot, (uint32_t) r));
        }
        ref_ids[t] = (int32_t) unpack_row(best);
    }

    std::vector<int32_t> got_ids(T, -1);
    int surviving = 0;
    cs_verify_ref_cpu(W.data(), X.data(), V, K, T, got_ids.data(), &surviving);
    for (int t = 0; t < T; ++t) {
        check(got_ids[t] == ref_ids[t], "2-stage CS verifier matches exact brute-force argmax");
    }
    check(surviving < T * (V / kCsTileRows), "2-stage CS verifier actually prunes tiles");
}

}  // namespace

int main() {
    test_session_scratch_ownership();
    test_f16_round_up();
    test_pack_val_row_ordering();
    test_cs_soundness_and_exact_argmax();
    std::printf("mx_cs_verify_test: ok\n");
    return 0;
}
