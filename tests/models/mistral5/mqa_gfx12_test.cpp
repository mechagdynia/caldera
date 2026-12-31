// tests/models/mistral5/mqa_gfx12_test.cpp - CPU unit tests for gfx1201-native sparse MQA:
// 1) Online log2 softmax + chunk merge (m_ref * ln2) equivalence vs exact FP64 softmax
// 2) KvFmt::Int8 / KvFmt::Fp8 group-scale folding parity (K halves 0..127 / 128..255 + V scales folded into P)
// 3) global_load_tr_b128 lane-to-(key_in_16, dim_byte_offset) transpose indexing coverage
#include "models/mistral5/kernels/sdsa_attend_gfx12.cuh"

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

void test_log2_online_softmax_and_chunk_merge() {
    // 128 keys split into 2 chunks of 64 (each chunk processed in 4 x 16-key tiles using log2 online softmax),
    // then merged using expf(parts[c].m - M) where parts[c].m = m_ref_log2 * kGfx12Ln2.
    constexpr int N = 128;
    constexpr int D = 16;
    constexpr int kChunk = 64;
    const float scale = 1.0f / std::sqrt(256.0f);
    const float sscale = scale * kGfx12Log2E;

    std::vector<float> scores(N), v(N * D);
    for (int i = 0; i < N; ++i) {
        scores[i] = std::sin((float) (i + 1) * 0.37f) * 40.0f;
        for (int d = 0; d < D; ++d) v[i * D + d] = std::cos((float) (i * 13 + d * 7) * 0.11f);
    }

    // Exact FP64 reference.
    double max_s = -1e300;
    for (int i = 0; i < N; ++i) max_s = std::max(max_s, (double) scores[i] * scale);
    double sum_p = 0.0;
    std::vector<double> ref(D, 0.0);
    for (int i = 0; i < N; ++i) {
        const double p = std::exp((double) scores[i] * scale - max_s);
        sum_p += p;
        for (int d = 0; d < D; ++d) ref[d] += p * v[i * D + d];
    }
    for (int d = 0; d < D; ++d) ref[d] /= sum_p;

    // 2 chunks of 64 keys using log2 online softmax + wave-uniform max-skip.
    float part_m[2], part_l[2];
    std::vector<float> part_o[2];
    for (int c = 0; c < 2; ++c) {
        float m_ref = -3.0e38f, l_i = 0.0f;
        part_o[c].assign(D, 0.0f);
        for (int t0 = c * kChunk; t0 < (c + 1) * kChunk; t0 += 16) {
            float smax = -INFINITY;
            for (int j = 0; j < 16; ++j) smax = std::max(smax, scores[t0 + j] * sscale);
            if (smax > m_ref) {
                const float mnew = std::max(m_ref, smax);
                const float alpha = std::exp2(m_ref - mnew);
                for (int d = 0; d < D; ++d) part_o[c][d] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
            }
            for (int j = 0; j < 16; ++j) {
                const float p = std::exp2(scores[t0 + j] * sscale - m_ref);
                l_i += p;
                for (int d = 0; d < D; ++d) part_o[c][d] += p * v[(t0 + j) * D + d];
            }
        }
        part_m[c] = m_ref * kGfx12Ln2;   // natural-log conversion for Caldera merge_kernel
        part_l[c] = l_i;
    }

    // Caldera merge_kernel (natural expf).
    const float M = std::max(part_m[0], part_m[1]);
    const float a0 = std::exp(part_m[0] - M), a1 = std::exp(part_m[1] - M);
    const float L = part_l[0] * a0 + part_l[1] * a1;
    for (int d = 0; d < D; ++d) {
        const float got = (part_o[0][d] * a0 + part_o[1][d] * a1) / L;
        check(std::fabs(got - (float) ref[d]) < 1e-5f, "online log2 softmax + chunk merge matches FP64");
    }
}

void test_group_scale_folding() {
    // Verify K half-scales (0..127, 128..255) and V half-scales folded into P produce identical attention output.
    constexpr int D = 256;
    const float ks0 = 0.03125f, ks1 = 0.0625f, vs0 = 0.015625f, vs1 = 0.046875f;
    std::vector<float> q(D);
    std::vector<int8_t> kq(D), vq(D);
    for (int d = 0; d < D; ++d) {
        q[d] = std::sin((float) (d + 1) * 0.17f);
        kq[d] = (int8_t) ((d * 19 + 5) % 200 - 100);
        vq[d] = (int8_t) ((d * 23 + 11) % 200 - 100);
    }
    // Direct dequantized dot product.
    double dot_ref = 0.0;
    for (int d = 0; d < 128; ++d) dot_ref += (double) q[d] * ((double) kq[d] * ks0);
    for (int d = 128; d < 256; ++d) dot_ref += (double) q[d] * ((double) kq[d] * ks1);

    // Split-half scaled dot product (as in step_16keys).
    float s0 = 0.0f, s1 = 0.0f;
    for (int d = 0; d < 128; ++d) s0 += q[d] * (float) kq[d];
    for (int d = 128; d < 256; ++d) s1 += q[d] * (float) kq[d];
    const float dot_got = s0 * ks0 + s1 * ks1;
    check(std::fabs(dot_got - (float) dot_ref) < 1e-4f, "split K group-scale dot matches");

    // V scale folded into P (p * vs0 for d < 128, p * vs1 for d >= 128).
    const float p = 0.42f;
    for (int d = 0; d < D; ++d) {
        const float vs = d < 128 ? vs0 : vs1;
        const float ref_v = p * ((float) vq[d] * vs);
        const float folded_v = (p * vs) * (float) vq[d];
        check(std::fabs(ref_v - folded_v) < 1e-6f, "V scale folded into P matches");
    }
}

void test_tr_b128_indexing() {
    // Verify 8 x global_load_tr_b128 calls (p = 0..7) across all 32 lanes cover all 16 keys x 256 V bytes
    // (16 bytes per lane per p -> 32 lanes * 16 bytes * 8 = 4096 bytes = 16 keys * 256 V bytes) exactly once.
    std::vector<int> seen(16 * 256, 0);
    for (int p = 0; p < 8; ++p) {
        for (int lane = 0; lane < 32; ++lane) {
            const Gfx12TrVAddr addr = gfx12_tr_v_addr(lane, p);
            check(addr.key_in_16 >= 0 && addr.key_in_16 < 16, "key_in_16 in [0, 16)");
            check(addr.v_byte_off >= 0 && addr.v_byte_off + 16 <= 256, "v_byte_off + 16 in [0, 256]");
            check((addr.v_byte_off & 15) == 0, "16-byte aligned V load");
            for (int b = 0; b < 16; ++b) seen[addr.key_in_16 * 256 + addr.v_byte_off + b] += 1;
        }
    }
    for (int v : seen) check(v == 1, "every (key_in_16, V byte) loaded exactly once");
}

}  // namespace

int main() {
    test_log2_online_softmax_and_chunk_merge();
    test_group_scale_folding();
    test_tr_b128_indexing();
    std::printf("mistral5_mqa_gfx12_test: ok\n");
    return 0;
}
