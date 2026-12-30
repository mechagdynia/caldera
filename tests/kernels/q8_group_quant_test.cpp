// tests/kernels/q8_group_quant_test.cpp - CPU unit test for INT8 KV group-scale finite clamping (#1999).
#include "basalt/kernels/q8_1_finite.hpp"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace basalt::kernels;

    // 1. q8_1_finite clamping
    check(q8_1_finite(0.0f) == 0.0f, "q8_1_finite(0) == 0");
    check(q8_1_finite(123.5f) == 123.5f, "q8_1_finite(normal) unchanged");
    check(q8_1_finite(-123.5f) == -123.5f, "q8_1_finite(-normal) unchanged");
    check(q8_1_finite(65504.0f) == 65504.0f, "q8_1_finite(kHalfMax) == kHalfMax");
    check(q8_1_finite(-65504.0f) == -65504.0f, "q8_1_finite(-kHalfMax) == -kHalfMax");
    check(q8_1_finite(1e5f) == kHalfMax, "q8_1_finite(1e5) clamped to +kHalfMax");
    check(q8_1_finite(-1e5f) == -kHalfMax, "q8_1_finite(-1e5) clamped to -kHalfMax");
    check(q8_1_finite(1e7f) == kHalfMax, "q8_1_finite(1e7) clamped to +kHalfMax");
    check(q8_1_finite(std::numeric_limits<float>::infinity()) == kHalfMax, "q8_1_finite(+Inf) clamped to +kHalfMax");
    check(q8_1_finite(-std::numeric_limits<float>::infinity()) == -kHalfMax, "q8_1_finite(-Inf) clamped to -kHalfMax");
    check(std::isnan(q8_1_finite(std::numeric_limits<float>::quiet_NaN())), "q8_1_finite(NaN) preserves NaN");

    // 2. q8_group_quant on zero, normal, boundary, overflow, and +Inf
    {
        const q8_group g = q8_group_quant(0.0f);
        check(g.sbits == 0 && g.sf == 0.0f && g.qcap == 0, "amax=0 -> zero scale & qcap");
    }
    {
        const q8_group g = q8_group_quant(12.7f);
        check(std::isfinite(g.sf) && g.sf > 0.0f && g.qcap == 127, "normal amax -> finite scale, qcap=127");
        check((g.sbits & 0x7c00u) != 0x7c00u, "normal amax -> non-inf/non-nan fp16 bits");
        check(std::fabs(127.0f * g.sf - 12.7f) < 0.05f, "normal amax -> accurate reconstruction");
    }
    for (float amax : {65504.0f, 1e5f, 1e7f, std::numeric_limits<float>::infinity()}) {
        const q8_group g = q8_group_quant(amax);
        check((g.sbits & 0x7c00u) != 0x7c00u, "extreme/Inf amax -> finite fp16 scale bits");
        check(std::isfinite(g.sf) && g.sf > 0.0f && g.sf <= kHalfMax, "extreme/Inf amax -> finite sf <= kHalfMax");
        check(g.qcap >= 1 && g.qcap <= 127, "extreme/Inf amax -> valid qcap in [1, 127]");
        check(std::isfinite((float) g.qcap * g.sf) && (float) g.qcap * g.sf <= kHalfMax,
              "extreme/Inf amax -> qcap * sf stays inside fp16 range");
    }

    // 3. End-to-end group quantization with a poisoned +/-Inf lane does not poison sibling lanes
    {
        const float vals[4] = {1.0f, -2.0f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        float amax = 0.0f;
        float clamped[4];
        for (int i = 0; i < 4; ++i) {
            clamped[i] = q8_1_finite(vals[i]);
            amax = std::fmax(amax, std::fabs(clamped[i]));
        }
        const q8_group g = q8_group_quant(amax);
        check(std::isfinite(g.sf) && g.sf > 0.0f, "poisoned group -> finite scale");
        for (int i = 0; i < 4; ++i) {
            const float qf = std::rint(clamped[i] / g.sf);
            const float cap = (float) g.qcap;
            const int8_t q = (int8_t) std::fmax(-cap, std::fmin(cap, qf));
            const float deq = (float) q * g.sf;
            check(std::isfinite(deq) && std::fabs(deq) <= kHalfMax, "poisoned group -> finite dequantized lane");
        }
    }

    if (g_fail) {
        std::printf("q8_group_quant_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("q8_group_quant_test: ok\n");
    return 0;
}
