#include "basalt/spec/draft_policy.hpp"
#include "models/mistral5/expert_share.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

bool near(double actual, double expected) {
    return std::abs(actual - expected) < 1e-12;
}

}  // namespace

int main() {
    using basalt::models::mistral5::mistral5_off_card_expert_share;
    using basalt::spec::DraftPolicy;

    const double all_vram = mistral5_off_card_expert_share(64, 64);
    const double partial_offload = mistral5_off_card_expert_share(64, 48);
    const double all_off_card = mistral5_off_card_expert_share(64, 0);
    check(all_vram == 0.0, "all experts on GPUs have no off-card share");
    check(partial_offload == 0.25, "RAM/file experts contribute to the non-VRAM share");
    check(all_off_card == 1.0, "all RAM/file experts have full off-card share");
    check(mistral5_off_card_expert_share(0, 0) == 0.0, "empty tier has zero off-card share");

    const DraftPolicy resident(8, 0.03, true, all_vram);
    const DraftPolicy partial(8, 0.03, true, partial_offload);
    const DraftPolicy spilled(8, 0.03, true, all_off_card);
    check(near(resident.cost_ms(1), 1.0) && near(resident.cost_ms(2), 1.14),
          "all-VRAM Mistral 5 starts with the resident cost shape");
    check(near(partial.cost_ms(2), 1.27125) && partial.cost_ms(8) > resident.cost_ms(8),
          "partial offload blends the initial Mistral 5 cost shape toward the spilled prior");
    check(near(spilled.cost_ms(2), 1.35), "fully off-card Mistral 5 starts with the spilled cost shape");

    std::puts("mistral5_expert_share_test: ok");
    return 0;
}
