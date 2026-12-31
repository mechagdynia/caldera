#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

inline double mistral5_off_card_expert_share(int64_t total_experts, int64_t gpu_resident_experts) {
    if (total_experts <= 0) return 0.0;
    const int64_t resident = std::clamp(gpu_resident_experts, int64_t{0}, total_experts);
    return static_cast<double>(total_experts - resident) / static_cast<double>(total_experts);
}

}  // namespace basalt::models::mistral5
