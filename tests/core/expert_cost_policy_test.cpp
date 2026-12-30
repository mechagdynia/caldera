// tests/core/expert_cost_policy_test.cpp - unit tests for the MoE cost-based prefill split and active-expert
// residency protection policy (include/basalt/core/expert_cost_policy.hpp).
#include "basalt/core/expert_cost_policy.hpp"

#include <cstdio>
#include <vector>

namespace {

using namespace basalt::core::policy;

int g_failures = 0;

void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_failures;
}

void test_full_vram_noop() {
    ExpertCostParams p;
    p.h2d_gbps = 55.7;
    p.cpu_mem_gbps = 60.5;
    p.cpu_gflops = 350.0;
    p.gpu_tflops = 80.0;
    p.expert_bytes = 3500000;
    p.expert_flops_per_token = 2ull * 768 * 4096 * 2;
    p.all_experts_in_vram = true;

    check(decide_prefill_target(p, 1) == PrefillTarget::Gpu, "full-VRAM model routes 1-token expert to GPU (no-op)");
    check(decide_prefill_target(p, 16) == PrefillTarget::Gpu, "full-VRAM model routes 16-token expert to GPU (no-op)");
}

void test_prefill_cpu_gpu_split() {
    // R9700 (55.7 GB/s PCIe 5.0 H2D) + Ryzen 7 7700X (60.5 GB/s DDR5) + Mistral-5-Nano MXFP4 expert (~3.5 MB)
    ExpertCostParams p;
    p.h2d_gbps = 55.7;
    p.cpu_mem_gbps = 60.5;
    p.cpu_gflops = 350.0;
    p.gpu_tflops = 80.0;
    p.gpu_stage_overhead_us = 25.0;
    p.expert_bytes = 3500000;
    p.expert_flops_per_token = 2ull * 768 * 4096 * 2;
    p.all_experts_in_vram = false;

    check(decide_prefill_target(p, 1) == PrefillTarget::Cpu, "1-token offloaded expert prefers CPU over PCIe streaming");
    check(decide_prefill_target(p, 2) == PrefillTarget::Cpu, "2-token offloaded expert prefers CPU over PCIe streaming");
    check(decide_prefill_target(p, 64) == PrefillTarget::Gpu, "64-token offloaded expert prefers GPU streaming");
    check(decide_prefill_target(p, 256) == PrefillTarget::Gpu, "256-token offloaded expert prefers GPU streaming");

    // Monotonicity: once GPU wins at some token count k, GPU continues winning for all tokens > k
    bool saw_gpu = false;
    bool monotonic = true;
    for (int t = 1; t <= 256; ++t) {
        const PrefillTarget tgt = decide_prefill_target(p, t);
        if (tgt == PrefillTarget::Gpu) saw_gpu = true;
        else if (saw_gpu) monotonic = false;
    }
    check(saw_gpu && monotonic, "CPU->GPU decision boundary is strictly monotonic in token count");
}

void test_residency_and_recall_keep_hottest_ordering() {
    // Hot decode expert (looks=20, older stamp=100) beats one-off prefill expert (looks=1, newer stamp=5000)
    check(is_hotter_expert(20, 100, 1, 5000), "frequent decode expert outranks recently-touched one-off prefill expert");
    check(!is_hotter_expert(1, 5000, 20, 100), "one-off prefill expert does not outrank frequent decode expert");
    check(is_hotter_expert(5, 200, 5, 100), "recency breaks ties when decayed looks are equal");

    // Direct test of ExpertTier::recall frequency-first ordering vs legacy stamp-only ordering
    // Experts: e0 (looks=1, stamp=5000 - one-off prefill), e1 (looks=25, stamp=100 - hot decode),
    //          e2 (looks=12, stamp=300 - warm decode), e3 (looks=12, stamp=400 - warm decode, more recent)
    const uint16_t looks[4] = {1, 25, 12, 12};
    const uint64_t stamp[4] = {5000, 100, 300, 400};

    std::vector<int32_t> recalled = {0, 1, 2, 3};
    sort_recalled_experts(recalled, looks, stamp, /*use_looks=*/true);
    check(recalled == std::vector<int32_t>({1, 3, 2, 0}),
          "recall frequency-first ordering restores hot decode experts before one-off prefill experts");

    std::vector<int32_t> recalled_legacy = {0, 1, 2, 3};
    sort_recalled_experts(recalled_legacy, looks, stamp, /*use_looks=*/false);
    check(recalled_legacy == std::vector<int32_t>({0, 3, 2, 1}),
          "recall with policy disabled preserves legacy pure-recency ordering");

    // Direct test of ExpertTier::keep_hottest slot ordering
    // Slots 0..3 hold experts {0, 2, 1, 3}; keeping top 2 slots must retain experts 1 (slot 2) and 3 (slot 3).
    const int32_t owner[4] = {0, 2, 1, 3};
    std::vector<int32_t> kept_slots = {0, 1, 2, 3};
    sort_kept_slots(kept_slots, owner, looks, stamp, /*use_looks=*/true);
    check(kept_slots == std::vector<int32_t>({2, 3, 1, 0}),
          "keep_hottest frequency-first ordering keeps hot decode slots ahead of one-off prefill slots");

    // Prefill burst eviction protection (including when admit_margin == 0)
    check(protect_from_prefill_eviction(/*victim_looks=*/10, /*cand_looks=*/1, /*in_prefill_burst=*/true),
          "hot decode expert is protected from eviction during prefill burst");
    check(!protect_from_prefill_eviction(/*victim_looks=*/10, /*cand_looks=*/1, /*in_prefill_burst=*/false),
          "decode phase allows normal victim policy");
    check(!protect_from_prefill_eviction(/*victim_looks=*/1, /*cand_looks=*/1, /*in_prefill_burst=*/true),
          "cold resident expert (looks < 2) is not protected during prefill");
    check(!protect_from_prefill_eviction(/*victim_looks=*/5, /*cand_looks=*/8, /*in_prefill_burst=*/true),
          "hotter candidate is not blocked from replacing cooler victim");
}

void test_env_toggle() {
    check(!parse_cost_policy_env("0"), "BASALT_EXPERT_COST_POLICY=0 disables policy");
    check(parse_cost_policy_env("1"), "BASALT_EXPERT_COST_POLICY=1 enables policy");
    check(parse_cost_policy_env("01"), "BASALT_EXPERT_COST_POLICY=01 enables policy (matches vmm.cpp strcmp)");
    check(parse_cost_policy_env(""), "empty BASALT_EXPERT_COST_POLICY defaults to enabled");
    check(parse_cost_policy_env(nullptr), "unset BASALT_EXPERT_COST_POLICY defaults to enabled");
}

}  // namespace

int main() {
    test_full_vram_noop();
    test_prefill_cpu_gpu_split();
    test_residency_and_recall_keep_hottest_ordering();
    test_env_toggle();
    std::printf("expert_cost_policy_test: %s\n", g_failures == 0 ? "all passed" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
