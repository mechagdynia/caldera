// include/basalt/core/expert_cost_policy.hpp - deterministic cost-based CPU/GPU prefill split and active-expert
// residency protection policy for RAM-offloaded MoE models.
//
// Full-VRAM models (all_experts_in_vram == true) bypass every check with zero overhead.
// Controlled by BASALT_EXPERT_COST_POLICY=0|1 (default 1) for clean A/B benchmarking.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::core::policy {

enum class PrefillTarget : uint8_t {
    Gpu = 0,
    Cpu = 1,
};

/// Hardware and model parameters for the MoE prefill CPU/GPU cost model.
struct ExpertCostParams {
    double h2d_gbps = 50.0;              ///< Measured PCIe host-to-device bandwidth (GB/s)
    double cpu_mem_gbps = 55.0;          ///< Host RAM read bandwidth (GB/s)
    double cpu_gflops = 350.0;           ///< Effective CPU dequant + GEMM throughput (GFLOP/s)
    double gpu_tflops = 80.0;            ///< Effective GPU MoE throughput (TFLOP/s)
    double gpu_stage_overhead_us = 25.0; ///< Per-expert staging/launch overhead on GPU (us)
    uint64_t expert_bytes = 0;           ///< Size of one offloaded expert blob in bytes
    uint64_t expert_flops_per_token = 0; ///< FLOPs per token routed to one expert
    bool all_experts_in_vram = false;    ///< True when every expert fits in VRAM (strict no-op)
};

/// Concise diagnostic counters for the cost-based prefill and residency policy.
struct ExpertCostStats {
    std::atomic<uint64_t> prefill_cpu_experts{0};
    std::atomic<uint64_t> prefill_gpu_experts{0};
    std::atomic<uint64_t> residency_protected{0};
    std::atomic<uint64_t> residency_evictions{0};

    void reset() {
        prefill_cpu_experts.store(0, std::memory_order_relaxed);
        prefill_gpu_experts.store(0, std::memory_order_relaxed);
        residency_protected.store(0, std::memory_order_relaxed);
        residency_evictions.store(0, std::memory_order_relaxed);
    }
};

/// Parses BASALT_EXPERT_COST_POLICY value matching vmm.cpp convention: "0" disables; unset, empty, or nonzero enables.
inline bool parse_cost_policy_env(const char* env) {
    return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") != 0;
}

/// Runtime A/B toggle: BASALT_EXPERT_COST_POLICY=0 disables the policy, =1 (default) enables it.
inline bool expert_cost_policy_enabled() {
    return parse_cost_policy_env(std::getenv("BASALT_EXPERT_COST_POLICY"));
}

/// Estimates microseconds to stream an offloaded expert over PCIe and execute `tokens` on GPU.
inline double estimate_gpu_stream_us(const ExpertCostParams& p, int tokens) {
    if (p.all_experts_in_vram || p.expert_bytes == 0) return 0.0;
    const double bw = std::max(p.h2d_gbps, 1.0);
    const double tflops = std::max(p.gpu_tflops, 1.0);
    const double xfer_us = static_cast<double>(p.expert_bytes) / (bw * 1e3);
    const double comp_us = static_cast<double>(std::max(tokens, 0)) * static_cast<double>(p.expert_flops_per_token) / (tflops * 1e6);
    return xfer_us + comp_us + p.gpu_stage_overhead_us;
}

/// Estimates microseconds to execute an offloaded expert in RAM on the CPU pool for `tokens` tokens
/// using a roofline model (memory streaming overlaps with SIMD FMA compute).
inline double estimate_cpu_compute_us(const ExpertCostParams& p, int tokens) {
    if (p.expert_bytes == 0) return 0.0;
    const double bw = std::max(p.cpu_mem_gbps, 1.0);
    const double gflops = std::max(p.cpu_gflops, 1.0);
    const double mem_us = static_cast<double>(p.expert_bytes) / (bw * 1e3);
    const double comp_us = static_cast<double>(std::max(tokens, 0)) * static_cast<double>(p.expert_flops_per_token) / (gflops * 1e3);
    return std::max(mem_us, comp_us);
}

/// Decides whether an offloaded expert with `tokens` routed to it should run on CPU or stream over PCIe to GPU.
/// Full-VRAM models always return Gpu immediately.
inline PrefillTarget decide_prefill_target(const ExpertCostParams& p, int tokens) {
    if (p.all_experts_in_vram || p.expert_bytes == 0) return PrefillTarget::Gpu;
    if (tokens <= 0) return PrefillTarget::Cpu;
    return estimate_cpu_compute_us(p, tokens) < estimate_gpu_stream_us(p, tokens)
               ? PrefillTarget::Cpu
               : PrefillTarget::Gpu;
}

/// Frequency-weighted residency comparator: prefers experts with higher decayed lookup count (`looks`),
/// breaking ties by recency (`stamp`). Protects hot decode experts from being ranked below one-off prefill touches.
inline bool is_hotter_expert(uint32_t looks_a, uint64_t stamp_a, uint32_t looks_b, uint64_t stamp_b) {
    if (looks_a != looks_b) return looks_a > looks_b;
    return stamp_a > stamp_b;
}

/// Orders a layer's expert IDs (used by ExpertTier::recall) from hottest to coldest:
/// frequency-first (`looks`, then `stamp`) when `use_looks && looks != nullptr`, else pure recency (`stamp`).
inline void sort_recalled_experts(std::vector<int32_t>& experts, const uint16_t* looks, const uint64_t* stamp,
                                  bool use_looks) {
    std::stable_sort(experts.begin(), experts.end(), [&](int32_t a, int32_t b) {
        if (use_looks && looks != nullptr) return is_hotter_expert(looks[a], stamp[a], looks[b], stamp[b]);
        return stamp[a] > stamp[b];
    });
}

/// Orders a layer's resident slot indices (used by ExpertTier::keep_hottest) from hottest to coldest:
/// frequency-first (`looks`, then `stamp`, then expert id) when `use_looks && looks != nullptr`, else recency + id.
inline void sort_kept_slots(std::vector<int32_t>& slots, const int32_t* owner, const uint16_t* looks,
                            const uint64_t* stamp, bool use_looks) {
    std::stable_sort(slots.begin(), slots.end(), [&](int32_t a, int32_t b) {
        const int ea = owner[a], eb = owner[b];
        if (use_looks && looks != nullptr) {
            const uint32_t la = looks[ea], lb = looks[eb];
            if (la != lb) return la > lb;
        }
        const uint64_t sa = stamp[ea], sb = stamp[eb];
        return sa != sb ? sa > sb : ea < eb;
    });
}

/// Returns true if a resident hot expert should be protected from eviction by a one-off prefill burst.
inline bool protect_from_prefill_eviction(uint32_t victim_looks, uint32_t candidate_looks,
                                          bool in_prefill_burst, uint32_t min_hot_looks = 2) {
    if (!in_prefill_burst) return false;
    return victim_looks >= min_hot_looks && candidate_looks < victim_looks;
}

}  // namespace basalt::core::policy
