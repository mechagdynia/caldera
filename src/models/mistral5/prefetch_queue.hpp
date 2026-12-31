// src/models/mistral5/prefetch_queue.hpp - pure-CPU state machine for double-buffered Shortcut-MoE lookahead H2D
// prefetch staging (2 parity banks, zero eviction of resident ExpertTier LRU slots).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kDefaultPrefetchSlots = 8;
constexpr int kMaxPrefetchSlots = 32;

struct PrefetchPlan {
    int layer = -1;
    int bank = 0;
    int count = 0;
    std::array<int32_t, kMaxPrefetchSlots> experts{};
    std::array<int, kMaxPrefetchSlots> slots{};
};

/// Parity-bank planner for non-evicting Shortcut-MoE lookahead prefetch.
/// - Bank index is `layer & 1`: layer L reads bank `L & 1` while layer L+1 prefetches into bank `(L+1) & 1`.
/// - Stale predictions (layer < expected_layer or already planned for that bank/layer) are dropped.
/// - Never mutates resident (`on_card`) or peer (`on_peer`) placement arrays.
class PrefetchPlanner {
public:
    PrefetchPlanner() = default;
    PrefetchPlanner(int n_layers, int n_expert, int k_stage = kDefaultPrefetchSlots) {
        init(n_layers, n_expert, k_stage);
    }

    void init(int n_layers, int n_expert, int k_stage = kDefaultPrefetchSlots) {
        n_layers_ = std::max(0, n_layers);
        n_expert_ = std::max(0, n_expert);
        k_stage_ = std::clamp(k_stage, 1, kMaxPrefetchSlots);
        for (int b = 0; b < 2; ++b) staged_mask_[b].assign((size_t) n_expert_, 0);
        launched_mask_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);
        reset();
    }

    void reset() {
        expected_layer_ = 0;
        for (int b = 0; b < 2; ++b) {
            bank_layer_[b] = -1;
            bank_count_[b] = 0;
            std::fill(staged_mask_[b].begin(), staged_mask_[b].end(), (uint8_t) 0);
        }
        std::fill(launched_mask_.begin(), launched_mask_.end(), (uint8_t) 0);
    }

    int k_stage() const { return k_stage_; }
    int expected_layer() const { return expected_layer_; }
    int bank_layer(int bank) const { return bank_layer_[bank & 1]; }
    int bank_count(int bank) const { return bank_count_[bank & 1]; }

    /// Build a non-evicting staging plan for `next_layer` from predicted expert IDs.
    /// Returns an empty plan (`count == 0`) if stale, out of range, duplicate, or all predicted experts are resident.
    PrefetchPlan plan(int next_layer, const int32_t* pred_ids, int count,
                      const uint8_t* on_card, const uint8_t* on_peer,
                      const uint8_t* has_host_blob) {
        PrefetchPlan out{};
        if (next_layer < expected_layer_ || next_layer >= n_layers_ || !pred_ids || count <= 0) return out;
        const int bank = next_layer & 1;
        // Do not overwrite a bank already prepared for the same layer or a currently active layer.
        if (bank_layer_[bank] == next_layer) return out;
        const size_t base = (size_t) next_layer * (size_t) n_expert_;
        out.layer = next_layer;
        out.bank = bank;
        for (int i = 0; i < count && out.count < k_stage_; ++i) {
            const int32_t e = pred_ids[i];
            if (e < 0 || e >= n_expert_) continue;
            if (on_card && on_card[base + (size_t) e]) continue;
            if (on_peer && on_peer[base + (size_t) e]) continue;
            if (has_host_blob && !has_host_blob[base + (size_t) e]) continue;
            bool dup = false;
            for (int j = 0; j < out.count; ++j) {
                if (out.experts[(size_t) j] == e) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            out.experts[(size_t) out.count] = e;
            out.slots[(size_t) out.count] = out.count;
            ++out.count;
        }
        return out;
    }

    /// Record that `plan` has been staged into `plan.bank`.
    /// Rejects stale commits (`p.layer < expected_layer_`) and returns false so a late prediction never
    /// mutates bank state after `p.layer` has already been activated.
    bool commit_staged(const PrefetchPlan& p) {
        if (p.layer < expected_layer_ || p.layer >= n_layers_ || p.count <= 0) return false;
        const int b = p.bank & 1;
        std::fill(staged_mask_[b].begin(), staged_mask_[b].end(), (uint8_t) 0);
        bank_layer_[b] = p.layer;
        bank_count_[b] = p.count;
        for (int i = 0; i < p.count; ++i) {
            const int32_t e = p.experts[(size_t) i];
            if (e >= 0 && e < n_expert_) staged_mask_[b][(size_t) e] = 1;
        }
        return true;
    }

    /// Returns true if `layer` currently owns its parity bank with >= 1 staged expert.
    bool bank_ready_for(int layer) const {
        if (layer < 0 || layer >= n_layers_) return false;
        const int b = layer & 1;
        return bank_layer_[b] == layer && bank_count_[b] > 0;
    }

    /// Returns true if `(layer, e)` is staged in `layer`'s parity bank.
    bool is_staged(int layer, int32_t e) const {
        if (!bank_ready_for(layer) || e < 0 || e >= n_expert_) return false;
        return staged_mask_[layer & 1][(size_t) e] != 0;
    }

    /// Atomically advance the consumed frontier for `layer` and snapshot its launch-time staged mask so
    /// the host doorbell thread (`serve()`) sees the exact overlay table that `layer` was launched with.
    /// Returns true if `layer` will execute with its parity bank overlay table (`d_eff_tab[layer & 1]`).
    bool activate_layer(int layer) {
        consume(layer);
        if (layer < 0 || layer >= n_layers_) return false;
        const size_t base = (size_t) layer * (size_t) n_expert_;
        const bool ready = bank_ready_for(layer);
        if (ready) {
            const int b = layer & 1;
            std::copy(staged_mask_[b].begin(), staged_mask_[b].end(), launched_mask_.begin() + (std::ptrdiff_t) base);
        } else {
            std::fill_n(launched_mask_.begin() + (std::ptrdiff_t) base, n_expert_, (uint8_t) 0);
        }
        return ready;
    }

    /// Launch-time snapshot consulted by `serve()` for `layer`: immune to subsequent bank reuse.
    bool is_launched_staged(int layer, int32_t e) const {
        if (layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_) return false;
        return launched_mask_[(size_t) layer * (size_t) n_expert_ + (size_t) e] != 0;
    }

    /// Advance the consumed layer frontier (called when `layer` begins execution).
    void consume(int layer) {
        if (layer + 1 > expected_layer_) expected_layer_ = layer + 1;
    }

private:
    int n_layers_ = 0;
    int n_expert_ = 0;
    int k_stage_ = kDefaultPrefetchSlots;
    int expected_layer_ = 0;
    int bank_layer_[2] = {-1, -1};
    int bank_count_[2] = {0, 0};
    std::vector<uint8_t> staged_mask_[2];
    std::vector<uint8_t> launched_mask_;
};

}  // namespace basalt::models::mistral5
