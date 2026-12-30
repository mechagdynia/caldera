// src/models/mistral5/experts.hpp - the routed experts where core::ExpertTier keeps them: the main card's from a device
// table of blobs, the others computed by the CPU pool beside the card's (adapted from the Gemma 4 port's hand-off).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::models::mistral5 {

class Mistral5Model;

/// The placement is the tier's: each layer's device table holds the card address of every expert on the card and 0 for
/// the others. A decode window's grouped kernel computes the pairs whose expert has an address (moe_plan leaves the others
/// out); when any pair's expert is off the card the layer rings a doorbell in mapped memory (moe_ring) and a host thread
/// spinning on it has the CPU pool compute those pairs from the RAM tier into mapped rows, which the card's merge
/// (moe_merge) takes once the ticket is done. A layer without such a pair neither rings nor waits; with every expert on the
/// card (off_card() false) the windows hold no hand-off at all.
///
/// The tables follow the placement a window late: a window's choices go through the tier's lookups and promotions once
/// the next window is launched (issue_copies, on the host while that window runs), the promotions' copies go out behind
/// the last merge in each group of layers and land before the one after it, so no copy
/// sits between two windows and a window never reads a slot being written. A prompt settles every copy first
/// (prompt_begin).
class TierExperts {
public:
    ~TierExperts();
    /// `rows`: mapped host rows [m.window_rows() * n_used][n_latent] the host's pairs land in.
    static std::unique_ptr<TierExperts> make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err);

    /// Some expert is (or may be) off the card: windows hand those pairs off and prompts stage them.
    bool off_card() const;
    /// The experts' down matrices are stored in column form (core::ExpertTier::down_by_cols).
    bool down_by_cols() const;
    /// Layer l's device table: n_expert blob addresses on the card, 0 off it.
    const unsigned long long* tab(int l) const;
    /// True when Shortcut-MoE lookahead H2D prefetch staging is enabled (BASALT_SHORTCUT_PREFETCH=1).
    bool prefetch_enabled() const;
    /// Effective device table for layer l: if parity bank (l & 1) holds staged experts for layer l, waits on its
    /// DMA completion on `main_stream` and `side_stream` and returns the overlay table; otherwise returns `tab(l)`.
    const unsigned long long* active_tab(int l, cudaStream_t main_stream, cudaStream_t side_stream);
    /// Marks the point on `side_stream` after layer l's grouped GPU experts finish reading its parity bank.
    void release_prefetch_bank(int l, cudaStream_t side_stream);
    /// Enqueues a non-blocking lookahead H2D prefetch for `next_layer` once `ready_ev` signals `h_pred_ids[0..count)`.
    void predict(int next_layer, cudaEvent_t ready_ev, const int32_t* h_pred_ids, int count);
    /// Drains any queued/in-flight lookahead prefetch work and synchronizes the prefetch stream (safe before
    /// destroying session lookahead events or pinned buffers).
    void drain_prefetch();

    /// The off-card tier's choice log doubles as the window router's output, rows * k IDs per layer.
    int32_t* choices(int l) const;

    /// Before a window: the copies the one before carried land and the tables are written again (on `stream`) when the
    /// placement moved. The doorbell's thread spins from here.
    bool begin_window(cudaStream_t stream, std::string& err);
    /// After begin_window, when a second card can be reached card to card: has its chain for a window of `rows` rows queued
    /// (by a thread of its own, the launches may wait on the card), so the window's second-card pairs skip the host. Rows
    /// beyond kPeerRows, or no such card, leave the window on the doorbell.
    bool launch_peers(int rows, std::string& err);
    /// After layer l's router and latent projection (before the card's own experts): the choices and `x` (the latent rows)
    /// to the second card that holds layer l's experts, when the window runs card to card.
    void peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    /// After layer l's router: the rows and choices of the pairs off the card to the host (`x` the experts' latent input
    /// rows). The router has already written the choices into this layer's log. Optional `eff_tab` overrides `tab(l)`.
    void ring(int l, int rows, const float* x, cudaStream_t stream, const unsigned long long* eff_tab = nullptr);
    /// A drafter's layer (no log, no CPU pool): only the pairs of the experts a second card holds go through the doorbell,
    /// and merge_peer lays their rows in; the rows of the others off the cards are left as they were (zeroed).
    bool peer() const;
    void ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    void merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    /// After the card's own pairs: the host's rows of layer l into `out` (row r * k + slot); then the event if l ends a group. While
    /// it waits on the host, `warm_bytes` at `warm` (the next weights the window reads) come into L2.
    void merge(int l, int rows, float* out, cudaStream_t stream, const void* warm = nullptr,
               size_t warm_bytes = 0, const unsigned long long* eff_tab = nullptr);
    /// Once the window is launched: the window before's choices through the tier's lookups and promotions, then each
    /// layer's queued copies go out behind its group's event.
    void issue_copies();
    /// At the window's end (before its sync): the choices' log to the host, for the next window's issue_copies.
    void end_window(int rows, cudaStream_t stream);
    /// A session settled at a position: of the last window's rows, the `kept` from `row0` are tokens it kept. Only kept rows are learned (the tier's recency is a function of the accepted tokens, not of the window shapes);
    /// the rows of a window nobody settles are never learned.
    void settle_rows(int row0, int kept);
    /// Before a prompt: every queued copy lands, the tables follow (the prompt reads the places as they are) and the last
    /// window's choices go through the lookups.
    bool prompt_begin(cudaStream_t stream, std::string& err);
    /// While the prompt path is open, no expert changes its place: its tables name the places found at its start, and a
    /// short piece of the same read (text between two images) runs as windows, whose choices would otherwise move homes.
    void hold_places(bool on);
    /// Whether the doorbell's thread hit an error: the bell is aborted for good.
    bool failed(std::string& err) const;

private:
    struct Impl;
    TierExperts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
