// src/models/mistral5/mtp_sidecar.hpp - optional external .mtp sidecar loader and blended MTP + EAGLE-3 drafter for
// Mistral 5. Primary .basalt weights are untouched; when no sidecar is supplied, zero device memory is allocated and
// baseline decoding/MTP behavior is unchanged.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::mistral5 {

constexpr char kSidecarMagic[4] = {'C', 'M', 'T', 'P'};
constexpr uint32_t kSidecarVersion = 1;
constexpr uint32_t kSidecarMaxTaps = 3;
constexpr uint32_t kSidecarMaxDepth = 8;

constexpr uint32_t kSidecarFlagEagle3 = 1u << 0;
constexpr uint32_t kSidecarFlagMtpBlend = 1u << 1;
constexpr uint32_t kSidecarFlagDraftVocab = 1u << 2;

enum class SidecarDType : uint32_t {
    Fp32 = 1,
    Bf16 = 2,
    Int32 = 3,
};

/// Fixed 64-byte little-endian header at offset 0 of a .mtp sidecar file.
struct MtpSidecarHeader {
    char magic[4] = {'C', 'M', 'T', 'P'};
    uint32_t version = kSidecarVersion;
    uint32_t flags = kSidecarFlagEagle3;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    uint32_t draft_vocab = 0;   ///< 0: full n_vocab; >0: subset mapped through eagle.draft_map
    uint32_t n_ff = 0;          ///< EAGLE-3 SwiGLU hidden width
    uint32_t n_taps = 1;        ///< tapped base hidden states (1..kSidecarMaxTaps)
    uint32_t max_depth = 3;     ///< max autoregressive draft tokens (1..kSidecarMaxDepth)
    float rms_eps = 1e-5f;
    float blend_alpha = 0.5f;   ///< default weight on EAGLE-3 logits when blending with built-in MTP
    int32_t tap_layers[3] = {-1, -1, -1};   ///< base block indices to tap (-1 = final normed output state)
    uint32_t n_tensors = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(MtpSidecarHeader) == 64, "MtpSidecarHeader must be 64 bytes");

/// One tensor entry in the .mtp directory (104 bytes little-endian).
struct MtpSidecarTensor {
    char name[64] = {};
    uint32_t dtype = 0;
    uint32_t ndim = 0;
    uint64_t shape[2] = {0, 0};
    uint64_t offset = 0;
    uint64_t bytes = 0;
};
static_assert(sizeof(MtpSidecarTensor) == 104, "MtpSidecarTensor must be 104 bytes");

/// Parsed .mtp sidecar metadata and validated tensor directory (no GPU dependency).
struct MtpSidecarFile {
    std::string path;
    uint64_t file_bytes = 0;
    MtpSidecarHeader header;
    std::unordered_map<std::string, MtpSidecarTensor> tensors;

    bool open(const std::string& file_path, std::string& err);
    bool validate_for_model(int n_embd, int n_vocab, int n_blocks, std::string& err) const;
    const MtpSidecarTensor* find(const std::string& name) const;
    int output_vocab() const { return header.draft_vocab > 0 ? (int) header.draft_vocab : (int) header.n_vocab; }
    bool needs_block_taps() const;
    /// Device bytes required to upload this sidecar's read-only weights (used in plan() without allocating VRAM).
    uint64_t device_weight_bytes() const;
};

/// Payload descriptor for write_sidecar_file (used by tests and converters).
struct MtpSidecarWriteTensor {
    std::string name;
    SidecarDType dtype = SidecarDType::Fp32;
    uint32_t ndim = 1;
    uint64_t shape[2] = {0, 0};
    const void* data = nullptr;
    uint64_t bytes = 0;
};

/// Writes a valid 64-byte-aligned .mtp sidecar file.
bool write_sidecar_file(const std::string& path, MtpSidecarHeader header,
                        const std::vector<MtpSidecarWriteTensor>& tensors, std::string& err);

/// Host-side weights and reference CPU forward pass (double-precision accumulation) for unit testing and parity checks.
struct MtpSidecarHost {
    MtpSidecarFile file;
    std::vector<uint16_t> fc;          // [E, n_taps * E] BF16
    std::vector<float> enorm;          // [E] FP32
    std::vector<float> hnorm;          // [E] FP32
    std::vector<uint16_t> eh_proj;     // [E, 2 * E] BF16
    std::vector<float> ffn_norm;       // [E] FP32
    std::vector<uint16_t> gate_proj;   // [n_ff, E] BF16
    std::vector<uint16_t> up_proj;     // [n_ff, E] BF16
    std::vector<uint16_t> down_proj;   // [E, n_ff] BF16
    std::vector<float> out_norm;       // [E] FP32
    std::vector<uint16_t> lm_head;     // [V_out, E] BF16
    std::vector<int32_t> draft_map;    // [draft_vocab] INT32 (empty when full vocab)

    bool load(const std::string& path, int n_embd, int n_vocab, int n_blocks, std::string& err);

    /// One autoregressive step of the EAGLE-3 sidecar head on CPU.
    /// `h_taps`: [n_taps * E] concatenated tapped base hidden states (used when step == 0).
    /// `h_prev`: [E] previous step's output hidden state (used when step > 0).
    /// `tok_embd`: [E] BF16->FP32 embedding of the current token.
    /// `mtp_logits`: optional [V_out] logits from built-in MTP for blending when 0 < alpha < 1.
    void forward_step(int step, const float* h_taps, const float* h_prev, const float* tok_embd,
                      const float* mtp_logits, float blend_alpha,
                      std::vector<float>& h_next, std::vector<float>& logits,
                      int32_t& pick_token, float& confidence) const;
};

class MtpSidecarDevice;

/// Per-session mutable GPU scratch for running MtpSidecarDevice::step_gpu() without cross-session races.
struct MtpSidecarScratch {
    MtpSidecarScratch() = default;
    ~MtpSidecarScratch();
    MtpSidecarScratch(const MtpSidecarScratch&) = delete;
    MtpSidecarScratch& operator=(const MtpSidecarScratch&) = delete;

    static uint64_t device_bytes(const MtpSidecarHeader& hdr);
    bool init(const MtpSidecarHeader& hdr, std::string& err);

    float* d_emb = nullptr;
    float* d_hfused = nullptr;
    float* d_cat = nullptr;
    float* d_x = nullptr;
    float* d_xn = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_ffn = nullptr;
    float* d_hnext = nullptr;
    float* d_hout = nullptr;
    float* d_logits = nullptr;
    float* d_blend = nullptr;
    float* d_lp_scr = nullptr;
    int32_t* d_raw_pick = nullptr;
    std::vector<void*> bufs;
};

/// Read-only device-resident EAGLE-3 sidecar weights and metadata (allocated in attach() only when --mtp-sidecar is active).
class MtpSidecarDevice {
public:
    MtpSidecarDevice() = default;
    ~MtpSidecarDevice();
    MtpSidecarDevice(const MtpSidecarDevice&) = delete;
    MtpSidecarDevice& operator=(const MtpSidecarDevice&) = delete;

    bool load(const std::string& path, int n_embd, int n_vocab, int n_blocks, float blend_override, std::string& err);

    const MtpSidecarHeader& header() const { return file_.header; }
    int output_vocab() const { return file_.output_vocab(); }
    int max_depth() const { return (int) file_.header.max_depth; }
    int n_taps() const { return (int) file_.header.n_taps; }
    int tap_layer(int idx) const { return idx >= 0 && idx < 3 ? file_.header.tap_layers[idx] : -1; }
    bool taps_block(int bi) const {
        for (int i = 0; i < n_taps(); ++i)
            if (file_.header.tap_layers[i] == bi) return true;
        return false;
    }
    bool needs_block_taps() const { return file_.needs_block_taps(); }
    float blend_alpha() const { return blend_alpha_; }
    uint64_t vram_bytes() const { return vram_bytes_; }
    const int32_t* draft_map() const { return d_draft_map_; }
    const std::vector<int32_t>& draft_map_host() const { return draft_map_host_; }

    /// Runs one autoregressive EAGLE-3 step on `stream` using per-session `scratch`.
    /// `h_taps`: device [n_taps * E] (for step == 0) or nullptr (for step > 0, uses scratch.d_hnext).
    /// `tok_dev`: device pointer to single int32 token ID to embed from `embd_table`.
    /// `mtp_logits`: optional device [V_out] MTP logits to blend with when 0 < alpha < 1.
    /// Writes picked token ID to `pick_out` (device int32) and log-prob to `lp_out` (device float[kLogprobStride]).
    void step_gpu(int step, const uint16_t* embd_table, const int32_t* tok_dev, const float* h_taps,
                  const float* mtp_logits, float alpha, MtpSidecarScratch& scratch,
                  int32_t* pick_out, float* lp_out, void* stream) const;

private:
    void* alloc_dev(size_t bytes, bool& ok);

    MtpSidecarFile file_;
    float blend_alpha_ = 0.5f;
    uint64_t vram_bytes_ = 0;
    std::vector<void*> bufs_;
    std::vector<int32_t> draft_map_host_;

    // Read-only weights on device
    const uint16_t* d_fc_ = nullptr;
    const float* d_enorm_ = nullptr;
    const float* d_hnorm_ = nullptr;
    const uint16_t* d_eh_proj_ = nullptr;
    const float* d_ffn_norm_ = nullptr;
    const uint16_t* d_gate_proj_ = nullptr;
    const uint16_t* d_up_proj_ = nullptr;
    const uint16_t* d_down_proj_ = nullptr;
    const float* d_out_norm_ = nullptr;
    const uint16_t* d_lm_head_ = nullptr;
    const int32_t* d_draft_map_ = nullptr;
};

}  // namespace basalt::models::mistral5
