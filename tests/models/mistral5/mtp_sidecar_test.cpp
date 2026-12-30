// tests/models/mistral5/mtp_sidecar_test.cpp - unit and GPU parity tests for Mistral 5 .mtp sidecar format validation,
// blended MTP + EAGLE-3 forward numerical parity, HIP/CUDA glue kernels (swiglu_mul, blend_logits, map_token_id), and
// speculative verification + KV rollback consistency.
#include "basalt/kernels/logprobs.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/mtp_sidecar.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::mistral5;

int g_failures = 0;

void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_failures;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct SyntheticSidecar {
    MtpSidecarHeader hdr;
    std::vector<uint16_t> fc, eh_proj, gate_proj, up_proj, down_proj, lm_head;
    std::vector<float> enorm, hnorm, ffn_norm, out_norm;
    std::vector<int32_t> draft_map;

    static SyntheticSidecar make(uint32_t E, uint32_t F, uint32_t V, uint32_t DV, uint32_t n_taps, uint32_t seed) {
        SyntheticSidecar s;
        s.hdr.n_embd = E;
        s.hdr.n_vocab = V;
        s.hdr.draft_vocab = DV;
        s.hdr.n_ff = F;
        s.hdr.n_taps = n_taps;
        s.hdr.max_depth = 3;
        s.hdr.rms_eps = 1e-5f;
        s.hdr.blend_alpha = 0.5f;
        s.hdr.flags = kSidecarFlagEagle3 | kSidecarFlagMtpBlend | (DV > 0 ? kSidecarFlagDraftVocab : 0u);
        s.hdr.tap_layers[0] = 0;
        s.hdr.tap_layers[1] = 2;
        s.hdr.tap_layers[2] = -1;

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        auto fill_bf16 = [&](std::vector<uint16_t>& v, size_t n) {
            v.resize(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
        };
        auto fill_f32 = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            for (size_t i = 0; i < n; ++i) v[i] = 0.8f + 0.4f * dist(rng);
        };

        const uint32_t V_out = DV > 0 ? DV : V;
        fill_bf16(s.fc, static_cast<size_t>(E) * n_taps * E);
        fill_f32(s.enorm, E);
        fill_f32(s.hnorm, E);
        fill_bf16(s.eh_proj, static_cast<size_t>(E) * 2 * E);
        fill_f32(s.ffn_norm, E);
        fill_bf16(s.gate_proj, static_cast<size_t>(F) * E);
        fill_bf16(s.up_proj, static_cast<size_t>(F) * E);
        fill_bf16(s.down_proj, static_cast<size_t>(E) * F);
        fill_f32(s.out_norm, E);
        fill_bf16(s.lm_head, static_cast<size_t>(V_out) * E);
        if (DV > 0) {
            s.draft_map.resize(DV);
            for (uint32_t i = 0; i < DV; ++i) s.draft_map[i] = static_cast<int32_t>((i * 3) % V);
        }
        return s;
    }

    std::vector<MtpSidecarWriteTensor> tensors() const {
        const uint64_t E = hdr.n_embd, F = hdr.n_ff, V_out = hdr.draft_vocab > 0 ? hdr.draft_vocab : hdr.n_vocab;
        std::vector<MtpSidecarWriteTensor> out = {
            {"eagle.fc", SidecarDType::Bf16, 2, {E, static_cast<uint64_t>(hdr.n_taps) * E}, fc.data(), fc.size() * 2},
            {"eagle.enorm", SidecarDType::Fp32, 1, {E, 0}, enorm.data(), enorm.size() * 4},
            {"eagle.hnorm", SidecarDType::Fp32, 1, {E, 0}, hnorm.data(), hnorm.size() * 4},
            {"eagle.eh_proj", SidecarDType::Bf16, 2, {E, 2 * E}, eh_proj.data(), eh_proj.size() * 2},
            {"eagle.ffn_norm", SidecarDType::Fp32, 1, {E, 0}, ffn_norm.data(), ffn_norm.size() * 4},
            {"eagle.gate_proj", SidecarDType::Bf16, 2, {F, E}, gate_proj.data(), gate_proj.size() * 2},
            {"eagle.up_proj", SidecarDType::Bf16, 2, {F, E}, up_proj.data(), up_proj.size() * 2},
            {"eagle.down_proj", SidecarDType::Bf16, 2, {E, F}, down_proj.data(), down_proj.size() * 2},
            {"eagle.out_norm", SidecarDType::Fp32, 1, {E, 0}, out_norm.data(), out_norm.size() * 4},
            {"eagle.lm_head", SidecarDType::Bf16, 2, {V_out, E}, lm_head.data(), lm_head.size() * 2},
        };
        if (!draft_map.empty()) {
            out.push_back({"eagle.draft_map", SidecarDType::Int32, 1, {hdr.draft_vocab, 0}, draft_map.data(), draft_map.size() * 4});
        }
        return out;
    }
};

void test_header_and_validation(const std::filesystem::path& dir) {
    std::string err;
    MtpSidecarFile f;

    // 1. Missing file
    check(!f.open((dir / "does_not_exist.mtp").string(), err) && !err.empty(),
          "missing sidecar file fails with error");

    // 2. Truncated file
    const auto trunc_path = dir / "trunc.mtp";
    {
        std::ofstream os(trunc_path, std::ios::binary);
        os.write("CMTP", 4);
    }
    check(!f.open(trunc_path.string(), err) && err.find("truncated") != std::string::npos,
          "truncated header fails cleanly");

    // 3. Bad magic
    const auto bad_magic = dir / "bad_magic.mtp";
    {
        MtpSidecarHeader h;
        std::memcpy(h.magic, "NOPE", 4);
        std::ofstream os(bad_magic, std::ios::binary);
        os.write(reinterpret_cast<const char*>(&h), sizeof(h));
    }
    check(!f.open(bad_magic.string(), err) && err.find("magic") != std::string::npos,
          "invalid magic fails cleanly");

    // 4. Valid write + load + model compatibility checks
    const auto valid_path = dir / "valid_subset.mtp";
    const auto syn = SyntheticSidecar::make(32, 48, 64, 16, 3, 42);
    check(write_sidecar_file(valid_path.string(), syn.hdr, syn.tensors(), err),
          "write_sidecar_file writes valid .mtp");

    MtpSidecarHost host;
    check(host.load(valid_path.string(), 32, 64, 8, err), "MtpSidecarHost::load accepts valid sidecar");
    check(host.file.needs_block_taps(), "needs_block_taps is true when tap_layers has >= 0");
    check(host.file.output_vocab() == 16, "output_vocab reflects draft_vocab subset");

    // 5. Model dimension mismatch
    check(!host.file.validate_for_model(64, 64, 8, err) && err.find("n_embd") != std::string::npos,
          "validate_for_model rejects n_embd mismatch");
    check(!host.file.validate_for_model(32, 128, 8, err) && err.find("n_vocab") != std::string::npos,
          "validate_for_model rejects n_vocab mismatch");
    check(!host.file.validate_for_model(32, 64, 2, err) && err.find("tap_layers") != std::string::npos,
          "validate_for_model rejects out-of-range tap_layers");

    // 6. Out-of-range draft_map token id
    auto bad_map = SyntheticSidecar::make(32, 48, 64, 16, 1, 7);
    bad_map.draft_map[5] = 999;
    const auto bad_map_path = dir / "bad_map.mtp";
    check(write_sidecar_file(bad_map_path.string(), bad_map.hdr, bad_map.tensors(), err),
          "write_sidecar_file writes bad_map fixture");
    MtpSidecarHost bad_host;
    check(!bad_host.load(bad_map_path.string(), 32, 64, 8, err) && err.find("draft_map") != std::string::npos,
          "MtpSidecarHost::load rejects out-of-range draft_map id");
}

void test_forward_parity_and_blending(const std::filesystem::path& dir) {
    const uint32_t E = 32, F = 48, V = 64, DV = 24, n_taps = 3;
    const auto syn = SyntheticSidecar::make(E, F, V, DV, n_taps, 123);
    const auto path = dir / "parity.mtp";
    std::string err;
    check(write_sidecar_file(path.string(), syn.hdr, syn.tensors(), err), "parity fixture written");

    MtpSidecarHost host;
    check(host.load(path.string(), E, V, 8, err), "parity fixture loaded");

    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_taps(n_taps * E), tok_embd(E), mtp_logits(DV);
    for (float& v : h_taps) v = dist(rng);
    for (float& v : tok_embd) v = dist(rng);
    for (float& v : mtp_logits) v = dist(rng) * 3.0f;

    // Pure EAGLE-3 (alpha = 1.0) vs pure MTP (alpha = 0.0) vs 50/50 blend (alpha = 0.5)
    std::vector<float> h_next_e3, logits_e3;
    int32_t pick_e3 = -1;
    float conf_e3 = 0.0f;
    host.forward_step(0, h_taps.data(), nullptr, tok_embd.data(), mtp_logits.data(), 1.0f,
                      h_next_e3, logits_e3, pick_e3, conf_e3);

    std::vector<float> h_next_mtp, logits_mtp;
    int32_t pick_mtp = -1;
    float conf_mtp = 0.0f;
    host.forward_step(0, h_taps.data(), nullptr, tok_embd.data(), mtp_logits.data(), 0.0f,
                      h_next_mtp, logits_mtp, pick_mtp, conf_mtp);

    std::vector<float> h_next_blend, logits_blend;
    int32_t pick_blend = -1;
    float conf_blend = 0.0f;
    host.forward_step(0, h_taps.data(), nullptr, tok_embd.data(), mtp_logits.data(), 0.5f,
                      h_next_blend, logits_blend, pick_blend, conf_blend);

    double max_mtp_err = 0.0, max_blend_err = 0.0;
    for (uint32_t i = 0; i < DV; ++i) {
        max_mtp_err = std::max(max_mtp_err, std::abs(static_cast<double>(logits_mtp[i]) - mtp_logits[i]));
        const double expected_blend = 0.5 * mtp_logits[i] + 0.5 * logits_e3[i];
        max_blend_err = std::max(max_blend_err, std::abs(static_cast<double>(logits_blend[i]) - expected_blend));
    }
    check(max_mtp_err < 1e-6, "alpha=0.0 matches pure MTP logits");
    check(max_blend_err < 1e-5, "alpha=0.5 matches exact 50/50 MTP+EAGLE-3 logit blend");
    check(conf_e3 > 0.0f && conf_e3 <= 1.0f && conf_blend > 0.0f && conf_blend <= 1.0f,
          "confidence probabilities are valid in (0, 1]");
    check(pick_e3 >= 0 && pick_e3 < static_cast<int32_t>(V) && pick_blend >= 0 && pick_blend < static_cast<int32_t>(V),
          "picked tokens map cleanly through draft_map into [0, n_vocab)");

    // Step 1 autoregressive continuation (reads h_next_e3 instead of h_taps)
    std::vector<float> h_next_1, logits_1;
    int32_t pick_1 = -1;
    float conf_1 = 0.0f;
    host.forward_step(1, nullptr, h_next_e3.data(), tok_embd.data(), nullptr, 1.0f,
                      h_next_1, logits_1, pick_1, conf_1);
    check(h_next_1.size() == E && logits_1.size() == DV && std::isfinite(conf_1),
          "autoregressive step 1 produces valid hidden state and logits");

    // Verify BF16 round-trip numerical sanity on lm_head
    double sum_abs = 0.0;
    for (uint16_t b : syn.lm_head) sum_abs += std::abs(bf16_to_f32(b));
    check(sum_abs > 0.0, "BF16 weights are non-trivial");
}

// Deterministic stateful target simulator verifying speculative verification & KV rollback identity.
void test_speculative_verification_and_kv_rollback(const std::filesystem::path& dir) {
    const uint32_t E = 16, F = 32, V = 32;
    const auto syn = SyntheticSidecar::make(E, F, V, 0, 1, 777);
    const auto path = dir / "rollback.mtp";
    std::string err;
    check(write_sidecar_file(path.string(), syn.hdr, syn.tensors(), err), "rollback fixture written");
    MtpSidecarHost drafter;
    check(drafter.load(path.string(), E, V, 4, err), "rollback fixture loaded");

    // Deterministic stateful target model with a KV cache indexed by position.
    struct TargetSim {
        std::vector<int32_t> kv_tokens;
        int32_t step(int64_t pos, int32_t tok) {
            if (static_cast<size_t>(pos) >= kv_tokens.size()) kv_tokens.resize(static_cast<size_t>(pos) + 1, -1);
            kv_tokens[static_cast<size_t>(pos)] = tok;
            // Deterministic hash of KV history up to pos -> next greedy token in [0, 32)
            uint32_t h = 2166136261u;
            for (int64_t i = 0; i <= pos; ++i) {
                h ^= static_cast<uint32_t>(kv_tokens[static_cast<size_t>(i)] + 17);
                h *= 16777619u;
            }
            return static_cast<int32_t>(h % 32u);
        }
        void rollback(int64_t new_len) { kv_tokens.resize(static_cast<size_t>(new_len)); }
    };

    constexpr int kGenTokens = 24;
    const int32_t prompt_tok = 5;

    // 1. Baseline non-speculative greedy decoding
    TargetSim base;
    std::vector<int32_t> base_out;
    int32_t cur = prompt_tok;
    for (int t = 0; t < kGenTokens; ++t) {
        cur = base.step(t, cur);
        base_out.push_back(cur);
    }

    // 2. Speculative decoding with .mtp sidecar drafts (3 drafts per window, with verification + KV rollback)
    TargetSim spec;
    std::vector<int32_t> spec_out;
    std::vector<float> fake_emb(E, 0.1f), fake_tap(E, 0.2f);
    int64_t pos = 0;
    int32_t anchor = prompt_tok;
    int total_rollbacks = 0;
    while (static_cast<int>(spec_out.size()) < kGenTokens) {
        // Propose up to 3 drafts from sidecar
        const int want = std::min(3, kGenTokens - static_cast<int>(spec_out.size()) - 1);
        std::vector<int32_t> drafts;
        std::vector<float> h_prev, logits;
        int32_t dtok = anchor;
        for (int j = 0; j < want; ++j) {
            fake_emb[0] = static_cast<float>(dtok) * 0.05f;
            int32_t pick = 0;
            float conf = 0.0f;
            drafter.forward_step(j, j == 0 ? fake_tap.data() : nullptr, j > 0 ? h_prev.data() : nullptr,
                                 fake_emb.data(), nullptr, 1.0f, h_prev, logits, pick, conf);
            // Force occasional exact match to exercise partial & full acceptance as well as rejection/rollback
            if (j == 0 && (pos % 3 == 0)) pick = base_out[static_cast<size_t>(pos)];
            drafts.push_back(pick);
            dtok = pick;
        }

        // Verify window [anchor, drafts[0..want-1]] in target
        std::vector<int32_t> window;
        window.push_back(anchor);
        window.insert(window.end(), drafts.begin(), drafts.end());
        std::vector<int32_t> target_preds(window.size());
        for (size_t i = 0; i < window.size(); ++i) target_preds[i] = spec.step(pos + static_cast<int64_t>(i), window[i]);

        // Accept longest matching prefix + bonus token
        int accepted = 0;
        while (accepted < want && target_preds[static_cast<size_t>(accepted)] == drafts[static_cast<size_t>(accepted)]) {
            spec_out.push_back(drafts[static_cast<size_t>(accepted)]);
            ++accepted;
        }
        const int32_t bonus = target_preds[static_cast<size_t>(accepted)];
        spec_out.push_back(bonus);
        pos += accepted + 1;
        if (accepted < want) {
            spec.rollback(pos);
            ++total_rollbacks;
        }
        anchor = bonus;
    }

    check(spec_out == base_out, "speculative decoding matches non-speculative greedy output token-for-token");
    check(spec.kv_tokens == base.kv_tokens, "KV cache state after rollbacks matches non-speculative KV identically");
    check(total_rollbacks > 0, "KV rollback path was exercised");
}

void test_gpu_kernels_parity() {
    int n_dev = 0;
    const cudaError_t dev_err = cudaGetDeviceCount(&n_dev);
    check(dev_err == cudaSuccess && n_dev > 0, "GPU device available for HIP/CUDA kernel parity");
    if (dev_err != cudaSuccess || n_dev <= 0) return;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    // 1. swiglu_mul parity across non-aligned tail (1027) and Mistral-5 FFN width (16384)
    {
        double max_abs = 0.0, max_rel = 0.0;
        for (int64_t n : {int64_t{1027}, int64_t{16384}}) {
            std::vector<float> h_gate(static_cast<size_t>(n)), h_up(static_cast<size_t>(n)), h_out(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                h_gate[static_cast<size_t>(i)] = dist(rng);
                h_up[static_cast<size_t>(i)] = dist(rng);
            }
            float *d_gate = nullptr, *d_up = nullptr;
            const size_t bytes = static_cast<size_t>(n) * sizeof(float);
            check(cudaMalloc(&d_gate, bytes) == cudaSuccess && cudaMalloc(&d_up, bytes) == cudaSuccess,
                  "swiglu_mul: device alloc");
            check(cudaMemcpy(d_gate, h_gate.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_up, h_up.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess,
                  "swiglu_mul: H2D copy");
            swiglu_mul(d_gate, d_up, n, nullptr);
            check(cudaDeviceSynchronize() == cudaSuccess &&
                  cudaMemcpy(h_out.data(), d_gate, bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "swiglu_mul: kernel + D2H copy");
            (void) cudaFree(d_gate);
            (void) cudaFree(d_up);

            for (int64_t i = 0; i < n; ++i) {
                const double g = h_gate[static_cast<size_t>(i)];
                const double ref = (g / (1.0 + std::exp(-g))) * static_cast<double>(h_up[static_cast<size_t>(i)]);
                const double err = std::abs(static_cast<double>(h_out[static_cast<size_t>(i)]) - ref);
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, err / std::max(std::abs(ref), 1e-6));
            }
        }
        std::printf("  swiglu_mul GPU vs fp64 CPU: max_abs=%.3e max_rel=%.3e\n", max_abs, max_rel);
        check(max_abs < 1e-5 && max_rel < 1e-5, "swiglu_mul GPU parity matches double-precision CPU reference");
    }

    // 2. blend_logits parity across alpha in {0.0, 0.35, 0.5, 1.0} and sizes {1027, 32768}
    {
        double max_abs = 0.0, max_rel = 0.0;
        for (int64_t n : {int64_t{1027}, int64_t{32768}}) {
            std::vector<float> h_mtp(static_cast<size_t>(n)), h_e3(static_cast<size_t>(n)), h_out(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                h_mtp[static_cast<size_t>(i)] = dist(rng) * 2.0f;
                h_e3[static_cast<size_t>(i)] = dist(rng) * 2.0f;
            }
            float *d_mtp = nullptr, *d_e3 = nullptr, *d_out = nullptr;
            const size_t bytes = static_cast<size_t>(n) * sizeof(float);
            check(cudaMalloc(&d_mtp, bytes) == cudaSuccess && cudaMalloc(&d_e3, bytes) == cudaSuccess &&
                  cudaMalloc(&d_out, bytes) == cudaSuccess,
                  "blend_logits: device alloc");
            check(cudaMemcpy(d_mtp, h_mtp.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_e3, h_e3.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess,
                  "blend_logits: H2D copy");
            for (float alpha : {0.0f, 0.35f, 0.5f, 1.0f}) {
                blend_logits(d_mtp, d_e3, alpha, n, d_out, nullptr);
                check(cudaDeviceSynchronize() == cudaSuccess &&
                      cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                      "blend_logits: kernel + D2H copy");
                for (int64_t i = 0; i < n; ++i) {
                    const double ref = (1.0 - static_cast<double>(alpha)) * static_cast<double>(h_mtp[static_cast<size_t>(i)]) +
                                       static_cast<double>(alpha) * static_cast<double>(h_e3[static_cast<size_t>(i)]);
                    const double err = std::abs(static_cast<double>(h_out[static_cast<size_t>(i)]) - ref);
                    max_abs = std::max(max_abs, err);
                    max_rel = std::max(max_rel, err / std::max(std::abs(ref), 1e-2));
                }
            }
            (void) cudaFree(d_mtp);
            (void) cudaFree(d_e3);
            (void) cudaFree(d_out);
        }
        std::printf("  blend_logits GPU vs fp64 CPU: max_abs=%.3e max_rel=%.3e\n", max_abs, max_rel);
        check(max_abs < 1e-5 && max_rel < 1e-4, "blend_logits GPU parity matches double-precision CPU reference");
    }

    // 3. map_token_id exact integer lookup parity
    {
        constexpr int kMapSize = 1024;
        std::vector<int32_t> h_map(kMapSize);
        for (int i = 0; i < kMapSize; ++i) h_map[static_cast<size_t>(i)] = (i * 131 + 17) % 131072;
        int32_t *d_map = nullptr, *d_idx = nullptr, *d_out = nullptr;
        check(cudaMalloc(&d_map, kMapSize * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_idx, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_out, sizeof(int32_t)) == cudaSuccess,
              "map_token_id: device alloc");
        check(cudaMemcpy(d_map, h_map.data(), kMapSize * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
              "map_token_id: H2D map");
        bool all_exact = true;
        for (int32_t idx : {0, 1, 511, kMapSize - 1}) {
            int32_t got = -1;
            check(cudaMemcpy(d_idx, &idx, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "map_token_id: H2D idx");
            map_token_id(d_map, kMapSize, d_idx, d_out, nullptr);
            check(cudaDeviceSynchronize() == cudaSuccess &&
                  cudaMemcpy(&got, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "map_token_id: kernel + D2H");
            if (got != h_map[static_cast<size_t>(idx)]) all_exact = false;
        }
        // Out-of-bounds indices must safely return 0 without out-of-bounds memory reads
        bool oob_safe = true;
        for (int32_t bad_idx : {-1, kMapSize, kMapSize + 42}) {
            int32_t got = -1;
            check(cudaMemcpy(d_idx, &bad_idx, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "map_token_id: H2D oob idx");
            map_token_id(d_map, kMapSize, d_idx, d_out, nullptr);
            check(cudaDeviceSynchronize() == cudaSuccess &&
                  cudaMemcpy(&got, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "map_token_id: oob kernel + D2H");
            if (got != 0) oob_safe = false;
        }
        (void) cudaFree(d_map);
        (void) cudaFree(d_idx);
        (void) cudaFree(d_out);
        check(all_exact, "map_token_id GPU lookup matches CPU reference exactly");
        check(oob_safe, "map_token_id GPU bounds-checks out-of-range indices safely");
    }
}

void test_gpu_sidecar_e2e_parity(const std::filesystem::path& dir) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) return;

    const uint32_t E = 256, F = 512, V = 256, DV = 64, n_taps = 3;
    const auto syn = SyntheticSidecar::make(E, F, V, DV, n_taps, 2027);
    const auto path = dir / "e2e_gpu_parity.mtp";
    std::string err;
    check(write_sidecar_file(path.string(), syn.hdr, syn.tensors(), err), "e2e GPU parity fixture written");

    MtpSidecarHost host;
    check(host.load(path.string(), E, V, 8, err), "e2e GPU parity host load");
    MtpSidecarDevice dev;
    check(dev.load(path.string(), E, V, 8, 0.5f, err), "e2e GPU parity device load");
    MtpSidecarScratch scr;
    check(scr.init(dev.header(), err), "e2e GPU parity per-session scratch init");

    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> emb_bf16(static_cast<size_t>(V) * E);
    for (uint16_t& b : emb_bf16) b = f32_to_bf16(dist(rng));
    std::vector<float> h_taps(static_cast<size_t>(n_taps) * E), mtp_logits(DV);
    for (float& v : h_taps) v = dist(rng);
    for (float& v : mtp_logits) v = dist(rng) * 2.0f;

    uint16_t* d_emb_table = nullptr;
    float *d_taps = nullptr, *d_mtp_logits = nullptr, *d_lp = nullptr;
    int32_t *d_tok = nullptr, *d_pick = nullptr;
    check(cudaMalloc(&d_emb_table, emb_bf16.size() * 2) == cudaSuccess &&
          cudaMalloc(&d_taps, h_taps.size() * 4) == cudaSuccess &&
          cudaMalloc(&d_mtp_logits, mtp_logits.size() * 4) == cudaSuccess &&
          cudaMalloc(&d_lp, basalt::kernels::kLogprobStride * 4) == cudaSuccess &&
          cudaMalloc(&d_tok, 4) == cudaSuccess &&
          cudaMalloc(&d_pick, 4) == cudaSuccess,
          "e2e GPU parity: device allocs");
    check(cudaMemcpy(d_emb_table, emb_bf16.data(), emb_bf16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_mtp_logits, mtp_logits.data(), mtp_logits.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
          "e2e GPU parity: H2D uploads");

    auto emb_row_f32 = [&](int32_t tok) {
        std::vector<float> out(E);
        for (uint32_t i = 0; i < E; ++i) out[i] = bf16_to_f32(emb_bf16[static_cast<size_t>(tok) * E + i]);
        return out;
    };

    // Step 0: multi-tap fusion + 50/50 MTP blend
    const int32_t tok0 = 17;
    std::vector<float> h_next_cpu0, logits_cpu0;
    int32_t pick_cpu0 = -1;
    float conf_cpu0 = 0.0f;
    const auto emb0 = emb_row_f32(tok0);
    host.forward_step(0, h_taps.data(), nullptr, emb0.data(), mtp_logits.data(), 0.5f,
                      h_next_cpu0, logits_cpu0, pick_cpu0, conf_cpu0);

    check(cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice) == cudaSuccess, "e2e step 0: H2D tok");
    dev.step_gpu(0, d_emb_table, d_tok, d_taps, d_mtp_logits, 0.5f, scr, d_pick, d_lp, nullptr);
    int32_t pick_gpu0 = -1;
    float lp_gpu0[basalt::kernels::kLogprobStride] = {};
    std::vector<float> h_next_gpu0(E), logits_gpu0(DV);
    check(cudaDeviceSynchronize() == cudaSuccess &&
          cudaMemcpy(&pick_gpu0, d_pick, 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(lp_gpu0, d_lp, sizeof(lp_gpu0), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(h_next_gpu0.data(), scr.d_hnext, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(logits_gpu0.data(), scr.d_blend, DV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
          "e2e step 0: GPU sync + D2H");

    double h_err0 = 0.0, l_err0 = 0.0;
    for (uint32_t i = 0; i < E; ++i) h_err0 = std::max(h_err0, std::abs(static_cast<double>(h_next_gpu0[i]) - h_next_cpu0[i]));
    for (uint32_t i = 0; i < DV; ++i) l_err0 = std::max(l_err0, std::abs(static_cast<double>(logits_gpu0[i]) - logits_cpu0[i]));
    const float conf_gpu0 = std::exp(lp_gpu0[0]);
    std::printf("  e2e step 0 GPU vs CPU: pick=%d/%d conf=%.5f/%.5f h_max_abs=%.3e logits_max_abs=%.3e\n",
                pick_gpu0, pick_cpu0, conf_gpu0, conf_cpu0, h_err0, l_err0);
    check(pick_gpu0 == pick_cpu0 && std::abs(conf_gpu0 - conf_cpu0) < 1e-4f && h_err0 < 1e-3 && l_err0 < 1e-3,
          "e2e step 0 (multi-tap + blend) GPU matches CPU reference");

    // Step 1: autoregressive continuation from scratch.d_hnext (pure EAGLE-3)
    const int32_t tok1 = pick_gpu0;
    std::vector<float> h_next_cpu1, logits_cpu1;
    int32_t pick_cpu1 = -1;
    float conf_cpu1 = 0.0f;
    const auto emb1 = emb_row_f32(tok1);
    host.forward_step(1, nullptr, h_next_cpu0.data(), emb1.data(), nullptr, 1.0f,
                      h_next_cpu1, logits_cpu1, pick_cpu1, conf_cpu1);

    check(cudaMemcpy(d_tok, &tok1, 4, cudaMemcpyHostToDevice) == cudaSuccess, "e2e step 1: H2D tok");
    dev.step_gpu(1, d_emb_table, d_tok, nullptr, nullptr, 1.0f, scr, d_pick, d_lp, nullptr);
    int32_t pick_gpu1 = -1;
    float lp_gpu1[basalt::kernels::kLogprobStride] = {};
    std::vector<float> h_next_gpu1(E), logits_gpu1(DV);
    check(cudaDeviceSynchronize() == cudaSuccess &&
          cudaMemcpy(&pick_gpu1, d_pick, 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(lp_gpu1, d_lp, sizeof(lp_gpu1), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(h_next_gpu1.data(), scr.d_hnext, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(logits_gpu1.data(), scr.d_logits, DV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
          "e2e step 1: GPU sync + D2H");

    double h_err1 = 0.0, l_err1 = 0.0;
    for (uint32_t i = 0; i < E; ++i) h_err1 = std::max(h_err1, std::abs(static_cast<double>(h_next_gpu1[i]) - h_next_cpu1[i]));
    for (uint32_t i = 0; i < DV; ++i) l_err1 = std::max(l_err1, std::abs(static_cast<double>(logits_gpu1[i]) - logits_cpu1[i]));
    const float conf_gpu1 = std::exp(lp_gpu1[0]);
    std::printf("  e2e step 1 GPU vs CPU: pick=%d/%d conf=%.5f/%.5f h_max_abs=%.3e logits_max_abs=%.3e\n",
                pick_gpu1, pick_cpu1, conf_gpu1, conf_cpu1, h_err1, l_err1);
    check(pick_gpu1 == pick_cpu1 && std::abs(conf_gpu1 - conf_cpu1) < 1e-4f && h_err1 < 1e-3 && l_err1 < 1e-3,
          "e2e step 1 (autoregressive continuation) GPU matches CPU reference");

    (void) cudaFree(d_emb_table);
    (void) cudaFree(d_taps);
    (void) cudaFree(d_mtp_logits);
    (void) cudaFree(d_lp);
    (void) cudaFree(d_tok);
    (void) cudaFree(d_pick);
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "caldera_mistral5_mtp_sidecar_test";
    std::filesystem::create_directories(dir);
    test_header_and_validation(dir);
    test_forward_parity_and_blending(dir);
    test_speculative_verification_and_kv_rollback(dir);
    test_gpu_kernels_parity();
    test_gpu_sidecar_e2e_parity(dir);
    std::filesystem::remove_all(dir);
    std::printf("mistral5_mtp_sidecar_test: %s\n", g_failures == 0 ? "all passed" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
