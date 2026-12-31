// include/basalt/kernels/mx_cs_verify.hpp - Lossless 2-stage Cauchy-Schwarz bit-plane greedy lm_head verifier
// for MXFP8 output heads (block_mxfp8 rows x q8_1 activations).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace basalt::kernels {

constexpr int kCsRhoGroups = 8;
constexpr int kCsTileRows = 16;
constexpr int kCsMaxRows = 32;
constexpr float kCsBoundSafety = 1.005f;

/// Runtime toggle: BASALT_LMHEAD_CS_VERIFY=1 (default 0 until A/B verified on gfx1201).
inline bool cs_verify_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_LMHEAD_CS_VERIFY");
        return e && e[0] == '1';
    }();
    return on;
}

/// Convert IEEE-754 FP16 bits to FP32 (host/device exact).
inline float cs_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | ((uint32_t) (e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

/// Convert non-negative FP32 `v` to FP16 rounded UP (ceiling): guaranteed `cs_f16_to_f32(ret) >= v` for all
/// finite `v >= 0` (so Cauchy-Schwarz residual norms never underestimate).
inline uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;   // +Inf (never underestimates)
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const int exp = (int) ((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint16_t h = 0;
    if (exp < -24) {
        h = 1u;   // smallest positive subnormal 2^-24
    } else if (exp < -14) {
        const int shift = -14 - exp;
        const uint32_t full = 0x800000u | mant;
        const uint32_t sub = full >> (13 + shift);
        h = (uint16_t) sub;
    } else {
        h = (uint16_t) (((uint32_t) (exp + 15) << 10) | (mant >> 13));
    }
    if (cs_f16_to_f32(h) < v && h < 0x7BFFu) ++h;
    if (cs_f16_to_f32(h) < v) return 0x7C00u;
    return h;
}

/// Order-preserving uint32 mapping for IEEE-754 FP32 (finite values): `a < b => ordered(a) < ordered(b)`.
inline uint32_t float_to_u32_ordered(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const int32_t i = (int32_t) u;
    const int32_t ord = i >= 0 ? i : (i ^ 0x7fffffff);
    return (uint32_t) ord ^ 0x80000000u;
}

/// 64-bit order-preserving key for `atomicMax`: larger `val` wins; on exact ties, lowest `row` wins.
inline uint64_t pack_val_row(float val, uint32_t row) {
    return ((uint64_t) float_to_u32_ordered(val) << 32) | (uint64_t) (0xFFFFFFFFu - row);
}

inline uint32_t unpack_row(uint64_t packed) {
    return 0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull);
}

/// Host reference 2-stage Cauchy-Schwarz greedy verifier (for CPU unit testing of soundness and tie-breaking).
/// `W` is `[V][K]` exact weights, `X` is `[T][K]` activations (`K % (32 * kCsRhoGroups) == 0`).
/// Writes exact argmax token IDs into `out_ids[0..T)` and optionally records surviving tile count in `surviving_tiles`.
inline void cs_verify_ref_cpu(const float* W, const float* X, int V, int K, int T, int32_t* out_ids,
                              int* surviving_tiles = nullptr) {
    const int nb32 = K / 32;
    const int sb_per_grp = nb32 / kCsRhoGroups;
    const int n_tiles = (V + kCsTileRows - 1) / kCsTileRows;

    // Offline pack: 4-bit [-7..7] quantization per 32-elem sub-block + exact per-group residual L2 norm rounded UP.
    std::vector<int8_t> hi4((size_t) V * K, 0);
    std::vector<float> d32((size_t) V * nb32, 0.0f);
    std::vector<uint16_t> rho_sb((size_t) V * kCsRhoGroups, 0);
    for (int r = 0; r < V; ++r) {
        const float* wr = W + (size_t) r * K;
        double grp_err2[kCsRhoGroups] = {};
        for (int sb = 0; sb < nb32; ++sb) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(wr[sb * 32 + i]));
            const float sc = amax > 0.0f ? cs_f16_to_f32(f32_to_f16_round_up(amax / 7.0f)) : 0.0f;
            d32[(size_t) r * nb32 + sb] = sc;
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            const int g = sb / sb_per_grp;
            for (int i = 0; i < 32; ++i) {
                const int q = sc > 0.0f ? std::clamp((int) std::lrintf(wr[sb * 32 + i] * inv), -7, 7) : 0;
                hi4[(size_t) r * K + sb * 32 + i] = (int8_t) q;
                const double diff = (double) wr[sb * 32 + i] - (double) sc * (double) q;
                grp_err2[g] += diff * diff;
            }
        }
        for (int g = 0; g < kCsRhoGroups; ++g)
            rho_sb[(size_t) r * kCsRhoGroups + g] = f32_to_f16_round_up((float) std::sqrt(grp_err2[g]));
    }

    int total_surviving = 0;
    for (int t = 0; t < T; ++t) {
        const float* xt = X + (size_t) t * K;
        float x_norm_sb[kCsRhoGroups] = {};
        for (int g = 0; g < kCsRhoGroups; ++g) {
            double s2 = 0.0;
            const int i0 = g * sb_per_grp * 32;
            const int i1 = i0 + sb_per_grp * 32;
            for (int i = i0; i < i1; ++i) s2 += (double) xt[i] * (double) xt[i];
            x_norm_sb[g] = (float) std::sqrt(s2);
        }

        // Stage 1: approximate score + per-tile Cauchy-Schwarz upper bound + seed best.
        std::vector<float> tile_hi((size_t) n_tiles, -std::numeric_limits<float>::infinity());
        uint64_t seed_best = 0;
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int r0 = tile * kCsTileRows;
            const int r1 = std::min(V, r0 + kCsTileRows);
            float hi = -std::numeric_limits<float>::infinity();
            for (int r = r0; r < r1; ++r) {
                float approx = 0.0f;
                for (int sb = 0; sb < nb32; ++sb) {
                    float sub = 0.0f;
                    const int8_t* qr = &hi4[(size_t) r * K + sb * 32];
                    for (int i = 0; i < 32; ++i) sub += (float) qr[i] * xt[sb * 32 + i];
                    approx += d32[(size_t) r * nb32 + sb] * sub;
                }
                float rad = 0.0f;
                for (int g = 0; g < kCsRhoGroups; ++g)
                    rad += cs_f16_to_f32(rho_sb[(size_t) r * kCsRhoGroups + g]) * x_norm_sb[g];
                hi = std::max(hi, approx + kCsBoundSafety * rad);
                seed_best = std::max(seed_best, pack_val_row(approx, (uint32_t) r));
            }
            tile_hi[(size_t) tile] = hi;
        }

        // Seed pass: exact dot on seed_row -> max_lo.
        const uint32_t seed_row = unpack_row(seed_best);
        float max_lo = 0.0f;
        for (int i = 0; i < K; ++i) max_lo += W[(size_t) seed_row * K + i] * xt[i];
        uint64_t best = pack_val_row(max_lo, seed_row);

        // Stage 2: exact dot ONLY on surviving tiles.
        for (int tile = 0; tile < n_tiles; ++tile) {
            if (tile_hi[(size_t) tile] < max_lo) continue;
            ++total_surviving;
            const int r0 = tile * kCsTileRows;
            const int r1 = std::min(V, r0 + kCsTileRows);
            for (int r = r0; r < r1; ++r) {
                float exact = 0.0f;
                for (int i = 0; i < K; ++i) exact += W[(size_t) r * K + i] * xt[i];
                best = std::max(best, pack_val_row(exact, (uint32_t) r));
            }
        }
        out_ids[t] = (int32_t) unpack_row(best);
    }
    if (surviving_tiles) *surviving_tiles = total_surviving;
}

/// A session's reusable device scratch for the lossless CS verifier.
class MxCsScratch {
public:
    MxCsScratch() = default;
    MxCsScratch(const MxCsScratch&) = delete;
    MxCsScratch& operator=(const MxCsScratch&) = delete;
    MxCsScratch(MxCsScratch&&) noexcept = default;
    MxCsScratch& operator=(MxCsScratch&&) noexcept = default;
    bool valid() const { return impl_ != nullptr; }

private:
    friend class MxCsHead;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

/// GPU handle for the lossless 2-stage Cauchy-Schwarz bit-plane MXFP8 greedy lm_head verifier.
class MxCsHead {
public:
    MxCsHead() = default;
    ~MxCsHead() { destroy(); }
    MxCsHead(const MxCsHead&) = delete;
    MxCsHead& operator=(const MxCsHead&) = delete;

    /// Pack MXFP8 head (`n_rows x n_in`) into 4-bit hi4 plane + rounded-UP per-group residual L2 norms.
    /// Returns false on unsupported backend/dimensions or allocation failure.
    bool pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* stream, std::string& err);
    void destroy();
    bool valid() const { return impl_ != nullptr; }
    size_t bytes() const;
    /// Allocates reusable device scratch owned by one session.
    bool make_scratch(MxCsScratch& scratch, std::string& err) const;

    /// Exact greedy argmax over `rows` (1..kCsMaxRows) q8_1 activations into device `out_ids[0..rows)`.
    /// Returns false if unsupported (caller falls back to full native_mxfp8_mmvq + draw).
    bool verify_top1(const void* x_q8_1, int rows, int32_t* out_ids, const MxCsScratch& scratch,
                     void* stream) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace basalt::kernels
