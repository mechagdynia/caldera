// tests/models/mistral5/gdp_fused_test.cpp - CPU verification of the 4-in-1 fused GDP decode pipeline
// ([a|b] BF16 GEMV + 4-tap conv1d/SiLU/L2-norm + 3x Householder scan + gated RMSNorm + rec_{in,conv,ab})
// against the 4-step reference for rows in {1, 4, 8}.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHeads = 24, kN = 3, kK = 128, kV = 64, kTaps = 4;
constexpr int kQCols = kHeads * kK;
constexpr int kKCols = kHeads * kN * kK;
constexpr int kVCols = kHeads * kN * kV;
constexpr int kConvCols = kQCols + kKCols + kVCols;
constexpr int kOutCols = kHeads * kV;
constexpr int kAbW = kHeads * (1 + kN);

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float softplusf_cpu(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

struct GdpOutputs {
    std::vector<float> y, state_out, rec_in, rec_conv, rec_ab;
};

// 4-step reference (separate [a|b] GEMV, conv+prep, scan, gate_norm).
GdpOutputs run_4step(const std::vector<float>& xa, int E, const std::vector<uint16_t>& ab_w,
                     const std::vector<float>& proj, int ld_proj, const std::vector<float>& conv_w,
                     const std::vector<float>& conv_state, const std::vector<float>& a_log,
                     const std::vector<float>& dt_bias, float decay_lb, const std::vector<float>& norm_w,
                     float rms_eps, const std::vector<float>& state_in, int rows) {
    GdpOutputs o;
    o.rec_in.assign((size_t) rows * kConvCols, 0.f);
    o.rec_conv.assign((size_t) rows * kConvCols, 0.f);
    o.rec_ab.assign((size_t) rows * kAbW, 0.f);
    o.state_out = state_in;
    o.y.assign((size_t) rows * kOutCols, 0.f);

    // Step 1: [a|b] BF16 GEMV
    std::vector<float> ab_raw((size_t) rows * kAbW, 0.f);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < kAbW; ++i) {
            float s = 0.f;
            for (int k = 0; k < E; ++k) s += bf16_to_f32(ab_w[(size_t) i * E + k]) * xa[(size_t) r * E + k];
            ab_raw[(size_t) r * kAbW + i] = s;
        }
    }
    // Step 2: conv + SiLU + L2-norm + decay/beta prep
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < kConvCols; ++c) {
            float acc = 0.f;
            for (int j = 0; j < kTaps; ++j) {
                const int tt = r - (kTaps - 1) + j;
                const float x = tt >= 0 ? proj[(size_t) tt * ld_proj + c]
                                        : conv_state[(size_t) (kTaps - 1 + tt) * kConvCols + c];
                acc += conv_w[(size_t) c * kTaps + j] * x;
                if (j == kTaps - 1) o.rec_in[(size_t) r * kConvCols + c] = x;
            }
            o.rec_conv[(size_t) r * kConvCols + c] = acc / (1.0f + std::exp(-acc));
        }
        for (int vec = 0; vec < kHeads * (1 + kN); ++vec) {
            float ss = 0.f;
            for (int d = 0; d < kK; ++d) {
                const float v = o.rec_conv[(size_t) r * kConvCols + vec * kK + d];
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss + 1e-6f);
            for (int d = 0; d < kK; ++d) o.rec_conv[(size_t) r * kConvCols + vec * kK + d] *= inv;
        }
        for (int i = 0; i < kAbW; ++i) {
            const float x = ab_raw[(size_t) r * kAbW + i];
            o.rec_ab[(size_t) r * kAbW + i] =
                i < kHeads ? std::exp(std::fmax(-std::exp(a_log[i]) * softplusf_cpu(x + dt_bias[i]), decay_lb))
                           : 1.0f / (1.0f + std::exp(-x));
        }
    }
    // Step 3: 3x Householder scan
    std::vector<float> go((size_t) rows * kOutCols, 0.f);
    const float qscale = 1.0f / std::sqrt((float) kK);
    for (int r = 0; r < rows; ++r) {
        const float* cr = o.rec_conv.data() + (size_t) r * kConvCols;
        const float* abr = o.rec_ab.data() + (size_t) r * kAbW;
        for (int h = 0; h < kHeads; ++h) {
            const float dec = abr[h];
            for (int v = 0; v < kV; ++v) {
                float* srow = o.state_out.data() + ((size_t) h * kV + v) * kK;
                for (int d = 0; d < kK; ++d) srow[d] *= dec;
                for (int j = 0; j < kN; ++j) {
                    const float* kj = cr + kQCols + (size_t) (h * kN + j) * kK;
                    const float vj = cr[kQCols + kKCols + (size_t) (h * kN + j) * kV + v];
                    float sk = 0.f;
                    for (int d = 0; d < kK; ++d) sk += srow[d] * kj[d];
                    const float dd = abr[kHeads + h * kN + j] * (vj - sk);
                    for (int d = 0; d < kK; ++d) srow[d] += dd * kj[d];
                }
                const float* qh = cr + (size_t) h * kK;
                float ov = 0.f;
                for (int d = 0; d < kK; ++d) ov += srow[d] * qh[d];
                go[((size_t) r * kHeads + h) * kV + v] = ov * qscale;
            }
        }
    }
    // Step 4: gated RMSNorm
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < kHeads; ++h) {
            float t[kV], ss = 0.f;
            for (int v = 0; v < kV; ++v) {
                const float g = proj[(size_t) r * ld_proj + kConvCols + h * kV + v];
                t[v] = go[((size_t) r * kHeads + h) * kV + v] * (g / (1.0f + std::exp(-g)));
                ss += t[v] * t[v];
            }
            const float inv = 1.0f / std::sqrt(ss / (float) kV + rms_eps);
            for (int v = 0; v < kV; ++v)
                o.y[((size_t) r * kHeads + h) * kV + v] = t[v] * inv * norm_w[h * kV + v];
        }
    }
    return o;
}

// Single-pass per-head fused simulation mirroring gdp_decode_fused_kernel (register-sliding conv history).
GdpOutputs run_fused_sim(const std::vector<float>& xa, int E, const std::vector<uint16_t>& ab_w,
                         const std::vector<float>& proj, int ld_proj, const std::vector<float>& conv_w,
                         const std::vector<float>& conv_state, const std::vector<float>& a_log,
                         const std::vector<float>& dt_bias, float decay_lb, const std::vector<float>& norm_w,
                         float rms_eps, const std::vector<float>& state_in, int rows) {
    GdpOutputs o;
    o.rec_in.assign((size_t) rows * kConvCols, 0.f);
    o.rec_conv.assign((size_t) rows * kConvCols, 0.f);
    o.rec_ab.assign((size_t) rows * kAbW, 0.f);
    o.state_out = state_in;
    o.y.assign((size_t) rows * kOutCols, 0.f);
    const float qscale = 1.0f / std::sqrt((float) kK);

    for (int h = 0; h < kHeads; ++h) {
        // Per-head sliding conv history: 4 vectors of 128 (q, k0..2) + 3 vectors of 64 (v0..2).
        float qk_h[4][kK][3], v_h[kN][kV][3];
        for (int u = 0; u < 4; ++u) {
            const int base = u == 0 ? h * kK : kQCols + (h * kN + (u - 1)) * kK;
            for (int d = 0; d < kK; ++d)
                for (int t = 0; t < 3; ++t) qk_h[u][d][t] = conv_state[(size_t) t * kConvCols + base + d];
        }
        for (int j = 0; j < kN; ++j) {
            const int base = kQCols + kKCols + (h * kN + j) * kV;
            for (int d = 0; d < kV; ++d)
                for (int t = 0; t < 3; ++t) v_h[j][d][t] = conv_state[(size_t) t * kConvCols + base + d];
        }

        for (int r = 0; r < rows; ++r) {
            float da = 0.f, db[kN] = {};
            for (int k = 0; k < E; ++k) {
                const float xv = xa[(size_t) r * E + k];
                da += bf16_to_f32(ab_w[(size_t) h * E + k]) * xv;
                for (int j = 0; j < kN; ++j) db[j] += bf16_to_f32(ab_w[(size_t) (kHeads + h * kN + j) * E + k]) * xv;
            }
            const float dec = std::exp(std::fmax(-std::exp(a_log[h]) * softplusf_cpu(da + dt_bias[h]), decay_lb));
            float beta[kN];
            for (int j = 0; j < kN; ++j) beta[j] = 1.0f / (1.0f + std::exp(-db[j]));
            o.rec_ab[(size_t) r * kAbW + h] = dec;
            for (int j = 0; j < kN; ++j) o.rec_ab[(size_t) r * kAbW + kHeads + h * kN + j] = beta[j];

            float lds_qk[4][kK], lds_v[kN][kV];
            for (int u = 0; u < 4; ++u) {
                const int base = u == 0 ? h * kK : kQCols + (h * kN + (u - 1)) * kK;
                float ss = 0.f;
                for (int d = 0; d < kK; ++d) {
                    const int c = base + d;
                    const float x = proj[(size_t) r * ld_proj + c];
                    o.rec_in[(size_t) r * kConvCols + c] = x;
                    const float acc = conv_w[(size_t) c * kTaps + 0] * qk_h[u][d][0] +
                                      conv_w[(size_t) c * kTaps + 1] * qk_h[u][d][1] +
                                      conv_w[(size_t) c * kTaps + 2] * qk_h[u][d][2] +
                                      conv_w[(size_t) c * kTaps + 3] * x;
                    qk_h[u][d][0] = qk_h[u][d][1];
                    qk_h[u][d][1] = qk_h[u][d][2];
                    qk_h[u][d][2] = x;
                    const float sy = acc / (1.0f + std::exp(-acc));
                    lds_qk[u][d] = sy;
                    ss += sy * sy;
                }
                const float inv = 1.0f / std::sqrt(ss + 1e-6f);
                for (int d = 0; d < kK; ++d) {
                    lds_qk[u][d] *= inv;
                    o.rec_conv[(size_t) r * kConvCols + base + d] = lds_qk[u][d];
                }
            }
            for (int j = 0; j < kN; ++j) {
                const int base = kQCols + kKCols + (h * kN + j) * kV;
                for (int d = 0; d < kV; ++d) {
                    const int c = base + d;
                    const float x = proj[(size_t) r * ld_proj + c];
                    o.rec_in[(size_t) r * kConvCols + c] = x;
                    const float acc = conv_w[(size_t) c * kTaps + 0] * v_h[j][d][0] +
                                      conv_w[(size_t) c * kTaps + 1] * v_h[j][d][1] +
                                      conv_w[(size_t) c * kTaps + 2] * v_h[j][d][2] +
                                      conv_w[(size_t) c * kTaps + 3] * x;
                    v_h[j][d][0] = v_h[j][d][1];
                    v_h[j][d][1] = v_h[j][d][2];
                    v_h[j][d][2] = x;
                    const float sy = acc / (1.0f + std::exp(-acc));
                    lds_v[j][d] = sy;
                    o.rec_conv[(size_t) r * kConvCols + c] = sy;
                }
            }

            float lds_o[kV];
            for (int v = 0; v < kV; ++v) {
                float* srow = o.state_out.data() + ((size_t) h * kV + v) * kK;
                for (int d = 0; d < kK; ++d) srow[d] *= dec;
                for (int j = 0; j < kN; ++j) {
                    float sk = 0.f;
                    for (int d = 0; d < kK; ++d) sk += srow[d] * lds_qk[1 + j][d];
                    const float dd = beta[j] * (lds_v[j][v] - sk);
                    for (int d = 0; d < kK; ++d) srow[d] += dd * lds_qk[1 + j][d];
                }
                float ov = 0.f;
                for (int d = 0; d < kK; ++d) ov += srow[d] * lds_qk[0][d];
                lds_o[v] = ov * qscale;
            }

            float t[kV], ss = 0.f;
            for (int v = 0; v < kV; ++v) {
                const float g = proj[(size_t) r * ld_proj + kConvCols + h * kV + v];
                t[v] = lds_o[v] * (g / (1.0f + std::exp(-g)));
                ss += t[v] * t[v];
            }
            const float inv = 1.0f / std::sqrt(ss / (float) kV + rms_eps);
            for (int v = 0; v < kV; ++v)
                o.y[((size_t) r * kHeads + h) * kV + v] = t[v] * inv * norm_w[h * kV + v];
        }
    }
    return o;
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]));
    return m;
}

}  // namespace

int main() {
    constexpr int kE = 256;
    constexpr int kLdProj = kConvCols + kOutCols;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (int rows : {1, 4, 8}) {
        std::vector<float> xa((size_t) rows * kE), proj((size_t) rows * kLdProj), conv_w((size_t) kConvCols * kTaps),
            conv_state((size_t) 3 * kConvCols), a_log(kHeads), dt_bias(kHeads), norm_w(kOutCols),
            state_in((size_t) kHeads * kV * kK);
        std::vector<uint16_t> ab_w((size_t) kAbW * kE);
        for (float& x : xa) x = dist(rng);
        for (float& x : proj) x = dist(rng);
        for (float& x : conv_w) x = dist(rng);
        for (float& x : conv_state) x = dist(rng);
        for (float& x : a_log) x = dist(rng);
        for (float& x : dt_bias) x = dist(rng);
        for (float& x : norm_w) x = 0.5f + std::fabs(dist(rng));
        for (float& x : state_in) x = dist(rng) * 0.25f;
        for (uint16_t& b : ab_w) b = f32_to_bf16(dist(rng));

        const auto ref = run_4step(xa, kE, ab_w, proj, kLdProj, conv_w, conv_state, a_log, dt_bias, -10.f, norm_w, 1e-5f,
                                   state_in, rows);
        const auto got = run_fused_sim(xa, kE, ab_w, proj, kLdProj, conv_w, conv_state, a_log, dt_bias, -10.f, norm_w,
                                       1e-5f, state_in, rows);
        const float dy = max_diff(got.y, ref.y);
        const float ds = max_diff(got.state_out, ref.state_out);
        const float di = max_diff(got.rec_in, ref.rec_in);
        const float dc = max_diff(got.rec_conv, ref.rec_conv);
        const float da = max_diff(got.rec_ab, ref.rec_ab);
        if (dy > 1e-6f || ds > 1e-6f || di > 0.f || dc > 1e-6f || da > 1e-6f) {
            std::fprintf(stderr, "FAIL rows=%d: dy=%g ds=%g di=%g dc=%g da=%g\n", rows, dy, ds, di, dc, da);
            return 1;
        }
    }
    std::printf("gdp_fused_test: ok (rows=1,4,8 exact match)\n");
    return 0;
}
