// src/models/mistral5/kernels/gdp_fused.cuh - 4-in-1 fused decode GDP kernel (HIP wave32):
//   [a|b] BF16 GEMV + 4-tap causal conv1d/SiLU/L2-norm + 3x Householder recurrence + gated RMSNorm (+ optional q8_1).
// Included inside ops.cu's anonymous namespace (under #if defined(__HIPCC__)).
#pragma once

#if defined(__HIPCC__)

constexpr int kGdpFusedThreads = 512;   // 16 waves x 32 lanes, 1 CTA per head (24 CTAs)
constexpr int kGdpFusedMaxRows = 8;

__device__ __forceinline__ void gdp_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float row8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__global__ void __launch_bounds__(kGdpFusedThreads, 2)
    gdp_decode_fused_kernel(const float* __restrict__ xa, int E, const uint16_t* __restrict__ ab_w,
                            const float* __restrict__ proj, int64_t ld_proj, const float* __restrict__ conv_w,
                            const float* __restrict__ conv_state, const float* __restrict__ a_log,
                            const float* __restrict__ dt_bias, float decay_lower_bound, const float* __restrict__ norm_w,
                            float rms_eps, const float* __restrict__ state_in, float* __restrict__ state_out,
                            float* __restrict__ rec_in, float* __restrict__ rec_conv, float* __restrict__ rec_ab,
                            int64_t ld_ab, int rows, int heads, float* __restrict__ y, Q81* __restrict__ yq) {
    constexpr int kN = 3;
    constexpr int kTaps = 4;
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_row = tid >> 3;   // 0..63
    const int part = tid & 7;     // 0..7 (8 threads per v_row, 16 k-dims each)

    const int q_cols = heads * kGdpK;
    const int k_cols = heads * kN * kGdpK;
    const int v_cols = heads * kN * kGdpV;
    const int conv_cols = q_cols + k_cols + v_cols;

    __shared__ float s_ab[kGdpFusedThreads / 32][4];
    __shared__ float s_db[4];
    __shared__ __align__(16) float lds_qk[4][kGdpK];
    __shared__ float lds_v[kN][kGdpV];
    __shared__ float lds_o[kGdpV];

    bk::pdl_wait();

    // Overlap HBM state streaming with Phase 1 ([a|b] GEMV) and conv setup.
    const float* const s_in_row = state_in + ((size_t) h * kGdpV + v_row) * kGdpK;
    float S[16];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float4 x = *reinterpret_cast<const float4*>(s_in_row + (m * 8 + part) * 4);
        S[4 * m + 0] = x.x;
        S[4 * m + 1] = x.y;
        S[4 * m + 2] = x.z;
        S[4 * m + 3] = x.w;
    }

    // Preload conv weights and initial 3-tap history into registers for waves 0..5.
    float cw[4][kTaps];
    float ch0[4], ch1[4], ch2[4];
    int c_base[4];
    if (warp < 4) {
        const int vec_off = (warp == 0) ? (h * kGdpK) : (q_cols + (h * kN + (warp - 1)) * kGdpK);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = vec_off + lane + 32 * i;
            c_base[i] = c;
#pragma unroll
            for (int t = 0; t < kTaps; ++t) cw[i][t] = conv_w[(size_t) c * kTaps + t];
            ch0[i] = conv_state[(size_t) 0 * conv_cols + c];
            ch1[i] = conv_state[(size_t) 1 * conv_cols + c];
            ch2[i] = conv_state[(size_t) 2 * conv_cols + c];
        }
    } else if (warp < 6) {
        const int vi = (warp - 4) * 32 + lane;   // 0..63
#pragma unroll
        for (int j = 0; j < kN; ++j) {
            const int c = q_cols + k_cols + (h * kN + j) * kGdpV + vi;
            c_base[j] = c;
#pragma unroll
            for (int t = 0; t < kTaps; ++t) cw[j][t] = conv_w[(size_t) c * kTaps + t];
            ch0[j] = conv_state[(size_t) 0 * conv_cols + c];
            ch1[j] = conv_state[(size_t) 1 * conv_cols + c];
            ch2[j] = conv_state[(size_t) 2 * conv_cols + c];
        }
    }

    float wn[2] = {0.f, 0.f};
    if (warp == 0) {
        wn[0] = norm_w[h * kGdpV + lane];
        wn[1] = norm_w[h * kGdpV + lane + 32];
    }
    const float a_log_h = a_log[h];
    const float dt_bias_h = dt_bias[h];
    const float qscale = 1.0f / sqrtf((float) kGdpK);

    const uint16_t* const wa = ab_w + (size_t) h * E;
    const uint16_t* const wb0 = ab_w + (size_t) (heads + h * kN + 0) * E;
    const uint16_t* const wb1 = ab_w + (size_t) (heads + h * kN + 1) * E;
    const uint16_t* const wb2 = ab_w + (size_t) (heads + h * kN + 2) * E;

    for (int r = 0; r < rows; ++r) {
        // ---- Phase 1: [a|b] BF16 GEMV for head h (4 rows: decay a + 3 betas) ----
        const float* const xr = xa + (size_t) r * E;
        float da = 0.f, db0 = 0.f, db1 = 0.f, db2 = 0.f;
        for (int k = tid; k < E; k += kGdpFusedThreads) {
            const float xv = xr[k];
            da = fmaf(bf16_bits_to_f32(wa[k]), xv, da);
            db0 = fmaf(bf16_bits_to_f32(wb0[k]), xv, db0);
            db1 = fmaf(bf16_bits_to_f32(wb1[k]), xv, db1);
            db2 = fmaf(bf16_bits_to_f32(wb2[k]), xv, db2);
        }
        da = warp_sum(da);
        db0 = warp_sum(db0);
        db1 = warp_sum(db1);
        db2 = warp_sum(db2);
        if (lane == 0) {
            s_ab[warp][0] = da;
            s_ab[warp][1] = db0;
            s_ab[warp][2] = db1;
            s_ab[warp][3] = db2;
        }

        // ---- Phase 2: 4-tap conv1d + SiLU + L2-norm (waves 0..5) ----
        const float* const pr = proj + (size_t) r * ld_proj;
        float* const ri = rec_in ? (rec_in + (size_t) r * conv_cols) : nullptr;
        float* const rc = rec_conv ? (rec_conv + (size_t) r * conv_cols) : nullptr;
        if (warp < 4) {
            float yv[4], ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = c_base[i];
                const float x = pr[c];
                if (ri) ri[c] = x;
                const float acc = cw[i][0] * ch0[i] + cw[i][1] * ch1[i] + cw[i][2] * ch2[i] + cw[i][3] * x;
                ch0[i] = ch1[i];
                ch1[i] = ch2[i];
                ch2[i] = x;
                const float sy = acc / (1.0f + expf(-acc));
                yv[i] = sy;
                ss += sy * sy;
            }
            const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float yn = yv[i] * inv;
                lds_qk[warp][lane + 32 * i] = yn;
                if (rc) rc[c_base[i]] = yn;
            }
        } else if (warp < 6) {
            const int vi = (warp - 4) * 32 + lane;
#pragma unroll
            for (int j = 0; j < kN; ++j) {
                const int c = c_base[j];
                const float x = pr[c];
                if (ri) ri[c] = x;
                const float acc = cw[j][0] * ch0[j] + cw[j][1] * ch1[j] + cw[j][2] * ch2[j] + cw[j][3] * x;
                ch0[j] = ch1[j];
                ch1[j] = ch2[j];
                ch2[j] = x;
                const float sy = acc / (1.0f + expf(-acc));
                lds_v[j][vi] = sy;
                if (rc) rc[c] = sy;
            }
        }

        gdp_lds_barrier();

        if (tid == 0) {
            float sa = 0.f, sb0 = 0.f, sb1 = 0.f, sb2 = 0.f;
#pragma unroll
            for (int w = 0; w < kGdpFusedThreads / 32; ++w) {
                sa += s_ab[w][0];
                sb0 += s_ab[w][1];
                sb1 += s_ab[w][2];
                sb2 += s_ab[w][3];
            }
            const float dec = expf(fmaxf(-expf(a_log_h) * softplusf(sa + dt_bias_h), decay_lower_bound));
            const float b0 = 1.0f / (1.0f + expf(-sb0));
            const float b1 = 1.0f / (1.0f + expf(-sb1));
            const float b2 = 1.0f / (1.0f + expf(-sb2));
            s_db[0] = dec;
            s_db[1] = b0;
            s_db[2] = b1;
            s_db[3] = b2;
            if (rec_ab) {
                float* const abr = rec_ab + (size_t) r * ld_ab;
                abr[h] = dec;
                abr[heads + h * kN + 0] = b0;
                abr[heads + h * kN + 1] = b1;
                abr[heads + h * kN + 2] = b2;
            }
        }

        gdp_lds_barrier();

        // ---- Phase 3: 3x Householder recurrence in registers ----
        const float dec = s_db[0];
#pragma unroll
        for (int i = 0; i < 16; ++i) S[i] *= dec;

#pragma unroll
        for (int j = 0; j < kN; ++j) {
            float kv[16];
            float sk = 0.f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float4 k4 = *reinterpret_cast<const float4*>(&lds_qk[1 + j][(m * 8 + part) * 4]);
                kv[4 * m + 0] = k4.x;
                kv[4 * m + 1] = k4.y;
                kv[4 * m + 2] = k4.z;
                kv[4 * m + 3] = k4.w;
                sk = fmaf(S[4 * m + 0], k4.x, sk);
                sk = fmaf(S[4 * m + 1], k4.y, sk);
                sk = fmaf(S[4 * m + 2], k4.z, sk);
                sk = fmaf(S[4 * m + 3], k4.w, sk);
            }
            sk = row8_sum(sk);
            const float d = s_db[1 + j] * (lds_v[j][v_row] - sk);
#pragma unroll
            for (int i = 0; i < 16; ++i) S[i] = fmaf(d, kv[i], S[i]);
        }

        float o = 0.f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float4 q4 = *reinterpret_cast<const float4*>(&lds_qk[0][(m * 8 + part) * 4]);
            o = fmaf(S[4 * m + 0], q4.x, o);
            o = fmaf(S[4 * m + 1], q4.y, o);
            o = fmaf(S[4 * m + 2], q4.z, o);
            o = fmaf(S[4 * m + 3], q4.w, o);
        }
        o = row8_sum(o);
        if (part == 0) lds_o[v_row] = o * qscale;

        gdp_lds_barrier();

        // ---- Phase 4: Gated RMSNorm + optional q8_1_put (wave 0: 32 lanes x 2 = 64 values) ----
        if (warp == 0) {
            const float* const gr = pr + conv_cols + (size_t) h * kGdpV;
            float t[2], ss = 0.f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float g = gr[lane + 32 * i];
                t[i] = lds_o[lane + 32 * i] * (g / (1.0f + expf(-g)));
                ss += t[i] * t[i];
            }
            const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + rms_eps);
            float* const yr = y + ((size_t) r * heads + h) * kGdpV;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float val = t[i] * inv * wn[i];
                yr[lane + 32 * i] = val;
                if (yq) q8_1_put(val, yq, ((int64_t) r * heads + h) * kGdpV + lane + 32 * i);
            }
        }
        if (r + 1 < rows) gdp_lds_barrier();
    }

    float* const s_out_row = state_out + ((size_t) h * kGdpV + v_row) * kGdpK;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        *reinterpret_cast<float4*>(s_out_row + (m * 8 + part) * 4) =
            make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
    }
}

#endif  // __HIPCC__
