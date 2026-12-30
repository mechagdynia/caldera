// src/models/mistral5/kernels/sdsa_filter.cuh - exact sampled-threshold filtered SDSA indexer selection (HIP wave32).
//
// Pipeline (reuses w.scores scratch, zero extra VRAM allocation):
//   1. idx_sample_{wide,decode}_kernel: scores `sample` causally-valid keys per row using the exact same E4M3 MMA
//      arithmetic as idx_scores_{wide,decode}_stage.
//   2. idx_threshold_kernel: finds the top_k-th largest order_key in each row's sample -> exact lower bound lb[r].
//   3. idx_filter_{wide,decode}_kernel: sweeps contiguous key-range splits, compacting only keys with
//      order_key(score) >= lb[r] into disjoint per-split candidate lanes in strictly ascending key_idx order.
//   4. idx_cand_topk_kernel: runs exact 32-bit order_key radix select over the sorted candidate lanes (lower-index
//      tie-break, ascending key_idx output) -> bit-identical to dense idx_scores + idx_topk.
#pragma once

#if defined(__HIPCC__)

constexpr int kFiltHdrU32 = 16384;    // 64 KiB header at front of score_scratch: lb[1024], split_count[15359], overflow[1]
constexpr int kFiltMaxRows = 1024;
constexpr int kFiltWideSplits = 8;    // 1024 * 8 = 8192 <= 15359
constexpr int kFiltDecSplits = 16;    // 8 * 16 = 128 <= 15359
constexpr int kFiltMinKeys = 32768;

__device__ __forceinline__ void filt_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Load a tile of strided sample keys: key_idx = (sample0 + kk) * step (clamped to n - 1).
template <int kKeys, int kThreads>
__device__ __forceinline__ void sample_tile_load(uint32_t (&kw)[(kKeys * kKeyWords + kThreads - 1) / kThreads],
                                                 const uint8_t* __restrict__ idx, int64_t cs, int64_t sample0,
                                                 int64_t step, int64_t max_sample, int64_t max_n) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        const int i = min((int) threadIdx.x + it * kThreads, kKeys * kKeyWords - 1);
        const int kk = i / kKeyWords, c = i % kKeyWords;
        const int64_t sj = sample0 + kk;
        const int64_t key = sj * step;
        const bool ok = sj < max_sample && key < max_n;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(idx + (size_t) min(key, max_n - 1) * cs + 4 * c);
        kw[it] = ok ? w : 0u;
    }
}

// ---- Stage 1a: Wide sample scorer (rows > 8, 32 rows x 128 sample keys per block, 8 warps) ----
__global__ void __launch_bounds__(kScoreWarps * 32)
    idx_sample_wide_kernel(const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos,
                           int rows, int top_k, const uint8_t* __restrict__ idx, int64_t cs, int sample,
                           float* __restrict__ sample_scores) {
    const int r0 = (int) blockIdx.y * kScoreRows, lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int64_t s0 = (int64_t) blockIdx.x * kScoreKeys;
    __shared__ int64_t s_max_n, s_step;
    if (threadIdx.x == 0) {
        int64_t mn = 0x7fffffffffffffffLL, mx = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k) {
                if (ni < mn) mn = ni;
                if (ni > mx) mx = ni;
            }
        }
        s_max_n = mx;
        s_step = (mx > 0 && mn >= sample) ? (mn / sample) : 1;
    }
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kScoreKeys][kScoreLd];
    __shared__ float sks[kScoreKeys];
    filt_lds_barrier();
    if (s_max_n <= top_k || s0 >= sample) return;
    const int64_t step = s_step;
    uint32_t kw[kKeyTileLoads<kScoreKeys, kScoreWarps * 32>];
    sample_tile_load<kScoreKeys, kScoreWarps * 32>(kw, idx, cs, s0, step, sample, s_max_n);
    for (int i = (int) threadIdx.x; i < kScoreRows * kIdxHeads * kIdxDim / 4; i += kScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    key_tile_store<kScoreKeys, kScoreWarps * 32>(kw, sb, sks);
    filt_lds_barrier();
    const int g = lane >> 2, t = lane & 3;
    float acc[kScoreKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + warp * (16 / kIdxHeads) + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = j * 8 + 2 * t + e;
                if (h == 0 && live && s0 + kk < sample) {
                    const int64_t key = (s0 + kk) * step;
                    sample_scores[(size_t) r * sample + s0 + kk] = key < n ? (v * sks[kk]) : -INFINITY;
                }
            }
    }
}

// ---- Stage 1b: Decode sample scorer (rows <= 8, 4 rows x 64 sample keys per block, 4 warps) ----
__global__ void __launch_bounds__(kDecScoreWarps * 32, 4)
    idx_sample_decode_kernel(const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos,
                             int rows, int top_k, const uint8_t* __restrict__ idx, int64_t cs, int sample,
                             float* __restrict__ sample_scores) {
    const int r0 = (int) blockIdx.y * kDecScoreRows, lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int64_t s0 = (int64_t) blockIdx.x * kDecScoreKeys;
    __shared__ int64_t s_max_n, s_step;
    if (threadIdx.x == 0) {
        int64_t mn = 0x7fffffffffffffffLL, mx = 0;
        for (int i = 0; i < kDecScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k) {
                if (ni < mn) mn = ni;
                if (ni > mx) mx = ni;
            }
        }
        s_max_n = mx;
        s_step = (mx > 0 && mn >= sample) ? (mn / sample) : 1;
    }
    __shared__ __align__(16) uint8_t sa[kDecScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kDecScoreKeys][kScoreLd];
    __shared__ float sks[kDecScoreKeys];
    filt_lds_barrier();
    if (s_max_n <= top_k || s0 >= sample) return;
    const int64_t step = s_step;
    uint32_t kw[kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>];
    sample_tile_load<kDecScoreKeys, kDecScoreWarps * 32>(kw, idx, cs, s0, step, sample, s_max_n);
    for (int i = (int) threadIdx.x; i < kDecScoreRows * kIdxHeads * (kIdxDim / 4); i += kDecScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    key_tile_store<kDecScoreKeys, kDecScoreWarps * 32>(kw, sb, sks);
    filt_lds_barrier();
    const int g = lane >> 2, t = lane & 3;
    const int wbase = warp * kDecWarpKeys;
    float acc[kDecWarpKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = wbase + j * 8 + 2 * t + e;
                if (h == 0 && live && s0 + kk < sample) {
                    const int64_t key = (s0 + kk) * step;
                    sample_scores[(size_t) r * sample + s0 + kk] = key < n ? (v * sks[kk]) : -INFINITY;
                }
            }
    }
}

// ---- Stage 2: Exact k-th largest order_key from each row's sample (also zeros split_count & overflow) ----
__global__ void __launch_bounds__(kTopThreads)
    idx_threshold_kernel(const float* __restrict__ sample_scores, int sample, const int32_t* __restrict__ pos,
                         int top_k, int splits, uint32_t* __restrict__ lb, uint32_t* __restrict__ split_count,
                         uint32_t* __restrict__ overflow) {
    __shared__ TopRadixShared sm;
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, lane = tid & 31;
    if (r == 0 && tid == 0) *overflow = 0u;
    if (tid < splits) split_count[(size_t) r * splits + tid] = 0u;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) {
        if (tid == 0) lb[r] = 0xffffffffu;
        return;
    }
    const float* s = sample_scores + (size_t) r * sample;
    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (int c0 = 0; c0 < sample; c0 += 4 * kTopThreads) {
            const int base = c0 + (tid << 2);
            if (base + 3 < sample) {
                const float4 fv = *reinterpret_cast<const float4*>(s + base);
                const uint32_t ks[4] = {order_key(fv.x), order_key(fv.y), order_key(fv.z), order_key(fv.w)};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool ok = (ks[q] & cur_mask) == cur_pre;
                    hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool valid = base + q < sample;
                    const uint32_t k = valid ? order_key(s[base + q]) : 0u;
                    const bool ok = valid && ((k & cur_mask) == cur_pre);
                    hist_add_warp(sm.hist, ok, ok ? ((k >> shift) & bmask) : 0u, lane);
                }
            }
        }
        filt_lds_barrier();
    };

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    filt_lds_barrier();
    scan_hist(0u, 0u, 21, 0x7FFu);
    find_thr_bin_2048(sm, (uint32_t) top_k);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        filt_lds_barrier();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        filt_lds_barrier();
        scan_hist(mask, pre, 0, 0x3FFu);
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
    }
    if (tid == 0) lb[r] = pre;
}

// ---- Stage 3a: Wide filtered sweep (rows > 8, contiguous splits, strictly ascending key_idx per split) ----
__global__ void __launch_bounds__(kScoreWarps * 32)
    idx_filter_wide_kernel(const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos,
                           int rows, int top_k, const uint8_t* __restrict__ idx, int64_t cs, int64_t max_keys,
                           int64_t split_keys, int splits, const uint32_t* __restrict__ lb, uint2* __restrict__ cand,
                           int per_split, uint32_t* __restrict__ split_count, uint32_t* __restrict__ overflow) {
    const int r0 = (int) blockIdx.y * kScoreRows, sp = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int64_t k_start = (int64_t) sp * split_keys;
    const int64_t k_end = min(k_start + split_keys, max_keys);
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = min(n, k_end);
    }
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kScoreKeys][kScoreLd];
    __shared__ float sks[kScoreKeys];
    filt_lds_barrier();
    const int64_t n_lim = s_n;
    if (k_start >= n_lim) return;

    // Stage Q once for the entire split (amortized over all key tiles in [k_start, n_lim)).
    for (int i = (int) threadIdx.x; i < kScoreRows * kIdxHeads * kIdxDim / 4; i += kScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }

    const int g = lane >> 2, t = lane & 3, h = g & 3;
    const uint32_t row_shift = (uint32_t) (g * 4);
    const uint32_t below_t = (1u << t) - 1u;
    int r_id[2];
    bool r_live[2];
    float r_w[2];
    int64_t r_n[2];
    uint32_t r_lb[2], r_cnt[2] = {0u, 0u};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + warp * (16 / kIdxHeads) + (g >> 2) + 2 * half;
        r_id[half] = r;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        r_live[half] = live;
        r_w[half] = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        r_n[half] = live ? min((int64_t) pos[r] + 1, k_end) : 0;
        r_lb[half] = live ? lb[r] : 0xffffffffu;
    }

    for (int64_t key0 = k_start; key0 < n_lim; key0 += kScoreKeys) {
        uint32_t kw[kKeyTileLoads<kScoreKeys, kScoreWarps * 32>];
        key_tile_load<kScoreKeys, kScoreWarps * 32>(kw, idx, cs, key0, n_lim);
        if (key0 > k_start) filt_lds_barrier();
        key_tile_store<kScoreKeys, kScoreWarps * 32>(kw, sb, sks);
        filt_lds_barrier();

        float acc[kScoreKeys / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
            for (int j = 0; j < kScoreKeys / 8; ++j) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
                mma_e4m3(acc[j], a, b0, b1);
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = r_id[half];
            const bool live = r_live[half];
            const float w = r_w[half];
            const int64_t n = r_n[half];
            const uint32_t lbr = r_lb[half];
            uint2* const dst_base = cand + ((size_t) (live ? r : 0) * splits + sp) * per_split;
#pragma unroll
            for (int j = 0; j < kScoreKeys / 8; ++j) {
                float v0 = w * fmaxf(acc[j][2 * half + 0], 0.0f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                float v1 = w * fmaxf(acc[j][2 * half + 1], 0.0f);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                const int kk0 = j * 8 + 2 * t;
                const int kk1 = kk0 + 1;
                const uint32_t ok0_k = order_key(v0 * sks[kk0]);
                const uint32_t ok1_k = order_key(v1 * sks[kk1]);
                const bool p0 = (h == 0) && live && (key0 + kk0 < n) && (ok0_k >= lbr);
                const bool p1 = (h == 0) && live && (key0 + kk1 < n) && (ok1_k >= lbr);
                const uint32_t m0 = (uint32_t) (__ballot_sync(0xffffffffu, p0) >> row_shift) & 0xFu;
                const uint32_t m1 = (uint32_t) (__ballot_sync(0xffffffffu, p1) >> row_shift) & 0xFu;
                if ((m0 | m1) != 0u && h == 0 && live) {
                    const uint32_t base = r_cnt[half];
                    const uint32_t off0 = __popc(m0 & below_t) + __popc(m1 & below_t);
                    if (p0) {
                        const uint32_t idx_w = base + off0;
                        if (idx_w < (uint32_t) per_split) dst_base[idx_w] = make_uint2(ok0_k, (uint32_t) (key0 + kk0));
                        else atomicExch(overflow, 1u);
                    }
                    if (p1) {
                        const uint32_t idx_w = base + off0 + (p0 ? 1u : 0u);
                        if (idx_w < (uint32_t) per_split) dst_base[idx_w] = make_uint2(ok1_k, (uint32_t) (key0 + kk1));
                        else atomicExch(overflow, 1u);
                    }
                    r_cnt[half] = base + (uint32_t) (__popc(m0) + __popc(m1));
                }
            }
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (h == 0 && t == 0 && r_live[half]) {
            const uint32_t c = r_cnt[half];
            if (c > (uint32_t) per_split) atomicExch(overflow, 1u);
            split_count[(size_t) r_id[half] * splits + sp] = min(c, (uint32_t) per_split);
        }
    }
}

// ---- Stage 3b: Decode filtered sweep (rows <= 8, 4 rows x 64 keys/tile, contiguous splits, ascending key_idx) ----
__global__ void __launch_bounds__(kDecScoreWarps * 32, 4)
    idx_filter_decode_kernel(const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos,
                             int rows, int top_k, const uint8_t* __restrict__ idx, int64_t cs, int64_t max_keys,
                             int64_t split_keys, int splits, const uint32_t* __restrict__ lb, uint2* __restrict__ cand,
                             int per_split, uint32_t* __restrict__ split_count, uint32_t* __restrict__ overflow) {
    const int r0 = (int) blockIdx.y * kDecScoreRows, sp = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int64_t k_start = (int64_t) sp * split_keys;
    const int64_t k_end = min(k_start + split_keys, max_keys);
    __shared__ int64_t s_n;
    __shared__ uint32_t s_cnt[kDecScoreRows];
    __shared__ uint32_t s_wcnt[kDecScoreWarps][kDecScoreRows];
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kDecScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = min(n, k_end);
    }
    if (threadIdx.x < kDecScoreRows) s_cnt[threadIdx.x] = 0u;
    __shared__ __align__(16) uint8_t sa[kDecScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kDecScoreKeys][kScoreLd];
    __shared__ float sks[kDecScoreKeys];
    filt_lds_barrier();
    const int64_t n_lim = s_n;
    if (k_start >= n_lim) return;

    for (int i = (int) threadIdx.x; i < kDecScoreRows * kIdxHeads * (kIdxDim / 4); i += kDecScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }

    const int g = lane >> 2, t = lane & 3, h = g & 3;
    const int wbase = warp * kDecWarpKeys;
    const uint32_t row_shift = (uint32_t) (g * 4);
    const uint32_t below_t = (1u << t) - 1u;
    int r_id[2], r_loc[2];
    bool r_live[2];
    float r_w[2];
    int64_t r_n[2];
    uint32_t r_lb[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int rl = (g >> 2) + 2 * half;
        const int r = r0 + rl;
        r_loc[half] = rl;
        r_id[half] = r;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        r_live[half] = live;
        r_w[half] = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        r_n[half] = live ? min((int64_t) pos[r] + 1, k_end) : 0;
        r_lb[half] = live ? lb[r] : 0xffffffffu;
    }

    for (int64_t key0 = k_start; key0 < n_lim; key0 += kDecScoreKeys) {
        uint32_t kw[kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>];
        key_tile_load<kDecScoreKeys, kDecScoreWarps * 32>(kw, idx, cs, key0, n_lim);
        if (key0 > k_start) filt_lds_barrier();
        key_tile_store<kDecScoreKeys, kDecScoreWarps * 32>(kw, sb, sks);
        filt_lds_barrier();

        float acc[kDecWarpKeys / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 4 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 4 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 16 + 4 * t]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
            for (int j = 0; j < kDecWarpKeys / 8; ++j) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 4 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 16 + 4 * t]);
                mma_e4m3(acc[j], a, b0, b1);
            }
        }
        // Compute passing keys in registers first, count per warp & row, prefix-sum across the 4 warps in LDS,
        // then emit in strictly ascending warp/key order.
        uint32_t ok_k[2][kDecWarpKeys / 8][2];
        uint32_t m_lo[2][kDecWarpKeys / 8], m_hi[2][kDecWarpKeys / 8];
        bool pass_lo[2][kDecWarpKeys / 8], pass_hi[2][kDecWarpKeys / 8];
        uint32_t w_tot[2] = {0u, 0u};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const bool live = r_live[half];
            const float w = r_w[half];
            const int64_t n = r_n[half];
            const uint32_t lbr = r_lb[half];
#pragma unroll
            for (int j = 0; j < kDecWarpKeys / 8; ++j) {
                float v0 = w * fmaxf(acc[j][2 * half + 0], 0.0f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                float v1 = w * fmaxf(acc[j][2 * half + 1], 0.0f);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                const int kk0 = wbase + j * 8 + 2 * t;
                const int kk1 = kk0 + 1;
                ok_k[half][j][0] = order_key(v0 * sks[kk0]);
                ok_k[half][j][1] = order_key(v1 * sks[kk1]);
                const bool p0 = (h == 0) && live && (key0 + kk0 < n) && (ok_k[half][j][0] >= lbr);
                const bool p1 = (h == 0) && live && (key0 + kk1 < n) && (ok_k[half][j][1] >= lbr);
                pass_lo[half][j] = p0;
                pass_hi[half][j] = p1;
                m_lo[half][j] = (uint32_t) (__ballot_sync(0xffffffffu, p0) >> row_shift) & 0xFu;
                m_hi[half][j] = (uint32_t) (__ballot_sync(0xffffffffu, p1) >> row_shift) & 0xFu;
                w_tot[half] += (uint32_t) (__popc(m_lo[half][j]) + __popc(m_hi[half][j]));
            }
            if (h == 0 && t == 0) s_wcnt[warp][r_loc[half]] = live ? w_tot[half] : 0u;
        }
        filt_lds_barrier();
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (h == 0 && r_live[half]) {
                const int rl = r_loc[half];
                uint32_t base = s_cnt[rl];
#pragma unroll
                for (int u = 0; u < kDecScoreWarps; ++u) {
                    if (u < warp) base += s_wcnt[u][rl];
                }
                uint2* const dst_base = cand + ((size_t) r_id[half] * splits + sp) * per_split;
#pragma unroll
                for (int j = 0; j < kDecWarpKeys / 8; ++j) {
                    const uint32_t m0 = m_lo[half][j], m1 = m_hi[half][j];
                    if ((m0 | m1) != 0u) {
                        const uint32_t off0 = __popc(m0 & below_t) + __popc(m1 & below_t);
                        const int kk0 = wbase + j * 8 + 2 * t;
                        if (pass_lo[half][j]) {
                            const uint32_t idx_w = base + off0;
                            if (idx_w < (uint32_t) per_split)
                                dst_base[idx_w] = make_uint2(ok_k[half][j][0], (uint32_t) (key0 + kk0));
                            else
                                atomicExch(overflow, 1u);
                        }
                        if (pass_hi[half][j]) {
                            const uint32_t idx_w = base + off0 + (pass_lo[half][j] ? 1u : 0u);
                            if (idx_w < (uint32_t) per_split)
                                dst_base[idx_w] = make_uint2(ok_k[half][j][1], (uint32_t) (key0 + kk0 + 1));
                            else
                                atomicExch(overflow, 1u);
                        }
                        base += (uint32_t) (__popc(m0) + __popc(m1));
                    }
                }
            }
        }
        filt_lds_barrier();
        if (threadIdx.x < kDecScoreRows) {
            uint32_t add = 0u;
#pragma unroll
            for (int u = 0; u < kDecScoreWarps; ++u) add += s_wcnt[u][threadIdx.x];
            s_cnt[threadIdx.x] += add;
        }
        filt_lds_barrier();
    }
    if (threadIdx.x < kDecScoreRows) {
        const int r = r0 + (int) threadIdx.x;
        if (r < rows && (int64_t) pos[r] + 1 > top_k) {
            const uint32_t c = s_cnt[threadIdx.x];
            if (c > (uint32_t) per_split) atomicExch(overflow, 1u);
            split_count[(size_t) r * splits + sp] = min(c, (uint32_t) per_split);
        }
    }
}

// ---- Stage 4: Exact 32-bit radix top-k over sorted per-split candidate lanes ----
template <int kSplits>
__global__ void __launch_bounds__(kTopThreads)
    idx_cand_topk_kernel(const uint2* __restrict__ cand, int per_split, const uint32_t* __restrict__ split_count,
                         uint32_t* __restrict__ overflow, const int32_t* __restrict__ pos, int top_k,
                         int32_t* __restrict__ sel) {
    __shared__ TopRadixShared sm;
    __shared__ uint32_t s_first[kSplits];
    __shared__ uint32_t s_total;
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, lane = tid & 31;
    if ((int64_t) pos[r] + 1 <= top_k) return;
    if (tid == 0) {
        uint32_t sum = 0u;
#pragma unroll
        for (int sp = 0; sp < kSplits; ++sp) {
            s_first[sp] = sum;
            sum += split_count[(size_t) r * kSplits + sp];
        }
        s_total = sum;
    }
    filt_lds_barrier();
    const uint32_t total_n = s_total;
    if (*overflow != 0u || total_n < (uint32_t) top_k) {
        if (tid == 0) atomicExch(overflow, 1u);
        return;
    }
    const uint2* const lists = cand + (size_t) r * kSplits * per_split;
    auto load_one = [&](uint32_t i) -> uint2 {
        int sp = 0;
#pragma unroll
        for (int step = kSplits / 2; step > 0; step >>= 1) {
            if (sp + step < kSplits && s_first[sp + step] <= i) sp += step;
        }
        return lists[(size_t) sp * per_split + (i - s_first[sp])];
    };
    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (uint32_t c0 = 0u; c0 < total_n; c0 += 4u * kTopThreads) {
            const uint32_t base = c0 + ((uint32_t) tid << 2);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool valid = base + (uint32_t) q < total_n;
                const uint32_t k = valid ? load_one(base + (uint32_t) q).x : 0u;
                const bool ok = valid && ((k & cur_mask) == cur_pre);
                hist_add_warp(sm.hist, ok, ok ? ((k >> shift) & bmask) : 0u, lane);
            }
        }
        filt_lds_barrier();
    };

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    filt_lds_barrier();
    scan_hist(0u, 0u, 21, 0x7FFu);
    find_thr_bin_2048(sm, (uint32_t) top_k);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        filt_lds_barrier();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        filt_lds_barrier();
        scan_hist(mask, pre, 0, 0x3FFu);
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int32_t* const dst = sel + (size_t) r * top_k;
    int ties_taken = 0, out_base = 0;
    for (uint32_t c0 = 0u; c0 < total_n; c0 += 4u * kTopThreads) {
        const uint32_t base = c0 + ((uint32_t) tid << 2);
        uint32_t ks[4] = {0u, 0u, 0u, 0u};
        int32_t idxs[4] = {0, 0, 0, 0};
        uint8_t vm = 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (base + (uint32_t) q < total_n) {
                const uint2 e = load_one(base + (uint32_t) q);
                ks[q] = e.x;
                idxs[q] = (int32_t) e.y;
                vm |= (uint8_t) (1u << q);
            }
        }
        emit_4x_ordered(sm, ks, vm, 0, pre, mask, want, ties_taken, out_base,
                        [&](int out_pos, int64_t q, uint32_t) { dst[out_pos] = idxs[q]; });
    }
}

#endif  // __HIPCC__
