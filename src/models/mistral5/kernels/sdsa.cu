// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "beside.cuh"
#include "sdsa_attend.cuh"
#include "sdsa_attend_gfx12.cuh"
#include "sdsa_topk.cuh"

#include <cuda_fp8.h>
#include "basalt/gpu/runtime.hpp"

#include <string_view>
#if defined(__HIPCC__)
#include "basalt/gpu/hip_mma.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

__device__ float fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__device__ float int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
    float xf[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xf[i] = isfinite(x[i]) ? x[i] : 0.f;
        a = fmaxf(a, fabsf(xf[i]));
    }
    const float wmax = warp_max(a);
    const float s = isfinite(wmax) ? wmax / 127.0f : 0.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(xf[i] * inv)));
    return s;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
__device__ void kv_store_stage(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                               const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    bk::pdl_wait();
    kv_store_stage(k, v, ld, pos, cache, cs, fmt);
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
__device__ void idx_prepare_stage(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                  const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                  const int32_t* __restrict__ pos, int heads, float head_scale,
                                  uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
        uint8_t* row = idx + (size_t) pos[r] * cs;
        const float sc = fp8_group(v, row, lane);
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = sc;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale,
                                   uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
    idx_prepare_stage(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, idx, cs, qf, qw);
}

#if defined(__HIPCC__)
__global__ void __launch_bounds__(kBesideThreads) sdsa_prep_beside_kernel(
    const float* __restrict__ k, const float* __restrict__ v, int64_t ld_kv, uint8_t* __restrict__ kv_cache,
    int64_t kv_cs, int kv_fmt, const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
    const float* __restrict__ kn, const float* __restrict__ kb, float eps, const int32_t* __restrict__ pos,
    int rows, int heads, float head_scale, uint8_t* __restrict__ idx_cache, int64_t idx_cs, float* __restrict__ qf,
    float* __restrict__ qw, BesideArgs beside) {
    bk::pdl_wait();
    if ((int) blockIdx.x < rows) {
        if ((int) threadIdx.x < 128) kv_store_stage(k, v, ld_kv, pos, kv_cache, kv_cs, kv_fmt);
        if ((int) threadIdx.x < 32 * (heads + 1))
            idx_prepare_stage(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, idx_cache, idx_cs, qf, qw);
    } else {
        beside_mxfp4_up_relu2_q8_1(beside, rows);
    }
}
#endif

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__HIPCC__)
    basalt::gpu::mma_m16n8k32_f32_e4m3(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
#else
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z),
                   "h"(z));
#endif
}

// ---- indexer scores ---------------------------------------------------------------------------------------------------
constexpr int kIdxHeads = 4;
constexpr int kScoreKeys = 128, kScoreWarps = 8, kScoreRows = kScoreWarps * 16 / kIdxHeads;
// The gfx1030 wide stage uses its own narrower constants (4 warps / 16 rows / 80 keys); the
// upstream stage keeps 128-key tiles on 8 warps for CUDA and newer AMD targets.
constexpr int kScoreWarpsGfx1030 = 4, kScoreRowsGfx1030 = kScoreWarpsGfx1030 * 16 / kIdxHeads;
constexpr int kWideKeys = 80;   // gfx1030 wide stage's key tile
constexpr int kScoreLd = kIdxDim + 16;

// A tile's keys are read as 4-byte words (a key's codes, then its scale). Every word of a tile is loaded into registers
// before any is stored to shared memory, so all of a thread's loads are in flight together.
constexpr int kKeyWords = kIdxDim / 4 + 1;
template <int kKeys, int kThreads>
constexpr int kKeyTileLoads = (kKeys * kKeyWords + kThreads - 1) / kThreads;

// The array-reference bounds below are written out: a template-id with two arguments in such a bound is misparsed
// by both the clang host front end and nvcc's device front end.
template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_load(uint32_t (&kw)[(kKeys * kKeyWords + kThreads - 1) / kThreads],
                                              const uint8_t* __restrict__ idx, int64_t cs, int64_t key0, int64_t n) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        // The address is clamped into the cache and the word selected afterwards, so no load sits behind a branch.
        const int i = min(threadIdx.x + it * kThreads, kKeys * kKeyWords - 1), kk = i / kKeyWords, c = i % kKeyWords;
        const int64_t key = key0 + kk;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(idx + (size_t) min(key, n - 1) * cs + 4 * c);
        kw[it] = key < n ? w : 0u;
    }
}

template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_store(const uint32_t (&kw)[(kKeys * kKeyWords + kThreads - 1) / kThreads],
                                               uint8_t (*sb)[kScoreLd], float* sks) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        const int i = threadIdx.x + it * kThreads, kk = i / kKeyWords, c = i % kKeyWords;
        if (i < kKeys * kKeyWords) {
            if (c < kIdxDim / 4) *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = kw[it];
            else sks[kk] = __uint_as_float(kw[it]);
        }
    }
}

__device__ void idx_scores_wide_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                      const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    const int r0 = blockIdx.y * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kScoreKeys;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kScoreKeys][kScoreLd];
    __shared__ float sks[kScoreKeys];
    basalt_lds_barrier();
    if (key0 >= s_n) return;
    uint32_t kw[kKeyTileLoads<kScoreKeys, kScoreWarps * 32>];
    key_tile_load<kScoreKeys, kScoreWarps * 32>(kw, idx, cs, key0, s_n);
    for (int i = threadIdx.x; i < kScoreRows * kIdxHeads * kIdxDim / 4; i += kScoreWarps * 32) {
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
    basalt_lds_barrier();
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
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
}

#if defined(__HIPCC__)
__device__ void idx_scores_wide_stage_gfx1030(const float* __restrict__ qf, const float* __restrict__ qw,
                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                      const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                      int64_t ld) {
    // RDNA2 form: the generic mma_e4m3 path emulates FP8 MMA in scalar code and reconverts the same
    // activation bytes for every key tile. Here both tiles are dequantized to FP16 in LDS once (E4M3
    // values are exact in FP16) and the inner loop is plain FMA; the head reduction moves to a second
    // LDS pass. Same sums, different float accumulation order than the fragment path.
    const int r0 = blockIdx.y * kScoreRowsGfx1030, tid = (int) threadIdx.x;
    const int64_t key0 = (int64_t) blockIdx.x * kWideKeys;
    __shared__ int64_t s_n;
    if (tid == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRowsGfx1030 && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint16_t sa[kScoreRowsGfx1030 * kIdxHeads][kIdxDim + 4];
    __shared__ __align__(16) float sb[kWideKeys][kIdxDim + 4];   // FP32 staging (132-float stride: float4 chunks stay 16B aligned)
    __shared__ float sks[kWideKeys];
    basalt_lds_barrier();
    if (key0 >= s_n) return;
    for (int i = tid; i < kScoreRowsGfx1030 * kIdxHeads * (kIdxDim / 4); i += kScoreWarpsGfx1030 * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            sa[ar][4 * c] = bk::f16_from_f32(v.x);
            sa[ar][4 * c + 1] = bk::f16_from_f32(v.y);
            sa[ar][4 * c + 2] = bk::f16_from_f32(v.z);
            sa[ar][4 * c + 3] = bk::f16_from_f32(v.w);
        } else {
            sa[ar][4 * c] = sa[ar][4 * c + 1] = sa[ar][4 * c + 2] = sa[ar][4 * c + 3] = 0;
        }
    }
    uint32_t kw[kKeyTileLoads<kWideKeys, kScoreWarpsGfx1030 * 32>];
    key_tile_load<kWideKeys, kScoreWarpsGfx1030 * 32>(kw, idx, cs, key0, s_n);
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kWideKeys, kScoreWarpsGfx1030 * 32>; ++it) {
        const int i = tid + it * kScoreWarpsGfx1030 * 32, kk = i / kKeyWords, c = i % kKeyWords;
        if (i < kWideKeys * kKeyWords) {
            if (c < kIdxDim / 4) {
                const uint32_t w = kw[it];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    sb[kk][4 * c + j] = from_e4m3((uint8_t) (w >> (8 * j)));
            } else {
                sks[kk] = __uint_as_float(kw[it]);
            }
        }
    }
    basalt_lds_barrier();
    // Two A rows x 20 keys per thread: float4 key-tile loads over 4-wide d chunks (one vector load
    // serves 8 FMAs) and packed uint32 A loads; per-output accumulation order (d ascending) is
    // unchanged, so scores stay bit-identical to the scalar mapping.
    const int ag2 = tid >> 2;                     // Arow pair (2*ag2, 2*ag2+1)
    const int kbase = (tid & 3) * (kWideKeys / 4);   // this thread's quarter of the key tile
    float acc0[kWideKeys / 4] = {}, acc1[kWideKeys / 4] = {};
    for (int d = 0; d < kIdxDim; d += 4) {
        float a0v[4], a1v[4];
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sa[2 * ag2][d + j]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sa[2 * ag2 + 1][d + j]);
            a0v[j] = bk::f32_from_f16((uint16_t) p0);
            a0v[j + 1] = bk::f32_from_f16((uint16_t) (p0 >> 16));
            a1v[j] = bk::f32_from_f16((uint16_t) p1);
            a1v[j + 1] = bk::f32_from_f16((uint16_t) (p1 >> 16));
        }
#pragma unroll
        for (int kk = 0; kk < kWideKeys / 4; ++kk) {
            const float4 w = *reinterpret_cast<const float4*>(&sb[kbase + kk][d]);
            acc0[kk] = fmaf(a0v[0], w.x, acc0[kk]);
            acc0[kk] = fmaf(a0v[1], w.y, acc0[kk]);
            acc0[kk] = fmaf(a0v[2], w.z, acc0[kk]);
            acc0[kk] = fmaf(a0v[3], w.w, acc0[kk]);
            acc1[kk] = fmaf(a1v[0], w.x, acc1[kk]);
            acc1[kk] = fmaf(a1v[1], w.y, acc1[kk]);
            acc1[kk] = fmaf(a1v[2], w.z, acc1[kk]);
            acc1[kk] = fmaf(a1v[3], w.w, acc1[kk]);
        }
    }
    basalt_lds_barrier();   // sb is dead; its storage becomes the [Arow][key] partials below
    float* part = &sb[0][0];
#pragma unroll
    for (int kk = 0; kk < kWideKeys / 4; ++kk) {
        part[(2 * ag2) * kWideKeys + kbase + kk] = acc0[kk];
        part[(2 * ag2 + 1) * kWideKeys + kbase + kk] = acc1[kk];
    }
    basalt_lds_barrier();
    if (tid < kScoreRowsGfx1030 * 4) {
        const int tok = tid >> 2, kq = tid & 3;
        const int r = r0 + tok;
        if (r < rows) {
            const int64_t n = (int64_t) pos[r] + 1;
            if (n > top_k) {
                const float w0 = qw[(size_t) r * kIdxHeads + 0], w1 = qw[(size_t) r * kIdxHeads + 1];
                const float w2 = qw[(size_t) r * kIdxHeads + 2], w3 = qw[(size_t) r * kIdxHeads + 3];
                for (int key = kq; key < kWideKeys; key += 4) {
                    if (key0 + key < n) {
                        const float v = w0 * fmaxf(part[(tok * kIdxHeads + 0) * kWideKeys + key], 0.0f) +
                                        w1 * fmaxf(part[(tok * kIdxHeads + 1) * kWideKeys + key], 0.0f) +
                                        w2 * fmaxf(part[(tok * kIdxHeads + 2) * kWideKeys + key], 0.0f) +
                                        w3 * fmaxf(part[(tok * kIdxHeads + 3) * kWideKeys + key], 0.0f);
                        scores[(size_t) r * ld + key0 + key] = v * sks[key];
                    }
                }
            }
        }
    }
}

#endif

__global__ void __launch_bounds__(kScoreWarps * 32) idx_scores_kernel(const float* __restrict__ qf,
                                                                      const float* __restrict__ qw,
                                                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                                                      const uint8_t* __restrict__ idx, int64_t cs,
                                                                      float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_wide_stage(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

#if defined(__HIPCC__)
__global__ void __launch_bounds__(kScoreWarpsGfx1030 * 32, 2) idx_scores_gfx1030_kernel(const float* __restrict__ qf,
                                                                                 const float* __restrict__ qw,
                                                                                 const int32_t* __restrict__ pos, int rows,
                                                                                 int top_k, const uint8_t* __restrict__ idx,
                                                                                 int64_t cs, float* __restrict__ scores,
                                                                                 int64_t ld) {
    bk::pdl_wait();
    idx_scores_wide_stage_gfx1030(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}
#endif

// Narrow (decode) stage: 4 rows x 64 keys per block, 4 warps (16 keys/warp).
constexpr int kDecScoreWarps = 4, kDecScoreRows = 4, kDecScoreKeys = 64, kDecWarpKeys = kDecScoreKeys / kDecScoreWarps;
__device__ void idx_scores_decode_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                        const int32_t* __restrict__ pos, int rows, int top_k,
                                        const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                        int64_t ld) {
    const int r0 = blockIdx.y * kDecScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kDecScoreKeys;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kDecScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sa[kDecScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kDecScoreKeys][kScoreLd];
    __shared__ float sks[kDecScoreKeys];
    basalt_lds_barrier();
    if (key0 >= s_n) return;
    uint32_t kw[kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>];
    key_tile_load<kDecScoreKeys, kDecScoreWarps * 32>(kw, idx, cs, key0, s_n);
    for (int i = threadIdx.x; i < kDecScoreRows * kIdxHeads * (kIdxDim / 4); i += kDecScoreWarps * 32) {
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
    basalt_lds_barrier();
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
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
}

#if defined(__HIPCC__)
__device__ void idx_scores_decode_stage_gfx1030(const float* __restrict__ qf, const float* __restrict__ qw,
                                        const int32_t* __restrict__ pos, int rows, int top_k,
                                        const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                        int64_t ld) {
    // Same dequantized-LDS form (and accumulation order) as the wide stage, so decode scores stay
    // bit-identical to the wide path's.
    const int r0 = blockIdx.y * kDecScoreRows, tid = (int) threadIdx.x;
    const int64_t key0 = (int64_t) blockIdx.x * kDecScoreKeys;
    __shared__ int64_t s_n;
    if (tid == 0) {
        int64_t n = 0;
        for (int i = 0; i < kDecScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint16_t sa[kDecScoreRows * kIdxHeads][kIdxDim + 4];
    __shared__ __align__(16) float sb[kDecScoreKeys][kIdxDim + 4];   // FP32 staging (as the wide stage; 132 stride keeps float4 chunks aligned)
    __shared__ float sks[kDecScoreKeys];
    basalt_lds_barrier();
    if (key0 >= s_n) return;
    for (int i = tid; i < kDecScoreRows * kIdxHeads * (kIdxDim / 4); i += kDecScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            sa[ar][4 * c] = bk::f16_from_f32(v.x);
            sa[ar][4 * c + 1] = bk::f16_from_f32(v.y);
            sa[ar][4 * c + 2] = bk::f16_from_f32(v.z);
            sa[ar][4 * c + 3] = bk::f16_from_f32(v.w);
        } else {
            sa[ar][4 * c] = sa[ar][4 * c + 1] = sa[ar][4 * c + 2] = sa[ar][4 * c + 3] = 0;
        }
    }
    uint32_t kw[kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>];
    key_tile_load<kDecScoreKeys, kDecScoreWarps * 32>(kw, idx, cs, key0, s_n);
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>; ++it) {
        const int i = tid + it * kDecScoreWarps * 32, kk = i / kKeyWords, c = i % kKeyWords;
        if (i < kDecScoreKeys * kKeyWords) {
            if (c < kIdxDim / 4) {
                const uint32_t w = kw[it];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    sb[kk][4 * c + j] = from_e4m3((uint8_t) (w >> (8 * j)));
            } else {
                sks[kk] = __uint_as_float(kw[it]);
            }
        }
    }
    basalt_lds_barrier();
    // Two A rows x 4 keys per thread: float4 key-tile loads over 4-wide d chunks and packed uint32
    // A loads (as the wide stage); same per-output accumulation order (d ascending), so decode
    // scores stay bit-identical to the wide path's.
    const int ag2 = tid >> 4;                     // Arow pair (2*ag2, 2*ag2+1)
    const int kbase = (tid & 15) * (kDecScoreKeys / 16);   // this thread's sixteenth of the key tile
    float acc0[kDecScoreKeys / 16] = {}, acc1[kDecScoreKeys / 16] = {};
    for (int d = 0; d < kIdxDim; d += 4) {
        float a0v[4], a1v[4];
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sa[2 * ag2][d + j]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sa[2 * ag2 + 1][d + j]);
            a0v[j] = bk::f32_from_f16((uint16_t) p0);
            a0v[j + 1] = bk::f32_from_f16((uint16_t) (p0 >> 16));
            a1v[j] = bk::f32_from_f16((uint16_t) p1);
            a1v[j + 1] = bk::f32_from_f16((uint16_t) (p1 >> 16));
        }
#pragma unroll
        for (int kk = 0; kk < kDecScoreKeys / 16; ++kk) {
            const float4 w = *reinterpret_cast<const float4*>(&sb[kbase + kk][d]);
            acc0[kk] = fmaf(a0v[0], w.x, acc0[kk]);
            acc0[kk] = fmaf(a0v[1], w.y, acc0[kk]);
            acc0[kk] = fmaf(a0v[2], w.z, acc0[kk]);
            acc0[kk] = fmaf(a0v[3], w.w, acc0[kk]);
            acc1[kk] = fmaf(a1v[0], w.x, acc1[kk]);
            acc1[kk] = fmaf(a1v[1], w.y, acc1[kk]);
            acc1[kk] = fmaf(a1v[2], w.z, acc1[kk]);
            acc1[kk] = fmaf(a1v[3], w.w, acc1[kk]);
        }
    }
    basalt_lds_barrier();   // sb is dead; its storage becomes the [Arow][key] partials below
    float* part = &sb[0][0];
#pragma unroll
    for (int kk = 0; kk < kDecScoreKeys / 16; ++kk) {
        part[(2 * ag2) * kDecScoreKeys + kbase + kk] = acc0[kk];
        part[(2 * ag2 + 1) * kDecScoreKeys + kbase + kk] = acc1[kk];
    }
    basalt_lds_barrier();
    if (tid < kDecScoreRows * 4) {
        const int tok = tid >> 2, kq = tid & 3;
        const int r = r0 + tok;
        if (r < rows) {
            const int64_t n = (int64_t) pos[r] + 1;
            if (n > top_k) {
                const float w0 = qw[(size_t) r * kIdxHeads + 0], w1 = qw[(size_t) r * kIdxHeads + 1];
                const float w2 = qw[(size_t) r * kIdxHeads + 2], w3 = qw[(size_t) r * kIdxHeads + 3];
                for (int key = kq; key < kDecScoreKeys; key += 4) {
                    if (key0 + key < n) {
                        const float v = w0 * fmaxf(part[(tok * kIdxHeads + 0) * kDecScoreKeys + key], 0.0f) +
                                        w1 * fmaxf(part[(tok * kIdxHeads + 1) * kDecScoreKeys + key], 0.0f) +
                                        w2 * fmaxf(part[(tok * kIdxHeads + 2) * kDecScoreKeys + key], 0.0f) +
                                        w3 * fmaxf(part[(tok * kIdxHeads + 3) * kDecScoreKeys + key], 0.0f);
                        scores[(size_t) r * ld + key0 + key] = v * sks[key];
                    }
                }
            }
        }
    }
}

#endif

__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_decode_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_decode_stage(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

#if defined(__HIPCC__)
__global__ void __launch_bounds__(kDecScoreWarps * 32, 3) idx_scores_decode_gfx1030_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_decode_stage_gfx1030(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}
#include "sdsa_filter.cuh"
#endif

// ---- thin top-k and attention kernel wrappers -------------------------------------------------------------------------

__global__ void __launch_bounds__(kTopThreads) idx_topk_reg8k_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int n = (int) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_reg8k_stage(sm, s, n, (uint32_t) top_k,
                               [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_stage(sm, s, n, (uint32_t) top_k,
                         [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

template <bool REG8K>
__global__ void __launch_bounds__(kTopThreads) idx_topk_chunk_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, uint64_t* __restrict__ cand,
                                                                     int* __restrict__ count) {
    bk::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * chunk;
    if (n <= top_k || c0 >= n) return;
    const int64_t m = min((int64_t) chunk, n - c0);
    const uint32_t take = (uint32_t) min((int64_t) top_k, m);
    const float* s = scores + (size_t) r * ld + c0;
    if (threadIdx.x == 0) count[(size_t) r * chunks + c] = (int) take;
    if (m <= (int64_t) take) {
        uint64_t* o = cand + ((size_t) r * chunks + c) * top_k;
        const uint32_t c0_u = (uint32_t) c0;
        for (int64_t i = threadIdx.x; i < m; i += kTopThreads)
            o[i] = ((uint64_t) order_key(s[i]) << 32) | (c0_u + (uint32_t) i);
        return;
    }
    __shared__ TopRadixShared sm;
    auto emit = [&](int rank, int64_t i, uint32_t k) {
        const size_t base = ((size_t) blockIdx.y * chunks + blockIdx.x) * top_k;
        const uint32_t off = (uint32_t) ((int64_t) blockIdx.x * chunk);
        cand[base + rank] = ((uint64_t) k << 32) | (off + (uint32_t) i);
    };
    if constexpr (REG8K) top_select_f32_reg8k_stage(sm, s, (int) m, take, emit);
    else top_select_f32_stage(sm, s, m, take, emit);
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, const uint64_t* __restrict__ cand,
                                                                     const int* __restrict__ count,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const uint64_t* cr = cand + (size_t) r * chunks * top_k;
    const int* nr = count + (size_t) r * chunks;
    const int64_t total_valid = (int64_t) (used - 1) * top_k + (int64_t) nr[used - 1];
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

// The merge in two levels once there are more chunks than one block merges well: first each block takes the top_k of up
// to kTopMergeFan consecutive chunks' candidates, then one block per row takes the top_k of those lists. A candidate list
// is in ascending position order and a tie goes to the lower candidate, so both levels keep the lower position: the
// selection is the one a single merge makes.
constexpr int kTopMergeFan = 8;

__global__ void __launch_bounds__(kTopThreads) idx_topk_group_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                    int chunks, int groups,
                                                                    const uint64_t* __restrict__ cand,
                                                                    const int* __restrict__ count,
                                                                    uint64_t* __restrict__ gcand, int* __restrict__ gcount) {
    bk::pdl_wait();
    const int g = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int c0 = g * kTopMergeFan;
    if (c0 >= used) return;
    const int c1 = min(used, c0 + kTopMergeFan);
    const uint64_t* cr = cand + ((size_t) r * chunks + c0) * top_k;
    const int64_t total_valid = (int64_t) (c1 - c0 - 1) * top_k + count[(size_t) r * chunks + c1 - 1];
    const uint32_t take = (uint32_t) min((int64_t) top_k, total_valid);
    uint64_t* o = gcand + ((size_t) r * groups + g) * top_k;
    if (threadIdx.x == 0) gcount[(size_t) r * groups + g] = (int) take;
    if (total_valid <= (int64_t) take) {
        for (int64_t i = threadIdx.x; i < total_valid; i += kTopThreads) o[i] = cr[i];
        return;
    }
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, take, [&](int rank, int64_t i, uint32_t) { o[rank] = cr[i]; });
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_groups_kernel(
    const int32_t* __restrict__ pos, int top_k, int chunk, int groups, const uint64_t* __restrict__ gcand,
    const int* __restrict__ gcount, int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int used_groups = (used + kTopMergeFan - 1) / kTopMergeFan;
    const uint64_t* cr = gcand + (size_t) r * groups * top_k;
    const int64_t total_valid = (int64_t) (used_groups - 1) * top_k + gcount[(size_t) r * groups + used_groups - 1];
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

template <KvFmt F>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                 const int32_t* __restrict__ pos,
                                                                 const int32_t* __restrict__ sel, int heads, int top_k,
                                                                 float scale, const uint8_t* __restrict__ cache0,
                                                                 const uint8_t* const* __restrict__ row_cache, int64_t cs,
                                                                 int chunks, Part* __restrict__ parts,
                                                                 float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r0 + blockIdx.y] : cache0;
    attend_tiles_stage<F, false>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, chunks, parts, outs, nullptr, r0);
}

template <KvFmt F>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_rows_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                      const int32_t* __restrict__ pos,
                                                                      const int32_t* __restrict__ sel, int heads,
                                                                      int top_k, float scale,
                                                                      const uint8_t* __restrict__ cache, int64_t cs,
                                                                      float* __restrict__ out, int r0) {
    attend_tiles_stage<F, true>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr, nullptr, out, r0);
}

template <bool Q8>
__global__ void __launch_bounds__(kAttnThreads) merge_kernel(const int32_t* __restrict__ pos, int heads, int top_k,
                                                             int chunks, const Part* __restrict__ parts,
                                                             const float* __restrict__ outs, float* __restrict__ out,
                                                             bk::Q81Fm* __restrict__ out_q8, int r0) {
    bk::pdl_wait();
    merge_stage<Q8>(pos, heads, top_k, chunks, parts, outs, out, out_q8, r0);
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

int multiprocessors(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    if (dev < 0 || dev >= 64) return 1;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = 1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}

int top_chunks(int rows, int top_k, int64_t max_keys, cudaStream_t stream) {
    if (max_keys < kTopChunkMinKeys) return 1;
    const int sms = multiprocessors(stream);
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = (max_keys + min_chunk - 1) / min_chunk;
    return (int) std::max<int64_t>(1, std::min<int64_t>({by_keys, sms / std::max(rows, 1), kTopMaxChunks}));
}

template <bool Q8>
void launch_sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads,
                        int top_k, float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out,
                        bk::Q81Fm* out_q8, void* stream, const uint8_t* const* row_kv) {
    if (rows <= 0 || heads <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    const int h_groups = (heads + kAttnHeads - 1) / kAttnHeads;
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
#if defined(__HIPCC__)
    const bool use_gfx12 = mqa_gfx12_enabled() && gfx12_mqa::device_is_gfx12() && (heads % 16 == 0) &&
                           (c.fmt == KvFmt::Fp8 || c.fmt == KvFmt::Int8);
#else
    const bool use_gfx12 = false;
#endif
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        if (use_gfx12) {
#if defined(__HIPCC__)
            const dim3 ggrid((unsigned) ((chunks + kGfx12MqaWaves - 1) / kGfx12MqaWaves), (unsigned) n,
                             (unsigned) h_groups);
            if (c.fmt == KvFmt::Fp8)
                bk::launch_pdl(gfx12_mqa::attend_chunk_gfx12_kernel<KvFmt::Fp8>, ggrid, dim3(kGfx12MqaWaves * 32), 0,
                               st, q, ld_q, pos, sel, heads, top_k, scale, c.kv, row_kv, (size_t) cs, chunks, parts,
                               outs, r0);
            else
                bk::launch_pdl(gfx12_mqa::attend_chunk_gfx12_kernel<KvFmt::Int8>, ggrid, dim3(kGfx12MqaWaves * 32), 0,
                               st, q, ld_q, pos, sel, heads, top_k, scale, c.kv, row_kv, (size_t) cs, chunks, parts,
                               outs, r0);
#endif
        } else {
            const dim3 agrid((unsigned) chunks, (unsigned) n, (unsigned) h_groups);
            switch (c.fmt) {
                case KvFmt::Fp8:
                    bk::launch_pdl(attend_kernel<KvFmt::Fp8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads,
                                   top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                    break;
                case KvFmt::Int8:
                    bk::launch_pdl(attend_kernel<KvFmt::Int8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads,
                                   top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                    break;
                case KvFmt::Bf16:
                    bk::launch_pdl(attend_kernel<KvFmt::Bf16>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads,
                                   top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                    break;
            }
        }
        const dim3 mgrid((unsigned) heads, (unsigned) n);
        bk::launch_pdl(merge_kernel<Q8>, mgrid, dim3(kAttnThreads), 0, st, pos, heads, top_k, chunks, parts, outs, out,
                       out_q8, r0);
    }
    check(Q8 ? "sdsa_attend_q8_1" : "sdsa_attend");
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, c.kv, kv_stride(c),
                   (int) c.fmt);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw, k_norm,
                   k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

bool sdsa_prep_beside(const float* k, const float* v, int64_t ld_kv,
                      const float* iq, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias,
                      float eps, const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c,
                      float* qf, float* qw, const BesideArgs& beside, void* stream) {
#if defined(__HIPCC__)
    if (rows <= 0 || heads < 0 || heads > 7) return false;   // 32 * (heads + 1) <= 256
    const int beside_ctas = beside_grid_ctas(beside.rows, beside.k, beside.n_ff);
    if (beside_ctas <= 0 || (beside.n_embd % 32) != 0 || !beside.grp_ptr || !beside.grp_start || !beside.n_groups ||
        !beside.ent_tok || !beside.exq || !beside.hq)
        return false;
    bk::launch_pdl(sdsa_prep_beside_kernel, dim3((unsigned) (rows + beside_ctas)), dim3(kBesideThreads), 0,
                   (cudaStream_t) stream, k, v, ld_kv, c.kv, kv_stride(c), (int) c.fmt, iq, kw, ld_kw, k_norm, k_bias,
                   eps, pos, rows, heads, head_scale, c.idx, idx_stride(c), qf, qw, beside);
    check("sdsa_prep_beside");
    return true;
#else
    (void) k; (void) v; (void) ld_kv; (void) iq; (void) kw; (void) ld_kw; (void) k_norm; (void) k_bias;
    (void) eps; (void) pos; (void) rows; (void) heads; (void) head_scale; (void) c; (void) qf; (void) qw;
    (void) beside; (void) stream;
    return false;
#endif
}

namespace {

/// True on gfx103x (RDNA2): those targets have no FP8 MMA, so the dequantized-LDS stages above replace the
/// mma_e4m3 fragment stages there. Cached per device, like native_mmvq_mx.cu's check.
bool idx_is_gfx103x_device() {
#if defined(__HIPCC__)
    static std::atomic<int> known[64];
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        hipDeviceProp_t prop{};
        v = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
             std::string_view(prop.gcnArchName).rfind("gfx103", 0) == 0)
                ? 1
                : -1;
        if (v < 0) (void) cudaGetLastError();
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0;
#else
    return false;
#endif
}

}  // namespace

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    if (rows <= 8) {
        const dim3 grid((unsigned) ((max_keys + kDecScoreKeys - 1) / kDecScoreKeys),
                        (unsigned) ((rows + kDecScoreRows - 1) / kDecScoreRows));
        bool launched = false;
#if defined(__HIPCC__)
        if (idx_is_gfx103x_device()) {
            bk::launch_pdl(idx_scores_decode_gfx1030_kernel, grid, dim3(kDecScoreWarps * 32), 0, st, qf, qw, pos, rows,
                           top_k, c.idx, cs, scores, ld);
            launched = true;
        }
#endif
        if (!launched)
            bk::launch_pdl(idx_scores_decode_kernel, grid, dim3(kDecScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx,
                           cs, scores, ld);
    } else {
#if defined(__HIPCC__)
        if (idx_is_gfx103x_device()) {
            const dim3 grid((unsigned) ((max_keys + kWideKeys - 1) / kWideKeys),
                            (unsigned) ((rows + kScoreRowsGfx1030 - 1) / kScoreRowsGfx1030));
            bk::launch_pdl(idx_scores_gfx1030_kernel, grid, dim3(kScoreWarpsGfx1030 * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs,
                           scores, ld);
        } else
#endif
        {
            const dim3 grid((unsigned) ((max_keys + kScoreKeys - 1) / kScoreKeys),
                            (unsigned) ((rows + kScoreRows - 1) / kScoreRows));
            bk::launch_pdl(idx_scores_kernel, grid, dim3(kScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs, scores,
                           ld);
        }
    }
    check("idx_scores");
}


size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys) {
    if (max_keys < kTopChunkMinKeys) return 0;
    const int sms = multiprocessors(nullptr);
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = std::min<int64_t>((max_keys + min_chunk - 1) / min_chunk, kTopMaxChunks);
    if (by_keys < 2) return 0;   // any row count: a batch's segments, fewer rows each, split under its sizing
    const int64_t blocks = std::min<int64_t>(sms, (int64_t) rows * by_keys);
    // the candidates, then (when the merge takes two levels) the lists of at most a quarter as many groups of chunks
    const int64_t group_lists = (blocks + 3) / 4;
    return (size_t) (blocks + group_lists) * (top_k * sizeof(uint64_t) + sizeof(int)) + 512;
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    const int chunks = top_chunks(rows, top_k, max_keys, st);
    const int chunk = chunks >= 2 ? (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024) : 0;
    if (chunks < 2 || !scratch || chunk < top_k) {
        if (max_keys <= 8192) {
            bk::launch_pdl(idx_topk_reg8k_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        } else {
            bk::launch_pdl(idx_topk_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        }
    } else {
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
        const dim3 cgrid((unsigned) chunks, (unsigned) rows);
        if (chunk <= 8192) {
            bk::launch_pdl(idx_topk_chunk_kernel<true>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        } else {
            bk::launch_pdl(idx_topk_chunk_kernel<false>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        }
        if (chunks > kTopMergeFan) {
            const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
            const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
            auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
            auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
            bk::launch_pdl(idx_topk_group_kernel, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                           top_k, chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
            bk::launch_pdl(idx_topk_merge_groups_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, groups,
                           (const uint64_t*) gcand, (const int*) gcount, sel);
        } else {
            bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                           (const uint64_t*) cand, (const int*) count, sel);
        }
    }
    check("idx_topk");
}

bool idx_scores_topk_filtered(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k,
                              const SdsaCache& c, int64_t max_keys, float* score_scratch, int64_t score_cap,
                              int32_t* sel, void* stream) {
#if defined(__HIPCC__)
    static const SdsaFilterMode mode = parse_sdsa_filter_mode(std::getenv("BASALT_SDSA_FILTER"));
    if (!sdsa_filter_allows_rows(mode, rows) || heads != kIdxHeads || top_k != 2048 || max_keys < kFiltMinKeys ||
        rows > kFiltMaxRows || !score_scratch || idx_is_gfx103x_device())
        return false;
    const int sample = max_keys >= 196608 ? 24576 : max_keys >= 65536 ? 16384 : 8192;
    const bool decode = rows <= kSdsaFilterDecodeMaxRows;
    const int splits = decode ? kFiltDecSplits : kFiltWideSplits;
    if (score_cap <= kFiltHdrU32) return false;
    const int64_t body_floats = score_cap - kFiltHdrU32;
    if ((int64_t) rows * sample > body_floats) return false;
    const int64_t per_split64 = (body_floats / 2) / ((int64_t) rows * splits);
    if (per_split64 < 512) return false;
    const int per_split = (int) std::min<int64_t>(per_split64, 0x7fffffffLL);

    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    auto* hdr = reinterpret_cast<uint32_t*>(score_scratch);
    uint32_t* lb = hdr;
    uint32_t* split_count = hdr + kFiltMaxRows;
    uint32_t* overflow = hdr + (kFiltHdrU32 - 1);
    float* sample_scores = score_scratch + kFiltHdrU32;
    auto* cand = reinterpret_cast<uint2*>(score_scratch + kFiltHdrU32);

    const int tile_k = decode ? kDecScoreKeys : kScoreKeys;
    const int64_t split_tiles = ((max_keys + tile_k - 1) / tile_k + splits - 1) / splits;
    const int64_t split_keys = split_tiles * tile_k;
    const bool overflow_impossible = (int64_t) per_split >= split_keys;

    // Never call hipStreamSynchronize inside stream capture (HIP graphs).
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
    if (capturing && !overflow_impossible) return false;

    if (decode) {
        const dim3 sgrid((unsigned) ((sample + kDecScoreKeys - 1) / kDecScoreKeys),
                         (unsigned) ((rows + kDecScoreRows - 1) / kDecScoreRows));
        bk::launch_pdl(idx_sample_decode_kernel, sgrid, dim3(kDecScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k,
                       c.idx, cs, sample, sample_scores);
        bk::launch_pdl(idx_threshold_kernel, dim3((unsigned) rows), dim3(kTopThreads), 0, st, sample_scores, sample,
                       pos, top_k, splits, lb, split_count, overflow);
        const dim3 fgrid((unsigned) splits, (unsigned) ((rows + kDecScoreRows - 1) / kDecScoreRows));
        bk::launch_pdl(idx_filter_decode_kernel, fgrid, dim3(kDecScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k,
                       c.idx, cs, max_keys, split_keys, splits, lb, cand, per_split, split_count, overflow);
        bk::launch_pdl(idx_cand_topk_kernel<kFiltDecSplits>, dim3((unsigned) rows), dim3(kTopThreads), 0, st, cand,
                       per_split, split_count, overflow, pos, top_k, sel);
    } else {
        const dim3 sgrid((unsigned) ((sample + kScoreKeys - 1) / kScoreKeys),
                         (unsigned) ((rows + kScoreRows - 1) / kScoreRows));
        bk::launch_pdl(idx_sample_wide_kernel, sgrid, dim3(kScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k,
                       c.idx, cs, sample, sample_scores);
        bk::launch_pdl(idx_threshold_kernel, dim3((unsigned) rows), dim3(kTopThreads), 0, st, sample_scores, sample,
                       pos, top_k, splits, lb, split_count, overflow);
        const dim3 fgrid((unsigned) splits, (unsigned) ((rows + kScoreRows - 1) / kScoreRows));
        bk::launch_pdl(idx_filter_wide_kernel, fgrid, dim3(kScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k,
                       c.idx, cs, max_keys, split_keys, splits, lb, cand, per_split, split_count, overflow);
        bk::launch_pdl(idx_cand_topk_kernel<kFiltWideSplits>, dim3((unsigned) rows), dim3(kTopThreads), 0, st, cand,
                       per_split, split_count, overflow, pos, top_k, sel);
    }
    check("idx_scores_topk_filtered");
    if (overflow_impossible) return true;

    uint32_t h_ov = 0u;
    if (cudaMemcpyAsync(&h_ov, overflow, sizeof(h_ov), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return h_ov == 0u;
#else
    (void) qf; (void) qw; (void) pos; (void) rows; (void) heads; (void) top_k; (void) c;
    (void) max_keys; (void) score_scratch; (void) score_cap; (void) sel; (void) stream;
    return false;
#endif
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0 || heads <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend_rows: too many heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
#if defined(__HIPCC__)
    if (mqa_gfx12_enabled() && gfx12_mqa::device_is_gfx12() && (heads % 16 == 0) &&
        (c.fmt == KvFmt::Fp8 || c.fmt == KvFmt::Int8)) {
        const dim3 ggrid((unsigned) ((rows + kGfx12MqaWaves - 1) / kGfx12MqaWaves), (unsigned) (heads / 16));
        if (c.fmt == KvFmt::Fp8)
            gfx12_mqa::attend_rows_gfx12_kernel<KvFmt::Fp8><<<ggrid, kGfx12MqaWaves * 32, 0, st>>>(
                q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, (size_t) cs, out);
        else
            gfx12_mqa::attend_rows_gfx12_kernel<KvFmt::Int8><<<ggrid, kGfx12MqaWaves * 32, 0, st>>>(
                q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, (size_t) cs, out);
        check("sdsa_attend_rows_gfx12");
        return;
    }
#endif
    const dim3 grid((unsigned) rows, 1, (unsigned) ((heads + kAttnHeads - 1) / kAttnHeads));
    switch (c.fmt) {
        case KvFmt::Fp8:
            attend_rows_kernel<KvFmt::Fp8><<<grid, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                        c.kv, cs, out, 0);
            break;
        case KvFmt::Int8:
            attend_rows_kernel<KvFmt::Int8><<<grid, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                         c.kv, cs, out, 0);
            break;
        case KvFmt::Bf16:
            attend_rows_kernel<KvFmt::Bf16><<<grid, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                         c.kv, cs, out, 0);
            break;
    }
    check("sdsa_attend_rows");
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv) {
    launch_sdsa_attend<false>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, out, nullptr, stream,
                              row_kv);
}

void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const uint8_t* const* row_kv) {
    launch_sdsa_attend<true>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, nullptr,
                             static_cast<bk::Q81Fm*>(out_q8), stream, row_kv);
}

}  // namespace basalt::models::mistral5
