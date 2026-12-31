// src/kernels/cuda/mx_cs_verify.cu - Lossless 2-stage Cauchy-Schwarz bit-plane greedy lm_head verifier (HIP gfx1201).
#include "basalt/kernels/mx_cs_verify.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "mx_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

namespace basalt::kernels {

struct MxCsHead::Impl {
    const uint8_t* raw_head = nullptr;
    int n_in = 0;
    int64_t n_rows = 0;
    int n_tiles = 0;
    int nb32 = 0;
    // Packed 4-bit approximation: [n_rows][nb32] uint4 (32 x 4-bit signed values in [-7..7], offset +8 -> [1..15])
    uint4* hi4 = nullptr;
    uint16_t* d32 = nullptr;                // [n_rows][nb32] FP16 per-32 scale
    uint16_t* rho_sb = nullptr;             // [n_rows][kCsRhoGroups] FP16 rounded-UP residual L2 norm
    size_t total_bytes = 0;
};

struct MxCsScratch::Impl {
    float* d_x_norm_sb = nullptr;           // [kCsMaxRows][kCsRhoGroups]
    float* d_tile_hi = nullptr;             // [kCsMaxRows][n_tiles]
    float* d_max_lo = nullptr;              // [kCsMaxRows]
    unsigned long long* d_seed_best = nullptr;   // [kCsMaxRows]
    unsigned long long* d_best = nullptr;        // [kCsMaxRows]
};

#if defined(__HIPCC__)
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes

struct CsQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(CsQ81) == 36, "q8_1 block");

__device__ __forceinline__ uint16_t dev_f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    if (__half2float(__ushort_as_half(h)) < v) return 0x7C00u;
    return h;
}

__device__ __forceinline__ uint32_t dev_float_to_u32_ordered(float f) {
    const int32_t i = __float_as_int(f);
    const int32_t ord = i >= 0 ? i : (i ^ 0x7fffffff);
    return (uint32_t) ord ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long dev_pack_val_row(float val, uint32_t row) {
    return ((unsigned long long) dev_float_to_u32_ordered(val) << 32) | (unsigned long long) (0xFFFFFFFFu - row);
}

__device__ __forceinline__ uint32_t dev_unpack_row(unsigned long long packed) {
    return 0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull);
}

// Exact MXFP8 x Q8_1 dot product for one 32-element sub-block (matches native_mxfp8_mmvq accumulation).
__device__ __forceinline__ float exact_mxfp8_subblock_dot(const uint8_t* raw_row, int sb, const CsQ81& xq) {
    const uint8_t* blk = raw_row + (size_t) (sb >> 2) * kMxBlock;
    const float d_w = mxmma::ue8m0_f32(blk[sb & 3]);
    const uint8_t* q = blk + 4 + 32 * (sb & 3);
    const float d_x = __low2float(xq.ds);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
        const uint32_t h2 = mxmma::e4m3x2_half2((uint32_t) q[i] | ((uint32_t) q[i + 1] << 8));
        const __half2 hv = *reinterpret_cast<const __half2*>(&h2);
        acc = fmaf(__low2float(hv), (float) xq.qs[i], acc);
        acc = fmaf(__high2float(hv), (float) xq.qs[i + 1], acc);
    }
    return (d_w * d_x) * acc;
}

// Pack kernel: 1 thread per (row, 32-elem sub-block). Writes hi4, d32, and per-sub-block squared residual error.
__global__ void mx_cs_pack_kernel(const uint8_t* __restrict__ head, int nb32, int64_t n_rows,
                                  uint4* __restrict__ hi4, uint16_t* __restrict__ d32,
                                  float* __restrict__ sub_err2) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * nb32) return;
    const int64_t row = idx / nb32;
    const int sb = (int) (idx % nb32);
    const uint8_t* raw_row = head + (size_t) row * (size_t) (nb32 >> 2) * kMxBlock;
    const uint8_t* blk = raw_row + (size_t) (sb >> 2) * kMxBlock;
    const float d_w = mxmma::ue8m0_f32(blk[sb & 3]);
    const uint8_t* q = blk + 4 + 32 * (sb & 3);

    float w[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
        const uint32_t h2 = mxmma::e4m3x2_half2((uint32_t) q[i] | ((uint32_t) q[i + 1] << 8));
        const __half2 hv = *reinterpret_cast<const __half2*>(&h2);
        w[i] = d_w * __low2float(hv);
        w[i + 1] = d_w * __high2float(hv);
        amax = fmaxf(amax, fmaxf(fabsf(w[i]), fabsf(w[i + 1])));
    }
    const uint16_t sc_h = amax > 0.0f ? dev_f32_to_f16_round_up(amax / 7.0f) : 0u;
    const float sc = __half2float(__ushort_as_half(sc_h));
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    d32[idx] = sc_h;

    uint32_t p[4] = {0u, 0u, 0u, 0u};
    float err2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int qi = sc > 0.0f ? max(-7, min(7, (int) rintf(w[i] * inv))) : 0;
        const uint32_t nib = (uint32_t) (qi + 8);   // [1..15]
        p[i >> 3] |= nib << ((i & 7) * 4);
        const float diff = w[i] - sc * (float) qi;
        err2 = fmaf(diff, diff, err2);
    }
    hi4[idx] = make_uint4(p[0], p[1], p[2], p[3]);
    sub_err2[idx] = err2;
}

// Reduce per-sub-block squared residual errors into 8 per-group FP16 rounded-UP L2 norms per row.
__global__ void mx_cs_rho_kernel(const float* __restrict__ sub_err2, int nb32, int64_t n_rows,
                                 uint16_t* __restrict__ rho_sb) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * kCsRhoGroups) return;
    const int64_t row = idx / kCsRhoGroups;
    const int g = (int) (idx % kCsRhoGroups);
    const int sb_per_grp = nb32 / kCsRhoGroups;
    const float* base = sub_err2 + row * nb32 + g * sb_per_grp;
    float s2 = 0.0f;
    for (int i = 0; i < sb_per_grp; ++i) s2 += base[i];
    rho_sb[idx] = dev_f32_to_f16_round_up(sqrtf(s2));
}

// Pre-pass: compute per-group L2 norms of dequantized x_q8_1 for each token t in [0, rows) and reset best trackers.
__global__ void mx_cs_xnorm_kernel(const CsQ81* __restrict__ xq, int nb32, int rows,
                                   float* __restrict__ x_norm_sb, float* __restrict__ max_lo,
                                   unsigned long long* __restrict__ seed_best,
                                   unsigned long long* __restrict__ best) {
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const int g = (int) threadIdx.x;
    if (g < kCsRhoGroups) {
        const int sb_per_grp = nb32 / kCsRhoGroups;
        const CsQ81* xt = xq + (size_t) t * nb32 + g * sb_per_grp;
        float s2 = 0.0f;
        for (int s = 0; s < sb_per_grp; ++s) {
            const float dx = __low2float(xt[s].ds);
            const int32_t* q4 = reinterpret_cast<const int32_t*>(xt[s].qs);
            int32_t sum2 = 0;
#pragma unroll
            for (int l = 0; l < 8; ++l) sum2 = DP4A(q4[l], q4[l], sum2);
            s2 = fmaf(dx * dx, (float) sum2, s2);
        }
        x_norm_sb[(size_t) t * kCsRhoGroups + g] = sqrtf(s2);
    }
    if (g == 0) {
        max_lo[t] = -3.4e38f;
        seed_best[t] = 0ull;
        best[t] = 0ull;
    }
}

// Unpack 4 signed-4bit nibbles (stored as +8 in low 16 bits of w) to 4 signed int8 bytes for DP4A.
__device__ __forceinline__ int32_t unpack_hi4_4(uint32_t nib4) {
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) ((int) ((nib4 >> 0) & 15u) - 8);
    const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) ((int) ((nib4 >> 4) & 15u) - 8);
    const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) ((int) ((nib4 >> 8) & 15u) - 8);
    const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) ((int) ((nib4 >> 12) & 15u) - 8);
    return (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Stage 1: 1 block per 16-row tile, 256 threads (16 threads per row). Streams ONLY hi4 + d32 across all T tokens.
__global__ void __launch_bounds__(256) mx_cs_stage1_kernel(
    const uint4* __restrict__ hi4, const uint16_t* __restrict__ d32, const uint16_t* __restrict__ rho_sb,
    const CsQ81* __restrict__ xq, const float* __restrict__ x_norm_sb,
    int nb32, int64_t n_rows, int n_tiles, int rows,
    float* __restrict__ tile_hi, unsigned long long* __restrict__ seed_best) {
    const int tile = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int r_in_tile = tid >> 4;   // 0..15
    const int lane16 = tid & 15;      // 0..15
    const int64_t row = (int64_t) tile * kCsTileRows + r_in_tile;
    const bool valid = row < n_rows;

    float approx[kCsMaxRows];
#pragma unroll
    for (int t = 0; t < kCsMaxRows; ++t) approx[t] = 0.0f;

    if (valid) {
        const uint4* h_row = hi4 + (size_t) row * nb32;
        const uint16_t* d_row = d32 + (size_t) row * nb32;
        for (int sb = lane16; sb < nb32; sb += 16) {
            const uint4 w4 = h_row[sb];
            const float dw = __half2float(__ushort_as_half(d_row[sb]));
            const int32_t wq[8] = {
                unpack_hi4_4(w4.x), unpack_hi4_4(w4.x >> 16),
                unpack_hi4_4(w4.y), unpack_hi4_4(w4.y >> 16),
                unpack_hi4_4(w4.z), unpack_hi4_4(w4.z >> 16),
                unpack_hi4_4(w4.w), unpack_hi4_4(w4.w >> 16),
            };
            for (int t = 0; t < rows; ++t) {
                const CsQ81& x = xq[(size_t) t * nb32 + sb];
                const int32_t* x4 = reinterpret_cast<const int32_t*>(x.qs);
                int32_t sumi = 0;
#pragma unroll
                for (int l = 0; l < 8; ++l) sumi = DP4A(wq[l], x4[l], sumi);
                approx[t] = fmaf(dw * __low2float(x.ds), (float) sumi, approx[t]);
            }
        }
    }

    // Reduce each row's 16 partial sums across lane16 = 0..15, then block-reduce tile_hi and seed_best
    // in shared memory so only one scalar-uniform atomicMax fires per (tile, t).
    __shared__ float s_hi[kCsMaxRows][kCsTileRows];
    __shared__ unsigned long long s_seed[kCsMaxRows][kCsTileRows];
    for (int t = 0; t < rows; ++t) {
        float v = approx[t];
#pragma unroll
        for (int o = 8; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane16 == 0) {
            if (valid) {
                float rad = 0.0f;
                const uint16_t* rho_r = rho_sb + (size_t) row * kCsRhoGroups;
                const float* xn = x_norm_sb + (size_t) t * kCsRhoGroups;
#pragma unroll
                for (int g = 0; g < kCsRhoGroups; ++g) rad = fmaf(__half2float(__ushort_as_half(rho_r[g])), xn[g], rad);
                const float eps = 1e-4f * fabsf(v) + 1e-5f;
                s_hi[t][r_in_tile] = v + kCsBoundSafety * rad + eps;
                s_seed[t][r_in_tile] = dev_pack_val_row(v, (uint32_t) row);
            } else {
                s_hi[t][r_in_tile] = -3.4e38f;
                s_seed[t][r_in_tile] = 0ull;
            }
        }
    }
    __syncthreads();
    if (tid < rows) {
        float mx = s_hi[tid][0];
        unsigned long long sb_best = s_seed[tid][0];
#pragma unroll
        for (int r = 1; r < kCsTileRows; ++r) {
            mx = fmaxf(mx, s_hi[tid][r]);
            const unsigned long long cand = s_seed[tid][r];
            if (cand > sb_best) sb_best = cand;
        }
        tile_hi[(size_t) tid * n_tiles + tile] = mx;
        if (sb_best != 0ull) atomicMax(&seed_best[tid], sb_best);
    }
}

// Seed pass: 1 wave32 per token evaluates exact MXFP8 dot on seed_best[t] -> max_lo[t] and initializes best[t].
__global__ void __launch_bounds__(32) mx_cs_seed_kernel(
    const uint8_t* __restrict__ raw_head, const CsQ81* __restrict__ xq, int nb32, int rows,
    const unsigned long long* __restrict__ seed_best, float* __restrict__ max_lo,
    unsigned long long* __restrict__ best) {
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const int lane = (int) threadIdx.x;
    const uint32_t row = dev_unpack_row(seed_best[t]);
    const uint8_t* raw_row = raw_head + (size_t) row * (size_t) (nb32 >> 2) * kMxBlock;
    const CsQ81* xt = xq + (size_t) t * nb32;
    float acc = 0.0f;
    for (int sb = lane; sb < nb32; sb += 32) acc += exact_mxfp8_subblock_dot(raw_row, sb, xt[sb]);
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        max_lo[t] = acc;
        best[t] = dev_pack_val_row(acc, row);
    }
}

// Stage 2: exact MXFP8 dot ONLY on surviving tiles where tile_hi[t][tile] >= max_lo[t].
__global__ void __launch_bounds__(256) mx_cs_stage2_kernel(
    const uint8_t* __restrict__ raw_head, const CsQ81* __restrict__ xq, int nb32, int64_t n_rows, int n_tiles,
    const float* __restrict__ tile_hi, const float* __restrict__ max_lo,
    unsigned long long* __restrict__ best) {
    const int tile = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    if (tile_hi[(size_t) t * n_tiles + tile] < max_lo[t]) return;

    const int tid = (int) threadIdx.x;
    const int r_in_tile = tid >> 4;
    const int lane16 = tid & 15;
    const int64_t row = (int64_t) tile * kCsTileRows + r_in_tile;
    const bool valid = row < n_rows;

    float acc = 0.0f;
    if (valid) {
        const uint8_t* raw_row = raw_head + (size_t) row * (size_t) (nb32 >> 2) * kMxBlock;
        const CsQ81* xt = xq + (size_t) t * nb32;
        for (int sb = lane16; sb < nb32; sb += 16) acc += exact_mxfp8_subblock_dot(raw_row, sb, xt[sb]);
    }
#pragma unroll
    for (int o = 8; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);

    __shared__ unsigned long long s_best[kCsTileRows];
    if (lane16 == 0) s_best[r_in_tile] = valid ? dev_pack_val_row(acc, (uint32_t) row) : 0ull;
    __syncthreads();
    if (tid == 0) {
        unsigned long long blk_best = s_best[0];
#pragma unroll
        for (int r = 1; r < kCsTileRows; ++r) {
            const unsigned long long cand = s_best[r];
            if (cand > blk_best) blk_best = cand;
        }
        if (blk_best != 0ull) atomicMax(&best[t], blk_best);
    }
}

__global__ void mx_cs_extract_kernel(const unsigned long long* __restrict__ best, int rows, int32_t* __restrict__ out_ids) {
    const int t = (int) threadIdx.x;
    if (t < rows) out_ids[t] = (int32_t) dev_unpack_row(best[t]);
}

}  // namespace
#endif  // __HIPCC__

bool MxCsHead::pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* stream, std::string& err) {
#if defined(__HIPCC__)
    destroy();
    if (!head_mxfp8 || n_in <= 0 || n_rows <= 0 || (n_in % (32 * kCsRhoGroups)) != 0 || (n_in % 128) != 0) {
        err = "mx_cs_verify: unsupported head dimensions";
        return false;
    }
    auto* p = new Impl();
    p->raw_head = static_cast<const uint8_t*>(head_mxfp8);
    p->n_in = n_in;
    p->n_rows = n_rows;
    p->nb32 = n_in / 32;
    p->n_tiles = (int) ((n_rows + kCsTileRows - 1) / kCsTileRows);

    const size_t hi4_b = (size_t) n_rows * p->nb32 * sizeof(uint4);
    const size_t d32_b = (size_t) n_rows * p->nb32 * sizeof(uint16_t);
    const size_t rho_b = (size_t) n_rows * kCsRhoGroups * sizeof(uint16_t);
    const size_t sub_err_b = (size_t) n_rows * p->nb32 * sizeof(float);

    float* d_sub_err2 = nullptr;
    bool ok = cudaMalloc(&p->hi4, hi4_b) == cudaSuccess &&
              cudaMalloc(&p->d32, d32_b) == cudaSuccess &&
              cudaMalloc(&p->rho_sb, rho_b) == cudaSuccess &&
              cudaMalloc(&d_sub_err2, sub_err_b) == cudaSuccess;
    if (!ok) {
        if (d_sub_err2) (void) cudaFree(d_sub_err2);
        impl_ = p;
        destroy();
        (void) cudaGetLastError();
        err = "mx_cs_verify: out of device memory";
        return false;
    }

    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t total_sb = n_rows * p->nb32;
    mx_cs_pack_kernel<<<(unsigned) ((total_sb + 255) / 256), 256, 0, st>>>(
        p->raw_head, p->nb32, n_rows, p->hi4, p->d32, d_sub_err2);
    const int64_t total_rho = n_rows * kCsRhoGroups;
    mx_cs_rho_kernel<<<(unsigned) ((total_rho + 255) / 256), 256, 0, st>>>(
        d_sub_err2, p->nb32, n_rows, p->rho_sb);
    const cudaError_t ce = st ? cudaStreamSynchronize(st) : cudaDeviceSynchronize();
    (void) cudaFree(d_sub_err2);
    if (ce != cudaSuccess) {
        impl_ = p;
        destroy();
        err = std::string("mx_cs_verify: pack failed: ") + cudaGetErrorString(ce);
        return false;
    }
    p->total_bytes = hi4_b + d32_b + rho_b;
    impl_ = p;
    return true;
#else
    (void) head_mxfp8; (void) n_in; (void) n_rows; (void) stream;
    err = "mx_cs_verify: HIP backend only";
    return false;
#endif
}

void MxCsHead::destroy() {
    if (!impl_) return;
#if defined(__HIPCC__)
    for (void* p : {(void*) impl_->hi4, (void*) impl_->d32, (void*) impl_->rho_sb})
        if (p) (void) cudaFree(p);
#endif
    delete impl_;
    impl_ = nullptr;
}

size_t MxCsHead::bytes() const { return impl_ ? impl_->total_bytes : 0; }

bool MxCsHead::make_scratch(MxCsScratch& scratch, std::string& err) const {
    scratch.impl_.reset();
#if defined(__HIPCC__)
    if (!impl_) {
        err = "mx_cs_verify: the head is not packed";
        return false;
    }
    const Impl& p = *impl_;
    std::shared_ptr<MxCsScratch::Impl> s(new MxCsScratch::Impl(), [](MxCsScratch::Impl* p) {
        for (void* v : {(void*) p->d_x_norm_sb, (void*) p->d_tile_hi, (void*) p->d_max_lo,
                        (void*) p->d_seed_best, (void*) p->d_best})
            if (v) (void) cudaFree(v);
        delete p;
    });
    const size_t xnorm_b = (size_t) kCsMaxRows * kCsRhoGroups * sizeof(float);
    const size_t tilehi_b = (size_t) kCsMaxRows * p.n_tiles * sizeof(float);
    const size_t maxlo_b = (size_t) kCsMaxRows * sizeof(float);
    const size_t best_b = (size_t) kCsMaxRows * sizeof(unsigned long long);
    const bool ok = cudaMalloc(&s->d_x_norm_sb, xnorm_b) == cudaSuccess &&
                    cudaMalloc(&s->d_tile_hi, tilehi_b) == cudaSuccess &&
                    cudaMalloc(&s->d_max_lo, maxlo_b) == cudaSuccess &&
                    cudaMalloc(&s->d_seed_best, best_b) == cudaSuccess &&
                    cudaMalloc(&s->d_best, best_b) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        err = "mx_cs_verify: out of device memory for session scratch";
        return false;
    }
    scratch.impl_ = std::move(s);
    return true;
#else
    err = "mx_cs_verify: HIP backend only";
    return false;
#endif
}

bool MxCsHead::verify_top1(const void* x_q8_1, int rows, int32_t* out_ids, const MxCsScratch& scratch,
                           void* stream) const {
#if defined(__HIPCC__)
    if (!impl_ || !scratch.impl_ || !x_q8_1 || !out_ids || rows < 1 || rows > kCsMaxRows) return false;
    const Impl& p = *impl_;
    const MxCsScratch::Impl& s = *scratch.impl_;
    const cudaStream_t st = (cudaStream_t) stream;
    const CsQ81* xq = static_cast<const CsQ81*>(x_q8_1);
    mx_cs_xnorm_kernel<<<(unsigned) rows, 32, 0, st>>>(
        xq, p.nb32, rows, s.d_x_norm_sb, s.d_max_lo, s.d_seed_best, s.d_best);
    mx_cs_stage1_kernel<<<(unsigned) p.n_tiles, 256, 0, st>>>(
        p.hi4, p.d32, p.rho_sb, xq, s.d_x_norm_sb, p.nb32, p.n_rows, p.n_tiles, rows, s.d_tile_hi, s.d_seed_best);
    mx_cs_seed_kernel<<<(unsigned) rows, 32, 0, st>>>(
        p.raw_head, xq, p.nb32, rows, s.d_seed_best, s.d_max_lo, s.d_best);
    mx_cs_stage2_kernel<<<dim3((unsigned) p.n_tiles, (unsigned) rows), 256, 0, st>>>(
        p.raw_head, xq, p.nb32, p.n_rows, p.n_tiles, s.d_tile_hi, s.d_max_lo, s.d_best);
    mx_cs_extract_kernel<<<1, 32, 0, st>>>(s.d_best, rows, out_ids);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) x_q8_1; (void) rows; (void) out_ids; (void) scratch; (void) stream;
    return false;
#endif
}

}  // namespace basalt::kernels
