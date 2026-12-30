// src/kernels/cuda/mxfp4_col.cu - column-layout MXFP4 down projection with zero-column skipping (RDNA 3 / RDNA 4).
// A block takes one 128-row stripe of a group; each of its
// 32 waves takes an even share of the 32-column cells, its lanes the 128 rows (four each). Because the zero-column mask
// is uniform across a wave, column skipping is scalar with zero lane divergence.
#include "basalt/kernels/mxfp4_col.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/log.hpp"

#include <cstdlib>
#include <cstring>

namespace basalt::kernels {
namespace {

constexpr int kRowsK = 768, kWaves = 32;
[[maybe_unused]] constexpr int kColsK = 4096, kCells = kColsK / 32;

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define BASALT_MXFP4_COL_DEV 1
#endif

#if defined(BASALT_MXFP4_COL_DEV)
using v8u = unsigned __attribute__((ext_vector_type(8)));
using cv8u = const __attribute__((address_space(4), aligned(4))) v8u;
using cu32 = const __attribute__((address_space(4))) uint32_t;
using gu32 = const __attribute__((address_space(1))) uint32_t;

__device__ __forceinline__ uint32_t ld_w_u32(gu32* p) {
#if defined(__GFX12__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t nonzero_bytes(uint32_t v) {   // bit i: byte i is not zero (codes 0..127)
    v = (v + 0x7f7f7f7fu) & 0x80808080u;
    return (((v >> 7) * 0x01020408u) >> 24) & 15u;
}

// Four E2M1 codes (one nibble per byte) as signed bytes of twice their value.
__device__ __forceinline__ uint32_t twice(uint32_t n) {
    const uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, n & 0x07070707u);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, n & 0x07070707u);
    const uint32_t s = n & 0x08080808u, m = (s << 5) - (s >> 3);
    return (neg & m) | (mag & ~m);
}
#endif

template <int NC>
__device__ __forceinline__ void entries(const uint8_t* w, const uint8_t* hq, int e, int wave, int lane, float* part) {
#if defined(BASALT_MXFP4_COL_DEV)
    float acc[NC][4] = {};
    const bool top = lane >= 16;
    const int d4 = 4 * (lane & 15);
    gu32* const base = (gu32*) (uintptr_t) (w + d4);
    constexpr int PER = kCells / kWaves;
    const int b0 = wave * PER;
#pragma unroll 1
    for (int i = 0; i < PER; ++i) {
        const int b = b0 + i;
        v8u q[NC];
        float sa[NC];
        uint32_t mask = 0;
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            const uintptr_t h = (uintptr_t) hq + (size_t) ((e + t) * kCells + b) * 36;
            sa[t] = __half2float(__ushort_as_half((uint16_t) *(cu32*) h));
            q[t] = *(cv8u*) (h + 4);
#pragma unroll
            for (int k = 0; k < 8; ++k) mask |= nonzero_bytes(q[t][k]) << (4 * k);
        }
        if (mask == 0) continue;
        gu32* const cell = base + (size_t) b * (kColCell / 4);
        const uint32_t s0 = ld_w_u32(cell), s1 = ld_w_u32(cell + 16);
        int sum[NC][4] = {};
#pragma unroll 1
        while (mask != 0) {
            const int first = __ffs(mask) - 1;
            uint32_t x[2][4], code[NC][2] = {};
#pragma unroll
            for (int k = 0; k < 8; ++k) {   // past the last nonzero column: repeat first with code 0
                const bool on = mask != 0;
                const int c = on ? (__ffs(mask) - 1) : first;
                mask &= mask - (on ? 1u : 0u);
                x[k >> 2][k & 3] = ld_w_u32(cell + 32 + 16 * c);
#pragma unroll
                for (int t = 0; t < NC; ++t)
                    code[t][k >> 2] |= (on ? (q[t][c >> 2] >> (8 * (c & 3))) & 255u : 0u) << (8 * (k & 3));
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {   // four columns of four bytes -> four rows of four bytes
                const uint32_t a0 = __builtin_amdgcn_perm(x[p][1], x[p][0], 0x05010400u);
                const uint32_t a1 = __builtin_amdgcn_perm(x[p][1], x[p][0], 0x07030602u);
                const uint32_t b0_ = __builtin_amdgcn_perm(x[p][3], x[p][2], 0x05010400u);
                const uint32_t b1_ = __builtin_amdgcn_perm(x[p][3], x[p][2], 0x07030602u);
                const uint32_t r[4] = {__builtin_amdgcn_perm(b0_, a0, 0x05040100u),
                                       __builtin_amdgcn_perm(b0_, a0, 0x07060302u),
                                       __builtin_amdgcn_perm(b1_, a1, 0x05040100u),
                                       __builtin_amdgcn_perm(b1_, a1, 0x07060302u)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t four = twice(r[j] >> (top ? 4 : 0));
#pragma unroll
                    for (int t = 0; t < NC; ++t)
                        sum[t][j] = __builtin_amdgcn_sudot4(true, four, true, code[t][p], sum[t][j], false);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ex = (int) (((top ? s1 : s0) >> (8 * (j & 3))) & 255u) - 128;   // 2^(code - 127), half of twice
#pragma unroll
            for (int t = 0; t < NC; ++t)
                acc[t][j] = fmaf(__builtin_amdgcn_ldexpf((float) sum[t][j], ex), sa[t], acc[t][j]);
        }
    }
    const int half = (lane >> 4) * 64;
#pragma unroll
    for (int t = 0; t < NC; ++t)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            part[(t * kColStripe + half + d4 + j) * kWaves + wave] = acc[t][j];
#else
    (void) w;
    (void) hq;
    (void) e;
    (void) wave;
    (void) lane;
    (void) part;
#endif
}

__global__ void __launch_bounds__(kWaves * 32) mxfp4_down_col_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                     const int32_t* __restrict__ grp_start,
                                                                     const int32_t* __restrict__ n_groups,
                                                                     const int32_t* __restrict__ ent_dst,
                                                                     const uint8_t* __restrict__ hq,
                                                                     size_t down_off, float* __restrict__ out) {
#if defined(BASALT_MXFP4_COL_DEV)
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ float part[2 * kColStripe * kWaves];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int r0 = (int) blockIdx.x * kColStripe;
    const uint8_t* const w = (const uint8_t*) grp_ptr[g] + down_off + (size_t) blockIdx.x * kCells * kColCell;
    const int e1 = grp_start[g + 1];
#pragma unroll 1
    for (int e = grp_start[g]; e < e1; e += 2) {
        const int n = e + 1 < e1 ? 2 : 1;
        if (n == 2) entries<2>(w, hq, e, wave, lane, part);
        else entries<1>(w, hq, e, wave, lane, part);
        __syncthreads();
        const int t = tid / kColStripe, r = tid % kColStripe;   // 256 threads: a token and a row each
        if (t < n) {
            float s[kWaves];
#pragma unroll
            for (int k = 0; k < kWaves; ++k) s[k] = part[(t * kColStripe + r) * kWaves + k];
#pragma unroll
            for (int k = kWaves / 2; k > 0; k >>= 1)
#pragma unroll
                for (int j = 0; j < k; ++j) s[j] += s[j + k];
            out[(size_t) ent_dst[e + t] * kRowsK + r0 + r] = s[0];
        }
        __syncthreads();
    }
#else
    (void) grp_ptr;
    (void) grp_start;
    (void) n_groups;
    (void) ent_dst;
    (void) hq;
    (void) down_off;
    (void) out;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

}  // namespace

bool mxfp4_down_col_fits(int64_t rows, int64_t cols) {
#if defined(__HIPCC__)
    if (rows != kRowsK || cols != kColsK) return false;
    static const bool arch_ok = []() {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        if (prop.warpSize != 32) return false;
        return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 || std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
    }();
    return arch_ok;
#else
    (void) rows;
    (void) cols;
    return false;
#endif
}

void mxfp4_down_col(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const void* hq, size_t down_off, int64_t cap_groups, float* out,
                    void* stream) {
    mxfp4_down_col_kernel<<<dim3(kRowsK / kColStripe, (unsigned) cap_groups), kWaves * 32, 0, (cudaStream_t) stream>>>(
        grp_ptr, grp_start, n_groups, ent_dst, (const uint8_t*) hq, down_off, out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "mxfp4_down_col: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels

