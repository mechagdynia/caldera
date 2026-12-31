// src/models/mistral5/kernels/beside.cuh - resident-only MXFP4 W1 + capped ReLU^2 + q8_1 device helper fused
// into underutilized mixer launch grids (`gdp_scan_beside`, `sdsa_prep_beside`), plus host-testable partition helpers.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#if defined(__HIPCC__)
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "q8_1_put.cuh"
#endif

#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

constexpr int kBesideThreads = 256;
constexpr int kBesideWaves = kBesideThreads / 32;   // 8 wave32s per WG
constexpr int kBesideQ8Bytes = 36;                  // sizeof(block_q8_1): half2 ds + int8_t qs[32]
constexpr int kBesideMxfp4Bytes = 17;               // sizeof(block_mxfp4): uint8_t e + uint8_t qs[16]

struct BesideUnit {
    int entry = -1;       // grouped entry index in [0, rows * k)
    int row_tile = -1;    // 32-row q8_1 tile index in [0, n_ff / 32)
    bool valid = false;
};

/// Number of 256-thread WGs needed for `beside` W1 over `rows * k` entries and `n_ff` output rows (32 rows / wave).
inline int beside_grid_ctas(int rows, int k, int n_ff) {
    if (rows <= 0 || k <= 0 || n_ff <= 0 || (n_ff % 32) != 0) return 0;
    const int units = rows * k * (n_ff / 32);
    return (units + kBesideWaves - 1) / kBesideWaves;
}

/// Decodes a `(block_id, wave_id)` in a fused grid starting `beside` at `first_wg` into `(entry, row_tile)`.
inline BesideUnit beside_decode_unit(int block_id, int wave_id, int first_wg, int rows, int k, int n_ff) {
    BesideUnit u{};
    if (block_id < first_wg || wave_id < 0 || wave_id >= kBesideWaves || rows <= 0 || k <= 0 || n_ff <= 0 ||
        (n_ff % 32) != 0)
        return u;
    const int row_tiles = n_ff / 32;
    const int unit = (block_id - first_wg) * kBesideWaves + wave_id;
    const int entry = unit / row_tiles;
    if (entry >= rows * k) return u;
    u.entry = entry;
    u.row_tile = unit % row_tiles;
    u.valid = true;
    return u;
}

/// Exact byte offset in `hq` for `(entry, row_tile)` - matches `mxfp4_down_col_kernel` (`(e * (n_ff / 32) + b) * 36`).
inline size_t beside_hq_byte_offset(int entry, int row_tile, int n_ff) {
    return ((size_t) entry * (size_t) (n_ff / 32) + (size_t) row_tile) * (size_t) kBesideQ8Bytes;
}

/// Binary-search group index `g` such that `grp_start[g] <= entry < grp_start[g + 1]`; returns -1 if out of range
/// (e.g. cold/off-card experts reduced the active grouped entry count below `rows * k`).
inline int beside_find_group(int entry, const int32_t* grp_start, int ng) {
    if (entry < 0 || ng <= 0 || entry >= grp_start[ng]) return -1;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (grp_start[mid + 1] <= entry) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

#if defined(__HIPCC__)
namespace beside_detail {

// Twice the E2M1 magnitude/sign LUT matching ggml's `kvalues_mxfp4`, packed for byte-select on AMDGCN.
__device__ __forceinline__ int mxfp4_val(uint32_t nib) {
    static constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return (int) kLut[nib & 15u];
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

__device__ __forceinline__ int32_t mxfp4_pack4(uint32_t q4_bytes, bool hi_nib) {
    const uint32_t shift = hi_nib ? 4u : 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const uint32_t n = (q4_bytes >> shift) & 0x0f0f0f0fu;
    const uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, n & 0x07070707u);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, n & 0x07070707u);
    const uint32_t s = n & 0x08080808u;
    const uint32_t m = (s << 5) - (s >> 3);
    return (int32_t) ((neg & m) | (mag & ~m));
#else
    const int b0 = mxfp4_val((q4_bytes >> (0 + shift)) & 15u);
    const int b1 = mxfp4_val((q4_bytes >> (8 + shift)) & 15u);
    const int b2 = mxfp4_val((q4_bytes >> (16 + shift)) & 15u);
    const int b3 = mxfp4_val((q4_bytes >> (24 + shift)) & 15u);
    return (b0 & 0xff) | ((b1 & 0xff) << 8) | ((b2 & 0xff) << 16) | ((b3 & 0xff) << 24);
#endif
}

__device__ __forceinline__ int32_t sdot4_acc(int32_t a, int32_t b, int32_t c) {
    return DP4A(a, b, c);
}

}  // namespace beside_detail

/// Resident-only MXFP4 W1 + capped ReLU^2 + q8_1 device helper.
/// Must be called from a 256-thread (8 wave32) WG with `blockIdx.x >= first_wg`.
/// Each wave32 computes 1 `q8_1` block of 32 output rows (1 lane per output row) for one grouped resident entry,
/// matching `vec_dot_mxfp4_q8_1` + `relu2_q8_1_entries_kernel` and writing directly into `f.hq` for `mxfp4_down_col`.
__device__ __forceinline__ void beside_mxfp4_up_relu2_q8_1(const BesideArgs& f, int first_wg) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_tiles = f.n_ff >> 5;
    const int unit = ((int) blockIdx.x - first_wg) * kBesideWaves + wave;
    const int entry = unit / row_tiles;
    const int ng = *f.n_groups;
    if (ng <= 0 || entry >= f.grp_start[ng]) return;
    // Binary search group g owning `entry` (ng <= 40 for rows <= 4; wave-uniform in SGPRs).
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (f.grp_start[mid + 1] <= entry) lo = mid + 1;
        else hi = mid;
    }
    const unsigned long long ptr = f.grp_ptr[lo];
    if (ptr == 0) return;   // cold / off-card guard
    const int tile = unit - entry * row_tiles;
    const int out_row = tile * 32 + lane;
    const int nb = f.n_embd >> 5;
    const size_t up_row_bytes = (size_t) nb * kBesideMxfp4Bytes;
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(ptr) + (size_t) out_row * up_row_bytes;
    const int tok = f.ent_tok[entry];
    const Q81* xq = reinterpret_cast<const Q81*>(f.exq) + (size_t) tok * nb;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t) b * kBesideMxfp4Bytes;
        const uint8_t e8m0 = blk[0];
        const uint8_t* qs = blk + 1;
        const int32_t* q8 = reinterpret_cast<const int32_t*>(xq[b].qs);
        int32_t sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w4 = beside_detail::load_u32_unaligned(qs + l * 4);
            const int32_t vlo = beside_detail::mxfp4_pack4(w4, false);
            const int32_t vhi = beside_detail::mxfp4_pack4(w4, true);
            sumi = beside_detail::sdot4_acc(vlo, q8[l + 0], sumi);
            sumi = beside_detail::sdot4_acc(vhi, q8[l + 4], sumi);
        }
        const float d = mxfp4_scale(e8m0) * __low2float(xq[b].ds);
        acc += d * (float) sumi;
    }

    const float v = fmaxf(f.relu2_cap * tanhf(acc / f.relu2_cap), 0.0f);
    const float y = v * v;
    Q81* hq_entry = reinterpret_cast<Q81*>(f.hq) + (size_t) entry * row_tiles;
    q8_1_put(y, hq_entry, out_row);
}
#endif

}  // namespace basalt::models::mistral5
