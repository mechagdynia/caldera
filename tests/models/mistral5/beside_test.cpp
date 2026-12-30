// tests/models/mistral5/beside_test.cpp - CPU unit tests for `beside` grid fusion geometry,
// cold-slot skipping, and hq byte-offset parity with mxfp4_down_col.
#include "models/mistral5/kernels/beside.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace basalt::models::mistral5;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_grid_partition() {
    constexpr int k = 10;
    constexpr int n_ff = 4096;
    constexpr int row_tiles = n_ff / 32;   // 128

    for (int rows : {1, 2, 4}) {
        const int beside_ctas = beside_grid_ctas(rows, k, n_ff);
        check(beside_ctas == rows * k * row_tiles / kBesideWaves, "exact beside CTA count");

        // Test both GDP (first_wg = 192 = 24*64/8) and SDSA prep (first_wg = rows).
        for (int first_wg : {192, rows}) {
            // Mixer WGs [0, first_wg) must never decode as valid beside units.
            for (int b = 0; b < first_wg; ++b) {
                for (int w = 0; w < kBesideWaves; ++w) {
                    const BesideUnit u = beside_decode_unit(b, w, first_wg, rows, k, n_ff);
                    check(!u.valid, "mixer WG must not run beside");
                }
            }
            // Beside WGs [first_wg, first_wg + beside_ctas) must cover every (entry, row_tile) exactly once.
            std::vector<int> seen((size_t) (rows * k * row_tiles), 0);
            for (int b = first_wg; b < first_wg + beside_ctas; ++b) {
                for (int w = 0; w < kBesideWaves; ++w) {
                    const BesideUnit u = beside_decode_unit(b, w, first_wg, rows, k, n_ff);
                    check(u.valid, "beside WG unit valid");
                    check(u.entry >= 0 && u.entry < rows * k, "entry in range");
                    check(u.row_tile >= 0 && u.row_tile < row_tiles, "row_tile in range");
                    seen[(size_t) u.entry * (size_t) row_tiles + (size_t) u.row_tile] += 1;
                }
            }
            for (int v : seen) check(v == 1, "every (entry, row_tile) covered exactly once");
        }
    }
}

void test_group_lookup_and_cold_skip() {
    // 2 tokens x 10 experts = 20 pairs, of which only 7 are resident across 5 unique expert groups:
    // group 0: entries [0, 2), group 1: [2, 3), group 2: [3, 5), group 3: [5, 6), group 4: [6, 7).
    const int32_t grp_start[] = {0, 2, 3, 5, 6, 7};
    const int ng = 5;
    const int expected_g[] = {0, 0, 1, 2, 2, 3, 4};
    for (int e = 0; e < 7; ++e) {
        check(beside_find_group(e, grp_start, ng) == expected_g[e], "binary search finds exact group");
    }
    // Entries >= grp_start[ng] correspond to cold/off-card experts excluded by moe_plan -> skipped (-1).
    for (int e = 7; e < 20; ++e) {
        check(beside_find_group(e, grp_start, ng) == -1, "cold/excess entries skipped");
    }
    check(beside_find_group(0, grp_start, 0) == -1, "zero active groups skipped");
}

void test_hq_offset_parity() {
    // Verify exact byte-offset match with mxfp4_down_col_kernel:
    //   const uintptr_t h = (uintptr_t) hq + (size_t) ((e + t) * kCells + b) * 36;
    constexpr int n_ff = 4096;
    constexpr int kCells = n_ff / 32;
    for (int e = 0; e < 40; ++e) {
        for (int b = 0; b < kCells; ++b) {
            const size_t expected = (size_t) (e * kCells + b) * 36;
            check(beside_hq_byte_offset(e, b, n_ff) == expected, "hq byte offset matches mxfp4_down_col");
        }
    }
}

}  // namespace

int main() {
    test_grid_partition();
    test_group_lookup_and_cold_skip();
    test_hq_offset_parity();
    std::printf("mistral5_beside_test: ok\n");
    return 0;
}
