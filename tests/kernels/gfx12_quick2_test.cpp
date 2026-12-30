// tests/kernels/gfx12_quick2_test.cpp - CPU exhaustive verification for the gfx12 quick-win bit-level helpers:
//   1. 6-op v_perm_b32 E2M1 -> FP16x2 unpack (src/kernels/cuda/fp4_cvt.cuh) across all 256 byte pairs & random words;
//   2. 0x1p-64f-scaled reciprocal sigmoid (src/models/mistral5/kernels/streams.cu) across all 65,536 BF16 inputs.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

// Exact software model of AMDGCN v_perm_b32(src0, src1, sel):
// bytes 0..3 from src1, bytes 4..7 from src0, 0x0C -> 0x00, >= 0x0D -> 0xFF.
uint32_t v_perm_b32(uint32_t src0, uint32_t src1, uint32_t sel) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 0xFFu;
        uint32_t b = 0;
        if (s < 4u) b = (src1 >> (8 * s)) & 0xFFu;
        else if (s < 8u) b = (src0 >> (8 * (s - 4u))) & 0xFFu;
        else if (s == 0x0Cu) b = 0x00u;
        else b = 0xFFu;
        out |= b << (8 * i);
    }
    return out;
}

uint16_t ref_e2m1_f16(uint32_t nib) {
    constexpr uint16_t kLut[8] = {0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    return static_cast<uint16_t>(kLut[nib & 7u] | ((nib & 8u) << 12));
}

void e2m1x8_f16x2_vperm(uint32_t w, uint32_t (&d)[4]) {
    const uint32_t lo_hi = v_perm_b32(0x46444240u, 0x3E3C3800u, w & 0x07070707u) | ((w & 0x08080808u) << 4);
    const uint32_t hi_w = w >> 4;
    const uint32_t hi_hi = v_perm_b32(0x46444240u, 0x3E3C3800u, hi_w & 0x07070707u) | ((hi_w & 0x08080808u) << 4);
    d[0] = v_perm_b32(hi_hi, lo_hi, 0x040C000Cu);
    d[1] = v_perm_b32(hi_hi, lo_hi, 0x050C010Cu);
    d[2] = v_perm_b32(hi_hi, lo_hi, 0x060C020Cu);
    d[3] = v_perm_b32(hi_hi, lo_hi, 0x070C030Cu);
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void check_e2m1_vperm() {
    for (uint32_t b = 0; b < 256u; ++b) {
        const uint32_t w = b | (((b * 37u + 13u) & 0xFFu) << 8) | (((b * 73u + 29u) & 0xFFu) << 16) |
                           (((b * 113u + 53u) & 0xFFu) << 24);
        uint32_t d[4] = {};
        e2m1x8_f16x2_vperm(w, d);
        for (int i = 0; i < 4; ++i) {
            const uint32_t byte = (w >> (8 * i)) & 0xFFu;
            const uint32_t expect = static_cast<uint32_t>(ref_e2m1_f16(byte & 0xFu)) |
                                    (static_cast<uint32_t>(ref_e2m1_f16(byte >> 4)) << 16);
            if (d[i] != expect) {
                std::fprintf(stderr, "e2m1x8_f16x2 mismatch byte=0x%02x got=0x%08x expect=0x%08x\n",
                             byte, d[i], expect);
                std::exit(1);
            }
        }
    }
}

void check_scaled_sigmoid_bf16() {
    for (uint32_t bits = 0; bits < 65536u; ++bits) {
        const float x = bf16_to_f32(static_cast<uint16_t>(bits));
        const float ref = 1.0f / (1.0f + std::exp(-x));
        const float scaled = (1.0f / ((1.0f + std::exp(-x)) * 0x1p-64f)) * 0x1p-64f;
        const uint16_t rb = f32_to_bf16_rn(ref);
        const uint16_t sb = f32_to_bf16_rn(scaled);
        if (std::isnan(ref)) {
            if (!std::isnan(scaled)) {
                std::fprintf(stderr, "sigmoid NaN mismatch bits=0x%04x\n", bits);
                std::exit(1);
            }
        } else if (rb != sb) {
            std::fprintf(stderr, "sigmoid BF16 mismatch bits=0x%04x x=%g ref=0x%04x scaled=0x%04x\n",
                         bits, x, rb, sb);
            std::exit(1);
        }
    }
}

}  // namespace

int main() {
    check_e2m1_vperm();
    check_scaled_sigmoid_bf16();
    std::printf("gfx12_quick2_test: ok (256 E2M1 byte pairs + 65536 BF16 sigmoid inputs)\n");
    return 0;
}
