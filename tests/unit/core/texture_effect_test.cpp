// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/texture_effect.hpp"
#include "sl_test.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t{h} & 0x8000u) << 16u;
    const uint32_t exp = (uint32_t{h} >> 10u) & 0x1Fu;
    const uint32_t mant = uint32_t{h} & 0x3FFu;
    if (exp == 0u)
        return std::ldexp(static_cast<float>(mant), -24) * (sign ? -1.0f : 1.0f);
    if (exp == 31u)
        return 0.0f;
    return std::ldexp(static_cast<float>(mant | 0x400u), static_cast<int>(exp) - 25) * (sign ? -1.0f : 1.0f);
}

} // namespace

TEST_CASE("texture_effect dequantizes 4-bit ramp strictly inside quantization interval with exact zero lock") {
    constexpr uint32_t w = 32, h = 32;
    std::vector<uint8_t> rgba(size_t{w} * h * 4u, 0u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            // Leftmost 4 columns are black gutter (luma < 2/255); rest is a 4-bit quantized ramp (multiples of 17).
            const uint8_t q4 = x < 4u ? 0u : static_cast<uint8_t>(((x - 4u) * 15u) / (w - 5u));
            const uint8_t v = static_cast<uint8_t>(q4 * 17u);
            const size_t o = (size_t{y} * w + x) * 4u;
            rgba[o + 0] = v;
            rgba[o + 1] = v;
            rgba[o + 2] = v;
            rgba[o + 3] = x < 4u ? 0u : 255u;
        }
    }
    sonar::Vector<uint16_t> out_half;
    sonar::render::EffectTextureStats stats{};
    REQUIRE(sonar::render::reconstruct_effect_texture(SL_TEXTURE_RGBA8, w, h, 1, rgba.data(), out_half, stats));
    CHECK(stats.computed);
    CHECK_EQ(out_half.size(), size_t{w} * h * 4u);

    constexpr float half_step_4bit = 0.5f / 15.0f + 1.5e-3f; // 4-bit step + fp16 rounding epsilon
    float max_step_before = 0.0f;
    float max_step_after = 0.0f;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t o = (size_t{y} * w + x) * 4u;
            const float qr = static_cast<float>(rgba[o + 0]) / 255.0f;
            const float rr = half_to_float(out_half[o + 0]);
            const float ra = half_to_float(out_half[o + 3]);
            if (x < 4u) {
                // Exact G5 zero lock on black gutter.
                CHECK_EQ(rr, 0.0f);
                CHECK_EQ(ra, 0.0f);
            } else {
                CHECK(std::fabs(rr - qr) <= half_step_4bit);
            }
            if (y == h / 2 && x >= 6u && x + 2u < w) {
                const float prev_q = static_cast<float>(rgba[o - 4]) / 255.0f;
                const float prev_r = half_to_float(out_half[o - 4]);
                max_step_before = std::max(max_step_before, std::fabs(qr - prev_q));
                max_step_after = std::max(max_step_after, std::fabs(rr - prev_r));
            }
        }
    }
    // Constrained Jacobi smoothing strictly reduces banding staircase steps.
    CHECK(max_step_after < max_step_before);
}

TEST_CASE("texture_effect classifies soft glows as B-spline and crisp sprites as Catmull-Rom") {
    constexpr uint32_t w = 32, h = 32;
    std::vector<uint8_t> soft(size_t{w} * h * 4u, 0u);
    std::vector<uint8_t> crisp(size_t{w} * h * 4u, 0u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float dx = (static_cast<float>(x) - 15.5f) / 14.0f;
            const float dy = (static_cast<float>(y) - 15.5f) / 14.0f;
            const float r2 = dx * dx + dy * dy;
            const float g = std::exp(-r2 * 2.5f);
            const auto v = static_cast<uint8_t>(std::lround(g * 255.0f));
            const size_t o = (size_t{y} * w + x) * 4u;
            soft[o + 0] = v;
            soft[o + 1] = static_cast<uint8_t>(v / 2);
            soft[o + 2] = 0u;
            soft[o + 3] = 255u;

            // Sharp rune cross with binary edges.
            const bool on =
                (std::fabs(dx) < 0.14f && std::fabs(dy) < 0.7f) || (std::fabs(dy) < 0.14f && std::fabs(dx) < 0.7f);
            crisp[o + 0] = on ? 255u : 0u;
            crisp[o + 1] = on ? 255u : 0u;
            crisp[o + 2] = on ? 255u : 0u;
            crisp[o + 3] = on ? 255u : 0u;
        }
    }
    sonar::render::EffectTextureStats st_soft{}, st_crisp{};
    REQUIRE(sonar::render::compute_effect_texture_stats(SL_TEXTURE_RGBA8, w, h, soft.data(), st_soft));
    REQUIRE(sonar::render::compute_effect_texture_stats(SL_TEXTURE_RGBA8, w, h, crisp.data(), st_crisp));
    CHECK_EQ(st_soft.crisp, uint8_t{0});
    CHECK_EQ(st_crisp.crisp, uint8_t{1});
    CHECK(st_soft.mean_sat > 200u);
    CHECK(st_crisp.mean_sat < 10u);

    // Verify full mip chain generation size for 32x32 (6 mips: 32, 16, 8, 4, 2, 1).
    sonar::Vector<uint16_t> mips_out;
    sonar::render::EffectTextureStats st_m{};
    REQUIRE(sonar::render::reconstruct_effect_texture(SL_TEXTURE_RGBA8, w, h, 6, soft.data(), mips_out, st_m));
    CHECK_EQ(mips_out.size(), size_t{32 * 32 + 16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1} * 4u);
}

TEST_CASE("texture_effect stats stay bounded and accurate on high-resolution RGBA8 textures") {
    constexpr uint32_t w = 1024, h = 1024;
    std::vector<uint8_t> soft(size_t{w} * h * 4u, 0u);
    std::vector<uint8_t> crisp(size_t{w} * h * 4u, 0u);
    for (uint32_t y = 0; y < h; ++y) {
        const float dy = (static_cast<float>(y) - 511.5f) / 448.0f;
        for (uint32_t x = 0; x < w; ++x) {
            const float dx = (static_cast<float>(x) - 511.5f) / 448.0f;
            const float g = std::exp(-(dx * dx + dy * dy) * 2.5f);
            const auto v = static_cast<uint8_t>(g * 255.0f + 0.5f);
            const size_t o = (size_t{y} * w + x) * 4u;
            soft[o + 0] = v;
            soft[o + 1] = static_cast<uint8_t>(v / 2u);
            soft[o + 2] = 0u;
            soft[o + 3] = 255u;

            const bool on =
                (std::fabs(dx) < 0.14f && std::fabs(dy) < 0.7f) || (std::fabs(dy) < 0.14f && std::fabs(dx) < 0.7f);
            crisp[o + 0] = on ? 255u : 0u;
            crisp[o + 1] = on ? 255u : 0u;
            crisp[o + 2] = on ? 255u : 0u;
            crisp[o + 3] = on ? 255u : 0u;
        }
    }

    sonar::render::EffectTextureStats st_soft{}, st_crisp{};
    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE(sonar::render::compute_effect_texture_stats(SL_TEXTURE_RGBA8, w, h, soft.data(), st_soft));
    REQUIRE(sonar::render::compute_effect_texture_stats(SL_TEXTURE_RGBA8, w, h, crisp.data(), st_crisp));
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(st_soft.computed);
    CHECK(st_crisp.computed);
    CHECK_EQ(st_soft.crisp, uint8_t{0});
    CHECK_EQ(st_crisp.crisp, uint8_t{1});
    CHECK(st_soft.mean_sat > 200u);
    CHECK(st_crisp.mean_sat < 10u);
    // Downsampled 64x64 analysis takes well under 1 ms on a 1024x1024 RGBA8 texture (previously >20 ms for two).
    CHECK(elapsed_ms < 50);
}
