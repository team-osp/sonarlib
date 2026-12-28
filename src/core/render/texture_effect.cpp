// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/texture_effect.hpp"

#include "render/texture_convert.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace sonar::render {
namespace {

constexpr uint32_t dequant_iterations = 6;
constexpr uint8_t crisp_edge_threshold = 89; // ~0.35 in [0, 1]

float luma_of(float r, float g, float b) { return 0.2126f * r + 0.7152f * g + 0.0722f * b; }

// Decodes level 0 of any supported format into RGBA8 (applying R8->RRRR and RG8->RRRG swizzles so RGBA16F uploads use
// identity swizzle) and reports the base per-channel quantization step from the storage format.
bool decode_level0_rgba8(sl_texture_format format, uint32_t width, uint32_t height, const void* level0,
                         Vector<uint8_t>& rgba, float (&step)[4]) {
    if (!level0 || width == 0 || height == 0)
        return false;
    const size_t count = size_t{width} * height;
    if (!rgba.resize(count * 4))
        return false;
    const auto* in = static_cast<const uint8_t*>(level0);
    constexpr float s8 = 1.0f / 255.0f;
    constexpr float s6 = 1.0f / 63.0f;
    constexpr float s5 = 1.0f / 31.0f;
    constexpr float s4 = 1.0f / 15.0f;
    switch (format) {
    case SL_TEXTURE_RGBA8:
        std::memcpy(rgba.data(), in, count * 4);
        step[0] = step[1] = step[2] = step[3] = s8;
        return true;
    case SL_TEXTURE_R8:
        for (size_t i = 0; i < count; ++i) {
            const uint8_t v = in[i];
            rgba[i * 4 + 0] = v;
            rgba[i * 4 + 1] = v;
            rgba[i * 4 + 2] = v;
            rgba[i * 4 + 3] = v;
        }
        step[0] = step[1] = step[2] = step[3] = s8;
        return true;
    case SL_TEXTURE_RG8:
        for (size_t i = 0; i < count; ++i) {
            const uint8_t v = in[i * 2 + 0];
            const uint8_t a = in[i * 2 + 1];
            rgba[i * 4 + 0] = v;
            rgba[i * 4 + 1] = v;
            rgba[i * 4 + 2] = v;
            rgba[i * 4 + 3] = a;
        }
        step[0] = step[1] = step[2] = step[3] = s8;
        return true;
    case SL_TEXTURE_RGB565:
        rgb565_to_rgba8(in, width, height, rgba.data());
        step[0] = s5;
        step[1] = s6;
        step[2] = s5;
        step[3] = 0.0f;
        return true;
    case SL_TEXTURE_RGBA4444:
        rgba4444_to_rgba8(in, width, height, rgba.data());
        step[0] = step[1] = step[2] = step[3] = s4;
        return true;
    case SL_TEXTURE_RGB5A1:
        rgb5a1_to_rgba8(in, width, height, rgba.data());
        step[0] = step[1] = step[2] = s5;
        step[3] = 0.0f; // 1-bit alpha kept exact
        return true;
    case SL_TEXTURE_BC1:
        bc1_to_rgba8(in, width, height, rgba.data());
        step[0] = s5;
        step[1] = s6;
        step[2] = s5;
        step[3] = 0.0f;
        return true;
    case SL_TEXTURE_BC2:
        bc2_to_rgba8(in, width, height, rgba.data());
        step[0] = s5;
        step[1] = s6;
        step[2] = s5;
        step[3] = s4;
        return true;
    case SL_TEXTURE_BC3:
        bc3_to_rgba8(in, width, height, rgba.data());
        step[0] = s5;
        step[1] = s6;
        step[2] = s5;
        step[3] = s8;
        return true;
    case SL_TEXTURE_BC7: return false;
    }
    return false;
}

// Detects true quantization step for channels unpacked from 1/4/5/6-bit console formats into RGBA8/R8/RG8.
void refine_quantization_steps(const uint8_t* rgba, size_t count, float (&step)[4]) {
    constexpr float s6 = 1.0f / 63.0f;
    constexpr float s5 = 1.0f / 31.0f;
    constexpr float s4 = 1.0f / 15.0f;
    constexpr float s3 = 1.0f / 7.0f;
    for (uint32_t c = 0; c < 4; ++c) {
        if (step[c] == 0.0f)
            continue;
        bool is_1bit = true;
        bool is_3bit = true;
        bool is_4bit = true;
        bool is_5bit = true;
        bool is_6bit = true;
        for (size_t i = 0; i < count; ++i) {
            const uint32_t v = rgba[i * 4 + c];
            if (is_1bit && v != 0u && v != 255u)
                is_1bit = false;
            if (is_3bit) {
                const uint32_t q3 = (v * 7u + 127u) / 255u;
                const uint32_t e3 = (q3 << 5) | (q3 << 2) | (q3 >> 1);
                if (v != e3)
                    is_3bit = false;
            }
            if (is_4bit && v != (v >> 4) * 17u)
                is_4bit = false;
            if (is_5bit) {
                const uint32_t q5 = v >> 3;
                if (v != ((q5 << 3) | (q5 >> 2)))
                    is_5bit = false;
            }
            if (is_6bit) {
                const uint32_t q6 = v >> 2;
                if (v != ((q6 << 2) | (q6 >> 4)))
                    is_6bit = false;
            }
            if (!is_1bit && !is_3bit && !is_4bit && !is_5bit && !is_6bit)
                break;
        }
        if (is_1bit)
            step[c] = 0.0f; // binary channel: keep exact
        else if (is_3bit)
            step[c] = std::max(step[c], s3);
        else if (is_4bit)
            step[c] = std::max(step[c], s4);
        else if (is_5bit)
            step[c] = std::max(step[c], s5);
        else if (is_6bit)
            step[c] = std::max(step[c], s6);
    }
}

uint8_t histogram_percentile(const uint32_t (&hist)[256], uint32_t total, uint32_t num, uint32_t den) {
    if (total == 0)
        return 0;
    const uint64_t target = (uint64_t{total} * num + den - 1u) / den;
    uint64_t acc = 0;
    for (uint32_t i = 0; i < 256; ++i) {
        acc += hist[i];
        if (acc >= target)
            return static_cast<uint8_t>(i);
    }
    return 255;
}

constexpr uint32_t max_stat_side = 64;

void compute_stats_from_rgba8(const uint8_t* rgba, uint32_t width, uint32_t height, EffectTextureStats& out) {
    out = {};
    if (!rgba || width == 0 || height == 0)
        return;

    const uint32_t step_x = width > max_stat_side ? (width + max_stat_side - 1u) / max_stat_side : 1u;
    const uint32_t step_y = height > max_stat_side ? (height + max_stat_side - 1u) / max_stat_side : 1u;
    const uint32_t sample_w = (width + step_x - 1u) / step_x;
    const uint32_t sample_h = (height + step_y - 1u) / step_y;
    const size_t sample_count = size_t{sample_w} * sample_h;

    uint32_t luma_hist[256] = {};
    uint32_t luma_nonblack = 0;
    uint32_t alpha_count = 0;
    uint32_t dark_alpha_count = 0;
    double sat_num = 0.0;
    double sat_den = 0.0;

    uint32_t grad_hist[256] = {};
    uint32_t grad_samples = 0;
    constexpr float inv255 = 1.0f / 255.0f;

    for (uint32_t y = 0; y < height; y += step_y) {
        const uint32_t yn = std::min(y + step_y, height - 1u);
        for (uint32_t x = 0; x < width; x += step_x) {
            const uint32_t xn = std::min(x + step_x, width - 1u);
            const size_t i0 = size_t{y} * width + x;
            const size_t ix = size_t{y} * width + xn;
            const size_t iy = size_t{yn} * width + x;

            const float r = rgba[i0 * 4 + 0] * inv255;
            const float g = rgba[i0 * 4 + 1] * inv255;
            const float b = rgba[i0 * 4 + 2] * inv255;
            const uint8_t a8 = rgba[i0 * 4 + 3];
            const float y0 = luma_of(r, g, b);
            const uint32_t y8 = static_cast<uint32_t>(std::clamp(y0 * 255.0f + 0.5f, 0.0f, 255.0f));
            if (a8 > 4u) {
                ++alpha_count;
                if (y8 < 8u)
                    ++dark_alpha_count;
            }
            if (y8 >= 2u) {
                ++luma_hist[y8];
                ++luma_nonblack;
                const float hi = std::max({r, g, b});
                const float lo = std::min({r, g, b});
                const float sat = hi > 1e-4f ? (hi - lo) / hi : 0.0f;
                // Weight saturation by luminance * alpha so dark borders do not skew sprite chromaticity.
                const double w = double{y0} * (a8 > 0u ? (static_cast<double>(a8) * inv255) : 1.0);
                sat_num += double{sat} * w;
                sat_den += w;
            }

            const float yx = luma_of(rgba[ix * 4 + 0], rgba[ix * 4 + 1], rgba[ix * 4 + 2]) * inv255;
            const float yy = luma_of(rgba[iy * 4 + 0], rgba[iy * 4 + 1], rgba[iy * 4 + 2]) * inv255;
            const float a0 = a8 * inv255;
            const float ax = rgba[ix * 4 + 3] * inv255;
            const float ay = rgba[iy * 4 + 3] * inv255;
            const float peak_local = std::max({y0, yx, yy, a0, ax, ay});
            if (peak_local < 4.0f * inv255)
                continue;
            const float dyx = yx - y0;
            const float dyy = yy - y0;
            const float dax = ax - a0;
            const float day = ay - a0;
            const float gy = std::sqrt(dyx * dyx + dyy * dyy);
            const float ga = std::sqrt(dax * dax + day * day);
            const float gmag = std::clamp(std::max(gy, ga), 0.0f, 1.0f);
            const uint32_t g8 = static_cast<uint32_t>(std::clamp(gmag * 255.0f + 0.5f, 0.0f, 255.0f));
            ++grad_hist[g8];
            ++grad_samples;
        }
    }

    const auto to_u8 = [](double v) { return static_cast<uint8_t>(std::clamp(std::lround(v * 255.0), 0l, 255l)); };
    out.peak_luma = histogram_percentile(luma_hist, luma_nonblack, 98, 100);
    out.mean_sat = sat_den > 1e-6 ? to_u8(sat_num / sat_den) : 0u;
    out.alpha_cov = to_u8(static_cast<double>(alpha_count) / static_cast<double>(sample_count));
    out.dark_alpha = to_u8(static_cast<double>(dark_alpha_count) / static_cast<double>(sample_count));
    out.edge_sharp = histogram_percentile(grad_hist, grad_samples, 95, 100);
    out.crisp = out.edge_sharp >= crisp_edge_threshold ? 1u : 0u;
    out.computed = true;
}

} // namespace

uint16_t float_to_half(float v) {
    if (!(v > 0.0f))
        return 0u;
    if (v >= 65504.0f)
        return 0x7BFFu;
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x7FFFFFu;
    if (exp < 103u)
        return 0u; // flush tiny subnormals to 0
    if (exp < 113u) {
        // Subnormal half-float
        const uint32_t shift = 113u - exp;
        const uint32_t mant = (0x800000u | frac) >> (shift + 13u);
        return static_cast<uint16_t>(mant);
    }
    const uint32_t hexp = exp - 112u;
    const uint32_t round_bit = (frac >> 12) & 1u;
    const uint32_t sticky = (frac & 0xFFFu) != 0u ? 1u : 0u;
    uint32_t hmant = (frac >> 13);
    if (round_bit && (sticky || (hmant & 1u)))
        ++hmant;
    return static_cast<uint16_t>((hexp << 10) + hmant);
}

bool compute_effect_texture_stats(sl_texture_format format, uint32_t width, uint32_t height, const void* level0,
                                  EffectTextureStats& out) {
    out = {};
    if (!level0 || width == 0 || height == 0)
        return false;
    if (format == SL_TEXTURE_RGBA8) {
        compute_stats_from_rgba8(static_cast<const uint8_t*>(level0), width, height, out);
        return true;
    }
    Vector<uint8_t> rgba;
    float step[4] = {};
    if (!decode_level0_rgba8(format, width, height, level0, rgba, step))
        return false;
    compute_stats_from_rgba8(rgba.data(), width, height, out);
    return true;
}

bool reconstruct_effect_texture(sl_texture_format format, uint32_t width, uint32_t height, uint32_t mip_count,
                                const void* level0, Vector<uint16_t>& out_half, EffectTextureStats& out_stats) {
    out_half.clear();
    out_stats = {};
    Vector<uint8_t> rgba;
    float step[4] = {};
    if (!decode_level0_rgba8(format, width, height, level0, rgba, step))
        return false;
    const size_t count = size_t{width} * height;
    compute_stats_from_rgba8(rgba.data(), width, height, out_stats);
    refine_quantization_steps(rgba.data(), count, step);

    Vector<float> cur, nxt, lo_bound, hi_bound;
    if (!cur.resize(count * 4) || !nxt.resize(count * 4) || !lo_bound.resize(count * 4) || !hi_bound.resize(count * 4))
        return false;

    for (size_t i = 0; i < count; ++i) {
        const float r = rgba[i * 4 + 0] * (1.0f / 255.0f);
        const float g = rgba[i * 4 + 1] * (1.0f / 255.0f);
        const float b = rgba[i * 4 + 2] * (1.0f / 255.0f);
        const float a = rgba[i * 4 + 3] * (1.0f / 255.0f);
        const bool black_rgb = luma_of(r, g, b) < 2.0f / 255.0f;
        const float vals[4] = {black_rgb ? 0.0f : r, black_rgb ? 0.0f : g, black_rgb ? 0.0f : b, a};
        for (uint32_t c = 0; c < 4; ++c) {
            cur[i * 4 + c] = vals[c];
            // Exact black (luma < 2/255) and exact zero alpha stay locked at 0 so smoothing never creates quad boxes.
            const bool lock_zero = (c < 3 && black_rgb) || vals[c] == 0.0f;
            const float half_step = lock_zero ? 0.0f : 0.5f * step[c];
            lo_bound[i * 4 + c] = std::max(0.0f, vals[c] - half_step);
            hi_bound[i * 4 + c] = std::min(1.0f, vals[c] + half_step);
        }
    }

    const bool any_smooth = step[0] > 0.0f || step[1] > 0.0f || step[2] > 0.0f || step[3] > 0.0f;
    if (any_smooth && (width > 1 || height > 1)) {
        for (uint32_t iter = 0; iter < dequant_iterations; ++iter) {
            for (uint32_t y = 0; y < height; ++y) {
                const uint32_t ym = y > 0 ? y - 1u : 0u;
                const uint32_t yp = y + 1u < height ? y + 1u : height - 1u;
                for (uint32_t x = 0; x < width; ++x) {
                    const uint32_t xm = x > 0 ? x - 1u : 0u;
                    const uint32_t xp = x + 1u < width ? x + 1u : width - 1u;
                    const size_t ic = (size_t{y} * width + x) * 4;
                    const size_t il = (size_t{y} * width + xm) * 4;
                    const size_t ir = (size_t{y} * width + xp) * 4;
                    const size_t iu = (size_t{ym} * width + x) * 4;
                    const size_t id = (size_t{yp} * width + x) * 4;
                    for (uint32_t c = 0; c < 4; ++c) {
                        const float smoothed =
                            0.5f * cur[ic + c] + 0.125f * (cur[il + c] + cur[ir + c] + cur[iu + c] + cur[id + c]);
                        nxt[ic + c] = std::clamp(smoothed, lo_bound[ic + c], hi_bound[ic + c]);
                    }
                }
            }
            std::swap(cur, nxt);
        }
    }

    const uint32_t levels = std::max(mip_count, uint32_t{1});
    size_t total_texels = 0;
    {
        uint32_t mw = width, mh = height;
        for (uint32_t lv = 0; lv < levels; ++lv) {
            total_texels += size_t{mw} * mh;
            mw = std::max(mw >> 1, uint32_t{1});
            mh = std::max(mh >> 1, uint32_t{1});
        }
    }
    if (!out_half.resize(total_texels * 4))
        return false;

    size_t out_offset = 0;
    uint32_t mw = width, mh = height;
    for (uint32_t lv = 0; lv < levels; ++lv) {
        const size_t level_texels = size_t{mw} * mh;
        for (size_t i = 0; i < level_texels * 4; ++i)
            out_half[out_offset + i] = float_to_half(cur[i]);
        out_offset += level_texels * 4;
        if (lv + 1u >= levels)
            break;
        const uint32_t nw = std::max(mw >> 1, uint32_t{1});
        const uint32_t nh = std::max(mh >> 1, uint32_t{1});
        if (!nxt.resize(size_t{nw} * nh * 4))
            return false;
        for (uint32_t y = 0; y < nh; ++y) {
            const uint32_t sy0 = std::min(y * 2u, mh - 1u);
            const uint32_t sy1 = std::min(y * 2u + 1u, mh - 1u);
            for (uint32_t x = 0; x < nw; ++x) {
                const uint32_t sx0 = std::min(x * 2u, mw - 1u);
                const uint32_t sx1 = std::min(x * 2u + 1u, mw - 1u);
                const size_t i00 = (size_t{sy0} * mw + sx0) * 4;
                const size_t i10 = (size_t{sy0} * mw + sx1) * 4;
                const size_t i01 = (size_t{sy1} * mw + sx0) * 4;
                const size_t i11 = (size_t{sy1} * mw + sx1) * 4;
                const size_t dst = (size_t{y} * nw + x) * 4;
                for (uint32_t c = 0; c < 4; ++c)
                    nxt[dst + c] = 0.25f * (cur[i00 + c] + cur[i10 + c] + cur[i01 + c] + cur[i11 + c]);
            }
        }
        std::swap(cur, nxt);
        mw = nw;
        mh = nh;
    }
    return true;
}

} // namespace sonar::render
