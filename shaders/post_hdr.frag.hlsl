// SPDX-License-Identifier: GPL-3.0-or-later
// Final HDR display output pass (sonar.video.hdr): decodes the post-processed SDR sRGB image to linear Rec.709,
// applies smooth, hue-preserving inverse tone expansion to bright highlights and chromatic emissives while keeping
// midtones and 2D HUD at comfortable paper white, and encodes to either scRGB extended linear (mode 1) or
// HDR10 BT.2020 ST.2084 PQ (mode 2).
#include "fullscreen.hlsli"

cbuffer Hdr : register(b0, space3) {
    uint mode;          // 1: extended linear scRGB (1.0 = 80 nits), 2: HDR10 BT.2020 PQ
    float paper_white;  // game paper white in nits (user slider when HDR is on)
    float peak_nits;    // game highlight ceiling in nits (user slider when HDR is on)
    float overlay_mode; // 0: game HDR expansion, 1: premultiplied SDR UI/HUD pass-through
    float2 source_size; // input image width, height
    float contrast;     // HDR contrast curve strength [0..1] (game only)
    float saturation;   // HDR vibrancy / gamut boost [0..1] (game only)
};

Texture2D<float4> source_texture : register(t0, space2);
SamplerState source_sampler : register(s0, space2);

float3 srgb_to_linear(float3 c) {
    const float3 x = saturate(c);
    const float3 lo = x / 12.92;
    const float3 hi = pow((x + 0.055) / 1.055, 2.4);
    return float3(x.r <= 0.04045 ? lo.r : hi.r, x.g <= 0.04045 ? lo.g : hi.g, x.b <= 0.04045 ? lo.b : hi.b);
}

// ITU-R BT.709 linear -> BT.2020 linear matrix.
float3 rec709_to_rec2020(float3 c) {
    return float3(0.6274040 * c.r + 0.3292820 * c.g + 0.0433136 * c.b,
                  0.0690970 * c.r + 0.9195400 * c.g + 0.0113612 * c.b,
                  0.0163916 * c.r + 0.0880132 * c.g + 0.8955950 * c.b);
}

// SMPTE ST.2084 PQ inverse EOTF (linear nits normalized to 10000 nits -> [0, 1] PQ code value).
float3 linear_to_pq(float3 y) {
    const float m1 = 2610.0 / 16384.0;
    const float m2 = 2523.0 / 4096.0 * 128.0;
    const float c1 = 3424.0 / 4096.0;
    const float c2 = 2413.0 / 4096.0 * 32.0;
    const float c3 = 2392.0 / 4096.0 * 32.0;
    const float3 ym = pow(clamp(y, 0.0, 1.0), m1);
    return pow((c1 + c2 * ym) / (1.0 + c3 * ym), m2);
}

float4 main(FullscreenVertex v) : SV_Target0 {
    const float4 sample_rgba = source_texture.SampleLevel(source_sampler, v.uv, 0.0);
    if (overlay_mode > 0.5) {
        // Keep 2D game HUD and Sonarlib F11 UI strictly in SDR at the display's exact SDR white level with zero HDR
        // contrast, saturation, or highlight expansion.
        const float a = saturate(sample_rgba.a);
        const float3 straight = a > 1.0e-5 ? saturate(sample_rgba.rgb / a) : float3(0.0, 0.0, 0.0);
        // Attenuate the linear HDR game image using inverse-gamma coverage so semi-transparent UI panels match their
        // SDR opacity instead of letting bright HDR highlights/logos blow straight through the menu background.
        const float a_blend = 1.0 - pow(max(1.0 - a, 0.0), 2.2);
        const float3 lin_ui = srgb_to_linear(straight) * a;
        if (mode == 2u) {
            const float3 bt2020 = max(rec709_to_rec2020(srgb_to_linear(straight)), 0.0) * (paper_white / 10000.0);
            return float4(linear_to_pq(bt2020) * a, a_blend);
        }
        return float4(lin_ui * (paper_white / 80.0), a_blend);
    }

    float3 lin = srgb_to_linear(sample_rgba.rgb);

    // 1. Detail-preserving dynamic-range contrast: keep deep shadows (forest leaves, bark, dark stone) crisp and
    //    readable by applying only a gentle power curve around midtones instead of crushing linear darks.
    const float c_amt = saturate(contrast);
    const float luma_in = dot(lin, float3(0.2126, 0.7152, 0.0722));
    const float shadow_protect = smoothstep(0.02, 0.25, luma_in);
    const float gamma = lerp(1.0, 1.15, c_amt * shadow_protect);
    lin = pow(max(lin, 0.0), gamma);

    // 2. Hue-preserving vibrancy / wide-gamut push, softened in deep shadows so dark foliage stays clean instead of
    //    turning muddy.
    const float luma0 = dot(lin, float3(0.2126, 0.7152, 0.0722));
    const float sat_gain = 1.0 + 0.28 * saturate(saturation) * lerp(0.35, 1.0, smoothstep(0.03, 0.28, luma0));
    lin = max(lerp(float3(luma0, luma0, luma0), lin, sat_gain), 0.0);

    // 3. Hue-preserving inverse tone expansion into the user's [paper_white, peak_nits] headroom.
    const float luma = dot(lin, float3(0.2126, 0.7152, 0.0722));
    const float peak = max(lin.r, max(lin.g, lin.b));
    const float lo = min(lin.r, min(lin.g, lin.b));
    const float chroma = peak > 1.0e-4 ? (peak - lo) / peak : 0.0;
    const float drive = lerp(luma, peak, 0.55 * chroma);
    const float t = smoothstep(0.42, 1.0, drive);
    const float max_ratio = max(peak_nits / max(paper_white, 1.0), 1.0);
    const float boost = 1.0 + (max_ratio - 1.0) * t * (0.65 + 0.35 * chroma);
    const float3 hdr_lin = lin * boost;

    if (mode == 2u) {
        const float3 bt2020 = max(rec709_to_rec2020(hdr_lin), 0.0) * (paper_white / 10000.0);
        return float4(linear_to_pq(bt2020), 1.0);
    }
    // scRGB extended linear: 1.0 = 80 nits.
    return float4(hdr_lin * (paper_white / 80.0), 1.0);
}
