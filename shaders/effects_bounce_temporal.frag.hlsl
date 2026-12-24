// SPDX-License-Identifier: GPL-3.0-or-later
// Temporal reprojection and variance-clamped accumulation for map bounce lighting (RGB linear irradiance + packed w),
// drawn with fullscreen.vert into the top-left of a half-size rgba16_float texture after the bilateral blur. Mirrors
// effects_occlusion_temporal.frag.hlsl: reprojects each texel into the previous present's bounce history, clamps to
// the current frame's 3x3 same-surface per-channel neighborhood so moving lights/doors respond without ghosting, and
// blends with `keep` so SSGI and probe bounce stay completely stable without flickering.
#include "effects_plane.hlsli"
#include "fullscreen.hlsli"

cbuffer Temporal : register(b0, space3) {
    float4 reproject_x;
    float4 reproject_y;
    float4 reproject_w;
    float2 origin;
    float2 ratio;
    int2 low;
    int2 high;
    int2 half_high;
    int2 history_high;
    float w_unit;
    float history_unit;
    float keep;
    float pad;
};

Texture2D<float4> bounce_texture : register(t0, space2);
SamplerState bounce_sampler : register(s0, space2);
Texture2D<float4> kept_texture : register(t1, space2);
SamplerState kept_sampler : register(s1, space2);

float4 main(FullscreenVertex v) : SV_Target0 {
    const int2 q = int2(v.position.xy);
    const float4 c = bounce_texture.Load(int3(q, 0));
    if (c.a <= 0.0 || !(keep > 0.0))
        return c;
    const float2 pixel = clamp(origin + (float2(q) + 0.5) * ratio, float2(low) + 0.5, float2(high) + 0.5);
    const float4 e = float4(pixel, 1.0, w_unit / c.a);
    const float then = dot(reproject_w, e);
    if (!(then > 0.0))
        return c;
    const float2 t = float2(dot(reproject_x, e), dot(reproject_y, e)) / then;
    const float expected = c.a / w_unit * then * history_unit;
    const float2 floor_t = floor(t);
    const int2 first = int2(floor_t);
    const float2 f = t - floor_t;
    float3 sum = float3(0.0, 0.0, 0.0);
    float total = 0.0;
    float4 r = float4(0.0, 0.0, 0.0, 0.0);
    float3 b[4];
    bool apart = false;
    [unroll] for (int i = 0; i < 4; ++i) {
        const int2 o = int2(i & 1, i >> 1);
        const int2 k = first + o;
        float4 s = float4(0.0, 0.0, 0.0, 0.0);
        if (all(k >= int2(0, 0)) && all(k <= history_high)) {
            s = kept_texture.Load(int3(k, 0));
            const float bilinear = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y);
            const float weight =
                s.a > 0.0 ? bilinear * (1.0 - smoothstep(0.05, 0.1, abs(s.a - expected) / expected)) : 0.0;
            sum += s.rgb * weight;
            total += weight;
        }
        r[i] = s.a > 0.0 ? 1.0 / s.a : 0.0;
        b[i] = s.rgb;
        apart = apart || abs(s.a - expected) > 0.05 * expected;
    }
    if (apart && all(first >= int2(1, 1)) && all(first + int2(1, 1) <= history_high)) {
        const float before_x = kept_texture.Load(int3(first + int2(-1, 0), 0)).a;
        const float before_y = kept_texture.Load(int3(first + int2(0, -1), 0)).a;
        if (on_plane(r, before_x > 0.0 ? 1.0 / before_x : 0.0, before_y > 0.0 ? 1.0 / before_y : 0.0, f,
                     1.0 / expected)) {
            sum = lerp(lerp(b[0], b[1], f.x), lerp(b[2], b[3], f.x), f.y);
            total = 1.0;
        }
    }
    if (total < 0.01)
        return c;
    float3 least = c.rgb, most = c.rgb;
    float3 m1 = c.rgb, m2 = c.rgb * c.rgb;
    float count = 1.0;
    [unroll] for (int j = 0; j < 4; ++j) {
        const int2 d = int2(j % 3 - 1, j / 3 - 1);
        const float4 s = bounce_texture.Load(int3(clamp(q + d, int2(0, 0), half_high), 0));
        const float4 u = bounce_texture.Load(int3(clamp(q - d, int2(0, 0), half_high), 0));
        const bool even = s.a > 0.0 && u.a > 0.0 && runs_evenly(1.0 / s.a, 1.0 / c.a, 1.0 / u.a);
        if (s.a > 0.0 && (even || abs(s.a - c.a) <= 0.1 * c.a)) {
            least = min(least, s.rgb);
            most = max(most, s.rgb);
            m1 += s.rgb;
            m2 += s.rgb * s.rgb;
            count += 1.0;
        }
        if (u.a > 0.0 && (even || abs(u.a - c.a) <= 0.1 * c.a)) {
            least = min(least, u.rgb);
            most = max(most, u.rgb);
            m1 += u.rgb;
            m2 += u.rgb * u.rgb;
            count += 1.0;
        }
    }
    // Padded variance-guided AABB clamping (Salvi 2016 + motion-gated low-frequency margin): on smooth broad walls the
    // 3x3 neighborhood sigma is near zero, so padding proportional to camera reprojection speed keeps temporal history
    // from collapsing during horizontal camera motion while clamping strictly within [least, most] when stationary so
    // live lighting and scene changes converge immediately without trapped DC bias.
    const float inv_n = 1.0 / count;
    const float3 mean = m1 * inv_n;
    const float3 sigma = sqrt(max(m2 * inv_n - mean * mean, 0.0));
    const float motion = saturate((length(t - float2(q)) - 0.05) * 0.5);
    const float3 base_lo = max(least, mean - 2.0 * sigma);
    const float3 base_hi = min(most, mean + 2.0 * sigma);
    const float3 margin = max(2.5 * sigma, 0.035 * mean + 0.012);
    const float3 move_lo = max(min(least, mean - margin), 0.0);
    const float3 move_hi = max(most, mean + margin);
    const float3 v_lo = lerp(base_lo, move_lo, motion);
    const float3 v_hi = lerp(base_hi, move_hi, motion);
    const float3 kept = clamp(sum / total, v_lo, v_hi);
    return float4(lerp(c.rgb, kept, keep * saturate(2.0 * total)), c.a);
}
