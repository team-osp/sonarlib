// SPDX-License-Identifier: GPL-3.0-or-later
// Fused temporal reprojection and 3x3 same-surface clamping for both ambient occlusion (SV_Target0, rg16f) and map
// bounce lighting (SV_Target1, rgba16f): shares camera reprojection, 4-tap bilateral history weights, on_plane test,
// and 3x3 runs_evenly neighborhood classification in one pass.
// Fragment uniform buffer 0 holds Temporal (effect_chain.cpp, TemporalUniforms; keep = occlusion keep, keep_bounce =
// bounce keep); textures: 0 blurred occlusion, 1 kept occlusion, 2 blurred bounce, 3 kept bounce.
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
    float keep;        // occlusion history share; 0: none
    float keep_bounce; // bounce history share; 0: none
};

Texture2D<float4> occlusion_texture : register(t0, space2);
SamplerState occlusion_sampler : register(s0, space2);
Texture2D<float4> occlusion_kept : register(t1, space2);
SamplerState occlusion_kept_sampler : register(s1, space2);
Texture2D<float4> bounce_texture : register(t2, space2);
SamplerState bounce_sampler : register(s2, space2);
Texture2D<float4> bounce_kept : register(t3, space2);
SamplerState bounce_kept_sampler : register(s3, space2);

struct TemporalOut {
    float4 occlusion : SV_Target0;
    float4 bounce : SV_Target1;
};

TemporalOut main(FullscreenVertex v) {
    TemporalOut o;
    const int2 q = int2(v.position.xy);
    const float2 co = occlusion_texture.Load(int3(q, 0)).rg;
    const float4 cb = bounce_texture.Load(int3(q, 0));
    if (co.y <= 0.0 || !(keep > 0.0 || keep_bounce > 0.0)) {
        o.occlusion = float4(co, 0.0, 0.0);
        o.bounce = cb;
        return o;
    }
    const float2 pixel = clamp(origin + (float2(q) + 0.5) * ratio, float2(low) + 0.5, float2(high) + 0.5);
    const float4 e = float4(pixel, 1.0, w_unit / co.y);
    const float then = dot(reproject_w, e);
    if (!(then > 0.0)) {
        o.occlusion = float4(co, 0.0, 0.0);
        o.bounce = cb;
        return o;
    }
    const float2 t = float2(dot(reproject_x, e), dot(reproject_y, e)) / then;
    const float expected = co.y / w_unit * then * history_unit;
    const float2 floor_t = floor(t);
    const int2 first = int2(floor_t);
    const float2 f = t - floor_t;
    float ao_sum = 0.0, total = 0.0;
    float3 b_sum = float3(0.0, 0.0, 0.0);
    float4 r = float4(0.0, 0.0, 0.0, 0.0), a = float4(0.0, 0.0, 0.0, 0.0);
    float3 b[4];
    bool apart = false;
    [unroll] for (int i = 0; i < 4; ++i) {
        const int2 off = int2(i & 1, i >> 1);
        const int2 k = first + off;
        float2 so = float2(0.0, 0.0);
        float3 sb = float3(0.0, 0.0, 0.0);
        if (all(k >= int2(0, 0)) && all(k <= history_high)) {
            so = occlusion_kept.Load(int3(k, 0)).rg;
            sb = bounce_kept.Load(int3(k, 0)).rgb;
            const float bilinear = (off.x != 0 ? f.x : 1.0 - f.x) * (off.y != 0 ? f.y : 1.0 - f.y);
            const float weight =
                so.y > 0.0 ? bilinear * (1.0 - smoothstep(0.05, 0.1, abs(so.y - expected) / expected)) : 0.0;
            ao_sum += so.x * weight;
            b_sum += sb * weight;
            total += weight;
        }
        r[i] = so.y > 0.0 ? 1.0 / so.y : 0.0;
        a[i] = so.x;
        b[i] = sb;
        apart = apart || abs(so.y - expected) > 0.05 * expected;
    }
    if (apart && all(first >= int2(1, 1)) && all(first + int2(1, 1) <= history_high)) {
        const float before_x = occlusion_kept.Load(int3(first + int2(-1, 0), 0)).g;
        const float before_y = occlusion_kept.Load(int3(first + int2(0, -1), 0)).g;
        if (on_plane(r, before_x > 0.0 ? 1.0 / before_x : 0.0, before_y > 0.0 ? 1.0 / before_y : 0.0, f,
                     1.0 / expected)) {
            ao_sum = lerp(lerp(a.x, a.y, f.x), lerp(a.z, a.w, f.x), f.y);
            b_sum = lerp(lerp(b[0], b[1], f.x), lerp(b[2], b[3], f.x), f.y);
            total = 1.0;
        }
    }
    if (total < 0.01) {
        o.occlusion = float4(co, 0.0, 0.0);
        o.bounce = cb;
        return o;
    }
    float ao_least = co.x, ao_most = co.x;
    float3 b_least = cb.rgb, b_most = cb.rgb;
    float3 b_m1 = cb.rgb, b_m2 = cb.rgb * cb.rgb;
    float b_count = 1.0;
    const float inv_cy = 1.0 / co.y;
    [unroll] for (int j = 0; j < 4; ++j) {
        const int2 d = int2(j % 3 - 1, j / 3 - 1);
        const int2 qp = clamp(q + d, int2(0, 0), half_high);
        const int2 qm = clamp(q - d, int2(0, 0), half_high);
        const float2 so = occlusion_texture.Load(int3(qp, 0)).rg;
        const float2 to = occlusion_texture.Load(int3(qm, 0)).rg;
        const bool even = so.y > 0.0 && to.y > 0.0 && runs_evenly(1.0 / so.y, inv_cy, 1.0 / to.y);
        if (so.y > 0.0 && (even || abs(so.y - co.y) <= 0.1 * co.y)) {
            ao_least = min(ao_least, so.x);
            ao_most = max(ao_most, so.x);
            const float3 sb = bounce_texture.Load(int3(qp, 0)).rgb;
            b_least = min(b_least, sb);
            b_most = max(b_most, sb);
            b_m1 += sb;
            b_m2 += sb * sb;
            b_count += 1.0;
        }
        if (to.y > 0.0 && (even || abs(to.y - co.y) <= 0.1 * co.y)) {
            ao_least = min(ao_least, to.x);
            ao_most = max(ao_most, to.x);
            const float3 tb = bounce_texture.Load(int3(qm, 0)).rgb;
            b_least = min(b_least, tb);
            b_most = max(b_most, tb);
            b_m1 += tb;
            b_m2 += tb * tb;
            b_count += 1.0;
        }
    }
    const float inv_total = 1.0 / total;
    const float kept_ao = clamp(ao_sum * inv_total, ao_least, ao_most);
    const float b_inv_n = 1.0 / b_count;
    const float3 b_mean = b_m1 * b_inv_n;
    const float3 b_sigma = sqrt(max(b_m2 * b_inv_n - b_mean * b_mean, 0.0));
    const float b_motion = saturate((length(t - float2(q)) - 0.05) * 0.5);
    const float3 b_base_lo = max(b_least, b_mean - 2.0 * b_sigma);
    const float3 b_base_hi = min(b_most, b_mean + 2.0 * b_sigma);
    const float3 b_margin = max(2.5 * b_sigma, 0.035 * b_mean + 0.012);
    const float3 b_move_lo = max(min(b_least, b_mean - b_margin), 0.0);
    const float3 b_move_hi = max(b_most, b_mean + b_margin);
    const float3 b_lo = lerp(b_base_lo, b_move_lo, b_motion);
    const float3 b_hi = lerp(b_base_hi, b_move_hi, b_motion);
    const float3 kept_b = clamp(b_sum * inv_total, b_lo, b_hi);
    const float share = saturate(2.0 * total);
    o.occlusion = float4(lerp(co.x, kept_ao, keep * share), co.y, 0.0, 0.0);
    o.bounce = float4(lerp(cb.rgb, kept_b, keep_bounce * share), cb.a);
    return o;
}
