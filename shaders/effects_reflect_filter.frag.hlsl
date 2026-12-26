// SPDX-License-Identifier: GPL-3.0-or-later
// Separable roughness-adaptive joint depth + normal bilateral filter for half-res reflections (ray-traced and
// screen-space): smooths rough surfaces cleanly while preserving mirror-sharp water/glass (roughness < 0.08) and
// stopping strictly at depth, normal, and roughness discontinuities so bright counters and signs never bleed across
// perpendicular walls or pillars before mip generation.
// Fragment uniform buffer 0 holds ReflectFilter; textures: 0 source reflection (rgba16f), 1 surface eye positions,
// 2 surface eye normals + roughness.
#include "fullscreen.hlsli"

cbuffer ReflectFilter : register(b0, space3) {
    int2 step_dir; // (1, 0) horizontal or (0, 1) vertical
    int2 high;     // (width - 1, height - 1)
};

Texture2D<float4> source_texture : register(t0, space2);
SamplerState source_sampler : register(s0, space2);
Texture2D<float4> eye_texture : register(t1, space2);
SamplerState eye_sampler : register(s1, space2);
Texture2D<float4> face_texture : register(t2, space2);
SamplerState face_sampler : register(s2, space2);

float4 main(FullscreenVertex v) : SV_Target0 {
    const int2 p = int2(v.position.xy);
    const float4 c = source_texture.Load(int3(p, 0));
    const float4 ec = eye_texture.Load(int3(p, 0));
    if (!(ec.w > 0.0) || !(c.a > 0.0))
        return c;
    const float4 fc = face_texture.Load(int3(p, 0));
    const float rc = clamp(fc.w, 0.0, 1.0);
    // Keep mirror-sharp water and glass completely untouched.
    if (rc < 0.08)
        return c;
    const float dc = length(ec.xyz);
    if (!(dc > 0.0))
        return c;
    const float nc_len = length(fc.xyz);
    const float3 nc = nc_len > 1.0e-5 ? fc.xyz / nc_len : float3(0.0, 0.0, 1.0);

    // Gaussian width grows smoothly with roughness so polished surfaces stay crisp while rougher brushed metal and
    // painted floors get clean, coherent GGX prefiltering.
    const float sigma = 0.65 + 2.4 * rc;
    const float inv_2s2 = 0.5 / (sigma * sigma);
    const float inv_dc = 1.0 / dc;

    float4 sum = c;
    float total = 1.0;
    [unroll] for (int k = -3; k <= 3; ++k) {
        if (k == 0)
            continue;
        const int2 q = clamp(p + k * step_dir, int2(0, 0), high);
        const float4 eq = eye_texture.Load(int3(q, 0));
        if (!(eq.w > 0.0))
            continue;
        const float4 sq = source_texture.Load(int3(q, 0));
        if (!(sq.a > 0.0))
            continue;
        const float dq = length(eq.xyz);
        const float rel_d = abs(dq - dc) * inv_dc;
        if (rel_d > 0.08)
            continue;
        const float4 fq = face_texture.Load(int3(q, 0));
        const float rq = clamp(fq.w, 0.0, 1.0);
        const float nq_len = length(fq.xyz);
        const float3 nq = nq_len > 1.0e-5 ? fq.xyz / nq_len : nc;
        const float nd = saturate(dot(nc, nq));
        if (nd < 0.55)
            continue;
        const float nd2 = nd * nd;
        const float norm_w = nd2 * nd2;
        const float depth_w = 1.0 - smoothstep(0.025, 0.08, rel_d);
        const float rough_w = 1.0 - smoothstep(0.12, 0.30, abs(rq - rc));
        const float spatial_w = exp(-float(k * k) * inv_2s2);
        const float w = spatial_w * depth_w * norm_w * rough_w;
        sum += sq * w;
        total += w;
    }
    return sum / total;
}
