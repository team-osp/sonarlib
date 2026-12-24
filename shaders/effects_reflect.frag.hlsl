// SPDX-License-Identifier: GPL-3.0-or-later
// The GPU sink's march for screen-space reflections (17k.3), drawn with fullscreen.vert over the surface pass's
// targets, at half the main target's size, against its depth with the test GREATER at a depth of 1, so only the texels
// a reflective surface covers run: each its surface's reflected ray through the scene the previous present kept
// (effect_chain.hpp, History), as pso-rewritten's SceneReflections.hlsli marches it. It writes no depth and discards
// nothing, so the test is made before it runs without the early-fragment-tests layout, which GLSL 330 and ESSL 300
// lack. Steps from the surface lifted off its face, fewer on a rougher one, each at a pixel's own offset into its step;
// the march stops at the first that lands behind the kept scene by less than the thickness taken there, then 4 halvings
// between it and the step before. It writes the color met times its share, then the share, faded toward the kept
// view's edges and the end of the ray's length; 0 where the surface is on the mirror's plane, where no step landed, or
// where the last halving left the kept part. The color is read at the kept scene's one level; a rough surface reads the
// result blurred, by its roughness squared times the result's levels, as it reads the mirror. Where the kept
// surroundings are (17k.5, surround.hlsli), the share the march leaves takes what they hold the ray's way, as
// pso-rewritten's probeReflection: a ray whose reflection weighs (pso-rewritten's weight over a twelfth, its share at a
// strength of 1) or which is sharp is followed through their distances, fewer steps on a rougher surface, and lands on
// the point they hold where it passes from in front of one to behind it, 4 halvings between those steps; the rest, and
// a ray that lands nowhere, read their own direction from the center. Their color counts where they saw something.
// Fragment uniform buffer 0 holds the march (reflections.hpp, MarchUniforms). Textures: 0 the surfaces' eye positions,
// w 1 off the mirror's plane and 0 on it, and 1 their faces' unit normals toward the eye, w their roughness, both by
// their texels; 2 the kept color, read linearly; 3 the kept w, by its texels, 0 where nothing was drawn; 4 the kept
// surroundings, read linearly.
#include "fullscreen.hlsli"
#include "surround.hlsli"

cbuffer March : register(b0, space3) {
    float4 march_x;  // the kept clip's x for a point in the surfaces' eye space, times (x, y, z, 1)
    float4 march_y;  // and its y
    float4 march_w;  // and its w
    float4 screen;   // (sx, ox, sy, oy): u = x / w sx + ox and v = y / w sy + oy
    float4 limit;    // u and v low, then high, of the kept part drawn
    float4 trace;    // the steps, the length over the eye distance, the thickness over the scene's w, 0
    float4 around_x; // a point's place in the world less the surroundings' center, from the surfaces' eye space
    float4 around_y;
    float4 around_z;
    float4 surround; // how far a ray is followed through the surroundings, its steps, 1 where they are kept, a face's
                     // texels
};

Texture2D<float4> eye_texture : register(t0, space2);
SamplerState eye_sampler : register(s0, space2);
Texture2D<float4> face_texture : register(t1, space2);
SamplerState face_sampler : register(s1, space2);
Texture2D<float4> kept_color : register(t2, space2);
SamplerState kept_color_sampler : register(s2, space2);
Texture2D<float4> kept_w : register(t3, space2);
SamplerState kept_w_sampler : register(s3, space2);
Texture2D<float4> surroundings : register(t4, space2);
SamplerState surroundings_sampler : register(s4, space2);

// A point at t along the ray: its place in the kept textures, whether that lies in their drawn part in front of the
// kept eye where something was drawn, and how far behind the kept scene there it is, in w.
struct Probe {
    float2 at;
    bool inside;
    float behind;
    float scene;
};

Probe probe(float3 c0, float3 dc, float t) {
    const float3 c = c0 + dc * t;
    const float w = max(c.z, 1e-6);
    Probe p;
    p.at = float2(c.x / w * screen.x + screen.y, c.y / w * screen.z + screen.w);
    p.scene = kept_w.SampleLevel(kept_w_sampler, p.at, 0.0).r;
    p.inside = c.z > 1e-6 && all(p.at >= limit.xy) && all(p.at <= limit.zw) && p.scene > 0.0;
    p.behind = c.z - p.scene;
    return p;
}

// Fast polynomial sRGB to linear radiance (matching effects_bounce / material_lowering).
float3 decode_srgb(float3 c) {
    const float3 x = saturate(c);
    return x * (x * (x * 0.305306011 + 0.682171111) + 0.012522878);
}

// What the surroundings hold at a point or in a direction, from their center.
float4 surrounding(float3 d) {
    return surroundings.SampleLevel(surroundings_sampler, surround_place(d, surround.w), 0.0);
}

// Roughness-prefiltered linear radiance from the face-aligned 6-mip surroundings pyramid: a single trilinear lookup
// replaces 5-9 un-prefiltered mip-0 taps for smoother, alias-free rough reflections at a fraction of the cost.
float4 surrounding_filtered(float3 lookup, float roughness) {
    const float mip = roughness < 0.08 ? 0.0 : clamp(roughness * roughness * 4.5, 0.0, 4.5);
    const float edge_side = max(surround.w * exp2(-mip), 8.0);
    const float4 center = surroundings.SampleLevel(surroundings_sampler, surround_place(lookup, edge_side), mip);
    if (!(center.a > 0.0))
        return 0.0;
    return float4(decode_srgb(center.rgb), 1.0);
}

// The ray from origin, a place in the world less the surroundings' center, along the unit direction: logarithmic
// parallax march using hoisted multiplicative step factor (eliminating 47 exp2() calls/px) and skipping parallax
// marching on very rough surfaces (> 0.65) where probe mips dominate.
float4 surrounded(float3 origin, float3 direction, float roughness, float noise) {
    float3 lookup = direction;
    // Match effects_reflect_rays.frag (sample_miss_linear): on curved or rough surfaces (> 0.25), skip the noisy
    // parallax march and use a clean prefiltered trilinear probe lookup to avoid hit/miss flickering.
    if (roughness <= 0.25) {
        const uint steps = max(20u, uint(surround.y * (1.0 - 0.35 * roughness)));
        const float min_t = max(length(origin) * (2.5 / max(surround.w, 1.0)), 0.05);
        const float max_t = max(min_t * 2.0, surround.x);
        const float log_ratio = log2(max_t / min_t);
        const float step_mul = exp2(log_ratio / float(steps));
        float previous = 0.0;
        float t = min_t * exp2((1.0 - noise * 0.5) * log_ratio / float(steps));
        bool hit = false, front = false;
        [loop] for (uint i = 1; i <= steps; ++i) {
            const float3 q = origin + direction * t;
            const float stored = surrounding(q).a;
            const float away = length(q);
            const bool behind = stored > 0.0 && away > stored;
            if (t > min_t && behind && front && away - stored < (t - previous) + 0.05 * stored) {
                hit = true;
                break;
            }
            if (!(stored > 0.0) || away < stored * 0.99)
                front = true;
            else if (behind)
                front = false;
            previous = t;
            t *= step_mul;
        }
        if (hit) {
            float low = previous, high = t;
            [unroll] for (uint h = 0; h < 4; ++h) {
                const float middle = 0.5 * (low + high);
                const float3 q = origin + direction * middle;
                const float stored = surrounding(q).a;
                if (stored > 0.0 && length(q) > stored)
                    high = middle;
                else
                    low = middle;
            }
            lookup = origin + direction * high;
        }
    }
    return surrounding_filtered(lookup, roughness);
}

// The march of the ray from start, a surface at distance from the eye of the roughness given, each pixel's offset
// into its first step noise: the color met times its share, then the share; 0 where no step landed.
float4 marched(float3 start, float3 ray, float distance, float roughness, float noise) {
    // Its kept clip c0 + t dc for t along it, linear in t.
    const float4 at = float4(start, 1.0);
    const float3 c0 = float3(dot(march_x, at), dot(march_y, at), dot(march_w, at));
    const float3 dc = float3(dot(march_x.xyz, ray), dot(march_y.xyz, ray), dot(march_w.xyz, ray));
    // Its length: its share of the eye distance, and where it heads toward the kept eye, short of three quarters of the
    // way there.
    const float toward = 0.75 * c0.z / max(-dc.z, 1e-6);
    const float reach = dc.z < 0.0 ? min(trace.y * distance, toward) : trace.y * distance;
    // Progressive quadratic step distribution: keep fine spacing near the surface for crisp contact reflections while
    // reaching distant overhead sky vehicles, ceilings, signs, and towers on screen.
    const uint steps = max(16u, uint(trace.x * (1.0 - 0.45 * roughness)));
    float hit = 0.0, before = 0.0, last = 0.0;
    bool found = false;
    bool prev_front = true;
    [loop] for (uint i = 0; i < steps; ++i) {
        const float s = (float(i) + noise) / float(steps);
        const float t = reach * (0.35 * s + 0.65 * s * s);
        const float step_len = max(t - last, 1e-4);
        const Probe p = probe(c0, dc, t);
        // Stop marching immediately once the straight clip-space ray exits the viewport permanently.
        if (i > 0u && (p.at.x < limit.x || p.at.x > limit.z || p.at.y < limit.y || p.at.y > limit.w))
            break;
        const float thickness = min(0.15 * p.scene, max(trace.z * p.scene, max(abs(dc.z * step_len), 0.35 * step_len)));
        if (p.inside && p.behind > 0.0 && p.behind < thickness && prev_front) {
            found = true;
            hit = t;
            before = last;
            break;
        }
        prev_front = !p.inside || p.behind <= 0.0;
        last = t;
    }
    if (!found)
        return 0.0;
    float low = before, high = hit;
    [unroll] for (uint h = 0; h < 4; ++h) {
        const float middle = 0.5 * (low + high);
        const Probe p = probe(c0, dc, middle);
        if (p.inside && p.behind > 0.0)
            high = middle;
        else
            low = middle;
    }
    const Probe landed = probe(c0, dc, high);
    if (!landed.inside)
        return 0.0;
    const float3 seen = decode_srgb(kept_color.SampleLevel(kept_color_sampler, landed.at, 0.0).rgb);
    // Faded where the ray nears the kept view's edges or the end of its length, and tapered gently on rougher curved
    // metal so binary SSR hit/miss transitions blend smoothly into the prefiltered probe instead of flickering.
    const float2 ndc = (landed.at - screen.yw) / screen.xz;
    const float edge = saturate(min(1.0 - abs(ndc.x), 1.0 - abs(ndc.y)) * 4.0);
    const float along = saturate((high / max(reach, 1e-6) - 0.65) / 0.35);
    const float rough_fade = 1.0 - smoothstep(0.45, 0.78, roughness);
    const float share = edge * (1.0 - along * along * (3.0 - 2.0 * along)) * rough_fade;
    return float4(seen * share, share);
}

float4 main(FullscreenVertex v) : SV_Target0 {
    const int3 texel = int3(int2(v.position.xy), 0);
    const float4 eye = eye_texture.Load(texel);
    const float distance = length(eye.xyz);
    if (!(eye.w > 0.0) || !(distance > 0.0))
        return 0.0;
    const float4 faced = face_texture.Load(texel);
    const float face_len = length(faced.xyz);
    const float3 face = face_len > 1e-6 ? faced.xyz / face_len : float3(0.0, 0.0, 1.0);
    const float3 view_dir = eye.xyz / distance;
    float3 ray = view_dir - 2.0 * dot(view_dir, face) * face;
    const float above = dot(ray, face);
    if (above < 0.05)
        ray = normalize(ray + face * (0.05 - above));
    const float3 start = eye.xyz + face * (distance * 0.004);
    // A pixel's own offset into the first step, interleaved gradient noise, so the steps' bands dither away.
    const float noise = frac(52.9829189 * frac(dot(v.position.xy, float2(0.06711056, 0.00583715))));
    const float4 screened = trace.x > 0.0 ? marched(start, ray, distance, faced.w, noise) : 0.0;
    if (!(surround.z > 0.0) || screened.a >= 1.0)
        return screened;
    // The share left, from the surroundings: the ray in the world about their center.
    const float4 at = float4(start, 1.0);
    const float3 origin = float3(dot(around_x, at), dot(around_y, at), dot(around_z, at));
    const float3 direction = float3(dot(around_x.xyz, ray), dot(around_y.xyz, ray), dot(around_z.xyz, ray));
    const float4 held = surrounded(origin, normalize(direction), faced.w, noise);
    const float rest = (1.0 - screened.a) * held.a;
    return float4(screened.rgb + held.rgb * rest, screened.a + rest);
}
