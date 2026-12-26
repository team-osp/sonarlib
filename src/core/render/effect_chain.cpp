// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/effect_chain.hpp"

#include <gpu/device.hpp>

#include <sonar/dev/render.h>
#include <sonar/log.h>
#include <sonar/shaders/builtin_shaders.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

namespace sonar::render {
namespace {

// effects_bright.frag's Pass: PassUniforms plus scene/HDR effect-bloom mode scalars.
struct BrightUniforms {
    float origin[2];
    float ratio[2];
    float low[2];
    float high[2];
    float texel[2]; // 1 / the source texture's size
    float threshold;
    float knee;
    float scene_bloom;  // 1 when sonar.video.bloom is active, 0 for standalone HDR effect bloom
    float effect_bloom; // scale for unclamped HDR effect radiance encoded in cover.g > 1.0 (0 when off)
    float pad[2];
};
static_assert(sizeof(BrightUniforms) == 64);

// effects_tent.frag's Pass: a destination pixel p reads the source at origin + p · ratio,
// its taps kept between low and high, in source pixels.
struct PassUniforms {
    float origin[2];
    float ratio[2];
    float low[2];
    float high[2];
    float texel[2]; // 1 / the source texture's size
    float threshold;
    float knee;
};
static_assert(sizeof(PassUniforms) == 48);

// effects_kept_w.frag's KeptW: a texel p reads the depth at origin + p · ratio, kept between low and high, and its w
// is numerator / (ndc · p32 − p22), ndc = (depth − min_depth) · depth_scale.
struct KeptWUniforms {
    float origin[2];
    float ratio[2];
    int32_t low[2];
    int32_t high[2];
    float numerator;
    float p32;
    float p22;
    float min_depth;
    float depth_scale;
    float pad[3];
};
static_assert(sizeof(KeptWUniforms) == 64);

// effects.hlsli's Occlusion, for the estimator, the blur and the upsample.
struct OcclusionUniforms {
    uint32_t mode; // effects_occlusion.frag: 0, the estimator; 1, the blur along `step`
    float strength;
    float fade; // where the fade starts, as a share of far
    float far;  // the far distance's w; 0: no fade
    float origin[2];
    float ratio[2];
    float center[2]; // the projection's center, in the target's pixels
    float focal[2];  // pixels for a unit of x / w and y / w
    float numerator, p32, p22, min_depth;
    float depth_scale;
    float w_unit; // 1 / the unit of the w kept with the occlusion
    float z_scale;
    float radius; // in the target's pixels
    int32_t low[2];
    int32_t high[2];
    int32_t step[2];      // the blur's: a texel along its axis
    int32_t half_high[2]; // the half-size part's last texel
    uint32_t max_mip;
    float world_radius; // world-space AO reach when scene.world_meter > 0; 0 keeps pure screen-space radius
    uint32_t pad[2];
};
static_assert(sizeof(OcclusionUniforms) == 128);

// effects_occlusion_temporal.frag's Temporal.
struct TemporalUniforms {
    // A half-size texel's pixel, 1 and 1 / w, to the kept occlusion's texel x and y, then its w then over w; x and y
    // times that.
    float reproject[3][4];
    float origin[2];
    float ratio[2];
    int32_t low[2];
    int32_t high[2];
    int32_t half_high[2];
    int32_t history_high[2];
    float w_unit;
    float history_unit;
    float keep; // the kept occlusion's share; 0: none
    float pad;
};
static_assert(sizeof(TemporalUniforms) == 112);

// effects_bounce.frag's Bounce.
struct BounceUniforms {
    float world_x[4];
    float world_y[4];
    float world_z[4];
    float origin[2];
    float ratio[2];
    float center[2];
    float focal[2];
    float color_texel[2];
    float w_unit;
    float z_scale;
    float radius;
    float far_w;
    float fade;
    float strength;
    int32_t low[2];
    int32_t high[2];
    int32_t half_high[2];
    float probe_side;
    uint32_t max_mip;
};
static_assert(sizeof(BounceUniforms) == 144);

// effects_vibrancy.frag's Vibrancy.
struct VibrancyUniforms {
    float origin[2];
    float bloom_ratio[2];
    float bloom_high[2];
    float bloom_texel[2];
    float bloom_strength;
    uint32_t flags;
    float eff_bloom_mix;
    float pad1;
};
static_assert(sizeof(VibrancyUniforms) == 48);

// effects_hdr_bright.frag's Pass.
struct HdrBrightUniforms {
    float origin[2];
    float ratio[2];
    float low[2];
    float high[2];
    float texel[2];
    float pad[2];
};
static_assert(sizeof(HdrBrightUniforms) == 48);

// effects_hdr_resolve.frag's Resolve.
struct HdrResolveUniforms {
    float origin[2];
    float bloom_ratio[2];
    float bloom_high[2];
    float bloom_texel[2];
    float bloom_strength;
    float eff_bloom_mix;
    uint32_t flags;
    uint32_t debug_view;
};
static_assert(sizeof(HdrResolveUniforms) == 48);

// effects_composite.frag's Composite.
struct CompositeUniforms {
    float origin[2];
    float ratio[2];
    float high[2];
    float texel[2];
    float strength; // the bloom's, over its levels; 0: none, the occlusion's composite alone
    float pad[3];
};
static_assert(sizeof(CompositeUniforms) == 48);

constexpr gpu::Format bloom_format = gpu::Format::rgba16_float;
constexpr gpu::Format half_format = gpu::Format::rg16_float;
constexpr gpu::Format w_format = gpu::Format::r32_float;
constexpr gpu::Format w_cover_format = gpu::Format::rg32_float; // the occlusion's w and the share its surface covers
constexpr gpu::Format full_format = gpu::Format::rgba8_unorm;
constexpr uint32_t most_level = 1280;   // the first level's longer side, at most
constexpr float occlusion_keep = 0.85f; // the kept occlusion's share where the last present saw the surface
constexpr float bounce_keep = 0.85f;    // responsive temporal bounce keep without forward-walk smear
constexpr uint32_t surround_mips =
    7u; // 512 -> 256 -> 128 -> 64 -> 32 -> 16 -> 8 per face (exact face-aligned 3x2 atlas)

gpu::Texture* create_target(gpu::Device& device, gpu::Format format, uint32_t width, uint32_t height, const char* name,
                            uint32_t mip_levels = 1) {
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = format;
    desc.usage = gpu::texture_color_target | gpu::texture_sampler;
    desc.width = width;
    desc.height = height;
    desc.mip_levels = mip_levels;
    desc.debug_name = name;
    return device.create_texture(desc);
}

uint32_t pyramid_mips(uint32_t width, uint32_t height) {
    const uint32_t largest = std::max({width, height, 1u});
    uint32_t mips = 1;
    uint32_t s = largest;
    while (mips < 5u && s > 1u) {
        s >>= 1;
        ++mips;
    }
    return mips;
}

void blit_pyramid(gpu::Device& device, gpu::CommandBuffer* cmd, gpu::Texture* texture, uint32_t lw, uint32_t lh,
                  uint32_t mip_levels, gpu::Filter filter) {
    uint32_t sw = lw, sh = lh;
    for (uint32_t m = 1; m < mip_levels; ++m) {
        const uint32_t dw = std::max(1u, lw >> m);
        const uint32_t dh = std::max(1u, lh >> m);
        gpu::BlitDesc blit{};
        blit.source = {texture, m - 1, 0, 0, 0, 0, sw, sh, 1};
        blit.destination = {texture, m, 0, 0, 0, 0, dw, dh, 1};
        blit.filter = filter;
        blit.load = gpu::LoadOp::dont_care;
        blit.cycle = false;
        device.blit(cmd, blit);
        sw = dw;
        sh = dh;
    }
}

// The first level's size for a target of width x height: half of it, at most most_level on either side, which
// holds the first level of any region in it.
uint32_t level_side(uint32_t side) { return std::clamp((side + 1) / 2, 1u, most_level); }
uint32_t next_side(uint32_t side) { return std::max(1u, (side + 1) / 2); }

// TemporalUniforms::reproject: a half-size texel at pixel (px, py) and w has its eye position at w times
// ((px - cx) / fx, -(py - cy) / fy, 1 / p32, 1 / w), which the world from this eye (`view` inverted) and the kept clip
// from the world take to the kept clip c; its kept texel's x is (to_texel[0] c.x + to_texel[1] c.w) / c.w, its y
// likewise, and its w then c.w. False where they cannot be made.
bool reproject_rows(const double (&kept_clip_from_world)[4][4], const double (&to_texel)[4], const sl_mat34& view,
                    const float (&center)[2], const float (&focal)[2], float p32, float (&out)[3][4]) {
    double clip[4][4];
    if (!clip_from_eye(kept_clip_from_world, view, clip) || focal[0] == 0.0f || focal[1] == 0.0f || p32 == 0.0f)
        return false;
    const double fx = focal[0], fy = focal[1], cx = center[0], cy = center[1];
    const double eye[4][4] = {{1.0 / fx, 0.0, -cx / fx, 0.0},
                              {0.0, -1.0 / fy, cy / fy, 0.0},
                              {0.0, 0.0, 1.0 / p32, 0.0},
                              {0.0, 0.0, 0.0, 1.0}};
    double m[4][4] = {};
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 4; ++j)
                m[r][k] += clip[r][j] * eye[j][k];
    for (int k = 0; k < 4; ++k) {
        const double row[3] = {to_texel[0] * m[0][k] + to_texel[1] * m[3][k],
                               to_texel[2] * m[1][k] + to_texel[3] * m[3][k], m[3][k]};
        for (int r = 0; r < 3; ++r) {
            out[r][k] = static_cast<float>(row[r]);
            if (!std::isfinite(out[r][k]))
                return false;
        }
    }
    return true;
}

// KeptWUniforms for a pass of lw x lh texels over the scene's pixels in region.
KeptWUniforms kept_w_uniforms(const gpu::Rect& region, uint32_t lw, uint32_t lh, const DepthToW& to) {
    KeptWUniforms u{};
    u.origin[0] = static_cast<float>(region.x);
    u.origin[1] = static_cast<float>(region.y);
    u.ratio[0] = static_cast<float>(region.width) / static_cast<float>(lw);
    u.ratio[1] = static_cast<float>(region.height) / static_cast<float>(lh);
    u.low[0] = region.x;
    u.low[1] = region.y;
    u.high[0] = region.x + region.width - 1;
    u.high[1] = region.y + region.height - 1;
    u.numerator = to.numerator;
    u.p32 = to.p32;
    u.p22 = to.p22;
    u.min_depth = to.min_depth;
    u.depth_scale = to.scale;
    return u;
}

} // namespace

EffectChain::~EffectChain() {
    release_textures();
    release_history();
    for (gpu::GraphicsPipeline* p : {bright_,
                                     tent_,
                                     tent_add_,
                                     kept_w_,
                                     occlusion_depth_,
                                     normal_half_pipeline_,
                                     occlusion_,
                                     occlusion_blur_,
                                     occlusion_temporal_,
                                     upsample_,
                                     bounce_,
                                     bounce_blur_,
                                     bounce_temporal_,
                                     bounce_upsample_,
                                     blur_both_,
                                     temporal_both_,
                                     upsample_both_,
                                     vibrancy_,
                                     hdr_bright_,
                                     hdr_resolve_,
                                     composites_[0].pipeline,
                                     composites_[1].pipeline,
                                     composites_[2].pipeline,
                                     composites_[3].pipeline,
                                     march_,
                                     rays_,
                                     reflect_filter_,
                                     surround_pipeline_,
                                     probe_pack_pipeline_,
                                     irradiance_pipeline_,
                                     effect_volume_pipeline_})
        device_.release(p);
    device_.release(march_shader_);
    device_.release(rays_shader_);
    device_.release(effect_volume_shader_);
    device_.release(reflect_filter_shader_);
    device_.release(surround_shader_);
    device_.release(probe_pack_shader_);
    device_.release(irradiance_shader_);
    device_.release(repeat_);
    device_.release(none_);
    device_.release(linear_);
    device_.release(point_);
    for (gpu::Shader* s : fragment_shaders_)
        device_.release(s);
    device_.release(vertex_shader_);
}

bool EffectChain::init() {
    const sl_shader_blob_set* vs = sl_shader_blob_library_find(&builtin_shaders, "fullscreen.vert");
    vertex_shader_ = vs ? gpu::create_shader(device_, *vs) : nullptr;
    bool made = vertex_shader_ != nullptr;
    for (uint32_t i = 0; i < stage_count; ++i) {
        const sl_shader_blob_set* fs = sl_shader_blob_library_find(&builtin_shaders, fragment_names[i]);
        fragment_shaders_[i] = fs ? gpu::create_shader(device_, *fs) : nullptr;
        made = made && (fragment_shaders_[i] || i == stage_occlusion_depth);
    }
    // The footprint's w gathers, which GLES 3.0 cannot: without it the occlusion reads one pixel a texel, as the kept
    // scene's w does.
    if (made && !fragment_shaders_[stage_occlusion_depth])
        SL_WARN("render", "the GPU sink's ambient occlusion cannot gather the depth: it reads one pixel a texel");
    gpu::SamplerDesc sampler{};
    sampler.min_filter = sampler.mag_filter = gpu::Filter::linear;
    sampler.mipmap_mode = gpu::MipmapMode::linear;
    sampler.address_u = sampler.address_v = sampler.address_w = gpu::AddressMode::clamp_to_edge;
    sampler.debug_name = "effects linear";
    linear_ = device_.create_sampler(sampler);
    sampler.min_filter = sampler.mag_filter = gpu::Filter::nearest;
    sampler.mipmap_mode = gpu::MipmapMode::nearest;
    sampler.debug_name = "effects point";
    point_ = device_.create_sampler(sampler);
    ready_ = made && linear_ && point_;
    if (!ready_)
        SL_ERROR("render", "the GPU sink's effects cannot create their shaders or samplers: bloom and ambient "
                           "occlusion are not drawn");
    return ready_;
}

void EffectChain::fail(const char* message, bool& logged) {
    if (!logged)
        SL_WARN("render", "%s", message);
    logged = true;
}

gpu::GraphicsPipeline* EffectChain::pipeline(Stage stage, gpu::Format format, bool add, gpu::Format format1) {
    static constexpr const char* names[] = {"effects bright",           "effects tent",
                                            "effects kept w",           "effects occlusion depth",
                                            "effects normal half",      "effects occlusion",
                                            "effects occlusion blur",   "effects occlusion temporal",
                                            "effects upsample",         "effects bounce",
                                            "effects bounce blur",      "effects bounce temporal",
                                            "effects bounce upsample",  "effects blur both",
                                            "effects temporal both",    "effects upsample both",
                                            "effects vibrancy",         "effects vibrancy composite",
                                            "effects composite",        "effects occlusion composite",
                                            "effects bounce composite", "effects hdr bright",
                                            "effects hdr resolve"};
    static_assert(std::size(names) == stage_count);
    gpu::GraphicsPipelineDesc d{};
    d.vertex = vertex_shader_;
    d.fragment = fragment_shaders_[stage];
    d.rasterizer.cull = gpu::CullMode::none;
    d.color_targets[0].format = format;
    d.color_target_count = 1;
    if (format1 != gpu::Format::invalid) {
        d.color_targets[1].format = format1;
        d.color_target_count = 2;
    }
    if (add) {
        gpu::ColorTarget& t = d.color_targets[0];
        t.blend = true;
        t.src_color = gpu::BlendFactor::src_alpha;
        t.dst_color = gpu::BlendFactor::one_minus_src_alpha;
        t.src_alpha = gpu::BlendFactor::one;
        t.dst_alpha = gpu::BlendFactor::zero;
        t.color_op = t.alpha_op = gpu::BlendOp::add;
    }
    d.debug_name = add ? "effects tent added" : names[stage];
    return device_.create_pipeline(d);
}

void EffectChain::release_bloom() {
    for (gpu::Texture*& t : bloom_) {
        device_.release(t);
        t = nullptr;
    }
    bloom_width_ = bloom_height_ = 0;
    bloom_failed_ = false;
}

void EffectChain::release_effects_bloom() {
    for (gpu::Texture*& t : effects_bloom_) {
        device_.release(t);
        t = nullptr;
    }
    effects_bloom_width_ = effects_bloom_height_ = 0;
    effects_bloom_failed_ = false;
}

void EffectChain::release_w_half() {
    device_.release(w_half_);
    device_.release(normal_half_);
    w_half_ = nullptr;
    normal_half_ = nullptr;
    w_half_mips_ = 1;
    w_half_width_ = w_half_height_ = 0;
    w_half_failed_ = false;
}

void EffectChain::release_occlusion() {
    for (gpu::Texture*& t : occlusion_half_) {
        device_.release(t);
        t = nullptr;
    }
    for (gpu::Texture*& t : occlusion_kept_) {
        device_.release(t);
        t = nullptr;
    }
    kept_ = {};
    device_.release(occlusion_full_);
    occlusion_full_ = nullptr;
    occlusion_width_ = occlusion_height_ = 0;
    occlusion_failed_ = false;
}

void EffectChain::release_bounce() {
    for (gpu::Texture*& t : bounce_half_) {
        device_.release(t);
        t = nullptr;
    }
    for (gpu::Texture*& t : bounce_kept_) {
        device_.release(t);
        t = nullptr;
    }
    bounce_kept_state_ = {};
    device_.release(bounce_color_);
    bounce_color_ = nullptr;
    device_.release(bounce_full_);
    bounce_full_ = nullptr;
    bounce_width_ = bounce_height_ = 0;
    bounce_failed_ = false;
}

void EffectChain::release_vibrancy() {
    device_.release(vibrancy_full_);
    vibrancy_full_ = nullptr;
    vibrancy_width_ = vibrancy_height_ = 0;
    vibrancy_failed_ = false;
}

void EffectChain::release_textures() {
    release_bloom();
    release_effects_bloom();
    release_occlusion();
    release_bounce();
    release_vibrancy();
    release_w_half();
    device_.release(effect_volume_);
    effect_volume_ = nullptr;
    effect_volume_valid_ = false;
    effect_volume_failed_ = false;
}

void EffectChain::release_history() {
    device_.release(history_.color);
    device_.release(history_.w);
    history_ = {};
    history_width_ = history_height_ = 0;
    history_failed_ = false;
    for (gpu::Texture*& t : surround_) {
        device_.release(t);
        t = nullptr;
    }
    surround_at_ = 0;
    surround_valid_ = false;
    device_.release(sky_surround_);
    sky_surround_ = nullptr;
    sky_surround_valid_ = false;
    for (gpu::Texture*& t : irradiance_) {
        device_.release(t);
        t = nullptr;
    }
    irradiance_at_ = 0;
    irradiance_dirty_ = true;
    irradiance_valid_ = false;
    for (gpu::Texture*& t : effect_irradiance_) {
        device_.release(t);
        t = nullptr;
    }
    effect_irradiance_at_ = 0;
    effect_irradiance_dirty_ = true;
    effect_irradiance_valid_ = false;
}

bool EffectChain::surround(gpu::CommandBuffer* cmd, const SurroundUniforms& uniforms) {
    if (!ready_ || !history_.color || !history_.w || surround_failed_)
        return false;
    if (!surround_pipeline_) {
        const sl_shader_blob_set* fs = sl_shader_blob_library_find(&builtin_shaders, "effects_surround.frag");
        surround_shader_ = fs ? gpu::create_shader(device_, *fs) : nullptr;
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment = surround_shader_;
        d.rasterizer.cull = gpu::CullMode::none;
        d.color_targets[0].format = bloom_format;
        d.color_target_count = 1;
        d.debug_name = "effects surround";
        surround_pipeline_ = surround_shader_ ? device_.create_pipeline(d) : nullptr;
        surround_failed_ = surround_pipeline_ == nullptr;
    }
    const uint32_t width = 3 * surround_side, height = 2 * surround_side;
    const uint32_t into = surround_valid_ ? 1 - surround_at_ : surround_at_;
    if (surround_pipeline_ && !surround_[into])
        surround_[into] = create_target(device_, bloom_format, width, height, "effects surroundings", surround_mips);
    if (!surround_pipeline_ || !surround_[into]) {
        fail("the GPU sink's effects cannot make the surroundings' textures, shader or pipeline: reflections read none",
             logged_);
        return false;
    }
    // The ones before, or the kept color in their place where there are none, which the block then leaves unread.
    gpu::Texture* const before = surround_valid_ ? surround_[surround_at_] : history_.color;
    const gpu::TextureSamplerBinding in[] = {{history_.color, linear_}, {history_.w, point_}, {before, linear_}};
    const gpu::Rect rect{0, 0, static_cast<int32_t>(width), static_cast<int32_t>(height)};
    if (!record(cmd, {surround_[into], rect, false, surround_pipeline_, in, 3, &uniforms, sizeof uniforms}))
        return false;
    blit_pyramid(device_, cmd, surround_[into], width, height, surround_mips, gpu::Filter::linear);
    surround_at_ = into;
    surround_valid_ = true;
    irradiance_dirty_ = true;
    return true;
}

bool EffectChain::pack_probe_face(gpu::CommandBuffer* cmd, uint32_t face, gpu::Texture* color, gpu::Texture* depth,
                                  bool depth_sampled, float near_plane, float far_plane, bool finish_cube, bool cut) {
    if (!ready_ || !color || face >= 6 || probe_pack_failed_)
        return false;
    if (!probe_pack_pipeline_) {
        const sl_shader_blob_set* fs = sl_shader_blob_library_find(&builtin_shaders, "effects_probe_pack.frag");
        probe_pack_shader_ = fs ? gpu::create_shader(device_, *fs) : nullptr;
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment = probe_pack_shader_;
        d.rasterizer.cull = gpu::CullMode::none;
        d.color_targets[0].format = bloom_format;
        d.color_target_count = 1;
        d.debug_name = "effects probe pack";
        probe_pack_pipeline_ = probe_pack_shader_ ? device_.create_pipeline(d) : nullptr;
        probe_pack_failed_ = probe_pack_pipeline_ == nullptr;
    }
    const uint32_t width = 3 * surround_side, height = 2 * surround_side;
    const uint32_t into = surround_valid_ ? 1 - surround_at_ : surround_at_;
    if (probe_pack_pipeline_ && !surround_[into])
        surround_[into] = create_target(device_, bloom_format, width, height, "effects surroundings", surround_mips);
    if (!probe_pack_pipeline_ || !surround_[into])
        return false;
    struct ProbePackUniforms {
        float params[4];
        float tile[4];
    };
    static_assert(sizeof(ProbePackUniforms) == 32);
    const uint32_t ox = (face % 3u) * surround_side, oy = (face / 3u) * surround_side;
    const ProbePackUniforms u{
        {near_plane, far_plane, static_cast<float>(surround_most_distance), depth_sampled && depth ? 1.0f : 0.0f},
        {static_cast<float>(ox), static_cast<float>(oy), 1.0f / static_cast<float>(surround_side), 0.0f}};
    const gpu::TextureSamplerBinding in[2] = {{color, linear_}, {depth_sampled && depth ? depth : color, point_}};
    const gpu::Rect rect{static_cast<int32_t>(ox), static_cast<int32_t>(oy), static_cast<int32_t>(surround_side),
                         static_cast<int32_t>(surround_side)};
    // Face 0 cycles the back atlas; faces 1..5 preserve the already-packed tiles.
    if (!record(cmd, {surround_[into], rect, face != 0, probe_pack_pipeline_, in, 2, &u, sizeof u}))
        return false;
    if (finish_cube) {
        blit_pyramid(device_, cmd, surround_[into], width, height, surround_mips, gpu::Filter::linear);
        surround_at_ = into;
        surround_valid_ = true;
        irradiance_dirty_ = true;
        effect_irradiance_dirty_ = true;
        if (cut) {
            irradiance_valid_ = false;
            effect_irradiance_valid_ = false;
            bounce_kept_state_.valid = false;
        }
    }
    return true;
}

bool EffectChain::pack_sky_face(gpu::CommandBuffer* cmd, uint32_t face, gpu::Texture* color, float far_plane,
                                bool finish_cube) {
    if (!ready_ || !color || face >= 6 || probe_pack_failed_)
        return false;
    if (!probe_pack_pipeline_) {
        const sl_shader_blob_set* fs = sl_shader_blob_library_find(&builtin_shaders, "effects_probe_pack.frag");
        probe_pack_shader_ = fs ? gpu::create_shader(device_, *fs) : nullptr;
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment = probe_pack_shader_;
        d.rasterizer.cull = gpu::CullMode::none;
        d.color_targets[0].format = bloom_format;
        d.color_target_count = 1;
        d.debug_name = "effects probe pack";
        probe_pack_pipeline_ = probe_pack_shader_ ? device_.create_pipeline(d) : nullptr;
        probe_pack_failed_ = probe_pack_pipeline_ == nullptr;
    }
    const uint32_t width = 3 * surround_side, height = 2 * surround_side;
    if (probe_pack_pipeline_ && !sky_surround_)
        sky_surround_ = create_target(device_, bloom_format, width, height, "effects sky surroundings", surround_mips);
    if (!probe_pack_pipeline_ || !sky_surround_)
        return false;
    struct ProbePackUniforms {
        float params[4];
        float tile[4];
    };
    static_assert(sizeof(ProbePackUniforms) == 32);
    const uint32_t ox = (face % 3u) * surround_side, oy = (face / 3u) * surround_side;
    const ProbePackUniforms u{
        {1.0f, far_plane, static_cast<float>(surround_most_distance), 0.0f},
        {static_cast<float>(ox), static_cast<float>(oy), 1.0f / static_cast<float>(surround_side), 0.0f}};
    const gpu::TextureSamplerBinding in[2] = {{color, linear_}, {color, point_}};
    const gpu::Rect rect{static_cast<int32_t>(ox), static_cast<int32_t>(oy), static_cast<int32_t>(surround_side),
                         static_cast<int32_t>(surround_side)};
    if (!record(cmd, {sky_surround_, rect, face != 0, probe_pack_pipeline_, in, 2, &u, sizeof u}))
        return false;
    if (finish_cube) {
        blit_pyramid(device_, cmd, sky_surround_, width, height, surround_mips, gpu::Filter::linear);
        sky_surround_valid_ = true;
    }
    return true;
}

bool EffectChain::update_irradiance(gpu::CommandBuffer* cmd, bool cut, bool for_bounce, bool for_effects) {
    gpu::Texture* const around = surroundings();
    if (!around)
        return false;
    bool ok = true;
    if (for_bounce && (irradiance_dirty_ || !irradiance_valid_))
        ok = convolve_irradiance(cmd, around, cut, false) && ok;
    if (for_effects && (effect_irradiance_dirty_ || !effect_irradiance_valid_))
        ok = convolve_irradiance(cmd, around, cut, true) && ok;
    return ok;
}

bool EffectChain::convolve_irradiance(gpu::CommandBuffer* cmd, gpu::Texture* around, bool cut,
                                      bool physical_unboosted) {
    if (!ready_ || !around || irradiance_failed_)
        return false;
    static constexpr uint32_t irradiance_side = 16;
    if (!irradiance_pipeline_) {
        const sl_shader_blob_set* fs = sl_shader_blob_library_find(&builtin_shaders, "effects_probe_irradiance.frag");
        irradiance_shader_ = fs ? gpu::create_shader(device_, *fs) : nullptr;
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment = irradiance_shader_;
        d.rasterizer.cull = gpu::CullMode::none;
        d.color_targets[0].format = bloom_format;
        d.color_target_count = 1;
        d.debug_name = "effects probe irradiance";
        irradiance_pipeline_ = irradiance_shader_ ? device_.create_pipeline(d) : nullptr;
        irradiance_failed_ = irradiance_pipeline_ == nullptr;
    }
    const uint32_t width = 3 * irradiance_side, height = 2 * irradiance_side;
    gpu::Texture*(&slots)[2] = physical_unboosted ? effect_irradiance_ : irradiance_;
    uint32_t& at_idx = physical_unboosted ? effect_irradiance_at_ : irradiance_at_;
    bool& valid = physical_unboosted ? effect_irradiance_valid_ : irradiance_valid_;
    bool& dirty = physical_unboosted ? effect_irradiance_dirty_ : irradiance_dirty_;
    const uint32_t into = valid ? 1u - at_idx : at_idx;
    if (irradiance_pipeline_ && !slots[into])
        slots[into] =
            create_target(device_, bloom_format, width, height,
                          physical_unboosted ? "effects probe irradiance physical" : "effects probe irradiance");
    if (!irradiance_pipeline_ || !slots[into])
        return false;
    const bool smooth = valid && !cut && slots[at_idx] != nullptr;
    const float blend = smooth ? 0.26f : 1.0f;
    gpu::Texture* const prev = smooth ? slots[at_idx] : around;
    const uint32_t around_mips = device_.texture_desc(around).mip_levels;
    const float sample_mip = around_mips > 5u ? 5.0f : static_cast<float>(around_mips > 0u ? around_mips - 1u : 0u);
    const float encoded_mip = physical_unboosted ? -(sample_mip + 1.0f) : sample_mip;
    const float u[4] = {static_cast<float>(irradiance_side), 1.0f / static_cast<float>(irradiance_side), blend,
                        encoded_mip};
    const gpu::TextureSamplerBinding in[2] = {{around, linear_}, {prev, point_}};
    const gpu::Rect rect{0, 0, static_cast<int32_t>(width), static_cast<int32_t>(height)};
    if (!record(cmd, {slots[into], rect, false, irradiance_pipeline_, in, 2, u, sizeof u}))
        return false;
    at_idx = into;
    dirty = false;
    valid = true;
    return true;
}

bool EffectChain::vibrancy_textures(uint32_t width, uint32_t height) {
    if (vibrancy_width_ == width && vibrancy_height_ == height)
        return !vibrancy_failed_;
    release_vibrancy();
    vibrancy_width_ = width;
    vibrancy_height_ = height;
    // Use 16-bit float for vibrancy_full_ so the affine (offset, scale) and +/-0.5/255 IGN dither preserve full
    // precision without 8-bit quantization banding or saturated MSAA edge halos.
    const bool made = (vibrancy_ || (vibrancy_ = pipeline(stage_vibrancy, bloom_format, false))) &&
                      (hdr_resolve_ || (hdr_resolve_ = pipeline(stage_hdr_resolve, bloom_format, false))) &&
                      (vibrancy_full_ = create_target(device_, bloom_format, width, height, "effects vibrancy full"));
    if (made)
        return true;
    device_.release(vibrancy_full_);
    vibrancy_full_ = nullptr;
    vibrancy_failed_ = true;
    return false;
}

bool EffectChain::history_textures(uint32_t width, uint32_t height) {
    if (history_width_ == width && history_height_ == height)
        return !history_failed_;
    release_history();
    history_width_ = width;
    history_height_ = height;
    const uint32_t w = level_side(width), h = level_side(height);
    const uint32_t mips = pyramid_mips(w, h);
    bool made = kept_w_ || (kept_w_ = pipeline(stage_kept_w, w_format, false));
    made = made && (history_.color = create_target(device_, bloom_format, w, h, "effects kept color", mips)) != nullptr;
    made = made && (history_.w = create_target(device_, w_format, w, h, "effects kept w")) != nullptr;
    if (made)
        return true;
    device_.release(history_.color);
    device_.release(history_.w);
    history_ = {};
    history_failed_ = true; // at this size
    fail("the GPU sink's effects cannot make the kept scene's textures or pipeline: screen-space reflections are not "
         "drawn",
         logged_);
    return false;
}

bool EffectChain::march(gpu::CommandBuffer* cmd, gpu::Texture* into, gpu::Texture* depth, gpu::Format depth_format,
                        gpu::Texture* eye, gpu::Texture* face, uint32_t width, uint32_t height,
                        const MarchUniforms& uniforms) {
    const bool has_history = history_.color != nullptr && history_.w != nullptr;
    if (!ready_ || (!has_history && !surroundings()) || !into || !depth || !eye || !face || width == 0 || height == 0)
        return false;
    if (march_depth_ != depth_format) {
        device_.release(march_);
        march_ = nullptr;
        march_depth_ = depth_format;
        march_failed_ = false;
    }
    if (!march_ && !march_failed_) {
        if (!march_shader_) {
            const sl_shader_blob_set* fs = sl_shader_blob_library_find(&builtin_shaders, "effects_reflect.frag");
            march_shader_ = fs ? gpu::create_shader(device_, *fs) : nullptr;
        }
        // Only where the surface pass drew: its depth, tested GREATER at a depth of 1, unwritten.
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment = march_shader_;
        d.rasterizer.cull = gpu::CullMode::none;
        d.depth_stencil.depth_test = true;
        d.depth_stencil.depth_compare = gpu::CompareOp::greater;
        d.color_targets[0].format = bloom_format;
        d.color_target_count = 1;
        d.depth_format = depth_format;
        d.debug_name = "effects reflect";
        march_ = march_shader_ ? device_.create_pipeline(d) : nullptr;
        march_failed_ = march_ == nullptr;
    }
    if (!march_) {
        fail(
            "the GPU sink's effects cannot make the march's shader or pipeline: screen-space reflections are not drawn",
            logged_);
        return false;
    }
    gpu::DebugGroup group(device_, cmd, "effects_reflect_ssr");
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = into;
    desc.color[0].load = gpu::LoadOp::clear;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color[0].clear = {0.0f, 0.0f, 0.0f, 0.0f};
    desc.color_count = 1;
    desc.depth = {
        depth, gpu::LoadOp::load, gpu::StoreOp::store, gpu::LoadOp::dont_care, gpu::StoreOp::dont_care, 1.0f, 0, false,
        0};
    gpu::RenderPass* pass = device_.begin_render_pass(cmd, desc);
    if (!pass) {
        fail("the GPU sink's effects cannot begin a pass: they are not drawn", logged_);
        return false;
    }
    const gpu::Rect rect{0, 0, static_cast<int32_t>(width), static_cast<int32_t>(height)};
    device_.bind_pipeline(pass, march_);
    device_.set_viewport(pass, {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 1.0f, 1.0f});
    device_.set_scissor(pass, rect);
    // The surroundings, or the kept color in their place where there are none, which the block then leaves unread.
    // On frame 1 before kept history exists, bind surroundings in the unread kept slots (trace.x == 0 skips them).
    gpu::Texture* const around =
        sky_surroundings() ? sky_surroundings() : (surroundings() ? surroundings() : history_.color);
    gpu::Texture* const kept_c = has_history ? history_.color : around;
    gpu::Texture* const kept_w = has_history ? history_.w : around;
    const gpu::TextureSamplerBinding textures[5] = {
        {eye, point_}, {face, point_}, {kept_c, linear_}, {kept_w, point_}, {around, linear_}};
    device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures, 5);
    device_.push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &uniforms, sizeof uniforms);
    device_.draw(pass, 3, 1, 0, 0);
    device_.end_render_pass(pass);
    return true;
}

bool EffectChain::march_rays(gpu::CommandBuffer* cmd, const sl_shader_blob_set* ray_shader, gpu::Texture* into,
                             gpu::Texture* depth, gpu::Format depth_format, gpu::Texture* eye, gpu::Texture* face,
                             uint32_t width, uint32_t height, const ReflectRays& rays,
                             const RayReflectUniforms& uniforms) {
    gpu::DebugGroup group(device_, cmd, "effects_reflect_rays");
    if (!ready_ || !history_.color || !into || !depth || !eye || !face || !rays.scene || !rays.records ||
        !rays.copies || width == 0 || height == 0)
        return false;
    if (rays_depth_ != depth_format) {
        device_.release(rays_);
        rays_ = nullptr;
        rays_depth_ = depth_format;
        rays_failed_ = false;
    }
    if (!rays_ && !rays_failed_) {
        if (!rays_shader_ && ray_shader)
            rays_shader_ = gpu::create_shader(device_, *ray_shader);
        if (!repeat_) {
            gpu::SamplerDesc sampler{};
            sampler.min_filter = sampler.mag_filter = gpu::Filter::linear;
            sampler.mipmap_mode = gpu::MipmapMode::linear;
            sampler.address_u = sampler.address_v = sampler.address_w = gpu::AddressMode::repeat;
            sampler.debug_name = "effects repeat";
            repeat_ = device_.create_sampler(sampler);
        }
        if (!none_)
            none_ = device_.create_buffer({gpu::buffer_graphics_storage, 16, "effects none"});
        // As the march's: only where the surface pass drew.
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment = rays_shader_;
        d.rasterizer.cull = gpu::CullMode::none;
        d.depth_stencil.depth_test = true;
        d.depth_stencil.depth_compare = gpu::CompareOp::greater;
        d.color_targets[0].format = bloom_format;
        d.color_target_count = 1;
        d.depth_format = depth_format;
        d.debug_name = "effects reflect rays";
        rays_ = rays_shader_ && repeat_ && none_ ? device_.create_pipeline(d) : nullptr;
        rays_failed_ = rays_ == nullptr;
    }
    if (!rays_) {
        fail("the GPU sink's effects cannot make the rays' shader or pipeline: reflections by rays are drawn from the "
             "screen",
             logged_);
        return false;
    }
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = into;
    desc.color[0].load = gpu::LoadOp::clear;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color[0].clear = {0.0f, 0.0f, 0.0f, 0.0f};
    desc.color_count = 1;
    desc.depth = {
        depth, gpu::LoadOp::load, gpu::StoreOp::store, gpu::LoadOp::dont_care, gpu::StoreOp::dont_care, 1.0f, 0, false,
        0};
    gpu::RenderPass* pass = device_.begin_render_pass(cmd, desc);
    if (!pass) {
        fail("the GPU sink's effects cannot begin a pass: they are not drawn", logged_);
        return false;
    }
    const gpu::Rect rect{0, 0, static_cast<int32_t>(width), static_cast<int32_t>(height)};
    device_.bind_pipeline(pass, rays_);
    device_.set_viewport(pass, {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 1.0f, 1.0f});
    device_.set_scissor(pass, rect);
    gpu::Texture* const around =
        sky_surroundings() ? sky_surroundings() : (surroundings() ? surroundings() : history_.color);
    const gpu::TextureSamplerBinding textures[5] = {
        {eye, point_}, {face, point_}, {history_.color, linear_}, {rays.copies, repeat_}, {around, linear_}};
    device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures, 5);
    gpu::Buffer* const buffers[3] = {rays.records, rays.attributes ? rays.attributes : none_,
                                     rays.skinned ? rays.skinned : none_};
    device_.bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, buffers, 3);
    gpu::AccelerationStructure* const scene = rays.scene;
    device_.bind_acceleration_structures(pass, 0, &scene, 1);
    device_.push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &uniforms, sizeof uniforms);
    device_.draw(pass, 3, 1, 0, 0);
    device_.end_render_pass(pass);
    return true;
}

bool EffectChain::trace_effect_volume(gpu::CommandBuffer* cmd, const sl_shader_blob_set* ray_shader,
                                      const EffectVolumeRays& rays, const EffectVolumeUniforms& uniforms) {
    effect_volume_valid_ = false;
    if (!ready_ || !rays.soft_depth || !rays.soft_depth_sampler || !rays.scene || !rays.lights || effect_volume_failed_)
        return false;
    constexpr uint32_t vol_w = 160u * 4u; // 640 (4 tiles of 160)
    constexpr uint32_t vol_h = 90u * 8u;  // 720 (8 tiles of 90) -> 160x90x32 froxels
    if (!effect_volume_) {
        gpu::TextureDesc td{};
        td.type = gpu::TextureType::tex2d;
        td.format = half_format;
        td.usage = gpu::texture_color_target | gpu::texture_sampler;
        td.width = vol_w;
        td.height = vol_h;
        td.mip_levels = 1;
        td.samples = 1;
        td.debug_name = "effect_volume_rays";
        effect_volume_ = device_.create_texture(td);
        if (!effect_volume_) {
            effect_volume_failed_ = true;
            return false;
        }
    }
    if (!effect_volume_pipeline_) {
        if (!effect_volume_shader_ && ray_shader)
            effect_volume_shader_ = gpu::create_shader(device_, *ray_shader);
        if (!none_)
            none_ = device_.create_buffer({gpu::buffer_graphics_storage, 16, "effects none"});
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment = effect_volume_shader_;
        d.rasterizer.cull = gpu::CullMode::none;
        d.color_targets[0].format = half_format;
        d.color_target_count = 1;
        d.debug_name = "effects volume rays";
        effect_volume_pipeline_ = effect_volume_shader_ && none_ ? device_.create_pipeline(d) : nullptr;
        effect_volume_failed_ = effect_volume_pipeline_ == nullptr;
        if (effect_volume_failed_)
            return false;
    }
    gpu::DebugGroup group(device_, cmd, "effects_volume_rays");
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = effect_volume_;
    desc.color[0].load = gpu::LoadOp::dont_care;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color_count = 1;
    gpu::RenderPass* pass = device_.begin_render_pass(cmd, desc);
    if (!pass)
        return false;
    device_.bind_pipeline(pass, effect_volume_pipeline_);
    device_.set_viewport(pass, {0.0f, 0.0f, static_cast<float>(vol_w), static_cast<float>(vol_h), 0.0f, 1.0f});
    device_.set_scissor(pass, {0, 0, static_cast<int32_t>(vol_w), static_cast<int32_t>(vol_h)});
    const gpu::TextureSamplerBinding tex[1] = {{rays.soft_depth, rays.soft_depth_sampler}};
    device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, tex, 1);
    gpu::Buffer* const bufs[3] = {rays.lights, rays.cutout_records ? rays.cutout_records : none_,
                                  rays.cutout_words ? rays.cutout_words : none_};
    device_.bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, bufs, 3);
    gpu::AccelerationStructure* const scene = rays.scene;
    device_.bind_acceleration_structures(pass, 0, &scene, 1);
    device_.push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &uniforms, sizeof uniforms);
    device_.draw(pass, 3, 1, 0, 0);
    device_.end_render_pass(pass);
    effect_volume_valid_ = true;
    return true;
}

bool EffectChain::filter_reflections(gpu::CommandBuffer* cmd, gpu::Texture* result, gpu::Texture* scratch,
                                     gpu::Texture* depth, gpu::Format depth_format, gpu::Texture* eye,
                                     gpu::Texture* face, uint32_t width, uint32_t height) {
    if (!ready_ || !result || !scratch || !depth || !eye || !face || width == 0 || height == 0)
        return false;
    if (reflect_filter_depth_ != depth_format) {
        device_.release(reflect_filter_);
        reflect_filter_ = nullptr;
        reflect_filter_depth_ = depth_format;
        reflect_filter_failed_ = false;
    }
    if (reflect_filter_failed_)
        return false;
    if (!reflect_filter_) {
        if (!reflect_filter_shader_) {
            const sl_shader_blob_set* fs = sl_shader_blob_library_find(&builtin_shaders, "effects_reflect_filter.frag");
            reflect_filter_shader_ = fs ? gpu::create_shader(device_, *fs) : nullptr;
        }
        // Attach surfaces_.depth (CompareOp::greater at depth 1.0) so hardware Early-Z skips all non-reflective pixels!
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment = reflect_filter_shader_;
        d.rasterizer.cull = gpu::CullMode::none;
        d.depth_stencil.depth_test = true;
        d.depth_stencil.depth_compare = gpu::CompareOp::greater;
        d.color_targets[0].format = bloom_format;
        d.color_target_count = 1;
        d.depth_format = depth_format;
        d.debug_name = "effects reflect filter";
        reflect_filter_ = reflect_filter_shader_ ? device_.create_pipeline(d) : nullptr;
        reflect_filter_failed_ = reflect_filter_ == nullptr;
    }
    if (!reflect_filter_)
        return false;
    gpu::DebugGroup group(device_, cmd, "effects_reflect_filter");
    struct ReflectFilterUniforms {
        int32_t step_dir[2];
        int32_t high[2];
    };
    static_assert(sizeof(ReflectFilterUniforms) == 16);
    const gpu::Rect rect{0, 0, static_cast<int32_t>(width), static_cast<int32_t>(height)};
    const int32_t hx = static_cast<int32_t>(width) - 1, hy = static_cast<int32_t>(height) - 1;
    const auto run_pass = [&](gpu::Texture* dst, gpu::Texture* src, int32_t sx, int32_t sy, bool keep_depth) {
        gpu::RenderPassDesc desc{};
        desc.color[0].texture = dst;
        desc.color[0].load = gpu::LoadOp::clear;
        desc.color[0].store = gpu::StoreOp::store;
        desc.color[0].clear = {0.0f, 0.0f, 0.0f, 0.0f};
        desc.color[0].cycle = true;
        desc.color_count = 1;
        desc.depth = {depth,
                      gpu::LoadOp::load,
                      keep_depth ? gpu::StoreOp::store : gpu::StoreOp::dont_care,
                      gpu::LoadOp::dont_care,
                      gpu::StoreOp::dont_care,
                      1.0f,
                      0,
                      false,
                      0};
        gpu::RenderPass* pass = device_.begin_render_pass(cmd, desc);
        if (!pass)
            return false;
        const ReflectFilterUniforms u{{sx, sy}, {hx, hy}};
        const gpu::TextureSamplerBinding in[] = {{src, point_}, {eye, point_}, {face, point_}};
        device_.bind_pipeline(pass, reflect_filter_);
        device_.set_viewport(pass, {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 1.0f, 1.0f});
        device_.set_scissor(pass, rect);
        device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, in, 3);
        device_.push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &u, sizeof u);
        device_.draw(pass, 3, 1, 0, 0);
        device_.end_render_pass(pass);
        return true;
    };
    return run_pass(scratch, result, 1, 0, true) && run_pass(result, scratch, 0, 1, false);
}

bool EffectChain::bloom_textures(uint32_t width, uint32_t height) {
    if (bloom_width_ == width && bloom_height_ == height)
        return !bloom_failed_;
    release_bloom();
    bloom_width_ = width;
    bloom_height_ = height;
    bool made = (bright_ || (bright_ = pipeline(stage_bright, bloom_format, false))) &&
                (tent_ || (tent_ = pipeline(stage_tent, bloom_format, false))) &&
                (tent_add_ || (tent_add_ = pipeline(stage_tent, bloom_format, true)));
    uint32_t w = level_side(width), h = level_side(height);
    for (uint32_t k = 0; made && k < levels; ++k) {
        bloom_[k] = create_target(device_, bloom_format, w, h, "effects bloom");
        made = bloom_[k] != nullptr;
        w = next_side(w);
        h = next_side(h);
    }
    if (made)
        return true;
    for (gpu::Texture*& t : bloom_) {
        device_.release(t);
        t = nullptr;
    }
    bloom_failed_ = true; // at this size
    fail("the GPU sink's effects cannot make bloom's textures or pipelines: bloom is not drawn", logged_);
    return false;
}

bool EffectChain::effects_bloom_textures(uint32_t width, uint32_t height) {
    if (effects_bloom_width_ == width && effects_bloom_height_ == height)
        return !effects_bloom_failed_;
    release_effects_bloom();
    effects_bloom_width_ = width;
    effects_bloom_height_ = height;
    bool made = (hdr_bright_ || (hdr_bright_ = pipeline(stage_hdr_bright, bloom_format, false))) &&
                (tent_ || (tent_ = pipeline(stage_tent, bloom_format, false))) &&
                (tent_add_ || (tent_add_ = pipeline(stage_tent, bloom_format, true)));
    uint32_t w = level_side(width), h = level_side(height);
    for (uint32_t k = 0; made && k < levels; ++k) {
        effects_bloom_[k] = create_target(device_, bloom_format, w, h, "effects hdr bloom");
        made = effects_bloom_[k] != nullptr;
        w = next_side(w);
        h = next_side(h);
    }
    if (made)
        return true;
    for (gpu::Texture*& t : effects_bloom_) {
        device_.release(t);
        t = nullptr;
    }
    effects_bloom_failed_ = true;
    return false;
}

bool EffectChain::w_half_textures(uint32_t width, uint32_t height) {
    if (w_half_width_ == width && w_half_height_ == height)
        return !w_half_failed_;
    release_w_half();
    w_half_width_ = width;
    w_half_height_ = height;
    const uint32_t w = level_side(width), h = level_side(height);
    const uint32_t mips = pyramid_mips(w, h);
    bool made =
        (occlusion_depth_ ||
         (occlusion_depth_ = pipeline(fragment_shaders_[stage_occlusion_depth] ? stage_occlusion_depth : stage_kept_w,
                                      w_cover_format, false))) &&
        (normal_half_pipeline_ || (normal_half_pipeline_ = pipeline(stage_normal_half, full_format, false)));
    made = made && (w_half_ = create_target(device_, w_cover_format, w, h, "effects occlusion w")) != nullptr;
    made = made && (normal_half_ = create_target(device_, full_format, w, h, "effects normal half", mips)) != nullptr;
    if (made) {
        w_half_mips_ = mips;
        return true;
    }
    device_.release(w_half_);
    device_.release(normal_half_);
    w_half_ = nullptr;
    normal_half_ = nullptr;
    w_half_mips_ = 1;
    w_half_failed_ = true;
    return false;
}

bool EffectChain::occlusion_textures(uint32_t width, uint32_t height) {
    if (!w_half_textures(width, height))
        return false;
    if (occlusion_width_ == width && occlusion_height_ == height)
        return !occlusion_failed_;
    release_occlusion();
    occlusion_width_ = width;
    occlusion_height_ = height;
    const uint32_t w = level_side(width), h = level_side(height);
    bool made = (occlusion_ || (occlusion_ = pipeline(stage_occlusion, half_format, false))) &&
                (upsample_ || (upsample_ = pipeline(stage_upsample, full_format, false))) &&
                (occlusion_blur_ || (occlusion_blur_ = pipeline(stage_occlusion_blur, half_format, false))) &&
                (occlusion_temporal_ || (occlusion_temporal_ = pipeline(stage_occlusion_temporal, half_format, false)));
    for (gpu::Texture*& t : occlusion_half_)
        made = made && (t = create_target(device_, half_format, w, h, "effects occlusion")) != nullptr;
    for (gpu::Texture*& t : occlusion_kept_)
        made = made && (t = create_target(device_, half_format, w, h, "effects occlusion kept")) != nullptr;
    made = made && (occlusion_full_ = create_target(device_, full_format, width, height, "effects occlusion full"));
    if (made)
        return true;
    for (gpu::Texture*& t : occlusion_half_) {
        device_.release(t);
        t = nullptr;
    }
    for (gpu::Texture*& t : occlusion_kept_) {
        device_.release(t);
        t = nullptr;
    }
    device_.release(occlusion_full_);
    occlusion_full_ = nullptr;
    occlusion_failed_ = true; // at this size
    fail("the GPU sink's effects cannot make ambient occlusion's textures or pipelines: it is not drawn", logged_);
    return false;
}

bool EffectChain::bounce_textures(uint32_t width, uint32_t height) {
    if (!w_half_textures(width, height))
        return false;
    if (bounce_width_ == width && bounce_height_ == height)
        return !bounce_failed_;
    release_bounce();
    bounce_width_ = width;
    bounce_height_ = height;
    const uint32_t w = level_side(width), h = level_side(height);
    bool made =
        (bounce_ || (bounce_ = pipeline(stage_bounce, bloom_format, false))) &&
        (bounce_blur_ || (bounce_blur_ = pipeline(stage_bounce_blur, bloom_format, false))) &&
        (bounce_temporal_ || (bounce_temporal_ = pipeline(stage_bounce_temporal, bloom_format, false))) &&
        (bounce_upsample_ || (bounce_upsample_ = pipeline(stage_bounce_upsample, full_format, false))) &&
        (blur_both_ || (blur_both_ = pipeline(stage_blur_both, half_format, false, bloom_format))) &&
        (temporal_both_ || (temporal_both_ = pipeline(stage_temporal_both, half_format, false, bloom_format))) &&
        (upsample_both_ || (upsample_both_ = pipeline(stage_upsample_both, full_format, false, full_format)));
    for (gpu::Texture*& t : bounce_half_)
        made = made && (t = create_target(device_, bloom_format, w, h, "effects bounce")) != nullptr;
    for (gpu::Texture*& t : bounce_kept_)
        made = made && (t = create_target(device_, bloom_format, w, h, "effects bounce kept")) != nullptr;
    const uint32_t mips = pyramid_mips(w, h);
    made = made && (bounce_color_ = create_target(device_, full_format, w, h, "effects bounce color", mips)) != nullptr;
    made = made && (bounce_full_ = create_target(device_, full_format, width, height, "effects bounce full"));
    if (made)
        return true;
    for (gpu::Texture*& t : bounce_half_) {
        device_.release(t);
        t = nullptr;
    }
    for (gpu::Texture*& t : bounce_kept_) {
        device_.release(t);
        t = nullptr;
    }
    device_.release(bounce_color_);
    bounce_color_ = nullptr;
    device_.release(bounce_full_);
    bounce_full_ = nullptr;
    bounce_failed_ = true;
    fail("the GPU sink's effects cannot make bounce lighting's textures or pipelines: it is not drawn", logged_);
    return false;
}

bool EffectChain::record(gpu::CommandBuffer* cmd, const Pass& p) {
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = p.into;
    // Only the part drawn is read again, so what the rest holds does not matter; an added pass keeps what it holds.
    desc.color[0].load = p.add ? gpu::LoadOp::load : gpu::LoadOp::dont_care;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color[0].cycle = !p.add;
    desc.color_count = 1;
    if (p.into1) {
        desc.color[1].texture = p.into1;
        desc.color[1].load = p.add ? gpu::LoadOp::load : gpu::LoadOp::dont_care;
        desc.color[1].store = gpu::StoreOp::store;
        desc.color[1].cycle = !p.add;
        desc.color_count = 2;
    }
    gpu::RenderPass* pass = device_.begin_render_pass(cmd, desc);
    if (!pass) {
        fail("the GPU sink's effects cannot begin a pass: they are not drawn", logged_);
        return false;
    }
    device_.bind_pipeline(pass, p.pipeline);
    device_.set_viewport(pass, {static_cast<float>(p.rect.x), static_cast<float>(p.rect.y),
                                static_cast<float>(p.rect.width), static_cast<float>(p.rect.height), 0.0f, 1.0f});
    device_.set_scissor(pass, p.rect);
    device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, p.textures, p.texture_count);
    device_.push_uniforms(cmd, gpu::ShaderStage::fragment, 0, p.uniforms, static_cast<uint32_t>(p.uniform_size));
    device_.draw(pass, 3, 1, 0, 0);
    device_.end_render_pass(pass);
    return true;
}

bool EffectChain::draw(gpu::CommandBuffer* cmd, const Effects& effects, const Target& target, const Scene& scene) {
    drawn_ = {};
    const bool has_hdr = target.effects_hdr != nullptr;
    const uint32_t debug_view = effects.effect_params.debug_view;
    const bool debug_isolated = has_hdr && debug_view >= 2u;
    const bool scene_bloom_on = effects.bloom != SL_BLOOM_OFF && !debug_isolated;
    const bool hdr_effect_bloom_on =
        has_hdr && (effects.bloom != SL_BLOOM_OFF || effects.effect_bloom) && debug_view <= 2u;
    const bool legacy_effect_bloom_on = !has_hdr && effects.effect_bloom && target.cover != nullptr;
    const bool bloom_on = scene_bloom_on || legacy_effect_bloom_on;
    if (!bloom_on)
        release_bloom();
    if (!hdr_effect_bloom_on)
        release_effects_bloom();
    if (!effects.occlusion)
        release_occlusion();
    if (!effects.bounce)
        release_bounce();
    if (!effects.vibrancy && !has_hdr)
        release_vibrancy();
    if (!effects.occlusion && !effects.bounce)
        release_w_half();
    if (!effects.history && !effects.bounce && !target.keep_probe)
        release_history();
    const gpu::Rect& region = scene.region;
    if (!ready_ || (!effects.on() && !has_hdr) || !target.color || region.width <= 0 || region.height <= 0)
        return false;
    const DepthToW to = depth_to_w(scene.projection, scene.viewport.min_depth, scene.viewport.max_depth);
    if ((effects.occlusion || effects.bounce) && !target.depth)
        fail("the GPU cannot sample the GPU sink's depth, or resolve it as a color when multisampled: ambient "
             "occlusion and bounce lighting are not drawn",
             depth_logged_);
    const bool bloom = bloom_on && bloom_textures(target.width, target.height);
    const bool eff_bloom = hdr_effect_bloom_on && effects_bloom_textures(target.width, target.height);
    const bool occlusion = !debug_isolated && effects.occlusion && target.depth && to.valid &&
                           scene.viewport.height != 0.0f && occlusion_textures(target.width, target.height);
    const bool bounce = !debug_isolated && effects.bounce && target.depth && to.valid &&
                        scene.viewport.height != 0.0f && bounce_textures(target.width, target.height);
    const bool vibrancy = !debug_isolated && effects.vibrancy && vibrancy_textures(target.width, target.height);
    const bool hdr_resolve = has_hdr && !vibrancy && vibrancy_textures(target.width, target.height);
    if (!occlusion)
        kept_.valid = false;
    if (!bounce)
        bounce_kept_state_.valid = false;
    if (effects.history && !target.depth)
        fail("the GPU cannot sample the GPU sink's depth, or resolve it as a color when multisampled: screen-space "
             "reflections are not drawn",
             depth_logged_);
    const bool history = effects.history && target.depth && to.valid && scene.viewport.width != 0.0f &&
                         scene.viewport.height != 0.0f && history_textures(target.width, target.height);
    if (!bloom && !eff_bloom && !occlusion && !bounce && !vibrancy && !hdr_resolve && !history)
        return false;

    // The first level's part: half the region, at most most_level on its longer side.
    const auto rw = static_cast<uint32_t>(region.width), rh = static_cast<uint32_t>(region.height);
    const double scale = std::min(0.5, static_cast<double>(most_level) / std::max(rw, rh));
    const uint32_t lw = std::clamp(static_cast<uint32_t>(std::lround(rw * scale)), 1u, level_side(target.width));
    const uint32_t lh = std::clamp(static_cast<uint32_t>(std::lround(rh * scale)), 1u, level_side(target.height));
    const auto fx = static_cast<float>(region.x), fy = static_cast<float>(region.y);
    const auto top_left = [](uint32_t w, uint32_t h) {
        return gpu::Rect{0, 0, static_cast<int32_t>(w), static_cast<int32_t>(h)};
    };

    if (history) {
        gpu::DebugGroup group(device_, cmd, "effects_history");
        // The color, the region scaled to the first level's part.
        gpu::BlitDesc blit{};
        blit.source = {target.color, 0,  0, static_cast<uint32_t>(region.x), static_cast<uint32_t>(region.y), 0,
                       rw,           rh, 1};
        blit.destination = {history_.color, 0, 0, 0, 0, 0, lw, lh, 1};
        blit.filter = gpu::Filter::linear;
        blit.load = gpu::LoadOp::dont_care;
        blit.cycle = true;
        device_.blit(cmd, blit);
        // The w.
        const KeptWUniforms u = kept_w_uniforms(region, lw, lh, to);
        const gpu::TextureSamplerBinding w_in[] = {{target.depth, point_}};
        if (!record(cmd, {history_.w, top_left(lw, lh), false, kept_w_, w_in, 1, &u, sizeof u}))
            return false;
        // A clip's x/w and y/w to the kept textures' u and v: the scene's pixel by its viewport, then the region's
        // pixel scaled to the first level's.
        const gpu::Viewport& vp = scene.viewport;
        const double tw = level_side(target.width), th = level_side(target.height);
        const double su = static_cast<double>(lw) / (rw * tw), sv = static_cast<double>(lh) / (rh * th);
        history_.screen[0] = static_cast<float>(0.5 * vp.width * su);
        history_.screen[1] = static_cast<float>((vp.x - fx + 0.5 * vp.width) * su);
        history_.screen[2] = static_cast<float>(-0.5 * vp.height * sv);
        history_.screen[3] = static_cast<float>((vp.y - fy + 0.5 * vp.height) * sv);
        history_.limit[0] = static_cast<float>(0.5 / tw);
        history_.limit[1] = static_cast<float>(0.5 / th);
        history_.limit[2] = static_cast<float>((lw - 0.5) / tw);
        history_.limit[3] = static_cast<float>((lh - 0.5) / th);
        drawn_.history = true;
    }

    if (bloom) {
        gpu::DebugGroup group(device_, cmd, "effects_bloom");
        const sl_effects_tuning& t = effects.tuning;
        const gpu::TextureDesc& color = device_.texture_desc(target.color);
        BrightUniforms u{};
        u.origin[0] = fx;
        u.origin[1] = fy;
        u.ratio[0] = static_cast<float>(rw) / static_cast<float>(lw);
        u.ratio[1] = static_cast<float>(rh) / static_cast<float>(lh);
        u.low[0] = fx + 0.5f;
        u.low[1] = fy + 0.5f;
        u.high[0] = fx + static_cast<float>(rw) - 0.5f;
        u.high[1] = fy + static_cast<float>(rh) - 0.5f;
        u.texel[0] = 1.0f / static_cast<float>(color.width);
        u.texel[1] = 1.0f / static_cast<float>(color.height);
        u.threshold = t.bloom_threshold;
        u.knee = t.bloom_knee;
        u.scene_bloom = scene_bloom_on ? 1.0f : 0.0f;
        const float eff_scale = !scene_bloom_on                    ? 0.28f
                                : effects.bloom == SL_BLOOM_STRONG ? 1.25f
                                : effects.bloom == SL_BLOOM_FAINT  ? 0.50f
                                                                   : 0.80f;
        u.effect_bloom = legacy_effect_bloom_on ? eff_scale : 0.0f;
        gpu::Texture* const cover_tex = target.cover ? target.cover : target.color;
        const gpu::TextureSamplerBinding bright_in[] = {{target.color, linear_}, {cover_tex, linear_}};
        if (!record(cmd, {bloom_[0], top_left(lw, lh), false, bright_, bright_in, 2, &u, sizeof u}))
            return false;
        // Each level's part, and its texture's size.
        uint32_t w[levels], h[levels], tw[levels], th[levels];
        w[0] = lw;
        h[0] = lh;
        tw[0] = level_side(target.width);
        th[0] = level_side(target.height);
        for (uint32_t k = 1; k < levels; ++k) {
            w[k] = next_side(w[k - 1]);
            h[k] = next_side(h[k - 1]);
            tw[k] = next_side(tw[k - 1]);
            th[k] = next_side(th[k - 1]);
        }
        // Down, each level from the one above it, then up, each level's tent added to the one above it.
        const auto tent = [&](uint32_t from, uint32_t into, bool add) {
            PassUniforms p{};
            p.ratio[0] = static_cast<float>(w[from]) / static_cast<float>(w[into]);
            p.ratio[1] = static_cast<float>(h[from]) / static_cast<float>(h[into]);
            p.low[0] = p.low[1] = 0.5f;
            p.high[0] = static_cast<float>(w[from]) - 0.5f;
            p.high[1] = static_cast<float>(h[from]) - 0.5f;
            p.texel[0] = 1.0f / static_cast<float>(tw[from]);
            p.texel[1] = 1.0f / static_cast<float>(th[from]);
            p.threshold = add ? 1.35f : 0.0f; // upsample 9-tap tent radius in source texels; 0 = downsample 4-tap
            p.knee = add ? 0.72f : 0.0f;      // progressive scatter weight across pyramid octaves
            const gpu::TextureSamplerBinding in[] = {{bloom_[from], linear_}};
            return record(
                cmd, {bloom_[into], top_left(w[into], h[into]), add, add ? tent_add_ : tent_, in, 1, &p, sizeof p});
        };
        for (uint32_t k = 1; k < levels; ++k)
            if (!tent(k - 1, k, false))
                return false;
        for (uint32_t k = levels - 1; k > 0; --k)
            if (!tent(k, k - 1, true))
                return false;
        drawn_.bloom = true;
        const float strength = !scene_bloom_on                    ? std::min(t.bloom_faint * 0.75f, 0.45f)
                               : effects.bloom == SL_BLOOM_STRONG ? t.bloom_strong
                               : effects.bloom == SL_BLOOM_FAINT  ? t.bloom_faint
                                                                  : t.bloom_subtle;
        drawn_.strength = strength;
    }

    // Proposal A energy-conserving effect bloom: firefly-safe Jimenez+Karis downsample directly from linear HDR
    // effects_hdr_ (no threshold-and-add) followed by 6-level progressive tent pyramid.
    bool eff_bloom_drawn = false;
    float eff_bloom_mix = 0.0f;
    if (eff_bloom) {
        gpu::DebugGroup group(device_, cmd, "effects_hdr_bloom");
        const gpu::TextureDesc& hdesc = device_.texture_desc(target.effects_hdr);
        HdrBrightUniforms hu{};
        hu.origin[0] = fx;
        hu.origin[1] = fy;
        hu.ratio[0] = static_cast<float>(rw) / static_cast<float>(lw);
        hu.ratio[1] = static_cast<float>(rh) / static_cast<float>(lh);
        hu.low[0] = fx + 0.5f;
        hu.low[1] = fy + 0.5f;
        hu.high[0] = fx + static_cast<float>(rw) - 0.5f;
        hu.high[1] = fy + static_cast<float>(rh) - 0.5f;
        hu.texel[0] = 1.0f / static_cast<float>(std::max(hdesc.width, 1u));
        hu.texel[1] = 1.0f / static_cast<float>(std::max(hdesc.height, 1u));
        const gpu::TextureSamplerBinding h_in[] = {{target.effects_hdr, linear_}};
        if (record(cmd, {effects_bloom_[0], top_left(lw, lh), false, hdr_bright_, h_in, 1, &hu, sizeof hu})) {
            uint32_t w[levels], h[levels], tw[levels], th[levels];
            w[0] = lw;
            h[0] = lh;
            tw[0] = level_side(target.width);
            th[0] = level_side(target.height);
            for (uint32_t k = 1; k < levels; ++k) {
                w[k] = next_side(w[k - 1]);
                h[k] = next_side(h[k - 1]);
                tw[k] = next_side(tw[k - 1]);
                th[k] = next_side(th[k - 1]);
            }
            const auto eff_tent = [&](uint32_t from, uint32_t into, bool add) {
                PassUniforms p{};
                p.ratio[0] = static_cast<float>(w[from]) / static_cast<float>(w[into]);
                p.ratio[1] = static_cast<float>(h[from]) / static_cast<float>(h[into]);
                p.low[0] = p.low[1] = 0.5f;
                p.high[0] = static_cast<float>(w[from]) - 0.5f;
                p.high[1] = static_cast<float>(h[from]) - 0.5f;
                p.texel[0] = 1.0f / static_cast<float>(tw[from]);
                p.texel[1] = 1.0f / static_cast<float>(th[from]);
                p.threshold = add ? 1.35f : 0.0f;
                p.knee = add ? 0.72f : 0.0f;
                const gpu::TextureSamplerBinding in[] = {{effects_bloom_[from], linear_}};
                return record(cmd, {effects_bloom_[into], top_left(w[into], h[into]), add, add ? tent_add_ : tent_, in,
                                    1, &p, sizeof p});
            };
            bool ok = true;
            for (uint32_t k = 1; ok && k < levels; ++k)
                ok = eff_tent(k - 1, k, false);
            for (uint32_t k = levels - 1; ok && k > 0; --k)
                ok = eff_tent(k, k - 1, true);
            if (ok) {
                eff_bloom_drawn = true;
                eff_bloom_mix = effects.bloom == SL_BLOOM_STRONG   ? 0.06f
                                : effects.bloom == SL_BLOOM_SUBTLE ? 0.04f
                                                                   : 0.025f;
            }
        }
    }

    if (occlusion || bounce) {
        const sl_effects_tuning& t = effects.tuning;
        const gpu::Viewport& vp = scene.viewport;
        const sl_mat44& p = scene.projection;
        OcclusionUniforms u{};
        u.strength = t.occlusion_strength;
        u.fade = t.occlusion_fade;
        u.far = to.far;
        u.origin[0] = fx;
        u.origin[1] = fy;
        u.ratio[0] = static_cast<float>(rw) / static_cast<float>(lw);
        u.ratio[1] = static_cast<float>(rh) / static_cast<float>(lh);
        // x = (px − cx) w / fx and y = −(py − cy) w / fy, in the units the projection's x and y have.
        u.center[0] = vp.x + (1.0f + p.m[0][2] / p.m[3][2]) * vp.width * 0.5f;
        u.center[1] = vp.y + (1.0f - p.m[1][2] / p.m[3][2]) * vp.height * 0.5f;
        u.focal[0] = p.m[0][0] * vp.width * 0.5f;
        u.focal[1] = p.m[1][1] * vp.height * 0.5f;
        u.numerator = to.numerator;
        u.p32 = to.p32;
        u.p22 = to.p22;
        u.min_depth = to.min_depth;
        u.depth_scale = to.scale;
        // The w kept with the occlusion and bounce in half-float, in 4096ths of the far distance.
        u.w_unit = to.far > 0.0f ? 4096.0f / to.far : 1.0f;
        u.z_scale = 1.0f / std::fabs(to.p32);
        u.radius = t.occlusion_radius * std::fabs(vp.height);
        u.low[0] = region.x;
        u.low[1] = region.y;
        u.high[0] = region.x + region.width - 1;
        u.high[1] = region.y + region.height - 1;
        u.half_high[0] = static_cast<int32_t>(lw) - 1;
        u.half_high[1] = static_cast<int32_t>(lh) - 1;
        u.max_mip = w_half_mips_ > 0 ? w_half_mips_ - 1u : 0u;
        u.world_radius = scene.world_meter > 0.0f ? scene.world_meter * 0.72f * (t.occlusion_radius / 0.04f) : 0.0f;
        // Shared half-res w, plane-aware normal, and mip pyramids computed once for both AO and bounce lighting.
        {
            gpu::DebugGroup group(device_, cmd, "effects_w_half");
            const gpu::TextureSamplerBinding w_in[] = {{target.depth, point_}};
            const KeptWUniforms ku = kept_w_uniforms(region, lw, lh, to);
            const bool gathers = fragment_shaders_[stage_occlusion_depth] != nullptr;
            if (!record(cmd, {w_half_, top_left(lw, lh), false, occlusion_depth_, w_in, 1,
                              gathers ? static_cast<const void*>(&u) : &ku, gathers ? sizeof u : sizeof ku}))
                return false;
            const gpu::TextureSamplerBinding n_in[] = {{w_half_, point_}};
            if (!record(cmd, {normal_half_, top_left(lw, lh), false, normal_half_pipeline_, n_in, 1, &u, sizeof u}))
                return false;
            if (bounce)
                blit_pyramid(device_, cmd, normal_half_, lw, lh, w_half_mips_, gpu::Filter::linear);
        }
        const OcclusionUniforms u_base = u;
        double clip[4][4];
        clip_from_world(p, scene.view, clip);

        const bool fuse_both = occlusion && bounce && blur_both_ && temporal_both_ && upsample_both_;
        if (occlusion) {
            gpu::DebugGroup group(device_, cmd, "effects_gtao");
            const gpu::TextureSamplerBinding estimate_in[] = {{w_half_, point_}, {normal_half_, point_}};
            if (!record(cmd, {occlusion_half_[0], top_left(lw, lh), false, occlusion_, estimate_in, 2, &u, sizeof u}))
                return false;
            if (!fuse_both) {
                // The occlusion the last present kept, blended in where the view continues.
                TemporalUniforms tu{};
                const bool keep = kept_.valid && scene.continues &&
                                  reproject_rows(kept_.clip_from_world, kept_.to_texel, scene.view, u.center, u.focal,
                                                 to.p32, tu.reproject);
                // The blurs, across into the second texture and down back into the first, keep to the half-size part.
                u.low[0] = u.low[1] = 0;
                u.high[0] = static_cast<int32_t>(lw) - 1;
                u.high[1] = static_cast<int32_t>(lh) - 1;
                for (uint32_t pass = 0; pass < 2; ++pass) {
                    u.step[0] = pass == 0 ? 1 : 0;
                    u.step[1] = pass == 0 ? 0 : 1;
                    const gpu::TextureSamplerBinding blur_in[] = {{occlusion_half_[pass], point_}};
                    if (!record(cmd, {occlusion_half_[pass ^ 1], top_left(lw, lh), false, occlusion_blur_, blur_in, 1,
                                      &u, sizeof u}))
                        return false;
                }
                // The blend with the kept occlusion, into the texture the last present did not write; with none kept,
                // this present's alone, which the next one blends with.
                std::memcpy(tu.origin, u.origin, sizeof tu.origin);
                std::memcpy(tu.ratio, u.ratio, sizeof tu.ratio);
                tu.low[0] = region.x;
                tu.low[1] = region.y;
                tu.high[0] = region.x + region.width - 1;
                tu.high[1] = region.y + region.height - 1;
                std::memcpy(tu.half_high, u.half_high, sizeof tu.half_high);
                std::memcpy(tu.history_high, kept_.high, sizeof tu.history_high);
                tu.w_unit = u.w_unit;
                tu.history_unit = kept_.w_unit;
                tu.keep = keep ? occlusion_keep : 0.0f;
                const uint32_t into = keep ? kept_.index ^ 1u : 0u;
                const gpu::TextureSamplerBinding temporal_in[] = {{occlusion_half_[0], point_},
                                                                  {occlusion_kept_[into ^ 1u], point_}};
                kept_.valid = false;
                if (!record(cmd, {occlusion_kept_[into], top_left(lw, lh), false, occlusion_temporal_, temporal_in, 2,
                                  &tu, sizeof tu}))
                    return false;
                // Kept with its camera, and its clip's x / w and y / w to its texels: the pixel by the viewport, then
                // the texel whose footprint's center that is.
                const double sx = u.ratio[0], sy = u.ratio[1];
                kept_.valid = true;
                kept_.index = into;
                std::memcpy(kept_.clip_from_world, clip, sizeof clip);
                kept_.to_texel[0] = 0.5 * vp.width / sx;
                kept_.to_texel[1] = (vp.x + 0.5 * vp.width - fx) / sx - 0.5;
                kept_.to_texel[2] = -0.5 * vp.height / sy;
                kept_.to_texel[3] = (vp.y + 0.5 * vp.height - fy) / sy - 0.5;
                std::memcpy(kept_.high, u.half_high, sizeof kept_.high);
                kept_.w_unit = u.w_unit;
                // The upsample, over the region at the target's size: half-size texels a pixel. Without a cover, its
                // slot holds the depth, which it does not read.
                u.ratio[0] = static_cast<float>(lw) / static_cast<float>(rw);
                u.ratio[1] = static_cast<float>(lh) / static_cast<float>(rh);
                u.mode = target.cover ? 1u : 0u;
                const gpu::TextureSamplerBinding upsample_in[] = {{target.depth, point_},
                                                                  {occlusion_kept_[into], point_},
                                                                  {target.cover ? target.cover : target.depth, point_},
                                                                  {target.color, point_}};
                if (!record(cmd, {occlusion_full_, region, false, upsample_, upsample_in, 4, &u, sizeof u}))
                    return false;
            }
            drawn_.occlusion = true;
        }

        if (bounce) {
            gpu::DebugGroup group(device_, cmd, "effects_bounce");
            // Prefiltered half-res scene color: reuse history_.color when already blitted this frame, else blit into
            // bounce_color_ so SSGI taps never shimmer on sub-pixel edges.
            gpu::Texture* const bounce_src = drawn_.history ? history_.color : bounce_color_;
            if (!drawn_.history) {
                gpu::BlitDesc blit{};
                blit.source = {target.color, 0,  0, static_cast<uint32_t>(region.x), static_cast<uint32_t>(region.y), 0,
                               rw,           rh, 1};
                blit.destination = {bounce_color_, 0, 0, 0, 0, 0, lw, lh, 1};
                blit.filter = gpu::Filter::linear;
                blit.load = gpu::LoadOp::dont_care;
                blit.cycle = true;
                device_.blit(cmd, blit);
            }
            const gpu::TextureDesc& color_desc = device_.texture_desc(bounce_src);
            const uint32_t bounce_mips = std::min(w_half_mips_, color_desc.mip_levels);
            blit_pyramid(device_, cmd, bounce_src, lw, lh, bounce_mips, gpu::Filter::linear);
            const float z_sign = to.p32 < 0.0f ? -1.0f : 1.0f;
            const sl_mat34& vm = scene.view;
            BounceUniforms bu{};
            bu.world_x[0] = vm.m[0][0];
            bu.world_x[1] = vm.m[1][0];
            bu.world_x[2] = vm.m[2][0] * z_sign;
            bu.world_y[0] = vm.m[0][1];
            bu.world_y[1] = vm.m[1][1];
            bu.world_y[2] = vm.m[2][1] * z_sign;
            bu.world_z[0] = vm.m[0][2];
            bu.world_z[1] = vm.m[1][2];
            bu.world_z[2] = vm.m[2][2] * z_sign;
            std::memcpy(bu.origin, u_base.origin, sizeof bu.origin);
            std::memcpy(bu.ratio, u_base.ratio, sizeof bu.ratio);
            std::memcpy(bu.center, u_base.center, sizeof bu.center);
            std::memcpy(bu.focal, u_base.focal, sizeof bu.focal);
            bu.color_texel[0] = 1.0f / static_cast<float>(std::max(color_desc.width, 1u));
            bu.color_texel[1] = 1.0f / static_cast<float>(std::max(color_desc.height, 1u));
            bu.w_unit = u_base.w_unit;
            bu.z_scale = u_base.z_scale;
            bu.radius = u_base.radius;
            bu.far_w = scene.world_meter > 0.0f && u_base.far > 0.0f ? std::min(u_base.far, 55.0f * scene.world_meter)
                                                                     : u_base.far;
            bu.fade = 0.55f;
            bu.strength = 1.0f;
            std::memcpy(bu.low, u_base.low, sizeof bu.low);
            std::memcpy(bu.high, u_base.high, sizeof bu.high);
            std::memcpy(bu.half_high, u_base.half_high, sizeof bu.half_high);
            gpu::Texture* const around = surroundings();
            if (around && (irradiance_dirty_ || !irradiance_valid_))
                convolve_irradiance(cmd, around, !scene.continues, false);
            gpu::Texture* const irr_tex = around && irradiance_valid_ ? irradiance_[irradiance_at_] : nullptr;
            bu.probe_side = irr_tex ? 16.0f : 0.0f;
            bu.max_mip = bounce_mips > 0 ? bounce_mips - 1u : 0u;
            const gpu::TextureSamplerBinding est_in[] = {{w_half_, point_},
                                                         {bounce_src, linear_},
                                                         {irr_tex ? irr_tex : bounce_src, linear_},
                                                         {normal_half_, linear_}};
            {
                gpu::DebugGroup est_group(device_, cmd, "effects_bounce_est");
                if (!record(cmd, {bounce_half_[0], top_left(lw, lh), false, bounce_, est_in, 4, &bu, sizeof bu}))
                    return false;
            }
            // Pre-temporal stride-1 joint depth-plane + normal-aware bilateral blur: removes per-pixel dithering
            // without over-flattening the 3x3 variance clamp before temporal accumulation. The wider stride-2 À-Trous
            // pass runs after temporal accumulation (SVGF-style) so history stays responsive and disocclusions stay
            // smooth without boiling on motion.
            OcclusionUniforms ub = u_base;
            ub.low[0] = ub.low[1] = 0;
            ub.high[0] = static_cast<int32_t>(lw) - 1;
            ub.high[1] = static_cast<int32_t>(lh) - 1;
            if (fuse_both) {
                gpu::DebugGroup blur_group(device_, cmd, "effects_blur_both");
                for (uint32_t pass = 0; pass < 2; ++pass) {
                    ub.step[0] = pass == 0 ? 1 : 0;
                    ub.step[1] = pass == 0 ? 0 : 1;
                    const gpu::TextureSamplerBinding blur_in[] = {
                        {occlusion_half_[pass], point_}, {bounce_half_[pass], point_}, {normal_half_, point_}};
                    if (!record(cmd, {occlusion_half_[pass ^ 1], top_left(lw, lh), false, blur_both_, blur_in, 3, &ub,
                                      sizeof ub, bounce_half_[pass ^ 1]}))
                        return false;
                }
            } else {
                gpu::DebugGroup blur_group(device_, cmd, "effects_bounce_blur");
                for (uint32_t pass = 0; pass < 2; ++pass) {
                    ub.step[0] = pass == 0 ? 1 : 0;
                    ub.step[1] = pass == 0 ? 0 : 1;
                    const gpu::TextureSamplerBinding blur_in[] = {{bounce_half_[pass], point_}, {normal_half_, point_}};
                    if (!record(cmd, {bounce_half_[pass ^ 1], top_left(lw, lh), false, bounce_blur_, blur_in, 2, &ub,
                                      sizeof ub}))
                        return false;
                }
            }
            // Temporal accumulation (fused MRT when both histories match).
            TemporalUniforms btu{};
            const bool bkeep = bounce_kept_state_.valid && scene.continues &&
                               reproject_rows(bounce_kept_state_.clip_from_world, bounce_kept_state_.to_texel,
                                              scene.view, u_base.center, u_base.focal, to.p32, btu.reproject);
            TemporalUniforms otu{};
            const bool okeep = fuse_both && kept_.valid && scene.continues &&
                               reproject_rows(kept_.clip_from_world, kept_.to_texel, scene.view, u_base.center,
                                              u_base.focal, to.p32, otu.reproject);
            const bool same_history =
                fuse_both && okeep == bkeep &&
                (!okeep || (kept_.w_unit == bounce_kept_state_.w_unit && kept_.high[0] == bounce_kept_state_.high[0] &&
                            kept_.high[1] == bounce_kept_state_.high[1] &&
                            std::memcmp(kept_.clip_from_world, bounce_kept_state_.clip_from_world,
                                        sizeof kept_.clip_from_world) == 0));
            const uint32_t binto = bkeep ? bounce_kept_state_.index ^ 1u : 0u;
            const uint32_t ointo = okeep ? kept_.index ^ 1u : 0u;
            std::memcpy(btu.origin, u_base.origin, sizeof btu.origin);
            std::memcpy(btu.ratio, u_base.ratio, sizeof btu.ratio);
            btu.low[0] = region.x;
            btu.low[1] = region.y;
            btu.high[0] = region.x + region.width - 1;
            btu.high[1] = region.y + region.height - 1;
            std::memcpy(btu.half_high, u_base.half_high, sizeof btu.half_high);
            std::memcpy(btu.history_high, bounce_kept_state_.high, sizeof btu.history_high);
            btu.w_unit = u_base.w_unit;
            btu.history_unit = bounce_kept_state_.w_unit;
            bounce_kept_state_.valid = false;
            if (same_history) {
                btu.keep = okeep ? occlusion_keep : 0.0f;
                btu.pad = bkeep ? bounce_keep : 0.0f;
                const gpu::TextureSamplerBinding temp_in[] = {{occlusion_half_[0], point_},
                                                              {occlusion_kept_[ointo ^ 1u], point_},
                                                              {bounce_half_[0], point_},
                                                              {bounce_kept_[binto ^ 1u], point_}};
                kept_.valid = false;
                gpu::DebugGroup temp_group(device_, cmd, "effects_temporal_both");
                if (!record(cmd, {occlusion_kept_[ointo], top_left(lw, lh), false, temporal_both_, temp_in, 4, &btu,
                                  sizeof btu, bounce_kept_[binto]}))
                    return false;
            } else {
                if (fuse_both) {
                    std::memcpy(otu.origin, u_base.origin, sizeof otu.origin);
                    std::memcpy(otu.ratio, u_base.ratio, sizeof otu.ratio);
                    otu.low[0] = region.x;
                    otu.low[1] = region.y;
                    otu.high[0] = region.x + region.width - 1;
                    otu.high[1] = region.y + region.height - 1;
                    std::memcpy(otu.half_high, u_base.half_high, sizeof otu.half_high);
                    std::memcpy(otu.history_high, kept_.high, sizeof otu.history_high);
                    otu.w_unit = u_base.w_unit;
                    otu.history_unit = kept_.w_unit;
                    otu.keep = okeep ? occlusion_keep : 0.0f;
                    const gpu::TextureSamplerBinding otemp_in[] = {{occlusion_half_[0], point_},
                                                                   {occlusion_kept_[ointo ^ 1u], point_}};
                    kept_.valid = false;
                    if (!record(cmd, {occlusion_kept_[ointo], top_left(lw, lh), false, occlusion_temporal_, otemp_in, 2,
                                      &otu, sizeof otu}))
                        return false;
                }
                btu.keep = bkeep ? bounce_keep : 0.0f;
                const gpu::TextureSamplerBinding btemp_in[] = {{bounce_half_[0], point_},
                                                               {bounce_kept_[binto ^ 1u], point_}};
                gpu::DebugGroup temp_group(device_, cmd, "effects_bounce_temp");
                if (!record(cmd, {bounce_kept_[binto], top_left(lw, lh), false, bounce_temporal_, btemp_in, 2, &btu,
                                  sizeof btu}))
                    return false;
            }
            const double bsx = u_base.ratio[0], bsy = u_base.ratio[1];
            bounce_kept_state_.valid = true;
            bounce_kept_state_.index = binto;
            std::memcpy(bounce_kept_state_.clip_from_world, clip, sizeof clip);
            bounce_kept_state_.to_texel[0] = 0.5 * vp.width / bsx;
            bounce_kept_state_.to_texel[1] = (vp.x + 0.5 * vp.width - fx) / bsx - 0.5;
            bounce_kept_state_.to_texel[2] = -0.5 * vp.height / bsy;
            bounce_kept_state_.to_texel[3] = (vp.y + 0.5 * vp.height - fy) / bsy - 0.5;
            std::memcpy(bounce_kept_state_.high, u_base.half_high, sizeof bounce_kept_state_.high);
            bounce_kept_state_.w_unit = u_base.w_unit;
            if (fuse_both) {
                kept_ = bounce_kept_state_;
                kept_.index = ointo;
            }
            // Post-temporal stride-2 À-Trous blur (bounce_kept_[binto] -> bounce_half_[1] -> bounce_half_[0]) leaves
            // clean unblurred history in bounce_kept_[binto] while smoothing disocclusions and wide indirect gradients.
            {
                gpu::DebugGroup blur_group(device_, cmd, "effects_bounce_post_blur");
                ub.step[0] = 2;
                ub.step[1] = 0;
                const gpu::TextureSamplerBinding h_in[] = {{bounce_kept_[binto], point_}, {normal_half_, point_}};
                if (!record(cmd, {bounce_half_[1], top_left(lw, lh), false, bounce_blur_, h_in, 2, &ub, sizeof ub}))
                    return false;
                ub.step[0] = 0;
                ub.step[1] = 2;
                const gpu::TextureSamplerBinding v_in[] = {{bounce_half_[1], point_}, {normal_half_, point_}};
                if (!record(cmd, {bounce_half_[0], top_left(lw, lh), false, bounce_blur_, v_in, 2, &ub, sizeof ub}))
                    return false;
            }
            // Depth-aware plane-preserving upsample and linear-space albedo modulation; fused with occlusion when both
            // are active.
            ub.ratio[0] = static_cast<float>(lw) / static_cast<float>(rw);
            ub.ratio[1] = static_cast<float>(lh) / static_cast<float>(rh);
            ub.mode = target.cover ? 1u : 0u;
            if (fuse_both) {
                const gpu::TextureSamplerBinding up_in[] = {{target.depth, point_},
                                                            {occlusion_kept_[ointo], point_},
                                                            {bounce_half_[0], point_},
                                                            {target.cover ? target.cover : target.depth, point_},
                                                            {target.color, point_}};
                gpu::DebugGroup up_group(device_, cmd, "effects_upsample_both");
                if (!record(cmd,
                            {occlusion_full_, region, false, upsample_both_, up_in, 5, &ub, sizeof ub, bounce_full_}))
                    return false;
            } else {
                const gpu::TextureSamplerBinding up_in[] = {{target.depth, point_},
                                                            {bounce_half_[0], point_},
                                                            {target.cover ? target.cover : target.depth, point_},
                                                            {target.color, point_}};
                gpu::DebugGroup up_group(device_, cmd, "effects_bounce_up");
                if (!record(cmd, {bounce_full_, region, false, bounce_upsample_, up_in, 4, &ub, sizeof ub}))
                    return false;
            }
            drawn_.bounce = true;
        }
    }
    drawn_.region = region;
    drawn_.level_width = lw;
    drawn_.level_height = lh;
    if (vibrancy) {
        gpu::DebugGroup group(device_, cmd, "effects_vibrancy");
        VibrancyUniforms vu{};
        vu.origin[0] = fx;
        vu.origin[1] = fy;
        vu.bloom_ratio[0] = static_cast<float>(lw) / static_cast<float>(rw);
        vu.bloom_ratio[1] = static_cast<float>(lh) / static_cast<float>(rh);
        vu.bloom_high[0] = static_cast<float>(lw) - 0.5f;
        vu.bloom_high[1] = static_cast<float>(lh) - 0.5f;
        gpu::Texture* const any_bloom = drawn_.bloom ? bloom_[0] : (eff_bloom_drawn ? effects_bloom_[0] : nullptr);
        if (any_bloom) {
            const gpu::TextureDesc& bdesc = device_.texture_desc(any_bloom);
            vu.bloom_texel[0] = 1.0f / static_cast<float>(std::max(bdesc.width, 1u));
            vu.bloom_texel[1] = 1.0f / static_cast<float>(std::max(bdesc.height, 1u));
        }
        vu.bloom_strength = drawn_.strength;
        vu.flags = (drawn_.occlusion ? 1u : 0u) | (drawn_.bounce ? 2u : 0u) | (drawn_.bloom ? 4u : 0u) |
                   (has_hdr ? 8u : 0u) | (eff_bloom_drawn ? 16u : 0u) | (effects.effect_params.no_dither ? 32u : 0u);
        vu.eff_bloom_mix = eff_bloom_mix;
        const gpu::TextureSamplerBinding vib_in[] = {
            {target.color, point_},
            {drawn_.occlusion ? occlusion_full_ : target.color, point_},
            {drawn_.bounce ? bounce_full_ : target.color, point_},
            {drawn_.bloom ? bloom_[0] : target.color, linear_},
            {has_hdr ? target.effects_hdr : target.color, point_},
            {eff_bloom_drawn ? effects_bloom_[0] : target.color, linear_},
        };
        if (record(cmd, {vibrancy_full_, region, false, vibrancy_, vib_in, 6, &vu, sizeof vu}))
            drawn_.vibrancy = true;
    } else if (hdr_resolve) {
        gpu::DebugGroup group(device_, cmd, "effects_hdr_resolve");
        HdrResolveUniforms ru{};
        ru.origin[0] = fx;
        ru.origin[1] = fy;
        ru.bloom_ratio[0] = static_cast<float>(lw) / static_cast<float>(rw);
        ru.bloom_ratio[1] = static_cast<float>(lh) / static_cast<float>(rh);
        ru.bloom_high[0] = static_cast<float>(lw) - 0.5f;
        ru.bloom_high[1] = static_cast<float>(lh) - 0.5f;
        gpu::Texture* const any_bloom = drawn_.bloom ? bloom_[0] : (eff_bloom_drawn ? effects_bloom_[0] : nullptr);
        if (any_bloom) {
            const gpu::TextureDesc& bdesc = device_.texture_desc(any_bloom);
            ru.bloom_texel[0] = 1.0f / static_cast<float>(std::max(bdesc.width, 1u));
            ru.bloom_texel[1] = 1.0f / static_cast<float>(std::max(bdesc.height, 1u));
        }
        ru.bloom_strength = drawn_.strength;
        ru.eff_bloom_mix = eff_bloom_mix;
        ru.flags = (drawn_.occlusion ? 1u : 0u) | (drawn_.bounce ? 2u : 0u) | (drawn_.bloom ? 4u : 0u) |
                   (eff_bloom_drawn ? 8u : 0u) | (effects.effect_params.no_dither ? 16u : 0u);
        ru.debug_view = debug_view;
        const gpu::TextureSamplerBinding res_in[] = {
            {target.color, point_},
            {drawn_.occlusion ? occlusion_full_ : target.color, point_},
            {drawn_.bounce ? bounce_full_ : target.color, point_},
            {drawn_.bloom ? bloom_[0] : target.color, linear_},
            {target.effects_hdr, point_},
            {eff_bloom_drawn ? effects_bloom_[0] : target.color, linear_},
        };
        if (record(cmd, {vibrancy_full_, region, false, hdr_resolve_, res_in, 6, &ru, sizeof ru}))
            drawn_.vibrancy = true;
    }
    return true;
}

gpu::GraphicsPipeline* EffectChain::ensure_composite(uint32_t which, const Attachments& a) {
    Composite& made = composites_[which];
    if (!made.pipeline || !(made.made_for == a)) {
        if (made.made_for == a && made.failed)
            return nullptr;
        device_.release(made.pipeline);
        const bool is_occlusion = which == 1;
        const bool is_bounce = which == 2;
        const bool is_vibrancy = which == 3;
        gpu::GraphicsPipelineDesc d{};
        d.vertex = vertex_shader_;
        d.fragment =
            fragment_shaders_[is_occlusion ? stage_occlusion_composite
                                           : (is_bounce ? stage_bounce_composite
                                                        : (is_vibrancy ? stage_vibrancy_composite : stage_composite))];
        d.rasterizer.cull = gpu::CullMode::none;
        gpu::ColorTarget& c = d.color_targets[0];
        c.format = a.color;
        c.blend = true;
        c.src_color =
            is_occlusion ? gpu::BlendFactor::zero
                         : ((is_bounce || is_vibrancy) ? gpu::BlendFactor::one : gpu::BlendFactor::one_minus_dst_color);
        c.dst_color = is_occlusion  ? gpu::BlendFactor::src_color
                      : is_vibrancy ? gpu::BlendFactor::src_alpha
                                    : gpu::BlendFactor::one;
        c.color_op = gpu::BlendOp::add;
        c.src_alpha = gpu::BlendFactor::zero;
        c.dst_alpha = gpu::BlendFactor::one;
        c.alpha_op = gpu::BlendOp::add;
        d.color_target_count = 1;
        for (const gpu::Format f : {a.motion, a.depth_color, a.cover})
            if (f != gpu::Format::invalid) {
                d.color_targets[d.color_target_count].format = f;
                d.color_targets[d.color_target_count++].write_mask = gpu::write_none;
            }
        d.depth_format = a.depth;
        d.samples = a.samples;
        d.debug_name = is_occlusion  ? "effects occlusion composite"
                       : is_bounce   ? "effects bounce composite"
                       : is_vibrancy ? "effects vibrancy composite"
                                     : "effects composite";
        made.pipeline = device_.create_pipeline(d);
        made.made_for = a;
        made.failed = made.pipeline == nullptr;
        if (!made.pipeline) {
            fail("the GPU sink's effects cannot make their composite's pipeline: they are not drawn",
                 composite_logged_);
            return nullptr;
        }
    }
    return made.pipeline;
}

bool EffectChain::prepare_effects_hdr_flush(gpu::CommandBuffer* cmd, gpu::Texture* color, gpu::Texture* effects_hdr,
                                            const gpu::Rect& region, uint32_t width, uint32_t height, bool no_dither,
                                            uint32_t debug_view, bool overlay_debug) {
    if (!ready_ || !color || !effects_hdr || region.width <= 0 || region.height <= 0)
        return false;
    if (!vibrancy_textures(width, height))
        return false;
    HdrResolveUniforms ru{};
    ru.origin[0] = static_cast<float>(region.x);
    ru.origin[1] = static_cast<float>(region.y);
    ru.flags = (no_dither ? 16u : 0u) | (overlay_debug ? 32u : 0u);
    ru.debug_view = debug_view;
    const gpu::TextureSamplerBinding res_in[] = {
        {color, point_}, {color, point_}, {color, point_}, {color, linear_}, {effects_hdr, point_}, {color, linear_},
    };
    return record(cmd, {vibrancy_full_, region, false, hdr_resolve_, res_in, 6, &ru, sizeof ru});
}

bool EffectChain::composite_effects_hdr_flush(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, const Attachments& a,
                                              const gpu::Rect& r) {
    (void)cmd;
    if (!vibrancy_full_)
        return false;
    gpu::GraphicsPipeline* const p = ensure_composite(3, a);
    if (!p)
        return false;
    const gpu::TextureSamplerBinding vibrancy_in[] = {{vibrancy_full_, point_}};
    device_.bind_pipeline(pass, p);
    device_.set_viewport(pass, {static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.width),
                                static_cast<float>(r.height), 0.0f, 1.0f});
    device_.set_scissor(pass, r);
    device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, vibrancy_in, 1);
    device_.draw(pass, 3, 1, 0, 0);
    return true;
}

bool EffectChain::composite(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, const Attachments& a) {
    if (!drawn_.bloom && !drawn_.occlusion && !drawn_.bounce && !drawn_.vibrancy)
        return false; // nothing to composite, the kept scene alone or nothing
    const auto ensure = [&](uint32_t which) -> gpu::GraphicsPipeline* { return ensure_composite(which, a); };
    const gpu::Rect& r = drawn_.region;
    bool drew = false;
    // When vibrancy is drawn, effects_vibrancy already folded AO, bounce, bloom, and vibrancy into a single fused
    // MSAA-preserving affine transform (offset + scale * raw_c): execute 1 MSAA composite pass instead of 4!
    if (drawn_.vibrancy) {
        if (gpu::GraphicsPipeline* p = ensure(3)) {
            const gpu::TextureSamplerBinding vibrancy_in[] = {{vibrancy_full_, point_}};
            device_.bind_pipeline(pass, p);
            device_.set_viewport(pass, {static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.width),
                                        static_cast<float>(r.height), 0.0f, 1.0f});
            device_.set_scissor(pass, r);
            device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, vibrancy_in, 1);
            device_.draw(pass, 3, 1, 0, 0);
            return true;
        }
    }
    if (drawn_.occlusion) {
        if (gpu::GraphicsPipeline* p = ensure(1)) {
            const gpu::TextureSamplerBinding occlusion_in[] = {{occlusion_full_, point_}};
            device_.bind_pipeline(pass, p);
            device_.set_viewport(pass, {static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.width),
                                        static_cast<float>(r.height), 0.0f, 1.0f});
            device_.set_scissor(pass, r);
            device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, occlusion_in, 1);
            device_.draw(pass, 3, 1, 0, 0);
            drew = true;
        }
    }
    if (drawn_.bounce) {
        if (gpu::GraphicsPipeline* p = ensure(2)) {
            const gpu::TextureSamplerBinding bounce_in[] = {{bounce_full_, point_}};
            device_.bind_pipeline(pass, p);
            device_.set_viewport(pass, {static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.width),
                                        static_cast<float>(r.height), 0.0f, 1.0f});
            device_.set_scissor(pass, r);
            device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, bounce_in, 1);
            device_.draw(pass, 3, 1, 0, 0);
            drew = true;
        }
    }
    if (drawn_.bloom) {
        if (gpu::GraphicsPipeline* p = ensure(0)) {
            CompositeUniforms u{};
            u.origin[0] = static_cast<float>(r.x);
            u.origin[1] = static_cast<float>(r.y);
            u.ratio[0] = static_cast<float>(drawn_.level_width) / static_cast<float>(r.width);
            u.ratio[1] = static_cast<float>(drawn_.level_height) / static_cast<float>(r.height);
            u.high[0] = static_cast<float>(drawn_.level_width) - 0.5f;
            u.high[1] = static_cast<float>(drawn_.level_height) - 0.5f;
            const gpu::TextureDesc& level = device_.texture_desc(bloom_[0]);
            u.texel[0] = 1.0f / static_cast<float>(level.width);
            u.texel[1] = 1.0f / static_cast<float>(level.height);
            u.strength = drawn_.strength;
            const gpu::TextureSamplerBinding bloom_in[] = {{bloom_[0], linear_}};
            device_.bind_pipeline(pass, p);
            device_.set_viewport(pass, {static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.width),
                                        static_cast<float>(r.height), 0.0f, 1.0f});
            device_.set_scissor(pass, r);
            device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, bloom_in, 1);
            device_.push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &u, sizeof u);
            device_.draw(pass, 3, 1, 0, 0);
            drew = true;
        }
    }
    return drew;
}

} // namespace sonar::render
