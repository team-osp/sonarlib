// SPDX-License-Identifier: GPL-3.0-or-later
// The GPU sink's effects (render.h, sl_render_set_bloom and sl_render_set_ambient_occlusion): bloom and ambient
// occlusion, drawn into the main target once a present at its effect point, between the game's scene and its 2D. The
// GPU sink makes one on its device; record_main_pass ends the main pass at the point, calls draw(), begins the pass
// again and calls composite().
//
// Bloom. The bright pass (effects_bright.frag) draws the scene's pixels into the first of 6 levels, half their size
// and at most 1280 pixels on the longer side, each level half the one before; each level is the one above it
// through a 9-tap tent (effects_tent.frag), and from the last up each level's tent is added to the one above it.
//
// Ambient occlusion, at the first level's size: each texel the w of the nearest surface among the main depth's pixels
// it covers (effects_occlusion_depth.frag), ground-truth ambient occlusion from it (effects_occlusion.frag), a
// depth-aware blur across and one down (effects_occlusion_blur.frag), the blend with what the last present kept at the
// same surfaces (effects_occlusion_temporal.frag), then an upsample to the target's size (effects_upsample.frag), which
// blends the nearest half-size texels whose w is near the pixel's, or all of them where none is, and keeps from the
// darkening what the main target's cover marks as hidden by see-through layers. Where the GPU cannot gather the depth
// (GLES 3.0), each texel's w is that of the pixel under its center, as the kept scene's is (effects_kept_w.frag).
//
// The occlusion kept over presents. Each present keeps its occlusion and the camera it was drawn from; the next one
// that continues the scene view (sl_resolved_frame::view_history) takes 85% of it at each surface the last one saw at
// the same w, reprojected by the two cameras, and the rest its own. The estimator's pattern is the same at every
// present, so a view that holds still draws the same occlusion. A present with no kept occlusion, as the first, the
// first after a cut or after the occlusion was off or its textures made again, draws its own alone.
//
// The kept scene (17k.3), which the next present's screen-space reflections read: the scene's color, blitted to the
// first level's size, and its w (effects_kept_w.frag), 0 where nothing was drawn. The march through it
// (effects_reflect.frag, march()), at half the main target's size, for the reflective surfaces the GPU sink's surface
// pass drew; its shader and pipeline are made at its first call.
//
// The kept surroundings (17k.5, reflections.hpp, Surroundings), which the march reads where it leaves a share: two
// textures of their faces, rgba16_float, made at the first update (surround()) and released with the kept scene, each
// update drawn from the kept scene and the other (effects_surround.frag).
//
// The composite is drawn in the main pass over the scene's pixels: with bloom alone, its first level, added to the
// color (effects_composite.frag); with the occlusion, the bloom's first level, if drawn, as the color, added, and the
// occlusion as the alpha, which the blend multiplies the target by (effects_occlusion_composite.frag).
//
// Textures. Made at the first draw with an effect on, for the target's size at its ceiling, and again when it
// changes; below the ceiling the passes draw into their top-left part. An effect turned off releases its own, the
// kept scene at release_history().
//
// Failures. Shaders, pipelines and textures the device cannot make leave the effect undrawn, logged once. Main
// thread.
#pragma once

#include "render/effects.hpp"
#include "render/reflections.hpp"
#include "render/sink.hpp"

#include <gpu/types.hpp>
#include <sonar/base/shader_blob.h>
#include <sonar/render.h>

#include <cstddef>
#include <cstdint>

namespace sonar::gpu {
class Device;
}

namespace sonar::render {

class EffectChain {
  public:
    // The fragment shaders, by Stage; with fullscreen.vert.
    static constexpr const char* fragment_names[] = {
        "effects_bright.frag",           "effects_tent.frag",
        "effects_kept_w.frag",           "effects_occlusion_depth.frag",
        "effects_normal_half.frag",      "effects_occlusion.frag",
        "effects_occlusion_blur.frag",   "effects_occlusion_temporal.frag",
        "effects_upsample.frag",         "effects_bounce.frag",
        "effects_bounce_blur.frag",      "effects_bounce_temporal.frag",
        "effects_bounce_upsample.frag",  "effects_blur_both.frag",
        "effects_temporal_both.frag",    "effects_upsample_both.frag",
        "effects_vibrancy.frag",         "effects_vibrancy_composite.frag",
        "effects_composite.frag",        "effects_occlusion_composite.frag",
        "effects_bounce_composite.frag", "effects_hdr_bright.frag",
        "effects_hdr_resolve.frag"};

    explicit EffectChain(gpu::Device& device) : device_(device) {}
    EffectChain(const EffectChain&) = delete;
    EffectChain& operator=(const EffectChain&) = delete;
    // Releases every object; the device must still exist.
    ~EffectChain();

    // Creates the shaders and samplers. False, logged, when the device cannot: draw() then draws nothing.
    bool init();

    // The main target the effects read, as the main pass leaves it at the point.
    struct Target {
        gpu::Texture* color;    // resolved
        gpu::Texture* depth;    // sampled, or its resolved color; null: no occlusion, logged once
        gpu::Texture* cover;    // the see-through layers' marks, which keep the occlusion off them; null: none
        uint32_t width, height; // its size at its ceiling, which the textures are made for
        gpu::Texture* effects_hdr = nullptr; // optional resolved rgba16_float premul HDR effects accumulation buffer
        bool keep_probe = false;             // keep probe surroundings/irradiance alive when improved_effects is active
    };
    // The scene view, as the sink drew it.
    struct Scene {
        gpu::Rect region;         // its pixels in the target
        gpu::Viewport viewport;   // mapped
        sl_mat44 projection;      // widened for the display
        sl_mat34 view;            // its eye from the world
        bool continues;           // the view the last present showed, with no cut: the occlusion it kept is blended in
        float world_meter = 0.0f; // world units per meter (0 when unset), caps distant sky/backdrop bounce fade
    };
    // Records the passes before the composite in cmd, outside any pass, and keeps what the composite draws. False
    // when it draws nothing: both effects off or undrawable, or the scene's pixels empty.
    bool draw(gpu::CommandBuffer* cmd, const Effects& effects, const Target& target, const Scene& scene);
    // What draw() drew last.
    bool drew_bloom() const { return drawn_.bloom; }
    bool drew_occlusion() const { return drawn_.occlusion; }
    bool drew_bounce() const { return drawn_.bounce; }
    bool drew_history() const { return drawn_.history; }

    // The scene kept for the next present's reflections, as draw() left it when drew_history().
    struct History {
        gpu::Texture* color = nullptr; // rgba16_float, read linearly
        gpu::Texture* w = nullptr;     // r32_float, the scene's w, 0 where nothing was drawn; read by its texels
        float screen[4] = {};          // (sx, ox, sy, oy): u = x/w sx + ox and v = y/w sy + oy of the scene's clip
        float limit[4] = {};           // u and v low, then high, of the part drawn
    };
    const History& history() const { return history_; }
    // The clamped samplers the kept textures are read with.
    gpu::Sampler* linear_sampler() const { return linear_; }
    gpu::Sampler* point_sampler() const { return point_; }

    // The main pass's attachments, which the composite's pipeline is made for.
    struct Attachments {
        gpu::Format color = gpu::Format::invalid;
        gpu::Format motion = gpu::Format::invalid;      // invalid: none
        gpu::Format depth_color = gpu::Format::invalid; // invalid: none
        gpu::Format cover = gpu::Format::invalid;       // invalid: none
        gpu::Format depth = gpu::Format::invalid;
        uint32_t samples = 1;
        bool operator==(const Attachments&) const = default;
    };
    // After a draw() that drew, records the composite into pass, the main pass begun again on the target. False,
    // logged once, when its pipeline cannot be made.
    bool composite(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, const Attachments& attachments);
    // Releases bloom's and the occlusion's textures: both effects are off.
    void release_textures();
    // Releases the kept scene's, and the surroundings': screen-space reflections are off.
    void release_history();
    // Drops the unboosted effect irradiance cache when improved_effects turns off so re-enabling snaps cleanly.
    void invalidate_effect_irradiance() {
        effect_irradiance_valid_ = false;
        effect_irradiance_dirty_ = true;
    }
    // Records the surroundings' update (effects_surround.frag) in cmd, outside any pass, from the scene history() keeps
    // and the surroundings before it, which then stand in their place. False, logged once, when it cannot be drawn:
    // nothing kept, or their textures, shader, pipeline or pass cannot be made, the surroundings then as they were.
    bool surround(gpu::CommandBuffer* cmd, const SurroundUniforms& uniforms);
    // Packs one rendered face (0..5) of the live 6-face environment probe into its tile of the back surroundings atlas
    // (effects_probe_pack.frag), flipping it to live when finish_cube is true. When cut is true on finish_cube, drops
    // prior irradiance and bounce history so the next frame takes the fresh probe at full weight.
    bool pack_probe_face(gpu::CommandBuffer* cmd, uint32_t face, gpu::Texture* color, gpu::Texture* depth,
                         bool depth_sampled, float near_plane, float far_plane, bool finish_cube, bool cut = false);
    // Packs one rendered face (0..5) of the sky-only environment probe (SL_DRAW_CLASS_SKY) into sky_surround_, used
    // by march_rays() so TLAS ray misses never sample foreground props, foliage, or glowing effects from the
    // camera-centered full-scene probe.
    bool pack_sky_face(gpu::CommandBuffer* cmd, uint32_t face, gpu::Texture* color, float far_plane, bool finish_cube);
    // The surroundings the last update drew, which march() reads; null where there are none.
    gpu::Texture* surroundings() const { return surround_valid_ ? surround_[surround_at_] : nullptr; }
    // The sky-only surroundings the last probe drew, which march_rays() reads on miss; null where there are none.
    gpu::Texture* sky_surroundings() const { return sky_surround_valid_ ? sky_surround_ : nullptr; }
    // The pre-convolved 3x2 linear hemispherical irradiance atlas (effects_probe_irradiance.frag); null when unready.
    gpu::Texture* irradiance() const { return irradiance_valid_ ? irradiance_[irradiance_at_] : nullptr; }
    // Unboosted physical cosine-weighted 3x2 linear irradiance atlas for Stage 3 effects; null when unready.
    gpu::Texture* effect_irradiance() const {
        return effect_irradiance_valid_ ? effect_irradiance_[effect_irradiance_at_] : nullptr;
    }
    // Decoupled 160x90x32 (4x8 tiled 640x720 rg16_float) RT visibility volume (V_key, V_pt) for Stage 3 effects.
    gpu::Texture* effect_volume() const { return effect_volume_valid_ ? effect_volume_ : nullptr; }
    struct EffectVolumeUniforms {
        float eye_map[4];
        float depth_a[4];
        float depth_b[4];
        float depth_c[4];
        float volume_cfg[4];
        float world_x[4];
        float world_y[4];
        float world_z[4];
        float ray_lift[4];
        float ray_toward[4];
        float ray_across[4];
        float ray_up[4];
        float disc[4][4];
    };
    struct EffectVolumeRays {
        gpu::Texture* soft_depth = nullptr;
        gpu::Sampler* soft_depth_sampler = nullptr;
        gpu::Buffer* lights = nullptr;
        gpu::Buffer* cutout_records = nullptr;
        gpu::Buffer* cutout_words = nullptr;
        gpu::AccelerationStructure* scene = nullptr;
    };
    bool trace_effect_volume(gpu::CommandBuffer* cmd, const sl_shader_blob_set* ray_shader,
                             const EffectVolumeRays& rays, const EffectVolumeUniforms& uniforms);
    void invalidate_effect_volume() { effect_volume_valid_ = false; }
    // Updates the pre-convolved irradiance atlases from the latest surroundings cube before the main pass draws.
    bool update_irradiance(gpu::CommandBuffer* cmd, bool cut, bool for_bounce, bool for_effects);
    // Mid-frame or post-effects HDR flush (before a subtractive draw, view copy, or post-effects HUD): prepares affine
    // resolve into vibrancy_full_ outside a render pass, then composites into the resumed main pass.
    bool prepare_effects_hdr_flush(gpu::CommandBuffer* cmd, gpu::Texture* color, gpu::Texture* effects_hdr,
                                   const gpu::Rect& region, uint32_t width, uint32_t height, bool no_dither,
                                   uint32_t debug_view = 0u, bool overlay_debug = false);
    bool composite_effects_hdr_flush(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, const Attachments& attachments,
                                     const gpu::Rect& region);
    // Records the march (effects_reflect.frag) in cmd, outside any pass, into the top-left width x height of `into`,
    // rgba16_float, cleared to 0 first: for each texel the surface pass covered in depth, its surfaces' eye position
    // and face at that texel of eye and face, through the scene history() keeps, and the surroundings() where the
    // uniforms say they are kept. False, logged once, when it cannot be drawn: nothing kept, or its shader, pipeline
    // or pass cannot be made, `into` then not drawn.
    bool march(gpu::CommandBuffer* cmd, gpu::Texture* into, gpu::Texture* depth, gpu::Format depth_format,
               gpu::Texture* eye, gpu::Texture* face, uint32_t width, uint32_t height, const MarchUniforms& uniforms);
    // What the rays' reflections read besides the march's textures (M6 step 17m.1): the scene of rays' top level, the
    // draws' hit records, the traced meshes' attributes and the skinned positions (render/ray_scene.hpp; null: none,
    // a buffer of none bound in its place), and the textures' small copies (render/hit_textures.hpp).
    struct ReflectRays {
        gpu::AccelerationStructure* scene = nullptr;
        gpu::Buffer* records = nullptr;
        gpu::Buffer* attributes = nullptr;
        gpu::Buffer* skinned = nullptr;
        gpu::Texture* copies = nullptr;
    };
    // As march(), each texel's reflected ray traced through the scene of rays instead (effects_reflect_rays.frag,
    // ray_shader the ray shaders' set of it), its hit shaded by its draw's record and its miss read from the
    // surroundings where they saw its direction, else from the kept scene, with a share of 1. False, logged once, when
    // it cannot be drawn, `into` then not drawn.
    bool march_rays(gpu::CommandBuffer* cmd, const sl_shader_blob_set* ray_shader, gpu::Texture* into,
                    gpu::Texture* depth, gpu::Format depth_format, gpu::Texture* eye, gpu::Texture* face,
                    uint32_t width, uint32_t height, const ReflectRays& rays, const RayReflectUniforms& uniforms);
    // Runs a 2-pass separable roughness-adaptive joint depth/normal bilateral filter on half-res reflections
    // (effects_reflect_filter.frag) using scratch as intermediate and the surface pass's depth for hardware Early-Z
    // rejection of non-reflective pixels, leaving smooth, edge-respecting reflections in result before mipmap gen.
    bool filter_reflections(gpu::CommandBuffer* cmd, gpu::Texture* result, gpu::Texture* scratch, gpu::Texture* depth,
                            gpu::Format depth_format, gpu::Texture* eye, gpu::Texture* face, uint32_t width,
                            uint32_t height);

  private:
    enum Stage : uint32_t {
        stage_bright,
        stage_tent,
        stage_kept_w,
        stage_occlusion_depth,
        stage_normal_half,
        stage_occlusion,
        stage_occlusion_blur,
        stage_occlusion_temporal,
        stage_upsample,
        stage_bounce,
        stage_bounce_blur,
        stage_bounce_temporal,
        stage_bounce_upsample,
        stage_blur_both,
        stage_temporal_both,
        stage_upsample_both,
        stage_vibrancy,
        stage_vibrancy_composite,
        stage_composite,
        stage_occlusion_composite,
        stage_bounce_composite,
        stage_hdr_bright,
        stage_hdr_resolve,
        stage_count
    };
    static constexpr uint32_t levels = 6;

    // One fullscreen draw into rect of `into`.
    struct Pass {
        gpu::Texture* into;
        gpu::Rect rect;
        bool add; // added to what it holds (the tent's way up), else drawn over it
        gpu::GraphicsPipeline* pipeline;
        const gpu::TextureSamplerBinding* textures;
        uint32_t texture_count;
        const void* uniforms;
        size_t uniform_size;
        gpu::Texture* into1 = nullptr; // optional second MRT color target
    };
    // What the composite draws, as draw() left it.
    struct Drawn {
        bool bloom = false, occlusion = false, bounce = false, vibrancy = false, history = false;
        float strength = 0.0f;
        gpu::Rect region{};
        uint32_t level_width = 0, level_height = 0; // the first level's part drawn
    };

    gpu::GraphicsPipeline* pipeline(Stage stage, gpu::Format format, bool add,
                                    gpu::Format format1 = gpu::Format::invalid);
    // The textures for a target of width x height, made or made again; false, logged, when they cannot be.
    bool bloom_textures(uint32_t width, uint32_t height);
    bool effects_bloom_textures(uint32_t width, uint32_t height);
    bool w_half_textures(uint32_t width, uint32_t height);
    bool occlusion_textures(uint32_t width, uint32_t height);
    bool bounce_textures(uint32_t width, uint32_t height);
    bool vibrancy_textures(uint32_t width, uint32_t height);
    bool history_textures(uint32_t width, uint32_t height);
    void release_bloom();
    void release_effects_bloom();
    void release_w_half();
    void release_occlusion();
    void release_bounce();
    void release_vibrancy();
    bool convolve_irradiance(gpu::CommandBuffer* cmd, gpu::Texture* around, bool cut, bool physical_unboosted);
    gpu::GraphicsPipeline* ensure_composite(uint32_t which, const Attachments& a);
    bool record(gpu::CommandBuffer* cmd, const Pass& pass);
    void fail(const char* message, bool& logged);

    gpu::Device& device_;
    gpu::Shader* vertex_shader_ = nullptr;
    gpu::Shader* fragment_shaders_[stage_count] = {};
    gpu::Sampler* linear_ = nullptr; // clamped
    gpu::Sampler* point_ = nullptr;  // clamped
    bool ready_ = false;
    // The passes' pipelines: bright and tent into rgba16_float, the tent added too; the kept scene's w into
    // r32_float; the occlusion's w and the share of each texel its surface covers into rg32_float; the occlusion and
    // its blur and its blend with the kept one into rg16_float; the upsample into r8_unorm.
    gpu::GraphicsPipeline* bright_ = nullptr;
    gpu::GraphicsPipeline* tent_ = nullptr;
    gpu::GraphicsPipeline* tent_add_ = nullptr;
    gpu::GraphicsPipeline* kept_w_ = nullptr;
    gpu::GraphicsPipeline* occlusion_depth_ = nullptr;
    gpu::GraphicsPipeline* normal_half_pipeline_ = nullptr;
    gpu::GraphicsPipeline* occlusion_ = nullptr;
    gpu::GraphicsPipeline* occlusion_blur_ = nullptr;
    gpu::GraphicsPipeline* occlusion_temporal_ = nullptr;
    gpu::GraphicsPipeline* upsample_ = nullptr;
    gpu::GraphicsPipeline* bounce_ = nullptr;
    gpu::GraphicsPipeline* bounce_blur_ = nullptr;
    gpu::GraphicsPipeline* bounce_temporal_ = nullptr;
    gpu::GraphicsPipeline* bounce_upsample_ = nullptr;
    gpu::GraphicsPipeline* blur_both_ = nullptr;
    gpu::GraphicsPipeline* temporal_both_ = nullptr;
    gpu::GraphicsPipeline* upsample_both_ = nullptr;
    gpu::GraphicsPipeline* vibrancy_ = nullptr;
    gpu::GraphicsPipeline* hdr_bright_ = nullptr;
    gpu::GraphicsPipeline* hdr_resolve_ = nullptr;
    // The composites, for made_for's attachments: bloom alone's (0), occlusion's multiply (1), bounce's add (2),
    // vibrancy's affine blend (3).
    struct Composite {
        gpu::GraphicsPipeline* pipeline = nullptr;
        Attachments made_for{};
        bool failed = false; // for made_for
    };
    Composite composites_[4];
    // The textures, for a target of width_ x height_.
    gpu::Texture* bloom_[levels] = {};
    uint32_t bloom_width_ = 0, bloom_height_ = 0;
    gpu::Texture* effects_bloom_[levels] = {};
    uint32_t effects_bloom_width_ = 0, effects_bloom_height_ = 0;
    bool effects_bloom_failed_ = false;
    gpu::Texture* w_half_ = nullptr;
    gpu::Texture* normal_half_ = nullptr;
    uint32_t w_half_mips_ = 1;
    uint32_t w_half_width_ = 0, w_half_height_ = 0;
    bool w_half_failed_ = false;
    gpu::Texture* occlusion_half_[2] = {};
    gpu::Texture* occlusion_full_ = nullptr;
    // The occlusion kept over presents, each present's blend into the one the last did not write.
    gpu::Texture* occlusion_kept_[2] = {};
    uint32_t occlusion_width_ = 0, occlusion_height_ = 0;
    gpu::Texture* bounce_half_[2] = {};
    gpu::Texture* bounce_kept_[2] = {};
    gpu::Texture* bounce_color_ = nullptr;
    gpu::Texture* bounce_full_ = nullptr;
    uint32_t bounce_width_ = 0, bounce_height_ = 0;
    bool bounce_failed_ = false;
    gpu::Texture* vibrancy_full_ = nullptr;
    uint32_t vibrancy_width_ = 0, vibrancy_height_ = 0;
    bool vibrancy_failed_ = false;
    // What the last present kept in occlusion_kept_[kept_.index], and where it was drawn from: its scene view's clip
    // from the world, its clip's x / w and y / w to its texels (x = to_texel[0] x/w + to_texel[1], y likewise), its
    // part's last texel and the unit its w is kept in.
    struct KeptOcclusion {
        bool valid = false;
        uint32_t index = 0;
        double clip_from_world[4][4] = {};
        double to_texel[4] = {};
        int32_t high[2] = {};
        float w_unit = 0.0f;
    };
    KeptOcclusion kept_;
    KeptOcclusion bounce_kept_state_;
    History history_;
    uint32_t history_width_ = 0, history_height_ = 0;
    bool bloom_failed_ = false, occlusion_failed_ = false, history_failed_ = false; // logged, for their sizes
    Drawn drawn_;
    // The march's shader and its pipeline, for march_depth_'s depth.
    gpu::Shader* march_shader_ = nullptr;
    gpu::GraphicsPipeline* march_ = nullptr;
    gpu::Format march_depth_ = gpu::Format::invalid;
    bool march_failed_ = false; // for march_depth_
    // The rays' shader, pipeline (for rays_depth_'s depth), the copies' sampler, linear and repeated, and the buffer of
    // none.
    gpu::Shader* rays_shader_ = nullptr;
    gpu::GraphicsPipeline* rays_ = nullptr;
    gpu::Format rays_depth_ = gpu::Format::invalid;
    bool rays_failed_ = false; // for rays_depth_
    // Roughness-adaptive joint bilateral reflection filter (effects_reflect_filter.frag).
    gpu::Shader* reflect_filter_shader_ = nullptr;
    gpu::GraphicsPipeline* reflect_filter_ = nullptr;
    gpu::Format reflect_filter_depth_ = gpu::Format::invalid;
    bool reflect_filter_failed_ = false;
    gpu::Sampler* repeat_ = nullptr;
    gpu::Buffer* none_ = nullptr;
    // The surroundings' two textures, the last update's at surround_at_, and their update's shader and pipeline.
    gpu::Texture* surround_[2] = {};
    uint32_t surround_at_ = 0;
    bool surround_valid_ = false;
    // Sky-only 3x2 probe atlas for ray-traced reflection misses (zero foreground parallax leaks).
    gpu::Texture* sky_surround_ = nullptr;
    bool sky_surround_valid_ = false;
    gpu::Shader* surround_shader_ = nullptr;
    gpu::GraphicsPipeline* surround_pipeline_ = nullptr;
    bool surround_failed_ = false;
    // The live 6-face probe packer (effects_probe_pack.frag) and its pre-convolved irradiance atlas.
    gpu::Shader* probe_pack_shader_ = nullptr;
    gpu::GraphicsPipeline* probe_pack_pipeline_ = nullptr;
    bool probe_pack_failed_ = false;
    gpu::Texture* irradiance_[2] = {};
    uint32_t irradiance_at_ = 0;
    gpu::Texture* effect_irradiance_[2] = {};
    uint32_t effect_irradiance_at_ = 0;
    gpu::Shader* irradiance_shader_ = nullptr;
    gpu::GraphicsPipeline* irradiance_pipeline_ = nullptr;
    bool irradiance_failed_ = false;
    bool irradiance_dirty_ = true;
    bool irradiance_valid_ = false;
    bool effect_irradiance_dirty_ = true;
    bool effect_irradiance_valid_ = false;
    // Decoupled 160x90x32 (640x720 4x8 tiled rg16_float) RT effect visibility volume (effects_volume_rays.frag).
    gpu::Texture* effect_volume_ = nullptr;
    gpu::Shader* effect_volume_shader_ = nullptr;
    gpu::GraphicsPipeline* effect_volume_pipeline_ = nullptr;
    bool effect_volume_failed_ = false;
    bool effect_volume_valid_ = false;
    bool logged_ = false, depth_logged_ = false, composite_logged_ = false;
};

} // namespace sonar::render
