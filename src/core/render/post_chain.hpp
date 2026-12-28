// SPDX-License-Identifier: GPL-3.0-or-later
// The GPU sink's post chain (render.h, sl_render_set_post): draws the main target into each window's letterbox through
// an optional antialias, an upscale and an optional sharpen, in place of the swapchain's linear blit. The GPU sink
// makes one on its device and calls it from its overlay's draw_image.
//
// Antialiasing. SMAA (smaa_edges.frag, smaa_weights.frag, smaa_blend.frag; the first two at the ultra preset too,
// as smaa_edges_ultra.frag and smaa_weights_ultra.frag) antialiases the main target at its own size, into textures
// of that size kept while it is on, with SMAA's area and search textures, uploaded on first use. It runs at each
// window's present, so two windows antialias the same image twice.
//
// Upscales. Point, bilinear, sharp bilinear, area and bicubic are upscale.frag's filters; FSR 1 is fsr_easu.frag,
// which only upscales: a letterbox smaller than the target in either axis takes area instead. So does every
// upscale while the target is supersampled (set()'s average), which is what averages it down.
//
// Sharpening. RCAS (fsr_rcas.frag) reads the upscale at the letterbox's size, so a chain that sharpens upscales
// into a texture of that size first. Those are kept by size, the 4 used last, and released when sharpening stops.
//
// Failures. Shaders, pipelines (made per stage and window format, on first use), textures and render passes the
// device cannot make leave the window to the swapchain's blit, logged once. Main thread.
#pragma once

#include <gpu/types.hpp>
#include <sonar/render.h>

#include <cstdint>

namespace sonar {
struct Letterbox;
}
namespace sonar::gpu {
class Device;
}

namespace sonar::render {

class PostChain {
  public:
    // The fragment shaders, by Stage; with fullscreen.vert.
    static constexpr const char* fragment_names[] = {
        "upscale.frag",    "fsr_easu.frag",         "fsr_rcas.frag",           "smaa_edges.frag", "smaa_weights.frag",
        "smaa_blend.frag", "smaa_edges_ultra.frag", "smaa_weights_ultra.frag", "post_hdr.frag"};

    explicit PostChain(gpu::Device& device) : device_(device) {}
    PostChain(const PostChain&) = delete;
    PostChain& operator=(const PostChain&) = delete;
    // Releases every object; the device must still exist.
    ~PostChain();

    // Creates the shaders and the sampler. False, logged, when the device cannot: draw() then draws nothing.
    bool init();
    // Takes a checked post chain (valid_post), for the next draw(). With average, a supersampled target's, a
    // letterbox smaller than the image in either axis is drawn by area whatever the chain's upscale is.
    void set(const sl_post_desc& post, bool average);
    // Sets the display's SDR white (for the unboosted UI/HUD overlay) and the game's HDR tuning (paper white, peak
    // brightness, contrast [0..1], saturation [0..1]).
    void set_hdr_params(float paper_white, float peak_nits, float ui_paper_white = 0.0f, float contrast = 0.35f,
                        float saturation = 0.25f) {
        hdr_paper_white_ = paper_white;
        hdr_peak_nits_ = peak_nits;
        hdr_ui_paper_white_ = ui_paper_white > 0.0f ? ui_paper_white : paper_white;
        hdr_contrast_ = contrast;
        hdr_saturation_ = saturation;
    }
    // SDR rgba8_unorm overlay target (width x height) used in HDR mode so the 2D HUD and Sonarlib UI render in sRGB
    // and composite onto target at exact paper white with zero HDR expansion; null on failure.
    gpu::Texture* hdr_overlay_target(uint32_t width, uint32_t height);
    void release_hdr_overlay();
    // Premultiplied-alpha composites an SDR rgba8_unorm overlay onto an HDR swapchain target at exact paper white.
    bool composite_hdr_overlay(gpu::CommandBuffer* cmd, gpu::Texture* overlay, gpu::Texture* target, uint32_t width,
                               uint32_t height, gpu::HdrMode hdr);
    // Records drawing image into target, a window image of width x height pixels, with black bars, in cmd: into the
    // letterbox of an image of box_width x box_height, the image's own size or, for the drawn region of a target below
    // its render scale, the target's. False when it draws nothing, leaving it to the swapchain or the sink: draws() is
    // false, or the device cannot make what it needs.
    bool draw(gpu::CommandBuffer* cmd, gpu::Texture* image, uint32_t box_width, uint32_t box_height,
              gpu::Texture* target, uint32_t width, uint32_t height, gpu::HdrMode hdr = gpu::HdrMode::none);
    // Whether draw() would draw an image of image_width x image_height so: the chain antialiases, sharpens,
    // outputs HDR, averages a supersampled target or upscales other than bilinearly, and the letterbox is not empty.
    bool draws(uint32_t image_width, uint32_t image_height, uint32_t box_width, uint32_t box_height, uint32_t width,
               uint32_t height, gpu::HdrMode hdr = gpu::HdrMode::none) const;

  private:
    enum Stage : uint32_t {
        stage_upscale,
        stage_easu,
        stage_rcas,
        stage_smaa_edges,
        stage_smaa_weights,
        stage_smaa_blend,
        stage_smaa_edges_ultra,
        stage_smaa_weights_ultra,
        stage_hdr,
        stage_count
    };
    static constexpr uint32_t format_count = static_cast<uint32_t>(gpu::Format::count);
    static constexpr uint32_t intermediate_count = 4;

    struct Intermediate {
        gpu::Texture* texture = nullptr;
        uint32_t width = 0, height = 0;
        uint64_t used = 0; // the draw that used it last
    };

    // SMAA's textures, of the main target's size.
    struct Smaa {
        gpu::Texture* edges = nullptr;
        gpu::Texture* weights = nullptr;
        gpu::Texture* output = nullptr;
        uint32_t width = 0, height = 0;
    };

    // One fullscreen draw of a stage into rect of into, cleared first; uniforms go to fragment uniform buffer 0.
    struct Pass {
        gpu::Texture* into;
        gpu::Rect rect;
        gpu::Color clear;
        gpu::GraphicsPipeline* pipeline;
        gpu::Texture* const* textures; // bound with the chain's sampler, from fragment slot 0
        uint32_t texture_count;
        const void* uniforms;
        uint32_t uniform_size;
    };

    // The upscale an image of image_width x image_height takes into a letterbox: EASU only upscales, and a
    // supersampled target is averaged down whatever the upscale.
    sl_upscale upscale_into(uint32_t image_width, uint32_t image_height, const Letterbox& box) const;
    // The stage's pipeline for a target of the format, made on first use; null when it cannot be made.
    gpu::GraphicsPipeline* pipeline(Stage stage, gpu::Format format);
    gpu::GraphicsPipeline* hdr_overlay_pipeline(gpu::Format format);
    // A texture of width x height to upscale or sharpen into (different from avoid when set); null on failure.
    gpu::Texture* intermediate(uint32_t width, uint32_t height, gpu::Texture* avoid = nullptr);
    void release_intermediates();
    // SMAA's textures for an image of width x height, made or remade as needed; false when they cannot be made.
    bool smaa_textures(uint32_t width, uint32_t height);
    // Uploads SMAA's area and search textures in cmd the first time; false when they cannot be made.
    bool smaa_lookups(gpu::CommandBuffer* cmd);
    void release_smaa();
    // Records the pass in cmd, for a draw into the window image target; false, logged, when it cannot begin.
    bool record(gpu::CommandBuffer* cmd, gpu::Texture* target, const Pass& pass);
    // Logs the message the first time only.
    void fail(const char* message);

    gpu::Device& device_;
    gpu::Shader* vertex_shader_ = nullptr;
    gpu::Shader* fragment_shaders_[stage_count] = {};
    gpu::Sampler* sampler_ = nullptr; // linear, clamped
    bool ready_ = false;              // init() succeeded
    gpu::GraphicsPipeline* pipelines_[stage_count][format_count] = {};
    bool pipeline_failed_[stage_count][format_count] = {};
    gpu::GraphicsPipeline* hdr_overlay_pipelines_[format_count] = {};
    bool hdr_overlay_pipeline_failed_[format_count] = {};
    gpu::Texture* hdr_overlay_ = nullptr;
    uint32_t hdr_overlay_width_ = 0, hdr_overlay_height_ = 0;
    Intermediate intermediates_[intermediate_count];
    Smaa smaa_;
    gpu::Texture* smaa_area_ = nullptr;   // SMAA's AreaTex, RG8
    gpu::Texture* smaa_search_ = nullptr; // SMAA's SearchTex, R8
    bool smaa_lookups_failed_ = false;
    uint64_t draws_ = 0;
    sl_post_desc post_{};
    float hdr_paper_white_ = 220.0f;
    float hdr_peak_nits_ = 800.0f;
    float hdr_ui_paper_white_ = 220.0f;
    float hdr_contrast_ = 0.35f;
    float hdr_saturation_ = 0.25f;
    bool average_ = false; // set()'s
    bool failed_logged_ = false;
};

} // namespace sonar::render
