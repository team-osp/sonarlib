// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/post_chain.hpp"

#include "runtime/swapchain_target.hpp"

#include <gpu/device.hpp>

#include <sonar/log.h>
#include <sonar/shaders/builtin_shaders.hpp>

#include <AreaTex.h>
#include <SearchTex.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

namespace sonar::render {
namespace {

// upscale.frag's filters.
enum Filter : uint32_t { filter_point, filter_bilinear, filter_sharp_bilinear, filter_area, filter_bicubic };

// upscale.frag's Upscale.
struct UpscaleUniforms {
    uint32_t mode;
    uint32_t pad[3];
    float source[2];
    float output[2];
    float prescale[2];
    float pad2[2];
};
static_assert(sizeof(UpscaleUniforms) == 48);

// fsr_easu.frag's Easu.
struct EasuUniforms {
    float scale[2];
    float offset[2];
    float source[2];
    float output[2];
};
static_assert(sizeof(EasuUniforms) == 32);

// fsr_rcas.frag's Rcas.
struct RcasUniforms {
    float sharpness;
    float pad[3];
    float source[2];
    float pad2[2];
};
static_assert(sizeof(RcasUniforms) == 32);

// smaa.hlsli's Smaa: SMAA_RT_METRICS.
struct SmaaUniforms {
    float metrics[4];
};
static_assert(sizeof(SmaaUniforms) == 16);

// post_hdr.frag's Hdr.
struct HdrUniforms {
    uint32_t mode;
    float paper_white;
    float peak_nits;
    float overlay_mode;
    float source[2];
    float contrast;
    float saturation;
};
static_assert(sizeof(HdrUniforms) == 32);

constexpr const char* pipeline_names[] = {"post upscale",
                                          "post fsr1",
                                          "post rcas",
                                          "post smaa edges",
                                          "post smaa weights",
                                          "post smaa blend",
                                          "post smaa edges ultra",
                                          "post smaa weights ultra",
                                          "post hdr"};
static_assert(std::size(pipeline_names) == std::size(PostChain::fragment_names));
constexpr gpu::Format intermediate_format = gpu::Format::rgba8_unorm;
constexpr gpu::Format smaa_edges_format = gpu::Format::rg8_unorm;
constexpr gpu::Color black = {0.0f, 0.0f, 0.0f, 1.0f};
constexpr gpu::Color zero = {0.0f, 0.0f, 0.0f, 0.0f}; // SMAA's edges and weights, alpha too

gpu::Texture* create_target(gpu::Device& device, gpu::Format format, uint32_t width, uint32_t height,
                            const char* name) {
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = format;
    desc.usage = gpu::texture_color_target | gpu::texture_sampler;
    desc.width = width;
    desc.height = height;
    desc.debug_name = name;
    return device.create_texture(desc);
}

Filter filter(sl_upscale upscale) {
    switch (upscale) {
    case SL_UPSCALE_POINT: return filter_point;
    case SL_UPSCALE_SHARP_BILINEAR: return filter_sharp_bilinear;
    case SL_UPSCALE_AREA: return filter_area;
    case SL_UPSCALE_BICUBIC: return filter_bicubic;
    default: return filter_bilinear;
    }
}

} // namespace

PostChain::~PostChain() {
    release_hdr_overlay();
    release_intermediates();
    release_smaa();
    device_.release(smaa_area_);
    device_.release(smaa_search_);
    for (gpu::GraphicsPipeline* p : hdr_overlay_pipelines_)
        device_.release(p);
    for (auto& stage : pipelines_)
        for (gpu::GraphicsPipeline* p : stage)
            device_.release(p);
    device_.release(sampler_);
    for (gpu::Shader* s : fragment_shaders_)
        device_.release(s);
    device_.release(vertex_shader_);
}

bool PostChain::init() {
    const sl_shader_blob_set* vs = sl_shader_blob_library_find(&builtin_shaders, "fullscreen.vert");
    vertex_shader_ = vs ? gpu::create_shader(device_, *vs) : nullptr;
    bool made = vertex_shader_ != nullptr;
    for (uint32_t i = 0; i < stage_count; ++i) {
        const sl_shader_blob_set* fs = sl_shader_blob_library_find(&builtin_shaders, fragment_names[i]);
        fragment_shaders_[i] = fs ? gpu::create_shader(device_, *fs) : nullptr;
        made = made && fragment_shaders_[i];
    }
    gpu::SamplerDesc sampler{};
    sampler.min_filter = sampler.mag_filter = gpu::Filter::linear;
    sampler.address_u = sampler.address_v = sampler.address_w = gpu::AddressMode::clamp_to_edge;
    sampler.debug_name = "post";
    sampler_ = device_.create_sampler(sampler);
    ready_ = made && sampler_;
    if (!ready_)
        SL_ERROR("render", "the GPU sink's post chain cannot create its shaders or sampler: windows show the target "
                           "bilinear");
    return ready_;
}

void PostChain::set(const sl_post_desc& post, bool average) {
    post_ = post;
    average_ = average;
    if (post_.sharpen == SL_SHARPEN_NONE)
        release_intermediates();
    if (post_.antialias == SL_ANTIALIAS_NONE)
        release_smaa();
}

void PostChain::fail(const char* message) {
    if (!failed_logged_)
        SL_WARN("render", "%s", message);
    failed_logged_ = true;
}

gpu::GraphicsPipeline* PostChain::pipeline(Stage stage, gpu::Format format) {
    const auto f = static_cast<uint32_t>(format);
    if (format == gpu::Format::invalid || f >= format_count || pipeline_failed_[stage][f])
        return nullptr;
    if (pipelines_[stage][f])
        return pipelines_[stage][f];
    gpu::GraphicsPipelineDesc d{};
    d.vertex = vertex_shader_;
    d.fragment = fragment_shaders_[stage];
    d.rasterizer.cull = gpu::CullMode::none;
    d.color_targets[0].format = format;
    d.color_target_count = 1;
    d.debug_name = pipeline_names[stage];
    pipelines_[stage][f] = device_.create_pipeline(d);
    if (!pipelines_[stage][f]) {
        pipeline_failed_[stage][f] = true;
        fail("the GPU sink's post chain cannot create a pipeline for a window's format: it shows the target bilinear");
    }
    return pipelines_[stage][f];
}

gpu::GraphicsPipeline* PostChain::hdr_overlay_pipeline(gpu::Format format) {
    const auto f = static_cast<uint32_t>(format);
    if (format == gpu::Format::invalid || f >= format_count || hdr_overlay_pipeline_failed_[f])
        return nullptr;
    if (hdr_overlay_pipelines_[f])
        return hdr_overlay_pipelines_[f];
    gpu::GraphicsPipelineDesc d{};
    d.vertex = vertex_shader_;
    d.fragment = fragment_shaders_[stage_hdr];
    d.rasterizer.cull = gpu::CullMode::none;
    gpu::ColorTarget& t = d.color_targets[0];
    t.format = format;
    t.blend = true;
    t.src_color = t.src_alpha = gpu::BlendFactor::one;
    t.dst_color = t.dst_alpha = gpu::BlendFactor::one_minus_src_alpha;
    d.color_target_count = 1;
    d.debug_name = "post hdr overlay";
    hdr_overlay_pipelines_[f] = device_.create_pipeline(d);
    if (!hdr_overlay_pipelines_[f]) {
        hdr_overlay_pipeline_failed_[f] = true;
        fail("the GPU sink's post chain cannot create the HDR overlay composite pipeline");
    }
    return hdr_overlay_pipelines_[f];
}

gpu::Texture* PostChain::hdr_overlay_target(uint32_t width, uint32_t height) {
    if (!width || !height)
        return nullptr;
    if (hdr_overlay_ && hdr_overlay_width_ == width && hdr_overlay_height_ == height)
        return hdr_overlay_;
    release_hdr_overlay();
    hdr_overlay_ = create_target(device_, intermediate_format, width, height, "post hdr overlay");
    if (!hdr_overlay_) {
        fail("the GPU sink's post chain cannot make the HDR overlay texture");
        return nullptr;
    }
    hdr_overlay_width_ = width;
    hdr_overlay_height_ = height;
    return hdr_overlay_;
}

void PostChain::release_hdr_overlay() {
    device_.release(hdr_overlay_);
    hdr_overlay_ = nullptr;
    hdr_overlay_width_ = hdr_overlay_height_ = 0;
}

bool PostChain::composite_hdr_overlay(gpu::CommandBuffer* cmd, gpu::Texture* overlay, gpu::Texture* target,
                                      uint32_t width, uint32_t height, gpu::HdrMode hdr) {
    if (!ready_ || !overlay || !target || !width || !height || hdr == gpu::HdrMode::none)
        return false;
    const gpu::Format target_format = device_.texture_desc(target).format;
    gpu::GraphicsPipeline* pipe = hdr_overlay_pipeline(target_format);
    if (!pipe)
        return false;
    gpu::DebugGroup group(device_, cmd, "post_hdr_overlay");
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = target;
    desc.color[0].load = gpu::LoadOp::load;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color[0].cycle = false;
    desc.color_count = 1;
    gpu::RenderPass* pass = device_.begin_render_pass(cmd, desc);
    if (!pass)
        return false;
    device_.bind_pipeline(pass, pipe);
    const gpu::Rect whole = {0, 0, static_cast<int32_t>(width), static_cast<int32_t>(height)};
    device_.set_viewport(pass, {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f});
    device_.set_scissor(pass, whole);
    gpu::TextureSamplerBinding binding{overlay, sampler_};
    device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, &binding, 1);
    HdrUniforms u{};
    u.mode = static_cast<uint32_t>(hdr);
    u.paper_white = hdr_ui_paper_white_;
    u.peak_nits = std::max(hdr_peak_nits_, hdr_ui_paper_white_);
    u.overlay_mode = 1.0f;
    u.source[0] = static_cast<float>(width);
    u.source[1] = static_cast<float>(height);
    device_.push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &u, sizeof u);
    device_.draw(pass, 3, 1, 0, 0);
    device_.end_render_pass(pass);
    return true;
}

gpu::Texture* PostChain::intermediate(uint32_t width, uint32_t height, gpu::Texture* avoid) {
    Intermediate* oldest = nullptr;
    for (Intermediate& i : intermediates_) {
        if (i.texture && i.texture == avoid)
            continue;
        if (i.texture && i.width == width && i.height == height) {
            i.used = draws_;
            return i.texture;
        }
        if (!oldest || !i.texture || (oldest->texture && i.used < oldest->used))
            oldest = &i;
    }
    if (!oldest)
        return nullptr;
    // The device defers the release until the GPU is done with it.
    device_.release(oldest->texture);
    *oldest = {create_target(device_, intermediate_format, width, height, "post upscale"), width, height, draws_};
    if (!oldest->texture) {
        *oldest = {};
        fail("the GPU sink's post chain cannot make a texture to sharpen in: it shows the target bilinear");
    }
    return oldest->texture;
}

void PostChain::release_intermediates() {
    for (Intermediate& i : intermediates_) {
        device_.release(i.texture);
        i = {};
    }
}

bool PostChain::smaa_textures(uint32_t width, uint32_t height) {
    if (smaa_.output && smaa_.width == width && smaa_.height == height)
        return true;
    release_smaa();
    smaa_ = {create_target(device_, smaa_edges_format, width, height, "post smaa edges"),
             create_target(device_, intermediate_format, width, height, "post smaa weights"),
             create_target(device_, intermediate_format, width, height, "post smaa"), width, height};
    if (smaa_.edges && smaa_.weights && smaa_.output)
        return true;
    release_smaa();
    fail("the GPU sink's post chain cannot make SMAA's textures: it shows the target bilinear");
    return false;
}

bool PostChain::smaa_lookups(gpu::CommandBuffer* cmd) {
    if (smaa_area_ && smaa_search_)
        return true;
    if (smaa_lookups_failed_)
        return false;
    struct Lookup {
        gpu::Texture** texture;
        gpu::Format format;
        uint32_t width, height;
        const unsigned char* bytes;
        uint32_t size;
        const char* name;
    };
    const Lookup lookups[] = {
        {&smaa_area_, gpu::Format::rg8_unorm, AREATEX_WIDTH, AREATEX_HEIGHT, areaTexBytes, AREATEX_SIZE, "smaa area"},
        {&smaa_search_, gpu::Format::r8_unorm, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, searchTexBytes, SEARCHTEX_SIZE,
         "smaa search"},
    };
    gpu::TransferBuffer* transfer =
        device_.create_transfer_buffer({gpu::TransferUsage::upload, AREATEX_SIZE + SEARCHTEX_SIZE, "smaa lookups"});
    auto* out = transfer ? static_cast<uint8_t*>(device_.map(transfer, false)) : nullptr;
    gpu::CopyPass* pass = nullptr;
    bool ok = out != nullptr;
    if (out) {
        for (const Lookup& l : lookups)
            out = static_cast<uint8_t*>(std::memcpy(out, l.bytes, l.size)) + l.size;
        device_.unmap(transfer);
        pass = device_.begin_copy_pass(cmd);
        ok = pass != nullptr;
    }
    uint32_t offset = 0;
    for (const Lookup& l : lookups) {
        gpu::TextureDesc desc{};
        desc.type = gpu::TextureType::tex2d;
        desc.format = l.format;
        desc.usage = gpu::texture_sampler;
        desc.width = l.width;
        desc.height = l.height;
        desc.debug_name = l.name;
        *l.texture = ok ? device_.create_texture(desc) : nullptr;
        gpu::TextureRegion region{};
        region.texture = *l.texture;
        region.width = l.width;
        region.height = l.height;
        ok = *l.texture && device_.upload(pass, {transfer, offset, 0, 0}, region, false);
        offset += l.size;
    }
    if (pass)
        device_.end_copy_pass(pass);
    device_.release(transfer); // freed once the copy finished
    if (ok)
        return true;
    device_.release(smaa_area_);
    device_.release(smaa_search_);
    smaa_area_ = smaa_search_ = nullptr;
    smaa_lookups_failed_ = true;
    fail("the GPU sink's post chain cannot upload SMAA's textures: it shows the target bilinear");
    return false;
}

void PostChain::release_smaa() {
    device_.release(smaa_.edges);
    device_.release(smaa_.weights);
    device_.release(smaa_.output);
    smaa_ = {};
}

bool PostChain::record(gpu::CommandBuffer* cmd, gpu::Texture* target, const Pass& p) {
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = p.into;
    // Clear the letterboxed window target (for letterbox bars) and SMAA edges/weights targets (whose shaders discard
    // non-edge pixels); full-overwrite intermediate passes safely use LoadOp::dont_care.
    const bool needs_clear = p.into == target || p.into == smaa_.edges || p.into == smaa_.weights;
    desc.color[0].load = needs_clear ? gpu::LoadOp::clear : gpu::LoadOp::dont_care;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color[0].clear = p.clear;
    // The chain's own textures, which an earlier present may still read; never the window's image.
    desc.color[0].cycle = p.into != target;
    desc.color_count = 1;
    gpu::RenderPass* pass = device_.begin_render_pass(cmd, desc);
    if (!pass) {
        fail("the GPU sink's post chain cannot begin drawing into a window: it shows the target bilinear");
        return false;
    }
    device_.bind_pipeline(pass, p.pipeline);
    device_.set_viewport(pass, {static_cast<float>(p.rect.x), static_cast<float>(p.rect.y),
                                static_cast<float>(p.rect.width), static_cast<float>(p.rect.height), 0.0f, 1.0f});
    device_.set_scissor(pass, p.rect);
    gpu::TextureSamplerBinding bindings[3];
    for (uint32_t i = 0; i < p.texture_count; ++i)
        bindings[i] = {p.textures[i], sampler_};
    device_.bind_samplers(pass, gpu::ShaderStage::fragment, 0, bindings, p.texture_count);
    device_.push_uniforms(cmd, gpu::ShaderStage::fragment, 0, p.uniforms, p.uniform_size);
    device_.draw(pass, 3, 1, 0, 0);
    device_.end_render_pass(pass);
    return true;
}

sl_upscale PostChain::upscale_into(uint32_t image_width, uint32_t image_height, const Letterbox& box) const {
    if (box.width == image_width && box.height == image_height)
        return SL_UPSCALE_BILINEAR; // at 1:1 there is nothing to scale: the swapchain's blit copies it
    const bool smaller = box.width < image_width || box.height < image_height;
    if (smaller && (average_ || post_.upscale == SL_UPSCALE_FSR1))
        return SL_UPSCALE_AREA;
    return post_.upscale;
}

bool PostChain::draws(uint32_t image_width, uint32_t image_height, uint32_t box_width, uint32_t box_height,
                      uint32_t width, uint32_t height, gpu::HdrMode hdr) const {
    const Letterbox box = letterbox(box_width, box_height, width, height);
    if (!ready_ || !image_width || !image_height || !box.width || !box.height)
        return false;
    return hdr != gpu::HdrMode::none || post_.antialias != SL_ANTIALIAS_NONE || post_.sharpen == SL_SHARPEN_RCAS ||
           upscale_into(image_width, image_height, box) != SL_UPSCALE_BILINEAR;
}

bool PostChain::draw(gpu::CommandBuffer* cmd, gpu::Texture* image, uint32_t box_width, uint32_t box_height,
                     gpu::Texture* target, uint32_t width, uint32_t height, gpu::HdrMode hdr) {
    const bool hdr_on = hdr != gpu::HdrMode::none;
    const bool antialias = post_.antialias != SL_ANTIALIAS_NONE;
    const bool ultra = post_.antialias == SL_ANTIALIAS_SMAA_ULTRA;
    const bool sharpen = post_.sharpen == SL_SHARPEN_RCAS;
    const gpu::TextureDesc& source = device_.texture_desc(image);
    const uint32_t sw = source.width, sh = source.height;
    if (!draws(sw, sh, box_width, box_height, width, height, hdr))
        return false;
    const Letterbox box = letterbox(box_width, box_height, width, height);
    const sl_upscale upscale = upscale_into(sw, sh, box);
    ++draws_;
    const Stage stage = upscale == SL_UPSCALE_FSR1 ? stage_easu : stage_upscale;
    const gpu::Format target_format = device_.texture_desc(target).format;
    const bool native_1x1 = upscale == SL_UPSCALE_BILINEAR && box.width == sw && box.height == sh;
    // At 1:1 with SMAA and no sharpening (and SDR), blend directly into the target to skip smaa_.output and copy.
    const bool smaa_direct = antialias && !sharpen && !hdr_on && native_1x1;
    // Skip the upscale pass whenever we are at 1:1 native resolution and feeding directly into RCAS or HDR.
    const bool need_upscale_pass = !native_1x1 || (!sharpen && !hdr_on && !smaa_direct);
    const bool upscale_to_intermediate = sharpen || hdr_on;
    const gpu::Format final_sdr_format = hdr_on ? intermediate_format : target_format;

    // Everything is made before anything is drawn, so a failure leaves the window to the swapchain.
    gpu::GraphicsPipeline* first =
        need_upscale_pass ? pipeline(stage, upscale_to_intermediate ? intermediate_format : target_format) : nullptr;
    gpu::GraphicsPipeline* rcas = sharpen ? pipeline(stage_rcas, final_sdr_format) : nullptr;
    gpu::GraphicsPipeline* hdr_pipe = hdr_on ? pipeline(stage_hdr, target_format) : nullptr;
    gpu::Texture* upscaled =
        need_upscale_pass && upscale_to_intermediate ? intermediate(box.width, box.height) : nullptr;
    gpu::Texture* sharpened = sharpen && hdr_on ? intermediate(box.width, box.height, upscaled) : nullptr;
    if ((need_upscale_pass && !first) || (sharpen && !rcas) ||
        (need_upscale_pass && upscale_to_intermediate && !upscaled) || (hdr_on && !hdr_pipe) ||
        (sharpen && hdr_on && !sharpened))
        return false;
    gpu::GraphicsPipeline* smaa[3] = {};
    if (antialias) {
        smaa[0] = pipeline(ultra ? stage_smaa_edges_ultra : stage_smaa_edges, smaa_edges_format);
        smaa[1] = pipeline(ultra ? stage_smaa_weights_ultra : stage_smaa_weights, intermediate_format);
        smaa[2] = pipeline(stage_smaa_blend, smaa_direct ? target_format : intermediate_format);
        if (!smaa[0] || !smaa[1] || !smaa[2] || !smaa_textures(sw, sh) || !smaa_lookups(cmd))
            return false;
    }

    const auto fw = static_cast<float>(sw), fh = static_cast<float>(sh);
    const auto bw = static_cast<float>(box.width), bh = static_cast<float>(box.height);
    const gpu::Rect boxed = {static_cast<int32_t>(box.x), static_cast<int32_t>(box.y), static_cast<int32_t>(box.width),
                             static_cast<int32_t>(box.height)};
    const gpu::Rect origin = {0, 0, boxed.width, boxed.height};
    if (antialias) {
        gpu::DebugGroup group(device_, cmd, "post_smaa");
        const gpu::Rect whole = {0, 0, static_cast<int32_t>(sw), static_cast<int32_t>(sh)};
        const SmaaUniforms u = {{1.0f / fw, 1.0f / fh, fw, fh}};
        gpu::Texture* const edges_in[] = {image};
        gpu::Texture* const weights_in[] = {smaa_.edges, smaa_area_, smaa_search_};
        gpu::Texture* const blend_in[] = {image, smaa_.weights};
        if (!record(cmd, target, {smaa_.edges, whole, zero, smaa[0], edges_in, 1, &u, sizeof u}) ||
            !record(cmd, target, {smaa_.weights, whole, zero, smaa[1], weights_in, 3, &u, sizeof u}))
            return false;
        if (smaa_direct)
            return record(cmd, target, {target, boxed, black, smaa[2], blend_in, 2, &u, sizeof u});
        if (!record(cmd, target, {smaa_.output, whole, black, smaa[2], blend_in, 2, &u, sizeof u}))
            return false;
        image = smaa_.output;
    }

    gpu::Texture* hdr_input = image;
    if (need_upscale_pass) {
        // The upscale draws the letterbox, into the window or, to sharpen/HDR, at the origin of the intermediate.
        gpu::Texture* const scaled_in[] = {image};
        gpu::Texture* const into = upscale_to_intermediate ? upscaled : target;
        const gpu::Rect& dst_rect = upscale_to_intermediate ? origin : boxed;
        bool recorded;
        {
            gpu::DebugGroup group(device_, cmd, stage == stage_easu ? "post_fsr_easu" : "post_upscale");
            if (stage == stage_easu) {
                EasuUniforms u{};
                u.scale[0] = fw / bw;
                u.scale[1] = fh / bh;
                u.offset[0] = 0.5f * u.scale[0] - 0.5f;
                u.offset[1] = 0.5f * u.scale[1] - 0.5f;
                u.source[0] = fw;
                u.source[1] = fh;
                u.output[0] = bw;
                u.output[1] = bh;
                recorded = record(cmd, target, {into, dst_rect, black, first, scaled_in, 1, &u, sizeof u});
            } else {
                UpscaleUniforms u{};
                u.mode = filter(upscale);
                u.source[0] = fw;
                u.source[1] = fh;
                u.output[0] = bw;
                u.output[1] = bh;
                u.prescale[0] = static_cast<float>(std::max(1u, box.width / sw));
                u.prescale[1] = static_cast<float>(std::max(1u, box.height / sh));
                recorded = record(cmd, target, {into, dst_rect, black, first, scaled_in, 1, &u, sizeof u});
            }
        }
        if (!recorded)
            return false;
        if (!sharpen && !hdr_on)
            return true;
        hdr_input = upscaled;
    }

    if (sharpen) {
        gpu::DebugGroup group(device_, cmd, "post_rcas");
        RcasUniforms u{};
        u.sharpness = post_.sharpness > 0.0f ? post_.sharpness : std::exp2(-0.2f); // FSR 1's default, 0.2 stops
        u.source[0] = bw;
        u.source[1] = bh;
        gpu::Texture* const sharpened_in[] = {hdr_input};
        if (!hdr_on)
            return record(cmd, target, {target, boxed, black, rcas, sharpened_in, 1, &u, sizeof u});
        if (!record(cmd, target, {sharpened, origin, black, rcas, sharpened_in, 1, &u, sizeof u}))
            return false;
        hdr_input = sharpened;
    }

    if (hdr_on) {
        gpu::DebugGroup group(device_, cmd, "post_hdr");
        HdrUniforms u{};
        u.mode = static_cast<uint32_t>(hdr);
        u.paper_white = hdr_paper_white_;
        u.peak_nits = std::max(hdr_peak_nits_, hdr_paper_white_);
        u.source[0] = bw;
        u.source[1] = bh;
        u.contrast = hdr_contrast_;
        u.saturation = hdr_saturation_;
        gpu::Texture* const hdr_in[] = {hdr_input};
        return record(cmd, target, {target, boxed, black, hdr_pipe, hdr_in, 1, &u, sizeof u});
    }
    return true;
}

} // namespace sonar::render
