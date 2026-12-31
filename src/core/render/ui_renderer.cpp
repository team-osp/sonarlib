// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/ui_renderer.hpp"

#include <gpu/device.hpp>

#include <sonar/log.h>
#include <sonar/shaders/builtin_shaders.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sonar::render {
namespace {

constexpr uint32_t min_buffer_bytes = 64 * 1024;
// Frames shown without effects before their textures are released.
constexpr uint32_t idle_release_frames = 120;
using ui::max_bake_side;

uint32_t round4(uint32_t n) { return (n + 3) & ~3u; }

// The smallest power of two of at least n and min_buffer_bytes; 0 above 2 GiB.
uint32_t grown(uint32_t n) {
    uint32_t size = min_buffer_bytes;
    while (size < n) {
        if (size >= 0x80000000u)
            return 0;
        size <<= 1;
    }
    return size;
}

// The shaders by index, and each program's pair.
constexpr const char* shader_names[10] = {
    "ui.vert",           "ui.frag",      "ui_transform.vert",    "ui_gradient.frag",    "fullscreen.vert",
    "ui_composite.frag", "ui_blur.frag", "ui_color_matrix.frag", "ui_drop_shadow.frag", "ui_mask.frag"};
constexpr uint8_t program_shaders[9][2] = {{0, 1}, {2, 1}, {0, 3}, {2, 3}, {4, 5}, {4, 6}, {4, 7}, {4, 8}, {4, 9}};

// Fragment uniform buffer 0 of each fullscreen shader, as the shaders declare them.
struct CompositeUniforms {
    float factor[4];
    float uv_scale[2];
    float uv_offset[2];
};
struct BlurUniforms {
    float weights[4];
    float texel_offset[2];
    float region_min[2];
    float region_max[2];
    float pad[2];
};
struct ShadowUniforms {
    float color[4];
    float uv_offset[2];
    float region_min[2];
    float region_max[2];
    float pad[2];
};
struct GradientUniforms {
    float colors[ui::max_gradient_stops][4];
    float positions[ui::max_gradient_stops];
    float p[2], v[2];
    uint32_t kind, count;
    float pad[2];
};
static_assert(sizeof(CompositeUniforms) == 32 && sizeof(BlurUniforms) == 48 && sizeof(ShadowUniforms) == 48 &&
              sizeof(GradientUniforms) == 352);

CompositeUniforms copying(float factor) { return {{factor, factor, factor, factor}, {1, 1}, {0, 0}}; }

// The quad draw() puts first in the buffers, in clip space: a clear of the clip mask draws it.
constexpr ui::UiVertex clear_quad[4] = {
    {-1, -1, 0, 0, 0xffffffff}, {1, -1, 1, 0, 0xffffffff}, {1, 1, 1, 1, 0xffffffff}, {-1, 1, 0, 1, 0xffffffff}};
constexpr uint16_t clear_indices[6] = {0, 1, 2, 0, 2, 3};
constexpr uint32_t clear_vertices = 4, clear_index_count = 6;

} // namespace

// One stream drawn into one set of layers: the frame's into the window, or a baked span into its texture.
struct UiRenderer::Run {
    gpu::CommandBuffer* cmd = nullptr;
    ui::UiStream stream;
    uint32_t vertex_base = 0, index_base = 0; // where the stream's geometry is in the buffers
    Surfaces* surfaces = nullptr;
    gpu::Texture* base = nullptr;   // layer 0; null in a bake
    bool base_readable = false;     // the canvas, not the swapchain's image
    uint32_t width = 0, height = 0; // what is drawn, in pixels from the layers' top left corner
    float origin[2] = {0, 0};       // the viewport units at that corner
    float k[2] = {1, 1};            // pixels a viewport unit
    float clip_base[2] = {0, 0};    // added to a clip rectangle to give viewport units
    bool masks = false;             // layer passes carry the stencil

    gpu::RenderPass* pass = nullptr;
    gpu::Texture* pass_texture = nullptr;
    bool pass_stencil = false;
    gpu::Format pass_format = gpu::Format::invalid;
    uint32_t pass_width = 0, pass_height = 0;
    gpu::GraphicsPipeline* bound = nullptr;
    gpu::Texture* bound_texture = nullptr;
    bool buffers_bound = false;
    bool viewport_full = false;
    int64_t vertex_uniforms = -1;   // -1 unknown, -2 the clear quad's, 0 the mapping, 1 + a transform's index
    int64_t fragment_uniforms = -1; // -1 unknown, 1 + a gradient's index
    int reference = -1;
    uint8_t test = 1; // where the clip mask is, the stencil holds this
    bool stencil_cleared = false;
    // The clip_mask commands' bounds in order, null in a bake; outside dirty, in pixels, the stencil is 0.
    const MaskBounds* mask_bounds = nullptr;
    uint32_t mask_bound_count = 0, next_mask = 0;
    gpu::Rect dirty{};
    uint32_t depth = 0;
};

UiRenderer::~UiRenderer() {
    for (TextureEntry& t : textures_)
        device_.release(t.texture);
    for (PipelineEntry& p : pipelines_)
        device_.release(p.pipeline);
    release(main_);
    device_.release(canvas_);
    device_.release(vertices_);
    device_.release(indices_);
    device_.release(staging_);
    device_.release(sampler_);
    device_.release(white_);
    for (gpu::Shader* s : shaders_)
        device_.release(s);
}

bool UiRenderer::init() {
    bool ok = true;
    for (uint32_t i = 0; i < 10; ++i) {
        const sl_shader_blob_set* set = sl_shader_blob_library_find(&builtin_shaders, shader_names[i]);
        shaders_[i] = set ? gpu::create_shader(device_, *set) : nullptr;
        ok = ok && shaders_[i];
    }
    gpu::SamplerDesc sampler{};
    sampler.min_filter = sampler.mag_filter = gpu::Filter::linear;
    sampler.address_u = sampler.address_v = sampler.address_w = gpu::AddressMode::clamp_to_edge;
    sampler.debug_name = "overlay";
    sampler_ = device_.create_sampler(sampler);
    stencil_format_ = device_.caps().depth24_stencil8 ? gpu::Format::d24_unorm_s8_uint : gpu::Format::d32_float_s8_uint;

    // A white texel for the clip mask's geometry, which writes no color.
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = gpu::Format::rgba8_unorm;
    desc.usage = gpu::texture_sampler;
    desc.width = desc.height = 1;
    desc.debug_name = "overlay white";
    white_ = device_.create_texture(desc);
    if (white_) {
        const uint8_t texel[4] = {255, 255, 255, 255};
        gpu::TransferBuffer* transfer =
            device_.create_transfer_buffer({gpu::TransferUsage::upload, 4, "overlay white"});
        bool uploaded = false;
        if (void* out = transfer ? device_.map(transfer, false) : nullptr) {
            std::memcpy(out, texel, 4);
            device_.unmap(transfer);
            if (gpu::CommandBuffer* cmd = device_.acquire_command_buffer()) {
                if (gpu::CopyPass* pass = device_.begin_copy_pass(cmd)) {
                    gpu::TextureRegion region{};
                    region.texture = white_;
                    region.width = region.height = 1;
                    uploaded = device_.upload(pass, {transfer, 0, 0, 0}, region, false);
                    device_.end_copy_pass(pass);
                }
                uploaded = device_.submit(cmd) && uploaded;
            }
        }
        device_.release(transfer);
        ok = ok && uploaded;
    }
    if (!ok || !sampler_ || !white_) {
        SL_ERROR("render", "the overlay's renderer cannot create its shaders, sampler or white texture");
        return false;
    }
    return true;
}

void UiRenderer::fail(const char* message) {
    if (!failed_logged_)
        SL_WARN("render", "%s", message);
    failed_logged_ = true;
}

// ---- Textures ---------------------------------------------------------------------------------------------------

UiRenderer::TextureEntry* UiRenderer::find(uint64_t id) {
    for (TextureEntry& t : textures_)
        if (t.id == id)
            return &t;
    return nullptr;
}

void UiRenderer::texture_update(const ui::UiTexture& texture) {
    if (!texture.id || !texture.rgba8 || !texture.width || !texture.height || !texture.update_w || !texture.update_h ||
        texture.x > texture.width || texture.update_w > texture.width - texture.x || texture.y > texture.height ||
        texture.update_h > texture.height - texture.y) {
        fail("the overlay sent a texture update the renderer cannot use: it is ignored");
        return;
    }
    TextureEntry* entry = find(texture.id);
    if (entry && (entry->width != texture.width || entry->height != texture.height)) {
        device_.release(entry->texture); // resized under its id: made anew, whole
        entry->texture = nullptr;
    }
    const bool fresh = !entry || !entry->texture;
    if (fresh) {
        gpu::TextureDesc desc{};
        desc.type = gpu::TextureType::tex2d;
        desc.format = gpu::Format::rgba8_unorm;
        desc.usage = gpu::texture_sampler;
        desc.width = texture.width;
        desc.height = texture.height;
        desc.debug_name = "overlay texture";
        gpu::Texture* made = device_.create_texture(desc);
        if (!made) {
            fail("the overlay's renderer cannot create a texture: what uses it is not drawn");
            if (entry)
                texture_destroy(texture.id);
            return;
        }
        if (entry) {
            entry->texture = made;
        } else if (!textures_.push_back({texture.id, made, texture.width, texture.height})) {
            device_.release(made);
            fail("the overlay's renderer is out of memory: a texture is not drawn");
            return;
        }
        entry = find(texture.id);
    }
    // A new texture gets all of its pixels, whatever rectangle came with it.
    const uint32_t x = fresh ? 0 : texture.x, y = fresh ? 0 : texture.y;
    const uint32_t w = fresh ? texture.width : texture.update_w, h = fresh ? texture.height : texture.update_h;
    const uint64_t bytes = uint64_t{w} * h * 4;
    if (bytes > UINT32_MAX) {
        fail("an overlay texture is larger than 4 GiB: it is not drawn");
        texture_destroy(texture.id);
        return;
    }
    gpu::TransferBuffer* transfer =
        device_.create_transfer_buffer({gpu::TransferUsage::upload, static_cast<uint32_t>(bytes), "overlay texture"});
    bool ok = false;
    if (transfer) {
        if (auto* out = static_cast<uint8_t*>(device_.map(transfer, false))) {
            const size_t row = size_t{w} * 4, stride = size_t{texture.width} * 4;
            for (uint32_t r = 0; r < h; ++r)
                std::memcpy(out + r * row, texture.rgba8 + (y + r) * stride + size_t{x} * 4, row);
            device_.unmap(transfer);
            if (gpu::CommandBuffer* cmd = device_.acquire_command_buffer()) {
                if (gpu::CopyPass* pass = device_.begin_copy_pass(cmd)) {
                    gpu::TextureRegion region{};
                    region.texture = entry->texture;
                    region.x = x;
                    region.y = y;
                    region.width = w;
                    region.height = h;
                    // Rewriting all of it may take fresh memory while submitted draws still read the old.
                    const bool whole = w == texture.width && h == texture.height;
                    ok = device_.upload(pass, {transfer, 0, 0, 0}, region, whole);
                    device_.end_copy_pass(pass);
                }
                ok = device_.submit(cmd) && ok;
            }
        }
    }
    device_.release(transfer); // freed once the copy finished
    if (!ok)
        fail("the overlay's renderer cannot upload a texture: it may show old pixels");
}

void UiRenderer::texture_destroy(uint64_t id) {
    for (size_t i = 0; i < textures_.size(); ++i)
        if (textures_[i].id == id) {
            device_.release(textures_[i].texture);
            textures_[i] = textures_.back();
            textures_.pop_back();
            return;
        }
}

// ---- Geometry -----------------------------------------------------------------------------------------------------

bool UiRenderer::reserve(uint32_t vertex_bytes, uint32_t index_bytes) {
    if (vertex_bytes <= vertex_capacity_ && index_bytes <= index_capacity_)
        return true;
    const uint32_t vertex_size = std::max(vertex_capacity_, grown(vertex_bytes));
    const uint32_t index_size = std::max(index_capacity_, grown(index_bytes));
    if (!vertex_size || !index_size || uint64_t{vertex_size} + index_size > UINT32_MAX)
        return false;
    gpu::Buffer* vb = device_.create_buffer({gpu::buffer_vertex, vertex_size, "overlay vertices"});
    gpu::Buffer* ib = device_.create_buffer({gpu::buffer_index, index_size, "overlay indices"});
    gpu::TransferBuffer* staging =
        device_.create_transfer_buffer({gpu::TransferUsage::upload, vertex_size + index_size, "overlay geometry"});
    if (!vb || !ib || !staging) {
        device_.release(vb);
        device_.release(ib);
        device_.release(staging);
        return false;
    }
    device_.release(vertices_);
    device_.release(indices_);
    device_.release(staging_);
    vertices_ = vb;
    indices_ = ib;
    staging_ = staging;
    vertex_capacity_ = vertex_size;
    index_capacity_ = index_size;
    return true;
}

namespace {

bool has_op(const ui::UiStream& s, ui::UiOp op) {
    for (uint32_t i = 0; i < s.command_count; ++i)
        if (s.commands[i].op == op)
            return true;
    return false;
}

bool drawable(const ui::UiBake& b) {
    return b.texture && b.width && b.height && b.width <= max_bake_side && b.height <= max_bake_side &&
           b.scale > 0.0f && b.stream.command_count;
}

} // namespace

void UiRenderer::draw(const ui::UiDrawData& data) {
    // The same data again: the last draw's commands stand, and its geometry is on the GPU already.
    if (data.same && sent_ && data.command_count && !data.bake_count)
        return;
    sent_ = false;
    commands_.clear();
    transforms_.clear();
    filters_.clear();
    gradients_.clear();
    mask_bounds_.clear();
    effects_ = masks_ = reads_base_ = false;
    if (!data.command_count || !(data.display_size[0] > 0.0f) || !(data.display_size[1] > 0.0f)) {
        // Hidden: the effects' textures go at once.
        release(main_);
        device_.release(canvas_);
        canvas_ = nullptr;
        idle_frames_ = 0;
        return;
    }
    // The clear quad, the stream's geometry and each bake's, one after another.
    uint64_t vertex_count = clear_vertices + uint64_t{data.vertex_count};
    uint64_t index_count = clear_index_count + uint64_t{data.index_count};
    for (uint32_t i = 0; i < data.bake_count; ++i) {
        vertex_count += data.bakes[i].stream.vertex_count;
        index_count += data.bakes[i].stream.index_count;
    }
    const uint64_t vertex_bytes = vertex_count * sizeof(ui::UiVertex);
    const uint64_t index_bytes = index_count > UINT32_MAX / 4 ? UINT64_MAX : round4(uint32_t(index_count) * 2u);
    if (vertex_bytes > UINT32_MAX / 2 || index_bytes > UINT32_MAX / 2 ||
        !reserve(static_cast<uint32_t>(vertex_bytes), static_cast<uint32_t>(index_bytes))) {
        fail("the overlay's renderer cannot hold the overlay's geometry: it is not drawn");
        return;
    }
    if (!commands_.assign(data.commands, data.command_count) ||
        !transforms_.assign(data.transforms, data.transform_count) ||
        !filters_.assign(data.filters, data.filter_count) || !gradients_.assign(data.gradients, data.gradient_count)) {
        commands_.clear();
        fail("the overlay's renderer is out of memory: the overlay is not drawn");
        return;
    }
    for (const ui::UiCommand& c : commands_)
        effects_ = effects_ || c.op != ui::UiOp::draw;
    masks_ = has_op(data, ui::UiOp::clip_mask);
    reads_base_ = data.reads_base;
    for (uint32_t i = 0; masks_ && i < data.command_count; ++i) {
        const ui::UiCommand& c = data.commands[i];
        if (c.op != ui::UiOp::clip_mask)
            continue;
        MaskBounds b{{1, 1}, {0, 0}}; // unknown under a transform or past the vertices
        if (!c.transform && c.vertex_count && c.vertex_offset <= data.vertex_count &&
            c.vertex_count <= data.vertex_count - c.vertex_offset) {
            const ui::UiVertex* v = data.vertices + c.vertex_offset;
            b = {{v[0].x, v[0].y}, {v[0].x, v[0].y}};
            for (uint32_t j = 1; j < c.vertex_count; ++j) {
                b.min[0] = std::min(b.min[0], v[j].x);
                b.min[1] = std::min(b.min[1], v[j].y);
                b.max[0] = std::max(b.max[0], v[j].x);
                b.max[1] = std::max(b.max[1], v[j].y);
            }
        }
        if (!mask_bounds_.push_back(b)) {
            mask_bounds_.clear(); // each Set then clears the whole mask
            break;
        }
    }

    // Fresh staging and buffer memory each frame, so submitted presents keep reading the last frame's.
    uint32_t bake_vertex_base[64], bake_index_base[64]; // bakes past 64 in one frame wait for the next send
    const uint32_t bakes = std::min<uint32_t>(data.bake_count, 64);
    bool ok = false;
    if (auto* out = static_cast<uint8_t*>(device_.map(staging_, true))) {
        auto* v = reinterpret_cast<ui::UiVertex*>(out);
        auto* ix = reinterpret_cast<uint16_t*>(out + vertex_capacity_);
        uint32_t vn = 0, in = 0;
        const auto put = [&](const ui::UiVertex* vs, uint32_t vc, const uint16_t* is, uint32_t ic) {
            if (vc)
                std::memcpy(v + vn, vs, size_t{vc} * sizeof(ui::UiVertex));
            if (ic)
                std::memcpy(ix + in, is, size_t{ic} * 2);
            vn += vc;
            in += ic;
        };
        put(clear_quad, clear_vertices, clear_indices, clear_index_count);
        vertex_base_ = vn;
        index_base_ = in;
        put(data.vertices, data.vertex_count, data.indices, data.index_count);
        for (uint32_t i = 0; i < bakes; ++i) {
            bake_vertex_base[i] = vn;
            bake_index_base[i] = in;
            const ui::UiStream& s = data.bakes[i].stream;
            put(s.vertices, s.vertex_count, s.indices, s.index_count);
        }
        device_.unmap(staging_);
        if (gpu::CommandBuffer* cmd = device_.acquire_command_buffer()) {
            if (gpu::CopyPass* pass = device_.begin_copy_pass(cmd)) {
                ok = device_.upload(pass, staging_, 0, {vertices_, 0, static_cast<uint32_t>(vertex_bytes)}, true) &&
                     device_.upload(pass, staging_, vertex_capacity_, {indices_, 0, static_cast<uint32_t>(index_bytes)},
                                    true);
                device_.end_copy_pass(pass);
            }
            // The baked spans, each drawn once into its texture through layers of their own.
            Surfaces set;
            set.format = gpu::Format::rgba8_unorm;
            for (uint32_t i = 0; ok && i < bakes; ++i)
                if (drawable(data.bakes[i])) {
                    set.width = std::max(set.width, data.bakes[i].width);
                    set.height = std::max(set.height, data.bakes[i].height);
                }
            for (uint32_t i = 0; ok && i < bakes; ++i) {
                const ui::UiBake& b = data.bakes[i];
                if (!drawable(b))
                    continue;
                TextureEntry* entry = find(b.texture);
                if (entry && (entry->width != b.width || entry->height != b.height)) {
                    texture_destroy(b.texture);
                    entry = nullptr;
                }
                if (!entry) {
                    gpu::TextureDesc desc{};
                    desc.type = gpu::TextureType::tex2d;
                    desc.format = gpu::Format::rgba8_unorm;
                    desc.usage = gpu::texture_sampler;
                    desc.width = b.width;
                    desc.height = b.height;
                    desc.debug_name = "overlay bake";
                    gpu::Texture* made = device_.create_texture(desc);
                    if (!made || !textures_.push_back({b.texture, made, b.width, b.height})) {
                        device_.release(made);
                        fail("the overlay's renderer cannot make a baked texture: a shadow is not drawn");
                        continue;
                    }
                    entry = &textures_.back();
                }
                Run r;
                r.cmd = cmd;
                r.stream = b.stream;
                r.vertex_base = bake_vertex_base[i];
                r.index_base = bake_index_base[i];
                r.surfaces = &set;
                r.width = b.width;
                r.height = b.height;
                r.origin[0] = b.origin[0];
                r.origin[1] = b.origin[1];
                r.k[0] = r.k[1] = b.scale;
                r.clip_base[0] = data.display_pos[0] - b.origin[0];
                r.clip_base[1] = data.display_pos[1] - b.origin[1];
                r.masks = has_op(b.stream, ui::UiOp::clip_mask);
                gpu::Texture* texture = entry->texture;
                run(r);
                // The span pushed its first layer and left it pushed: what it drew is there.
                if (gpu::Texture* drawn = layer(r, 1))
                    (void)copy(r, drawn, texture, {0, 0, int32_t(b.width), int32_t(b.height)});
            }
            release(set); // freed once the bakes are drawn
            ok = device_.submit(cmd) && ok;
        }
    }
    if (!ok) {
        commands_.clear();
        fail("the overlay's renderer cannot upload the overlay's geometry: it is not drawn");
        return;
    }
    display_pos_[0] = data.display_pos[0];
    display_pos_[1] = data.display_pos[1];
    display_size_[0] = data.display_size[0];
    display_size_[1] = data.display_size[1];
    sent_ = true;
}

gpu::GraphicsPipeline* UiRenderer::pipeline(gpu::Format format, Program program, Blend blend, Stencil stencil) {
    if (format == gpu::Format::invalid || format >= gpu::Format::count)
        return nullptr;
    const uint32_t key = static_cast<uint32_t>(format) | static_cast<uint32_t>(program) << 8 |
                         static_cast<uint32_t>(blend) << 12 | static_cast<uint32_t>(stencil) << 14;
    for (const PipelineEntry& e : pipelines_)
        if (e.key == key)
            return e.pipeline;
    using F = gpu::BlendFactor;
    const uint8_t* pair = program_shaders[static_cast<uint32_t>(program)];
    gpu::GraphicsPipelineDesc d{};
    d.vertex = shaders_[pair[0]];
    d.fragment = shaders_[pair[1]];
    if (program < Program::composite) {
        d.vertex_layout.buffers[0].stride = sizeof(ui::UiVertex);
        d.vertex_layout.buffer_count = 1;
        d.vertex_layout.attributes[0] = {0, 0, gpu::VertexFormat::float2, offsetof(ui::UiVertex, x)};
        d.vertex_layout.attributes[1] = {1, 0, gpu::VertexFormat::float2, offsetof(ui::UiVertex, u)};
        d.vertex_layout.attributes[2] = {2, 0, gpu::VertexFormat::ubyte4_norm, offsetof(ui::UiVertex, color)};
        d.vertex_layout.attribute_count = 3;
    }
    d.rasterizer.cull = gpu::CullMode::none;
    // Premultiplied colors and textures, as RmlUi makes them; alpha keeps coverage, as the main target does.
    gpu::ColorTarget& t = d.color_targets[0];
    t.format = format;
    t.blend = blend == Blend::premultiplied;
    t.src_color = t.src_alpha = F::one;
    t.dst_color = t.dst_alpha = F::one_minus_src_alpha;
    t.write_mask = blend == Blend::none ? gpu::write_none : 0;
    d.color_target_count = 1;
    if (stencil != Stencil::none) {
        d.depth_format = stencil_format_;
        gpu::DepthStencilState& ds = d.depth_stencil;
        ds.depth_compare = gpu::CompareOp::always;
        ds.stencil_test = stencil != Stencil::off;
        ds.stencil_read_mask = ds.stencil_write_mask = 0xff;
        using O = gpu::StencilOp;
        const gpu::StencilFace face =
            stencil == Stencil::test      ? gpu::StencilFace{O::keep, O::keep, O::keep, gpu::CompareOp::equal}
            : stencil == Stencil::replace ? gpu::StencilFace{O::keep, O::replace, O::keep, gpu::CompareOp::always}
            : stencil == Stencil::increment
                ? gpu::StencilFace{O::keep, O::increment_clamp, O::keep, gpu::CompareOp::always}
                : gpu::StencilFace{O::keep, O::keep, O::keep, gpu::CompareOp::always};
        ds.front = ds.back = face;
    }
    d.debug_name = "overlay";
    gpu::GraphicsPipeline* made = device_.create_pipeline(d);
    if (!pipelines_.push_back({key, made})) {
        device_.release(made);
        return nullptr;
    }
    if (!made)
        fail("the overlay's renderer cannot create a pipeline for a window's format: some of it is not drawn");
    return made;
}

// ---- The stream's operations ----------------------------------------------------------------------------------

uint32_t UiRenderer::Surfaces::count() const {
    uint32_t n = (stencil ? 1 : 0) + (mask ? 1 : 0);
    for (gpu::Texture* t : scratch)
        n += t ? 1 : 0;
    for (gpu::Texture* t : layers)
        n += t ? 1 : 0;
    return n;
}

uint32_t UiRenderer::effect_texture_count() const { return main_.count() + (canvas_ ? 1 : 0); }

void UiRenderer::release(Surfaces& s) {
    for (gpu::Texture* t : s.layers)
        device_.release(t);
    s.layers.reset();
    for (gpu::Texture*& t : s.scratch) {
        device_.release(t);
        t = nullptr;
    }
    device_.release(s.stencil);
    device_.release(s.mask);
    s.stencil = s.mask = nullptr;
}

gpu::Texture* UiRenderer::surface(Surfaces& s, gpu::Texture*& slot, gpu::Format format, uint32_t usage,
                                  const char* name) {
    if (slot || !s.width || !s.height)
        return slot;
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = format;
    desc.usage = usage;
    desc.width = s.width;
    desc.height = s.height;
    desc.debug_name = name;
    slot = device_.create_texture(desc);
    if (!slot)
        fail("the overlay's renderer cannot make a texture for its effects: some of them are not drawn");
    return slot;
}

gpu::Texture* UiRenderer::layer(Run& r, uint32_t index) {
    if (index == 0)
        return r.base;
    Surfaces& s = *r.surfaces;
    if (s.layers.size() < index && !s.layers.resize(index, nullptr))
        return nullptr;
    return surface(s, s.layers[index - 1], s.format, gpu::texture_color_target | gpu::texture_sampler, "overlay layer");
}

void UiRenderer::close(Run& r) {
    if (r.pass)
        device_.end_render_pass(r.pass);
    r.pass = nullptr;
    r.pass_texture = nullptr;
}

bool UiRenderer::open(Run& r, gpu::Texture* into, bool stencil, bool clear) {
    if (!into)
        return false;
    if (r.pass && r.pass_texture == into && r.pass_stencil == stencil && !clear)
        return true;
    close(r);
    gpu::Texture* depth = nullptr;
    if (stencil) {
        depth =
            surface(*r.surfaces, r.surfaces->stencil, stencil_format_, gpu::texture_depth_target, "overlay clip mask");
        if (!depth)
            return false;
    }
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = into;
    desc.color[0].load = clear ? gpu::LoadOp::clear : gpu::LoadOp::load;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color[0].clear = {0, 0, 0, 0};
    desc.color_count = 1;
    if (depth) {
        desc.depth.texture = depth;
        desc.depth.load = gpu::LoadOp::dont_care;
        desc.depth.store = gpu::StoreOp::dont_care;
        // One mask for every layer, as RmlUi's GL3 renderer has it: empty at the stream's first pass.
        desc.depth.stencil_load = r.stencil_cleared ? gpu::LoadOp::load : gpu::LoadOp::clear;
        desc.depth.stencil_store = gpu::StoreOp::store;
        desc.depth.clear_depth = 1.0f;
        desc.depth.clear_stencil = 0;
    }
    r.pass = device_.begin_render_pass(r.cmd, desc);
    if (!r.pass) {
        fail("the overlay's renderer cannot begin a pass: some of the overlay is not drawn");
        return false;
    }
    const gpu::TextureDesc& td = device_.texture_desc(into);
    r.pass_texture = into;
    r.pass_stencil = stencil;
    r.pass_format = td.format;
    r.pass_width = td.width;
    r.pass_height = td.height;
    r.bound = nullptr;
    r.bound_texture = nullptr;
    r.buffers_bound = false;
    r.viewport_full = false;
    r.vertex_uniforms = r.fragment_uniforms = -1;
    r.reference = -1;
    r.stencil_cleared = r.stencil_cleared || stencil;
    return true;
}

namespace {

// A clip rectangle in the run's pixels; false when nothing of it is left.
template <typename R>
bool scissor_of(const R& r, const float (&clip)[4], gpu::Rect& out) {
    const float w = static_cast<float>(r.width), h = static_cast<float>(r.height);
    const float x0 = std::clamp((clip[0] + r.clip_base[0]) * r.k[0], 0.0f, w);
    const float y0 = std::clamp((clip[1] + r.clip_base[1]) * r.k[1], 0.0f, h);
    const float x1 = std::clamp((clip[2] + r.clip_base[0]) * r.k[0], 0.0f, w);
    const float y1 = std::clamp((clip[3] + r.clip_base[1]) * r.k[1], 0.0f, h);
    if (!(x1 > x0) || !(y1 > y0))
        return false; // empty, or NaN
    const auto ix0 = static_cast<int32_t>(x0), iy0 = static_cast<int32_t>(y0);
    out = {ix0, iy0, static_cast<int32_t>(std::ceil(x1)) - ix0, static_cast<int32_t>(std::ceil(y1)) - iy0};
    return true;
}

} // namespace

void UiRenderer::geometry(Run& r, const ui::UiCommand& c, Blend blend, Stencil stencil, uint8_t reference) {
    if (!c.index_count)
        return;
    gpu::Rect sc;
    if (!scissor_of(r, c.clip, sc) || !open(r, layer(r, r.depth), r.masks, false))
        return;
    if (!r.pass_stencil && stencil != Stencil::none)
        return; // a mask without its stencil
    const bool transformed = c.transform && c.transform <= r.stream.transform_count;
    const bool gradient = c.op == ui::UiOp::draw && c.gradient && c.gradient <= r.stream.gradient_count;
    gpu::Texture* texture = nullptr;
    if (!gradient) {
        if (c.op == ui::UiOp::clip_mask) {
            texture = white_;
        } else if (const TextureEntry* t = find(c.texture)) {
            texture = t->texture;
        } else {
            return;
        }
    }
    const Program program = gradient ? (transformed ? Program::gradient_transform : Program::gradient)
                                     : (transformed ? Program::texture_transform : Program::texture);
    gpu::GraphicsPipeline* p =
        pipeline(r.pass_format, program, blend, r.pass_stencil && stencil == Stencil::none ? Stencil::off : stencil);
    if (!p)
        return;
    if (p != r.bound) {
        device_.bind_pipeline(r.pass, p);
        r.bound = p;
    }
    if (!r.buffers_bound) {
        const gpu::BufferBinding vb{vertices_, 0};
        device_.bind_vertex_buffers(r.pass, 0, &vb, 1);
        device_.bind_index_buffer(r.pass, {indices_, 0}, gpu::IndexSize::u16);
        r.buffers_bound = true;
    }
    if (stencil != Stencil::none && stencil != Stencil::off && r.reference != reference) {
        device_.set_stencil_reference(r.pass, reference);
        r.reference = reference;
    }
    const float pw = static_cast<float>(r.pass_width), ph = static_cast<float>(r.pass_height);
    if (!r.viewport_full) {
        device_.set_viewport(r.pass, {0.0f, 0.0f, pw, ph, 0.0f, 1.0f});
        r.viewport_full = true;
    }
    // Viewport units to clip space, y up: the run's origin is the pass's top left corner, k pixels a unit.
    const int64_t mapping = transformed ? int64_t{c.transform} : 0;
    if (r.vertex_uniforms != mapping) {
        const float sx = 2.0f * r.k[0] / pw, sy = -2.0f * r.k[1] / ph;
        const float ox = -1.0f - r.origin[0] * sx, oy = 1.0f - r.origin[1] * sy;
        if (transformed) {
            // Column-major: the mapping times the transform.
            const float* t = r.stream.transforms[c.transform - 1].m;
            float m[16];
            for (int col = 0; col < 4; ++col) {
                const float* tc = t + col * 4;
                m[col * 4 + 0] = sx * tc[0] + ox * tc[3];
                m[col * 4 + 1] = sy * tc[1] + oy * tc[3];
                m[col * 4 + 2] = tc[2];
                m[col * 4 + 3] = tc[3];
            }
            device_.push_uniforms(r.cmd, gpu::ShaderStage::vertex, 0, m, sizeof m);
        } else {
            const float so[4] = {sx, sy, ox, oy};
            device_.push_uniforms(r.cmd, gpu::ShaderStage::vertex, 0, so, sizeof so);
        }
        r.vertex_uniforms = mapping;
    }
    if (gradient) {
        if (r.fragment_uniforms != int64_t{c.gradient}) {
            const ui::UiGradient& g = r.stream.gradients[c.gradient - 1];
            GradientUniforms u{};
            std::memcpy(u.colors, g.colors, sizeof u.colors);
            std::memcpy(u.positions, g.positions, sizeof u.positions);
            u.p[0] = g.p[0];
            u.p[1] = g.p[1];
            u.v[0] = g.v[0];
            u.v[1] = g.v[1];
            u.kind = static_cast<uint32_t>(g.kind);
            u.count = std::min(g.stop_count, ui::max_gradient_stops);
            device_.push_uniforms(r.cmd, gpu::ShaderStage::fragment, 0, &u, sizeof u);
            r.fragment_uniforms = c.gradient;
        }
    } else if (texture != r.bound_texture) {
        const gpu::TextureSamplerBinding binding{texture, sampler_};
        device_.bind_samplers(r.pass, gpu::ShaderStage::fragment, 0, &binding, 1);
        r.bound_texture = texture;
    }
    device_.set_scissor(r.pass, sc);
    device_.draw_indexed(r.pass, c.index_count, 1, r.index_base + c.first_index,
                         static_cast<int32_t>(r.vertex_base + c.vertex_offset), 0);
}

void UiRenderer::clip_mask(Run& r, const ui::UiCommand& c) {
    const uint32_t index = r.next_mask++;
    if (!r.masks || !open(r, layer(r, r.depth), true, false))
        return;
    if (c.mask_op == ui::UiMaskOp::intersect) {
        // Where the mask is and the geometry is too, the stencil is one more.
        geometry(r, c, Blend::none, Stencil::increment, 0);
        r.test = static_cast<uint8_t>(std::min(r.test + 1, 255));
        return;
    }
    // The mask cleared, to 0 for Set and 1 for SetInverse, then the geometry written with the other. Outside the
    // dirty rectangle the stencil is 0 already, so a Set clears only that rectangle and leaves its geometry's bounds;
    // a SetInverse writes the whole layer. An Intersect writes only where the mask is, within it.
    const bool inverse = c.mask_op == ui::UiMaskOp::set_inverse;
    const gpu::Rect whole{0, 0, int32_t(r.pass_width), int32_t(r.pass_height)};
    gpu::Rect clear = inverse ? whole : r.dirty;
    gpu::Rect written = whole;
    if (!inverse && index < r.mask_bound_count && r.mask_bounds[index].min[0] <= r.mask_bounds[index].max[0]) {
        // Viewport units to the pass's pixels, a pixel wider each way for the edges' rasterization.
        const MaskBounds& b = r.mask_bounds[index];
        const auto px = [&](float units, int axis, bool up) {
            const float p = (units - r.origin[axis]) * r.k[axis];
            const float limit = float(axis == 0 ? r.pass_width : r.pass_height);
            return static_cast<int32_t>(std::clamp(up ? std::ceil(p) + 1.0f : std::floor(p) - 1.0f, 0.0f, limit));
        };
        const int32_t x0 = px(b.min[0], 0, false), y0 = px(b.min[1], 1, false);
        written = {x0, y0, px(b.max[0], 0, true) - x0, px(b.max[1], 1, true) - y0};
    }
    r.dirty = written;
    gpu::GraphicsPipeline* p = pipeline(r.pass_format, Program::texture, Blend::none, Stencil::replace);
    if (p && clear.width > 0 && clear.height > 0) {
        if (p != r.bound) {
            device_.bind_pipeline(r.pass, p);
            r.bound = p;
        }
        if (!r.buffers_bound) {
            const gpu::BufferBinding vb{vertices_, 0};
            device_.bind_vertex_buffers(r.pass, 0, &vb, 1);
            device_.bind_index_buffer(r.pass, {indices_, 0}, gpu::IndexSize::u16);
            r.buffers_bound = true;
        }
        const uint8_t value = inverse ? 1 : 0;
        if (r.reference != value) {
            device_.set_stencil_reference(r.pass, value);
            r.reference = value;
        }
        if (!r.viewport_full) {
            device_.set_viewport(r.pass, {0.0f, 0.0f, float(r.pass_width), float(r.pass_height), 0.0f, 1.0f});
            r.viewport_full = true;
        }
        if (r.vertex_uniforms != -2) {
            const float identity[4] = {1, 1, 0, 0};
            device_.push_uniforms(r.cmd, gpu::ShaderStage::vertex, 0, identity, sizeof identity);
            r.vertex_uniforms = -2;
        }
        if (r.bound_texture != white_) {
            const gpu::TextureSamplerBinding binding{white_, sampler_};
            device_.bind_samplers(r.pass, gpu::ShaderStage::fragment, 0, &binding, 1);
            r.bound_texture = white_;
        }
        device_.set_scissor(r.pass, clear);
        device_.draw_indexed(r.pass, clear_index_count, 1, 0, 0, 0);
    }
    r.test = 1;
    geometry(r, c, Blend::none, Stencil::replace, inverse ? 0 : 1);
}

void UiRenderer::fullscreen(Run& r, gpu::Texture* into, bool stencil_pass, Program program, Blend blend,
                            Stencil stencil, const gpu::Rect& scissor, const gpu::Viewport& viewport, gpu::Texture* t0,
                            gpu::Texture* t1, const void* uniforms, uint32_t size) {
    if (scissor.width <= 0 || scissor.height <= 0 || !t0 || !open(r, into, stencil_pass, false))
        return;
    gpu::GraphicsPipeline* p =
        pipeline(r.pass_format, program, blend, r.pass_stencil && stencil == Stencil::none ? Stencil::off : stencil);
    if (!p)
        return;
    if (p != r.bound) {
        device_.bind_pipeline(r.pass, p);
        r.bound = p;
    }
    if (stencil == Stencil::test && r.reference != r.test) {
        device_.set_stencil_reference(r.pass, r.test);
        r.reference = r.test;
    }
    // A width of 0 means the pass's whole texture.
    if (viewport.width > 0) {
        device_.set_viewport(r.pass, viewport);
        r.viewport_full = false;
    } else if (!r.viewport_full) {
        device_.set_viewport(r.pass, {0.0f, 0.0f, float(r.pass_width), float(r.pass_height), 0.0f, 1.0f});
        r.viewport_full = true;
    }
    const gpu::TextureSamplerBinding bindings[2] = {{t0, sampler_}, {t1, sampler_}};
    device_.bind_samplers(r.pass, gpu::ShaderStage::fragment, 0, bindings, t1 ? 2 : 1);
    r.bound_texture = nullptr;
    if (size) {
        device_.push_uniforms(r.cmd, gpu::ShaderStage::fragment, 0, uniforms, size);
        r.fragment_uniforms = -1;
    }
    device_.set_scissor(r.pass, scissor);
    device_.draw(r.pass, 3, 1, 0, 0);
}

bool UiRenderer::copy(Run& r, gpu::Texture* from, gpu::Texture* to, const gpu::Rect& region) {
    close(r);
    gpu::CopyPass* pass = device_.begin_copy_pass(r.cmd);
    if (!pass)
        return false;
    const auto x = static_cast<uint32_t>(region.x), y = static_cast<uint32_t>(region.y);
    const bool ok = device_.copy(
        pass, {from, 0, 0, x, y, 0, static_cast<uint32_t>(region.width), static_cast<uint32_t>(region.height), 1},
        {to, 0, 0, x, y, 0}, false);
    device_.end_copy_pass(pass);
    return ok;
}

// RmlUi's GL3 blur: the region halved level times until sigma is at most 3, blurred vertically and horizontally
// with 7 taps, and scaled back into the region; the result in source, temp written.
void UiRenderer::blur(Run& r, float sigma, gpu::Texture* read, gpu::Texture* source, gpu::Texture* temp,
                      const gpu::Rect& region) {
    const Surfaces& s = *r.surfaces;
    const float W = static_cast<float>(s.width), H = static_cast<float>(s.height);
    const int n = static_cast<int>(sigma * (2.0f / 3.0f));
    int level = 0;
    while (level < 10 && (n >> (level + 1)) > 0)
        ++level;
    sigma = std::clamp(sigma / static_cast<float>(1 << level), 0.0f, 3.0f);
    BlurUniforms u{};
    float normalization = 0;
    for (int i = 0; i < 4; ++i) {
        u.weights[i] = std::fabs(sigma) < 0.1f
                           ? float(i == 0)
                           : std::exp(-float(i * i) / (2.0f * sigma * sigma)) / (std::sqrt(2.0f * 3.14159265f) * sigma);
        normalization += (i == 0 ? 1.0f : 2.0f) * u.weights[i];
    }
    for (float& w : u.weights)
        w /= normalization;

    int32_t x0 = region.x, y0 = region.y, x1 = region.x + region.width, y1 = region.y + region.height;
    const auto rect = [](int32_t a, int32_t b, int32_t c, int32_t d) { return gpu::Rect{a, b, c - a, d - b}; };
    const gpu::Viewport full{};
    // Halved with linear filtering; odd sizes scaled so the fetches fall between texels.
    const gpu::Viewport half{0, 0, float(std::max(s.width / 2, 1u)), float(std::max(s.height / 2, 1u)), 0, 1};
    CompositeUniforms down = copying(1);
    down.uv_scale[0] = s.width % 2 ? 1.0f - 1.0f / W : 1.0f;
    down.uv_scale[1] = s.height % 2 ? 1.0f - 1.0f / H : 1.0f;
    for (int i = 0; i < level; ++i) {
        x0 = (x0 + 1) / 2;
        y0 = (y0 + 1) / 2;
        x1 = std::max(x1 / 2, x0);
        y1 = std::max(y1 / 2, y0);
        const bool from_source = i % 2 == 0;
        fullscreen(r, from_source ? temp : source, false, Program::composite, Blend::replace, Stencil::none,
                   rect(x0, y0, x1, y1), half, from_source ? (i ? source : read) : temp, nullptr, &down, sizeof down);
    }
    const CompositeUniforms same = copying(1);
    if (level % 2 == 0)
        fullscreen(r, temp, false, Program::composite, Blend::replace, Stencil::none, rect(x0, y0, x1, y1), full,
                   level ? source : read, nullptr, &same, sizeof same);
    u.region_min[0] = (float(x0) + 0.5f) / W;
    u.region_min[1] = (float(y0) + 0.5f) / H;
    u.region_max[0] = (float(x1) - 0.5f) / W;
    u.region_max[1] = (float(y1) - 0.5f) / H;
    u.texel_offset[0] = 0;
    u.texel_offset[1] = 1.0f / H;
    fullscreen(r, source, false, Program::blur, Blend::replace, Stencil::none, rect(x0, y0, x1, y1), full, temp,
               nullptr, &u, sizeof u);
    // A transparent pixel around the region, so scaling it back blends nothing from outside.
    const CompositeUniforms clear = copying(0);
    fullscreen(r, temp, false, Program::composite, Blend::replace, Stencil::none,
               rect(std::max(x0 - 1, 0), std::max(y0 - 1, 0), std::min(x1 + 1, int32_t(s.width)),
                    std::min(y1 + 1, int32_t(s.height))),
               full, source, nullptr, &clear, sizeof clear);
    u.texel_offset[0] = 1.0f / W;
    u.texel_offset[1] = 0;
    fullscreen(r, temp, false, Program::blur, Blend::replace, Stencil::none, rect(x0, y0, x1, y1), full, source,
               nullptr, &u, sizeof u);
    // Back to the region at the exact power of two, for a steadier picture, and stretched over the region's edges
    // that it leaves: each pixel is drawn once.
    CompositeUniforms up = copying(1);
    up.uv_scale[0] = float(x1 - x0) / W;
    up.uv_scale[1] = float(y1 - y0) / H;
    up.uv_offset[0] = float(x0) / W;
    up.uv_offset[1] = float(y0) / H;
    const int32_t rx1 = region.x + region.width, ry1 = region.y + region.height;
    const int32_t tx0 = x0 << level, ty0 = y0 << level, tx1 = x1 << level, ty1 = y1 << level;
    const auto stretched = [&](const gpu::Rect& part) {
        if (part.width > 0 && part.height > 0)
            fullscreen(r, source, false, Program::composite, Blend::replace, Stencil::none, part,
                       {float(region.x), float(region.y), float(region.width), float(region.height), 0, 1}, temp,
                       nullptr, &up, sizeof up);
    };
    if (tx1 > tx0 && ty1 > ty0) {
        // The power of two lies within the region: x0 and y0 round up, x1 and y1 down.
        stretched(rect(region.x, region.y, rx1, ty0));
        stretched(rect(region.x, ty1, rx1, ry1));
        stretched(rect(region.x, ty0, tx0, ty1));
        stretched(rect(tx1, ty0, rx1, ty1));
        fullscreen(r, source, false, Program::composite, Blend::replace, Stencil::none, rect(tx0, ty0, tx1, ty1),
                   {float(tx0), float(ty0), float(tx1 - tx0), float(ty1 - ty0), 0, 1}, temp, nullptr, &up, sizeof up);
    } else {
        stretched(region);
    }
}

void UiRenderer::composite(Run& r, const ui::UiCommand& c) {
    gpu::Rect region;
    if (!scissor_of(r, c.clip, region) || (c.source == 0 && !r.base_readable))
        return; // the swapchain's image can't be read: a backdrop without its canvas is left out
    gpu::Texture* source = layer(r, c.source);
    gpu::Texture* destination = layer(r, c.destination);
    if (!source || !destination || c.first_filter > r.stream.filter_count ||
        c.filter_count > r.stream.filter_count - c.first_filter)
        return;
    const ui::UiFilter* filters = r.stream.filters + c.first_filter;
    // Opacity scales premultiplied colors, which every other filter keeps linear: it goes into the last draw.
    float factor = 1;
    uint32_t last = c.filter_count; // the last filter that draws
    for (uint32_t i = 0; i < c.filter_count; ++i) {
        if (filters[i].kind == ui::UiFilterKind::opacity)
            factor *= filters[i].value;
        else
            last = i;
    }
    const Stencil stencil = !r.masks ? Stencil::none : c.masked ? Stencil::test : Stencil::off;
    const Blend blend = c.blend == ui::UiBlend::replace ? Blend::replace : Blend::premultiplied;
    Surfaces& s = *r.surfaces;
    gpu::Texture* from = source;
    if (last < c.filter_count || c.source == c.destination) {
        const uint32_t usage = gpu::texture_color_target | gpu::texture_sampler;
        for (gpu::Texture*& t : s.scratch)
            if (!surface(s, t, s.format, usage, "overlay filter"))
                return;
        // The filters read the source where it is; a layer drawn into itself with none is copied first.
        if (last == c.filter_count) {
            if (!copy(r, source, s.scratch[0], region))
                return;
            from = s.scratch[0];
        }
        const float W = static_cast<float>(s.width), H = static_cast<float>(s.height);
        const float units = 0.5f * (r.k[0] + r.k[1]); // a sigma's pixels a viewport unit
        const gpu::Viewport full{};
        uint32_t cur = 0;
        for (uint32_t i = 0; i < c.filter_count; ++i) {
            const ui::UiFilter& f = filters[i];
            gpu::Texture* in = from; // the source, then the last filter's result
            gpu::Texture* out = s.scratch[(cur + 1) % 3];
            gpu::Texture* third = s.scratch[(cur + 2) % 3];
            switch (f.kind) {
            case ui::UiFilterKind::opacity: continue;
            case ui::UiFilterKind::blur:
                blur(r, f.sigma * units, in, s.scratch[cur], out, region);
                from = s.scratch[cur]; // the result stays in cur
                continue;
            case ui::UiFilterKind::drop_shadow: {
                ShadowUniforms u{};
                std::memcpy(u.color, f.color, sizeof u.color);
                u.uv_offset[0] = -f.offset[0] * r.k[0] / W;
                u.uv_offset[1] = -f.offset[1] * r.k[1] / H;
                u.region_min[0] = (float(region.x) + 0.5f) / W;
                u.region_min[1] = (float(region.y) + 0.5f) / H;
                u.region_max[0] = (float(region.x + region.width) - 0.5f) / W;
                u.region_max[1] = (float(region.y + region.height) - 0.5f) / H;
                fullscreen(r, out, false, Program::drop_shadow, Blend::replace, Stencil::none, region, full, in,
                           nullptr, &u, sizeof u);
                if (f.sigma * units >= 0.5f)
                    blur(r, f.sigma * units, out, out, third, region);
                const CompositeUniforms over = copying(1);
                fullscreen(r, out, false, Program::composite, Blend::premultiplied, Stencil::none, region, full, in,
                           nullptr, &over, sizeof over);
                break;
            }
            case ui::UiFilterKind::color_matrix:
                if (i == last && factor == 1.0f && in != destination) {
                    // The last filter, with no opacity after it, draws into the destination as the composite would.
                    fullscreen(r, destination, r.masks, Program::color_matrix, blend, stencil, region, full, in,
                               nullptr, f.matrix, sizeof f.matrix);
                    return;
                }
                fullscreen(r, out, false, Program::color_matrix, Blend::replace, Stencil::none, region, full, in,
                           nullptr, f.matrix, sizeof f.matrix);
                break;
            case ui::UiFilterKind::mask:
                if (!s.mask)
                    continue;
                fullscreen(r, out, false, Program::mask, Blend::replace, Stencil::none, region, full, in, s.mask,
                           nullptr, 0);
                break;
            }
            cur = (cur + 1) % 3;
            from = s.scratch[cur];
        }
    }
    const CompositeUniforms u = copying(factor);
    fullscreen(r, destination, r.masks, Program::composite, blend, stencil, region, {}, from, nullptr, &u, sizeof u);
}

void UiRenderer::run(Run& r) {
    for (uint32_t i = 0; i < r.stream.command_count; ++i) {
        const ui::UiCommand& c = r.stream.commands[i];
        switch (c.op) {
        case ui::UiOp::draw:
            geometry(r, c, Blend::premultiplied, r.masks ? (c.masked ? Stencil::test : Stencil::off) : Stencil::none,
                     r.test);
            break;
        case ui::UiOp::clip_mask: clip_mask(r, c); break;
        case ui::UiOp::push_layer:
            ++r.depth;
            (void)open(r, layer(r, r.depth), r.masks, true); // cleared to transparent
            break;
        case ui::UiOp::composite: composite(r, c); break;
        case ui::UiOp::pop_layer:
            if (r.depth)
                --r.depth;
            break;
        case ui::UiOp::save_mask: {
            Surfaces& s = *r.surfaces;
            gpu::Texture* top = layer(r, r.depth);
            if (top && r.depth &&
                surface(s, s.mask, s.format, gpu::texture_color_target | gpu::texture_sampler, "overlay mask"))
                (void)copy(r, top, s.mask, {0, 0, int32_t(r.width), int32_t(r.height)});
            break;
        }
        }
    }
    close(r);
}

// ---- Presents -------------------------------------------------------------------------------------------------

gpu::Texture* UiRenderer::canvas(gpu::Texture* target, uint32_t width, uint32_t height) {
    canvas_bound_ = nullptr;
    // OpenGL's default framebuffer 0 cannot attach the overlay's stencil clip mask texture; route masked frames
    // through the offscreen canvas so stencil clipping runs directly in an FBO with a single final blit to target.
    const bool need_canvas = reads_base_ || (masks_ && device_.caps().backend == gpu::Backend::gl);
    if (!need_canvas || commands_.empty() || !target || !width || !height)
        return nullptr;
    const gpu::Format format = device_.texture_desc(target).format;
    if (canvas_ && (canvas_width_ != width || canvas_height_ != height || canvas_format_ != format)) {
        device_.release(canvas_);
        canvas_ = nullptr;
    }
    if (!canvas_) {
        gpu::TextureDesc desc{};
        desc.type = gpu::TextureType::tex2d;
        desc.format = format;
        desc.usage = gpu::texture_color_target | gpu::texture_sampler;
        desc.width = width;
        desc.height = height;
        desc.debug_name = "overlay canvas";
        canvas_ = device_.create_texture(desc);
        if (!canvas_) {
            fail("the overlay's renderer cannot make its canvas: the overlay's backdrop is not drawn");
            return nullptr;
        }
        canvas_width_ = width;
        canvas_height_ = height;
        canvas_format_ = format;
    }
    canvas_bound_ = canvas_;
    return canvas_;
}

void UiRenderer::draw_over(gpu::CommandBuffer* cmd, gpu::Texture* target, uint32_t width, uint32_t height) {
    gpu::Texture* canvas = canvas_bound_;
    canvas_bound_ = nullptr;
    // Effects' textures a frame shown doesn't need go after a while.
    idle_frames_ = effects_ ? 0 : idle_frames_ + 1;
    if (idle_frames_ >= idle_release_frames && (main_.count() || canvas_)) {
        release(main_);
        if (canvas_ != canvas) {
            device_.release(canvas_);
            canvas_ = nullptr;
        }
    }
    if (!commands_.empty() && width && height) {
        const gpu::Format format = device_.texture_desc(target).format;
        if (main_.width != width || main_.height != height || main_.format != format) {
            release(main_);
            main_.width = width;
            main_.height = height;
            main_.format = format;
        }
        Run r;
        r.cmd = cmd;
        r.stream.commands = commands_.data();
        r.stream.command_count = static_cast<uint32_t>(commands_.size());
        r.stream.transforms = transforms_.data();
        r.stream.transform_count = static_cast<uint32_t>(transforms_.size());
        r.stream.filters = filters_.data();
        r.stream.filter_count = static_cast<uint32_t>(filters_.size());
        r.stream.gradients = gradients_.data();
        r.stream.gradient_count = static_cast<uint32_t>(gradients_.size());
        r.vertex_base = vertex_base_;
        r.index_base = index_base_;
        r.surfaces = &main_;
        r.base = canvas ? canvas : target;
        r.base_readable = canvas != nullptr;
        r.width = width;
        r.height = height;
        r.origin[0] = display_pos_[0];
        r.origin[1] = display_pos_[1];
        // Clip rectangles in viewport units to the target's pixels, whatever framebuffer scale the overlay had.
        r.k[0] = static_cast<float>(width) / display_size_[0];
        r.k[1] = static_cast<float>(height) / display_size_[1];
        r.masks = masks_;
        r.mask_bounds = mask_bounds_.data();
        r.mask_bound_count = static_cast<uint32_t>(mask_bounds_.size());
        run(r);
    }
    if (canvas) {
        gpu::BlitDesc blit{};
        blit.source = {canvas, 0, 0, 0, 0, 0, width, height, 1};
        blit.destination = {target, 0, 0, 0, 0, 0, width, height, 1};
        blit.filter = gpu::Filter::nearest;
        blit.load = gpu::LoadOp::dont_care;
        if (!device_.blit(cmd, blit))
            fail("the overlay's renderer cannot copy its canvas into a window: the window may show an old picture");
    }
}

} // namespace sonar::render
