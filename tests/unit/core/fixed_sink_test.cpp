// SPDX-License-Identifier: GPL-3.0-or-later
// Unit tests for the legacy console fixed-function stack: GlStateCache, smart 16-bit texture packing, FixedSink
// (native triangle strips, Opaque->Punch-Through->Translucent bucketing, CPU skinning & morphing, hardware AA),
// and FixedUiRenderer driven by a real RmlUi overlay with zero FBOs.
#include "render/fixed_sink.hpp"
#include "render/texture_convert.hpp"
#if defined(SONAR_WITH_UI)
#include "render/fixed_ui_renderer.hpp"
#include "ui/ui.hpp"
#endif

#include <gpu/fixed_driver.hpp>
#include <gpu/gl_state_cache.hpp>
#include <gpu/pvr_vq.hpp>
#include <sonar/base/memory.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/render.h>
#include <sonar/sonar.h>
#include <sonar/ui.h>

#include "sl_test.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

using namespace sonar;
using namespace sonar::gpu;
using namespace sonar::render;

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324) // structure was padded due to alignment specifier: holds alignas(32) FixedVertex
#endif
struct RecordedDraw {
    Primitive primitive = Primitive::triangle_list;
    FixedRasterState raster{};
    FixedFogState fog{};
    FixedLightingState lighting{};
    float projection[16] = {};
    float modelview[16] = {};
    float tex_matrix[16] = {};
    bool const_color_enabled = false;
    uint32_t const_color = 0xFFFFFFFFu;
    uint32_t tex0 = 0;
    uint32_t tex1 = 0;
    FixedTexEnv tex_env0 = FixedTexEnv::modulate;
    FixedTexEnv tex_env1 = FixedTexEnv::modulate;
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
    FixedVertex first_vertex{};
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

struct RecordedTex {
    uint32_t handle = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    FixedTexFormat format = FixedTexFormat::rgba8;
};

class RecordingFixedDriver final : public FixedDriver {
  public:
    RecordingFixedDriver(uint32_t max_samples, bool prefer_16bit, uint32_t min_tex = 1, uint32_t max_texels = 0,
                         bool has_tex_mtx = false) {
        std::snprintf(caps_.driver, sizeof caps_.driver, "gldc");
        std::snprintf(caps_.device_name, sizeof caps_.device_name, "Mock Dreamcast PowerVR2");
        caps_.width = 640;
        caps_.height = 480;
        caps_.max_samples = max_samples;
        caps_.max_texture_units = 2;
        caps_.min_texture_size = min_tex;
        caps_.max_texture_size = 1024;
        caps_.max_texture_texels = max_texels;
        caps_.prefer_16bit_textures = prefer_16bit;
        caps_.has_scissor = true;
        caps_.has_fog = true;
        caps_.has_texture_matrix = has_tex_mtx;
        caps_.has_native_strips = true;
        caps_.has_pvr_vq = true;
        caps_.has_split_translucent_list = true;
        cur_mv_[0] = cur_mv_[5] = cur_mv_[10] = cur_mv_[15] = 1.0f;
        cur_tex_mtx_[0] = cur_tex_mtx_[5] = cur_tex_mtx_[10] = cur_tex_mtx_[15] = 1.0f;
    }

    void destroy() override {
        if (owned)
            mem_delete(this);
    }

    const FixedCaps& caps() const override { return caps_; }
    bool begin_frame() override {
        ++begins;
        return true;
    }
    void end_frame() override { ++ends; }
    bool swap_buffers() override {
        ++swaps;
        return true;
    }
    bool set_samples(uint32_t samples) override {
        active_samples_ = samples > caps_.max_samples ? caps_.max_samples : (samples ? samples : 1u);
        return true;
    }
    uint32_t active_samples() const override { return active_samples_; }

    void set_viewport(int32_t, int32_t, int32_t, int32_t) override {}
    void set_scissor(bool enabled, int32_t, int32_t, int32_t, int32_t) override {
        if (enabled)
            ++scissors_enabled;
    }
    void clear(bool, const float[4], bool, float) override { ++clears; }
    void set_projection(const float m[16]) override { std::memcpy(cur_proj_, m, sizeof cur_proj_); }
    void set_modelview(const float m[16]) override { std::memcpy(cur_mv_, m, sizeof cur_mv_); }
    void set_texture_matrix(const float m[16]) override { std::memcpy(cur_tex_mtx_, m, sizeof cur_tex_mtx_); }
    void set_raster_state(const FixedRasterState& s) override { cur_raster_ = s; }
    void set_fog(const FixedFogState& f) override { cur_fog_ = f; }
    void set_lighting(const FixedLightingState& l) override { cur_lighting_ = l; }
    bool supports_constant_color() const override { return allow_const_color; }
    void set_constant_color(bool enabled, uint32_t rgba8) override {
        cur_const_enabled_ = enabled;
        cur_const_color_ = rgba8;
    }

    uint32_t create_texture(uint32_t width, uint32_t height, FixedTexFormat format, uint32_t, const void*, size_t,
                            const FixedSamplerState&) override {
        const uint32_t h = next_tex_++;
        (void)textures.push_back({h, width, height, format});
        return h;
    }
    void update_texture(uint32_t, uint32_t, uint32_t, uint32_t width, uint32_t height, FixedTexFormat fmt,
                        const void* data) override {
        ++tex_updates;
        last_update_format = fmt;
        if (fmt == FixedTexFormat::rgba8 && data && width && height) {
            std::memcpy(last_update_pixel, data, 4);
            has_last_update_pixel = true;
        }
    }
    void destroy_texture(uint32_t) override { ++tex_destroys; }
    void bind_texture(uint32_t unit, uint32_t handle, const FixedSamplerState*, FixedTexEnv env) override {
        if (unit == 0) {
            cur_tex0_ = handle;
            cur_tex_env0_ = env;
        } else if (unit == 1) {
            cur_tex1_ = handle;
            cur_tex_env1_ = env;
        }
    }
    bool read_framebuffer_rect(int32_t, int32_t, uint32_t width, uint32_t height, void* out_rgba) override {
        if (!caps_.has_framebuffer_copy || !out_rgba || !width || !height)
            return false;
        auto* dst = static_cast<uint8_t*>(out_rgba);
        for (size_t i = 0; i < size_t{width} * height; ++i)
            std::memcpy(dst + i * 4u, fb_fill_pixel, 4);
        return true;
    }

    void draw_arrays(Primitive primitive, const FixedVertex* vertices, const float*, uint32_t vertex_count) override {
        RecordedDraw rd{};
        rd.primitive = primitive;
        rd.raster = cur_raster_;
        rd.fog = cur_fog_;
        rd.lighting = cur_lighting_;
        std::memcpy(rd.projection, cur_proj_, sizeof cur_proj_);
        std::memcpy(rd.modelview, cur_mv_, sizeof cur_mv_);
        std::memcpy(rd.tex_matrix, cur_tex_mtx_, sizeof cur_tex_mtx_);
        rd.const_color_enabled = cur_const_enabled_;
        rd.const_color = cur_const_color_;
        rd.tex0 = cur_tex0_;
        rd.tex1 = cur_tex1_;
        rd.tex_env0 = cur_tex_env0_;
        rd.tex_env1 = cur_tex_env1_;
        rd.vertex_count = vertex_count;
        if (vertices && vertex_count)
            rd.first_vertex = vertices[0];
        (void)draws.push_back(rd);
    }
    void draw_indexed_u16(Primitive primitive, const FixedVertex* vertices, const float*, uint32_t vertex_count,
                          const uint16_t*, uint32_t index_count) override {
        RecordedDraw rd{};
        rd.primitive = primitive;
        rd.raster = cur_raster_;
        rd.fog = cur_fog_;
        rd.lighting = cur_lighting_;
        std::memcpy(rd.modelview, cur_mv_, sizeof cur_mv_);
        std::memcpy(rd.tex_matrix, cur_tex_mtx_, sizeof cur_tex_mtx_);
        rd.const_color_enabled = cur_const_enabled_;
        rd.const_color = cur_const_color_;
        rd.tex0 = cur_tex0_;
        rd.tex_env0 = cur_tex_env0_;
        rd.vertex_count = vertex_count;
        rd.index_count = index_count;
        if (vertices && vertex_count)
            rd.first_vertex = vertices[0];
        (void)draws.push_back(rd);
    }
    void draw_indexed_u32(Primitive primitive, const FixedVertex* vertices, const float*, uint32_t vertex_count,
                          const uint32_t*, uint32_t index_count) override {
        RecordedDraw rd{};
        rd.primitive = primitive;
        rd.raster = cur_raster_;
        rd.fog = cur_fog_;
        rd.lighting = cur_lighting_;
        std::memcpy(rd.modelview, cur_mv_, sizeof cur_mv_);
        std::memcpy(rd.tex_matrix, cur_tex_mtx_, sizeof cur_tex_mtx_);
        rd.const_color_enabled = cur_const_enabled_;
        rd.const_color = cur_const_color_;
        rd.tex0 = cur_tex0_;
        rd.tex_env0 = cur_tex_env0_;
        rd.vertex_count = vertex_count;
        rd.index_count = index_count;
        if (vertices && vertex_count)
            rd.first_vertex = vertices[0];
        (void)draws.push_back(rd);
    }

    bool owned = false;
    bool allow_const_color = false;
    FixedCaps caps_{};
    uint32_t active_samples_ = 1;
    uint32_t next_tex_ = 1;
    FixedRasterState cur_raster_{};
    FixedFogState cur_fog_{};
    FixedLightingState cur_lighting_{};
    float cur_proj_[16] = {};
    float cur_mv_[16] = {};
    float cur_tex_mtx_[16] = {};
    bool cur_const_enabled_ = false;
    uint32_t cur_const_color_ = 0xFFFFFFFFu;
    uint32_t cur_tex0_ = 0;
    uint32_t cur_tex1_ = 0;
    FixedTexEnv cur_tex_env0_ = FixedTexEnv::modulate;
    FixedTexEnv cur_tex_env1_ = FixedTexEnv::modulate;
    FixedTexFormat last_update_format = FixedTexFormat::rgba8;
    uint8_t fb_fill_pixel[4] = {0, 0, 0, 128};
    uint8_t last_update_pixel[4] = {};
    bool has_last_update_pixel = false;
    uint32_t begins = 0;
    uint32_t ends = 0;
    uint32_t swaps = 0;
    uint32_t clears = 0;
    uint32_t scissors_enabled = 0;
    uint32_t tex_updates = 0;
    uint32_t tex_destroys = 0;
    Vector<RecordedTex> textures;
    Vector<RecordedDraw> draws;
};

} // namespace

TEST_CASE("gl_state_cache: eliminates redundant GL state changes and resets on invalidate") {
    GlStateCache c{};
    c.valid = true;
    CHECK(c.should_set_cull_enabled(true));
    CHECK(!c.should_set_cull_enabled(true));
    CHECK(c.should_set_blend_enabled(true));
    CHECK(!c.should_set_blend_enabled(true));
    CHECK(c.should_bind_texture(0, 0x0DE1u, 42u));
    CHECK(!c.should_bind_texture(0, 0x0DE1u, 42u));
    CHECK(c.issued == 3);
    CHECK(c.avoided == 3);

    c.forget_texture(42u);
    CHECK(c.should_bind_texture(0, 0x0DE1u, 42u));

    c.invalidate();
    CHECK(c.should_set_blend_enabled(true));
    CHECK(c.should_bind_texture(0, 0x0DE1u, 42u));
}

TEST_CASE("fixed_sink: smart 16-bit texture packing chooses RGB565, RGB5A1, and RGBA4444") {
    Vector<uint16_t> out;

    // Fully opaque -> RGB565.
    const uint8_t opaque[8] = {255, 0, 0, 255, 0, 255, 0, 255};
    CHECK(pack_rgba8_smart_16bit(opaque, 2, 1, out) == FixedTexFormat::rgb565);
    CHECK(out.size() == 2);
    CHECK(out[0] == 0xF800u);
    CHECK(out[1] == 0x07E0u);

    // 1-bit punch-through alpha -> RGB5A1.
    const uint8_t cutout[8] = {255, 255, 255, 255, 0, 0, 255, 0};
    CHECK(pack_rgba8_smart_16bit(cutout, 2, 1, out) == FixedTexFormat::rgb5a1);
    uint8_t decoded[8] = {};
    rgb5a1_to_rgba8(reinterpret_cast<const uint8_t*>(out.data()), 2, 1, decoded);
    CHECK(decoded[3] == 255);
    CHECK(decoded[7] == 0);

    // Smooth translucent alpha -> RGBA4444.
    const uint8_t smooth[8] = {255, 128, 64, 128, 0, 255, 0, 255};
    CHECK(pack_rgba8_smart_16bit(smooth, 2, 1, out) == FixedTexFormat::rgba4444);
    rgba4444_to_rgba8(reinterpret_cast<const uint8_t*>(out.data()), 2, 1, decoded);
    CHECK(decoded[0] == 255);
    CHECK(decoded[3] > 100 && decoded[3] < 160);
}

TEST_CASE("fixed_sink: triangle strips, pass bucketing (OP->PT->TR), CPU morphing, and 2x AA") {
    RecordingFixedDriver driver(/*max_samples=*/2, /*prefer_16bit=*/true);
    sl_render_desc desc{};
    desc.width = 640;
    desc.height = 480;
    desc.samples = 4; // clamped to Dreamcast max_samples = 2

    RenderSink* sink = nullptr;
    CHECK(create_fixed_sink_with_driver(desc, 16, 16, 16, false, &driver, &sink) == SL_OK);
    REQUIRE(sink != nullptr);

    // Features advertise hardware AA (MSAA/FSAA) and CPU morph targets.
    CHECK((sink->features() & SL_RENDER_FEATURE_MSAA) != 0);
    CHECK((sink->features() & SL_RENDER_FEATURE_MORPH) != 0);
    CHECK(sink->samples() == 2);
    CHECK(sink->active_backend() == SL_GPU_BACKEND_GL1);
    CHECK(std::strcmp(sink->backend_driver(), "gldc") == 0);
    CHECK(sink->set_samples(1) == SL_OK);
    CHECK(sink->samples() == 1);
    CHECK(sink->set_samples(2) == SL_OK);
    CHECK(sink->samples() == 2);

    // Create a triangle-strip mesh with 1 morph target shifting vertex 0 by +2.0 on X.
    struct Vtx {
        float x, y, z;
        float u, v;
    };
    const Vtx verts[4] = {{0, 0, 0, 0, 0}, {1, 0, 0, 1, 0}, {0, 1, 0, 0, 1}, {1, 1, 0, 1, 1}};
    const float morph_pos[12] = {2.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    Mesh mesh{};
    mesh.vertex_count = 4;
    mesh.vertex_stride = sizeof(Vtx);
    mesh.primitive = SL_PRIMITIVE_TRIANGLE_STRIP;
    mesh.attribute_count = 2;
    mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, offsetof(Vtx, x)};
    mesh.attributes[1] = {SL_VERTEX_TEXCOORD, SL_VERTEX_FLOAT2, offsetof(Vtx, u)};
    mesh.morph_target_count = 1;
    const uint32_t mesh_id = handle_make_id(0, 1);
    sink->mesh_created(mesh_id, mesh, verts, nullptr, nullptr, nullptr, morph_pos, nullptr);

    // Create 3 materials: Translucent (id 0), Punch-Through (id 1), Opaque (id 2).
    Material m_tr{};
    m_tr.blend = SL_BLEND_ALPHA;
    const uint32_t mat_tr = handle_make_id(0, 1);
    sink->material_created(mat_tr, m_tr);

    Material m_pt{};
    m_pt.blend = SL_BLEND_OPAQUE;
    m_pt.alpha_cutoff = 0.5f;
    const uint32_t mat_pt = handle_make_id(1, 1);
    sink->material_created(mat_pt, m_pt);

    Material m_op{};
    m_op.blend = SL_BLEND_OPAQUE;
    const uint32_t mat_op = handle_make_id(2, 1);
    sink->material_created(mat_op, m_op);

    // Create an opaque RGBA8 texture -> auto-packed to RGB565 on Dreamcast.
    const uint8_t tex_rgba[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
    sonar::render::Texture tex{};
    tex.width = 2;
    tex.height = 2;
    tex.format = SL_TEXTURE_RGBA8;
    tex.mip_count = 1;
    const uint32_t tex_id = handle_make_id(0, 1);
    sink->texture_created(tex_id, tex, tex_rgba);

    // Build a minimal resolved frame recording TR, then PT, then OP.
    sl_view_desc vd{};
    vd.target = SL_TARGET_MAIN;
    vd.camera.view.m[0][0] = vd.camera.view.m[1][1] = vd.camera.view.m[2][2] = 1.0f;
    vd.camera.projection.m[0][0] = vd.camera.projection.m[1][1] = vd.camera.projection.m[2][2] =
        vd.camera.projection.m[3][3] = 1.0f;

    sl_mat34 ident{};
    ident.m[0][0] = ident.m[1][1] = ident.m[2][2] = 1.0f;
    sl_xform xf{1};
    sl_texture_binding tb{};
    tb.texture = {tex_id};
    const float morph_w = 0.5f;

    sl_resolved_draw rdraws[3] = {};
    const uint32_t mats[3] = {mat_tr, mat_pt, mat_op};
    for (int i = 0; i < 3; ++i) {
        rdraws[i].view = {1};
        rdraws[i].desc.mesh = {mesh_id};
        rdraws[i].desc.range = {0, 4};
        rdraws[i].desc.material = {mats[i]};
        rdraws[i].desc.xforms = &xf;
        rdraws[i].desc.xform_count = 1;
        rdraws[i].desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
        rdraws[i].desc.textures = &tb;
        rdraws[i].desc.texture_count = 1;
        if (i == 2) {
            rdraws[i].desc.morph_weights = &morph_w;
            rdraws[i].desc.morph_weight_count = 1;
        }
    }

    sl_resolved_frame rf{};
    rf.view_count = 1;
    rf.views = &vd;
    rf.draw_count = 3;
    rf.draws = rdraws;
    rf.xform_count = 1;
    rf.xforms = &ident;

    Frame frame{};
    REQUIRE(frame.order.resize(3));
    REQUIRE(frame.draw_ok.resize(3));
    REQUIRE(frame.view_first.resize(2));
    frame.order[0] = 0;
    frame.order[1] = 1;
    frame.order[2] = 2;
    frame.draw_ok[0] = frame.draw_ok[1] = frame.draw_ok[2] = 1;
    frame.view_first[0] = 0;
    frame.view_first[1] = 3;

    sink->present(rf, frame, nullptr, nullptr);

    // Verify 16-bit auto-packing uploaded as RGB565.
    bool saw_rgb565 = false;
    for (const RecordedTex& t : driver.textures)
        if (t.width == 2 && t.height == 2 && t.format == FixedTexFormat::rgb565)
            saw_rgb565 = true;
    CHECK(saw_rgb565);

    // Verify 3 draws submitted as native TRIANGLE_STRIP in Opaque -> Punch-Through -> Translucent order.
    REQUIRE(driver.draws.size() == 3);
    for (const RecordedDraw& d : driver.draws) {
        CHECK(d.primitive == Primitive::triangle_strip);
        CHECK(d.vertex_count == 4);
    }
    CHECK(!driver.draws[0].raster.blend && !driver.draws[0].raster.alpha_test); // Opaque first
    CHECK(!driver.draws[1].raster.blend && driver.draws[1].raster.alpha_test);  // Punch-through second
    CHECK(driver.draws[2].raster.blend);                                        // Translucent last

    // Verify CPU morph target moved vertex 0's X by 0.5 * 2.0 = 1.0 on the opaque draw!
    CHECK(std::fabs(driver.draws[0].first_vertex.x - 1.0f) < 1e-4f);

    sink->destroy();
}

TEST_CASE("fixed_sink: GX fog inversion, lighting channels, single-joint rigid fast path, and texel caps") {
    RecordingFixedDriver driver(/*max_samples=*/2, /*prefer_16bit=*/true, /*min_tex=*/8, /*max_texels=*/131072,
                                /*has_tex_mtx=*/false);
    driver.allow_const_color = true;
    sl_render_desc desc{};
    desc.width = 640;
    desc.height = 480;

    RenderSink* sink = nullptr;
    REQUIRE(create_fixed_sink_with_driver(desc, 16, 16, 16, false, &driver, &sink) == SL_OK);
    REQUIRE(sink != nullptr);

    // 1. Verify texel capping (512x512 -> 512x256 = 131072 texels) + dynamic RGBA8->RGBA4444 updates via FixedCaps.
    {
        Vector<uint8_t> big_rgba;
        REQUIRE(big_rgba.resize(512u * 512u * 4u, 255u));
        sonar::render::Texture t_big{};
        t_big.width = 512;
        t_big.height = 512;
        t_big.format = SL_TEXTURE_RGBA8;
        t_big.mip_count = 1;
        sink->texture_created(handle_make_id(0, 1), t_big, big_rgba.data());

        sonar::render::Texture t_dyn{};
        t_dyn.width = 16;
        t_dyn.height = 16;
        t_dyn.format = SL_TEXTURE_RGBA8;
        t_dyn.mip_count = 1;
        t_dyn.flags = SL_TEXTURE_DYNAMIC;
        sink->texture_created(handle_make_id(1, 1), t_dyn, nullptr);
        Vector<uint8_t> dyn_px;
        REQUIRE(dyn_px.resize(16u * 16u * 4u, 0x80u));
        sink->texture_updated(handle_make_id(1, 1), t_dyn, dyn_px.data());
    }

    // 2. Single-joint rigid mesh with normals (no weights) -> must use modelview directly, no CPU vertex copy!
    struct RigidVtx {
        float x, y, z;
        float nx, ny, nz;
        float u, v;
        uint8_t joints[4];
    };
    const RigidVtx verts[3] = {
        {1, 0, 0, 0, 1, 0, 0, 0, {0, 0, 0, 0}},
        {2, 0, 0, 0, 1, 0, 1, 0, {0, 0, 0, 0}},
        {1, 1, 0, 0, 1, 0, 0, 1, {0, 0, 0, 0}},
    };
    Mesh mesh{};
    mesh.vertex_count = 3;
    mesh.vertex_stride = sizeof(RigidVtx);
    mesh.primitive = SL_PRIMITIVE_TRIANGLES;
    mesh.has_joints = true;
    mesh.attribute_count = 4;
    mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, offsetof(RigidVtx, x)};
    mesh.attributes[1] = {SL_VERTEX_NORMAL, SL_VERTEX_FLOAT3, offsetof(RigidVtx, nx)};
    mesh.attributes[2] = {SL_VERTEX_TEXCOORD, SL_VERTEX_FLOAT2, offsetof(RigidVtx, u)};
    mesh.attributes[3] = {SL_VERTEX_JOINTS, SL_VERTEX_UINT8X4, offsetof(RigidVtx, joints)};
    const uint32_t mesh_id = handle_make_id(0, 1);
    sink->mesh_created(mesh_id, mesh, verts, nullptr, nullptr, nullptr, nullptr, nullptr);

    // 3. Combiner material with GX linear perspective fog, lit channel 0 (register material, light mask bit 0 only),
    //    and GX_DECAL stage 0.
    Material mat_lit{};
    mat_lit.blend = SL_BLEND_OPAQUE;
    mat_lit.has_combiner = true;
    mat_lit.combiner.stage_count = 1;
    mat_lit.combiner.stages[0].texture = 0;
    mat_lit.combiner.stages[0].color = {SL_CC_RASC, SL_CC_TEXC,    SL_CC_TEXA, SL_CC_ZERO, SL_TEV_ADD,
                                        SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    mat_lit.combiner.fog = SL_FOG_LINEAR;
    mat_lit.combiner.channel_count = 1;
    mat_lit.combiner.lighting[0] = {1,     SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                    0x01u, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
    mat_lit.combiner.lighting[2] = {0, SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                    0, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
    const uint32_t mat_lit_id = handle_make_id(0, 1);
    sink->material_created(mat_lit_id, mat_lit);

    // Unlit combiner material with register material color (blue, half alpha).
    Material mat_unlit{};
    mat_unlit.blend = SL_BLEND_ALPHA;
    mat_unlit.has_combiner = true;
    mat_unlit.combiner.stage_count = 1;
    mat_unlit.combiner.stages[0].texture = SL_COMBINER_NO_TEXTURE;
    mat_unlit.combiner.fog = SL_FOG_NONE;
    mat_unlit.combiner.channel_count = 1;
    mat_unlit.combiner.lighting[0] = {0, SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                      0, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
    mat_unlit.combiner.lighting[2] = {0, SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                      0, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
    const uint32_t mat_unlit_id = handle_make_id(1, 1);
    sink->material_created(mat_unlit_id, mat_unlit);

    // Perspective projection matching GX near=1, far=2000 (core z in [0, w]).
    const float near_z = 1.0f, far_z = 2000.0f;
    sl_view_desc vd{};
    vd.target = SL_TARGET_MAIN;
    vd.camera.view.m[0][0] = vd.camera.view.m[1][1] = vd.camera.view.m[2][2] = 1.0f;
    vd.camera.projection.m[0][0] = 1.0f;
    vd.camera.projection.m[1][1] = 1.0f;
    vd.camera.projection.m[2][2] = -far_z / (far_z - near_z);
    vd.camera.projection.m[2][3] = -(far_z * near_z) / (far_z - near_z);
    vd.camera.projection.m[3][2] = -1.0f;
    vd.camera.projection.m[3][3] = 0.0f;

    // Exact GXSetFog registers for startz=100, endz=1000, near=1, far=2000 (shift=2).
    const float range = 1000.0f - 100.0f;
    const float depth = far_z - near_z;
    sl_combiner_params cp{};
    cp.fog_b_shift = 2;
    cp.fog_a = (far_z * near_z) / (depth * range) / 4.0f;
    cp.fog_c = 100.0f / range;
    cp.fog_color[0] = 51;
    cp.fog_color[1] = 102;
    cp.fog_color[2] = 153;
    cp.ambient[0][0] = 51;
    cp.ambient[0][1] = 51;
    cp.ambient[0][2] = 51;
    cp.ambient[0][3] = 255;
    cp.material[0][0] = 255;
    cp.material[0][1] = 128;
    cp.material[0][2] = 64;
    cp.material[0][3] = 192;

    // Transform 1: rigid mesh translated by +10 on X; Transform 2: distant sun light at (0, 100000, 0);
    // Transform 3: 2D UV scroll (+0.25, +0.5).
    sl_mat34 xforms[3] = {};
    xforms[0].m[0][0] = xforms[0].m[1][1] = xforms[0].m[2][2] = 1.0f;
    xforms[0].m[0][3] = 10.0f;
    xforms[1].m[0][0] = xforms[1].m[1][1] = xforms[1].m[2][2] = 1.0f;
    xforms[1].m[1][3] = 100000.0f;
    xforms[2].m[0][0] = xforms[2].m[1][1] = xforms[2].m[2][2] = 1.0f;
    xforms[2].m[0][3] = 0.25f;
    xforms[2].m[1][3] = 0.5f;

    sl_light_desc lights[2] = {};
    lights[0].xform = {2};
    lights[0].color[0] = lights[0].color[1] = lights[0].color[2] = lights[0].color[3] = 255;
    lights[1].xform = {2};
    lights[1].color[0] = 255;
    lights[1].color[3] = 255;

    sl_xform draw_xf = {1};
    sl_xform tex_xf = {3};
    sl_light draw_lights[2] = {{1}, {2}};
    sl_texture_binding tb{};
    tb.texture = {handle_make_id(0, 1)};

    sl_resolved_draw rdraws[2] = {};
    rdraws[0].view = {1};
    rdraws[0].desc.mesh = {mesh_id};
    rdraws[0].desc.range = {0, 3};
    rdraws[0].desc.material = {mat_lit_id};
    rdraws[0].desc.xforms = &draw_xf;
    rdraws[0].desc.xform_count = 1;
    rdraws[0].desc.textures = &tb;
    rdraws[0].desc.texture_count = 1;
    rdraws[0].desc.texture_xforms = &tex_xf;
    rdraws[0].desc.texture_xform_count = 1;
    rdraws[0].desc.lights = draw_lights;
    rdraws[0].desc.light_count = 2;
    rdraws[0].desc.color = {1, 1, 1, 1};
    rdraws[0].desc.combiner_params = &cp;

    rdraws[1].view = {1};
    rdraws[1].desc.mesh = {mesh_id};
    rdraws[1].desc.range = {0, 3};
    rdraws[1].desc.material = {mat_unlit_id};
    rdraws[1].desc.xforms = &draw_xf;
    rdraws[1].desc.xform_count = 1;
    rdraws[1].desc.color = {1, 1, 1, 1};
    rdraws[1].desc.combiner_params = &cp;

    sl_resolved_frame rf{};
    rf.view_count = 1;
    rf.views = &vd;
    rf.draw_count = 2;
    rf.draws = rdraws;
    rf.xform_count = 3;
    rf.xforms = xforms;
    rf.light_count = 2;
    rf.lights = lights;

    Frame frame{};
    REQUIRE(frame.order.resize(2));
    REQUIRE(frame.draw_ok.resize(2));
    REQUIRE(frame.view_first.resize(2));
    frame.order[0] = 0;
    frame.order[1] = 1;
    frame.draw_ok[0] = frame.draw_ok[1] = 1;
    frame.view_first[0] = 0;
    frame.view_first[1] = 2;

    sink->present(rf, frame, nullptr, nullptr);

    // Verify FixedUiRenderer created its 8x8 white texture via caps.min_texture_size, our 512x512 texture was capped to
    // 512x256 (131072 texels) and packed to RGB565, and the dynamic texture updated in RGBA4444.
    bool saw_white_8x8 = false;
    bool saw_capped_rgb565 = false;
    bool saw_dyn_rgba4444 = false;
    for (const RecordedTex& t : driver.textures) {
        if (t.width == 8u && t.height == 8u && t.format == FixedTexFormat::rgba4444)
            saw_white_8x8 = true;
        if (t.width * t.height == 131072u && t.format == FixedTexFormat::rgb565)
            saw_capped_rgb565 = true;
        if (t.width == 16u && t.height == 16u && t.format == FixedTexFormat::rgba4444)
            saw_dyn_rgba4444 = true;
    }
#if defined(SONAR_WITH_UI)
    CHECK(saw_white_8x8);
#else
    (void)saw_white_8x8;
#endif
    CHECK(saw_capped_rgb565);
    CHECK(saw_dyn_rgba4444);
    CHECK(driver.tex_updates == 1u);
    CHECK(driver.last_update_format == FixedTexFormat::rgba4444);

    if (driver.draws.size() == 2) {
        // Draw 0 (opaque, lit): exact GX fog inversion (~100..1000), decal TexEnv, directional light (w=0) respecting
        // mask (1 light only), FixedColorMaterial::none carrying register material color, rigid modelview (+10 X) with
        // untransformed local vertex X=1, and CPU UV scroll (+0.25, +0.5).
        const RecordedDraw& d0 = driver.draws[0];
        CHECK(d0.fog.enabled);
        CHECK(!d0.fog.exp && !d0.fog.exp2);
        CHECK(std::fabs(d0.fog.start - 100.0f) < 0.25f);
        CHECK(std::fabs(d0.fog.end - 1000.0f) < 0.5f);
        CHECK(d0.tex_env0 == FixedTexEnv::decal);
        CHECK(d0.lighting.enabled);
        CHECK(d0.lighting.light_count == 1u);
        CHECK(!d0.lighting.lights[0].positional);
        CHECK(std::fabs(d0.lighting.lights[0].position[1] - 1.0f) < 1e-4f);
        CHECK(d0.lighting.lights[0].position[3] == 0.0f);
        CHECK(d0.lighting.color_material == FixedColorMaterial::none);
        CHECK(std::fabs(d0.lighting.material_diffuse[0] - 1.0f) < 1e-3f);
        CHECK(std::fabs(d0.lighting.material_diffuse[3] - 192.0f / 255.0f) < 1e-3f);
        CHECK(std::fabs(d0.modelview[12] - 10.0f) < 1e-4f);
        CHECK(std::fabs(d0.first_vertex.x - 1.0f) < 1e-4f);
        CHECK(std::fabs(d0.first_vertex.u - 0.25f) < 1e-4f);
        CHECK(std::fabs(d0.first_vertex.v - 0.5f) < 1e-4f);

        // Draw 1 (translucent, unlit): register material color applied via constant color with zero CPU vertex copy.
        const RecordedDraw& d1 = driver.draws[1];
        CHECK(!d1.fog.enabled);
        CHECK(!d1.lighting.enabled);
        CHECK(d1.const_color_enabled);
        CHECK((d1.const_color & 0xFFu) == 255u);
        CHECK(((d1.const_color >> 8) & 0xFFu) == 128u);
        CHECK(((d1.const_color >> 16) & 0xFFu) == 64u);
        CHECK(((d1.const_color >> 24) & 0xFFu) == 192u);
        CHECK(std::fabs(d1.modelview[12] - 10.0f) < 1e-4f);
        CHECK(std::fabs(d1.first_vertex.x - 1.0f) < 1e-4f);
    } else {
        CHECK(driver.draws.size() == 2);
    }

    sink->destroy();
}

TEST_CASE("fixed_sink: 2D overlay painter order, normal/position texgen, depth offset, and framebuffer copy") {
    RecordingFixedDriver driver(/*max_samples=*/1, /*prefer_16bit=*/false, /*min_tex=*/1, /*max_texels=*/0,
                                /*has_tex_mtx=*/true);
    driver.caps_.has_split_translucent_list = true;
    driver.caps_.has_framebuffer_copy = true;
    driver.fb_fill_pixel[0] = 0;
    driver.fb_fill_pixel[1] = 0;
    driver.fb_fill_pixel[2] = 0;
    driver.fb_fill_pixel[3] = 128; // alpha=0x80 -> RA4 intensity=0x11, alpha=0x88

    sl_render_desc rdesc{};
    rdesc.width = 640;
    rdesc.height = 480;
    rdesc.samples = 1;
    RenderSink* sink = nullptr;
    REQUIRE(create_fixed_sink_with_driver(rdesc, 8, 8, 8, false, &driver, &sink) == SL_OK);
    REQUIRE(sink != nullptr);

    struct PnVert {
        float x, y, z, nx, ny, nz;
    };
    const PnVert verts[3] = {
        {2.0f, 4.0f, 6.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f},
    };
    Mesh mesh{};
    mesh.vertex_count = 3;
    mesh.vertex_stride = sizeof(PnVert);
    mesh.index_format = SL_INDEX_NONE;
    mesh.primitive = SL_PRIMITIVE_TRIANGLES;
    mesh.attribute_count = 2;
    mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    mesh.attributes[1] = {SL_VERTEX_NORMAL, SL_VERTEX_FLOAT3, 12};
    const uint32_t mesh_id = handle_make_id(0, 1);
    sink->mesh_created(mesh_id, mesh, verts, nullptr, nullptr, nullptr, nullptr, nullptr);

    // Diffuse texture (slot 0) and copy-target shadow texture (slot 1).
    const uint8_t white_px[16] = {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255};
    sonar::render::Texture t0{};
    t0.width = 2;
    t0.height = 2;
    t0.format = SL_TEXTURE_RGBA8;
    t0.mip_count = 1;
    const uint32_t tex0_id = handle_make_id(0, 1);
    sink->texture_created(tex0_id, t0, white_px);

    sonar::render::Texture t_copy{};
    t_copy.width = 4;
    t_copy.height = 4;
    t_copy.format = SL_TEXTURE_RGBA8;
    t_copy.mip_count = 1;
    t_copy.flags = SL_TEXTURE_COPY_TARGET;
    const uint32_t tex_copy_id = handle_make_id(1, 1);
    sink->texture_created(tex_copy_id, t_copy, nullptr);

    // Material 0: 2D translucent dialog panel (depth_test off).
    Material m_panel{};
    m_panel.blend = SL_BLEND_ALPHA;
    m_panel.flags = SL_MATERIAL_NO_DEPTH_TEST | SL_MATERIAL_NO_DEPTH_WRITE;
    const uint32_t mat_panel = handle_make_id(0, 1);
    sink->material_created(mat_panel, m_panel);

    // Material 1: 2D opaque scrollbar drawn AFTER panel (must promote to ONE/ZERO on split-list GPUs).
    Material m_bar{};
    m_bar.blend = SL_BLEND_OPAQUE;
    m_bar.flags = SL_MATERIAL_NO_DEPTH_TEST | SL_MATERIAL_NO_DEPTH_WRITE;
    const uint32_t mat_bar = handle_make_id(1, 1);
    sink->material_created(mat_bar, m_bar);

    // Material 2: 3D envmap (stage 0 FROM_NORMAL) + projected shadow receiver (stage 1 DECAL FROM_POSITION) + depth
    // offset.
    Material m_env_shadow{};
    m_env_shadow.blend = SL_BLEND_OPAQUE;
    m_env_shadow.depth_offset = -0.05f;
    m_env_shadow.has_combiner = true;
    m_env_shadow.combiner.stage_count = 2;
    m_env_shadow.combiner.stages[0].texture = 0;
    m_env_shadow.combiner.stages[0].texcoord = 0;
    m_env_shadow.combiner.stages[0].color = {SL_CC_ZERO, SL_CC_TEXC, SL_CC_RASC, SL_CC_ZERO, SL_TEV_ADD, 0, 0, 1, 0};
    m_env_shadow.combiner.stages[1].texture = 1;
    m_env_shadow.combiner.stages[1].texcoord = 1;
    m_env_shadow.combiner.stages[1].color = {SL_CC_CPREV, SL_CC_TEXC, SL_CC_TEXA, SL_CC_ZERO, SL_TEV_ADD, 0, 0, 1, 0};
    m_env_shadow.combiner.texgen_count = 2;
    m_env_shadow.combiner.texgens[0] = {SL_TEXGEN_MATRIX, SL_TEXGEN_FROM_NORMAL, 0, 1, 0, 0};
    m_env_shadow.combiner.texgens[1] = {SL_TEXGEN_MATRIX, SL_TEXGEN_FROM_POSITION, 1, 1, 0, 0};
    const uint32_t mat_env_shadow = handle_make_id(2, 1);
    sink->material_created(mat_env_shadow, m_env_shadow);

    // View 0: shadow pass + copy to tex_copy_id; View 1: scene with env+shadow receiver, then translucent panel +
    // opaque bar.
    sl_view_desc views[2] = {};
    for (int i = 0; i < 2; ++i) {
        views[i].target = SL_TARGET_MAIN;
        views[i].camera.view.m[0][0] = views[i].camera.view.m[1][1] = views[i].camera.view.m[2][2] = 1.0f;
        views[i].camera.projection.m[0][0] = views[i].camera.projection.m[1][1] = views[i].camera.projection.m[2][2] =
            views[i].camera.projection.m[3][3] = 1.0f;
    }

    // Xform 1: identity; Xform 2: envmap (-0.5*nx + 0.5, -0.5*ny + 0.5); Xform 3: projected pos (s=x, t=y, q=2).
    sl_mat34 xforms[3] = {};
    xforms[0].m[0][0] = xforms[0].m[1][1] = xforms[0].m[2][2] = 1.0f;
    xforms[1].m[0][0] = -0.5f;
    xforms[1].m[0][3] = 0.5f;
    xforms[1].m[1][1] = -0.5f;
    xforms[1].m[1][3] = 0.5f;
    xforms[1].m[2][3] = 1.0f;
    xforms[2].m[0][0] = 0.5f;  // s = 0.5 * 2 = 1.0
    xforms[2].m[1][1] = 0.25f; // t = 0.25 * 4 = 1.0
    xforms[2].m[2][3] = 2.0f;  // q = 2.0 -> u1 = 0.5, v1 = 0.5

    sl_xform model_xf{1};
    sl_xform tex_xfs[2] = {{2}, {3}};
    sl_texture_binding binds[2] = {};
    binds[0].texture = {tex0_id};
    binds[1].texture = {tex_copy_id};

    sl_resolved_draw rdraws[3] = {};
    // Draw 0: env+shadow receiver in view 1.
    rdraws[0].view = {2};
    rdraws[0].desc.mesh = {mesh_id};
    rdraws[0].desc.range = {0, 3};
    rdraws[0].desc.material = {mat_env_shadow};
    rdraws[0].desc.xforms = &model_xf;
    rdraws[0].desc.xform_count = 1;
    rdraws[0].desc.texture_xforms = tex_xfs;
    rdraws[0].desc.texture_xform_count = 2;
    rdraws[0].desc.textures = binds;
    rdraws[0].desc.texture_count = 2;
    rdraws[0].desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
    // Draw 1: translucent panel in view 1.
    rdraws[1].view = {2};
    rdraws[1].desc.mesh = {mesh_id};
    rdraws[1].desc.range = {0, 3};
    rdraws[1].desc.material = {mat_panel};
    rdraws[1].desc.xforms = &model_xf;
    rdraws[1].desc.xform_count = 1;
    rdraws[1].desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
    // Draw 2: opaque 2D scrollbar after translucent panel in view 1.
    rdraws[2].view = {2};
    rdraws[2].desc.mesh = {mesh_id};
    rdraws[2].desc.range = {0, 3};
    rdraws[2].desc.material = {mat_bar};
    rdraws[2].desc.xforms = &model_xf;
    rdraws[2].desc.xform_count = 1;
    rdraws[2].desc.color = {1.0f, 1.0f, 1.0f, 1.0f};

    sl_copy_desc copy{};
    copy.view = {1}; // runs after view 0
    copy.source = {0, 0, 4, 4};
    copy.texture = {tex_copy_id};
    copy.format = SL_COPY_RA4;
    copy.flags = SL_COPY_FLAG_INTENSITY | SL_COPY_FLAG_CLEAR_COLOR | SL_COPY_FLAG_CLEAR_DEPTH;

    sl_resolved_frame rf{};
    rf.view_count = 2;
    rf.views = views;
    rf.draw_count = 3;
    rf.draws = rdraws;
    rf.xform_count = 3;
    rf.xforms = xforms;
    rf.copy_count = 1;
    rf.copies = &copy;

    Frame frame{};
    REQUIRE(frame.order.resize(3));
    REQUIRE(frame.draw_ok.resize(3));
    REQUIRE(frame.view_first.resize(3));
    frame.order[0] = 0;
    frame.order[1] = 1;
    frame.order[2] = 2;
    frame.draw_ok[0] = frame.draw_ok[1] = frame.draw_ok[2] = 1;
    frame.view_first[0] = 0;
    frame.view_first[1] = 0;
    frame.view_first[2] = 3;

    sink->present(rf, frame, nullptr, nullptr);

    // Copy ran RA4 + INTENSITY on {0,0,0,128}: Y=16 -> bits4(16)=0x11, alpha=bits4(128)=0x88.
    CHECK(driver.has_last_update_pixel);
    CHECK(driver.last_update_pixel[0] == 0x11u);
    CHECK(driver.last_update_pixel[3] == 0x88u);

    REQUIRE(driver.draws.size() == 3);
    // Draw 0: envmap u=0.0, v=0.5 (normal=(1,0,0)); projected shadow u1=0.5, v1=0.5; depth_offset folded into proj[14].
    const RecordedDraw& d0 = driver.draws[0];
    CHECK(d0.tex1 != 0);
    CHECK(d0.tex_env1 == FixedTexEnv::decal);
    CHECK(std::fabs(d0.first_vertex.u - 0.0f) < 1e-4f);
    CHECK(std::fabs(d0.first_vertex.v - 0.5f) < 1e-4f);
    CHECK(std::fabs(d0.first_vertex.u1 - 0.5f) < 1e-4f);
    CHECK(std::fabs(d0.first_vertex.v1 - 0.5f) < 1e-4f);
    CHECK(std::fabs(d0.projection[14] - (-1.1f)) < 1e-4f);

    // Draw 1: translucent panel; Draw 2: opaque 2D scrollbar stays AFTER panel and promotes to ONE/ZERO on PowerVR2.
    const RecordedDraw& d1 = driver.draws[1];
    const RecordedDraw& d2 = driver.draws[2];
    CHECK(d1.raster.blend && d1.raster.src_color == BlendFactor::src_alpha);
    CHECK(d2.raster.blend && d2.raster.src_color == BlendFactor::one && d2.raster.dst_color == BlendFactor::zero);

    sink->destroy();
}

#if defined(SONAR_WITH_UI)
TEST_CASE("fixed_ui_renderer: renders real RmlUi overlay pages with zero FBOs and RGBA4444 glyphs") {
    sl_init_desc init{};
    init.app_name = "fixed_ui_test";
    REQUIRE(sl_init(&init) == SL_OK);

    RecordingFixedDriver driver(/*max_samples=*/2, /*prefer_16bit=*/true);
    {
        FixedUiRenderer ui_renderer(driver);
        REQUIRE(ui_renderer.init());

        sl_ui_desc ud{};
        REQUIRE(sl_ui_init(&ud) == SL_OK);
        CHECK(ui_set_renderer(&ui_renderer));

        const sl_ui_item items[] = {
            {SL_UI_ITEM_SECTION, "Online"},
            {SL_UI_ITEM_TEXT, "Dreamcast Online Menu"},
        };
        sl_ui_page_desc page{};
        page.title = "Online";
        page.items = items;
        page.item_count = 2;
        sl_ui_page online_page{};
        CHECK(sl_ui_add_page(&page, &online_page) == SL_OK);
        CHECK(sl_ui_show() == SL_OK);

        sl_ui_frame_desc uf{};
        uf.width = 640;
        uf.height = 480;
        uf.framebuffer_scale = 1.0f;
        uf.delta_seconds = 1.0f / 60.0f;
        CHECK(sl_ui_frame(&uf) == SL_OK);

        CHECK(ui_renderer.texture_count() > 0);
        CHECK(ui_renderer.command_count() > 0);

        ui_renderer.draw_over(640, 480);
        CHECK(ui_renderer.draw_calls() > 0);
        CHECK(!driver.draws.empty());

        // On prefer_16bit_textures=true, every RmlUi glyph/white texture is quantized to RGBA4444.
        for (const RecordedTex& t : driver.textures)
            CHECK(t.format == FixedTexFormat::rgba4444);

        sl_ui_shutdown();
    }

    sl_shutdown();
}
#endif

TEST_CASE("pvr_vq: encodes PowerVR2 twiddled VQ losslessly for small palettes and sharply on 256x256 UI") {
    // Store-Queue alignment: every VQ texture >= 64x64 is a multiple of 32 bytes.
    CHECK(pvr_vq_bytes(64u) == 3072u);
    CHECK(pvr_vq_bytes(128u) == 6144u);
    CHECK(pvr_vq_bytes(256u) == 18432u);
    CHECK(pvr_vq_bytes(512u) == 67584u);
    CHECK(pvr_vq_bytes(64u) % 32u == 0u);
    CHECK(pvr_vq_bytes(128u) % 32u == 0u);
    CHECK(pvr_vq_bytes(256u) % 32u == 0u);

    // 1. Lossless roundtrip when <= 256 unique 2x2 blocks exist (all 3 PowerVR2 16-bit formats).
    const Pvr16Format fmts[3] = {Pvr16Format::rgb565, Pvr16Format::argb1555, Pvr16Format::argb4444};
    for (Pvr16Format fmt : fmts) {
        const uint32_t side = 64u;
        const size_t n_px = size_t{side} * side;
        const size_t n_blk = size_t{side >> 1} * (side >> 1);
        Vector<uint16_t> src;
        Vector<uint16_t> order;
        Vector<uint8_t> vq;
        Vector<uint16_t> dec;
        REQUIRE(src.resize(n_px));
        REQUIRE(order.resize(n_blk));
        REQUIRE(vq.resize(pvr_vq_bytes(side)));
        REQUIRE(dec.resize(n_px));

        // Fill with 64 distinct 2x2 patterns repeated across the 1024 blocks.
        for (size_t b = 0; b < n_blk; ++b) {
            const uint32_t pat = static_cast<uint32_t>(b & 63u);
            for (uint32_t p = 0; p < 4u; ++p) {
                const uint32_t r = ((pat + p * 7u) * 3u) & 0x0Fu;
                const uint32_t g = ((pat * 5u + p * 3u) + 1u) & 0x0Fu;
                const uint32_t bl = ((pat * 11u + p) + 2u) & 0x0Fu;
                const uint32_t a = (pat & 1u) ? 15u : ((p & 1u) ? 15u : 0u);
                if (fmt == Pvr16Format::rgb565)
                    src[b * 4u + p] = static_cast<uint16_t>(((r << 1) << 11) | ((g << 2) << 5) | (bl << 1));
                else if (fmt == Pvr16Format::argb1555)
                    src[b * 4u + p] =
                        static_cast<uint16_t>(((a ? 1u : 0u) << 15) | ((r << 1) << 10) | ((g << 1) << 5) | (bl << 1));
                else
                    src[b * 4u + p] = static_cast<uint16_t>((a << 12) | (r << 8) | (g << 4) | bl);
            }
        }
        REQUIRE(encode_pvr_vq_twiddled(src.data(), side, fmt, order.data(), vq.data()));
        REQUIRE(decode_pvr_vq_twiddled(vq.data(), side, dec.data()));
        CHECK(std::memcmp(src.data(), dec.data(), n_px * sizeof(uint16_t)) == 0);
    }

    // 2. 256x256 ARGB4444 UI texture: transparent background + gradient band + sharp white glyphs stays crisp.
    const uint32_t side = 256u;
    const size_t n_px = size_t{side} * side;
    const size_t n_blk = size_t{side >> 1} * (side >> 1);
    Vector<uint16_t> src;
    Vector<uint16_t> order;
    Vector<uint8_t> vq;
    Vector<uint16_t> dec;
    REQUIRE(src.resize(n_px));
    REQUIRE(order.resize(n_blk));
    REQUIRE(vq.resize(pvr_vq_bytes(side)));
    REQUIRE(dec.resize(n_px));

    for (size_t b = 0; b < n_blk; ++b) {
        if (b < 10000u) {
            // Transparent background
            src[b * 4u + 0u] = 0x0000u;
            src[b * 4u + 1u] = 0x0000u;
            src[b * 4u + 2u] = 0x0000u;
            src[b * 4u + 3u] = 0x0000u;
        } else if (b < 13000u) {
            // Smooth cyan gradient band
            const uint32_t t = static_cast<uint32_t>((b - 10000u) * 15u / 3000u);
            const uint16_t px = static_cast<uint16_t>((0xFu << 12) | (0u << 8) | (t << 4) | 0xFu);
            src[b * 4u + 0u] = px;
            src[b * 4u + 1u] = px;
            src[b * 4u + 2u] = px;
            src[b * 4u + 3u] = px;
        } else {
            // Crisp white text edges (left opaque, right clear; top opaque, bottom clear)
            const uint16_t w = 0xFFFFu;
            const uint16_t z = 0x0000u;
            const uint32_t kind = static_cast<uint32_t>(b & 3u);
            src[b * 4u + 0u] = w;
            src[b * 4u + 1u] = (kind == 0u || kind == 2u) ? w : z;
            src[b * 4u + 2u] = (kind == 1u || kind == 2u) ? w : z;
            src[b * 4u + 3u] = (kind == 2u) ? w : z;
        }
    }

    REQUIRE(encode_pvr_vq_twiddled(src.data(), side, Pvr16Format::argb4444, order.data(), vq.data()));
    REQUIRE(decode_pvr_vq_twiddled(vq.data(), side, dec.data()));

    uint64_t total_abs_err = 0;
    uint32_t max_alpha_err = 0;
    for (size_t i = 0; i < n_px; ++i) {
        const int a0 = (src[i] >> 12) & 0xF;
        const int r0 = (src[i] >> 8) & 0xF;
        const int g0 = (src[i] >> 4) & 0xF;
        const int b0 = src[i] & 0xF;
        const int a1 = (dec[i] >> 12) & 0xF;
        const int r1 = (dec[i] >> 8) & 0xF;
        const int g1 = (dec[i] >> 4) & 0xF;
        const int b1 = dec[i] & 0xF;
        const uint32_t ae = static_cast<uint32_t>(a0 > a1 ? a0 - a1 : a1 - a0);
        if (ae > max_alpha_err)
            max_alpha_err = ae;
        total_abs_err += ae + static_cast<uint32_t>(r0 > r1 ? r0 - r1 : r1 - r0) +
                         static_cast<uint32_t>(g0 > g1 ? g0 - g1 : g1 - g0) +
                         static_cast<uint32_t>(b0 > b1 ? b0 - b1 : b1 - b0);
    }
    // Exact alpha edges and near-zero quantization error across all 65,536 texels.
    CHECK(max_alpha_err == 0u);
    CHECK(total_abs_err == 0u);
}

TEST_CASE("fixed_sink: software lighting evaluates diffuse + color_material modes and disables GL lighting") {
    RecordingFixedDriver driver(/*max_samples=*/1, /*prefer_16bit=*/true);
    driver.caps_.software_lighting = true;
    driver.caps_.compact_scratch = true;
    sl_render_desc rdesc{};
    rdesc.width = 640;
    rdesc.height = 480;
    rdesc.samples = 1;
    RenderSink* sink = nullptr;
    REQUIRE(create_fixed_sink_with_driver(rdesc, 16, 16, 16, false, &driver, &sink) == SL_OK);
    REQUIRE(sink != nullptr);

    struct V {
        float p[3];
        float n[3];
        uint8_t c[4];
    };
    const V verts[3] = {
        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {128, 255, 64, 200}},
        {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {128, 255, 64, 200}},
        {{0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {128, 255, 64, 200}},
    };
    const uint16_t idx[3] = {0, 1, 2};
    Mesh mesh{};
    mesh.vertex_count = 3;
    mesh.vertex_stride = sizeof(V);
    mesh.index_count = 3;
    mesh.index_format = SL_INDEX_U16;
    mesh.primitive = SL_PRIMITIVE_TRIANGLES;
    mesh.attribute_count = 3;
    mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    mesh.attributes[1] = {SL_VERTEX_NORMAL, SL_VERTEX_FLOAT3, 12};
    mesh.attributes[2] = {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4, 24};
    const uint32_t mesh_id = handle_make_id(0, 1);
    sink->mesh_created(mesh_id, mesh, verts, idx, nullptr, nullptr, nullptr, nullptr);

    // Three lit materials exercising FixedColorMaterial::none, ambient_and_diffuse, and emission.
    Material mats[3]{};
    for (int i = 0; i < 3; ++i) {
        mats[i].blend = SL_BLEND_OPAQUE;
        mats[i].has_combiner = true;
        mats[i].combiner.stage_count = 1;
        mats[i].combiner.channel_count = 1;
        mats[i].combiner.lighting[0] = {1,     SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                        0x01u, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
        mats[i].combiner.lighting[2] = {0, SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                        0, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
    }
    // 1: material_source=VERTEX -> FixedColorMaterial::ambient_and_diffuse
    mats[1].combiner.lighting[0].material_source = SL_CHANNEL_FROM_VERTEX;
    // 2: ambient_source=VERTEX -> FixedColorMaterial::emission
    mats[2].combiner.lighting[0].ambient_source = SL_CHANNEL_FROM_VERTEX;
    for (uint32_t i = 0; i < 3; ++i)
        sink->material_created(handle_make_id(i, 1), mats[i]);

    sl_view_desc vd{};
    vd.target = SL_TARGET_MAIN;
    vd.camera.view.m[0][0] = vd.camera.view.m[1][1] = vd.camera.view.m[2][2] = 1.0f;
    vd.camera.projection.m[0][0] = vd.camera.projection.m[1][1] = vd.camera.projection.m[2][2] =
        vd.camera.projection.m[3][3] = 1.0f;

    sl_combiner_params cp{};
    cp.ambient[0][0] = cp.ambient[0][1] = cp.ambient[0][2] = 51; // 0.2
    cp.ambient[0][3] = 255;
    cp.material[0][0] = cp.material[0][1] = cp.material[0][2] = cp.material[0][3] = 255;

    // Xform 1: identity model; Xform 2: distant directional light at (0, 0, +100000).
    sl_mat34 xforms[2]{};
    xforms[0].m[0][0] = xforms[0].m[1][1] = xforms[0].m[2][2] = 1.0f;
    xforms[1].m[0][0] = xforms[1].m[1][1] = xforms[1].m[2][2] = 1.0f;
    xforms[1].m[2][3] = 100000.0f;
    sl_xform model_xf{1};

    sl_light_desc light_desc{};
    light_desc.xform = {2};
    light_desc.color[0] = 255;
    light_desc.color[1] = 128;
    light_desc.color[2] = 0;
    light_desc.color[3] = 255;
    sl_light draw_light{1};

    sl_resolved_draw rdraws[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        rdraws[i].view = {1};
        rdraws[i].desc.mesh = {mesh_id};
        rdraws[i].desc.range = {0, 3};
        rdraws[i].desc.material = {handle_make_id(i, 1)};
        rdraws[i].desc.xforms = &model_xf;
        rdraws[i].desc.xform_count = 1;
        rdraws[i].desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
        rdraws[i].desc.combiner_params = &cp;
        rdraws[i].desc.lights = &draw_light;
        rdraws[i].desc.light_count = 1;
    }

    sl_resolved_frame rf{};
    rf.view_count = 1;
    rf.views = &vd;
    rf.draw_count = 3;
    rf.draws = rdraws;
    rf.xform_count = 2;
    rf.xforms = xforms;
    rf.light_count = 1;
    rf.lights = &light_desc;

    Frame frame{};
    REQUIRE(frame.order.resize(3));
    REQUIRE(frame.draw_ok.resize(3));
    REQUIRE(frame.view_first.resize(2));
    for (uint32_t i = 0; i < 3; ++i) {
        frame.order[i] = i;
        frame.draw_ok[i] = 1;
    }
    frame.view_first[0] = 0;
    frame.view_first[1] = 3;

    sink->present(rf, frame, nullptr, nullptr);
    REQUIRE(driver.draws.size() == 3);
    for (const RecordedDraw& d : driver.draws) {
        // Software lighting bypasses driver GL lighting entirely.
        CHECK(!d.lighting.enabled);
    }
    // Draw 0 (none, material=white, ambient=0.2, light=(1,0.5,0) along +Z): vertex 0 (n=+Z) -> (1.0, 0.7, 0.2).
    const uint32_t c0 = driver.draws[0].first_vertex.color;
    CHECK((c0 & 0xFFu) >= 250u);
    CHECK(((c0 >> 8) & 0xFFu) >= 170u && ((c0 >> 8) & 0xFFu) <= 185u);
    CHECK(((c0 >> 16) & 0xFFu) >= 45u && ((c0 >> 16) & 0xFFu) <= 56u);
    // Draw 1 (ambient_and_diffuse, vertex color=(128,255,64)): R modulated by ~0.5, G stays ~178.
    const uint32_t c1 = driver.draws[1].first_vertex.color;
    CHECK((c1 & 0xFFu) >= 120u && (c1 & 0xFFu) <= 135u);
    CHECK(((c1 >> 8) & 0xFFu) >= 170u && ((c1 >> 8) & 0xFFu) <= 185u);
    // Draw 2 (emission, vertex color added as ambient): R saturated, G saturated (~1.0), B ~0.25.
    const uint32_t c2 = driver.draws[2].first_vertex.color;
    CHECK((c2 & 0xFFu) >= 250u);
    CHECK(((c2 >> 8) & 0xFFu) >= 250u);
    CHECK(((c2 >> 16) & 0xFFu) >= 58u && ((c2 >> 16) & 0xFFu) <= 70u);

    sink->destroy();
}

TEST_CASE("fixed_sink: rigid single-joint morphed mesh keeps local morph and reuses skin cache") {
    RecordingFixedDriver driver(/*max_samples=*/1, /*prefer_16bit=*/true);
    driver.caps_.compact_scratch = true;
    sl_render_desc rdesc{};
    rdesc.width = 640;
    rdesc.height = 480;
    rdesc.samples = 1;
    RenderSink* sink = nullptr;
    REQUIRE(create_fixed_sink_with_driver(rdesc, 16, 16, 16, false, &driver, &sink) == SL_OK);
    REQUIRE(sink != nullptr);

    struct V {
        float p[3];
        uint8_t j[4];
        float w[4];
    };
    const V verts[3] = {
        {{1.0f, 0.0f, 0.0f}, {0, 0, 0, 0}, {1.0f, 0.0f, 0.0f, 0.0f}},
        {{2.0f, 0.0f, 0.0f}, {0, 0, 0, 0}, {1.0f, 0.0f, 0.0f, 0.0f}},
        {{1.0f, 1.0f, 0.0f}, {0, 0, 0, 0}, {1.0f, 0.0f, 0.0f, 0.0f}},
    };
    const uint16_t idx[3] = {0, 1, 2};
    const float morph_pos[9] = {
        3.0f, 4.0f, 0.0f, // v0 delta -> (1 + 0.5*3, 0 + 0.5*4, 0) = (2.5, 2.0, 0.0)
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };
    Mesh mesh{};
    mesh.vertex_count = 3;
    mesh.vertex_stride = sizeof(V);
    mesh.index_count = 3;
    mesh.index_format = SL_INDEX_U16;
    mesh.primitive = SL_PRIMITIVE_TRIANGLES;
    mesh.morph_target_count = 1;
    mesh.attribute_count = 3;
    mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    mesh.attributes[1] = {SL_VERTEX_JOINTS, SL_VERTEX_UINT8X4, 12};
    mesh.attributes[2] = {SL_VERTEX_WEIGHTS, SL_VERTEX_FLOAT4, 16};
    const uint32_t mesh_id = handle_make_id(0, 1);
    sink->mesh_created(mesh_id, mesh, verts, idx, nullptr, nullptr, morph_pos, nullptr);

    Material mat{};
    mat.blend = SL_BLEND_OPAQUE;
    const uint32_t mat_id = handle_make_id(0, 1);
    sink->material_created(mat_id, mat);

    sl_view_desc vd{};
    vd.target = SL_TARGET_MAIN;
    vd.camera.view.m[0][0] = vd.camera.view.m[1][1] = vd.camera.view.m[2][2] = 1.0f;
    vd.camera.projection.m[0][0] = vd.camera.projection.m[1][1] = vd.camera.projection.m[2][2] =
        vd.camera.projection.m[3][3] = 1.0f;

    // Joint 0 translates by (+10, 0, 0); rigid-joint morphed path passes local morphed verts with modelview=joint0!
    sl_mat34 xf{};
    xf.m[0][0] = xf.m[1][1] = xf.m[2][2] = 1.0f;
    xf.m[0][3] = 10.0f;
    sl_xform model_xf{1};
    const float mw = 0.5f;

    sl_resolved_draw rdraws[2]{};
    for (int i = 0; i < 2; ++i) {
        rdraws[i].view = {1};
        rdraws[i].desc.mesh = {mesh_id};
        rdraws[i].desc.range = {0, 3};
        rdraws[i].desc.material = {mat_id};
        rdraws[i].desc.xforms = &model_xf;
        rdraws[i].desc.xform_count = 1;
        rdraws[i].desc.morph_weights = &mw;
        rdraws[i].desc.morph_weight_count = 1;
        rdraws[i].desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
    }

    sl_resolved_frame rf{};
    rf.view_count = 1;
    rf.views = &vd;
    rf.draw_count = 2;
    rf.draws = rdraws;
    rf.xform_count = 1;
    rf.xforms = &xf;

    Frame frame{};
    REQUIRE(frame.order.resize(2));
    REQUIRE(frame.draw_ok.resize(2));
    REQUIRE(frame.view_first.resize(2));
    frame.order[0] = 0;
    frame.order[1] = 1;
    frame.draw_ok[0] = frame.draw_ok[1] = 1;
    frame.view_first[0] = 0;
    frame.view_first[1] = 2;

    sink->present(rf, frame, nullptr, nullptr);
    REQUIRE(driver.draws.size() == 2);
    // Rigid-joint morphed vertices stay in local space (2.5, 2.0, 0.0) while joint translation is in modelview[12].
    for (const RecordedDraw& d : driver.draws) {
        CHECK(std::fabs(d.first_vertex.x - 2.5f) < 1e-4f);
        CHECK(std::fabs(d.first_vertex.y - 2.0f) < 1e-4f);
        CHECK(std::fabs(d.modelview[12] - 10.0f) < 1e-4f);
    }

    sink->destroy();
}

TEST_CASE("fixed_sink: sparse software-lit draw compacts referenced vertices and chunks large strips") {
    RecordingFixedDriver driver(/*max_samples=*/1, /*prefer_16bit=*/true);
    driver.caps_.compact_scratch = true;
    driver.caps_.software_lighting = true;
    sl_render_desc rdesc{};
    rdesc.width = 640;
    rdesc.height = 480;
    rdesc.samples = 1;
    RenderSink* sink = nullptr;
    REQUIRE(create_fixed_sink_with_driver(rdesc, 16, 16, 16, false, &driver, &sink) == SL_OK);
    REQUIRE(sink != nullptr);

    struct V {
        float p[3];
        float n[3];
        uint8_t c[4];
    };
    constexpr uint32_t kVerts = 4096u;
    Vector<V> verts;
    REQUIRE(verts.resize(kVerts));
    for (uint32_t i = 0; i < kVerts; ++i) {
        verts[i] = {{static_cast<float>(i), 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {255, 255, 255, 255}};
    }
    const uint16_t sparse_idx[3] = {5u, 2000u, 4090u};
    Mesh sparse_mesh{};
    sparse_mesh.vertex_count = kVerts;
    sparse_mesh.vertex_stride = sizeof(V);
    sparse_mesh.index_count = 3;
    sparse_mesh.index_format = SL_INDEX_U16;
    sparse_mesh.primitive = SL_PRIMITIVE_TRIANGLES;
    sparse_mesh.attribute_count = 3;
    sparse_mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    sparse_mesh.attributes[1] = {SL_VERTEX_NORMAL, SL_VERTEX_FLOAT3, 12};
    sparse_mesh.attributes[2] = {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4, 24};
    const uint32_t sparse_id = handle_make_id(0, 1);
    sink->mesh_created(sparse_id, sparse_mesh, verts.data(), sparse_idx, nullptr, nullptr, nullptr, nullptr);

    // Strip with 1200 unique vertices (> 1020 staging chunk cap) must split cleanly into 2 draw calls.
    constexpr uint32_t kStripLen = 1200u;
    Vector<uint16_t> strip_idx;
    REQUIRE(strip_idx.resize(kStripLen));
    for (uint32_t i = 0; i < kStripLen; ++i)
        strip_idx[i] = static_cast<uint16_t>(i);
    Mesh strip_mesh{};
    strip_mesh.vertex_count = kVerts;
    strip_mesh.vertex_stride = sizeof(V);
    strip_mesh.index_count = kStripLen;
    strip_mesh.index_format = SL_INDEX_U16;
    strip_mesh.primitive = SL_PRIMITIVE_TRIANGLE_STRIP;
    strip_mesh.attribute_count = 3;
    strip_mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    strip_mesh.attributes[1] = {SL_VERTEX_NORMAL, SL_VERTEX_FLOAT3, 12};
    strip_mesh.attributes[2] = {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4, 24};
    const uint32_t strip_id = handle_make_id(1, 1);
    sink->mesh_created(strip_id, strip_mesh, verts.data(), strip_idx.data(), nullptr, nullptr, nullptr, nullptr);

    Material lit_mat{};
    lit_mat.blend = SL_BLEND_OPAQUE;
    lit_mat.has_combiner = true;
    lit_mat.combiner.stage_count = 1;
    lit_mat.combiner.stages[0].texture = SL_COMBINER_NO_TEXTURE;
    lit_mat.combiner.channel_count = 1;
    lit_mat.combiner.lighting[0] = {1,     SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                    0x01u, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
    lit_mat.combiner.lighting[2] = {0, SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                    0, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
    const uint32_t mat_id = handle_make_id(0, 1);
    sink->material_created(mat_id, lit_mat);

    sl_view_desc vd{};
    vd.target = SL_TARGET_MAIN;
    vd.camera.view.m[0][0] = vd.camera.view.m[1][1] = vd.camera.view.m[2][2] = 1.0f;
    vd.camera.projection.m[0][0] = vd.camera.projection.m[1][1] = vd.camera.projection.m[2][2] =
        vd.camera.projection.m[3][3] = 1.0f;

    sl_mat34 xforms[2]{};
    xforms[0].m[0][0] = xforms[0].m[1][1] = xforms[0].m[2][2] = 1.0f;
    xforms[1].m[0][0] = xforms[1].m[1][1] = xforms[1].m[2][2] = 1.0f;
    xforms[1].m[2][3] = 100000.0f;
    sl_xform model_xf{1};
    sl_light_desc light{};
    light.xform = {2};
    light.color[0] = 204; // 0.8
    light.color[1] = 102; // 0.4
    light.color[2] = 51;  // 0.2
    light.color[3] = 255;
    sl_light draw_light{1};
    sl_combiner_params cp{};
    cp.material[0][0] = cp.material[0][1] = cp.material[0][2] = cp.material[0][3] = 255;
    cp.ambient[0][0] = cp.ambient[0][1] = cp.ambient[0][2] = 51; // 0.2
    cp.ambient[0][3] = 255;

    sl_resolved_draw rdraws[2]{};
    rdraws[0].view = {1};
    rdraws[0].desc.mesh = {sparse_id};
    rdraws[0].desc.range = {0, 3};
    rdraws[0].desc.material = {mat_id};
    rdraws[0].desc.xforms = &model_xf;
    rdraws[0].desc.xform_count = 1;
    rdraws[0].desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
    rdraws[0].desc.combiner_params = &cp;
    rdraws[0].desc.lights = &draw_light;
    rdraws[0].desc.light_count = 1;

    rdraws[1] = rdraws[0];
    rdraws[1].desc.mesh = {strip_id};
    rdraws[1].desc.range = {0, kStripLen};

    sl_resolved_frame rf{};
    rf.view_count = 1;
    rf.views = &vd;
    rf.draw_count = 2;
    rf.draws = rdraws;
    rf.xform_count = 2;
    rf.xforms = xforms;
    rf.light_count = 1;
    rf.lights = &light;

    Frame frame{};
    REQUIRE(frame.order.resize(2));
    REQUIRE(frame.draw_ok.resize(2));
    REQUIRE(frame.view_first.resize(2));
    frame.order[0] = 0;
    frame.order[1] = 1;
    frame.draw_ok[0] = frame.draw_ok[1] = 1;
    frame.view_first[0] = 0;
    frame.view_first[1] = 2;

    sink->present(rf, frame, nullptr, nullptr);
    // Draw 0: compacted to 3 unique vertices (NOT 4086-vertex span!). Draw 1: split into 2 chunks <= 1020 verts each.
    REQUIRE(driver.draws.size() == 3);
    CHECK(driver.draws[0].vertex_count == 3u);
    CHECK(driver.draws[0].index_count == 3u);
    CHECK(std::fabs(driver.draws[0].first_vertex.x - 5.0f) < 1e-4f);
    CHECK((driver.draws[0].first_vertex.color & 0xFFu) >= 250u);
    CHECK(((driver.draws[0].first_vertex.color >> 8) & 0xFFu) >= 145u &&
          ((driver.draws[0].first_vertex.color >> 8) & 0xFFu) <= 160u);
    CHECK(driver.draws[1].vertex_count <= 1020u);
    CHECK(driver.draws[2].vertex_count <= 1020u);
    CHECK(driver.draws[1].index_count + driver.draws[2].index_count >= kStripLen + 2u);

    sink->destroy();
}

TEST_CASE("fixed_sink: sparse skinned software-lit mesh fuses skinning and lighting") {
    RecordingFixedDriver driver(/*max_samples=*/1, /*prefer_16bit=*/true);
    driver.caps_.compact_scratch = true;
    driver.caps_.software_lighting = true;
    sl_render_desc rdesc{};
    rdesc.width = 640;
    rdesc.height = 480;
    rdesc.samples = 1;
    RenderSink* sink = nullptr;
    REQUIRE(create_fixed_sink_with_driver(rdesc, 16, 16, 16, false, &driver, &sink) == SL_OK);
    REQUIRE(sink != nullptr);

    struct V {
        float p[3];
        uint8_t c[4];
    };
    constexpr uint32_t kVerts = 3000u;
    Vector<V> verts;
    Vector<uint32_t> term_starts;
    Vector<sl_mesh_term> terms;
    REQUIRE(verts.resize(kVerts));
    REQUIRE(term_starts.resize(kVerts + 1u));
    REQUIRE(terms.resize(kVerts));
    for (uint32_t i = 0; i < kVerts; ++i) {
        verts[i] = {{0.0f, 0.0f, 0.0f}, {255, 255, 255, 255}};
        term_starts[i] = i;
        terms[i] = {0u, 1.0f, {1.0f, 2.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    }
    term_starts[kVerts] = kVerts;
    const uint16_t idx[3] = {10u, 1500u, 2990u};

    Mesh mesh{};
    mesh.vertex_count = kVerts;
    mesh.vertex_stride = sizeof(V);
    mesh.index_count = 3;
    mesh.index_format = SL_INDEX_U16;
    mesh.primitive = SL_PRIMITIVE_TRIANGLES;
    mesh.terms = true;
    mesh.term_count = kVerts;
    mesh.attribute_count = 2;
    mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    mesh.attributes[1] = {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4, 12};
    const uint32_t mesh_id = handle_make_id(0, 1);
    sink->mesh_created(mesh_id, mesh, verts.data(), idx, term_starts.data(), terms.data(), nullptr, nullptr);

    Material mat{};
    mat.blend = SL_BLEND_OPAQUE;
    mat.has_combiner = true;
    mat.combiner.stage_count = 1;
    mat.combiner.stages[0].texture = SL_COMBINER_NO_TEXTURE;
    mat.combiner.channel_count = 1;
    mat.combiner.lighting[0] = {1,     SL_CHANNEL_FROM_VERTEX, SL_CHANNEL_FROM_REGISTER,
                                0x01u, SL_DIFFUSE_CLAMP,       SL_ATTENUATION_NONE};
    mat.combiner.lighting[2] = {0, SL_CHANNEL_FROM_VERTEX, SL_CHANNEL_FROM_REGISTER,
                                0, SL_DIFFUSE_CLAMP,       SL_ATTENUATION_NONE};
    const uint32_t mat_id = handle_make_id(0, 1);
    sink->material_created(mat_id, mat);

    sl_view_desc vd{};
    vd.target = SL_TARGET_MAIN;
    vd.camera.view.m[0][0] = vd.camera.view.m[1][1] = vd.camera.view.m[2][2] = 1.0f;
    vd.camera.projection.m[0][0] = vd.camera.projection.m[1][1] = vd.camera.projection.m[2][2] =
        vd.camera.projection.m[3][3] = 1.0f;

    sl_mat34 xforms[2]{};
    xforms[0].m[0][0] = xforms[0].m[1][1] = xforms[0].m[2][2] = 1.0f;
    xforms[0].m[0][3] = 7.0f;
    xforms[0].m[1][3] = 3.0f;
    xforms[1].m[0][0] = xforms[1].m[1][1] = xforms[1].m[2][2] = 1.0f;
    xforms[1].m[2][3] = 100000.0f;
    sl_xform model_xf{1};
    sl_light_desc light{};
    light.xform = {2};
    light.color[0] = light.color[1] = light.color[2] = 128; // 0.5
    light.color[3] = 255;
    sl_light draw_light{1};
    sl_combiner_params cp{};
    cp.material[0][0] = cp.material[0][1] = cp.material[0][2] = cp.material[0][3] = 255;
    cp.ambient[0][0] = cp.ambient[0][1] = cp.ambient[0][2] = 64; // 0.25
    cp.ambient[0][3] = 255;

    sl_resolved_draw rdraw{};
    rdraw.view = {1};
    rdraw.desc.mesh = {mesh_id};
    rdraw.desc.range = {0, 3};
    rdraw.desc.material = {mat_id};
    rdraw.desc.xforms = &model_xf;
    rdraw.desc.xform_count = 1;
    rdraw.desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
    rdraw.desc.combiner_params = &cp;
    rdraw.desc.lights = &draw_light;
    rdraw.desc.light_count = 1;

    sl_resolved_frame rf{};
    rf.view_count = 1;
    rf.views = &vd;
    rf.draw_count = 1;
    rf.draws = &rdraw;
    rf.xform_count = 2;
    rf.xforms = xforms;
    rf.light_count = 1;
    rf.lights = &light;

    Frame frame{};
    REQUIRE(frame.order.resize(1));
    REQUIRE(frame.draw_ok.resize(1));
    REQUIRE(frame.view_first.resize(2));
    frame.order[0] = 0;
    frame.draw_ok[0] = 1;
    frame.view_first[0] = 0;
    frame.view_first[1] = 1;

    sink->present(rf, frame, nullptr, nullptr);
    REQUIRE(driver.draws.size() == 1);
    CHECK(driver.draws[0].vertex_count == 3u);
    CHECK(std::fabs(driver.draws[0].first_vertex.x - 8.0f) < 1e-4f);
    CHECK(std::fabs(driver.draws[0].first_vertex.y - 5.0f) < 1e-4f);
    // ambient 0.25 + directional 0.50 = 0.75 -> ~191.
    const uint32_t r = driver.draws[0].first_vertex.color & 0xFFu;
    CHECK(r >= 186u && r <= 196u);

    sink->destroy();
}

TEST_CASE("fixed_sink: custom ONE/ZERO blend with alpha test and coplanar LEQUAL submission order") {
    RecordingFixedDriver driver(/*max_samples=*/1, /*prefer_16bit=*/true);
    sl_render_desc rdesc{};
    rdesc.width = 640;
    rdesc.height = 480;
    rdesc.samples = 1;
    RenderSink* sink = nullptr;
    REQUIRE(create_fixed_sink_with_driver(rdesc, 16, 16, 16, false, &driver, &sink) == SL_OK);
    REQUIRE(sink != nullptr);

    struct V {
        float p[3];
    };
    const V verts_a[3] = {{{1.0f, 0.0f, 0.0f}}, {{2.0f, 0.0f, 0.0f}}, {{1.0f, 1.0f, 0.0f}}};
    const V verts_b[3] = {{{9.0f, 0.0f, 0.0f}}, {{10.0f, 0.0f, 0.0f}}, {{9.0f, 1.0f, 0.0f}}};
    Mesh mesh{};
    mesh.vertex_count = 3;
    mesh.vertex_stride = sizeof(V);
    mesh.primitive = SL_PRIMITIVE_TRIANGLES;
    mesh.attribute_count = 1;
    mesh.attributes[0] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    const uint32_t mesh_a = handle_make_id(0, 1);
    const uint32_t mesh_b = handle_make_id(1, 1);
    sink->mesh_created(mesh_a, mesh, verts_a, nullptr, nullptr, nullptr, nullptr, nullptr);
    sink->mesh_created(mesh_b, mesh, verts_b, nullptr, nullptr, nullptr, nullptr, nullptr);

    // Speech-bubble text material: GX_BM_BLEND(ONE, ZERO) + alpha test.
    Material m_text{};
    m_text.blend = SL_BLEND_CUSTOM;
    m_text.blend_equation = {SL_BLEND_FACTOR_ONE, SL_BLEND_FACTOR_ZERO, SL_BLEND_OP_ADD,
                             SL_BLEND_FACTOR_ONE, SL_BLEND_FACTOR_ZERO, SL_BLEND_OP_ADD};
    m_text.alpha_cutoff = 0.5f;
    m_text.flags = SL_MATERIAL_NO_DEPTH_TEST | SL_MATERIAL_NO_DEPTH_WRITE;
    const uint32_t mat_text = handle_make_id(0, 1);
    sink->material_created(mat_text, m_text);

    // Translucent speech bubble background drawn before text.
    Material m_bubble{};
    m_bubble.blend = SL_BLEND_ALPHA;
    m_bubble.flags = SL_MATERIAL_NO_DEPTH_TEST | SL_MATERIAL_NO_DEPTH_WRITE;
    const uint32_t mat_bubble = handle_make_id(1, 1);
    sink->material_created(mat_bubble, m_bubble);

    // 3D depth-writing LEQUAL opaque material (e.g. head + coplanar face mesh).
    Material m_3d{};
    m_3d.blend = SL_BLEND_OPAQUE;
    m_3d.depth_compare = SL_DEPTH_LEQUAL;
    const uint32_t mat_3d = handle_make_id(2, 1);
    sink->material_created(mat_3d, m_3d);

    sl_view_desc views[2]{};
    // View 0: 3D perspective projection (m[3][3] == 0).
    views[0].target = SL_TARGET_MAIN;
    views[0].camera.view.m[0][0] = views[0].camera.view.m[1][1] = views[0].camera.view.m[2][2] = 1.0f;
    views[0].camera.projection.m[0][0] = views[0].camera.projection.m[1][1] = 1.0f;
    views[0].camera.projection.m[2][2] = -1.0f;
    views[0].camera.projection.m[3][2] = -1.0f;
    // View 1: 2D orthographic UI view.
    views[1].target = SL_TARGET_MAIN;
    views[1].camera.view.m[0][0] = views[1].camera.view.m[1][1] = views[1].camera.view.m[2][2] = 1.0f;
    views[1].camera.projection.m[0][0] = views[1].camera.projection.m[1][1] = views[1].camera.projection.m[2][2] =
        views[1].camera.projection.m[3][3] = 1.0f;

    sl_mat34 xf{};
    xf.m[0][0] = xf.m[1][1] = xf.m[2][2] = 1.0f;
    sl_xform model_xf{1};

    sl_resolved_draw rdraws[6]{};
    // View 0: submit mesh_b, mesh_a, mesh_b (must NOT be reordered by mesh_id!).
    for (int i = 0; i < 3; ++i) {
        rdraws[i].view = {1};
        rdraws[i].desc.mesh = {i == 1 ? mesh_a : mesh_b};
        rdraws[i].desc.range = {0, 3};
        rdraws[i].desc.material = {mat_3d};
        rdraws[i].desc.xforms = &model_xf;
        rdraws[i].desc.xform_count = 1;
        rdraws[i].desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
    }
    // View 1: text before bubble stays punch-through (blend=false, alpha_test=true); text after bubble promotes to
    // smooth alpha blend (src_alpha, one_minus_src_alpha) rather than opaque ONE/ZERO!
    rdraws[3] = rdraws[0];
    rdraws[3].view = {2};
    rdraws[3].desc.mesh = {mesh_a};
    rdraws[3].desc.material = {mat_text};
    rdraws[4] = rdraws[3];
    rdraws[4].desc.material = {mat_bubble};
    rdraws[5] = rdraws[3];
    rdraws[5].desc.material = {mat_text};

    sl_resolved_frame rf{};
    rf.view_count = 2;
    rf.views = views;
    rf.draw_count = 6;
    rf.draws = rdraws;
    rf.xform_count = 1;
    rf.xforms = &xf;

    Frame frame{};
    REQUIRE(frame.order.resize(6));
    REQUIRE(frame.draw_ok.resize(6));
    REQUIRE(frame.view_first.resize(3));
    for (uint32_t i = 0; i < 6; ++i) {
        frame.order[i] = i;
        frame.draw_ok[i] = 1;
    }
    frame.view_first[0] = 0;
    frame.view_first[1] = 3;
    frame.view_first[2] = 6;

    sink->present(rf, frame, nullptr, nullptr);
    REQUIRE(driver.draws.size() == 6);
    // 3D submission order preserved: mesh_b (x=9), mesh_a (x=1), mesh_b (x=9).
    CHECK(std::fabs(driver.draws[0].first_vertex.x - 9.0f) < 1e-4f);
    CHECK(std::fabs(driver.draws[1].first_vertex.x - 1.0f) < 1e-4f);
    CHECK(std::fabs(driver.draws[2].first_vertex.x - 9.0f) < 1e-4f);
    // Speech-bubble text before bubble: punch-through (blend=false, alpha_test=true).
    CHECK(!driver.draws[3].raster.blend);
    CHECK(driver.draws[3].raster.alpha_test);
    // Speech-bubble text after translucent bubble: promoted to SRC_ALPHA / ONE_MINUS_SRC_ALPHA (never black boxes!).
    CHECK(driver.draws[5].raster.blend);
    CHECK(driver.draws[5].raster.src_color == BlendFactor::src_alpha);
    CHECK(driver.draws[5].raster.dst_color == BlendFactor::one_minus_src_alpha);

    sink->destroy();
}

TEST_CASE("pvr_vq: samples full texture across all quadrants when unique blocks exceed 256") {
    constexpr uint32_t kSide = 64u;
    constexpr uint32_t kBlocks = (kSide / 2u) * (kSide / 2u); // 1024 blocks (> 256)
    Vector<uint16_t> twid;
    REQUIRE(twid.resize(size_t{kSide} * kSide));
    // Fill each of the 4 Morton quadrants with a distinct base hue plus per-block variation (> 256 unique blocks).
    for (uint32_t b = 0; b < kBlocks; ++b) {
        const uint32_t q = b / (kBlocks / 4u);
        const uint32_t v = b & 31u;
        uint16_t px = 0u;
        if (q == 0u)
            px = static_cast<uint16_t>((31u << 11) | (v << 5)); // red + green gradient
        else if (q == 1u)
            px = static_cast<uint16_t>((v << 11) | (63u << 5)); // green + red gradient
        else if (q == 2u)
            px = static_cast<uint16_t>((v << 5) | 31u); // blue + green gradient
        else
            px = static_cast<uint16_t>((31u << 11) | (63u << 5) | v); // yellow + blue gradient
        for (uint32_t p = 0; p < 4u; ++p)
            twid[size_t{b} * 4u + p] = px;
    }

    Vector<uint8_t> vq;
    Vector<uint16_t> decoded;
    REQUIRE(vq.resize(pvr_vq_bytes(kSide)));
    REQUIRE(decoded.resize(size_t{kSide} * kSide));
    REQUIRE(encode_pvr_vq_twiddled(twid.data(), kSide, Pvr16Format::rgb565, nullptr, vq.data()));
    REQUIRE(decode_pvr_vq_twiddled(vq.data(), kSide, decoded.data()));

    // Verify the final quadrant (q == 3, yellow) retained bright R and G rather than collapsing to q == 0 colors.
    const uint16_t q3_px = decoded[size_t{kBlocks - 1u} * 4u];
    const uint32_t r = (q3_px >> 11) & 31u;
    const uint32_t g = (q3_px >> 5) & 63u;
    CHECK(r >= 24u);
    CHECK(g >= 48u);
}

TEST_CASE("fixed_sink: texture_caps mirrors driver hardware constraints") {
    sl_render_desc rdesc{};
    rdesc.width = 640;
    rdesc.height = 480;
    rdesc.samples = 1;

    // Constrained console driver (16-bit textures, compact scratch, texel budget).
    {
        RecordingFixedDriver driver(/*max_samples=*/2, /*prefer_16bit=*/true);
        driver.caps_.compact_scratch = true;
        driver.caps_.max_texture_texels = 65536u;
        RenderSink* sink = nullptr;
        REQUIRE(create_fixed_sink_with_driver(rdesc, 8, 8, 8, false, &driver, &sink) == SL_OK);
        REQUIRE(sink != nullptr);
        const sl_render_texture_caps caps = sink->texture_caps();
        CHECK_EQ(caps.max_texture_texels, 65536u);
        CHECK_EQ(caps.cache_frames_kept, 6u);
        CHECK_EQ(caps.prefer_16bit, 1u);
        CHECK_EQ(caps.supports_bc1, 0u);
        CHECK_EQ(caps.supports_mipmaps, 0u);
        CHECK_EQ(caps.compact_scratch, 1u);
        sink->destroy();
    }

    // Unrestricted fixed-function driver (e.g. desktop GL1 or high-RAM console).
    {
        RecordingFixedDriver driver(/*max_samples=*/4, /*prefer_16bit=*/false);
        driver.caps_.compact_scratch = false;
        driver.caps_.max_texture_texels = 0u;
        RenderSink* sink = nullptr;
        REQUIRE(create_fixed_sink_with_driver(rdesc, 8, 8, 8, false, &driver, &sink) == SL_OK);
        REQUIRE(sink != nullptr);
        const sl_render_texture_caps caps = sink->texture_caps();
        CHECK_EQ(caps.max_texture_texels, 0u);
        CHECK_EQ(caps.cache_frames_kept, 1800u);
        CHECK_EQ(caps.prefer_16bit, 0u);
        CHECK_EQ(caps.supports_bc1, 0u);
        CHECK_EQ(caps.supports_mipmaps, 1u);
        CHECK_EQ(caps.compact_scratch, 0u);
        sink->destroy();
    }
}
