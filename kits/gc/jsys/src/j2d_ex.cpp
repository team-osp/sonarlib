// SPDX-License-Identifier: GPL-3.0-or-later
#include <sonar/fmt/gx/projection.h>
#include <sonar/fmt/gx/texture_cache.h>
#include <sonar/kit.h>
#include <sonar/kit/jsys/j2d_ex.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

namespace {

uint8_t map_gx_bf(uint8_t gx_factor, bool is_src) {
    switch (gx_factor) {
    case SL_GX_BL_ZERO: return SL_BLEND_FACTOR_ZERO;
    case SL_GX_BL_ONE: return SL_BLEND_FACTOR_ONE;
    case SL_GX_BL_COLOR: return is_src ? SL_BLEND_FACTOR_DST_COLOR : SL_BLEND_FACTOR_SRC_COLOR;
    case SL_GX_BL_INVCOLOR: return is_src ? SL_BLEND_FACTOR_INV_DST_COLOR : SL_BLEND_FACTOR_INV_SRC_COLOR;
    case SL_GX_BL_SRCALPHA: return SL_BLEND_FACTOR_SRC_ALPHA;
    case SL_GX_BL_INVSRCALPHA: return SL_BLEND_FACTOR_INV_SRC_ALPHA;
    case SL_GX_BL_DSTALPHA: return SL_BLEND_FACTOR_DST_ALPHA;
    case SL_GX_BL_INVDSTALPHA: return SL_BLEND_FACTOR_INV_DST_ALPHA;
    default: return is_src ? SL_BLEND_FACTOR_SRC_ALPHA : SL_BLEND_FACTOR_INV_SRC_ALPHA;
    }
}

sl_depth_compare map_gx_zfunc(uint8_t f) {
    switch (f) {
    case SL_GX_NEVER: return SL_DEPTH_NEVER;
    case SL_GX_LESS: return SL_DEPTH_LESS;
    case SL_GX_EQUAL: return SL_DEPTH_EQUAL;
    case SL_GX_LEQUAL: return SL_DEPTH_LEQUAL;
    case SL_GX_GREATER: return SL_DEPTH_GREATER;
    case SL_GX_NEQUAL: return SL_DEPTH_NEQUAL;
    case SL_GX_GEQUAL: return SL_DEPTH_GEQUAL;
    default: return SL_DEPTH_LEQUAL;
    }
}

sl_cull map_gx_cull(uint8_t c) {
    // GameCube GX front faces wind clockwise; sonarlib core front faces wind counter-clockwise.
    switch (c) {
    case SL_GX_CULL_FRONT: return SL_CULL_BACK;
    case SL_GX_CULL_BACK: return SL_CULL_FRONT;
    default: return SL_CULL_NONE;
    }
}

sl_wrap map_wrap(uint8_t w) {
    if (w == 0)
        return SL_WRAP_CLAMP;
    if (w == 2)
        return SL_WRAP_MIRROR;
    return SL_WRAP_REPEAT;
}

void build_default_combiner(const sl_jsys_ex_state& st, sl_combiner_output out_fmt, sl_combiner_desc* comb,
                            sl_combiner_params* params) {
    *comb = sl_combiner_desc{};
    *params = sl_combiner_params{};
    for (int t = 0; t < 4; ++t)
        for (int c = 0; c < 4; ++c)
            comb->swap[t][c] = static_cast<uint8_t>(c);
    comb->output = static_cast<uint8_t>(out_fmt);

    const bool has_tex = st.texture_count > 0 && st.textures[0].texture.id != 0;
    const bool remap =
        (st.black_color[0] != 0 || st.black_color[1] != 0 || st.black_color[2] != 0 || st.black_color[3] != 0 ||
         st.white_color[0] != 255 || st.white_color[1] != 255 || st.white_color[2] != 255 || st.white_color[3] != 255);

    if (has_tex && remap) {
        // Stage 0: lerp(REG0=black, REG1=white, TEX); Stage 1: PREV * RAS.
        comb->stage_count = 2;
        comb->stages[0].color = {SL_CC_C0,   SL_CC_C1,      SL_CC_TEXC, SL_CC_ZERO, SL_TEV_ADD,
                                 SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        comb->stages[0].alpha = {SL_CA_A0,   SL_CA_A1,      SL_CA_TEXA, SL_CA_ZERO, SL_TEV_ADD,
                                 SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        comb->stages[0].texture = 0;
        comb->stages[0].texcoord = 0;
        comb->stages[0].channel = SL_COLOR_ZERO;

        comb->stages[1].color = {SL_CC_ZERO, SL_CC_CPREV,   SL_CC_RASC, SL_CC_ZERO, SL_TEV_ADD,
                                 SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        comb->stages[1].alpha = {SL_CA_ZERO, SL_CA_APREV,   SL_CA_RASA, SL_CA_ZERO, SL_TEV_ADD,
                                 SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        comb->stages[1].texture = SL_COMBINER_NO_TEXTURE;
        comb->stages[1].channel = SL_COLOR0A0;

        for (int c = 0; c < 4; ++c) {
            params->registers[1][c] = st.black_color[c];
            params->registers[2][c] = st.white_color[c];
        }
    } else if (has_tex) {
        comb->stage_count = 1;
        comb->stages[0].color = {SL_CC_ZERO, SL_CC_TEXC,    SL_CC_RASC, SL_CC_ZERO, SL_TEV_ADD,
                                 SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        comb->stages[0].alpha = {SL_CA_ZERO, SL_CA_TEXA,    SL_CA_RASA, SL_CA_ZERO, SL_TEV_ADD,
                                 SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        comb->stages[0].texture = 0;
        comb->stages[0].texcoord = 0;
        comb->stages[0].channel = SL_COLOR0A0;
    } else {
        comb->stage_count = 1;
        comb->stages[0].color = {SL_CC_ZERO, SL_CC_ZERO,    SL_CC_ZERO, SL_CC_RASC, SL_TEV_ADD,
                                 SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        comb->stages[0].alpha = {SL_CA_ZERO, SL_CA_ZERO,    SL_CA_ZERO, SL_CA_RASA, SL_TEV_ADD,
                                 SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        comb->stages[0].texture = SL_COMBINER_NO_TEXTURE;
        comb->stages[0].channel = SL_COLOR0A0;
    }

    if (st.alpha_test) {
        comb->alpha_test = 1;
        comb->alpha_comp[0] = st.alpha_comp[0];
        comb->alpha_comp[1] = st.alpha_comp[1];
        comb->alpha_ref[0] = st.alpha_ref[0];
        comb->alpha_ref[1] = st.alpha_ref[1];
        comb->alpha_op = st.alpha_op;
    }
}

sl_material resolve_material(sl_material_cache* cache, const sl_jsys_ex_state& st, sl_combiner_output out_fmt,
                             sl_combiner_params* out_params) {
    sl_combiner_desc comb_local{};
    const sl_combiner_desc* comb = st.combiner_override;
    if (comb) {
        if (st.params_override)
            *out_params = *st.params_override;
        else
            *out_params = sl_combiner_params{};
    } else {
        build_default_combiner(st, out_fmt, &comb_local, out_params);
        comb = &comb_local;
    }

    sl_material_desc md{};
    md.cull = map_gx_cull(st.cull);
    md.flags = SL_MATERIAL_INDIRECT_STATED;
    if (!st.z_enable || st.z_func == SL_GX_ALWAYS)
        md.flags |= SL_MATERIAL_NO_DEPTH_TEST;
    else
        md.depth_compare = map_gx_zfunc(st.z_func);
    if (!st.z_write)
        md.flags |= SL_MATERIAL_NO_DEPTH_WRITE;

    if (st.blend_mode == SL_GX_BM_BLEND) {
        md.blend = SL_BLEND_CUSTOM;
        md.blend_equation.color_src = map_gx_bf(st.blend_src, true);
        md.blend_equation.color_dst = map_gx_bf(st.blend_dst, false);
        md.blend_equation.color_op = SL_BLEND_OP_ADD;
        md.blend_equation.alpha_src = md.blend_equation.color_src;
        md.blend_equation.alpha_dst = md.blend_equation.color_dst;
        md.blend_equation.alpha_op = SL_BLEND_OP_ADD;
    } else if (st.blend_mode == SL_GX_BM_SUBTRACT) {
        md.blend = SL_BLEND_CUSTOM;
        md.blend_equation = {SL_BLEND_FACTOR_ONE, SL_BLEND_FACTOR_ONE, SL_BLEND_OP_SUBTRACT,
                             SL_BLEND_FACTOR_ONE, SL_BLEND_FACTOR_ONE, SL_BLEND_OP_SUBTRACT};
    } else {
        md.blend = SL_BLEND_OPAQUE;
    }

    md.combiner = comb;
    md.debug_name = st.debug_name ? st.debug_name : "jsys_ex";
    return sl_material_cache_get(cache, &md);
}

void ex_begin_cb(void* user, sl_frame* frame) { sl_jsys_ex_begin_frame(static_cast<sl_jsys_ex*>(user), frame); }
void ex_end_cb(void* user, sl_frame*) { sl_jsys_ex_end_frame(static_cast<sl_jsys_ex*>(user)); }
void ex_shutdown_cb(void* user) { sl_jsys_ex_destroy(static_cast<sl_jsys_ex*>(user)); }

} // namespace

struct sl_jsys_ex {
    uint32_t frame_width = 640;
    uint32_t frame_height = 480;
    sl_combiner_output output = SL_COMBINER_OUTPUT_RGBA8;
    bool registered = false;

    sl_material_cache* materials = nullptr;
    sl_gx_texture_cache* textures = nullptr;
    sl_view_ids* view_ids = nullptr;

    sl_viewport viewport{};
    sl_rect scissor{};
    sl_mat44 projection = sl_mat44_identity();
    bool has_port = false;

    sl_frame* cached_2d_frame = nullptr;
    sl_view cached_2d_view{};
    sl_viewport cached_2d_vp{};
    sl_rect cached_2d_sc{};
    sl_mat44 cached_2d_proj{};
    sl_anchor cached_2d_anchor = SL_ANCHOR_CENTER;
    uint32_t cached_2d_flags = 0;

    sl_jsys_ex_stats stats{};
};

extern "C" {

sl_jsys_ex* sl_jsys_ex_create(const sl_jsys_ex_desc* desc) {
    if (!desc || desc->struct_size < sizeof(sl_jsys_ex_desc) || desc->frame_width == 0 || desc->frame_height == 0)
        return nullptr;
    auto* ex = new (std::nothrow) sl_jsys_ex();
    if (!ex)
        return nullptr;
    ex->frame_width = desc->frame_width;
    ex->frame_height = desc->frame_height;
    ex->output = desc->output;
    ex->materials = sl_material_cache_create();
    ex->textures = sl_gx_texture_cache_create();
    ex->view_ids = sl_view_ids_create();
    if (!ex->materials || !ex->textures || !ex->view_ids) {
        sl_jsys_ex_destroy(ex);
        return nullptr;
    }
    if (desc->register_kit) {
        sl_kit_desc kd{};
        kd.name = "jsys_ex";
        kd.version = SL_VERSION_STRING;
        kd.description = "JSystem extended J2D, JParticle, and ScreenFX kit";
        kd.flags = SL_KIT_FLAG_RENDER;
        kd.user = ex;
        kd.on_frame_begin = ex_begin_cb;
        kd.on_frame_end = ex_end_cb;
        kd.on_shutdown = ex_shutdown_cb;
        if (sl_kit_register(&kd) == SL_OK)
            ex->registered = true;
    }
    return ex;
}

void sl_jsys_ex_destroy(sl_jsys_ex* ex) {
    if (!ex)
        return;
    if (ex->registered) {
        ex->registered = false;
        (void)sl_kit_unregister("jsys_ex");
    }
    sl_material_cache_destroy(ex->materials);
    sl_gx_texture_cache_destroy(ex->textures);
    sl_view_ids_destroy(ex->view_ids);
    delete ex;
}

void sl_jsys_ex_begin_frame(sl_jsys_ex* ex, sl_frame*) {
    if (!ex)
        return;
    ex->cached_2d_frame = nullptr;
    ex->cached_2d_view = sl_view{0};
    sl_view_ids_begin(ex->view_ids, 0x4A32445800000000ull); // "J2DX"
}

void sl_jsys_ex_end_frame(sl_jsys_ex* ex) {
    if (!ex)
        return;
    sl_material_cache_advance(ex->materials);
    sl_gx_texture_cache_frame(ex->textures);
}

void sl_jsys_ex_set_2d_port(sl_jsys_ex* ex, const sl_viewport* viewport, const sl_rect* scissor,
                            const float gx_projection[4][4], int orthographic) {
    if (!ex || !gx_projection)
        return;
    if (viewport) {
        ex->viewport = *viewport;
    } else {
        ex->viewport = {0.0f, 0.0f, static_cast<float>(ex->frame_width), static_cast<float>(ex->frame_height),
                        0.0f, 1.0f};
    }
    if (scissor)
        ex->scissor = *scissor;
    else
        ex->scissor = {0, 0, ex->frame_width, ex->frame_height};
    sl_gx_projection_to_core(gx_projection, orthographic, &ex->projection);
    ex->has_port = true;
}

sl_texture sl_jsys_ex_texture_from_bti(sl_jsys_ex* ex, const sl_bti_header* header, const void* image_data,
                                       size_t image_bytes, const void* palette_data, size_t palette_bytes,
                                       sl_sampler_desc* out_sampler) {
    if (!ex || !header)
        return sl_texture{0};
    if (out_sampler) {
        *out_sampler = sl_sampler_desc{};
        out_sampler->wrap_u = map_wrap(header->wrap_s);
        out_sampler->wrap_v = map_wrap(header->wrap_t);
        out_sampler->mag_filter = header->mag_filter == 0 ? SL_FILTER_NEAREST : SL_FILTER_LINEAR;
        out_sampler->min_filter = (header->min_filter == 0 || header->min_filter == 2 || header->min_filter == 3)
                                      ? SL_FILTER_NEAREST
                                      : SL_FILTER_LINEAR;
        out_sampler->mip_filter =
            (header->min_filter == 3 || header->min_filter == 5) ? SL_FILTER_LINEAR : SL_FILTER_NEAREST;
    }
    if (!image_data || header->width == 0 || header->height == 0)
        return sl_texture{0};

    const size_t sz =
        sl_gx_texture_size(static_cast<sl_gx_texture_format>(header->format), header->width, header->height);
    if (sz == 0 || sz > image_bytes)
        return sl_texture{0};

    sl_gx_texture level{};
    level.format = static_cast<sl_gx_texture_format>(header->format);
    level.width = header->width;
    level.height = header->height;
    level.data = image_data;
    level.size = sz;
    if (header->index_texture && palette_data && palette_bytes > 0) {
        const uint32_t max_entries = static_cast<uint32_t>(palette_bytes / 2u);
        level.tlut = palette_data;
        level.tlut_format = static_cast<sl_gx_tlut_format>(header->palette_format);
        level.tlut_count = header->palette_count < max_entries ? header->palette_count : max_entries;
    }
    return sl_gx_texture_cache_get(ex->textures, &level, 1);
}

sl_result sl_jsys_ex_draw_2d(sl_jsys_ex* ex, sl_frame* frame, const sl_mat34* position,
                             const sl_jsys_ex_vertex* vertices, uint32_t vertex_count, const uint16_t* indices,
                             uint32_t index_count, sl_primitive primitive, uint64_t mesh_id,
                             const sl_jsys_ex_state* state) {
    if (!ex || !frame || !vertices || vertex_count == 0 || !state || state->struct_size < sizeof(sl_jsys_ex_state))
        return SL_ERROR_INVALID_ARGUMENT;
    if (!ex->has_port)
        return SL_OK;

    const sl_mat34 pos = position ? *position : sl_mat34_identity();
    std::vector<sl_jsys_ex_vertex> xformed(vertex_count);
    float min_x = 1e30f, min_y = 1e30f, max_x = -1e30f, max_y = -1e30f;
    for (uint32_t i = 0; i < vertex_count; ++i) {
        const auto& v = vertices[i];
        auto& d = xformed[i];
        d = v;
        d.x = pos.m[0][0] * v.x + pos.m[0][1] * v.y + pos.m[0][2] * v.z + pos.m[0][3];
        d.y = pos.m[1][0] * v.x + pos.m[1][1] * v.y + pos.m[1][2] * v.z + pos.m[1][3];
        d.z = pos.m[2][0] * v.x + pos.m[2][1] * v.y + pos.m[2][2] * v.z + pos.m[2][3];
        if (d.x < min_x)
            min_x = d.x;
        if (d.y < min_y)
            min_y = d.y;
        if (d.x > max_x)
            max_x = d.x;
        if (d.y > max_y)
            max_y = d.y;
    }

    sl_combiner_params cparams{};
    const sl_material mat = resolve_material(ex->materials, *state, ex->output, &cparams);
    if (mat.id == 0) {
        ++ex->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    sl_view_desc vd{};
    vd.target = SL_TARGET_MAIN;
    vd.camera.view = sl_mat34_identity();
    vd.camera.projection = ex->projection;
    vd.viewport = ex->viewport;
    vd.scissor = ex->scissor;
    const bool full_screen = (max_x - min_x >= static_cast<float>(ex->frame_width) - 2.0f) &&
                             (max_y - min_y >= static_cast<float>(ex->frame_height) - 2.0f) &&
                             (state->texture_count == 0);
    if (state->anchor != 0) {
        vd.anchor = state->anchor;
        vd.flags =
            (state->anchor == SL_ANCHOR_STRETCH) ? (state->view_flags & ~SL_VIEW_2D) : (state->view_flags | SL_VIEW_2D);
    } else if (full_screen) {
        vd.anchor = SL_ANCHOR_STRETCH;
        vd.flags = state->view_flags & ~SL_VIEW_2D;
    } else {
        vd.anchor = SL_ANCHOR_CENTER;
        vd.flags = state->view_flags | SL_VIEW_2D;
    }
    sl_view v{0};
    const bool same_view = ex->cached_2d_frame == frame && ex->cached_2d_view.id != 0 &&
                           ex->cached_2d_anchor == vd.anchor && ex->cached_2d_flags == vd.flags &&
                           std::memcmp(&ex->cached_2d_vp, &vd.viewport, sizeof(sl_viewport)) == 0 &&
                           std::memcmp(&ex->cached_2d_sc, &vd.scissor, sizeof(sl_rect)) == 0 &&
                           std::memcmp(&ex->cached_2d_proj, &vd.camera.projection, sizeof(sl_mat44)) == 0;
    if (same_view) {
        v = ex->cached_2d_view;
    } else {
        vd.id = sl_view_ids_next(ex->view_ids, &vd, 0);
        v = sl_frame_view(frame, &vd);
        if (v.id == 0) {
            ++ex->stats.draws_refused;
            return SL_ERROR_BUSY;
        }
        ex->cached_2d_frame = frame;
        ex->cached_2d_view = v;
        ex->cached_2d_vp = vd.viewport;
        ex->cached_2d_sc = vd.scissor;
        ex->cached_2d_proj = vd.camera.projection;
        ex->cached_2d_anchor = vd.anchor;
        ex->cached_2d_flags = vd.flags;
    }

    const sl_vertex_attribute attrs[4] = {
        {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, static_cast<uint32_t>(offsetof(sl_jsys_ex_vertex, x))},
        {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4, static_cast<uint32_t>(offsetof(sl_jsys_ex_vertex, color))},
        {SL_VERTEX_TEXCOORD, SL_VERTEX_FLOAT2, static_cast<uint32_t>(offsetof(sl_jsys_ex_vertex, s))},
        {SL_VERTEX_TEXCOORD1, SL_VERTEX_FLOAT2, static_cast<uint32_t>(offsetof(sl_jsys_ex_vertex, s1))},
    };
    sl_mesh_desc md{};
    md.vertex_count = vertex_count;
    md.vertex_stride = sizeof(sl_jsys_ex_vertex);
    md.attributes = attrs;
    md.attribute_count = 4;
    md.index_count = indices ? index_count : 0;
    md.index_format = indices ? SL_INDEX_U16 : SL_INDEX_NONE;
    md.primitive = primitive;
    md.vertices = xformed.data();
    md.indices = indices;
    md.debug_name = state->debug_name ? state->debug_name : "j2d_ex";

    const sl_mesh mesh = sl_frame_mesh(frame, mesh_id, &md);
    if (mesh.id == 0) {
        ++ex->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    sl_draw_desc dd{};
    dd.mesh = mesh;
    dd.range = {0, indices ? index_count : vertex_count};
    dd.material = mat;
    dd.color = {1.0f, 1.0f, 1.0f, 1.0f};
    dd.cls = state->draw_class != SL_DRAW_CLASS_UNKNOWN ? state->draw_class : SL_DRAW_CLASS_HUD;
    dd.flags = state->draw_flags;
    dd.textures = state->textures;
    dd.texture_count = state->texture_count <= SL_DRAW_MAX_TEXTURES ? state->texture_count : SL_DRAW_MAX_TEXTURES;
    dd.combiner_params = &cparams;
    dd.anchor = (vd.anchor == SL_ANCHOR_STRETCH) ? SL_ANCHOR_STRETCH : SL_ANCHOR_CENTER;

    const sl_result res = sl_frame_draw(frame, v, &dd);
    if (res == SL_OK)
        ++ex->stats.draws_2d;
    else
        ++ex->stats.draws_refused;
    return res;
}

sl_result sl_jsys_ex_draw_2d_quad(sl_jsys_ex* ex, sl_frame* frame, const sl_mat34* position,
                                  const sl_jsys_ex_vertex corners[4], uint64_t mesh_id, const sl_jsys_ex_state* state) {
    static const uint16_t kQuadIndices[6] = {0, 1, 2, 0, 2, 3};
    return sl_jsys_ex_draw_2d(ex, frame, position, corners, 4, kQuadIndices, 6, SL_PRIMITIVE_TRIANGLES, mesh_id, state);
}

sl_result sl_jsys_ex_draw_3d(sl_jsys_ex* ex, sl_frame* frame, sl_view view, const sl_mat34* world_xform,
                             uint64_t xform_id, const sl_jsys_ex_vertex* vertices, uint32_t vertex_count,
                             const uint16_t* indices, uint32_t index_count, sl_primitive primitive, uint64_t mesh_id,
                             const sl_jsys_ex_state* state) {
    if (!ex || !frame || view.id == 0 || !vertices || vertex_count == 0 || !state ||
        state->struct_size < sizeof(sl_jsys_ex_state)) {
        return SL_ERROR_INVALID_ARGUMENT;
    }

    sl_combiner_params cparams{};
    const sl_material mat = resolve_material(ex->materials, *state, ex->output, &cparams);
    if (mat.id == 0) {
        ++ex->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    const sl_vertex_attribute attrs[4] = {
        {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, static_cast<uint32_t>(offsetof(sl_jsys_ex_vertex, x))},
        {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4, static_cast<uint32_t>(offsetof(sl_jsys_ex_vertex, color))},
        {SL_VERTEX_TEXCOORD, SL_VERTEX_FLOAT2, static_cast<uint32_t>(offsetof(sl_jsys_ex_vertex, s))},
        {SL_VERTEX_TEXCOORD1, SL_VERTEX_FLOAT2, static_cast<uint32_t>(offsetof(sl_jsys_ex_vertex, s1))},
    };
    sl_mesh_desc md{};
    md.vertex_count = vertex_count;
    md.vertex_stride = sizeof(sl_jsys_ex_vertex);
    md.attributes = attrs;
    md.attribute_count = 4;
    md.index_count = indices ? index_count : 0;
    md.index_format = indices ? SL_INDEX_U16 : SL_INDEX_NONE;
    md.primitive = primitive;
    md.vertices = vertices;
    md.indices = indices;
    md.debug_name = state->debug_name ? state->debug_name : "jsys_3d_fx";

    const sl_mesh mesh = sl_frame_mesh(frame, mesh_id, &md);
    if (mesh.id == 0) {
        ++ex->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    const sl_mat34 w = world_xform ? *world_xform : sl_mat34_identity();
    const sl_xform xf = sl_xform_set(frame, xform_id, &w, 0);
    if (xf.id == 0) {
        ++ex->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    sl_draw_desc dd{};
    dd.mesh = mesh;
    dd.range = {0, indices ? index_count : vertex_count};
    dd.material = mat;
    dd.xforms = &xf;
    dd.xform_count = 1;
    dd.color = {1.0f, 1.0f, 1.0f, 1.0f};
    dd.cls = state->draw_class != SL_DRAW_CLASS_UNKNOWN ? state->draw_class : SL_DRAW_CLASS_EFFECT;
    dd.flags = state->draw_flags;
    dd.textures = state->textures;
    dd.texture_count = state->texture_count <= SL_DRAW_MAX_TEXTURES ? state->texture_count : SL_DRAW_MAX_TEXTURES;
    dd.combiner_params = &cparams;

    const sl_result res = sl_frame_draw(frame, view, &dd);
    if (res == SL_OK)
        ++ex->stats.draws_3d;
    else
        ++ex->stats.draws_refused;
    return res;
}

sl_result sl_jsys_ex_draw_particles(sl_jsys_ex* ex, sl_frame* frame, sl_view view, const sl_mat34* emitter_world,
                                    uint64_t emitter_id, const sl_particle* particles, uint32_t count,
                                    const sl_jsys_ex_state* state) {
    if (!ex || !frame || view.id == 0 || !particles || count == 0 || !state ||
        state->struct_size < sizeof(sl_jsys_ex_state)) {
        return SL_ERROR_INVALID_ARGUMENT;
    }

    sl_combiner_params cparams{};
    const sl_material mat = resolve_material(ex->materials, *state, ex->output, &cparams);
    if (mat.id == 0) {
        ++ex->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    const sl_mesh mesh = sl_frame_particles(frame, emitter_id, particles, count);
    if (mesh.id == 0) {
        ++ex->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    const sl_mat34 w = emitter_world ? *emitter_world : sl_mat34_identity();
    const sl_xform xf = sl_xform_set(frame, emitter_id, &w, 0);
    if (xf.id == 0) {
        ++ex->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    sl_draw_desc dd{};
    dd.mesh = mesh;
    dd.range = {0, count};
    dd.material = mat;
    dd.xforms = &xf;
    dd.xform_count = 1;
    dd.color = {1.0f, 1.0f, 1.0f, 1.0f};
    dd.cls = SL_DRAW_CLASS_EFFECT;
    dd.flags = state->draw_flags;
    dd.textures = state->textures;
    dd.texture_count = state->texture_count <= SL_DRAW_MAX_TEXTURES ? state->texture_count : SL_DRAW_MAX_TEXTURES;
    dd.combiner_params = &cparams;

    const sl_result res = sl_frame_draw(frame, view, &dd);
    if (res == SL_OK)
        ++ex->stats.draws_particles;
    else
        ++ex->stats.draws_refused;
    return res;
}

sl_result sl_jsys_ex_get_stats(const sl_jsys_ex* ex, sl_jsys_ex_stats* out) {
    if (!out || out->struct_size < sizeof(sl_jsys_ex_stats))
        return SL_ERROR_INVALID_ARGUMENT;
    if (!ex) {
        *out = sl_jsys_ex_stats{};
        return SL_ERROR_INVALID_ARGUMENT;
    }
    *out = ex->stats;
    out->struct_size = sizeof(sl_jsys_ex_stats);
    return SL_OK;
}

} // extern "C"
