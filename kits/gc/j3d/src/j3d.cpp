// SPDX-License-Identifier: GPL-3.0-or-later
#include <sonar/endian.h>
#include <sonar/fmt/gx/display_list.h>
#include <sonar/fmt/gx/fog.h>
#include <sonar/fmt/gx/mesh.h>
#include <sonar/fmt/gx/projection.h>
#include <sonar/fmt/gx/texture.h>
#include <sonar/fmt/gx/texture_cache.h>
#include <sonar/kit.h>
#include <sonar/kit/j3d/j3d.h>
#include <sonar/log.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <unordered_map>
#include <vector>

namespace {

// Rigid-or-affine 3x4 matrix multiplication: out = a * b (treating 4th row as [0, 0, 0, 1]).
sl_mat34 mat34_mul(const sl_mat34& a, const sl_mat34& b) {
    sl_mat34 out{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out.m[r][c] = a.m[r][0] * b.m[0][c] + a.m[r][1] * b.m[1][c] + a.m[r][2] * b.m[2][c];
        }
        out.m[r][3] = a.m[r][0] * b.m[0][3] + a.m[r][1] * b.m[1][3] + a.m[r][2] * b.m[2][3] + a.m[r][3];
    }
    return out;
}

// Invert a 3x4 affine matrix; returns identity if singular.
sl_mat34 mat34_invert(const sl_mat34& m) {
    const double a00 = m.m[0][0], a01 = m.m[0][1], a02 = m.m[0][2];
    const double a10 = m.m[1][0], a11 = m.m[1][1], a12 = m.m[1][2];
    const double a20 = m.m[2][0], a21 = m.m[2][1], a22 = m.m[2][2];

    const double c00 = a11 * a22 - a12 * a21;
    const double c01 = -(a10 * a22 - a12 * a20);
    const double c02 = a10 * a21 - a11 * a20;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::fabs(det) < 1e-12)
        return sl_mat34_identity();

    const double inv_det = 1.0 / det;
    sl_mat34 inv{};
    inv.m[0][0] = static_cast<float>(c00 * inv_det);
    inv.m[0][1] = static_cast<float>((-(a01 * a22 - a02 * a21)) * inv_det);
    inv.m[0][2] = static_cast<float>((a01 * a12 - a02 * a11) * inv_det);

    inv.m[1][0] = static_cast<float>(c01 * inv_det);
    inv.m[1][1] = static_cast<float>((a00 * a22 - a02 * a20) * inv_det);
    inv.m[1][2] = static_cast<float>((-(a00 * a12 - a02 * a10)) * inv_det);

    inv.m[2][0] = static_cast<float>(c02 * inv_det);
    inv.m[2][1] = static_cast<float>((-(a00 * a21 - a01 * a20)) * inv_det);
    inv.m[2][2] = static_cast<float>((a00 * a11 - a01 * a10) * inv_det);

    const double tx = m.m[0][3], ty = m.m[1][3], tz = m.m[2][3];
    inv.m[0][3] = static_cast<float>(-(inv.m[0][0] * tx + inv.m[0][1] * ty + inv.m[0][2] * tz));
    inv.m[1][3] = static_cast<float>(-(inv.m[1][0] * tx + inv.m[1][1] * ty + inv.m[1][2] * tz));
    inv.m[2][3] = static_cast<float>(-(inv.m[2][0] * tx + inv.m[2][1] * ty + inv.m[2][2] * tz));
    return inv;
}

void transform_point3(const sl_mat34& m, const float in[3], float out[3]) {
    out[0] = m.m[0][0] * in[0] + m.m[0][1] * in[1] + m.m[0][2] * in[2] + m.m[0][3];
    out[1] = m.m[1][0] * in[0] + m.m[1][1] * in[1] + m.m[1][2] * in[2] + m.m[1][3];
    out[2] = m.m[2][0] * in[0] + m.m[2][1] * in[1] + m.m[2][2] * in[2] + m.m[2][3];
}

void transform_vec3(const sl_mat34& m, const float in[3], float out[3]) {
    out[0] = m.m[0][0] * in[0] + m.m[0][1] * in[1] + m.m[0][2] * in[2];
    out[1] = m.m[1][0] * in[0] + m.m[1][1] * in[1] + m.m[1][2] * in[2];
    out[2] = m.m[2][0] * in[0] + m.m[2][1] * in[1] + m.m[2][2] * in[2];
}

// Build a world-space transform whose translation is pos and whose +Z axis is dir (keeping dir length).
sl_mat34 make_light_xform(const float pos[3], const float dir[3]) {
    sl_mat34 m = sl_mat34_identity();
    m.m[0][3] = pos[0];
    m.m[1][3] = pos[1];
    m.m[2][3] = pos[2];
    // Column 2 is the light's Z axis (direction).
    m.m[0][2] = dir[0];
    m.m[1][2] = dir[1];
    m.m[2][2] = dir[2];
    return m;
}

uint8_t map_gx_blend_factor(uint8_t gx_factor, bool is_src) {
    switch (gx_factor) {
    case SL_GX_BL_ZERO: return SL_BLEND_FACTOR_ZERO;
    case SL_GX_BL_ONE: return SL_BLEND_FACTOR_ONE;
    case SL_GX_BL_COLOR: return is_src ? SL_BLEND_FACTOR_DST_COLOR : SL_BLEND_FACTOR_SRC_COLOR;
    case SL_GX_BL_INVCOLOR: return is_src ? SL_BLEND_FACTOR_INV_DST_COLOR : SL_BLEND_FACTOR_INV_SRC_COLOR;
    case SL_GX_BL_SRCALPHA: return SL_BLEND_FACTOR_SRC_ALPHA;
    case SL_GX_BL_INVSRCALPHA: return SL_BLEND_FACTOR_INV_SRC_ALPHA;
    case SL_GX_BL_DSTALPHA: return SL_BLEND_FACTOR_DST_ALPHA;
    case SL_GX_BL_INVDSTALPHA: return SL_BLEND_FACTOR_INV_DST_ALPHA;
    default: return is_src ? SL_BLEND_FACTOR_ONE : SL_BLEND_FACTOR_ZERO;
    }
}

sl_depth_compare map_gx_depth_func(uint8_t gx_cmp) {
    switch (gx_cmp) {
    case SL_GX_NEVER: return SL_DEPTH_NEVER;
    case SL_GX_LESS: return SL_DEPTH_LESS;
    case SL_GX_EQUAL: return SL_DEPTH_EQUAL;
    case SL_GX_LEQUAL: return SL_DEPTH_LEQUAL;
    case SL_GX_GREATER: return SL_DEPTH_GREATER;
    case SL_GX_NEQUAL: return SL_DEPTH_NEQUAL;
    case SL_GX_GEQUAL: return SL_DEPTH_GEQUAL;
    case SL_GX_ALWAYS:
    default: return SL_DEPTH_LEQUAL;
    }
}

sl_cull map_gx_cull(uint8_t gx_cull) {
    // GameCube GX front faces wind clockwise; sonarlib core front faces wind counter-clockwise.
    switch (gx_cull) {
    case SL_GX_CULL_FRONT: return SL_CULL_BACK;
    case SL_GX_CULL_BACK: return SL_CULL_FRONT;
    case SL_GX_CULL_NONE:
    default: return SL_CULL_NONE;
    }
}

sl_wrap map_bti_wrap(uint8_t w) {
    switch (w) {
    case 0: return SL_WRAP_CLAMP;
    case 1: return SL_WRAP_REPEAT;
    case 2: return SL_WRAP_MIRROR;
    default: return SL_WRAP_REPEAT;
    }
}

void bti_to_sampler(const sl_bti_header& h, sl_sampler_desc* out) {
    if (!out)
        return;
    *out = sl_sampler_desc{};
    out->wrap_u = map_bti_wrap(h.wrap_s);
    out->wrap_v = map_bti_wrap(h.wrap_t);
    out->mag_filter = (h.mag_filter == 0) ? SL_FILTER_NEAREST : SL_FILTER_LINEAR;
    switch (h.min_filter) {
    case 0: // NEAR
    case 2: // NEAR_MIP_NEAR
        out->min_filter = SL_FILTER_NEAREST;
        out->mip_filter = SL_FILTER_NEAREST;
        break;
    case 3: // NEAR_MIP_LIN
        out->min_filter = SL_FILTER_NEAREST;
        out->mip_filter = SL_FILTER_LINEAR;
        break;
    case 1: // LINEAR
    case 4: // LIN_MIP_NEAR
        out->min_filter = SL_FILTER_LINEAR;
        out->mip_filter = SL_FILTER_NEAREST;
        break;
    case 5: // LIN_MIP_LIN
    default:
        out->min_filter = SL_FILTER_LINEAR;
        out->mip_filter = SL_FILTER_LINEAR;
        break;
    }
    if (h.mipmap_enabled && h.mipmap_count > 1) {
        out->min_lod = static_cast<float>(h.min_lod) * 0.125f;
        out->max_lod = static_cast<float>(h.max_lod) * 0.125f;
        if (out->max_lod < out->min_lod)
            out->max_lod = static_cast<float>(h.mipmap_count - 1);
        out->lod_bias = static_cast<float>(h.lod_bias) * 0.01f;
    }
}

// Unified packed vertex produced from compiled J3D shapes.
struct J3DVertex {
    float pos[3];
    float nrm[3];
    float binormal[3];
    float tangent[3];
    uint8_t color0[4];
    uint8_t color1[4];
    float tex[8][2];
    uint8_t joints[4];
};

struct CompiledGroup {
    sl_mesh mesh{};
    sl_primitive primitive = SL_PRIMITIVE_TRIANGLES;
    uint32_t index_count = 0;
    uint16_t use_mtx[SL_J3D_MAX_GROUP_MATRICES]{};
    uint32_t use_mtx_count = 0;
    uint32_t max_local_joint = 0;
};

struct CompiledShape {
    std::vector<CompiledGroup> groups;
};

struct CopyTargetEntry {
    sl_texture texture{};
    uint32_t width = 0;
    uint32_t height = 0;
};

// Virtual memory map for sl_gx_dl_decode: each array i (0..11) is placed at virtual base (i+1) << 24.
struct ArrayMemCtx {
    const void* arrays[12]{};
    size_t sizes[12]{};
    bool host_endian = false;
    uint32_t comp_size[12]{}; // bytes per scalar element (2 or 4) when host_endian is true
    uint8_t scratch[64]{};
};

struct DecodeBuildCtx {
    sl_gx_mesh_builder* builder = nullptr;
    ArrayMemCtx* mem = nullptr;
    bool ok = true;
};

const void* array_mem_read(void* user, uint32_t address, size_t size) {
    auto* dctx = static_cast<DecodeBuildCtx*>(user);
    auto* ctx = dctx ? dctx->mem : nullptr;
    if (!ctx)
        return nullptr;
    const uint32_t slot = (address >> 24) - 1u;
    if (slot >= 12u || !ctx->arrays[slot])
        return nullptr;
    const size_t offset = address & 0x00FFFFFFu;
    if (offset + size > ctx->sizes[slot])
        return nullptr;
    const auto* ptr = static_cast<const uint8_t*>(ctx->arrays[slot]) + offset;
    if (!ctx->host_endian || ctx->comp_size[slot] <= 1 || size > sizeof(ctx->scratch))
        return ptr;

    // Byte-swap host-endian array elements back into GC big-endian order for sl_gx_dl_decode.
    const uint32_t cs = ctx->comp_size[slot];
    if (cs == 2) {
        for (size_t i = 0; i + 2 <= size; i += 2) {
            ctx->scratch[i] = ptr[i + 1];
            ctx->scratch[i + 1] = ptr[i];
        }
        return ctx->scratch;
    }
    if (cs == 4) {
        for (size_t i = 0; i + 4 <= size; i += 4) {
            ctx->scratch[i] = ptr[i + 3];
            ctx->scratch[i + 1] = ptr[i + 2];
            ctx->scratch[i + 2] = ptr[i + 1];
            ctx->scratch[i + 3] = ptr[i];
        }
        return ctx->scratch;
    }
    return ptr;
}

uint32_t vat_comp_bytes(uint32_t gx_type) {
    switch (gx_type) {
    case 0: // U8
    case 1: // S8
        return 1;
    case 2: // U16
    case 3: // S16
        return 2;
    case 4: // F32
        return 4;
    default: return 1;
    }
}

int on_dl_draw(void* user, const sl_gx_draw* draw) {
    auto* ctx = static_cast<DecodeBuildCtx*>(user);
    if (!sl_gx_mesh_builder_add(ctx->builder, draw)) {
        ctx->ok = false;
        return 1;
    }
    return 0;
}

void kit_frame_begin_cb(void* user, sl_frame* frame) { sl_j3d_begin_frame(static_cast<sl_j3d*>(user), frame); }

void kit_frame_end_cb(void* user, sl_frame*) { sl_j3d_end_frame(static_cast<sl_j3d*>(user)); }

void kit_shutdown_cb(void* user) { sl_j3d_destroy(static_cast<sl_j3d*>(user)); }

size_t kit_stats_cb(void* user, char* buf, size_t buf_size) {
    sl_j3d_stats st{};
    if (sl_j3d_get_stats(static_cast<const sl_j3d*>(user), &st) != SL_OK)
        return 0;
    const int n = std::snprintf(
        buf, buf_size, "shapes=%llu draws=%llu skipped=%llu refused=%llu views=%llu copies=%llu",
        static_cast<unsigned long long>(st.shapes_cached), static_cast<unsigned long long>(st.draws),
        static_cast<unsigned long long>(st.draws_skipped), static_cast<unsigned long long>(st.draws_refused),
        static_cast<unsigned long long>(st.views_opened), static_cast<unsigned long long>(st.efb_copies));
    return n > 0 ? static_cast<size_t>(n) : 0;
}

} // namespace

struct sl_j3d {
    uint32_t frame_width = 640;
    uint32_t frame_height = 480;
    sl_combiner_output output = SL_COMBINER_OUTPUT_RGBA8;
    bool registered = false;

    sl_material_cache* materials = nullptr;
    sl_gx_texture_cache* textures = nullptr;
    sl_view_ids* view_ids = nullptr;

    std::unordered_map<uint64_t, CompiledShape> shapes;
    std::unordered_map<uint64_t, CopyTargetEntry> copy_targets;

    // Per-frame state.
    sl_frame* frame = nullptr;
    sl_view active_view{};
    sl_mat34 view_mtx = sl_mat34_identity();
    sl_mat34 inv_view_mtx = sl_mat34_identity();
    sl_j3d_light lights[SL_COMBINER_MAX_LIGHTS]{};
    sl_light frame_lights[SL_COMBINER_MAX_LIGHTS]{};
    bool light_dirty[SL_COMBINER_MAX_LIGHTS]{};
    sl_j3d_fog active_fog{};
    uint32_t tex_xform_seq = 0;

    sl_j3d_stats stats{};
};

extern "C" {

sl_j3d* sl_j3d_create(const sl_j3d_desc* desc) {
    if (!desc || desc->struct_size < sizeof(sl_j3d_desc) || desc->frame_width == 0 || desc->frame_height == 0)
        return nullptr;

    auto* j3d = new (std::nothrow) sl_j3d();
    if (!j3d)
        return nullptr;

    j3d->frame_width = desc->frame_width;
    j3d->frame_height = desc->frame_height;
    j3d->output = desc->output;
    j3d->materials = sl_material_cache_create();
    j3d->textures = sl_gx_texture_cache_create();
    j3d->view_ids = sl_view_ids_create();
    if (!j3d->materials || !j3d->textures || !j3d->view_ids) {
        sl_j3d_destroy(j3d);
        return nullptr;
    }

    if (desc->register_kit) {
        sl_kit_desc kd{};
        kd.name = "j3d";
        kd.version = SL_VERSION_STRING;
        kd.description = "JSystem J3D retained 3D renderer kit";
        kd.flags = SL_KIT_FLAG_RENDER;
        kd.user = j3d;
        kd.on_frame_begin = kit_frame_begin_cb;
        kd.on_frame_end = kit_frame_end_cb;
        kd.on_shutdown = kit_shutdown_cb;
        kd.on_stats = kit_stats_cb;
        if (sl_kit_register(&kd) == SL_OK)
            j3d->registered = true;
    }
    return j3d;
}

void sl_j3d_destroy(sl_j3d* j3d) {
    if (!j3d)
        return;
    if (j3d->registered) {
        j3d->registered = false;
        (void)sl_kit_unregister("j3d");
    }
    for (auto& kv : j3d->shapes) {
        for (auto& g : kv.second.groups)
            sl_mesh_release(g.mesh);
    }
    j3d->shapes.clear();
    for (auto& kv : j3d->copy_targets)
        sl_texture_release(kv.second.texture);
    j3d->copy_targets.clear();
    sl_material_cache_destroy(j3d->materials);
    sl_gx_texture_cache_destroy(j3d->textures);
    sl_view_ids_destroy(j3d->view_ids);
    delete j3d;
}

void sl_j3d_begin_frame(sl_j3d* j3d, sl_frame* frame) {
    if (!j3d)
        return;
    j3d->frame = frame;
    j3d->active_view = sl_view{0};
    j3d->view_mtx = sl_mat34_identity();
    j3d->inv_view_mtx = sl_mat34_identity();
    j3d->tex_xform_seq = 0;
    for (uint32_t i = 0; i < SL_COMBINER_MAX_LIGHTS; ++i) {
        j3d->frame_lights[i] = sl_light{0};
        j3d->light_dirty[i] = j3d->lights[i].enabled != 0;
    }
    sl_view_ids_begin(j3d->view_ids, 0x4A33445600000000ull); // "J3DV"
}

void sl_j3d_end_frame(sl_j3d* j3d) {
    if (!j3d)
        return;
    j3d->frame = nullptr;
    j3d->active_view = sl_view{0};
    sl_material_cache_advance(j3d->materials);
    sl_gx_texture_cache_frame(j3d->textures);
}

sl_view sl_j3d_set_view(sl_j3d* j3d, sl_frame* frame, const sl_j3d_view_desc* desc) {
    if (!j3d || !frame || !desc || desc->struct_size < sizeof(sl_j3d_view_desc))
        return sl_view{0};

    j3d->frame = frame;
    j3d->view_mtx = desc->view_mtx;
    j3d->inv_view_mtx = mat34_invert(desc->view_mtx);
    for (uint32_t i = 0; i < SL_COMBINER_MAX_LIGHTS; ++i) {
        if (j3d->lights[i].enabled) {
            j3d->frame_lights[i] = sl_light{0};
            j3d->light_dirty[i] = true;
        }
    }

    sl_view_desc vd{};
    vd.target = SL_TARGET_MAIN;
    vd.camera.view = desc->view_mtx;
    sl_gx_projection_to_core(desc->gx_projection, desc->orthographic, &vd.camera.projection);
    vd.viewport = desc->viewport;
    if (vd.viewport.width <= 0.0f || vd.viewport.height <= 0.0f) {
        vd.viewport.x = 0.0f;
        vd.viewport.y = 0.0f;
        vd.viewport.width = static_cast<float>(j3d->frame_width);
        vd.viewport.height = static_cast<float>(j3d->frame_height);
    }
    if (vd.viewport.min_depth == 0.0f && vd.viewport.max_depth == 0.0f) {
        vd.viewport.min_depth = 0.0f;
        vd.viewport.max_depth = 1.0f;
    }
    vd.scissor = desc->scissor;
    vd.flags = desc->view_flags;
    vd.clear_color = desc->clear_color;
    vd.clear_depth = desc->clear_depth;
    vd.anchor = (desc->anchor != 0) ? desc->anchor : sl_view_default_anchor(&vd, j3d->frame_width);
    vd.id = sl_view_ids_next(j3d->view_ids, &vd, desc->tag);

    const sl_view v = sl_frame_view(frame, &vd);
    if (v.id != 0) {
        j3d->active_view = v;
        ++j3d->stats.views_opened;
        if (desc->snap_camera)
            (void)sl_view_snap(frame, v);
    }
    return v;
}

sl_view sl_j3d_current_view(const sl_j3d* j3d) { return j3d ? j3d->active_view : sl_view{0}; }

sl_result sl_j3d_set_light(sl_j3d* j3d, uint32_t slot, const sl_j3d_light* light) {
    if (!j3d || slot >= SL_COMBINER_MAX_LIGHTS)
        return SL_ERROR_INVALID_ARGUMENT;
    if (!light) {
        j3d->lights[slot] = sl_j3d_light{};
        j3d->frame_lights[slot] = sl_light{0};
        j3d->light_dirty[slot] = false;
        return SL_OK;
    }
    j3d->lights[slot] = *light;
    j3d->frame_lights[slot] = sl_light{0};
    j3d->light_dirty[slot] = light->enabled != 0;
    return SL_OK;
}

void sl_j3d_set_fog(sl_j3d* j3d, const sl_j3d_fog* fog) {
    if (!j3d)
        return;
    if (!fog)
        j3d->active_fog = sl_j3d_fog{};
    else
        j3d->active_fog = *fog;
}

sl_texture sl_j3d_find_copy_texture(const sl_j3d* j3d, uint64_t target_key) {
    if (!j3d || target_key == 0)
        return sl_texture{0};
    auto it = j3d->copy_targets.find(target_key);
    return (it != j3d->copy_targets.end()) ? it->second.texture : sl_texture{0};
}

sl_texture sl_j3d_texture_from_bti(sl_j3d* j3d, const sl_bti_header* header, const void* image_data, size_t image_bytes,
                                   const void* palette_data, size_t palette_bytes, uint64_t copy_target_key,
                                   sl_sampler_desc* out_sampler) {
    if (!j3d || !header)
        return sl_texture{0};
    bti_to_sampler(*header, out_sampler);

    if (copy_target_key != 0) {
        const sl_texture copied = sl_j3d_find_copy_texture(j3d, copy_target_key);
        if (copied.id != 0)
            return copied;
    }

    if (!image_data || header->width == 0 || header->height == 0)
        return sl_texture{0};

    const uint32_t requested_mips =
        (header->mipmap_enabled && header->mipmap_count > 1) ? static_cast<uint32_t>(header->mipmap_count) : 1u;
    const uint32_t max_mips = requested_mips < SL_GX_MAX_LEVELS ? requested_mips : SL_GX_MAX_LEVELS;

    sl_gx_texture levels[SL_GX_MAX_LEVELS]{};
    uint32_t level_count = 0;
    uint32_t w = header->width;
    uint32_t h = header->height;
    size_t offset = 0;

    for (uint32_t i = 0; i < max_mips; ++i) {
        const size_t level_size = sl_gx_texture_size(static_cast<sl_gx_texture_format>(header->format), w, h);
        if (level_size == 0 || offset + level_size > image_bytes)
            break;
        levels[i].format = static_cast<sl_gx_texture_format>(header->format);
        levels[i].width = w;
        levels[i].height = h;
        levels[i].data = static_cast<const uint8_t*>(image_data) + offset;
        levels[i].size = level_size;
        if (header->index_texture && palette_data && palette_bytes > 0) {
            const uint32_t max_entries = static_cast<uint32_t>(palette_bytes / 2u);
            levels[i].tlut = palette_data;
            levels[i].tlut_format = static_cast<sl_gx_tlut_format>(header->palette_format);
            levels[i].tlut_count = header->palette_count < max_entries ? header->palette_count : max_entries;
        }
        offset += level_size;
        ++level_count;
        if (w == 1 && h == 1)
            break;
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
    }

    if (level_count == 0)
        return sl_texture{0};
    return sl_gx_texture_cache_get(j3d->textures, levels, level_count);
}

sl_result sl_j3d_copy_efb(sl_j3d* j3d, sl_frame* frame, uint64_t target_key, const sl_j3d_efb_copy_desc* desc) {
    if (!j3d || !frame || target_key == 0 || !desc || desc->struct_size < sizeof(sl_j3d_efb_copy_desc) ||
        desc->width == 0 || desc->height == 0 || j3d->active_view.id == 0) {
        return SL_ERROR_INVALID_ARGUMENT;
    }

    auto& entry = j3d->copy_targets[target_key];
    if (entry.texture.id == 0 || entry.width != desc->width || entry.height != desc->height) {
        if (entry.texture.id != 0)
            sl_texture_release(entry.texture);
        sl_texture_desc td{};
        td.width = desc->width;
        td.height = desc->height;
        td.format = SL_TEXTURE_RGBA8;
        td.mip_count = 1;
        td.flags = SL_TEXTURE_COPY_TARGET;
        td.debug_name = "j3d_efb_copy";
        entry.texture = sl_texture_create(&td);
        if (entry.texture.id == 0)
            return SL_ERROR_BUSY;
        entry.width = desc->width;
        entry.height = desc->height;
    }

    sl_copy_desc cd{};
    cd.view = j3d->active_view;
    cd.source = desc->source;
    cd.texture = entry.texture;
    cd.format = desc->format;
    cd.flags = desc->flags;
    cd.filter[0] = desc->filter[0];
    cd.filter[1] = desc->filter[1];
    cd.filter[2] = desc->filter[2];
    cd.gamma = desc->gamma;
    cd.clear_color = desc->clear_color;
    cd.clear_depth = desc->clear_depth;

    const sl_result res = sl_frame_copy(frame, &cd);
    if (res == SL_OK)
        ++j3d->stats.efb_copies;
    return res;
}

sl_result sl_j3d_compile_shape(sl_j3d* j3d, const sl_j3d_shape_desc* desc) {
    if (!j3d || !desc || desc->struct_size < sizeof(sl_j3d_shape_desc) || desc->shape_key == 0 || !desc->groups ||
        desc->group_count == 0) {
        return SL_ERROR_INVALID_ARGUMENT;
    }

    auto existing = j3d->shapes.find(desc->shape_key);
    if (existing != j3d->shapes.end()) {
        if ((desc->flags & SL_J3D_SHAPE_DYNAMIC) == 0)
            return SL_OK;
        for (auto& g : existing->second.groups)
            sl_mesh_release(g.mesh);
        j3d->shapes.erase(existing);
        if (j3d->stats.shapes_cached > 0)
            --j3d->stats.shapes_cached;
    }

    ArrayMemCtx mem{};
    mem.host_endian = (desc->flags & SL_J3D_SHAPE_HOST_ENDIAN_ARRAYS) != 0;
    sl_gx_vertex_state base_state = desc->vtx_state;
    for (uint32_t i = 0; i < 12; ++i) {
        mem.arrays[i] = desc->arrays[i];
        mem.sizes[i] = desc->array_sizes[i];
        base_state.array_base[i] = (i + 1u) << 24;
    }
    // Extract scalar element widths from VAT0 when arrays are host-endian.
    if (mem.host_endian) {
        const uint32_t va = base_state.vat_a[0];
        const uint32_t vb = base_state.vat_b[0];
        const uint32_t vc = base_state.vat_c[0];
        mem.comp_size[0] = vat_comp_bytes((va >> 1) & 7u);   // POS
        mem.comp_size[1] = vat_comp_bytes((va >> 10) & 7u);  // NRM
        mem.comp_size[2] = 1;                                // CLR0
        mem.comp_size[3] = 1;                                // CLR1
        mem.comp_size[4] = vat_comp_bytes((va >> 22) & 7u);  // TEX0
        mem.comp_size[5] = vat_comp_bytes((vb >> 1) & 7u);   // TEX1
        mem.comp_size[6] = vat_comp_bytes((vb >> 10) & 7u);  // TEX2
        mem.comp_size[7] = vat_comp_bytes((vb >> 19) & 7u);  // TEX3
        mem.comp_size[8] = vat_comp_bytes((vb >> 28) & 7u);  // TEX4
        mem.comp_size[9] = vat_comp_bytes((vc >> 6) & 7u);   // TEX5
        mem.comp_size[10] = vat_comp_bytes((vc >> 15) & 7u); // TEX6
        mem.comp_size[11] = vat_comp_bytes((vc >> 24) & 7u); // TEX7
    }

    sl_gx_mesh_builder* builder = sl_gx_mesh_builder_create();
    if (!builder)
        return SL_ERROR_OUT_OF_MEMORY;

    std::vector<sl_gx_vertex> scratch(65536);
    CompiledShape compiled;
    compiled.groups.reserve(desc->group_count);

    // Track inherited matrix slots across groups (J3D uses 0xFFFF to keep the previous group's matrix slot).
    uint16_t inherited_mtx[SL_J3D_MAX_GROUP_MATRICES]{};
    for (uint32_t s = 0; s < SL_J3D_MAX_GROUP_MATRICES; ++s)
        inherited_mtx[s] = 0;

    for (uint32_t gi = 0; gi < desc->group_count; ++gi) {
        const sl_j3d_mtx_group& grp = desc->groups[gi];
        CompiledGroup cg{};
        cg.use_mtx_count =
            grp.use_mtx_count > SL_J3D_MAX_GROUP_MATRICES ? SL_J3D_MAX_GROUP_MATRICES : grp.use_mtx_count;
        if (cg.use_mtx_count == 0)
            cg.use_mtx_count = 1;
        for (uint32_t s = 0; s < SL_J3D_MAX_GROUP_MATRICES; ++s) {
            if (s < cg.use_mtx_count && grp.use_mtx_indices[s] != SL_J3D_MTX_KEEP)
                inherited_mtx[s] = grp.use_mtx_indices[s];
            cg.use_mtx[s] = inherited_mtx[s];
        }

        if (!grp.dl_bytes || grp.dl_size == 0) {
            compiled.groups.push_back(cg);
            continue;
        }

        sl_gx_mesh_builder_clear(builder);
        sl_gx_vertex_state st = base_state;
        DecodeBuildCtx dctx{builder, &mem, true};
        sl_gx_dl_callbacks cbs{};
        cbs.user = &dctx;
        cbs.memory = array_mem_read;
        cbs.draw = on_dl_draw;
        // Skip unknown trailing padding bytes gracefully if any.
        cbs.unknown = [](void*, uint32_t) -> int { return 0; };

        size_t err_off = 0;
        const sl_gx_dl_result dres = sl_gx_dl_decode(grp.dl_bytes, grp.dl_size, &st, &cbs, scratch.data(),
                                                     static_cast<uint32_t>(scratch.size()), &err_off);
        if (dres != SL_GX_DL_OK || !dctx.ok) {
            SL_WARN("j3d", "shape 0x%llx group %u DL decode failed at offset %zu (%s)",
                    static_cast<unsigned long long>(desc->shape_key), gi, err_off, sl_gx_dl_result_string(dres));
            compiled.groups.push_back(cg);
            continue;
        }

        const sl_gx_vertex* gx_verts = nullptr;
        const uint32_t vcount = sl_gx_mesh_builder_vertices(builder, &gx_verts);
        if (vcount == 0 || !gx_verts) {
            compiled.groups.push_back(cg);
            continue;
        }

        // Prefer triangles; fall back to lines or points.
        sl_gx_mesh_primitive prim = SL_GX_MESH_TRIANGLES;
        const uint32_t* indices = nullptr;
        uint32_t icount = sl_gx_mesh_builder_indices(builder, SL_GX_MESH_TRIANGLES, &indices);
        if (icount == 0) {
            prim = SL_GX_MESH_LINES;
            icount = sl_gx_mesh_builder_indices(builder, SL_GX_MESH_LINES, &indices);
        }
        if (icount == 0) {
            prim = SL_GX_MESH_POINTS;
            icount = sl_gx_mesh_builder_indices(builder, SL_GX_MESH_POINTS, &indices);
        }
        if (icount == 0 || !indices) {
            compiled.groups.push_back(cg);
            continue;
        }

        uint32_t normals = 0;
        const uint32_t attrs = sl_gx_mesh_builder_attributes(builder, &normals);
        const bool has_pnmtx = (attrs & (1u << SL_GX_VA_PNMTXIDX)) != 0;

        std::vector<J3DVertex> verts(vcount);
        uint32_t max_joint = 0;
        for (uint32_t vi = 0; vi < vcount; ++vi) {
            const sl_gx_vertex& sv = gx_verts[vi];
            J3DVertex& dv = verts[vi];
            std::memcpy(dv.pos, sv.position, sizeof(dv.pos));
            std::memcpy(dv.nrm, sv.normal, sizeof(dv.nrm));
            std::memcpy(dv.binormal, sv.binormal, sizeof(dv.binormal));
            std::memcpy(dv.tangent, sv.tangent, sizeof(dv.tangent));
            std::memcpy(dv.color0, sv.color[0], sizeof(dv.color0));
            std::memcpy(dv.color1, sv.color[1], sizeof(dv.color1));
            std::memcpy(dv.tex, sv.texcoord, sizeof(dv.tex));
            uint32_t slot = has_pnmtx ? static_cast<uint32_t>(sv.position_matrix / 3u) : 0u;
            if (slot >= cg.use_mtx_count)
                slot = 0u;
            if (slot > max_joint)
                max_joint = slot;
            dv.joints[0] = static_cast<uint8_t>(slot);
            dv.joints[1] = 0;
            dv.joints[2] = 0;
            dv.joints[3] = 0;
        }

        sl_vertex_attribute vattrs[SL_MESH_MAX_ATTRIBUTES]{};
        uint32_t attr_count = 0;
        vattrs[attr_count++] = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, static_cast<uint32_t>(offsetof(J3DVertex, pos))};
        if (normals >= 1) {
            vattrs[attr_count++] = {SL_VERTEX_NORMAL, SL_VERTEX_FLOAT3,
                                    static_cast<uint32_t>(offsetof(J3DVertex, nrm))};
        }
        if (normals >= 3) {
            vattrs[attr_count++] = {SL_VERTEX_BINORMAL, SL_VERTEX_FLOAT3,
                                    static_cast<uint32_t>(offsetof(J3DVertex, binormal))};
            vattrs[attr_count++] = {SL_VERTEX_TANGENT, SL_VERTEX_FLOAT3,
                                    static_cast<uint32_t>(offsetof(J3DVertex, tangent))};
        }
        if (attrs & (1u << SL_GX_VA_CLR0)) {
            vattrs[attr_count++] = {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4,
                                    static_cast<uint32_t>(offsetof(J3DVertex, color0))};
        }
        if (attrs & (1u << SL_GX_VA_CLR1)) {
            vattrs[attr_count++] = {SL_VERTEX_COLOR1, SL_VERTEX_UNORM8X4,
                                    static_cast<uint32_t>(offsetof(J3DVertex, color1))};
        }
        for (uint32_t tc = 0; tc < 8 && attr_count < SL_MESH_MAX_ATTRIBUTES - 1; ++tc) {
            if (attrs & (1u << (SL_GX_VA_TEX0 + tc))) {
                const sl_vertex_semantic sem =
                    (tc == 0) ? SL_VERTEX_TEXCOORD : static_cast<sl_vertex_semantic>(SL_VERTEX_TEXCOORD1 + (tc - 1));
                vattrs[attr_count++] = {sem, SL_VERTEX_FLOAT2,
                                        static_cast<uint32_t>(offsetof(J3DVertex, tex) + tc * sizeof(float) * 2)};
            }
        }
        if (prim == SL_GX_MESH_TRIANGLES && (has_pnmtx || cg.use_mtx_count > 1) &&
            attr_count < SL_MESH_MAX_ATTRIBUTES) {
            vattrs[attr_count++] = {SL_VERTEX_JOINTS, SL_VERTEX_UINT8X4,
                                    static_cast<uint32_t>(offsetof(J3DVertex, joints))};
        }

        sl_mesh_desc md{};
        md.vertex_count = vcount;
        md.vertex_stride = sizeof(J3DVertex);
        md.attributes = vattrs;
        md.attribute_count = attr_count;
        md.index_count = icount;
        md.index_format = SL_INDEX_U32;
        md.primitive = static_cast<sl_primitive>(prim);
        md.vertices = verts.data();
        md.indices = indices;
        md.debug_name = desc->debug_name ? desc->debug_name : "j3d_shape";

        cg.mesh = sl_mesh_create(&md);
        cg.primitive = md.primitive;
        cg.index_count = icount;
        cg.max_local_joint = max_joint;
        compiled.groups.push_back(cg);
    }

    sl_gx_mesh_builder_destroy(builder);

    j3d->shapes.emplace(desc->shape_key, std::move(compiled));
    ++j3d->stats.shapes_compiled;
    ++j3d->stats.shapes_cached;
    return SL_OK;
}

int sl_j3d_has_shape(const sl_j3d* j3d, uint64_t shape_key) {
    if (!j3d || shape_key == 0)
        return 0;
    return j3d->shapes.find(shape_key) != j3d->shapes.end() ? 1 : 0;
}

void sl_j3d_release_shape(sl_j3d* j3d, uint64_t shape_key) {
    if (!j3d || shape_key == 0)
        return;
    auto it = j3d->shapes.find(shape_key);
    if (it == j3d->shapes.end())
        return;
    for (auto& g : it->second.groups)
        sl_mesh_release(g.mesh);
    j3d->shapes.erase(it);
    if (j3d->stats.shapes_cached > 0)
        --j3d->stats.shapes_cached;
}

sl_result sl_j3d_draw_shape(sl_j3d* j3d, sl_frame* frame, const sl_j3d_draw_desc* desc) {
    if (!j3d || !frame || !desc || desc->struct_size < sizeof(sl_j3d_draw_desc) || !desc->material ||
        !desc->draw_matrices || desc->draw_matrix_count == 0) {
        return SL_ERROR_INVALID_ARGUMENT;
    }
    if (j3d->active_view.id == 0) {
        ++j3d->stats.draws_skipped;
        return SL_OK;
    }

    const auto shape_it = j3d->shapes.find(desc->shape_key);
    if (shape_it == j3d->shapes.end()) {
        ++j3d->stats.draws_skipped;
        return SL_ERROR_NOT_FOUND;
    }

    const sl_j3d_material_desc& jm = *desc->material;
    if (jm.cull == SL_GX_CULL_ALL) {
        ++j3d->stats.draws_skipped;
        return SL_OK;
    }

    // 1. Build sl_combiner_desc + sl_material_desc and fetch/compile cached classic material.
    sl_combiner_desc comb{};
    comb.stage_count = (jm.stage_count >= 1 && jm.stage_count <= SL_COMBINER_MAX_STAGES) ? jm.stage_count : 1;
    for (uint8_t s = 0; s < comb.stage_count; ++s)
        comb.stages[s] = jm.stages[s];
    std::memcpy(comb.swap, jm.swap, sizeof(comb.swap));

    // Alpha test: enable unless ALWAYS (AND/OR) ALWAYS.
    const bool always_pass =
        (jm.alpha_comp[0] == SL_ALPHA_COMPARE_ALWAYS && jm.alpha_comp[1] == SL_ALPHA_COMPARE_ALWAYS &&
         (jm.alpha_op == SL_AOP_AND || jm.alpha_op == SL_AOP_OR));
    comb.alpha_test = always_pass ? 0 : 1;
    comb.alpha_comp[0] = jm.alpha_comp[0];
    comb.alpha_comp[1] = jm.alpha_comp[1];
    comb.alpha_ref[0] = jm.alpha_ref[0];
    comb.alpha_ref[1] = jm.alpha_ref[1];
    comb.alpha_op = jm.alpha_op;

    const sl_j3d_fog& fog = (jm.fog.type != 0) ? jm.fog : j3d->active_fog;
    if (jm.use_fog && fog.type != SL_GX_FOG_NONE) {
        comb.fog = fog.type;
        comb.fog_range = fog.range_enable ? 1 : 0;
    }

    comb.indirect_count =
        jm.ind_stage_count <= SL_COMBINER_MAX_INDIRECTS ? jm.ind_stage_count : SL_COMBINER_MAX_INDIRECTS;
    for (uint8_t i = 0; i < comb.indirect_count; ++i)
        comb.indirects[i] = jm.ind_stages[i];

    comb.output = static_cast<uint8_t>(j3d->output);
    comb.constant_alpha = jm.dst_alpha_enable ? 1 : 0;
    comb.constant_alpha_value = jm.dst_alpha;
    comb.early_depth = jm.z_comp_loc ? 1 : 0;

    comb.texgen_count = jm.texgen_count <= SL_COMBINER_MAX_TEXGENS ? jm.texgen_count : SL_COMBINER_MAX_TEXGENS;
    for (uint8_t i = 0; i < comb.texgen_count; ++i)
        comb.texgens[i] = jm.texgens[i];

    comb.channel_count = jm.channel_count <= 2 ? jm.channel_count : 2;
    for (uint8_t i = 0; i < SL_COMBINER_LIGHTING_CHANNELS; ++i) {
        comb.lighting[i] = jm.lighting[i];
        if (desc->light_mask_override != 0 && comb.lighting[i].lit)
            comb.lighting[i].lights = static_cast<uint8_t>(desc->light_mask_override & 0xFFu);
    }

    sl_material_desc mat_desc{};
    mat_desc.cull = map_gx_cull(jm.cull);
    mat_desc.flags = SL_MATERIAL_INDIRECT_STATED;
    if (!jm.z_enable || jm.z_func == SL_GX_ALWAYS) {
        mat_desc.flags |= SL_MATERIAL_NO_DEPTH_TEST;
    } else {
        mat_desc.depth_compare = map_gx_depth_func(jm.z_func);
    }
    if (!jm.z_write)
        mat_desc.flags |= SL_MATERIAL_NO_DEPTH_WRITE;
    if (!jm.color_update)
        mat_desc.flags |= SL_MATERIAL_NO_COLOR_WRITE;
    if (!jm.alpha_update)
        mat_desc.flags |= SL_MATERIAL_NO_ALPHA_WRITE;

    if (jm.blend_mode == SL_GX_BM_BLEND) {
        mat_desc.blend = SL_BLEND_CUSTOM;
        mat_desc.blend_equation.color_src = map_gx_blend_factor(jm.blend_src, true);
        mat_desc.blend_equation.color_dst = map_gx_blend_factor(jm.blend_dst, false);
        mat_desc.blend_equation.color_op = SL_BLEND_OP_ADD;
        mat_desc.blend_equation.alpha_src = mat_desc.blend_equation.color_src;
        mat_desc.blend_equation.alpha_dst = mat_desc.blend_equation.color_dst;
        mat_desc.blend_equation.alpha_op = SL_BLEND_OP_ADD;
    } else if (jm.blend_mode == SL_GX_BM_SUBTRACT) {
        mat_desc.blend = SL_BLEND_CUSTOM;
        mat_desc.blend_equation.color_src = SL_BLEND_FACTOR_ONE;
        mat_desc.blend_equation.color_dst = SL_BLEND_FACTOR_ONE;
        mat_desc.blend_equation.color_op = SL_BLEND_OP_SUBTRACT;
        mat_desc.blend_equation.alpha_src = SL_BLEND_FACTOR_ONE;
        mat_desc.blend_equation.alpha_dst = SL_BLEND_FACTOR_ONE;
        mat_desc.blend_equation.alpha_op = SL_BLEND_OP_SUBTRACT;
    } else if (jm.blend_mode == SL_GX_BM_LOGIC) {
        mat_desc.blend = SL_BLEND_OPAQUE;
        if (jm.logic_op == SL_GX_LO_CLEAR)
            comb.write = SL_COMBINER_WRITE_ZERO;
        else if (jm.logic_op == SL_GX_LO_SET)
            comb.write = SL_COMBINER_WRITE_ONES;
        else if (jm.logic_op == SL_GX_LO_INVCOPY)
            comb.write = SL_COMBINER_WRITE_INVERTED;
    } else {
        mat_desc.blend = SL_BLEND_OPAQUE;
    }

    mat_desc.combiner = &comb;
    mat_desc.debug_name = jm.debug_name ? jm.debug_name : "j3d_mat";

    const sl_material mat = sl_material_cache_get(j3d->materials, &mat_desc);
    if (mat.id == 0) {
        ++j3d->stats.draws_refused;
        return SL_ERROR_BUSY;
    }

    // 2. Build sl_combiner_params.
    sl_combiner_params cparams{};
    std::memcpy(cparams.registers, jm.tev_reg, sizeof(cparams.registers));
    std::memcpy(cparams.konst, jm.tev_konst, sizeof(cparams.konst));
    std::memcpy(cparams.ambient, jm.ambient, sizeof(cparams.ambient));
    std::memcpy(cparams.material, jm.material, sizeof(cparams.material));
    std::memcpy(cparams.ind_matrix, jm.ind_matrix, sizeof(cparams.ind_matrix));
    std::memcpy(cparams.ind_scale_exp, jm.ind_scale_exp, sizeof(cparams.ind_scale_exp));
    for (uint32_t t = 0; t < SL_DRAW_MAX_TEXTURES; ++t) {
        cparams.texcoord_size[t][0] = jm.tex_sizes[t][0];
        cparams.texcoord_size[t][1] = jm.tex_sizes[t][1];
    }
    if (comb.fog != SL_FOG_NONE) {
        sl_gx_fog gxf{};
        sl_gx_fog_compute(fog.type, fog.start_z, fog.end_z, fog.near_z, fog.far_z, &gxf);
        cparams.fog_a = gxf.a;
        cparams.fog_c = gxf.c;
        cparams.fog_b_magnitude = gxf.b_magnitude;
        cparams.fog_b_shift = gxf.b_shift;
        cparams.fog_color[0] = fog.color[0];
        cparams.fog_color[1] = fog.color[1];
        cparams.fog_color[2] = fog.color[2];
        if (comb.fog_range) {
            cparams.fog_range_center = static_cast<int16_t>(fog.range_center);
            for (int k = 0; k < 10; ++k)
                cparams.fog_range_k[k] = fog.range_table[k];
        }
    }

    // 3. Ensure active GX lights are uploaded to the frame.
    uint8_t needed_lights = 0;
    for (uint8_t c = 0; c < comb.channel_count; ++c) {
        if (comb.lighting[c].lit)
            needed_lights |= comb.lighting[c].lights;
        if (comb.lighting[c + 2].lit)
            needed_lights |= comb.lighting[c + 2].lights;
    }
    for (uint8_t g = 0; g < comb.texgen_count; ++g) {
        if (comb.texgens[g].type == SL_TEXGEN_EMBOSS && comb.texgens[g].light < SL_COMBINER_MAX_LIGHTS)
            needed_lights |= static_cast<uint8_t>(1u << comb.texgens[g].light);
    }

    sl_light draw_lights[SL_COMBINER_MAX_LIGHTS]{};
    uint32_t draw_light_count = 0;
    if (needed_lights != 0) {
        for (uint32_t li = 0; li < SL_COMBINER_MAX_LIGHTS; ++li) {
            if ((needed_lights & (1u << li)) == 0 || !j3d->lights[li].enabled)
                continue;
            if (j3d->light_dirty[li] || j3d->frame_lights[li].id == 0) {
                const sl_j3d_light& jl = j3d->lights[li];
                float wpos[3]{jl.position[0], jl.position[1], jl.position[2]};
                float wdir[3]{jl.direction[0], jl.direction[1], jl.direction[2]};
                if (jl.eye_space) {
                    transform_point3(j3d->inv_view_mtx, jl.position, wpos);
                    transform_vec3(j3d->inv_view_mtx, jl.direction, wdir);
                }
                const sl_mat34 lx = make_light_xform(wpos, wdir);
                const sl_xform lxf = sl_xform_set(frame, 0, &lx, 0);
                if (lxf.id != 0) {
                    sl_light_desc ld{};
                    ld.xform = lxf;
                    std::memcpy(ld.color, jl.color, 4);
                    std::memcpy(ld.angle_attenuation, jl.angle_attn, sizeof(ld.angle_attenuation));
                    std::memcpy(ld.distance_attenuation, jl.dist_attn, sizeof(ld.distance_attenuation));
                    j3d->frame_lights[li] = sl_frame_light(frame, &ld);
                }
                j3d->light_dirty[li] = false;
            }
            draw_lights[li] = j3d->frame_lights[li];
            if (draw_lights[li].id != 0)
                draw_light_count = li + 1;
        }
    }

    // 4. Upload any non-identity texture matrices as SL_XFORM_LERP transforms.
    sl_xform tex_xforms[2 * SL_COMBINER_MAX_TEXGENS]{};
    uint32_t tex_xform_count = 0;
    if (jm.tex_mtx_mask != 0 || jm.post_tex_mtx_mask != 0) {
        const uint32_t xflags = SL_XFORM_LERP | ((desc->flags & SL_J3D_DRAW_SNAP) ? SL_XFORM_SNAP : 0u);
        for (uint32_t t = 0; t < comb.texgen_count; ++t) {
            if (jm.tex_mtx_mask & (1u << t)) {
                const uint64_t tid =
                    desc->owner_id ? sl_id_make(desc->owner_id ^ 0x5445584Dull, (desc->ordinal_base << 5) | t) : 0u;
                tex_xforms[t] = sl_xform_set(frame, tid, &jm.tex_mtx[t], xflags);
                if (t + 1 > tex_xform_count)
                    tex_xform_count = t + 1;
            }
            if (jm.post_tex_mtx_mask & (1u << t)) {
                const uint32_t slot = SL_COMBINER_MAX_TEXGENS + t;
                const uint64_t tid =
                    desc->owner_id ? sl_id_make(desc->owner_id ^ 0x50544558ull, (desc->ordinal_base << 5) | t) : 0u;
                tex_xforms[slot] = sl_xform_set(frame, tid, &jm.post_tex_mtx[t], xflags);
                if (slot + 1 > tex_xform_count)
                    tex_xform_count = slot + 1;
            }
        }
    }

    // 5. Record one draw per compiled matrix group.
    const bool eye_space = (desc->flags & SL_J3D_DRAW_EYE_SPACE_MTX) != 0;
    const uint32_t xf_flags = (desc->flags & SL_J3D_DRAW_SNAP) ? SL_XFORM_SNAP : 0u;

    for (size_t gi = 0; gi < shape_it->second.groups.size(); ++gi) {
        const CompiledGroup& cg = shape_it->second.groups[gi];
        if (cg.mesh.id == 0 || cg.index_count == 0)
            continue;

        const uint32_t nxf = cg.max_local_joint + 1u;
        sl_xform group_xforms[SL_J3D_MAX_GROUP_MATRICES]{};
        for (uint32_t s = 0; s < nxf; ++s) {
            uint32_t midx = cg.use_mtx[s];
            if (midx >= desc->draw_matrix_count)
                midx = 0;
            const sl_mat34 world =
                eye_space ? mat34_mul(j3d->inv_view_mtx, desc->draw_matrices[midx]) : desc->draw_matrices[midx];
            const uint64_t xid =
                desc->owner_id ? sl_id_make(desc->owner_id, desc->ordinal_base + static_cast<uint32_t>(gi * 16 + s))
                               : 0u;
            group_xforms[s] = sl_xform_set(frame, xid, &world, xf_flags);
            if (group_xforms[s].id == 0) {
                ++j3d->stats.draws_refused;
                return SL_ERROR_BUSY;
            }
            if (desc->normal_matrices) {
                const sl_mat34 nrm =
                    eye_space ? mat34_mul(j3d->inv_view_mtx, desc->normal_matrices[midx]) : desc->normal_matrices[midx];
                (void)sl_xform_set_normal(frame, group_xforms[s], &nrm);
            }
        }

        sl_draw_desc dd{};
        dd.mesh = cg.mesh;
        dd.range = {0, cg.index_count};
        dd.material = mat;
        dd.xforms = group_xforms;
        dd.xform_count = nxf;
        dd.color = {1.0f, 1.0f, 1.0f, 1.0f};
        dd.cls = jm.draw_class;
        dd.flags = jm.draw_flags;
        if (jm.blend_mode == SL_GX_BM_NONE && jm.z_enable && jm.z_write)
            dd.flags |= SL_DRAW_ORDER_INDEPENDENT;
        dd.textures = jm.textures;
        dd.texture_count = jm.texture_count <= SL_DRAW_MAX_TEXTURES ? jm.texture_count : SL_DRAW_MAX_TEXTURES;
        dd.combiner_params = &cparams;
        dd.anchor = desc->anchor;
        dd.texture_xforms = tex_xform_count ? tex_xforms : nullptr;
        dd.texture_xform_count = tex_xform_count;
        dd.lights = draw_light_count ? draw_lights : nullptr;
        dd.light_count = draw_light_count;

        const sl_result dr = sl_frame_draw(frame, j3d->active_view, &dd);
        if (dr == SL_OK)
            ++j3d->stats.draws;
        else
            ++j3d->stats.draws_refused;
    }

    return SL_OK;
}

sl_result sl_j3d_get_stats(const sl_j3d* j3d, sl_j3d_stats* out) {
    if (!out || out->struct_size < sizeof(sl_j3d_stats))
        return SL_ERROR_INVALID_ARGUMENT;
    if (!j3d) {
        *out = sl_j3d_stats{};
        return SL_ERROR_INVALID_ARGUMENT;
    }
    *out = j3d->stats;
    out->struct_size = sizeof(sl_j3d_stats);
    return SL_OK;
}

} // extern "C"
