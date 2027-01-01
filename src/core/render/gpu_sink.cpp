// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/gpu_sink.hpp"

#include "fs/path.hpp"
#include "gpu/device.hpp"
#include "render/buffer_ranges.hpp"
#include "render/caster_cull.hpp"
#include "render/classes.hpp"
#include "render/dynamic_resolution.hpp"
#include "render/gpu_clock.hpp"
#include "render/hit_textures.hpp"
#include "render/lights.hpp"
#include "render/material_lowering.hpp"
#include <material_ir/glsl.hpp>
#include <material_ir/msl.hpp>
#include "render/normals.hpp"
#include "render/null_sink.hpp"
#include "render/pipeline_cache_file.hpp"
#include "render/pipeline_list.hpp"
#include "render/render.hpp"
#include "render/place.hpp"
#include "render/effect_chain.hpp"
#include "render/post_chain.hpp"
#include "render/ray_scene.hpp"
#include "render/reflections.hpp"
#include "render/sampler_key.hpp"
#include "render/shadows.hpp"
#include "render/texture_convert.hpp"
#include "render/texture_effect.hpp"
#include "render/texture_pack.hpp"
#include "render/valid_combiner.hpp"
#include "runtime/settings.hpp"
#include "runtime/swapchain_target.hpp"
#include "runtime/window.hpp"
#if SONAR_WITH_UI
#include "render/ui_renderer.hpp"
#include "ui/ui.hpp"
#endif

#include <sonar/dev/render.h>
#include <sonar/endian.h>
#include <sonar/hash.h>
#include <sonar/base/handle_pool.hpp>
#include <sonar/base/jobs.hpp>
#include <sonar/log.h>
#include <sonar/base/math.hpp>
#include <sonar/base/memory.hpp>
#include <sonar/time.h>
#include <sonar/base/vector.hpp>
#include <sonar/fs.h>
#include <sonar/shaders/builtin_shaders.hpp>
#include <sonar/shaders/ray_shaders.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <type_traits>
#include <utility>

namespace sonar::render {
namespace {

constexpr uint32_t default_width = 640;
constexpr uint32_t default_height = 480;
constexpr uint32_t max_scale = 16; // the largest render scale
// The copy targets' format, and the main target's until a bound window's first frame gives it the window's
// (GpuSink::color_format_).
constexpr gpu::Format copy_format = gpu::Format::rgba8_unorm;
// Vulkan's guaranteed limits for a vertex binding's stride and an attribute's offset.
constexpr uint32_t max_stride = 2048;

constexpr uint8_t no_color = 0xff;  // PipelineKey::color_format for a mesh without colors
constexpr uint8_t no_uv = 0xff;     // PipelineKey::uv_format for an untextured draw
constexpr uint8_t no_vector = 0xff; // PipelineKey::normal_format and the others for a mesh without one
// PipelineKey::normal_format of a specialized key lit at each pixel by the mesh's made normals (normals.hpp), three
// floats a vertex in vertex buffer 1, at offset 0.
constexpr uint8_t made_normal = 0xfe;
constexpr uint16_t no_joints = 0xffff; // PipelineKey::joints_offset for a mesh without joints
// Texture levels start this many bytes apart in an upload, enough for every format's texel and every backend.
constexpr uint32_t level_alignment = 16;
// Pipelines are made on these many workers besides the calling thread: drivers compile in parallel, and more would
// take cores from the game.
constexpr unsigned max_pipeline_workers = 4;
// The pipeline list is written while the sink runs once this many frames in a row were submitted without claiming a
// pipeline: a scene's first frames make its pipelines, so it is written about once a scene, after them. A count of
// frames, not time, so a deterministic run writes at the same frame each time.
constexpr uint32_t list_quiet_frames = 120;

// Texture coordinate sets past the first, which a combiner alone reads.
constexpr uint32_t extra_uvs = 7;

// The specialized pipelines' workers: a quarter of the host's threads, at least one and at most these.
constexpr unsigned max_special_workers = 4;

// set_native_hook's, which a sink copies as it is made.
std::mutex native_hook_lock;
NativeHook native_hook_set;
BlendHook blend_hook_set; // under native_hook_lock too
// set_pass_switches'.
std::atomic<bool> pass_straight{true};
std::atomic<bool> pass_first_clear{true};
std::atomic<bool> light_one_cell{false}; // set_light_grid_one_cell's
// pass_counts'.
std::atomic<uint64_t> passes_straight{0};
std::atomic<uint64_t> load_clears{0};
std::atomic<bool> target_bgra{false};

bool operator==(const sl_blend_equation& a, const sl_blend_equation& b) {
    return a.color_src == b.color_src && a.color_dst == b.color_dst && a.color_op == b.color_op &&
           a.alpha_src == b.alpha_src && a.alpha_dst == b.alpha_dst && a.alpha_op == b.alpha_op;
}

// What a mesh pipeline bakes: the mesh's primitive and vertex layout, whether the draw samples a texture or runs a
// combiner, and the material's state.
// A specialized key's bits beside its CombinerShader: its draw samples every read by its gradients, since a texture's
// bias passes ±2 (own_pipeline()), its material is drawn in floats, not GX's exact steps (ShaderVariant::floats), and
// its channels are lit at each pixel (ShaderVariant::lighting), with the added lights where it receives them (the
// added lights alone: lit at the vertices, the added lights at each pixel), its direct lookups are read by a cubic, as
// a text draw's are with smooth text on (ShaderVariant::smooth_text), and its vertices at the frame's edges move to the
// display's, as an edges view's do (ShaderVariant::edges). A general key has none. A specialized key lit at each pixel
// or adding the added lights by made normals has made_normal for its normal_format.
constexpr uint8_t combiner_gradients = 0x80;
constexpr uint8_t combiner_floats = 0x40;
constexpr uint8_t combiner_pixel_lit = 0x20;
constexpr uint8_t combiner_added_lights = 0x10; // alone, the console's lighting kept at the vertices
constexpr uint8_t combiner_smooth_text = 0x08;
constexpr uint8_t combiner_edges = 0x04;
constexpr uint8_t combiner_variant_bits = combiner_gradients | combiner_floats | combiner_pixel_lit |
                                          combiner_added_lights | combiner_smooth_text | combiner_edges;
// PipelineKey::shadows' parts: a shadow receiver's level, a smoothed cutout's coverage, and a reflective surface's
// blend of the mirror (ShaderVariant::reflects: 1 opaque, 2 blended by its alpha) with whether it is rough above it
// (ShaderVariant::reflect_rough), its reflect mode (reflect_mode()). Values 6 and 7 in key_shadow_levels (above
// shadow_rays = 4, with no coverage/reflects/soft_particle) encode enhanced skybox pipelines (stock vs HD-replaced).
constexpr uint8_t key_shadow_levels = 0x07;
constexpr uint8_t key_sky_enhance = 0x06;
constexpr uint8_t key_sky_enhance_hd = 0x07;
constexpr uint8_t key_coverage = 0x08;
constexpr uint8_t key_reflects_shift = 4, key_reflects = 7u << key_reflects_shift;
constexpr uint8_t key_soft_particle = 0x80;
// When key_soft_particle (0x80) is set on a main-target pipeline key, bits 0..6 hold effect-enhancement flags
// (mutually exclusive with shadow_levels, coverage, and reflects):
//   bits 0..1: EffectFx archetype (0 = legacy soft-particle only, 1 = emissive, 2 = volumetric, 3 = streak)
//   bit 2 (0x04): soft-particle depth fade active alongside effect_fx (legacy 0x80 alone always fades)
//   bit 3 (0x08): effect shader reads binned dynamic point lights buffer (storage slot 1)
//   bit 4 (0x10): subtractive / darkening blend (dark magic, void clouds, inverse blends: no HDR brightening)
//   bits 5..6 (0x60): scene shadow receiving on effects (0 = none, 1 = volumetric CSM maps, 2 = volumetric ray query)
constexpr uint8_t key_effect_fx_mask = 0x03;
constexpr uint8_t key_effect_soft_depth = 0x04;
constexpr uint8_t key_effect_lights = 0x08;
constexpr uint8_t key_effect_subtractive = 0x10;
constexpr uint8_t key_effect_shadow_shift = 5;
constexpr uint8_t key_effect_shadow_mask = 0x60;
constexpr bool has_dynamic_lights(uint32_t lighting) {
    return (lighting & (SL_LIGHTING_ADDED | SL_LIGHTING_IMPROVED_EFFECTS)) != 0;
}
constexpr bool is_effect_hdr_blend(uint32_t blend, const sl_blend_equation& equation) {
    if (blend == SL_BLEND_ADD || blend == SL_BLEND_ALPHA)
        return true;
    if (blend != SL_BLEND_CUSTOM || equation.color_op != SL_BLEND_OP_ADD)
        return false;
    const bool src_ok = equation.color_src == SL_BLEND_FACTOR_SRC_ALPHA || equation.color_src == SL_BLEND_FACTOR_ONE;
    const bool dst_ok =
        equation.color_dst == SL_BLEND_FACTOR_ONE || equation.color_dst == SL_BLEND_FACTOR_INV_SRC_ALPHA;
    return src_ok && dst_ok;
}
// A reflect mode: the blend of the mirror in its low 2 bits, 1 above them for a rough surface.
constexpr uint32_t reflect_mode(uint32_t blend, uint32_t rough) { return blend == 0 ? 0u : blend | rough << 2; }
// For Archetype 1 (emissive textured) additive effects, promote GPU blend to premultiplied alpha
// (ONE + INV_SRC_ALPHA) so the shader emits pure additive light where alpha == 0 while shadowed volumetric
// smoke/soot folds physically absorb and self-shadow background and stacked billboards (alpha > 0).
// Returns 0 (not additive), 1 (was SRC_ALPHA + ONE), or 2 (was ONE + ONE).
uint8_t effect_premul_mode(uint32_t blend, const sl_blend_equation& equation) {
    if (blend == SL_BLEND_ADD)
        return 1;
    if (blend != SL_BLEND_CUSTOM)
        return 0;
    if (equation.color_op == SL_BLEND_OP_ADD && equation.color_dst == SL_BLEND_FACTOR_ONE) {
        if (equation.color_src == SL_BLEND_FACTOR_SRC_ALPHA)
            return 1;
        if (equation.color_src == SL_BLEND_FACTOR_ONE)
            return 2;
    }
    return 0;
}
// Soft-particle depth fade mode for a blend equation: 0 unsupported, 1 fade alpha (SRC_ALPHA blends), 2 fade
// color+alpha (ONE-source additive/premultiplied/subtractive or INV_SRC_COLOR darkening blends).
uint8_t soft_particle_mode(uint32_t blend, const sl_blend_equation& equation) {
    if (blend == SL_BLEND_ALPHA || blend == SL_BLEND_ADD)
        return 1;
    if (blend != SL_BLEND_CUSTOM)
        return 0;
    if (equation.color_op == SL_BLEND_OP_ADD) {
        if (equation.color_src == SL_BLEND_FACTOR_SRC_ALPHA &&
            (equation.color_dst == SL_BLEND_FACTOR_INV_SRC_ALPHA || equation.color_dst == SL_BLEND_FACTOR_ONE))
            return 1;
        if (equation.color_src == SL_BLEND_FACTOR_ONE &&
            (equation.color_dst == SL_BLEND_FACTOR_ONE || equation.color_dst == SL_BLEND_FACTOR_INV_SRC_ALPHA))
            return 2;
        if (equation.color_src == SL_BLEND_FACTOR_ZERO && equation.color_dst == SL_BLEND_FACTOR_INV_SRC_COLOR)
            return 2;
        return 0;
    }
    if (equation.color_op == SL_BLEND_OP_SUBTRACT) {
        if (equation.color_src == SL_BLEND_FACTOR_SRC_ALPHA)
            return 1;
        if (equation.color_src == SL_BLEND_FACTOR_ONE)
            return 2;
    }
    return 0;
}

struct PipelineKey {
    uint8_t primitive = 0;       // sl_primitive
    uint8_t position_format = 0; // sl_vertex_format
    uint8_t color_format = no_color;
    uint8_t uv_format = no_uv; // the texture coordinates' sl_vertex_format, for a textured or combiner draw alone
    uint8_t blend = 0;         // sl_blend
    uint8_t cull = 0;          // sl_cull; SL_CULL_NONE for lines and points, which have no faces
    // SL_MATERIAL_NO_DEPTH_TEST and SL_MATERIAL_NO_DEPTH_WRITE, and in bits 2 to 4 the sl_depth_compare.
    uint8_t depth = 0;
    // The combiner's CombinerShader, whose shaders read color 1 and coordinates 1 to 7 too; 0: none. With
    // combiner_variant_bits beside it on a specialized key.
    uint8_t combiner = 0;
    uint16_t stride = 0;
    uint16_t position_offset = 0;
    uint16_t color_offset = 0;
    uint16_t uv_offset = 0;
    // Color 1 and texture coordinates 1 to 7, for a combiner draw alone.
    uint8_t color1_format = no_color;
    uint8_t uv_formats[extra_uvs] = {no_uv, no_uv, no_uv, no_uv, no_uv, no_uv, no_uv};
    uint16_t color1_offset = 0;
    uint16_t uv_offsets[extra_uvs] = {};
    // SL_BLEND_CUSTOM's equation, zeroed for the other blends, and the channels the draw leaves.
    sl_blend_equation equation = {};
    uint8_t writes = 0; // SL_MATERIAL_NO_COLOR_WRITE and SL_MATERIAL_NO_ALPHA_WRITE
    // 0: the main target. shadow_target: a shadow caster's, into a layer of the shadow maps, D16 without color.
    // blocker_target: a prelit occluder's into the blocker map, the same. mirror_target: the mirror's. surface_target:
    // the surface pass's, for the march. Otherwise the 2D layer's, in a window's image of this gpu::Format, without
    // depth.
    uint8_t target = 0;
    // 1: a frame mesh's, whose shader blends each position with the previous frame's from vertex buffer 1; a
    // particle set's, whose shader blends each particle with its previous record from instance buffer 1. 2: a frame
    // mesh's that a kit marks SL_DRAW_SMOOTH_2D while smooth motion is on (Frame::smooth_2d), whose shader blends color
    // 0 the same, a combiner's with no color 1 drawing triangles or lines (blends_colors()). 3: the same that blends
    // texture coordinates 0 too, one with them and without coordinates 1 (blends_uvs()).
    uint8_t vertex_blend = 0;
    // The normal, binormal and tangent, for a combiner draw with coordinate generators alone; the normal made_normal
    // for one lit by made normals.
    uint8_t normal_format = no_vector;
    uint8_t binormal_format = no_vector;
    uint8_t tangent_format = no_vector;
    uint16_t normal_offset = 0;
    uint16_t binormal_offset = 0;
    uint16_t tangent_offset = 0;
    // The joints' offset, for a triangle mesh with joints, whose shader reads x of them at vertex location 15, or
    // all four with weights.
    uint16_t joints_offset = no_joints;
    // A specialized key's of the main target, 0 on any other but the surface pass's. In key_shadow_levels, a shadow
    // receiver's level, lit at each pixel: 1 to 3, whose fragment program reads the shadow maps, or shadow_rays, whose
    // traces rays toward the key light. key_coverage: an
    // opaque cutout's while cutouts are smoothed and the target is multisampled, whose fragment program writes the
    // samples its alpha test's edge covers (ShaderVariant::coverage). key_reflects: a reflective surface's while
    // reflections are on, whose fragment program blends the mirror in (ShaderVariant::reflects), sharp or rough
    // (reflect_rough); on surface_target, reflects_surface, sharp or rough, and nothing else.
    uint8_t shadows = 0;
    // 1: a mesh with joints and weights, whose shader reads each vertex's weights from the mesh's weights buffer
    // (MeshMirror::weights) and blends its joints by them. 2: a triangle mesh with terms (sl_mesh_desc::terms) and no
    // joints, whose shader reads each vertex's terms from that buffer and sums them. Serialized where lists before it
    // held 0.
    uint8_t weights = 0;
    // A specialized pipeline's Specialization, as 1 + its index in the sink's table; 0: the key's general pipeline.
    // The pipeline list holds both kinds.
    uint16_t specialization = 0;

    // Its bytes compared at once: the frame's claims compare the keys they hit, and member by member that cost about as
    // much as the claims' hashes. Equal bytes are equal fields, as the key has no padding and no floats.
    bool operator==(const PipelineKey& o) const { return std::memcmp(this, &o, sizeof *this) == 0; }
};
static_assert(sizeof(PipelineKey) == 64 && std::has_unique_object_representations_v<PipelineKey>);

// PipelineKey::weights of a mesh with terms.
constexpr uint8_t key_terms = 2;

// Whether a frame mesh's key may blend its color 0 with the previous frame's as well (PipelineKey::vertex_blend 2):
// it has color 0 and no color 1, whose place, location 3, the previous color takes, and draws triangles or lines.
constexpr bool blends_colors(const PipelineKey& key) {
    return key.color_format != no_color && key.color1_format == no_color &&
           (key.primitive == SL_PRIMITIVE_TRIANGLES || key.primitive == SL_PRIMITIVE_LINES);
}
// Whether a frame mesh's key that blends its colors may blend its texture coordinates 0 as well
// (PipelineKey::vertex_blend 3): it has them and no coordinates 1, whose place, location 4, the previous ones take.
constexpr bool blends_uvs(const PipelineKey& key) {
    return blends_colors(key) && key.uv_format != no_uv && key.uv_formats[0] == no_uv;
}
// A key whose shader takes the vertex to world space by the draw's transforms: a mesh with joints or terms.
constexpr bool skinned_key(const PipelineKey& key) {
    return key.joints_offset != no_joints || key.weights == key_terms;
}

// Where PipelineKey::depth keeps the sl_depth_compare.
constexpr uint32_t depth_compare_shift = 2, depth_compare_bits = 7u << depth_compare_shift;

// A shadow caster's PipelineKey::target, its maps' format, and its depth bias: the constant in the maps' units, and
// the slope's scale.
constexpr uint8_t shadow_target = static_cast<uint8_t>(gpu::Format::d16_unorm);
// The mirror's PipelineKey::target (M6 step 17k.1): a batch drawn about the chosen plane into the mirror's color and
// depth, the main target's formats at one sample, its culling turned (ShaderVariant::mirrored). Not a format.
constexpr uint8_t mirror_target = 0xFF;
// The surface pass's PipelineKey::target (17k.3): a reflective batch drawn at half the main target's size into the
// march's eye positions and faces (ShaderVariant::reflects, reflects_surface) and a depth of its own, one sample. Not a
// format. The eye positions' format, whose w marks the surfaces off the mirror's plane, and the faces'.
constexpr uint8_t surface_target = 0xFE;
constexpr gpu::Format surface_eye_format = gpu::Format::rgba32_float, surface_face_format = gpu::Format::rgba16_float;
// The blocker map's PipelineKey::target (shadows.hpp, blocker_scale): a prelit occluder's pipeline drawing both
// faces with exact unbiased depth (Pass 0 prelit depth and Pass 2 post-caster blocker depth, ShaderVariant::blocker).
// Not a format.
constexpr uint8_t blocker_target = 0xFD;
// A world caster's PipelineKey::target: drawn into the shadow map with caster depth bias while testing against Pass 0's
// unbiased prelit occluder depth (ShaderVariant::blocker), preserving the draw's culling. Not a format.
constexpr uint8_t world_caster_target = 0xFC;
// Pass 0 prelit depth pre-pass PipelineKey::target: double-sided, unbiased depth-only pipeline with no fragment discard
// (ShaderVariant::blocker == false) so opaque prelit geometry runs at full hardware depth-only / Early-Z / Hi-Z rate.
constexpr uint8_t prepass_target = 0xFB;
constexpr uint8_t effects_hdr_target = 0xFA;
constexpr gpu::Format effects_hdr_format = gpu::Format::rgba16_float;
constexpr uint32_t stand_in_effect_dequant = 4u;
constexpr float caster_bias_constant = 1.0f, caster_bias_slope = 2.0f;

// The pipeline list's two tables (render/pipeline_list.hpp). Table 0, specializations: each one's words in order,
// little-endian, the constants, the generator count, the projected bits, the channel count, the generators' words and
// the channels'. Table 1, keys: a key's fields in order, little-endian, without its specialization, then a u16 naming
// it: 0 for a general key, n for one specialized by table 0's n-th record. Bump the version when a field changes
// meaning. A table holds at most what the largest sink's does, so a list another run's larger tables wrote still
// reads: the sink takes what fits its own, and rewrites the list.
constexpr uint32_t list_specializations = 0, list_keys = 1;
constexpr uint32_t key_record_size = 62;
constexpr uint32_t special_counts = special_constants + 3; // where the generators' words start
constexpr uint32_t specialization_words = special_counts + SL_COMBINER_MAX_TEXGENS + SL_COMBINER_LIGHTING_CHANNELS;
constexpr PipelineListHeader list_header{
    15, 2, {{4 * specialization_words, gpu_max_specializations}, {key_record_size + 2, gpu_max_pipelines}, {}, {}}};
static_assert(sizeof(Specialization) == 4 * specialization_words);

void encode_specialization(const Specialization& special, uint8_t* out) {
    for (uint32_t w = 0; w < special_constants; ++w)
        sl_store_le32(out + 4 * w, special.constants[w]);
    sl_store_le32(out + 4 * special_constants, special.texgen_count);
    sl_store_le32(out + 4 * special_constants + 4, special.projected);
    sl_store_le32(out + 4 * special_constants + 8, special.channel_count);
    for (uint32_t n = 0; n < SL_COMBINER_MAX_TEXGENS; ++n)
        sl_store_le32(out + 4 * (special_counts + n), special.texgens[n]);
    for (uint32_t i = 0; i < SL_COMBINER_LIGHTING_CHANNELS; ++i)
        sl_store_le32(out + 4 * (special_counts + SL_COMBINER_MAX_TEXGENS + i), special.channels[i]);
}

void decode_specialization(const uint8_t* in, Specialization& special) {
    for (uint32_t w = 0; w < special_constants; ++w)
        special.constants[w] = sl_load_le32(in + 4 * w);
    special.texgen_count = sl_load_le32(in + 4 * special_constants);
    special.projected = sl_load_le32(in + 4 * special_constants + 4);
    special.channel_count = sl_load_le32(in + 4 * special_constants + 8);
    for (uint32_t n = 0; n < SL_COMBINER_MAX_TEXGENS; ++n)
        special.texgens[n] = sl_load_le32(in + 4 * (special_counts + n));
    for (uint32_t i = 0; i < SL_COMBINER_LIGHTING_CHANNELS; ++i)
        special.channels[i] = sl_load_le32(in + 4 * (special_counts + SL_COMBINER_MAX_TEXGENS + i));
}

// The formats a window's image may have, which 2D layer pipelines are made for.
bool layer_format(uint32_t format) {
    using F = gpu::Format;
    switch (static_cast<F>(format)) {
    case F::rgba8_unorm:
    case F::rgba8_srgb:
    case F::bgra8_unorm:
    case F::bgra8_srgb:
    case F::rgb10a2_unorm:
    case F::rgba16_float: return true;
    default: return false;
    }
}

void encode_key(const PipelineKey& key, uint8_t* out) {
    out[0] = key.primitive;
    out[1] = key.position_format;
    out[2] = key.color_format;
    out[3] = key.uv_format;
    out[4] = key.blend;
    out[5] = key.cull;
    out[6] = key.depth;
    out[7] = key.combiner;
    sl_store_le16(out + 8, key.stride);
    sl_store_le16(out + 10, key.position_offset);
    sl_store_le16(out + 12, key.color_offset);
    sl_store_le16(out + 14, key.uv_offset);
    out[16] = key.color1_format;
    for (uint32_t i = 0; i < extra_uvs; ++i)
        out[17 + i] = key.uv_formats[i];
    sl_store_le16(out + 24, key.color1_offset);
    for (uint32_t i = 0; i < extra_uvs; ++i)
        sl_store_le16(out + 26 + 2 * i, key.uv_offsets[i]);
    out[40] = key.equation.color_src;
    out[41] = key.equation.color_dst;
    out[42] = key.equation.color_op;
    out[43] = key.equation.alpha_src;
    out[44] = key.equation.alpha_dst;
    out[45] = key.equation.alpha_op;
    out[46] = key.writes;
    out[47] = key.target;
    out[48] = key.vertex_blend;
    out[49] = key.normal_format;
    out[50] = key.binormal_format;
    out[51] = key.tangent_format;
    sl_store_le16(out + 52, key.normal_offset);
    sl_store_le16(out + 54, key.binormal_offset);
    sl_store_le16(out + 56, key.tangent_offset);
    sl_store_le16(out + 58, key.joints_offset);
    out[60] = key.shadows;
    out[61] = key.weights;
}

// False for a key no mesh and material could make, which a damaged or foreign list may hold. `specialized`: the record
// names a specialization, which key.specialization does not hold yet.
bool decode_key(const uint8_t* in, PipelineKey& key, bool specialized) {
    key.primitive = in[0];
    key.position_format = in[1];
    key.color_format = in[2];
    key.uv_format = in[3];
    key.blend = in[4];
    key.cull = in[5];
    key.depth = in[6];
    key.combiner = in[7];
    key.stride = sl_load_le16(in + 8);
    key.position_offset = sl_load_le16(in + 10);
    key.color_offset = sl_load_le16(in + 12);
    key.uv_offset = sl_load_le16(in + 14);
    key.color1_format = in[16];
    for (uint32_t i = 0; i < extra_uvs; ++i)
        key.uv_formats[i] = in[17 + i];
    key.color1_offset = sl_load_le16(in + 24);
    for (uint32_t i = 0; i < extra_uvs; ++i)
        key.uv_offsets[i] = sl_load_le16(in + 26 + 2 * i);
    key.equation = {in[40], in[41], in[42], in[43], in[44], in[45]};
    key.writes = in[46];
    key.target = in[47];
    key.vertex_blend = in[48];
    key.normal_format = in[49];
    key.binormal_format = in[50];
    key.tangent_format = in[51];
    key.normal_offset = sl_load_le16(in + 52);
    key.binormal_offset = sl_load_le16(in + 54);
    key.tangent_offset = sl_load_le16(in + 56);
    key.joints_offset = sl_load_le16(in + 58);
    key.shadows = in[60];
    key.weights = in[61];
    const sl_blend_equation& e = key.equation;
    const bool equation =
        key.blend == SL_BLEND_CUSTOM
            ? e.color_src <= SL_BLEND_FACTOR_INV_DST_ALPHA && e.color_dst <= SL_BLEND_FACTOR_INV_DST_ALPHA &&
                  e.alpha_src <= SL_BLEND_FACTOR_INV_DST_ALPHA && e.alpha_dst <= SL_BLEND_FACTOR_INV_DST_ALPHA &&
                  e.color_op <= SL_BLEND_OP_SUBTRACT && e.alpha_op <= SL_BLEND_OP_SUBTRACT
            : e == sl_blend_equation{};
    const auto fits = [&key](uint8_t format, uint16_t offset) {
        const uint32_t size = vertex_format_size(format);
        return size != 0 && format != SL_VERTEX_UINT8X4 && uint32_t{offset} + size <= key.stride;
    };
    const auto color_fits = [&fits](uint8_t format, uint16_t offset) {
        return format == no_color ? offset == 0 : fits(format, offset);
    };
    const auto uv_fits = [&fits](uint8_t format, uint16_t offset) {
        return format == no_uv ? offset == 0
                               : (format == SL_VERTEX_FLOAT2 || format == SL_VERTEX_SNORM16X2) && fits(format, offset);
    };
    // Only a combiner draw has the extra sets.
    const uint8_t shader = key.combiner & ~combiner_variant_bits;
    bool extras = shader <= combiner_writes_depth && (shader != 0 || key.combiner == 0) &&
                  color_fits(key.color1_format, key.color1_offset) && (key.combiner || key.color1_format == no_color);
    for (uint32_t i = 0; i < extra_uvs; ++i)
        extras =
            extras && uv_fits(key.uv_formats[i], key.uv_offsets[i]) && (key.combiner || key.uv_formats[i] == no_uv);
    const auto vector_fits = [&](uint8_t format, uint16_t offset) {
        return color_fits(format, offset) && (key.combiner || format == no_vector);
    };
    // Made normals light at each pixel, by the game's lights or the added ones, a retained triangle mesh's.
    const bool made = key.normal_format == made_normal && key.normal_offset == 0 &&
                      (key.combiner & (combiner_pixel_lit | combiner_added_lights)) &&
                      key.primitive == SL_PRIMITIVE_TRIANGLES && key.vertex_blend == 0;
    extras = extras && (made || vector_fits(key.normal_format, key.normal_offset)) &&
             vector_fits(key.binormal_format, key.binormal_offset) &&
             vector_fits(key.tangent_format, key.tangent_offset);
    const bool is_tri = key.primitive == SL_PRIMITIVE_TRIANGLES || key.primitive == SL_PRIMITIVE_TRIANGLE_STRIP;
    // Only a triangle mesh, never a frame mesh, has joints.
    extras = extras && (key.joints_offset == no_joints ||
                        (is_tri && key.vertex_blend == 0 &&
                         uint32_t{key.joints_offset} + vertex_format_size(SL_VERTEX_UINT8X4) <= key.stride));
    // A caster draws a combiner's triangles, lines or points opaquely into the maps, unlit, without a constant depth;
    // a blocker (Pass 0/Pass 2, double-sided, unbiased) or world caster (Pass 1, preserving its draw's culling, biased)
    // the same; a receiver is a combiner's mesh in the main target.
    const bool caster = key.target == shadow_target || key.target == blocker_target ||
                        key.target == world_caster_target || key.target == prepass_target;
    extras = extras && ((key.target != blocker_target && key.target != prepass_target) || key.cull == SL_CULL_NONE);
    extras = extras && (!caster || (key.shadows == 0 && key.combiner != 0 && shader != combiner_writes_depth &&
                                    (key.combiner & (combiner_pixel_lit | combiner_added_lights)) == 0 &&
                                    key.primitive != SL_PRIMITIVE_PARTICLES && key.blend == SL_BLEND_OPAQUE &&
                                    key.depth == 0 && key.writes == 0));
    // Weights blend joints; terms take the place of both, a retained triangle mesh's without made normals.
    extras = extras && key.weights <= key_terms && (key.weights != 1 || key.joints_offset != no_joints) &&
             (key.weights != key_terms ||
              (key.joints_offset == no_joints && is_tri && key.vertex_blend == 0 && key.normal_format != made_normal));
    // The coverage is an opaque cutout's, whose depth is tested after its alpha. A reflective surface's blend is
    // opaque's or by its alpha; the surface pass draws its surface opaquely, unlit, writing its own depth alone.
    const bool soft_particle = (key.shadows & key_soft_particle) != 0;
    const bool sky_key = !soft_particle && (key.shadows == key_sky_enhance || key.shadows == key_sky_enhance_hd);
    const uint32_t reflects = (soft_particle || sky_key) ? 0u : (key.shadows & key_reflects) >> key_reflects_shift;
    const bool surfaced = key.target == surface_target;
    const uint8_t effect_fx = soft_particle ? static_cast<uint8_t>(key.shadows & key_effect_fx_mask) : uint8_t{0};
    const bool effect_soft = soft_particle && (effect_fx == 0 || (key.shadows & key_effect_soft_depth) != 0);
    const bool effect_lights = soft_particle && (key.shadows & key_effect_lights) != 0;
    const bool effect_sub = soft_particle && (key.shadows & key_effect_subtractive) != 0;
    const uint8_t effect_shadows =
        soft_particle ? static_cast<uint8_t>((key.shadows & key_effect_shadow_mask) >> key_effect_shadow_shift)
                      : uint8_t{0};
    extras =
        extras &&
        (soft_particle
             ? ((key.shadows & ~(key_soft_particle | key_effect_fx_mask | key_effect_soft_depth | key_effect_lights |
                                 key_effect_subtractive | key_effect_shadow_mask)) == 0 &&
                (key.target == 0 || (key.target == effects_hdr_target && effect_fx != 0 && !effect_sub)) &&
                key.combiner != 0 && key.primitive != SL_PRIMITIVE_PARTICLES && shader != combiner_writes_depth &&
                (effect_fx != 0 || (!effect_lights && !effect_sub && effect_shadows == 0 &&
                                    (key.shadows & key_effect_soft_depth) == 0)) &&
                (!effect_soft || soft_particle_mode(key.blend, key.equation) != 0) &&
                (!effect_lights || (effect_fx != 0 && !effect_sub)) && effect_shadows <= 2 &&
                (effect_shadows == 0 || (effect_fx != 0 && !effect_sub)))
         : sky_key
             ? (key.target == 0 && key.combiner != 0 && key.primitive != SL_PRIMITIVE_PARTICLES &&
                shader != combiner_writes_depth && (key.combiner & (combiner_pixel_lit | combiner_added_lights)) == 0 &&
                key.normal_format != made_normal)
             : ((key.shadows & ~(key_shadow_levels | key_coverage | key_reflects)) == 0 &&
                (key.shadows & key_shadow_levels) <= shadow_rays &&
                (key.shadows == 0 ||
                 ((key.target == 0 || surfaced) && key.combiner != 0 && key.primitive != SL_PRIMITIVE_PARTICLES)) &&
                (!(key.shadows & key_coverage) || (key.blend == SL_BLEND_OPAQUE && shader != combiner_early_depth)) &&
                (surfaced ? (reflects & 3u) == reflects_surface && (key.shadows & ~key_reflects) == 0
                          : (reflects & 3u) <= reflects_blended) &&
                ((reflects & 3u) != 0 || reflects == 0) && (reflects == 0 || shader != combiner_writes_depth)));
    extras =
        extras && (!surfaced || (specialized && key.blend == SL_BLEND_OPAQUE && key.depth == 0 && key.writes == 0 &&
                                 (key.combiner & (combiner_pixel_lit | combiner_added_lights)) == 0));
    // The mirror draws a specialized combiner mesh, unshadowed, by the vertices' clip in the view, without the edges'
    // moves, the added lights or its own depth.
    const bool mirror = key.target == mirror_target;
    // A combiner's frame mesh that blends its colors reads the previous color 0 where color 1 would be, and one that
    // blends its texture coordinates too their previous 0 where 1 would be.
    extras = extras && (key.vertex_blend < 2 || (key.combiner != 0 && blends_colors(key))) &&
             (key.vertex_blend != 3 || blends_uvs(key));
    extras = extras && (!mirror || (key.shadows == 0 && key.combiner != 0 && specialized &&
                                    shader != combiner_writes_depth && key.primitive != SL_PRIMITIVE_PARTICLES &&
                                    (key.combiner & (combiner_added_lights | combiner_edges)) == 0));
    return key.primitive <= SL_PRIMITIVE_TRIANGLE_STRIP &&
           (key.primitive != SL_PRIMITIVE_PARTICLES || key.vertex_blend == 1) && key.blend <= SL_BLEND_CUSTOM &&
           equation && (key.writes & ~(SL_MATERIAL_NO_COLOR_WRITE | SL_MATERIAL_NO_ALPHA_WRITE)) == 0 &&
           (key.target == 0 || caster || mirror || surfaced || key.target == effects_hdr_target ||
            layer_format(key.target)) &&
           key.vertex_blend <= 3 && key.cull <= SL_CULL_NONE && (is_tri || key.cull == SL_CULL_NONE) &&
           (key.depth & ~(SL_MATERIAL_NO_DEPTH_TEST | SL_MATERIAL_NO_DEPTH_WRITE | depth_compare_bits)) == 0 &&
           key.depth >> depth_compare_shift <= SL_DEPTH_NEVER && key.stride <= max_stride &&
           fits(key.position_format, key.position_offset) && color_fits(key.color_format, key.color_offset) &&
           uv_fits(key.uv_format, key.uv_offset) && extras;
}

uint32_t hash_bytes(const void* data, size_t size) { return static_cast<uint32_t>(sl_hash_xxh3(data, size, 0)); }

uint32_t hash_key(const PipelineKey& key) {
    uint64_t words[sizeof(PipelineKey) / sizeof(uint64_t)];
    std::memcpy(words, &key, sizeof words);
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (uint64_t w : words)
        h = (h ^ w) * 0xbf58476d1ce4e5b9ull;
    h ^= h >> 30;
    h *= 0x94d049bb133111ebull;
    return static_cast<uint32_t>(h ^ (h >> 32));
}

// A slot of the pipeline table. The game thread alone inserts: it claims a slot by writing its key, makes the
// pipeline, then sets used with release. The other threads read key and pipeline only after loading used with
// acquire. Slots are never removed, and every slot claimed during a submit is used before the submit hands its
// frame over, so a key the reader looks for has only used slots before it in its probe sequence. A change of the
// main target's samples makes a used slot's pipeline again in place, alone under the sink's ChangeLock.
//
// A specialized key's slot (PipelineKey::specialization) is used from its claim, with no pipeline: a job of the
// sink's special_jobs_ lowers its record to native shaders and makes it, under the ChangeLock shared, and stores
// it. A reader that finds none draws with the key's general pipeline. `pending` is set from the claim, or from a
// change of samples that released the pipeline, until the pipeline is stored: one job a slot at a time. The
// pipeline is borrowed from the sink's native pipeline table, which slots with the same state and modules share.
struct PipelineSlot {
    PipelineKey key;
    // Null when creating it failed, its draws skipped; for a specialized key also while it is not made.
    std::atomic<gpu::GraphicsPipeline*> pipeline{nullptr};
    bool claimed = false; // the inserting thread's alone
    bool counted = false; // a specialized slot's, its job's alone: it is in the sink's count of those made
    bool listed = false;  // a specialized slot's, set at init alone: the pipeline list named it
    bool drawn = false;   // the inserting thread's alone: a draw of this run claimed it, so a list write puts it first
    // A specialized slot's: 1 + its entry in the native pipeline table, 0 for none; written by the job that
    // fills the slot, under the table's lock, and by a change of samples.
    uint32_t native = 0;
    std::atomic<bool> pending{false};
    std::atomic<bool> failed{false}; // a specialized slot's: its job's last try made nothing
    std::atomic<bool> used{false};
};

// The lock a change of the main target's samples holds alone, and that the threads which make pipelines or keep
// their pointers hold shared: a reader-writer lock whose writer is not held back by readers that keep coming. One
// that comes while a change waits, waits behind it at the gate, so the change waits only for those already in.
// A thread holds it shared once at a time.
class ChangeLock {
  public:
    void lock_shared() {
        const std::lock_guard<std::mutex> gate(gate_);
        lock_.lock_shared();
    }
    void unlock_shared() { lock_.unlock_shared(); }
    void lock() {
        gate_.lock();
        lock_.lock();
    }
    void unlock() {
        lock_.unlock();
        gate_.unlock();
    }

  private:
    std::mutex gate_;
    std::shared_mutex lock_;
};

// A slot of the sampler table, which works as the pipeline table does; a sampler is made as its slot is claimed.
struct SamplerSlot {
    SamplerKey key;
    gpu::Sampler* sampler = nullptr; // null when creating it failed: its draws are skipped
    bool claimed = false;
    std::atomic<bool> used{false};
};

// A table of slots, allocated once at init. Slots hold atomics, so they never move.
template <class T>
class SlotArray {
  public:
    SlotArray() = default;
    ~SlotArray() {
        for (uint32_t i = 0; i < count_; ++i)
            data_[i].~T();
        mem_free_array(data_, count_);
    }
    SlotArray(const SlotArray&) = delete;
    SlotArray& operator=(const SlotArray&) = delete;

    // Makes `count` slots; false when out of memory. Once.
    [[nodiscard]] bool allocate(uint32_t count) {
        SL_ASSERT(!data_);
        data_ = mem_alloc_array<T>(count);
        if (!data_)
            return false;
        for (uint32_t i = 0; i < count; ++i)
            ::new (static_cast<void*>(data_ + i)) T();
        count_ = count;
        return true;
    }
    T& operator[](uint32_t i) {
        SL_ASSERT(i < count_);
        return data_[i];
    }
    const T& operator[](uint32_t i) const {
        SL_ASSERT(i < count_);
        return data_[i];
    }
    T* begin() { return data_; }
    T* end() { return data_ + count_; }
    const T* begin() const { return data_; }
    const T* end() const { return data_ + count_; }

  private:
    T* data_ = nullptr;
    uint32_t count_ = 0;
};

// A mesh as the device holds it. vertices is null when the mesh cannot be drawn.
struct SharedBuffer;

struct MeshMirror {
    uint32_t id = 0; // its handle; 0: none
    gpu::Buffer* vertices = nullptr;
    gpu::Buffer* indices = nullptr;
    uint32_t vertex_offset = 0; // bytes into vertices; a frame mesh's place in its slot's buffer
    uint32_t index_offset = 0;
    // A retained mesh's first vertex and first index in the buffers it shares, which it draws from; 0 for a frame
    // mesh, which is bound at its offsets.
    uint32_t base_vertex = 0;
    uint32_t first_index = 0;
    gpu::IndexSize index_size = gpu::IndexSize::u16;
    uint32_t elements = 0; // Mesh::element_count()
    PipelineKey layout;    // the mesh's fields of its pipelines' key, the texture coordinates' among them
    // A retained mesh's made normals (sl_render_set_lighting's SL_LIGHTING_MADE_NORMALS): its vertex buffer's
    // companion, three floats a vertex from 0, so the base vertex finds them too; null when it has none.
    gpu::Buffer* normals = nullptr;
    // A retained mesh's weights (PipelineKey::weights), four floats a vertex from its first entry, first_weight, in
    // a storage buffer of weights shared with other meshes; null when it has none.
    gpu::Buffer* weights = nullptr;
    uint32_t first_weight = 0;
    // Bytes into normals of its first vertex's made normal: a morphed draw's mirror, whose vertices start at 0 of their
    // own buffer, finds its mesh's made normals at the mesh's base vertex; 0 for any other.
    uint32_t normals_offset = 0;
    // A retained mesh's morph targets (sl_mesh_desc.morph_target_count), where the sink morphs: a storage buffer of
    // its vertices as given, or with terms its weights buffer's rows (mesh_terms), then each target's position
    // deltas, then each target's normal deltas when it has them, as morph.comp reads them. Null when it has none, or
    // they could not be copied and it draws as given.
    gpu::Buffer* morph = nullptr;
    uint32_t morph_targets = 0;
    uint32_t morph_flags = 0;  // SL_MESH_MORPH_*
    uint32_t vertex_count = 0; // a mesh with morph targets'
    uint32_t term_count = 0;   // a mesh with morph targets and terms'
    bool morph_normals = false;
    bool alpha_solid = false; // every vertex's color 0 alpha is 255 (or color 0 has no alpha)
    // Game thread: a retained mesh's shared buffers and its ranges' sizes in bytes, given back when it is destroyed.
    SharedBuffer* vertex_block = nullptr;
    SharedBuffer* index_block = nullptr;
    SharedBuffer* weights_block = nullptr;
    uint32_t vertex_bytes = 0, index_bytes = 0, weights_bytes = 0;
};

// What a pool's shared buffers hold.
enum class PoolKind : uint8_t {
    vertices, // of one stride
    indices,  // of one size
    weights,  // meshes' weights (MeshMirror::weights), a storage buffer
};
constexpr uint32_t weight_bytes = 4 * sizeof(float); // one vertex's weights in a weights buffer

// A device buffer retained meshes share, at ranges of their own. Never moved or made again while a mesh is in it: the
// presenter binds it while the game thread creates meshes. Game thread.
struct SharedBuffer {
    gpu::Buffer* buffer = nullptr;
    // A vertex buffer's made normals, three floats for each vertex it has room for, made with the first mesh given
    // them and kept as long as the buffer; null until then.
    gpu::Buffer* normals = nullptr;
    BufferRanges ranges;
    uint32_t meshes = 0;

    explicit SharedBuffer(uint32_t capacity) : ranges(capacity) {}
};

// The shared buffers of one vertex stride, of one index size, or of weights, oldest first. Game thread.
struct SharedPool {
    PoolKind kind = PoolKind::vertices;
    uint32_t key = 0; // the stride, or the index size in bytes; 0 for weights
    Vector<SharedBuffer*> buffers;
};

// How mesh_textured.frag maps a texture's channels to its sample.
enum Swizzle : uint32_t { swizzle_rgba, swizzle_rrrr, swizzle_rrrg };

// A texture as the device holds it. texture is null when it cannot be sampled: its draws are drawn untextured.
struct TextureMirror {
    uint32_t id = 0;
    gpu::Texture* texture = nullptr;
    uint32_t swizzle = swizzle_rgba;
    uint32_t size = 0; // the width in 16 bits and the height in 16 from bit 16
    bool copy_target = false;
    uint8_t scale = 1; // a copy target's render scale when it was made
    // Game thread, for made levels (GpuSink::stage_levels): its format on the device; whether it can have them, of
    // one level with levels_format a format the device draws into; the pack generation its entry gave no
    // replacement at (texture_kept), 0 for none; and the levels serial it was queued or given levels at, 0 for
    // neither.
    gpu::Format format = gpu::Format::invalid;
    bool levels_fit = false;
    uint32_t kept_generation = 0;
    uint64_t levels_serial = 0;
    // Game thread, for the reflections' hits (GpuSink::queue_hit_copy): its levels, and its layer of small copies,
    // hit_none for none.
    uint8_t mips = 1;
    uint32_t hit_layer = hit_none;
    CutoutMaskKind alpha_kind = CutoutMaskKind::unknown;
    // Stage 3 load-time effect texture stats and level-0 source bytes (kept until first effect bind dequantizes).
    EffectTextureStats effect_stats{};
    mutable uint32_t effect_stats_packed = 0; // atomic_ref published on load / dequant, read by prepare_view
    mutable uint32_t pack_effect_stats_packed =
        0;                          // atomic_ref published by texture_replaced(), read when set.replaced is set
    mutable uint32_t pack_size = 0; // atomic_ref replacement physical width | (height << 16)
    sl_texture_format orig_format = SL_TEXTURE_RGBA8;
    Vector<uint8_t> effect_level0;
    bool effect_tried = false;
};

uint32_t pack_effect_texture_stats(const EffectTextureStats& stats) {
    return uint32_t{stats.mean_sat} | (uint32_t{stats.peak_luma} << 8u) | (uint32_t{stats.dark_alpha} << 16u) |
           (stats.crisp ? (1u << 24u) : 0u) | (stats.computed ? (1u << 25u) : 0u);
}

// The format a texture's made levels are held in: its own, or RGBA8 for a block-compressed one, which no device
// draws into.
gpu::Format levels_format(gpu::Format format) {
    return gpu::format_info(format).block_size != 1 ? gpu::Format::rgba8_unorm : format;
}

// What stands in for the game thread's texture (GpuSink::device_texture): a copy target made again after a change of
// render scale, or a texture pack's replacement once its upload is submitted; and its made levels once their
// command buffer is submitted. Under draw_mutex_.
struct ScaledCopy {
    uint32_t id = 0; // the texture's handle; 0: none
    gpu::Texture* texture = nullptr;
    uint32_t scale = 0;
    gpu::Texture* levels = nullptr;
    gpu::Texture* effect_dequant = nullptr;
    gpu::Texture* feedback = nullptr;
    uint64_t feedback_serial = ~uint64_t{0};
    bool feedback_reading = false;
};

struct MaterialMirror {
    uint32_t id = 0;
    uint8_t blend = 0, cull = 0, depth = 0;
    sl_blend_equation equation = {};
    uint8_t writes = 0;          // SL_MATERIAL_NO_COLOR_WRITE and SL_MATERIAL_NO_ALPHA_WRITE
    bool combiner = false;       // drawn by a combiner shader
    uint8_t combiner_shader = 0; // its CombinerShader
    bool constant_alpha = false; // the combiner's sl_combiner_desc::constant_alpha
    float alpha_cutoff = 0.0f;
    float depth_offset = 0.0f; // folded into each clip matrix its draws use (offset_depth())
    // A combiner's stages and swap tables as mesh_combiner.frag reads them (CombinerUniforms).
    uint32_t stage_count = 0;
    uint32_t swap = 0;
    uint32_t alpha_test = 0;    // CombinerUniforms::alpha_test
    uint32_t fog = 0;           // CombinerUniforms::fog
    uint32_t depth_texture = 0; // CombinerUniforms::depth_texture
    uint32_t indirect_count = 0;
    uint32_t indirects[SL_COMBINER_MAX_INDIRECTS] = {}; // CombinerUniforms::indirects
    uint32_t stages[SL_COMBINER_MAX_STAGES][4] = {};
    uint32_t texgen_count = 0;
    uint32_t texgens[SL_COMBINER_MAX_TEXGENS] = {};        // GenerateUniforms::texgens
    uint32_t projected = 0;                                // bit n: generator n divides by q
    uint32_t channel_count = 0;                            // sl_combiner_desc::channel_count
    uint32_t channels[SL_COMBINER_LIGHTING_CHANNELS] = {}; // LightUniforms::channels
    bool lights = false;     // its draws push LightUniforms: it lights, or has an emboss generator
    bool lit = false;        // a channel's color or alpha sums lights (lights_channels())
    uint8_t light_slots = 0; // light slots in LightUniforms::lights referenced by channels or emboss (0..8)
    // A combiner's Specialization, as PipelineKey::specialization has it; 0: none, its draws keep the general shader.
    uint16_t specialization = 0;
    // With a specialization: an opaque cutout, whose alpha test or cutoff is a threshold its alpha crosses
    // (smooths_cutouts()) and whose depth is tested after it. Its draws take own_coverage.
    bool cutout = false;
    // An opaque material that keeps fragments by an alpha test or cutoff: how rays find its alpha at a hit
    // (render/ray_cutouts.hpp). Not followed for any other.
    CutoutRecipe rays;
    // What a reflected ray sees of its draws (render/hit_records.hpp).
    HitRecipe hits;
};

// CombinerUniforms::inputs for a draw: what a mesh layout has, and what a material's generators and channels make
// of it. A specialized pipeline bakes it from its key, which has the mesh's sets as the layout does.
uint32_t combiner_inputs(const PipelineKey& layout, uint32_t texgen_count, uint32_t projected, uint32_t channel_count) {
    const bool generated = (texgen_count || channel_count) && layout.primitive != SL_PRIMITIVE_PARTICLES;
    uint32_t inputs = (layout.color_format != no_color ? 1u : 0u) | (layout.color1_format != no_color ? 2u : 0u);
    // Lit, color 0 is channel 0's, and color 1 channel 1's or zero.
    if (generated && channel_count)
        inputs = channel_count == 2 ? 3u : 1u;
    if (generated && texgen_count) {
        // Each generator's coordinates, and whether they divide by q.
        inputs |= ((1u << texgen_count) - 1u) << 2 | projected << 10;
    } else {
        inputs |= layout.uv_format != no_uv ? 4u : 0u;
        for (uint32_t n = 0; n < extra_uvs; ++n)
            if (layout.uv_formats[n] != no_uv)
                inputs |= 8u << n;
    }
    return inputs;
}

// The present's records: 16-byte rows that the mesh and particle shaders read as a storage buffer, each block laid out
// as the shaders read it.
struct Row {
    uint32_t words[4];
};
static_assert(sizeof(Row) == 16);
// A table entry: an instance's record row and its fragment block's row, read as an instance-rate vertex attribute.
struct TableEntry {
    uint32_t record;
    uint32_t fragment;
};
static_assert(sizeof(TableEntry) == 8);
// A record: its first row, the generate block's row, the light block's, where a skinned draw's transforms' handles
// start in its slot's GpuSink::SkinRefs, and its view's row; its clip from model, rows as Mat44 holds them; with
// motion vectors the last present's; then, lit or embossed, its six eye rows (LightUniforms), or a particle draw's
// four axes rows.
constexpr uint32_t clip_rows = 4, eye_rows = 6, axes_rows = 4;
// The records buffer's least and greatest sizes: Vulkan's least maxStorageBufferRange.
constexpr uint32_t least_records = 512u << 10, most_records = 128u << 20;
// The added lights' buffer's least bytes, which hold the empty headers of 16380 views.
constexpr uint32_t light_buffer_least = 64u << 10;
// A two-pass batch's instances a call, as one push of transforms held before records: each call's first pass then its
// second keeps the depth each instance's second pass sees.
constexpr uint32_t max_instances = 64, max_motion_instances = 31, max_skin_instances = 51,
                   max_skin_motion_instances = 28, max_lit_instances = 32;
// Records row 0 (mesh.hlsli, MESH_BLEND, and particles.hlsli): the present's alpha, and the alpha that stands for
// what the last present showed.
struct BlendUniforms {
    float alpha = 1.0f;
    float shown_alpha = 1.0f;
    float unused[2] = {};
};

// A combiner draw's generate block (mesh.hlsli): the material's coordinate generators and the draw's matrices for
// them. Written through the last generator's rows.
struct GenerateUniforms {
    uint32_t texgen_count;
    // Bit n: the mesh has texture coordinates n; bits 8 and 9: colors 0 and 1; bits 10 to 12: the normal, the
    // binormal and the tangent.
    uint32_t inputs;
    uint32_t channel_count; // sl_combiner_desc::channel_count: 0, unlit
    uint32_t lights;        // 1: the record has a light block and eye rows (MaterialMirror::lights)
    // Each generator's type in 2 bits, its source in 4 from bit 2, projected, abc1 and normalize at bits 6 to 8, and
    // an emboss generator's light in 3 from bit 9.
    uint32_t texgens[SL_COMBINER_MAX_TEXGENS];
    float rows[SL_COMBINER_MAX_TEXGENS][6][4]; // each texture matrix's three rows, then its post matrix's
};
static_assert(sizeof(GenerateUniforms) == 816 && offsetof(GenerateUniforms, rows) == 3 * sizeof(Row) &&
              sizeof(GenerateUniforms::rows[0]) == 6 * sizeof(Row));

// A lit or embossed combiner draw's light block (mesh.hlsli), in view space. Its instances' eye rows are in their
// records: the view from model, its rows, then the rows that take normals to view space, the view's rotation times
// the normal matrix (sl_xform_set_normal), or times its own; both the view from world for a mesh with joints, whose
// normals reach world space by their joints' normal matrices.
struct LightUniforms {
    // COLOR0, COLOR1, ALPHA0 and ALPHA1: lit at bit 0, the material's and the ambient's sl_channel_source at bits 1
    // and 2, sl_diffuse in 2 bits from bit 3, sl_attenuation in 2 from bit 5, and the lights in 8 from bit 8, less
    // those the draw does not have.
    uint32_t channels[SL_COMBINER_LIGHTING_CHANNELS];
    uint32_t colors[4]; // ambient 0 and 1, then material 0 and 1, RGBA8 from the low byte
    // Each light's position, w 1, or 0 when the draw does not have it; its direction; its color, 0 to 255; its
    // angle and its distance coefficients.
    float lights[SL_COMBINER_MAX_LIGHTS][5][4];
};
static_assert(sizeof(LightUniforms) == 42 * sizeof(Row));

// The blend between ticks on the GPU (shaders/blend.comp.hlsl). A pair's first present records a template of the rows
// no alpha changes and the operations that write the others; each present then pushes its own rows and one dispatch
// writes the records, in place, and the transforms at its alpha. An operation, 48 bytes: kind | flags << 8, its first
// row in the records, a transform index or blend_none (a copy's first row in the present's rows), a view index (a
// copy's row count); the depth offset and the place's a, b and s; the place's r.
struct BlendOp {
    uint32_t a[4];
    uint32_t b[4];
    uint32_t c[4];
};
static_assert(sizeof(BlendOp) == 48);
constexpr uint32_t blend_none = UINT32_MAX;
enum : uint32_t { op_copy, op_record, op_generate, op_light, op_axes, op_kinds };
enum : uint32_t { op_motion = 1, op_lighting = 2, op_skinned = 4, op_columns = 8, op_rows = 16 };
enum : uint32_t { blend_previous = 1, blend_history = 2, blend_same_pair = 4 };
// A transform's input row 0: how its world matrix blends in bits 0 and 1, its normal matrix in bits 2 and 3, and bit 16
// for a rotation blended by nlerp.
enum : uint32_t { kind_const, kind_lerp, kind_trs, kind_relative };
enum : uint32_t { normal_out, normal_cur, normal_lerp };
constexpr uint32_t nlerp_bit = 16;
// Rows a transform's inputs take, and a view's in the present's rows.
constexpr uint32_t input_rows = 19, view_rows = 19;
constexpr uint32_t blend_group = 64; // threads a group
constexpr uint32_t copy_chunk = 8;   // rows a copy operation moves at most
// blend_pass.hlsli's uniforms.
struct BlendPush {
    float alpha;
    uint32_t op_count;
    uint32_t transform_count;
    uint32_t flags; // blend_previous, blend_history, blend_same_pair
};
static_assert(sizeof(BlendPush) == 16);
// The present's rows blend.comp takes as uniforms, in blocks of uniform_block_rows (SDL_GPU binds 4 KiB of a uniform
// block); more go to storage, for blend_rows.comp.
constexpr uint32_t uniform_block_rows = 256, uniform_blocks = 3;
// A block of a blended draw the present's rows hold, rebuilt from its blended values at each present: its fragment
// block, plain or combiner, or its light block's colors.
enum : uint8_t { job_plain, job_combiner, job_colors };
struct BlendJob {
    uint8_t kind;
    bool constant;     // a combiner block's pass writes the constant alpha
    bool ranged;       // its fog range center is mapped
    uint32_t draw;     // the draw whose values it takes
    uint32_t uniforms; // its PreparedDraws entry
    uint32_t view;
    uint32_t dither; // CombinerUniforms::fog's bits 24 and 25
    uint32_t row;    // its first row in the present's rows, after the views'
};
constexpr uint32_t job_rows(uint8_t kind) { return kind == job_plain ? 2u : kind == job_combiner ? 44u : 1u; }

// A motion target's value: half floats to floats.
float from_half(uint16_t h) {
    const int exponent = (h >> 10) & 31;
    const float mantissa = static_cast<float>(h & 0x3FFu);
    const float magnitude = exponent == 0    ? std::ldexp(mantissa, -24)
                            : exponent == 31 ? (mantissa != 0.0f ? NAN : INFINITY)
                                             : std::ldexp(mantissa + 1024.0f, exponent - 25);
    return h & 0x8000u ? -magnitude : magnitude;
}

// mesh.frag's and mesh_textured.frag's uniform buffer; mesh.frag skips lod_bias and swizzle.
struct DrawUniforms {
    float color[4];
    float alpha_cutoff;
    float lod_bias;
    uint32_t swizzle;
    uint32_t samples; // the target's samples a pixel, which the alpha cutoff covers in proportion
};
static_assert(sizeof(DrawUniforms) == 2 * sizeof(Row));

// copy.frag's uniform buffer, laid out as the shader declares it.
struct CopyUniforms {
    int32_t origin[2];
    uint32_t format;
    uint32_t flags;
    int32_t row_min, row_max;
    int32_t column_max;
    float gamma_rcp;
    uint32_t filter[3];
    uint32_t lowered; // nonzero: the drawn region is not the render scale's size
    float texel[2];
    float ratio[2];     // lowered: the drawn region's pixels a pixel of the render scale
    float clamp_min[2]; // lowered: the source rectangle's first covered pixel center
    float clamp_max[2]; // lowered: the source rectangle's last covered pixel center
};
static_assert(sizeof(CopyUniforms) == 80);

// mesh_combiner.frag's uniform buffer, laid out as the shader declares it.
struct CombinerUniforms {
    uint32_t stage_count;
    // Bit 0: the mesh has color 0; bit 1: color 1; bit 2 + n: texture coordinates n; bit 10 + n: coordinates n are
    // divided by their q.
    uint32_t inputs;
    uint32_t swap;     // swap table t's source for channel c in bits 8t + 2c
    uint32_t swizzles; // each texture's Swizzle in bits 2n; bit 16+n: repeats in both U and V with mips
    float alpha_cutoff;
    // The alpha test: the comparisons in 3 bits each from bit 0, the op in 2 from bit 6, the references in 8 each
    // from bit 8 and the enable at bit 24.
    uint32_t alpha_test;
    // The material's sl_fog in 4 bits, its range adjustment at bit 4, its sl_combiner_output from bit 8, its
    // sl_combiner_write in 2 bits from bit 13, and its constant alpha in 8 bits from bit 16, written in place of the
    // combiner's when the pass sets bit 12. Bits 24 and 25 are the view's: the parity of the target's column and row
    // its logical frame starts at, where the dither's pattern starts.
    uint32_t fog;
    uint32_t indirect_count;
    float lod_bias[SL_DRAW_MAX_TEXTURES];
    int32_t registers[4][4];
    int32_t konst[4][4];
    // The draw's fog: b's magnitude in 24 bits and its shift in 5 from bit 24, the color's red, green and blue in 8
    // bits each from bit 0, the range adjustment's center in the target's pixels and 1 over half the viewport's
    // width, and its table.
    float fog_a, fog_c;
    uint32_t fog_b, fog_color;
    float fog_range_center, fog_range_scale;
    // The material's sl_combiner_depth_texture in 2 bits and its sl_combiner_depth_format in 2 from bit 2, and the
    // draw's depth bias in 24 bits.
    uint32_t depth_texture, depth_bias;
    float fog_range_k[10];
    // A reflective draw's strength (DrawClass::strength) and shine, its Fresnel reflectance off the mirror's plane and
    // the roughness it reflects at (reflect_shine()), where it takes the mirror (reflect_blend()); 0 in any other's.
    float reflect_strength;
    uint32_t reflect_shine;
    // Each indirect lookup: its texture in 3 bits, its coordinates in 3 from bit 4 and its scales in 4 each from
    // bits 8 and 12.
    uint32_t indirects[SL_COMBINER_MAX_INDIRECTS];
    // Row r of indirect matrix m in ind_matrix[2m + r]: its entries, then the right shift its scale gives.
    int32_t ind_matrix[6][4];
    // The texels each set of coordinates spans and each texture's size, s or width in 16 bits and t or height in 16
    // from bit 16.
    uint32_t coord_size[8];
    uint32_t texture_size[SL_DRAW_MAX_TEXTURES];
    // The color unit, the alpha unit, the rest of the stage, then its indirect lookup's use.
    uint32_t stages[SL_COMBINER_MAX_STAGES][4];
};
static_assert(sizeof(CombinerUniforms) == 704);
// The rows mesh_combiner.frag reads each part from.
static_assert(offsetof(CombinerUniforms, lod_bias) == 2 * sizeof(Row) &&
              offsetof(CombinerUniforms, registers) == 4 * sizeof(Row) &&
              offsetof(CombinerUniforms, konst) == 8 * sizeof(Row) &&
              offsetof(CombinerUniforms, fog_a) == 12 * sizeof(Row) &&
              offsetof(CombinerUniforms, fog_range_center) == 13 * sizeof(Row) &&
              offsetof(CombinerUniforms, fog_range_k) == 14 * sizeof(Row) &&
              offsetof(CombinerUniforms, reflect_strength) == reflect_strength_word * 4 &&
              offsetof(CombinerUniforms, reflect_shine) == reflect_shine_word * 4 &&
              offsetof(CombinerUniforms, indirects) == 17 * sizeof(Row) &&
              offsetof(CombinerUniforms, ind_matrix) == 18 * sizeof(Row) &&
              offsetof(CombinerUniforms, coord_size) == 24 * sizeof(Row) &&
              offsetof(CombinerUniforms, texture_size) == 26 * sizeof(Row) &&
              offsetof(CombinerUniforms, stages) == 28 * sizeof(Row) && sizeof(CombinerUniforms) == 44 * sizeof(Row));

// A draw's texture bindings before present resolves them (GpuSink::device_texture()): each slot's texture, null for
// the white texture, and sampler. A combiner draw binds every slot, another its first.
struct SamplerSet {
    const TextureMirror* textures[SL_DRAW_MAX_TEXTURES] = {};
    gpu::Sampler* samplers[SL_DRAW_MAX_TEXTURES] = {};
    gpu::Sampler* copy_linear[SL_DRAW_MAX_TEXTURES] = {};
    uint32_t count = 0;
    uint32_t replaced = 0;       // bit n: slot n binds its texture's pack replacement, which its swizzle was chosen for
    uint32_t levels = 0;         // bit n: slot n binds its texture's made levels, where they are in place
    uint32_t effect_dequant = 0; // bit n: slot n binds its rgba16_float dequantized copy (swizzle RGBA)
    bool operator==(const SamplerSet&) const = default;
};
static_assert(SL_DRAW_MAX_TEXTURES <= 32);

// Whether a draw of the mesh with the material runs the material's coordinate generators or lighting channels:
// particles take neither.
bool generates(const MeshMirror& mesh, const MaterialMirror& material) {
    return material.combiner && (material.texgen_count || material.channel_count) &&
           mesh.layout.primitive != SL_PRIMITIVE_PARTICLES;
}

// Four RGBA8 bytes as one word, red in the low byte.
uint32_t pack_rgba8(const uint8_t (&c)[4]) {
    return uint32_t{c[0]} | uint32_t{c[1]} << 8 | uint32_t{c[2]} << 16 | uint32_t{c[3]} << 24;
}

// Whether two uniform blocks, which have no padding, or two sampler sets are the same.
template <class T>
bool same_block(const T& a, const T& b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
}
bool same_block(const SamplerSet& a, const SamplerSet& b) { return a == b; }

// A batch of a view as GpuSink::prepare_view() worked it out: what it binds, pushes and draws.
struct PreparedBatch {
    gpu::GraphicsPipeline* pipelines[2] = {}; // its passes'; the first null when the batch is skipped
    const MeshMirror* mesh = nullptr;
    const MaterialMirror* generates = nullptr; // a combiner draw's material, when it generates coordinates or lights
    uint32_t uniforms = 0; // its fragment uniforms, in PreparedDraws::combiner for a combiner draw, else plain
    uint32_t samplers = 0; // its PreparedDraws::sampler_sets entry, when has_samplers
    uint32_t first = 0, elements = 0;
    float depth_offset = 0.0f; // its material's
    uint8_t pass_count = 0;
    bool combiner = false;
    bool constant = false;      // its first pass writes the constant alpha (DrawPass)
    bool has_samplers = false;  // it binds textures
    bool ranged = false;        // its fog range center is still in logical columns, mapped as the view is drawn
    bool specialized = false;   // its pipelines are its material's specialized ones
    bool unspecialized = false; // a combiner material's, drawn by the general shader with specialized shaders on
    bool made_normals = false;  // its specialized pipelines read the mesh's made normals from vertex buffer 1
    // Shadows: it casts, its pass drawn into the maps by caster once that is made; it receives, its specialized
    // pipeline reading the maps at texture slot 8. A caster casts under the sky's stand-in too when its draws are
    // characters', as the frame classes its first (draw_shadows).
    bool casts = false;
    bool sky_casts = false;
    bool receives = false;
    bool shadow_textured = false; // caster/blocker has alpha test or cutoff and reads material texture slots 0..7
    gpu::GraphicsPipeline* caster = nullptr;
    // It is drawn into the blocker map (GpuSink::blocks) by prepass (Pass 0, depth-only) and blocker (Pass 2).
    bool blocks = false;
    gpu::GraphicsPipeline* prepass = nullptr;
    gpu::GraphicsPipeline* blocker = nullptr;
    // Reflections: it is drawn in the mirror (mirrors) by its first pass's mirrored pipeline once that is made, which
    // reads the mesh's made normals from vertex buffer 1 with mirror_normals; and its first pass's pipeline is its
    // reflects one, of this reflect mode (reflect_mode()), or 0 for none, drawn in the surface pass by surface
    // (surface_key()), null until that is made. A glossy wall does both; a reflective draw on a plane is never drawn in
    // the mirror.
    gpu::GraphicsPipeline* mirrored = nullptr;
    gpu::GraphicsPipeline* surface = nullptr;
    bool mirrors = false;
    bool probe = false;
    bool sky = false;
    bool mirror_normals = false;
    uint8_t reflects = 0;
    // Its draws are the HUD's, as the frame classes its first (SL_DRAW_CLASS_HUD): on the main target, drawn at the
    // effect point when their view is before it (effects.hpp, hud_at_point).
    bool hud = false;
    // Its draws are unseen (sl_frame_unseen): left out of the main pass, the mirror and the surface pass, and drawn
    // where they cast or block.
    bool unseen = false;
    // Eligible for the main pass's opaque depth prepass: opaque, single-pass, LEQUAL or LESS depth test+write, no
    // discard or depth texture, non-particle triangles. zprepass_pipe is the SL_DEPTH_LEQUAL variant for LESS draws.
    gpu::GraphicsPipeline* zprepass_pipe = nullptr;
    bool opaque_depth = false;
    bool soft_particle = false;
    bool effect_probe = false;
    bool effects_hdr = false;
    bool blended = false;
    uint8_t cull = SL_CULL_NONE;
};

// Views' batches, each view's in order, with the uniforms and bindings they use. Consecutive batches that push or
// bind the same share one entry, so the presenter skips a push or bind when the entry has not changed.
struct PreparedDraws {
    uint64_t serial = 0;         // the frame the main target's views are prepared for; 0: none
    Vector<uint32_t> view_batch; // per view: its first batch, for a view of the main target
    Vector<PreparedBatch> batches;
    Vector<DrawUniforms> plain;
    Vector<CombinerUniforms> combiner;
    Vector<SamplerSet> sampler_sets;

    void clear() {
        serial = 0;
        batches.clear();
        plain.clear();
        combiner.clear();
        sampler_sets.clear();
    }
};

// A combiner unit in one word: a, b, c and d in 4 bits each from bit 0, the op in 4 from bit 16, the bias and the
// scale in 2 each from bit 20, the clamp at bit 24 and the destination in 2 from bit 25.
uint32_t pack_unit(const sl_combiner_unit& u) {
    return uint32_t{u.a} | uint32_t{u.b} << 4 | uint32_t{u.c} << 8 | uint32_t{u.d} << 12 | uint32_t{u.op} << 16 |
           uint32_t{u.bias} << 20 | uint32_t{u.scale} << 22 | uint32_t{u.clamp} << 24 | uint32_t{u.dest} << 25;
}

// The rest of a stage: the texture in 8 bits, the coordinates in 4 from bit 8, the channel in 4 from bit 12, the
// konst selections in 5 each from bits 16 and 21, and the swap tables in 2 each from bits 26 and 28.
uint32_t pack_stage(const sl_combiner_stage& s) {
    return uint32_t{s.texture} | uint32_t{s.texcoord} << 8 | uint32_t{s.channel} << 12 | uint32_t{s.konst_color} << 16 |
           uint32_t{s.konst_alpha} << 21 | uint32_t{s.ras_swap} << 26 | uint32_t{s.tex_swap} << 28;
}

// A stage's use of its indirect lookup: the lookup in 2 bits, the format in 2 from bit 2, the bias in 3 from bit 4,
// the bump alpha in 2 from bit 7, the matrix in 4 from bit 9, the wraps in 3 each from bits 13 and 16, and the add
// at bit 19.
uint32_t pack_indirect(const sl_combiner_stage_indirect& s) {
    return uint32_t{s.lookup} | uint32_t{s.format} << 2 | uint32_t{s.bias} << 4 | uint32_t{s.bump_alpha} << 7 |
           uint32_t{s.matrix} << 9 | uint32_t{s.wrap_s} << 13 | uint32_t{s.wrap_t} << 16 | uint32_t{s.add_prev} << 19;
}

// A combiner as mesh_combiner.frag reads it, into a mirror whose combiner fields are zero: material_created's, and
// valid_specialization()'s, so that a specialization read from a list is one a material could have made.
void pack_combiner(const sl_combiner_desc& c, MaterialMirror& m) {
    m.texgen_count = c.texgen_count;
    uint8_t light_slots = 0;
    for (uint32_t n = 0; n < c.texgen_count; ++n) {
        const sl_combiner_texgen& t = c.texgens[n];
        m.texgens[n] = uint32_t{t.type} | uint32_t{t.source} << 2 | uint32_t{t.projected} << 6 | uint32_t{t.abc1} << 7 |
                       uint32_t{t.normalize} << 8 | uint32_t{t.light} << 9;
        // An emboss generator divides as its source does.
        if (t.type == SL_TEXGEN_MATRIX ? t.projected != 0
                                       : t.type == SL_TEXGEN_EMBOSS && (m.projected >> t.source & 1u))
            m.projected |= 1u << n;
        if (t.type == SL_TEXGEN_EMBOSS) {
            m.lights = true;
            light_slots =
                std::max(light_slots, static_cast<uint8_t>(std::min<uint32_t>(t.light + 1u, SL_COMBINER_MAX_LIGHTS)));
        }
    }
    m.channel_count = c.channel_count;
    for (uint32_t i = 0; i < SL_COMBINER_LIGHTING_CHANNELS; ++i) {
        const sl_combiner_lighting& l = c.lighting[i];
        m.channels[i] = uint32_t{l.lit} | uint32_t{l.material_source} << 1 | uint32_t{l.ambient_source} << 2 |
                        uint32_t{l.diffuse} << 3 | uint32_t{l.attenuation} << 5 | uint32_t{l.lights} << 8;
    }
    m.lights = m.lights || c.channel_count;
    for (uint32_t j = 0; j < std::min(uint32_t{c.channel_count}, 2u); ++j) {
        m.lit = m.lit || c.lighting[j].lit || c.lighting[j + 2].lit;
        for (uint32_t part = 0; part < 2; ++part) {
            const sl_combiner_lighting& l = c.lighting[j + part * 2];
            if (l.lit && l.lights) {
                const auto top = static_cast<uint8_t>(32 - std::countl_zero(uint32_t{l.lights}));
                light_slots = std::max(light_slots, std::min<uint8_t>(top, SL_COMBINER_MAX_LIGHTS));
            }
        }
    }
    m.light_slots = light_slots;
    m.stage_count = c.stage_count;
    for (uint32_t i = 0; i < c.stage_count; ++i) {
        m.stages[i][0] = pack_unit(c.stages[i].color);
        m.stages[i][1] = pack_unit(c.stages[i].alpha);
        m.stages[i][2] = pack_stage(c.stages[i]);
        m.stages[i][3] = pack_indirect(c.stages[i].indirect);
    }
    m.indirect_count = c.indirect_count;
    for (uint32_t j = 0; j < c.indirect_count; ++j) {
        const sl_combiner_indirect& ind = c.indirects[j];
        m.indirects[j] = uint32_t{ind.texture} | uint32_t{ind.texcoord} << 4 | uint32_t{ind.scale_s} << 8 |
                         uint32_t{ind.scale_t} << 12;
    }
    for (uint32_t t = 0; t < 4; ++t)
        for (uint32_t ch = 0; ch < 4; ++ch)
            m.swap |= uint32_t{c.swap[t][ch]} << (8 * t + 2 * ch);
    if (c.alpha_test)
        m.alpha_test = uint32_t{c.alpha_comp[0]} | uint32_t{c.alpha_comp[1]} << 3 | uint32_t{c.alpha_op} << 6 |
                       uint32_t{c.alpha_ref[0]} << 8 | uint32_t{c.alpha_ref[1]} << 16 | 1u << 24;
    if (c.fog & 7u)
        m.fog = uint32_t{c.fog} | uint32_t{c.fog_range} << 4;
    m.fog |= uint32_t{c.output} << 8 | uint32_t{c.write} << 13;
    // Early depth keeps the depth the rasterizer gave; a depth texture otherwise writes its own.
    m.combiner_shader = c.early_depth     ? uint8_t{combiner_early_depth}
                        : c.depth_texture ? uint8_t{combiner_writes_depth}
                                          : uint8_t{combiner_plain};
    m.depth_texture = uint32_t{c.depth_texture} | uint32_t{c.depth_format} << 2;
    if (c.constant_alpha) {
        m.constant_alpha = true;
        m.fog |= uint32_t{c.constant_alpha_value} << 16;
    }
}

// What a combiner material fixes of its shader (Specialization), from its mirror.
Specialization specialization_of(const MaterialMirror& material) {
    Specialization special;
    uint32_t* const constants = special.constants;
    // A cutoff of 0 discards nothing, so its test is left out.
    constants[special_flags] = 1u | (material.alpha_cutoff > 0.0f ? 2u : 0u) | (material.constant_alpha ? 4u : 0u);
    constants[special_stage_count] = material.stage_count;
    constants[special_swap] = material.swap;
    constants[special_alpha_test] = material.alpha_test & special_alpha_test_bits;
    constants[special_fog] = material.fog & special_fog_bits;
    constants[special_indirect_count] = material.indirect_count;
    constants[special_depth_texture] = material.depth_texture;
    std::memcpy(constants + special_indirects, material.indirects, sizeof material.indirects);
    std::memcpy(constants + special_stages, material.stages, sizeof material.stages);
    special.texgen_count = material.texgen_count;
    special.projected = material.projected;
    special.channel_count = material.channel_count;
    std::memcpy(special.texgens, material.texgens, sizeof material.texgens);
    std::memcpy(special.channels, material.channels, sizeof material.channels);
    return special;
}

sl_combiner_unit unpack_unit(uint32_t w) {
    sl_combiner_unit u{};
    u.a = static_cast<uint8_t>(w & 15u);
    u.b = static_cast<uint8_t>(w >> 4 & 15u);
    u.c = static_cast<uint8_t>(w >> 8 & 15u);
    u.d = static_cast<uint8_t>(w >> 12 & 15u);
    u.op = static_cast<uint8_t>(w >> 16 & 15u);
    u.bias = static_cast<uint8_t>(w >> 20 & 3u);
    u.scale = static_cast<uint8_t>(w >> 22 & 3u);
    u.clamp = static_cast<uint8_t>(w >> 24 & 1u);
    u.dest = static_cast<uint8_t>(w >> 25 & 3u);
    return u;
}

// Whether a specialization read from a pipeline list is one a material could have made: its words read back into a
// combiner, its generators and channels too, which sl_material_create would take and which packs to the same words. So
// a value out of range, a bit no field has, a word past its count and an inputs word not 0 are refused; their constants
// would draw with values the shaders were never proved on.
bool valid_specialization(const Specialization& special) {
    const uint32_t* const k = special.constants;
    const uint32_t flags = k[special_flags];
    if (k[special_stage_count] > SL_COMBINER_MAX_STAGES || k[special_indirect_count] > SL_COMBINER_MAX_INDIRECTS ||
        special.texgen_count > SL_COMBINER_MAX_TEXGENS || special.channel_count > SL_COMBINER_LIGHTING_CHANNELS)
        return false;
    sl_combiner_desc c{};
    c.stage_count = static_cast<uint8_t>(k[special_stage_count]);
    for (uint32_t i = 0; i < c.stage_count; ++i) {
        const uint32_t* const w = k + special_stages + 4 * i;
        sl_combiner_stage& s = c.stages[i];
        s.color = unpack_unit(w[0]);
        s.alpha = unpack_unit(w[1]);
        s.texture = static_cast<uint8_t>(w[2] & 0xFFu);
        s.texcoord = static_cast<uint8_t>(w[2] >> 8 & 15u);
        s.channel = static_cast<uint8_t>(w[2] >> 12 & 15u);
        s.konst_color = static_cast<uint8_t>(w[2] >> 16 & 31u);
        s.konst_alpha = static_cast<uint8_t>(w[2] >> 21 & 31u);
        s.ras_swap = static_cast<uint8_t>(w[2] >> 26 & 3u);
        s.tex_swap = static_cast<uint8_t>(w[2] >> 28 & 3u);
        s.indirect.lookup = static_cast<uint8_t>(w[3] & 3u);
        s.indirect.format = static_cast<uint8_t>(w[3] >> 2 & 3u);
        s.indirect.bias = static_cast<uint8_t>(w[3] >> 4 & 7u);
        s.indirect.bump_alpha = static_cast<uint8_t>(w[3] >> 7 & 3u);
        s.indirect.matrix = static_cast<uint8_t>(w[3] >> 9 & 15u);
        s.indirect.wrap_s = static_cast<uint8_t>(w[3] >> 13 & 7u);
        s.indirect.wrap_t = static_cast<uint8_t>(w[3] >> 16 & 7u);
        s.indirect.add_prev = static_cast<uint8_t>(w[3] >> 19 & 1u);
    }
    c.indirect_count = static_cast<uint8_t>(k[special_indirect_count]);
    for (uint32_t j = 0; j < c.indirect_count; ++j) {
        const uint32_t w = k[special_indirects + j];
        sl_combiner_indirect& ind = c.indirects[j];
        ind.texture = static_cast<uint8_t>(w & 15u);
        ind.texcoord = static_cast<uint8_t>(w >> 4 & 15u);
        ind.scale_s = static_cast<uint8_t>(w >> 8 & 15u);
        ind.scale_t = static_cast<uint8_t>(w >> 12 & 15u);
    }
    for (uint32_t t = 0; t < 4; ++t)
        for (uint32_t ch = 0; ch < 4; ++ch)
            c.swap[t][ch] = static_cast<uint8_t>(k[special_swap] >> (8 * t + 2 * ch) & 3u);
    const uint32_t alpha_test = k[special_alpha_test];
    c.alpha_test = static_cast<uint8_t>(alpha_test >> 24 & 1u);
    c.alpha_comp[0] = static_cast<uint8_t>(alpha_test & 7u);
    c.alpha_comp[1] = static_cast<uint8_t>(alpha_test >> 3 & 7u);
    c.alpha_op = static_cast<uint8_t>(alpha_test >> 6 & 3u);
    const uint32_t fog = k[special_fog];
    c.fog = static_cast<uint8_t>(fog & 15u);
    c.fog_range = static_cast<uint8_t>(fog >> 4 & 1u);
    c.output = static_cast<uint8_t>(fog >> 8 & 3u);
    c.write = static_cast<uint8_t>(fog >> 13 & 3u);
    c.constant_alpha = static_cast<uint8_t>(flags >> 2 & 1u);
    c.depth_texture = static_cast<uint8_t>(k[special_depth_texture] & 3u);
    c.depth_format = static_cast<uint8_t>(k[special_depth_texture] >> 2 & 0xFFu);
    c.texgen_count = static_cast<uint8_t>(special.texgen_count);
    for (uint32_t n = 0; n < c.texgen_count; ++n) {
        const uint32_t w = special.texgens[n];
        sl_combiner_texgen& t = c.texgens[n];
        t.type = static_cast<uint8_t>(w & 3u);
        t.source = static_cast<uint8_t>(w >> 2 & 15u);
        t.projected = static_cast<uint8_t>(w >> 6 & 1u);
        t.abc1 = static_cast<uint8_t>(w >> 7 & 1u);
        t.normalize = static_cast<uint8_t>(w >> 8 & 1u);
        t.light = static_cast<uint8_t>(w >> 9 & 0xFFu);
    }
    c.channel_count = static_cast<uint8_t>(special.channel_count);
    for (uint32_t i = 0; i < SL_COMBINER_LIGHTING_CHANNELS; ++i) {
        const uint32_t w = special.channels[i];
        sl_combiner_lighting& l = c.lighting[i];
        l.lit = static_cast<uint8_t>(w & 1u);
        l.material_source = static_cast<uint8_t>(w >> 1 & 1u);
        l.ambient_source = static_cast<uint8_t>(w >> 2 & 1u);
        l.diffuse = static_cast<uint8_t>(w >> 3 & 3u);
        l.attenuation = static_cast<uint8_t>(w >> 5 & 7u);
        l.lights = static_cast<uint8_t>(w >> 8 & 0xFFu);
    }
    if (!valid_combiner(c))
        return false;
    MaterialMirror m;
    m.alpha_cutoff = flags & 2u ? 1.0f : 0.0f;
    pack_combiner(c, m);
    return specialization_of(m) == special;
}

// A parameter's low 11 bits as the signed value the hardware's registers hold.
int32_t register_value(int16_t v) {
    return static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(v) << 5)) >> 5;
}

// A draw's combiner parameters in its uniforms. The fog range's center stays in logical columns, which draw_view()
// maps.
void set_params(CombinerUniforms& fs, const sl_combiner_params& params) {
    for (uint32_t r = 0; r < 4; ++r)
        for (uint32_t ch = 0; ch < 4; ++ch) {
            fs.registers[r][ch] = register_value(params.registers[r][ch]);
            fs.konst[r][ch] = register_value(params.konst[r][ch]);
        }
    if ((fs.fog & 7u) != 0) {
        fs.fog_a = params.fog_a;
        fs.fog_c = params.fog_c;
        fs.fog_b = (params.fog_b_magnitude & 0xFFFFFFu) | uint32_t{params.fog_b_shift & 31u} << 24;
        fs.fog_color =
            uint32_t{params.fog_color[0]} | uint32_t{params.fog_color[1]} << 8 | uint32_t{params.fog_color[2]} << 16;
        fs.fog_range_center = params.fog_range_center;
        if ((fs.fog & (1u << 4)) != 0) {
            for (uint32_t n = 0; n < 10; ++n)
                fs.fog_range_k[n] = params.fog_range_k[n];
        }
    }
    fs.depth_bias = params.depth_bias & 0xFFFFFFu;
    if (fs.indirect_count != 0) {
        for (uint32_t m = 0; m < 3; ++m)
            for (uint32_t r = 0; r < 2; ++r) {
                for (uint32_t col = 0; col < 3; ++col)
                    fs.ind_matrix[2 * m + r][col] = register_value(params.ind_matrix[m][r][col]);
                fs.ind_matrix[2 * m + r][3] = -params.ind_scale_exp[m];
            }
        for (uint32_t n = 0; n < 8; ++n)
            fs.coord_size[n] = uint32_t{params.texcoord_size[n][0]} | uint32_t{params.texcoord_size[n][1]} << 16;
    }
}

// The mesh vertex shaders come in the order mesh_vertex_shader() counts them in.
enum ShaderId : uint32_t {
    vs_mesh,
    vs_mesh_color,
    vs_mesh_points,
    vs_mesh_color_points,
    vs_mesh_uv,
    vs_mesh_color_uv,
    vs_mesh_uv_points,
    vs_mesh_color_uv_points,
    vs_mesh_combiner,
    vs_mesh_combiner_points,
    // The same with motion vectors (motion.hlsli), in the same order.
    vs_mesh_motion,
    vs_mesh_color_motion,
    vs_mesh_points_motion,
    vs_mesh_color_points_motion,
    vs_mesh_uv_motion,
    vs_mesh_color_uv_motion,
    vs_mesh_uv_points_motion,
    vs_mesh_color_uv_points_motion,
    vs_mesh_combiner_motion,
    vs_mesh_combiner_points_motion,
    // The same for frame meshes, which blend their vertices (mesh.hlsli), without motion vectors, then with them.
    vs_mesh_blend,
    vs_mesh_color_blend,
    vs_mesh_points_blend,
    vs_mesh_color_points_blend,
    vs_mesh_uv_blend,
    vs_mesh_color_uv_blend,
    vs_mesh_uv_points_blend,
    vs_mesh_color_uv_points_blend,
    vs_mesh_combiner_blend,
    vs_mesh_combiner_points_blend,
    vs_mesh_blend_motion,
    vs_mesh_color_blend_motion,
    vs_mesh_points_blend_motion,
    vs_mesh_color_points_blend_motion,
    vs_mesh_uv_blend_motion,
    vs_mesh_color_uv_blend_motion,
    vs_mesh_uv_points_blend_motion,
    vs_mesh_color_uv_points_blend_motion,
    vs_mesh_combiner_blend_motion,
    vs_mesh_combiner_points_blend_motion,
    // The same for meshes with joints (mesh.hlsli, MESH_SKIN), which are triangles and not frame meshes, in the
    // order mesh_vertex_shader() counts them in, without motion vectors, then with them.
    vs_mesh_skin,
    vs_mesh_color_skin,
    vs_mesh_uv_skin,
    vs_mesh_color_uv_skin,
    vs_mesh_combiner_skin,
    vs_mesh_skin_motion,
    vs_mesh_color_skin_motion,
    vs_mesh_uv_skin_motion,
    vs_mesh_color_uv_skin_motion,
    vs_mesh_combiner_skin_motion,
    // The same for meshes with joints and weights (MESH_WEIGHTS), in the same order.
    vs_mesh_skin_weights,
    vs_mesh_color_skin_weights,
    vs_mesh_uv_skin_weights,
    vs_mesh_color_uv_skin_weights,
    vs_mesh_combiner_skin_weights,
    vs_mesh_skin_weights_motion,
    vs_mesh_color_skin_weights_motion,
    vs_mesh_uv_skin_weights_motion,
    vs_mesh_color_uv_skin_weights_motion,
    vs_mesh_combiner_skin_weights_motion,
    // The same for meshes with terms (MESH_TERMS), in the same order.
    vs_mesh_skin_terms,
    vs_mesh_color_skin_terms,
    vs_mesh_uv_skin_terms,
    vs_mesh_color_uv_skin_terms,
    vs_mesh_combiner_skin_terms,
    vs_mesh_skin_terms_motion,
    vs_mesh_color_skin_terms_motion,
    vs_mesh_uv_skin_terms_motion,
    vs_mesh_color_uv_skin_terms_motion,
    vs_mesh_combiner_skin_terms_motion,
    // Particle sets' (particles.hlsli): plain and for a combiner, without motion vectors, then with them.
    vs_particles,
    vs_particles_combiner,
    vs_particles_motion,
    vs_particles_combiner_motion,
    // A combiner's frame mesh that blends color 0 as well (PipelineKey::vertex_blend 2, MESH_BLEND_COLOR), without
    // motion vectors, then with them.
    vs_mesh_combiner_blend_color,
    vs_mesh_combiner_blend_color_motion,
    // The same that blends texture coordinates 0 too (PipelineKey::vertex_blend 3, MESH_BLEND_UV).
    vs_mesh_combiner_blend_uv,
    vs_mesh_combiner_blend_uv_motion,
    vs_clear,
    vs_fullscreen,
    fs_mesh,
    fs_mesh_textured,
    fs_mesh_combiner,
    fs_mesh_combiner_early,
    fs_mesh_combiner_depth,
    // The same with motion vectors, in the same order.
    fs_mesh_motion,
    fs_mesh_textured_motion,
    fs_mesh_combiner_motion,
    fs_mesh_combiner_early_motion,
    fs_mesh_combiner_depth_motion,
    // The same writing the depth as a color for a multisampled target (targets.hlsli), without motion vectors, then
    // with them.
    fs_mesh_ms,
    fs_mesh_textured_ms,
    fs_mesh_combiner_ms,
    fs_mesh_combiner_early_ms,
    fs_mesh_combiner_depth_ms,
    fs_mesh_motion_ms,
    fs_mesh_textured_motion_ms,
    fs_mesh_combiner_motion_ms,
    fs_mesh_combiner_early_motion_ms,
    fs_mesh_combiner_depth_motion_ms,
    // Plain, with motion, writing the depth as a color, with both; then each clearing the cover too.
    fs_solid_color,
    fs_solid_color_motion,
    fs_solid_color_ms,
    fs_solid_color_motion_ms,
    fs_solid_color_cover,
    fs_solid_color_motion_cover,
    fs_solid_color_ms_cover,
    fs_solid_color_motion_ms_cover,
    fs_copy,
    shader_count
};
constexpr uint32_t motion_vertex = vs_mesh_motion - vs_mesh;
constexpr uint32_t blend_vertex = vs_mesh_blend - vs_mesh;
constexpr uint32_t skin_motion_vertex = vs_mesh_skin_motion - vs_mesh_skin;
constexpr uint32_t weights_vertex = vs_mesh_skin_weights - vs_mesh_skin;
constexpr uint32_t terms_vertex = vs_mesh_skin_terms - vs_mesh_skin;
constexpr uint32_t particle_motion_vertex = vs_particles_motion - vs_particles;
constexpr uint32_t motion_fragment = fs_mesh_motion - fs_mesh;
constexpr uint32_t depth_color_fragment = fs_mesh_ms - fs_mesh;
constexpr const char* shader_names[shader_count] = {"mesh.vert",
                                                    "mesh_color.vert",
                                                    "mesh_points.vert",
                                                    "mesh_color_points.vert",
                                                    "mesh_uv.vert",
                                                    "mesh_color_uv.vert",
                                                    "mesh_uv_points.vert",
                                                    "mesh_color_uv_points.vert",
                                                    "mesh_combiner.vert",
                                                    "mesh_combiner_points.vert",
                                                    "mesh_motion.vert",
                                                    "mesh_color_motion.vert",
                                                    "mesh_points_motion.vert",
                                                    "mesh_color_points_motion.vert",
                                                    "mesh_uv_motion.vert",
                                                    "mesh_color_uv_motion.vert",
                                                    "mesh_uv_points_motion.vert",
                                                    "mesh_color_uv_points_motion.vert",
                                                    "mesh_combiner_motion.vert",
                                                    "mesh_combiner_points_motion.vert",
                                                    "mesh_blend.vert",
                                                    "mesh_color_blend.vert",
                                                    "mesh_points_blend.vert",
                                                    "mesh_color_points_blend.vert",
                                                    "mesh_uv_blend.vert",
                                                    "mesh_color_uv_blend.vert",
                                                    "mesh_uv_points_blend.vert",
                                                    "mesh_color_uv_points_blend.vert",
                                                    "mesh_combiner_blend.vert",
                                                    "mesh_combiner_points_blend.vert",
                                                    "mesh_blend_motion.vert",
                                                    "mesh_color_blend_motion.vert",
                                                    "mesh_points_blend_motion.vert",
                                                    "mesh_color_points_blend_motion.vert",
                                                    "mesh_uv_blend_motion.vert",
                                                    "mesh_color_uv_blend_motion.vert",
                                                    "mesh_uv_points_blend_motion.vert",
                                                    "mesh_color_uv_points_blend_motion.vert",
                                                    "mesh_combiner_blend_motion.vert",
                                                    "mesh_combiner_points_blend_motion.vert",
                                                    "mesh_skin.vert",
                                                    "mesh_color_skin.vert",
                                                    "mesh_uv_skin.vert",
                                                    "mesh_color_uv_skin.vert",
                                                    "mesh_combiner_skin.vert",
                                                    "mesh_skin_motion.vert",
                                                    "mesh_color_skin_motion.vert",
                                                    "mesh_uv_skin_motion.vert",
                                                    "mesh_color_uv_skin_motion.vert",
                                                    "mesh_combiner_skin_motion.vert",
                                                    "mesh_skin_weights.vert",
                                                    "mesh_color_skin_weights.vert",
                                                    "mesh_uv_skin_weights.vert",
                                                    "mesh_color_uv_skin_weights.vert",
                                                    "mesh_combiner_skin_weights.vert",
                                                    "mesh_skin_weights_motion.vert",
                                                    "mesh_color_skin_weights_motion.vert",
                                                    "mesh_uv_skin_weights_motion.vert",
                                                    "mesh_color_uv_skin_weights_motion.vert",
                                                    "mesh_combiner_skin_weights_motion.vert",
                                                    "mesh_skin_terms.vert",
                                                    "mesh_color_skin_terms.vert",
                                                    "mesh_uv_skin_terms.vert",
                                                    "mesh_color_uv_skin_terms.vert",
                                                    "mesh_combiner_skin_terms.vert",
                                                    "mesh_skin_terms_motion.vert",
                                                    "mesh_color_skin_terms_motion.vert",
                                                    "mesh_uv_skin_terms_motion.vert",
                                                    "mesh_color_uv_skin_terms_motion.vert",
                                                    "mesh_combiner_skin_terms_motion.vert",
                                                    "particles.vert",
                                                    "particles_combiner.vert",
                                                    "particles_motion.vert",
                                                    "particles_combiner_motion.vert",
                                                    "mesh_combiner_blend_color.vert",
                                                    "mesh_combiner_blend_color_motion.vert",
                                                    "mesh_combiner_blend_uv.vert",
                                                    "mesh_combiner_blend_uv_motion.vert",
                                                    "clear.vert",
                                                    "fullscreen.vert",
                                                    "mesh.frag",
                                                    "mesh_textured.frag",
                                                    "mesh_combiner.frag",
                                                    "mesh_combiner_early.frag",
                                                    "mesh_combiner_depth.frag",
                                                    "mesh_motion.frag",
                                                    "mesh_textured_motion.frag",
                                                    "mesh_combiner_motion.frag",
                                                    "mesh_combiner_early_motion.frag",
                                                    "mesh_combiner_depth_motion.frag",
                                                    "mesh_ms.frag",
                                                    "mesh_textured_ms.frag",
                                                    "mesh_combiner_ms.frag",
                                                    "mesh_combiner_early_ms.frag",
                                                    "mesh_combiner_depth_ms.frag",
                                                    "mesh_motion_ms.frag",
                                                    "mesh_textured_motion_ms.frag",
                                                    "mesh_combiner_motion_ms.frag",
                                                    "mesh_combiner_early_motion_ms.frag",
                                                    "mesh_combiner_depth_motion_ms.frag",
                                                    "solid_color.frag",
                                                    "solid_color_motion.frag",
                                                    "solid_color_ms.frag",
                                                    "solid_color_motion_ms.frag",
                                                    "solid_color_cover.frag",
                                                    "solid_color_motion_cover.frag",
                                                    "solid_color_ms_cover.frag",
                                                    "solid_color_motion_ms_cover.frag",
                                                    "copy.frag"};

// A mesh with joints or terms is never points.
ShaderId mesh_vertex_shader(bool colored, bool points, bool uv, bool skinned) {
    if (skinned)
        return static_cast<ShaderId>(vs_mesh_skin + (colored ? 1u : 0u) + (uv ? 2u : 0u));
    return static_cast<ShaderId>(vs_mesh + (colored ? 1u : 0u) + (points ? 2u : 0u) + (uv ? 4u : 0u));
}
// The overlay's renderer's (render/ui_renderer.hpp), which the device must take too.
constexpr const char* ui_shader_names[] = {
    "ui.vert",           "ui.frag",      "ui_transform.vert",    "ui_gradient.frag",
    "ui_composite.frag", "ui_blur.frag", "ui_color_matrix.frag", "ui_drop_shadow.frag",
    "ui_mask.frag"};

gpu::VertexFormat vertex_format(uint32_t format) {
    switch (format) {
    case SL_VERTEX_FLOAT1: return gpu::VertexFormat::float1;
    case SL_VERTEX_FLOAT2: return gpu::VertexFormat::float2;
    case SL_VERTEX_FLOAT3: return gpu::VertexFormat::float3;
    case SL_VERTEX_FLOAT4: return gpu::VertexFormat::float4;
    case SL_VERTEX_UNORM8X4: return gpu::VertexFormat::ubyte4_norm;
    case SL_VERTEX_UINT8X4: return gpu::VertexFormat::ubyte4;
    case SL_VERTEX_SNORM16X2: return gpu::VertexFormat::short2_norm;
    case SL_VERTEX_SNORM16X4: return gpu::VertexFormat::short4_norm;
    }
    return gpu::VertexFormat::invalid;
}

gpu::Primitive primitive(uint32_t p) {
    switch (p) {
    case SL_PRIMITIVE_TRIANGLE_STRIP: return gpu::Primitive::triangle_strip;
    case SL_PRIMITIVE_LINES: return gpu::Primitive::line_list;
    case SL_PRIMITIVE_POINTS: return gpu::Primitive::point_list;
    default: return gpu::Primitive::triangle_list;
    }
}

gpu::CullMode cull_mode(uint32_t cull) {
    switch (cull) {
    case SL_CULL_BACK: return gpu::CullMode::back;
    case SL_CULL_FRONT: return gpu::CullMode::front;
    default: return gpu::CullMode::none;
    }
}

gpu::CompareOp depth_compare(sl_depth_compare compare) {
    switch (compare) {
    case SL_DEPTH_LESS: return gpu::CompareOp::less;
    case SL_DEPTH_EQUAL: return gpu::CompareOp::equal;
    case SL_DEPTH_GEQUAL: return gpu::CompareOp::greater_equal;
    case SL_DEPTH_GREATER: return gpu::CompareOp::greater;
    case SL_DEPTH_NEQUAL: return gpu::CompareOp::not_equal;
    case SL_DEPTH_NEVER: return gpu::CompareOp::never;
    default: return gpu::CompareOp::less_equal;
    }
}

// A blend mode's equation: CUSTOM's own, or the one the mode stands for. The main target's alpha keeps coverage:
// ALPHA adds the fragment's, ADD and MULTIPLY leave it.
sl_blend_equation custom_equation(uint32_t blend, const sl_blend_equation& equation) {
    constexpr uint8_t zero = SL_BLEND_FACTOR_ZERO, one = SL_BLEND_FACTOR_ONE, src_alpha = SL_BLEND_FACTOR_SRC_ALPHA,
                      inv_src_alpha = SL_BLEND_FACTOR_INV_SRC_ALPHA, dst_color = SL_BLEND_FACTOR_DST_COLOR,
                      add = SL_BLEND_OP_ADD;
    switch (blend) {
    case SL_BLEND_ALPHA: return {src_alpha, inv_src_alpha, add, one, inv_src_alpha, add};
    case SL_BLEND_ADD: return {src_alpha, one, add, zero, one, add};
    case SL_BLEND_MULTIPLY: return {dst_color, zero, add, zero, one, add};
    case SL_BLEND_CUSTOM: return equation;
    default: return {one, zero, add, one, zero, add};
    }
}

// CUSTOM's factors are gpu::BlendFactor's first ten, in order.
gpu::ColorTarget color_target(uint32_t blend, const sl_blend_equation& equation = {}, uint32_t writes = 0,
                              gpu::Format format = copy_format) {
    using F = gpu::BlendFactor;
    gpu::ColorTarget t{};
    t.format = format;
    t.blend = blend != SL_BLEND_OPAQUE;
    if (t.blend) {
        const sl_blend_equation e = custom_equation(blend, equation);
        const auto op = [](uint8_t o) {
            return o == SL_BLEND_OP_SUBTRACT ? gpu::BlendOp::reverse_subtract : gpu::BlendOp::add;
        };
        t.src_color = static_cast<F>(e.color_src);
        t.dst_color = static_cast<F>(e.color_dst);
        t.color_op = op(e.color_op);
        t.src_alpha = static_cast<F>(e.alpha_src);
        t.dst_alpha = static_cast<F>(e.alpha_dst);
        t.alpha_op = op(e.alpha_op);
    }
    const uint8_t mask =
        static_cast<uint8_t>(((writes & SL_MATERIAL_NO_COLOR_WRITE) ? 0 : gpu::write_r | gpu::write_g | gpu::write_b) |
                             ((writes & SL_MATERIAL_NO_ALPHA_WRITE) ? 0 : gpu::write_a));
    t.write_mask = mask == 0 ? gpu::write_none : mask == 15 ? 0 : mask;
    return t;
}

// The main target's motion vectors: written by the draws that blend nothing and write color and depth, the surfaces a
// temporal pass can follow; left as they are by the rest.
constexpr gpu::Format motion_format = gpu::Format::rg16_float;

bool writes_motion(const PipelineKey& key) {
    return key.blend == SL_BLEND_OPAQUE && !(key.depth & SL_MATERIAL_NO_DEPTH_WRITE) &&
           !(key.writes & SL_MATERIAL_NO_COLOR_WRITE);
}

gpu::ColorTarget motion_target(bool writes) {
    gpu::ColorTarget t{};
    t.format = motion_format;
    t.write_mask = writes ? 0 : gpu::write_none;
    return t;
}

// The cover: where see-through layers lie over the scene, for the occlusion, which keeps from its darkening what they
// hide. Cleared to 0 with the color.
constexpr gpu::Format cover_format = gpu::Format::rg16_float;

// What a main-target draw marks in the cover. A see-through draw, blended without writing depth, marks 1 - z and the
// share of what is behind it that it hides, from its blend's destination factor, each kept at its largest
// (cover_target). An opaque cutout that writes depth and color, of a specialization whose alpha test or cutoff is a
// threshold (smooths_cutouts()), marks 1 - z and no share (cover_cutout): the occlusion leaves its pixels undarkened,
// as leaves and fences finer than its texels would flicker, while they still darken what lies near them. Every other
// draw, and a see-through one that subtracts or whose source factor reads the destination, marks nothing.
Cover cover_kind(const PipelineKey& key, const Specialization* special) {
    if (key.target != 0 || (key.writes & SL_MATERIAL_NO_COLOR_WRITE) || key.shadows == key_sky_enhance ||
        key.shadows == key_sky_enhance_hd)
        return cover_none;
    if (key.blend == SL_BLEND_OPAQUE)
        return special && !(key.depth & SL_MATERIAL_NO_DEPTH_WRITE) &&
                       (key.combiner & ~combiner_variant_bits) != combiner_early_depth && smooths_cutouts(*special)
                   ? cover_cutout
                   : cover_none;
    if (!(key.depth & SL_MATERIAL_NO_DEPTH_WRITE))
        return cover_none;
    const sl_blend_equation e = custom_equation(key.blend, key.equation);
    if (e.color_op != SL_BLEND_OP_ADD)
        return cover_none;
    switch (e.color_src) {
    case SL_BLEND_FACTOR_DST_COLOR:
    case SL_BLEND_FACTOR_INV_DST_COLOR:
    case SL_BLEND_FACTOR_DST_ALPHA:
    case SL_BLEND_FACTOR_INV_DST_ALPHA: return cover_none; // scales what is behind, which stays
    default: break;
    }
    switch (e.color_dst) {
    case SL_BLEND_FACTOR_ZERO: return cover_full;
    case SL_BLEND_FACTOR_SRC_ALPHA: return cover_inv_alpha;
    case SL_BLEND_FACTOR_INV_SRC_ALPHA: return cover_alpha;
    case SL_BLEND_FACTOR_SRC_COLOR: return cover_inv_color;
    case SL_BLEND_FACTOR_INV_SRC_COLOR: return cover_color;
    case SL_BLEND_FACTOR_ONE:
        // Improved luminous additive effects write HDR radiance in cover.g (and protect flames/spells from AO).
        return ((key.shadows & key_soft_particle) != 0 && (key.shadows & key_effect_fx_mask) != 0 &&
                (key.shadows & key_effect_subtractive) == 0)
                   ? cover_color
                   : cover_none;
    default: return cover_none; // one, and the destination's: what is behind stays whole
    }
}

gpu::ColorTarget cover_target(uint8_t kind) {
    gpu::ColorTarget t{};
    t.format = cover_format;
    if (kind == cover_none) {
        t.write_mask = gpu::write_none;
        return t;
    }
    t.blend = true;
    t.color_op = t.alpha_op = gpu::BlendOp::max;
    t.src_color = t.dst_color = t.src_alpha = t.dst_alpha = gpu::BlendFactor::one;
    return t;
}

// A multisampled main target's depth as a color, which resolves where its depth cannot, for depth copies to read:
// written by the draws and clears that write depth.
constexpr gpu::Format depth_color_format = gpu::Format::r32_float;

gpu::ColorTarget depth_color_target(bool writes) {
    gpu::ColorTarget t{};
    t.format = depth_color_format;
    t.write_mask = writes ? 0 : gpu::write_none;
    return t;
}

// An attachment of the main target, drawn from load: `shown` itself, or with ms, ms resolved into it at the pass's
// end, its samples stored too when a later pass loads them (keep). Copies, reads and windows sample `shown`.
gpu::ColorAttachment main_attachment(gpu::Texture* shown, gpu::Texture* ms, gpu::LoadOp load, bool keep, bool cycle,
                                     gpu::Color clear) {
    if (!ms)
        return {shown, 0, 0, load, gpu::StoreOp::store, clear, nullptr, cycle, false};
    return {ms, 0, 0, load, keep ? gpu::StoreOp::resolve_and_store : gpu::StoreOp::resolve, clear, shown, cycle, cycle};
}

// The shader_* bits every built-in shader has a blob for.
uint32_t library_formats() {
    uint32_t formats = gpu::shader_all;
    auto take = [&formats](const char* name) {
        const sl_shader_blob_set* set = sl_shader_blob_library_find(&builtin_shaders, name);
        uint32_t has = 0;
        if (set && sl_shader_blob_set_find(set, SL_SHADER_BLOB_SPIRV))
            has |= gpu::shader_spirv;
        if (set && sl_shader_blob_set_find(set, SL_SHADER_BLOB_DXIL))
            has |= gpu::shader_dxil;
        if (set && sl_shader_blob_set_find(set, SL_SHADER_BLOB_MSL))
            has |= gpu::shader_msl;
        if (set && sl_shader_blob_set_find(set, SL_SHADER_BLOB_GLSL))
            has |= gpu::shader_glsl;
        if (set && sl_shader_blob_set_find(set, SL_SHADER_BLOB_ESSL))
            has |= gpu::shader_essl;
        formats &= has;
    };
    for (const char* name : shader_names)
        take(name);
    for (const char* name : PostChain::fragment_names)
        take(name);
    for (const char* name : EffectChain::fragment_names)
        take(name);
#if SONAR_WITH_UI
    for (const char* name : ui_shader_names)
        take(name);
#endif
    return formats;
}

gpu::Backend backend(uint32_t b) {
    switch (b) {
    case SL_GPU_BACKEND_SDLGPU: return gpu::Backend::sdlgpu;
    case SL_GPU_BACKEND_GL: return gpu::Backend::gl;
    default: return gpu::Backend::any;
    }
}

const sl_vertex_attribute* find_attribute(const Mesh& mesh, sl_vertex_semantic semantic) {
    return mesh_attribute(mesh.attributes, mesh.attribute_count, semantic);
}

// A mesh with weights' weights, four floats a vertex (vertex_weights), for its range of a weights buffer.
void mesh_weights(const Mesh& mesh, const uint8_t* vertices, float* out) {
    const sl_vertex_attribute& a = *find_attribute(mesh, SL_VERTEX_WEIGHTS);
    for (uint32_t v = 0; v < mesh.vertex_count; ++v)
        vertex_weights(vertices + size_t{v} * mesh.vertex_stride + a.offset, static_cast<uint32_t>(a.format),
                       out + size_t{v} * 4);
}

// A mesh with terms' rows for its range of a weights buffer, 16 bytes each, as mesh.hlsli's MESH_TERMS reads them:
// each vertex's, its rows from its own to its first term's and its term count, as words; then each term's two, its
// joint as a word, its weight, its position and its normal. term_starts and terms as sl_mesh_desc has them.
void mesh_terms(const Mesh& mesh, const uint32_t* term_starts, const sl_mesh_term* terms, float* out) {
    for (uint32_t v = 0; v < mesh.vertex_count; ++v) {
        const uint32_t row[4] = {mesh.vertex_count - v + 2 * term_starts[v], term_starts[v + 1] - term_starts[v], 0, 0};
        std::memcpy(out + size_t{v} * 4, row, sizeof row);
    }
    float* rows = out + size_t{mesh.vertex_count} * 4;
    for (uint32_t t = 0; t < mesh.term_count; ++t) {
        const sl_mesh_term& term = terms[t];
        float* r = rows + size_t{t} * 8;
        std::memcpy(r, &term.joint, sizeof term.joint);
        r[1] = term.weight;
        r[2] = term.position[0];
        r[3] = term.position[1];
        r[4] = term.position[2];
        r[5] = term.normal[0];
        r[6] = term.normal[1];
        r[7] = term.normal[2];
    }
}

// A mesh's layout as its mirror keeps it, with its elements and index size; what keeps it from being drawn, or
// null. Leaves the buffers alone.
const char* mirror_layout(const Mesh& mesh, MeshMirror& m) {
    const sl_vertex_attribute* position = find_attribute(mesh, SL_VERTEX_POSITION);
    const sl_vertex_attribute* color = find_attribute(mesh, SL_VERTEX_COLOR);
    if (color && color->format == SL_VERTEX_UINT8X4)
        color = nullptr; // integers cannot feed the shader's float color
    const sl_vertex_attribute* uv = find_attribute(mesh, SL_VERTEX_TEXCOORD);
    if (uv && uv->format != SL_VERTEX_FLOAT2 && uv->format != SL_VERTEX_SNORM16X2)
        uv = nullptr;
    const uint64_t vertex_bytes = uint64_t{mesh.vertex_count} * mesh.vertex_stride;
    const uint64_t index_bytes = mesh.index_format == SL_INDEX_NONE
                                     ? 0
                                     : uint64_t{mesh.index_count} * (mesh.index_format == SL_INDEX_U32 ? 4 : 2);
    if (!position || position->format == SL_VERTEX_UINT8X4)
        return "has no position the GPU sink can draw";
    if (mesh.vertex_stride > max_stride)
        return "has a vertex stride above 2048 bytes";
    if (vertex_bytes + index_bytes > UINT32_MAX - 8)
        return "is larger than 4 GiB";
    m.index_size = mesh.index_format == SL_INDEX_U32 ? gpu::IndexSize::u32 : gpu::IndexSize::u16;
    m.elements = mesh.element_count();
    m.layout.primitive = static_cast<uint8_t>(mesh.primitive);
    m.layout.stride = static_cast<uint16_t>(mesh.vertex_stride);
    m.layout.position_format = static_cast<uint8_t>(position->format);
    m.layout.position_offset = static_cast<uint16_t>(position->offset);
    if (color) {
        m.layout.color_format = static_cast<uint8_t>(color->format);
        m.layout.color_offset = static_cast<uint16_t>(color->offset);
    }
    if (uv) {
        m.layout.uv_format = static_cast<uint8_t>(uv->format);
        m.layout.uv_offset = static_cast<uint16_t>(uv->offset);
    }
    // What a combiner reads past those, in the same formats.
    const sl_vertex_attribute* color1 = find_attribute(mesh, SL_VERTEX_COLOR1);
    if (color1 && color1->format != SL_VERTEX_UINT8X4) {
        m.layout.color1_format = static_cast<uint8_t>(color1->format);
        m.layout.color1_offset = static_cast<uint16_t>(color1->offset);
    }
    for (uint32_t i = 0; i < extra_uvs; ++i) {
        const sl_vertex_attribute* set =
            find_attribute(mesh, static_cast<sl_vertex_semantic>(SL_VERTEX_TEXCOORD1 + static_cast<int>(i)));
        if (set && (set->format == SL_VERTEX_FLOAT2 || set->format == SL_VERTEX_SNORM16X2)) {
            m.layout.uv_formats[i] = static_cast<uint8_t>(set->format);
            m.layout.uv_offsets[i] = static_cast<uint16_t>(set->offset);
        }
    }
    // And what its coordinate generators read.
    const auto vector = [&mesh](sl_vertex_semantic semantic, uint8_t& format, uint16_t& offset) {
        const sl_vertex_attribute* a = find_attribute(mesh, semantic);
        if (a && a->format != SL_VERTEX_UINT8X4) {
            format = static_cast<uint8_t>(a->format);
            offset = static_cast<uint16_t>(a->offset);
        }
    };
    vector(SL_VERTEX_NORMAL, m.layout.normal_format, m.layout.normal_offset);
    vector(SL_VERTEX_BINORMAL, m.layout.binormal_format, m.layout.binormal_offset);
    vector(SL_VERTEX_TANGENT, m.layout.tangent_format, m.layout.tangent_offset);
    // Joints, which only a triangle mesh has (sl_mesh_create), name each vertex's transform, or with weights, which
    // only a mesh with joints has, the transforms it blends.
    if (const sl_vertex_attribute* joints = find_attribute(mesh, SL_VERTEX_JOINTS)) {
        m.layout.joints_offset = static_cast<uint16_t>(joints->offset);
        m.layout.weights = find_attribute(mesh, SL_VERTEX_WEIGHTS) ? 1 : 0;
    }
    // Terms, which only a triangle mesh without joints has, are each vertex's sum.
    if (mesh.terms)
        m.layout.weights = key_terms;
    return nullptr;
}

// A weighted mesh's word ahead of its draws' handles in the refs (GpuSink::SkinRefs): its first weight's entry less
// the vertex index its first vertex has, so that the shader's vertex index plus it is the vertex's entry. A
// retained mesh is drawn at its base vertex, which a non-indexed draw's vertex index counts, and an indexed one's
// where the device's counts it (gpu::Caps::vertex_index_counts_base). Wraps as the shader's sum does.
uint32_t weights_place(const MeshMirror& m, bool counts_base) {
    return m.first_weight - (m.indices && !counts_base ? 0u : m.base_vertex);
}

gpu::AddressMode address_mode(uint32_t wrap) {
    switch (wrap) {
    case SL_WRAP_CLAMP: return gpu::AddressMode::clamp_to_edge;
    case SL_WRAP_MIRROR: return gpu::AddressMode::mirrored_repeat;
    default: return gpu::AddressMode::repeat;
    }
}

gpu::Filter filter(uint32_t f) { return f == SL_FILTER_NEAREST ? gpu::Filter::nearest : gpu::Filter::linear; }

// A material's depth offset folded into a clip matrix: clip z moves by offset times clip w.
void offset_depth(Mat44& clip, float offset) {
    for (int c = 0; c < 4; ++c)
        clip.m[2][c] += offset * clip.m[3][c];
}

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324) // structure was padded due to alignment specifier: holds alignas(64) NullSink
#endif
class GpuSink final : public RenderSink, public SwapchainOverlay {
  public:
    GpuSink(bool hash, uint32_t width, uint32_t height) : checks_(hash, width, height) {}
    ~GpuSink() override;

    sl_result init(const sl_render_desc& desc, uint32_t max_meshes, uint32_t max_materials, uint32_t max_textures,
                   const char* driver_override, bool ignore_env);

    void destroy() override { mem_delete(this); }
    void mesh_created(uint32_t id, const Mesh& mesh, const void* vertices, const void* indices,
                      const uint32_t* term_starts, const sl_mesh_term* terms, const float* morph_positions,
                      const float* morph_normals) override;
    void mesh_destroyed(uint32_t id) override;
    void material_created(uint32_t id, const Material& material) override;
    void material_destroyed(uint32_t id) override { materials_[handle_index(id)] = MaterialMirror{}; }
    void texture_created(uint32_t id, const Texture& texture, const void* data) override;
    void texture_updated(uint32_t id, const Texture& texture, const void* data) override;
    void texture_destroyed(uint32_t id) override;
    void texture_replaced(uint32_t id, const Texture& replacement, const void* data, bool levels_made) override;
    void texture_kept(uint32_t id) override;
    void textures_unreplaced() override;
    void set_texture_detail(const TextureDetail& detail) override;
    bool draws_effects() const override { return true; }
    void set_effects(const Effects& effects) override;
    void settle_replacements() override;
    bool can_sample(sl_texture_format format) const override;
    void submitted(Frame& frame, const Resources& resources) override;
    void classified(const Frame& frame) override;
    void prepare(const Frame& frame) override;
    void fit_target() override;
    bool blends() const override { return gpu_blend_; }
    void present(const sl_resolved_frame& frame, const Frame& current, const Frame* previous,
                 const Pairing* pairing) override;
    void release_shown(bool kept) override;
    void draw_unpresented(const sl_resolved_frame& frame, const Frame& current) override;
    sl_result read_pixels(void* out, size_t capacity, uint32_t row_bytes) override;
    sl_result read_motion(void* out, size_t capacity, uint32_t row_bytes) override;
    sl_result wait_gpu(uint64_t* gpu_ns) override;
    sl_result set_scale(uint32_t scale) override;
    sl_result set_aspect(uint32_t width, uint32_t height) override;
    sl_result set_ui_scale(uint32_t percent) override;
    // While the target follows a window, its settings choose the chain (present()). A chain set here averages
    // nothing down: supersampling is a followed window's.
    sl_result set_post(const sl_post_desc& post) override {
        if (following())
            return SL_ERROR_BUSY;
        post_asked_ = post;
        if (post_)
            post_->set(post, false);
        return SL_OK;
    }
    sl_result set_samples(uint32_t samples) override;
    // While the target follows a window, its setting decides.
    sl_result set_specialized_shaders(bool on) override {
        if (following())
            return SL_ERROR_BUSY;
        use_specialized(on);
        return SL_OK;
    }
    sl_result set_exact_materials(bool on) override {
        if (following())
            return SL_ERROR_BUSY;
        exact_asked_ = on;
        use_floats(!on && !exact_held_);
        return SL_OK;
    }
    sl_result set_smooth_text(bool on) override {
        if (following())
            return SL_ERROR_BUSY;
        use_smooth_text(on);
        return SL_OK;
    }
    sl_result set_smooth_cutouts(bool on) override {
        if (following())
            return SL_ERROR_BUSY;
        use_smooth_cutouts(on);
        return SL_OK;
    }
    sl_result trace_rays(const sl_ray* rays, uint32_t count, uint32_t mask, sl_ray_hit* hits) override {
        return rays_asked_ && rays_ ? rays_->trace(rays, count, mask, hits) : SL_ERROR_UNSUPPORTED;
    }
    sl_result set_shader_wait(bool on) override {
        shader_wait_.store(on, std::memory_order_relaxed);
        return SL_OK;
    }
    sl_result save_pipelines_now() override;
    sl_result set_draw_scale(uint32_t sixteenths) override;
    sl_result set_dynamic_resolution(uint64_t target_ns) override;
    void hold_whole_scale(bool hold) override { hold_whole_scale_.store(hold, std::memory_order_relaxed); }
    void hold_exact_materials(bool hold) override {
        exact_held_ = hold;
        if (!following())
            use_floats(!exact_asked_ && !hold);
    }
    sl_result set_lighting(uint32_t flags) override {
        if (following())
            return SL_ERROR_BUSY;
        lighting_asked_ = flags;
        use_lighting(lighting_held_off_ ? 0u : flags);
        return SL_OK;
    }
    void hold_lighting_off(bool hold) override {
        lighting_held_off_ = hold;
        if (!following()) {
            use_lighting(hold ? 0u : lighting_asked_);
            use_shadows(hold ? 0u : shadows_asked_);
            use_reflections(hold ? 0u : reflections_asked_);
        }
    }
    sl_result set_shadows(uint32_t level) override {
        if (following())
            return SL_ERROR_BUSY;
        shadows_asked_ = level;
        use_shadows(lighting_held_off_ ? 0u : level);
        return SL_OK;
    }
    sl_result set_reflections(uint32_t mode) override {
        if (following())
            return SL_ERROR_BUSY;
        reflections_asked_ = mode;
        use_reflections(lighting_held_off_ ? 0u : mode);
        return SL_OK;
    }
    // Each window's present: the main target into its letterbox, through the post chain; below the render scale, its
    // drawn region into the same letterbox. In the held command buffer, the present's main pass first, straight into
    // the bound window's image where it may be. Main thread.
    bool draw_image(gpu::CommandBuffer* cmd, gpu::Texture* image, gpu::Texture* target, uint32_t width, uint32_t height,
                    bool follows, gpu::HdrMode hdr) override;
    void set_hdr_mode(gpu::HdrMode hdr) override {
        hdr_mode_ = hdr;
        if (hdr == gpu::HdrMode::none && post_)
            post_->release_hdr_overlay();
    }
    void set_hdr_params(float paper_white, float peak_nits, float ui_paper_white = 0.0f, float contrast = 0.35f,
                        float saturation = 0.25f) override {
        if (post_)
            post_->set_hdr_params(paper_white, peak_nits, ui_paper_white, contrast, saturation);
    }
    // The overlay's canvas for this present, when its stream reads what is under it: draw_image and the 2D layer draw
    // into it, and the overlay copies it into target. Main thread.
    gpu::Texture* canvas(gpu::Texture* target, uint32_t width, uint32_t height) override;
    // Each window's present, after the letterboxed main target: the 2D layer's views of the frame presented last,
    // then the overlay. Main thread.
    void draw_over(gpu::CommandBuffer* cmd, gpu::Texture* target, uint32_t width, uint32_t height) override;
    // A window's present, from its first call here to submitted(), holds the draw lock: the main target's textures
    // cycle when a main pass begins, and draw_layer shares the records, the staging and view_draws_ with the draws.
    // Main thread.
    void begin_draw() override { draw_mutex_.lock(); }
    // The window's present takes the present still to be drawn (pending_), recorded here into a command buffer it
    // then records into and submits in place of its own, its main pass still to be recorded (draw_image). Main
    // thread, so the buffer is acquired, recorded and submitted on one thread, within the window's present.
    gpu::CommandBuffer* held() override {
        if (pending_.current) {
            const Pending p = pending_;
            pending_ = {};
            draw_main(device_->acquire_command_buffer(), p.frame, *p.current, p.views, true, true);
        }
        return held_.cmd;
    }
    bool submit_held(gpu::CommandBuffer* cmd) override { return cmd && cmd == held_.cmd && submit_present(); }
    // The window's command buffer, holding any copies draw_layer recorded, was submitted or not; while the GPU
    // clock runs, the span of a window that drew is closed. Main thread.
    void submitted(bool ok, bool drawn) override {
        staged_done(ok);
        if (drawn)
            close_span(true, sl_time_now_ns(), ok);
        draw_mutex_.unlock();
    }
    bool target_size(uint32_t& width, uint32_t& height) const override {
        const sl_target_layout layout = published_layout();
        width = layout.target_width;
        height = layout.target_height;
        return true;
    }
    bool target_layout(sl_target_layout& layout) const override {
        layout = published_layout();
        return true;
    }
    float widening() const override;
    Reach reach() const override {
        Reach out{reach_lights_.load(std::memory_order_relaxed), reach_share_.load(std::memory_order_relaxed)};
        for (int k = 0; k < 3; ++k)
            out.shadow_way[k] = reach_way_[k].load(std::memory_order_relaxed);
        return out;
    }
    uint32_t samples() const override { return shown_samples_.load(std::memory_order_relaxed); }
    uint32_t features() const override { return features_; }
    RaysMissing rays_missing() const override {
        if (device_ && device_->caps().backend == gpu::Backend::gl)
            return RaysMissing::backend;
        return rays_built_ ? RaysMissing::unsupported : RaysMissing::unbuilt;
    }
    void save_state(SinkState& out) const override {
        out = {};
        out.hold_whole_scale = hold_whole_scale_.load(std::memory_order_relaxed);
        out.exact_held = exact_held_;
        out.lighting_held_off = lighting_held_off_;
        out.shader_wait = shader_wait_.load(std::memory_order_relaxed);
        out.detail = detail_;
        out.effects = effects_;
        out.has_unfollowed = !following();
        out.scale = pending_scale_ ? pending_scale_ : scale_;
        out.display_width = pending_display_ ? pending_display_ : display_width_;
        out.height = height_;
        out.ui_scale = asked_ui_scale_;
        out.post = post_asked_;
        out.samples = asked_samples_;
        out.specialized = specialized_;
        out.exact_asked = exact_asked_;
        out.smooth_text = smooth_text_;
        out.smooth_cutouts = smooth_cutouts_;
        out.lighting_asked = lighting_asked_;
        out.shadows_asked = shadows_asked_;
        out.reflections_asked = reflections_asked_;
        out.fixed_draw_scale = fixed_draw_scale_;
        out.asked_resolution_ns = asked_resolution_ns_;
    }
    void restore_state(const SinkState& in) override {
        hold_whole_scale(in.hold_whole_scale);
        hold_exact_materials(in.exact_held);
        hold_lighting_off(in.lighting_held_off);
        (void)set_shader_wait(in.shader_wait);
        set_texture_detail(in.detail);
        set_effects(in.effects);
        if (in.has_unfollowed && !following()) {
            if (in.scale && in.scale != scale_)
                (void)set_scale(in.scale);
            if (in.display_width && in.height && in.display_width != display_width_)
                (void)set_aspect(in.display_width, in.height);
            if (in.ui_scale && in.ui_scale != asked_ui_scale_)
                (void)set_ui_scale(in.ui_scale);
            (void)set_post(in.post);
            if (in.samples && in.samples != asked_samples_)
                (void)set_samples(in.samples);
            (void)set_specialized_shaders(in.specialized);
            (void)set_exact_materials(in.exact_asked);
            (void)set_smooth_text(in.smooth_text);
            (void)set_smooth_cutouts(in.smooth_cutouts);
            (void)set_lighting(in.lighting_asked);
            (void)set_shadows(in.shadows_asked);
            (void)set_reflections(in.reflections_asked);
            if (in.fixed_draw_scale)
                (void)set_draw_scale(in.fixed_draw_scale);
            if (in.asked_resolution_ns)
                (void)set_dynamic_resolution(in.asked_resolution_ns);
        }
    }
    const char* backend_driver() const override { return device_ ? device_->caps().driver : ""; }
    sl_gpu_backend active_backend() const override {
        if (!device_)
            return SL_GPU_BACKEND_AUTO;
        return device_->caps().backend == gpu::Backend::gl ? SL_GPU_BACKEND_GL : SL_GPU_BACKEND_SDLGPU;
    }
    sl_render_texture_caps texture_caps() const override {
        const uint8_t bc = device_ && device_->caps().texture_bc ? 1u : 0u;
        // Keep unheld GX textures warm for 60 s at 30 fps (30 s at 60 fps) so intermittent CI4/CI8 textures
        // (explosions, UI prompts, dialogue icons) do not thrash create/destroy/pack-replace every second.
        return {0u, 1800u, 0u, bc, 1u, 0u};
    }
    void stats(sl_render_stats& out) const override {
        out.pipelines = made_.load(std::memory_order_relaxed);
        out.pipelines_warmed = warmed_.load(std::memory_order_relaxed);
        out.pipeline_lists_written = lists_written_.load(std::memory_order_relaxed);
        out.pipelines_specialized = specialized_made_.load(std::memory_order_relaxed);
        out.pipelines_specializing = specializing_.load(std::memory_order_relaxed);
        out.pipelines_specialized_warmed = specialized_warmed_.load(std::memory_order_relaxed);
        out.draws_specialized = draws_specialized_.load(std::memory_order_relaxed);
        out.draws_unspecialized = draws_unspecialized_.load(std::memory_order_relaxed);
        out.draws = draws_.load(std::memory_order_relaxed);
        out.draw_calls = draw_calls_.load(std::memory_order_relaxed);
        out.pipeline_binds = pipeline_binds_.load(std::memory_order_relaxed);
        out.buffer_binds = buffer_binds_.load(std::memory_order_relaxed);
        out.texture_binds = texture_binds_.load(std::memory_order_relaxed);
        out.storage_binds = storage_binds_.load(std::memory_order_relaxed);
        out.uniform_pushes = uniform_pushes_.load(std::memory_order_relaxed);
        out.gpu_waits = gpu_waits_.load(std::memory_order_relaxed);
        out.gpu_wait_ns = gpu_wait_ns_.load(std::memory_order_relaxed);
        out.presents_timed = presents_timed_.load(std::memory_order_relaxed);
        out.presents_over = presents_over_.load(std::memory_order_relaxed);
        out.gpu_present_ns = gpu_present_ns_.load(std::memory_order_relaxed);
        out.resolution_target_ns = resolution_target_ns_.load(std::memory_order_relaxed);
        out.draw_scale_changes = draw_scale_changes_.load(std::memory_order_relaxed);
        out.draw_scale = published_layout().draw_scale;
        out.mipmapped = mipmapped_.load(std::memory_order_relaxed);
        out.bloom_presents = bloom_presents_.load(std::memory_order_relaxed);
        out.occlusion_presents = occlusion_presents_.load(std::memory_order_relaxed);
        out.effects_unplaced = effects_unplaced_.load(std::memory_order_relaxed);
        out.normals_made = normals_made_.load(std::memory_order_relaxed);
        out.normals_missing = normals_missing_.load(std::memory_order_relaxed);
        out.shadow_presents = shadow_presents_.load(std::memory_order_relaxed);
        out.shadow_keyless = shadow_keyless_.load(std::memory_order_relaxed);
        out.shadow_casters = shadow_casters_.load(std::memory_order_relaxed);
        out.shadow_casters_unmade = shadow_casters_unmade_.load(std::memory_order_relaxed);
        out.reflect_presents = reflect_presents_.load(std::memory_order_relaxed);
        out.reflect_planeless = reflect_planeless_.load(std::memory_order_relaxed);
        out.reflect_batches = reflect_batches_.load(std::memory_order_relaxed);
        out.reflect_unmade = reflect_unmade_.load(std::memory_order_relaxed);
        out.reflect_screen_presents = reflect_screen_presents_.load(std::memory_order_relaxed);
        out.reflect_ray_presents = reflect_ray_presents_.load(std::memory_order_relaxed);
        out.hit_texture_layers = hit_texture_layers_.load(std::memory_order_relaxed);
        out.hit_textures_missed = hit_textures_missed_.load(std::memory_order_relaxed);
    }

  private:
    // Clear pipelines, by what they write.
    enum ClearKind : uint32_t { clear_color, clear_depth, clear_both, clear_kinds };

    // The texture a draw samples: its first binding's, when the mesh has texture coordinates and the texture is on
    // the device. Null otherwise: the draw is drawn untextured.
    const TextureMirror* draw_texture(const sl_draw_desc& d, const MeshMirror& mesh) const {
        if (d.texture_count == 0 || !d.textures[0].texture.id || mesh.layout.uv_format == no_uv)
            return nullptr;
        const TextureMirror& t = textures_[handle_index(d.textures[0].texture.id)];
        return t.texture ? &t : nullptr;
    }
    // Main thread: the texture a mirror's draws sample and its copies write. After a change of render scale a copy
    // target's is the one rescale_copy_target() made, holding what copies wrote since; for a draw prepared to bind a
    // texture's pack replacement (SamplerSet::replaced), the replacement; and for one prepared to bind its made
    // levels (SamplerSet::levels), those while they are in place, the texture itself once they are dropped.
    gpu::Texture* device_texture(const TextureMirror& t, bool replaced = false, bool levels = false,
                                 bool effect_dequant = false) const {
        if (!t.copy_target && !replaced && !levels && !effect_dequant)
            return t.texture;
        const ScaledCopy& c = scaled_copies_[handle_index(t.id)];
        if (c.id != t.id)
            return t.texture;
        if (t.copy_target && c.feedback_reading && c.feedback)
            return c.feedback;
        if (effect_dequant && !replaced && c.effect_dequant)
            return c.effect_dequant;
        gpu::Texture* const stand_in = levels ? c.levels : c.texture;
        return stand_in ? stand_in : t.texture;
    }
    bool has_effect_dequant(const TextureMirror& t) const {
        const size_t idx = handle_index(t.id);
        return idx < effect_dequant_ready_.size() &&
               std::atomic_ref<uint32_t>(effect_dequant_ready_[idx]).load(std::memory_order_acquire) == t.id;
    }
    // What stands in for the texture in a draw prepared now (stand_ins_): a pack's replacement, its swizzle then
    // RGBA's, or its made levels, with its own. Any thread.
    uint32_t stand_in(const TextureMirror& t) const {
        const uint64_t s = std::atomic_ref<uint64_t>(stand_ins_[handle_index(t.id)]).load(std::memory_order_acquire);
        return static_cast<uint32_t>(s) == t.id ? static_cast<uint32_t>(s >> 32) : uint32_t{stand_in_none};
    }
    uint32_t device_scale(const TextureMirror& t) const {
        const ScaledCopy& c = scaled_copies_[handle_index(t.id)];
        return t.copy_target && c.id == t.id ? c.scale : t.scale;
    }
    // A combiner draw keeps every set the mesh has, and its normal, binormal and tangent when it generates
    // coordinates or lights; another keeps color 0, and texture coordinates 0 when it is textured.
    static PipelineKey draw_key(const MeshMirror& mesh, const MaterialMirror& material, bool textured) {
        PipelineKey key = mesh.layout;
        if (!generates(mesh, material)) {
            key.normal_format = key.binormal_format = key.tangent_format = no_vector;
            key.normal_offset = key.binormal_offset = key.tangent_offset = 0;
        }
        if (material.combiner) {
            key.combiner = material.combiner_shader;
        } else {
            if (!textured) {
                key.uv_format = no_uv;
                key.uv_offset = 0;
            }
            key.color1_format = no_color;
            key.color1_offset = 0;
            for (uint32_t i = 0; i < extra_uvs; ++i) {
                key.uv_formats[i] = no_uv;
                key.uv_offsets[i] = 0;
            }
            // Only the combiner's shaders blend colors.
            key.vertex_blend = std::min(key.vertex_blend, uint8_t{1});
        }
        key.blend = material.blend;
        key.equation = material.equation;
        key.writes = material.writes;
        key.cull =
            (mesh.layout.primitive == SL_PRIMITIVE_TRIANGLES || mesh.layout.primitive == SL_PRIMITIVE_TRIANGLE_STRIP)
                ? material.cull
                : uint8_t{SL_CULL_NONE};
        key.depth = material.depth;
        return key;
    }
    // The guard on a sample's bias. Vulkan clamps a sample's bias to maxSamplerLodBias, which may be as low as 2,
    // and SDL_GPU does not report it. A combiner draw where a texture's bias passes ±2 samples every read by its
    // gradients, which the bias scales: its native shaders by ShaderVariant::gradients, the general one by the same
    // test of its block's biases (mesh_combiner.frag.hlsl).
    static constexpr float implicit_bias_limit = 2.0f;
    static constexpr uint32_t own_gradients = 1u << 16;
    static constexpr uint32_t own_floats = 1u << 17;
    static constexpr uint32_t own_pixel_lighting = 1u << 18;
    static constexpr uint32_t own_made_normals = 1u << 19;
    static constexpr uint32_t own_added_lights = 1u << 20;
    static constexpr uint32_t own_shadows_shift = 21, own_shadows = 7u << own_shadows_shift;
    static constexpr uint32_t own_smooth_text = 1u << 24;
    static constexpr uint32_t own_edges = 1u << 25;
    static constexpr uint32_t own_coverage = 1u << 26;
    static constexpr uint32_t own_reflects_shift = 27, own_reflects = 7u << own_reflects_shift;
    static constexpr uint32_t own_soft_particle = 1u << 30;
    static_assert(shadow_rays <= own_shadows >> own_shadows_shift, "a shadows level fits own_shadows");
    // A draw's own pipeline: its material's specialization, 0 with specialized shaders off, own_gradients where a
    // texture's bias passes the guard, own_floats while materials are drawn in floats, own_pixel_lighting while the
    // game's lights are summed at each pixel, where the material lights a channel, and own_made_normals there while
    // normals are made, for a mesh made without a normal that was given them. A draw that receives the added lights
    // (receives_lights) has own_added_lights, and own_pixel_lighting where its material lights no channel or the
    // game's lights are summed at each pixel or it receives shadows (else its vertices keep the console's lighting),
    // and own_made_normals where its mesh was given them. One that receives shadows (receives_shadows) has their level
    // in own_shadows, and where its material lights a channel it is lit at each pixel as the game's lights are; a
    // prelit one's lighting is as it would be without them. A text draw (SL_DRAW_TEXT) has own_smooth_text while text
    // is smoothed, but where a pack's replacement stands in for its first texture, whose page is not the game's grid of
    // glyphs. A draw in an edges view (edges_view) has own_edges. An opaque cutout's (MaterialMirror::cutout) has
    // own_coverage while cutouts are smoothed and the main target is multisampled, but for particles; only a key of the
    // main target takes it (specialized_key()). A reflective surface's first pass has its blend of the mirror in
    // own_reflects while reflections are on (reflects()), added where its pipeline is looked up.
    uint32_t own_pipeline(const sl_draw_desc& d, const MeshMirror& mesh, const MaterialMirror& material,
                          bool receives = false, uint32_t shadows = 0, bool edges = false,
                          uint32_t lighting = UINT32_MAX, bool coverage = false, bool is_sky = false) const {
        if (!specialized_ || material.specialization == 0)
            return 0;
        const uint32_t lit_flags = lighting == UINT32_MAX ? lighting_ : lighting;
        uint32_t own = material.specialization | (floats_ ? own_floats : 0u) | (edges ? own_edges : 0u);
        if (!is_sky) {
            if (receives) {
                // A material that lights a channel keeps the console's lighting at its vertices, unless per-pixel
                // lighting or shadows light it at each pixel: the added lights add to it at each pixel either way.
                own |= own_added_lights;
                if (!material.lit || (lit_flags & SL_LIGHTING_PER_PIXEL) || shadows)
                    own |= own_pixel_lighting;
                if (reads_made_normals(mesh, lit_flags) && mesh.normals)
                    own |= own_made_normals;
            } else if (((lit_flags & SL_LIGHTING_PER_PIXEL) || shadows) && material.lit) {
                own |= own_pixel_lighting;
                if (reads_made_normals(mesh, lit_flags) && mesh.normals)
                    own |= own_made_normals;
            }
            own |= shadows << own_shadows_shift;
        }
        if (smooth_text_ && (d.flags & SL_DRAW_TEXT) && !first_texture_replaced(d))
            own |= own_smooth_text;
        if (!is_sky && (coverage || (smooth_cutouts_ && samples_ > 1)) && material.cutout &&
            mesh.layout.primitive != SL_PRIMITIVE_PARTICLES)
            own |= own_coverage;
        for (uint32_t t = 0; t < d.texture_count; ++t)
            if (std::fabs(texture_bias(d.textures[t].sampler.lod_bias)) > implicit_bias_limit)
                return own | own_gradients;
        return own;
    }
    // Whether a pack's replacement stands in for the draw's first texture in a draw prepared now. Any thread.
    bool first_texture_replaced(const sl_draw_desc& d) const {
        if (!any_stand_in_.load(std::memory_order_acquire) || d.texture_count == 0 || !d.textures[0].texture.id)
            return false;
        const uint32_t kind = stand_in(textures_[handle_index(d.textures[0].texture.id)]);
        return kind == stand_in_pack || kind == stand_in_pack_levels;
    }
    // Whether a pack's replacement stands in for any bound texture of the draw. Any thread.
    bool any_texture_replaced(const sl_draw_desc& d) const {
        if (!any_stand_in_.load(std::memory_order_acquire) || !d.textures)
            return false;
        for (uint32_t t = 0; t < d.texture_count; ++t) {
            if (!d.textures[t].texture.id)
                continue;
            const uint32_t kind = stand_in(textures_[handle_index(d.textures[t].texture.id)]);
            if (kind == stand_in_pack || kind == stand_in_pack_levels)
                return true;
        }
        return false;
    }
    // A texture's bias as its draws apply it: the game's, with the texture detail's added (set_texture_detail).
    float texture_bias(float game) const { return detail_bias(game, detail_.lod_bias); }
    // Whether a draw of the mesh lit at each pixel takes made normals while they are made: a triangle mesh without
    // a normal of its own.
    bool reads_made_normals(const MeshMirror& mesh, uint32_t lighting = UINT32_MAX) const {
        const uint32_t lit_flags = lighting == UINT32_MAX ? lighting_ : lighting;
        return (lit_flags & SL_LIGHTING_MADE_NORMALS) && mesh.layout.primitive == SL_PRIMITIVE_TRIANGLES &&
               mesh.layout.normal_format == no_vector && mesh.layout.weights != key_terms;
    }
    // Whether frame's draw i receives the added lights, once its classes are made: lighting_ adds them, its view
    // bins them (lights_view), and it is of the world, a character or water, in a material that lights a channel,
    // or a triangle mesh in one that lights none whose stages read a channel. A mesh without a normal, its own or
    // made, takes its faces' (material_lowering.cpp, face_normal). Particles never do.
    bool receives_lights(const Frame& frame, uint32_t i, const MeshMirror& mesh, const MaterialMirror& material,
                         uint32_t lighting = UINT32_MAX, int known_world = -1) const {
        const uint32_t lit_flags = lighting == UINT32_MAX ? lighting_ : lighting;
        if (!has_dynamic_lights(lit_flags) || i >= frame.classes.size() || material.specialization == 0 ||
            mesh.layout.primitive == SL_PRIMITIVE_PARTICLES)
            return false;
        const uint32_t view = frame.draws[i].view.id - 1;
        if (view >= frame.view_count || (known_world >= 0 ? !known_world : !lights_view(frame.views[view])))
            return false;
        const uint32_t cls = frame.classes[i].cls;
        if (cls != SL_DRAW_CLASS_WORLD && cls != SL_DRAW_CLASS_CHARACTER && cls != SL_DRAW_CLASS_WATER)
            return false;
        return material.lit || (material.channel_count != 0 && mesh.layout.primitive == SL_PRIMITIVE_TRIANGLES);
    }
    // Whether a material's color covers what is behind it, wholly or by its alpha, so that a darker color leaves the
    // picture darker there: opaque, alpha, or an equation that adds its color, whole or by its alpha, to the picture's
    // times 0 or the rest of its alpha. On water, additive highlight/foam layers also dim in shadow.
    static bool covers(const MaterialMirror& material, uint8_t cls = SL_DRAW_CLASS_UNKNOWN) {
        if ((material.writes & SL_MATERIAL_NO_COLOR_WRITE) || ((material.fog >> 13) & 3) != SL_COMBINER_WRITE_VALUE)
            return false;
        if (material.blend != SL_BLEND_CUSTOM)
            return material.blend == SL_BLEND_OPAQUE || material.blend == SL_BLEND_ALPHA ||
                   (cls == SL_DRAW_CLASS_WATER && material.blend == SL_BLEND_ADD);
        const sl_blend_equation& e = material.equation;
        if (e.color_op != SL_BLEND_OP_ADD)
            return false;
        const bool src_alpha_or_one = e.color_src == SL_BLEND_FACTOR_ONE || e.color_src == SL_BLEND_FACTOR_SRC_ALPHA;
        const bool dst_covers = e.color_dst == SL_BLEND_FACTOR_ZERO || e.color_dst == SL_BLEND_FACTOR_INV_SRC_ALPHA ||
                                e.color_dst == SL_BLEND_FACTOR_INV_SRC_COLOR ||
                                (cls == SL_DRAW_CLASS_WATER && e.color_dst == SL_BLEND_FACTOR_ONE);
        return src_alpha_or_one && dst_covers;
    }
    // A shadow receiver's level, once its classes are made; 0 for none. Shadows are on, its flags have
    // receives_shadows, its view is of the world (lights_view), and its specialized material draws no particles. One
    // whose material lights a channel has the lit flag too, and the key light's share of its lighting is shadowed. One
    // whose material lights none, a prelit one, has its color darkened: its material covers what is behind it (covers),
    // and its clip rows are its view's, as a caster's are (casts), since its eye position is made from them.
    uint32_t receives_shadows(const Frame& frame, uint32_t i, const MeshMirror& mesh, const MaterialMirror& material,
                              uint32_t level = UINT32_MAX, int known_world = -1) const {
        const uint32_t sl = level == UINT32_MAX ? shadow_level_ : level;
        if (!sl || i >= frame.classes.size() || material.specialization == 0 ||
            mesh.layout.primitive == SL_PRIMITIVE_PARTICLES || !(frame.classes[i].flags & SL_DRAW_RECEIVES_SHADOWS))
            return 0;
        const sl_resolved_draw& d = frame.draws[i];
        const uint32_t view = d.view.id - 1;
        if (view >= frame.view_count || (known_world >= 0 ? !known_world : !lights_view(frame.views[view])))
            return 0;
        if (material.lit)
            return (frame.classes[i].flags & SL_DRAW_LIT) ? sl : 0;
        return covers(material, frame.classes[i].cls) &&
                       (anchor_column(raw(frame.views[view].anchor)) != SL_ANCHOR_STRETCH ||
                        anchor_column(raw(d.desc.anchor)) == SL_ANCHOR_CENTER)
                   ? sl
                   : 0;
    }
    // Whether frame's draw i casts, once its classes are made: shadows are on, its flags have casts_shadows, its view
    // is of the world, and its specialized material draws no particles and neither writes its own depth nor offsets it,
    // so its clip rows are its view's: in a stretched view, one anchored at the center.
    bool casts(const Frame& frame, uint32_t i, const MeshMirror& mesh, const MaterialMirror& material,
               uint32_t level = UINT32_MAX, int known_world = -1) const {
        const uint32_t sl = level == UINT32_MAX ? shadow_level_ : level;
        if (!sl || sl == shadow_rays || i >= frame.classes.size() || material.specialization == 0 ||
            mesh.layout.primitive == SL_PRIMITIVE_PARTICLES || material.depth_offset != 0.0f ||
            material.combiner_shader == combiner_writes_depth || !(frame.classes[i].flags & SL_DRAW_CASTS_SHADOWS))
            return false;
        const sl_resolved_draw& d = frame.draws[i];
        const uint32_t view = d.view.id - 1;
        return view < frame.view_count && (known_world >= 0 ? known_world != 0 : lights_view(frame.views[view])) &&
               (anchor_column(raw(frame.views[view].anchor)) != SL_ANCHOR_STRETCH ||
                anchor_column(raw(d.desc.anchor)) == SL_ANCHOR_CENTER);
    }
    // Whether frame's draw i is drawn into the blocker map, once its classes are made: as a caster would be, but a draw
    // of the world that occludes and casts nothing, prelit (DrawClass::occludes, shadows.hpp blocker_scale).
    bool blocks(const Frame& frame, uint32_t i, const MeshMirror& mesh, const MaterialMirror& material,
                uint32_t level = UINT32_MAX, int known_world = -1) const {
        const uint32_t sl = level == UINT32_MAX ? shadow_level_ : level;
        if (!sl || sl == shadow_rays || i >= frame.classes.size() || material.specialization == 0 ||
            mesh.layout.primitive == SL_PRIMITIVE_PARTICLES || material.depth_offset != 0.0f ||
            material.combiner_shader == combiner_writes_depth || !frame.classes[i].occludes ||
            frame.classes[i].layer != 0 || frame.classes[i].cls != SL_DRAW_CLASS_WORLD ||
            (frame.classes[i].flags & SL_DRAW_CASTS_SHADOWS))
            return false;
        const sl_resolved_draw& d = frame.draws[i];
        const uint32_t view = d.view.id - 1;
        return view < frame.view_count && (known_world >= 0 ? known_world != 0 : lights_view(frame.views[view])) &&
               (anchor_column(raw(frame.views[view].anchor)) != SL_ANCHOR_STRETCH ||
                anchor_column(raw(d.desc.anchor)) == SL_ANCHOR_CENTER);
    }
    // Whether frame's draw i is drawn in the mirror while reflections are on (its callers' check), once its classes
    // are made: its view is of the world, not drawn over it (SL_VIEW_OVER_SCENE, as a particle's sprite in the scene's
    // camera), and its specialized combiner material draws no particles and does not write its own depth; a reflective
    // draw with a plane (DrawClass::plane) is not, as the mirror is drawn about its plane. A glossy wall, reflective
    // with none, is.
    bool mirrored(const Frame& frame, uint32_t i, const MeshMirror& mesh, const MaterialMirror& material,
                  bool allow_plane = false, int known_world = -1) const {
        if (i >= frame.classes.size() || material.specialization == 0 || !material.combiner ||
            mesh.layout.primitive == SL_PRIMITIVE_PARTICLES || material.combiner_shader == combiner_writes_depth ||
            (!allow_plane && frame.classes[i].plane))
            return false;
        const uint32_t view = frame.draws[i].view.id - 1;
        return view < frame.view_count && (known_world >= 0 ? known_world != 0 : lights_view(frame.views[view])) &&
               !(frame.views[view].flags & SL_VIEW_OVER_SCENE);
    }
    // A draw's own pipeline in the mirror: unshadowed, without the added lights or the edges' moves, and without
    // coverage, as the mirror has one sample.
    uint32_t mirror_own(const sl_draw_desc& d, const MeshMirror& mesh, const MaterialMirror& material,
                        uint32_t lighting = UINT32_MAX) const {
        return own_pipeline(d, mesh, material, false, 0, false, lighting) &
               ~(own_coverage | own_shadows | own_added_lights | own_edges | own_reflects);
    }
    // The reflect mode of frame's draw i while reflections are on, its callers' check (reflect_mode()): the blend of
    // the mirror it takes (ShaderVariant::reflects), by its first pass's key, once its classes are made, and whether
    // it is rough (DrawClass::rough not 0; its roughness is its block's, reflect_shine_word): reflective
    // (SL_DRAW_REFLECTIVE) in a view of the world, a specialized combiner material's that writes its color, opaque,
    // or blending its color by its alpha; reflects_none for any other, which draws as it would without.
    uint32_t reflect_blend(const Frame& frame, uint32_t i, const MeshMirror& mesh, const MaterialMirror& material,
                           const PipelineKey& key, int known_world = -1) const {
        if (i >= frame.classes.size() || material.specialization == 0 || !material.combiner ||
            mesh.layout.primitive == SL_PRIMITIVE_PARTICLES || material.combiner_shader == combiner_writes_depth ||
            !(frame.classes[i].flags & SL_DRAW_REFLECTIVE) || (key.writes & SL_MATERIAL_NO_COLOR_WRITE))
            return reflects_none;
        const uint32_t view = frame.draws[i].view.id - 1;
        if (view >= frame.view_count || (known_world >= 0 ? !known_world : !lights_view(frame.views[view])))
            return reflects_none;
        const uint32_t rough = frame.classes[i].rough != 0 && frame.classes[i].rough < reflect_rough_steps ? 1u : 0u;
        if (key.blend == SL_BLEND_OPAQUE)
            return reflect_mode(reflects_opaque, rough);
        const bool water = frame.classes[i].cls == SL_DRAW_CLASS_WATER;
        const sl_blend_equation e = custom_equation(key.blend, key.equation);
        return e.color_op == SL_BLEND_OP_ADD && e.color_src == SL_BLEND_FACTOR_SRC_ALPHA &&
                       (e.color_dst == SL_BLEND_FACTOR_INV_SRC_ALPHA || (water && e.color_dst == SL_BLEND_FACTOR_ONE))
                   ? reflect_mode(reflects_blended, rough)
                   : uint32_t{reflects_none};
    }
    // Returns PipelineKey::shadows bits (0 = none) for effect-enhancement and/or soft-particle pipelines.
    uint8_t effect_pipeline_bits(const Frame& frame, uint32_t i, const MeshMirror& mesh, const MaterialMirror& material,
                                 const PipelineKey& key, int known_world = -1, uint32_t lighting = UINT32_MAX,
                                 uint32_t shadow_level = UINT32_MAX) const {
        const uint32_t lit_flags = lighting == UINT32_MAX ? lighting_ : lighting;
        const uint32_t sl = shadow_level == UINT32_MAX ? shadow_level_ : shadow_level;
        if (i >= frame.classes.size() || material.specialization == 0 || !material.combiner ||
            mesh.layout.primitive == SL_PRIMITIVE_PARTICLES || material.combiner_shader == combiner_writes_depth ||
            (key.writes & SL_MATERIAL_NO_COLOR_WRITE))
            return 0;
        const uint32_t view = frame.draws[i].view.id - 1;
        if (view >= frame.view_count || (known_world >= 0 ? !known_world : !lights_view(frame.views[view])))
            return 0;
        const DrawClass& dc = frame.classes[i];
        const uint8_t dc_efx = static_cast<uint8_t>(dc.effect_fx & key_effect_fx_mask);
        const bool can_soft = depth_samplable_ && dc.soft_particle && soft_particle_mode(key.blend, key.equation) != 0;
        if ((lit_flags & SL_LIGHTING_IMPROVED_EFFECTS) != 0 && dc_efx != 0) {
            const bool passthrough = !is_effect_hdr_blend(key.blend, key.equation);
            uint8_t bits = static_cast<uint8_t>(key_soft_particle | dc_efx);
            if (can_soft)
                bits |= key_effect_soft_depth;
            if (passthrough)
                bits |= key_effect_subtractive;
            if (!passthrough && (added_.data != nullptr || lighting != UINT32_MAX))
                bits |= key_effect_lights;
            if (!passthrough && sl != 0) {
                const bool ray_ok = sl == shadow_rays && (shadow_level != UINT32_MAX || rays_traced());
                const uint8_t esh = ray_ok ? uint8_t{2} : (sl != shadow_rays ? uint8_t{1} : uint8_t{0});
                bits |= static_cast<uint8_t>(esh << key_effect_shadow_shift);
            }
            return bits;
        }
        if ((lit_flags & SL_LIGHTING_ADDED) != 0 && can_soft)
            return key_soft_particle;
        return 0;
    }
    // Returns PipelineKey::shadows bits (0 = none, key_sky_enhance or key_sky_enhance_hd) for enhanced skybox draws.
    uint8_t sky_pipeline_bits(const Frame& frame, uint32_t i, const MeshMirror& mesh, const MaterialMirror& material,
                              const PipelineKey& key, int known_world = -1, uint32_t lighting = UINT32_MAX) const {
        const uint32_t lit_flags = lighting == UINT32_MAX ? lighting_ : lighting;
        if ((lit_flags & SL_LIGHTING_IMPROVED_EFFECTS) == 0 || i >= frame.classes.size() ||
            frame.classes[i].cls != SL_DRAW_CLASS_SKY || material.specialization == 0 || !material.combiner ||
            mesh.layout.primitive == SL_PRIMITIVE_PARTICLES || material.combiner_shader == combiner_writes_depth ||
            (key.writes & SL_MATERIAL_NO_COLOR_WRITE))
            return 0;
        const uint32_t view = frame.draws[i].view.id - 1;
        if (view >= frame.view_count || (known_world >= 0 ? !known_world : !lights_view(frame.views[view])))
            return 0;
        return any_texture_replaced(frame.draws[i].desc) ? key_sky_enhance_hd : key_sky_enhance;
    }
    // A caster's key: its pass's general key drawn opaquely into the maps, both faces (matching ray shadows and
    // preventing hollow shadows on open or single-sided geometry), and the draw's own pipeline unlit by pixels, as its
    // alpha test reads the channels the vertices light, and its textures read as the game reads them.
    static PipelineKey caster_key(PipelineKey key, uint32_t own) {
        key.target = shadow_target;
        key.blend = SL_BLEND_OPAQUE;
        key.equation = {};
        key.writes = 0;
        key.depth = 0;
        key.cull = SL_CULL_NONE;
        return specialized_key(key, own & ~(own_pixel_lighting | own_made_normals | own_added_lights | own_shadows |
                                            own_smooth_text | own_edges | own_coverage));
    }
    // A world caster's key: drawn into the shadow map with caster depth bias and the sunlit prelit-blocker discard
    // test against Pass 0's unbiased prelit depth, preserving the draw's own culling so single-sided doors and wall
    // panels facing away from the sun do not cast phantom shadows through hollow walls, while closed 3D objects and
    // double-sided cutouts keep casting solidly.
    static PipelineKey world_caster_key(PipelineKey key, uint32_t own) {
        const uint8_t cull = key.cull;
        key = caster_key(key, own);
        key.target = world_caster_target;
        key.cull = cull;
        return key;
    }
    // A blocker's key: a caster's into the blocker map, both of its faces drawn.
    static PipelineKey blocker_key(PipelineKey key, uint32_t own) {
        key = caster_key(key, own);
        key.target = blocker_target;
        key.cull = SL_CULL_NONE;
        return key;
    }
    // Pass 0 prelit pre-pass key: double-sided, unbiased depth-only (no blocker fragment shader).
    static PipelineKey prepass_key(PipelineKey key, uint32_t own) {
        key = caster_key(key, own);
        key.target = prepass_target;
        key.cull = SL_CULL_NONE;
        return key;
    }
    // A batch's key in the mirror: its first pass's general key and its own pipeline without the added lights,
    // shadows, edges, coverage or reflection (mirror_own()).
    static PipelineKey mirrored_key(PipelineKey key, uint32_t own) {
        key.target = mirror_target;
        return specialized_key(key, own);
    }
    // A reflective batch's key in the surface pass (17k.3): its first pass's general key drawn opaquely, and its own
    // pipeline unlit, unshadowed and without coverage, its surface written for the march at the roughness of its
    // reflect mode (reflect_mode()); its alpha test stays, so it covers what the main pass draws.
    static PipelineKey surface_key(PipelineKey key, uint32_t own, uint32_t reflects) {
        const bool relief = key.blend == SL_BLEND_OPAQUE && (own & own_made_normals) != 0;
        key.target = surface_target;
        key.blend = SL_BLEND_OPAQUE;
        key.equation = {};
        key.writes = 0;
        key.depth = 0;
        PipelineKey out = specialized_key(key, (own & ~(own_pixel_lighting | own_made_normals | own_added_lights |
                                                        own_shadows | own_smooth_text | own_coverage | own_reflects)) |
                                                   reflect_mode(reflects_surface, reflects >> 2) << own_reflects_shift);
        // Surface passes never use MSAA coverage (main-target only); reuse that key bit for surface relief normals.
        if (relief)
            out.shadows |= key_coverage;
        return out;
    }
    // The specialized key a pass's general key and a draw's own pipeline name.
    static PipelineKey specialized_key(PipelineKey key, uint32_t own) {
        key.specialization = static_cast<uint16_t>(own);
        key.shadows = static_cast<uint8_t>((own & own_shadows) >> own_shadows_shift);
        if ((own & own_coverage) && key.target == 0)
            key.shadows |= key_coverage;
        if (key.target == 0 || key.target == surface_target)
            key.shadows |= static_cast<uint8_t>(((own & own_reflects) >> own_reflects_shift) << key_reflects_shift);
        if ((own & own_soft_particle) && key.target == 0)
            key.shadows |= key_soft_particle;
        if (own & own_gradients)
            key.combiner |= combiner_gradients;
        if (own & own_floats)
            key.combiner |= combiner_floats;
        if (own & own_pixel_lighting)
            key.combiner |= combiner_pixel_lit;
        if (own & own_added_lights)
            key.combiner |= combiner_added_lights;
        if (own & own_smooth_text)
            key.combiner |= combiner_smooth_text;
        if (own & own_edges)
            key.combiner |= combiner_edges;
        if (own & own_made_normals) {
            key.normal_format = made_normal;
            key.normal_offset = 0;
        }
        return key;
    }

    // A draw's passes, with whether each writes the constant alpha (CombinerUniforms::fog's bit 12). A constant
    // alpha is written by ONE and ZERO; when the color blends by the source's alpha, the color is drawn first with
    // the combiner's alpha and its alpha masked, then the constant alone, opaque, where the color passed the depth
    // test: LEQUAL passes again at the depth the first pass left.
    struct DrawPass {
        PipelineKey key;
        bool constant = false;
    };
    static uint32_t draw_passes(const MeshMirror& mesh, const MaterialMirror& material, bool textured,
                                DrawPass (&out)[2]) {
        out[0] = {draw_key(mesh, material, textured), false};
        PipelineKey& key = out[0].key;
        if (!material.constant_alpha || (key.writes & SL_MATERIAL_NO_ALPHA_WRITE))
            return 1;
        out[0].constant = true;
        if (key.blend == SL_BLEND_OPAQUE)
            return 1;
        sl_blend_equation e = custom_equation(key.blend, key.equation);
        e.alpha_src = SL_BLEND_FACTOR_ONE;
        e.alpha_dst = SL_BLEND_FACTOR_ZERO;
        e.alpha_op = SL_BLEND_OP_ADD;
        const auto source_alpha = [](uint8_t f) {
            return f == SL_BLEND_FACTOR_SRC_ALPHA || f == SL_BLEND_FACTOR_INV_SRC_ALPHA;
        };
        key.blend = SL_BLEND_CUSTOM;
        key.equation = e;
        if ((key.writes & SL_MATERIAL_NO_COLOR_WRITE) || (!source_alpha(e.color_src) && !source_alpha(e.color_dst)))
            return 1;
        out[1] = out[0];
        out[0].constant = false;
        out[0].key.writes |= SL_MATERIAL_NO_ALPHA_WRITE;
        out[1].key.blend = SL_BLEND_OPAQUE;
        out[1].key.equation = {};
        out[1].key.writes |= SL_MATERIAL_NO_COLOR_WRITE;
        return 2;
    }
    // The key's pipeline, or null when it was never made or making it failed; for a specialized key, also while it
    // is not made yet. The main thread, and the preparation's under change_lock_.
    gpu::GraphicsPipeline* find_pipeline(const PipelineKey& key) const;
    // Game thread: claims a slot for the key unless the table has it; make_claimed() makes what was claimed, on the
    // workers when there is more than one, and returns how many it made. A draw's claim (`drawn`, all but the list's
    // at init) marks the slot drawn.
    void claim_pipeline(const PipelineKey& key, bool drawn = true);
    uint32_t make_claimed();
    // Game thread, in a submit or at init: claims a slot for a specialized key unless the table has it, used at once
    // with no pipeline, and notes it in special_claimed_ for the job the submit queues, or for init to hold. Refused
    // while fewer than a quarter of the table's slots are free: the general pipelines keep that room. `drawn` as
    // claim_pipeline's.
    void claim_specialized(const PipelineKey& key, bool drawn = true);
    // The most keys a start takes from the pipeline list, and a write keeps of those no draw of the run claimed: half
    // the table, so a run always has room for pipelines its list lacks, and keys no run draws any more leave the list.
    uint32_t list_budget() const { return pipeline_slots_ / 2; }
    // A job of special_jobs_ makes a specialized slot's pipeline from its record's native shaders, holding
    // change_lock_ shared. A slot whose state and modules an entry being made has waits on it: its maker fills it.
    struct SpecialJob {
        GpuSink* sink;
        uint32_t slot;
    };
    static void make_specialized_job(void* job);
    void make_specialized(uint32_t slot);
    // Queues a job for each of the slots and forgets them; with the shader wait on, returns once every job queued
    // is done. The caller does not hold change_lock_: a job run on its thread takes it.
    void queue_specialized(Vector<uint32_t>& slots);
    // Game thread: a Specialization found or added, as PipelineKey::specialization has it; 0 when the table is
    // full. A material's at its create, and a pipeline list's at init.
    uint16_t find_specialization(const Specialization& special);
    // A specialized key's variant: the bits of the key and the sink its native modules depend on. Any thread.
    ShaderVariant shader_variant(const PipelineKey& key, const Specialization& special) const;
    struct NativeShaderData {
        Vector<uint8_t> bytes;
        material_ir::Bindings bindings{};
        uint32_t format = 0;
        const char* entry = "main";
    };
    struct NativePair {
        NativeShaderData vertex, fragment;
    };
    bool supports_native_shaders() const {
        const gpu::Caps& caps = device_->caps();
        return (caps.shader_formats & (gpu::shader_spirv | gpu::shader_msl)) != 0 ||
               ((caps.shader_formats & (gpu::shader_glsl | gpu::shader_essl)) != 0 &&
                (caps.render_features & gpu::feature_native_materials) != 0) ||
               caps.shader_cross;
    }
    bool native_uses_msl() const {
        const gpu::Caps& caps = device_->caps();
        return (caps.shader_formats & gpu::shader_spirv) == 0 && (caps.shader_formats & gpu::shader_msl) != 0;
    }
    bool native_uses_glsl() const {
        const gpu::Caps& caps = device_->caps();
        return (caps.shader_formats & (gpu::shader_spirv | gpu::shader_msl)) == 0 &&
               (caps.shader_formats & (gpu::shader_glsl | gpu::shader_essl)) != 0;
    }
    sl_result write_native_program(const material_ir::Program& program, NativeShaderData* out) const;
    // Under native_lock_: the id of a module with these bytes, 1 + its index, found or added with no reference;
    // 0 when out of memory.
    uint32_t intern_module(const NativeShaderData& module);
    // Under native_lock_: stores native entry `entry` (1 + its index; 0: none, its draws keep the general shader)
    // in a slot whose job is done, borrowing it, and ends the slot's pending.
    void fill_specialized(PipelineSlot& slot, uint32_t entry);
    // A slot gives its entry back; the last one releases the pipeline and drops its modules. Under native_lock_, or
    // with change_lock_ held alone.
    void release_native(PipelineSlot& slot);
    // Logs, once a record, that its native shaders could not be made. Under native_lock_.
    void log_unmade(uint16_t record, const ShaderVariant& variant, const char* why);
    gpu::Shader* create_native_shader(const NativeShaderData& module, gpu::ShaderStage stage) const;
    // Main thread: whether draws take specialized pipelines, from the next present. The first time they are on,
    // the slots warm_pipelines() held are queued, once change_lock_ is let go.
    void use_specialized(bool on);
    // Main thread: whether specialized pipelines draw their materials in floats, from the next present, as
    // use_specialized() changes its choice.
    void use_floats(bool on);
    // As use_floats, for lighting_.
    void use_lighting(uint32_t flags);
    // As use_floats, for smooth_text_.
    void use_smooth_text(bool on);
    // As use_floats, for smooth_cutouts_.
    void use_smooth_cutouts(bool on);
    // Turns shadows to a level (sl_shadows), with their maps; off where the device takes no native shader or the
    // maps cannot be made. Main thread.
    void use_shadows(uint32_t level);
    // As use_shadows, for reflections_.
    void use_reflections(uint32_t mode);
    // A key's pipeline, null when it cannot be made. A specialized key's with `native`'s modules, which it must give.
    // Any thread.
    gpu::GraphicsPipeline* create_pipeline(const PipelineKey& key, const NativePair* native = nullptr) const;
    // Small direct-mapped sampler cache for a run of lookups in prepare_view().
    struct LastSampler {
        SamplerKey keys[32];
        gpu::Sampler* samplers[32] = {};
        uint32_t valid = 0;
    };
    static uint32_t hash_sampler_key(const SamplerKey& key) {
        static_assert(sizeof(SamplerKey) <= 32 && sizeof(SamplerKey) % 4 == 0);
        uint64_t a = 0, b = 0;
        if constexpr (sizeof(SamplerKey) >= 16) {
            std::memcpy(&a, &key, 8);
            std::memcpy(&b, reinterpret_cast<const uint8_t*>(&key) + 8, 8);
        } else {
            std::memcpy(&a, &key, sizeof(SamplerKey));
        }
        uint64_t h = (a ^ 0x9e3779b97f4a7c15ull) * 0xbf58476d1ce4e5b9ull ^ (b * 0x94d049bb133111ebull);
        if constexpr (sizeof(SamplerKey) > 16) {
            uint64_t c = 0;
            std::memcpy(&c, reinterpret_cast<const uint8_t*>(&key) + 16, sizeof(SamplerKey) - 16);
            h = (h ^ c) * 0x94d049bb133111ebull;
        }
        return static_cast<uint32_t>(h ^ (h >> 32));
    }
    gpu::Sampler* find_sampler(const SamplerKey& key, LastSampler& last) const {
        const uint32_t slot = hash_sampler_key(key) & 31u;
        if ((last.valid & (1u << slot)) && key == last.keys[slot])
            return last.samplers[slot];
        gpu::Sampler* s = find_sampler(key);
        last.keys[slot] = key;
        last.samplers[slot] = s;
        last.valid |= uint32_t{1} << slot;
        return s;
    }
    // A texture's binding in a draw prepared now: its sampler, null when none is made, and what stands in for it,
    // stand_in_none where the draw binds the texture itself. The texture detail's sampler (detail_key) where it is
    // made; until the next submit makes it, the game's, with the texture itself in place of its made levels.
    struct TextureBinding {
        gpu::Sampler* sampler;
        uint32_t stand_in;
        gpu::Sampler* copy_linear = nullptr;
    };
    TextureBinding texture_binding(const TextureMirror& t, const sl_sampler_desc& desc, LastSampler& last,
                                   bool stand_ins) const {
        uint32_t kind = stand_ins ? stand_in(t) : uint32_t{stand_in_none};
        if (kind == stand_in_levels && desc.min_filter == SL_FILTER_NEAREST)
            kind = stand_in_none; // its first level alone: the texture itself
        const SamplerKey key = sampler_key(desc);
        const auto copy_linear_for = [&](gpu::Sampler* chosen) -> gpu::Sampler* {
            if (!t.copy_target)
                return nullptr;
            if (key.min_filter != SL_FILTER_NEAREST && key.mag_filter != SL_FILTER_NEAREST)
                return chosen;
            SamplerKey lin = key;
            lin.min_filter = SL_FILTER_LINEAR;
            lin.mag_filter = SL_FILTER_LINEAR;
            gpu::Sampler* s = find_sampler(lin, last);
            return s ? s : linear_sampler_;
        };
        if (kind == stand_in_none && detail_.anisotropy < 2) {
            gpu::Sampler* const sampler = find_sampler(key, last);
            return {sampler, kind, copy_linear_for(sampler)};
        }
        const SamplerKey detail = detail_key(key, kind, detail_.anisotropy);
        gpu::Sampler* sampler = find_sampler(detail, last);
        if (!sampler && !(detail == key)) {
            if (kind == stand_in_levels)
                kind = stand_in_none;
            sampler = find_sampler(key, last);
        }
        return {sampler, kind, copy_linear_for(sampler)};
    }
    // A combiner draw's texture bindings, slot by slot: the draw's texture and sampler where the texture is on the
    // device, the white texture elsewhere, and each texture's Swizzle. False when a sampler is missing: the draw is
    // skipped.
    bool combiner_bindings(const sl_draw_desc& d, SamplerSet& out, uint32_t (&sizes)[SL_DRAW_MAX_TEXTURES],
                           uint32_t& swizzles, LastSampler& last, bool stand_ins) const;
    // The white texture and its sampler, for the slots a combiner draw does not bind.
    bool create_white();
    // The main target's textures at a size: each one, or none.
    struct Targets {
        gpu::Texture* color = nullptr;
        gpu::Texture* depth = nullptr;
        gpu::Texture* motion = nullptr;
        gpu::Texture* color_ms = nullptr;
        gpu::Texture* motion_ms = nullptr;
        gpu::Texture* depth_color = nullptr;
        gpu::Texture* depth_color_ms = nullptr;
        gpu::Texture* cover = nullptr;
        gpu::Texture* cover_ms = nullptr;
        gpu::Texture* effects_hdr = nullptr;
        gpu::Texture* effects_hdr_ms = nullptr;
    };
    // The most samples a pixel, of 8, 4 and 2 and not above those asked for, that every format of the main target
    // takes, its color in format; 1 when it takes none of them.
    uint32_t supported_samples(uint32_t asked, gpu::Format format) const;
    // Init's end: features_, the backend's declared features whose parts were made, with what each lacks logged.
    void find_features(bool post_made, bool effects_made);
    // Sets the count that targets, clears and pipelines are made at from here on, and how depth copies read the
    // depth at it. At init, and in a change, alone under change_lock_.
    void use_samples(uint32_t samples);
    // Whether the main target takes the cover at that many samples, with the occlusion on.
    bool can_cover(uint32_t samples) const {
        return cover_format_ && (samples == 1 || device_->supports_samples(cover_format, samples));
    }
    bool can_effects_hdr(uint32_t samples) const {
        return effects_hdr_format_ && (samples == 1 || device_->supports_samples(effects_hdr_format, samples));
    }
    void remake_pipelines();
    bool create_targets(uint32_t width, uint32_t height, Targets& out);
    Targets targets() const {
        return {color_,          depth_, motion_,   color_ms_,    motion_ms_,     depth_color_,
                depth_color_ms_, cover_, cover_ms_, effects_hdr_, effects_hdr_ms_};
    }
    void set_targets(const Targets& t);
    void release(const Targets& t);
    // At init: makes the general pipelines the list at list_path_ names, and claims its specialized ones, held in
    // special_listed_ until specialized shaders first turn on. The specialized tables are set up before.
    void warm_pipelines();
    // Writes the keys of every pipeline made, and of every specialized one not failed, to list_path_, when they
    // differ from what warm_pipelines() read or the last write wrote. At shutdown, the writer stopped.
    void save_pipelines();
    // After the device is made from the cache file read (`read`, `file`): keeps cache_path_ while the device has a
    // pipeline cache, and logs a file it left out, which the next save writes anew.
    void take_pipeline_cache(sl_result read, const PipelineCacheFile& file);
    // Copies the device's pipeline cache out and writes it to cache_path_, when the device made a pipeline since the
    // last save and the data differs from the file's, warning of the run's first failure. The writer's worker during
    // the run, sl_render_save_pipelines' thread and the destroying thread at shutdown, one at a time.
    sl_result save_cache();
    static void save_cache_job(void* sink);
    // The records of a list write: table 0's and table 1's counts.
    struct ListCounts {
        uint32_t specializations = 0;
        uint32_t keys = 0;
    };
    // The inserting thread: copies the keys of every general pipeline made and every specialized one not failed
    // into list_records_, first those a draw of the run claimed, then the others while the list holds fewer than
    // list_budget(), each group in slot order, and the specializations those name, in the order first named, into
    // list_specials_, and counts the list current.
    ListCounts copy_list();
    // Writes the records of list_specials_ and list_records_ to list_path_, counting the write or warning of the
    // run's first that fails. The writer's worker during the run, the destroying thread at shutdown.
    sl_result write_list(const ListCounts& counts);
    static void write_list_job(void* sink);
    // A clear of `kind`, into a color target of `format`, with the main target's depth or none.
    gpu::GraphicsPipeline* create_clear_pipeline(ClearKind kind, gpu::Format format, bool depth);
    // Main thread: the 2D layer's color clear into a window image of the format, made when first needed. Null when
    // it cannot be made.
    gpu::GraphicsPipeline* layer_clear(gpu::Format format);
    // Main thread: the key's sampler, or null. Game thread: makes the key's sampler unless the table has it.
    gpu::Sampler* find_sampler(const SamplerKey& key) const;
    void claim_sampler(const SamplerKey& key);
    // Fills new buffers with data, or zeros where data is null, and submits the copy. Game thread.
    // A draw's mesh: a pooled one's mirror, or the frame's own from its slot. no_mesh_ when there is none.
    const MeshMirror& mesh_mirror(const Frame& frame, sl_mesh mesh) const {
        if (!is_frame_mesh(mesh.id))
            return meshes_[handle_index(mesh.id)];
        const FrameMeshes& s = frame_meshes_[frame.slot];
        return mesh.id <= s.count ? s.meshes[mesh.id - 1] : no_mesh_;
    }
    void mirror_frame_meshes(const Frame& frame);
    // A draw's mesh: its morphed mirror when the frame morphs it (morph_frame), else mesh_mirror's.
    const MeshMirror& draw_mirror(const Frame& frame, uint32_t draw) const {
        const MorphSlot& s = morph_slots_[frame.slot];
        if (s.count && s.draw_mirrors[draw])
            return s.mirrors[s.draw_mirrors[draw] - 1];
        return mesh_mirror(frame, frame.draws[draw].desc.mesh);
    }
    // Game thread: the frame's morphed draws, each mesh and weights once, at places in the slot's buffer. Nothing when
    // the frame gives no weights.
    void morph_frame(const Frame& frame);
    // The frame's morphs into its slot's buffer, once a frame, before anything draws it. Main thread.
    void run_morphs(gpu::CommandBuffer* cmd, const Frame& frame);
    // The present's ray draws of meshes the frame morphs given their morphs (RayDraw::morph), and the buffer
    // run_morphs fills; null when the frame morphs none. Main thread.
    gpu::Buffer* ray_morphs(const Frame& frame);
    // Preparation worker: a frame's copies, in one command buffer and copy pass begun by the first that has something
    // to copy, and submitted by prepare after the last.
    struct WorkerCopy {
        gpu::CommandBuffer* cmd = nullptr;
        gpu::CopyPass* pass = nullptr;
    };
    gpu::CopyPass* worker_pass(WorkerCopy& copy);
    bool upload_frame_meshes(const Frame& frame, WorkerCopy& copy);
    void frame_meshes_lost(const Frame& frame);
    void copy_previous_made(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame);
    bool upload_refs(const Frame& frame, WorkerCopy& copy);
    void refs_lost(const Frame& frame, const char* problem);
    // The frame's transforms up, when it has a skinned draw or, with rays, the scene of rays skins one.
    void copy_transforms(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current,
                         bool rays = false);
    bool finish_presents();
    // A present's drawing, and a frame's drawn unpresented, into the main target, in cmd, null when it cannot be
    // drawn: the staged copies, the views up to `views` and their copies, then the fenced submit, numbered with
    // the presents. Only a presented frame copies its pair's made previous vertices. A present held for the bound
    // window's present (hold) is not submitted: it is held_, its main pass still to be recorded. Holding
    // draw_mutex_.
    void draw_main(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current, uint32_t views,
                   bool presented, bool hold = false);
    // The main pass draw_main kept (main_pass_), recorded in cmd: into image, a window's image of width x height
    // pixels that shows the target pixel for pixel (draws_straight), or with none into the main target. Its views,
    // each with its clear and its copies, and the first view's clear as the pass's load op where it clears the
    // whole target. False when its first pass could not begin, so nothing was recorded. Holding draw_mutex_.
    bool record_main_pass(gpu::CommandBuffer* cmd, gpu::Texture* image, uint32_t width, uint32_t height);
    // Whether the held pass may draw straight into image, a window's image of width x height pixels: the target at its
    // ceiling, one sample a pixel, in the image's format, shown through no post effect at the image's top left, and
    // with a larger image no motion vectors and a depth of its size made.
    bool draws_straight(gpu::Texture* image, uint32_t width, uint32_t height, gpu::HdrMode hdr);
    // Submits the held command buffer, its main pass recorded into the main target first if still to be, as the
    // present's own submit, and completes the present's bookkeeping. False when the submit failed. Holding
    // draw_mutex_.
    bool submit_present();
    // Whatever else takes draw_mutex_ first draws the present still to be drawn, into the main target in a command
    // buffer of its own on its own thread, so the GPU runs the work in the order it was asked for and nothing finds
    // the main target missing its pass.
    void flush_pending() {
        if (!pending_.current)
            return;
        const Pending p = pending_;
        pending_ = {};
        draw_main(device_->acquire_command_buffer(), p.frame, *p.current, p.views, true, false);
    }
    // Draws the present's pass again into the main target, which a pass drawn straight into a window's image left
    // unwritten, in a command buffer of its own (main_stale_). Holding draw_mutex_.
    void replay_main();
    // Whether a matched frame mesh's previous vertices are ones the presenter made, a particle set's records or a
    // regrouped 2D mesh's vertices, rather than the previous frame's own (sl_resolved_frame.previous_frame_meshes):
    // those are copied for the pair (copy_previous_made()). Main thread, with layer_previous_.
    bool made_previous(const sl_resolved_frame& r, uint32_t i) const {
        const auto at = reinterpret_cast<uintptr_t>(r.previous_frame_meshes[i].vertices);
        const auto base = reinterpret_cast<uintptr_t>(layer_previous_->mesh_data.data());
        return at < base || at - base >= layer_previous_->mesh_data.size();
    }
    // Main thread: what a mesh of the frame presented last blends from, as vertex buffer 1. A frame mesh that matched
    // blends from the previous frame's, in that frame's slot; one that did not, and a pooled mesh, from its own.
    // One whose previous vertices the presenter made, as a matched particle set's, blends from those copied for the
    // pair.
    gpu::BufferBinding previous_vertices(const MeshMirror& mesh) const {
        const gpu::BufferBinding own{mesh.vertices, mesh.vertex_offset};
        const sl_resolved_frame& r = layer_frame_;
        const uint32_t i = mesh.id - 1;
        if (!mesh.layout.vertex_blend || !layer_previous_ || i >= r.frame_mesh_count ||
            r.frame_mesh_snaps[i] != SL_SNAP_NONE || !r.previous_frame_meshes[i].vertices)
            return own;
        if (made_previous(r, i))
            return previous_made_.ready ? gpu::BufferBinding{previous_made_.data, mesh.vertex_offset} : own;
        const FrameMeshes& s = frame_meshes_[layer_previous_->slot];
        if (s.count == 0)
            return own;
        const auto* vertices = static_cast<const uint8_t*>(r.previous_frame_meshes[i].vertices);
        return {s.data, static_cast<uint32_t>(vertices - layer_previous_->mesh_data.data())};
    }
    // Stages a retained mesh's vertices and indices for the copies to its ranges, zeros after them, its made
    // normals, when it has them, for the copy to its vertices' place in their companion, and its weights, when it has
    // them, for the copy to its range of weights, zeros where weights is empty. Game thread.
    bool stage_mesh(const MeshMirror& m, const void* vertex_data, uint32_t vertex_bytes, const void* index_data,
                    uint32_t index_bytes, const Vector<float>& normals, const Vector<float>& weights);
    // Stages size bytes of data for the copy to the start of buffer, dropped with the mesh id's. Game thread.
    bool stage_buffer(uint32_t id, gpu::Buffer* buffer, const void* data, uint32_t size);
    // A new scene of rays, logged and null when it cannot be made. Init or game thread.
    RayScene* make_rays();
    // Feeds a retained mesh made to the scene of rays the game thread feeds, if any. Game thread.
    void feed_ray_mesh(uint32_t id, const Mesh& mesh, const void* vertices, const void* indices,
                       const uint32_t* term_starts, const sl_mesh_term* terms);
    // Keeps a texture made's alpha for rays (ray_masks_), and gives it to the scene of rays the game thread feeds, if
    // any. Game thread.
    void keep_ray_mask(uint32_t id, const Texture& texture, const void* data);
    // At a frame: destroys a scene of rays the main thread gave up, and makes one from every live mesh when they are
    // wanted and the game thread feeds none, for the main thread to take. Game thread.
    void feed_rays(const Resources& resources);
    // At a present or unpresented draw: takes the scene of rays the game thread made, and gives it up once no longer
    // wanted and no build of it is recorded unsubmitted. Holding draw_mutex_.
    void take_rays();
    // A scene of rays readied for receivers to trace: its top level of no instances built in a command buffer of its
    // own, so that the receivers of the present that first builds it trace that build, as at every present after.
    // Init or main thread.
    void ready_rays(RayScene& scene);
    // How a drawn draw's material covers what is behind it, for its ray mask: blended, cut out by an alpha test or
    // cutoff as its recipe, texture and mesh make it (cutout_cover), or opaque.
    RayCover ray_cover(const sl_draw_desc& d) const;
    // A tested cut-out draw's record (render/ray_cutouts.hpp), from the current frame's values.
    CutoutRecord cutout_record(const sl_resolved_frame& frame, const RayDraw& r) const;
    // A placed draw's hit record (render/hit_records.hpp), from the current frame's values: its texture's layer where
    // its small copy is ready or recorded in the command buffer being recorded, else none.
    HitRecord hit_record_of(const sl_resolved_frame& frame, const RayDraw& r) const;
    // Stages a mesh's vertices, or with terms its weights buffer's rows, then its morph targets' position deltas and
    // normal deltas, three floats an element (a vertex, or a term), for the copy to its morph buffer. Game thread.
    bool stage_morph(const MeshMirror& m, const void* data, uint32_t data_bytes, uint32_t elements,
                     const float* positions, const float* normals);
    // A range of size bytes at a multiple of align in one of the pool's shared buffers, adding one when none has
    // room. Null when no buffer can be made. Game thread.
    SharedBuffer* place(PoolKind kind, uint32_t key, uint32_t size, uint32_t align, uint32_t& offset);
    // Gives back a range placed in block, free once the presents that could draw it have completed, and releases the
    // block when it is left with no mesh and is not its pool's only one. Game thread.
    void give_back(SharedBuffer* block, uint32_t offset, uint32_t size);
    // Stages a new texture's levels, total bytes, from a texture's data, converted to format, or zeros where data is
    // null, for the copies to made. id: the texture's handle id, or 0 for the sink's own. Game thread, or init.
    bool stage_texture(uint32_t id, gpu::Texture* made, const Texture& texture, gpu::Format format, uint32_t total,
                       const void* data);
    // Grows the staged bytes by bytes rounded up to level_alignment, where the next resource's start. False past
    // 4 GiB or out of memory. Holding staged_.mutex.
    bool grow_staged(uint64_t bytes);
    // Drops the staged copies of the texture or mesh id, which is being destroyed. Game thread.
    void drop_staged(uint32_t id, bool texture);
    // Drops the staged copies into the ray-input buffers of rays, which is being destroyed. Game thread.
    void drop_staged(const RayScene& rays);
    // Records the staged copies in a copy pass at cmd's start, through the kept transfer buffer or, past its most, one
    // of their own, then the hits' small copies of the textures. False when the staged copies cannot be, the pass
    // possibly part recorded: the copies stay staged. Main thread.
    bool record_staged(gpu::CommandBuffer* cmd);
    // record_staged's copies, holding staged_.mutex.
    bool record_uploads(gpu::CommandBuffer* cmd);
    // The reflections' small copies of the textures (render/hit_textures.hpp, M6 step 17m.1), while reflections are
    // rays: each texture made since gets a layer of the array and its copy is queued, those live when they turned on
    // at once (feed_hits); the copies queued are recorded after the staged ones, their array made, or made again
    // twice as deep with its layers copied, first (record_hit_copies); and once recorded each layer stands for its
    // texture in the hit records draw_main makes after it, in that command buffer, and, once it is submitted, after
    // (staged_done; not submitted, the copy is recorded again). A texture destroyed frees its layer, and its copy goes;
    // reflections not rays, every layer, and the array at the next command buffer.
    void feed_hits();
    void queue_hit_copy(TextureMirror& t);           // game thread, holding staged_.mutex
    void record_hit_copies(gpu::CommandBuffer* cmd); // main thread, holding staged_.mutex
    // After record_staged: once its command buffer is submitted, the copies it recorded are removed and those staged
    // since move to the front, and the replacements none of whose copies are left stand in for their textures; when
    // it is not, they stay for the next. Main thread, under draw_mutex_.
    void staged_done(bool submitted);
    // The bytes a texture's levels take staged in format, each level_alignment bytes apart.
    static uint64_t upload_bytes(gpu::Format format, const Texture& texture);
    // Clears the main target to black and far depth.
    bool clear_target();
    // Draws a clear with a clear pipeline over the pass's viewport and scissor.
    void draw_clear(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, gpu::GraphicsPipeline* pipeline, float depth,
                    const sl_vec4& color);
    // The depth color's attachment, from load: resolved, and its samples kept, only when the frame has copies (keep),
    // the one thing that reads it.
    gpu::ColorAttachment depth_color_attachment(gpu::LoadOp load, bool keep, bool cycle, float depth = 1.0f) const {
        if (keep)
            return main_attachment(depth_color_, depth_color_ms_, load, true, cycle, {depth, 0.0f, 0.0f, 0.0f});
        return {depth_color_ms_, 0, 0, load, gpu::StoreOp::dont_care, {depth, 0.0f, 0.0f, 0.0f}, nullptr, cycle, false};
    }
    // Begins the frame's pass on the main target, or into image with image_depth: from black and far depth when
    // first, or the first view's clear where it is the load op (load_view_), otherwise from what it holds. When the
    // frame has copies, which read the target between passes, what each pass draws is kept for the next: its depth,
    // and its samples when multisampled.
    gpu::RenderPass* begin_main_pass(gpu::CommandBuffer* cmd, bool first, bool keep, gpu::Texture* image = nullptr,
                                     gpu::Texture* image_depth = nullptr);
    struct MainPassState;
    gpu::RenderPass* begin_effects_hdr_pass(gpu::CommandBuffer* cmd, bool clear, bool keep);
    bool flush_effects_hdr(gpu::CommandBuffer* cmd, MainPassState& ps, bool resume_main);
    void ensure_effect_dequant(TextureMirror& t);
    bool improved_effects_wanted() const {
        return effects_probe_.load(std::memory_order_relaxed) || (lighting_chosen_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0;
    }
    void feed_improved_effects(const Resources& resources);
    bool stage_effect_texture(uint32_t id, gpu::Texture* made, uint32_t width, uint32_t height, uint32_t mips,
                              const Vector<uint16_t>& half_texels);
    gpu::GraphicsPipeline* main_zprepass_pipeline(const MeshMirror& mesh, uint8_t cull, bool depth_only = false);
    void draw_soft_depth(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current, uint32_t views,
                         const PreparedDraws& prepared);
    void draw_effect_volume(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current,
                            uint32_t views, const PreparedDraws& prepared, const Mapping& map);
    // Runs a copy that passed the checks, outside any pass, from its source moved right by offset logical pixels.
    // Main thread.
    void run_copy(gpu::CommandBuffer* cmd, const sl_copy_desc& copy, const Place& copied, const Mapping& map);
    bool apply_target(uint32_t scale, uint32_t display_width, uint32_t target_width, uint32_t target_height,
                      uint32_t asked_samples, gpu::Format format, bool asked_covers, bool asked_effects_hdr);
    // The render scale, display width and target that follow a window (WindowSystem::followed): the window's aspect
    // ratio while widescreen, the scale its settings ask for (window_scale, render/place.hpp), and at the render
    // scale 0 or with supersampling the window's box or a whole multiple of it (followed_target), else the whole
    // scale's target, as while the goldens library holds the whole scale. All stay as they are for a window that
    // never had a size.
    void follow(const WindowSystem::Followed& window, uint32_t* scale, uint32_t* display_width,
                TargetSize* target) const;
    // The widest display at a render scale: the logical width plus the even number of columns that fit.
    uint32_t widest(uint32_t scale) const { return width_ + (max_size / scale - width_) / 2 * 2; }
    // The display width a window of a size in pixels asks for: its aspect ratio's while widescreen, held to the
    // widest at render scale 1, and the logical width otherwise. Any thread.
    uint32_t window_columns(uint32_t width, uint32_t height, bool widescreen) const;
    // True while the main target follows a window. Main thread.
    static bool following() {
        const WindowSystem* windows = window_system();
        return windows && windows->followed(nullptr);
    }
    // The display as the latest present left it, for a view's place (render/place.hpp), at a UI scale.
    Display display(uint32_t ui_scale) const { return {width_, height_, display_width_, ui_scale}; }
    // Where a view lands on the display, by its anchor: at its size, or for a view of the game's 2D at the UI scale
    // or its own, moved by its offset, or stretched, its columns display_width_ / width_ as wide; a stretched view's
    // draws then move by their own anchors (column_place()).
    Place place(const sl_view_desc& view) const {
        return render::place(display(ui_scale_), raw(view.anchor), (view.flags & SL_VIEW_2D) != 0,
                             {view.ui_scale, view.ui_offset_x, view.ui_offset_y},
                             (view.flags & SL_VIEW_2D) ? view.tile : sl_rect{});
    }
    // Where a view's logical frame is at the game's size: what its copies read and where its dither starts. A
    // stretched view's is the centered one, and a view of the game's 2D has it where it stands at a UI scale of 100.
    Place frame_place(const sl_view_desc& view) const {
        const bool stretched = anchor_column(raw(view.anchor)) == SL_ANCHOR_STRETCH;
        return render::place(display(game_ui_scale), stretched ? uint32_t{SL_ANCHOR_CENTER} : raw(view.anchor),
                             !stretched && (view.flags & SL_VIEW_2D) != 0, {},
                             (!stretched && (view.flags & SL_VIEW_2D)) ? view.tile : sl_rect{});
    }
    // Whether a view's edges reach the display's (SL_VIEW_EDGES): a view of the game's 2D with the flag, not
    // stretched, on a display wider than the logical frame. Its viewport and scissor take the display's columns where
    // they reach the frame's edges, its draws' places fold its own (render::edges_place), and its draws' specialized
    // pipelines move the vertices at the edges (own_edges).
    bool edges_view(const sl_view_desc& view) const {
        return (view.flags & (SL_VIEW_2D | SL_VIEW_EDGES)) == (SL_VIEW_2D | SL_VIEW_EDGES) &&
               anchor_column(raw(view.anchor)) != SL_ANCHOR_STRETCH && display_width_ > width_;
    }
    // Where the display's logical pixels land in a target being drawn (render/place.hpp): the main target's are its
    // drawn region's, scale_ pixels a side at a whole scale's ceiling, held to the target; a window's 2D layer takes
    // the place of the main target letterboxed in it, held to that box.
    // The region drawn_width() x drawn_height() at the top-left, each fraction reduced: at a whole scale's ceiling
    // {0, 0, scale_, 1, scale_, 1}.
    Mapping main_mapping() const {
        const uint32_t w = drawn_width(draw_scale_), h = drawn_height(draw_scale_);
        const uint32_t g = std::gcd(w, display_width_), k = std::gcd(h, height_);
        return {.x_num = w / g,
                .x_den = display_width_ / g,
                .y_num = h / k,
                .y_den = height_ / k,
                .bound_x1 = target_width_,
                .bound_y1 = target_height_};
    }
    // The main target's region drawn at a draw scale, at its top-left: the display at n sixteenths of a pixel, and at
    // the ceiling the whole target.
    uint32_t drawn_width(uint32_t n) const { return n >= ceiling_ ? target_width_ : drawn_pixels(display_width_, n); }
    uint32_t drawn_height(uint32_t n) const { return n >= ceiling_ ? target_height_ : drawn_pixels(height_, n); }
    // A logical column and row of a view at a place, mapped: the column as the place puts it, or stretched across
    // the display.
    double map_column(const Place& at, const Mapping& map, double x) const {
        const double c = at.stretched ? x * display_width_ / width_ : at.column(x);
        return static_cast<double>(map.x0) + c * static_cast<double>(map.x_num) / static_cast<double>(map.x_den);
    }
    double map_row(const Place& at, const Mapping& map, double y) const {
        return static_cast<double>(map.y0) +
               at.row(y) * static_cast<double>(map.y_num) / static_cast<double>(map.y_den);
    }
    // Columns x0 to x1 and rows y0 to y1 of the logical size, at a place, mapped: outward to whole pixels, inside
    // the mapping's bounds (placed_rect).
    gpu::Rect columns(const Place& at, const Mapping& map, int64_t x0, int64_t y0, int64_t x1, int64_t y1) const;
    // Whether present() and draw_layer() draw the view: one the checks at submit did not report.
    static bool drawable(const sl_view_desc& view);
    // Appends view v's batches to out: what each binds, pushes and draws into a target of `target`, as draw_view()
    // takes it. The preparation worker's for the main target, whose pipelines submit made; the main thread's for the
    // 2D layer's, whose window formats it alone knows. False when out of memory.
    bool prepare_view(const Frame& frame, uint32_t v, uint8_t target, PreparedDraws& out) const;
    // Where a view lands in a target: its viewport and scissor, mapped, and its place. An edges view's (edges_view)
    // viewport is the display's columns, its scissor reaches the display's sides where the view's reaches the
    // frame's, and its draws' places are `edges`' fold; range_width is the viewport's width as its place puts it,
    // which a ranged fog's scale reads.
    struct ViewArea {
        gpu::Viewport viewport;
        gpu::Rect scissor;
        Place at;
        float range_width = 0.0f;
        bool edged = false;
        EdgesPlace edges;
    };
    ViewArea view_area(const sl_view_desc& view, const Mapping& map) const;
    // The key light of the current frame and its marks, once a frame (choose_key); then for each present, the first
    // view of the world's fit and its receivers' block, and the casters drawn into the maps, counted where presented.
    // Main thread, in draw_main().
    void choose_key(const Frame& current, uint32_t views);
    // The reflections' pass at rays (EffectChain::march_rays) into the surfaces' result; false where it was not drawn.
    bool reflect_rays(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, uint32_t views);
    void draw_shadows(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current, uint32_t views,
                      const PreparedDraws& prepared, const Mapping& map, bool recorded, bool presented);
    // The mirror at a present (M6 step 17k.1): the plane chosen from the present's reflectors by the first view of the
    // world's camera, and each view of the world's batches drawn about it into the mirror by the main pass's records,
    // but reflective ones on a plane and those whose mirrored pipeline is not made, counted. Counted where presented.
    // Main thread, in draw_main(), after the shadow pass.
    void draw_reflection(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current, uint32_t views,
                         const PreparedDraws& prepared, const Mapping& map, bool recorded, bool presented);
    // Renders the live 6-face environment probe around the camera using the mirrored pipelines (all 6 faces on a fresh
    // scene or camera jump, 1 face per present thereafter) and packs each face into the surroundings atlas.
    void draw_probe(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current, uint32_t views,
                    const PreparedDraws& prepared, const Mapping& map, bool recorded);
    bool probe_targets();
    void release_probe();
    // The mirror's color and depth at half the main target's size each way, made again where it changed. False
    // when they cannot be made, logged once.
    bool reflect_sampler();
    bool mirror_targets();
    // The surface pass and the march at a present (17k.3), once the scene the last present kept is there: each view
    // with the first view of the world's eye's reflective batches whose surface pipeline is made drawn by the main
    // pass's records at half its viewport, their eye positions and faces into the surface targets, then the march
    // through the kept scene for the texels they cover (EffectChain::march()), whose result the main pass's
    // reflective draws read. Surfaces::marched says whether it drew. Main thread, in draw_main(), after the mirror.
    void draw_surfaces(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current, uint32_t views,
                       const PreparedDraws& prepared, const Mapping& map);
    // The surface targets and the march's result at half the main target's size each way, made again where it
    // changed. False when they cannot be made, logged once.
    bool surface_targets();
    void release_surfaces();
    // A view of the world's fragment block where reflections are on: the shadows' (ShadowUniforms), which a
    // reflective surface's program reads first whether it receives or not, then the mirror's.
    struct ReflectBlock {
        ShadowUniforms shadows;
        ReflectUniforms reflect;
    };
    static_assert(sizeof(ReflectBlock) == sizeof(ShadowUniforms) + sizeof(ReflectUniforms));
    // A view of the world's fragment block while reflections are on (ReflectBlock): the shadows' as draw_view() pushes
    // them, and the mirror's of the present's plane, or of none where no mirror was drawn.
    void reflect_block(const sl_view_desc& view, uint32_t v, const Mapping& map, ReflectBlock& out) const;
    // Whether a view sees the world from an eye: its eye from the world the same, bit for bit.
    static bool same_eye(const sl_view_desc& view, const sl_mat34& eye) {
        return std::memcmp(&view.camera.view, &eye, sizeof eye) == 0;
    }
    // The first view of the world among the first views, or UINT32_MAX.
    uint32_t first_world_view(const sl_view_desc* views, uint32_t count) const {
        for (uint32_t v = 0; v < count; ++v)
            if (views[v].target == SL_TARGET_MAIN && drawable(views[v]) && lights_view(views[v]))
                return v;
        return UINT32_MAX;
    }
    // A view's clip from the world as its draws' records hold it: in a stretched view, a draw's anchored at the
    // center.
    Mat44 world_clip(const sl_view_desc& view, const Mapping& map) const {
        Mat44 clip = Mat44(view.camera.projection) * Mat34(view.camera.view);
        if (view_area(view, map).at.stretched)
            apply_columns(clip, column_place(SL_ANCHOR_CENTER));
        return clip;
    }
    // A call draw_view() encodes: a pass of a batch over consecutive table entries, or a particle draw, which pushes
    // its record's row and its fragment block's. The first call of a run that binds nothing new draws the run by one
    // indirect call.
    struct RecordCall {
        uint32_t batch;       // its PreparedDraws::batches entry
        uint32_t first;       // its first table entry, or a particle draw's record row
        uint32_t instances;   // a mesh draw's; a particle draw's are its particles
        uint32_t fragment;    // a particle draw's fragment block row
        uint8_t pass;         // its pipeline in the batch: 0 or 1
        uint32_t run = 1;     // the calls its indirect call draws, from it; 1: drawn directly
        uint32_t command = 0; // its run's first command, in bytes into Records::commands
    };
    // A view's records as write_view() wrote them for draw_view().
    struct ViewRecords {
        ViewArea area;
        uint32_t first = 0, end = 0; // its calls in Records::calls
        uint64_t draws = 0;          // the draws its calls draw
        uint64_t specialized = 0;    // of them, those drawn by specialized pipelines
        uint64_t unspecialized = 0;  // and those of combiner materials drawn by the general shader with them on
        bool written = false;        // false: it is not drawn
    };
    struct Records;
    // Starts the records of a present, or of a window's 2D layer: row 0, the blend, and no views.
    bool begin_records(Records& r, uint32_t view_count);
    // Makes the records' buffers hold size bytes, mapping the new transfer buffer with the rows written so far
    // copied in. False, the buffers released, when it cannot.
    bool grow_records(Records& r, size_t size);
    // Writes the rows, table entries and calls of view v's batches in `prepared` from `first`, through the logic that
    // decides its draws and skips, for a target of `target` (draw_view()), and for the GPU's blend the operations and
    // jobs that write what the alpha changes. False when out of memory.
    bool write_view(Records& r, const sl_resolved_frame& frame, const Frame& current, uint32_t v, const Mapping& map,
                    uint8_t target, const PreparedDraws& prepared, uint32_t first, ViewRecords& out);
    // A record's box in the world for the shadow pass's cull: where its vertices stay at any alpha the records show,
    // by the frame's transforms on the CPU's path (gpu false), or on the GPU's by the pair's motion (sweeper_), placed
    // by its first transform, or by its joints' with joints or terms; not bounded where that is not known.
    CullBox record_box(const MeshBounds& bounds, const sl_resolved_frame& frame, const sl_draw_desc& draw, bool skinned,
                       bool morphed, bool gpu);
    // Adds the table after the rows written, growing the buffers when it does not fit, unmaps the transfer buffer
    // and copies both to the records buffer in a copy pass of cmd. False, logged once, when it cannot: the views are
    // not drawn.
    bool upload_records(Records& r, gpu::CommandBuffer* cmd, bool written);
    // The added lights' buffer at bytes or more, keeping the one it has when it cannot. Main thread.
    bool grow_lights(uint64_t bytes);
    // Writes the placed lights' bins for frame's views and records their copy into cmd, before the main pass reads
    // them: false, with a warning once, when the views do not even fit the empty header. Main thread.
    bool upload_lights(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame);
    // Which of a view's calls draw_view() records: all, those of its batches that are not the HUD's, or the HUD's
    // alone, without the view's clears, which the others drew (PreparedBatch::hud).
    enum class Calls : uint8_t { all, scene, hud };
    // Records view v of the frame into a pass begun on its target: its clears, then its calls. `target` is 0 for
    // the main target, otherwise the gpu::Format of the window image the 2D layer is drawn into.
    struct MainPassState {
        gpu::RenderPass* pass = nullptr;
        bool in_effects_hdr = false;
        bool effects_hdr_dirty = false;
        gpu::Rect effects_region{};
        bool keep = false;
        bool after_effects = false;
    };
    void draw_view(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, const sl_resolved_frame& frame, const Frame& current,
                   uint32_t v, uint8_t target, const PreparedDraws& prepared, const Records& r, const ViewRecords& view,
                   Calls calls = Calls::all, bool allow_zprepass = false, MainPassState* pass_state = nullptr);
    // A combiner draw's generate block, and its size in bytes: a material without generators has a block of none.
    uint32_t make_generate(const sl_resolved_frame& frame, const sl_draw_desc& d, const MeshMirror& mesh,
                           const MaterialMirror* material, GenerateUniforms& g) const;
    // Draws the 2D layer's views of the frame presented last into a window's image, at its resolution, where the
    // main target is letterboxed. Main thread.
    void draw_layer(gpu::CommandBuffer* cmd, gpu::Texture* target, uint32_t width, uint32_t height);
    // Where a draw in a stretched view lands in the widened view: x shrinks by width_ / display_width_ and moves by
    // the draw's anchor, and a left or right draw takes the UI scale (render/place.hpp, draw_place).
    // apply_columns() turns a clip-space matrix into the place's.
    DrawPlace column_place(uint32_t anchor) const { return draw_place(display(ui_scale_), anchor); }
    static void apply_columns(Mat44& clip, const DrawPlace& to);
    // A plain draw's fragment block from its batch's prepared one, with a blended draw's color in place of it.
    static DrawUniforms plain_block(const PreparedDraws& prepared, uint32_t uniforms, const sl_draw_desc* blended);
    // A combiner draw's fragment block from its batch's prepared one, with a blended draw's parameters in place of
    // its own: the pass's constant alpha bit, the view's dither start and, ranged, its fog range's center mapped.
    CombinerUniforms combiner_block(const PreparedDraws& prepared, uint32_t uniforms, const sl_draw_desc* blended,
                                    bool constant, bool ranged, uint32_t dither, const ViewArea& area,
                                    const Mapping& map) const;
    // The GPU's blend. What a template of the frame's records for a target of `format` depends on, but the window's
    // size and the skinned draws, which the caller sets.
    struct PairKey;
    PairKey pair_key(const sl_resolved_frame& frame, const Mapping& map, uint8_t format) const;
    // Makes the transforms buffers hold count transforms, the shown ones moved to the new buffer by the next
    // run_blend(). False, logged once, when they cannot.
    bool reserve_transforms(uint32_t count);
    // Packs a new pair's blend inputs, input_rows a transform, for the next run_blend() to copy, a restart's for its
    // part at alpha (Pairing::restarts). False, logged once, when they cannot be: the pair's presents are not drawn.
    bool pack_inputs(const Frame& current, const Frame* previous, const Pairing& pairing, float alpha);
    // One transform's input_rows into `in`, as pack_inputs packs them.
    void pack_transform(Row* in, uint32_t i, const Frame& current, const Frame* previous, const Pairing& pairing,
                        float alpha) const;
    // A later present of the packed pair: packs again the restarts whose part alpha changes, for the next run_blend()
    // to copy (Blending::repacked). False when they cannot be: the present shows them as packed.
    bool repack_restarts(const Frame& current, const Frame* previous, const Pairing& pairing, float alpha);
    // The present's rows: the blend row, each view's matrices at its alpha and the blended draws' jobs. False when
    // they cannot be written.
    bool write_present_rows(Records& r, const sl_resolved_frame& frame, const PreparedDraws& prepared);
    // Copies a new template into the records and its operations (fresh: from the transfer buffer the views were
    // written into), the inputs when packed and the present's rows when they are too many for uniforms, then
    // dispatches the blend: the records at the frame's alpha, in place, and, for the main target (main),
    // transform_count transforms into transforms[current ^ 1]. False when it cannot be recorded.
    bool run_blend(gpu::CommandBuffer* cmd, Records& r, const sl_resolved_frame& frame, bool fresh,
                   uint32_t transform_count, bool main);
    // The tests' BlendHook: reads back what a present or layer drew from and tells it.
    void tell_blend_hook(const Records& r, bool layer, uint32_t transform_count);
    // Publishes the layout and the target's size for sl_render_get_target_layout and sl_render_get_target_size.
    // Main thread.
    void store_layout() {
        const sl_target_layout layout{.width = width_,
                                      .height = height_,
                                      .added_columns = display_width_ - width_,
                                      .scale = scale_,
                                      .ui_scale = ui_scale_,
                                      .draw_scale = draw_scale_,
                                      .drawn_width = drawn_width(draw_scale_),
                                      .drawn_height = drawn_height(draw_scale_),
                                      .target_width = target_width_,
                                      .target_height = target_height_};
        const std::lock_guard<std::mutex> lock(layout_mutex_);
        layout_ = layout;
    }
    // The layout as the latest present published it. Any thread.
    sl_target_layout published_layout() const {
        const std::lock_guard<std::mutex> lock(layout_mutex_);
        return layout_;
    }
    // Dynamic resolution at each present's fit: takes the GPU clock's reports, runs or stops the clock, and sets the
    // draw scale the present draws at. Main thread, holding draw_mutex_.
    void fit_draw_scale(bool followed, const WindowSystem::Followed& window);
    // While the GPU clock runs, closes a span by an empty submit with a fence: a present's draw from `start`, its
    // first submit, or a window's present of it from its submit. A close not ok, its own submit failed, is taken
    // as refused. Main thread, holding draw_mutex_.
    void close_span(bool window, uint64_t start, bool ok);
    // A present's draw close, numbering the present. Main thread, holding draw_mutex_.
    void close_present(bool ok) {
        ++clock_present_;
        close_span(false, present_start_, ok);
        present_open_ = false;
    }
    // A texture of width x height that a window's present copies the drawn region into for the post chain, the
    // last crop_count sizes kept; null when it cannot be made. Main thread, holding draw_mutex_.
    gpu::Texture* crop_texture(uint32_t width, uint32_t height);
    // Main thread, outside any pass: makes each copy target the frame uses again at the render scale where it is at
    // another, its texels resampled to the nearest, and forgets those of destroyed textures.
    void rescale_copy_targets(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current);
    void rescale_copy_target(gpu::CommandBuffer* cmd, sl_texture texture);
    // Releases the textures rescaling replaced, once the frame that last used them is submitted.
    void release_retired();
    // A texture no longer bound, released after the next submit (release_retired). Main thread, holding
    // draw_mutex_.
    void retire(gpu::Texture* texture) {
        if (texture && !retired_.push_back(texture))
            device_->release(texture); // a texture destroyed before the present that releases it
    }
    // Game thread, at a submit: the textures queued for levels, each given a stand-in its next upload's command
    // buffer makes the levels of (record_staged). The queue is filled again, and made whole at once, after levels
    // turn on, the packs change, or their replacements stop being drawn; else at most levels_frame_bytes of it past
    // the first texture go a submit.
    void stage_levels(const Resources& resources);
    void queue_levels(TextureMirror& t, uint64_t serial) {
        t.levels_serial = levels_queue_.push_back(t.id) ? serial : 0;
    }
    // The windows' overlay is the sink itself, which draws the 2D layer, then the UI.
    SwapchainOverlay* overlay() { return this; }

    NullSink checks_;
    gpu::Device* device_ = nullptr;
    gpu::Texture* color_ = nullptr;
    gpu::Texture* depth_ = nullptr;
    gpu::Texture* motion_ = nullptr; // with motion_vectors_, the target's motion vectors; else null
    // With samples_ > 1, what draws write: color_ms_ and motion_ms_ resolve into color_ and motion_ at the end of
    // each pass, and depth_ is multisampled too. Else null.
    gpu::Texture* color_ms_ = nullptr;
    gpu::Texture* motion_ms_ = nullptr;
    // With depth_colors_, the multisampled depth as a color, resolved into depth_color_ for depth copies; else null.
    gpu::Texture* depth_color_ = nullptr;
    gpu::Texture* depth_color_ms_ = nullptr;
    // With covers_, the see-through layers' marks (cover_kind), which the occlusion's upsample reads; cover_ms_
    // resolves into cover_ where the target is multisampled. Else null.
    gpu::Texture* cover_ = nullptr;
    gpu::Texture* cover_ms_ = nullptr;
    // Stage 3 dedicated linear HDR effects accumulation target (rgba16_float premul RGB + transmittance A).
    gpu::Texture* effects_hdr_ = nullptr;
    gpu::Texture* effects_hdr_ms_ = nullptr;
    // The main target's samples a pixel, which its textures, clears and pipelines bake, and with it how depth
    // copies read the depth (use_samples): written at init and by a change of the count, which holds change_lock_
    // alone, and read on the main thread or holding it shared.
    uint32_t samples_ = 1;
    bool depth_colors_ = false; // multisampled, and the GPU resolves depth_color_format
    // With the occlusion on, where the GPU draws cover_format at samples_: main-target pipelines take the cover too
    // (cover_kind). Baked like samples_, and changed the same way.
    bool covers_ = false;
    bool asked_covers_ = false; // the occlusion's, as the target took it last
    bool failed_covers_ = false;
    bool effects_hdr_format_ = false; // set by init: GPU draws and samples rgba16_float
    bool effects_hdr_on_ = false;
    bool asked_effects_hdr_ = false;
    bool failed_effects_hdr_ = false;
    std::atomic<uint32_t> shown_samples_{1}; // samples_ for any thread (samples()), set once a change is made
    uint32_t asked_samples_ = 1;             // the count asked for last that the target took: samples_ or above
    uint32_t pending_samples_ = 0;           // sl_render_set_samples', for the next present; 0: none
    uint32_t failed_samples_ = 0;            // asked for with the followed target the GPU could not make
    TargetSize failed_target_;               // the followed target's size the GPU could not make; 0: none
    bool depth_samplable_ = false;           // set by init: depth_format_ can be sampled, at one sample
    bool motion_vectors_ = false;            // set by init: main-target pipelines then write motion_ too
    bool cover_format_ = false;              // set by init: the GPU draws to and samples cover_format
    gpu::Format depth_format_ = gpu::Format::invalid;
    gpu::Format shadow_format_ = gpu::Format::invalid;
    uint32_t width_ = 0; // logical
    uint32_t height_ = 0;
    uint32_t display_width_ = 0; // logical, widened to the display's aspect ratio: width_ plus an even number
    // The render scale, whole: the copies' pixels a side per logical pixel, and the main target's but at a followed
    // window's box.
    uint32_t scale_ = 1;
    // The main target's size: display_width_ * scale_ by height_ * scale_ at a whole scale, or a followed window's
    // box or a whole multiple of it (followed_target).
    uint32_t target_width_ = 0;
    uint32_t target_height_ = 0;
    // The layout and the target's size as store_layout published them, for any thread.
    mutable std::mutex layout_mutex_;
    sl_target_layout layout_{};
    // The game's 2D's UI scale in percent, as the latest present placed it.
    uint32_t ui_scale_ = game_ui_scale;
    // What the next present takes for it: sl_render_set_ui_scale's, or the last a followed window gave.
    uint32_t asked_ui_scale_ = game_ui_scale;
    // widening()'s display width with no bound window, for any thread: init's or the last set_aspect's, from the
    // call, or what the target last followed.
    std::atomic<uint32_t> shown_columns_{0};
    // reach()'s, for any thread: whether the added lights are drawn (use_lighting, use_specialized), and where the key
    // light throws a caster's shadow while shadows are drawn (choose_key; none from use_shadows and use_specialized
    // while they are off, reach_shadow). A reader between a frame's stores may take some of each frame's, which only
    // moves the way by the light's change in a frame.
    std::atomic<bool> reach_lights_{false};
    std::atomic<float> reach_share_{0.0f};
    std::atomic<float> reach_way_[3] = {};
    void reach_shadow(float share = 0.0f, const double* way = nullptr) {
        reach_share_.store(share, std::memory_order_relaxed);
        for (int k = 0; k < 3; ++k)
            reach_way_[k].store(way ? static_cast<float>(way[k]) : 0.0f, std::memory_order_relaxed);
    }
    uint32_t pending_scale_ = 0;   // sl_render_set_scale's, for the next present; 0: none
    uint32_t pending_display_ = 0; // sl_render_set_aspect's display width, for the next present; 0: none
    uint32_t failed_scale_ = 0;    // the followed target the GPU could not make, not tried again; 0: none
    uint32_t failed_display_ = 0;
    // Dynamic resolution. The ceiling, the draw scale at which the whole target is drawn (draw_scale_ceiling):
    // draw_scale_floor * scale_ at a whole scale, and less at a followed window's box. Set where the target is.
    uint32_t ceiling_ = draw_scale_floor;
    // The draw scale in sixteenths of a logical pixel, from draw_scale_floor to ceiling_: what the present's views
    // are drawn at (main_mapping), set at each fit_target. Holding draw_mutex_.
    uint32_t draw_scale_ = draw_scale_floor;
    // What the main target holds: the draw scale it was drawn at last, or the ceiling a new target is made at,
    // which each window's present shows. Holding draw_mutex_.
    uint32_t drawn_scale_ = draw_scale_floor;
    // The main target's format, which its samples, the drawn region's copies, the main pipelines and the clears take:
    // copy_format until a bound window's first frame, then its image's (fit_target). Written as samples_ is.
    gpu::Format color_format_ = copy_format;
    gpu::Format failed_format_ = gpu::Format::invalid;  // asked for with the followed target the GPU could not make
    gpu::Format refused_format_ = gpu::Format::invalid; // a bound window's the GPU cannot draw the target in
    // A present while a bound window presents is drawn by that window's present, into the command buffer it submits:
    // kept here until then as what draw_main draws, or drawn into the main target by whatever takes draw_mutex_ first
    // (flush_pending), and before the renderer lets the frame go (release_shown). Null current: none. Holding
    // draw_mutex_.
    struct Pending {
        sl_resolved_frame frame{};
        const Frame* current = nullptr;
        uint32_t views = 0;
    };
    Pending pending_;
    // That command buffer, from held() to submit_held() within the window's present, with what its submit
    // completes: the present's number, and the blend's pending inputs to restore when it fails. Null cmd: none
    // held. Holding draw_mutex_.
    struct Held {
        gpu::CommandBuffer* cmd = nullptr;
        uint64_t number = 0;
        bool pass = false; // the main pass is still to be recorded
        bool gpu = false;  // its transforms blend on the GPU
        bool pending = false;
    };
    Held held_;
    // The scene's ray structures, on a device with ray queries, while they are wanted: asked for (SL_RENDER_RAY_SCENE)
    // or shadows are rays. The draws a present placed, built in the command buffer that draws it. Made at init where
    // wanted then, else by the game thread at the first frame after they are (feed_rays) from every live mesh's kept
    // data (Mesh::data), as a mesh made after feeds it; dropped at the first present after they are not (take_rays).
    // rays_ is the main thread's; the meshes' hooks feed rays_fed_, the same scene once the main thread took it.
    RayScene* rays_ = nullptr;
    RayScene* rays_fed_ = nullptr;                 // game thread
    std::atomic<RayScene*> rays_made_{nullptr};    // made by the game thread, for the main thread to take
    std::atomic<RayScene*> rays_dropped_{nullptr}; // given up by the main thread, for the game thread to destroy
    std::atomic<bool> rays_wanted_{false};         // the main thread's, for the game thread
    bool rays_capable_ = false;                    // the device has ray queries
    bool rays_refused_ = false;                    // use_shadows logged that rays draw as medium
    bool reflect_rays_refused_ = false;            // use_reflections logged that rays draw as screen
    uint32_t rays_meshes_ = 0;                     // the meshes a scene holds: init's max_meshes
    uint32_t rays_textures_ = 0;                   // and textures: init's max_textures
    // Game thread, on a device with ray queries: each live texture's alpha as cutout_mask made it at its creation, by
    // handle index, which a scene of rays made then or later takes (RayScene::texture_mask).
    struct KeptMask {
        uint32_t id = 0; // its texture's handle while kept; 0: none
        uint32_t width = 0, height = 0;
        CutoutMask mask;
        Vector<uint32_t> words;
    };
    Vector<KeptMask> ray_masks_;
    bool rays_asked_ = false; // SL_RENDER_RAY_SCENE: built every present, not only while shadows are rays
    bool rays_built_ = false; // the device's build has ray queries (Caps::ray_queries_built)
    // Why the device has no ray queries, for the logs: its build or its GPU.
    const char* rays_missing_reason() const {
        return rays_built_ ? "the GPU has no ray queries" : "this build has no ray queries";
    }
    bool rays_placed_ = false; // present placed the next build's draws
    // Whether the scene of rays is wanted: it was asked for, or shadows or reflections trace it.
    bool rays_wanted_now() const {
        return rays_asked_ || shadow_level_ == shadow_rays || reflections_ == SL_REFLECTIONS_RAYS;
    }
    // Whether this present builds the scene of rays: it is wanted.
    bool rays_built() const { return rays_ && rays_wanted_now(); }
    // Whether receivers trace the key's shadows by rays: shadows are rays, and the scene was readied (ready_rays) or
    // its first build submitted. A preparation's too: the main thread sets rays_ holding change_lock_ alone.
    bool rays_traced() const { return shadow_level_ == shadow_rays && rays_ && rays_->shader_ready(); }
    bool rays_building_ = false; // a build is recorded in a command buffer not yet submitted or cancelled
    // The build recorded, its command buffer submitted (ok) or not.
    void rays_done(bool ok) {
        if (rays_building_)
            rays_->submitted(ok);
        rays_building_ = false;
    }
    bool hold_ = false;       // fit_target's: a bound window presents, so it draws the present (pending_)
    bool straight_ = true;    // fit_target's: set_pass_switches' straight
    bool first_clear_ = true; // and its first_clear
    bool main_stale_ = false; // the latest main pass was drawn straight into a window's image alone
    // pending_ or main_stale_ may be set, so release_shown takes draw_mutex_. Written only under the renderer's
    // present lock, which release_shown's callers hold: a latch with nothing owed waits for no wait_gpu.
    std::atomic<bool> owed_{false};
    // What record_main_pass draws, as draw_main kept it: the frame, its views and their prepared draws and records,
    // which hold until the next present. Holding draw_mutex_.
    struct MainPass {
        sl_resolved_frame frame{};
        const Frame* current = nullptr;
        const PreparedDraws* prepared = nullptr;
        uint32_t views = 0;
        bool recorded = false; // the views' records are on the GPU
        bool keep = false;     // the frame has copies, or the effects are drawn
        uint32_t draw_scale = draw_scale_floor;
        Mapping map;
        // A present's effects, both off but with the chain on a presented frame, and where they are drawn among its
        // views.
        Effects effects{};
        EffectPoints effects_points{};
    };
    MainPass main_pass_;
    // The effects (set_effects) and what draws them; the chain is null when it could not be made. Holding
    // draw_mutex_.
    Effects effects_;
    std::atomic<bool> effects_bounce_{false};
    std::atomic<uint32_t> effects_debug_view_{0};
    std::atomic<bool> effects_probe_{false};
    EffectChain* effects_chain_ = nullptr;
    // Ends the main pass at an effect point, draws the effects, and begins it again with their composite drawn.
    // Null when it cannot begin again, logged.
    gpu::RenderPass* draw_effects(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, const EffectPoint& at,
                                  uint32_t point_index, bool& counted_bloom, bool& counted_ao,
                                  gpu::Texture* effects_hdr = nullptr);
    std::atomic<uint64_t> bloom_presents_{0};          // sl_render_stats::bloom_presents
    std::atomic<uint64_t> occlusion_presents_{0};      // ::occlusion_presents
    std::atomic<uint64_t> effects_unplaced_{0};        // ::effects_unplaced
    std::atomic<uint64_t> normals_made_{0};            // ::normals_made
    std::atomic<uint64_t> normals_missing_{0};         // ::normals_missing
    std::atomic<uint64_t> shadow_presents_{0};         // ::shadow_presents
    std::atomic<uint64_t> shadow_keyless_{0};          // ::shadow_keyless
    std::atomic<uint64_t> shadow_casters_{0};          // ::shadow_casters
    std::atomic<uint64_t> shadow_casters_unmade_{0};   // ::shadow_casters_unmade
    std::atomic<uint64_t> reflect_presents_{0};        // ::reflect_presents
    std::atomic<uint64_t> reflect_planeless_{0};       // ::reflect_planeless
    std::atomic<uint64_t> reflect_batches_{0};         // ::reflect_batches
    std::atomic<uint64_t> reflect_unmade_{0};          // ::reflect_unmade
    std::atomic<uint64_t> reflect_screen_presents_{0}; // ::reflect_screen_presents
    std::atomic<uint64_t> reflect_ray_presents_{0};    // ::reflect_ray_presents
    std::atomic<uint64_t> hit_texture_layers_{0};      // ::hit_texture_layers
    std::atomic<uint64_t> hit_textures_missed_{0};     // ::hit_textures_missed
    // While record_main_pass begins its first pass: 1 + the view whose clear is the pass's load op, and its values.
    uint32_t load_view_ = 0;
    sl_vec4 load_color_{0.0f, 0.0f, 0.0f, 1.0f};
    float load_depth_ = 1.0f;
    // The depth a pass drawn straight into a window's image larger than the target takes, of the image's size; made
    // when first needed, released with the target. Holding draw_mutex_.
    gpu::Texture* image_depth_ = nullptr;
    uint32_t image_depth_width_ = 0, image_depth_height_ = 0;
    uint32_t fixed_draw_scale_ = 0;    // main thread: sl_render_set_draw_scale's; 0: the ceiling
    uint64_t asked_resolution_ns_ = 0; // main thread: sl_render_set_dynamic_resolution's target; 0: off
    uint64_t resolution_ns_ = 0;       // the target the present is timed against; 0: not timed
    // The goldens library's: a followed window's target at the whole scale, and the ceiling, whatever is asked.
    std::atomic<bool> hold_whole_scale_{false};
    bool clock_failed_ = false;      // the GPU clock failed to start for the HUD (render_want_gpu_time)
    bool resolution_logged_ = false; // dynamic resolution could not time the GPU, and said so: its clock is not
                                     // started again
    ResolutionController controller_;
    // The GPU clock, made at init and running only while presents are timed, and what its closes take: from
    // fit_target to the present's draw close, whether its first submit is still to come (present_open_) and when
    // it was (present_start_); the presents closed, which number them; and whether the present's target follows a
    // window, so is reported at the window's close. Holding draw_mutex_.
    GpuClock* clock_ = nullptr;
    uint64_t hw_timer_seq_ = 0; // last GPU timer sample consumed from Device::take_gpu_time_ns
    bool present_open_ = false;
    uint64_t present_start_ = 0;
    uint64_t clock_present_ = 0;
    bool clock_followed_ = false;
    // The textures a window's present copies the drawn region into for the post chain, by size, the least recently
    // used replaced. Holding draw_mutex_.
    static constexpr uint32_t crop_count = 4;
    struct Crop {
        gpu::Texture* texture = nullptr;
        uint32_t width = 0, height = 0;
        uint64_t used = 0;
    };
    Crop crops_[crop_count];
    uint64_t crop_uses_ = 0;
    bool crop_logged_ = false;
    // Dynamic resolution's counts (sl_render_stats); the draw scale is the layout's.
    std::atomic<uint64_t> presents_timed_{0};
    std::atomic<uint64_t> presents_over_{0};
    std::atomic<uint64_t> gpu_present_ns_{0};
    std::atomic<uint64_t> resolution_target_ns_{0};
    std::atomic<uint64_t> draw_scale_changes_{0};
    std::atomic<uint32_t> copy_scale_{1};   // the scale the game thread makes copy targets at
    std::atomic<bool> rescaled_{false};     // the scale changed since init, so copy targets may be rescaled
    Vector<ScaledCopy> scaled_copies_;      // by handle index; under draw_mutex_
    std::atomic<bool> replaced_any_{false}; // a replacement was staged, so destroys look for theirs
    std::atomic<bool> feedback_any_{false}; // a feedback copy target was made, so destroys look for theirs
    Vector<gpu::Texture*> retired_;         // replaced by rescaling, released after the frame's submit
    // By handle index, the texture whose stand-in draws prepared from now on bind in its place, 0 for none, with
    // its StandIn from bit 32: set once the stand-in's upload, or its levels' making, is submitted (staged_done);
    // cleared for every pack's replacement when the packs change (textures_unreplaced), and for every texture's
    // made levels when they turn off (set_texture_detail), under staged_.mutex; read through std::atomic_ref on any
    // thread. A draw's swizzle and binding are chosen together when it is prepared, so a frame never samples a
    // replacement with a one-channel texture's swizzle or the reverse.
    mutable Vector<uint64_t> stand_ins_;
    mutable Vector<uint32_t> effect_dequant_ready_;
    bool improved_effects_fed_ = false; // game thread: live textures populated for SL_LIGHTING_IMPROVED_EFFECTS
    static_assert(std::atomic_ref<uint64_t>::is_always_lock_free);
    static_assert(std::atomic_ref<uint32_t>::is_always_lock_free);
    std::atomic<bool> any_stand_in_{false}; // stand_ins_ holds a texture's
    // The textures' detail (set_texture_detail): the main thread's, which changes it holding change_lock_ alone; the
    // submit and the preparation read it under the lock.
    TextureDetail detail_;
    // 0 while levels are not made for the game's textures, else a serial new each time they turn on: the game
    // thread queues every texture again at a new one. Written by the main thread holding change_lock_ alone; any
    // thread.
    std::atomic<uint64_t> levels_serial_{0};
    std::atomic<uint64_t> levels_turned_on_{0}; // main thread increments; game thread reads next serial when chosen
    // Game thread: the textures to give levels at the next submits (stage_levels); the serial and the pack
    // generation every alive texture was queued at; whether replacements stopped being drawn since
    // (textures_unreplaced); and whether a failure was logged.
    Vector<uint32_t> levels_queue_;
    uint64_t levels_scanned_ = 0;
    uint32_t levels_generation_ = 0;
    bool levels_rescan_ = false;
    bool levels_warned_ = false;
    uint64_t levels_formats_ = 0;        // bit f: gpu::Format f takes made levels; fixed after init
    std::atomic<uint64_t> mipmapped_{0}; // sl_render_stats::mipmapped
    // A block-compressed texture takes made levels, held in RGBA8; fixed after init.
    bool levels_decode_ = false;
    // Serializes what records the main target or the shared draw state: present() and read_pixels(),
    // read_motion() and wait_gpu() on the main thread, draw_unpresented() on the main or the game thread, and each
    // window's present from begin_draw() to submitted(). After the renderer's present lock, never before it.
    std::mutex draw_mutex_;
    std::mutex destroyed_mutex_;        // guards destroyed_copies_
    Vector<uint32_t> destroyed_copies_; // copy targets and replaced textures destroyed since the last present
    // The copies of new textures' levels and meshes' ranges to the GPU: staged by the game thread as each is made,
    // their bytes at multiples of level_alignment, and recorded by the main thread at the start of the next command
    // buffer it records, the present's or a window's, through one transfer buffer.
    struct StagedCopy {
        uint32_t id = 0;                 // the texture's or mesh's handle id, whose destroy drops the copy
        uint32_t from = 0;               // the copy's offset in the staged bytes
        gpu::Texture* texture = nullptr; // a texture level's copy, or else a buffer range's
        gpu::Buffer* buffer = nullptr;
        uint32_t level = 0, width = 0, height = 0; // a texture level's
        uint32_t to = 0, size = 0;                 // a buffer range's
    };
    // A texture pack's replacement, staged: it stands in for its texture once its copies are submitted, unless the
    // packs changed since. Or a texture's made levels (from set): they stand in once the command buffer that copies
    // its first level into them and makes the rest is submitted, unless levels turned off or the texture was
    // replaced since.
    enum class Making : uint8_t { waiting, recording, made };
    struct Replacement {
        uint32_t id = 0;
        gpu::Texture* texture = nullptr;
        bool cancelled = false;
        uint32_t stand_in = stand_in_pack;
        gpu::Texture* from = nullptr; // made levels': the texture
        uint64_t serial = 0;          // the levels serial they were made at
        Making making = Making::waiting;
        uint32_t width = 0, height = 0; // and the texture's size
        bool decode = false;            // and whether it is block-compressed: its first level is blitted, not copied
        bool installed = false;         // placed in scaled_copies_[index].levels at record_uploads
    };
    struct Staged {
        std::mutex mutex; // guards bytes, copies, the recorded counts and replacements
        Vector<uint8_t> bytes;
        Vector<StagedCopy> copies;
        Vector<Replacement> replacements;
        uint32_t recorded = 0; // the first copies, recorded in a command buffer not yet submitted
        uint32_t recorded_bytes = 0;
        gpu::TransferBuffer* transfer = nullptr; // kept for the copies; main thread
        uint32_t capacity = 0;
    };
    static constexpr uint32_t staged_least = 1u << 20; // the kept transfer buffer's smallest size
    static constexpr uint32_t staged_most = 4u << 20;  // and largest: more bytes go through one of their own
    static constexpr uint32_t hit_copies_frame = 128;  // the small copies a command buffer records at most
    Staged staged_;
    // The reflections' small copies (record_hit_copies). The copies queued, their layers and whether any are wanted
    // under staged_.mutex; the array and the layers ready the main thread's.
    struct HitCopy {
        uint32_t id = 0; // its texture's handle
        gpu::Texture* texture = nullptr;
        uint32_t layer = 0;
        uint32_t width = 0, height = 0, mips = 1;
        bool recorded = false; // in a command buffer not yet submitted
    };
    struct HitCopies {
        HitLayers layers;
        Vector<HitCopy> copies;
        bool on = false;
        bool reset = false;   // turned off since the main thread last recorded: the layers ready go
        bool backlog = false; // turned on with textures made before: the next command buffer copies them all
        gpu::Texture* array = nullptr;
        uint32_t array_layers = 0;
        bool failed = false; // the array could not be made: logged once, none is made again until hits turn off
        // By the texture's handle index: its handle, and its layer from bit 32, once its copy is recorded.
        Vector<uint64_t> ready;
    };
    HitCopies hits_;
    std::atomic<bool> hits_wanted_{false}; // the main thread's, for the game thread: reflections are rays
    bool hits_fed_ = false;                // game thread: the live textures' copies were queued
    gpu::Shader* shaders_[shader_count] = {};
    gpu::Texture* white_ = nullptr;
    gpu::Sampler* white_sampler_ = nullptr;
    gpu::Sampler* linear_sampler_ = nullptr; // linear and clamped, as a copy below the render scale reads color
    gpu::GraphicsPipeline* clear_pipelines_[clear_kinds] = {};
    static constexpr uint32_t format_count = static_cast<uint32_t>(gpu::Format::count);
    gpu::GraphicsPipeline* layer_clears_[format_count] = {}; // by window format; main thread
    uint64_t layer_clear_failed_ = 0;                        // bit f: format f's layer clear cannot be made
    bool layer_format_logged_ = false;                       // main thread
    // The frame presented last, whose 2D layer each window's present draws: its storage is the renderer's until the
    // next present. Null current: none yet. Main thread.
    sl_resolved_frame layer_frame_{};
    const Frame* layer_current_ = nullptr;
    const Frame* layer_previous_ = nullptr; // the frame it blended from, or null
    // Frame meshes' vertex blend for the frame presented last (BlendUniforms), and what the last present was: its
    // current frame's serial, its previous frame's and its alpha. Main thread.
    BlendUniforms blend_;
    uint64_t blended_serial_ = 0, blended_previous_serial_ = 0;
    float blended_alpha_ = 1.0f;
    // The present is drawn on the CPU's path though the GPU blends: its pair's first, at alpha 1, without motion
    // vectors, where the blend gives the current frame as recorded. Main thread.
    bool present_on_cpu_ = false;
    PreparedDraws prepared_[frame_slots]; // by the frame's slot: the preparation worker's, then the presenter's
    PreparedDraws view_draws_;            // main thread: a view's batches prepared at present
    // Bit f: the 2D layer is drawn into window images of gpu::Format f, so submit makes its pipelines for f too.
    // Set by the main thread when a window of a new format presents; those draws wait for the next submit.
    std::atomic<uint64_t> layer_formats_{uint64_t{1} << static_cast<uint32_t>(gpu::Format::rgba8_unorm) |
                                         uint64_t{1} << static_cast<uint32_t>(gpu::Format::bgra8_unorm)};
    gpu::GraphicsPipeline* copy_pipeline_ = nullptr;
    bool depth_sampled_ = false;         // depth_ can be sampled, so depth copies read it (use_samples)
    bool depth_copy_logged_ = false;     // main thread
    bool rescale_failed_logged_ = false; // main thread
    Vector<MeshMirror> meshes_;          // by handle index
    // Each retained mesh's bounds, by handle index, which the shadow pass's cull reads (caster_cull.hpp): set with its
    // mirror at mesh_created, and read as the mirror is.
    Vector<MeshBounds> mesh_bounds_;
    Vector<SharedPool> pools_; // game thread: the retained meshes' shared buffers
    // The sink's presents submitted, and the number of the last the GPU finished, which frees the ranges of meshes
    // destroyed before it. Written on the main thread, read on the game thread.
    std::atomic<uint64_t> presents_{0};
    std::atomic<uint64_t> completed_{0};
    // Main thread: the fences of the last presents, each in the place of its number, the GPU not yet found to have
    // finished them; those found finished at the last present, released at the next; and when the latest present's
    // submit returned.
    static constexpr uint32_t presents_in_flight = 3;
    struct InFlight {
        gpu::Fence* fence = nullptr;
        uint64_t number = 0;
    };
    InFlight in_flight_[presents_in_flight];
    gpu::Fence* spent_[presents_in_flight] = {};
    uint64_t submitted_ns_ = 0;
    // Presents that waited for the GPU, the third before them unfinished, and how long (sl_render_stats).
    std::atomic<uint64_t> gpu_waits_{0};
    std::atomic<uint64_t> gpu_wait_ns_{0};
    // A frame's own meshes, by its slot: mirrored by submit, which sizes the buffers, and copied to the GPU by
    // prepare. All of a frame's meshes share one buffer, at the places they have in its mesh_data.
    struct FrameMeshes {
        Vector<MeshMirror> meshes;
        uint32_t count = 0; // of meshes drawn; 0 when the frame's could not be mirrored or copied
        gpu::Buffer* data = nullptr;
        gpu::TransferBuffer* transfer = nullptr;
        uint32_t capacity = 0; // bytes of both
    };
    FrameMeshes frame_meshes_[frame_slots];
    // A frame's morphed draws, by its slot (morph_frame): a mirror for each mesh and weights the frame draws, which
    // its draws use in place of the mesh's, its vertices, or with terms its weights' rows, at a place of the slot's
    // buffer that run_morphs fills once for the frame. Made at submit, so preparation sees them.
    struct MorphRun {
        gpu::Buffer* source = nullptr; // the mesh's morph buffer
        uint32_t out_word = 0;         // its vertices' or rows' first word in data
        uint32_t first_pair = 0;       // in pairs: (target, weight's bits)
        uint32_t pair_count = 0;
        // Its elements, vertices or terms, as MorphPush has them.
        uint32_t element_count = 0, stride_words = 0, position_word = 0, normal_word = 0, flags = 0, normals_from = 0;
        uint32_t head_words = 0;
        const float* weights = nullptr; // the draw's, for telling a mesh's runs apart
        uint32_t weight_count = 0;
        uint32_t mesh = 0; // its handle id
    };
    struct MorphSlot {
        Vector<MeshMirror> mirrors; // by run
        Vector<MorphRun> runs;
        Vector<uint32_t> pairs;        // two words a pair
        Vector<uint32_t> draw_mirrors; // by draw: its run + 1, or 0 when it draws its mesh
        uint32_t count = 0;            // runs; 0 when the frame morphs nothing
        gpu::Buffer* data = nullptr;
        uint32_t capacity = 0; // bytes
        uint64_t serial = 0;   // the frame run into data; main thread
    };
    MorphSlot morph_slots_[frame_slots];
    gpu::ComputePipeline* morph_pipeline_ = nullptr; // morph.comp; null where the sink does not morph
    std::atomic<bool> morph_logged_{false};
    // The previous vertices the presenter made for the pair presented last (made_previous()), at the places their
    // meshes have in the current frame's slot buffer: copied at the pair's first present. Main thread.
    struct PreviousMade {
        gpu::Buffer* data = nullptr;
        gpu::TransferBuffer* transfer = nullptr;
        uint32_t capacity = 0;    // bytes of both
        uint64_t serials[2] = {}; // the pair copied, as (previous, current)
        bool ready = false;       // its records are in data
    };
    PreviousMade previous_made_;
    MeshMirror no_mesh_;
    std::atomic<bool> frame_mesh_logged_{false};
    // The handle ids of each skinned draw's transforms, by the frame's slot, draw d's from starts[d]: copied by
    // prepare to the slot's buffer, which grows to hold them. A skinned draw is one of a mesh with joints or terms. A
    // weighted one's, of a mesh with weights or terms, follow its weights' place (weights_place), at starts[d] - 1.
    struct SkinRefs {
        Vector<uint32_t> starts; // by draw
        uint32_t count = 0;      // of handle ids; 0 when the frame has no skinned draw or they could not be copied
        gpu::Buffer* data = nullptr;
        gpu::TransferBuffer* transfer = nullptr;
        uint32_t capacity = 0; // bytes of both
    };
    SkinRefs skin_refs_[frame_slots];
    // The transforms of the frame presented last, six rows each, the transform's and then its normal matrix's, and
    // with motion vectors the last present's in previous, three rows each: copied at each present whose frame has a
    // skinned draw. Main thread.
    struct SkinTransforms {
        gpu::Buffer* data = nullptr;
        gpu::Buffer* previous = nullptr;         // with motion vectors, half data's size; else null
        gpu::TransferBuffer* transfer = nullptr; // data's, then previous's at capacity
        uint32_t capacity = 0;                   // bytes of data, and of the transfer buffer for it
        bool ready = false;                      // the frame drawn last's are in them
        uint64_t serial = 0;                     // the frame copy_transforms last copied, or tried to; 0: none
    };
    SkinTransforms skin_transforms_;
    std::atomic<bool> skin_logged_{false};
    // The records of the present being drawn, or of a window's 2D layer: their rows written by write_view() straight
    // into the mapped transfer buffer, then the table and the runs' commands after them and the copy to data, before
    // the pass that reads them, by upload_records(). Main thread.
    //
    // With the GPU's blend (gpu_blend_) a pair's first present records them as a template, copied to data, and its
    // operations, copied to a buffer of their own, the image; each present then writes the rows the alpha changes in
    // data by a dispatch, and leaves the others. What the template depends on is its key: another records it again.
    struct PairKey {
        uint64_t serial = 0, previous_serial = 0;
        uint64_t generation = 0; // pair_generation_
        Mapping map;
        uint32_t width = 0, height = 0, display_width = 0, ui_scale = 0, draw_scale = 0, scale = 0, ceiling = 0,
                 target_width = 0, target_height = 0;
        uint32_t view_count = 0;
        uint8_t format = 0; // 0: the main target; else the window's, for the 2D layer
        bool motion = false;
        bool blends = false; // the frame's blended draws are drawn alone (sl_resolved_frame::draw_blends)
        bool skins = false;  // skinned draws are drawn
        uint32_t window_width = 0, window_height = 0; // the 2D layer's window
        bool operator==(const PairKey&) const = default;
    };
    struct Records {
        gpu::Buffer* data = nullptr;
        gpu::TransferBuffer* transfer = nullptr;
        uint32_t capacity = 0;     // bytes of both
        uint32_t table = 0;        // bytes before the table in data, as last uploaded
        uint8_t* mapped = nullptr; // the transfer buffer, while a present or layer writes its rows into it
        size_t rows = 0;           // rows written
        Vector<TableEntry> entries;
        Vector<uint32_t> commands;   // the runs' indirect commands, after the table in data
        uint32_t command_offset = 0; // bytes before the commands in data, as last uploaded
        uint32_t size = 0;           // bytes of the rows, the table and the commands, as last uploaded
        Vector<RecordCall> calls;
        Vector<ViewRecords> views; // by view
        // The skinned draws' transforms, and with motion vectors the last present's, as draw_view() binds them.
        gpu::Buffer* skins = nullptr;
        gpu::Buffer* skins_previous = nullptr;
        bool skins_ready = false; // skinned draws are drawn
        // The GPU's blend: whether write_view() adds operations and jobs; the operations' buffer and its bytes; where
        // the operations start in the transfer buffer, after the template; the operations, the jobs and the rows the
        // jobs take; the present's rows, and their buffers when they do not fit as uniforms.
        bool gpu = false;
        gpu::Buffer* image = nullptr;
        uint32_t image_capacity = 0;
        uint32_t ops_offset = 0;
        Vector<BlendOp> ops;
        Vector<BlendJob> jobs;
        uint32_t job_rows = 0;
        Vector<Row> present_rows;
        gpu::Buffer* present = nullptr;
        gpu::TransferBuffer* present_transfer = nullptr;
        uint32_t present_capacity = 0; // bytes of both
        PairKey key;
        bool keyed = false; // data holds the template of key, and image its operations
        Mapping map;        // the views' mapping, which the jobs' fog ranges take
        bool logged = false;
        // With bounded, each entry's box in the world for the shadow pass's cull (caster_cull.hpp), by entry: where
        // the draw's vertices stay at any alpha of the pair, or not bounded. Not bounded: no boxes, nothing culled.
        Vector<CullBox> bounds;
        bool bounded = false;
    };
    Records records_;
    Records layer_records_; // the 2D layer's, in each window: main thread
    PreparedDraws layer_draws_;
    // The GPU's blend's own. The pair's blend inputs, packed at its first present, input_rows a transform; two
    // transforms buffers, the present drawn last's in transforms[current], shown when it holds them all; with motion
    // vectors the present's previous transforms; and a buffer each for the write slots a dispatch leaves unused. Main
    // thread.
    struct Blending {
        // blend.comp, or blend_motion.comp with motion vectors: the present's rows as uniforms
        gpu::ComputePipeline* pipeline = nullptr;
        gpu::ComputePipeline* rows_pipeline = nullptr; // blend_rows.comp or blend_motion_rows.comp: in storage
        gpu::Buffer* inputs = nullptr;
        gpu::TransferBuffer* inputs_transfer = nullptr;
        uint32_t inputs_capacity = 0;             // bytes of both
        uint32_t inputs_size = 0;                 // bytes packed
        uint64_t serial = 0, previous_serial = 0; // the pair packed
        bool pending = false;                     // packed and not yet copied
        // The alpha the restarts' parts were packed for (Pairing::restarts), and the transforms packed again since
        // the last copy, repacked_count of them, whose rows alone the next copy takes from the transfer buffer.
        float packed_alpha = 0.0f;
        Vector<uint32_t> repacked;
        uint32_t repacked_count = 0;
        gpu::Buffer* transforms[2] = {};
        gpu::Buffer* previous = nullptr;
        uint32_t capacity = 0; // bytes of each transforms buffer; previous has half
        uint32_t current = 0;
        bool shown = false;       // transforms[current] holds the last present's, all its frame's
        uint32_t shown_count = 0; // the transforms in transforms[current]
        // A transforms buffer outgrown: its bytes the next copy pass moves into the new transforms[current].
        gpu::Buffer* grown_from = nullptr;
        uint32_t grown_bytes = 0;
        gpu::Buffer* dummies[2] = {};
        bool same_pair = false; // the present's Pairing::same_pair
        bool logged = false;
    };
    Blending blending_;
    // The pair's transforms' motion between its ticks, for the records' boxes (caster_cull.hpp): taken as the pair's
    // inputs are packed. Main thread.
    Sweeper sweeper_;
    // The present's casters' cascades, a bit a cascade (0..3) and caster-clipped blocker bits (4..7), by record entry
    // (draw_shadows). Main thread.
    Vector<uint8_t> shadow_reach_;
    struct ShadowSortItem {
        uint32_t k;
        uint32_t run;
        uint32_t samplers;
        bool reads_tex;
        const void* pipe;
        const void* vb;
        const void* ib;
    };
    Vector<ShadowSortItem> shadow_sort_;
    struct ShadowRun {
        uint32_t k;
        uint32_t run;
        uint8_t bits; // bits 0..3: cascade reach; bits 4..7: caster-clipped blocker reach
        uint8_t pad[3];
    };
    struct ShadowView {
        uint32_t w;
        uint32_t blocker_first, blocker_end;
        uint32_t caster_first, caster_end;
        uint8_t matrix_ok;
        uint8_t cull_ok;
        uint8_t slot;
        uint8_t pad;
        Mat44 clip;
        float matrix[max_cascades][4][4];
        CascadeCull cull[max_cascades];
    };
    Vector<ShadowRun> shadow_blocker_runs_;
    Vector<ShadowRun> shadow_caster_runs_;
    Vector<ShadowView> shadow_views_;
    struct ZPrepassKey {
        uint8_t position_format = 0;
        uint16_t position_offset = 0;
        uint16_t stride = 0;
        uint16_t joints_offset = no_joints;
        uint8_t weights = 0;
        uint8_t vertex_blend = 0;
        uint8_t cull = SL_CULL_NONE;
        uint8_t color_format = 0;
        uint8_t attachments = 0;
        uint32_t samples = 1;
        bool depth_only = false;
        bool operator==(const ZPrepassKey&) const = default;
    };
    struct ZPrepassEntry {
        ZPrepassKey key;
        gpu::GraphicsPipeline* pipeline = nullptr;
    };
    gpu::Shader* main_zprepass_fs_ = nullptr;
    Vector<ZPrepassEntry> main_zprepass_pipes_;
    gpu::Texture* soft_depth_ = nullptr;
    gpu::Sampler* soft_depth_sampler_ = nullptr;
    uint32_t soft_depth_width_ = 0, soft_depth_height_ = 0;
    bool soft_depth_drawn_ = false;
    uint32_t soft_depth_view_ = UINT32_MAX;
    uint32_t soft_depth_views_[max_effect_points]{};
    uint32_t soft_depth_view_count_ = 0;
    bool has_soft_depth_view(uint32_t v) const {
        for (uint32_t i = 0; i < soft_depth_view_count_; ++i)
            if (soft_depth_views_[i] == v)
                return true;
        return false;
    }
    bool effect_volume_drawn_ = false;
    uint32_t effect_volume_view_ = UINT32_MAX;
    double effect_seconds_ = 0.0; // wrapped simulation time in seconds for procedural improved effects
    struct ZPrepassItem {
        uint32_t k;
        uint32_t run;
        gpu::GraphicsPipeline* pipe;
        const void* vb;
        const void* ib;
    };
    Vector<ZPrepassItem> zprepass_sort_;
    // Bumped when what a template holds changes under the same frames: the pipelines remade, or the shaders switched.
    uint64_t pair_generation_ = 0;
    // A window drew the 2D layer since the last present: BlendHook::presented reads its records then.
    bool layer_unread_ = false;
    Vector<MaterialMirror> materials_; // by handle index
    Vector<TextureMirror> textures_;   // by handle index
    // The tables' sizes, powers of two, from sl_render_desc at init.
    uint32_t pipeline_slots_ = 0, sampler_slots_ = 0, specialization_slots_ = 0;
    SlotArray<PipelineSlot> pipelines_;
    SlotArray<SamplerSlot> samplers_;
    // A change of the main target's samples: the slots it makes again, each with the pipeline it had. Capacity
    // pipeline_slots_; main thread.
    struct Remade {
        uint32_t slot;
        gpu::GraphicsPipeline* old;
    };
    Vector<Remade> remade_;
    // Held shared by submitted(), which claims and makes pipelines, and by prepare(), whose batches keep their
    // pointers and the count; held alone by a change of the count (apply_target).
    ChangeLock change_lock_;
    Vector<uint32_t> claimed_; // slots claimed and not made yet; capacity pipeline_slots_
    JobSystem jobs_;           // makes pipelines
    // Native shaders, named specialized here. special_ready_: the device takes SPIR-V and the tables were allocated, at
    // init. Without it no material has a specialization, and nothing below is used.
    bool special_ready_ = false;
    NativeHook native_hook_; // the tests' hook, as set when the sink was made
    BlendHook blend_hook_;   // the same
    // The GPU's blend between ticks: a device that takes SPIR-V and runs compute, with its pipeline made at init.
    // Without it the presenter blends on the CPU.
    bool gpu_blend_ = false;
    // The SL_RENDER_FEATURE_* bits the backend declares and whose parts init made; fixed from then on.
    uint32_t features_ = 0;
    // The native tables, the workers' under native_lock_, a change's under change_lock_ held alone. A module: a lowered
    // module's words and their 64-bit hash, an id for equal modules of any record; free with no words. A native
    // pipeline: one made from a key without its record's index and two modules, which each slot of that state and those
    // modules borrows; free with no modules. Their capacities are reserved at init, so neither moves.
    struct NativeModule {
        uint64_t hash = 0;
        Vector<uint8_t> bytes;
        uint32_t refs = 0; // the native pipelines naming it
    };
    struct NativePipeline {
        PipelineKey key;                           // specialization 0
        uint32_t modules[2] = {};                  // the vertex's and the fragment's ids; 0: free
        gpu::GraphicsPipeline* pipeline = nullptr; // null when making it failed: its slots keep the general shader
        uint32_t refs = 0;                         // the slots borrowing it, its maker among them while it is made
        bool made = false;
    };
    struct NativeWait {
        uint32_t slot;
        uint32_t entry; // 1 + the entry it waits on
    };
    std::mutex native_lock_;
    Vector<NativeModule> native_modules_;     // capacity 2 * pipeline_slots_
    Vector<NativePipeline> native_pipelines_; // capacity pipeline_slots_
    Vector<NativeWait> native_waits_;         // capacity pipeline_slots_
    Vector<uint8_t> unmade_logged_;           // a record's: its failure was logged; specialization_slots_ of them
    uint32_t native_modules_made_ = 0;        // under native_lock_: modules and native pipelines added, in all
    uint32_t native_pipelines_made_ = 0;
    // The specializations, specialization_slots_ of them with the first specialization_count_ in use, and their
    // index by hash, open addressing over twice as many entries: 1 + a specialization's index, or 0. The game
    // thread adds. One is whole before a key names it and never changes after, so the jobs read theirs.
    Vector<Specialization> specializations_;
    Vector<uint16_t> special_index_;
    uint32_t specialization_count_ = 0;
    // Whether draws take specialized pipelines: the main thread's, which changes it holding change_lock_ alone;
    // the submit and the preparation read it under the lock.
    bool specialized_ = false;
    // Whether they draw their materials in floats, kept as specialized_ is. Main thread: what
    // sl_render_set_exact_materials asked, and the goldens library's hold of GX's steps.
    bool floats_ = false;
    bool exact_asked_ = true;
    bool exact_held_ = false;
    // The lighting draws take, sl_render_set_lighting's flags, kept the same way, from sl_render_set_lighting and the
    // goldens library's hold of lighting off.
    uint32_t lighting_ = 0;
    uint32_t lighting_asked_ = 0;
    bool lighting_held_off_ = false;
    // Whether text draws are smoothed where specialized shaders draw them (own_smooth_text), kept as specialized_ is,
    // from sl_render_set_smooth_text and the window.
    bool smooth_text_ = false;
    // Whether opaque cutouts' edges are smoothed over a multisampled main target's samples (own_coverage), kept as
    // specialized_ is, from sl_render_set_smooth_cutouts and the window.
    bool smooth_cutouts_ = false;
    // The added lights: those the last present placed, or the frame last drawn unpresented, and the buffer their bins
    // go to, which the receivers' fragment programs read at storage slot 1. Main thread. The buffer is made as the
    // lights turn on and kept while they are: a present whose lights cannot be written gives each view the empty
    // header.
    float world_meter_ = 0.0f; // sl_render_desc.world_meter, at init; 0 when unset
    struct AddedLights {
        Vector<PlacedLight> placed;
        uint32_t owners = 0; // the owner tags of the frame placed (sl_frame::light_owner_count)
        float stop = 0.0f;   // ray_light_stop_meters in the world's units (sl_render_desc.world_meter), at init
        LightsWriter writer;
        gpu::Buffer* data = nullptr;
        gpu::TransferBuffer* transfer = nullptr;
        uint32_t capacity = 0; // bytes of both
        bool logged = false;
    } added_;
    // Shadows, their level kept as lighting_ is, from sl_render_set_shadows and the window, and held off with lighting
    // by the goldens library. Main thread but for the level, which the submit and the preparation read under
    // change_lock_. The maps and their comparison sampler are made as shadows turn on, the maps again at a change of
    // level, and released as they turn off.
    uint32_t shadow_level_ = 0;
    uint32_t shadows_asked_ = 0;
    struct Shadows {
        gpu::Texture* maps = nullptr;
        gpu::Texture* blocker = nullptr; // the blocker map, made and released with the maps
        gpu::Sampler* sampler = nullptr;
        gpu::Sampler* depth_sampler = nullptr; // non-compare point sampler for PCSS raw depth blocker search
        uint32_t size = 0, cascades = 0;
        KeyLight key;
        Vector<KeyCandidate> candidates; // the frame's lights, by id - 1
        Vector<uint8_t> marks; // the frame's lights, by id - 1: 1 for the key and the key given again, 2 for another
                               // far light (far_light), which stands in for it on a draw none of whose lights it is
        uint64_t serial = 0;   // the frame the key was chosen for; 0: none
        uint32_t chosen = UINT32_MAX; // its key, as a light's id - 1; UINT32_MAX: none
        bool sky = false;             // no key, but a far light too level to be one: the sky stands in
        static constexpr uint32_t max_shadow_views = max_effect_points;
        ShadowShade shade;                          // the frame's shares, and the present's filter radius
        ShadeBlend shade_blend[max_shadow_views]{}; // the prelit share blended smoothly per world view
        FirstSplit first[max_shadow_views]{};       // each world view's last present's first cascade fit
        RadiusBlend radius[max_shadow_views]{};     // each world view's filter radius blended
        bool maps_ready = false;                    // maps cleared at least once since creation
        bool blocker_ready = false;                 // blocker cleared at least once since creation
        uint8_t maps_dirty = 0xFFu;                 // layer bit i set if maps layer i may hold non-1.0 depth
        uint8_t blocker_dirty = 0xFFu;              // layer bit i set if blocker layer i may hold non-1.0 depth
        uint32_t fitted = UINT32_MAX;               // the present's first fitted world view; UINT32_MAX: none
        uint32_t fitted_count = 0;                  // fitted world views (0..max_shadow_views)
        CascadeFit view_fits[max_shadow_views]{};   // each fitted world view's cascades
        ShadowUniforms view_uniforms[max_shadow_views]{};
        RayShadowUniforms view_rays[max_shadow_views]{};
        Vector<uint8_t> view_slot;                 // per frame view v: 0..fitted_count-1, or 0xFF when unfitted
        ShadowUniforms empty;                      // every unfitted view's, at every level
        float ambient_rgb[3] = {0.0f, 0.0f, 0.0f}; // mean linear console ambient of lit scene draws (probe fallback)
        uint8_t slot_of(uint32_t v) const { return v < view_slot.size() ? view_slot[v] : uint8_t{0xFFu}; }
    } shadow_;
    // Reflections (M6 step 17k.1), their mode kept as shadow_level_ is, from sl_render_set_reflections and the window,
    // and held off with lighting by the goldens library. Main thread but for the mode, which the submit and the
    // preparation read under change_lock_. The mirror's color and depth are made at half the main target's size each
    // way at the first present that draws them, again when that size changes, and released as reflections turn off.
    uint32_t reflections_ = 0;
    uint32_t reflections_asked_ = 0;
    gpu::HdrMode hdr_mode_ = gpu::HdrMode::none;
    // Game thread: the reflections the player chose as the submit ran (window_reflections_chosen), which the next
    // present takes; classified claims their pipelines for the frame, so that present draws them as a start's does.
    uint32_t reflections_chosen_ = 0;
    uint32_t shadows_chosen_ = 0;
    uint32_t lighting_chosen_ = 0;
    bool coverage_chosen_ = false;
    bool bounce_chosen_ = false;
    struct Mirror {
        gpu::Texture* color = nullptr;
        gpu::Texture* depth = nullptr;
        uint32_t width = 0, height = 0;
        // Its levels: a full chain's count, which a rough surface reads it blurred by (ReflectUniforms::trace), of
        // which those it reads are made after its pass (reflect_levels_made); 1 where the device cannot make them.
        uint32_t levels = 1;
        gpu::Format format = gpu::Format::invalid; // the main target's when made
        Vector<PlacedReflector> placed;            // the present's reflectors
        PlaneChooser chooser;
        ReflectPlane plane;
        // The game's time the last present showed, its ticks' at its alpha (UINT64_MAX before one with a time), and
        // the seconds since then the chooser has yet to fade by (PlaneChooser::choose).
        uint64_t shown_ns = UINT64_MAX;
        double seconds = 0.0;
        // The present's first view of the world's eye from the world: the views with it reflect, by the mirror and
        // the kept scene, and its planes are chosen from; a view of another world, a map's or a portrait's, does not.
        sl_mat34 eye{};
        bool eyed = false;
        bool drawn = false; // the present's mirror pass drew about plane
    } mirror_;
    // The surface pass's targets and the march's result (17k.3), made at half the main target's size each way at the
    // first present that marches, again when that size changes, and released as reflections turn off: the reflective
    // surfaces' eye positions (surface_eye_format), faces (surface_face_format) and depth, and what the march met.
    struct Surfaces {
        gpu::Texture* eye = nullptr;
        gpu::Texture* face = nullptr;
        gpu::Texture* depth = nullptr;
        gpu::Texture* result = nullptr;  // rgba16_float: the color met times its share, then the share
        gpu::Texture* scratch = nullptr; // rgba16_float: ping-pong target for bilateral reflection filtering
        uint32_t width = 0, height = 0;
        // The result's levels, as the mirror's: a full chain's count, which a rough surface reads it blurred by, of
        // which those it reads are made after the march; 1 where the device cannot make them.
        uint32_t levels = 1;
        bool marched = false; // the present's march drew result
        bool logged = false;
    } surfaces_;
    // The scene the effect chain kept at this present, and the one the last present kept, which this one's reflective
    // draws march (17k.3).
    ScreenHistory screen_kept_, screen_history_;
    // The surroundings the effect chain keeps from them (17k.5), made again after a change of choice, and whether the
    // last present's are still to be taken in (draw_surfaces).
    Surroundings surround_;
    bool surround_pending_ = false;
    struct Probe {
        gpu::Texture* color = nullptr;
        gpu::Texture* depth = nullptr;
        gpu::Format format = gpu::Format::invalid;
        bool ready = false;
        bool just_started = false;
        bool last_cut = false;
        uint32_t next_face = 0;
        double pending_center[3] = {};
        double far = 0.0;
        float draw_distance = 0.0f;
        uint32_t draws = 0;
        uint32_t idle_ticks = 0;
        bool logged = false;
    } probe_;
    bool screen_kept() const {
        return reflections_ && screen_history_.kept && effects_chain_ && effects_chain_->history().color &&
               effects_chain_->history().w;
    }
    // How the mirror and the march's result are read: linear, their levels too, clamped to the edge; kept once made.
    gpu::Sampler* reflect_sampler_ = nullptr;
    bool mirror_logged_ = false;
    std::atomic<bool> shader_wait_{false}; // sl_render_set_shader_wait
    std::atomic<bool> stopping_{false};    // the sink is being destroyed: a job still queued makes nothing
    // Makes the specialized pipelines, on workers of its own: a thread that waits on jobs_ runs any job queued
    // there, and may hold change_lock_, which these jobs take.
    JobSystem special_jobs_;
    JobGroup special_group_;
    Vector<SpecialJob> special_args_;  // each slot's job, pipeline_slots_ of them
    Vector<uint32_t> special_claimed_; // game thread: the specialized slots a submit claimed; capacity pipeline_slots_
    Vector<uint32_t> requeued_;        // main thread: those a change of samples released; capacity pipeline_slots_
    // Main thread after init: the specialized slots the list named, claimed and held until specialized shaders
    // first turn on; capacity pipeline_slots_.
    Vector<uint32_t> special_listed_;
    uint32_t slots_claimed_ = 0; // the inserting thread's: slots of the table claimed, of either kind
    std::atomic<uint32_t> specialized_made_{0};
    std::atomic<uint32_t> specializing_{0};
    std::atomic<uint32_t> specialized_warmed_{0}; // of specialized_made_, the slots the list named
    std::atomic<uint64_t> draws_specialized_{0};
    std::atomic<uint64_t> draws_unspecialized_{0};
    bool specializations_full_logged_ = false; // game thread
    bool specialized_refused_logged_ = false;  // game thread
    fs::PathBuf list_path_;                    // the pipeline list; empty: none
    bool list_stale_ = false;                  // the list lacks a pipeline made, or names one that failed or is invalid
    // Writes the list during the run, on one worker of its own that nothing else uses or waits on: a thread waiting
    // on jobs_ runs any job queued, and jobs_ runs jobs inline when no worker started. Not running: the list is
    // written at shutdown only.
    JobSystem list_writer_;
    JobGroup list_write_;           // the write list_writer_ runs; the inserting thread polls it, never waits
    Vector<uint8_t> list_records_;  // pipeline_slots_ records, the keys a write writes; empty without a list
    Vector<uint8_t> list_specials_; // specialization_slots_ records, the specializations a write writes
    Vector<uint16_t> list_numbers_; // copy_list's: each specialization's number in the list being copied, 0: none
    ListCounts list_count_;         // records a write running writes
    uint32_t quiet_frames_ = 0;     // the inserting thread's: frames since one claimed a pipeline, at most
                                    // list_quiet_frames
    std::atomic<uint32_t> made_{0};
    std::atomic<uint32_t> warmed_{0};
    std::atomic<uint32_t> lists_written_{0};
    std::atomic<bool> list_warned_{false}; // a write failed this run, and was logged
    // The driver's compiled pipelines, kept beside the list (pipeline_cache_file.hpp) where the device has a pipeline
    // cache; empty: none. Written by list_writer_ too, once the device has made no pipeline for list_quiet_frames.
    fs::PathBuf cache_path_;
    gpu::PipelineCacheId cache_id_{}; // the device's, which the file carries
    JobGroup cache_write_;            // the save list_writer_ runs; the inserting thread polls it, never waits
    uint32_t cache_seen_ = 0;         // the inserting thread's: the device's pipelines_created() at its last frame
    uint32_t cache_quiet_ = 0; // the inserting thread's: frames since that count moved, at most list_quiet_frames
    std::atomic<uint32_t> cache_saved_{0};  // pipelines_created() when the last save copied the cache out
    std::mutex cache_mutex_;                // one save at a time; guards cache_hash_ and cache_on_disk_
    uint64_t cache_hash_ = 0;               // the file's data, while cache_on_disk_
    bool cache_on_disk_ = false;            // the file holds data the device took or a save wrote
    std::atomic<bool> cache_warned_{false}; // a save failed this run, and was logged
    // What draw_view() encoded for the frames' draws (sl_render_stats), each view's added at its end.
    std::atomic<uint64_t> draws_{0};
    std::atomic<uint64_t> draw_calls_{0};
    std::atomic<uint64_t> pipeline_binds_{0};
    std::atomic<uint64_t> buffer_binds_{0};
    std::atomic<uint64_t> texture_binds_{0};
    std::atomic<uint64_t> storage_binds_{0};
    std::atomic<uint64_t> uniform_pushes_{0};
    bool table_full_logged_ = false;     // game thread
    bool samplers_full_logged_ = false;  // game thread
    bool present_failed_logged_ = false; // main thread
    PostChain* post_ = nullptr;          // null when it could not be made: windows show the target bilinear
    sl_post_desc post_asked_{};          // last explicit post chain (for live backend switch)
#if SONAR_WITH_UI
    UiRenderer* ui_ = nullptr; // null when it could not be made: the overlay is not drawn
#endif
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

GpuSink::~GpuSink() {
    // Its wants end with it, so a renderer started after it draws the classes they hid.
    classes_want(classes_want_lights, false);
    classes_want(classes_want_shadows, false);
    classes_want(classes_want_rays, false);
    classes_want(classes_want_reflections, false);
    classes_want(classes_want_reflections_chosen, false);
    classes_want(classes_want_shadows_chosen, false);
    classes_want(classes_want_lights_chosen, false);
    classes_want(classes_want_improved_effects, false);
    classes_want(classes_want_improved_effects_chosen, false);
    classes_want(classes_want_bounce_chosen, false);
    classes_want(classes_want_effects, false);
    // The writer finishes a write it runs, so the list written at the end is the last.
    list_writer_.stop();
    jobs_.stop();
    // The specialized pipelines' jobs: one running finishes, and those still queued make nothing.
    stopping_.store(true, std::memory_order_relaxed);
    special_jobs_.stop();
    if (!device_)
        return;
    {
        // A present no window drew is dropped: the renderer has released its resources.
        const std::lock_guard<std::mutex> drawing(draw_mutex_);
        pending_ = {};
    }
    // The clock's thread waits for at most a frame of GPU work; then its fences are released.
    mem_delete(clock_);
    clock_ = nullptr;
    render_set_gpu_frame_ns(0);
    save_pipelines();
    (void)save_cache();
#if SONAR_WITH_UI
    // The overlay forgets the renderer, destroying its textures there, before the renderer goes.
    if (ui_)
        ui_set_default_renderer(nullptr);
#endif
    // The windows show color_ and the overlay: they go back to their surfaces before either is released.
    if (WindowSystem* windows = window_system())
        windows->drop_gpu_device(device_);
#if SONAR_WITH_UI
    mem_delete(ui_);
#endif
    mem_delete(post_);
    mem_delete(effects_chain_);
    for (SharedPool& p : pools_) {
        for (SharedBuffer* b : p.buffers) {
            device_->release(b->buffer);
            device_->release(b->normals);
            mem_delete(b);
        }
    }
    for (const InFlight& f : in_flight_)
        device_->release(f.fence);
    for (gpu::Fence* f : spent_)
        device_->release(f);
    for (FrameMeshes& s : frame_meshes_) {
        device_->release(s.data);
        device_->release(s.transfer);
    }
    device_->release(previous_made_.data);
    device_->release(previous_made_.transfer);
    for (SkinRefs& s : skin_refs_) {
        device_->release(s.data);
        device_->release(s.transfer);
    }
    device_->release(skin_transforms_.data);
    device_->release(skin_transforms_.previous);
    device_->release(skin_transforms_.transfer);
    device_->release(added_.data);
    device_->release(added_.transfer);
    device_->release(shadow_.maps);
    device_->release(shadow_.blocker);
    device_->release(shadow_.sampler);
    device_->release(shadow_.depth_sampler);
    release_surfaces();
    release_probe();
    device_->release(reflect_sampler_);
    reflect_sampler_ = nullptr;
    for (Records* r : {&records_, &layer_records_}) {
        device_->release(r->data);
        device_->release(r->transfer);
        device_->release(r->image);
        device_->release(r->present);
        device_->release(r->present_transfer);
    }
    device_->release(blending_.pipeline);
    device_->release(blending_.rows_pipeline);
    device_->release(morph_pipeline_);
    for (MorphSlot& s : morph_slots_)
        device_->release(s.data);
    for (MeshMirror& m : meshes_)
        device_->release(m.morph);
    device_->release(blending_.inputs);
    device_->release(blending_.inputs_transfer);
    for (gpu::Buffer* b : blending_.transforms)
        device_->release(b);
    device_->release(blending_.previous);
    device_->release(blending_.grown_from);
    for (gpu::Buffer* b : blending_.dummies)
        device_->release(b);
    device_->release(staged_.transfer);
    for (const Replacement& r : staged_.replacements)
        device_->release(r.texture);
    device_->release(hits_.array);
    for (TextureMirror& t : textures_)
        device_->release(t.texture);
    for (ScaledCopy& c : scaled_copies_) {
        device_->release(c.texture);
        device_->release(c.feedback);
        device_->release(c.levels);
        device_->release(c.effect_dequant);
    }
    for (gpu::Texture* t : retired_)
        device_->release(t);
    device_->release(white_);
    device_->release(white_sampler_);
    device_->release(linear_sampler_);
    for (Crop& c : crops_)
        device_->release(c.texture);
    for (SamplerSlot& slot : samplers_)
        if (slot.used.load(std::memory_order_acquire))
            device_->release(slot.sampler);
    // A specialized slot borrows its native table entry's pipeline.
    for (PipelineSlot& slot : pipelines_)
        if (slot.used.load(std::memory_order_acquire) && !slot.key.specialization)
            device_->release(slot.pipeline.load(std::memory_order_relaxed));
    for (const NativePipeline& p : native_pipelines_)
        device_->release(p.pipeline);
    SL_DEBUG("render", "native shaders: %u modules and %u pipelines made, for %u specialized pipelines",
             native_modules_made_, native_pipelines_made_, specialized_made_.load(std::memory_order_relaxed));
    for (gpu::GraphicsPipeline* p : clear_pipelines_)
        device_->release(p);
    for (const ZPrepassEntry& z : main_zprepass_pipes_)
        device_->release(z.pipeline);
    device_->release(main_zprepass_fs_);
    device_->release(soft_depth_);
    device_->release(soft_depth_sampler_);
    for (gpu::GraphicsPipeline* p : layer_clears_)
        device_->release(p);
    device_->release(copy_pipeline_);
    for (gpu::Shader* s : shaders_)
        device_->release(s);
    release(targets());
    device_->release(image_depth_);
    // The scene of rays, where the threads have not yet handed it over.
    RayScene* const scenes[] = {rays_, rays_fed_, rays_made_.load(std::memory_order_acquire),
                                rays_dropped_.load(std::memory_order_acquire)};
    for (size_t i = 0; i < std::size(scenes); ++i)
        if (std::find(scenes, scenes + i, scenes[i]) == scenes + i)
            mem_delete(scenes[i]);
    device_->destroy();
}

bool allow_gl_fallback(const sl_render_desc& desc, bool ignore_env) {
    if (!gpu::has_gl_backend() || desc.backend != SL_GPU_BACKEND_AUTO || ignore_env)
        return false;
    if (const char* env_backend = std::getenv("SONAR_GPU_BACKEND"); env_backend && *env_backend)
        return std::strcmp(env_backend, "sdlgpu") != 0 && std::strcmp(env_backend, "gl") != 0 &&
               std::strcmp(env_backend, "opengl") != 0;
    return true;
}

sl_result GpuSink::init(const sl_render_desc& desc, uint32_t max_meshes, uint32_t max_materials, uint32_t max_textures,
                        const char* driver_override, bool ignore_env) {
    width_ = desc.width ? desc.width : default_width;
    height_ = desc.height ? desc.height : default_height;
    scale_ = desc.render_scale ? desc.render_scale : 1;
    const uint64_t display = display_width(width_, height_, desc.aspect_width, desc.aspect_height);
    if (display * scale_ > max_size || uint64_t{height_} * scale_ > max_size)
        return SL_ERROR_INVALID_ARGUMENT;
    display_width_ = static_cast<uint32_t>(display);
    target_width_ = display_width_ * scale_;
    target_height_ = height_ * scale_;
    ceiling_ = draw_scale_floor * scale_;
    draw_scale_ = drawn_scale_ = ceiling_;
    added_.stop = ray_light_stop_meters * desc.world_meter;
    world_meter_ = desc.world_meter;
    store_layout();
    shown_columns_.store(display_width_, std::memory_order_release);
    copy_scale_.store(scale_, std::memory_order_relaxed);
    pipeline_slots_ = std::bit_ceil(desc.max_pipelines ? desc.max_pipelines : gpu_default_pipelines);
    sampler_slots_ = std::bit_ceil(desc.max_samplers ? desc.max_samplers : gpu_default_samplers);
    specialization_slots_ =
        std::bit_ceil(desc.max_specializations ? desc.max_specializations : gpu_default_specializations);
    if (!pipelines_.allocate(pipeline_slots_) || !samplers_.allocate(sampler_slots_))
        return SL_ERROR_OUT_OF_MEMORY;
    if (!meshes_.resize(max_meshes) || !mesh_bounds_.resize(max_meshes) || !materials_.resize(max_materials) ||
        !textures_.resize(max_textures) || !scaled_copies_.resize(max_textures) || !stand_ins_.resize(max_textures) ||
        !effect_dequant_ready_.resize(max_textures) || !retired_.reserve(2 * size_t{max_textures}) ||
        !levels_queue_.reserve(max_textures) || !destroyed_copies_.reserve(max_textures) ||
        !claimed_.reserve(pipeline_slots_) || !remade_.reserve(pipeline_slots_) ||
        !special_claimed_.reserve(pipeline_slots_) || !requeued_.reserve(pipeline_slots_) ||
        !special_listed_.reserve(pipeline_slots_) || !special_args_.resize(pipeline_slots_))
        return SL_ERROR_OUT_OF_MEMORY;
    for (uint32_t i = 0; i < pipeline_slots_; ++i)
        special_args_[i] = {this, i};
    if (desc.pipeline_cache) {
        if (!list_path_.assign(desc.pipeline_cache))
            return SL_ERROR_INVALID_ARGUMENT;
    } else {
        char dir[fs::max_host_path];
        size_t size = 0;
        if (sl_fs_user_dir(SL_USER_DIR_CACHE, dir, sizeof dir, &size) == SL_OK &&
            !(list_path_.assign(dir, size) && list_path_.append_raw("/pipelines.slpc", 15)))
            (void)list_path_.assign(""); // too long: none
    }
    if (!list_path_.empty() &&
        !(list_records_.resize(size_t{pipeline_slots_} * list_header.tables[list_keys].record_size) &&
          list_specials_.resize(size_t{specialization_slots_} * list_header.tables[list_specializations].record_size) &&
          list_numbers_.resize(specialization_slots_)))
        return SL_ERROR_OUT_OF_MEMORY;

    gpu::DeviceDesc device_desc{};
    device_desc.backend = backend(static_cast<uint32_t>(desc.backend));
    device_desc.driver = driver_override && *driver_override ? driver_override : nullptr;
    bool from_saved_setting = false;
    if (!ignore_env && desc.backend == SL_GPU_BACKEND_AUTO && !device_desc.driver) {
        if (const char* env_backend = std::getenv("SONAR_GPU_BACKEND"); env_backend && *env_backend) {
            if (std::strcmp(env_backend, "gl") == 0 || std::strcmp(env_backend, "opengl") == 0)
                device_desc.backend = gpu::Backend::gl;
            else if (std::strcmp(env_backend, "sdlgpu") == 0)
                device_desc.backend = gpu::Backend::sdlgpu;
            else if (std::strcmp(env_backend, "vulkan") == 0) {
                device_desc.backend = gpu::Backend::sdlgpu;
                device_desc.driver = "vulkan";
            } else if (std::strcmp(env_backend, "direct3d12") == 0 || std::strcmp(env_backend, "d3d12") == 0) {
                device_desc.backend = gpu::Backend::sdlgpu;
                device_desc.driver = "direct3d12";
            } else if (std::strcmp(env_backend, "metal") == 0) {
                device_desc.backend = gpu::Backend::sdlgpu;
                device_desc.driver = "metal";
            }
        } else if (settings_chosen("sonar.video.backend", "opengl")) {
            device_desc.backend = gpu::Backend::gl;
            from_saved_setting = true;
        } else if (settings_chosen("sonar.video.backend", "vulkan")) {
            device_desc.backend = gpu::Backend::sdlgpu;
            device_desc.driver = "vulkan";
            from_saved_setting = true;
        } else if (settings_chosen("sonar.video.backend", "direct3d12")) {
            device_desc.backend = gpu::Backend::sdlgpu;
            device_desc.driver = "direct3d12";
            from_saved_setting = true;
        } else if (settings_chosen("sonar.video.backend", "metal")) {
            device_desc.backend = gpu::Backend::sdlgpu;
            device_desc.driver = "metal";
            from_saved_setting = true;
        }
    }
    device_desc.shader_formats = library_formats();
    // The driver's compiled pipelines beside the list, so that the pipelines the list makes again at the next start
    // are not compiled again: the file's data goes to the device only when the file is whole, and from the device to
    // the driver only when it is of this GPU and driver. Read before the device is made, which takes its data then.
    ByteBuffer cache_file;
    PipelineCacheFile cache{};
    sl_result cache_read = SL_ERROR_NOT_FOUND;
    if (!list_path_.empty() && pipeline_cache_path(list_path_.c_str(), cache_path_)) {
        device_desc.pipeline_cache = true;
        cache_read = read_pipeline_cache(cache_path_.c_str(), cache_file, cache);
        if (cache_read == SL_OK) {
            device_desc.pipeline_cache_data = cache.data;
            device_desc.pipeline_cache_size = cache.size;
            device_desc.pipeline_cache_id = &cache.id;
        }
    }
    // Ray queries wherever the build and the GPU have them, so that the scene of rays can be made whenever it is
    // wanted: asked for, or shadows or reflections are rays, at the start (window_shadows_rays_chosen,
    // window_reflections_rays_chosen) or later.
    rays_asked_ = (desc.flags & SL_RENDER_RAY_SCENE) != 0;
    const bool rays_wanted = rays_asked_ || window_shadows_rays_chosen() || window_reflections_rays_chosen();
    device_desc.rays = true;
    if (device_desc.shader_formats == 0) {
        SL_ERROR("render", "the GPU sink's shaders were built in no format a GPU backend takes");
        return SL_ERROR_UNSUPPORTED;
    }
    sl_result result = gpu::create_device(device_desc, &device_);
    if (result != SL_OK && from_saved_setting) {
        SL_WARN("render", "saved sonar.video.backend could not start (%s): falling back to automatic selection",
                sl_result_string(result));
        device_desc.backend = gpu::Backend::any;
        device_desc.driver = nullptr;
        result = gpu::create_device(device_desc, &device_);
    }
    if (result != SL_OK)
        return result;
    take_pipeline_cache(cache_read, cache);
    cache_file.reset();
    if (desc.frames_in_flight && !device_->set_frames_in_flight(desc.frames_in_flight))
        SL_WARN("render", "the GPU backend keeps its own frames in flight, not %u", desc.frames_in_flight);

    for (uint32_t i = 0; i < shader_count; ++i) {
        const sl_shader_blob_set* set = sl_shader_blob_library_find(&builtin_shaders, shader_names[i]);
        shaders_[i] = set ? gpu::create_shader(*device_, *set) : nullptr;
        if (!shaders_[i]) {
            SL_ERROR("render", "the GPU sink cannot create shader %s", shader_names[i]);
            return SL_ERROR_UNSUPPORTED;
        }
    }
    // The first format that copies can also read, else the first the GPU can draw to.
    for (const bool sampled : {true, false}) {
        for (gpu::Format f : {gpu::Format::d32_float, gpu::Format::d24_unorm, gpu::Format::d16_unorm})
            if (device_->supports_format(f, gpu::TextureType::tex2d,
                                         gpu::texture_depth_target | (sampled ? gpu::texture_sampler : 0u))) {
                depth_format_ = f;
                depth_samplable_ = sampled;
                break;
            }
        if (depth_format_ != gpu::Format::invalid)
            break;
    }
    if (depth_format_ == gpu::Format::invalid) {
        SL_ERROR("render", "the GPU has no depth format the GPU sink can use");
        return SL_ERROR_UNSUPPORTED;
    }
    // The shadow maps' and blocker map's depth format: 32-bit float preferred so extending each cascade's depth toward
    // the key light keeps crisp precision while preserving depth order between overhead casters and enclosing roofs.
    for (gpu::Format f : {gpu::Format::d32_float, gpu::Format::d24_unorm, gpu::Format::d16_unorm})
        if (device_->supports_format(f, gpu::TextureType::tex2d_array,
                                     gpu::texture_depth_target | gpu::texture_sampler)) {
            shadow_format_ = f;
            break;
        }
    // The formats made levels can be drawn in, from their first by the device's blits (generate_mipmaps).
    for (gpu::Format f :
         {gpu::Format::rgba8_unorm, gpu::Format::r8_unorm, gpu::Format::rg8_unorm, gpu::Format::b5g6r5_unorm})
        if (device_->supports_format(f, gpu::TextureType::tex2d, gpu::texture_sampler | gpu::texture_color_target))
            levels_formats_ |= uint64_t{1} << static_cast<uint32_t>(f);
    // A block-compressed texture's are RGBA8, where the device's blit decodes its first level into them.
    levels_decode_ = device_->caps().blit_compressed;

    if (desc.flags & SL_RENDER_MOTION_VECTORS) {
        motion_vectors_ = device_->supports_format(motion_format, gpu::TextureType::tex2d,
                                                   gpu::texture_color_target | gpu::texture_sampler);
        if (!motion_vectors_)
            SL_WARN("render", "the GPU cannot draw motion vectors: the GPU sink draws without them");
    }
    cover_format_ = device_->supports_format(cover_format, gpu::TextureType::tex2d,
                                             gpu::texture_color_target | gpu::texture_sampler);
    effects_hdr_format_ = device_->supports_format(effects_hdr_format, gpu::TextureType::tex2d,
                                                   gpu::texture_color_target | gpu::texture_sampler);
    rays_built_ = device_->caps().ray_queries_built;
    rays_capable_ = device_->caps().ray_queries;
    rays_meshes_ = max_meshes;
    rays_textures_ = max_textures;
    if (rays_capable_ && !ray_masks_.resize(max_textures))
        return SL_ERROR_OUT_OF_MEMORY;
    if (rays_wanted && !rays_capable_) {
        SL_WARN("render", "%s: the GPU sink runs without the scene's ray structures", rays_missing_reason());
    } else if (rays_wanted) {
        rays_ = rays_fed_ = make_rays();
        if (!rays_)
            return SL_ERROR_OUT_OF_MEMORY;
        ready_rays(*rays_);
        rays_wanted_.store(true, std::memory_order_relaxed);
        classes_want(classes_want_rays, true);
    }
    asked_samples_ = std::max(desc.samples, 1u);
    use_samples(supported_samples(asked_samples_, color_format_));
    shown_samples_.store(samples_, std::memory_order_relaxed);
    if (samples_ != asked_samples_)
        SL_WARN("render", "the GPU cannot draw %u samples a pixel: the GPU sink draws %u", asked_samples_, samples_);
    Targets made;
    if (!create_targets(target_width_, target_height_, made))
        return SL_ERROR_OUT_OF_MEMORY;
    set_targets(made);
    for (uint32_t k = 0; k < clear_kinds; ++k)
        if (!(clear_pipelines_[k] = create_clear_pipeline(static_cast<ClearKind>(k), color_format_, true)))
            return SL_ERROR_UNSUPPORTED;
    {
        gpu::GraphicsPipelineDesc d{};
        d.vertex = shaders_[vs_fullscreen];
        d.fragment = shaders_[fs_copy];
        d.rasterizer.cull = gpu::CullMode::none;
        d.color_targets[0] = color_target(SL_BLEND_OPAQUE);
        d.color_target_count = 1;
        d.debug_name = "copy"; // into a copy target, single-sampled
        if (!(copy_pipeline_ = device_->create_pipeline(d)))
            return SL_ERROR_UNSUPPORTED;
    }
    if (!clear_target())
        return SL_ERROR_IO;
    if (!create_white())
        return SL_ERROR_OUT_OF_MEMORY;
    // Without workers, pipelines are made on the calling thread.
    (void)jobs_.start(std::min(JobSystem::default_worker_count(), max_pipeline_workers));
    // Native shaders, where the device takes SPIR-V. Without the tables, or elsewhere, every material keeps the
    // general shader.
    {
        const std::lock_guard<std::mutex> lock(native_hook_lock);
        native_hook_ = native_hook_set;
        blend_hook_ = blend_hook_set;
    }
    // The blend between ticks on the GPU, where the device runs compute and accepts one of the compiled compute
    // formats (SPIR-V, MSL, DXIL, GLSL, ESSL or SPIR-V via SDL_shadercross); elsewhere the presenter blends on the CPU.
    if (!blend_hook_.cpu && device_->caps().compute &&
        ((device_->caps().shader_formats &
          (gpu::shader_spirv | gpu::shader_msl | gpu::shader_dxil | gpu::shader_glsl | gpu::shader_essl)) != 0 ||
         device_->caps().shader_cross)) {
        // With motion vectors the pair that reads the last present's transforms and writes the previous ones; without
        // them, nothing reads either, and the pair that binds neither (blend_pass.hlsli).
        const sl_shader_blob_set* set =
            sl_shader_blob_library_find(&builtin_shaders, motion_vectors_ ? "blend_motion.comp" : "blend.comp");
        const sl_shader_blob_set* rows = sl_shader_blob_library_find(
            &builtin_shaders, motion_vectors_ ? "blend_motion_rows.comp" : "blend_rows.comp");
        blending_.pipeline = set ? gpu::create_compute_pipeline(*device_, *set) : nullptr;
        blending_.rows_pipeline = rows ? gpu::create_compute_pipeline(*device_, *rows) : nullptr;
        bool ready = blending_.pipeline != nullptr && blending_.rows_pipeline != nullptr;
        for (uint32_t k = 0; k < (motion_vectors_ ? 2u : 1u); ++k)
            ready = ready &&
                    (blending_.dummies[k] = device_->create_buffer({gpu::buffer_compute_write, 16, "blend unused"}));
        gpu_blend_ = ready;
        if (!ready)
            SL_WARN("render", "the GPU sink cannot blend on the GPU: the presenter blends on the CPU");
    }
    // Morph targets at their weights, where the device runs compute (SL_RENDER_FEATURE_MORPH); elsewhere each mesh
    // draws its vertices as given.
    if (device_->caps().compute && (device_->caps().render_features & gpu::feature_morph) != 0) {
        if (const sl_shader_blob_set* set = sl_shader_blob_library_find(&builtin_shaders, "morph.comp"))
            morph_pipeline_ = gpu::create_compute_pipeline(*device_, *set);
        if (!morph_pipeline_)
            SL_WARN("render", "the GPU sink cannot morph: meshes with morph targets draw their vertices as given");
    }
    special_ready_ = supports_native_shaders() && specializations_.resize(specialization_slots_) &&
                     special_index_.resize(size_t{2} * specialization_slots_) &&
                     native_modules_.reserve(size_t{2} * pipeline_slots_) &&
                     native_pipelines_.reserve(pipeline_slots_) && native_waits_.reserve(pipeline_slots_) &&
                     unmade_logged_.resize(specialization_slots_);
    if (special_ready_) {
        // Without workers a pipeline is made by the thread that queues it.
        const unsigned threads = (JobSystem::default_worker_count() + 1) / 4;
        (void)special_jobs_.start(std::clamp(threads, 1u, max_special_workers), pipeline_slots_);
    }
    warm_pipelines();
    // Its queue holds the list's write and the cache's, each one at a time, so a submit never runs one inline.
    if (!list_path_.empty())
        (void)list_writer_.start(1, 2);

    // Dynamic resolution's, started while presents are timed; without it they are not.
    clock_ = mem_new<GpuClock>(*device_);
    // Without it windows show the target bilinear, as they do when its parts cannot be made.
    post_ = mem_new<PostChain>(*device_);
    post_asked_ = *desc.post;
    bool post_made = false;
    if (post_) {
        post_made = post_->init();
        post_->set(*desc.post, false);
    } else {
        SL_WARN("render", "the GPU sink has no post chain: windows show the target bilinear");
    }
    // Without it the effects are not drawn, as when their parts cannot be made.
    effects_chain_ = mem_new<EffectChain>(*device_);
    const bool effects_made = effects_chain_ && effects_chain_->init();
    if (!effects_chain_)
        SL_WARN("render", "the GPU sink has no effects: bloom and ambient occlusion are not drawn");
    find_features(post_made, effects_made);
#if SONAR_WITH_UI
    // Without it the game still runs; only the overlay is not drawn.
    ui_ = mem_new<UiRenderer>(*device_);
    if (ui_ && !ui_->init()) {
        mem_delete(ui_);
        ui_ = nullptr;
    }
    if (!ui_)
        SL_WARN("render", "the GPU sink has no renderer for the overlay: it is not drawn");
#endif
    if (WindowSystem* windows = window_system()) {
        windows->set_gpu_image(device_, color_, overlay());
        if (!windows->attach_gpu_device(device_) && device_->caps().backend != gpu::Backend::gl &&
            allow_gl_fallback(desc, ignore_env)) {
            SL_WARN("render", "primary GPU backend could not present to any open window; falling back to OpenGL");
            return SL_ERROR_UNSUPPORTED;
        }
    }
#if SONAR_WITH_UI
    if (ui_)
        ui_set_default_renderer(ui_);
#endif
    return SL_OK;
}

// ---- Resources (game thread) ------------------------------------------------------------------------------------

void GpuSink::mesh_created(uint32_t id, const Mesh& mesh, const void* vertices, const void* indices,
                           const uint32_t* term_starts, const sl_mesh_term* terms, const float* morph_positions,
                           const float* morph_normals) {
    feed_ray_mesh(id, mesh, vertices, indices, term_starts, terms);
    MeshMirror& m = meshes_[handle_index(id)];
    m = {};
    m.id = id;
    mesh_bounds_[handle_index(id)] = {};
    MeshMirror made = m;
    if (const char* problem = mirror_layout(mesh, made)) {
        SL_WARN("render", "mesh \"%s\" %s: it is not drawn", mesh.name, problem);
        return;
    }
    const uint32_t stride = mesh.vertex_stride;
    const uint32_t index_size = made.index_size == gpu::IndexSize::u32 ? 4 : 2;
    const uint64_t vertex_bytes = uint64_t{mesh.vertex_count} * stride;
    const uint64_t index_bytes = mesh.index_format == SL_INDEX_NONE ? 0 : uint64_t{mesh.index_count} * index_size;

    // The mesh's ranges in the buffers of its stride and index size, its vertices at a multiple of the stride, and
    // ranges and copies in multiples of 4 bytes, which some backends copy in.
    const auto round4 = [](uint64_t n) { return static_cast<uint32_t>((n + 3) & ~uint64_t{3}); };
    uint32_t vertex_offset = 0, index_offset = 0;
    if (vertex_bytes + index_bytes <= UINT32_MAX - 7) {
        made.vertex_bytes = round4(vertex_bytes);
        made.vertex_block = place(PoolKind::vertices, stride, made.vertex_bytes, std::lcm(stride, 4u), vertex_offset);
        if (made.vertex_block && index_bytes) {
            made.index_bytes = round4(index_bytes);
            made.index_block = place(PoolKind::indices, index_size, made.index_bytes, 4, index_offset);
        }
    }
    // A mesh with weights: four floats a vertex in the weights buffers, entry by entry, as mesh.hlsli reads them;
    // with terms, a row a vertex and two a term (mesh_terms).
    uint32_t weights_offset = 0;
    const uint64_t weight_rows = made.layout.weights == key_terms
                                     ? uint64_t{mesh.vertex_count} + 2 * uint64_t{mesh.term_count}
                                     : uint64_t{mesh.vertex_count};
    if (made.layout.weights && made.vertex_block && weight_rows * weight_bytes <= UINT32_MAX - 7) {
        made.weights_bytes = static_cast<uint32_t>(weight_rows * weight_bytes);
        made.weights_block = place(PoolKind::weights, 0, made.weights_bytes, weight_bytes, weights_offset);
        if (made.weights_block) {
            made.weights = made.weights_block->buffer;
            made.first_weight = weights_offset / weight_bytes;
        }
    }
    if (made.vertex_block) {
        made.vertices = made.vertex_block->buffer;
        made.base_vertex = vertex_offset / stride;
    }
    if (made.index_block) {
        made.indices = made.index_block->buffer;
        made.first_index = index_offset / index_size;
    }
    // Where specialized shaders draw, the only ones that read them, a triangle mesh's normals when it has none of its
    // own, made whether made normals are on or not, so that turning them on lights every mesh already made as one made
    // after (reads_made_normals reads them only while on): in its vertex buffer's companion, made with the first of
    // them, as many as the buffer has room for vertices of its stride, so each is at its vertex's place.
    Vector<float> normals;
    if (made.vertex_block && special_ready_ && mesh.primitive == SL_PRIMITIVE_TRIANGLES && !mesh.terms &&
        made.layout.normal_format == no_vector && make_normals(mesh, vertices, indices, normals)) {
        SharedBuffer& block = *made.vertex_block;
        const uint64_t size = uint64_t{block.ranges.capacity()} / stride * (3 * sizeof(float));
        if (!block.normals && size <= UINT32_MAX)
            block.normals = device_->create_buffer({gpu::buffer_vertex, static_cast<uint32_t>(size), "made normals"});
        made.normals = block.normals;
        if (!made.normals)
            normals.reset();
    }
    Vector<float> weights;
    const bool weights_given = made.layout.weights == key_terms ? term_starts != nullptr : vertices != nullptr;
    if (made.weights && weights_given && weights.resize(size_t{made.weights_bytes} / sizeof(float))) {
        if (made.layout.weights == key_terms)
            mesh_terms(mesh, term_starts, terms, weights.data());
        else
            mesh_weights(mesh, static_cast<const uint8_t*>(vertices), weights.data());
    }
    if (!made.vertex_block || (index_bytes && !made.index_block) || (made.layout.weights && !made.weights) ||
        (made.weights && weights_given && weights.empty()) ||
        !stage_mesh(made, vertices, static_cast<uint32_t>(vertex_bytes), indices, static_cast<uint32_t>(index_bytes),
                    normals, weights)) {
        SL_WARN("render", "mesh \"%s\" could not be copied to the GPU: it is not drawn", mesh.name);
        give_back(made.vertex_block, vertex_offset, made.vertex_bytes);
        give_back(made.index_block, index_offset, made.index_bytes);
        give_back(made.weights_block, weights_offset, made.weights_bytes);
        return;
    }
    if (made.normals)
        normals_made_.fetch_add(1, std::memory_order_relaxed);
    // Its morph targets, where the sink morphs: its vertices, or with terms its weights' rows, and their deltas in a
    // buffer of their own, which the frames that give it weights morph from. Without them it draws as given.
    const bool termed = made.layout.weights == key_terms;
    if (mesh.morph_target_count && morph_positions && (features_ & SL_RENDER_FEATURE_MORPH) != 0 &&
        (!termed || !weights.empty())) {
        const uint32_t elements = termed ? mesh.term_count : mesh.vertex_count;
        const uint64_t data_bytes = termed ? uint64_t{made.weights_bytes} : vertex_bytes;
        const uint64_t deltas =
            uint64_t{elements} * 3 * mesh.morph_target_count * (morph_normals ? 2u : 1u) * sizeof(float);
        const uint64_t size = data_bytes + deltas;
        if (size <= UINT32_MAX)
            made.morph =
                device_->create_buffer({gpu::buffer_compute_read, static_cast<uint32_t>(size), "morph targets"});
        made.morph_targets = mesh.morph_target_count;
        made.morph_flags = mesh.morph_flags;
        made.vertex_count = mesh.vertex_count;
        made.term_count = termed ? mesh.term_count : 0u;
        made.morph_normals = morph_normals != nullptr;
        if (!made.morph || !stage_morph(made, termed ? static_cast<const void*>(weights.data()) : vertices,
                                        static_cast<uint32_t>(data_bytes), elements, morph_positions, morph_normals)) {
            SL_WARN("render", "mesh \"%s\"'s morph targets could not be copied to the GPU: it draws as given",
                    mesh.name);
            device_->release(made.morph);
            made.morph = nullptr;
            made.morph_targets = 0;
        }
    }
    // Whether every vertex's color 0 alpha is 255 (or color 0 has no alpha channel).
    made.alpha_solid = true;
    if (const sl_vertex_attribute* color0 = mesh_attribute(mesh.attributes, mesh.attribute_count, SL_VERTEX_COLOR)) {
        const auto fmt = static_cast<uint32_t>(color0->format);
        if (fmt == SL_VERTEX_FLOAT3) {
            made.alpha_solid = true;
        } else if (!vertices) {
            made.alpha_solid = false;
        } else if (fmt == SL_VERTEX_UNORM8X4 && color0->offset + 4u <= stride) {
            const auto* bytes = static_cast<const uint8_t*>(vertices);
            for (uint32_t v = 0; v < mesh.vertex_count; ++v) {
                if (bytes[size_t{v} * stride + color0->offset + 3u] != 255) {
                    made.alpha_solid = false;
                    break;
                }
            }
        } else if (fmt == SL_VERTEX_FLOAT4 && color0->offset + 16u <= stride) {
            const auto* bytes = static_cast<const uint8_t*>(vertices);
            for (uint32_t v = 0; v < mesh.vertex_count; ++v) {
                float a = 0.0f;
                std::memcpy(&a, bytes + size_t{v} * stride + color0->offset + 12u, sizeof a);
                if (!(a >= 1.0f)) {
                    made.alpha_solid = false;
                    break;
                }
            }
        } else {
            made.alpha_solid = false;
        }
    }
    // Its bounds for the shadow pass's cull, which may be none.
    MeshBounds bounds;
    (void)mesh_bounds(mesh, vertices, term_starts, terms, bounds, morph_positions);
    mesh_bounds_[handle_index(id)] = std::move(bounds);
    m = made;
}

void GpuSink::mesh_destroyed(uint32_t id) {
    MeshMirror& m = meshes_[handle_index(id)];
    const MeshMirror gone = m;
    m = {};
    mesh_bounds_[handle_index(id)] = {};
    drop_staged(id, false);
    if (rays_fed_)
        rays_fed_->mesh_destroyed(id);
    give_back(gone.vertex_block, gone.base_vertex * gone.layout.stride, gone.vertex_bytes);
    give_back(gone.index_block, gone.first_index * (gone.index_size == gpu::IndexSize::u32 ? 4u : 2u),
              gone.index_bytes);
    give_back(gone.weights_block, gone.first_weight * weight_bytes, gone.weights_bytes);
    device_->release(gone.morph); // freed once the GPU is done with it
}

SharedBuffer* GpuSink::place(PoolKind kind, uint32_t key, uint32_t size, uint32_t align, uint32_t& offset) {
    SharedPool* pool = nullptr;
    for (SharedPool& p : pools_)
        if (p.kind == kind && p.key == key)
            pool = &p;
    if (!pool) {
        SharedPool* added = pools_.emplace_back();
        if (!added)
            return nullptr;
        pool = added;
        pool->kind = kind;
        pool->key = key;
    }
    const bool index = kind == PoolKind::indices;
    const uint64_t completed = completed_.load(std::memory_order_acquire);
    for (SharedBuffer* b : pool->buffers) {
        offset = b->ranges.allocate(size, align, completed);
        if (offset != BufferRanges::none) {
            ++b->meshes;
            return b;
        }
    }
    // None has room: a buffer of 1 MiB for vertices or weights or 256 KiB for indices first, then twice the newest,
    // up to 256 MiB, or the mesh's size when larger.
    constexpr uint64_t largest = uint64_t{256} << 20;
    uint64_t capacity = index ? uint64_t{256} << 10 : uint64_t{1} << 20;
    if (!pool->buffers.empty())
        capacity = std::min(uint64_t{pool->buffers[pool->buffers.size() - 1]->ranges.capacity()} * 2, largest);
    capacity = std::max(capacity, uint64_t{size});
    SharedBuffer* b = mem_new<SharedBuffer>(static_cast<uint32_t>(capacity));
    if (!b)
        return nullptr;
    static constexpr uint32_t usages[] = {gpu::buffer_vertex, gpu::buffer_index, gpu::buffer_graphics_storage};
    static constexpr const char* names[] = {"mesh vertices", "mesh indices", "mesh weights"};
    const auto k = static_cast<uint32_t>(kind);
    b->buffer = device_->create_buffer({usages[k], static_cast<uint32_t>(capacity), names[k]});
    offset = b->buffer ? b->ranges.allocate(size, align, completed) : BufferRanges::none;
    if (offset == BufferRanges::none || !pool->buffers.push_back(b)) {
        device_->release(b->buffer);
        mem_delete(b);
        return nullptr;
    }
    ++b->meshes;
    return b;
}

void GpuSink::give_back(SharedBuffer* block, uint32_t offset, uint32_t size) {
    if (!block)
        return;
    // Every present that could draw the mesh was submitted before the renderer let go of its last frame holding it,
    // and counted, so the next to be submitted is after them all.
    block->ranges.release(offset, size, presents_.load(std::memory_order_acquire) + 1);
    if (--block->meshes != 0)
        return;
    for (SharedPool& p : pools_) {
        for (size_t i = 0; i < p.buffers.size(); ++i) {
            if (p.buffers[i] != block)
                continue;
            if (p.buffers.size() > 1) {
                device_->release(block->buffer); // freed once the GPU is done with it
                device_->release(block->normals);
                mem_delete(block);
                p.buffers.erase(i);
            }
            return;
        }
    }
}

void GpuSink::material_created(uint32_t id, const Material& material) {
    MaterialMirror& m = materials_[handle_index(id)];
    m.id = id;
    m.blend = static_cast<uint8_t>(material.blend);
    m.cull = static_cast<uint8_t>(material.cull);
    m.depth = static_cast<uint8_t>((material.flags & (SL_MATERIAL_NO_DEPTH_TEST | SL_MATERIAL_NO_DEPTH_WRITE)) |
                                   static_cast<uint32_t>(material.depth_compare) << depth_compare_shift);
    m.equation = material.blend_equation;
    m.writes = static_cast<uint8_t>(material.flags & (SL_MATERIAL_NO_COLOR_WRITE | SL_MATERIAL_NO_ALPHA_WRITE));
    m.alpha_cutoff = material.alpha_cutoff;
    m.depth_offset = material.depth_offset;
    m.combiner = material.has_combiner;
    m.constant_alpha = false;
    m.combiner_shader = 0;
    m.depth_texture = 0;
    m.stage_count = 0;
    m.swap = 0;
    m.alpha_test = 0;
    m.fog = 0;
    m.indirect_count = 0;
    std::memset(m.indirects, 0, sizeof m.indirects);
    std::memset(m.stages, 0, sizeof m.stages);
    m.texgen_count = 0;
    std::memset(m.texgens, 0, sizeof m.texgens);
    m.projected = 0;
    m.channel_count = 0;
    std::memset(m.channels, 0, sizeof m.channels);
    m.lights = false;
    m.lit = false;
    m.light_slots = 0;
    m.specialization = 0;
    m.cutout = false;
    m.rays = CutoutRecipe{};
    m.hits = hit_recipe(material);
    if (material.blend == SL_BLEND_OPAQUE &&
        (material.alpha_cutoff > 0.0f || (material.has_combiner && material.combiner.alpha_test)))
        m.rays = cutout_recipe(material);
    if (!material.has_combiner)
        return;
    pack_combiner(material.combiner, m);
    if (!special_ready_)
        return;
    const Specialization special = specialization_of(m);
    if (!native_hook_.native || native_hook_.native(native_hook_.user, special))
        m.specialization = find_specialization(special);
    m.cutout = m.specialization != 0 && m.blend == SL_BLEND_OPAQUE && m.combiner_shader != combiner_early_depth &&
               smooths_cutouts(special);
}

uint16_t GpuSink::find_specialization(const Specialization& special) {
    const uint32_t mask = static_cast<uint32_t>(special_index_.size()) - 1;
    for (uint32_t i = hash_bytes(&special, sizeof special);; ++i) {
        uint16_t& entry = special_index_[i & mask];
        if (entry) {
            if (specializations_[entry - 1u] == special)
                return entry;
            continue; // the index is never more than half full
        }
        if (specialization_count_ == specialization_slots_) {
            if (!specializations_full_logged_) {
                specializations_full_logged_ = true;
                SL_WARN("render",
                        "the GPU sink holds %u specialized shaders: materials needing another keep the general "
                        "shader; sl_render_desc.max_specializations sets how many",
                        specialization_slots_);
            }
            return 0;
        }
        specializations_[specialization_count_] = special;
        return entry = static_cast<uint16_t>(++specialization_count_);
    }
}

void GpuSink::texture_created(uint32_t id, const Texture& logical, const void* data) {
    TextureMirror& t = textures_[handle_index(id)];
    t = {};
    t.id = id;
    t.size = (logical.width & 0xFFFFu) | (logical.height & 0xFFFFu) << 16;
    t.copy_target = (logical.flags & SL_TEXTURE_COPY_TARGET) != 0;
    const void* const given = data;
    // A copy target is made at the render scale, as copies write it, with each texel it starts with repeated over
    // its pixels. It is RGBA8 of one level.
    Texture texture{};
    texture.width = logical.width;
    texture.height = logical.height;
    texture.format = logical.format;
    texture.mip_count = logical.mip_count;
    texture.flags = logical.flags;
    std::memcpy(texture.name, logical.name, sizeof texture.name);
    texture.pack = logical.pack;
    Vector<uint32_t> scaled;
    const uint32_t scale = copy_scale_.load(std::memory_order_acquire);
    t.scale = static_cast<uint8_t>(scale);
    if (t.copy_target && scale > 1) {
        texture.width = logical.width * scale;
        texture.height = logical.height * scale;
        if (data) {
            if (!scaled.resize(size_t{texture.width} * texture.height)) {
                SL_WARN("render", "texture \"%s\" could not be scaled: draws that bind it are drawn untextured",
                        texture.name);
                return;
            }
            const auto* in = static_cast<const uint8_t*>(data);
            for (uint32_t y = 0; y < texture.height; ++y)
                for (uint32_t x = 0; x < texture.width; ++x)
                    std::memcpy(&scaled[size_t{y} * texture.width + x],
                                in + (size_t{y / scale} * logical.width + x / scale) * 4, 4);
            data = scaled.data();
        }
    }
    // RGB565 and BC1 become RGBA8 where the device cannot sample them, and BC1 too where its sides are not whole
    // blocks, which not every backend takes.
    const gpu::Caps& caps = device_->caps();
    gpu::Format format = gpu::Format::rgba8_unorm;
    bool convert = false;
    switch (texture.format) {
    case SL_TEXTURE_RGBA8: break;
    case SL_TEXTURE_R8:
        format = gpu::Format::r8_unorm;
        t.swizzle = swizzle_rrrr;
        break;
    case SL_TEXTURE_RG8:
        format = gpu::Format::rg8_unorm;
        t.swizzle = swizzle_rrrg;
        break;
    case SL_TEXTURE_RGB565:
        convert = !caps.texture_b5g6r5;
        format = convert ? gpu::Format::rgba8_unorm : gpu::Format::b5g6r5_unorm;
        break;
    case SL_TEXTURE_RGBA4444:
    case SL_TEXTURE_RGB5A1:
        convert = true;
        format = gpu::Format::rgba8_unorm;
        break;
    case SL_TEXTURE_BC1:
        convert = !caps.texture_bc || texture.width % 4 != 0 || texture.height % 4 != 0;
        format = convert ? gpu::Format::rgba8_unorm : gpu::Format::bc1_unorm;
        break;
    case SL_TEXTURE_BC2:
    case SL_TEXTURE_BC3:
    case SL_TEXTURE_BC7:
        if (!can_sample(texture.format)) {
            SL_WARN("render",
                    "texture \"%s\" is in a BC format the GPU cannot sample: draws that bind it are drawn "
                    "untextured",
                    texture.name);
            return;
        }
        format = texture.format == SL_TEXTURE_BC2   ? gpu::Format::bc2_unorm
                 : texture.format == SL_TEXTURE_BC3 ? gpu::Format::bc3_unorm
                                                    : gpu::Format::bc7_unorm;
        break;
    }
    const bool dynamic = (logical.flags & SL_TEXTURE_DYNAMIC) != 0;
    // Made levels are for a static texture of one level, held in a format the device draws into: its own, or RGBA8 for
    // a block-compressed one where the device's blit decodes it.
    t.format = format;
    t.mips = static_cast<uint8_t>(std::min(texture.mip_count, 255u));
    t.levels_fit = !t.copy_target && !dynamic && texture.mip_count <= 1 && (texture.width > 1 || texture.height > 1) &&
                   (levels_format(format) == format || levels_decode_) &&
                   (levels_formats_ >> static_cast<uint32_t>(levels_format(format)) & 1) != 0;

    const uint64_t total = upload_bytes(format, texture);
    if (total > UINT32_MAX) {
        SL_WARN("render", "texture \"%s\" is larger than 4 GiB: draws that bind it are drawn untextured", texture.name);
        return;
    }
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = format;
    desc.usage = gpu::texture_sampler | (t.copy_target ? gpu::texture_color_target : 0u);
    desc.width = texture.width;
    desc.height = texture.height;
    desc.mip_levels = texture.mip_count;
    desc.debug_name = texture.name[0] ? texture.name : "texture";
    gpu::Texture* made = device_->create_texture(desc);
    if (!made || !stage_texture(id, made, texture, format, static_cast<uint32_t>(total), data)) {
        SL_WARN("render", "texture \"%s\" could not be made on the GPU: draws that bind it are drawn untextured",
                texture.name);
        device_->release(made);
        return;
    }
    t.texture = made;
    t.orig_format = logical.format;
    if (!t.copy_target && !dynamic && given && improved_effects_wanted()) {
        if (compute_effect_texture_stats(logical.format, logical.width, logical.height, given, t.effect_stats))
            std::atomic_ref<uint32_t>(t.effect_stats_packed)
                .store(pack_effect_texture_stats(t.effect_stats), std::memory_order_release);
        if (logical.width <= 256 && logical.height <= 256 && logical.format != SL_TEXTURE_BC7) {
            const uint64_t l0_bytes = texture_level_bytes(logical.format, logical.width, logical.height);
            if (l0_bytes > 0 && l0_bytes <= (1u << 20) && t.effect_level0.resize(static_cast<size_t>(l0_bytes)))
                std::memcpy(t.effect_level0.data(), given, static_cast<size_t>(l0_bytes));
        }
    }
    if (dynamic) {
        t.alpha_kind = CutoutMaskKind::unknown;
        return;
    }
    if (const uint64_t serial = levels_serial_.load(std::memory_order_acquire); serial && t.levels_fit)
        queue_levels(t, serial);
    if (hits_fed_) {
        const std::lock_guard<std::mutex> lock(staged_.mutex);
        queue_hit_copy(t);
    }
    // Its alpha as rays test cut-outs by it: build the sampled mask on creation only while rays are wanted; if rays
    // turn on later, feed_rays() builds any missing masks from resources.textures.
    if (rays_wanted_.load(std::memory_order_relaxed))
        keep_ray_mask(id, logical, given);
    if (const uint32_t idx = handle_index(id); idx < ray_masks_.size() && ray_masks_[idx].id == id)
        t.alpha_kind = ray_masks_[idx].mask.kind;
    else
        t.alpha_kind = cutout_alpha_kind(logical, given);
}

void GpuSink::texture_updated(uint32_t id, const Texture& logical, const void* data) {
    TextureMirror& t = textures_[handle_index(id)];
    if (t.id != id || !t.texture || !data)
        return;
    const uint64_t total = upload_bytes(t.format, logical);
    if (total > UINT32_MAX)
        return;
    {
        const std::lock_guard<std::mutex> lock(staged_.mutex);
        // Coalesce with any unrecorded upload already queued for this texture so multiple updates in one frame stage
        // once without allocating extra transfer bytes or GPU copies.
        for (size_t i = staged_.copies.size(); i-- > staged_.recorded;) {
            const StagedCopy& c = staged_.copies[i];
            if (c.id == id && c.texture == t.texture && c.level == 0 && c.width == logical.width &&
                c.height == logical.height) {
                uint8_t* dst = staged_.bytes.data() + c.from;
                const auto* in = static_cast<const uint8_t*>(data);
                if (t.format == gpu::Format::rgba8_unorm && logical.format == SL_TEXTURE_RGB565)
                    rgb565_to_rgba8(in, logical.width, logical.height, dst);
                else if (t.format == gpu::Format::rgba8_unorm && logical.format == SL_TEXTURE_RGBA4444)
                    rgba4444_to_rgba8(in, logical.width, logical.height, dst);
                else if (t.format == gpu::Format::rgba8_unorm && logical.format == SL_TEXTURE_RGB5A1)
                    rgb5a1_to_rgba8(in, logical.width, logical.height, dst);
                else
                    std::memcpy(
                        dst, in,
                        static_cast<size_t>(texture_level_bytes(logical.format, logical.width, logical.height)));
                return;
            }
        }
    }
    (void)stage_texture(id, t.texture, logical, t.format, static_cast<uint32_t>(total), data);
}

void GpuSink::texture_destroyed(uint32_t id) {
    TextureMirror& t = textures_[handle_index(id)];
    drop_staged(id, true);
    // Its small copy, recorded or not, and its layer; a command buffer that holds the texture keeps it alive.
    if (t.hit_layer != hit_none) {
        const std::lock_guard<std::mutex> lock(staged_.mutex);
        for (size_t i = hits_.copies.size(); i-- > 0;)
            if (hits_.copies[i].id == id)
                hits_.copies.erase(i);
        hits_.layers.free(t.hit_layer);
        hit_texture_layers_.store(hits_.layers.used(), std::memory_order_relaxed);
    }
    if (const uint32_t i = handle_index(id); i < ray_masks_.size() && ray_masks_[i].id == id)
        ray_masks_[i] = {};
    if (rays_fed_)
        rays_fed_->texture_destroyed(id);
    // The main thread may hold a rescaled copy of it, its replacement or its made levels, which it releases at the
    // next present; a replacement or levels still staged go now, before the texture their making copies from.
    const bool replaced = replaced_any_.load(std::memory_order_relaxed);
    if (replaced) {
        const std::lock_guard<std::mutex> lock(staged_.mutex);
        for (size_t i = staged_.replacements.size(); i-- > 0;) {
            if (staged_.replacements[i].id != id)
                continue;
            if (!staged_.replacements[i].installed)
                device_->release(staged_.replacements[i].texture);
            staged_.replacements.erase(i);
        }
    }
    if (const size_t idx = handle_index(id); idx < effect_dequant_ready_.size())
        std::atomic_ref<uint32_t>(effect_dequant_ready_[idx]).store(0u, std::memory_order_release);
    device_->release(t.texture);
    if ((t.copy_target &&
         (rescaled_.load(std::memory_order_acquire) || feedback_any_.load(std::memory_order_acquire))) ||
        replaced) {
        const std::lock_guard<std::mutex> lock(destroyed_mutex_);
        if (!destroyed_copies_.push_back(id))
            SL_WARN("render", "a rescaled copy target or a replacement outlives its texture until its slot is reused");
    }
    t = {};
}

RayCover GpuSink::ray_cover(const sl_draw_desc& d) const {
    const MaterialMirror& m = materials_[handle_index(d.material.id)];
    if (m.blend != SL_BLEND_OPAQUE)
        return RayCover::blended;
    if (m.alpha_cutoff <= 0.0f && (m.alpha_test >> 24) == 0)
        return RayCover::opaque;
    const RayScene::CutoutMesh mesh = rays_->cutout_mesh(d.mesh.id);
    // The mask of the texture its alpha takes: none where its texture was not made, which the draw samples as white.
    const uint32_t slot = cutout_slot(m.rays, d, mesh.uv);
    RayScene::CutoutTexture texture;
    if (slot != CutoutRecipe::none)
        texture = rays_->cutout_texture(d.textures[slot].texture.id);
    return cutout_draw_cover(m.rays, d, {mesh.uv, mesh.color0, mesh.color1}, texture.id ? &texture.mask : nullptr,
                             mesh.attributes != hit_none, mesh.solid);
}

CutoutRecord GpuSink::cutout_record(const sl_resolved_frame& frame, const RayDraw& r) const {
    const sl_draw_desc& d = frame.draws[r.draw].desc;
    const CutoutRecipe& recipe = materials_[handle_index(d.material.id)].rays;
    const RayScene::CutoutMesh mesh = rays_->cutout_mesh(r.mesh);
    const uint32_t slot = cutout_slot(recipe, d, mesh.uv);
    RayScene::CutoutTexture texture;
    if (slot != CutoutRecipe::none)
        texture = rays_->cutout_texture(d.textures[slot].texture.id);
    uint32_t ids[2];
    cutout_generator_xforms(recipe, d, ids);
    const float (*rows[2])[4] = {nullptr, nullptr};
    for (uint32_t k = 0; k < 2; ++k)
        if (ids[k] && ids[k] <= frame.xform_count)
            rows[k] = frame.xforms[ids[k] - 1].m;
    CutoutRecord c =
        cutout_draw_record(recipe, d, slot, cutout_constant(recipe, d.combiner_params, d.color),
                           texture.id ? &texture.mask : nullptr, texture.width, texture.height, rows[0], rows[1]);
    c.attributes = mesh.attributes;
    c.indices = mesh.indices;
    c.first = r.first;
    if (texture.id && texture.mask.kind == CutoutMaskKind::mask)
        c.mask = texture.at;
    return c;
}

HitRecord GpuSink::hit_record_of(const sl_resolved_frame& frame, const RayDraw& r) const {
    const sl_draw_desc& d = frame.draws[r.draw].desc;
    const MaterialMirror& material = materials_[handle_index(d.material.id)];
    const HitRecipe& recipe = material.hits;
    const RayScene::CutoutMesh mesh = rays_->cutout_mesh(r.mesh);
    const HitPlace place{mesh.attributes, mesh.indices, r.first, hit_none}; // build places the skinned positions
    const float (*rows[2])[4] = {nullptr, nullptr};
    float scale[2] = {1.0f, 1.0f};
    uint32_t layer = hit_none, sampling = 0;
    // Its texture's copy where the slot holds a texture whose copy is ready, as the draw samples it: by the
    // generator's matrices, by the texels its coordinates span over the texture's; a draw without a combiner and
    // coordinates samples none.
    if (recipe.texture != HitRecipe::none && recipe.texture < d.texture_count && d.textures &&
        (material.combiner || mesh.uv)) {
        const sl_texture_binding& b = d.textures[recipe.texture];
        const uint32_t id = b.texture.id;
        const size_t index = handle_index(id);
        if (id && index < hits_.ready.size() && static_cast<uint32_t>(hits_.ready[index]) == id) {
            const TextureMirror& t = textures_[index];
            layer = static_cast<uint32_t>(hits_.ready[index] >> 32);
            sampling = hit_sampling(static_cast<uint32_t>(b.sampler.wrap_u), static_cast<uint32_t>(b.sampler.wrap_v),
                                    t.swizzle);
            const uint32_t n = recipe.generator == HitRecipe::none ? 0u : recipe.generator;
            if (recipe.generator != HitRecipe::none) {
                for (uint32_t k = 0; k < 2; ++k) {
                    const uint32_t entry = k * SL_COMBINER_MAX_TEXGENS + n;
                    const uint32_t xform =
                        entry < d.texture_xform_count && d.texture_xforms ? d.texture_xforms[entry].id : 0;
                    if (xform && xform <= frame.xform_count)
                        rows[k] = frame.xforms[xform - 1].m;
                }
            }
            const uint32_t width = t.size & 0xFFFFu, height = t.size >> 16;
            if (d.combiner_params) {
                const uint16_t (&size)[2] = d.combiner_params->texcoord_size[n];
                if (size[0] && width)
                    scale[0] = static_cast<float>(size[0]) / static_cast<float>(width);
                if (size[1] && height)
                    scale[1] = static_cast<float>(size[1]) / static_cast<float>(height);
            }
        }
    }
    float matrix[2][3];
    hit_matrix(rows[0], rows[1], scale[0], scale[1], matrix);
    return hit_record(recipe, place, d.combiner_params, d.color, matrix, layer, sampling);
}

bool GpuSink::stage_texture(uint32_t id, gpu::Texture* made, const Texture& texture, gpu::Format format, uint32_t total,
                            const void* data) {
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    const size_t start = staged_.bytes.size(), copies = staged_.copies.size();
    if (!grow_staged(total))
        return false; // the staged bytes grow as zeros, which a copy target without data starts as
    uint8_t* bytes = staged_.bytes.data() + start;
    const auto* in = static_cast<const uint8_t*>(data);
    uint32_t offset = 0;
    for (uint32_t level = 0; level < texture.mip_count; ++level) {
        const uint32_t w = texture_level_side(texture.width, level), h = texture_level_side(texture.height, level);
        const size_t in_bytes = static_cast<size_t>(texture_level_bytes(texture.format, w, h));
        offset = (offset + level_alignment - 1) & ~(level_alignment - 1);
        if (in) {
            if (format == gpu::Format::rgba8_unorm && texture.format == SL_TEXTURE_RGB565)
                rgb565_to_rgba8(in, w, h, bytes + offset);
            else if (format == gpu::Format::rgba8_unorm && texture.format == SL_TEXTURE_RGBA4444)
                rgba4444_to_rgba8(in, w, h, bytes + offset);
            else if (format == gpu::Format::rgba8_unorm && texture.format == SL_TEXTURE_RGB5A1)
                rgb5a1_to_rgba8(in, w, h, bytes + offset);
            else if (format == gpu::Format::rgba8_unorm && texture.format == SL_TEXTURE_BC1)
                bc1_to_rgba8(in, w, h, bytes + offset);
            else
                std::memcpy(bytes + offset, in, in_bytes);
            in += in_bytes;
        }
        if (!staged_.copies.push_back({id, static_cast<uint32_t>(start) + offset, made, nullptr, level, w, h, 0, 0})) {
            (void)staged_.copies.resize(copies);
            (void)staged_.bytes.resize(start);
            return false;
        }
        offset += gpu::format_bytes(format, w, h);
    }
    return true;
}

bool GpuSink::stage_effect_texture(uint32_t id, gpu::Texture* made, uint32_t width, uint32_t height, uint32_t mips,
                                   const Vector<uint16_t>& half_texels) {
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    const size_t start = staged_.bytes.size(), copies = staged_.copies.size();
    uint64_t total = 0;
    for (uint32_t lv = 0; lv < mips; ++lv) {
        const uint32_t w = texture_level_side(width, lv), h = texture_level_side(height, lv);
        total = (total + level_alignment - 1) & ~uint64_t{level_alignment - 1};
        total += gpu::format_bytes(effects_hdr_format, w, h);
    }
    if (total > UINT32_MAX || !grow_staged(total))
        return false;
    uint8_t* bytes = staged_.bytes.data() + start;
    const uint16_t* src = half_texels.data();
    uint32_t offset = 0;
    for (uint32_t lv = 0; lv < mips; ++lv) {
        const uint32_t w = texture_level_side(width, lv), h = texture_level_side(height, lv);
        const uint32_t level_bytes = gpu::format_bytes(effects_hdr_format, w, h);
        offset = (offset + level_alignment - 1) & ~(level_alignment - 1);
        std::memcpy(bytes + offset, src, level_bytes);
        src += size_t{w} * h * 4;
        if (!staged_.copies.push_back({id, static_cast<uint32_t>(start) + offset, made, nullptr, lv, w, h, 0, 0})) {
            (void)staged_.copies.resize(copies);
            (void)staged_.bytes.resize(start);
            return false;
        }
        offset += level_bytes;
    }
    if (!staged_.replacements.push_back({id, made, false, stand_in_effect_dequant})) {
        (void)staged_.copies.resize(copies);
        (void)staged_.bytes.resize(start);
        return false;
    }
    return true;
}

void GpuSink::ensure_effect_dequant(TextureMirror& t) {
    if (t.effect_tried || t.effect_level0.empty() || t.copy_target || !t.texture || !effects_hdr_format_)
        return;
    t.effect_tried = true;
    const uint32_t w = t.size & 0xFFFFu, h = t.size >> 16;
    if (w == 0 || h == 0) {
        t.effect_level0.reset();
        return;
    }
    const bool want_mips = t.mips > 1 || (levels_serial_.load(std::memory_order_acquire) != 0 && t.levels_fit);
    uint32_t mips = 1;
    if (want_mips) {
        uint32_t s = std::max(w, h);
        while (s > 1) {
            s >>= 1;
            ++mips;
        }
    }
    Vector<uint16_t> half_texels;
    EffectTextureStats stats{};
    if (!reconstruct_effect_texture(t.orig_format, w, h, mips, t.effect_level0.data(), half_texels, stats)) {
        t.effect_level0.reset();
        return;
    }
    t.effect_stats = stats;
    std::atomic_ref<uint32_t>(t.effect_stats_packed).store(pack_effect_texture_stats(stats), std::memory_order_release);
    t.effect_level0.reset();
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = effects_hdr_format;
    desc.usage = gpu::texture_sampler;
    desc.width = w;
    desc.height = h;
    desc.mip_levels = mips;
    desc.debug_name = "effect dequant";
    gpu::Texture* made = device_->create_texture(desc);
    if (!made || !stage_effect_texture(t.id, made, w, h, mips, half_texels)) {
        device_->release(made);
        return;
    }
    replaced_any_.store(true, std::memory_order_relaxed);
}

bool GpuSink::stage_buffer(uint32_t id, gpu::Buffer* buffer, const void* data, uint32_t size) {
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    const size_t start = staged_.bytes.size(), copies = staged_.copies.size();
    if (!grow_staged(size))
        return false;
    std::memcpy(staged_.bytes.data() + start, data, size);
    if (!staged_.copies.push_back({id, static_cast<uint32_t>(start), nullptr, buffer, 0, 0, 0, 0, size})) {
        (void)staged_.copies.resize(copies);
        (void)staged_.bytes.resize(start);
        return false;
    }
    return true;
}

RayScene* GpuSink::make_rays() {
    auto* rays = mem_new<RayScene>(*device_, rays_meshes_, rays_textures_,
                                   sl_shader_blob_library_find(&ray_shaders, "rays_trace.comp"),
                                   sl_shader_blob_library_find(&ray_shaders, "rays_skin.comp"));
    if (!rays || !rays->ok()) {
        SL_ERROR("render", "the GPU sink cannot make the scene of rays: out of memory");
        mem_delete(rays);
        return nullptr;
    }
    return rays;
}

void GpuSink::feed_ray_mesh(uint32_t id, const Mesh& mesh, const void* vertices, const void* indices,
                            const uint32_t* term_starts, const sl_mesh_term* terms) {
    if (rays_fed_)
        rays_fed_->mesh_created(id, mesh, vertices, indices, term_starts, terms,
                                [this](uint32_t mesh_id, gpu::Buffer* buffer, const void* data, uint32_t size) {
                                    return stage_buffer(mesh_id, buffer, data, size);
                                });
}

void GpuSink::keep_ray_mask(uint32_t id, const Texture& texture, const void* data) {
    const uint32_t i = handle_index(id);
    if (i >= ray_masks_.size())
        return;
    KeptMask& k = ray_masks_[i];
    k.id = id;
    k.width = texture.width;
    k.height = texture.height;
    if (!cutout_mask(texture, data, k.words, k.mask)) {
        k.mask = {}; // unknown
        k.words.reset();
    }
    if (rays_fed_)
        rays_fed_->texture_mask(id, k.width, k.height, k.mask, k.words.data());
}

void GpuSink::feed_rays(const Resources& resources) {
    if (RayScene* dropped = rays_dropped_.exchange(nullptr, std::memory_order_acquire)) {
        if (dropped == rays_fed_)
            rays_fed_ = nullptr;
        drop_staged(*dropped);
        mem_delete(dropped); // SDL_GPU frees what the GPU still reads once it is done with it
        classes_want(classes_want_rays, false);
    }
    if (rays_fed_ || !rays_capable_ || !rays_wanted_.load(std::memory_order_relaxed))
        return;
    // Every live mesh, from the data it keeps, as when it was made: a released one may still be drawn.
    rays_fed_ = make_rays();
    if (!rays_fed_)
        return;
    resources.meshes.for_each([this](uint32_t id, const Mesh& m) {
        const uint8_t* data = m.data.data();
        feed_ray_mesh(id, m, data,
                      m.index_format == SL_INDEX_NONE ? nullptr : data + size_t{m.vertex_count} * m.vertex_stride,
                      m.terms ? m.term_starts.data() : nullptr, m.terms ? m.term_list.data() : nullptr);
    });
    // And every live texture's alpha, building any masks skipped while rays were off.
    resources.textures.for_each([this](uint32_t id, const Texture& tex) {
        if (tex.released || (tex.flags & (SL_TEXTURE_COPY_TARGET | SL_TEXTURE_DYNAMIC)) != 0)
            return;
        const uint32_t idx = handle_index(id);
        if (idx < ray_masks_.size() && ray_masks_[idx].id != id)
            keep_ray_mask(id, tex, tex.data.empty() ? nullptr : tex.data.data());
    });
    for (const KeptMask& k : ray_masks_)
        if (k.id)
            rays_fed_->texture_mask(k.id, k.width, k.height, k.mask, k.words.data());
    classes_want(classes_want_rays, true);
    rays_made_.store(rays_fed_, std::memory_order_release);
}

void GpuSink::feed_improved_effects(const Resources& resources) {
    if (!improved_effects_wanted()) {
        improved_effects_fed_ = false;
        return;
    }
    if (improved_effects_fed_)
        return;
    improved_effects_fed_ = true;
    resources.textures.for_each([this](uint32_t id, const Texture& logical) {
        if (logical.released || (logical.flags & (SL_TEXTURE_COPY_TARGET | SL_TEXTURE_DYNAMIC)) != 0 ||
            logical.data.empty())
            return;
        const uint32_t idx = handle_index(id);
        if (idx >= textures_.size())
            return;
        TextureMirror& t = textures_[idx];
        if (t.id != id || !t.texture || t.copy_target)
            return;
        if (std::atomic_ref<uint32_t>(t.effect_stats_packed).load(std::memory_order_relaxed) == 0u) {
            if (compute_effect_texture_stats(logical.format, logical.width, logical.height, logical.data.data(),
                                             t.effect_stats))
                std::atomic_ref<uint32_t>(t.effect_stats_packed)
                    .store(pack_effect_texture_stats(t.effect_stats), std::memory_order_release);
        }
        if (!t.effect_tried && t.effect_level0.empty() && logical.width <= 256 && logical.height <= 256 &&
            logical.format != SL_TEXTURE_BC7) {
            const uint64_t l0_bytes = texture_level_bytes(logical.format, logical.width, logical.height);
            if (l0_bytes > 0 && l0_bytes <= logical.data.size() && l0_bytes <= (1u << 20) &&
                t.effect_level0.resize(static_cast<size_t>(l0_bytes)))
                std::memcpy(t.effect_level0.data(), logical.data.data(), static_cast<size_t>(l0_bytes));
        }
    });
}

void GpuSink::feed_hits() {
    const bool wanted = hits_wanted_.load(std::memory_order_relaxed);
    if (wanted == hits_fed_)
        return;
    hits_fed_ = wanted;
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    if (wanted) {
        hits_.on = true;
        hits_.backlog = true;
        for (TextureMirror& t : textures_)
            if (t.id && t.texture)
                queue_hit_copy(t);
    } else {
        // The copies recorded go with their command buffer, which holds what they read.
        hits_.on = false;
        hits_.reset = true;
        hits_.backlog = false;
        hits_.copies.clear();
        hits_.layers = HitLayers{};
        for (TextureMirror& t : textures_)
            t.hit_layer = hit_none;
    }
    hit_texture_layers_.store(hits_.layers.used(), std::memory_order_relaxed);
    hit_textures_missed_.store(hits_.layers.missed(), std::memory_order_relaxed);
}

void GpuSink::queue_hit_copy(TextureMirror& t) {
    // Not a copy target, whose texels copies write later, nor a block-compressed texture where the device's blit
    // cannot decode it: their hits read white.
    if (t.copy_target || !t.texture || t.hit_layer != hit_none ||
        (gpu::format_info(t.format).block_size != 1 && !levels_decode_))
        return;
    const uint32_t layer = hits_.layers.take();
    if (layer != hit_none) {
        const HitCopy c{t.id, t.texture, layer, t.size & 0xFFFFu, t.size >> 16, t.mips, false};
        if (hits_.copies.push_back(c))
            t.hit_layer = layer;
        else
            hits_.layers.free(layer);
    }
    hit_texture_layers_.store(hits_.layers.used(), std::memory_order_relaxed);
    hit_textures_missed_.store(hits_.layers.missed(), std::memory_order_relaxed);
}

void GpuSink::take_rays() {
    // A scene taken or given up changes what the frames' preparations decide (rays_traced): they are forgotten, and
    // the present prepares its frame's views itself.
    const auto change = [this](RayScene* scene) {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        rays_ = scene;
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    };
    if (!rays_) {
        if (RayScene* made = rays_made_.exchange(nullptr, std::memory_order_acquire)) {
            ready_rays(*made);
            change(made);
        }
        return;
    }
    if (rays_wanted_now() || rays_building_ || rays_dropped_.load(std::memory_order_relaxed))
        return;
    rays_placed_ = false;
    rays_dropped_.store(rays_, std::memory_order_release);
    change(nullptr);
}

void GpuSink::ready_rays(RayScene& scene) {
    gpu::CommandBuffer* cmd = device_->acquire_command_buffer();
    if (!cmd)
        return;
    if (!scene.build_empty(cmd)) {
        device_->cancel(cmd);
        return;
    }
    scene.submitted(device_->submit(cmd));
}

bool GpuSink::stage_mesh(const MeshMirror& m, const void* vertex_data, uint32_t vertex_bytes, const void* index_data,
                         uint32_t index_bytes, const Vector<float>& normals, const Vector<float>& weights) {
    // Into the ranges as they are, without cycling: a new buffer would leave the other meshes behind.
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    const size_t start = staged_.bytes.size(), copies = staged_.copies.size();
    const auto normal_bytes = static_cast<uint32_t>(m.normals ? normals.size() * sizeof(float) : 0);
    const uint32_t weights_bytes = m.weights ? m.weights_bytes : 0;
    if (!grow_staged(uint64_t{m.vertex_bytes} + m.index_bytes + normal_bytes + weights_bytes))
        return false;
    uint8_t* bytes = staged_.bytes.data() + start;
    if (vertex_data)
        std::memcpy(bytes, vertex_data, vertex_bytes);
    if (index_data && m.indices)
        std::memcpy(bytes + m.vertex_bytes, index_data, index_bytes);
    if (normal_bytes)
        std::memcpy(bytes + m.vertex_bytes + m.index_bytes, normals.data(), normal_bytes);
    const uint32_t weights_from = m.vertex_bytes + m.index_bytes + normal_bytes;
    if (weights_bytes && !weights.empty())
        std::memcpy(bytes + weights_from, weights.data(), weights_bytes);
    const auto from = static_cast<uint32_t>(start);
    const uint32_t index_size = m.index_size == gpu::IndexSize::u32 ? 4 : 2;
    if (!staged_.copies.push_back(
            {m.id, from, nullptr, m.vertices, 0, 0, 0, m.base_vertex * m.layout.stride, m.vertex_bytes}) ||
        (m.indices && !staged_.copies.push_back({m.id, from + m.vertex_bytes, nullptr, m.indices, 0, 0, 0,
                                                 m.first_index * index_size, m.index_bytes})) ||
        (normal_bytes &&
         !staged_.copies.push_back({m.id, from + m.vertex_bytes + m.index_bytes, nullptr, m.normals, 0, 0, 0,
                                    m.base_vertex * 3u * uint32_t{sizeof(float)}, normal_bytes})) ||
        (weights_bytes && !staged_.copies.push_back({m.id, from + weights_from, nullptr, m.weights, 0, 0, 0,
                                                     m.first_weight * weight_bytes, weights_bytes}))) {
        (void)staged_.copies.resize(copies);
        (void)staged_.bytes.resize(start);
        return false;
    }
    return true;
}

bool GpuSink::stage_morph(const MeshMirror& m, const void* data, uint32_t data_bytes, uint32_t elements,
                          const float* positions, const float* normals) {
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    const size_t start = staged_.bytes.size(), copies = staged_.copies.size();
    const uint32_t delta_bytes = elements * 3u * m.morph_targets * uint32_t{sizeof(float)};
    const uint32_t size = data_bytes + delta_bytes * (normals ? 2u : 1u);
    if (!grow_staged(size))
        return false;
    uint8_t* bytes = staged_.bytes.data() + start;
    if (data)
        std::memcpy(bytes, data, data_bytes);
    else
        std::memset(bytes, 0, data_bytes);
    std::memcpy(bytes + data_bytes, positions, delta_bytes);
    if (normals)
        std::memcpy(bytes + data_bytes + delta_bytes, normals, delta_bytes);
    if (!staged_.copies.push_back({m.id, static_cast<uint32_t>(start), nullptr, m.morph, 0, 0, 0, 0, size})) {
        (void)staged_.copies.resize(copies);
        (void)staged_.bytes.resize(start);
        return false;
    }
    return true;
}

bool GpuSink::grow_staged(uint64_t bytes) {
    const uint64_t size = staged_.bytes.size() + ((bytes + level_alignment - 1) & ~uint64_t{level_alignment - 1});
    return size <= UINT32_MAX && staged_.bytes.resize(static_cast<size_t>(size));
}

void GpuSink::drop_staged(uint32_t id, bool texture) {
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    for (size_t i = staged_.copies.size(); i-- > 0;) {
        const StagedCopy& c = staged_.copies[i];
        if (c.id != id || (c.texture != nullptr) != texture)
            continue;
        staged_.copies.erase(i);
        if (i < staged_.recorded)
            --staged_.recorded; // its object stays alive while the command buffer holds it
    }
}

void GpuSink::drop_staged(const RayScene& rays) {
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    for (size_t i = staged_.copies.size(); i-- > 0;) {
        const StagedCopy& c = staged_.copies[i];
        if (c.texture || !rays.stages_into(c.id, c.buffer))
            continue;
        staged_.copies.erase(i);
        if (i < staged_.recorded)
            --staged_.recorded; // its object stays alive while the command buffer holds it
    }
}

bool GpuSink::record_staged(gpu::CommandBuffer* cmd) {
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    if (!record_uploads(cmd))
        return false;
    // After the uploads, which write the textures copied.
    record_hit_copies(cmd);
    return true;
}

bool GpuSink::record_uploads(gpu::CommandBuffer* cmd) {
    const auto bytes = static_cast<uint32_t>(staged_.bytes.size());
    staged_.recorded = staged_.recorded_bytes = 0;
    const uint64_t levels_serial = levels_serial_.load(std::memory_order_acquire);
    const uint64_t turned_on = levels_turned_on_.load(std::memory_order_acquire);
    bool levels = false; // made levels wait for their making
    for (Replacement& r : staged_.replacements) {
        if (!r.from || r.cancelled || r.making != Making::waiting)
            continue;
        if (r.serial == levels_serial)
            levels = true;
        else if (r.serial <= turned_on)
            r.cancelled = true;
    }
    if (staged_.copies.empty() && !levels) {
        staged_.recorded_bytes = bytes; // the bytes of copies dropped go once it is submitted
        return true;
    }
    gpu::TransferBuffer* transfer = staged_.transfer;
    bool own = false, ok = true;
    if (!staged_.copies.empty()) {
        if (bytes > staged_.capacity) {
            const uint64_t capacity = std::bit_ceil(uint64_t{std::max(bytes, staged_least)});
            own = capacity > staged_most;
            transfer = device_->create_transfer_buffer(
                {gpu::TransferUsage::upload, own ? bytes : static_cast<uint32_t>(capacity), "uploads"});
            if (!transfer)
                return false;
            if (!own) {
                device_->release(staged_.transfer);
                staged_.transfer = transfer;
                staged_.capacity = static_cast<uint32_t>(capacity);
            }
        }
        auto* to = static_cast<uint8_t*>(device_->map(transfer, true));
        ok = to != nullptr;
        if (to) {
            std::memcpy(to, staged_.bytes.data(), bytes);
            device_->unmap(transfer);
        }
    }
    gpu::CopyPass* pass = ok ? device_->begin_copy_pass(cmd) : nullptr;
    ok = pass != nullptr;
    for (uint32_t i = 0; ok && i < staged_.copies.size(); ++i) {
        const StagedCopy& c = staged_.copies[i];
        ok = c.texture ? device_->upload(pass, {transfer, c.from, 0, 0},
                                         {c.texture, c.level, 0, 0, 0, 0, c.width, c.height, 1}, false)
                       : device_->upload(pass, transfer, c.from, {c.buffer, c.to, c.size}, false);
    }
    // Made levels: the texture's first level copied into its stand-in, after the uploads that may write it, and
    // the rest made from it once the pass ends. A block-compressed texture's first level is blitted there instead,
    // texel for texel, which decodes it.
    for (Replacement& r : staged_.replacements) {
        if (!ok || !r.from || r.cancelled || r.making != Making::waiting || r.serial != levels_serial)
            continue;
        if (!r.decode)
            ok = device_->copy(pass, {r.from, 0, 0, 0, 0, 0, r.width, r.height, 1}, {r.texture, 0, 0, 0, 0, 0}, false);
        r.making = Making::recording;
    }
    if (pass)
        device_->end_copy_pass(pass);
    for (const Replacement& r : staged_.replacements) {
        if (!ok || r.making != Making::recording)
            continue;
        if (r.decode) {
            gpu::BlitDesc first{};
            first.source = {r.from, 0, 0, 0, 0, 0, r.width, r.height, 1};
            first.destination = {r.texture, 0, 0, 0, 0, 0, r.width, r.height, 1};
            first.filter = gpu::Filter::nearest;
            first.load = gpu::LoadOp::dont_care;
            ok = device_->blit(cmd, first);
        }
        ok = ok && device_->generate_mipmaps(cmd, r.texture);
    }
    if (own)
        device_->release(transfer); // freed once the copies finished
    if (ok) {
        staged_.recorded = static_cast<uint32_t>(staged_.copies.size());
        staged_.recorded_bytes = bytes;
        for (Replacement& r : staged_.replacements) {
            if (r.making != Making::recording)
                continue;
            const size_t index = handle_index(r.id);
            std::atomic_ref<uint64_t> stand_in(stand_ins_[index]);
            const uint64_t now = stand_in.load(std::memory_order_relaxed);
            const auto kind = static_cast<uint32_t>(now >> 32);
            const bool pack =
                static_cast<uint32_t>(now) == r.id && (kind == stand_in_pack || kind == stand_in_pack_levels);
            if (r.cancelled || r.serial != levels_serial || pack)
                continue;
            ScaledCopy& c = scaled_copies_[index];
            if (c.id != r.id) {
                retire(c.texture);
                retire(c.feedback);
                retire(c.levels);
                retire(c.effect_dequant);
                c = {r.id, nullptr, 1, r.texture, nullptr};
            } else if (c.levels != r.texture) {
                retire(c.levels);
                c.levels = r.texture;
            }
            stand_in.store(uint64_t{r.id} | uint64_t{stand_in_levels} << 32, std::memory_order_release);
            any_stand_in_.store(true, std::memory_order_release);
            r.installed = true;
        }
    } else {
        for (Replacement& r : staged_.replacements)
            if (r.making == Making::recording)
                r.making = Making::waiting; // made again by the next command buffer
    }
    return ok;
}

void GpuSink::record_hit_copies(gpu::CommandBuffer* cmd) {
    if (hits_.reset) {
        hits_.reset = false;
        hits_.ready.clear();
        hits_.failed = false;
    }
    if (!hits_.on) {
        device_->release(hits_.array); // once the GPU is done with it
        hits_.array = nullptr;
        hits_.array_layers = 0;
        return;
    }
    // The array as deep as the layers, its layers so far copied into the new one.
    const uint32_t layers = hits_.layers.layers();
    if (!hits_.failed && layers > hits_.array_layers) {
        gpu::TextureDesc desc{};
        desc.type = gpu::TextureType::tex2d_array;
        desc.format = gpu::Format::rgba8_unorm;
        desc.usage = gpu::texture_sampler | gpu::texture_color_target;
        desc.width = desc.height = hit_copy_size;
        desc.depth_or_layers = layers;
        desc.mip_levels = hit_copy_levels;
        desc.debug_name = "hit copies";
        gpu::Texture* made = device_->create_texture(desc);
        bool ok = made != nullptr;
        if (ok && hits_.array) {
            gpu::CopyPass* pass = device_->begin_copy_pass(cmd);
            ok = pass != nullptr;
            for (uint32_t layer = 0; ok && layer < hits_.array_layers; ++layer)
                for (uint32_t level = 0; ok && level < hit_copy_levels; ++level) {
                    const uint32_t side = hit_copy_size >> level;
                    ok = device_->copy(pass, {hits_.array, level, layer, 0, 0, 0, side, side, 1},
                                       {made, level, layer, 0, 0, 0}, false);
                }
            if (pass)
                device_->end_copy_pass(pass);
        }
        if (ok) {
            device_->release(hits_.array);
            hits_.array = made;
            hits_.array_layers = layers;
        } else {
            device_->release(made);
            hits_.failed = true;
            SL_WARN("render", "the GPU sink could not make the reflections' small copies of %u textures: %s", layers,
                    hits_.array ? "the hits of those past them read white"
                                : "reflections by rays are drawn from "
                                  "the screen");
        }
    }
    if (!hits_.array)
        return;
    // Each copy's first level from the texture's level nearest the copy's side, and each next from the texture's
    // next where it has one, else from the copy's level before. At most hit_copies_frame a command buffer, so a
    // load's many textures spread over its frames; but every texture made before rays were chosen at once, so the
    // frame after the choice is shaded as a start's.
    const uint32_t most = hits_.backlog ? UINT32_MAX : hit_copies_frame;
    hits_.backlog = false;
    uint32_t count = 0;
    for (HitCopy& c : hits_.copies) {
        if (c.recorded || c.layer >= hits_.array_layers)
            continue;
        if (count++ == most)
            break;
        const uint32_t from = hit_copy_level(c.width, c.height, c.mips);
        bool ok = true;
        for (uint32_t k = 0; ok && k < hit_copy_levels; ++k) {
            const uint32_t side = hit_copy_size >> k;
            gpu::BlitDesc b{};
            if (from + k < c.mips)
                b.source = {c.texture,
                            from + k,
                            0,
                            0,
                            0,
                            0,
                            texture_level_side(c.width, from + k),
                            texture_level_side(c.height, from + k),
                            1};
            else
                b.source = {hits_.array, k - 1, c.layer, 0, 0, 0, side * 2, side * 2, 1};
            b.destination = {hits_.array, k, c.layer, 0, 0, 0, side, side, 1};
            b.filter = gpu::Filter::linear;
            b.load = gpu::LoadOp::dont_care;
            ok = device_->blit(cmd, b);
        }
        // Recorded, its layer stands for its texture in what the command buffer records after it (staged_done takes
        // it back if the command buffer is not submitted). Out of memory, its hits read white.
        c.recorded = ok;
        const size_t index = handle_index(c.id);
        if (ok && (index < hits_.ready.size() || hits_.ready.resize(textures_.size(), uint64_t{0})))
            hits_.ready[index] = uint64_t{c.id} | uint64_t{c.layer} << 32;
    }
}

void GpuSink::staged_done(bool submitted) {
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    const uint32_t recorded = staged_.recorded, recorded_bytes = staged_.recorded_bytes;
    staged_.recorded = staged_.recorded_bytes = 0;
    // The small copies recorded: submitted, done, their layers standing for their textures from their recording on;
    // not, recorded again, and read white until then.
    for (size_t i = hits_.copies.size(); i-- > 0;) {
        HitCopy& c = hits_.copies[i];
        if (!c.recorded)
            continue;
        c.recorded = false;
        if (submitted) {
            hits_.copies.erase(i);
            continue;
        }
        const size_t index = handle_index(c.id);
        if (index < hits_.ready.size() && static_cast<uint32_t>(hits_.ready[index]) == c.id)
            hits_.ready[index] = 0;
    }
    for (Replacement& r : staged_.replacements) {
        if (!submitted && r.installed) {
            ScaledCopy& c = scaled_copies_[handle_index(r.id)];
            if (c.id == r.id && c.levels == r.texture)
                c.levels = nullptr;
            r.installed = false;
        }
        if (r.making == Making::recording)
            r.making = submitted ? Making::made : Making::waiting;
    }
    if (!submitted)
        return;
    const size_t left = staged_.copies.size() - recorded;
    for (size_t i = 0; i < left; ++i) {
        staged_.copies[i] = staged_.copies[recorded + i];
        staged_.copies[i].from -= recorded_bytes;
    }
    (void)staged_.copies.resize(left);
    const size_t bytes = staged_.bytes.size() - recorded_bytes;
    if (bytes)
        std::memmove(staged_.bytes.data(), staged_.bytes.data() + recorded_bytes, bytes);
    (void)staged_.bytes.resize(bytes);
    if (bytes == 0 && staged_.bytes.capacity() > staged_most)
        staged_.bytes.reset(); // after a load's burst, back to growing from none
    // The replacements whose copies are all submitted, and the made levels whose making is, stand in for their
    // textures in the draws prepared from here; those the packs changed since go, and the levels of a texture
    // replaced since or made before levels turned off.
    const uint64_t levels_serial = levels_serial_.load(std::memory_order_relaxed);
    for (size_t i = staged_.replacements.size(); i-- > 0;) {
        const Replacement r = staged_.replacements[i];
        bool staged = false;
        for (const StagedCopy& c : staged_.copies)
            staged = staged || c.texture == r.texture;
        if (staged || (r.from && r.making == Making::waiting && !r.cancelled))
            continue;
        staged_.replacements.erase(i);
        const size_t index = handle_index(r.id);
        std::atomic_ref<uint64_t> stand_in(stand_ins_[index]);
        const uint64_t now = stand_in.load(std::memory_order_relaxed);
        const auto kind = static_cast<uint32_t>(now >> 32);
        const bool pack = static_cast<uint32_t>(now) == r.id && (kind == stand_in_pack || kind == stand_in_pack_levels);
        if (r.installed) {
            if (r.cancelled || (r.from && (r.serial != levels_serial || pack))) {
                ScaledCopy& c = scaled_copies_[index];
                if (c.id == r.id && c.levels == r.texture) {
                    retire(c.levels);
                    c.levels = nullptr;
                }
            }
            continue;
        }
        if (r.cancelled || (r.from && (r.serial != levels_serial || pack))) {
            device_->release(r.texture); // after the command buffer that wrote it
            continue;
        }
        ScaledCopy& c = scaled_copies_[index];
        if (r.stand_in == stand_in_effect_dequant) {
            if (c.id != r.id) {
                retire(c.texture);
                retire(c.feedback);
                retire(c.levels);
                retire(c.effect_dequant);
                c = {r.id, nullptr, 1, nullptr, r.texture};
            } else {
                retire(c.effect_dequant);
                c.effect_dequant = r.texture;
            }
            if (index < effect_dequant_ready_.size())
                std::atomic_ref<uint32_t>(effect_dequant_ready_[index]).store(r.id, std::memory_order_release);
            continue;
        }
        gpu::Texture* const kept_dequant = c.id == r.id ? c.effect_dequant : nullptr;
        if (c.id != r.id)
            retire(c.effect_dequant);
        retire(c.texture);
        retire(c.feedback);
        retire(c.levels);
        c = r.from ? ScaledCopy{r.id, nullptr, 1, r.texture, kept_dequant}
                   : ScaledCopy{r.id, r.texture, 1, nullptr, kept_dequant};
        stand_in.store(uint64_t{r.id} | uint64_t{r.stand_in} << 32, std::memory_order_release);
        any_stand_in_.store(true, std::memory_order_release);
    }
}

uint64_t GpuSink::upload_bytes(gpu::Format format, const Texture& texture) {
    const auto align = [](uint64_t n) { return (n + level_alignment - 1) & ~uint64_t{level_alignment - 1}; };
    uint64_t total = 0;
    for (uint32_t level = 0; level < texture.mip_count; ++level)
        total = align(total) + format_bytes(format, texture_level_side(texture.width, level),
                                            texture_level_side(texture.height, level));
    return total;
}

// A player's present records what is staged, and the replacements stand in from the frames prepared after it; but
// goldens present only at their captures, so the staged copies are submitted here, and once a replacement stands in
// the frames' prepared draws are forgotten: the present prepares its views itself, with it.
void GpuSink::settle_replacements() {
    if (!replaced_any_.load(std::memory_order_relaxed))
        return;
    {
        const std::lock_guard<std::mutex> lock(staged_.mutex);
        if (staged_.replacements.empty())
            return;
    }
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    gpu::CommandBuffer* cmd = device_->acquire_command_buffer();
    if (!cmd)
        return;
    if (!record_staged(cmd)) {
        device_->cancel(cmd);
        staged_done(false);
        return;
    }
    staged_done(device_->submit(cmd));
    for (PreparedDraws& prepared : prepared_)
        prepared.serial = 0;
}

void GpuSink::textures_unreplaced() {
    levels_rescan_ = true; // the textures replaced may have levels made now
    if (!replaced_any_.load(std::memory_order_relaxed))
        return;
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    for (Replacement& r : staged_.replacements)
        r.cancelled = r.cancelled || !r.from;
    // A replacement in place stays in scaled_copies_, unbound, until its texture goes or is replaced again. Made
    // levels stay.
    if (!any_stand_in_.load(std::memory_order_relaxed))
        return;
    bool any = false;
    for (uint64_t& entry : stand_ins_) {
        std::atomic_ref<uint64_t> stand_in(entry);
        const uint64_t now = stand_in.load(std::memory_order_relaxed);
        const auto kind = static_cast<uint32_t>(now >> 32);
        if (kind == stand_in_pack || kind == stand_in_pack_levels)
            stand_in.store(0, std::memory_order_relaxed);
        else
            any = any || now != 0;
    }
    any_stand_in_.store(any, std::memory_order_release);
}

void GpuSink::texture_kept(uint32_t id) {
    TextureMirror& t = textures_[handle_index(id)];
    if (t.id != id)
        return;
    t.kept_generation = texture_pack_generation();
    if (const uint64_t serial = levels_serial_.load(std::memory_order_acquire);
        serial && t.texture && t.levels_fit && t.levels_serial != serial)
        queue_levels(t, serial);
}

void GpuSink::stage_levels(const Resources& resources) {
    uint64_t serial = levels_serial_.load(std::memory_order_acquire);
    if (serial == 0 && window_mipmaps_chosen())
        serial = levels_turned_on_.load(std::memory_order_acquire) + 1;
    if (serial == 0) {
        if (levels_scanned_ != 0) {
            const std::lock_guard<std::mutex> lock(staged_.mutex);
            for (Replacement& r : staged_.replacements)
                if (r.from && r.making == Making::waiting)
                    r.cancelled = true;
        }
        levels_queue_.clear();
        levels_scanned_ = 0;
        return;
    }
    // Every alive texture that can have them, once levels turn on, the packs change or their replacements stop
    // being drawn: a texture of a pack's entry waits for its replacement, or for texture_kept. Those are made at
    // this submit, all of them, so the frame after a change draws as a start with it; levels_frame_bytes spreads
    // only the textures a game makes, as a load's.
    const uint32_t packs = texture_pack_generation();
    const bool changed = serial != levels_scanned_ || packs != levels_generation_ || levels_rescan_;
    if (changed) {
        levels_scanned_ = serial;
        levels_generation_ = packs;
        levels_rescan_ = false;
        for (TextureMirror& t : textures_)
            if (t.texture && t.levels_fit && t.levels_serial != serial)
                queue_levels(t, serial);
    }
    if (levels_queue_.empty())
        return;
    const uint64_t active_serial = levels_serial_.load(std::memory_order_acquire);
    size_t next = 0;
    for (; next < levels_queue_.size(); ++next) {
        const uint32_t id = levels_queue_[next];
        TextureMirror& t = textures_[handle_index(id)];
        if (t.id != id || !t.texture || t.levels_serial != serial)
            continue; // gone, replaced or queued again since
        const uint32_t kind = stand_in(t);
        const Texture* logical = resources.textures.get(id);
        if (kind == stand_in_pack || kind == stand_in_pack_levels ||
            (packs && logical && logical->pack && t.kept_generation != packs)) {
            t.levels_serial = 0; // a pack's replacement takes its place, or may: texture_kept queues it again
            continue;
        }
        const uint32_t width = t.size & 0xFFFFu, height = t.size >> 16;
        const uint32_t levels = texture_max_levels(width, height);
        const gpu::Format format = levels_format(t.format);
        gpu::TextureDesc desc{};
        desc.type = gpu::TextureType::tex2d;
        desc.format = format;
        desc.usage = gpu::texture_sampler | gpu::texture_color_target;
        desc.width = width;
        desc.height = height;
        desc.mip_levels = levels;
        desc.debug_name = "made levels";
        gpu::Texture* made = device_->create_texture(desc);
        bool kept = made != nullptr;
        if (kept) {
            const std::lock_guard<std::mutex> lock(staged_.mutex);
            kept = staged_.replacements.push_back({id, made, false, stand_in_levels, t.texture, serial, Making::waiting,
                                                   width, height, format != t.format, false});
            if (kept && active_serial == serial) {
                std::atomic_ref<uint64_t> si(stand_ins_[handle_index(id)]);
                const uint64_t cur = si.load(std::memory_order_relaxed);
                const auto cur_kind = static_cast<uint32_t>(cur >> 32);
                if (static_cast<uint32_t>(cur) != id ||
                    (cur_kind != stand_in_pack && cur_kind != stand_in_pack_levels)) {
                    si.store(uint64_t{id} | uint64_t{stand_in_levels} << 32, std::memory_order_release);
                    any_stand_in_.store(true, std::memory_order_release);
                }
            }
        }
        if (!kept) {
            device_->release(made);
            t.levels_serial = 0;
            if (!levels_warned_)
                SL_WARN("render", "levels could not be made for a texture on the GPU: it is drawn as it is");
            levels_warned_ = true;
            continue;
        }
        replaced_any_.store(true, std::memory_order_relaxed);
        mipmapped_.fetch_add(1, std::memory_order_relaxed);
    }
    const size_t left = levels_queue_.size() - next;
    for (size_t i = 0; i < left; ++i)
        levels_queue_[i] = levels_queue_[next + i];
    (void)levels_queue_.resize(left); // smaller, so it cannot fail
}

void GpuSink::set_texture_detail(const TextureDetail& detail) {
    if (detail == detail_)
        return;
    const bool levels_off = detail_.mipmaps && !detail.mipmaps;
    const uint64_t serial = !detail.mipmaps   ? 0
                            : detail_.mipmaps ? levels_serial_.load(std::memory_order_relaxed)
                                              : levels_turned_on_.fetch_add(1, std::memory_order_acq_rel) + 1;
    // The submit and the preparation running end first; a frame prepared before is prepared again by its present.
    {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        detail_ = detail;
        levels_serial_.store(serial, std::memory_order_release);
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
    ++pair_generation_;
    if (!levels_off)
        return;
    // Off: the made levels go from this present, released after its submit, and those not made yet never are.
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    const std::lock_guard<std::mutex> lock(staged_.mutex);
    for (Replacement& r : staged_.replacements)
        r.cancelled = r.cancelled || r.from != nullptr;
    bool any = false;
    for (size_t i = 0; i < stand_ins_.size(); ++i) {
        std::atomic_ref<uint64_t> stand_in(stand_ins_[i]);
        const uint64_t now = stand_in.load(std::memory_order_relaxed);
        if (static_cast<uint32_t>(now >> 32) == stand_in_levels)
            stand_in.store(0, std::memory_order_relaxed);
        else
            any = any || now != 0;
        ScaledCopy& c = scaled_copies_[i];
        retire(c.levels);
        c.levels = nullptr;
    }
    any_stand_in_.store(any, std::memory_order_release);
}

void GpuSink::set_effects(const Effects& effects) {
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    const bool bounce_changed = effects.bounce != effects_.bounce;
    const bool neutral_changed = (effects.effect_params.debug_view == 1u) != (effects_.effect_params.debug_view == 1u);
    const bool params_changed = !(effects.effect_params == effects_.effect_params);
    effects_ = effects;
    effects_bounce_.store(effects.bounce, std::memory_order_relaxed);
    effects_debug_view_.store(effects.effect_params.debug_view, std::memory_order_release);
    classes_want(classes_want_effects, effects.bloom != SL_BLOOM_OFF || effects.occlusion || effects.bounce);
    // The device defers each release until the GPU is done with it.
    if (!effects.on() && !effects_hdr_on_ && effects_chain_)
        effects_chain_->release_textures();
    if (params_changed)
        ++pair_generation_;
    if (bounce_changed || neutral_changed) {
        if (bounce_changed && effects.bounce && probe_.ready)
            probe_.just_started = true;
        if (bounce_changed && !effects.bounce && !reflections_ && !(lighting_ & SL_LIGHTING_IMPROVED_EFFECTS)) {
            if (effects_chain_)
                effects_chain_->release_history();
            surround_ = {};
            release_probe();
        }
        const std::lock_guard<ChangeLock> lock(change_lock_);
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
}

bool GpuSink::can_sample(sl_texture_format format) const {
    const gpu::Caps& caps = device_->caps();
    switch (format) {
    case SL_TEXTURE_BC2:
    case SL_TEXTURE_BC3: return caps.texture_bc;
    case SL_TEXTURE_BC7: return caps.texture_bc7;
    default: return true; // RGB565 and BC1 become RGBA8 where the device cannot sample them
    }
}

void GpuSink::texture_replaced(uint32_t id, const Texture& replacement, const void* data, bool levels_made) {
    TextureMirror& t = textures_[handle_index(id)];
    if (t.id != id || !t.texture || t.copy_target)
        return; // drawn untextured, or a copy target, which a pack never replaces
    gpu::Format format = gpu::Format::rgba8_unorm;
    switch (replacement.format) {
    case SL_TEXTURE_RGBA8: break;
    case SL_TEXTURE_BC1:
        if (device_->caps().texture_bc && replacement.width % 4 == 0 && replacement.height % 4 == 0)
            format = gpu::Format::bc1_unorm;
        break;
    case SL_TEXTURE_BC2: format = gpu::Format::bc2_unorm; break;
    case SL_TEXTURE_BC3: format = gpu::Format::bc3_unorm; break;
    case SL_TEXTURE_BC7: format = gpu::Format::bc7_unorm; break;
    default: texture_kept(id); return; // the packs give none of the others
    }
    const uint64_t total = upload_bytes(format, replacement);
    if (!can_sample(replacement.format) || total > UINT32_MAX) {
        texture_kept(id);
        return; // the packs refuse these
    }
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = format;
    desc.usage = gpu::texture_sampler;
    desc.width = replacement.width;
    desc.height = replacement.height;
    desc.mip_levels = replacement.mip_count;
    desc.debug_name = "texture pack replacement";
    gpu::Texture* made = device_->create_texture(desc);
    if (!made || !stage_texture(id, made, replacement, format, static_cast<uint32_t>(total), data)) {
        SL_WARN("render", "a texture pack's replacement could not be made on the GPU: its texture is drawn as it is");
        device_->release(made);
        texture_kept(id);
        return;
    }
    // Publish the replacement's physical size and (only while improved effects are active) its effect statistics before
    // staging so pack resolution/art adapts without burning game-thread CPU on high-res PNG packs when effects are off.
    const uint32_t packed_phys_size =
        (std::min(replacement.width, 0xFFFFu) & 0xFFFFu) | ((std::min(replacement.height, 0xFFFFu) & 0xFFFFu) << 16u);
    uint32_t packed_pack_stats = 0u;
    if (improved_effects_wanted() && data) {
        EffectTextureStats pack_stats{};
        if (compute_effect_texture_stats(replacement.format, replacement.width, replacement.height, data, pack_stats))
            packed_pack_stats = pack_effect_texture_stats(pack_stats);
    }
    std::atomic_ref<uint32_t>(t.pack_size).store(packed_phys_size, std::memory_order_release);
    std::atomic_ref<uint32_t>(t.pack_effect_stats_packed).store(packed_pack_stats, std::memory_order_release);
    replaced_any_.store(true, std::memory_order_relaxed);
    {
        // It takes the place of the texture's made levels, from its present on, and of those not made yet; and of a
        // replacement handed over before it and not yet in place, its first level's when its levels follow.
        const std::lock_guard<std::mutex> lock(staged_.mutex);
        for (Replacement& r : staged_.replacements)
            r.cancelled = r.cancelled || r.id == id;
        if (staged_.replacements.push_back(
                {id, made, false, levels_made ? uint32_t{stand_in_pack_levels} : uint32_t{stand_in_pack}})) {
            t.levels_serial = 0;
            return;
        }
        for (size_t i = staged_.copies.size(); i-- > 0;) {
            if (staged_.copies[i].texture != made)
                continue;
            staged_.copies.erase(i);
            if (i < staged_.recorded)
                --staged_.recorded;
        }
    }
    device_->release(made);
    SL_WARN("render", "a texture pack's replacement could not be kept: its texture is drawn as it is");
    texture_kept(id);
}

// ---- Pipelines ------------------------------------------------------------------------------------------------

gpu::GraphicsPipeline* GpuSink::find_pipeline(const PipelineKey& key) const {
    uint32_t i = hash_key(key);
    for (uint32_t probe = 0; probe < pipeline_slots_; ++probe, ++i) {
        const PipelineSlot& slot = pipelines_[i & (pipeline_slots_ - 1)];
        if (!slot.used.load(std::memory_order_acquire))
            return nullptr;
        if (slot.key == key)
            return slot.pipeline.load(std::memory_order_acquire);
    }
    return nullptr;
}

void GpuSink::claim_pipeline(const PipelineKey& key, bool drawn) {
    uint32_t i = hash_key(key);
    for (uint32_t probe = 0; probe < pipeline_slots_; ++probe, ++i) {
        const uint32_t index = i & (pipeline_slots_ - 1);
        PipelineSlot& slot = pipelines_[index];
        if (!slot.claimed) {
            slot.key = key;
            slot.claimed = true;
            slot.drawn = drawn;
            ++slots_claimed_;
            (void)claimed_.push_back(index); // reserved for every slot
            return;
        }
        if (slot.key == key) {
            if (drawn && !slot.drawn)
                slot.drawn = true;
            return;
        }
    }
    if (!table_full_logged_) {
        table_full_logged_ = true;
        SL_WARN("render",
                "the GPU sink holds %u pipelines: draws needing another are skipped; "
                "sl_render_desc.max_pipelines sets how many",
                pipeline_slots_);
    }
}

void GpuSink::claim_specialized(const PipelineKey& key, bool drawn) {
    uint32_t i = hash_key(key);
    for (uint32_t probe = 0; probe < pipeline_slots_; ++probe, ++i) {
        const uint32_t index = i & (pipeline_slots_ - 1);
        PipelineSlot& slot = pipelines_[index];
        if (slot.claimed) {
            if (slot.key == key) {
                if (drawn && !slot.drawn)
                    slot.drawn = true;
                return;
            }
            continue;
        }
        if (pipeline_slots_ - slots_claimed_ < pipeline_slots_ / 4)
            break;
        slot.key = key;
        slot.claimed = true;
        slot.drawn = drawn;
        ++slots_claimed_;
        slot.pending.store(true, std::memory_order_relaxed);
        specializing_.fetch_add(1, std::memory_order_relaxed);
        slot.used.store(true, std::memory_order_release);
        (void)special_claimed_.push_back(index); // reserved for every slot
        return;
    }
    if (!specialized_refused_logged_) {
        specialized_refused_logged_ = true;
        SL_WARN("render",
                "the GPU sink holds %u pipelines of %u: draws needing another specialized one keep the general "
                "shader; sl_render_desc.max_pipelines sets how many",
                slots_claimed_, pipeline_slots_);
    }
}

void GpuSink::make_specialized_job(void* job) {
    const auto* self = static_cast<const SpecialJob*>(job);
    self->sink->make_specialized(self->slot);
}

void GpuSink::make_specialized(uint32_t index) {
    PipelineSlot& slot = pipelines_[index];
    // Of the samples before a change or after it. The slot stops pending under the lock, so a change, which holds
    // it alone, knows whether the pipeline is still to be made, at its count, or made, at the old one.
    const std::shared_lock<ChangeLock> lock(change_lock_);
    if (stopping_.load(std::memory_order_relaxed)) {
        const std::lock_guard<std::mutex> guard(native_lock_);
        fill_specialized(slot, 0);
        return;
    }
    // The record's modules for this key, lowered and written here, before the driver's compile.
    const uint16_t record = slot.key.specialization;
    const Specialization& special = specializations_[record - 1u];
    const ShaderVariant variant = shader_variant(slot.key, special);
    if (native_hook_.lowered)
        native_hook_.lowered(native_hook_.user, special, variant);
    if (sl_log_is_enabled("render", SL_LOG_DEBUG)) {
        char text[native_text_size];
        format_native(special, variant, text);
        SL_DEBUG("render", "lowering record %u: %s", unsigned{record}, text);
    }
    LoweredPrograms programs;
    NativePair lowered;
    material_ir::Error error{};
    sl_result result = lower_programs(special, variant, &programs, &error);
    if (result == SL_OK)
        result = write_native_program(programs.vertex, &lowered.vertex);
    if (result == SL_OK)
        result = write_native_program(programs.fragment, &lowered.fragment);
    uint32_t entry = 0;
    {
        const std::lock_guard<std::mutex> guard(native_lock_);
        if (result != SL_OK) {
            char why[160];
            if (result == SL_ERROR_OUT_OF_MEMORY)
                std::snprintf(why, sizeof why, "out of memory");
            else
                std::snprintf(why, sizeof why, "the IR refused instruction %u, operand %u: %s",
                              unsigned{error.instruction}, unsigned{error.operand}, material_ir::describe(error.code));
            log_unmade(record, variant, why);
            fill_specialized(slot, 0);
            return;
        }
        const uint32_t modules[2] = {intern_module(lowered.vertex), intern_module(lowered.fragment)};
        // A record that draws GX's steps in either choice shares its pipeline between them.
        PipelineKey state = slot.key;
        state.specialization = 0;
        state.combiner &= ~combiner_floats;
        for (uint32_t i = 0; modules[0] && modules[1] && i < native_pipelines_.size(); ++i) {
            const NativePipeline& p = native_pipelines_[i];
            if (p.modules[0] == modules[0] && p.modules[1] == modules[1] && p.key == state) {
                entry = i + 1;
                break;
            }
        }
        if (entry) {
            if (native_pipelines_[entry - 1u].made) {
                fill_specialized(slot, entry);
            } else {
                // Its maker fills this slot too. Reserved for every slot: each waits at most once at a time.
                (void)native_waits_.push_back({index, entry});
            }
            return;
        }
        // A new entry, this job its maker. A free one first; the table holds at most one a slot.
        for (uint32_t i = 0; modules[0] && modules[1] && !entry && i < native_pipelines_.size(); ++i)
            if (!native_pipelines_[i].modules[0])
                entry = i + 1;
        if (!entry && modules[0] && modules[1] && native_pipelines_.push_back({}))
            entry = static_cast<uint32_t>(native_pipelines_.size());
        if (!entry) {
            for (const uint32_t id : modules)
                if (id && native_modules_[id - 1u].refs == 0)
                    native_modules_[id - 1u] = {};
            log_unmade(record, variant, "out of memory");
            fill_specialized(slot, 0);
            return;
        }
        NativePipeline& p = native_pipelines_[entry - 1u];
        p.key = state;
        p.modules[0] = modules[0];
        p.modules[1] = modules[1];
        p.pipeline = nullptr;
        p.refs = 1; // its maker's, which fill_specialized() takes over
        p.made = false;
        ++native_modules_[modules[0] - 1u].refs;
        ++native_modules_[modules[1] - 1u].refs;
        ++native_pipelines_made_;
    }
    gpu::GraphicsPipeline* const made = create_pipeline(slot.key, &lowered);
    const std::lock_guard<std::mutex> guard(native_lock_);
    if (!made)
        log_unmade(record, variant, "the device could not make their pipeline");
    NativePipeline& p = native_pipelines_[entry - 1u];
    p.pipeline = made;
    p.made = true;
    --p.refs;
    fill_specialized(slot, entry);
    for (size_t w = 0; w < native_waits_.size();) {
        if (native_waits_[w].entry != entry) {
            ++w;
            continue;
        }
        fill_specialized(pipelines_[native_waits_[w].slot], entry);
        native_waits_[w] = native_waits_.back();
        native_waits_.pop_back();
    }
}

ShaderVariant GpuSink::shader_variant(const PipelineKey& key, const Specialization& special) const {
    // As create_pipeline() picks the general shaders: the 2D layer has no motion and no depth color, a shadow
    // caster writes depth alone, and the mirror and the surface pass have neither motion nor depth color.
    const bool main = key.target == 0;
    ShaderVariant v{};
    // As make_generate() gives the general vertex shader its inputs from the mesh's layout.
    for (uint32_t n = 0; n < 8; ++n)
        if ((n ? key.uv_formats[n - 1] : key.uv_format) != no_uv)
            v.vertex_inputs = static_cast<uint16_t>(v.vertex_inputs | 1u << n);
    v.vertex_inputs = static_cast<uint16_t>(
        v.vertex_inputs | (key.color_format != no_color ? 1u << 8 : 0u) |
        (key.color1_format != no_color ? 1u << 9 : 0u) |
        (key.normal_format != no_vector && key.normal_format != made_normal ? 1u << 10 : 0u) |
        (key.binormal_format != no_vector ? 1u << 11 : 0u) | (key.tangent_format != no_vector ? 1u << 12 : 0u));
    v.inputs = combiner_inputs(key, special.texgen_count, special.projected, special.channel_count);
    v.combiner = key.combiner & ~combiner_variant_bits;
    v.gradients = (key.combiner & combiner_gradients) != 0;
    v.floats = (key.combiner & combiner_floats) != 0;
    const bool pixel_lit = (key.combiner & combiner_pixel_lit) != 0;
    v.lighting = (key.combiner & combiner_added_lights) != 0 ? (pixel_lit ? lighting_added : lighting_vertices_added)
                 : pixel_lit                                 ? lighting_pixels
                                                             : lighting_vertices;
    v.made_normals = key.normal_format == made_normal;
    // An opaque draw's, a cutout's too, takes its paint's relief by them; a blended layer's keeps them smooth.
    v.relief = (v.made_normals && key.blend == SL_BLEND_OPAQUE) ||
               (key.target == surface_target && (key.shadows & key_coverage) != 0);
    v.motion = motion_vectors_ && main;
    v.depth_color = depth_colors_ && main;
    v.cover = covers_ && main ? cover_kind(key, &special) : cover_none;
    v.particles = key.primitive == SL_PRIMITIVE_PARTICLES;
    v.skinned = skinned_key(key);
    v.weighted = key.weights == 1;
    v.terms = key.weights == key_terms;
    v.blended = key.vertex_blend != 0;
    v.blended_color = key.vertex_blend >= 2;
    v.blended_uv = key.vertex_blend == 3;
    v.points = key.primitive == SL_PRIMITIVE_POINTS;
    v.caster = key.target == shadow_target || key.target == blocker_target || key.target == world_caster_target ||
               key.target == prepass_target;
    v.blocker = key.target == blocker_target || key.target == world_caster_target;
    v.mirrored = key.target == mirror_target;
    const bool is_effects_hdr = key.target == effects_hdr_target;
    const bool is_effect_key = (main || is_effects_hdr) && (key.shadows & key_soft_particle) != 0;
    const bool is_sky_key =
        main && !is_effect_key && (key.shadows == key_sky_enhance || key.shadows == key_sky_enhance_hd);
    if (is_effect_key) {
        if (is_effects_hdr) {
            v.motion = false;
            v.depth_color = false;
            v.cover = cover_none;
        }
        v.shadows = 0;
        v.reflects = 0;
        v.reflect_rough = 0;
        v.effect_fx = static_cast<uint8_t>(key.shadows & key_effect_fx_mask);
        v.effect_subtractive = v.effect_fx != 0 && (key.shadows & key_effect_subtractive) != 0;
        v.effect_lights = v.effect_fx != 0 && !v.effect_subtractive && (key.shadows & key_effect_lights) != 0;
        v.effect_shadows = (v.effect_fx != 0 && !v.effect_subtractive)
                               ? static_cast<uint8_t>((key.shadows & key_effect_shadow_mask) >> key_effect_shadow_shift)
                               : uint8_t{0};
        v.effect_premul =
            (v.effect_fx != 0 && !v.effect_subtractive) ? effect_premul_mode(key.blend, key.equation) : uint8_t{0};
        v.effect_hdr = is_effects_hdr && v.effect_fx != 0 && !v.effect_subtractive;
        const bool want_soft = v.effect_fx == 0 || (key.shadows & key_effect_soft_depth) != 0;
        v.soft_particle = want_soft ? soft_particle_mode(key.blend, key.equation) : uint8_t{0};
        v.coverage = 0;
        v.sky = false;
        v.sky_hd = false;
    } else if (is_sky_key) {
        v.shadows = 0;
        v.reflects = 0;
        v.reflect_rough = 0;
        v.soft_particle = 0;
        v.effect_fx = 0;
        v.effect_lights = false;
        v.effect_subtractive = false;
        v.effect_shadows = 0;
        v.effect_premul = 0;
        v.effect_hdr = false;
        v.coverage = 0;
        v.made_normals = false;
        v.relief = false;
        v.sky = true;
        v.sky_hd = key.shadows == key_sky_enhance_hd;
    } else {
        v.shadows = static_cast<uint8_t>(key.shadows & key_shadow_levels);
        const uint32_t reflects =
            main || key.target == surface_target ? (key.shadows & key_reflects) >> key_reflects_shift : 0u;
        v.reflects = static_cast<uint8_t>(reflects & 3u);
        v.reflect_rough = static_cast<uint8_t>(reflects >> 2);
        v.soft_particle = 0;
        v.effect_fx = 0;
        v.effect_lights = false;
        v.effect_subtractive = false;
        v.effect_shadows = 0;
        v.effect_premul = 0;
        v.effect_hdr = false;
        v.sky = false;
        v.sky_hd = false;
        // A smoothed cutout covers the main target's samples, a count baked as its pipeline's is.
        v.coverage =
            (key.shadows & key_coverage) != 0 && main && samples_ > 1 ? static_cast<uint8_t>(samples_) : uint8_t{0};
    }
    v.smooth_text = (key.combiner & combiner_smooth_text) != 0;
    v.edges = (key.combiner & combiner_edges) != 0 && !v.caster && !v.mirrored;
    return v;
}

uint32_t GpuSink::intern_module(const NativeShaderData& module) {
    const size_t size = module.bytes.size();
    const uint64_t hash = sl_hash_xxh3(module.bytes.data(), size, 0);
    uint32_t free = 0;
    for (uint32_t i = 0; i < native_modules_.size(); ++i) {
        const NativeModule& m = native_modules_[i];
        if (m.bytes.empty()) {
            free = free ? free : i + 1;
            continue;
        }
        if (m.hash == hash && m.bytes.size() == size && std::memcmp(m.bytes.data(), module.bytes.data(), size) == 0)
            return i + 1;
    }
    Vector<uint8_t> bytes;
    if (size == 0 || !bytes.assign(module.bytes.data(), size))
        return 0;
    if (!free) {
        // At most two a native pipeline, and one a slot, so the reserved capacity holds them all.
        if (!native_modules_.push_back({}))
            return 0;
        free = static_cast<uint32_t>(native_modules_.size());
    }
    NativeModule& m = native_modules_[free - 1u];
    m.hash = hash;
    m.bytes = std::move(bytes);
    m.refs = 0;
    ++native_modules_made_;
    return free;
}

void GpuSink::fill_specialized(PipelineSlot& slot, uint32_t entry) {
    gpu::GraphicsPipeline* const made = entry ? native_pipelines_[entry - 1u].pipeline : nullptr;
    if (entry)
        ++native_pipelines_[entry - 1u].refs;
    slot.native = entry;
    if (!stopping_.load(std::memory_order_relaxed)) {
        slot.pipeline.store(made, std::memory_order_release);
        slot.failed.store(made == nullptr, std::memory_order_relaxed);
        if (made && !slot.counted) {
            slot.counted = true;
            specialized_made_.fetch_add(1, std::memory_order_relaxed);
            if (slot.listed)
                specialized_warmed_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    slot.pending.store(false, std::memory_order_release);
    specializing_.fetch_sub(1, std::memory_order_relaxed);
}

void GpuSink::release_native(PipelineSlot& slot) {
    slot.pipeline.store(nullptr, std::memory_order_release);
    if (!slot.native)
        return;
    NativePipeline& p = native_pipelines_[slot.native - 1u];
    slot.native = 0;
    if (--p.refs)
        return;
    device_->release(p.pipeline);
    for (const uint32_t id : p.modules)
        if (--native_modules_[id - 1u].refs == 0)
            native_modules_[id - 1u] = {};
    p = {};
}

void GpuSink::log_unmade(uint16_t record, const ShaderVariant& variant, const char* why) {
    if (unmade_logged_[record - 1u])
        return;
    unmade_logged_[record - 1u] = 1;
    char text[native_text_size];
    format_native(specializations_[record - 1u], variant, text);
    SL_WARN("render", "the native shaders of record %u could not be made (%s): its draws keep the general shader",
            unsigned{record}, why);
    SL_WARN("render", "record %u: %s", unsigned{record}, text);
}

void GpuSink::queue_specialized(Vector<uint32_t>& slots) {
    for (uint32_t index : slots)
        special_jobs_.submit(special_group_, &make_specialized_job, &special_args_[index]);
    slots.clear();
    if (shader_wait_.load(std::memory_order_relaxed))
        special_jobs_.wait(special_group_);
}

void GpuSink::use_specialized(bool on) {
    if (!special_ready_ || on == specialized_)
        return;
    // The submit and the preparation running end first. A frame prepared before holds what the other choice took:
    // its present prepares its views again.
    {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        specialized_ = on;
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
    ++pair_generation_; // the templates name the other choice's pipelines
    // Added lights, improved effects, and shadows are drawn by native shaders alone (use_lighting, use_shadows).
    classes_want(classes_want_lights, on && (lighting_ & SL_LIGHTING_ADDED) != 0);
    classes_want(classes_want_improved_effects, on && (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0);
    classes_want(classes_want_shadows, on && shadow_level_ != 0);
    classes_want(classes_want_reflections, on && reflections_ != 0);
    reach_lights_.store(on && has_dynamic_lights(lighting_), std::memory_order_relaxed);
    if (!on)
        reach_shadow();
    // The list's, made from the first time the switch is on, at the samples the target has then.
    if (on && !special_listed_.empty())
        queue_specialized(special_listed_);
}

void GpuSink::use_floats(bool on) {
    if (!special_ready_ || on == floats_)
        return;
    {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        floats_ = on;
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
    ++pair_generation_;
}

void GpuSink::use_smooth_text(bool on) {
    if (!special_ready_ || on == smooth_text_)
        return;
    {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        smooth_text_ = on;
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
    ++pair_generation_;
}

void GpuSink::use_smooth_cutouts(bool on) {
    if (!special_ready_ || on == smooth_cutouts_)
        return;
    {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        smooth_cutouts_ = on;
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
    ++pair_generation_;
}

void GpuSink::use_lighting(uint32_t flags) {
    if (!special_ready_)
        return;
    // The added lights and improved effects need their buffer, which stays while either is on, and the draws' classes.
    if (has_dynamic_lights(flags) && !added_.data && !grow_lights(light_buffer_least)) {
        SL_WARN("render", "the GPU sink adds no lights: could not have their buffer");
        flags &= ~uint32_t{SL_LIGHTING_ADDED | SL_LIGHTING_IMPROVED_EFFECTS};
    }
    // Only native shaders draw them, so the classes the general shader would draw stay drawn without.
    classes_want(classes_want_lights, specialized_ && (flags & SL_LIGHTING_ADDED) != 0);
    classes_want(classes_want_improved_effects, specialized_ && (flags & SL_LIGHTING_IMPROVED_EFFECTS) != 0);
    reach_lights_.store(specialized_ && has_dynamic_lights(flags), std::memory_order_relaxed);
    effects_probe_.store((flags & SL_LIGHTING_IMPROVED_EFFECTS) != 0, std::memory_order_relaxed);
    if (flags == lighting_)
        return;
    {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        lighting_ = flags;
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
    if (!(flags & SL_LIGHTING_IMPROVED_EFFECTS)) {
        if (effects_chain_) {
            effects_chain_->invalidate_effect_irradiance();
            effects_chain_->invalidate_effect_volume();
        }
        if (!effects_.bounce && !reflections_) {
            if (effects_chain_)
                effects_chain_->release_history();
            surround_ = {};
            release_probe();
        }
    }
    ++pair_generation_;
}

void GpuSink::use_shadows(uint32_t level) {
    if (!special_ready_)
        return;
    // Rays need ray queries: without them, the medium maps, logged once and said by the rays choice
    // (render_mark_video_settings). Chosen with no scene of rays, receivers trace from the present that takes the one
    // the next frame makes (take_rays), and draw unshadowed until then.
    if (level == shadow_rays && !rays_capable_) {
        if (!rays_refused_)
            SL_WARN("render", "%s: shadows=rays draw as medium shadow maps", rays_missing_reason());
        rays_refused_ = true;
        level = SL_SHADOWS_MEDIUM;
    }
    level = shadow_cascades(level) || level == shadow_rays ? level : 0u;
    if (level == shadow_level_)
        return;
    // The maps are made again for the level, and the sampler stays once made; rays have none. SDL_GPU frees a texture
    // the GPU still reads once it is done with it.
    device_->release(shadow_.maps);
    device_->release(shadow_.blocker);
    shadow_.maps = nullptr;
    shadow_.blocker = nullptr;
    shadow_.maps_ready = false;
    shadow_.blocker_ready = false;
    shadow_.maps_dirty = 0xFFu;
    shadow_.blocker_dirty = 0xFFu;
    shadow_.size = 0;
    shadow_.cascades = 0;
    if (shadow_cascades(level) && shadow_format_ != gpu::Format::invalid) {
        gpu::TextureDesc desc{};
        desc.type = gpu::TextureType::tex2d_array;
        desc.format = shadow_format_;
        desc.usage = gpu::texture_depth_target | gpu::texture_sampler;
        desc.width = desc.height = shadow_map_size(level);
        desc.depth_or_layers = shadow_cascades(level);
        desc.mip_levels = 1;
        desc.debug_name = "shadow maps";
        shadow_.maps = device_->create_texture(desc);
        // The blocker map: two layers per cascade (layers 0..count-1 for post-caster blockers behind the nearest
        // caster; layers count..2*count-1 for Pass 0 prelit occluder depth read by world casters and roof attenuation).
        gpu::TextureDesc blocker = desc;
        blocker.width = blocker.height = std::max(desc.width / blocker_scale, 1u);
        blocker.depth_or_layers = 2u * shadow_cascades(level);
        blocker.debug_name = "shadow blocker";
        shadow_.blocker = device_->create_texture(blocker);
        if (shadow_.maps && !shadow_.sampler) {
            gpu::SamplerDesc s{};
            s.min_filter = gpu::Filter::linear;
            s.mag_filter = gpu::Filter::linear;
            s.mipmap_mode = gpu::MipmapMode::nearest;
            s.address_u = gpu::AddressMode::clamp_to_edge;
            s.address_v = gpu::AddressMode::clamp_to_edge;
            s.address_w = gpu::AddressMode::clamp_to_edge;
            s.compare = true;
            s.compare_op = gpu::CompareOp::less_equal;
            s.debug_name = "shadow";
            shadow_.sampler = device_->create_sampler(s);
        }
        if (shadow_.maps && !shadow_.depth_sampler) {
            gpu::SamplerDesc s{};
            s.min_filter = gpu::Filter::nearest;
            s.mag_filter = gpu::Filter::nearest;
            s.mipmap_mode = gpu::MipmapMode::nearest;
            s.address_u = gpu::AddressMode::clamp_to_edge;
            s.address_v = gpu::AddressMode::clamp_to_edge;
            s.address_w = gpu::AddressMode::clamp_to_edge;
            s.compare = false;
            s.debug_name = "shadow depth";
            shadow_.depth_sampler = device_->create_sampler(s);
        }
        if (!shadow_.maps || !shadow_.blocker || !shadow_.sampler || !shadow_.depth_sampler) {
            SL_WARN("render", "the GPU sink draws no shadows: could not make their maps");
            device_->release(shadow_.maps);
            device_->release(shadow_.blocker);
            shadow_.maps = nullptr;
            shadow_.blocker = nullptr;
            level = 0;
        } else {
            shadow_.size = desc.width;
            shadow_.cascades = desc.depth_or_layers;
        }
    }
    classes_want(classes_want_shadows, specialized_ && level != 0);
    if (!level)
        reach_shadow();
    if (level == shadow_level_)
        return;
    {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        shadow_level_ = level;
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
    // The game thread makes the scene of rays at its next frame, from every live mesh, for the present after to take
    // and trace (take_rays), or gives it up.
    rays_wanted_.store(rays_wanted_now(), std::memory_order_relaxed);
    ++pair_generation_;
    shadow_.key.reset();
    shadow_.serial = 0;
    shadow_.chosen = UINT32_MAX;
    shadow_.sky = false;
    for (uint32_t i = 0; i < max_effect_points; ++i) {
        shadow_.first[i] = {};
        shadow_.radius[i] = {};
        shadow_.shade_blend[i] = {};
    }
    shadow_.fitted = UINT32_MAX;
    shadow_.fitted_count = 0;
    shadow_.view_slot.clear();
    shadow_.marks.clear();
    empty_receiver_uniforms(shadow_.empty);
}

void GpuSink::use_reflections(uint32_t mode) {
    if (!special_ready_)
        return;
    // Rays need ray queries: without them, screen reflections, logged once and said by the rays choice
    // (render_mark_video_settings). Chosen with no scene of rays, or no hit records or small copies yet, the reflective
    // draws read the screen's march until the present that has them (draw_surfaces).
    if (mode == SL_REFLECTIONS_RAYS && !rays_capable_) {
        if (!reflect_rays_refused_)
            SL_WARN("render", "%s: reflections=rays draw as screen", rays_missing_reason());
        reflect_rays_refused_ = true;
        mode = SL_REFLECTIONS_SCREEN;
    }
    // The targets go as their mode turns off, and are made at the first present that draws them: the kept scene's,
    // which either mode marches off the mirror's plane, and the mirror's for planar reflections.
    if (!mode) {
        if (effects_chain_ && !effects_.bounce)
            effects_chain_->release_history();
        screen_kept_ = screen_history_ = {};
        if (!effects_.bounce)
            surround_ = {};
        surround_pending_ = false;
    }
    if (mode != SL_REFLECTIONS_PLANAR) {
        device_->release(mirror_.color);
        device_->release(mirror_.depth);
        mirror_.color = mirror_.depth = nullptr;
        mirror_.width = mirror_.height = 0;
    }
    if (!mode) {
        release_surfaces();
        if (!effects_.bounce)
            release_probe();
    }
    // Only native shaders draw them, so they want the classes while specialized shaders are on.
    classes_want(classes_want_reflections, specialized_ && mode != 0);
    if (mode == reflections_)
        return;
    {
        const std::lock_guard<ChangeLock> lock(change_lock_);
        reflections_ = mode;
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
    }
    // The game thread makes the scene of rays at its next frame, and the textures' small copies, or gives them up.
    rays_wanted_.store(rays_wanted_now(), std::memory_order_relaxed);
    hits_wanted_.store(mode == SL_REFLECTIONS_RAYS, std::memory_order_relaxed);
    ++pair_generation_;
    mirror_.placed.clear();
    mirror_.chooser.reset();
    mirror_.drawn = false;
    // The surroundings hold what the last choice's frames showed, its reflections too: made again from the next kept
    // scene, not read for up to surround_still_presents more presents while they show another choice's.
    surround_ = {};
    probe_.ready = false;
    probe_.just_started = false;
    probe_.next_face = 0;
    empty_receiver_uniforms(shadow_.empty); // the block of the views shadows do not fit
}

bool GpuSink::reflect_sampler() {
    if (!reflect_sampler_) {
        gpu::SamplerDesc d{};
        d.min_filter = gpu::Filter::linear;
        d.mag_filter = gpu::Filter::linear;
        d.mipmap_mode = gpu::MipmapMode::linear;
        d.address_u = gpu::AddressMode::clamp_to_edge;
        d.address_v = gpu::AddressMode::clamp_to_edge;
        d.address_w = gpu::AddressMode::clamp_to_edge;
        d.debug_name = "reflections";
        reflect_sampler_ = device_->create_sampler(d);
    }
    return reflect_sampler_ != nullptr;
}

bool GpuSink::mirror_targets() {
    const uint32_t width = std::max(1u, (target_width_ + 1) / 2), height = std::max(1u, (target_height_ + 1) / 2);
    if (mirror_.color && mirror_.width == width && mirror_.height == height && mirror_.format == color_format_)
        return true;
    device_->release(mirror_.color);
    device_->release(mirror_.depth);
    mirror_.width = mirror_.height = 0;
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = color_format_;
    desc.usage = gpu::texture_color_target | gpu::texture_sampler;
    desc.width = width;
    desc.height = height;
    desc.depth_or_layers = 1;
    // A full chain of levels, as pso-rewritten's mirror, which the device makes from the first by its blits: those of
    // it a rough surface reads.
    const uint32_t levels = static_cast<uint32_t>(std::bit_width(std::max(width, height)));
    desc.mip_levels = reflect_levels_made(levels);
    desc.debug_name = "mirror";
    mirror_.color = device_->create_texture(desc);
    desc.mip_levels = 1;
    desc.format = depth_format_;
    desc.usage = gpu::texture_depth_target;
    desc.debug_name = "mirror depth";
    mirror_.depth = mirror_.color ? device_->create_texture(desc) : nullptr;
    if (!mirror_.depth || !reflect_sampler()) {
        device_->release(mirror_.color);
        device_->release(mirror_.depth);
        mirror_.color = mirror_.depth = nullptr;
        if (!mirror_logged_)
            SL_WARN("render", "the GPU sink draws no reflections: could not make the mirror");
        mirror_logged_ = true;
        return false;
    }
    mirror_.width = width;
    mirror_.height = height;
    mirror_.levels = levels;
    mirror_.format = color_format_;
    return true;
}

void GpuSink::release_surfaces() {
    for (gpu::Texture* t : {surfaces_.eye, surfaces_.face, surfaces_.depth, surfaces_.result, surfaces_.scratch})
        device_->release(t);
    surfaces_.eye = surfaces_.face = surfaces_.depth = surfaces_.result = surfaces_.scratch = nullptr;
    surfaces_.width = surfaces_.height = 0;
    surfaces_.levels = 1;
    surfaces_.marched = false;
}

bool GpuSink::surface_targets() {
    const uint32_t width = std::max(1u, (target_width_ + 1) / 2), height = std::max(1u, (target_height_ + 1) / 2);
    if (surfaces_.result && surfaces_.width == width && surfaces_.height == height)
        return true;
    release_surfaces();
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.usage = gpu::texture_color_target | gpu::texture_sampler;
    desc.width = width;
    desc.height = height;
    desc.depth_or_layers = 1;
    desc.mip_levels = 1;
    const auto make = [&](gpu::Format format, const char* name) {
        desc.format = format;
        desc.debug_name = name;
        return device_->create_texture(desc);
    };
    surfaces_.eye = make(surface_eye_format, "surface eye");
    surfaces_.face = make(surface_face_format, "surface face");
    // The result with the levels of a full chain a rough surface reads, as the mirror's.
    const uint32_t levels = static_cast<uint32_t>(std::bit_width(std::max(width, height)));
    desc.mip_levels = reflect_levels_made(levels);
    surfaces_.result = make(gpu::Format::rgba16_float, "march");
    desc.mip_levels = 1;
    surfaces_.scratch = make(gpu::Format::rgba16_float, "march filter");
    desc.usage = gpu::texture_depth_target;
    surfaces_.depth = make(depth_format_, "surface depth");
    if (!surfaces_.eye || !surfaces_.face || !surfaces_.result || !surfaces_.scratch || !surfaces_.depth ||
        !reflect_sampler()) {
        release_surfaces();
        if (!surfaces_.logged)
            SL_WARN("render", "the GPU sink draws no screen-space reflections: could not make the surface pass's "
                              "targets");
        surfaces_.logged = true;
        return false;
    }
    surfaces_.width = width;
    surfaces_.height = height;
    surfaces_.levels = levels;
    return true;
}

void GpuSink::draw_surfaces(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current,
                            uint32_t views, const PreparedDraws& prepared, const Mapping& map) {
    gpu::DebugGroup group(*device_, cmd, "reflect_surfaces");
    surfaces_.marched = false;
    if (!mirror_.eyed)
        return;
    // Only where the main pass draws a reflective batch whose surface pipeline is made, in a view with the eye.
    const Records& r = records_;
    bool any = false;
    for (uint32_t w = 0; w < views && !any; ++w) {
        const sl_view_desc& view = frame.views[w];
        const ViewRecords& records = r.views[w];
        if (view.target != SL_TARGET_MAIN || !drawable(view) || !lights_view(view) || !records.written ||
            records.first == records.end || !same_eye(view, mirror_.eye))
            continue;
        for (uint32_t k = records.first; k < records.end && !any; ++k) {
            const PreparedBatch& entry = prepared.batches[r.calls[k].batch];
            any = r.calls[k].pass == 0 && entry.reflects && entry.surface;
        }
    }
    MarchUniforms march{};
    const bool has_history = screen_kept() && march_uniforms(screen_history_, mirror_.eye, march);
    if (!any || (!has_history && !(surround_.kept && effects_chain_ && effects_chain_->surroundings())) ||
        !surface_targets())
        return;
    // The surroundings: when the live 6-face probe is ready, it populates all six faces directly; otherwise fall back
    // to updating from screen history.
    if (!effects_chain_->surroundings()) {
        surround_ = {};
        probe_.ready = false;
        probe_.next_face = 0;
    }
    if (!probe_.ready && surround_pending_) {
        surround_pending_ = false;
        SurroundUniforms update;
        Surroundings after;
        if (surround_due(screen_history_, surround_) && surround_uniforms(screen_history_, surround_, update, after) &&
            effects_chain_->surround(cmd, update))
            surround_ = after;
    } else {
        surround_pending_ = false;
    }
    const uint32_t fv = first_world_view(frame.views, views);
    KeyReach reach{};
    if (fv != UINT32_MAX && key_reach(frame.views[fv], reach))
        around_rows(surround_, mirror_.eye, reach.far, march);

    // One pass into the eye positions, the faces and a depth of its own cleared to the far depth: in it, each view's
    // reflective batches by the main pass's records, tables and indirect arguments, its matrix and depth range as the
    // main pass pushes them, and its block, at half its viewport. Its colors are read only where its depth was drawn.
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = surfaces_.eye;
    desc.color[0].load = gpu::LoadOp::dont_care;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color[1].texture = surfaces_.face;
    desc.color[1].load = gpu::LoadOp::dont_care;
    desc.color[1].store = gpu::StoreOp::store;
    desc.color_count = 2;
    desc.depth = {surfaces_.depth,
                  gpu::LoadOp::clear,
                  gpu::StoreOp::store,
                  gpu::LoadOp::dont_care,
                  gpu::StoreOp::dont_care,
                  1.0f,
                  0,
                  false,
                  0};
    gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
    if (!pass)
        return; // drawn without the march rather than read what no pass drew
    // The block its views read, a marched view's: its eye rows, which a view with neither the mirror nor the march
    // leaves at 0 (reflect_uniforms()).
    surfaces_.marched = true;
    const SkinRefs& refs = skin_refs_[current.slot];
    const bool skins = r.skins_ready && refs.count != 0;
    const gpu::BufferBinding table{r.data, r.table};
    const auto same = [](const gpu::BufferBinding& a, const gpu::BufferBinding& b) {
        return a.buffer == b.buffer && a.offset == b.offset;
    };
    const auto half = [](float x) { return x * 0.5f; };
    uint64_t draw_calls = 0, pipeline_binds = 0, buffer_binds = 0, texture_binds = 0, storage_binds = 0,
             uniform_pushes = 0;
    gpu::GraphicsPipeline* bound = nullptr;
    gpu::BufferBinding bound_vertices[3] = {};
    uint32_t bound_vertex_count = 0;
    gpu::BufferBinding bound_indices = {};
    gpu::IndexSize bound_index_size = gpu::IndexSize::u16;
    uint32_t bound_set = UINT32_MAX;
    bool storage = false;
    gpu::Buffer* bound_weights = nullptr;
    for (uint32_t w = 0; w < views; ++w) {
        const sl_view_desc& view = frame.views[w];
        const ViewRecords& records = r.views[w];
        if (view.target != SL_TARGET_MAIN || !drawable(view) || !lights_view(view) || !records.written ||
            records.first == records.end || !same_eye(view, mirror_.eye))
            continue;
        const gpu::Viewport& vp = records.area.viewport;
        const gpu::Rect& sc = records.area.scissor;
        bool begun = false;
        for (uint32_t k = records.first; k < records.end; ++k) {
            const RecordCall& call = r.calls[k];
            const PreparedBatch& entry = prepared.batches[call.batch];
            const uint32_t run = std::max(call.run, 1u);
            if (call.pass != 0 || !entry.reflects || !entry.surface) {
                k += run - 1;
                continue;
            }
            if (!begun) {
                // The view's block, its plane's as the main pass reads it, and its place at half size.
                ReflectBlock block;
                reflect_block(view, w, map, block);
                device_->push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &block, sizeof block);
                ++uniform_pushes;
                device_->set_viewport(
                    pass, {half(vp.x), half(vp.y), half(vp.width), half(vp.height), vp.min_depth, vp.max_depth});
                const int32_t x0 = sc.x / 2, y0 = sc.y / 2;
                device_->set_scissor(pass, {x0, y0, (sc.x + sc.width + 1) / 2 - x0, (sc.y + sc.height + 1) / 2 - y0});
                begun = true;
            }
            const MeshMirror& mesh = *entry.mesh;
            if (entry.surface != bound) {
                device_->bind_pipeline(pass, entry.surface);
                bound = entry.surface;
                ++pipeline_binds;
            }
            if (!storage) {
                gpu::Buffer* const buffers[3] = {r.data, r.skins, refs.data};
                device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? 3 : 1);
                device_->bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, &r.data, 1);
                storage_binds += 2;
                storage = true;
            }
            // A weighted mesh's weights, after the skin buffers: the surface pass has no motion.
            if (mesh.weights && mesh.weights != bound_weights && skins) {
                device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 3, &mesh.weights, 1);
                bound_weights = mesh.weights;
                ++storage_binds;
            }
            // Its surface pipeline reads no made normals (surface_key()).
            gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
            uint32_t vertex_count = 2;
            if (mesh.layout.vertex_blend) {
                bindings[1] = previous_vertices(mesh);
                vertex_count = 3;
            }
            bool differs = vertex_count != bound_vertex_count;
            for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                differs = !same(bindings[i], bound_vertices[i]);
            if (differs) {
                device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                ++buffer_binds;
                std::memcpy(bound_vertices, bindings, sizeof bindings);
                bound_vertex_count = vertex_count;
            }
            const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
            if (mesh.indices && (!same(indices, bound_indices) || mesh.index_size != bound_index_size)) {
                device_->bind_index_buffer(pass, indices, mesh.index_size);
                ++buffer_binds;
                bound_indices = indices;
                bound_index_size = mesh.index_size;
            }
            if (entry.has_samplers && entry.samplers != bound_set) {
                const SamplerSet& set = prepared.sampler_sets[entry.samplers];
                gpu::TextureSamplerBinding textures[SL_DRAW_MAX_TEXTURES];
                for (uint32_t t = 0; t < set.count; ++t)
                    textures[t] = {set.textures[t] ? device_texture(*set.textures[t], (set.replaced >> t & 1u) != 0,
                                                                    (set.levels >> t & 1u) != 0)
                                                   : white_,
                                   set.samplers[t]};
                device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures, set.count);
                ++texture_binds;
                bound_set = entry.samplers;
            }
            if (run > 1) {
                if (mesh.indices)
                    device_->draw_indexed_indirect(pass, r.data, r.command_offset + call.command, run);
                else
                    device_->draw_indirect(pass, r.data, r.command_offset + call.command, run);
                k += run - 1;
            } else if (mesh.indices) {
                device_->draw_indexed(pass, entry.elements, call.instances, entry.first + mesh.first_index,
                                      static_cast<int32_t>(mesh.base_vertex), call.first);
            } else {
                device_->draw(pass, entry.elements, call.instances, entry.first + mesh.base_vertex, call.first);
            }
            ++draw_calls;
        }
    }
    device_->end_render_pass(pass);
    draw_calls_.fetch_add(draw_calls, std::memory_order_relaxed);
    pipeline_binds_.fetch_add(pipeline_binds, std::memory_order_relaxed);
    buffer_binds_.fetch_add(buffer_binds, std::memory_order_relaxed);
    texture_binds_.fetch_add(texture_binds, std::memory_order_relaxed);
    storage_binds_.fetch_add(storage_binds, std::memory_order_relaxed);
    uniform_pushes_.fetch_add(uniform_pushes, std::memory_order_relaxed);
    // At rays, each texel's ray through the scene of rays this command buffer built, its hits shaded by their records
    // and the small copies; where any of them is not there, or the pass could not be drawn, the march. (marched is
    // true here, for the views' blocks above: it says whether the result was drawn only from here on.)
    bool drawn = reflections_ == SL_REFLECTIONS_RAYS && reflect_rays(cmd, frame, views);
    if (!drawn)
        drawn = effects_chain_->march(cmd, surfaces_.result, surfaces_.depth, depth_format_, surfaces_.eye,
                                      surfaces_.face, surfaces_.width, surfaces_.height, march);
    surfaces_.marched = drawn;
    // Joint depth/normal/roughness bilateral prefilter before mip generation so rough surfaces get smooth,
    // edge-preserving GGX reflections without bright counters or signs bleeding across perpendicular walls.
    if (surfaces_.marched && surfaces_.scratch)
        (void)effects_chain_->filter_reflections(cmd, surfaces_.result, surfaces_.scratch, surfaces_.depth,
                                                 depth_format_, surfaces_.eye, surfaces_.face, surfaces_.width,
                                                 surfaces_.height);
    // Its levels, which rough surfaces read: where the device cannot make them, the first stands in for them.
    if (surfaces_.marched && surfaces_.levels > 1 && !device_->generate_mipmaps(cmd, surfaces_.result))
        surfaces_.levels = 1;
}

bool GpuSink::reflect_rays(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, uint32_t views) {
    if (!rays_ || !rays_building_ || !rays_->hits_built() || !rays_->shader_ready() || !hits_.array)
        return false;
    const uint32_t fv = first_world_view(frame.views, views);
    KeyReach reach{};
    RayReflectUniforms u;
    if (fv == UINT32_MAX || !key_reach(frame.views[fv], reach) ||
        !ray_reflect_uniforms(screen_history_, mirror_.eye, frame.views[fv].camera.projection, reach.far,
                              surfaces_.height, u))
        return false;
    // The key light shadows chose this frame (choose_key): its place, or the sky's straight up; none, w 0.
    const uint32_t light = shadow_.sky ? shadow_.key.level() : shadow_.chosen;
    if (light < shadow_.candidates.size()) {
        const KeyCandidate& key = shadow_.candidates[light];
        if (shadow_.sky) {
            u.key[1] = 1.0f;
            u.key[3] = 2.0f;
        } else {
            std::memcpy(u.key, key.position, sizeof key.position);
            u.key[3] = 1.0f;
        }
        for (int k = 0; k < 3; ++k)
            u.key_color[k] = key.color[k] / 255.0f;
        u.key_color[3] = shadow_level_ ? shadow_.shade.prelit : 0.0f;
    }
    // The frame's added lights a hit takes, the brightest few; the surroundings a miss reads.
    if (has_dynamic_lights(lighting_))
        place_hit_lights(added_.placed.data(), static_cast<uint32_t>(added_.placed.size()), frame.views, views, fv,
                         reach.far, u);
    // Tell the reflection ray shader whether dynamic shadows are active and whether the sky stand-in is the key.
    u.light_count[1] = shadow_.sky ? 1.0f : 0.0f;
    u.light_count[2] = shadow_level_ ? 1.0f : 0.0f;
    around_rows(surround_, mirror_.eye, reach.far, u.march);
    EffectChain::ReflectRays rays;
    rays.scene = rays_->shader_top();
    rays.records = rays_->hits_buffer();
    rays.attributes = rays_->words_buffer();
    rays.skinned = rays_->skin_buffer();
    rays.copies = hits_.array;
    const bool drawn = effects_chain_->march_rays(
        cmd, sl_shader_blob_library_find(&ray_shaders, "effects_reflect_rays.frag"), surfaces_.result, surfaces_.depth,
        depth_format_, surfaces_.eye, surfaces_.face, surfaces_.width, surfaces_.height, rays, u);
    if (drawn)
        reflect_ray_presents_.fetch_add(1, std::memory_order_relaxed);
    return drawn;
}

void GpuSink::choose_key(const Frame& current, uint32_t views) {
    // Once a frame, so the records of a pair's template and of each of its presents mark the same lights.
    if (shadow_.serial == current.serial)
        return;
    shadow_.chosen = UINT32_MAX;
    shadow_.sky = false;
    shadow_.marks.clear();
    const uint32_t v = first_world_view(current.views.data(), std::min(views, current.view_count));
    // A frame drawn only up to a copy before its view of the world (one no present shows) lights nothing, and the
    // key stays: dropped there, the next frame would choose again among lights it holds against, and flip.
    if (v == UINT32_MAX && first_world_view(current.views.data(), current.view_count) != UINT32_MAX)
        return;
    shadow_.serial = current.serial;
    KeyReach reach{};
    if (v == UINT32_MAX || !key_reach(current.views[v], reach) || !shadow_.candidates.resize(current.light_count)) {
        shadow_.key.reset();
        reach_shadow();
        return;
    }
    // A light no transform places is no candidate: black, with no identity.
    for (uint32_t i = 0; i < current.light_count; ++i) {
        const sl_light_desc& l = current.lights[i];
        KeyCandidate& c = shadow_.candidates[i];
        c = {};
        if (!l.xform.id || l.xform.id > current.xform_count)
            continue;
        const render::XformRecord& x = current.xforms[l.xform.id - 1];
        c.identity = x.id;
        for (int k = 0; k < 3; ++k) {
            c.position[k] = x.world.m[k][3];
            c.color[k] = l.color[k];
        }
    }
    // When multiple distinct far lights exist in the same frame (e.g. per-actor directional overrides alongside the
    // scene's directional light), discard candidates whose (color, direction) group lights less than a quarter of the
    // visible world draws lit by the main scene directional light so a single actor's override never hijacks the sun.
    if (current.light_count > 1 && current.draw_count >= 8) {
        const auto same_far_group = [&](const KeyCandidate& a, const KeyCandidate& b) {
            if (std::memcmp(a.color, b.color, sizeof a.color) != 0)
                return false;
            double da[3], db[3], la = 0.0, lb = 0.0;
            for (int k = 0; k < 3; ++k) {
                da[k] = static_cast<double>(a.position[k]) - reach.camera[k];
                db[k] = static_cast<double>(b.position[k]) - reach.camera[k];
                la += da[k] * da[k];
                lb += db[k] * db[k];
            }
            if (!(la > 0.0) || !(lb > 0.0))
                return false;
            la = 1.0 / std::sqrt(la);
            lb = 1.0 / std::sqrt(lb);
            double d2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double diff = da[k] * la - db[k] * lb;
                d2 += diff * diff;
            }
            return d2 <= 0.01 * 0.01;
        };
        uint32_t first_far = UINT32_MAX;
        bool multiple_far_groups = false;
        for (uint32_t i = 0; i < current.light_count; ++i) {
            if (!far_light(shadow_.candidates[i], reach))
                continue;
            if (first_far == UINT32_MAX) {
                first_far = i;
            } else if (!same_far_group(shadow_.candidates[first_far], shadow_.candidates[i])) {
                multiple_far_groups = true;
                break;
            }
        }
        Vector<uint32_t> hits;
        if (multiple_far_groups && hits.resize(current.light_count, 0u)) {
            for (uint32_t d = 0; d < current.draw_count; ++d) {
                const sl_draw_desc& desc = current.draws[d].desc;
                if (!current.draw_ok[d] || current.unseen[d] || !desc.lights)
                    continue;
                const uint32_t dv = current.draws[d].view.id;
                if (dv == 0 || dv > current.view_count || !lights_view(current.views[dv - 1]))
                    continue;
                const MaterialMirror& material = materials_[handle_index(desc.material.id)];
                const uint32_t channel = material.channels[0];
                if (!material.combiner || !material.channel_count || !(channel & 1u))
                    continue;
                for (uint32_t k = 0; k < desc.light_count; ++k) {
                    if (!(channel >> 8 & 1u << k))
                        continue;
                    const uint32_t li = desc.lights[k].id - 1;
                    if (li < current.light_count)
                        ++hits[li];
                }
            }
            Vector<uint32_t> group_hits;
            uint32_t max_group = 0;
            if (group_hits.resize(current.light_count, 0u)) {
                for (uint32_t i = 0; i < current.light_count; ++i) {
                    if (!far_light(shadow_.candidates[i], reach))
                        continue;
                    uint32_t sum = 0;
                    for (uint32_t j = 0; j < current.light_count; ++j)
                        if (far_light(shadow_.candidates[j], reach) &&
                            same_far_group(shadow_.candidates[i], shadow_.candidates[j]))
                            sum += hits[j];
                    group_hits[i] = sum;
                    max_group = std::max(max_group, sum);
                }
                if (max_group >= 8) {
                    for (uint32_t i = 0; i < current.light_count; ++i)
                        if (far_light(shadow_.candidates[i], reach) && group_hits[i] * 4 < max_group)
                            shadow_.candidates[i] = {};
                }
            }
        }
    }
    shadow_.chosen = shadow_.key.choose(shadow_.candidates.data(), current.light_count, reach);
    const uint32_t level = shadow_.key.level();
    shadow_.sky = shadow_.chosen == UINT32_MAX && level != UINT32_MAX;
    if (shadow_.chosen != UINT32_MAX && !shadow_.marks.resize(current.light_count, uint8_t{0}))
        shadow_.chosen = UINT32_MAX;
    if (shadow_.chosen == UINT32_MAX && !shadow_.sky) {
        reach_shadow();
        return;
    }
    const uint32_t light = shadow_.sky ? level : shadow_.chosen;
    const KeyCandidate& key = shadow_.candidates[light];
    if (shadow_level_ && specialized_) {
        double way[3];
        const double share = shadow_throw(key, reach, shadow_.sky, way);
        reach_shadow(static_cast<float>(share), way);
    } else {
        reach_shadow();
    }
    for (uint32_t i = 0; !shadow_.sky && i < current.light_count; ++i)
        shadow_.marks[i] = same_key(shadow_.candidates[i], key, reach) ? 1
                           : far_light(shadow_.candidates[i], reach)   ? 2
                                                                       : 0;

    // The shares, from the ambient and non-key fill lights of the draws the key light lights that the view shows
    // (sl_frame_unseen): the register ambient of their lit color channel 0 plus half the luminance of any other
    // enabled console lights on the same draw (hemisphere average diffuse fill).
    double ambient = 0.0;
    double amb_rgb[3] = {0.0, 0.0, 0.0};
    uint32_t lit = 0;
    for (uint32_t d = 0; d < current.draw_count; ++d) {
        const sl_draw_desc& desc = current.draws[d].desc;
        if (!current.draw_ok[d] || current.unseen[d] || !desc.combiner_params || !desc.lights)
            continue;
        const MaterialMirror& material = materials_[handle_index(desc.material.id)];
        const uint32_t channel = material.channels[0];
        if (!material.combiner || !material.channel_count || !(channel & 1u) ||
            (channel >> 2 & 1u) != SL_CHANNEL_FROM_REGISTER)
            continue;
        bool carries = false;
        double fill = 0.0;
        for (uint32_t k = 0; k < desc.light_count; ++k) {
            if (!(channel >> 8 & 1u << k))
                continue;
            const uint32_t i = desc.lights[k].id - 1;
            if (i >= current.light_count)
                continue;
            const bool is_key = shadow_.sky ? std::memcmp(shadow_.candidates[i].color, key.color, sizeof key.color) == 0
                                            : shadow_.marks[i] == 1;
            if (is_key) {
                carries = true;
            } else {
                const float lrgb[3] = {static_cast<float>(current.lights[i].color[0]),
                                       static_cast<float>(current.lights[i].color[1]),
                                       static_cast<float>(current.lights[i].color[2])};
                fill += 0.5 * color_luminance(lrgb);
            }
        }
        if (!carries)
            continue;
        const uint8_t (&a)[4] = desc.combiner_params->ambient[0];
        const float rgb[3] = {static_cast<float>(a[0]), static_cast<float>(a[1]), static_cast<float>(a[2])};
        ambient += color_luminance(rgb) + fill;
        for (int c = 0; c < 3; ++c)
            amb_rgb[c] += std::pow(static_cast<double>(a[c]) / 255.0, 2.2);
        ++lit;
    }
    if (lit > 0) {
        for (int c = 0; c < 3; ++c)
            shadow_.ambient_rgb[c] = static_cast<float>(amb_rgb[c] / static_cast<double>(lit));
    } else {
        shadow_.ambient_rgb[0] = shadow_.ambient_rgb[1] = shadow_.ambient_rgb[2] = 0.08f;
    }
    shadow_.shade = shadow_shade(color_luminance(key.color), ambient, lit, shadow_.sky, effects_.tuning.shadow_prelit);
}

void GpuSink::draw_shadows(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current,
                           uint32_t views, const PreparedDraws& prepared, const Mapping& map, bool recorded,
                           bool presented) {
    // Fit each disjoint view of the world (1 in single-player; up to 4 in split-screen), toward the key light from its
    // camera, as this present blends them.
    shadow_.fitted = UINT32_MAX;
    shadow_.fitted_count = 0;
    if (!shadow_.view_slot.resize(views))
        return;
    std::fill(shadow_.view_slot.begin(), shadow_.view_slot.end(), uint8_t{0xFFu});
    uint32_t tile_views[max_effect_points]{};
    uint32_t n_tiles = 0;
    for (uint32_t v = 0; v < views; ++v) {
        const sl_view_desc& view = frame.views[v];
        if (view.target != SL_TARGET_MAIN || !drawable(view) || !lights_view(view))
            continue;
        if (view.flags & SL_VIEW_OVER_SCENE) {
            for (uint32_t pv = v; pv-- > 0;) {
                if (shadow_.view_slot[pv] != 0xFFu && !(frame.views[pv].flags & SL_VIEW_OVER_SCENE) &&
                    view_bounds_overlap(frame.views[pv], view)) {
                    shadow_.view_slot[v] = shadow_.view_slot[pv];
                    break;
                }
            }
            if (shadow_.view_slot[v] == 0xFFu) {
                for (uint32_t pv = v; pv-- > 0;) {
                    if (shadow_.view_slot[pv] != 0xFFu && !(frame.views[pv].flags & SL_VIEW_OVER_SCENE)) {
                        shadow_.view_slot[v] = shadow_.view_slot[pv];
                        break;
                    }
                }
            }
            continue;
        }
        uint8_t found = 0xFFu;
        for (uint32_t i = 0; i < n_tiles; ++i)
            if (view_bounds_overlap(frame.views[tile_views[i]], view)) {
                found = static_cast<uint8_t>(i);
                break;
            }
        if (found == 0xFFu && n_tiles < max_effect_points) {
            found = static_cast<uint8_t>(n_tiles);
            tile_views[n_tiles++] = v;
        }
        shadow_.view_slot[v] = found;
    }
    const sl_light_desc* key =
        shadow_.chosen < current.light_count && !shadow_.marks.empty() ? &current.lights[shadow_.chosen] : nullptr;
    const bool sky = !key && shadow_.sky;
    const bool keyed = sky || (key && key->xform.id && key->xform.id <= frame.xform_count);
    const bool atlas = shadow_level_ != shadow_rays && n_tiles > 1;
    const uint32_t half_side = shadow_.size / 2u;
    const uint32_t atlas_pad = atlas ? std::min(half_side / 16u, 28u) : 0u;
    const uint32_t sub_side =
        atlas ? (half_side > 2u * atlas_pad ? half_side - 2u * atlas_pad : std::max(half_side, 1u)) : shadow_.size;
    gpu::Viewport slot_vp[max_effect_points]{};
    gpu::Rect slot_sc[max_effect_points]{};
    bool has_prelit_blockers = false;
    if (shadow_level_ == shadow_rays && rays_) {
        for (const RayDraw& rd : rays_->draws()) {
            if ((rd.mask & SL_RAY_MASK_OCCLUDES) && !(rd.mask & SL_RAY_MASK_CASTS_SHADOWS)) {
                has_prelit_blockers = true;
                break;
            }
        }
    }
    bool slot_fitted[max_effect_points]{};
    uint32_t max_cascade_count = 0;
    const double now = static_cast<double>(frame.serial) - 1.0 + static_cast<double>(frame.alpha);
    for (uint32_t slot = 0; slot < n_tiles; ++slot) {
        const uint32_t fv = tile_views[slot];
        KeyReach reach{};
        bool ok = (keyed || shadow_level_ == shadow_rays) && key_reach(frame.views[fv], reach);
        if (!ok)
            continue;
        const sl_view_desc& view = frame.views[fv];
        double toward[3] = {0.0, keyed ? 1.0 : 0.0, 0.0}, length = 1.0;
        if (keyed && !sky) {
            const sl_mat34& world = frame.xforms[key->xform.id - 1];
            length = 0.0;
            for (int k = 0; k < 3; ++k) {
                toward[k] = static_cast<double>(world.m[k][3]) - reach.camera[k];
                length += toward[k] * toward[k];
            }
            length = std::sqrt(length);
            for (double& t : toward)
                t /= length;
        }
        Mat44 projection = view.camera.projection;
        if (view_area(view, map).at.stretched)
            apply_columns(projection, column_place(SL_ANCHOR_CENTER));
        const FirstSplit first = first_split(view.camera.view, projection, current.shadow_casters.data(),
                                             static_cast<uint32_t>(current.shadow_casters.size()), shadow_.first[slot]);
        shadow_.first[slot] = first;
        const bool cut = presented && frame.view_history && !frame.view_history[fv];
        const double radius = blend_radius(shadow_.radius[slot], first.radius, now, cut);
        ShadowShade shown_shade = shadow_.shade;
        shown_shade.penumbra = shadow_penumbra(radius, sky, sub_side);
        shown_shade.prelit = blend_shade(shadow_.shade_blend[slot], shadow_.shade.prelit, now, cut);
        if (slot == 0)
            shadow_.shade.penumbra = shown_shade.penumbra;
        ok = length > 0.0 && std::isfinite(length);
        if (shadow_level_ == shadow_rays) {
            ok = ok && rays_traced();
            if (ok) {
                ray_receiver_uniforms(view.camera.view, projection, toward, sky ? ray_spread_sky : ray_spread_key,
                                      radius * ray_lift_radius, reach.far, shown_shade, shadow_.view_rays[slot]);
                shadow_.view_rays[slot].info[3] = has_prelit_blockers ? 0.0f : 1.0f;
            }
        } else {
            const bool fit_clamped = device_->caps().depth_clamp && !shadow_.blocker;
            ok = ok && fit_cascades(view.camera.view, projection, toward, shadow_.cascades, sub_side, fit_clamped,
                                    first.split, shadow_.view_fits[slot]);
            if (ok) {
                receiver_uniforms(shadow_.view_fits[slot], view.camera.view, projection, sub_side, shown_shade,
                                  shadow_.view_uniforms[slot]);
                const uint32_t sx = atlas ? (slot & 1u) * half_side + atlas_pad : 0u;
                const uint32_t sy = atlas ? (slot >> 1u) * half_side + atlas_pad : 0u;
                slot_vp[slot] = {static_cast<float>(sx),
                                 static_cast<float>(sy),
                                 static_cast<float>(sub_side),
                                 static_cast<float>(sub_side),
                                 0.0f,
                                 1.0f};
                slot_sc[slot] = {static_cast<int32_t>(sx), static_cast<int32_t>(sy), static_cast<int32_t>(sub_side),
                                 static_cast<int32_t>(sub_side)};
                if (atlas) {
                    const float u_scale = static_cast<float>(sub_side) / static_cast<float>(shadow_.size);
                    const float u_bias = static_cast<float>(sx) / static_cast<float>(shadow_.size);
                    const float v_bias = static_cast<float>(sy) / static_cast<float>(shadow_.size);
                    ShadowUniforms& u = shadow_.view_uniforms[slot];
                    for (uint32_t c = 0; c < shadow_.view_fits[slot].count; ++c) {
                        for (int k = 0; k < 4; ++k) {
                            u.maps[c][0][k] *= u_scale;
                            u.maps[c][1][k] *= u_scale;
                        }
                        u.maps[c][0][3] += u_bias;
                        u.maps[c][1][3] += v_bias;
                        u.radii[c] *= u_scale;
                    }
                }
                max_cascade_count = std::max(max_cascade_count, shadow_.view_fits[slot].count);
            }
        }
        if (ok) {
            slot_fitted[slot] = true;
            if (shadow_.fitted == UINT32_MAX)
                shadow_.fitted = fv;
        }
    }
    for (uint32_t v = 0; v < views; ++v)
        if (shadow_.view_slot[v] >= n_tiles || !slot_fitted[shadow_.view_slot[v]])
            shadow_.view_slot[v] = 0xFFu;
    const bool fitted = shadow_.fitted != UINT32_MAX;
    if (!fitted || !keyed) {
        if (presented)
            shadow_keyless_.fetch_add(1, std::memory_order_relaxed);
        if (!fitted)
            return;
    }
    shadow_.fitted_count = n_tiles;
    if (presented && keyed)
        shadow_presents_.fetch_add(1, std::memory_order_relaxed);
    if (!recorded || shadow_level_ == shadow_rays)
        return; // the main pass draws nothing either; rays draw no maps
    gpu::DebugGroup group(*device_, cmd, "shadow_maps");

    // A pass a cascade, its layer cleared to the far depth; in it, each view of the world's caster batches by the
    // main pass's records, tables and indirect arguments, the cascade's matrix pushed for each view.
    const Records& r = records_;
    const SkinRefs& refs = skin_refs_[current.slot];
    const bool skins = r.skins_ready && refs.count != 0;
    const gpu::BufferBinding table{r.data, r.table};
    const auto same = [](const gpu::BufferBinding& a, const gpu::BufferBinding& b) {
        return a.buffer == b.buffer && a.offset == b.offset;
    };
    const float side = static_cast<float>(shadow_.size);
    uint64_t casters = 0, unmade = 0, draw_calls = 0, pipeline_binds = 0, buffer_binds = 0, texture_binds = 0,
             storage_binds = 0, uniform_pushes = 0;
    // The cull (caster_cull.hpp): the cascades each entry's box can draw into, a bit a cascade, by its view's
    // matrices, for the casters and the blockers. A cascade's pass draws only the entries that can reach its map, so
    // what it leaves out would have left every texel as it was. Without the boxes, every entry in every cascade.
    const uint32_t cull_side =
        atlas ? sub_side : (shadow_.blocker ? std::max(shadow_.size / blocker_scale, 1u) : shadow_.size);
    const bool culled = r.bounded && r.bounds.size() == r.entries.size() && shadow_reach_.resize(r.entries.size());
    uint32_t caster_cascades = culled ? 0u : ~0u;
    uint32_t slot_blocker_cascades[max_effect_points]{};
    uint32_t slot_caster_cascades[max_effect_points]{};
    uint32_t slot_caster_full[max_effect_points]{};
    double slot_caster_ndc[max_effect_points][max_cascades][4];
    for (uint32_t s = 0; s < max_effect_points; ++s) {
        slot_blocker_cascades[s] = culled ? 0u : ~0u;
        slot_caster_cascades[s] = culled ? 0u : ~0u;
        slot_caster_full[s] = culled ? 0u : ~0u;
        for (uint32_t c = 0; c < max_cascades; ++c) {
            slot_caster_ndc[s][c][0] = 2.0;
            slot_caster_ndc[s][c][1] = -2.0;
            slot_caster_ndc[s][c][2] = 2.0;
            slot_caster_ndc[s][c][3] = -2.0;
        }
    }
    bool has_blockers = false;
    shadow_views_.clear();
    shadow_blocker_runs_.clear();
    shadow_caster_runs_.clear();
    for (uint32_t w = 0; w < views; ++w) {
        const uint8_t slot = shadow_.view_slot[w];
        if (slot >= n_tiles || !slot_fitted[slot])
            continue;
        const sl_view_desc& view = frame.views[w];
        const ViewRecords& records = r.views[w];
        if (view.target != SL_TARGET_MAIN || !drawable(view) || !lights_view(view) || !records.written ||
            records.first == records.end)
            continue;
        const CascadeFit& slot_fit = shadow_.view_fits[slot];
        ShadowView sv{};
        sv.w = w;
        sv.slot = slot;
        sv.clip = world_clip(view, map);
        uint32_t whole = 0; // the cascades with no cull, which every entry reaches
        for (uint32_t c = 0; c < slot_fit.count; ++c) {
            const bool mok = caster_matrix(slot_fit.cascades[c], sv.clip, sv.matrix[c]);
            if (mok)
                sv.matrix_ok |= static_cast<uint8_t>(1u << c);
            if (culled) {
                if (mok && cascade_cull(sv.clip, sv.matrix[c], device_->caps().depth_clamp, cull_side, sv.cull[c]))
                    sv.cull_ok |= static_cast<uint8_t>(1u << c);
                else
                    whole |= 1u << c;
            }
        }
        sv.blocker_first = static_cast<uint32_t>(shadow_blocker_runs_.size());
        sv.caster_first = static_cast<uint32_t>(shadow_caster_runs_.size());
        for (uint32_t k = records.first; k < records.end; ++k) {
            const RecordCall& head = r.calls[k];
            const PreparedBatch& entry = prepared.batches[head.batch];
            const uint32_t run = std::max(head.run, 1u);
            const bool blocking = head.pass == 0 && entry.blocks && entry.blocker != nullptr;
            if (blocking)
                has_blockers = true;
            const bool wants_cast = head.pass == 0 && entry.casts && (!sky || entry.sky_casts);
            if (wants_cast && !entry.caster)
                unmade += run;
            const bool casting = wants_cast && entry.caster != nullptr;
            if (casting || blocking) {
                uint32_t run_bits = 0x0Fu;
                if (culled && entry.mesh->layout.primitive != SL_PRIMITIVE_PARTICLES) {
                    run_bits = 0;
                    for (uint32_t m = k; m < k + run; ++m)
                        for (uint32_t e = r.calls[m].first, end = e + r.calls[m].instances; e < end; ++e) {
                            uint32_t bits = whole;
                            for (uint32_t c = 0; c < slot_fit.count; ++c) {
                                const bool in_whole = (bits >> c & 1u) != 0;
                                if (in_whole || cascade_reaches(sv.cull[c], r.bounds[e])) {
                                    bits |= 1u << c;
                                    if (casting && !(slot_caster_full[slot] >> c & 1u)) {
                                        double x_ndc[2], y_ndc[2];
                                        if (in_whole || !cascade_ndc_bounds(sv.cull[c], r.bounds[e], x_ndc, y_ndc)) {
                                            slot_caster_full[slot] |= 1u << c;
                                        } else {
                                            slot_caster_ndc[slot][c][0] =
                                                std::min(slot_caster_ndc[slot][c][0], x_ndc[0]);
                                            slot_caster_ndc[slot][c][1] =
                                                std::max(slot_caster_ndc[slot][c][1], x_ndc[1]);
                                            slot_caster_ndc[slot][c][2] =
                                                std::min(slot_caster_ndc[slot][c][2], y_ndc[0]);
                                            slot_caster_ndc[slot][c][3] =
                                                std::max(slot_caster_ndc[slot][c][3], y_ndc[1]);
                                        }
                                    }
                                }
                            }
                            shadow_reach_[e] = static_cast<uint8_t>(bits);
                            run_bits |= bits;
                        }
                    if (blocking)
                        slot_blocker_cascades[slot] |= run_bits;
                    if (casting) {
                        caster_cascades |= run_bits;
                        slot_caster_cascades[slot] |= run_bits;
                    }
                } else {
                    run_bits = 0xFFu;
                    if (blocking)
                        slot_blocker_cascades[slot] = ~0u;
                    if (casting) {
                        caster_cascades = ~0u;
                        slot_caster_cascades[slot] = ~0u;
                        slot_caster_full[slot] = ~0u;
                    }
                }
                if (blocking)
                    (void)shadow_blocker_runs_.push_back({k, run, static_cast<uint8_t>(run_bits), {}});
                if (casting && run_bits != 0)
                    (void)shadow_caster_runs_.push_back({k, run, static_cast<uint8_t>(run_bits), {}});
            }
            k += run - 1;
        }
        sv.blocker_end = static_cast<uint32_t>(shadow_blocker_runs_.size());
        sv.caster_end = static_cast<uint32_t>(shadow_caster_runs_.size());
        if (sv.blocker_first != sv.blocker_end || sv.caster_first != sv.caster_end)
            (void)shadow_views_.push_back(sv);
    }
    // Tight per-slot caster-bounded scissor and per-entry blocker cull (bits 4..7 of shadow_reach_) for Pass 0 and
    // Pass 2. Pad generously (28/24 texels, scaled to the slot's sub-viewport in split-screen atlas mode) so 3-tier
    // PCSS penumbra searches (up to 1.65x filter radius) never sample cleared texels outside the blocker scissor and
    // leak hard rectangular shadow seams onto floors.
    const uint32_t blocker_px = std::max(shadow_.size / blocker_scale, 1u);
    const float blocker_side_f = static_cast<float>(blocker_px);
    const uint32_t slot_px = atlas ? sub_side : blocker_px;
    const float slot_side_f = static_cast<float>(slot_px);
    const int32_t pad0 = atlas ? static_cast<int32_t>(std::min<uint32_t>(atlas_pad, 28u)) : 28;
    const int32_t pad2 = atlas ? static_cast<int32_t>(std::min<uint32_t>(atlas_pad, 24u)) : 24;
    const double blocker_ndc_pad = static_cast<double>(pad0) * 2.0 / static_cast<double>(slot_px);
    gpu::Rect slot_blocker_sc0[max_effect_points][max_cascades];
    gpu::Rect slot_blocker_sc2[max_effect_points][max_cascades];
    double slot_blocker_ndc[max_effect_points][max_cascades][4];
    uint32_t slot_blocker_sc_active[max_effect_points]{};
    uint32_t blocker_sc_active = 0;
    for (uint32_t s = 0; s < n_tiles; ++s) {
        const int32_t sx0 = atlas ? slot_sc[s].x : 0;
        const int32_t sy0 = atlas ? slot_sc[s].y : 0;
        const int32_t sx1 = sx0 + static_cast<int32_t>(slot_px);
        const int32_t sy1 = sy0 + static_cast<int32_t>(slot_px);
        const gpu::Rect full_rect = {sx0, sy0, static_cast<int32_t>(slot_px), static_cast<int32_t>(slot_px)};
        for (uint32_t c = 0; c < max_cascade_count; ++c) {
            slot_blocker_sc0[s][c] = full_rect;
            slot_blocker_sc2[s][c] = full_rect;
            slot_blocker_ndc[s][c][0] = -1.0;
            slot_blocker_ndc[s][c][1] = 1.0;
            slot_blocker_ndc[s][c][2] = -1.0;
            slot_blocker_ndc[s][c][3] = 1.0;
            if (!slot_fitted[s] || !(slot_blocker_cascades[s] >> c & 1u) ||
                (!(slot_caster_cascades[s] >> c & 1u) && !(lighting_ & SL_LIGHTING_IMPROVED_EFFECTS)))
                continue;
            if (!(slot_caster_full[s] >> c & 1u) && !(lighting_ & SL_LIGHTING_IMPROVED_EFFECTS)) {
                const double u0 = (slot_caster_ndc[s][c][0] + 1.0) * 0.5;
                const double u1 = (slot_caster_ndc[s][c][1] + 1.0) * 0.5;
                const double v0 = (1.0 - slot_caster_ndc[s][c][3]) * 0.5;
                const double v1 = (1.0 - slot_caster_ndc[s][c][2]) * 0.5;
                const int32_t x0 =
                    std::clamp(sx0 + static_cast<int32_t>(std::floor(u0 * slot_side_f)) - pad0, sx0, sx1);
                const int32_t x1 = std::clamp(sx0 + static_cast<int32_t>(std::ceil(u1 * slot_side_f)) + pad0, sx0, sx1);
                const int32_t y0 =
                    std::clamp(sy0 + static_cast<int32_t>(std::floor(v0 * slot_side_f)) - pad0, sy0, sy1);
                const int32_t y1 = std::clamp(sy0 + static_cast<int32_t>(std::ceil(v1 * slot_side_f)) + pad0, sy0, sy1);
                if (x0 >= x1 || y0 >= y1)
                    continue;
                slot_blocker_sc0[s][c] = {x0, y0, x1 - x0, y1 - y0};
                const int32_t x0_2 =
                    std::clamp(sx0 + static_cast<int32_t>(std::floor(u0 * slot_side_f)) - pad2, sx0, sx1);
                const int32_t x1_2 =
                    std::clamp(sx0 + static_cast<int32_t>(std::ceil(u1 * slot_side_f)) + pad2, sx0, sx1);
                const int32_t y0_2 =
                    std::clamp(sy0 + static_cast<int32_t>(std::floor(v0 * slot_side_f)) - pad2, sy0, sy1);
                const int32_t y1_2 =
                    std::clamp(sy0 + static_cast<int32_t>(std::ceil(v1 * slot_side_f)) + pad2, sy0, sy1);
                slot_blocker_sc2[s][c] = (x0_2 < x1_2 && y0_2 < y1_2) ? gpu::Rect{x0_2, y0_2, x1_2 - x0_2, y1_2 - y0_2}
                                                                      : slot_blocker_sc0[s][c];
                slot_blocker_ndc[s][c][0] = slot_caster_ndc[s][c][0] - blocker_ndc_pad;
                slot_blocker_ndc[s][c][1] = slot_caster_ndc[s][c][1] + blocker_ndc_pad;
                slot_blocker_ndc[s][c][2] = slot_caster_ndc[s][c][2] - blocker_ndc_pad;
                slot_blocker_ndc[s][c][3] = slot_caster_ndc[s][c][3] + blocker_ndc_pad;
            }
            slot_blocker_sc_active[s] |= 1u << c;
            blocker_sc_active |= 1u << c;
        }
    }
    uint32_t blocker_pass_cascades = culled ? 0u : blocker_sc_active;
    if (culled && has_blockers && blocker_sc_active) {
        for (const ShadowView& sv : shadow_views_) {
            const uint32_t s = sv.slot;
            const uint32_t sc_act = slot_blocker_sc_active[s];
            if (!sc_act)
                continue;
            const uint32_t clip_ready = (sc_act & ~slot_caster_full[s]) & sv.cull_ok;
            for (uint32_t bi = sv.blocker_first; bi < sv.blocker_end; ++bi) {
                ShadowRun& sr = shadow_blocker_runs_[bi];
                const PreparedBatch& entry = prepared.batches[r.calls[sr.k].batch];
                if (entry.mesh->layout.primitive != SL_PRIMITIVE_PARTICLES) {
                    uint32_t run_bbits = 0;
                    for (uint32_t m = sr.k; m < sr.k + sr.run; ++m)
                        for (uint32_t e = r.calls[m].first, end = e + r.calls[m].instances; e < end; ++e) {
                            const uint32_t base = shadow_reach_[e] & sc_act;
                            if (!base)
                                continue;
                            uint32_t bbits = base & ~clip_ready;
                            uint32_t check = base & clip_ready;
                            while (check) {
                                const uint32_t c = static_cast<uint32_t>(std::countr_zero(check));
                                check &= check - 1u;
                                double x_ndc[2], y_ndc[2];
                                if (!cascade_ndc_bounds(sv.cull[c], r.bounds[e], x_ndc, y_ndc) ||
                                    (x_ndc[1] >= slot_blocker_ndc[s][c][0] && x_ndc[0] <= slot_blocker_ndc[s][c][1] &&
                                     y_ndc[1] >= slot_blocker_ndc[s][c][2] && y_ndc[0] <= slot_blocker_ndc[s][c][3]))
                                    bbits |= 1u << c;
                            }
                            shadow_reach_[e] |= static_cast<uint8_t>(bbits << 4);
                            run_bbits |= bbits;
                        }
                    sr.bits = static_cast<uint8_t>((sr.bits & 0x0Fu) | (run_bbits << 4));
                    blocker_pass_cascades |= run_bbits;
                } else {
                    sr.bits |= static_cast<uint8_t>(sc_act << 4);
                    blocker_pass_cascades |= sc_act;
                }
            }
        }
    }
    const auto shadow_sort_less = [](const ShadowSortItem& a, const ShadowSortItem& b) {
        if (a.reads_tex != b.reads_tex)
            return !a.reads_tex;
        if (a.pipe != b.pipe)
            return a.pipe < b.pipe;
        if (a.samplers != b.samplers)
            return a.samplers < b.samplers;
        if (a.vb != b.vb)
            return a.vb < b.vb;
        if (a.ib != b.ib)
            return a.ib < b.ib;
        return a.k < b.k;
    };
    // The instances [lo, hi) of a call that reach cascade c: its first and last that do, and all between them. False
    // when none does.
    const auto kept = [&](const RecordCall& call, uint32_t c, bool boxed, uint32_t& lo, uint32_t& hi) {
        lo = 0;
        hi = call.instances;
        if (boxed) {
            while (lo < hi && !(shadow_reach_[call.first + lo] >> c & 1u))
                ++lo;
            while (hi > lo && !(shadow_reach_[call.first + hi - 1] >> c & 1u))
                --hi;
        }
        return lo < hi;
    };
    // Draws a run of calls from k into cascade c by write_view()'s records: the whole run by its commands, or with
    // the cull its calls that reach c, a stretch of them by their commands and one alone by its instances that do.
    // Returns the calls drawn, and counts the draw calls.
    const auto draw_run = [&](gpu::RenderPass* pass, uint32_t k, uint32_t run, uint32_t c, const MeshMirror& mesh) {
        const bool boxed = culled && mesh.layout.primitive != SL_PRIMITIVE_PARTICLES;
        const uint32_t stride = mesh.indices ? sizeof(gpu::IndexedIndirectDraw) : sizeof(gpu::IndirectDraw);
        uint32_t drawn = 0;
        for (uint32_t m = 0; m < run;) {
            uint32_t lo, hi;
            if (!kept(r.calls[k + m], c, boxed, lo, hi)) {
                ++m;
                continue;
            }
            uint32_t e = m + 1, elo, ehi;
            while (e < run && kept(r.calls[k + e], c, boxed, elo, ehi))
                ++e;
            const uint32_t offset = r.command_offset + r.calls[k].command + m * stride;
            if (e - m > 1) {
                if (mesh.indices)
                    device_->draw_indexed_indirect(pass, r.data, offset, e - m);
                else
                    device_->draw_indirect(pass, r.data, offset, e - m);
            } else {
                const RecordCall& call = r.calls[k + m];
                const PreparedBatch& b = prepared.batches[call.batch];
                const MeshMirror& mm = *b.mesh;
                if (mm.indices)
                    device_->draw_indexed(pass, b.elements, hi - lo, b.first + mm.first_index,
                                          static_cast<int32_t>(mm.base_vertex), call.first + lo);
                else
                    device_->draw(pass, b.elements, hi - lo, b.first + mm.base_vertex, call.first + lo);
            }
            ++draw_calls;
            drawn += e - m;
            m = e;
        }
        return drawn;
    };
    // Pre-pass (Pass 0): where prelit blockers exist under a directional key light, render prelit world occluders into
    // the upper half of shadow_.blocker (layers count..2*count-1, mode < 0, keeping all fragments) so Pass 1 can
    // discard world casters hidden behind solid prelit walls or ceilings, and receivers can tell whether a character's
    // shadow falls indoors under a roof/overhang versus out in direct key light.
    const bool prelit_prepass = !sky && shadow_.blocker != nullptr && has_blockers;
    if (prelit_prepass && !shadow_.maps_ready) {
        for (uint32_t c = 0; c < shadow_.cascades; ++c) {
            gpu::RenderPassDesc clr{};
            clr.depth = {shadow_.maps,
                         gpu::LoadOp::clear,
                         gpu::StoreOp::store,
                         gpu::LoadOp::dont_care,
                         gpu::StoreOp::dont_care,
                         1.0f,
                         0,
                         false,
                         c};
            if (gpu::RenderPass* pass = device_->begin_render_pass(cmd, clr))
                device_->end_render_pass(pass);
        }
        shadow_.maps_ready = true;
        shadow_.maps_dirty = 0;
    }
    if (!prelit_prepass && shadow_.blocker && !shadow_.blocker_ready) {
        for (uint32_t c = 0; c < 2u * shadow_.cascades; ++c) {
            gpu::RenderPassDesc clr{};
            clr.depth = {shadow_.blocker,
                         gpu::LoadOp::clear,
                         gpu::StoreOp::store,
                         gpu::LoadOp::dont_care,
                         gpu::StoreOp::dont_care,
                         1.0f,
                         0,
                         false,
                         c};
            if (gpu::RenderPass* pass = device_->begin_render_pass(cmd, clr))
                device_->end_render_pass(pass);
        }
        shadow_.blocker_ready = true;
        shadow_.blocker_dirty = 0;
    }
    bool prepass_drawn = false;
    if (prelit_prepass) {
        gpu::DebugGroup p0_group(*device_, cmd, "shadow_pass0");
        prepass_drawn = true;
        for (uint32_t c = 0; c < max_cascade_count; ++c) {
            const uint32_t layer = c + max_cascade_count;
            const bool active = (blocker_pass_cascades >> c & 1u) != 0;
            if (!active && !(shadow_.blocker_dirty >> layer & 1u))
                continue;
            gpu::RenderPassDesc desc{};
            desc.depth = {shadow_.blocker,
                          gpu::LoadOp::clear,
                          gpu::StoreOp::store,
                          gpu::LoadOp::dont_care,
                          gpu::StoreOp::dont_care,
                          1.0f,
                          0,
                          false,
                          layer};
            gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
            if (!pass) {
                prepass_drawn = false;
                break;
            }
            if (!active) {
                shadow_.blocker_dirty = static_cast<uint8_t>(shadow_.blocker_dirty & ~(1u << layer));
                device_->end_render_pass(pass);
                continue;
            }
            shadow_.blocker_dirty = static_cast<uint8_t>(shadow_.blocker_dirty | (1u << layer));
            const float blocker_side = blocker_side_f;
            device_->set_viewport(pass, {0.0f, 0.0f, blocker_side, blocker_side, 0.0f, 1.0f});
            device_->set_scissor(pass, slot_blocker_sc0[0][c]);
            const BlockerRow row{static_cast<float>(c), {1.0f / blocker_side, 1.0f / blocker_side}, -1.0f};
            device_->push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &row, sizeof row);
            ++uniform_pushes;
            gpu::GraphicsPipeline* bound = nullptr;
            gpu::BufferBinding bound_vertices[3] = {};
            uint32_t bound_vertex_count = 0;
            gpu::BufferBinding bound_indices = {};
            gpu::IndexSize bound_index_size = gpu::IndexSize::u16;
            uint32_t bound_set = UINT32_MAX;
            bool storage = false;
            gpu::Buffer* bound_weights = nullptr;
            uint8_t bound_slot = 0xFFu;
            for (const ShadowView& sv : shadow_views_) {
                if (!(sv.matrix_ok >> c & 1u) || !(slot_blocker_sc_active[sv.slot] >> c & 1u) ||
                    sv.blocker_first == sv.blocker_end)
                    continue;
                shadow_sort_.clear();
                for (uint32_t bi = sv.blocker_first; bi < sv.blocker_end; ++bi) {
                    const ShadowRun& sr = shadow_blocker_runs_[bi];
                    if (culled && !(sr.bits >> (c + 4u) & 1u))
                        continue;
                    const PreparedBatch& entry = prepared.batches[r.calls[sr.k].batch];
                    const MeshMirror& mesh = *entry.mesh;
                    gpu::GraphicsPipeline* const pipe = entry.prepass ? entry.prepass : entry.blocker;
                    const bool reads_tex = entry.shadow_textured && entry.has_samplers;
                    (void)shadow_sort_.push_back(
                        {sr.k, sr.run, reads_tex ? entry.samplers : 0u, reads_tex, pipe, mesh.vertices, mesh.indices});
                }
                if (shadow_sort_.empty())
                    continue;
                if (atlas && sv.slot != bound_slot) {
                    device_->set_viewport(pass, slot_vp[sv.slot]);
                    device_->set_scissor(pass, slot_blocker_sc0[sv.slot][c]);
                    bound_slot = sv.slot;
                }
                std::sort(shadow_sort_.begin(), shadow_sort_.end(), shadow_sort_less);
                device_->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, sv.matrix[c], sizeof sv.matrix[c]);
                ++uniform_pushes;
                for (const ShadowSortItem& item : shadow_sort_) {
                    const uint32_t k = item.k, run = item.run;
                    const RecordCall& call = r.calls[k];
                    const PreparedBatch& entry = prepared.batches[call.batch];
                    const MeshMirror& mesh = *entry.mesh;
                    gpu::GraphicsPipeline* const pipe = entry.prepass ? entry.prepass : entry.blocker;
                    const bool is_prepass = pipe == entry.prepass;
                    if (pipe != bound) {
                        device_->bind_pipeline(pass, pipe);
                        bound = pipe;
                        ++pipeline_binds;
                    }
                    if (!storage) {
                        gpu::Buffer* const buffers[3] = {r.data, r.skins, refs.data};
                        device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? 3 : 1);
                        device_->bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, &r.data, 1);
                        storage_binds += 2;
                        storage = true;
                    }
                    if (mesh.weights && mesh.weights != bound_weights && skins) {
                        device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 3, &mesh.weights, 1);
                        bound_weights = mesh.weights;
                        ++storage_binds;
                    }
                    gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
                    uint32_t vertex_count = 2;
                    if (mesh.layout.vertex_blend) {
                        bindings[1] = previous_vertices(mesh);
                        vertex_count = 3;
                    }
                    bool differs = vertex_count != bound_vertex_count;
                    for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                        differs = !same(bindings[i], bound_vertices[i]);
                    if (differs) {
                        device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                        ++buffer_binds;
                        std::memcpy(bound_vertices, bindings, sizeof bindings);
                        bound_vertex_count = vertex_count;
                    }
                    const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
                    if (mesh.indices && (!same(indices, bound_indices) || mesh.index_size != bound_index_size)) {
                        device_->bind_index_buffer(pass, indices, mesh.index_size);
                        ++buffer_binds;
                        bound_indices = indices;
                        bound_index_size = mesh.index_size;
                    }
                    const bool reads_tex = item.reads_tex;
                    if (!is_prepass || reads_tex) {
                        const uint32_t set_index =
                            (reads_tex ? entry.samplers : 0x7FFFFFFEu) | (is_prepass ? 0x80000000u : 0u);
                        if (set_index != bound_set) {
                            gpu::TextureSamplerBinding textures[SL_DRAW_MAX_TEXTURES + 1];
                            uint32_t t = 0;
                            if (reads_tex) {
                                const SamplerSet& set = prepared.sampler_sets[entry.samplers];
                                for (; t < set.count; ++t)
                                    textures[t] = {set.textures[t]
                                                       ? device_texture(*set.textures[t], (set.replaced >> t & 1u) != 0,
                                                                        (set.levels >> t & 1u) != 0)
                                                       : white_,
                                                   set.samplers[t]};
                            }
                            if (is_prepass) {
                                device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures, t);
                            } else {
                                for (; t < SL_DRAW_MAX_TEXTURES; ++t)
                                    textures[t] = {white_, white_sampler_};
                                textures[SL_DRAW_MAX_TEXTURES] = {shadow_.maps, shadow_.sampler};
                                device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures,
                                                       SL_DRAW_MAX_TEXTURES + 1);
                            }
                            ++texture_binds;
                            bound_set = set_index;
                        }
                    }
                    (void)draw_run(pass, k, run, c + 4u, mesh);
                }
            }
            device_->end_render_pass(pass);
        }
        if (prepass_drawn)
            shadow_.blocker_ready = true;
    }
    {
        gpu::DebugGroup p1_group(*device_, cmd, "shadow_pass1");
        for (uint32_t c = 0; c < max_cascade_count; ++c) {
            const bool active = (caster_cascades >> c & 1u) != 0;
            if (!active && !(shadow_.maps_dirty >> c & 1u))
                continue;
            gpu::RenderPassDesc desc{};
            desc.depth = {shadow_.maps,
                          gpu::LoadOp::clear,
                          gpu::StoreOp::store,
                          gpu::LoadOp::dont_care,
                          gpu::StoreOp::dont_care,
                          1.0f,
                          0,
                          false,
                          c};
            gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
            if (!pass) {
                shadow_.fitted = UINT32_MAX; // unshadowed rather than read what no pass drew
                shadow_.fitted_count = 0;
                std::fill(shadow_.view_slot.begin(), shadow_.view_slot.end(), uint8_t{0xFFu});
                return;
            }
            if (!active) {
                shadow_.maps_dirty = static_cast<uint8_t>(shadow_.maps_dirty & ~(1u << c));
                device_->end_render_pass(pass);
                continue;
            }
            shadow_.maps_dirty = static_cast<uint8_t>(shadow_.maps_dirty | (1u << c));
            const bool cascade_prepassed = prepass_drawn && (blocker_pass_cascades >> c & 1u) != 0;
            const auto push_caster_row = [&](uint8_t slot) {
                const Cascade& cas = shadow_.view_fits[slot].cascades[c];
                const double depth_range = std::max(cas.depth[1] - cas.depth[0], 1e-6);
                // Tight margin (0.25 texel) against Pass 0's exact unbiased prelit occluder depth so recessed doors
                // and indoor props behind a prelit wall/lintel never punch through or flicker across texels as they
                // slide, while sunlit casters standing on a floor keep clean base contact.
                const float world_margin =
                    cascade_prepassed ? static_cast<float>(0.25 * cas.texel / depth_range) : -1.0f;
                const BlockerRow caster_row{
                    static_cast<float>(c + max_cascade_count), {1.0f / side, 1.0f / side}, world_margin};
                device_->push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &caster_row, sizeof caster_row);
                ++uniform_pushes;
            };
            if (!atlas) {
                device_->set_viewport(pass, {0.0f, 0.0f, side, side, 0.0f, 1.0f});
                push_caster_row(0);
            }
            gpu::GraphicsPipeline* bound = nullptr;
            gpu::BufferBinding bound_vertices[3] = {};
            uint32_t bound_vertex_count = 0;
            gpu::BufferBinding bound_indices = {};
            gpu::IndexSize bound_index_size = gpu::IndexSize::u16;
            uint32_t bound_set = UINT32_MAX;
            bool bound_world_tex = false;
            bool storage = false;
            gpu::Buffer* bound_weights = nullptr;
            uint8_t bound_slot = 0xFFu;
            for (const ShadowView& sv : shadow_views_) {
                if (!(sv.matrix_ok >> c & 1u) || sv.caster_first == sv.caster_end)
                    continue;
                shadow_sort_.clear();
                for (uint32_t ci = sv.caster_first; ci < sv.caster_end; ++ci) {
                    const ShadowRun& sr = shadow_caster_runs_[ci];
                    if (culled && !(sr.bits >> c & 1u))
                        continue;
                    const PreparedBatch& entry = prepared.batches[r.calls[sr.k].batch];
                    const bool reads_tex = entry.shadow_textured && entry.has_samplers;
                    (void)shadow_sort_.push_back({sr.k, sr.run, reads_tex ? entry.samplers : 0u, reads_tex,
                                                  entry.caster, entry.mesh->vertices, entry.mesh->indices});
                }
                if (shadow_sort_.empty())
                    continue;
                if (atlas && sv.slot != bound_slot) {
                    device_->set_viewport(pass, slot_vp[sv.slot]);
                    device_->set_scissor(pass, slot_sc[sv.slot]);
                    push_caster_row(sv.slot);
                    bound_slot = sv.slot;
                }
                std::sort(shadow_sort_.begin(), shadow_sort_.end(), shadow_sort_less);
                device_->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, sv.matrix[c], sizeof sv.matrix[c]);
                ++uniform_pushes;
                for (const ShadowSortItem& item : shadow_sort_) {
                    const uint32_t k = item.k, run = item.run;
                    const RecordCall& call = r.calls[k];
                    const PreparedBatch& entry = prepared.batches[call.batch];
                    const MeshMirror& mesh = *entry.mesh;
                    if (entry.caster != bound) {
                        device_->bind_pipeline(pass, entry.caster);
                        bound = entry.caster;
                        ++pipeline_binds;
                    }
                    if (!storage) {
                        gpu::Buffer* const buffers[3] = {r.data, r.skins, refs.data};
                        device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? 3 : 1);
                        device_->bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, &r.data, 1);
                        storage_binds += 2;
                        storage = true;
                    }
                    // A weighted mesh's weights, after the skin buffers: a caster has no motion.
                    if (mesh.weights && mesh.weights != bound_weights && skins) {
                        device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 3, &mesh.weights, 1);
                        bound_weights = mesh.weights;
                        ++storage_binds;
                    }
                    gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
                    uint32_t vertex_count = 2;
                    if (mesh.layout.vertex_blend) {
                        bindings[1] = previous_vertices(mesh);
                        vertex_count = 3;
                    }
                    bool differs = vertex_count != bound_vertex_count;
                    for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                        differs = !same(bindings[i], bound_vertices[i]);
                    if (differs) {
                        device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                        ++buffer_binds;
                        std::memcpy(bound_vertices, bindings, sizeof bindings);
                        bound_vertex_count = vertex_count;
                    }
                    const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
                    if (mesh.indices && (!same(indices, bound_indices) || mesh.index_size != bound_index_size)) {
                        device_->bind_index_buffer(pass, indices, mesh.index_size);
                        ++buffer_binds;
                        bound_indices = indices;
                        bound_index_size = mesh.index_size;
                    }
                    // Its textures, which its alpha test may read; world casters also read shadow_.blocker at slot 8.
                    // Opaque casters never read slots 0..7, so all opaque world casters share one slot-8 bind per
                    // cascade and opaque character casters skip sampler binding completely.
                    const bool world_caster = !entry.sky_casts;
                    const bool reads_tex = item.reads_tex;
                    const uint32_t set_index = reads_tex ? entry.samplers : UINT32_MAX - 1;
                    if (world_caster) {
                        if (set_index != bound_set || !bound_world_tex) {
                            gpu::TextureSamplerBinding textures[SL_DRAW_MAX_TEXTURES + 1];
                            uint32_t t = 0;
                            if (reads_tex) {
                                const SamplerSet& set = prepared.sampler_sets[entry.samplers];
                                for (; t < set.count; ++t)
                                    textures[t] = {set.textures[t]
                                                       ? device_texture(*set.textures[t], (set.replaced >> t & 1u) != 0,
                                                                        (set.levels >> t & 1u) != 0)
                                                       : white_,
                                                   set.samplers[t]};
                            }
                            for (; t < SL_DRAW_MAX_TEXTURES; ++t)
                                textures[t] = {white_, white_sampler_};
                            textures[SL_DRAW_MAX_TEXTURES] = {shadow_.blocker ? shadow_.blocker : white_,
                                                              shadow_.sampler};
                            device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures,
                                                   SL_DRAW_MAX_TEXTURES + 1);
                            ++texture_binds;
                            bound_set = set_index;
                            bound_world_tex = true;
                        }
                    } else if (reads_tex && (entry.samplers != bound_set || bound_world_tex)) {
                        const SamplerSet& set = prepared.sampler_sets[entry.samplers];
                        gpu::TextureSamplerBinding textures[SL_DRAW_MAX_TEXTURES];
                        for (uint32_t t = 0; t < set.count; ++t)
                            textures[t] = {set.textures[t]
                                               ? device_texture(*set.textures[t], (set.replaced >> t & 1u) != 0,
                                                                (set.levels >> t & 1u) != 0)
                                               : white_,
                                           set.samplers[t]};
                        device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures, set.count);
                        ++texture_binds;
                        bound_set = entry.samplers;
                        bound_world_tex = false;
                    }
                    casters += draw_run(pass, k, run, c, mesh);
                }
            }
            device_->end_render_pass(pass);
        }
    }
    shadow_.maps_ready = true;
    // The blocker map (shadows.hpp, blocker_scale): a pass a cascade, in which each view of the world's prelit
    // occluders is drawn once more by the cascade's matrix into its layer, both faces, at a blocker_scale-th of its
    // side, each fragment kept only beyond the nearest caster, which the cascade's map holds. Receivers read their
    // cascade's layer where it was drawn.
    uint64_t blockers = 0;
    bool blocker_cleared = has_blockers && shadow_.blocker != nullptr && max_cascade_count > 0;
    if (has_blockers && shadow_.blocker) {
        gpu::DebugGroup p2_group(*device_, cmd, "shadow_pass2");
        for (uint32_t c = 0; c < max_cascade_count; ++c) {
            const bool active = (blocker_pass_cascades >> c & 1u) != 0;
            if (!active && !(shadow_.blocker_dirty >> c & 1u)) {
                blockers += 1;
                continue;
            }
            gpu::RenderPassDesc desc{};
            desc.depth = {shadow_.blocker,
                          gpu::LoadOp::clear,
                          gpu::StoreOp::store,
                          gpu::LoadOp::dont_care,
                          gpu::StoreOp::dont_care,
                          1.0f,
                          0,
                          false,
                          c};
            gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
            if (pass) {
                if (!active) {
                    shadow_.blocker_dirty = static_cast<uint8_t>(shadow_.blocker_dirty & ~(1u << c));
                    blockers += 1;
                    device_->end_render_pass(pass);
                    continue;
                }
                shadow_.blocker_dirty = static_cast<uint8_t>(shadow_.blocker_dirty | (1u << c));
                const float blocker_side = blocker_side_f;
                device_->set_viewport(pass, {0.0f, 0.0f, blocker_side, blocker_side, 0.0f, 1.0f});
                device_->set_scissor(pass, slot_blocker_sc2[0][c]);
                const BlockerRow row{static_cast<float>(c), {1.0f / blocker_side, 1.0f / blocker_side}, 0.0f};
                device_->push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &row, sizeof row);
                ++uniform_pushes;
                gpu::GraphicsPipeline* bound = nullptr;
                gpu::BufferBinding bound_vertices[3] = {};
                uint32_t bound_vertex_count = 0;
                gpu::BufferBinding bound_indices = {};
                gpu::IndexSize bound_index_size = gpu::IndexSize::u16;
                // The set last bound with the maps after it: UINT32_MAX - 1 for none, white to the maps' slot.
                uint32_t bound_set = UINT32_MAX;
                bool storage = false;
                gpu::Buffer* bound_weights = nullptr;
                uint8_t bound_slot = 0xFFu;
                for (const ShadowView& sv : shadow_views_) {
                    if (!(sv.matrix_ok >> c & 1u) || !(slot_blocker_sc_active[sv.slot] >> c & 1u) ||
                        sv.blocker_first == sv.blocker_end)
                        continue;
                    shadow_sort_.clear();
                    for (uint32_t bi = sv.blocker_first; bi < sv.blocker_end; ++bi) {
                        const ShadowRun& sr = shadow_blocker_runs_[bi];
                        // Counted as wanted, drawn or culled: receivers read the layers as before (info[3]).
                        blockers += sr.run;
                        if (culled && !(sr.bits >> (c + 4u) & 1u))
                            continue;
                        const PreparedBatch& entry = prepared.batches[r.calls[sr.k].batch];
                        const MeshMirror& mesh = *entry.mesh;
                        const bool reads_tex = entry.shadow_textured && entry.has_samplers;
                        (void)shadow_sort_.push_back({sr.k, sr.run, reads_tex ? entry.samplers : 0u, reads_tex,
                                                      entry.blocker, mesh.vertices, mesh.indices});
                    }
                    if (shadow_sort_.empty())
                        continue;
                    if (atlas && sv.slot != bound_slot) {
                        device_->set_viewport(pass, slot_vp[sv.slot]);
                        device_->set_scissor(pass, slot_blocker_sc2[sv.slot][c]);
                        bound_slot = sv.slot;
                    }
                    std::sort(shadow_sort_.begin(), shadow_sort_.end(), shadow_sort_less);
                    device_->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, sv.matrix[c], sizeof sv.matrix[c]);
                    ++uniform_pushes;
                    for (const ShadowSortItem& item : shadow_sort_) {
                        const uint32_t k = item.k, run = item.run;
                        const RecordCall& call = r.calls[k];
                        const PreparedBatch& entry = prepared.batches[call.batch];
                        const MeshMirror& mesh = *entry.mesh;
                        if (entry.blocker != bound) {
                            device_->bind_pipeline(pass, entry.blocker);
                            bound = entry.blocker;
                            ++pipeline_binds;
                        }
                        if (!storage) {
                            gpu::Buffer* const buffers[3] = {r.data, r.skins, refs.data};
                            device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? 3 : 1);
                            device_->bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, &r.data, 1);
                            storage_binds += 2;
                            storage = true;
                        }
                        if (mesh.weights && mesh.weights != bound_weights && skins) {
                            device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 3, &mesh.weights, 1);
                            bound_weights = mesh.weights;
                            ++storage_binds;
                        }
                        gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
                        uint32_t vertex_count = 2;
                        if (mesh.layout.vertex_blend) {
                            bindings[1] = previous_vertices(mesh);
                            vertex_count = 3;
                        }
                        bool differs = vertex_count != bound_vertex_count;
                        for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                            differs = !same(bindings[i], bound_vertices[i]);
                        if (differs) {
                            device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                            ++buffer_binds;
                            std::memcpy(bound_vertices, bindings, sizeof bindings);
                            bound_vertex_count = vertex_count;
                        }
                        const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
                        if (mesh.indices && (!same(indices, bound_indices) || mesh.index_size != bound_index_size)) {
                            device_->bind_index_buffer(pass, indices, mesh.index_size);
                            ++buffer_binds;
                            bound_indices = indices;
                            bound_index_size = mesh.index_size;
                        }
                        // Its textures, which its alpha test may read, white to the maps' slot, and the maps.
                        const bool reads_tex = item.reads_tex;
                        const uint32_t set_index = reads_tex ? entry.samplers : UINT32_MAX - 1;
                        if (set_index != bound_set) {
                            gpu::TextureSamplerBinding textures[SL_DRAW_MAX_TEXTURES + 1];
                            uint32_t t = 0;
                            if (reads_tex) {
                                const SamplerSet& set = prepared.sampler_sets[entry.samplers];
                                for (; t < set.count; ++t)
                                    textures[t] = {set.textures[t]
                                                       ? device_texture(*set.textures[t], (set.replaced >> t & 1u) != 0,
                                                                        (set.levels >> t & 1u) != 0)
                                                       : white_,
                                                   set.samplers[t]};
                            }
                            for (; t < SL_DRAW_MAX_TEXTURES; ++t)
                                textures[t] = {white_, white_sampler_};
                            textures[SL_DRAW_MAX_TEXTURES] = {shadow_.maps, shadow_.sampler};
                            device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures,
                                                   SL_DRAW_MAX_TEXTURES + 1);
                            ++texture_binds;
                            bound_set = set_index;
                        }
                        (void)draw_run(pass, k, run, c + 4u, mesh);
                    }
                }
                device_->end_render_pass(pass);
            } else {
                blockers = 0; // unread rather than read a layer no pass drew
                blocker_cleared = false;
                break;
            }
        }
    }
    if (blocker_cleared)
        shadow_.blocker_ready = true;
    // Receivers read the post-caster blocker map (layers 0..count-1) where occluders were drawn, and Pass 0's prelit
    // roof depth (layers count..2*count-1) where the pre-pass ran.
    for (uint32_t slot = 0; slot < n_tiles; ++slot) {
        if (!slot_fitted[slot])
            continue;
        shadow_.view_uniforms[slot].info[2] = prepass_drawn ? 1.0f : 0.0f;
        shadow_.view_uniforms[slot].info[3] = blockers != 0 ? 1.0f : 0.0f;
    }
    shadow_casters_.fetch_add(casters, std::memory_order_relaxed);
    shadow_casters_unmade_.fetch_add(unmade, std::memory_order_relaxed);
    draw_calls_.fetch_add(draw_calls, std::memory_order_relaxed);
    pipeline_binds_.fetch_add(pipeline_binds, std::memory_order_relaxed);
    buffer_binds_.fetch_add(buffer_binds, std::memory_order_relaxed);
    texture_binds_.fetch_add(texture_binds, std::memory_order_relaxed);
    storage_binds_.fetch_add(storage_binds, std::memory_order_relaxed);
    uniform_pushes_.fetch_add(uniform_pushes, std::memory_order_relaxed);
}
void GpuSink::draw_reflection(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current,
                              uint32_t views, const PreparedDraws& prepared, const Mapping& map, bool recorded,
                              bool presented) {
    gpu::DebugGroup group(*device_, cmd, "reflect_planar_mirror");
    // The plane, chosen from the first view of the world's camera among those this present placed in a view with
    // that camera's eye (Mirror::eye): a view of another world places its planes in its own.
    mirror_.drawn = false;
    const uint32_t fv = first_world_view(frame.views, views);
    KeyReach reach{};
    if (fv != UINT32_MAX) {
        size_t seen = 0;
        for (const PlacedReflector& p : mirror_.placed)
            if (p.view < views && same_eye(frame.views[p.view], mirror_.eye))
                mirror_.placed[seen++] = p;
        (void)mirror_.placed.resize(seen);
    }
    // The fade's time is a present's alone: a frame drawn and not shown moves no plane's weight.
    const double seconds = presented ? std::exchange(mirror_.seconds, 0.0) : 0.0;
    if (fv == UINT32_MAX || !key_reach(frame.views[fv], reach) ||
        !mirror_.chooser.choose(mirror_.placed.data(), mirror_.placed.size(), reach.camera,
                                world_clip(frame.views[fv], map), seconds, mirror_.plane)) {
        if (presented)
            reflect_planeless_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (presented)
        reflect_presents_.fetch_add(1, std::memory_order_relaxed);
    if (!recorded || !mirror_targets())
        return; // the main pass draws nothing either, or blends no mirror

    // One pass, cleared to the first view of the world's clear color and the far depth; in it, each view of the
    // world's batches drawn in the mirror by the main pass's records, tables and indirect arguments, its matrix and
    // depth range pushed for each view, at half its viewport.
    const sl_vec4& clear = frame.views[fv].clear_color;
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = mirror_.color;
    desc.color[0].load = gpu::LoadOp::clear;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color[0].clear = {clear.x, clear.y, clear.z, clear.w};
    desc.color_count = 1;
    desc.depth = {mirror_.depth,
                  gpu::LoadOp::clear,
                  gpu::StoreOp::dont_care,
                  gpu::LoadOp::dont_care,
                  gpu::StoreOp::dont_care,
                  1.0f,
                  0,
                  false,
                  0};
    gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
    if (!pass)
        return; // drawn without the mirror rather than read what no pass drew
    const Records& r = records_;
    const SkinRefs& refs = skin_refs_[current.slot];
    const bool skins = r.skins_ready && refs.count != 0;
    const gpu::BufferBinding table{r.data, r.table};
    const auto same = [](const gpu::BufferBinding& a, const gpu::BufferBinding& b) {
        return a.buffer == b.buffer && a.offset == b.offset;
    };
    const auto half = [](float x) { return x * 0.5f; };
    uint64_t batches = 0, unmade = 0, draw_calls = 0, pipeline_binds = 0, buffer_binds = 0, texture_binds = 0,
             storage_binds = 0, uniform_pushes = 0;
    gpu::GraphicsPipeline* bound = nullptr;
    gpu::BufferBinding bound_vertices[3] = {};
    uint32_t bound_vertex_count = 0;
    gpu::BufferBinding bound_indices = {};
    gpu::IndexSize bound_index_size = gpu::IndexSize::u16;
    uint32_t bound_set = UINT32_MAX;
    bool storage = false;
    gpu::Buffer* bound_weights = nullptr;
    for (uint32_t w = 0; w < views; ++w) {
        const sl_view_desc& view = frame.views[w];
        const ViewRecords& records = r.views[w];
        if (view.target != SL_TARGET_MAIN || !drawable(view) || !lights_view(view) || !records.written ||
            records.first == records.end || !same_eye(view, mirror_.eye))
            continue;
        float rows[5][4];
        float (&matrix)[4][4] = *reinterpret_cast<float (*)[4][4]>(rows);
        // Lift only the oblique clip plane slightly above the chosen mirror plane so geometry coplanar with the mirror
        // itself is clipped without z-fighting while upper floors, bridges, roofs, and overhangs above it still render
        // and block reflections behind them.
        // Cap the oblique clip bias tightly so expansive lakes never clip the waterline of distant hills and expose a
        // bright horizontal horizon gap while still preventing coplanar mirror z-fighting.
        const double clip_bias = std::clamp(1e-5 * std::max(mirror_.plane.largest, 1.0), 1e-4, 0.015);
        if (!mirror_matrix(mirror_.plane, world_clip(view, map), matrix, clip_bias))
            continue;
        const gpu::Viewport& vp = records.area.viewport;
        rows[4][0] = vp.min_depth;
        rows[4][1] = vp.max_depth - vp.min_depth;
        rows[4][2] = rows[4][3] = 0.0f;
        device_->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, rows, sizeof rows);
        ++uniform_pushes;
        const gpu::Rect& sc = records.area.scissor;
        device_->set_viewport(pass, {half(vp.x), half(vp.y), half(vp.width), half(vp.height), 0.0f, 1.0f});
        const int32_t x0 = sc.x / 2, y0 = sc.y / 2;
        device_->set_scissor(pass, {x0, y0, (sc.x + sc.width + 1) / 2 - x0, (sc.y + sc.height + 1) / 2 - y0});
        // Conservative mirror-plane cull using each instance's world AABB: any batch whose instances lie completely
        // behind the mirror plane is 100% clipped by the oblique near plane and can be skipped on the CPU.
        const bool mirror_culled = r.bounded && r.bounds.size() == r.entries.size();
        const float pnx = static_cast<float>(mirror_.plane.normal[0]);
        const float pny = static_cast<float>(mirror_.plane.normal[1]);
        const float pnz = static_cast<float>(mirror_.plane.normal[2]);
        const float p_min = static_cast<float>(-mirror_.plane.d + clip_bias);
        const auto mirror_reaches = [&](uint32_t k, uint32_t run, const MeshMirror& mesh) {
            if (!mirror_culled || mesh.layout.primitive == SL_PRIMITIVE_PARTICLES)
                return true;
            for (uint32_t m = k; m < k + run; ++m) {
                const RecordCall& rc = r.calls[m];
                for (uint32_t e = rc.first, end = e + rc.instances; e < end; ++e) {
                    const CullBox& b = r.bounds[e];
                    if (!b.bounded)
                        return true;
                    const float max_d = (pnx >= 0.0f ? b.hi[0] : b.lo[0]) * pnx +
                                        (pny >= 0.0f ? b.hi[1] : b.lo[1]) * pny +
                                        (pnz >= 0.0f ? b.hi[2] : b.lo[2]) * pnz;
                    if (max_d >= p_min)
                        return true;
                }
            }
            return false;
        };
        for (uint32_t k = records.first; k < records.end; ++k) {
            const RecordCall& call = r.calls[k];
            const PreparedBatch& entry = prepared.batches[call.batch];
            const uint32_t run = std::max(call.run, 1u);
            if (call.pass != 0 || !entry.mirrors || !entry.mirrored) {
                if (call.pass == 0 && entry.mirrors)
                    unmade += run;
                k += run - 1;
                continue;
            }
            const MeshMirror& mesh = *entry.mesh;
            if (!mirror_reaches(k, run, mesh)) {
                k += run - 1;
                continue;
            }
            if (entry.mirrored != bound) {
                device_->bind_pipeline(pass, entry.mirrored);
                bound = entry.mirrored;
                ++pipeline_binds;
            }
            if (!storage) {
                gpu::Buffer* const buffers[3] = {r.data, r.skins, refs.data};
                device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? 3 : 1);
                device_->bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, &r.data, 1);
                storage_binds += 2;
                storage = true;
            }
            // A weighted mesh's weights, after the skin buffers: the mirror has no motion.
            if (mesh.weights && mesh.weights != bound_weights && skins) {
                device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 3, &mesh.weights, 1);
                bound_weights = mesh.weights;
                ++storage_binds;
            }
            gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
            uint32_t vertex_count = 2;
            if (mesh.layout.vertex_blend) {
                bindings[1] = previous_vertices(mesh);
                vertex_count = 3;
            } else if (entry.mirror_normals) {
                bindings[1] = {mesh.normals, mesh.normals_offset};
                vertex_count = 3;
            }
            bool differs = vertex_count != bound_vertex_count;
            for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                differs = !same(bindings[i], bound_vertices[i]);
            if (differs) {
                device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                ++buffer_binds;
                std::memcpy(bound_vertices, bindings, sizeof bindings);
                bound_vertex_count = vertex_count;
            }
            const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
            if (mesh.indices && (!same(indices, bound_indices) || mesh.index_size != bound_index_size)) {
                device_->bind_index_buffer(pass, indices, mesh.index_size);
                ++buffer_binds;
                bound_indices = indices;
                bound_index_size = mesh.index_size;
            }
            if (entry.has_samplers && entry.samplers != bound_set) {
                const SamplerSet& set = prepared.sampler_sets[entry.samplers];
                gpu::TextureSamplerBinding textures[SL_DRAW_MAX_TEXTURES];
                for (uint32_t t = 0; t < set.count; ++t)
                    textures[t] = {set.textures[t] ? device_texture(*set.textures[t], (set.replaced >> t & 1u) != 0,
                                                                    (set.levels >> t & 1u) != 0)
                                                   : white_,
                                   set.samplers[t]};
                device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures, set.count);
                ++texture_binds;
                bound_set = entry.samplers;
            }
            if (run > 1) {
                if (mesh.indices)
                    device_->draw_indexed_indirect(pass, r.data, r.command_offset + call.command, run);
                else
                    device_->draw_indirect(pass, r.data, r.command_offset + call.command, run);
                k += run - 1;
            } else if (mesh.indices) {
                device_->draw_indexed(pass, entry.elements, call.instances, entry.first + mesh.first_index,
                                      static_cast<int32_t>(mesh.base_vertex), call.first);
            } else {
                device_->draw(pass, entry.elements, call.instances, entry.first + mesh.base_vertex, call.first);
            }
            batches += run;
            ++draw_calls;
        }
    }
    device_->end_render_pass(pass);
    // Its levels, which rough surfaces read: where the device cannot make them, the first stands in for them.
    if (mirror_.levels > 1 && !device_->generate_mipmaps(cmd, mirror_.color))
        mirror_.levels = 1;
    mirror_.drawn = true;
    reflect_batches_.fetch_add(batches, std::memory_order_relaxed);
    reflect_unmade_.fetch_add(unmade, std::memory_order_relaxed);
    draw_calls_.fetch_add(draw_calls, std::memory_order_relaxed);
    pipeline_binds_.fetch_add(pipeline_binds, std::memory_order_relaxed);
    buffer_binds_.fetch_add(buffer_binds, std::memory_order_relaxed);
    texture_binds_.fetch_add(texture_binds, std::memory_order_relaxed);
    storage_binds_.fetch_add(storage_binds, std::memory_order_relaxed);
    uniform_pushes_.fetch_add(uniform_pushes, std::memory_order_relaxed);
}

void GpuSink::release_probe() {
    device_->release(probe_.color);
    device_->release(probe_.depth);
    probe_.color = probe_.depth = nullptr;
    probe_.format = gpu::Format::invalid;
    probe_.ready = false;
    probe_.just_started = false;
    probe_.next_face = 0;
}

bool GpuSink::probe_targets() {
    if (!reflect_sampler())
        return false;
    if (probe_.color && probe_.depth && probe_.format == color_format_)
        return true;
    release_probe();
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = color_format_;
    desc.usage = gpu::texture_color_target | gpu::texture_sampler;
    desc.width = surround_side;
    desc.height = surround_side;
    desc.depth_or_layers = 1;
    desc.mip_levels = 1;
    desc.debug_name = "probe color";
    probe_.color = device_->create_texture(desc);
    desc.format = depth_format_;
    desc.usage = gpu::texture_depth_target | (depth_sampled_ ? gpu::texture_sampler : 0u);
    desc.debug_name = "probe depth";
    probe_.depth = device_->create_texture(desc);
    if (!probe_.color || !probe_.depth) {
        release_probe();
        if (!probe_.logged)
            SL_WARN("render", "the GPU sink could not make the environment probe's targets");
        probe_.logged = true;
        return false;
    }
    probe_.format = color_format_;
    return true;
}

void GpuSink::draw_probe(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current, uint32_t views,
                         const PreparedDraws& prepared, const Mapping& map, bool recorded) {
    probe_.last_cut = false;
    if (!recorded || !mirror_.eyed || !effects_chain_)
        return;
    const uint32_t fv = first_world_view(frame.views, views);
    KeyReach reach{};
    float near_plane = 0.0f, far_plane = 0.0f;
    if (fv == UINT32_MAX || !key_reach(frame.views[fv], reach) ||
        !depth_range(frame.views[fv].camera.projection, &near_plane, &far_plane))
        return;
    if (!probe_targets())
        return;
    gpu::DebugGroup group(*device_, cmd, "reflect_probe");
    if (!effects_chain_->surroundings()) {
        probe_.ready = false;
        probe_.next_face = 0;
        surround_ = {};
    }
    // Full 6-face refresh on first frame, teleport/jump, far-plane change, or live draw-distance change; room
    // transitions and doorway draw count shifts update smoothly incrementally (2 faces/frame) instead of spiking all 6
    // faces in one frame.
    const bool was_ready = probe_.ready;
    bool full_refresh = !probe_.ready || !surround_.kept || probe_.far <= 0.0 ||
                        std::fabs(reach.far - probe_.far) > 0.25 * std::max(reach.far, probe_.far) ||
                        current.draw_distance != probe_.draw_distance || probe_.just_started;
    probe_.just_started = false;
    double move_dist = 0.0;
    if (!full_refresh) {
        const double dx = reach.camera[0] - surround_.center[0];
        const double dy = reach.camera[1] - surround_.center[1];
        const double dz = reach.camera[2] - surround_.center[2];
        move_dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!std::isfinite(move_dist) || move_dist > surround_jump * reach.far)
            full_refresh = true;
    }
    // Refresh all 6 cube faces every frame so the double-buffered surroundings atlas swaps on every present with
    // zero lag during camera rotation or moving/animated scenes.
    probe_.idle_ticks = 0;
    probe_.last_cut = full_refresh;
    const uint32_t first_face = 0u;
    const uint32_t last_face = 5u;
    if (full_refresh || probe_.next_face == 0)
        std::memcpy(probe_.pending_center, reach.camera, sizeof probe_.pending_center);
    const double (&center)[3] = probe_.pending_center;

    const sl_vec4& clear = frame.views[fv].clear_color;
    const Records& r = records_;
    const SkinRefs& refs = skin_refs_[current.slot];
    const bool skins = r.skins_ready && refs.count != 0;
    const gpu::BufferBinding table{r.data, r.table};
    const auto same = [](const gpu::BufferBinding& a, const gpu::BufferBinding& b) {
        return a.buffer == b.buffer && a.offset == b.offset;
    };

    // Conservative 90-degree cube-face frustum cull against each instance's world AABB: eliminates ~5/6 of the scene
    // that lies outside each face's pyramid (+X, -X, +Y, -Y, +Z, -Z).
    const bool probe_culled = r.bounded && r.bounds.size() == r.entries.size();
    const auto face_reaches = [&](uint32_t face, uint32_t k, uint32_t run, const MeshMirror& mesh) {
        if (!probe_culled || mesh.layout.primitive == SL_PRIMITIVE_PARTICLES)
            return true;
        const float cx = static_cast<float>(center[0]), cy = static_cast<float>(center[1]),
                    cz = static_cast<float>(center[2]);
        for (uint32_t m = k; m < k + run; ++m) {
            const RecordCall& rc = r.calls[m];
            for (uint32_t e = rc.first, end = e + rc.instances; e < end; ++e) {
                const CullBox& b = r.bounds[e];
                if (!b.bounded)
                    return true;
                const float x0 = b.lo[0] - cx, x1 = b.hi[0] - cx;
                const float y0 = b.lo[1] - cy, y1 = b.hi[1] - cy;
                const float z0 = b.lo[2] - cz, z1 = b.hi[2] - cz;
                float d_lo, d_hi, u_lo, u_hi, v_lo, v_hi;
                switch (face) {
                case 0u:
                    d_lo = x0;
                    d_hi = x1;
                    u_lo = y0;
                    u_hi = y1;
                    v_lo = z0;
                    v_hi = z1;
                    break;
                case 1u:
                    d_lo = -x1;
                    d_hi = -x0;
                    u_lo = y0;
                    u_hi = y1;
                    v_lo = z0;
                    v_hi = z1;
                    break;
                case 2u:
                    d_lo = y0;
                    d_hi = y1;
                    u_lo = x0;
                    u_hi = x1;
                    v_lo = z0;
                    v_hi = z1;
                    break;
                case 3u:
                    d_lo = -y1;
                    d_hi = -y0;
                    u_lo = x0;
                    u_hi = x1;
                    v_lo = z0;
                    v_hi = z1;
                    break;
                case 4u:
                    d_lo = z0;
                    d_hi = z1;
                    u_lo = x0;
                    u_hi = x1;
                    v_lo = y0;
                    v_hi = y1;
                    break;
                default:
                    d_lo = -z1;
                    d_hi = -z0;
                    u_lo = x0;
                    u_hi = x1;
                    v_lo = y0;
                    v_hi = y1;
                    break;
                }
                if (d_hi >= near_plane && d_lo <= far_plane && u_lo <= d_hi && u_hi >= -d_hi && v_lo <= d_hi &&
                    v_hi >= -d_hi)
                    return true;
            }
        }
        return false;
    };

    const bool render_sky_probe = reflections_ == SL_REFLECTIONS_RAYS || reflections_ == SL_REFLECTIONS_SCREEN;
    const auto draw_probe_face = [&](uint32_t face, bool sky_only) -> bool {
        gpu::RenderPassDesc desc{};
        desc.color[0].texture = probe_.color;
        desc.color[0].load = gpu::LoadOp::clear;
        desc.color[0].store = gpu::StoreOp::store;
        desc.color[0].clear = {clear.x, clear.y, clear.z, clear.w};
        desc.color_count = 1;
        desc.depth = {probe_.depth,
                      gpu::LoadOp::clear,
                      gpu::StoreOp::store,
                      gpu::LoadOp::dont_care,
                      gpu::StoreOp::dont_care,
                      1.0f,
                      0,
                      false,
                      0};
        gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
        if (!pass)
            return false;
        device_->set_viewport(
            pass, {0.0f, 0.0f, static_cast<float>(surround_side), static_cast<float>(surround_side), 0.0f, 1.0f});
        device_->set_scissor(pass, {0, 0, static_cast<int32_t>(surround_side), static_cast<int32_t>(surround_side)});
        gpu::GraphicsPipeline* bound = nullptr;
        gpu::BufferBinding bound_vertices[3] = {};
        uint32_t bound_vertex_count = 0;
        gpu::BufferBinding bound_indices = {};
        gpu::IndexSize bound_index_size = gpu::IndexSize::u16;
        uint32_t bound_set = UINT32_MAX;
        bool storage = false;
        gpu::Buffer* bound_weights = nullptr;
        for (uint32_t w = 0; w < views; ++w) {
            const sl_view_desc& view = frame.views[w];
            const ViewRecords& records = r.views[w];
            if (view.target != SL_TARGET_MAIN || !drawable(view) || !lights_view(view) || !records.written ||
                records.first == records.end || !same_eye(view, mirror_.eye))
                continue;
            float rows[5][4];
            float (&matrix)[4][4] = *reinterpret_cast<float (*)[4][4]>(rows);
            if (!probe_matrix(face, center, near_plane, far_plane, world_clip(view, map), matrix))
                continue;
            rows[4][0] = 0.0f;
            rows[4][1] = 1.0f;
            rows[4][2] = rows[4][3] = 0.0f;
            device_->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, rows, sizeof rows);
            for (uint32_t k = records.first; k < records.end; ++k) {
                const RecordCall& call = r.calls[k];
                const PreparedBatch& entry = prepared.batches[call.batch];
                const uint32_t run = std::max(call.run, 1u);
                if (call.pass != 0 || !entry.probe || !entry.mirrored || (sky_only && !entry.sky)) {
                    k += run - 1;
                    continue;
                }
                const MeshMirror& mesh = *entry.mesh;
                if (!sky_only && !face_reaches(face, k, run, mesh)) {
                    k += run - 1;
                    continue;
                }
                if (entry.mirrored != bound) {
                    device_->bind_pipeline(pass, entry.mirrored);
                    bound = entry.mirrored;
                }
                if (!storage) {
                    gpu::Buffer* const buffers[3] = {r.data, r.skins, refs.data};
                    device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? 3 : 1);
                    device_->bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, &r.data, 1);
                    storage = true;
                }
                if (mesh.weights && mesh.weights != bound_weights && skins) {
                    device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 3, &mesh.weights, 1);
                    bound_weights = mesh.weights;
                }
                gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
                uint32_t vertex_count = 2;
                if (mesh.layout.vertex_blend) {
                    bindings[1] = previous_vertices(mesh);
                    vertex_count = 3;
                } else if (entry.mirror_normals) {
                    bindings[1] = {mesh.normals, mesh.normals_offset};
                    vertex_count = 3;
                }
                bool differs = vertex_count != bound_vertex_count;
                for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                    differs = !same(bindings[i], bound_vertices[i]);
                if (differs) {
                    device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                    std::memcpy(bound_vertices, bindings, sizeof bindings);
                    bound_vertex_count = vertex_count;
                }
                const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
                if (mesh.indices && (!same(indices, bound_indices) || mesh.index_size != bound_index_size)) {
                    device_->bind_index_buffer(pass, indices, mesh.index_size);
                    bound_indices = indices;
                    bound_index_size = mesh.index_size;
                }
                if (entry.has_samplers && entry.samplers != bound_set) {
                    const SamplerSet& set = prepared.sampler_sets[entry.samplers];
                    gpu::TextureSamplerBinding textures[SL_DRAW_MAX_TEXTURES];
                    for (uint32_t t = 0; t < set.count; ++t)
                        textures[t] = {set.textures[t] ? device_texture(*set.textures[t], (set.replaced >> t & 1u) != 0,
                                                                        (set.levels >> t & 1u) != 0)
                                                       : white_,
                                       set.samplers[t]};
                    device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, textures, set.count);
                    bound_set = entry.samplers;
                }
                if (run > 1) {
                    if (mesh.indices)
                        device_->draw_indexed_indirect(pass, r.data, r.command_offset + call.command, run);
                    else
                        device_->draw_indirect(pass, r.data, r.command_offset + call.command, run);
                    k += run - 1;
                } else if (mesh.indices) {
                    device_->draw_indexed(pass, entry.elements, call.instances, entry.first + mesh.first_index,
                                          static_cast<int32_t>(mesh.base_vertex), call.first);
                } else {
                    device_->draw(pass, entry.elements, call.instances, entry.first + mesh.base_vertex, call.first);
                }
            }
        }
        device_->end_render_pass(pass);
        return true;
    };

    for (uint32_t face = first_face; face <= last_face; ++face) {
        const bool finish = face == 5u;
        if (render_sky_probe) {
            if (!draw_probe_face(face, true))
                return;
            (void)effects_chain_->pack_sky_face(cmd, face, probe_.color, far_plane, finish);
        }
        if (!draw_probe_face(face, false))
            return;
        if (!effects_chain_->pack_probe_face(cmd, face, probe_.color, probe_.depth, depth_sampled_, near_plane,
                                             far_plane, finish, full_refresh))
            return;
        if (finish) {
            surround_.kept = true;
            std::memcpy(surround_.center, center, sizeof surround_.center);
            probe_.ready = true;
            probe_.just_started = !was_ready;
            probe_.next_face = 0;
            probe_.far = reach.far;
            probe_.draw_distance = current.draw_distance;
            probe_.draws = frame.draw_count;
        } else {
            probe_.next_face = face + 1;
        }
    }
}

void GpuSink::reflect_block(const sl_view_desc& view, uint32_t v, const Mapping& map, ReflectBlock& out) const {
    const uint8_t slot = shadow_.slot_of(v);
    const bool shadow_view = slot < shadow_.fitted_count;
    if (shadow_level_ == shadow_rays && shadow_view)
        std::memcpy(&out.shadows, &shadow_.view_rays[slot], sizeof out.shadows);
    else
        out.shadows = shadow_level_ && shadow_view ? shadow_.view_uniforms[slot] : shadow_.empty;
    // The projection its draws have: a stretched view's centered ones widened.
    Mat44 projection = view.camera.projection;
    if (view_area(view, map).at.stretched)
        apply_columns(projection, column_place(SL_ANCHOR_CENTER));
    // The mirror and the march are read at half the target's size, rounded up.
    const bool seen = mirror_.eyed && same_eye(view, mirror_.eye);
    const float reflect_strength = reflections_ == SL_REFLECTIONS_RAYS
                                       ? std::min(effects_.tuning.reflection_strength * 1.18f, 2.0f)
                                       : effects_.tuning.reflection_strength;
    reflect_uniforms(seen && mirror_.drawn ? &mirror_.plane : nullptr, seen && surfaces_.marched, view.camera.view,
                     projection, 2 * std::max(1u, (target_width_ + 1) / 2), 2 * std::max(1u, (target_height_ + 1) / 2),
                     reflect_strength, out.reflect);
    // Ray-traced reflections already apply distance-scaled texture cone filtering plus the joint bilateral filter, so
    // scale their mip reach to avoid double-blurring while keeping distant rough reflections silky.
    const float march_mip_scale = reflections_ == SL_REFLECTIONS_RAYS ? 0.65f : 1.0f;
    out.reflect.trace[1] = surfaces_.levels > 1 ? static_cast<float>(surfaces_.levels) * march_mip_scale : 0.0f;
    out.reflect.trace[3] = mirror_.levels > 1 ? static_cast<float>(mirror_.levels) : 0.0f;
}

uint32_t GpuSink::make_claimed() {
    const auto make = [this](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            PipelineSlot& slot = pipelines_[claimed_[i]];
            slot.pipeline.store(create_pipeline(slot.key), std::memory_order_relaxed);
        }
    };
    if (claimed_.size() == 1)
        make(0, 1);
    else
        jobs_.parallel_for(claimed_.size(), 1, make);
    uint32_t made = 0;
    for (uint32_t index : claimed_) {
        made += pipelines_[index].pipeline.load(std::memory_order_relaxed) != nullptr;
        pipelines_[index].used.store(true, std::memory_order_release);
    }
    claimed_.clear();
    made_.fetch_add(made, std::memory_order_relaxed);
    return made;
}

void GpuSink::warm_pipelines() {
    if (list_path_.empty())
        return;
    ByteBuffer tables[2];
    const sl_result result = read_pipeline_list(list_path_.c_str(), list_header, tables);
    if (result != SL_OK) {
        // A missing list is the first start; another is rewritten at shutdown.
        list_stale_ = result != SL_ERROR_NOT_FOUND;
        if (list_stale_)
            SL_INFO("render", "the pipeline list %s is damaged or of another version: it is rebuilt",
                    list_path_.c_str());
        return;
    }
    const uint32_t special_size = list_header.tables[list_specializations].record_size;
    const uint32_t key_size = list_header.tables[list_keys].record_size;
    const ByteBuffer& specials = tables[list_specializations];
    const ByteBuffer& keys = tables[list_keys];
    const auto special_count = static_cast<uint32_t>(specials.size() / special_size);
    const auto key_count = static_cast<uint32_t>(keys.size() / key_size);
    // Each record of table 0 as the sink's table has it, once a key names it: 0 until then, `refused` when it names
    // no specialization a material could make or the sink's table is full.
    constexpr uint16_t refused = 0xFFFF;
    Vector<uint16_t> entries;
    if (!entries.resize(special_count)) {
        list_stale_ = true;
        return;
    }
    // The fragment shader a specialization's key may name: a depth texture's is the one that writes depth, unless
    // the depth comes first (pack_combiner()).
    const auto shader_fits = [](uint8_t shader, const Specialization& special) {
        const bool depth_texture = (special.constants[special_depth_texture] & 3u) != 0;
        return shader == combiner_early_depth || (shader == combiner_writes_depth) == depth_texture;
    };
    // The shadows level a specialization's key may have: a material that lights a channel receives lit at each pixel
    // (own_pipeline()), and one that lights none writes its combiner's value (covers()).
    // The coverage is a cutout's, whose test has an edge (smooths_cutouts()).
    const auto shadows_fit = [](const PipelineKey& key, const Specialization& special) {
        if ((key.shadows & key_soft_particle) != 0 || key.shadows == key_sky_enhance ||
            key.shadows == key_sky_enhance_hd)
            return true;
        if ((key.shadows & key_coverage) && !smooths_cutouts(special))
            return false;
        if ((key.shadows & key_shadow_levels) == 0)
            return true;
        return lights_channels(special) ? (key.combiner & combiner_pixel_lit) != 0
                                        : ((special.constants[special_fog] >> 13) & 3) == SL_COMBINER_WRITE_VALUE;
    };
    uint32_t general = 0, specialized = 0, bad = 0, aged = 0;
    for (uint32_t r = 0; r < key_count; ++r) {
        // Past list_budget(), from a larger table's list or one a run that drew more wrote, the keys left are those the
        // last run drew least or not at all: draws claim them as they need them, and the list keeps those drawn.
        if (slots_claimed_ >= list_budget()) {
            aged = key_count - r;
            break;
        }
        const uint8_t* const record = keys.data() + size_t{r} * key_size;
        const uint16_t named = sl_load_le16(record + key_record_size);
        PipelineKey key;
        if (!decode_key(record, key, named != 0)) {
            ++bad;
            continue;
        }
        if (named == 0) {
            // Only a specialized key has a variant, a shadows level or the coverage.
            if ((key.combiner & combiner_variant_bits) || key.shadows) {
                ++bad;
                continue;
            }
            ++general;
            claim_pipeline(key, false);
            continue;
        }
        // A device without specialized shaders passes them over, and is not missing them.
        if (!special_ready_)
            continue;
        if (!key.combiner || named > special_count) {
            ++bad;
            continue;
        }
        uint16_t& entry = entries[named - 1u];
        if (entry == 0) {
            Specialization special;
            decode_specialization(specials.data() + size_t{named - 1u} * special_size, special);
            entry = valid_specialization(special) ? find_specialization(special) : uint16_t{0};
            if (entry == 0) {
                entry = refused;
                ++bad;
            }
        }
        if (entry == refused || !shader_fits(key.combiner & ~combiner_variant_bits, specializations_[entry - 1u]) ||
            !shadows_fit(key, specializations_[entry - 1u])) {
            ++bad;
            continue;
        }
        key.specialization = entry;
        ++specialized;
        claim_specialized(key, false);
    }
    const uint32_t made = make_claimed();
    warmed_.store(made, std::memory_order_relaxed);
    // The specialized slots claimed, pending, held for the first time the switch is on.
    const auto held = static_cast<uint32_t>(special_claimed_.size());
    for (uint32_t index : special_claimed_) {
        pipelines_[index].listed = true;
        (void)special_listed_.push_back(index); // reserved for every slot
    }
    special_claimed_.clear();
    for (uint32_t s = 0; special_ready_ && !aged && s < special_count; ++s)
        bad += entries[s] == 0; // named by no key
    // Rewritten when it held what the sink did not take as it is: a record refused, a key twice, a claim refused,
    // keys past the budget, or a general pipeline that could not be made.
    list_stale_ = bad != 0 || aged != 0 || made != general || held != specialized;
    if (aged)
        SL_INFO("render",
                "the pipeline list %s names %u pipelines past half the GPU sink's table of %u, which draws make as "
                "they need them: it is rewritten with the pipelines drawn first",
                list_path_.c_str(), aged, pipeline_slots_);
    if (bad)
        SL_WARN("render", "the pipeline list %s holds %u records the GPU sink refuses: it is rewritten",
                list_path_.c_str(), bad);
    SL_INFO("render",
            "the GPU sink made %u pipelines from its list of %u, and holds %u specialized ones for "
            "specialized shaders",
            made, key_count, held);
}

void GpuSink::save_pipelines() {
    if (list_path_.empty() || !list_stale_)
        return;
    (void)write_list(copy_list());
}

sl_result GpuSink::save_pipelines_now() {
    sl_result result = SL_OK;
    if (!list_path_.empty()) {
        // Alone, as a change of the samples: no thread claims, makes or lists a pipeline meanwhile, and a write
        // running finishes first, since copy_list() refills the records it writes.
        const std::lock_guard<ChangeLock> lock(change_lock_);
        list_writer_.wait(list_write_);
        if (list_stale_)
            result = write_list(copy_list());
    }
    if (const sl_result cache = save_cache(); result == SL_OK)
        result = cache;
    return result;
}

void GpuSink::take_pipeline_cache(sl_result read, const PipelineCacheFile& file) {
    if (cache_path_.empty())
        return;
    bool used = false;
    if (!device_->caps().pipeline_cache || !device_->pipeline_cache_id(cache_id_, used)) {
        // A build or backend without one: a file another left is kept as it is.
        cache_path_.truncate(0);
        return;
    }
    if (read == SL_OK && used) {
        cache_hash_ = sl_hash_xxh3(file.data, file.size, 0);
        cache_on_disk_ = true;
        SL_INFO("render", "the pipeline cache %s gave the driver %zu bytes of compiled pipelines", cache_path_.c_str(),
                file.size);
    } else if (read == SL_OK) {
        SL_INFO("render", "the pipeline cache %s is of another GPU or driver: it is written anew", cache_path_.c_str());
    } else if (read != SL_ERROR_NOT_FOUND) {
        SL_INFO("render", "the pipeline cache %s was left out (%s): it is written anew", cache_path_.c_str(),
                sl_result_string(read));
    }
}

sl_result GpuSink::save_cache() {
    if (cache_path_.empty())
        return SL_OK;
    const std::lock_guard<std::mutex> lock(cache_mutex_);
    // A pipeline made after the count is read is in the data copied after it, or in the next save's.
    const uint32_t created = device_->pipelines_created();
    if (cache_on_disk_ && created == cache_saved_.load(std::memory_order_relaxed))
        return SL_OK;
    cache_saved_.store(created, std::memory_order_relaxed);
    ByteBuffer data;
    sl_result result = SL_ERROR_IO;
    if (device_->pipeline_cache_data(data)) {
        const uint64_t hash = sl_hash_xxh3(data.data(), data.size(), 0);
        if (cache_on_disk_ && hash == cache_hash_)
            return SL_OK;
        result = write_pipeline_cache(cache_path_.c_str(), cache_id_, data.data(), data.size());
        if (result == SL_OK) {
            cache_hash_ = hash;
            cache_on_disk_ = true;
            return SL_OK;
        }
    }
    if (!cache_warned_.exchange(true, std::memory_order_relaxed))
        SL_WARN("render",
                "the pipeline cache %s could not be written (%s, %zu bytes): the next start compiles the pipelines "
                "it lacks",
                cache_path_.c_str(), sl_result_string(result), data.size());
    return SL_ERROR_IO;
}

void GpuSink::save_cache_job(void* sink) { (void)static_cast<GpuSink*>(sink)->save_cache(); }

GpuSink::ListCounts GpuSink::copy_list() {
    const uint32_t special_size = list_header.tables[list_specializations].record_size;
    const uint32_t key_size = list_header.tables[list_keys].record_size;
    ListCounts counts;
    std::memset(list_numbers_.data(), 0, list_numbers_.size() * sizeof(uint16_t));
    // The keys a draw of the run claimed, then the others, those the list named that no draw claimed, while the list
    // is within the budget: so a start takes those drawn last first, and keys no run draws leave the list.
    for (const bool drawn : {true, false})
        for (const PipelineSlot& slot : pipelines_) {
            if (!slot.claimed || slot.drawn != drawn || (!drawn && counts.keys >= list_budget()))
                continue;
            // A general pipeline made; a specialized one made, being made or held, not one that failed.
            uint16_t named = 0;
            if (slot.key.specialization) {
                if (slot.failed.load(std::memory_order_relaxed))
                    continue;
                uint16_t& number = list_numbers_[slot.key.specialization - 1u];
                if (!number) {
                    number = static_cast<uint16_t>(++counts.specializations);
                    encode_specialization(specializations_[slot.key.specialization - 1u],
                                          list_specials_.data() + size_t{number - 1u} * special_size);
                }
                named = number;
            } else if (!slot.pipeline.load(std::memory_order_relaxed)) {
                continue;
            }
            uint8_t* const record = list_records_.data() + size_t{counts.keys++} * key_size;
            encode_key(slot.key, record);
            sl_store_le16(record + key_record_size, named);
        }
    list_stale_ = false;
    return counts;
}

sl_result GpuSink::write_list(const ListCounts& counts) {
    const PipelineListRecords tables[2] = {{list_specials_.data(), counts.specializations},
                                           {list_records_.data(), counts.keys}};
    const sl_result result = write_pipeline_list(list_path_.c_str(), list_header, tables);
    if (result == SL_OK)
        lists_written_.fetch_add(1, std::memory_order_relaxed);
    else if (!list_warned_.exchange(true, std::memory_order_relaxed))
        SL_WARN("render",
                "the pipeline list %s could not be written (%s): the next start makes pipelines as they "
                "are needed",
                list_path_.c_str(), sl_result_string(result));
    return result == SL_OK ? SL_OK : SL_ERROR_IO;
}

void GpuSink::write_list_job(void* sink) {
    auto* self = static_cast<GpuSink*>(sink);
    (void)self->write_list(self->list_count_);
}

sl_result GpuSink::write_native_program(const material_ir::Program& program, NativeShaderData* out) const {
    if (native_uses_msl()) {
        material_ir::Msl msl;
        const sl_result r = material_ir::write_msl(program, &msl);
        if (r != SL_OK)
            return r;
        if (!out->bytes.assign(reinterpret_cast<const uint8_t*>(msl.source.data()), msl.source.size()))
            return SL_ERROR_OUT_OF_MEMORY;
        out->bindings = msl.bindings;
        out->format = gpu::shader_msl;
        out->entry = material_ir::msl_entry_point;
        return SL_OK;
    }
    if (native_uses_glsl()) {
        const bool es = (device_->caps().shader_formats & gpu::shader_glsl) == 0;
        material_ir::Glsl glsl;
        const sl_result r = material_ir::write_glsl(program, &glsl, es);
        if (r != SL_OK)
            return r;
        if (!out->bytes.assign(reinterpret_cast<const uint8_t*>(glsl.source.data()), glsl.source.size()))
            return SL_ERROR_OUT_OF_MEMORY;
        out->bindings = glsl.bindings;
        out->format = es ? gpu::shader_essl : gpu::shader_glsl;
        out->entry = "main";
        return SL_OK;
    }
    material_ir::Spirv spv;
    const sl_result r = material_ir::write_spirv(program, &spv);
    if (r != SL_OK)
        return r;
    if (!out->bytes.assign(reinterpret_cast<const uint8_t*>(spv.words.data()), spv.words.size() * sizeof(uint32_t)))
        return SL_ERROR_OUT_OF_MEMORY;
    out->bindings = spv.bindings;
    out->format = gpu::shader_spirv;
    out->entry = "main";
    return SL_OK;
}

gpu::Shader* GpuSink::create_native_shader(const NativeShaderData& module, gpu::ShaderStage stage) const {
    gpu::ShaderDesc desc{};
    desc.stage = stage;
    desc.format = module.format;
    desc.code = module.bytes.data();
    desc.code_size = module.bytes.size();
    desc.entry = module.entry;
    desc.samplers = module.bindings.samplers;
    desc.storage_textures = module.bindings.storage_textures;
    desc.storage_buffers = module.bindings.storage_buffers;
    desc.uniform_buffers = module.bindings.uniform_buffers;
    desc.acceleration_structures = module.bindings.acceleration_structures;
    desc.debug_name = stage == gpu::ShaderStage::vertex ? "native vertex" : "native fragment";
    return device_->create_shader(desc);
}

gpu::GraphicsPipeline* GpuSink::create_pipeline(const PipelineKey& key, const NativePair* native) const {
    const bool colored = key.color_format != no_color;
    const bool textured = key.uv_format != no_uv;
    const bool points = key.primitive == SL_PRIMITIVE_POINTS;
    const bool skinned = skinned_key(key); // never points nor a frame mesh's
    // The 2D layer has no depth and no motion, a shadow caster has depth alone, its own shaders', and the mirror its
    // own shaders, its color and depth at one sample; the surface pass its own shaders, the march's eye positions and
    // faces and its own depth, at one sample. On the main
    // target every draw takes the motion shaders where it has motion, its write masked where the draw writes none, so a
    // depth color is always the next target.
    const bool caster = key.target == shadow_target || key.target == blocker_target ||
                        key.target == world_caster_target || key.target == prepass_target,
               mirror = key.target == mirror_target, surface = key.target == surface_target,
               effects_hdr = key.target == effects_hdr_target;
    if ((caster || mirror || surface || effects_hdr) && !native)
        return nullptr;
    const bool main = key.target == 0, layer = !main && !caster && !mirror && !surface && !effects_hdr;
    const bool motion = motion_vectors_ && main, moves = motion && writes_motion(key);
    const bool depth_color = depth_colors_ && main;
    const uint32_t vs = skinned ? (motion ? skin_motion_vertex : 0) + (key.weights == key_terms ? terms_vertex
                                                                       : key.weights            ? weights_vertex
                                                                                                : 0)
                                : (motion ? motion_vertex : 0) + (key.vertex_blend ? blend_vertex : 0),
                   fs = (motion ? motion_fragment : 0) + (depth_color ? depth_color_fragment : 0);
    gpu::GraphicsPipelineDesc d{};
    d.vertex_layout.buffers[0].stride = key.stride;
    d.vertex_layout.buffer_count = 1;
    d.vertex_layout.attributes[0] = {0, 0, vertex_format(key.position_format), key.position_offset};
    d.vertex_layout.attribute_count = 1;
    if (key.primitive == SL_PRIMITIVE_PARTICLES) {
        // A particle an instance, from buffer 0 at locations 0 to 3 and its previous record from buffer 1 at 4 to 7
        // (particles.hlsli), its rows pushed: it has no table. The fragment shaders are a mesh's with colors and
        // texture coordinates.
        for (uint32_t b = 0; b < 2; ++b) {
            d.vertex_layout.buffers[b] = {sizeof(sl_particle), true};
            d.vertex_layout.attributes[b * 4 + 0] = {b * 4 + 0, b, gpu::VertexFormat::float3,
                                                     offsetof(sl_particle, position)};
            d.vertex_layout.attributes[b * 4 + 1] = {b * 4 + 1, b, gpu::VertexFormat::float1,
                                                     offsetof(sl_particle, rotation)};
            d.vertex_layout.attributes[b * 4 + 2] = {b * 4 + 2, b, gpu::VertexFormat::float2,
                                                     offsetof(sl_particle, size)};
            d.vertex_layout.attributes[b * 4 + 3] = {b * 4 + 3, b, gpu::VertexFormat::float4,
                                                     offsetof(sl_particle, color)};
        }
        d.vertex_layout.buffer_count = 2;
        d.vertex_layout.attribute_count = 8;
        d.vertex =
            shaders_[(key.combiner ? vs_particles_combiner : vs_particles) + (motion ? particle_motion_vertex : 0)];
        d.fragment =
            shaders_[(key.combiner ? fs_mesh_combiner + ((key.combiner & ~combiner_variant_bits) - combiner_plain)
                      : textured   ? fs_mesh_textured
                                   : fs_mesh) +
                     fs];
    } else if (key.combiner) {
        // The combiner's shaders read every set, at locations 1 to 10: color 0, coordinates 0, color 1, then
        // coordinates 1 to 7. A set the mesh lacks reads the position, which the shaders ignore (inputs).
        d.vertex = key.vertex_blend == 3
                       ? shaders_[motion ? vs_mesh_combiner_blend_uv_motion : vs_mesh_combiner_blend_uv]
                   : key.vertex_blend == 2
                       ? shaders_[motion ? vs_mesh_combiner_blend_color_motion : vs_mesh_combiner_blend_color]
                       : shaders_[(skinned  ? vs_mesh_combiner_skin
                                   : points ? vs_mesh_combiner_points
                                            : vs_mesh_combiner) +
                                  vs];
        d.fragment = shaders_[fs_mesh_combiner + ((key.combiner & ~combiner_variant_bits) - combiner_plain) + fs];
        const auto add = [&d, &key](uint32_t location, uint8_t format, uint16_t offset, bool missing) {
            d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {
                location, 0, vertex_format(missing ? key.position_format : format),
                missing ? key.position_offset : offset};
        };
        add(1, key.color_format, key.color_offset, !colored);
        add(2, key.uv_format, key.uv_offset, !textured);
        if (key.vertex_blend >= 2) // the previous frame's color 0, from vertex buffer 1, in color 1's place
            d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {3, 1, vertex_format(key.color_format),
                                                                             key.color_offset};
        else
            add(3, key.color1_format, key.color1_offset, key.color1_format == no_color);
        if (key.vertex_blend == 3) // its coordinates 0, the same, in coordinates 1's place
            d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {4, 1, vertex_format(key.uv_format),
                                                                             key.uv_offset};
        for (uint32_t i = key.vertex_blend == 3 ? 1 : 0; i < extra_uvs; ++i)
            add(4 + i, key.uv_formats[i], key.uv_offsets[i], key.uv_formats[i] == no_uv);
        // The normal, binormal and tangent at 12 to 14, for the generators; or the made normals at 12, from vertex
        // buffer 1, for the lighting alone.
        if (key.normal_format == made_normal) {
            d.vertex_layout.buffers[1].stride = 3 * sizeof(float);
            d.vertex_layout.buffer_count = 2;
            d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {12, 1, gpu::VertexFormat::float3, 0};
        } else {
            add(12, key.normal_format, key.normal_offset, key.normal_format == no_vector);
        }
        add(13, key.binormal_format, key.binormal_offset, key.binormal_format == no_vector);
        add(14, key.tangent_format, key.tangent_offset, key.tangent_format == no_vector);
    } else {
        d.vertex = shaders_[mesh_vertex_shader(colored, points, textured, skinned) + vs];
        d.fragment = shaders_[(textured ? fs_mesh_textured : fs_mesh) + fs];
        if (colored)
            d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {1, 0, vertex_format(key.color_format),
                                                                             key.color_offset};
        if (textured)
            d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {2, 0, vertex_format(key.uv_format),
                                                                             key.uv_offset};
    }
    if (key.vertex_blend && key.primitive != SL_PRIMITIVE_PARTICLES) {
        // The previous frame's vertices, which a matched frame mesh has in the same layout.
        d.vertex_layout.buffers[1].stride = key.stride;
        d.vertex_layout.buffer_count = 2;
        d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {11, 1, vertex_format(key.position_format),
                                                                         key.position_offset};
    }
    if (key.joints_offset != no_joints) // the joints, of which the shader reads x, or all four with weights
        d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {15, 0, gpu::VertexFormat::ubyte4,
                                                                         key.joints_offset};
    if (key.primitive != SL_PRIMITIVE_PARTICLES) {
        // The instance's table entry, from the records buffer after the mesh's buffers (mesh.hlsli).
        const uint32_t b = d.vertex_layout.buffer_count++;
        d.vertex_layout.buffers[b] = {sizeof(TableEntry), true};
        d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {skinned ? 11u : 15u, b,
                                                                         gpu::VertexFormat::uint2, 0};
    }
    d.primitive = primitive(key.primitive);
    d.rasterizer.cull = cull_mode(key.cull);
    // The mirror turns a triangle's winding as it turns the picture.
    d.rasterizer.front_face = mirror ? gpu::FrontFace::clockwise : gpu::FrontFace::counter_clockwise;
    // Without its test a draw still writes depth unless told not to, so the test stays on and always passes.
    d.depth_stencil.depth_test = !layer;
    d.depth_stencil.depth_write = !layer && !effects_hdr && !(key.depth & SL_MATERIAL_NO_DEPTH_WRITE);
    d.depth_stencil.depth_compare =
        key.depth & SL_MATERIAL_NO_DEPTH_TEST
            ? gpu::CompareOp::always
            : depth_compare(static_cast<sl_depth_compare>(key.depth >> depth_compare_shift));
    if (surface) {
        d.color_targets[0] = color_target(SL_BLEND_OPAQUE, {}, 0, surface_eye_format);
        d.color_targets[1] = color_target(SL_BLEND_OPAQUE, {}, 0, surface_face_format);
        d.color_target_count = 2;
    } else if (effects_hdr) {
        // Stage 3 linear HDR premultiplied accumulation: RGB = rgb_out + (1 - a_s) * dst_rgb, A = (1 - a_s) * dst_a.
        const sl_blend_equation hdr_premul{SL_BLEND_FACTOR_ONE,  SL_BLEND_FACTOR_INV_SRC_ALPHA, SL_BLEND_OP_ADD,
                                           SL_BLEND_FACTOR_ZERO, SL_BLEND_FACTOR_INV_SRC_ALPHA, SL_BLEND_OP_ADD};
        const uint8_t hdr_writes = static_cast<uint8_t>(key.writes & ~uint8_t{SL_MATERIAL_NO_ALPHA_WRITE});
        d.color_targets[0] = color_target(SL_BLEND_CUSTOM, hdr_premul, hdr_writes, effects_hdr_format);
        d.color_target_count = 1;
    } else if (!caster) {
        d.color_targets[0] = color_target(key.blend, key.equation, key.writes,
                                          layer ? static_cast<gpu::Format>(key.target) : color_format_);
        d.color_target_count = 1;
    } else {
        // Into the maps, less-or-equal (its key's depth 0), clamped rather than clipped toward the light. Shadow map
        // casters (shadow_target, world_caster_target) take slope-scaled depth bias to prevent self-shadow acne, while
        // prelit blocker passes (blocker_target: Pass 0 & Pass 2) record exact unbiased occluder depth so steep walls,
        // roof eaves, and doorframes never push backward behind indoor doors or leak overhead casters.
        const bool biased = key.target != blocker_target && key.target != prepass_target;
        d.rasterizer.depth_bias = biased;
        d.rasterizer.depth_bias_constant = biased ? caster_bias_constant : 0.0f;
        d.rasterizer.depth_bias_slope = biased ? caster_bias_slope : 0.0f;
        d.rasterizer.depth_clamp = device_->caps().depth_clamp;
    }
    if (motion)
        d.color_targets[d.color_target_count++] = motion_target(moves);
    if (depth_color)
        d.color_targets[d.color_target_count++] = depth_color_target(d.depth_stencil.depth_write);
    // Only native shaders mark the cover: a general pipeline's draws mark nothing until their own are made.
    if (covers_ && main)
        d.color_targets[d.color_target_count++] = cover_target(
            native ? cover_kind(key, key.specialization ? &specializations_[key.specialization - 1u] : nullptr)
                   : cover_none);
    d.depth_format = caster ? shadow_format_ : layer ? gpu::Format::invalid : depth_format_;
    d.samples = (main || effects_hdr) ? samples_ : 1;
    d.debug_name = key.target == blocker_target        ? "blocker"
                   : key.target == prepass_target      ? "prepass"
                   : key.target == world_caster_target ? "world caster"
                   : key.target == effects_hdr_target  ? "effects_hdr"
                   : caster                            ? "caster"
                   : mirror                            ? "mirror"
                   : surface                           ? "surface"
                   : layer                             ? "layer"
                                                       : "mesh";
    if (!native) {
        gpu::GraphicsPipeline* pipeline = device_->create_pipeline(d);
        if (!pipeline)
            SL_WARN("render", "the GPU sink could not create a pipeline: its draws are skipped");
        return pipeline;
    }
    // A material's native shaders: the same state and vertex layout, its own programs, which the pipeline alone
    // keeps. make_specialized() logs a failure.
    gpu::Shader* const vertex = create_native_shader(native->vertex, gpu::ShaderStage::vertex);
    gpu::Shader* const fragment = vertex ? create_native_shader(native->fragment, gpu::ShaderStage::fragment) : nullptr;
    d.vertex = vertex;
    d.fragment = fragment;
    gpu::GraphicsPipeline* const pipeline = fragment ? device_->create_pipeline(d) : nullptr;
    device_->release(fragment);
    device_->release(vertex);
    return pipeline;
}

uint32_t GpuSink::supported_samples(uint32_t asked, gpu::Format format) const {
    for (const uint32_t s : {8u, 4u, 2u})
        if (s <= asked && device_->supports_samples(format, s) && device_->supports_samples(depth_format_, s) &&
            (!motion_vectors_ || device_->supports_samples(motion_format, s)))
            return s;
    return 1;
}

static_assert(gpu::feature_native_materials == SL_RENDER_FEATURE_NATIVE_MATERIALS &&
                  gpu::feature_added_lights == SL_RENDER_FEATURE_ADDED_LIGHTS &&
                  gpu::feature_shadows == SL_RENDER_FEATURE_SHADOWS && gpu::feature_msaa == SL_RENDER_FEATURE_MSAA &&
                  gpu::feature_post == SL_RENDER_FEATURE_POST && gpu::feature_bloom == SL_RENDER_FEATURE_BLOOM &&
                  gpu::feature_ambient_occlusion == SL_RENDER_FEATURE_AMBIENT_OCCLUSION &&
                  gpu::feature_dynamic_resolution == SL_RENDER_FEATURE_DYNAMIC_RESOLUTION &&
                  gpu::feature_morph == SL_RENDER_FEATURE_MORPH && gpu::feature_rays == SL_RENDER_FEATURE_RAYS,
              "the backends' feature bits are the renderer's");

void GpuSink::find_features(bool post_made, bool effects_made) {
    const gpu::Caps& caps = device_->caps();
    uint32_t made = 0;
    if (special_ready_)
        made |= SL_RENDER_FEATURE_NATIVE_MATERIALS | SL_RENDER_FEATURE_ADDED_LIGHTS;
    // The shadows' maps: a 2D array of depth, drawn into and compared by their sampler.
    if (special_ready_ && shadow_format_ != gpu::Format::invalid)
        made |= SL_RENDER_FEATURE_SHADOWS;
    if (supported_samples(8, color_format_) > 1)
        made |= SL_RENDER_FEATURE_MSAA;
    if (post_made)
        made |= SL_RENDER_FEATURE_POST;
    if (effects_made) {
        made |= SL_RENDER_FEATURE_BLOOM;
        // The occlusion reads the main depth at one sample, or its resolved color.
        if (depth_samplable_ || device_->supports_format(depth_color_format, gpu::TextureType::tex2d,
                                                         gpu::texture_color_target | gpu::texture_sampler))
            made |= SL_RENDER_FEATURE_AMBIENT_OCCLUSION;
    }
    if ((caps.query_beside_submit && clock_) || caps.timestamp_queries)
        made |= SL_RENDER_FEATURE_DYNAMIC_RESOLUTION;
    if (morph_pipeline_)
        made |= SL_RENDER_FEATURE_MORPH;
    if (rays_capable_)
        made |= SL_RENDER_FEATURE_RAYS;
    features_ = caps.render_features & made;
    const uint32_t declared_only = caps.render_features & ~made;
    if (declared_only)
        SL_INFO("render", "the GPU sink lacks features 0x%x on this device (sl_render_get_features)",
                static_cast<unsigned>(declared_only));
}

void GpuSink::use_samples(uint32_t samples) {
    samples_ = samples;
    // A multisampled depth cannot be resolved or sampled: copies read its color instead, where the GPU has one.
    depth_sampled_ = samples == 1 && depth_samplable_;
    depth_colors_ = samples > 1 &&
                    device_->supports_format(depth_color_format, gpu::TextureType::tex2d,
                                             gpu::texture_color_target | gpu::texture_sampler) &&
                    device_->supports_samples(depth_color_format, samples);
}

void GpuSink::remake_pipelines() {
    for (const ZPrepassEntry& z : main_zprepass_pipes_)
        device_->release(z.pipeline);
    main_zprepass_pipes_.clear();
    remade_.clear();
    for (uint32_t i = 0; i < pipeline_slots_; ++i) {
        PipelineSlot& slot = pipelines_[i];
        // Every slot claimed is used: a submit claims and makes its pipelines in one hold of the lock.
        if (!slot.used.load(std::memory_order_acquire) ||
            (slot.key.target != 0 && slot.key.target != mirror_target && slot.key.target != effects_hdr_target))
            continue;
        if (!slot.key.specialization) {
            (void)remade_.push_back({i, slot.pipeline.load(std::memory_order_relaxed)}); // reserved for every slot
        } else if (!slot.pending.load(std::memory_order_acquire)) {
            // No job runs while the lock is held alone: the slot's is done, and the next makes it at samples_. Its
            // native pipeline goes with the last slot that holds it.
            release_native(slot);
            slot.pending.store(true, std::memory_order_relaxed);
            specializing_.fetch_add(1, std::memory_order_relaxed);
            (void)requeued_.push_back(i); // reserved for every slot
        }
    }
    jobs_.parallel_for(remade_.size(), 1, [this](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            PipelineSlot& slot = pipelines_[remade_[i].slot];
            slot.pipeline.store(create_pipeline(slot.key), std::memory_order_relaxed);
        }
    });
    uint32_t lost = 0;
    for (const Remade& remade : remade_) {
        lost += remade.old && !pipelines_[remade.slot].pipeline.load(std::memory_order_relaxed);
        device_->release(remade.old);
    }
    if (lost)
        SL_WARN("render",
                "the GPU sink could not make %u pipelines again with %u samples a pixel: their draws are "
                "skipped",
                lost, samples_);
}

bool GpuSink::create_targets(uint32_t width, uint32_t height, Targets& out) {
    const bool ms = samples_ > 1;
    const auto make = [&](gpu::Format format, uint32_t usage, uint32_t samples, const char* name) {
        gpu::TextureDesc texture{};
        texture.type = gpu::TextureType::tex2d;
        texture.format = format;
        texture.usage = usage;
        texture.width = width;
        texture.height = height;
        texture.samples = samples;
        texture.debug_name = name;
        return device_->create_texture(texture);
    };
    const uint32_t sampled = gpu::texture_color_target | gpu::texture_sampler;
    Targets t;
    t.color = make(color_format_, sampled, 1, "main target");
    t.depth = make(depth_format_, gpu::texture_depth_target | (depth_sampled_ ? gpu::texture_sampler : 0u), samples_,
                   "main depth");
    if (motion_vectors_)
        t.motion = make(motion_format, sampled, 1, "main motion");
    if (ms) {
        t.color_ms = make(color_format_, gpu::texture_color_target, samples_, "main target samples");
        if (motion_vectors_)
            t.motion_ms = make(motion_format, gpu::texture_color_target, samples_, "main motion samples");
    }
    if (depth_colors_) {
        t.depth_color = make(depth_color_format, sampled, 1, "main depth color");
        t.depth_color_ms = make(depth_color_format, gpu::texture_color_target, samples_, "main depth color samples");
    }
    if (covers_) {
        t.cover = make(cover_format, sampled, 1, "main cover");
        if (ms)
            t.cover_ms = make(cover_format, gpu::texture_color_target, samples_, "main cover samples");
    }
    if (effects_hdr_on_) {
        t.effects_hdr = make(effects_hdr_format, sampled, 1, "effects hdr");
        if (ms)
            t.effects_hdr_ms = make(effects_hdr_format, gpu::texture_color_target, samples_, "effects hdr samples");
    }
    if ((covers_ && (!t.cover || (ms && !t.cover_ms))) ||
        (effects_hdr_on_ && (!t.effects_hdr || (ms && !t.effects_hdr_ms))) || !t.color || !t.depth ||
        (motion_vectors_ && !t.motion) || (ms && !t.color_ms) || (ms && motion_vectors_ && !t.motion_ms) ||
        (depth_colors_ && (!t.depth_color || !t.depth_color_ms))) {
        release(t);
        return false;
    }
    out = t;
    return true;
}

void GpuSink::set_targets(const Targets& t) {
    color_ = t.color;
    depth_ = t.depth;
    motion_ = t.motion;
    color_ms_ = t.color_ms;
    motion_ms_ = t.motion_ms;
    depth_color_ = t.depth_color;
    depth_color_ms_ = t.depth_color_ms;
    cover_ = t.cover;
    cover_ms_ = t.cover_ms;
    effects_hdr_ = t.effects_hdr;
    effects_hdr_ms_ = t.effects_hdr_ms;
}

void GpuSink::release(const Targets& t) {
    for (gpu::Texture* texture : {t.color, t.depth, t.motion, t.color_ms, t.motion_ms, t.depth_color, t.depth_color_ms,
                                  t.cover, t.cover_ms, t.effects_hdr, t.effects_hdr_ms})
        device_->release(texture);
}

bool GpuSink::create_white() {
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = gpu::Format::rgba8_unorm;
    desc.usage = gpu::texture_sampler;
    desc.width = 1;
    desc.height = 1;
    desc.mip_levels = 1;
    desc.debug_name = "white";
    white_ = device_->create_texture(desc);
    Texture texture{};
    texture.width = 1;
    texture.height = 1;
    texture.format = SL_TEXTURE_RGBA8;
    texture.mip_count = 1;
    const uint8_t white[4] = {255, 255, 255, 255};
    if (!white_ || !stage_texture(0, white_, texture, gpu::Format::rgba8_unorm, 4, white))
        return false;
    gpu::SamplerDesc s{};
    s.min_filter = gpu::Filter::nearest;
    s.mag_filter = gpu::Filter::nearest;
    s.mipmap_mode = gpu::MipmapMode::nearest;
    s.address_u = gpu::AddressMode::clamp_to_edge;
    s.address_v = gpu::AddressMode::clamp_to_edge;
    s.address_w = gpu::AddressMode::clamp_to_edge;
    s.debug_name = "white";
    white_sampler_ = device_->create_sampler(s);
    s.min_filter = gpu::Filter::linear;
    s.mag_filter = gpu::Filter::linear;
    s.debug_name = "linear";
    linear_sampler_ = device_->create_sampler(s);
    return white_sampler_ != nullptr && linear_sampler_ != nullptr;
}

gpu::GraphicsPipeline* GpuSink::create_clear_pipeline(ClearKind kind, gpu::Format format, bool depth) {
    // A color clear of the main target clears its motion and cover too, and a depth clear its depth color.
    const bool motion = motion_vectors_ && depth, depth_color = depth_colors_ && depth, cover = covers_ && depth;
    gpu::GraphicsPipelineDesc d{};
    d.vertex = shaders_[vs_clear];
    d.fragment = shaders_[fs_solid_color + (motion ? 1u : 0u) + (depth_color ? 2u : 0u) + (cover ? 4u : 0u)];
    d.rasterizer.cull = gpu::CullMode::none;
    d.depth_stencil.depth_test = kind != clear_color;
    d.depth_stencil.depth_write = kind != clear_color;
    d.depth_stencil.depth_compare = gpu::CompareOp::always;
    d.color_targets[0] = color_target(SL_BLEND_OPAQUE, {}, 0, format);
    if (kind == clear_depth)
        d.color_targets[0].write_mask = gpu::write_none;
    d.color_target_count = 1;
    if (motion)
        d.color_targets[d.color_target_count++] = motion_target(kind != clear_depth);
    if (depth_color)
        d.color_targets[d.color_target_count++] = depth_color_target(kind != clear_color);
    if (cover) {
        d.color_targets[d.color_target_count].format = cover_format;
        if (kind == clear_depth)
            d.color_targets[d.color_target_count].write_mask = gpu::write_none;
        ++d.color_target_count;
    }
    d.depth_format = depth ? depth_format_ : gpu::Format::invalid;
    d.samples = depth ? samples_ : 1;
    d.debug_name = depth ? "view clear" : "layer clear";
    return device_->create_pipeline(d);
}

gpu::GraphicsPipeline* GpuSink::layer_clear(gpu::Format format) {
    const uint32_t f = static_cast<uint32_t>(format);
    if (!layer_clears_[f] && !(layer_clear_failed_ & uint64_t{1} << f)) {
        layer_clears_[f] = create_clear_pipeline(clear_color, format, false);
        if (!layer_clears_[f]) {
            layer_clear_failed_ |= uint64_t{1} << f;
            SL_WARN("render", "the GPU sink cannot clear the 2D layer in a window of this format: its clears are "
                              "skipped");
        }
    }
    return layer_clears_[f];
}

gpu::Sampler* GpuSink::find_sampler(const SamplerKey& key) const {
    uint32_t i = hash_bytes(&key, sizeof key);
    for (uint32_t probe = 0; probe < sampler_slots_; ++probe, ++i) {
        const SamplerSlot& slot = samplers_[i & (sampler_slots_ - 1)];
        if (!slot.used.load(std::memory_order_acquire))
            return nullptr;
        if (slot.key == key)
            return slot.sampler;
    }
    return nullptr;
}

void GpuSink::claim_sampler(const SamplerKey& key) {
    uint32_t i = hash_bytes(&key, sizeof key);
    for (uint32_t probe = 0; probe < sampler_slots_; ++probe, ++i) {
        SamplerSlot& slot = samplers_[i & (sampler_slots_ - 1)];
        if (slot.claimed) {
            if (slot.key == key)
                return;
            continue;
        }
        gpu::SamplerDesc d{};
        d.min_filter = filter(key.min_filter);
        d.mag_filter = filter(key.mag_filter);
        d.mipmap_mode = key.mip_filter == SL_FILTER_NEAREST ? gpu::MipmapMode::nearest : gpu::MipmapMode::linear;
        d.address_u = address_mode(key.wrap_u);
        d.address_v = address_mode(key.wrap_v);
        d.address_w = gpu::AddressMode::repeat;
        d.min_lod = bits_float(key.min_lod);
        d.max_lod = bits_float(key.max_lod);
        d.max_anisotropy = key.anisotropy >= 2 ? static_cast<float>(key.anisotropy) : 0.0f;
        d.debug_name = "mesh texture";
        slot.key = key;
        slot.claimed = true;
        slot.sampler = device_->create_sampler(d);
        if (!slot.sampler)
            SL_WARN("render", "the GPU sink could not create a sampler: its draws are skipped");
        slot.used.store(true, std::memory_order_release);
        return;
    }
    if (!samplers_full_logged_) {
        samplers_full_logged_ = true;
        SL_WARN("render",
                "the GPU sink holds %u samplers: draws needing another are skipped; "
                "sl_render_desc.max_samplers sets how many",
                sampler_slots_);
    }
}

// ---- Frames ---------------------------------------------------------------------------------------------------

void GpuSink::submitted(Frame& frame, const Resources& resources) {
    frame.draw_distance = window_draw_distance();
    // Reflections the player chose, which the next present takes: this frame lists its planes as it is classed, and
    // claims their pipelines, so the present that turns them on mirrors it as a start's first present does, not a frame
    // with none.
    reflections_chosen_ = special_ready_ ? window_reflections_chosen() : 0u;
    shadows_chosen_ = special_ready_ ? window_shadows_chosen() : 0u;
    if (shadows_chosen_ == shadow_rays && !rays_capable_)
        shadows_chosen_ = SL_SHADOWS_MEDIUM;
    lighting_chosen_ = special_ready_ ? window_lighting_chosen() : 0u;
    coverage_chosen_ = special_ready_ && window_msaa_chosen() > 1 && window_smooth_cutouts_chosen();
    bounce_chosen_ = special_ready_ && window_bounce_chosen();
    classes_want(classes_want_reflections_chosen, reflections_chosen_ != 0);
    classes_want(classes_want_shadows_chosen, shadows_chosen_ != 0);
    classes_want(classes_want_lights_chosen, (lighting_chosen_ & SL_LIGHTING_ADDED) != 0);
    classes_want(classes_want_improved_effects_chosen, (lighting_chosen_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0);
    classes_want(classes_want_bounce_chosen, bounce_chosen_);
    feed_rays(resources);
    feed_improved_effects(resources);
    feed_hits();
    checks_.submitted(frame, resources);
    mirror_frame_meshes(frame);
    morph_frame(frame);
    stage_levels(resources);
    // Pipelines are claimed, made and listed apart from a change of the main target's samples, which makes them
    // again: one made here is of the count before the change or of the count after it, never between.
    std::shared_lock<ChangeLock> lock(change_lock_);
    // Every pipeline the frame needs exists before the presenter can see it, the new ones made together. Draws in
    // a row mostly share one. A material's specialized pipelines are claimed beside them, and made after: the
    // general ones draw until then.
    PipelineKey last;
    uint32_t last_own = 0;
    bool have_last = false, last_layer = false;
    uint64_t missing = 0; // draws that would light by made normals, of a mesh made without them
    // Each texture's sampler, and with the texture detail on the one it makes, for what stands in for the texture
    // now or its made levels once they are in place: a draw prepared after their present finds it. Draws in a row
    // mostly share theirs.
    const bool stand_ins = any_stand_in_.load(std::memory_order_acquire);
    const uint64_t levels_serial = levels_serial_.load(std::memory_order_relaxed);
    const uint64_t levels_chosen =
        levels_serial ? levels_serial
                      : (window_mipmaps_chosen() ? levels_turned_on_.load(std::memory_order_acquire) + 1 : 0);
    const uint32_t aniso_chosen = window_anisotropy_chosen();
    struct SeenSampler {
        SamplerKey key;
        uint32_t kind = stand_in_none;
        uint32_t chosen_kind = stand_in_none;
        bool copy_target = false;
    };
    SeenSampler seen_samplers[8];
    uint8_t seen_sampler_mask = 0;
    const auto claim_samplers = [&](const TextureMirror& t, const sl_sampler_desc& desc) {
        const SamplerKey key = sampler_key(desc);
        const uint32_t base_kind = stand_ins ? stand_in(t) : uint32_t{stand_in_none};
        auto resolve_kind = [&](uint64_t serial) {
            uint32_t k = base_kind;
            if (k == stand_in_none && serial && t.levels_serial == serial)
                k = stand_in_levels;
            if (k == stand_in_levels && desc.min_filter == SL_FILTER_NEAREST)
                k = stand_in_none;
            return k;
        };
        const uint32_t kind = resolve_kind(levels_serial);
        const uint32_t chosen_kind = resolve_kind(levels_chosen);
        const uint32_t slot = (hash_bytes(&key, sizeof key) ^ (kind * 2654435761u) ^ (chosen_kind * 40503u)) & 7u;
        if ((seen_sampler_mask >> slot & 1u) && seen_samplers[slot].kind == kind &&
            seen_samplers[slot].chosen_kind == chosen_kind && (!t.copy_target || seen_samplers[slot].copy_target) &&
            seen_samplers[slot].key == key)
            return;
        seen_samplers[slot] = {key, kind, chosen_kind, t.copy_target};
        seen_sampler_mask |= static_cast<uint8_t>(1u << slot);
        claim_sampler(key);
        if (t.copy_target && (key.min_filter == SL_FILTER_NEAREST || key.mag_filter == SL_FILTER_NEAREST)) {
            SamplerKey lin = key;
            lin.min_filter = SL_FILTER_LINEAR;
            lin.mag_filter = SL_FILTER_LINEAR;
            claim_sampler(lin);
        }
        if (kind != stand_in_none || detail_.anisotropy >= 2)
            if (const SamplerKey detail = detail_key(key, kind, detail_.anisotropy); !(detail == key))
                claim_sampler(detail);
        if (chosen_kind != stand_in_none || aniso_chosen >= 2)
            if (const SamplerKey detail = detail_key(key, chosen_kind, aniso_chosen); !(detail == key))
                claim_sampler(detail);
    };
    const auto claim = [this](const PipelineKey& key, uint32_t own) {
        claim_pipeline(key);
        if (own)
            claim_specialized(specialized_key(key, own));
    };
    // Small stack-local seen-key caches skip draw_passes and hash-table probes across unsorted draws.
    struct SeenClaim {
        PipelineKey key;
        uint32_t own = 0;
        bool layer = false;
    };
    SeenClaim seen_claims[64];
    uint64_t seen_claim_mask = 0;
    const auto claim_cached = [&](const PipelineKey& key, uint32_t own, bool layer) {
        const uint32_t slot = (hash_key(key) ^ (own * 2654435761u) ^ (layer ? 1u : 0u)) & 63u;
        if ((seen_claim_mask >> slot & 1u) && seen_claims[slot].own == own && seen_claims[slot].layer == layer &&
            seen_claims[slot].key == key)
            return;
        seen_claims[slot] = {key, own, layer};
        seen_claim_mask |= uint64_t{1} << slot;
        if (!layer) {
            claim(key, own);
            return;
        }
        PipelineKey k = key;
        for (uint64_t formats = layer_formats_.load(std::memory_order_relaxed); formats; formats &= formats - 1) {
            k.target = static_cast<uint8_t>(std::countr_zero(formats));
            claim(k, own);
        }
    };
    struct SeenDraw {
        const MeshMirror* mesh = nullptr;
        const MaterialMirror* material = nullptr;
        uint32_t own = 0;
        uint8_t flags = 0;
    };
    SeenDraw seen_draws[64];
    uint64_t seen_draw_mask = 0;
    for (uint32_t i = 0; i < frame.draw_count; ++i) {
        if (!frame.draw_ok[i])
            continue;
        const sl_draw_desc& d = frame.draws[i].desc;
        const MeshMirror& mesh = mesh_mirror(frame, d.mesh);
        if (!mesh.vertices)
            continue;
        const MaterialMirror& material = materials_[handle_index(d.material.id)];
        const TextureMirror* const texture = material.combiner ? nullptr : draw_texture(d, mesh);
        const bool textured = texture != nullptr;
        if (textured)
            claim_samplers(*texture, d.textures[0].sampler);
        if (material.combiner)
            for (uint32_t t = 0; t < d.texture_count; ++t) {
                if (!d.textures[t].texture.id)
                    continue;
                const TextureMirror& m = textures_[handle_index(d.textures[t].texture.id)];
                if (m.texture)
                    claim_samplers(m, d.textures[t].sampler);
            }
        // The 2D layer's draws need one for each format of window it is drawn into.
        const bool layer = frame.views[frame.draws[i].view.id - 1].target == SL_TARGET_LAYER;
        const uint32_t own =
            own_pipeline(d, mesh, material, false, 0, edges_view(frame.views[frame.draws[i].view.id - 1]),
                         lighting_ | lighting_chosen_, coverage_chosen_);
        // A retained mesh made before normals were.
        if ((own & own_pixel_lighting) && !(own & own_made_normals) && mesh.vertex_block && reads_made_normals(mesh))
            ++missing;
        const uint8_t dflags = static_cast<uint8_t>((textured ? 1u : 0u) | (layer ? 2u : 0u));
        const uintptr_t mh = reinterpret_cast<uintptr_t>(&mesh) >> 4;
        const uintptr_t math = reinterpret_cast<uintptr_t>(&material) >> 4;
        const uint32_t dslot = static_cast<uint32_t>((mh * 11400714819323198485ULL) ^ (math * 14029467366897019727ULL) ^
                                                     (uint64_t{own} * 2654435761u) ^ dflags) &
                               63u;
        if ((seen_draw_mask >> dslot & 1u) && seen_draws[dslot].mesh == &mesh &&
            seen_draws[dslot].material == &material && seen_draws[dslot].own == own &&
            seen_draws[dslot].flags == dflags)
            continue;
        seen_draws[dslot] = {&mesh, &material, own, dflags};
        seen_draw_mask |= uint64_t{1} << dslot;
        DrawPass passes[2];
        const uint32_t pass_count = draw_passes(mesh, material, textured, passes);
        for (uint32_t p = 0; p < pass_count; ++p) {
            if (have_last && passes[p].key == last && last_layer == layer && last_own == own)
                continue;
            last = passes[p].key;
            last_own = own;
            last_layer = layer;
            have_last = true;
            claim_cached(passes[p].key, own, layer);
        }
    }
    if (missing)
        normals_missing_.fetch_add(missing, std::memory_order_relaxed);
    // A specialized pipeline is listed from its claim, as it is made in the background: one that fails is left out
    // of the writes after.
    const bool specialized = !special_claimed_.empty();
    if (specialized) {
        quiet_frames_ = 0;
        list_stale_ = true;
    }
    if (!claimed_.empty()) {
        quiet_frames_ = 0;
        if (make_claimed() != 0)
            list_stale_ = true;
    } else if (!specialized && quiet_frames_ < list_quiet_frames) {
        ++quiet_frames_;
    }
    // The list is written once the scene's pipelines are made, never on this thread: the write syncs the file. A
    // write still running waits for a later frame. A failed write leaves the list current until a pipeline is made.
    if (list_stale_ && quiet_frames_ == list_quiet_frames && list_writer_.running() && list_write_.done()) {
        list_count_ = copy_list();
        list_writer_.submit(list_write_, &write_list_job, this);
    }
    lock.unlock();
    // The pipeline cache likewise, once the device has made no pipeline, the specialized ones made in the background
    // included, for as many frames.
    if (!cache_path_.empty()) {
        const uint32_t created = device_->pipelines_created();
        if (created != cache_seen_) {
            cache_seen_ = created;
            cache_quiet_ = 0;
        } else if (cache_quiet_ < list_quiet_frames) {
            ++cache_quiet_;
        }
        if (cache_quiet_ == list_quiet_frames && created != cache_saved_.load(std::memory_order_relaxed) &&
            list_writer_.running() && cache_write_.done())
            list_writer_.submit(cache_write_, &save_cache_job, this);
    }
    if (special_ready_)
        queue_specialized(special_claimed_);
}

void GpuSink::classified(const Frame& frame) {
    std::shared_lock<ChangeLock> lock(change_lock_);
    // Reflections, shadows, and lighting on or chosen for the next present: claim pipelines before it draws.
    const uint32_t reflecting = reflections_ ? reflections_ : reflections_chosen_;
    const uint32_t lighting = lighting_ | lighting_chosen_;
    const bool probing = reflecting != 0 || effects_bounce_.load(std::memory_order_relaxed) || bounce_chosen_ ||
                         (lighting & SL_LIGHTING_IMPROVED_EFFECTS) != 0;
    const uint32_t shadow_level = shadow_level_ ? shadow_level_ : shadows_chosen_;
    if (!(has_dynamic_lights(lighting) || shadow_level || probing) || !specialized_ ||
        frame.classes.size() < frame.draw_count)
        return;
    // The specialized pipelines of the draws that receive the added lights or shadows, the casters', those drawn in
    // the mirror and the reflective draws', as submitted claims the others'. A small stack-local exact seen-key cache
    // eliminates redundant claim_specialized hash lookups across unsorted draws sharing pipelines.
    PipelineKey seen[64];
    uint64_t seen_mask = 0;
    const auto claim_once = [&](const PipelineKey& key) {
        const uint32_t slot = hash_key(key) & 63u;
        if ((seen_mask >> slot & 1u) && seen[slot] == key)
            return;
        seen[slot] = key;
        seen_mask |= uint64_t{1} << slot;
        claim_specialized(key);
    };
    PipelineKey last;
    uint32_t last_own = 0;
    bool have_last = false;
    // Before any, keys no caster, mirror, reflects or surface pipeline has.
    PipelineKey last_caster, last_blocker, last_mirror, last_reflect, last_surface, last_soft;
    uint64_t world_views = 0, edges_views = 0;
    for (uint32_t v = 0; v < frame.view_count && v < 64; ++v) {
        if (lights_view(frame.views[v]))
            world_views |= uint64_t{1} << v;
        if (edges_view(frame.views[v]))
            edges_views |= uint64_t{1} << v;
    }
    const MeshMirror* last_dp_mesh = nullptr;
    const MaterialMirror* last_dp_mat = nullptr;
    bool last_dp_tex = false;
    DrawPass last_dp_passes[2];
    uint32_t last_dp_count = 0;
    struct SeenClassified {
        const MeshMirror* mesh = nullptr;
        const MaterialMirror* material = nullptr;
        uint32_t bits = 0;
        uint8_t cls = 0;
        uint8_t rough = 0;
        uint8_t plane = 0;
        uint8_t tex_flags = 0;
    };
    SeenClassified seen_classified[64];
    uint64_t seen_classified_mask = 0;
    for (uint32_t i = 0; i < frame.draw_count; ++i) {
        if (!frame.draw_ok[i])
            continue;
        const DrawClass& dc = frame.classes[i];
        const uint8_t cls = dc.cls;
        if (cls == SL_DRAW_CLASS_HUD || cls == SL_DRAW_CLASS_BLOB_SHADOW)
            continue;
        const sl_draw_desc& d = frame.draws[i].desc;
        const MeshMirror& mesh = mesh_mirror(frame, d.mesh);
        if (!mesh.vertices)
            continue;
        const MaterialMirror& material = materials_[handle_index(d.material.id)];
        const uint32_t view_idx = frame.draws[i].view.id - 1;
        const int known_world = view_idx < frame.view_count
                                    ? (view_idx < 64 ? (((world_views >> view_idx) & 1u) != 0 ? 1 : 0)
                                                     : (lights_view(frame.views[view_idx]) ? 1 : 0))
                                    : 0;
        const bool is_edges =
            view_idx < 64 ? (((edges_views >> view_idx) & 1u) != 0) : edges_view(frame.views[view_idx]);
        const bool seen_draw = !frame.unseen[i];
        const bool probe_seen = frame.unseen[i] <= 1;
        const bool over_scene = view_idx < frame.view_count && (frame.views[view_idx].flags & SL_VIEW_OVER_SCENE) != 0;
        const bool centered_anchor =
            view_idx < frame.view_count && (anchor_column(raw(frame.views[view_idx].anchor)) != SL_ANCHOR_STRETCH ||
                                            anchor_column(raw(d.anchor)) == SL_ANCHOR_CENTER);
        bool grad = false;
        for (uint32_t t = 0; t < d.texture_count; ++t)
            if (std::fabs(texture_bias(d.textures[t].sampler.lod_bias)) > implicit_bias_limit) {
                grad = true;
                break;
            }
        const bool text_smooth = smooth_text_ && (d.flags & SL_DRAW_TEXT) && !first_texture_replaced(d);
        const bool sky_replaced = cls == SL_DRAW_CLASS_SKY && any_texture_replaced(d);
        const uint32_t bits =
            (dc.flags & 0xFFFFu) | (static_cast<uint32_t>(known_world) << 16) | (is_edges ? (1u << 17) : 0u) |
            (seen_draw ? (1u << 18) : 0u) | (probe_seen ? (1u << 19) : 0u) | (text_smooth ? (1u << 20) : 0u) |
            (over_scene ? (1u << 21) : 0u) | (centered_anchor ? (1u << 22) : 0u) | (grad ? (1u << 23) : 0u) |
            ((!material.combiner && d.texture_count && d.textures[0].texture.id) ? (1u << 24) : 0u) |
            (sky_replaced ? (1u << 25) : 0u);
        const uint8_t tex_flags =
            static_cast<uint8_t>((dc.occludes ? 1u : 0u) | (dc.layer ? 2u : 0u) | (dc.sky_casts ? 4u : 0u) |
                                 (dc.soft_particle ? 8u : 0u) | ((dc.effect_fx & 3u) << 4));
        const uintptr_t mh = reinterpret_cast<uintptr_t>(&mesh) >> 4;
        const uintptr_t math = reinterpret_cast<uintptr_t>(&material) >> 4;
        const uint32_t cslot =
            static_cast<uint32_t>((mh * 11400714819323198485ULL) ^ (math * 14029467366897019727ULL) ^
                                  (uint64_t{bits} * 2654435761u) ^ (uint64_t{cls} << 8) ^ tex_flags) &
            63u;
        if ((seen_classified_mask >> cslot & 1u) && seen_classified[cslot].mesh == &mesh &&
            seen_classified[cslot].material == &material && seen_classified[cslot].bits == bits &&
            seen_classified[cslot].cls == cls && seen_classified[cslot].rough == dc.rough &&
            seen_classified[cslot].plane == dc.plane && seen_classified[cslot].tex_flags == tex_flags)
            continue;
        seen_classified[cslot] = {&mesh, &material, bits, cls, dc.rough, dc.plane, tex_flags};
        seen_classified_mask |= uint64_t{1} << cslot;
        const bool is_sky = cls == SL_DRAW_CLASS_SKY;
        const bool lights = receives_lights(frame, i, mesh, material, lighting, known_world);
        const uint32_t shadows = receives_shadows(frame, i, mesh, material, shadow_level, known_world);
        const bool caster = casts(frame, i, mesh, material, shadow_level, known_world);
        const bool blocker = !caster && blocks(frame, i, mesh, material, shadow_level, known_world);
        // An unseen draw is never drawn in the planar mirror or blending it in (PreparedBatch::unseen); draws kept
        // behind or beside the camera (unseen == 1, not light-only 2) still render into the 360-degree probe.
        const bool mirror = probing && probe_seen && mirrored(frame, i, mesh, material, true, known_world);
        const bool reflective = reflecting && seen_draw && (dc.flags & SL_DRAW_REFLECTIVE);
        const bool soft = seen_draw && !reflective && !shadows &&
                          (((lighting & SL_LIGHTING_IMPROVED_EFFECTS) != 0 && dc.effect_fx != 0) ||
                           (depth_samplable_ && (lighting & SL_LIGHTING_ADDED) != 0 && dc.soft_particle != 0));
        const bool sky_fx =
            seen_draw && !reflective && !shadows && is_sky && (lighting & SL_LIGHTING_IMPROVED_EFFECTS) != 0;
        if (!lights && !shadows && !caster && !blocker && !mirror && !reflective && !soft && !sky_fx)
            continue;
        const uint32_t own =
            own_pipeline(d, mesh, material, lights, shadows, is_edges, lighting, coverage_chosen_, is_sky);
        const bool textured = !material.combiner && draw_texture(d, mesh) != nullptr;
        DrawPass passes[2];
        uint32_t pass_count = 0;
        if (&mesh == last_dp_mesh && &material == last_dp_mat && textured == last_dp_tex) {
            pass_count = last_dp_count;
            passes[0] = last_dp_passes[0];
            if (pass_count == 2)
                passes[1] = last_dp_passes[1];
        } else {
            pass_count = draw_passes(mesh, material, textured, passes);
            last_dp_mesh = &mesh;
            last_dp_mat = &material;
            last_dp_tex = textured;
            last_dp_count = pass_count;
            last_dp_passes[0] = passes[0];
            if (pass_count == 2)
                last_dp_passes[1] = passes[1];
        }
        const bool opaque_less = pass_count == 1 && seen_draw && material.blend == SL_BLEND_OPAQUE &&
                                 !(material.depth & (SL_MATERIAL_NO_DEPTH_TEST | SL_MATERIAL_NO_DEPTH_WRITE)) &&
                                 !(material.writes & SL_MATERIAL_NO_COLOR_WRITE) &&
                                 (material.depth >> depth_compare_shift) == SL_DEPTH_LESS &&
                                 material.depth_texture == 0 && mesh.layout.primitive == SL_PRIMITIVE_TRIANGLES &&
                                 mesh.layout.vertex_blend <= 1;
        for (uint32_t p = 0; (lights || shadows) && p < pass_count; ++p) {
            if (have_last && passes[p].key == last && last_own == own)
                continue;
            last = passes[p].key;
            last_own = own;
            have_last = true;
            const PipelineKey sk = specialized_key(passes[p].key, own);
            claim_once(sk);
            if (opaque_less && p == 0) {
                PipelineKey eq = sk;
                eq.depth = static_cast<uint8_t>(SL_DEPTH_LEQUAL << depth_compare_shift);
                claim_once(eq);
            }
        }
        if (caster && own && pass_count == 1) {
            const bool sky_caster = dc.sky_casts != 0;
            const PipelineKey key = sky_caster ? caster_key(passes[0].key, own) : world_caster_key(passes[0].key, own);
            if (!(key == last_caster)) {
                last_caster = key;
                claim_once(key);
            }
        }
        if (blocker && own && pass_count == 1) {
            const PipelineKey key = blocker_key(passes[0].key, own);
            if (!(key == last_blocker)) {
                last_blocker = key;
                claim_once(key);
                claim_once(prepass_key(passes[0].key, own));
            }
        }
        if (mirror) {
            const PipelineKey key = mirrored_key(passes[0].key, mirror_own(d, mesh, material, lighting));
            if (!(key == last_mirror)) {
                last_mirror = key;
                claim_once(key);
            }
        }
        const uint32_t blend =
            reflective && own ? reflect_blend(frame, i, mesh, material, passes[0].key, known_world) : 0u;
        if (blend != reflects_none) {
            const PipelineKey key = specialized_key(passes[0].key, own | blend << own_reflects_shift);
            if (!(key == last_reflect)) {
                last_reflect = key;
                claim_once(key);
                if (opaque_less) {
                    PipelineKey eq = key;
                    eq.depth = static_cast<uint8_t>(SL_DEPTH_LEQUAL << depth_compare_shift);
                    claim_once(eq);
                }
            }
            const PipelineKey surface = surface_key(passes[0].key, own, blend);
            if (!(surface == last_surface)) {
                last_surface = surface;
                claim_once(surface);
            }
        } else if (soft && own && pass_count == 1) {
            const uint8_t ebits =
                effect_pipeline_bits(frame, i, mesh, material, passes[0].key, known_world, lighting, shadow_level);
            if (ebits != 0) {
                const bool non_sub_fx = (ebits & key_effect_fx_mask) != 0 && (ebits & key_effect_subtractive) == 0;
                if (non_sub_fx && d.textures) {
                    for (uint32_t t = 0; t < d.texture_count; ++t) {
                        const uint32_t tid = d.textures[t].texture.id;
                        if (tid && handle_index(tid) < textures_.size()) {
                            TextureMirror& tm = textures_[handle_index(tid)];
                            if (tm.id == tid && !tm.effect_tried)
                                ensure_effect_dequant(tm);
                        }
                    }
                }
                PipelineKey key = specialized_key(passes[0].key, own);
                if (key.target == 0) {
                    key.shadows = ebits;
                    if (non_sub_fx && can_effects_hdr(samples_) &&
                        effects_debug_view_.load(std::memory_order_acquire) != 1u)
                        key.target = effects_hdr_target;
                }
                if (!(key == last_soft)) {
                    last_soft = key;
                    claim_once(key);
                }
            }
        } else if (sky_fx && own && pass_count == 1) {
            const uint8_t sbits = sky_pipeline_bits(frame, i, mesh, material, passes[0].key, known_world, lighting);
            if (sbits != 0) {
                PipelineKey key = specialized_key(passes[0].key, own);
                if (key.target == 0)
                    key.shadows = sbits;
                if (!(key == last_soft)) {
                    last_soft = key;
                    claim_once(key);
                }
                if (opaque_less) {
                    PipelineKey eq = key;
                    eq.depth = static_cast<uint8_t>(SL_DEPTH_LEQUAL << depth_compare_shift);
                    claim_once(eq);
                }
            }
        }
    }
    if (special_claimed_.empty())
        return;
    quiet_frames_ = 0;
    list_stale_ = true;
    lock.unlock();
    queue_specialized(special_claimed_);
}

// The frame's own meshes, mirrored at the places their data has in the slot's buffer, which grows to hold them.
// Game thread: the slot's last frame is done with.
void GpuSink::mirror_frame_meshes(const Frame& frame) {
    FrameMeshes& s = frame_meshes_[frame.slot];
    s.count = 0;
    if (frame.mesh_count == 0)
        return;
    const char* problem = nullptr;
    if (s.meshes.size() < frame.mesh_count && !s.meshes.resize(frame.mesh_count))
        problem = "out of memory";
    if (!problem && frame.mesh_data_bytes > s.capacity) {
        device_->release(s.data);
        device_->release(s.transfer);
        s.capacity = std::bit_ceil(std::max(frame.mesh_data_bytes, 64u << 10)); // at most 1 GiB
        s.data = device_->create_buffer({gpu::buffer_vertex | gpu::buffer_index, s.capacity, "frame meshes"});
        s.transfer = device_->create_transfer_buffer({gpu::TransferUsage::upload, s.capacity, "frame mesh upload"});
        if (!s.data || !s.transfer) {
            device_->release(s.data);
            device_->release(s.transfer);
            s.data = nullptr;
            s.transfer = nullptr;
            s.capacity = 0;
            problem = "could not have a buffer";
        }
    }
    for (uint32_t i = 0; !problem && i < frame.mesh_count; ++i) {
        const sl_mesh_desc& desc = frame.mesh_descs[i];
        Mesh mesh;
        mesh.vertex_count = desc.vertex_count;
        mesh.vertex_stride = desc.vertex_stride;
        mesh.index_count = desc.index_count;
        mesh.index_format = desc.index_format;
        mesh.primitive = desc.primitive;
        mesh.attribute_count = desc.attribute_count;
        std::memcpy(mesh.attributes, desc.attributes, sizeof(sl_vertex_attribute) * desc.attribute_count);
        MeshMirror& m = s.meshes[i];
        m = {};
        if (raw(desc.primitive) == SL_PRIMITIVE_PARTICLES) {
            // Its quads have colors and texture coordinates, which the shader makes (particles.hlsli); the layout
            // names the records' fields for the fragment side alone.
            m.elements = desc.vertex_count;
            m.layout.primitive = SL_PRIMITIVE_PARTICLES;
            m.layout.stride = sizeof(sl_particle);
            m.layout.position_format = SL_VERTEX_FLOAT3;
            m.layout.position_offset = offsetof(sl_particle, position);
            m.layout.color_format = SL_VERTEX_FLOAT4;
            m.layout.color_offset = offsetof(sl_particle, color);
            m.layout.uv_format = SL_VERTEX_FLOAT2;
            m.layout.uv_offset = offsetof(sl_particle, size);
        } else if (const char* skipped = mirror_layout(mesh, m)) {
            m = {};
            if (!frame_mesh_logged_.exchange(true, std::memory_order_relaxed))
                SL_WARN("render", "a frame mesh %s: such frame meshes are not drawn", skipped);
            continue;
        }
        const uint8_t* base = frame.mesh_data.data();
        m.id = i + 1;
        // A marked 2D mesh blends its colors, and its texture coordinates 0, too while smooth motion is on, where
        // the shaders can.
        const bool smooth = frame.smooth_2d && frame.mesh_smooth[i];
        m.layout.vertex_blend = smooth && blends_uvs(m.layout) ? 3 : smooth && blends_colors(m.layout) ? 2 : 1;
        m.vertices = s.data;
        m.vertex_offset = static_cast<uint32_t>(static_cast<const uint8_t*>(desc.vertices) - base);
        if (desc.index_format != SL_INDEX_NONE) {
            m.indices = s.data;
            m.index_offset = static_cast<uint32_t>(static_cast<const uint8_t*>(desc.indices) - base);
        }
    }
    if (!problem) {
        s.count = frame.mesh_count;
        return;
    }
    if (!frame_mesh_logged_.exchange(true, std::memory_order_relaxed))
        SL_WARN("render", "the GPU sink's frame meshes are not drawn: %s", problem);
}

// The uniforms of one mesh's morph (morph.comp's Morph): its layout in words, its place in the slot's buffer, and its
// weights as (target, weight's bits) pairs, the weights of 0 and those past its targets left out. Its elements are
// its vertices, or with terms its terms' two rows each after head_words of its vertices' rows (mesh_terms).
struct MorphPush {
    uint32_t element_count, stride_words, position_word, normal_word, out_word, pair_count, flags, normals_from;
    uint32_t head_words, unused[3];
    uint32_t pairs[2 * SL_MESH_MAX_MORPH_TARGETS];
};
constexpr uint32_t morph_group = 64;        // threads a group
constexpr uint32_t morph_no_normal = ~0u;   // MorphPush::normal_word when the targets carry no normals
constexpr uint32_t morph_least = 64u << 10; // the slot buffer's least size
constexpr uint32_t term_words = 8;          // a term's two rows (mesh_terms)

// The threads one run's dispatch needs: one an element, and one a head row (4 words).
uint32_t morph_threads(uint32_t element_count, uint32_t head_words) { return std::max(element_count, head_words / 4u); }

void GpuSink::morph_frame(const Frame& frame) {
    MorphSlot& s = morph_slots_[frame.slot];
    s.count = 0;
    if (!frame.morph_weight_count || !morph_pipeline_)
        return;
    s.runs.clear();
    s.pairs.clear();
    s.mirrors.clear();
    s.draw_mirrors.clear();
    bool ok = s.draw_mirrors.resize(frame.draw_count);
    uint64_t words = 0;
    for (uint32_t d = 0; ok && d < frame.draw_count; ++d) {
        const sl_draw_desc& desc = frame.draws[d].desc;
        if (!frame.draw_ok[d] || !desc.morph_weight_count || is_frame_mesh(desc.mesh.id))
            continue;
        const MeshMirror& mesh = meshes_[handle_index(desc.mesh.id)];
        const bool termed = mesh.layout.weights == key_terms;
        const uint32_t elements = termed ? mesh.term_count : mesh.vertex_count;
        const uint32_t head_words = termed ? mesh.vertex_count * 4u : 0u;
        // A mesh of more vertices or terms than one dispatch reaches draws as given.
        if (!mesh.morph || !mesh.vertices || (termed && !mesh.weights) ||
            (uint64_t{morph_threads(elements, head_words)} + morph_group - 1) / morph_group > 65535)
            continue;
        // The draws of one mesh at the same weights share its run: an instance's sections share one copy of them,
        // and the newest run is tried first.
        const auto same = [&](const MorphRun& run) {
            return run.mesh == desc.mesh.id && run.weight_count == desc.morph_weight_count &&
                   (run.weights == desc.morph_weights ||
                    std::memcmp(run.weights, desc.morph_weights, sizeof(float) * run.weight_count) == 0);
        };
        uint32_t found = 0;
        for (size_t r = s.runs.size(); r-- > 0 && !found;)
            if (same(s.runs[r]))
                found = static_cast<uint32_t>(r) + 1;
        if (!found) {
            // A term's position at word 2 of its rows and its normal at word 5 (mesh_terms).
            const uint32_t stride_words = termed ? term_words : mesh.layout.stride / 4u;
            MorphRun run;
            run.source = mesh.morph;
            run.out_word = static_cast<uint32_t>(words);
            run.first_pair = static_cast<uint32_t>(s.pairs.size() / 2);
            run.element_count = elements;
            run.stride_words = stride_words;
            run.head_words = head_words;
            run.position_word = termed ? 2u : mesh.layout.position_offset / 4u;
            run.normal_word = !mesh.morph_normals ? morph_no_normal : termed ? 5u : mesh.layout.normal_offset / 4u;
            run.flags = mesh.morph_flags;
            run.normals_from = head_words + elements * stride_words + elements * 3u * mesh.morph_targets;
            run.weights = desc.morph_weights;
            run.weight_count = desc.morph_weight_count;
            run.mesh = desc.mesh.id;
            for (uint32_t t = 0; ok && t < std::min(desc.morph_weight_count, mesh.morph_targets); ++t) {
                uint32_t bits = 0;
                std::memcpy(&bits, &desc.morph_weights[t], sizeof bits);
                if (desc.morph_weights[t] != 0.0f) {
                    ok = s.pairs.push_back(t) && s.pairs.push_back(bits);
                    ++run.pair_count;
                }
            }
            // Each mesh's vertices or rows at a multiple of 16 bytes. A term mesh's mirror keeps its vertices and
            // reads its rows from the slot's buffer, the rows' first at out_word (weights_place).
            words = (words + head_words + uint64_t{elements} * stride_words + 3) & ~uint64_t{3};
            MeshMirror mirror = mesh;
            if (termed) {
                mirror.first_weight = run.out_word / 4u;
            } else {
                mirror.vertex_offset = run.out_word * 4u;
                mirror.base_vertex = 0;
                mirror.normals_offset = mesh.base_vertex * 3u * uint32_t{sizeof(float)};
            }
            mirror.morph = nullptr;
            mirror.vertex_block = mirror.index_block = mirror.weights_block = nullptr;
            ok = ok && s.runs.push_back(run) && s.mirrors.push_back(mirror);
            found = static_cast<uint32_t>(s.runs.size());
        }
        s.draw_mirrors[d] = found;
    }
    const char* problem = ok ? nullptr : "out of memory";
    if (ok && words * 4 > s.capacity) {
        device_->release(s.data);
        s.data = nullptr;
        s.capacity = 0;
        if (words * 4 <= (uint64_t{1} << 30)) {
            const uint32_t capacity = std::bit_ceil(std::max(static_cast<uint32_t>(words * 4), morph_least));
            // A scene of rays, made now or later, skins its morphed draws from it.
            const uint32_t read = rays_capable_ ? gpu::buffer_compute_read : 0u;
            s.data = device_->create_buffer(
                {gpu::buffer_vertex | gpu::buffer_graphics_storage | gpu::buffer_compute_write | read, capacity,
                 "morphed vertices"});
            s.capacity = s.data ? capacity : 0;
        }
        if (!s.data)
            problem = "could not have a buffer";
    }
    if (problem) {
        if (!morph_logged_.exchange(true, std::memory_order_relaxed))
            SL_WARN("render", "the GPU sink could not morph a frame's meshes (%s): they draw as given", problem);
        return;
    }
    for (MeshMirror& mirror : s.mirrors)
        (mirror.layout.weights == key_terms ? mirror.weights : mirror.vertices) = s.data;
    s.count = static_cast<uint32_t>(s.runs.size());
}

void GpuSink::run_morphs(gpu::CommandBuffer* cmd, const Frame& frame) {
    MorphSlot& s = morph_slots_[frame.slot];
    if (!s.count || s.serial == frame.serial)
        return;
    gpu::DebugGroup group(*device_, cmd, "morph_compute");
    const gpu::WriteBufferBinding write{s.data, false};
    gpu::ComputePass* pass = device_->begin_compute_pass(cmd, &write, 1);
    if (!pass) {
        if (!morph_logged_.exchange(true, std::memory_order_relaxed))
            SL_WARN("render", "the GPU sink could not morph a frame's meshes: they draw unmorphed");
        return;
    }
    device_->bind_pipeline(pass, morph_pipeline_);
    gpu::Buffer* bound = nullptr;
    MorphPush push{};
    for (uint32_t r = 0; r < s.count; ++r) {
        const MorphRun& run = s.runs[r];
        if (run.source != bound) {
            device_->bind_storage_buffers(pass, 0, &run.source, 1);
            bound = run.source;
        }
        push.element_count = run.element_count;
        push.stride_words = run.stride_words;
        push.head_words = run.head_words;
        push.position_word = run.position_word;
        push.normal_word = run.normal_word;
        push.out_word = run.out_word;
        push.pair_count = run.pair_count;
        push.flags = run.flags;
        push.normals_from = run.normals_from;
        // A run at no weight but 0 has no pairs: its vertices as given.
        if (run.pair_count)
            std::memcpy(push.pairs, &s.pairs[size_t{run.first_pair} * 2], sizeof(uint32_t) * 2 * run.pair_count);
        // The pairs in whole rows of two.
        const uint32_t size = offsetof(MorphPush, pairs) + (run.pair_count + 1) / 2 * 4u * uint32_t{sizeof(uint32_t)};
        device_->push_uniforms(cmd, gpu::ShaderStage::compute, 0, &push, size);
        device_->dispatch(pass, (morph_threads(run.element_count, run.head_words) + morph_group - 1) / morph_group, 1,
                          1);
    }
    device_->end_compute_pass(pass);
    s.serial = frame.serial;
}

gpu::Buffer* GpuSink::ray_morphs(const Frame& frame) {
    const MorphSlot& s = morph_slots_[frame.slot];
    if (!s.count || !s.data)
        return nullptr;
    for (RayDraw& r : rays_->draws()) {
        const uint32_t run = r.draw < s.draw_mirrors.size() ? s.draw_mirrors[r.draw] : 0u;
        if (!run)
            continue;
        // A term mesh's terms after its vertices' rows; a mesh's vertices from its first word.
        const MorphRun& m = s.runs[run - 1];
        r.morph = RayMorph{m.out_word + m.head_words, m.stride_words, m.position_word};
    }
    return s.data;
}

gpu::CopyPass* GpuSink::worker_pass(WorkerCopy& copy) {
    if (!copy.cmd && (copy.cmd = device_->acquire_command_buffer()))
        copy.pass = device_->begin_copy_pass(copy.cmd);
    return copy.pass;
}

// The frame's own meshes to its slot's buffer, copied ahead of the frame's draws: true once the copy is recorded.
// Preparation worker.
bool GpuSink::upload_frame_meshes(const Frame& frame, WorkerCopy& copy) {
    FrameMeshes& s = frame_meshes_[frame.slot];
    if (s.count == 0)
        return false;
    // Copies work in multiples of 4 bytes; each mesh's data starts at a multiple of 16.
    const uint32_t bytes = (frame.mesh_data_bytes + 3) & ~3u;
    if (auto* mapped = static_cast<uint8_t*>(device_->map(s.transfer, true))) {
        std::memcpy(mapped, frame.mesh_data.data(), frame.mesh_data_bytes);
        std::memset(mapped + frame.mesh_data_bytes, 0, bytes - frame.mesh_data_bytes);
        device_->unmap(s.transfer);
        gpu::CopyPass* pass = worker_pass(copy);
        if (pass && device_->upload(pass, s.transfer, 0, {s.data, 0, bytes}, true))
            return true;
    }
    frame_meshes_lost(frame);
    return false;
}

void GpuSink::frame_meshes_lost(const Frame& frame) {
    frame_meshes_[frame.slot].count = 0;
    if (!frame_mesh_logged_.exchange(true, std::memory_order_relaxed))
        SL_WARN("render", "the GPU sink could not copy a frame's meshes: they are not drawn");
}

// The previous vertices the presenter made for the pair's matched frame meshes, a particle set's records or a
// regrouped 2D mesh's vertices, to the buffer they blend from, ahead of the frame's draws. Once a pair: its later
// presents keep them.
void GpuSink::copy_previous_made(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame) {
    PreviousMade& p = previous_made_;
    if (p.serials[0] == frame.previous_serial && p.serials[1] == frame.serial)
        return;
    p.serials[0] = frame.previous_serial;
    p.serials[1] = frame.serial;
    p.ready = false;
    if (!layer_previous_)
        return;
    // The span of the current frame's data the made vertices cover, in whole words: copies work in multiples of 4.
    const uint8_t* base = layer_current_->mesh_data.data();
    uint32_t first = UINT32_MAX, end = 0;
    const auto blends = [this, &frame](uint32_t i) {
        return frame.frame_mesh_snaps[i] == SL_SNAP_NONE && frame.previous_frame_meshes[i].vertices &&
               made_previous(frame, i);
    };
    const auto bytes = [&frame](uint32_t i) {
        return frame.frame_meshes[i].vertex_count * frame.frame_meshes[i].vertex_stride;
    };
    for (uint32_t i = 0; i < frame.frame_mesh_count; ++i)
        if (blends(i)) {
            const auto at = static_cast<uint32_t>(static_cast<const uint8_t*>(frame.frame_meshes[i].vertices) - base);
            first = std::min(first, at & ~3u);
            end = std::max(end, (at + bytes(i) + 3u) & ~3u);
        }
    if (end == 0)
        return;
    if (end > p.capacity) {
        device_->release(p.data);
        device_->release(p.transfer);
        p.capacity = std::bit_ceil(std::max(end, 64u << 10));
        p.data = device_->create_buffer({gpu::buffer_vertex, p.capacity, "made previous vertices"});
        p.transfer =
            device_->create_transfer_buffer({gpu::TransferUsage::upload, p.capacity, "made previous vertices"});
        if (!p.data || !p.transfer) {
            device_->release(p.data);
            device_->release(p.transfer);
            p = {};
            if (!frame_mesh_logged_.exchange(true, std::memory_order_relaxed))
                SL_WARN("render", "the GPU sink could not have a buffer for made previous vertices: their meshes "
                                  "are drawn unblended");
            return;
        }
    }
    auto* mapped = static_cast<uint8_t*>(device_->map(p.transfer, true));
    if (!mapped)
        return;
    for (uint32_t i = 0; i < frame.frame_mesh_count; ++i)
        if (blends(i))
            std::memcpy(mapped + (static_cast<const uint8_t*>(frame.frame_meshes[i].vertices) - base),
                        frame.previous_frame_meshes[i].vertices, bytes(i));
    device_->unmap(p.transfer);
    if (gpu::CopyPass* pass = device_->begin_copy_pass(cmd)) {
        p.ready = device_->upload(pass, p.transfer, first, {p.data, first, end - first}, true);
        device_->end_copy_pass(pass);
    }
}

// The handle ids of the frame's skinned draws' transforms, each draw's in order, to the slot's buffer, copied ahead of
// the frame's draws: true once the copy is recorded. Preparation worker.
bool GpuSink::upload_refs(const Frame& frame, WorkerCopy& copy) {
    SkinRefs& s = skin_refs_[frame.slot];
    s.count = 0;
    const auto skinned = [&](uint32_t d) { return frame.draw_ok[d] && skinned_key(draw_mirror(frame, d).layout); };
    const bool counts_base = device_->caps().vertex_index_counts_base;
    uint32_t count = 0;
    for (uint32_t d = 0; d < frame.draw_count; ++d)
        if (skinned(d))
            count += frame.draws[d].desc.xform_count + (draw_mirror(frame, d).layout.weights ? 1u : 0u);
    if (count == 0)
        return false;
    const char* problem = nullptr;
    if (s.starts.size() < frame.draw_count && !s.starts.resize(frame.draw_count))
        problem = "out of memory";
    const uint32_t bytes = count * uint32_t{sizeof(uint32_t)};
    if (!problem && bytes > s.capacity) {
        device_->release(s.data);
        device_->release(s.transfer);
        s.capacity = std::bit_ceil(std::max(bytes, 64u << 10));
        s.data = device_->create_buffer({gpu::buffer_graphics_storage, s.capacity, "skin refs"});
        s.transfer = device_->create_transfer_buffer({gpu::TransferUsage::upload, s.capacity, "skin refs"});
        if (!s.data || !s.transfer) {
            device_->release(s.data);
            device_->release(s.transfer);
            s.data = nullptr;
            s.transfer = nullptr;
            s.capacity = 0;
            problem = "could not have a buffer";
        }
    }
    auto* mapped = problem ? nullptr : static_cast<uint32_t*>(device_->map(s.transfer, true));
    if (mapped) {
        uint32_t n = 0;
        for (uint32_t d = 0; d < frame.draw_count; ++d) {
            if (!skinned(d))
                continue;
            const sl_draw_desc& draw = frame.draws[d].desc;
            const MeshMirror& mesh = draw_mirror(frame, d);
            if (mesh.layout.weights)
                mapped[n++] = weights_place(mesh, counts_base);
            s.starts[d] = n;
            for (uint32_t r = 0; r < draw.xform_count; ++r)
                mapped[n++] = draw.xforms[r].id;
        }
        device_->unmap(s.transfer);
        gpu::CopyPass* pass = worker_pass(copy);
        if (pass && device_->upload(pass, s.transfer, 0, {s.data, 0, bytes}, true)) {
            s.count = count;
            return true;
        }
    }
    refs_lost(frame, problem);
    return false;
}

void GpuSink::refs_lost(const Frame& frame, const char* problem) {
    skin_refs_[frame.slot].count = 0;
    if (!skin_logged_.exchange(true, std::memory_order_relaxed))
        SL_WARN("render", "the GPU sink's meshes with joints are not drawn: %s",
                problem ? problem : "their transforms' handles could not be copied");
}

// The transforms of a frame with a skinned draw, and with motion vectors the last present's, to the buffers its
// skinned draws read, ahead of its draws.
void GpuSink::copy_transforms(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current,
                              bool rays) {
    SkinTransforms& t = skin_transforms_;
    t.ready = false;
    t.serial = frame.serial;
    if (skin_refs_[current.slot].count == 0 && !rays)
        return;
    // Each transform's rows, then its normal matrix's; the last present's alone.
    const uint32_t previous_bytes = frame.xform_count * uint32_t{sizeof(sl_mat34)}, bytes = 2 * previous_bytes;
    if (bytes > t.capacity) {
        device_->release(t.data);
        device_->release(t.previous);
        device_->release(t.transfer);
        t.capacity = std::bit_ceil(std::max(bytes, 64u << 10));
        // The ray scene's skinning reads them too.
        t.data = device_->create_buffer(
            {gpu::buffer_graphics_storage | (rays_capable_ ? gpu::buffer_compute_read : 0u), t.capacity, "transforms"});
        if (motion_vectors_)
            t.previous = device_->create_buffer({gpu::buffer_graphics_storage, t.capacity / 2, "previous transforms"});
        t.transfer = device_->create_transfer_buffer(
            {gpu::TransferUsage::upload, t.capacity + (motion_vectors_ ? t.capacity / 2 : 0), "transforms"});
        if (!t.data || (motion_vectors_ && !t.previous) || !t.transfer) {
            device_->release(t.data);
            device_->release(t.previous);
            device_->release(t.transfer);
            t = {};
            if (!skin_logged_.exchange(true, std::memory_order_relaxed))
                SL_WARN("render",
                        "the GPU sink could not have a buffer for transforms: meshes with joints are not drawn");
            return;
        }
    }
    auto* mapped = static_cast<uint8_t*>(device_->map(t.transfer, true));
    if (!mapped)
        return;
    const sl_mat34* normals = frame.normal_xforms ? frame.normal_xforms : frame.xforms;
    for (uint32_t i = 0; i < frame.xform_count; ++i) {
        std::memcpy(mapped + 2 * i * sizeof(sl_mat34), &frame.xforms[i], sizeof(sl_mat34));
        std::memcpy(mapped + (2 * i + 1) * sizeof(sl_mat34), &normals[i], sizeof(sl_mat34));
    }
    if (motion_vectors_)
        std::memcpy(mapped + t.capacity, frame.previous_xforms ? frame.previous_xforms : frame.xforms, previous_bytes);
    device_->unmap(t.transfer);
    if (gpu::CopyPass* pass = device_->begin_copy_pass(cmd)) {
        // Transforms are 48 bytes: copies work in multiples of 4.
        t.ready =
            device_->upload(pass, t.transfer, 0, {t.data, 0, bytes}, true) &&
            (!motion_vectors_ || device_->upload(pass, t.transfer, t.capacity, {t.previous, 0, previous_bytes}, true));
        device_->end_copy_pass(pass);
    }
}

// The main target's views, ahead of present: the mirrors the frame names were written before its submit, and its
// pipelines and samplers were made by it. A frame left unprepared, out of memory, is prepared view by view at
// present instead.
void GpuSink::prepare(const Frame& frame) {
    // Both copies in one submit: each submit has SDL_GPU check every command buffer it has not yet cleaned up.
    WorkerCopy copy;
    const bool meshes = upload_frame_meshes(frame, copy);
    const bool refs = upload_refs(frame, copy);
    if (copy.pass) {
        device_->end_copy_pass(copy.pass);
        if (!device_->submit(copy.cmd)) {
            if (meshes)
                frame_meshes_lost(frame);
            if (refs)
                refs_lost(frame, nullptr);
        }
    } else if (copy.cmd) {
        device_->cancel(copy.cmd);
    }
    // The batches hold pipelines and the main target's samples: a change of the count, which holds the lock alone,
    // forgets them, and the present then prepares the frame's views itself.
    const std::shared_lock<ChangeLock> lock(change_lock_);
    PreparedDraws& out = prepared_[frame.slot];
    out.clear();
    if (!out.view_batch.resize(frame.view_count))
        return;
    for (uint32_t v = 0; v < frame.view_count; ++v) {
        out.view_batch[v] = static_cast<uint32_t>(out.batches.size());
        if (frame.views[v].target == SL_TARGET_MAIN && !prepare_view(frame, v, 0, out))
            return;
    }
    out.serial = frame.serial;
}

bool GpuSink::prepare_view(const Frame& frame, uint32_t v, uint8_t target, PreparedDraws& out) const {
    // Appends a block unless it repeats the last, and sets index to its entry.
    const auto add = [](auto& blocks, const auto& block, uint32_t& index) {
        if ((blocks.empty() || !same_block(blocks.back(), block)) && !blocks.push_back(block))
            return false;
        index = static_cast<uint32_t>(blocks.size() - 1);
        return true;
    };
    // Small stack-local direct-mapped pipeline lookup cache avoids repeated pipeline-table probes when alternating
    // materials within a view.
    struct PipeCacheEntry {
        PipelineKey key;
        gpu::GraphicsPipeline* pipe = nullptr;
    };
    PipeCacheEntry pipe_cache[64];
    uint64_t pipe_cache_mask = 0;
    const auto lookup_pipeline = [&](const PipelineKey& key) -> gpu::GraphicsPipeline* {
        const uint32_t slot = hash_key(key) & 63u;
        if ((pipe_cache_mask >> slot & 1u) && pipe_cache[slot].key == key)
            return pipe_cache[slot].pipe;
        gpu::GraphicsPipeline* p = find_pipeline(key);
        pipe_cache[slot] = {key, p};
        pipe_cache_mask |= uint64_t{1} << slot;
        return p;
    };
    bool last_combiner_stages = false;
    // Batches in a row mostly share their pipelines and samplers, which are slow to look up by key.
    DrawPass last_passes[2];
    gpu::GraphicsPipeline* last_pipelines[2] = {};
    // And each pass's specialized pipeline for the specialization last looked up, 0 for none yet.
    gpu::GraphicsPipeline* last_special[2] = {};
    uint32_t last_own[2] = {};
    uint32_t last_pass_count = 0;
    // And the caster's pipeline last looked up; before any, a key no caster has, its target 0. And the same for the
    // mirrored, the reflects and the surface pass's pipelines.
    PipelineKey last_caster_key, last_blocker_key, last_mirror_key, last_reflect_key, last_surface_key,
        last_zprepass_key, last_soft_key;
    gpu::GraphicsPipeline* last_caster = nullptr;
    gpu::GraphicsPipeline* last_prepass = nullptr;
    gpu::GraphicsPipeline* last_blocker = nullptr;
    gpu::GraphicsPipeline* last_mirror = nullptr;
    gpu::GraphicsPipeline* last_reflect = nullptr;
    gpu::GraphicsPipeline* last_surface = nullptr;
    gpu::GraphicsPipeline* last_zprepass = nullptr;
    gpu::GraphicsPipeline* last_soft = nullptr;
    bool have_last_zprepass = false;
    LastSampler last_sampler;
    const MeshMirror* last_dp_mesh = nullptr;
    const MaterialMirror* last_dp_mat = nullptr;
    bool last_dp_tex = false;
    DrawPass last_dp_passes[2];
    uint32_t last_dp_count = 0;
    uint32_t last_dp_inputs = 0;
    const bool stand_ins = any_stand_in_.load(std::memory_order_acquire); // a texture pack's replacement is in place
    // Whether the view's draws may cast and receive shadows: shadows are on, traced once their scene is (rays_traced),
    // and it is a view of the world.
    const bool is_lights_view = v < frame.view_count && lights_view(frame.views[v]);
    const int known_world = is_lights_view ? 1 : 0;
    const bool is_edges_view = v < frame.view_count && edges_view(frame.views[v]);
    const bool world_view = target == 0 && is_lights_view;
    const bool shadowed = shadow_level_ && (shadow_level_ != shadow_rays || rays_traced()) && world_view;
    // And whether they are drawn in the mirror, or blend it in: reflections are on and it is a view of the world.
    const bool reflecting = reflections_ && world_view;
    const bool probing = (reflections_ || effects_bounce_.load(std::memory_order_relaxed) ||
                          effects_probe_.load(std::memory_order_relaxed)) &&
                         world_view;
    // And whether its batches can be the HUD's, which the main pass draws at the effect point (effects.hpp,
    // hud_at_point): the frame is classed, and it is a view of the main target marked none of SL_VIEW_OVER_SCENE,
    // SL_VIEW_2D and SL_VIEW_SHADOW_MAP. A batch's draws are all the HUD's or none (frame.hpp, batch).
    const bool hud_view = target == 0 && v < frame.view_count && frame.classes.size() >= frame.draw_count &&
                          !(frame.views[v].flags & (SL_VIEW_OVER_SCENE | SL_VIEW_2D | SL_VIEW_SHADOW_MAP));
    const uint32_t* order = frame.order.data();
    for (uint32_t k = frame.view_first[v], end = frame.view_first[v + 1]; k < end; k += frame.batch[k]) {
        // A batch: draws that differ only in their transforms and anchor.
        PreparedBatch* batch = out.batches.emplace_back();
        if (!batch)
            return false;
        // Its first draw that passed the checks stands for it: a draw that failed may name a resource the game
        // thread is replacing.
        uint32_t head = k;
        while (head < k + frame.batch[k] && !frame.draw_ok[order[head]])
            ++head;
        if (head == k + frame.batch[k])
            continue;
        const sl_draw_desc& d = frame.draws[order[head]].desc;
        const MeshMirror& mesh = draw_mirror(frame, order[head]);
        const MaterialMirror& material = materials_[handle_index(d.material.id)];
        if (!mesh.vertices)
            continue;
        // An unseen batch (frame.hpp, batch) is skipped from the main pass, but draws kept off-frustum for shadows,
        // reflections or the 360-degree probe (unseen == 1, not light-only 2) still render into the shadow maps,
        // planar mirror and environment probe so overhead objects (ships, ceilings, bridges, signs) cast shadows and
        // reflect cleanly whenever unblocked.
        const bool unseen = frame.unseen[order[head]] != 0;
        const bool probe_seen = frame.unseen[order[head]] <= 1;
        const bool keep_shadow = shadowed && (casts(frame, order[head], mesh, material, UINT32_MAX, known_world) ||
                                              blocks(frame, order[head], mesh, material, UINT32_MAX, known_world));
        const bool keep_mirror =
            probing && probe_seen && mirrored(frame, order[head], mesh, material, true, known_world);
        if (unseen && !keep_shadow && !keep_mirror)
            continue;
        const TextureMirror* texture = material.combiner ? nullptr : draw_texture(d, mesh);
        SamplerSet set;
        if (texture) {
            const TextureBinding binding = texture_binding(*texture, d.textures[0].sampler, last_sampler, stand_ins);
            set.textures[0] = texture;
            set.samplers[0] = binding.sampler;
            set.copy_linear[0] = binding.copy_linear;
            set.count = 1;
            set.replaced = binding.stand_in == stand_in_pack || binding.stand_in == stand_in_pack_levels ? 1u : 0u;
            set.levels = binding.stand_in == stand_in_levels ? 1u : 0u;
            if (!set.samplers[0])
                continue;
        }
        uint32_t sizes[SL_DRAW_MAX_TEXTURES] = {};
        uint32_t swizzles = 0;
        if (material.combiner && !combiner_bindings(d, set, sizes, swizzles, last_sampler, stand_ins))
            continue;
        // The material's specialized pipelines draw once each of its passes' is made; until then, and with
        // specialized shaders off, the general ones. The batch receives the added lights and shadows, and casts, as
        // its first draw does.
        const bool is_sky = order[head] < frame.classes.size() && frame.classes[order[head]].cls == SL_DRAW_CLASS_SKY;
        const uint32_t own = own_pipeline(
            d, mesh, material, receives_lights(frame, order[head], mesh, material, UINT32_MAX, known_world),
            shadowed ? receives_shadows(frame, order[head], mesh, material, UINT32_MAX, known_world) : 0u,
            is_edges_view, UINT32_MAX, false, is_sky);
        bool specialized = own != 0;
        DrawPass passes[2];
        uint32_t pass_count = 0;
        const bool textured = texture != nullptr;
        if (&mesh == last_dp_mesh && &material == last_dp_mat && textured == last_dp_tex) {
            pass_count = last_dp_count;
            passes[0] = last_dp_passes[0];
            if (pass_count == 2)
                passes[1] = last_dp_passes[1];
        } else {
            pass_count = draw_passes(mesh, material, textured, passes);
            last_dp_mesh = &mesh;
            last_dp_mat = &material;
            last_dp_tex = textured;
            last_dp_count = pass_count;
            last_dp_inputs = material.combiner ? combiner_inputs(mesh.layout, material.texgen_count, material.projected,
                                                                 material.channel_count)
                                               : 0u;
            last_dp_passes[0] = passes[0];
            if (pass_count == 2)
                last_dp_passes[1] = passes[1];
        }
        for (uint32_t p = 0; p < pass_count; ++p) {
            passes[p].key.target = target;
            const bool key_changed = p >= last_pass_count || !(passes[p].key == last_passes[p].key);
            if (key_changed) {
                last_passes[p] = passes[p];
                last_pipelines[p] = nullptr;
                last_own[p] = 0;
            }
            if (own && (key_changed || own != last_own[p])) {
                last_special[p] = lookup_pipeline(specialized_key(passes[p].key, own));
                last_own[p] = own;
            }
            specialized = specialized && own != 0 && last_special[p] != nullptr;
        }
        if (!specialized) {
            for (uint32_t p = 0; p < pass_count; ++p)
                if (!last_pipelines[p])
                    last_pipelines[p] = lookup_pipeline(passes[p].key);
        }
        last_pass_count = pass_count;
        gpu::GraphicsPipeline* const* const taken = specialized ? last_special : last_pipelines;
        // A reflective draw's first pass blends the mirror in once its reflects pipeline is made; until then it draws
        // as it would without.
        uint32_t reflects = reflects_none;
        if (reflecting && specialized && !unseen) {
            reflects = reflect_blend(frame, order[head], mesh, material, passes[0].key, known_world);
            if (reflects != reflects_none) {
                const PipelineKey key = specialized_key(passes[0].key, own | reflects << own_reflects_shift);
                if (!(key == last_reflect_key)) {
                    last_reflect_key = key;
                    last_reflect = lookup_pipeline(key);
                }
                if (!last_reflect)
                    reflects = reflects_none;
            }
        }
        bool soft_particle = false;
        bool effect_probe = false;
        bool effect_csm = false;
        bool use_effects_hdr = false;
        uint8_t special_shadow_bits = 0;
        uint8_t chosen_ebits = 0;
        bool use_effect_pipe = false;
        if (reflects == reflects_none && specialized && !unseen && !(own & own_shadows) && pass_count == 1) {
            const uint8_t ebits = effect_pipeline_bits(frame, order[head], mesh, material, passes[0].key, known_world,
                                                       UINT32_MAX, shadowed ? shadow_level_ : 0u);
            const uint8_t sbits =
                ebits != 0 ? uint8_t{0}
                           : sky_pipeline_bits(frame, order[head], mesh, material, passes[0].key, known_world);
            const uint8_t bits_use = ebits != 0 ? ebits : sbits;
            if (bits_use != 0) {
                const uint8_t efx = ebits != 0 ? static_cast<uint8_t>(ebits & key_effect_fx_mask) : uint8_t{0};
                const bool non_sub_fx = efx != 0 && (ebits & key_effect_subtractive) == 0;
                const bool want_hdr =
                    non_sub_fx && effects_hdr_on_ && effects_debug_view_.load(std::memory_order_acquire) != 1u;
                PipelineKey key = specialized_key(passes[0].key, own);
                if (key.target == 0) {
                    key.shadows = bits_use;
                    if (want_hdr)
                        key.target = effects_hdr_target;
                }
                if (!(key == last_soft_key)) {
                    last_soft_key = key;
                    last_soft = lookup_pipeline(key);
                }
                if (last_soft != nullptr) {
                    use_effect_pipe = true;
                    special_shadow_bits = bits_use;
                    chosen_ebits = ebits;
                    if (ebits != 0) {
                        soft_particle = efx == 0 || (ebits & key_effect_soft_depth) != 0;
                        effect_probe = non_sub_fx;
                        effect_csm = ((ebits & key_effect_shadow_mask) >> key_effect_shadow_shift) == 1u;
                        use_effects_hdr = want_hdr;
                    }
                }
            }
        }
        if (use_effects_hdr) {
            for (uint32_t t = 0; t < set.count; ++t) {
                if (!set.textures[t] || ((set.replaced >> t) & 1u) != 0)
                    continue;
                if (has_effect_dequant(*set.textures[t])) {
                    set.effect_dequant |= 1u << t;
                    swizzles &= ~(3u << (2u * t));
                }
            }
        }
        gpu::GraphicsPipeline* const pipelines[2] = {
            reflects != reflects_none ? last_reflect : (use_effect_pipe ? last_soft : taken[0]),
            pass_count == 2 ? taken[1] : nullptr};
        if (!pipelines[0] || (pass_count == 2 && !pipelines[1]))
            continue;
        uint32_t uniforms = 0, samplers = 0;
        bool ranged = false;
        if (material.combiner) {
            CombinerUniforms fs;
            const bool need_stages = !specialized;
            constexpr size_t header_bytes = offsetof(CombinerUniforms, stages);
            std::memset(&fs, 0, need_stages ? sizeof(CombinerUniforms) : header_bytes);
            fs.stage_count = material.stage_count;
            fs.inputs = last_dp_inputs;
            fs.swap = material.swap;
            fs.swizzles = swizzles;
            fs.alpha_cutoff = material.alpha_cutoff;
            fs.alpha_test = material.alpha_test;
            for (uint32_t t = 0; t < d.texture_count; ++t)
                fs.lod_bias[t] = texture_bias(d.textures[t].sampler.lod_bias);
            fs.fog = material.fog | (passes[0].constant ? 1u << 12 : 0u);
            fs.depth_texture = material.depth_texture;
            fs.indirect_count = material.indirect_count;
            if (material.indirect_count)
                std::memcpy(fs.indirects, material.indirects, material.indirect_count * sizeof(fs.indirects[0]));
            if (d.texture_count)
                std::memcpy(fs.texture_size, sizes, d.texture_count * sizeof(fs.texture_size[0]));
            if (d.combiner_params) {
                set_params(fs, *d.combiner_params);
                ranged = true;
            }
            if (reflects != reflects_none) {
                const DrawClass& c = frame.classes[order[head]];
                fs.reflect_strength = c.strength;
                // Sharp liquids (SL_DRAW_CLASS_WATER, rough == 0) set the upper 16 bits of reflect_shine to 1.0 so
                // reflected() applies physical water optics and game-driven ripple glints while flat glass mirrors
                // keep 0. Metallic surfaces carry their peak Fresnel reflectance in reflect_shine.
                const float rough = c.cls == SL_DRAW_CLASS_WATER && c.rough == 0
                                        ? 1.0f
                                        : reflective_roughness(c.rough, c.plane, c.shine[0]);
                const float shine_f0 = c.shine[0] != 0
                                           ? static_cast<float>(std::max({c.shine[1], c.shine[2], c.shine[3]})) / 255.0f
                                           : 0.0f;
                fs.reflect_shine = reflect_shine(std::max(c.f0, shine_f0), rough);
            } else if (use_effect_pipe && chosen_ebits != 0 && (chosen_ebits & key_effect_fx_mask) != 0 &&
                       order[head] < frame.classes.size()) {
                const DrawClass& c = frame.classes[order[head]];
                const float wm = world_meter_ > 0.0f ? world_meter_ : 1.0f;
                fs.reflect_strength =
                    c.effect_radius > 0.0f ? std::clamp(c.effect_radius, 0.15f * wm, 1.2f * wm) : 0.45f * wm;
                uint32_t packed = 0;
                uint32_t scale_x_q3 = 8u; // 1.0x in u5.3 fixed point (physical / logical)
                uint32_t scale_y_q3 = 8u;
                bool have_phys_scale = false;
                for (uint32_t t = 0; t < set.count; ++t) {
                    const TextureMirror* tm = set.textures[t];
                    if (!tm)
                        continue;
                    const bool is_rep = ((set.replaced >> t) & 1u) != 0;
                    if (!have_phys_scale) {
                        have_phys_scale = true;
                        if (is_rep) {
                            const uint32_t ps =
                                std::atomic_ref<uint32_t>(tm->pack_size).load(std::memory_order_acquire);
                            const uint32_t lw = tm->size & 0xFFFFu, lh = tm->size >> 16u;
                            const uint32_t pw = ps & 0xFFFFu, ph = ps >> 16u;
                            if (lw > 0 && lh > 0 && pw > 0 && ph > 0) {
                                scale_x_q3 = static_cast<uint32_t>(std::clamp(
                                    std::lround(8.0 * static_cast<double>(pw) / static_cast<double>(lw)), 1l, 255l));
                                scale_y_q3 = static_cast<uint32_t>(std::clamp(
                                    std::lround(8.0 * static_cast<double>(ph) / static_cast<double>(lh)), 1l, 255l));
                            }
                        }
                    }
                    if ((packed & (1u << 25u)) == 0) {
                        uint32_t s = is_rep ? std::atomic_ref<uint32_t>(tm->pack_effect_stats_packed)
                                                  .load(std::memory_order_acquire)
                                            : 0u;
                        if ((s & (1u << 25u)) == 0)
                            s = std::atomic_ref<uint32_t>(tm->effect_stats_packed).load(std::memory_order_acquire);
                        if ((s & (1u << 25u)) != 0)
                            packed = s;
                    }
                }
                // Bits 8..15 and 16..23 carry physical-to-logical texture scale (u5.3, 8 = 1.0x) for
                // sample_effect_bicubic.
                packed = (packed & ~0x00FFFF00u) | (scale_x_q3 << 8u) | (scale_y_q3 << 16u);
                const uint32_t hint = (d.flags & SL_DRAW_EFFECT_HINT_MASK) >> 9u;
                const uint8_t pm = effect_premul_mode(material.blend, material.equation);
                const bool is_add = pm != 0;
                const bool src_one = pm == 2u || (material.blend == SL_BLEND_CUSTOM &&
                                                  material.equation.color_src == SL_BLEND_FACTOR_ONE);
                packed |= (hint & 3u) << 26u;
                if (is_add)
                    packed |= 1u << 28u;
                if (src_one)
                    packed |= 1u << 29u;
                if (c.effect_fx == effect_fx_emissive && c.reason != static_cast<uint8_t>(ClassReason::frame_mesh) &&
                    c.reason != static_cast<uint8_t>(ClassReason::particles))
                    packed |= 1u << 30u;
                fs.reflect_shine = packed;
            }
            if (need_stages && material.stage_count)
                std::memcpy(fs.stages, material.stages, material.stage_count * sizeof(fs.stages[0]));
            const size_t cmp_bytes = need_stages ? sizeof(CombinerUniforms) : header_bytes;
            const bool same_last = !out.combiner.empty() && (!need_stages || last_combiner_stages) &&
                                   std::memcmp(&out.combiner.back(), &fs, cmp_bytes) == 0;
            if (!same_last) {
                CombinerUniforms* dst = out.combiner.emplace_back();
                if (!dst)
                    return false;
                std::memcpy(dst, &fs, cmp_bytes);
                last_combiner_stages = need_stages;
            }
            uniforms = static_cast<uint32_t>(out.combiner.size() - 1);
        } else {
            const DrawUniforms plain = {{d.color.x, d.color.y, d.color.z, d.color.w},
                                        material.alpha_cutoff,
                                        texture ? texture_bias(d.textures[0].sampler.lod_bias) : 0.0f,
                                        texture && !set.replaced && !set.effect_dequant ? texture->swizzle
                                                                                        : uint32_t{swizzle_rgba},
                                        target ? 1u : samples_};
            if (!add(out.plain, plain, uniforms))
                return false;
        }
        if (set.count && !add(out.sampler_sets, set, samplers))
            return false;
        batch->pipelines[0] = pipelines[0];
        batch->pipelines[1] = pipelines[1];
        batch->mesh = &mesh;
        batch->generates = generates(mesh, material) ? &material : nullptr;
        batch->uniforms = uniforms;
        batch->samplers = samplers;
        batch->first = d.range.first;
        batch->elements = d.range.count ? d.range.count : mesh.elements - d.range.first; // checked at submit
        const bool alpha_tested =
            material.alpha_cutoff > 0.0f || ((material.alpha_test >> 24) != 0 &&
                                             !(((material.alpha_test >> 6) & 3u) == SL_AOP_AND &&
                                               (material.alpha_test & 7u) == SL_ALPHA_COMPARE_ALWAYS &&
                                               ((material.alpha_test >> 3) & 7u) == SL_ALPHA_COMPARE_ALWAYS) &&
                                             !(((material.alpha_test >> 6) & 3u) == SL_AOP_OR &&
                                               ((material.alpha_test & 7u) == SL_ALPHA_COMPARE_ALWAYS ||
                                                ((material.alpha_test >> 3) & 7u) == SL_ALPHA_COMPARE_ALWAYS)));
        bool effective_alpha_tested = alpha_tested;
        if (alpha_tested && material.blend == SL_BLEND_OPAQUE && material.rays.followed) {
            const uint32_t slot = cutout_slot(material.rays, d, mesh.layout.uv_format != no_uv);
            CutoutMask mask{};
            const CutoutMask* mask_ptr = nullptr;
            if (slot != CutoutRecipe::none) {
                const uint32_t tid = d.textures[slot].texture.id;
                if (tid && handle_index(tid) < textures_.size()) {
                    const TextureMirror& tm = textures_[handle_index(tid)];
                    if (tm.id == tid && tm.texture) {
                        mask.kind = (tm.copy_target || ((set.replaced >> slot) & 1u) != 0) ? CutoutMaskKind::unknown
                                                                                           : tm.alpha_kind;
                        mask_ptr = &mask;
                    }
                }
            }
            const CutoutMeshFacts mf{mesh.layout.uv_format != no_uv, mesh.layout.color_format != no_color,
                                     mesh.layout.color1_format != no_color};
            if (cutout_draw_cover(material.rays, d, mf, mask_ptr, false, mesh.alpha_solid) == RayCover::cutout_whole)
                effective_alpha_tested = false;
        }
        batch->blended = material.blend != SL_BLEND_OPAQUE;
        batch->soft_particle = soft_particle;
        batch->effect_probe = effect_probe;
        batch->effects_hdr = use_effects_hdr;
        batch->cull = material.cull;
        const uint32_t depth_cmp = material.depth >> depth_compare_shift;
        const bool want_opaque_depth = target == 0 && !batch->blended && !use_effects_hdr && pass_count == 1 &&
                                       !unseen && !effective_alpha_tested &&
                                       !(material.depth & (SL_MATERIAL_NO_DEPTH_WRITE | SL_MATERIAL_NO_DEPTH_TEST)) &&
                                       !(material.writes & SL_MATERIAL_NO_COLOR_WRITE) &&
                                       (depth_cmp == SL_DEPTH_LEQUAL || depth_cmp == SL_DEPTH_LESS) &&
                                       material.depth_texture == 0 && material.depth_offset == 0.0f && !is_edges_view &&
                                       mesh.layout.primitive == SL_PRIMITIVE_TRIANGLES && mesh.layout.vertex_blend <= 1;
        batch->zprepass_pipe = nullptr;
        if (want_opaque_depth && depth_cmp == SL_DEPTH_LESS) {
            PipelineKey eq =
                specialized ? specialized_key(passes[0].key,
                                              reflects != reflects_none ? own | reflects << own_reflects_shift : own)
                            : passes[0].key;
            if (specialized && use_effect_pipe && eq.target == 0)
                eq.shadows = special_shadow_bits;
            eq.depth = static_cast<uint8_t>(SL_DEPTH_LEQUAL << depth_compare_shift);
            if (!have_last_zprepass || !(eq == last_zprepass_key)) {
                last_zprepass_key = eq;
                last_zprepass = lookup_pipeline(eq);
                have_last_zprepass = true;
            }
            batch->zprepass_pipe = last_zprepass;
            batch->opaque_depth = batch->zprepass_pipe != nullptr;
        } else {
            batch->opaque_depth = want_opaque_depth;
        }
        batch->depth_offset = material.depth_offset;
        batch->pass_count = static_cast<uint8_t>(pass_count);
        batch->combiner = material.combiner;
        batch->constant = passes[0].constant;
        batch->has_samplers = set.count != 0;
        batch->ranged = ranged;
        batch->specialized = specialized;
        batch->unspecialized = specialized_ && material.combiner && !specialized;
        batch->made_normals = specialized && (own & own_made_normals) != 0;
        batch->receives = specialized && ((own & own_shadows) != 0 || effect_csm);
        batch->hud = hud_view && frame.classes[order[head]].cls == SL_DRAW_CLASS_HUD;
        batch->unseen = unseen;
        batch->shadow_textured = alpha_tested;
        if (shadowed && own && pass_count == 1 && casts(frame, order[head], mesh, material, UINT32_MAX, known_world)) {
            const bool sky_caster = frame.classes[order[head]].sky_casts != 0;
            const PipelineKey key = sky_caster ? caster_key(passes[0].key, own) : world_caster_key(passes[0].key, own);
            if (!(key == last_caster_key)) {
                last_caster_key = key;
                last_caster = lookup_pipeline(key);
            }
            batch->casts = true;
            batch->sky_casts = sky_caster;
            batch->caster = last_caster;
        } else if (shadowed && own && pass_count == 1 &&
                   blocks(frame, order[head], mesh, material, UINT32_MAX, known_world)) {
            const PipelineKey key = blocker_key(passes[0].key, own);
            if (!(key == last_blocker_key)) {
                last_blocker_key = key;
                last_blocker = lookup_pipeline(key);
                last_prepass = lookup_pipeline(prepass_key(passes[0].key, own));
            }
            batch->blocks = true;
            batch->prepass = last_prepass;
            batch->blocker = last_blocker;
        }
        batch->reflects = static_cast<uint8_t>(reflects);
        if (reflects != reflects_none) {
            const PipelineKey key = surface_key(passes[0].key, own, reflects);
            if (!(key == last_surface_key)) {
                last_surface_key = key;
                last_surface = lookup_pipeline(key);
            }
            batch->surface = last_surface;
        }
        if (probing && probe_seen && mirrored(frame, order[head], mesh, material, true, known_world)) {
            const uint32_t mirror = mirror_own(d, mesh, material);
            const PipelineKey key = mirrored_key(passes[0].key, mirror);
            if (!(key == last_mirror_key)) {
                last_mirror_key = key;
                last_mirror = lookup_pipeline(key);
            }
            // Allow both off-frustum overhead geometry (unseen == 1) and other flat planes (upper bridges, roofs,
            // overhangs) into the planar mirror; the oblique clip plane clips geometry coplanar with the mirror plane.
            batch->mirrors = reflecting && probe_seen;
            batch->probe = true;
            batch->sky = order[head] < frame.classes.size() && frame.classes[order[head]].cls == SL_DRAW_CLASS_SKY;
            batch->mirrored = last_mirror;
            batch->mirror_normals = (mirror & own_made_normals) != 0;
        }
    }
    return true;
}

bool GpuSink::clear_target() {
    gpu::CommandBuffer* cmd = device_->acquire_command_buffer();
    if (!cmd)
        return false;
    gpu::RenderPassDesc pass{};
    pass.color[0] = main_attachment(color_, color_ms_, gpu::LoadOp::clear, false, false, {0.0f, 0.0f, 0.0f, 1.0f});
    pass.color_count = 1;
    if (motion_)
        pass.color[pass.color_count++] = main_attachment(motion_, motion_ms_, gpu::LoadOp::clear, false, false, {});
    if (depth_color_ms_)
        pass.color[pass.color_count++] = depth_color_attachment(gpu::LoadOp::clear, false, false);
    if (cover_)
        pass.color[pass.color_count++] = main_attachment(cover_, cover_ms_, gpu::LoadOp::clear, false, false, {});
    pass.depth.texture = depth_;
    pass.depth.load = gpu::LoadOp::clear;
    pass.depth.store = gpu::StoreOp::store;
    pass.depth.stencil_load = gpu::LoadOp::dont_care;
    pass.depth.stencil_store = gpu::StoreOp::dont_care;
    pass.depth.clear_depth = 1.0f;
    gpu::RenderPass* rp = device_->begin_render_pass(cmd, pass);
    if (!rp) {
        device_->cancel(cmd);
        return false;
    }
    device_->end_render_pass(rp);
    return device_->submit(cmd);
}

// Each checks against the other's pending value, which the same present applies. While the target follows a
// window, the window and its settings decide both.
sl_result GpuSink::set_scale(uint32_t scale) {
    if (following())
        return SL_ERROR_BUSY;
    const uint32_t display = pending_display_ ? pending_display_ : display_width_;
    if (scale == 0 || scale > max_scale || display * scale > max_size || height_ * scale > max_size)
        return SL_ERROR_INVALID_ARGUMENT;
    pending_scale_ = scale;
    return SL_OK;
}

sl_result GpuSink::set_aspect(uint32_t width, uint32_t height) {
    if (following())
        return SL_ERROR_BUSY;
    const uint64_t display = display_width(width_, height_, width, height);
    if ((width == 0) != (height == 0) || display * (pending_scale_ ? pending_scale_ : scale_) > max_size)
        return SL_ERROR_INVALID_ARGUMENT;
    pending_display_ = static_cast<uint32_t>(display);
    shown_columns_.store(pending_display_, std::memory_order_release);
    return SL_OK;
}

// A checked count (valid_samples). While the target follows a window, its sonar.video.msaa decides it.
sl_result GpuSink::set_samples(uint32_t samples) {
    if (following())
        return SL_ERROR_BUSY;
    pending_samples_ = std::max(samples, 1u);
    return SL_OK;
}

sl_result GpuSink::set_ui_scale(uint32_t percent) {
    if (following())
        return SL_ERROR_BUSY;
    if (percent < min_ui_scale || percent > max_ui_scale)
        return SL_ERROR_INVALID_ARGUMENT;
    asked_ui_scale_ = percent;
    return SL_OK;
}

uint32_t GpuSink::window_columns(uint32_t width, uint32_t height, bool widescreen) const {
    const uint64_t asked = widescreen ? display_width(width_, height_, width, height) : width_;
    return static_cast<uint32_t>(std::min<uint64_t>(asked, widest(1)));
}

float GpuSink::widening() const {
    WindowDisplay display{};
    const uint32_t columns = window_display(&display)
                                 ? window_columns(display.width, display.height, display.widescreen)
                                 : shown_columns_.load(std::memory_order_acquire);
    return static_cast<float>(columns) / static_cast<float>(width_);
}

void GpuSink::follow(const WindowSystem::Followed& window, uint32_t* scale, uint32_t* display_width,
                     TargetSize* target) const {
    if (!window.width || !window.height)
        return;
    // The largest scale at which the logical size fits. init() checked the logical size, so it is at least 1.
    const uint32_t most = std::min({max_scale, max_size / width_, max_size / height_});
    const uint32_t display = window_columns(window.width, window.height, window.widescreen);
    // The render scale setting, the smallest that covers the letterbox, or supersampling's multiple of that, which
    // gives way while the display's columns do not fit a target at it.
    *scale = window_scale(height_, letterbox(display, height_, window.width, window.height).height, window.render_scale,
                          window.supersampling, most, max_size / display);
    // The scale is kept and the aspect gives way: the window's letterbox shows bars beside a narrower target.
    *display_width = std::min(display, widest(*scale));
    // At the render scale 0, or with supersampling, the window's box or a whole multiple of it; at a render scale
    // set, and while the goldens library holds it, the whole scale's.
    const bool whole =
        (window.render_scale && window.supersampling <= 1) || hold_whole_scale_.load(std::memory_order_relaxed);
    *target = whole
                  ? TargetSize{*display_width * *scale, height_ * *scale}
                  : followed_target(*display_width, height_, window.width, window.height, window.supersampling, *scale);
}

bool GpuSink::apply_target(uint32_t scale, uint32_t display_width, uint32_t target_width, uint32_t target_height,
                           uint32_t asked_samples, gpu::Format format, bool asked_covers, bool asked_effects_hdr) {
    // An ask the target has not taken yet gives the count the GPU can, said once: the ask is kept below. So does a
    // format it has not taken.
    const bool reformatted = format != color_format_;
    uint32_t samples = samples_;
    if (asked_samples != asked_samples_ || reformatted) {
        samples = supported_samples(asked_samples, format);
        if (samples != asked_samples)
            SL_WARN("render", "the GPU cannot draw %u samples a pixel: the GPU sink draws %u", asked_samples, samples);
    }
    const uint32_t old_samples = samples_;
    const gpu::Format old_format = color_format_;
    const bool old_covers = covers_;
    const bool old_effects_hdr = effects_hdr_on_;
    const bool covers = asked_covers && can_cover(samples);
    const bool effects_hdr = asked_effects_hdr && can_effects_hdr(samples);
    const bool resampled = samples != old_samples;
    const bool remade = resampled || reformatted || covers != old_covers ||
                        effects_hdr != old_effects_hdr; // what bakes them is made again
    if (!remade && scale == scale_ && display_width == display_width_ && target_width == target_width_ &&
        target_height == target_height_) {
        asked_samples_ = asked_samples; // the count and size the target has: nothing is made again
        asked_covers_ = asked_covers;
        asked_effects_hdr_ = asked_effects_hdr;
        return true;
    }
    // A change of the count or the format waits for the submit and the preparation that are running, and holds off
    // the next ones until what bakes them is made again. A change of size alone touches nothing of theirs.
    std::unique_lock<ChangeLock> lock(change_lock_, std::defer_lock);
    if (remade) {
        lock.lock();
        if (resampled)
            use_samples(samples);
        color_format_ = format;
        covers_ = covers;
        effects_hdr_on_ = effects_hdr;
    }
    const Targets old = targets();
    Targets made;
    gpu::GraphicsPipeline* clears[clear_kinds] = {};
    bool ok = create_targets(target_width, target_height, made);
    for (uint32_t k = 0; ok && remade && k < clear_kinds; ++k)
        ok = (clears[k] = create_clear_pipeline(static_cast<ClearKind>(k), color_format_, true)) != nullptr;
    if (ok) {
        set_targets(made);
        ok = clear_target();
    }
    if (!ok) {
        set_targets(old);
        release(made);
        for (gpu::GraphicsPipeline* clear : clears)
            device_->release(clear);
        if (resampled)
            use_samples(old_samples);
        color_format_ = old_format;
        covers_ = old_covers;
        effects_hdr_on_ = old_effects_hdr;
        SL_ERROR("render",
                 "the GPU cannot make a target of %u x %u with %u samples a pixel: it stays at %u x %u with %u",
                 target_width, target_height, samples, target_width_, target_height_, old_samples);
        return false;
    }
    release(old);
    // The new target is cleared whole: no pass drawn into a window's image stands for it, and the image's depth
    // is made again at its next size.
    device_->release(image_depth_);
    image_depth_ = nullptr;
    image_depth_width_ = image_depth_height_ = 0;
    main_stale_ = false;
    if (remade) {
        for (uint32_t k = 0; k < clear_kinds; ++k) {
            device_->release(clear_pipelines_[k]);
            clear_pipelines_[k] = clears[k];
        }
        // The drawn region's copies are in the target's format.
        if (reformatted)
            for (Crop& c : crops_) {
                device_->release(c.texture);
                c = {};
            }
        remake_pipelines();
        // A frame prepared before holds the old pipelines and the old count: its present prepares its views again,
        // and the templates are recorded again.
        for (PreparedDraws& prepared : prepared_)
            prepared.serial = 0;
        ++pair_generation_;
        shown_samples_.store(samples, std::memory_order_relaxed);
        lock.unlock();
        // The specialized pipelines are made again in the background: the general ones draw until then.
        queue_specialized(requeued_);
    }
    asked_samples_ = asked_samples;
    asked_covers_ = asked_covers;
    asked_effects_hdr_ = asked_effects_hdr;
    if (scale != scale_) {
        copy_scale_.store(scale, std::memory_order_release);
        rescaled_.store(true, std::memory_order_release);
    }
    scale_ = scale;
    display_width_ = display_width;
    target_width_ = target_width;
    target_height_ = target_height;
    ceiling_ = draw_scale_ceiling(display_width, height_, target_width, target_height);
    drawn_scale_ = ceiling_; // cleared whole
    // The present that asked for the target publishes its layout, with the 2D's place this display gives.
    if (WindowSystem* windows = window_system())
        windows->set_gpu_image(device_, color_, overlay());
    return true;
}

void GpuSink::draw_clear(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, gpu::GraphicsPipeline* pipeline, float depth,
                         const sl_vec4& color) {
    device_->bind_pipeline(pass, pipeline);
    const float vs[4] = {std::isnan(depth) ? 1.0f : std::clamp(depth, 0.0f, 1.0f), 0.0f, 0.0f, 0.0f};
    const float fs[4] = {color.x, color.y, color.z, color.w};
    device_->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, vs, sizeof vs);
    device_->push_uniforms(cmd, gpu::ShaderStage::fragment, 0, fs, sizeof fs);
    device_->draw(pass, 3, 1, 0, 0);
}

// The pixels of a scissor whose centers a viewport covers: from the first center on or past its left and top edges
// to the last before its right and bottom, as a triangle's edges along them cover. Empty when none.
static gpu::Rect covered_pixels(const gpu::Viewport& vp, const gpu::Rect& scissor) {
    // Clamped before the cast, which is undefined past int64_t; past int32_t the scissor decides.
    const auto first = [](double edge) {
        return static_cast<int64_t>(std::clamp(std::ceil(edge - 0.5), -0x1p32, 0x1p32));
    };
    const int64_t x0 = std::max<int64_t>(scissor.x, first(vp.x));
    const int64_t y0 = std::max<int64_t>(scissor.y, first(vp.y));
    const int64_t x1 = std::min<int64_t>(int64_t{scissor.x} + scissor.width, first(double{vp.x} + vp.width));
    const int64_t y1 = std::min<int64_t>(int64_t{scissor.y} + scissor.height, first(double{vp.y} + vp.height));
    return {static_cast<int32_t>(x0), static_cast<int32_t>(y0), static_cast<int32_t>(std::max<int64_t>(x1 - x0, 0)),
            static_cast<int32_t>(std::max<int64_t>(y1 - y0, 0))};
}

gpu::Rect GpuSink::columns(const Place& at, const Mapping& map, int64_t x0, int64_t y0, int64_t x1, int64_t y1) const {
    const PixelRect r = placed_rect(display(ui_scale_), at, map, x0, y0, x1, y1);
    return {static_cast<int32_t>(r.x), static_cast<int32_t>(r.y), static_cast<int32_t>(r.width),
            static_cast<int32_t>(r.height)};
}

void GpuSink::apply_columns(Mat44& clip, const DrawPlace& to) {
    if (to.stretched)
        return;
    for (int c = 0; c < 4; ++c)
        clip.m[0][c] = to.a * clip.m[0][c] + to.b * clip.m[3][c];
    if (!to.rows)
        return;
    for (int c = 0; c < 4; ++c)
        clip.m[1][c] = to.s * clip.m[1][c] + to.r * clip.m[3][c];
}

DrawUniforms GpuSink::plain_block(const PreparedDraws& prepared, uint32_t uniforms, const sl_draw_desc* blended) {
    DrawUniforms plain = prepared.plain[uniforms];
    if (blended) {
        plain.color[0] = blended->color.x;
        plain.color[1] = blended->color.y;
        plain.color[2] = blended->color.z;
        plain.color[3] = blended->color.w;
    }
    return plain;
}

CombinerUniforms GpuSink::combiner_block(const PreparedDraws& prepared, uint32_t uniforms, const sl_draw_desc* blended,
                                         bool constant, bool ranged, uint32_t dither, const ViewArea& area,
                                         const Mapping& map) const {
    CombinerUniforms fs = prepared.combiner[uniforms];
    if (blended && blended->combiner_params)
        set_params(fs, *blended->combiner_params);
    fs.fog = (fs.fog & ~(1u << 12)) | (constant ? 1u << 12 : 0u) | dither;
    if (ranged) {
        fs.fog_range_center = static_cast<float>(map_column(area.at, map, fs.fog_range_center));
        fs.fog_range_scale = 2.0f / area.range_width;
    }
    return fs;
}

GpuSink::PairKey GpuSink::pair_key(const sl_resolved_frame& frame, const Mapping& map, uint8_t format) const {
    PairKey k;
    k.serial = frame.serial;
    k.previous_serial = frame.previous_serial;
    k.generation = pair_generation_;
    k.map = map;
    k.width = width_;
    k.height = height_;
    k.display_width = display_width_;
    k.ui_scale = ui_scale_;
    k.draw_scale = draw_scale_;
    k.scale = scale_;
    k.ceiling = ceiling_;
    k.target_width = target_width_;
    k.target_height = target_height_;
    k.view_count = frame.view_count;
    k.format = format;
    k.motion = motion_ && format == 0;
    k.blends = frame.draw_blends != nullptr;
    return k;
}

bool GpuSink::reserve_transforms(uint32_t count) {
    Blending& b = blending_;
    const uint64_t bytes = uint64_t{count} * 2 * sizeof(sl_mat34);
    if (bytes <= b.capacity)
        return true;
    const auto fail = [&b](const char* problem) {
        if (!b.logged)
            SL_WARN("render", "the GPU sink's blend between ticks cannot run: %s; frames are not drawn", problem);
        b.logged = true;
        return false;
    };
    if (bytes > most_records)
        return fail("a frame has more transforms than 128 MiB hold");
    const uint32_t capacity = std::bit_ceil(std::max(static_cast<uint32_t>(bytes), 64u << 10));
    constexpr uint32_t usage = gpu::buffer_graphics_storage | gpu::buffer_compute_read | gpu::buffer_compute_write;
    gpu::Buffer* made[2] = {device_->create_buffer({usage, capacity, "blended transforms"}),
                            device_->create_buffer({usage, capacity, "blended transforms"})};
    gpu::Buffer* previous = motion_vectors_
                                ? device_->create_buffer({gpu::buffer_graphics_storage | gpu::buffer_compute_write,
                                                          capacity / 2, "blended previous transforms"})
                                : nullptr;
    if (!made[0] || !made[1] || (motion_vectors_ && !previous)) {
        device_->release(made[0]);
        device_->release(made[1]);
        device_->release(previous);
        return fail("it could not have a buffer for transforms");
    }
    // The shown transforms are the next present's history: the next run_blend() moves them to the new buffer.
    if (b.shown && !b.grown_from) {
        b.grown_from = b.transforms[b.current];
        b.grown_bytes = b.shown_count * uint32_t{2 * sizeof(sl_mat34)};
        b.transforms[b.current] = nullptr;
    }
    device_->release(b.transforms[0]);
    device_->release(b.transforms[1]);
    device_->release(b.previous);
    b.transforms[0] = made[0];
    b.transforms[1] = made[1];
    b.previous = previous;
    b.capacity = capacity;
    return true;
}

void GpuSink::pack_transform(Row* in, uint32_t i, const Frame& current, const Frame* previous, const Pairing& pairing,
                             float alpha) const {
    const auto put = [](Row& row, const float (&v)[4]) { std::memcpy(&row, v, sizeof row); };
    const XformRecord& x = current.xforms[i];
    const uint32_t p = pairing.match[i];
    const bool matched = p != blend_none && previous;
    const uint32_t kind = !matched                    ? kind_const
                          : (x.flags & SL_XFORM_LERP) ? kind_lerp
                          : pairing.relative[i]       ? kind_relative
                                                      : kind_trs;
    // A motion that restarted holds its current pose between the ticks, or shows its part at the alpha (Renderer::
    // judge_phase).
    const uint8_t hold = matched && pairing.hold ? pairing.hold[i] : 0;
    const bool has_normal = current.normal_count && current.has_normal[i];
    const uint32_t normal = !has_normal                                    ? normal_out
                            : !matched || hold || !previous->has_normal[p] ? normal_cur
                                                                           : normal_lerp;
    SlerpPair pair{};
    const Trs* a = nullptr;
    const Trs* c = nullptr;
    RestartEnds ends;
    if (kind == kind_trs || kind == kind_relative) {
        c = kind == kind_trs ? &current.trs[i] : &current.local[i];
        a = hold == 1 ? c : kind == kind_trs ? &previous->trs[p] : &previous->local[p];
        if (hold == 2) {
            ends = restart_ends(pairing.restarts[i], *a, *c, alpha);
            a = &ends.from;
            c = &ends.to;
        }
        if (a == c ||
            (a->rotation.x == c->rotation.x && a->rotation.y == c->rotation.y && a->rotation.z == c->rotation.z &&
             a->rotation.w == c->rotation.w && a->scale.x == c->scale.x && a->scale.y == c->scale.y &&
             a->scale.z == c->scale.z && a->scale.x * a->scale.x > degenerate_axis_sq &&
             a->scale.y * a->scale.y > degenerate_axis_sq && a->scale.z * a->scale.z > degenerate_axis_sq)) {
            pair = {a->rotation, a->rotation, 0.0f, 0.0f, true};
        } else {
            const BlendRotations rotations = blend_rotations(*a, *c); // as blend_trs()
            pair = slerp_pair(rotations.a, rotations.b);
        }
    }
    in[0] = {{kind | normal << 2 | (pair.nlerp ? 1u << nlerp_bit : 0u), kind == kind_relative ? x.root - 1 : blend_none,
              pairing.cross[i], pairing.same[i]}};
    const sl_mat34& world = x.world;
    const sl_mat34& before = matched ? previous->xforms[p].world : world;
    std::memcpy(&in[1], world.m, sizeof world.m);
    std::memcpy(&in[4], before.m, sizeof before.m);
    if (a) {
        put(in[7], {a->translation.x, a->translation.y, a->translation.z, pair.theta});
        put(in[8], {c->translation.x, c->translation.y, c->translation.z, pair.inv_sin});
        put(in[9], {a->scale.x, a->scale.y, a->scale.z, 0.0f});
        put(in[10], {c->scale.x, c->scale.y, c->scale.z, 0.0f});
        put(in[11], {pair.a.x, pair.a.y, pair.a.z, pair.a.w});
        put(in[12], {pair.b_near.x, pair.b_near.y, pair.b_near.z, pair.b_near.w});
    } else {
        std::memset(&in[7], 0, 6 * sizeof(Row));
    }
    const sl_mat34& normal_now = has_normal ? current.normals[i] : world;
    const sl_mat34& normal_before = normal == normal_lerp ? previous->normals[p] : normal_now;
    std::memcpy(&in[13], normal_now.m, sizeof normal_now.m);
    std::memcpy(&in[16], normal_before.m, sizeof normal_before.m);
}

bool GpuSink::pack_inputs(const Frame& current, const Frame* previous, const Pairing& pairing, float alpha) {
    Blending& b = blending_;
    b.serial = 0;
    b.pending = false;
    b.repacked_count = 0;
    const uint32_t count = current.xform_count;
    const uint64_t bytes = uint64_t{count} * input_rows * sizeof(Row);
    const auto fail = [&b](const char* problem) {
        if (!b.logged)
            SL_WARN("render", "the GPU sink's blend between ticks cannot run: %s; frames are not drawn", problem);
        b.logged = true;
        return false;
    };
    if (bytes > most_records)
        return fail("a frame has more transforms than 128 MiB hold");
    if (bytes > b.inputs_capacity) {
        const uint32_t capacity = std::bit_ceil(std::max(static_cast<uint32_t>(bytes), 64u << 10));
        device_->release(b.inputs);
        device_->release(b.inputs_transfer);
        b.inputs = device_->create_buffer({gpu::buffer_compute_read, capacity, "blend inputs"});
        b.inputs_transfer = device_->create_transfer_buffer({gpu::TransferUsage::upload, capacity, "blend inputs"});
        b.inputs_capacity = b.inputs && b.inputs_transfer ? capacity : 0;
        if (!b.inputs_capacity) {
            device_->release(b.inputs);
            device_->release(b.inputs_transfer);
            b.inputs = nullptr;
            b.inputs_transfer = nullptr;
            return fail("it could not have a buffer for its inputs");
        }
    }
    b.inputs_size = static_cast<uint32_t>(bytes);
    if (count) {
        auto* mapped = static_cast<Row*>(device_->map(b.inputs_transfer, true));
        if (!mapped)
            return fail("its inputs could not be mapped");
        const auto put = [](Row& row, const float (&v)[4]) { std::memcpy(&row, v, sizeof row); };
        for (uint32_t i = 0; i < count; ++i)
            pack_transform(mapped + size_t{i} * input_rows, i, current, previous, pairing, alpha);
        // A scroll that wrapped blends from its previous matrix moved by whole repeats (sink.hpp, Pairing), which
        // blend_pass.hlsli adds between 0 and 1: s and t in row 7, which is 0 for every other element-by-element blend.
        for (uint32_t k = 0; previous && k < pairing.shift_count; ++k) {
            const WrapShift& w = pairing.shifts[k];
            put(mapped[size_t{w.xform} * input_rows + 7], {w.s, w.t, 0.0f, 0.0f});
        }
        device_->unmap(b.inputs_transfer);
        b.pending = true;
    }
    b.serial = current.serial;
    b.previous_serial = previous ? previous->serial : 0;
    b.packed_alpha = alpha;
    return true;
}

bool GpuSink::repack_restarts(const Frame& current, const Frame* previous, const Pairing& pairing, float alpha) {
    Blending& b = blending_;
    const auto changed = [&](uint32_t i) {
        const Restart& r = pairing.restarts[i];
        return pairing.hold[i] == 2 && restart_part(r, alpha) != restart_part(r, b.packed_alpha);
    };
    uint32_t count = 0;
    for (uint32_t k = 0; k < pairing.restart_count; ++k)
        count += changed(pairing.restart_list[k]) ? 1u : 0u;
    if (!count)
        return true;
    // Unless the whole inputs wait for their copy, the transfer buffer cycles, and the copy takes these rows alone.
    if (!b.pending && b.repacked.size() < size_t{b.repacked_count} + count &&
        !b.repacked.resize(size_t{b.repacked_count} + pairing.restart_count))
        return false;
    auto* mapped = static_cast<Row*>(device_->map(b.inputs_transfer, !b.pending && b.repacked_count == 0));
    if (!mapped)
        return false;
    for (uint32_t k = 0; k < pairing.restart_count; ++k) {
        const uint32_t i = pairing.restart_list[k];
        if (!changed(i))
            continue;
        pack_transform(mapped + size_t{i} * input_rows, i, current, previous, pairing, alpha);
        if (!b.pending)
            b.repacked[b.repacked_count++] = i;
    }
    device_->unmap(b.inputs_transfer);
    b.packed_alpha = alpha;
    return true;
}

bool GpuSink::write_present_rows(Records& r, const sl_resolved_frame& frame, const PreparedDraws& prepared) {
    const auto views = static_cast<uint32_t>(r.views.size());
    const uint64_t count = uint64_t{1} + uint64_t{views} * view_rows + r.job_rows;
    if (count * sizeof(Row) > most_records || !r.present_rows.resize(count))
        return false;
    Row* const rows = r.present_rows.data();
    std::memset(rows, 0, count * sizeof(Row));
    static_assert(sizeof blend_ == sizeof(Row));
    std::memcpy(&rows[0], &blend_, sizeof blend_);
    for (uint32_t v = 0; v < views && v < frame.view_count; ++v) {
        const sl_camera& camera = frame.views[v].camera;
        const sl_camera& before = frame.previous_cameras ? frame.previous_cameras[v] : camera;
        const Mat44 projection(camera.projection), previous_projection(before.projection);
        const Mat44 clip = projection * Mat34(camera.view), previous_clip = previous_projection * Mat34(before.view);
        const Mat34 view_from_world(camera.view);
        Row* to = rows + 1 + size_t{v} * view_rows;
        std::memcpy(&to[0], clip.m, sizeof clip.m);
        std::memcpy(&to[4], previous_clip.m, sizeof previous_clip.m);
        std::memcpy(&to[8], view_from_world.m, sizeof view_from_world.m);
        std::memcpy(&to[11], projection.m, sizeof projection.m);
        std::memcpy(&to[15], previous_projection.m, sizeof previous_projection.m);
    }
    Row* const jobs = rows + 1 + size_t{views} * view_rows;
    for (const BlendJob& job : r.jobs) {
        const sl_draw_desc& d = frame.draws[job.draw].desc;
        Row* to = jobs + job.row;
        if (job.kind == job_plain) {
            const DrawUniforms plain = plain_block(prepared, job.uniforms, &d);
            std::memcpy(to, &plain, sizeof plain);
        } else if (job.kind == job_combiner) {
            const CombinerUniforms fs = combiner_block(prepared, job.uniforms, &d, job.constant, job.ranged, job.dither,
                                                       r.views[job.view].area, r.map);
            std::memcpy(to, &fs, sizeof fs);
        } else {
            const sl_combiner_params* params = d.combiner_params;
            const uint32_t colors[4] = {
                params ? pack_rgba8(params->ambient[0]) : 0u, params ? pack_rgba8(params->ambient[1]) : 0u,
                params ? pack_rgba8(params->material[0]) : 0u, params ? pack_rgba8(params->material[1]) : 0u};
            std::memcpy(to, colors, sizeof colors);
        }
    }
    return true;
}

bool GpuSink::run_blend(gpu::CommandBuffer* cmd, Records& r, const sl_resolved_frame& frame, bool fresh,
                        uint32_t transform_count, bool main) {
    gpu::DebugGroup group(*device_, cmd, "blend_compute");
    Blending& b = blending_;
    const auto ops = static_cast<uint32_t>(r.ops.size());
    const uint64_t threads = uint64_t{ops} + transform_count;
    const uint64_t groups = (threads + blend_group - 1) / blend_group;
    if (groups > 65535) // Vulkan's least maxComputeWorkGroupCount
        return false;
    // The present's rows go as uniforms where they fit, which needs no copy; else to their buffer.
    const auto rows = static_cast<uint32_t>(r.present_rows.size());
    const bool uniform = rows <= uniform_blocks * uniform_block_rows;
    const uint32_t present_bytes = rows * uint32_t{sizeof(Row)};
    if (!uniform) {
        if (present_bytes > r.present_capacity) {
            const uint32_t capacity = std::bit_ceil(present_bytes);
            device_->release(r.present);
            device_->release(r.present_transfer);
            r.present = device_->create_buffer({gpu::buffer_compute_read, capacity, "present rows"});
            r.present_transfer =
                device_->create_transfer_buffer({gpu::TransferUsage::upload, capacity, "present rows"});
            r.present_capacity = r.present && r.present_transfer ? capacity : 0;
            if (!r.present_capacity) {
                device_->release(r.present);
                device_->release(r.present_transfer);
                r.present = nullptr;
                r.present_transfer = nullptr;
                return false;
            }
        }
        void* to = device_->map(r.present_transfer, true);
        if (!to)
            return false;
        std::memcpy(to, r.present_rows.data(), present_bytes);
        device_->unmap(r.present_transfer);
    }
    // The copies, when there are any: a new pair's inputs, the shown transforms into a grown buffer, a new template
    // and its operations, and the present's rows when they are not uniforms. The template goes to the records, where
    // each of its pair's dispatches writes the rows that blend and leaves the rest as they are.
    const bool inputs = b.pending && b.inputs_size;
    const bool repacked = !b.pending && b.repacked_count;
    bool ok = true;
    if (inputs || repacked || b.grown_from || fresh || !uniform) {
        gpu::CopyPass* copy = device_->begin_copy_pass(cmd);
        if (!copy)
            return false;
        if (inputs) {
            ok = device_->upload(copy, b.inputs_transfer, 0, {b.inputs, 0, b.inputs_size}, true);
            b.pending = !ok;
        }
        // Restarts packed again for this present's part: their rows over the pair's, which the last present read.
        for (uint32_t k = 0; ok && repacked && k < b.repacked_count; ++k) {
            const uint32_t offset = b.repacked[k] * input_rows * uint32_t{sizeof(Row)};
            ok = device_->upload(copy, b.inputs_transfer, offset,
                                 {b.inputs, offset, input_rows * uint32_t{sizeof(Row)}}, false);
        }
        b.repacked_count = 0;
        if (ok && b.grown_from) {
            // The shown transforms, into the buffer that replaced theirs.
            if (!device_->copy(copy, {b.grown_from, 0, b.grown_bytes}, b.transforms[b.current], 0, false))
                b.shown = false;
            device_->release(b.grown_from);
            b.grown_from = nullptr;
        }
        if (ok && fresh)
            ok = device_->upload(copy, r.transfer, 0, {r.data, 0, r.size}, true) &&
                 (!ops ||
                  device_->upload(copy, r.transfer, r.ops_offset, {r.image, 0, ops * uint32_t{sizeof(BlendOp)}}, true));
        if (ok && !uniform)
            ok = device_->upload(copy, r.present_transfer, 0, {r.present, 0, present_bytes}, true);
        device_->end_copy_pass(copy);
    }
    if (!ok || !groups)
        return ok;
    // Without motion vectors the pipelines bind neither the last present's transforms nor the previous ones.
    const bool history = main && b.shown && motion_vectors_;
    const bool previous = main && motion_vectors_ && b.previous && transform_count;
    const gpu::WriteBufferBinding writes[3] = {
        {r.data, false},
        transform_count ? gpu::WriteBufferBinding{b.transforms[b.current ^ 1], false}
                        : gpu::WriteBufferBinding{b.dummies[0], false},
        previous ? gpu::WriteBufferBinding{b.previous, false} : gpu::WriteBufferBinding{b.dummies[1], false}};
    gpu::ComputePass* pass = device_->begin_compute_pass(cmd, writes, motion_vectors_ ? 3 : 2);
    if (!pass)
        return false;
    gpu::Buffer* const motion_reads[4] = {r.image, b.inputs_size ? b.inputs : r.image,
                                          history ? b.transforms[b.current] : r.image, r.present};
    gpu::Buffer* const reads[3] = {r.image, b.inputs_size ? b.inputs : r.image, r.present};
    device_->bind_pipeline(pass, uniform ? b.pipeline : b.rows_pipeline);
    if (motion_vectors_)
        device_->bind_storage_buffers(pass, 0, motion_reads, uniform ? 3 : 4);
    else
        device_->bind_storage_buffers(pass, 0, reads, uniform ? 2 : 3);
    const BlendPush push{frame.alpha, ops, transform_count,
                         (previous ? blend_previous : 0u) | (history ? blend_history : 0u) |
                             (b.same_pair ? blend_same_pair : 0u)};
    device_->push_uniforms(cmd, gpu::ShaderStage::compute, 0, &push, sizeof push);
    for (uint32_t k = 0; uniform && k * uniform_block_rows < rows; ++k)
        device_->push_uniforms(cmd, gpu::ShaderStage::compute, 1 + k, &r.present_rows[k * uniform_block_rows],
                               std::min(uniform_block_rows, rows - k * uniform_block_rows) * uint32_t{sizeof(Row)});
    device_->dispatch(pass, static_cast<uint32_t>(groups), 1, 1);
    device_->end_compute_pass(pass);
    return true;
}

void GpuSink::tell_blend_hook(const Records& r, bool layer, uint32_t transform_count) {
    Vector<uint8_t> records, transforms, previous;
    const auto read = [this](gpu::Buffer* buffer, uint32_t size, Vector<uint8_t>& out) {
        return !size || !buffer ||
               (out.resize(size) && gpu::read_buffer(*device_, {buffer, 0, size}, out.data()) == SL_OK);
    };
    const bool skins = !layer && r.skins_ready && transform_count;
    if (!read(r.data, r.size, records) ||
        !read(skins ? r.skins : nullptr, transform_count * uint32_t{2 * sizeof(sl_mat34)}, transforms) ||
        !read(skins ? r.skins_previous : nullptr, transform_count * uint32_t{sizeof(sl_mat34)}, previous))
        return;
    blend_hook_.presented(blend_hook_.user, layer, r.gpu, records.data(), records.size(), transforms.data(),
                          transforms.size(), previous.data(), previous.size());
}

gpu::GraphicsPipeline* GpuSink::main_zprepass_pipeline(const MeshMirror& mesh, uint8_t cull, bool depth_only) {
    if (!supports_native_shaders())
        return nullptr;
    const PipelineKey& l = mesh.layout;
    const uint8_t attachments =
        depth_only ? 0u : ((motion_ ? 1u : 0u) | (depth_color_ms_ ? 2u : 0u) | (cover_ ? 4u : 0u));
    const ZPrepassKey key{l.position_format,
                          l.position_offset,
                          l.stride,
                          l.joints_offset,
                          l.weights,
                          l.vertex_blend,
                          cull,
                          depth_only ? uint8_t{0} : static_cast<uint8_t>(color_format_),
                          attachments,
                          depth_only ? 1u : samples_,
                          depth_only};
    for (const ZPrepassEntry& e : main_zprepass_pipes_)
        if (e.key == key)
            return e.pipeline;
    if (!main_zprepass_fs_) {
        material_ir::Builder b(material_ir::Stage::fragment);
        material_ir::Program prog;
        NativeShaderData fs_data;
        if (std::move(b).finish(&prog, nullptr) == SL_OK && write_native_program(prog, &fs_data) == SL_OK)
            main_zprepass_fs_ = create_native_shader(fs_data, gpu::ShaderStage::fragment);
        if (!main_zprepass_fs_)
            return nullptr;
    }
    const bool skinned = skinned_key(l);
    const uint32_t vs = skinned ? (l.weights == key_terms ? terms_vertex
                                   : l.weights            ? weights_vertex
                                                          : 0)
                                : (l.vertex_blend ? blend_vertex : 0);
    gpu::GraphicsPipelineDesc d{};
    d.vertex = shaders_[(skinned ? vs_mesh_skin : vs_mesh) + vs];
    d.fragment = main_zprepass_fs_;
    d.vertex_layout.buffers[0].stride = l.stride;
    d.vertex_layout.buffer_count = 1;
    d.vertex_layout.attributes[0] = {0, 0, vertex_format(l.position_format), l.position_offset};
    d.vertex_layout.attribute_count = 1;
    if (l.vertex_blend) {
        d.vertex_layout.buffers[1].stride = l.stride;
        d.vertex_layout.buffer_count = 2;
        d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {11, 1, vertex_format(l.position_format),
                                                                         l.position_offset};
    }
    if (l.joints_offset != no_joints)
        d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {15, 0, gpu::VertexFormat::ubyte4,
                                                                         l.joints_offset};
    const uint32_t b = d.vertex_layout.buffer_count++;
    d.vertex_layout.buffers[b] = {sizeof(TableEntry), true};
    d.vertex_layout.attributes[d.vertex_layout.attribute_count++] = {skinned ? 11u : 15u, b, gpu::VertexFormat::uint2,
                                                                     0};
    d.primitive = gpu::Primitive::triangle_list;
    d.rasterizer.cull = cull_mode(cull);
    d.rasterizer.front_face = gpu::FrontFace::counter_clockwise;
    d.depth_stencil.depth_test = true;
    d.depth_stencil.depth_write = true;
    d.depth_stencil.depth_compare = gpu::CompareOp::less_equal;
    if (depth_only) {
        d.color_target_count = 0;
        d.depth_format = depth_format_;
        d.samples = 1;
        d.debug_name = "soft_depth";
    } else {
        d.color_targets[0] = color_target(SL_BLEND_OPAQUE, {}, SL_MATERIAL_NO_COLOR_WRITE, color_format_);
        d.color_target_count = 1;
        if (motion_)
            d.color_targets[d.color_target_count++] = motion_target(false);
        if (depth_color_ms_)
            d.color_targets[d.color_target_count++] = depth_color_target(false);
        if (cover_)
            d.color_targets[d.color_target_count++] = cover_target(cover_none);
        d.depth_format = depth_format_;
        d.samples = samples_;
        d.debug_name = "main_zprepass";
    }
    gpu::GraphicsPipeline* pipe = device_->create_pipeline(d);
    if (pipe && !main_zprepass_pipes_.push_back({key, pipe})) {
        device_->release(pipe);
        return nullptr;
    }
    return pipe;
}

gpu::RenderPass* GpuSink::begin_main_pass(gpu::CommandBuffer* cmd, bool first, bool keep, gpu::Texture* image,
                                          gpu::Texture* image_depth) {
    // Each present starts from black and far depth, or the first view's clear, so what it shows depends on the
    // resolved frame alone. The load op writes what the view's drawn clear would, attachment for attachment.
    // Cycling lets the GPU keep reading the last frame while this one is drawn; a window's image is its own.
    const gpu::LoadOp load = first ? gpu::LoadOp::clear : gpu::LoadOp::load;
    const bool loaded = first && load_view_;
    const gpu::Color color = loaded ? gpu::Color{load_color_.x, load_color_.y, load_color_.z, load_color_.w}
                                    : gpu::Color{0.0f, 0.0f, 0.0f, 1.0f};
    const float depth = loaded ? load_depth_ : 1.0f;
    gpu::RenderPassDesc desc{};
    desc.color[0] = image ? gpu::ColorAttachment{image, 0, 0, load, gpu::StoreOp::store, color, nullptr, false, false}
                          : main_attachment(color_, color_ms_, load, keep, first, color);
    desc.color_count = 1;
    if (motion_)
        desc.color[desc.color_count++] = main_attachment(motion_, motion_ms_, load, keep, first, {});
    if (depth_color_ms_)
        desc.color[desc.color_count++] = depth_color_attachment(load, keep, first, depth);
    if (cover_)
        desc.color[desc.color_count++] = main_attachment(cover_, cover_ms_, load, keep, first, {});
    desc.depth = {image_depth ? image_depth : depth_,
                  load,
                  keep ? gpu::StoreOp::store : gpu::StoreOp::dont_care,
                  gpu::LoadOp::dont_care,
                  gpu::StoreOp::dont_care,
                  depth,
                  0,
                  first,
                  0};
    return device_->begin_render_pass(cmd, desc);
}

gpu::RenderPass* GpuSink::begin_effects_hdr_pass(gpu::CommandBuffer* cmd, bool clear, bool keep) {
    if (!effects_hdr_)
        return nullptr;
    gpu::RenderPassDesc desc{};
    desc.color[0] = main_attachment(effects_hdr_, effects_hdr_ms_, clear ? gpu::LoadOp::clear : gpu::LoadOp::load, true,
                                    clear, {0.0f, 0.0f, 0.0f, 1.0f});
    desc.color_count = 1;
    desc.depth = {depth_,
                  gpu::LoadOp::load,
                  keep ? gpu::StoreOp::store : gpu::StoreOp::dont_care,
                  gpu::LoadOp::dont_care,
                  gpu::StoreOp::dont_care,
                  1.0f,
                  0,
                  false,
                  0};
    return device_->begin_render_pass(cmd, desc);
}

bool GpuSink::flush_effects_hdr(gpu::CommandBuffer* cmd, MainPassState& ps, bool resume_main) {
    if (ps.in_effects_hdr && ps.pass) {
        device_->end_render_pass(ps.pass);
        ps.pass = nullptr;
        ps.in_effects_hdr = false;
    }
    const uint32_t dbg_view = effects_debug_view_.load(std::memory_order_acquire);
    const bool keep_for_debug = dbg_view >= 2u && !ps.after_effects;
    const bool do_flush = ps.effects_hdr_dirty && effects_hdr_ && effects_chain_ && !keep_for_debug &&
                          ps.effects_region.width > 0 && ps.effects_region.height > 0;
    if (do_flush) {
        if (ps.pass) {
            device_->end_render_pass(ps.pass);
            ps.pass = nullptr;
        }
        const bool prepared = effects_chain_->prepare_effects_hdr_flush(
            cmd, color_, effects_hdr_, ps.effects_region, target_width_, target_height_,
            effects_.effect_params.no_dither, dbg_view >= 2u ? dbg_view : 0u, dbg_view >= 2u);
        ps.pass = begin_main_pass(cmd, false, ps.keep);
        if (!ps.pass)
            return false;
        if (prepared) {
            const EffectChain::Attachments attachments{color_format_,
                                                       motion_ ? motion_format : gpu::Format::invalid,
                                                       depth_color_ms_ ? depth_color_format : gpu::Format::invalid,
                                                       cover_ ? cover_format : gpu::Format::invalid,
                                                       depth_format_,
                                                       samples_};
            effects_chain_->composite_effects_hdr_flush(cmd, ps.pass, attachments, ps.effects_region);
        }
        ps.effects_hdr_dirty = false;
        ps.effects_region = {};
    }
    if (!resume_main) {
        if (ps.pass) {
            device_->end_render_pass(ps.pass);
            ps.pass = nullptr;
        }
        return true;
    }
    if (!ps.pass) {
        ps.pass = begin_main_pass(cmd, false, ps.keep);
        return ps.pass != nullptr;
    }
    return true;
}

void GpuSink::rescale_copy_targets(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current) {
    for (uint32_t i = 0; i < frame.draw_count; ++i)
        if (current.draw_ok[i])
            for (uint32_t t = 0; t < frame.draws[i].desc.texture_count; ++t)
                rescale_copy_target(cmd, frame.draws[i].desc.textures[t].texture);
    for (uint32_t c = 0; c < frame.copy_count; ++c)
        if (current.copy_ok[c])
            rescale_copy_target(cmd, frame.copies[c].texture);
}

void GpuSink::rescale_copy_target(gpu::CommandBuffer* cmd, sl_texture texture) {
    if (!texture.id)
        return;
    const TextureMirror& t = textures_[handle_index(texture.id)];
    if (!t.texture || !t.copy_target || device_scale(t) == scale_)
        return;
    const uint32_t width = (t.size & 0xFFFFu) * scale_, height = (t.size >> 16) * scale_;
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = gpu::Format::rgba8_unorm;
    desc.usage = gpu::texture_color_target | gpu::texture_sampler;
    desc.width = width;
    desc.height = height;
    desc.debug_name = "rescaled copy target";
    gpu::Texture* made = device_->create_texture(desc);
    gpu::Texture* const from = device_texture(t);
    const uint32_t from_scale = device_scale(t);
    gpu::BlitDesc blit{};
    blit.source = {from, 0, 0, 0, 0, 0, (t.size & 0xFFFFu) * from_scale, (t.size >> 16) * from_scale, 0};
    blit.destination = {made, 0, 0, 0, 0, 0, width, height, 0};
    blit.filter = gpu::Filter::nearest;
    blit.load = gpu::LoadOp::dont_care;
    if (!made || !device_->blit(cmd, blit)) {
        device_->release(made);
        if (!rescale_failed_logged_)
            SL_ERROR("render", "the GPU cannot rescale a copy target: copies to it are skipped");
        rescale_failed_logged_ = true;
        return;
    }
    // The game thread's texture is its own to release; one made here is replaced once this frame is submitted.
    ScaledCopy& c = scaled_copies_[handle_index(t.id)];
    gpu::Texture* made_feedback = nullptr;
    uint64_t kept_feedback_serial = ~uint64_t{0};
    if (c.id == t.id && c.feedback) {
        desc.debug_name = "rescaled copy target feedback";
        made_feedback = device_->create_texture(desc);
        gpu::BlitDesc fb_blit = blit;
        fb_blit.source.texture = c.feedback;
        fb_blit.destination.texture = made_feedback;
        if (made_feedback && device_->blit(cmd, fb_blit))
            kept_feedback_serial = c.feedback_serial;
        else {
            device_->release(made_feedback);
            made_feedback = nullptr;
        }
    }
    retire(c.texture);
    retire(c.feedback);
    retire(c.levels);
    retire(c.effect_dequant);
    c = {t.id, made, scale_};
    c.feedback = made_feedback;
    c.feedback_serial = kept_feedback_serial;
}

void GpuSink::release_retired() {
    for (gpu::Texture* t : retired_)
        device_->release(t);
    retired_.clear();
}

void GpuSink::run_copy(gpu::CommandBuffer* cmd, const sl_copy_desc& copy, const Place& copied, const Mapping& map) {
    const TextureMirror& t = textures_[handle_index(copy.texture.id)];
    if (!t.texture || !t.copy_target || device_scale(t) != scale_)
        return; // reported when it was made or rescaled
    if (ScaledCopy& sc = scaled_copies_[handle_index(t.id)]; sc.id == t.id)
        sc.feedback_reading = false;
    if ((copy.flags & SL_COPY_FLAG_DEPTH) && !depth_sampled_ && !depth_color_) {
        if (!depth_copy_logged_)
            SL_WARN("render", "the GPU cannot sample the GPU sink's depth, or resolve it as a color when "
                              "multisampled: depth copies are skipped");
        depth_copy_logged_ = true;
        return;
    }
    // Checked at submit against the same logical size, then scaled: a half copy halves the scaled pixels, and the
    // filter's rows are the scaled rows next to each, as Dolphin copies at its internal resolution.
    const bool whole = copy.source.width == 0;
    const int32_t s = static_cast<int32_t>(scale_);
    const int32_t x =
        static_cast<int32_t>(std::lround(copied.column(whole ? 0.0 : static_cast<double>(copy.source.x)) * s));
    const int32_t y = whole ? 0 : copy.source.y * s;
    const uint32_t w = (whole ? width_ : copy.source.width) * scale_,
                   h = (whole ? height_ : copy.source.height) * scale_;
    const bool half = (copy.flags & SL_COPY_FLAG_HALF) != 0;
    const uint32_t out_w = half ? w / scale_ / 2 * scale_ : w, out_h = half ? h / scale_ / 2 * scale_ : h;

    CopyUniforms u{};
    u.origin[0] = x;
    u.origin[1] = y;
    u.format = static_cast<uint32_t>(copy.format);
    u.flags = copy.flags;
    // The whole scale's pixels, which a copy reads in whatever the target's size.
    const uint32_t whole_width = display_width_ * scale_, whole_height = height_ * scale_;
    u.row_min = (copy.flags & SL_COPY_FLAG_CLAMP_TOP) ? y : 0;
    u.row_max = (copy.flags & SL_COPY_FLAG_CLAMP_BOTTOM) ? y + static_cast<int32_t>(h) - 1
                                                         : static_cast<int32_t>(whole_height) - 1;
    u.column_max = static_cast<int32_t>(whole_width) - 1;
    u.gamma_rcp = copy.gamma > 0.0f ? 1.0f / copy.gamma : 1.0f;
    const bool filtered = (copy.flags & SL_COPY_FLAG_FILTER) != 0;
    for (uint32_t i = 0; i < 3; ++i)
        u.filter[i] = filtered ? copy.filter[i] : (i == 1 ? 64u : 0u);
    u.texel[0] = 1.0f / static_cast<float>(target_width_);
    u.texel[1] = 1.0f / static_cast<float>(target_height_);
    // Where the drawn region is not the whole scale's size, below the ceiling or at a followed window's box, each
    // pixel read is mapped into it, its color sampled linearly there and kept to the source rectangle's covered pixel
    // centers so linear filtering never bleeds pixels outside the copied sub-region into its border.
    const uint32_t dw = drawn_width(draw_scale_), dh = drawn_height(draw_scale_);
    const bool lowered = dw != whole_width || dh != whole_height;
    if (lowered) {
        u.lowered = 1;
        u.ratio[0] = static_cast<float>(dw) / static_cast<float>(whole_width);
        u.ratio[1] = static_cast<float>(dh) / static_cast<float>(whole_height);
        const float lx0 = static_cast<float>(whole ? 0 : copy.source.x);
        const float ly0 = static_cast<float>(whole ? 0 : copy.source.y);
        const float lx1 = lx0 + static_cast<float>(whole ? width_ : copy.source.width);
        const float ly1 = ly0 + static_cast<float>(whole ? height_ : copy.source.height);
        const float fx0 = static_cast<float>(map_column(copied, map, lx0));
        const float fx1 = static_cast<float>(map_column(copied, map, lx1));
        const float fy0 =
            filtered && !(copy.flags & SL_COPY_FLAG_CLAMP_TOP) ? 0.0f : static_cast<float>(map_row(copied, map, ly0));
        const float fy1 = filtered && !(copy.flags & SL_COPY_FLAG_CLAMP_BOTTOM)
                              ? static_cast<float>(dh)
                              : static_cast<float>(map_row(copied, map, ly1));
        const gpu::Rect covered = covered_pixels({fx0, fy0, fx1 - fx0, fy1 - fy0, 0.0f, 1.0f},
                                                 {0, 0, static_cast<int32_t>(dw), static_cast<int32_t>(dh)});
        int32_t px0 = std::clamp(covered.x, 0, static_cast<int32_t>(dw) - 1);
        int32_t py0 = std::clamp(covered.y, 0, static_cast<int32_t>(dh) - 1);
        int32_t px1 = std::max(px0, covered.x + covered.width - 1);
        int32_t py1 = std::max(py0, covered.y + covered.height - 1);
        // Under MSAA, a border pixel straddling a fractional source edge resolves exterior subsamples into its color;
        // keep the sample clamp to pixels fully inside the source rectangle when non-empty.
        if (samples_ > 1) {
            const int32_t in_x0 = std::max(px0, static_cast<int32_t>(std::ceil(fx0)));
            const int32_t in_y0 = std::max(py0, static_cast<int32_t>(std::ceil(fy0)));
            const int32_t in_x1 = std::min(px1, static_cast<int32_t>(std::floor(fx1)) - 1);
            const int32_t in_y1 = std::min(py1, static_cast<int32_t>(std::floor(fy1)) - 1);
            if (in_x0 <= in_x1) {
                px0 = in_x0;
                px1 = in_x1;
            }
            if (in_y0 <= in_y1) {
                py0 = in_y0;
                py1 = in_y1;
            }
        }
        u.clamp_min[0] = static_cast<float>(px0) + 0.5f;
        u.clamp_min[1] = static_cast<float>(py0) + 0.5f;
        u.clamp_max[0] = static_cast<float>(px1) + 0.5f;
        u.clamp_max[1] = static_cast<float>(py1) + 0.5f;
    }

    gpu::RenderPassDesc desc{};
    desc.color[0] = {device_texture(t), 0, 0, gpu::LoadOp::load, gpu::StoreOp::store, {}, nullptr, false, false};
    desc.color_count = 1;
    gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
    if (!pass)
        return;
    device_->bind_pipeline(pass, copy_pipeline_);
    device_->set_viewport(pass, {0.0f, 0.0f, static_cast<float>(out_w), static_cast<float>(out_h), 0.0f, 1.0f});
    device_->set_scissor(pass, {0, 0, static_cast<int32_t>(out_w), static_cast<int32_t>(out_h)});
    const gpu::TextureSamplerBinding sources[2] = {{color_, lowered ? linear_sampler_ : white_sampler_},
                                                   {depth_sampled_ ? depth_
                                                    : depth_color_ ? depth_color_
                                                                   : white_,
                                                    white_sampler_}};
    device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, sources, 2);
    device_->push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &u, sizeof u);
    device_->draw(pass, 3, 1, 0, 0);
    device_->end_render_pass(pass);
}

// The presents the GPU finished free the ranges of the meshes destroyed before they were submitted. Each fence is
// kept one present more: SDL cleans up a finished command buffer at a later submit, and a fence back in its pool
// before then is reset by the next, which leaves that command buffer's uniform buffers out of the pool until it
// finishes. The oldest, in this present's place, is waited for when unfinished, so at most presents_in_flight are
// once this one submits; a window's present, waiting for its own frames in flight, leaves none to wait for. False
// when that wait failed. Main thread.
bool GpuSink::finish_presents() {
    for (gpu::Fence*& f : spent_) {
        device_->release(f);
        f = nullptr;
    }
    // Oldest first: the GPU finishes them in the order they were submitted.
    const uint64_t next = presents_.load(std::memory_order_relaxed) + 1;
    uint32_t spent = 0;
    for (uint32_t i = 0; i < presents_in_flight; ++i) {
        InFlight& f = in_flight_[(next + i) % presents_in_flight];
        if (!f.fence)
            continue;
        if (!device_->signaled(f.fence)) {
            if (i != 0)
                break;
            const uint64_t start = sl_time_now_ns();
            const bool waited = device_->wait(f.fence);
            gpu_wait_ns_.fetch_add(sl_time_now_ns() - start, std::memory_order_relaxed);
            gpu_waits_.fetch_add(1, std::memory_order_relaxed);
            if (!waited)
                return false;
        }
        completed_.store(f.number, std::memory_order_release);
        spent_[spent++] = f.fence;
        f = {};
    }
    return true;
}

void GpuSink::present(const sl_resolved_frame& frame, const Frame& current, const Frame* previous,
                      const Pairing* pairing) {
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    flush_pending();
    main_stale_ = false; // what the target held is drawn again from here, into it or a window's image
    const bool finished = finish_presents();
    // The tests' hook: the 2D layer a window drew since the last present.
    if (layer_unread_ && blend_hook_.presented)
        tell_blend_hook(layer_records_, true, 0);
    layer_unread_ = false;
    // A pair's first present at alpha 1 without motion vectors is its current frame as recorded, which the CPU's path
    // draws with no inputs packed and no dispatch; a later one keeps the GPU's, which records the pair once for all
    // its presents, as while the game stalls. With motion vectors each dispatch writes the next present's history.
    const bool first = blended_serial_ != frame.serial || blended_previous_serial_ != frame.previous_serial;
    present_on_cpu_ = gpu_blend_ && !motion_vectors_ && frame.alpha >= 1.0f && first;
    // A new pair's blend inputs, packed once for all its presents.
    if (gpu_blend_ && pairing && !present_on_cpu_) {
        Blending& b = blending_;
        b.same_pair = pairing->same_pair;
        if (b.serial == 0 || b.serial != frame.serial || b.previous_serial != frame.previous_serial) {
            // logs a failure; the pair's motion for the records' boxes, none when out of memory
            if (!pack_inputs(current, previous, *pairing, frame.alpha) || !sweeper_.take(current, previous, *pairing))
                sweeper_.clear();
        } else if (pairing->restart_count) {
            (void)repack_restarts(current, previous, *pairing, frame.alpha);
        }
    }
    sweeper_.retake(current, previous);
    // The renderer holds both frames until the next present, whatever this one draws.
    layer_frame_ = frame;
    layer_current_ = &current;
    layer_previous_ = previous;
    // What the last present showed of a matched frame mesh, as an alpha of this pair, for its motion vectors: the
    // last present's on the same pair, one less on the next pair, as if the mesh kept its velocity, and this one's
    // otherwise, which leaves its vertices no motion of their own.
    blend_.alpha = frame.alpha;
    blend_.shown_alpha = blended_serial_ == frame.serial                                     ? blended_alpha_
                         : frame.previous_serial && blended_serial_ == frame.previous_serial ? blended_alpha_ - 1.0f
                                                                                             : frame.alpha;
    blended_serial_ = frame.serial;
    blended_previous_serial_ = frame.previous_serial;
    blended_alpha_ = frame.alpha;
    // Its added lights and improved-effects lights, where it draws their givers, those near each other as one.
    const bool dyn_lights = has_dynamic_lights(lighting_);
    added_.owners = dyn_lights ? current.light_owner_count : 0;
    if (dyn_lights && !place_lights(frame, current, previous, pairing, added_.placed))
        added_.placed.clear();
    if (dyn_lights) {
        merge_lights(added_.placed);
        dedup_split_view_lights(added_.placed, frame.views, frame.view_count);
    }
    if (reflections_ && !place_reflectors(frame, current, previous, pairing, mirror_.placed))
        mirror_.placed.clear();
    // The game's time this present shows, for the mirror's fade, water waves, and procedural improved effects.
    if (reflections_ || (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS)) {
        uint64_t shown = current.sim_ns;
        if (shown != UINT64_MAX && previous && previous->sim_ns != UINT64_MAX && previous->sim_ns < shown &&
            frame.alpha < 1.0f)
            shown = previous->sim_ns +
                    static_cast<uint64_t>(static_cast<double>(shown - previous->sim_ns) * std::max(0.0f, frame.alpha));
        const double abs_seconds = shown != UINT64_MAX
                                       ? static_cast<double>(shown) * 1e-9
                                       : (static_cast<double>(current.serial) + std::max(0.0f, frame.alpha)) / 60.0;
        if (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS)
            effect_seconds_ = std::fmod(abs_seconds, 1024.0);
        if (reflections_) {
            const double seconds = shown == UINT64_MAX ? 1.0 / 60.0
                                   : mirror_.shown_ns != UINT64_MAX && shown > mirror_.shown_ns
                                       ? static_cast<double>(shown - mirror_.shown_ns) * 1e-9
                                       : 0.0;
            if (reflections_ == SL_REFLECTIONS_PLANAR)
                mirror_.seconds = std::min(mirror_.seconds + seconds, 2.0 * mirror_fade_seconds);
            if (shown != UINT64_MAX)
                mirror_.shown_ns = shown;
        }
    }
    // The draws rays see, for the build in the command buffer that draws it.
    take_rays();
    rays_placed_ =
        rays_built() && place_ray_draws(
                            frame, current, previous, pairing, [this](uint32_t id) { return rays_->traced(id); },
                            [this](const sl_draw_desc& d) { return ray_cover(d); }, rays_->draws(), rays_->handles());
    // The tested cut-outs first, with their records, which their instances' custom indices name.
    if (rays_placed_) {
        const uint32_t tested = rays_->order_cutouts();
        for (uint32_t i = 0; i < tested; ++i)
            rays_->cutout_records()[i] = cutout_record(frame, rays_->draws()[i]);
    }
    // And each draw's hit record, at its custom index too, for reflections by rays: made by draw_main, after the
    // copies its command buffer records first.
    if (rays_)
        rays_->want_hits(rays_placed_ && reflections_ == SL_REFLECTIONS_RAYS);
    // A present whose wait failed is not drawn, its fence left for the next to wait for. One a bound window presents
    // is drawn by that window's present.
    if (finished && hold_) {
        pending_ = {frame, &current, frame.view_count};
        owed_.store(true, std::memory_order_relaxed);
    } else
        draw_main(finished ? device_->acquire_command_buffer() : nullptr, frame, current, frame.view_count, true);
}

void GpuSink::release_shown(bool kept) {
    // Only a present kept for a window makes something owed, so with none the lock is not taken: wait_gpu holds it
    // while the GPU finishes, as the measured run's main thread does while the game makes its next frame.
    if (!owed_.load(std::memory_order_relaxed))
        return;
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    flush_pending();
    if (kept && main_stale_)
        replay_main();
    if (!main_stale_)
        owed_.store(false, std::memory_order_relaxed);
}

void GpuSink::fit_target() {
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    flush_pending(); // the last present's, which no window drew
    uint32_t next_scale = pending_scale_ ? pending_scale_ : scale_;
    uint32_t next_display = pending_display_ ? pending_display_ : display_width_;
    uint32_t next_samples = pending_samples_ ? pending_samples_ : asked_samples_;
    // The cover is drawn while ambient occlusion, bounce lighting, or improved effects (for HDR effect bloom) is on.
    const WindowSystem* windows = window_system();
    WindowSystem::Followed window;
    const bool followed = windows && windows->followed(&window);
    const uint32_t next_lighting = followed ? (lighting_held_off_ ? 0u : window.lighting) : lighting_;
    const bool next_covers =
        (effects_.occlusion || effects_.bounce || (next_lighting & SL_LIGHTING_IMPROVED_EFFECTS) != 0) &&
        effects_chain_ != nullptr;
    const bool next_effects_hdr = (next_lighting & SL_LIGHTING_IMPROVED_EFFECTS) != 0 && effects_chain_ != nullptr;
    // A scale or display set makes the whole scale's target; with neither the target keeps its size, a box a window
    // followed last included.
    const TargetSize target{target_width_, target_height_};
    TargetSize next_target =
        pending_scale_ || pending_display_ ? TargetSize{next_display * next_scale, height_ * next_scale} : target;
    // A bound window's size and settings decide them all from its first frame. A target the GPU could not make
    // for them is not tried at every present, only once they ask for another.
    if (followed) {
        follow(window, &next_scale, &next_display, &next_target);
        next_samples = window.samples;
    }
    // And the format of its images, so the present's main pass can draw straight into them: the 8-bit formats a
    // swapchain takes, where the GPU can draw the target in them and sample it.
    gpu::Format next_format = color_format_;
    if (followed && window.format != color_format_ && window.format != refused_format_ &&
        (window.format == gpu::Format::rgba8_unorm || window.format == gpu::Format::bgra8_unorm)) {
        if (device_->supports_format(window.format, gpu::TextureType::tex2d,
                                     gpu::texture_color_target | gpu::texture_sampler))
            next_format = window.format;
        else
            refused_format_ = window.format;
    }
    const bool failed = followed && next_scale == failed_scale_ && next_display == failed_display_ &&
                        next_target == failed_target_ && next_samples == failed_samples_ &&
                        next_format == failed_format_ && next_covers == failed_covers_ &&
                        next_effects_hdr == failed_effects_hdr_;
    if ((next_scale != scale_ || next_display != display_width_ || next_target != target ||
         next_samples != asked_samples_ || next_format != color_format_ || next_covers != asked_covers_ ||
         next_effects_hdr != asked_effects_hdr_) &&
        !failed) {
        const bool made = apply_target(next_scale, next_display, next_target.width, next_target.height, next_samples,
                                       next_format, next_covers, next_effects_hdr); // logs a failure
        failed_scale_ = made ? 0 : next_scale;
        failed_display_ = made ? 0 : next_display;
        failed_target_ = made ? TargetSize{} : next_target;
        failed_samples_ = made ? 0 : next_samples;
        failed_format_ = made ? gpu::Format::invalid : next_format;
        failed_covers_ = made ? false : next_covers;
        failed_effects_hdr_ = made ? false : next_effects_hdr;
    }
    // A bound window that presents draws the present (pending_), in a command buffer it records its own drawing into.
    // Not with the tests' blend hook, which reads what the present wrote once it is submitted.
    hold_ = followed && window.format != gpu::Format::invalid && !blend_hook_.presented;
    straight_ = pass_straight.load(std::memory_order_relaxed);
    first_clear_ = pass_first_clear.load(std::memory_order_relaxed);
    target_bgra.store(color_format_ == gpu::Format::bgra8_unorm, std::memory_order_relaxed);
    if (followed) { // what the target keeps, and widening() gives, once the window is gone
        shown_columns_.store(display_width_, std::memory_order_release);
        // The window's settings decide the 2D's scale too, which the sink keeps the same way.
        asked_ui_scale_ = std::clamp(window.ui_scale, min_ui_scale, max_ui_scale);
        // And the post chain, with the average a supersampled target is shown through, from each window's next
        // present: the chain is kept the same way.
        if (post_)
            post_->set(window.post, window.supersampling > 1);
        // And whether draws take specialized shaders, from this present.
        use_specialized(window.specialized_shaders);
        use_floats(!window.exact_materials && !exact_held_);
        use_smooth_text(window.smooth_text);
        use_smooth_cutouts(window.smooth_cutouts);
        use_lighting(lighting_held_off_ ? 0u : window.lighting);
        use_shadows(lighting_held_off_ ? 0u : static_cast<uint32_t>(window.shadows));
        use_reflections(lighting_held_off_ ? 0u : static_cast<uint32_t>(window.reflections));
    }
    pending_scale_ = pending_display_ = pending_samples_ = 0;
    // The 2D's place for this present and the windows' layers after it, on the display the target has now.
    ui_scale_ = asked_ui_scale_;
    fit_draw_scale(followed, window);
    store_layout();
    if (rescaled_.load(std::memory_order_acquire) || replaced_any_.load(std::memory_order_relaxed) ||
        feedback_any_.load(std::memory_order_acquire)) {
        const std::lock_guard<std::mutex> lock(destroyed_mutex_);
        for (uint32_t id : destroyed_copies_) {
            ScaledCopy& c = scaled_copies_[handle_index(id)];
            if (c.id == id) {
                device_->release(c.texture);
                device_->release(c.feedback);
                device_->release(c.levels);
                device_->release(c.effect_dequant);
                c = {};
            }
        }
        destroyed_copies_.clear();
    }
}

void GpuSink::draw_unpresented(const sl_resolved_frame& frame, const Frame& current) {
    // The main target's views up to the last that holds a copy the sink took: the views after it write nothing a
    // copy reads.
    uint32_t views = 0;
    for (uint32_t c = 0; c < frame.copy_count; ++c)
        if (current.copy_ok[c])
            views = std::max(views, std::min(frame.copies[c].view.id, frame.view_count));
    if (views == 0)
        return;
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    flush_pending();
    main_stale_ = false; // drawn into the target itself
    const bool finished = finish_presents();
    // Drawn as itself, nothing blending, then the last present's again: each window's 2D layer, the next present's
    // vertex blend and its made previous vertices read them. The target is the last fit_target()'s: at a present, the
    // one that present draws into.
    const sl_resolved_frame layer_frame = layer_frame_;
    const Frame* const layer_current = layer_current_;
    const Frame* const layer_previous = layer_previous_;
    const BlendUniforms blend = blend_;
    layer_frame_ = frame;
    layer_current_ = &current;
    layer_previous_ = nullptr;
    blend_.alpha = blend_.shown_alpha = 1.0f;
    bool any_lights_view = false;
    for (uint32_t w = 0; w < views; ++w)
        if (drawable(frame.views[w]) && lights_view(frame.views[w])) {
            any_lights_view = true;
            break;
        }
    const bool dyn_lights = has_dynamic_lights(lighting_);
    added_.owners = (any_lights_view && dyn_lights) ? current.light_owner_count : 0;
    if (any_lights_view && dyn_lights && !place_lights(frame, current, nullptr, nullptr, added_.placed))
        added_.placed.clear();
    if (any_lights_view && dyn_lights) {
        merge_lights(added_.placed);
        dedup_split_view_lights(added_.placed, frame.views, views);
    }
    if (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) {
        const double abs_seconds = current.sim_ns != UINT64_MAX ? static_cast<double>(current.sim_ns) * 1e-9
                                                                : static_cast<double>(current.serial) / 60.0;
        effect_seconds_ = std::fmod(abs_seconds, 1024.0);
    }
    if (any_lights_view && reflections_ && !place_reflectors(frame, current, nullptr, nullptr, mirror_.placed))
        mirror_.placed.clear();
    // Ready the ray scene before unpresented capture draws so shadow_rays receivers use their claimed specialized
    // pipelines instead of falling back to general shaders while awaiting the first present.
    take_rays();
    draw_main(finished ? device_->acquire_command_buffer() : nullptr, frame, current, views, false);
    layer_frame_ = layer_frame;
    layer_current_ = layer_current;
    layer_previous_ = layer_previous;
    blend_ = blend;
}

sl_result GpuSink::set_draw_scale(uint32_t sixteenths) {
    if (sixteenths && (sixteenths < draw_scale_floor || sixteenths > draw_scale_most))
        return SL_ERROR_INVALID_ARGUMENT;
    WindowSystem::Followed window;
    const WindowSystem* windows = window_system();
    if (asked_resolution_ns_ || (windows && windows->followed(&window) && window.dynamic_resolution_ns))
        return SL_ERROR_BUSY;
    fixed_draw_scale_ = sixteenths;
    return SL_OK;
}

sl_result GpuSink::set_dynamic_resolution(uint64_t target_ns) {
    if (!device_->caps().query_beside_submit && !device_->caps().timestamp_queries)
        return SL_ERROR_UNSUPPORTED;
    if (following())
        return SL_ERROR_BUSY;
    if (target_ns > resolution_target_most)
        return SL_ERROR_INVALID_ARGUMENT;
    asked_resolution_ns_ = target_ns;
    return SL_OK;
}

void GpuSink::fit_draw_scale(bool followed, const WindowSystem::Followed& window) {
    const uint32_t ceiling = ceiling_;
    const bool hold = hold_whole_scale_.load(std::memory_order_relaxed);
    const uint64_t target = hold ? 0 : followed ? window.dynamic_resolution_ns : asked_resolution_ns_;
    // Hardware GPU timer queries (e.g. OpenGL GL_TIME_ELAPSED) report frame GPU time directly without a fence thread.
    const bool hw_timers = device_->caps().timestamp_queries;
    bool timed = false;
    if (hw_timers) {
        timed = target != 0;
        if (timed || render_gpu_time_wanted()) {
            const uint64_t ns = device_->take_gpu_time_ns(&hw_timer_seq_);
            if (ns > 0) {
                presents_timed_.fetch_add(1, std::memory_order_relaxed);
                if (target && ns > target)
                    presents_over_.fetch_add(1, std::memory_order_relaxed);
                gpu_present_ns_.store(ns, std::memory_order_relaxed);
                render_set_gpu_frame_ns(ns);
                if (target && controller_.report(ns, target, draw_scale_, ceiling, false))
                    draw_scale_changes_.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            render_set_gpu_frame_ns(0);
        }
    } else {
        // Timed on a device whose fence queries take no lock a submit takes, by a clock the host lets run. A clock that
        // failed to start is not tried again.
        if (target && !device_->caps().query_beside_submit) {
            if (!resolution_logged_)
                SL_WARN("render",
                        "the GPU cannot be timed beside its submits: dynamic resolution holds the render scale");
            resolution_logged_ = true;
        } else if (target) {
            timed = clock_ && (clock_->running() || (!resolution_logged_ && clock_->start()));
            if (!timed && !resolution_logged_)
                SL_WARN("render", "the GPU sink cannot start its GPU clock: dynamic resolution holds the render scale");
            resolution_logged_ = resolution_logged_ || !timed;
        }
        // The HUD's GPU time (render_want_gpu_time): the clock runs, with no target, on a device that allows it. A
        // clock that failed to start is not tried again for it.
        bool clocked = timed;
        if (!clocked && clock_ && render_gpu_time_wanted() && device_->caps().query_beside_submit) {
            clocked = clock_->running() || (!clock_failed_ && clock_->start());
            clock_failed_ = clock_failed_ || !clocked;
        }
        // The reports since the last present, each with the scale, ceiling and target it was drawn under.
        if (clock_ && clock_->running()) {
            GpuClock::Report reports[GpuClock::capacity];
            const uint32_t count = clock_->take(reports, GpuClock::capacity);
            for (uint32_t i = 0; i < count; ++i) {
                const GpuClock::Report& r = reports[i];
                if (!r.gap) {
                    presents_timed_.fetch_add(1, std::memory_order_relaxed);
                    if (r.target && r.ns > r.target)
                        presents_over_.fetch_add(1, std::memory_order_relaxed);
                    gpu_present_ns_.store(r.ns, std::memory_order_relaxed);
                    render_set_gpu_frame_ns(r.ns);
                }
                // A present timed for the HUD alone had no target, and steers nothing.
                if (r.target && controller_.report(r.ns, r.target, r.scale, r.ceiling, r.gap))
                    draw_scale_changes_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!clocked && clock_ && clock_->running()) {
            clock_->stop();
            render_set_gpu_frame_ns(0);
        }
    }
    if (timed && (!resolution_ns_ || controller_.ceiling() != ceiling))
        controller_.start(ceiling);
    resolution_ns_ = timed ? target : 0;
    resolution_target_ns_.store(resolution_ns_, std::memory_order_relaxed);
    draw_scale_ = hold                ? ceiling
                  : target            ? (timed ? controller_.scale() : ceiling)
                  : fixed_draw_scale_ ? std::min(fixed_draw_scale_, ceiling)
                                      : ceiling;
    clock_followed_ = followed;
    present_open_ = true;
    present_start_ = 0;
}

void GpuSink::close_span(bool window, uint64_t start, bool ok) {
    if (!clock_ || !clock_->running())
        return;
    GpuClock::Close close{
        nullptr,        window, clock_followed_, clock_present_, window ? drawn_scale_ : draw_scale_, ceiling_,
        resolution_ns_, start};
    if (ok && clock_->open())
        if (gpu::CommandBuffer* cmd = device_->acquire_command_buffer())
            close.fence = device_->submit_with_fence(cmd);
    clock_->close(close); // a null fence is a refused close
}

gpu::Texture* GpuSink::crop_texture(uint32_t width, uint32_t height) {
    ++crop_uses_;
    Crop* oldest = &crops_[0];
    for (Crop& c : crops_) {
        if (c.texture && c.width == width && c.height == height) {
            c.used = crop_uses_;
            return c.texture;
        }
        if (!c.texture || (oldest->texture && c.used < oldest->used))
            oldest = &c;
    }
    // The device defers the release until the GPU is done with it.
    device_->release(oldest->texture);
    gpu::TextureDesc desc{};
    desc.type = gpu::TextureType::tex2d;
    desc.format = color_format_;
    desc.usage = gpu::texture_sampler;
    desc.width = width;
    desc.height = height;
    desc.debug_name = "drawn region";
    *oldest = {device_->create_texture(desc), width, height, crop_uses_};
    if (!oldest->texture) {
        *oldest = {};
        if (!crop_logged_)
            SL_WARN("render", "the GPU sink cannot copy the drawn region: windows show it filtered with the black past "
                              "its edges, and bilinear");
        crop_logged_ = true;
    }
    return oldest->texture;
}

bool GpuSink::draw_image(gpu::CommandBuffer* cmd, gpu::Texture* image, gpu::Texture* target, uint32_t width,
                         uint32_t height, bool follows, gpu::HdrMode hdr) {
    // The present's main pass, held for this: straight into the bound window's image, which then shows it whole,
    // where it can, else into the main target. A target such a pass left unwritten is drawn first when shown.
    if (held_.pass && cmd == held_.cmd) {
        held_.pass = false;
        if (follows && draws_straight(target, width, height, hdr) && record_main_pass(cmd, target, width, height)) {
            main_stale_ = true;
            passes_straight.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        (void)record_main_pass(cmd, nullptr, 0, 0); // logs a failure
    } else if (main_stale_) {
        main_stale_ = false;
        (void)record_main_pass(cmd, nullptr, 0, 0);
    }
    // At the ceiling the whole target: at a followed window's box it is the box's size, so drawn 1:1.
    if (drawn_scale_ >= ceiling_)
        return post_ && post_->draw(cmd, image, target_width_, target_height_, target, width, height, hdr);
    // Below the ceiling the drawn region, at the top-left, goes where the whole target's letterbox is, so the box
    // and the 2D layer stay put. It is copied to a texture of its size first, so filters clamp at its edges rather
    // than reading the black past them: then drawn through the post chain, or linearly here when the chain has
    // nothing to do.
    const uint32_t w = drawn_width(drawn_scale_), h = drawn_height(drawn_scale_);
    const Letterbox box = letterbox(target_width_, target_height_, width, height);
    if (!box.width || !box.height)
        return false;
    gpu::Texture* source = image;
    if (gpu::Texture* crop = crop_texture(w, h))
        if (gpu::CopyPass* pass = device_->begin_copy_pass(cmd)) {
            const bool copied = device_->copy(pass, {image, 0, 0, 0, 0, 0, w, h, 1}, {crop, 0, 0, 0, 0, 0}, true);
            device_->end_copy_pass(pass);
            source = copied ? crop : image;
        }
    if (source != image && post_ && post_->draws(w, h, target_width_, target_height_, width, height, hdr) &&
        post_->draw(cmd, source, target_width_, target_height_, target, width, height, hdr))
        return true;
    gpu::BlitDesc blit{};
    blit.source = {source, 0, 0, 0, 0, 0, w, h, 1};
    blit.destination = {target, 0, 0, box.x, box.y, 0, box.width, box.height, 1};
    blit.filter = gpu::Filter::linear;
    blit.load = gpu::LoadOp::clear; // the bars
    blit.clear = {0.0f, 0.0f, 0.0f, 1.0f};
    return device_->blit(cmd, blit);
}

void GpuSink::draw_main(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current, uint32_t views,
                        bool presented, bool hold) {
    skin_transforms_.ready = false; // until this draw copies the frame's
    bool began = false, held = false;
    // A present's effects, drawn when it has a scene view before their point; the main pass then keeps its attachments
    // across the split, as it does at a copy.
    Effects effects = presented && effects_chain_ ? effects_ : Effects{};
    effects.history = presented && effects_chain_ && reflections_ != 0;
    effects.effect_bloom = presented && effects_chain_ && (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0 &&
                           effects_debug_view_.load(std::memory_order_acquire) != 1u &&
                           (effects_hdr_ != nullptr || cover_ != nullptr);
    EffectPoints effects_pts{};
    if (effects.on())
        effects_pts = effect_points(
            frame.views, views,
            [&](uint32_t v) { return frame.views[v].target == SL_TARGET_MAIN && drawable(frame.views[v]); },
            [&](uint32_t v) {
                for (uint32_t c = 0; c < frame.copy_count; ++c)
                    if (frame.copies[c].view.id == v + 1 && current.copy_ok[c])
                        return true;
                return false;
            });
    const bool keep = frame.copy_count != 0 || effects_pts.count != 0 || effects_hdr_ != nullptr;
    // Views are in logical pixels; the target has scale_ pixels a side for each, and display_width_ columns of them,
    // where each view is placed by its anchor.
    const Mapping map = main_mapping();
    // The batches the views draw: the preparation worker's, or when it left the frame unprepared, the views prepared
    // here, each from its first batch.
    const PreparedDraws& ready = prepared_[current.slot];
    const bool is_ready = ready.serial == current.serial;
    const PreparedDraws& prepared = is_ready ? ready : view_draws_;
    Records& r = records_;
    // A present's transforms blend on the GPU when it can, but for the present() marks for the CPU; a frame drawn
    // unpresented is drawn as itself, at alpha 1, on the CPU's path.
    const bool gpu = gpu_blend_ && presented && !present_on_cpu_;
    Blending& b = blending_;
    const bool pending = b.pending;
    const SkinRefs& refs = skin_refs_[current.slot];
    uint32_t transform_count = 0; // the transforms the present wrote, or copied
    bool recorded = false;        // the views' records are on the GPU
    // Writes the views' records and, without the GPU's blend, copies them: with it, they are its pair's template.
    const auto record = [&] {
        if (!is_ready) {
            view_draws_.clear();
            (void)view_draws_.view_batch.resize(views + 1, 0u);
        }
        bool written = begin_records(r, frame.view_count);
        r.bounded = (shadow_level_ && shadow_level_ != shadow_rays) || reflections_ || effects_.bounce ||
                    (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0;
        for (uint32_t v = 0; written && v < views; ++v) {
            const sl_view_desc& view = frame.views[v];
            if (view.target != SL_TARGET_MAIN || !drawable(view)) {
                if (!is_ready && v + 1 < view_draws_.view_batch.size()) {
                    const uint32_t cur = static_cast<uint32_t>(view_draws_.batches.size());
                    view_draws_.view_batch[v] = cur;
                    view_draws_.view_batch[v + 1] = cur;
                }
                continue; // the 2D layer's are drawn in each window; the others were reported at submit
            }
            uint32_t first = is_ready ? ready.view_batch[v] : static_cast<uint32_t>(view_draws_.batches.size());
            if (!is_ready) {
                if (v + 1 < view_draws_.view_batch.size()) {
                    view_draws_.view_batch[v] = first;
                    view_draws_.view_batch[v + 1] = first;
                }
                if (!prepare_view(current, v, 0, view_draws_))
                    continue; // out of memory: the view is not drawn
                if (v + 1 < view_draws_.view_batch.size())
                    view_draws_.view_batch[v + 1] = static_cast<uint32_t>(view_draws_.batches.size());
            }
            written = write_view(r, frame, current, v, map, 0, prepared, first, r.views[v]);
        }
        return upload_records(r, cmd, written);
    };
    // The key light, before the records mark it, for added lights' relief and specular, improved effects' 2.5D
    // volumetric lighting / rain glints, and reflections by rays.
    if (shadow_level_ || reflections_ == SL_REFLECTIONS_RAYS || has_dynamic_lights(lighting_))
        choose_key(current, views);
    if ((lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0 && effects_chain_ &&
        first_world_view(frame.views, views) != UINT32_MAX)
        (void)probe_targets();
    // The copies of the resources made since the last command buffer go first, before anything reads them.
    if (cmd && !record_staged(cmd)) {
        device_->cancel(cmd);
        cmd = nullptr;
    }
    if (cmd) {
        if (rescaled_.load(std::memory_order_relaxed))
            rescale_copy_targets(cmd, frame, current);
        if (presented)
            copy_previous_made(cmd, frame);
        run_morphs(cmd, current);
        // The scene of rays skins its skinned draws by the transforms too, a morphed draw without joints among them,
        // which the frame's other draws may not need.
        const bool ray_skins = rays_ && presented && rays_placed_ && !rays_->handles().empty();
        if (gpu) {
            // The pair's template, recorded at its first present and again when what it holds changes, then the
            // present's own rows and the dispatch that blends the records and the transforms at its alpha. The
            // transforms are written for the skinned draws, and with motion vectors as the next present's history.
            const bool packed = b.serial && b.serial == frame.serial && b.previous_serial == frame.previous_serial;
            transform_count = motion_ || refs.count || ray_skins ? frame.xform_count : 0;
            recorded = packed && reserve_transforms(transform_count);
            r.skins = b.transforms[b.current ^ 1];
            r.skins_previous = b.previous;
            r.skins_ready = refs.count != 0 && transform_count != 0;
            PairKey key = pair_key(frame, map, 0);
            key.skins = r.skins_ready;
            const bool cached = r.keyed && r.image && is_ready && r.key == key;
            if (recorded && !cached) {
                r.gpu = true;
                recorded = record();
                r.map = map;
                r.key = key;
                r.keyed = recorded && is_ready;
            }
            recorded = recorded && write_present_rows(r, frame, prepared) &&
                       run_blend(cmd, r, frame, !cached, transform_count, true);
            if (!recorded) {
                r.keyed = false;
                if (packed && !b.logged)
                    SL_WARN("render", "the GPU sink's blend between ticks could not be recorded: frames are not drawn");
                b.logged = b.logged || packed;
            }
        } else {
            copy_transforms(cmd, frame, current, ray_skins);
            r.gpu = false;
            r.keyed = false; // its calls and views are this frame's now
            r.skins = skin_transforms_.data;
            r.skins_previous = skin_transforms_.previous;
            r.skins_ready = skin_transforms_.ready && refs.count != 0;
            transform_count = frame.xform_count;
            recorded = record();
        }
        // The scene's ray structures, the skinned draws' by the transforms just written.
        if (rays_ && presented && rays_placed_) {
            rays_done(false); // a held build never submitted
            // Under the sky stand-in, only characters cast key shadows, matching raster shadow maps.
            if (shadow_.sky) {
                for (RayDraw& rd : rays_->draws())
                    if (rd.draw < current.classes.size() && current.classes[rd.draw].cls != SL_DRAW_CLASS_CHARACTER)
                        rd.mask = static_cast<uint8_t>(rd.mask & ~SL_RAY_MASK_CASTS_SHADOWS);
            }
            // Each draw's hit record, for reflections by rays, once the small copies this command buffer records are
            // there (record_hit_copies): the first present after a live choice shades its hits as a start's does.
            rays_->effect_proxies().clear();
            if (reflections_ == SL_REFLECTIONS_RAYS) {
                Vector<HitRecord>& hits = rays_->hit_records();
                Vector<RayDraw>& draws = rays_->draws();
                if (hits.resize(draws.size())) {
                    for (size_t i = 0; i < draws.size(); ++i)
                        hits[i] = hit_record_of(frame, draws[i]);
                } else
                    hits.clear(); // out of memory: the build uploads none, and the march stands in
                if ((lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0 && !current.effect_reflectors.empty()) {
                    Vector<RayScene::EffectProxy>& proxies = rays_->effect_proxies();
                    (void)proxies.reserve(current.effect_reflectors.size());
                    for (const FrameEffectReflector& er : current.effect_reflectors) {
                        if (er.draw >= frame.draw_count)
                            continue;
                        const sl_draw_desc& d = frame.draws[er.draw].desc;
                        const MaterialMirror& mat = materials_[handle_index(d.material.id)];
                        const HitRecipe& recipe = mat.hits;
                        uint32_t layer = hit_none, sampling = 0;
                        const uint32_t slot = recipe.texture != HitRecipe::none ? recipe.texture : 0u;
                        if (er.has_tex && slot < d.texture_count && d.textures) {
                            const uint32_t tid = d.textures[slot].texture.id;
                            const size_t tindex = handle_index(tid);
                            if (tid && tindex < hits_.ready.size() &&
                                static_cast<uint32_t>(hits_.ready[tindex]) == tid) {
                                const TextureMirror& tm = textures_[tindex];
                                layer = static_cast<uint32_t>(hits_.ready[tindex] >> 32);
                                sampling = hit_sampling(static_cast<uint32_t>(SL_WRAP_CLAMP),
                                                        static_cast<uint32_t>(SL_WRAP_CLAMP), tm.swizzle);
                            }
                        }
                        RayScene::EffectProxy ep{};
                        ep.transform[0][0] = er.half[0];
                        ep.transform[0][3] = er.center[0];
                        ep.transform[1][1] = er.half[1];
                        ep.transform[1][3] = er.center[1];
                        ep.transform[2][2] = er.half[2];
                        ep.transform[2][3] = er.center[2];
                        ep.draw = er.draw;
                        ep.hit.layer = layer;
                        ep.hit.matrix[0][0] = 1.0f;
                        ep.hit.matrix[1][1] = 1.0f;
                        ep.hit.constant = layer != hit_none ? er.tint : er.color;
                        ep.hit.material = 0xFFFFFFFFu;
                        ep.hit.ambient = 0xFFFFFFFFu;
                        uint32_t hflags =
                            hit_blended | hit_effect_proxy | hit_rasterized | (er.src_one ? hit_add_one : hit_additive);
                        if (layer != hit_none && ((recipe.flags & hit_alpha_tex) || !er.src_one))
                            hflags |= hit_alpha_tex;
                        ep.hit.flags = hflags;
                        ep.hit.sampling = sampling;
                        if (!proxies.push_back(ep))
                            break;
                        // Avoid double-counting a flat retained billboard already placed as a blended RayDraw.
                        for (RayDraw& rd : draws)
                            if (rd.draw == er.draw && rd.mask == SL_RAY_MASK_BLENDED)
                                rd.mask = 0;
                    }
                }
            }
            const bool skins = ray_skins && (gpu ? recorded && transform_count : skin_transforms_.ready);
            rays_building_ =
                rays_->build(cmd, skins ? r.skins : nullptr, skins ? transform_count : 0, ray_morphs(current));
            rays_placed_ = false;
        }
        // The added lights, which the main pass's receivers and improved effects read: skip binning/uploading when none
        // of the drawn views can receive added lights (e.g., draw_unpresented shadow-map / 2D copy views).
        if (has_dynamic_lights(lighting_)) {
            bool any_lit_view = false;
            for (uint32_t w = 0; w < views; ++w)
                if (drawable(frame.views[w]) && lights_view(frame.views[w])) {
                    any_lit_view = true;
                    break;
                }
            if (any_lit_view)
                recorded = upload_lights(cmd, frame) && recorded;
        }
        // The shadow maps, which the main pass's receivers read.
        if (shadow_level_)
            draw_shadows(cmd, frame, current, views, prepared, map, recorded, presented);
        // The mirror, which the main pass's reflective draws blend in; or the scene the last present kept, which
        // they march.
        mirror_.drawn = false;
        const uint32_t fv = first_world_view(frame.views, views);
        mirror_.eyed = fv != UINT32_MAX;
        if (mirror_.eyed)
            mirror_.eye = frame.views[fv].camera.view;
        if (presented) {
            screen_history_ = screen_kept_;
            screen_kept_ = {};
            surround_pending_ = screen_history_.kept;
            if (screen_kept())
                reflect_screen_presents_.fetch_add(1, std::memory_order_relaxed);
        }
        if (reflections_ == SL_REFLECTIONS_PLANAR)
            draw_reflection(cmd, frame, current, views, prepared, map, recorded, presented);
        if ((reflections_ || effects_.bounce || (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0) && recorded) {
            draw_probe(cmd, frame, current, views, prepared, map, recorded);
            if (probe_.last_cut) {
                screen_history_ = {};
                surround_pending_ = false;
            }
            if (effects_chain_)
                effects_chain_->update_irradiance(cmd, probe_.last_cut, effects_.bounce,
                                                  (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0);
        }
        // Off the plane, the march through the kept scene and live 6-face probe, at half size, which the reflective
        // draws read.
        surfaces_.marched = false;
        if (reflections_ && recorded &&
            (screen_kept() || (surround_.kept && effects_chain_ && effects_chain_->surroundings())))
            draw_surfaces(cmd, frame, current, views, prepared, map);
        // Opaque scene depth snapshot (1x) for soft-particle depth fade, drawn only when a 3D view has soft effects.
        soft_depth_drawn_ = false;
        soft_depth_view_ = UINT32_MAX;
        soft_depth_view_count_ = 0;
        effect_volume_drawn_ = false;
        effect_volume_view_ = UINT32_MAX;
        if (recorded && depth_samplable_ && has_dynamic_lights(lighting_)) {
            draw_soft_depth(cmd, frame, current, views, prepared);
            if (soft_depth_drawn_ && (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0 && shadow_level_ == shadow_rays &&
                rays_traced() && effects_chain_ && added_.data)
                draw_effect_volume(cmd, frame, current, views, prepared, map);
        }
        // The main pass, kept for record_main_pass: held for the bound window's present, which may draw it straight
        // into its image, or recorded here.
        main_pass_ = {frame, &current, &prepared, views, recorded, keep, draw_scale_, map, effects, effects_pts};
        held = presented && hold;
        began = held || record_main_pass(cmd, nullptr, 0, 0);
        if (!began) {
            device_->cancel(cmd);
            morph_slots_[current.slot].serial = 0; // its morphs went with it
        } else
            drawn_scale_ = draw_scale_; // the pass clears the whole target
    }
    if (!began) {
        if (!present_failed_logged_)
            SL_ERROR("render", "the GPU sink could not begin a frame: frames are not drawn");
        present_failed_logged_ = true;
        staged_done(false);
        rays_done(false);
        if (gpu) { // nothing it recorded runs
            r.keyed = false;
            b.shown = false;
            b.pending = pending;
        }
        if (presented)
            close_present(false);
        release_retired();
        return;
    }
    if (held) {
        // Submitted by the window's present, which records after it (submit_present). Its staged copies and the
        // blend's transforms count as submitted from here; a failed submit, which only a lost device gives, undoes
        // the blend's as below.
        held_ = {cmd, presents_.load(std::memory_order_relaxed) + 1, true, gpu, pending};
        staged_done(true);
        if (gpu && recorded && transform_count) {
            b.current ^= 1;
            b.shown = transform_count == frame.xform_count;
            b.shown_count = transform_count;
        } else if (gpu) {
            b.shown = false;
        }
        return;
    }
    // Numbered, each with a fence in the place finish_presents emptied: the GPU runs the work in the order it is
    // submitted, so a present finished means every one before it, and every window's present, finished too.
    const uint64_t number = presents_.load(std::memory_order_relaxed) + 1;
    if (present_open_ && !present_start_)
        present_start_ = sl_time_now_ns(); // the present's first submit, this one or draw_unpresented's
    gpu::Fence* fence = device_->submit_with_fence(cmd);
    in_flight_[number % presents_in_flight] = {fence, number};
    staged_done(fence != nullptr);
    rays_done(fence != nullptr);
    if (fence) {
        submitted_ns_ = sl_time_now_ns();
        presents_.store(number, std::memory_order_release);
    } else if (!present_failed_logged_) {
        SL_ERROR("render", "the GPU sink could not submit a frame");
        present_failed_logged_ = true;
    }
    // The transforms the dispatch wrote are the shown ones from now on, the next present's history.
    if (gpu && fence && recorded && transform_count) {
        b.current ^= 1;
        b.shown = transform_count == frame.xform_count;
        b.shown_count = transform_count;
    } else if (gpu) {
        b.shown = false;
    }
    if (gpu && !fence) { // nothing it recorded ran
        r.keyed = false;
        b.pending = pending;
    }
    if (presented && fence && recorded && blend_hook_.presented)
        tell_blend_hook(r, false, transform_count);
    if (presented)
        close_present(fence != nullptr);
    release_retired();
}

bool GpuSink::record_main_pass(gpu::CommandBuffer* cmd, gpu::Texture* image, uint32_t width, uint32_t height) {
    const MainPass& m = main_pass_;
    device_->push_debug_group(cmd, "main_scene");
    bool main_group_open = true;
    const auto close_main_group = [&] {
        for (uint32_t c = 0; c < m.frame.copy_count; ++c) {
            const uint32_t tid = m.frame.copies[c].texture.id;
            if (!tid)
                continue;
            ScaledCopy& sc = scaled_copies_[handle_index(tid)];
            if (sc.id == tid)
                sc.feedback_reading = false;
        }
        if (main_group_open) {
            device_->pop_debug_group(cmd);
            main_group_open = false;
        }
    };
    const sl_resolved_frame& frame = m.frame;
    if (frame.copy_count != 0 && m.current) {
        for (uint32_t c = 0; c < frame.copy_count; ++c) {
            if (!m.current->copy_ok[c])
                continue;
            const uint32_t tid = frame.copies[c].texture.id;
            if (!tid)
                continue;
            uint32_t first_view = frame.copies[c].view.id;
            bool earlier_entry = false;
            for (uint32_t c2 = 0; c2 < frame.copy_count; ++c2) {
                if (!m.current->copy_ok[c2] || frame.copies[c2].texture.id != tid)
                    continue;
                if (c2 < c)
                    earlier_entry = true;
                first_view = std::min(first_view, frame.copies[c2].view.id);
            }
            if (earlier_entry)
                continue;
            bool read_before_copy = false;
            for (uint32_t i = 0; i < frame.draw_count && !read_before_copy; ++i) {
                if (!m.current->draw_ok[i] || frame.draws[i].view.id > first_view)
                    continue;
                const sl_draw_desc& d = frame.draws[i].desc;
                for (uint32_t s = 0; s < d.texture_count; ++s)
                    if (d.textures[s].texture.id == tid) {
                        read_before_copy = true;
                        break;
                    }
            }
            if (!read_before_copy)
                continue;
            const TextureMirror& t = textures_[handle_index(tid)];
            if (!t.texture || !t.copy_target || device_scale(t) != scale_)
                continue;
            ScaledCopy& sc = scaled_copies_[handle_index(tid)];
            if (sc.id != tid) {
                retire(sc.texture);
                retire(sc.feedback);
                retire(sc.levels);
                retire(sc.effect_dequant);
                sc = {tid, nullptr, t.scale};
            }
            const uint32_t w = (t.size & 0xFFFFu) * scale_, h = (t.size >> 16) * scale_;
            if (!sc.feedback) {
                gpu::TextureDesc desc{};
                desc.type = gpu::TextureType::tex2d;
                desc.format = gpu::Format::rgba8_unorm;
                desc.usage = gpu::texture_color_target | gpu::texture_sampler;
                desc.width = w;
                desc.height = h;
                desc.debug_name = "copy target feedback";
                sc.feedback = device_->create_texture(desc);
                sc.feedback_serial = ~uint64_t{0};
                if (sc.feedback)
                    feedback_any_.store(true, std::memory_order_release);
            }
            if (sc.feedback && sc.feedback_serial != frame.serial) {
                gpu::Texture* const primary = sc.texture ? sc.texture : t.texture;
                gpu::BlitDesc blit{};
                blit.source = {primary, 0, 0, 0, 0, 0, w, h, 0};
                blit.destination = {sc.feedback, 0, 0, 0, 0, 0, w, h, 0};
                blit.filter = gpu::Filter::nearest;
                blit.load = gpu::LoadOp::dont_care;
                if (device_->blit(cmd, blit))
                    sc.feedback_serial = frame.serial;
            }
            if (sc.feedback && sc.feedback_serial == frame.serial)
                sc.feedback_reading = true;
        }
    }
    const Records& r = records_;
    const bool larger = image && (width != target_width_ || height != target_height_);
    // The first view's clear, where it clears color and depth over the whole target, is the pass's load op: the
    // first drawable view's alone, before anything else is drawn.
    load_view_ = 0;
    constexpr uint32_t both = SL_VIEW_CLEAR_COLOR | SL_VIEW_CLEAR_DEPTH;
    for (uint32_t v = 0; first_clear_ && m.recorded && v < m.views; ++v) {
        const sl_view_desc& view = frame.views[v];
        if (view.target != SL_TARGET_MAIN || !drawable(view))
            continue;
        const gpu::Rect c = covered_pixels(r.views[v].area.viewport, r.views[v].area.scissor);
        if (r.views[v].written && (view.flags & both) == both && c.x == 0 && c.y == 0 &&
            static_cast<uint32_t>(c.width) == target_width_ && static_cast<uint32_t>(c.height) == target_height_) {
            load_view_ = v + 1;
            load_color_ = view.clear_color;
            load_depth_ = std::isnan(view.clear_depth) ? 1.0f : std::clamp(view.clear_depth, 0.0f, 1.0f);
        }
        break;
    }
    gpu::RenderPass* pass = begin_main_pass(cmd, true, m.keep, image, larger ? image_depth_ : nullptr);
    if (!pass) {
        load_view_ = 0;
        close_main_group();
        if (!present_failed_logged_)
            SL_ERROR("render", "the GPU sink could not begin a frame: frames are not drawn");
        present_failed_logged_ = true;
        return false;
    }
    if (load_view_)
        load_clears.fetch_add(1, std::memory_order_relaxed);
    // An image larger than the target on its right or bottom, cleared to the first view's color, has its bars made
    // black again before the views, which draw only inside the target.
    const sl_vec4& lc = load_color_;
    if (larger && load_view_ && (lc.x != 0.0f || lc.y != 0.0f || lc.z != 0.0f || lc.w != 1.0f)) {
        device_->set_viewport(pass, {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f});
        const auto bar = [&](uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
            if (!w || !h)
                return;
            device_->set_scissor(pass, {static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(w),
                                        static_cast<int32_t>(h)});
            draw_clear(cmd, pass, clear_pipelines_[clear_color], 1.0f, {0.0f, 0.0f, 0.0f, 1.0f});
        };
        bar(target_width_, 0, width - target_width_, height);
        bar(0, target_height_, target_width_, height - target_height_);
    }

    const float drawn_w = static_cast<float>(drawn_width(m.draw_scale)),
                drawn_h = static_cast<float>(drawn_height(m.draw_scale));
    const bool placed = m.effects.on() && m.effects_points.count != 0;
    if (m.effects.on() && !placed)
        effects_unplaced_.fetch_add(1, std::memory_order_relaxed);
    // With improved effects active, over-scene particle views (SL_VIEW_OVER_SCENE) render in the main scene before
    // draw_effects() so projected particle sprites (fireballs, explosions, tech sparks, flares) write HDR radiance
    // into cover and participate in multi-scale HDR bloom while staying protected from ambient occlusion.
    const bool over_in_scene = (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0;
    MainPassState ps{pass, false, false, {}, m.keep, false};
    uint32_t point_idx = 0;
    bool counted_bloom = false, counted_ao = false;
    // The effects, then the views over the scene and the HUD's draws drawn at each point, over its finished scene,
    // in their views' order.
    const auto effects_and_over = [&](const EffectPoint& pt, uint32_t idx) {
        if (idx + 1 == m.effects_points.count)
            close_main_group();
        if (ps.in_effects_hdr && ps.pass) {
            device_->end_render_pass(ps.pass);
            ps.pass = nullptr;
            ps.in_effects_hdr = false;
        }
        gpu::Texture* eff_tex = nullptr;
        if (effects_hdr_) {
            if (ps.effects_hdr_dirty) {
                eff_tex = effects_hdr_;
            } else if (effects_debug_view_.load(std::memory_order_acquire) >= 2u) {
                if (ps.pass) {
                    device_->end_render_pass(ps.pass);
                    ps.pass = nullptr;
                }
                if (gpu::RenderPass* clr = begin_effects_hdr_pass(cmd, true, ps.keep)) {
                    device_->end_render_pass(clr);
                    eff_tex = effects_hdr_;
                }
            }
        }
        ps.pass = draw_effects(cmd, ps.pass, pt, idx, counted_bloom, counted_ao, eff_tex);
        ps.effects_hdr_dirty = false;
        ps.effects_region = {};
        ps.in_effects_hdr = false;
        ps.after_effects = (idx + 1 == m.effects_points.count);
        gpu::DebugGroup over_group(*device_, cmd, "main_over_hud");
        for (uint32_t v = pt.hud_from; ps.pass && m.recorded && v < pt.before; ++v) {
            const sl_view_desc& view = frame.views[v];
            if (view.target != SL_TARGET_MAIN || !drawable(view) || !r.views[v].written)
                continue;
            if (!over_in_scene && drawn_at_point(pt, view, v))
                draw_view(cmd, ps.pass, frame, *m.current, v, 0, *m.prepared, r, r.views[v]);
            else if (hud_at_point(pt, view, v))
                draw_view(cmd, ps.pass, frame, *m.current, v, 0, *m.prepared, r, r.views[v], Calls::hud);
        }
        return ps.pass != nullptr;
    };
    for (uint32_t v = 0; v < m.views; ++v) {
        const sl_view_desc& view = frame.views[v];
        if (view.target != SL_TARGET_MAIN || !drawable(view))
            continue;
        while (placed && point_idx < m.effects_points.count && m.effects_points.points[point_idx].before <= v) {
            if (!effects_and_over(m.effects_points.points[point_idx], point_idx)) {
                ps.pass = nullptr;
                break;
            }
            ++point_idx;
        }
        if (!ps.pass)
            break;
        const EffectPoint* const cur_pt =
            placed && point_idx < m.effects_points.count ? &m.effects_points.points[point_idx] : nullptr;
        if (cur_pt && !over_in_scene && drawn_at_point(*cur_pt, view, v))
            continue; // no copy follows it (effect_points)
        if (m.recorded && r.views[v].written)
            draw_view(cmd, ps.pass, frame, *m.current, v, 0, *m.prepared, r, r.views[v],
                      cur_pt && hud_at_point(*cur_pt, view, v) ? Calls::scene : Calls::all, !image,
                      !image ? &ps : nullptr);

        // The view's copies, each between passes on the main target, then its clear in the next. A stretched view's
        // read the logical size in the middle (or its split-screen tile's centered slice when narrower than the frame),
        // and a view's of the game's 2D where it stands at a UI scale of 100.
        // A frame with copies is not drawn into a window's image (draws_straight).
        Place copied = frame_place(view);
        if (anchor_column(raw(view.anchor)) == SL_ANCHOR_STRETCH && view.viewport.width > 0.0f &&
            view.viewport.height > 0.0f && view.viewport.width < static_cast<float>(width_)) {
            const sl_rect vp_tile{static_cast<int32_t>(std::lround(view.viewport.x)),
                                  static_cast<int32_t>(std::lround(view.viewport.y)),
                                  static_cast<uint32_t>(std::lround(view.viewport.width)),
                                  static_cast<uint32_t>(std::lround(view.viewport.height))};
            copied = render::place(display(game_ui_scale), SL_ANCHOR_CENTER, false, {}, vp_tile);
        }
        for (uint32_t c = 0; ps.pass && c < frame.copy_count; ++c) {
            const sl_copy_desc& copy = frame.copies[c];
            if (copy.view.id != v + 1 || !m.current->copy_ok[c])
                continue;
            if (ps.in_effects_hdr || ps.effects_hdr_dirty) {
                if (!flush_effects_hdr(cmd, ps, false))
                    break;
            } else {
                device_->end_render_pass(ps.pass);
                ps.pass = nullptr;
            }
            run_copy(cmd, copy, copied, m.map);
            ps.pass = begin_main_pass(cmd, false, m.keep);
            const uint32_t after = copy.flags & (SL_COPY_FLAG_CLEAR_COLOR | SL_COPY_FLAG_CLEAR_DEPTH);
            if (ps.pass && after) {
                const bool whole = copy.source.width == 0;
                const bool full_frame =
                    view.tile.width == 0 &&
                    (whole || (copy.source.x <= 0 && int64_t{copy.source.x} + copy.source.width >= width_ &&
                               copy.source.y <= 0 && int64_t{copy.source.y} + copy.source.height >= height_));
                device_->set_viewport(ps.pass, {0.0f, 0.0f, drawn_w, drawn_h, 0.0f, 1.0f});
                device_->set_scissor(
                    ps.pass, full_frame ? gpu::Rect{0, 0, static_cast<int32_t>(drawn_w), static_cast<int32_t>(drawn_h)}
                                        : (whole ? columns(copied, m.map, 0, 0, width_, height_)
                                                 : columns(copied, m.map, copy.source.x, copy.source.y,
                                                           int64_t{copy.source.x} + copy.source.width,
                                                           int64_t{copy.source.y} + copy.source.height)));
                draw_clear(cmd, ps.pass,
                           clear_pipelines_[after == SL_COPY_FLAG_CLEAR_COLOR   ? clear_color
                                            : after == SL_COPY_FLAG_CLEAR_DEPTH ? clear_depth
                                                                                : clear_both],
                           copy.clear_depth, copy.clear_color);
            }
        }
        if (!ps.pass)
            break;
    }
    while (ps.pass && placed && point_idx < m.effects_points.count) {
        if (!effects_and_over(m.effects_points.points[point_idx], point_idx)) {
            ps.pass = nullptr;
            break;
        }
        ++point_idx;
    }
    const bool pass_ok = ps.pass != nullptr;
    if (ps.in_effects_hdr || ps.effects_hdr_dirty)
        (void)flush_effects_hdr(cmd, ps, false);
    load_view_ = 0;
    if (ps.pass)
        device_->end_render_pass(ps.pass);
    else if (!pass_ok && !present_failed_logged_) {
        SL_ERROR("render", "the GPU sink could not resume a frame after a copy or its effects: the rest is not drawn");
        present_failed_logged_ = true;
    }
    close_main_group();
    return true;
}

gpu::RenderPass* GpuSink::draw_effects(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, const EffectPoint& at,
                                       uint32_t point_index, bool& counted_bloom, bool& counted_ao,
                                       gpu::Texture* effects_hdr) {
    const MainPass& m = main_pass_;
    const uint32_t v = at.scene;
    const sl_view_desc& view = m.frame.views[v];
    // The scene view's pixels and its projection as its draws had them: a stretched view's centered draws widened.
    const ViewArea area = view_area(view, m.map);
    Mat44 projection = view.camera.projection;
    if (area.at.stretched)
        apply_columns(projection, column_place(SL_ANCHOR_CENTER));
    const bool multi = m.effects_points.count > 1;
    // The occlusion the last present kept is blended in where a single scene view continues it; disjoint split tiles
    // skip cross-tile temporal reuse so each tile's AO/bounce stays isolated without multiplying history VRAM.
    const bool continues = !multi && m.frame.view_history && m.frame.view_history[v];
    const EffectChain::Scene scene{covered_pixels(area.viewport, area.scissor),
                                   area.viewport,
                                   projection,
                                   view.camera.view,
                                   continues,
                                   world_meter_};
    // The depth it reads: the main depth at one sample, else its resolved color; neither, no occlusion.
    gpu::Texture* const depth =
        samples_ > 1 ? (depth_colors_ ? depth_color_ : nullptr) : (depth_sampled_ ? depth_ : nullptr);
    if (pass)
        device_->end_render_pass(pass);
    const bool keep_probe = (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0;
    Effects point_effects = m.effects;
    if (multi && point_index != 0)
        point_effects.history = false;
    const bool drew = effects_chain_->draw(
        cmd, point_effects, {color_, depth, cover_, target_width_, target_height_, effects_hdr, keep_probe}, scene);
    // The scene kept for the next present's screen-space reflections, with the camera it was drawn from.
    if (effects_chain_->drew_history()) {
        const EffectChain::History& h = effects_chain_->history();
        screen_kept_.kept = true;
        clip_from_world(projection, view.camera.view, screen_kept_.clip_from_world);
        std::memcpy(screen_kept_.screen, h.screen, sizeof h.screen);
        std::memcpy(screen_kept_.limit, h.limit, sizeof h.limit);
        // A perspective view's camera and far distance, which the surroundings are kept around.
        KeyReach reach{};
        screen_kept_.around = key_reach(view, reach);
        if (screen_kept_.around) {
            std::memcpy(screen_kept_.eye, reach.camera, sizeof reach.camera);
            screen_kept_.far = reach.far;
        }
    }
    // After effects finish, keep MSAA/depth attachments if another effect point or copy pass occurs later or if
    // effects_hdr_ is active (later 3D views such as post-marker technique strips may switch into effects_hdr_).
    bool keep_after = effects_hdr_ != nullptr || (point_index + 1 < m.effects_points.count);
    for (uint32_t c = 0; !keep_after && c < m.frame.copy_count; ++c)
        if (m.current->copy_ok[c] && m.frame.copies[c].view.id > at.before) {
            keep_after = true;
            break;
        }
    pass = begin_main_pass(cmd, false, keep_after);
    if (!pass)
        return nullptr;
    const EffectChain::Attachments attachments{color_format_,
                                               motion_ ? motion_format : gpu::Format::invalid,
                                               depth_color_ms_ ? depth_color_format : gpu::Format::invalid,
                                               cover_ ? cover_format : gpu::Format::invalid,
                                               depth_format_,
                                               samples_};
    if (drew && effects_chain_->composite(cmd, pass, attachments)) {
        if (effects_chain_->drew_bloom() && !counted_bloom) {
            counted_bloom = true;
            bloom_presents_.fetch_add(1, std::memory_order_relaxed);
        }
        if (effects_chain_->drew_occlusion() && !counted_ao) {
            counted_ao = true;
            occlusion_presents_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return pass;
}

bool GpuSink::draws_straight(gpu::Texture* image, uint32_t width, uint32_t height, gpu::HdrMode hdr) {
    const uint32_t tw = target_width_, th = target_height_;
    if (hdr != gpu::HdrMode::none || !straight_ || main_pass_.keep || color_ms_ || effects_hdr_ ||
        main_pass_.draw_scale < ceiling_ || width < tw || height < th ||
        device_->texture_desc(image).format != color_format_)
        return false;
    // Motion vectors are drawn at the target's size, which a larger image's attachments cannot mix with.
    const bool larger = width != tw || height != th;
    if (larger && (motion_ || cover_))
        return false;
    const Letterbox box = letterbox(tw, th, width, height);
    if (box.x != 0 || box.y != 0 || box.width != tw || box.height != th ||
        (post_ && post_->draws(tw, th, tw, th, width, height, hdr)))
        return false;
    if (larger && (width != image_depth_width_ || height != image_depth_height_)) {
        device_->release(image_depth_);
        gpu::TextureDesc desc{};
        desc.type = gpu::TextureType::tex2d;
        desc.format = depth_format_;
        desc.usage = gpu::texture_depth_target;
        desc.width = width;
        desc.height = height;
        desc.debug_name = "window image depth";
        image_depth_ = device_->create_texture(desc);
        // Not tried again at this size when the GPU cannot make it: the window keeps its copy.
        image_depth_width_ = width;
        image_depth_height_ = height;
    }
    return !larger || image_depth_;
}

bool GpuSink::submit_present() {
    const Held h = held_;
    held_ = {};
    if (h.pass)
        (void)record_main_pass(h.cmd, nullptr, 0, 0); // logs a failure
    if (present_open_ && !present_start_)
        present_start_ = sl_time_now_ns();
    gpu::Fence* fence = device_->submit_with_fence(h.cmd);
    in_flight_[h.number % presents_in_flight] = {fence, h.number};
    staged_done(fence != nullptr); // what the window's present recorded after the present
    rays_done(fence != nullptr);   // the held present's build
    if (fence) {
        submitted_ns_ = sl_time_now_ns();
        presents_.store(h.number, std::memory_order_release);
    } else {
        if (!present_failed_logged_)
            SL_ERROR("render", "the GPU sink could not submit a frame");
        present_failed_logged_ = true;
        records_.keyed = false; // nothing it recorded ran
        if (h.gpu) {
            blending_.shown = false;
            blending_.pending = h.pending;
        }
    }
    close_present(fence != nullptr);
    release_retired();
    return fence != nullptr;
}

void GpuSink::replay_main() {
    main_stale_ = false;
    gpu::CommandBuffer* cmd = device_->acquire_command_buffer();
    if (!cmd)
        return;
    if (record_main_pass(cmd, nullptr, 0, 0))
        (void)device_->submit(cmd);
    else
        device_->cancel(cmd);
}

bool GpuSink::drawable(const sl_view_desc& view) {
    const sl_viewport& in = view.viewport;
    return anchor_valid(raw(view.anchor)) && std::isfinite(in.x) && std::isfinite(in.y) && std::isfinite(in.width) &&
           std::isfinite(in.height) && std::isfinite(in.min_depth) && std::isfinite(in.max_depth) && in.width >= 0.0f &&
           in.height >= 0.0f;
}

// A combiner draw's generators and the blended matrices it gives them (GenerateUniforms).
uint32_t GpuSink::make_generate(const sl_resolved_frame& frame, const sl_draw_desc& d, const MeshMirror& mesh,
                                const MaterialMirror* material, GenerateUniforms& g) const {
    g = {};
    const uint32_t count = material ? material->texgen_count : 0;
    g.texgen_count = count;
    if (material) {
        g.channel_count = material->channel_count;
        g.lights = material->lights ? 1u : 0u;
        const PipelineKey& l = mesh.layout;
        for (uint32_t n = 0; n < 8; ++n)
            if ((n ? l.uv_formats[n - 1] : l.uv_format) != no_uv)
                g.inputs |= 1u << n;
        g.inputs |= (l.color_format != no_color ? 1u << 8 : 0u) | (l.color1_format != no_color ? 1u << 9 : 0u) |
                    (l.normal_format != no_vector ? 1u << 10 : 0u) | (l.binormal_format != no_vector ? 1u << 11 : 0u) |
                    (l.tangent_format != no_vector ? 1u << 12 : 0u);
        std::memcpy(g.texgens, material->texgens, sizeof g.texgens);
    }
    for (uint32_t n = 0; n < count; ++n)
        for (uint32_t m = 0; m < 2; ++m) {
            // A zero handle, or one past the draw's, is the identity.
            const uint32_t entry = m * SL_COMBINER_MAX_TEXGENS + n;
            const uint32_t id = entry < d.texture_xform_count ? d.texture_xforms[entry].id : 0;
            const sl_mat34 matrix = id && id <= frame.xform_count ? frame.xforms[id - 1] : sl_mat34_identity();
            std::memcpy(g.rows[n][m * 3], matrix.m, sizeof matrix.m);
        }
    return static_cast<uint32_t>(offsetof(GenerateUniforms, rows) + count * sizeof g.rows[0]);
}

GpuSink::ViewArea GpuSink::view_area(const sl_view_desc& view, const Mapping& map) const {
    const sl_viewport& in = view.viewport;
    const Place at = place(view);
    const auto column = [&](float x) { return static_cast<float>(map_column(at, map, x)); };
    const auto row = [&](float y) { return static_cast<float>(map_row(at, map, y)); };
    const float logical_w = static_cast<float>(width_), logical_h = static_cast<float>(height_);
    gpu::Viewport vp{column(0.0f), row(0.0f), column(logical_w) - column(0.0f), row(logical_h) - row(0.0f), 0.0f, 1.0f};
    if (in.width > 0.0f && in.height > 0.0f)
        vp = {column(in.x), row(in.y), column(in.x + in.width) - column(in.x), row(in.y + in.height) - row(in.y),
              0.0f,         1.0f};
    if (in.min_depth != 0.0f || in.max_depth != 0.0f) {
        vp.min_depth = std::clamp(in.min_depth, 0.0f, 1.0f);
        vp.max_depth = std::clamp(in.max_depth, 0.0f, 1.0f);
    }
    gpu::Rect scissor = columns(at, map, 0, 0, width_, height_);
    int64_t x0 = 0, x1 = width_;
    if (view.scissor.width > 0) {
        x0 = std::clamp<int64_t>(view.scissor.x, 0, width_);
        const int64_t y0 = std::clamp<int64_t>(view.scissor.y, 0, height_);
        x1 = std::clamp<int64_t>(int64_t{view.scissor.x} + view.scissor.width, x0, width_);
        const int64_t y1 = std::clamp<int64_t>(int64_t{view.scissor.y} + view.scissor.height, y0, height_);
        scissor = columns(at, map, x0, y0, x1, y1);
    }
    const bool tiled = (view.flags & SL_VIEW_2D) != 0 && !at.stretched && tile_valid(view.tile);
    if (tiled) {
        const Place stretched{.stretched = true};
        const gpu::Rect tb = columns(stretched, map, view.tile.x, view.tile.y, int64_t{view.tile.x} + view.tile.width,
                                     int64_t{view.tile.y} + view.tile.height);
        const int32_t sx0 = std::max(scissor.x, tb.x);
        const int32_t sy0 = std::max(scissor.y, tb.y);
        const int32_t sx1 = std::min(scissor.x + scissor.width, tb.x + tb.width);
        const int32_t sy1 = std::min(scissor.y + scissor.height, tb.y + tb.height);
        scissor = {sx0, sy0, std::max(sx1 - sx0, 0), std::max(sy1 - sy0, 0)};
    }
    ViewArea area;
    area.viewport = vp;
    area.scissor = scissor;
    area.at = at;
    area.range_width = vp.width;
    if (!edges_view(view))
        return area;
    // An edges view: the display's columns (or its tile's proportionally widened columns) for its viewport, its rows
    // as they are, and its place folded into its draws' clip x. Its scissor reaches a side of the display (or tile)
    // where both it and the viewport reach that edge of the frame (or tile), so a cut view stays cut.
    const bool whole = !(in.width > 0.0f && in.height > 0.0f);
    const double from = whole ? 0.0 : in.x, to = whole ? logical_w : double{in.x} + in.width;
    const Place stretched{.stretched = true};
    const int64_t tx0 = tiled ? int64_t{view.tile.x} : 0;
    const int64_t tx1 = tiled ? int64_t{view.tile.x} + view.tile.width : int64_t{width_};
    const int64_t ty0 = tiled ? int64_t{view.tile.y} : 0;
    const int64_t ty1 = tiled ? int64_t{view.tile.y} + view.tile.height : int64_t{height_};
    const float display_x0 = static_cast<float>(map_column(stretched, map, static_cast<double>(tx0)));
    const float display_x1 = static_cast<float>(map_column(stretched, map, static_cast<double>(tx1)));
    area.edged = true;
    area.edges = edges_place(display(ui_scale_), at, from, to, tiled ? view.tile : sl_rect{});
    area.viewport.x = display_x0;
    area.viewport.width = display_x1 - display_x0;
    const gpu::Rect shown = columns(stretched, map, tx0, ty0, tx1, ty1);
    const int64_t right = int64_t{area.scissor.x} + area.scissor.width;
    const int64_t left = from <= static_cast<double>(tx0) && x0 <= tx0 ? int64_t{shown.x} : int64_t{area.scissor.x};
    const int64_t end = to >= static_cast<double>(tx1) && x1 >= tx1 ? int64_t{shown.x} + shown.width : right;
    area.scissor.x = static_cast<int32_t>(left);
    area.scissor.width = static_cast<int32_t>(std::max<int64_t>(end - left, 0));
    return area;
}

bool GpuSink::begin_records(Records& r, uint32_t view_count) {
    r.rows = 0;
    r.entries.clear();
    r.commands.clear();
    r.calls.clear();
    r.views.clear();
    r.ops.clear();
    r.jobs.clear();
    r.job_rows = 0;
    r.bounds.clear();
    r.bounded = false;
    if (!r.views.resize(view_count))
        return false;
    // The rows are written straight into the transfer buffer, cycled when the GPU still reads its last contents.
    if (r.transfer)
        r.mapped = static_cast<uint8_t*>(device_->map(r.transfer, true));
    else
        grow_records(r, least_records);
    if (!r.mapped)
        return false;
    static_assert(sizeof blend_ == sizeof(Row));
    std::memcpy(r.mapped, &blend_, sizeof blend_);
    r.rows = 1;
    // Each present's blend row.
    if (r.gpu && !r.ops.push_back(BlendOp{{op_copy, 0, 0, 1}, {}, {}}))
        return false;
    return true;
}

bool GpuSink::grow_records(Records& r, size_t size) {
    const uint32_t capacity = std::bit_ceil(std::max(static_cast<uint32_t>(size), least_records));
    // The GPU's blend writes the rows the alpha changes.
    const uint32_t blend = gpu_blend_ ? gpu::buffer_compute_write : 0u;
    gpu::Buffer* data = device_->create_buffer(
        {gpu::buffer_vertex | gpu::buffer_indirect | gpu::buffer_graphics_storage | blend, capacity, "records"});
    gpu::TransferBuffer* transfer = device_->create_transfer_buffer({gpu::TransferUsage::upload, capacity, "records"});
    auto* mapped = data && transfer ? static_cast<uint8_t*>(device_->map(transfer, false)) : nullptr;
    if (mapped && r.mapped)
        std::memcpy(mapped, r.mapped, r.rows * sizeof(Row));
    if (r.mapped)
        device_->unmap(r.transfer);
    device_->release(r.data);
    device_->release(r.transfer);
    if (!mapped) {
        device_->release(data);
        device_->release(transfer);
        data = nullptr;
        transfer = nullptr;
    }
    r.data = data;
    r.transfer = transfer;
    r.mapped = mapped;
    r.capacity = mapped ? capacity : 0;
    return mapped != nullptr;
}

bool GpuSink::write_view(Records& r, const sl_resolved_frame& frame, const Frame& current, uint32_t v,
                         const Mapping& map, uint8_t target, const PreparedDraws& prepared, uint32_t first_batch,
                         ViewRecords& out) {
    // Claims count rows and returns the first's index; UINT32_MAX when out of memory, or past what one buffer can
    // hold. The rows are only written, never read: the transfer buffer may be write-combined.
    const auto claim_rows = [this, &r](size_t count) {
        const size_t at = r.rows;
        if (at + count > most_records / sizeof(Row) ||
            ((at + count) * sizeof(Row) > r.capacity && !grow_records(r, (at + count) * sizeof(Row))))
            return UINT32_MAX;
        r.rows = at + count;
        return static_cast<uint32_t>(at);
    };
    // Appends size bytes of rows, the last zero-filled past them, and returns the first's index, or UINT32_MAX.
    const auto add_rows = [&r, &claim_rows](const void* data, size_t size) {
        const size_t count = (size + sizeof(Row) - 1) / sizeof(Row);
        const uint32_t at = claim_rows(count);
        if (at == UINT32_MAX)
            return UINT32_MAX;
        uint8_t* to = r.mapped + size_t{at} * sizeof(Row);
        std::memcpy(to, data, size);
        std::memset(to + size, 0, count * sizeof(Row) - size);
        return at;
    };
    const sl_view_desc& view = frame.views[v];
    out = {};
    out.area = view_area(view, map);
    out.first = static_cast<uint32_t>(r.calls.size());
    const gpu::Viewport& vp = out.area.viewport;
    const Place& at = out.area.at;
    // A dither's pattern starts where the view's logical frame does (sl_combiner_output): at the target's pixel that
    // holds its column 0 and row 0, a stretched view's frame being the centered one's. CombinerUniforms::fog's bits.
    const Place framed = at.stretched ? frame_place(view) : at;
    const uint32_t dither_start =
        static_cast<uint32_t>(static_cast<int64_t>(std::floor(map_column(framed, map, 0.0))) & 1) << 24 |
        static_cast<uint32_t>(static_cast<int64_t>(std::floor(map_row(framed, map, 0.0))) & 1) << 25;
    const Mat44 clip_from_world = Mat44(view.camera.projection) * Mat34(view.camera.view);
    // With motion vectors, every main-target draw takes the last present's transform too: the pipelines that write
    // none read only the first.
    const bool motion = motion_ && target == 0;
    const sl_camera& previous_camera = frame.previous_cameras ? frame.previous_cameras[v] : view.camera;
    const Mat44 previous_clip_from_world = Mat44(previous_camera.projection) * Mat34(previous_camera.view);
    const Mat34 view_from_world(view.camera.view);
    // The GPU's blend: an operation that writes rows at each present, and a job, a blended draw's block that the
    // present's rows hold after the views' and copies take into its rows. Nothing to add on the CPU.
    const auto add_op = [&r](const BlendOp& op) { return !r.gpu || r.ops.push_back(op); };
    const uint32_t jobs_base = 1 + static_cast<uint32_t>(r.views.size()) * view_rows;
    const auto add_job = [&](uint8_t kind, bool constant, bool ranged, uint32_t j, uint32_t uniforms, uint32_t row) {
        const uint32_t rows = job_rows(kind);
        if (!r.jobs.push_back({kind, constant, ranged, j, uniforms, v, dither_start, r.job_rows}))
            return false;
        for (uint32_t c = 0; c < rows; c += copy_chunk)
            if (!r.ops.push_back(
                    {{op_copy, row + c, jobs_base + r.job_rows + c, std::min(copy_chunk, rows - c)}, {}, {}}))
                return false;
        r.job_rows += rows;
        return true;
    };
    // The view's rows, its viewport's half size in pixels, which motion vectors read, by owner tag
    // (sl_frame::draw_light_owners): each written with its first record.
    uint32_t view_row_of[max_light_owners + 1];
    std::fill(std::begin(view_row_of), std::end(view_row_of), UINT32_MAX);
    // Small direct-mapped cache of written fragment blocks in this view, so alternating materials reuse rows without
    // rewriting write-combined transfer memory.
    struct FragCache {
        uint64_t key = UINT64_MAX;
        uint32_t row = 0;
    };
    FragCache frag_cache[16];
    const auto fragment_key = [](uint32_t entry, bool combiner, bool constant, bool specialized) {
        return uint64_t{entry} << 3 | (combiner ? 4u : 0u) | (constant ? 2u : 0u) | (specialized ? 1u : 0u);
    };
    GenerateUniforms generate, generate_written;
    uint32_t generate_size = 0, generate_row = 0;
    uint32_t generate_ids[SL_COMBINER_MAX_TEXGENS * 2] = {}; // by generator and matrix: an xform id, or 0
    LightUniforms light{};
    struct LightCacheEntry {
        uint32_t channels[SL_COMBINER_LIGHTING_CHANNELS];
        uint32_t colors[4];
        uint32_t ids[SL_COMBINER_MAX_LIGHTS];
        uint32_t slots = 0;
        uint32_t row = UINT32_MAX;
    };
    LightCacheEntry light_cache[8];
    uint8_t light_cache_mask = 0;
    // Skinned draws read the frame's transforms and their handles from storage buffers.
    const SkinRefs& refs = skin_refs_[current.slot];
    const uint32_t per_call = motion ? max_motion_instances : max_instances;
    const uint32_t per_skin_call = motion ? max_skin_motion_instances : max_skin_instances;
    // The shadow pass's cull (caster_cull.hpp): each entry's box, where its records place its draw as the cascades'
    // matrices take the view's (world_clip). box is the last record's; an entry's is added with it, all or none.
    const bool bounding = r.bounded && target == 0;
    const DrawPlace centered = at.stretched ? column_place(SL_ANCHOR_CENTER) : DrawPlace{true};
    CullBox box;
    const auto add_box = [&r](const CullBox& b) {
        if (r.bounded && !r.bounds.push_back(b)) {
            r.bounded = false; // out of memory: nothing is culled
            r.bounds.reset();
        }
    };
    const uint32_t* order = current.order.data();
    for (uint32_t k = current.view_first[v], end = current.view_first[v + 1], next = first_batch; k < end; ++next) {
        // A batch: draws that differ only in their transforms and anchor, so the first stands for all.
        const uint32_t* batch = order + k;
        const uint32_t count = current.batch[k];
        k += count;
        const PreparedBatch& entry = prepared.batches[next];
        if (!entry.pipelines[0])
            continue;
        // The draws the main pass draws: an unseen batch's are only cast or blocked (PreparedBatch::unseen).
        const auto drew = [&out, &entry](uint32_t n) {
            if (entry.unseen)
                return;
            out.draws += n;
            if (entry.specialized)
                out.specialized += n;
            if (entry.unspecialized)
                out.unspecialized += n;
        };
        const MeshMirror& mesh = *entry.mesh;
        const bool skinned = skinned_key(mesh.layout);
        if (skinned && !r.skins_ready)
            continue; // their transforms or handles could not be copied (logged)
        const bool particles = mesh.layout.primitive == SL_PRIMITIVE_PARTICLES;
        // The batch's mesh's bounds where its records can be boxed: a retained triangle mesh's, cast or blocked, at no
        // constant depth, its joints or terms as its pipelines read them.
        const MeshBounds* bounds = nullptr;
        bool bounds_morphed = false;
        if (bounding && (entry.caster || entry.blocker || entry.probe) && !particles && entry.depth_offset == 0.0f &&
            !mesh.layout.vertex_blend && mesh.layout.primitive == SL_PRIMITIVE_TRIANGLES && mesh.id &&
            !is_frame_mesh(mesh.id)) {
            const uint32_t index = handle_index(mesh.id);
            if (index < meshes_.size() &&
                (&mesh == &meshes_[index] || (mesh.morph_targets && meshes_[index].id == mesh.id))) {
                const MeshBounds& b = mesh_bounds_[index];
                if (b.boxed && skinned == !b.joints.empty() && (mesh.layout.weights != 0) == b.weighed) {
                    bounds = &b;
                    bounds_morphed = &mesh != &meshes_[index];
                }
            }
        }
        // The row of the batch's fragment block for a pass, or of blended draw j's with its color or combiner
        // parameters in place of the batch's, which nothing written later shares: on the GPU a job's.
        const auto fragment = [&](bool second, const sl_draw_desc* blended, uint32_t j) {
            const bool constant = second || entry.constant;
            const uint64_t key = fragment_key(entry.uniforms, entry.combiner, constant, entry.specialized);
            const uint32_t slot = static_cast<uint32_t>((entry.uniforms + (constant ? 7u : 0u)) & 15u);
            if (!blended && frag_cache[slot].key == key)
                return frag_cache[slot].row;
            if (blended && r.gpu) {
                const uint8_t kind = entry.combiner ? job_combiner : job_plain;
                uint32_t row = claim_rows(job_rows(kind));
                if (row != UINT32_MAX && !add_job(kind, constant, entry.ranged, j, entry.uniforms, row))
                    row = UINT32_MAX;
                return row;
            }
            uint32_t row;
            if (!entry.combiner) {
                const DrawUniforms plain = plain_block(prepared, entry.uniforms, blended);
                row = add_rows(&plain, sizeof plain);
            } else if (blended) {
                const CombinerUniforms fs = combiner_block(prepared, entry.uniforms, blended, constant, entry.ranged,
                                                           dither_start, out.area, map);
                row = add_rows(&fs, sizeof fs);
            } else {
                // Write directly to the transfer buffer without a 704-byte stack copy, and omit trailing stages[]
                // (256 bytes) that specialized shaders never read (or unused stages past stage_count for general).
                static_assert(offsetof(CombinerUniforms, fog) == sizeof(Row) + 2 * sizeof(uint32_t));
                const CombinerUniforms& src = prepared.combiner[entry.uniforms];
                const uint32_t rows = entry.specialized ? 28u : 28u + src.stage_count;
                row = claim_rows(rows);
                if (row != UINT32_MAX) {
                    Row* const dst = reinterpret_cast<Row*>(r.mapped) + row;
                    const auto* bytes = reinterpret_cast<const uint8_t*>(&src);
                    std::memcpy(&dst[0], bytes, sizeof(Row));
                    Row row1;
                    std::memcpy(&row1, bytes + sizeof(Row), sizeof(Row));
                    row1.words[2] = (src.fog & ~(1u << 12)) | (constant ? 1u << 12 : 0u) | dither_start;
                    dst[1] = row1;
                    if (!entry.ranged) {
                        std::memcpy(&dst[2], bytes + 2 * sizeof(Row), (rows - 2) * sizeof(Row));
                    } else {
                        std::memcpy(&dst[2], bytes + 2 * sizeof(Row), 11 * sizeof(Row));
                        Row row13;
                        std::memcpy(&row13, bytes + 13 * sizeof(Row), sizeof(Row));
                        const float frc = static_cast<float>(map_column(out.area.at, map, src.fog_range_center));
                        const float frs = 2.0f / out.area.range_width;
                        std::memcpy(&row13.words[0], &frc, 4);
                        std::memcpy(&row13.words[1], &frs, 4);
                        dst[13] = row13;
                        std::memcpy(&dst[14], bytes + 14 * sizeof(Row), (rows - 14) * sizeof(Row));
                    }
                }
            }
            if (!blended && row != UINT32_MAX)
                frag_cache[slot] = {key, row};
            return row;
        };
        // A combiner mesh draw's generate block, which its records name; on the GPU its matrices are operations'.
        if (entry.combiner && !particles) {
            const sl_draw_desc& d = frame.draws[batch[0]].desc;
            const uint32_t size = make_generate(frame, d, mesh, entry.generates, generate);
            uint32_t ids[SL_COMBINER_MAX_TEXGENS * 2];
            const size_t id_bytes = size_t{generate.texgen_count} * 2 * sizeof(uint32_t);
            for (uint32_t n = 0; n < generate.texgen_count; ++n)
                for (uint32_t m = 0; m < 2; ++m) {
                    const uint32_t e = m * SL_COMBINER_MAX_TEXGENS + n;
                    const uint32_t id = e < d.texture_xform_count ? d.texture_xforms[e].id : 0;
                    ids[n * 2 + m] = id && id <= frame.xform_count ? id : 0;
                }
            constexpr size_t header = offsetof(GenerateUniforms, rows);
            if (size != generate_size || std::memcmp(&generate, &generate_written, header) != 0 ||
                (id_bytes != 0 && std::memcmp(ids, generate_ids, id_bytes) != 0)) {
                generate_row = add_rows(&generate, size);
                if (generate_row == UINT32_MAX)
                    return false;
                std::memcpy(&generate_written, &generate, header);
                if (id_bytes != 0)
                    std::memcpy(generate_ids, ids, id_bytes);
                generate_size = size;
                for (uint32_t n = 0; n < generate.texgen_count; ++n)
                    for (uint32_t m = 0; m < 2; ++m)
                        if (ids[n * 2 + m] &&
                            !add_op({{op_generate, generate_row + 3 + n * 6 + m * 3, ids[n * 2 + m] - 1, v}, {}, {}}))
                            return false;
            }
        }
        // A lit or embossed batch's lights in view space, which its draws share; the draw's lights it lacks are left
        // out of the channels' masks. On the GPU each light's position and direction are an operation's.
        const MaterialMirror* const lighting = entry.generates && entry.generates->lights ? entry.generates : nullptr;
        const uint32_t light_slots = lighting ? lighting->light_slots : 0u;
        uint32_t light_ids[SL_COMBINER_MAX_LIGHTS] = {};
        uint32_t light_xforms[SL_COMBINER_MAX_LIGHTS] = {};
        bool lights_built = false;
        if (lighting) {
            const sl_draw_desc& d = frame.draws[batch[0]].desc;
            uint32_t present = 0;
            const uint32_t scan_lights = std::min(d.light_count, light_slots);
            for (uint32_t i = 0; i < scan_lights; ++i) {
                const uint32_t id = d.lights[i].id;
                if (!id || id > frame.light_count)
                    continue;
                light_ids[i] = id;
                present |= 1u << i;
            }
            for (uint32_t c = 0; c < SL_COMBINER_LIGHTING_CHANNELS; ++c)
                light.channels[c] = lighting->channels[c] & (0xFFu | present << 8);
            if (has_dynamic_lights(lighting_) && batch[0] < current.classes.size()) {
                const uint8_t* shine = current.classes[batch[0]].shine;
                light.channels[0] |= uint32_t{shine[0]} << 16 | uint32_t{shine[1]} << 24;
                light.channels[1] |= uint32_t{shine[2]} << 16 | uint32_t{shine[3]} << 24;
            }
        }
        // The light block of the batch's draws, or of blended draw j, whose registers may differ from its batch's:
        // on the GPU its colors are a job's.
        const auto light_block = [&](const sl_draw_desc* blended, uint32_t j) {
            const sl_combiner_params* params = (blended ? *blended : current.draws[batch[0]].desc).combiner_params;
            for (uint32_t c = 0; c < 2; ++c) {
                light.colors[c] = params ? pack_rgba8(params->ambient[c]) : 0u;
                light.colors[2 + c] = params ? pack_rgba8(params->material[c]) : 0u;
            }
            uint32_t lslot = 0;
            if (!blended) {
                uint32_t h = light.channels[0] ^ (light.channels[1] * 3u) ^ (light.colors[0] * 5u) ^
                             (light.colors[2] * 7u) ^ (light_ids[0] * 11u) ^ (light_slots * 13u);
                lslot = (h ^ (h >> 8) ^ (h >> 16)) & 7u;
                if ((light_cache_mask & (1u << lslot)) && light_cache[lslot].slots == light_slots &&
                    std::memcmp(light.channels, light_cache[lslot].channels, sizeof light.channels) == 0 &&
                    std::memcmp(light.colors, light_cache[lslot].colors, sizeof light.colors) == 0 &&
                    (light_slots == 0 ||
                     std::memcmp(light_ids, light_cache[lslot].ids, light_slots * sizeof(uint32_t)) == 0))
                    return light_cache[lslot].row;
            }
            if (!lights_built && light_slots > 0) {
                lights_built = true;
                const sl_draw_desc& d = frame.draws[batch[0]].desc;
                std::memset(light.lights, 0, light_slots * sizeof light.lights[0]);
                const auto mark = [&](uint32_t id) -> uint8_t {
                    return shadow_level_ && id && id - 1 < shadow_.marks.size() ? shadow_.marks[id - 1] : 0;
                };
                bool keyed = false;
                for (uint32_t i = 0; i < d.light_count && !keyed; ++i)
                    keyed = mark(d.lights[i].id) == 1;
                const uint32_t fill_lights = std::min(d.light_count, light_slots);
                for (uint32_t i = 0; i < fill_lights; ++i) {
                    const uint32_t id = light_ids[i];
                    if (!id)
                        continue;
                    const sl_light_desc& l = frame.lights[id - 1];
                    const bool placed = l.xform.id && l.xform.id <= frame.xform_count;
                    const Mat34 world = placed ? Mat34(frame.xforms[l.xform.id - 1]) : Mat34();
                    const Vec3 position = transform_point(view_from_world, world.column(3));
                    const Vec3 direction = transform_vector(view_from_world, world.column(2));
                    const float rows[5][4] = {
                        {position.x, position.y, position.z, 1.0f},
                        {direction.x, direction.y, direction.z, 0.0f},
                        {static_cast<float>(l.color[0]), static_cast<float>(l.color[1]), static_cast<float>(l.color[2]),
                         static_cast<float>(l.color[3])},
                        {l.angle_attenuation[0], l.angle_attenuation[1], l.angle_attenuation[2], 0.0f},
                        {l.distance_attenuation[0], l.distance_attenuation[1], l.distance_attenuation[2],
                         mark(id) == 1             ? 1.0f
                         : !keyed && mark(id) == 2 ? 2.0f
                                                   : 0.0f}};
                    std::memcpy(light.lights[i], rows, sizeof rows);
                    light_xforms[i] = placed ? l.xform.id - 1 : blend_none;
                }
            }
            const size_t light_bytes = offsetof(LightUniforms, lights) + light_slots * sizeof light.lights[0];
            const uint32_t row = add_rows(&light, light_bytes);
            if (row == UINT32_MAX)
                return UINT32_MAX;
            if (!blended) {
                std::memcpy(light_cache[lslot].channels, light.channels, sizeof light.channels);
                std::memcpy(light_cache[lslot].colors, light.colors, sizeof light.colors);
                if (light_slots > 0)
                    std::memcpy(light_cache[lslot].ids, light_ids, light_slots * sizeof(uint32_t));
                light_cache[lslot].slots = light_slots;
                light_cache[lslot].row = row;
                light_cache_mask |= static_cast<uint8_t>(1u << lslot);
            }
            for (uint32_t i = 0; i < light_slots; ++i)
                if (light_ids[i] && !add_op({{op_light, row + 2 + 5 * i, light_xforms[i], v}, {}, {}}))
                    return UINT32_MAX;
            if (blended && r.gpu && !add_job(job_colors, false, false, j, 0, row + 1))
                return UINT32_MAX;
            return row;
        };
        // Where a draw lands in a stretched view, by its anchor; in an edges view, at the view's place in the
        // display's columns; stretched itself in any other.
        const auto place_of = [&](const sl_draw_desc& d) {
            return at.stretched ? column_place(raw(d.anchor)) : out.area.edged ? out.area.edges.fold : DrawPlace{true};
        };
        // An operation that writes a draw's matrices at a place.
        const auto placed_op = [&](uint32_t kind, uint32_t flags, uint32_t row, uint32_t x, const DrawPlace& to) {
            const uint32_t f = flags | (to.stretched ? 0u : op_columns | (to.rows ? op_rows : 0u));
            return BlendOp{{kind | f << 8, row, x, v},
                           {std::bit_cast<uint32_t>(entry.depth_offset), std::bit_cast<uint32_t>(to.a),
                            std::bit_cast<uint32_t>(to.b), std::bit_cast<uint32_t>(to.s)},
                           {std::bit_cast<uint32_t>(to.r), 0, 0, 0}};
        };

        // Writes draw j's record and returns its row: its first row, then its transforms, on the GPU an operation's.
        const auto add_record = [&](uint32_t j, uint32_t lights) {
            const sl_draw_desc& instance = frame.draws[j].desc;
            // A draw of an owner that lights light alone reads its tag's headers (LightsWriter::write).
            const uint32_t tag =
                target == 0 && j < current.draw_light_owners.size() && current.draw_light_owners[j] <= added_.owners
                    ? current.draw_light_owners[j]
                    : 0u;
            uint32_t& view_row = view_row_of[tag];
            if (view_row == UINT32_MAX) {
                // Its z, the view's slot at the tag, finds its header in the lights buffer (lights.hpp). A view of
                // the game's 2D with SL_VIEW_EDGES has its edge row after it, which edges pipelines read
                // (ShaderVariant::edges): the frame's edges and a logical pixel in its viewport's clip x, or where its
                // edges are not the display's now, edges no vertex comes near, so that a pipeline prepared for a wider
                // display moves none.
                constexpr float far = 1e30f;
                const EdgesPlace& e = out.area.edges;
                const bool edges = (view.flags & (SL_VIEW_2D | SL_VIEW_EDGES)) == (SL_VIEW_2D | SL_VIEW_EDGES);
                const bool improved_fx = (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0;
                const bool soft_view = !edges && target == 0 && has_dynamic_lights(lighting_) && lights_view(view);
                if (soft_view) {
                    // For SL_VIEW_OVER_SCENE views, anchor soft-depth linearization, eye reconstruction, and light
                    // cluster lookup to the preceding primary scene view whose depth buffer and world space they share.
                    uint32_t scene_v = v;
                    if (improved_fx && (view.flags & SL_VIEW_OVER_SCENE) != 0) {
                        for (uint32_t u = v; u-- > 0;) {
                            const sl_view_desc& cand = frame.views[u];
                            if (cand.target == SL_TARGET_MAIN && drawable(cand) && lights_view(cand) &&
                                (cand.flags & SL_VIEW_OVER_SCENE) == 0) {
                                scene_v = u;
                                break;
                            }
                        }
                    }
                    const DepthToW to =
                        depth_to_w(current.views[scene_v].camera.projection, vp.min_depth, vp.max_depth);
                    const float fade = (to.valid && world_meter_ > 0.0f) ? 0.45f * world_meter_ : 0.0f;
                    const uint32_t lights_slot = tag * frame.view_count + scene_v;
                    if (improved_fx) {
                        // Transform scene directional key light into this view's eye space (default overhead-front
                        // studio key when no far directional light is present) and world space (for spherical sky
                        // Mie glow and volumetric environment coupling).
                        Vec3 key_dir_eye{0.0f, 0.85f, 0.52f};
                        Vec3 key_dir_world{0.0f, 1.0f, 0.0f};
                        float key_col[3] = {0.45f, 0.45f, 0.48f};
                        float has_dir_key = 0.0f;
                        const uint32_t klight = shadow_.sky ? shadow_.key.level() : shadow_.chosen;
                        KeyReach reach{};
                        if (klight < shadow_.candidates.size() && key_reach(frame.views[scene_v], reach)) {
                            const KeyCandidate& kc = shadow_.candidates[klight];
                            double dir[3] = {0.38, 0.72, -0.58};
                            double len2 = 0.0;
                            for (int c = 0; c < 3; ++c) {
                                dir[c] = static_cast<double>(kc.position[c]) - reach.camera[c];
                                len2 += dir[c] * dir[c];
                            }
                            double len = std::sqrt(len2);
                            if (len > 1e-6 && std::isfinite(len)) {
                                Vec3 wd{static_cast<float>(dir[0] / len), static_cast<float>(dir[1] / len),
                                        static_cast<float>(dir[2] / len)};
                                if (shadow_.sky && wd.y < 0.34f) {
                                    // Preserve the game's true key-light azimuth while lifting a level sky-stand-in
                                    // above the horizon so atmospheric Mie scattering aligns with the sky illumination.
                                    wd.y = 0.34f;
                                    const float wl = std::sqrt(wd.x * wd.x + wd.y * wd.y + wd.z * wd.z);
                                    if (wl > 1e-6f) {
                                        wd.x /= wl;
                                        wd.y /= wl;
                                        wd.z /= wl;
                                    }
                                }
                                key_dir_world = wd;
                                has_dir_key = 1.0f;
                                const Vec3 ed = transform_vector(Mat34(frame.views[scene_v].camera.view), wd);
                                const float el = std::sqrt(ed.x * ed.x + ed.y * ed.y + ed.z * ed.z);
                                if (el > 1e-6f && std::isfinite(el))
                                    key_dir_eye = {ed.x / el, ed.y / el, ed.z / el};
                            }
                            for (int c = 0; c < 3; ++c) {
                                const float s = std::clamp(kc.color[c] / 255.0f, 0.0f, 1.0f);
                                key_col[c] = std::pow(s, 2.2f);
                            }
                        }
                        // Inverse of camera view 3x3 (eye direction -> world direction) for probe irradiance lookup
                        // and spherical skybox atmosphere evaluation.
                        float wfe[3][3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
                        {
                            const auto& m = frame.views[scene_v].camera.view.m;
                            const double a00 = m[0][0], a01 = m[0][1], a02 = m[0][2];
                            const double a10 = m[1][0], a11 = m[1][1], a12 = m[1][2];
                            const double a20 = m[2][0], a21 = m[2][1], a22 = m[2][2];
                            const double c00 = a11 * a22 - a12 * a21;
                            const double c01 = a12 * a20 - a10 * a22;
                            const double c02 = a10 * a21 - a11 * a20;
                            const double det = a00 * c00 + a01 * c01 + a02 * c02;
                            if (std::fabs(det) > 1e-12 && std::isfinite(det)) {
                                const double inv = 1.0 / det;
                                wfe[0][0] = static_cast<float>(c00 * inv);
                                wfe[0][1] = static_cast<float>((a02 * a21 - a01 * a22) * inv);
                                wfe[0][2] = static_cast<float>((a01 * a12 - a02 * a11) * inv);
                                wfe[1][0] = static_cast<float>(c01 * inv);
                                wfe[1][1] = static_cast<float>((a00 * a22 - a02 * a20) * inv);
                                wfe[1][2] = static_cast<float>((a02 * a10 - a00 * a12) * inv);
                                wfe[2][0] = static_cast<float>(c02 * inv);
                                wfe[2][1] = static_cast<float>((a01 * a20 - a00 * a21) * inv);
                                wfe[2][2] = static_cast<float>((a00 * a11 - a01 * a10) * inv);
                            }
                        }
                        // Extract scene fog color from the first fogged draw in scene_v for art-faithful horizon haze.
                        float fog_rgb[3] = {0.0f, 0.0f, 0.0f};
                        float has_fog = 0.0f;
                        if (scene_v < prepared.view_batch.size()) {
                            const uint32_t fb = prepared.view_batch[scene_v];
                            const uint32_t eb = scene_v + 1 < prepared.view_batch.size()
                                                    ? prepared.view_batch[scene_v + 1]
                                                    : static_cast<uint32_t>(prepared.batches.size());
                            for (uint32_t b = fb; b < eb; ++b) {
                                const PreparedBatch& pb = prepared.batches[b];
                                if (!pb.combiner || pb.uniforms >= prepared.combiner.size())
                                    continue;
                                const CombinerUniforms& cu = prepared.combiner[pb.uniforms];
                                if ((cu.fog & 7u) != 0) {
                                    const float fr = static_cast<float>(cu.fog_color & 255u) / 255.0f;
                                    const float fg = static_cast<float>((cu.fog_color >> 8) & 255u) / 255.0f;
                                    const float fb_c = static_cast<float>((cu.fog_color >> 16) & 255u) / 255.0f;
                                    if (has_fog == 0.0f || fr + fg + fb_c > 0.02f) {
                                        fog_rgb[0] = fr;
                                        fog_rgb[1] = fg;
                                        fog_rgb[2] = fb_c;
                                        has_fog = 1.0f;
                                        if (fr + fg + fb_c > 0.02f)
                                            break;
                                    }
                                }
                            }
                        }
                        const float probe_side = (effects_chain_ && (effects_chain_->effect_irradiance() != nullptr ||
                                                                     probe_.color != nullptr))
                                                     ? 16.0f
                                                     : 0.0f;
                        const float vol_w_near = std::max(0.40f * world_meter_, 0.1f);
                        const float vol_w_far = std::max(128.0f * world_meter_, 32.0f);
                        const float vol_z_scale = 31.0f / std::log2(vol_w_far / vol_w_near);
                        const float vol_z_bias = -std::log2(vol_w_near) * vol_z_scale;
                        const float key_scale = has_dir_key > 0.5f ? 1.15f : 0.0f;
                        Mat44 eff_proj(frame.views[scene_v].camera.projection);
                        if (at.stretched)
                            apply_columns(eff_proj, column_place(SL_ANCHOR_CENTER));
                        const float p00 = std::fabs(eff_proj.m[0][0]) > 1e-6f ? eff_proj.m[0][0] : 1.0f;
                        const float p11 = std::fabs(eff_proj.m[1][1]) > 1e-6f ? eff_proj.m[1][1] : 1.0f;
                        const float p32 = std::fabs(eff_proj.m[3][2]) > 1e-6f ? eff_proj.m[3][2] : -1.0f;
                        const float inv_w = vp.width > 0.0f ? 1.0f / vp.width : 0.0f;
                        const float inv_h = vp.height > 0.0f ? 1.0f / vp.height : 0.0f;
                        const float sx = (2.0f * inv_w) / p00;
                        const float ox = ((-1.0f - 2.0f * vp.x * inv_w) - eff_proj.m[0][2] / p32) / p00;
                        const float sy = (-2.0f * inv_h) / p11;
                        const float oy = ((1.0f + 2.0f * vp.y * inv_h) - eff_proj.m[1][2] / p32) / p11;
                        const float pixels[52] = {vp.width * 0.5f,
                                                  vp.height * -0.5f,
                                                  std::bit_cast<float>(tag * frame.view_count + v),
                                                  std::bit_cast<float>(lights_slot),
                                                  target_width_ ? 1.0f / static_cast<float>(target_width_) : 0.0f,
                                                  target_height_ ? 1.0f / static_cast<float>(target_height_) : 0.0f,
                                                  fade,
                                                  to.valid ? to.scale : 1.0f,
                                                  to.valid ? to.numerator : 0.0f,
                                                  to.valid ? to.p32 : 0.0f,
                                                  to.valid ? to.p22 : 0.0f,
                                                  to.valid ? to.min_depth : 0.0f,
                                                  static_cast<float>(effect_seconds_),
                                                  world_meter_,
                                                  key_dir_eye.x,
                                                  key_dir_eye.y,
                                                  key_dir_eye.z,
                                                  key_col[0],
                                                  key_col[1],
                                                  key_col[2],
                                                  sx,
                                                  ox,
                                                  sy,
                                                  oy,
                                                  wfe[0][0],
                                                  wfe[0][1],
                                                  wfe[0][2],
                                                  key_dir_world.x,
                                                  wfe[1][0],
                                                  wfe[1][1],
                                                  wfe[1][2],
                                                  key_dir_world.y,
                                                  wfe[2][0],
                                                  wfe[2][1],
                                                  wfe[2][2],
                                                  key_dir_world.z,
                                                  probe_side,
                                                  has_dir_key,
                                                  has_fog,
                                                  vol_z_scale,
                                                  fog_rgb[0],
                                                  fog_rgb[1],
                                                  fog_rgb[2],
                                                  vol_z_bias,
                                                  effects_.effect_params.scatter_bias,
                                                  effects_.effect_params.emission_exposure,
                                                  effects_.effect_params.ambient_floor,
                                                  std::bit_cast<float>(effects_.effect_params.debug_view),
                                                  shadow_.ambient_rgb[0],
                                                  shadow_.ambient_rgb[1],
                                                  shadow_.ambient_rgb[2],
                                                  key_scale};
                        view_row = add_rows(pixels, sizeof pixels);
                    } else {
                        const float pixels[12] = {vp.width * 0.5f,
                                                  vp.height * -0.5f,
                                                  std::bit_cast<float>(tag * frame.view_count + v),
                                                  std::bit_cast<float>(lights_slot),
                                                  target_width_ ? 1.0f / static_cast<float>(target_width_) : 0.0f,
                                                  target_height_ ? 1.0f / static_cast<float>(target_height_) : 0.0f,
                                                  fade,
                                                  to.valid ? to.scale : 1.0f,
                                                  to.valid ? to.numerator : 0.0f,
                                                  to.valid ? to.p32 : 0.0f,
                                                  to.valid ? to.p22 : 0.0f,
                                                  to.valid ? to.min_depth : 0.0f};
                        view_row = add_rows(pixels, sizeof pixels);
                    }
                } else {
                    const float pixels[8] = {vp.width * 0.5f,
                                             vp.height * -0.5f,
                                             std::bit_cast<float>(tag * frame.view_count + v),
                                             0.0f,
                                             out.area.edged ? e.left : -far,
                                             out.area.edged ? e.right : far,
                                             out.area.edged ? e.pixel : 0.0f,
                                             0.0f};
                    view_row = add_rows(pixels, edges ? sizeof pixels : sizeof pixels / 2);
                }
                if (view_row == UINT32_MAX)
                    return UINT32_MAX;
            }
            const uint32_t record = claim_rows(1 + clip_rows + (motion ? clip_rows : 0u) + (lighting ? eye_rows : 0u));
            if (record == UINT32_MAX)
                return UINT32_MAX;
            Row* const rows = reinterpret_cast<Row*>(r.mapped) + record;
            rows[0] = {{entry.combiner && !particles ? generate_row : 0u, lighting ? lights : 0u,
                        skinned ? refs.starts[j] : 0u, view_row}};
            // Its vertices reach world space by its first transform, or by the frame's for a mesh with joints
            // (mesh.hlsli), whose normals take their joints' normal matrices.
            const bool placed =
                instance.xform_count && instance.xforms[0].id && instance.xforms[0].id <= frame.xform_count;
            const DrawPlace to = place_of(instance);
            box = bounds && to.stretched == centered.stretched && to.a == centered.a && to.b == centered.b &&
                          to.rows == centered.rows && to.s == centered.s && to.r == centered.r
                      ? record_box(*bounds, frame, instance, skinned, bounds_morphed, r.gpu)
                      : CullBox{};
            if (r.gpu) {
                const uint32_t flags =
                    (motion ? op_motion : 0u) | (lighting ? op_lighting : 0u) | (skinned ? op_skinned : 0u);
                return add_op(
                           placed_op(op_record, flags, record + 1, placed ? instance.xforms[0].id - 1 : blend_none, to))
                           ? record
                           : UINT32_MAX;
            }
            Mat44 clip = clip_from_world, previous_clip = previous_clip_from_world;
            Mat34 eye = view_from_world, eye_normal = view_from_world;
            if (!skinned && placed) {
                const uint32_t xi = instance.xforms[0].id - 1;
                const Mat34 world = frame.xforms[xi];
                clip = clip_from_world * world;
                if (motion) {
                    const Mat34 previous = frame.previous_xforms ? frame.previous_xforms[xi] : world;
                    previous_clip = previous_clip_from_world * previous;
                }
                if (lighting) {
                    // Only the normal rows' 3x3 is read, so the normal matrix's translation is ignored.
                    eye = view_from_world * world;
                    eye_normal = frame.normal_xforms ? view_from_world * Mat34(frame.normal_xforms[xi]) : eye;
                }
            }
            apply_columns(clip, to);
            if (motion)
                apply_columns(previous_clip, to);
            offset_depth(clip, entry.depth_offset);
            uint32_t n = 1 + clip_rows;
            std::memcpy(&rows[1], clip.m, sizeof clip.m);
            if (motion) {
                offset_depth(previous_clip, entry.depth_offset);
                std::memcpy(&rows[n], previous_clip.m, sizeof previous_clip.m);
                n += clip_rows;
            }
            if (lighting) {
                std::memcpy(&rows[n], eye.m, sizeof eye.m);
                std::memcpy(&rows[n + 3], eye_normal.m, sizeof eye_normal.m);
            }
            return record;
        };
        // A call of one pass over the table entries from first: the records at records[0..n), their boxes at
        // boxes[0..n), with the pass's fragment block.
        const auto add_call = [&](uint32_t pass, const uint32_t* records, const CullBox* boxes, uint32_t n,
                                  uint32_t fragment_block) {
            const auto first = static_cast<uint32_t>(r.entries.size());
            if (fragment_block == UINT32_MAX || !r.entries.resize(first + n) ||
                !r.calls.push_back({next, first, n, 0, static_cast<uint8_t>(pass)}))
                return false;
            for (uint32_t i = 0; i < n; ++i) {
                r.entries[first + i] = {records[i], fragment_block};
                add_box(boxes[i]);
            }
            return true;
        };
        const uint8_t* blends = frame.draw_blends;
        if (particles) {
            // Each draw alone, its particles the instances from the first of its range: the quad's axes depend on
            // its anchor, and the instance index on its particle. Its record is an instance's, then the axes.
            for (uint32_t b = 0; b < count; ++b) {
                const uint32_t j = batch[b];
                if (!current.draw_ok[j])
                    continue;
                const sl_draw_desc& instance = frame.draws[j].desc;
                const uint32_t record = add_record(j, 0);
                if (record == UINT32_MAX)
                    return false;
                const DrawPlace to = place_of(instance);
                if (r.gpu) {
                    const uint32_t axes_row = claim_rows(axes_rows);
                    if (axes_row == UINT32_MAX || !add_op(placed_op(op_axes, 0, axes_row, 0, to)))
                        return false;
                } else {
                    float axes[axes_rows][4];
                    Mat44 projections[2] = {Mat44(view.camera.projection), Mat44(previous_camera.projection)};
                    for (uint32_t n = 0; n < 2; ++n) {
                        apply_columns(projections[n], to);
                        offset_depth(projections[n],
                                     entry.depth_offset); // the axes' z moves by their w, as the center's
                        for (uint32_t c = 0; c < 4; ++c) {
                            axes[n * 2][c] = projections[n].m[c][0];
                            axes[n * 2 + 1][c] = projections[n].m[c][1];
                        }
                    }
                    if (add_rows(axes, sizeof axes) == UINT32_MAX)
                        return false;
                }
                const sl_draw_desc* blended = blends && blends[j] ? &instance : nullptr;
                for (uint32_t p = 0; p < entry.pass_count; ++p) {
                    const uint32_t block = fragment(p == 1, blended, j);
                    if (block == UINT32_MAX || !r.calls.push_back({next, record, 0, block, static_cast<uint8_t>(p)}))
                        return false;
                }
                drew(1);
            }
            continue;
        }
        // A draw whose color or combiner parameters blend no longer shares its batch's: it is drawn alone after it.
        // The others are one call, or with two passes, calls of as many as one push held.
        const uint32_t per_push = skinned ? per_skin_call : per_call;
        const uint32_t chunk =
            entry.pass_count == 2 ? (lighting ? std::min(per_push, max_lit_instances) : per_push) : UINT32_MAX;
        uint32_t records[max_instances];
        CullBox boxes[max_instances];
        const uint32_t lights = lighting ? light_block(nullptr, 0) : 0;
        if (lights == UINT32_MAX)
            return false;
        for (uint32_t b = 0; b < count;) {
            // The records of the call's instances, consecutive in the table.
            const auto first_entry = static_cast<uint32_t>(r.entries.size());
            uint32_t n = 0;
            for (; b < count && n < chunk; ++b) {
                const uint32_t j = batch[b];
                if (!current.draw_ok[j] || (blends && blends[j]))
                    continue;
                const uint32_t record = add_record(j, lights);
                if (record == UINT32_MAX)
                    return false;
                if (entry.pass_count == 2) {
                    records[n] = record;
                    boxes[n] = box;
                } else {
                    if (!r.entries.push_back({record, 0}))
                        return false;
                    add_box(box);
                }
                ++n;
            }
            if (!n)
                continue;
            if (entry.pass_count == 2) {
                for (uint32_t p = 0; p < 2; ++p)
                    if (!add_call(p, records, boxes, n, fragment(p == 1, nullptr, 0)))
                        return false;
            } else {
                const uint32_t block = fragment(false, nullptr, 0);
                if (block == UINT32_MAX || !r.calls.push_back({next, first_entry, n, 0, 0}))
                    return false;
                for (uint32_t i = first_entry; i < first_entry + n; ++i)
                    r.entries[i].fragment = block;
            }
            drew(n);
        }
        for (uint32_t b = 0; blends && b < count; ++b) {
            const uint32_t j = batch[b];
            if (!current.draw_ok[j] || !blends[j])
                continue;
            const sl_draw_desc& instance = frame.draws[j].desc;
            const uint32_t own_lights = lighting ? light_block(&instance, j) : 0;
            const uint32_t record = own_lights == UINT32_MAX ? UINT32_MAX : add_record(j, own_lights);
            if (record == UINT32_MAX)
                return false;
            const CullBox own = box;
            for (uint32_t p = 0; p < entry.pass_count; ++p)
                if (!add_call(p, &record, &own, 1, fragment(p == 1, &instance, j)))
                    return false;
            drew(1);
        }
    }
    out.end = static_cast<uint32_t>(r.calls.size());
    // Runs of consecutive calls that bind nothing their first does not, each of two or more drawn by one indirect
    // call of a command a call, at most 65,535: Vulkan's least maxDrawIndirectCount, which SDL_GPU does not check.
    const auto mergeable = [&](const RecordCall& a, const RecordCall& b) {
        const PreparedBatch& x = prepared.batches[a.batch];
        const PreparedBatch& y = prepared.batches[b.batch];
        const MeshMirror& m = *x.mesh;
        const MeshMirror& n = *y.mesh;
        if (m.layout.primitive == SL_PRIMITIVE_PARTICLES || n.layout.primitive == SL_PRIMITIVE_PARTICLES)
            return false;
        if (x.pipelines[a.pass] != y.pipelines[b.pass] || x.caster != y.caster || x.prepass != y.prepass ||
            x.blocker != y.blocker || x.mirrored != y.mirrored || x.surface != y.surface || x.mirrors != y.mirrors ||
            x.probe != y.probe || x.mirror_normals != y.mirror_normals || x.reflects != y.reflects || x.hud != y.hud ||
            x.unseen != y.unseen || x.opaque_depth != y.opaque_depth || x.zprepass_pipe != y.zprepass_pipe ||
            x.blended != y.blended || x.cull != y.cull)
            return false;
        if (m.vertices != n.vertices || m.vertex_offset != n.vertex_offset ||
            m.layout.vertex_blend != n.layout.vertex_blend || (m.layout.vertex_blend && &m != &n))
            return false;
        if ((m.indices == nullptr) != (n.indices == nullptr) ||
            (m.indices && (m.indices != n.indices || m.index_offset != n.index_offset || m.index_size != n.index_size)))
            return false;
        if (m.weights != n.weights) // each call's place in them is in its refs
            return false;
        if (x.has_samplers != y.has_samplers)
            return false;
        return !x.has_samplers || x.samplers == y.samplers ||
               prepared.sampler_sets[x.samplers] == prepared.sampler_sets[y.samplers];
    };
    for (uint32_t c = out.first; c < out.end;) {
        uint32_t e = c + 1;
        while (e < out.end && e - c < 65535 && mergeable(r.calls[c], r.calls[e]))
            ++e;
        if (e - c > 1) {
            RecordCall& head = r.calls[c];
            head.run = e - c;
            head.command = static_cast<uint32_t>(r.commands.size() * sizeof(uint32_t));
            const MeshMirror& mesh = *prepared.batches[head.batch].mesh;
            const uint32_t words = mesh.indices ? 5 : 4;
            const size_t start = r.commands.size();
            if (!r.commands.resize(start + size_t{words} * (e - c)))
                return false;
            uint32_t* to = r.commands.data() + start;
            for (uint32_t i = c; i < e; ++i, to += words) {
                const RecordCall& call = r.calls[i];
                const PreparedBatch& b = prepared.batches[call.batch];
                const MeshMirror& mm = *b.mesh;
                if (mm.indices) {
                    const gpu::IndexedIndirectDraw d{b.elements, call.instances, b.first + mm.first_index,
                                                     static_cast<int32_t>(mm.base_vertex), call.first};
                    std::memcpy(to, &d, sizeof d);
                } else {
                    const gpu::IndirectDraw d{b.elements, call.instances, b.first + mm.base_vertex, call.first};
                    std::memcpy(to, &d, sizeof d);
                }
            }
        }
        c = e;
    }
    out.written = true;
    return true;
}

CullBox GpuSink::record_box(const MeshBounds& bounds, const sl_resolved_frame& frame, const sl_draw_desc& draw,
                            bool skinned, bool morphed, bool gpu) {
    // A transform's box of a local box: the frame's on the CPU's path, the pair's motion on the GPU's.
    const bool swept = gpu && sweeper_.holds(frame.serial, frame.previous_serial);
    const auto take = [&](uint32_t x, const SweepBox& local, SweepBox& out) {
        if (!gpu) {
            out = place_box(frame.xforms[x], local);
            return true;
        }
        return swept && sweeper_.sweep(x, local, out);
    };
    double d_lo[3] = {0.0, 0.0, 0.0};
    double d_hi[3] = {0.0, 0.0, 0.0};
    bool has_delta = false;
    if (morphed && draw.morph_weight_count) {
        const auto targets = static_cast<uint32_t>(bounds.morph_deltas.size() / 6);
        const uint32_t count = std::min(draw.morph_weight_count, targets);
        if (count == 0 && targets == 0)
            return {};
        double mag = 0.0;
        uint32_t active = 0;
        for (uint32_t t = 0; t < count; ++t) {
            const float w = draw.morph_weights[t];
            if (!std::isfinite(w))
                return {};
            if (w == 0.0f)
                continue;
            const float* td = bounds.morph_deltas.data() + size_t{t} * 6;
            const double wd = w;
            for (int k = 0; k < 3; ++k) {
                const double a = wd * td[k];
                const double b = wd * td[3 + k];
                d_lo[k] += std::min(a, b);
                d_hi[k] += std::max(a, b);
                mag = std::max(mag, std::max(std::fabs(a), std::fabs(b)));
            }
            ++active;
        }
        if (active) {
            const double pad = (active + 2.0) * 1.2e-7 * mag * active;
            for (int k = 0; k < 3; ++k) {
                d_lo[k] -= pad;
                d_hi[k] += pad;
            }
            has_delta = true;
        }
    }
    const auto morphed_local = [&](const float (&lo)[3], const float (&hi)[3]) {
        SweepBox local = local_box(lo, hi);
        if (!local.empty && has_delta) {
            for (int k = 0; k < 3; ++k) {
                local.lo[k] += d_lo[k];
                local.hi[k] += d_hi[k];
                local.g = std::max({local.g, std::fabs(local.lo[k]), std::fabs(local.hi[k])});
            }
        }
        return local;
    };
    if (!skinned) {
        // By its first transform, or as it is without one (mesh.hlsli).
        const SweepBox local = morphed_local(bounds.lo, bounds.hi);
        if (!(draw.xform_count && draw.xforms[0].id && draw.xforms[0].id <= frame.xform_count))
            return finish_box(local);
        SweepBox out;
        return take(draw.xforms[0].id - 1, local, out) ? finish_box(out) : CullBox{};
    }
    // Each joint's box by the transform its handle names (the skin refs), then the weighted sum of them.
    SweepBox all;
    const auto joints = static_cast<uint32_t>(bounds.joints.size() / 6);
    for (uint32_t j = 0; j < joints; ++j) {
        const float* b = bounds.joints.data() + size_t{j} * 6;
        const float lo[3] = {b[0], b[1], b[2]}, hi[3] = {b[3], b[4], b[5]};
        const SweepBox local = morphed_local(lo, hi);
        if (local.empty)
            continue; // it moves no vertex
        if (j >= draw.xform_count || !draw.xforms[j].id || draw.xforms[j].id > frame.xform_count)
            return {};
        SweepBox out;
        if (!take(draw.xforms[j].id - 1, local, out))
            return {};
        merge_box(all, out);
    }
    if (bounds.weighed)
        all = weigh_box(all, bounds.sum_lo, bounds.sum_hi, bounds.sum_abs, bounds.most_terms);
    return finish_box(all);
}

// Copies the present's records, table and commands to the GPU after the views' write_view(), or logs once that its
// draws are not drawn when one could not write them (written false) or they could not be copied. With the GPU's blend
// they are a template, with the operations after it in the transfer buffer, for run_blend() to copy.
bool GpuSink::grow_lights(uint64_t bytes) {
    AddedLights& a = added_;
    if (bytes <= a.capacity)
        return true;
    if (bytes > most_records)
        return false;
    const uint32_t capacity = std::bit_ceil(std::max(static_cast<uint32_t>(bytes), light_buffer_least));
    gpu::Buffer* data = device_->create_buffer({gpu::buffer_graphics_storage, capacity, "added lights"});
    gpu::TransferBuffer* transfer =
        data ? device_->create_transfer_buffer({gpu::TransferUsage::upload, capacity, "added lights"}) : nullptr;
    if (!transfer) {
        device_->release(data);
        return false;
    }
    device_->release(a.data);
    device_->release(a.transfer);
    a.data = data;
    a.transfer = transfer;
    a.capacity = capacity;
    return true;
}

bool GpuSink::upload_lights(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame) {
    AddedLights& a = added_;
    SceneKeyLight key{};
    const SceneKeyLight* key_ptr = nullptr;
    const uint32_t light = shadow_.sky ? shadow_.key.level() : shadow_.chosen;
    const uint32_t fv = first_world_view(frame.views, frame.view_count);
    KeyReach reach{};
    if (!shadow_.sky && light < shadow_.candidates.size() && fv != UINT32_MAX && key_reach(frame.views[fv], reach) &&
        shadow_.shade.prelit > 0.0f) {
        const KeyCandidate& c = shadow_.candidates[light];
        double dir[3] = {0.0, 1.0, 0.0};
        if (!shadow_.sky) {
            double len2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                dir[k] = static_cast<double>(c.position[k]) - reach.camera[k];
                len2 += dir[k] * dir[k];
            }
            const double len = std::sqrt(len2);
            if (len > 1e-6 && std::isfinite(len))
                for (double& v : dir)
                    v /= len;
            else
                dir[0] = 0.0, dir[1] = 1.0, dir[2] = 0.0;
        }
        for (int k = 0; k < 3; ++k) {
            key.direction[k] = static_cast<float>(dir[k]);
            const float s = std::clamp(c.color[k] / 255.0f, 0.0f, 1.0f);
            key.color[k] = std::pow(s, 2.2f);
        }
        key.share = shadow_.shade.prelit;
        key_ptr = &key;
    }
    const bool one_cell = light_one_cell.load(std::memory_order_relaxed);
    bool written = a.writer.write(a.placed.data(), static_cast<uint32_t>(a.placed.size()), frame.views,
                                  frame.view_count, one_cell, a.owners, a.stop, key_ptr);
    if (written && !grow_lights(uint64_t{a.writer.words().size()} * sizeof(uint32_t)))
        written = false;
    const size_t words = written ? a.writer.words().size() : empty_lights_words(frame.view_count, a.owners);
    auto* to =
        words * sizeof(uint32_t) <= a.capacity ? static_cast<uint32_t*>(device_->map(a.transfer, true)) : nullptr;
    bool ok = to != nullptr;
    if (to) {
        if (written)
            std::memcpy(to, a.writer.words().data(), words * sizeof(uint32_t));
        else
            write_empty_lights(to, frame.view_count, a.owners);
        device_->unmap(a.transfer);
        gpu::CopyPass* copy = device_->begin_copy_pass(cmd);
        ok = copy &&
             device_->upload(copy, a.transfer, 0, {a.data, 0, static_cast<uint32_t>(words * sizeof(uint32_t))}, true);
        if (copy)
            device_->end_copy_pass(copy);
    }
    if ((!ok || !written) && !a.logged)
        SL_WARN("render", "%s",
                ok ? "the GPU sink could not bin its added lights: they are not drawn"
                   : "the GPU sink could not copy its added lights: frames are not drawn");
    a.logged = a.logged || !ok || !written;
    return ok;
}

bool GpuSink::upload_records(Records& r, gpu::CommandBuffer* cmd, bool written) {
    const char* problem = written ? nullptr : "their records are past 128 MiB, or out of memory";
    const size_t table = r.rows * sizeof(Row), commands = table + r.entries.size() * sizeof(TableEntry),
                 size = commands + r.commands.size() * sizeof(uint32_t);
    const size_t ops_offset = (size + 15) & ~size_t{15};
    const size_t total = r.gpu ? ops_offset + r.ops.size() * sizeof(BlendOp) : size;
    bool ok = written && !r.gpu && r.calls.empty(); // nothing reads them
    if (!problem && !ok && total > most_records)
        problem = "a present needs more than 128 MiB of records";
    if (!problem && !ok && total > r.capacity && !grow_records(r, total))
        problem = "could not have a buffer";
    if (!problem && !ok && !r.entries.empty()) // particles alone have no entries
        std::memcpy(r.mapped + table, r.entries.data(), commands - table);
    if (!problem && !ok && !r.commands.empty())
        std::memcpy(r.mapped + commands, r.commands.data(), size - commands);
    if (!problem && !ok && r.gpu) {
        // The operations by kind, in any order within one: a group's threads then take the same path.
        uint32_t at[op_kinds + 1] = {};
        for (const BlendOp& op : r.ops)
            ++at[(op.a[0] & 0xFFu) + 1];
        for (uint32_t k = 1; k <= op_kinds; ++k)
            at[k] += at[k - 1];
        auto* to = reinterpret_cast<BlendOp*>(r.mapped + ops_offset);
        for (const BlendOp& op : r.ops)
            std::memcpy(&to[at[op.a[0] & 0xFFu]++], &op, sizeof op);
    }
    if (r.mapped)
        device_->unmap(r.transfer);
    r.mapped = nullptr;
    if (!problem && !ok && r.gpu) {
        const size_t ops = total - ops_offset;
        if (r.image_capacity < ops || !r.image) {
            device_->release(r.image);
            const uint32_t capacity = std::bit_ceil(std::max(static_cast<uint32_t>(ops), 1024u));
            r.image = device_->create_buffer({gpu::buffer_compute_read, capacity, "blend operations"});
            r.image_capacity = r.image ? capacity : 0;
        }
        ok = r.image != nullptr;
        if (!ok)
            problem = "could not have a buffer";
    } else if (!problem && !ok) {
        if (gpu::CopyPass* pass = device_->begin_copy_pass(cmd)) {
            ok = device_->upload(pass, r.transfer, 0, {r.data, 0, static_cast<uint32_t>(size)}, true);
            device_->end_copy_pass(pass);
        }
    }
    if (!problem) {
        r.table = static_cast<uint32_t>(table);
        r.command_offset = static_cast<uint32_t>(commands);
        r.size = static_cast<uint32_t>(size);
        r.ops_offset = static_cast<uint32_t>(ops_offset);
    }
    if (!ok && !r.logged) {
        SL_WARN("render", "the GPU sink's draws are not drawn: %s",
                problem ? problem : "their records could not be copied");
        r.logged = true;
    }
    return ok;
}

void GpuSink::draw_soft_depth(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current,
                              uint32_t views, const PreparedDraws& prepared) {
    if (!supports_native_shaders() || !target_width_ || !target_height_)
        return;
    const Records& r = records_;
    const bool improved_fx = (lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0;
    // Collect disjoint primary opaque scene views (up to max_effect_points) and record whether each tile has any soft
    // or HDR-effect draw (either inside the view itself or in an overlapping SL_VIEW_OVER_SCENE view).
    uint32_t tile_opaque[max_effect_points]{};
    bool tile_soft[max_effect_points]{};
    uint32_t n_tiles = 0;
    bool any_soft_over = false;
    for (uint32_t v = 0; v < views; ++v) {
        const sl_view_desc& view = frame.views[v];
        if (view.target != SL_TARGET_MAIN || !drawable(view) || !lights_view(view) || !r.views[v].written)
            continue;
        bool has_soft = false, has_opaque = false;
        const ViewRecords& vr = r.views[v];
        for (uint32_t k = vr.first; k < vr.end;) {
            const RecordCall& call = r.calls[k];
            const PreparedBatch& entry = prepared.batches[call.batch];
            const uint32_t run = std::max(call.run, 1u);
            if (!entry.unseen && call.pass == 0) {
                has_soft = has_soft || entry.soft_particle || entry.effects_hdr;
                has_opaque = has_opaque || entry.opaque_depth;
                if (has_soft && has_opaque)
                    break;
            }
            k += run;
        }
        if (view.flags & SL_VIEW_OVER_SCENE) {
            if (has_soft) {
                any_soft_over = true;
                for (uint32_t i = 0; i < n_tiles; ++i)
                    if (view_bounds_overlap(frame.views[tile_opaque[i]], view))
                        tile_soft[i] = true;
            }
            continue;
        }
        if (!has_opaque)
            continue;
        uint32_t slot = n_tiles;
        for (uint32_t i = 0; i < n_tiles; ++i)
            if (view_bounds_overlap(frame.views[tile_opaque[i]], view)) {
                slot = i;
                break;
            }
        if (slot == n_tiles) {
            if (n_tiles == max_effect_points)
                continue;
            tile_opaque[n_tiles] = v;
            tile_soft[n_tiles] = has_soft;
            ++n_tiles;
        } else {
            if (has_soft)
                tile_soft[slot] = true;
            // Prefer the fitted shadow view when multiple overlapping opaque views exist in the same tile.
            if (improved_fx && v == shadow_.fitted)
                tile_opaque[slot] = v;
        }
    }
    uint32_t chosen_views[max_effect_points]{};
    uint32_t chosen_count = 0;
    for (uint32_t i = 0; i < n_tiles; ++i)
        if (tile_soft[i] || (improved_fx && any_soft_over && n_tiles == 1))
            chosen_views[chosen_count++] = tile_opaque[i];
    if (chosen_count == 0)
        return;
    if (!soft_depth_ || soft_depth_width_ != target_width_ || soft_depth_height_ != target_height_) {
        device_->release(soft_depth_);
        gpu::TextureDesc desc{};
        desc.type = gpu::TextureType::tex2d;
        desc.format = depth_format_;
        desc.usage = gpu::texture_depth_target | gpu::texture_sampler;
        desc.width = target_width_;
        desc.height = target_height_;
        desc.mip_levels = 1;
        desc.samples = 1;
        desc.debug_name = "soft_depth";
        soft_depth_ = device_->create_texture(desc);
        soft_depth_width_ = soft_depth_ ? target_width_ : 0;
        soft_depth_height_ = soft_depth_ ? target_height_ : 0;
    }
    if (!soft_depth_sampler_) {
        gpu::SamplerDesc sd{};
        sd.min_filter = sd.mag_filter = gpu::Filter::nearest;
        sd.mipmap_mode = gpu::MipmapMode::nearest;
        sd.address_u = sd.address_v = sd.address_w = gpu::AddressMode::clamp_to_edge;
        sd.debug_name = "soft_depth";
        soft_depth_sampler_ = device_->create_sampler(sd);
    }
    if (!soft_depth_ || !soft_depth_sampler_)
        return;
    gpu::RenderPassDesc desc{};
    desc.color_count = 0;
    desc.depth = {soft_depth_,
                  gpu::LoadOp::clear,
                  gpu::StoreOp::store,
                  gpu::LoadOp::dont_care,
                  gpu::StoreOp::dont_care,
                  1.0f,
                  0,
                  true,
                  0};
    gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
    if (!pass)
        return;
    gpu::DebugGroup group(*device_, cmd, "soft_depth");
    const SkinRefs& refs = skin_refs_[current.slot];
    const bool skins = r.skins_ready && refs.count != 0;
    const gpu::BufferBinding table{r.data, r.table};
    const auto same = [](const gpu::BufferBinding& a, const gpu::BufferBinding& b) {
        return a.buffer == b.buffer && a.offset == b.offset;
    };
    gpu::GraphicsPipeline* bound = nullptr;
    gpu::BufferBinding vb[3] = {};
    uint32_t vb_count = 0;
    gpu::BufferBinding ib = {};
    gpu::IndexSize ib_size = gpu::IndexSize::u16;
    bool storage = false;
    gpu::Buffer* weights = nullptr;
    uint32_t drawn_count = 0;
    for (uint32_t vi = 0; vi < chosen_count; ++vi) {
        const uint32_t cv = chosen_views[vi];
        const ViewRecords& vr = r.views[cv];
        zprepass_sort_.clear();
        for (uint32_t k = vr.first; k < vr.end;) {
            const RecordCall& call = r.calls[k];
            const PreparedBatch& entry = prepared.batches[call.batch];
            const uint32_t run = std::max(call.run, 1u);
            if (call.pass == 0 && entry.opaque_depth && !entry.unseen && !entry.hud) {
                if (gpu::GraphicsPipeline* pipe = main_zprepass_pipeline(*entry.mesh, entry.cull, true))
                    (void)zprepass_sort_.push_back({k, run, pipe, entry.mesh->vertices, entry.mesh->indices});
            }
            k += run;
        }
        if (zprepass_sort_.empty())
            continue;
        std::sort(zprepass_sort_.begin(), zprepass_sort_.end(), [](const ZPrepassItem& a, const ZPrepassItem& b) {
            if (a.pipe != b.pipe)
                return a.pipe < b.pipe;
            if (a.vb != b.vb)
                return a.vb < b.vb;
            if (a.ib != b.ib)
                return a.ib < b.ib;
            return a.k < b.k;
        });
        device_->set_viewport(pass, vr.area.viewport);
        device_->set_scissor(pass, vr.area.scissor);
        for (const ZPrepassItem& item : zprepass_sort_) {
            const RecordCall& call = r.calls[item.k];
            const PreparedBatch& entry = prepared.batches[call.batch];
            const MeshMirror& mesh = *entry.mesh;
            if (item.pipe != bound) {
                device_->bind_pipeline(pass, item.pipe);
                bound = item.pipe;
            }
            if (!storage) {
                gpu::Buffer* const buffers[3] = {r.data, r.skins, refs.data};
                device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? 3u : 1u);
                storage = true;
            }
            if (mesh.weights && mesh.weights != weights && skins) {
                device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 3, &mesh.weights, 1);
                weights = mesh.weights;
            }
            gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
            uint32_t vertex_count = 2;
            if (mesh.layout.vertex_blend) {
                bindings[1] = previous_vertices(mesh);
                vertex_count = 3;
            }
            bool differs = vertex_count != vb_count;
            for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                differs = !same(bindings[i], vb[i]);
            if (differs) {
                device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                std::memcpy(vb, bindings, sizeof bindings);
                vb_count = vertex_count;
            }
            const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
            if (mesh.indices && (!same(indices, ib) || mesh.index_size != ib_size)) {
                device_->bind_index_buffer(pass, indices, mesh.index_size);
                ib = indices;
                ib_size = mesh.index_size;
            }
            if (item.run > 1) {
                const uint32_t offset = r.command_offset + call.command;
                if (mesh.indices)
                    device_->draw_indexed_indirect(pass, r.data, offset, item.run);
                else
                    device_->draw_indirect(pass, r.data, offset, item.run);
            } else if (mesh.indices) {
                device_->draw_indexed(pass, entry.elements, call.instances, entry.first + mesh.first_index,
                                      static_cast<int32_t>(mesh.base_vertex), call.first);
            } else {
                device_->draw(pass, entry.elements, call.instances, entry.first + mesh.base_vertex, call.first);
            }
        }
        soft_depth_views_[drawn_count++] = cv;
    }
    device_->end_render_pass(pass);
    soft_depth_view_count_ = drawn_count;
    soft_depth_drawn_ = drawn_count > 0;
    soft_depth_view_ = drawn_count > 0 ? soft_depth_views_[0] : UINT32_MAX;
}

void GpuSink::draw_effect_volume(gpu::CommandBuffer* cmd, const sl_resolved_frame& frame, const Frame& current,
                                 uint32_t views, const PreparedDraws& prepared, const Mapping& map) {
    if (!soft_depth_drawn_ || soft_depth_view_ >= views || !soft_depth_ || !soft_depth_sampler_ || !effects_chain_ ||
        !rays_traced() || !added_.data || !target_width_ || !target_height_)
        return;
    const Records& r = records_;
    bool has_hdr_effects = false;
    for (uint32_t v = 0; v < views && !has_hdr_effects; ++v) {
        const sl_view_desc& view = frame.views[v];
        if (view.target != SL_TARGET_MAIN || !drawable(view) || !r.views[v].written)
            continue;
        if (v != soft_depth_view_ && (view.flags & SL_VIEW_OVER_SCENE) == 0)
            continue;
        const ViewRecords& vr = r.views[v];
        for (uint32_t k = vr.first; k < vr.end;) {
            const RecordCall& call = r.calls[k];
            const PreparedBatch& entry = prepared.batches[call.batch];
            const uint32_t run = std::max(call.run, 1u);
            if (!entry.unseen && call.pass == 0 && entry.effects_hdr) {
                has_hdr_effects = true;
                break;
            }
            k += run;
        }
    }
    if (!has_hdr_effects)
        return;

    const uint32_t sv = soft_depth_view_;
    const sl_view_desc& view = frame.views[sv];
    const ViewArea area = view_area(view, map);
    const gpu::Viewport& vp = r.views[sv].area.viewport;
    const DepthToW to = depth_to_w(current.views[sv].camera.projection, vp.min_depth, vp.max_depth);
    if (!to.valid)
        return;
    Mat44 eff_proj(view.camera.projection);
    if (area.at.stretched)
        apply_columns(eff_proj, column_place(SL_ANCHOR_CENTER));
    const float p00 = std::fabs(eff_proj.m[0][0]) > 1e-6f ? eff_proj.m[0][0] : 1.0f;
    const float p11 = std::fabs(eff_proj.m[1][1]) > 1e-6f ? eff_proj.m[1][1] : 1.0f;
    const float p32 = std::fabs(eff_proj.m[3][2]) > 1e-6f ? eff_proj.m[3][2] : -1.0f;
    const float inv_w = vp.width > 0.0f ? 1.0f / vp.width : 0.0f;
    const float inv_h = vp.height > 0.0f ? 1.0f / vp.height : 0.0f;
    const float sx = (2.0f * inv_w) / p00;
    const float ox = ((-1.0f - 2.0f * vp.x * inv_w) - eff_proj.m[0][2] / p32) / p00;
    const float sy = (-2.0f * inv_h) / p11;
    const float oy = ((1.0f + 2.0f * vp.y * inv_h) - eff_proj.m[1][2] / p32) / p11;

    const float vol_w_near = std::max(0.40f * world_meter_, 0.1f);
    const float vol_w_far = std::max(128.0f * world_meter_, 32.0f);
    const float vol_z_scale = 31.0f / std::log2(vol_w_far / vol_w_near);
    const float vol_z_bias = -std::log2(vol_w_near) * vol_z_scale;
    const uint8_t sv_slot = shadow_.slot_of(sv);
    const bool shadow_view = sv_slot < shadow_.fitted_count;

    EffectChain::EffectVolumeUniforms u{};
    u.eye_map[0] = sx;
    u.eye_map[1] = ox;
    u.eye_map[2] = sy;
    u.eye_map[3] = oy;
    u.depth_a[0] = 1.0f / static_cast<float>(target_width_);
    u.depth_a[1] = 1.0f / static_cast<float>(target_height_);
    u.depth_a[2] = vol_z_scale;
    u.depth_a[3] = vol_z_bias;
    u.depth_b[0] = to.numerator;
    u.depth_b[1] = to.p32;
    u.depth_b[2] = to.p22;
    u.depth_b[3] = to.min_depth;
    u.depth_c[0] = to.scale;
    u.depth_c[1] = world_meter_;
    u.depth_c[2] = static_cast<float>(target_width_);
    u.depth_c[3] = static_cast<float>(target_height_);
    u.volume_cfg[0] = vol_w_near;
    u.volume_cfg[1] = (shadow_view && shadow_.view_rays[sv_slot].info[0] != 0.0f) ? 1.0f : 0.0f;
    u.volume_cfg[2] = (shadow_view && shadow_.view_rays[sv_slot].info[2] != 0.0f) ? 1.0f : 0.0f;
    u.volume_cfg[3] = std::bit_cast<float>(sv);
    if (shadow_view) {
        const RayShadowUniforms& sr = shadow_.view_rays[sv_slot];
        std::memcpy(u.world_x, sr.world[0], sizeof u.world_x);
        std::memcpy(u.world_y, sr.world[1], sizeof u.world_y);
        std::memcpy(u.world_z, sr.world[2], sizeof u.world_z);
        std::memcpy(u.ray_lift, sr.lift, sizeof u.ray_lift);
        std::memcpy(u.ray_toward, sr.toward, sizeof u.ray_toward);
        std::memcpy(u.ray_across, sr.across, sizeof u.ray_across);
        std::memcpy(u.ray_up, sr.up, sizeof u.ray_up);
        std::memcpy(u.disc, sr.disc, sizeof u.disc);
    }

    EffectChain::EffectVolumeRays rays_in{};
    rays_in.soft_depth = soft_depth_;
    rays_in.soft_depth_sampler = soft_depth_sampler_;
    rays_in.lights = added_.data;
    rays_in.cutout_records = rays_->records_buffer();
    rays_in.cutout_words = rays_->words_buffer();
    rays_in.scene = rays_->shader_top();
    if (effects_chain_->trace_effect_volume(cmd, sl_shader_blob_library_find(&ray_shaders, "effects_volume_rays.frag"),
                                            rays_in, u)) {
        effect_volume_drawn_ = true;
        effect_volume_view_ = sv;
    }
}

void GpuSink::draw_view(gpu::CommandBuffer* cmd, gpu::RenderPass* pass, const sl_resolved_frame& frame,
                        const Frame& current, uint32_t v, uint8_t target, const PreparedDraws& prepared,
                        const Records& r, const ViewRecords& records, Calls calls, bool allow_zprepass,
                        MainPassState* pass_state) {
    if (pass_state)
        pass = pass_state->pass;
    const sl_view_desc& view = frame.views[v];
    const gpu::Viewport& vp = records.area.viewport;
    device_->set_scissor(pass, records.area.scissor);

    // The view's clear covers its viewport and scissor, at the clear depth itself: the viewport's depth range does
    // not apply to it. It is a triangle past the viewport, which some GPUs cut at its edges rounded out to whole
    // pixels (NVIDIA's do): its scissor keeps it to the pixels whose centers the viewport covers, as a draw's edges
    // along the viewport's would. The 2D layer's clears color alone.
    const uint32_t clears =
        calls == Calls::hud ? 0u
                            : view.flags & (target ? SL_VIEW_CLEAR_COLOR : SL_VIEW_CLEAR_COLOR | SL_VIEW_CLEAR_DEPTH);
    gpu::GraphicsPipeline* clear = !clears  ? nullptr
                                   : target ? layer_clear(static_cast<gpu::Format>(target))
                                            : clear_pipelines_[clears == SL_VIEW_CLEAR_COLOR   ? clear_color
                                                               : clears == SL_VIEW_CLEAR_DEPTH ? clear_depth
                                                                                               : clear_both];
    // The first view's, where the pass's load op did it (record_main_pass), is not drawn again.
    const bool loaded = target == 0 && load_view_ == v + 1;
    const gpu::Rect cleared = clear && !loaded ? covered_pixels(vp, records.area.scissor) : gpu::Rect{};
    if (cleared.width > 0 && cleared.height > 0) {
        if (pass_state && (pass_state->in_effects_hdr || pass_state->effects_hdr_dirty)) {
            if (!flush_effects_hdr(cmd, *pass_state, true))
                return;
            pass = pass_state->pass;
        }
        device_->set_scissor(pass, cleared);
        // Use the integer cleared pixel bounds as the viewport so MSAA never leaves fractional-edge subsamples
        // uncleared along a sub-view's border.
        device_->set_viewport(pass,
                              {static_cast<float>(cleared.x), static_cast<float>(cleared.y),
                               static_cast<float>(cleared.width), static_cast<float>(cleared.height), 0.0f, 1.0f});
        draw_clear(cmd, pass, clear, view.clear_depth, view.clear_color);
        device_->set_scissor(pass, records.area.scissor);
    }
    device_->set_viewport(pass, vp);
    // In-pass opaque depth prepass (color write mask 0, no render pass split): populates the depth buffer at hardware
    // Z-only rate so Early-Z/ZCull rejects occluded opaque and cutout fragments in expensive shading presets.
    bool prepassed = false;
    if (allow_zprepass && target == 0 && calls != Calls::hud && supports_native_shaders() &&
        (shadow_level_ != 0 || reflections_ != 0 || has_dynamic_lights(lighting_)) && lights_view(view)) {
        zprepass_sort_.clear();
        uint32_t eligible = 0;
        for (uint32_t k = records.first; k < records.end; ++k) {
            const RecordCall& call = r.calls[k];
            const PreparedBatch& entry = prepared.batches[call.batch];
            const uint32_t run = std::max(call.run, 1u);
            if (call.pass == 0 && entry.opaque_depth && !entry.unseen &&
                (calls == Calls::all || entry.hud == (calls == Calls::hud))) {
                if (gpu::GraphicsPipeline* pipe = main_zprepass_pipeline(*entry.mesh, entry.cull)) {
                    (void)zprepass_sort_.push_back({k, run, pipe, entry.mesh->vertices, entry.mesh->indices});
                    eligible += run;
                }
            }
            k += run - 1;
        }
        if (eligible >= 16) {
            if (pass_state && (pass_state->in_effects_hdr || pass_state->effects_hdr_dirty)) {
                if (!flush_effects_hdr(cmd, *pass_state, true))
                    return;
                pass = pass_state->pass;
                device_->set_scissor(pass, records.area.scissor);
                device_->set_viewport(pass, vp);
            }
            std::sort(zprepass_sort_.begin(), zprepass_sort_.end(), [](const ZPrepassItem& a, const ZPrepassItem& b) {
                if (a.pipe != b.pipe)
                    return a.pipe < b.pipe;
                if (a.vb != b.vb)
                    return a.vb < b.vb;
                if (a.ib != b.ib)
                    return a.ib < b.ib;
                return a.k < b.k;
            });
            gpu::DebugGroup zgroup(*device_, cmd, "main_depth_prepass");
            const SkinRefs& refs = skin_refs_[current.slot];
            const bool skins = r.skins_ready && refs.count != 0;
            const gpu::BufferBinding table{r.data, r.table};
            const auto same = [](const gpu::BufferBinding& a, const gpu::BufferBinding& b) {
                return a.buffer == b.buffer && a.offset == b.offset;
            };
            gpu::GraphicsPipeline* zbound = nullptr;
            gpu::BufferBinding zvb[3] = {};
            uint32_t zvb_count = 0;
            gpu::BufferBinding zib = {};
            gpu::IndexSize zib_size = gpu::IndexSize::u16;
            bool zstorage = false;
            gpu::Buffer* zweights = nullptr;
            for (const ZPrepassItem& item : zprepass_sort_) {
                const RecordCall& call = r.calls[item.k];
                const PreparedBatch& entry = prepared.batches[call.batch];
                const MeshMirror& mesh = *entry.mesh;
                if (item.pipe != zbound) {
                    device_->bind_pipeline(pass, item.pipe);
                    zbound = item.pipe;
                }
                if (!zstorage) {
                    gpu::Buffer* const buffers[3] = {r.data, r.skins, refs.data};
                    device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? 3u : 1u);
                    zstorage = true;
                }
                if (mesh.weights && mesh.weights != zweights && skins) {
                    device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 3, &mesh.weights, 1);
                    zweights = mesh.weights;
                }
                gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
                uint32_t vertex_count = 2;
                if (mesh.layout.vertex_blend) {
                    bindings[1] = previous_vertices(mesh);
                    vertex_count = 3;
                }
                bool differs = vertex_count != zvb_count;
                for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                    differs = !same(bindings[i], zvb[i]);
                if (differs) {
                    device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                    std::memcpy(zvb, bindings, sizeof bindings);
                    zvb_count = vertex_count;
                }
                const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
                if (mesh.indices && (!same(indices, zib) || mesh.index_size != zib_size)) {
                    device_->bind_index_buffer(pass, indices, mesh.index_size);
                    zib = indices;
                    zib_size = mesh.index_size;
                }
                if (item.run > 1) {
                    const uint32_t offset = r.command_offset + call.command;
                    if (mesh.indices)
                        device_->draw_indexed_indirect(pass, r.data, offset, item.run);
                    else
                        device_->draw_indirect(pass, r.data, offset, item.run);
                } else if (mesh.indices) {
                    device_->draw_indexed(pass, entry.elements, call.instances, entry.first + mesh.first_index,
                                          static_cast<int32_t>(mesh.base_vertex), call.first);
                } else {
                    device_->draw(pass, entry.elements, call.instances, entry.first + mesh.base_vertex, call.first);
                }
            }
            prepassed = true;
        }
    }
    // A view of the world's receivers read the cascades' block, of no cascades where it is not the one fitted.
    // While reflections are on, the mirror's block follows (ReflectBlock), of no plane where none was drawn.
    const bool shadowed = shadow_level_ && target == 0 && lights_view(view);
    const bool reflecting = reflections_ && target == 0 && lights_view(view);
    const bool motion = motion_ && target == 0;
    const bool lowered_copy = target == 0 && (drawn_width(draw_scale_) != display_width_ * scale_ ||
                                              drawn_height(draw_scale_) != height_ * scale_);
    gpu::GraphicsPipeline* bound = nullptr;
    // The vertex buffers and index buffer last bound, which a call binds again only when its own differ.
    gpu::BufferBinding bound_vertices[3] = {};
    uint32_t bound_vertex_count = 0; // 0: none, or a particle set's
    gpu::BufferBinding bound_indices = {};
    gpu::IndexSize bound_index_size = gpu::IndexSize::u16;
    gpu::Buffer* bound_weights = nullptr; // the weights buffer last bound, after the skin buffers
    // The samplers last bound, which pipeline binds keep: a call that would bind the same again skips it. Every real
    // binding is non-null, so zeroes mean nothing yet. A receiver's slots past its set's hold white, and the maps
    // follow at shadow_slot, the blocker map after them; a reflective draw's the same, the maps' slots white where it
    // does not receive, and the mirror after them, or white where none was drawn.
    constexpr uint32_t shadow_slot = SL_DRAW_MAX_TEXTURES, blocker_slot = shadow_slot + 1,
                       mirror_slot = shadow_slot + 2;
    static_assert(blocker_slot == blocker_texture_slot && mirror_slot == reflect_texture_slot &&
                  march_result_slot == mirror_slot + 1 && shadow_depth_slot == march_result_slot + 1);
    gpu::TextureSamplerBinding bound_samplers[shadow_depth_slot + 1] = {};
    uint32_t bound_set = UINT32_MAX;
    // What the maps' slot holds: 0 nothing yet, 1 the maps, 2 white; a receiver's reads the maps as a shadow
    // texture, a reflective draw's that receives none declares it as any other.
    uint8_t bound_shadow = 0;
    uint8_t bound_reflects = 0;
    bool first = true; // no call drawn yet
    const auto setup_pass = [&](gpu::RenderPass* p) {
        device_->set_scissor(p, records.area.scissor);
        device_->set_viewport(p, vp);
        if (reflecting) {
            ReflectBlock block;
            reflect_block(view, v, main_pass_.map, block);
            device_->push_uniforms(cmd, gpu::ShaderStage::fragment, 0, &block, sizeof block);
        } else if (shadowed) {
            const uint8_t slot = shadow_.slot_of(v);
            const bool shadow_view = slot < shadow_.fitted_count;
            const void* block = !shadow_view                   ? static_cast<const void*>(&shadow_.empty)
                                : shadow_level_ == shadow_rays ? static_cast<const void*>(&shadow_.view_rays[slot])
                                                               : &shadow_.view_uniforms[slot];
            device_->push_uniforms(cmd, gpu::ShaderStage::fragment, 0, block, sizeof(ShadowUniforms));
        }
        // Ray receivers query the scene of rays, bound once a pass: the top level the build recorded or the last one.
        if (shadowed && rays_traced()) {
            gpu::AccelerationStructure* top = rays_->shader_top();
            device_->bind_acceleration_structures(p, 0, &top, 1);
        }
        bound = nullptr;
        std::memset(bound_vertices, 0, sizeof bound_vertices);
        bound_vertex_count = 0;
        bound_indices = {};
        bound_index_size = gpu::IndexSize::u16;
        bound_weights = nullptr;
        std::memset(bound_samplers, 0, sizeof bound_samplers);
        bound_set = UINT32_MAX;
        bound_shadow = 0;
        bound_reflects = 0;
        first = true;
    };
    setup_pass(pass);
    const auto same = [](const gpu::BufferBinding& a, const gpu::BufferBinding& b) {
        return a.buffer == b.buffer && a.offset == b.offset;
    };
    const gpu::BufferBinding table{r.data, r.table};
    const SkinRefs& refs = skin_refs_[current.slot];
    // What this view encodes for its draws, added to the sink's counts at its end (sl_render_stats).
    uint64_t draw_calls = 0, pipeline_binds = 0, buffer_binds = 0, texture_binds = 0, storage_binds = 0,
             uniform_pushes = 0;
    for (uint32_t c = records.first; c < records.end; ++c) {
        const RecordCall& call = r.calls[c];
        const PreparedBatch& entry = prepared.batches[call.batch];
        // A run's calls are all the HUD's or none, and all unseen or none (write_view): an unseen one is only cast or
        // blocked.
        if (entry.unseen || (calls != Calls::all && entry.hud != (calls == Calls::hud))) {
            c += std::max(call.run, 1u) - 1;
            continue;
        }
        const bool want_hdr = pass_state != nullptr && effects_hdr_ != nullptr && entry.effects_hdr && call.pass == 0;
        if (pass_state) {
            if (want_hdr && !pass_state->in_effects_hdr) {
                if (pass) {
                    device_->end_render_pass(pass);
                    pass = nullptr;
                    pass_state->pass = nullptr;
                }
                const bool clear_hdr = !pass_state->effects_hdr_dirty;
                pass = begin_effects_hdr_pass(cmd, clear_hdr, pass_state->keep);
                pass_state->pass = pass;
                if (!pass)
                    return;
                pass_state->in_effects_hdr = true;
                setup_pass(pass);
            } else if (!want_hdr && pass_state->in_effects_hdr) {
                if (!flush_effects_hdr(cmd, *pass_state, true))
                    return;
                pass = pass_state->pass;
                setup_pass(pass);
            }
            if (want_hdr) {
                pass_state->effects_hdr_dirty = true;
                const gpu::Rect r_view = covered_pixels(vp, records.area.scissor);
                if (r_view.width > 0 && r_view.height > 0) {
                    if (pass_state->effects_region.width <= 0 || pass_state->effects_region.height <= 0) {
                        pass_state->effects_region = r_view;
                    } else {
                        const int32_t x0 = std::min(pass_state->effects_region.x, r_view.x);
                        const int32_t y0 = std::min(pass_state->effects_region.y, r_view.y);
                        const int32_t x1 = std::max(pass_state->effects_region.x + pass_state->effects_region.width,
                                                    r_view.x + r_view.width);
                        const int32_t y1 = std::max(pass_state->effects_region.y + pass_state->effects_region.height,
                                                    r_view.y + r_view.height);
                        pass_state->effects_region = {x0, y0, x1 - x0, y1 - y0};
                    }
                }
            }
        }
        const MeshMirror& mesh = *entry.mesh;
        gpu::GraphicsPipeline* const pipeline =
            (prepassed && call.pass == 0 && entry.zprepass_pipe) ? entry.zprepass_pipe : entry.pipelines[call.pass];
        if (pipeline != bound) {
            device_->bind_pipeline(pass, pipeline);
            bound = pipeline;
            ++pipeline_binds;
        }
        if (first) {
            first = false;
            // The records, for both stages, and the skin buffers when the frame's skinned draws can be drawn.
            const bool skins = r.skins_ready && refs.count != 0;
            gpu::Buffer* const buffers[4] = {r.data, r.skins, refs.data, r.skins_previous};
            device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, 0, buffers, skins ? (motion ? 4 : 3) : 1);
            // The fragment programs' records, then the added lights for those that receive them; ray receivers' then
            // the cut-outs' records and words (ray_cutouts.hpp), the records in a place none of them fills.
            const bool added = has_dynamic_lights(lighting_) && added_.data;
            const bool traced = shadowed && rays_traced();
            gpu::Buffer* const cut_records = traced ? rays_->records_buffer() : nullptr;
            gpu::Buffer* const cut_words = traced ? rays_->words_buffer() : nullptr;
            gpu::Buffer* const reads[4] = {r.data, added ? added_.data : r.data, cut_records ? cut_records : r.data,
                                           cut_words ? cut_words : r.data};
            device_->bind_storage_buffers(pass, gpu::ShaderStage::fragment, 0, reads, traced ? 4 : added ? 2 : 1);
            storage_binds += 2;
        }
        // A weighted mesh's weights, after the skin buffers (mesh.hlsli, MESH_WEIGHTS).
        if (mesh.weights && mesh.weights != bound_weights && r.skins_ready && refs.count != 0) {
            device_->bind_storage_buffers(pass, gpu::ShaderStage::vertex, motion ? 4 : 3, &mesh.weights, 1);
            bound_weights = mesh.weights;
            ++storage_binds;
        }
        const bool particles = mesh.layout.primitive == SL_PRIMITIVE_PARTICLES;
        if (particles) {
            // Its particles from the first of its range, which no other draw binds.
            const gpu::BufferBinding previous = previous_vertices(mesh);
            const uint32_t skip = entry.first * uint32_t{sizeof(sl_particle)};
            const gpu::BufferBinding bindings[2] = {{mesh.vertices, mesh.vertex_offset + skip},
                                                    {previous.buffer, previous.offset + skip}};
            if (bound_vertex_count != 0 || !same(bindings[0], bound_vertices[0]) ||
                !same(bindings[1], bound_vertices[1])) {
                device_->bind_vertex_buffers(pass, 0, bindings, 2);
                ++buffer_binds;
                bound_vertices[0] = bindings[0];
                bound_vertices[1] = bindings[1];
                bound_vertex_count = 0;
            }
        } else {
            // The mesh's vertices, a frame mesh's previous ones or a retained mesh's made normals, then the table.
            gpu::BufferBinding bindings[3] = {{mesh.vertices, mesh.vertex_offset}, table, table};
            uint32_t vertex_count = 2;
            if (mesh.layout.vertex_blend) {
                bindings[1] = previous_vertices(mesh);
                vertex_count = 3;
            } else if (entry.made_normals) {
                bindings[1] = {mesh.normals, mesh.normals_offset};
                vertex_count = 3;
            }
            bool differs = vertex_count != bound_vertex_count;
            for (uint32_t i = 0; !differs && i < vertex_count; ++i)
                differs = !same(bindings[i], bound_vertices[i]);
            if (differs) {
                device_->bind_vertex_buffers(pass, 0, bindings, vertex_count);
                ++buffer_binds;
                std::memcpy(bound_vertices, bindings, sizeof bindings);
                bound_vertex_count = vertex_count;
            }
            const gpu::BufferBinding indices{mesh.indices, mesh.index_offset};
            if (mesh.indices && (!same(indices, bound_indices) || mesh.index_size != bound_index_size)) {
                device_->bind_index_buffer(pass, indices, mesh.index_size);
                ++buffer_binds;
                bound_indices = indices;
                bound_index_size = mesh.index_size;
            }
        }
        // A set binds what it bound last time unless a texture was rescaled since, which device_texture() follows.
        // A receiver binds the maps after it, whatever its set.
        const bool maps = shadowed && entry.receives && shadow_level_ != shadow_rays; // a receiver of the maps
        const bool effect_vol = effect_volume_drawn_ && entry.effects_hdr && shadow_level_ == shadow_rays &&
                                call.pass == 0 &&
                                (effect_volume_view_ == v ||
                                 ((view.flags & SL_VIEW_OVER_SCENE) != 0 && effect_volume_view_ < frame.view_count &&
                                  view_bounds_overlap(frame.views[effect_volume_view_], view)));
        const bool reflects = reflecting && entry.reflects != 0 && call.pass == 0;
        const bool soft = entry.soft_particle && call.pass == 0;
        const bool effect_probe = entry.effect_probe && call.pass == 0;
        const uint8_t at_shadow = maps ? 1 : effect_vol ? 3 : (reflects || soft || effect_probe) ? 2 : 0;
        const uint8_t at_reflect = reflects ? 1 : (soft && effect_probe) ? 4 : soft ? 2 : effect_probe ? 3 : 0;
        if ((entry.has_samplers && entry.samplers != bound_set) || (at_shadow && at_shadow != bound_shadow) ||
            (at_reflect && at_reflect != bound_reflects)) {
            gpu::TextureSamplerBinding bindings[shadow_depth_slot + 1];
            uint32_t count = 0;
            if (entry.has_samplers) {
                const SamplerSet& set = prepared.sampler_sets[entry.samplers];
                for (uint32_t t = 0; t < set.count; ++t)
                    bindings[t] = {set.textures[t] ? device_texture(*set.textures[t], (set.replaced >> t & 1u) != 0,
                                                                    (set.levels >> t & 1u) != 0,
                                                                    (set.effect_dequant >> t & 1u) != 0)
                                                   : white_,
                                   lowered_copy && set.copy_linear[t] ? set.copy_linear[t] : set.samplers[t]};
                count = set.count;
            }
            if (maps || effect_vol || reflects || soft || effect_probe) {
                for (uint32_t t = count; t < shadow_slot; ++t)
                    bindings[t] = {white_, white_sampler_};
                gpu::Texture* const vol_tex = effect_vol && effects_chain_ ? effects_chain_->effect_volume() : nullptr;
                bindings[shadow_slot] = maps ? gpu::TextureSamplerBinding{shadow_.maps, shadow_.sampler}
                                        : vol_tex && reflect_sampler_
                                            ? gpu::TextureSamplerBinding{vol_tex, reflect_sampler_}
                                            : gpu::TextureSamplerBinding{white_, white_sampler_};
                bindings[blocker_slot] = maps ? gpu::TextureSamplerBinding{shadow_.blocker, shadow_.sampler}
                                              : gpu::TextureSamplerBinding{white_, white_sampler_};
                count = blocker_slot + 1;
            }
            if (reflects) {
                bindings[mirror_slot] = mirror_.drawn ? gpu::TextureSamplerBinding{mirror_.color, reflect_sampler_}
                                                      : gpu::TextureSamplerBinding{white_, white_sampler_};
                bindings[march_result_slot] = surfaces_.marched
                                                  ? gpu::TextureSamplerBinding{surfaces_.result, reflect_sampler_}
                                                  : gpu::TextureSamplerBinding{white_, white_sampler_};
                count = march_result_slot + 1;
            } else if (soft || effect_probe) {
                const bool depth_ok = soft && soft_depth_drawn_ && soft_depth_ && soft_depth_sampler_ &&
                                      (has_soft_depth_view(v) || ((lighting_ & SL_LIGHTING_IMPROVED_EFFECTS) != 0 &&
                                                                  (view.flags & SL_VIEW_OVER_SCENE) != 0));
                bindings[mirror_slot] = depth_ok ? gpu::TextureSamplerBinding{soft_depth_, soft_depth_sampler_}
                                                 : gpu::TextureSamplerBinding{white_, white_sampler_};
                count = mirror_slot + 1;
                if (effect_probe) {
                    gpu::Texture* const irr_tex = effects_chain_ ? effects_chain_->effect_irradiance() : nullptr;
                    bindings[march_result_slot] = irr_tex && reflect_sampler_
                                                      ? gpu::TextureSamplerBinding{irr_tex, reflect_sampler_}
                                                      : gpu::TextureSamplerBinding{white_, white_sampler_};
                    count = march_result_slot + 1;
                }
            }
            if (maps && shadow_level_ >= 2 && !soft && !effect_probe) {
                for (uint32_t t = count; t < shadow_depth_slot; ++t)
                    bindings[t] = (bound_reflects == 1 && (t == mirror_slot || t == march_result_slot))
                                      ? bound_samplers[t]
                                      : gpu::TextureSamplerBinding{white_, white_sampler_};
                bindings[shadow_depth_slot] = {shadow_.maps, shadow_.depth_sampler};
                count = shadow_depth_slot + 1;
                if (!reflects && !soft && !effect_probe && bound_reflects != 1)
                    bound_reflects = 0;
            }
            if (std::memcmp(bindings, bound_samplers, count * sizeof bindings[0]) != 0) {
                device_->bind_samplers(pass, gpu::ShaderStage::fragment, 0, bindings, count);
                ++texture_binds;
                std::memcpy(bound_samplers, bindings, count * sizeof bindings[0]);
            }
            bound_set = entry.has_samplers ? entry.samplers : UINT32_MAX;
            if (at_shadow)
                bound_shadow = at_shadow;
            if (at_reflect)
                bound_reflects = at_reflect;
        }
        if (particles) {
            const uint32_t rows[4] = {call.first, call.fragment, 0, 0};
            device_->push_uniforms(cmd, gpu::ShaderStage::vertex, 0, rows, sizeof rows);
            ++uniform_pushes;
            device_->draw(pass, 6, entry.elements, 0, 0); // a quad a particle
        } else if (call.run > 1) {
            if (mesh.indices)
                device_->draw_indexed_indirect(pass, r.data, r.command_offset + call.command, call.run);
            else
                device_->draw_indirect(pass, r.data, r.command_offset + call.command, call.run);
            c += call.run - 1;
        } else if (mesh.indices) {
            device_->draw_indexed(pass, entry.elements, call.instances, entry.first + mesh.first_index,
                                  static_cast<int32_t>(mesh.base_vertex), call.first);
        } else {
            device_->draw(pass, entry.elements, call.instances, entry.first + mesh.base_vertex, call.first);
        }
        ++draw_calls;
    }
    if (calls != Calls::hud) { // the view's draws, counted once where it is drawn in two parts
        draws_.fetch_add(records.draws, std::memory_order_relaxed);
        draws_specialized_.fetch_add(records.specialized, std::memory_order_relaxed);
        draws_unspecialized_.fetch_add(records.unspecialized, std::memory_order_relaxed);
    }
    draw_calls_.fetch_add(draw_calls, std::memory_order_relaxed);
    pipeline_binds_.fetch_add(pipeline_binds, std::memory_order_relaxed);
    buffer_binds_.fetch_add(buffer_binds, std::memory_order_relaxed);
    texture_binds_.fetch_add(texture_binds, std::memory_order_relaxed);
    storage_binds_.fetch_add(storage_binds, std::memory_order_relaxed);
    uniform_pushes_.fetch_add(uniform_pushes, std::memory_order_relaxed);
}
gpu::Texture* GpuSink::canvas(gpu::Texture* target, uint32_t width, uint32_t height) {
#if SONAR_WITH_UI
    return ui_ ? ui_->canvas(target, width, height) : nullptr;
#else
    (void)target;
    (void)width;
    (void)height;
    return nullptr;
#endif
}

void GpuSink::draw_over(gpu::CommandBuffer* cmd, gpu::Texture* target, uint32_t width, uint32_t height) {
    if (hdr_mode_ != gpu::HdrMode::none && post_) {
        // Draw the game's 2D layer (HUD, title logo) directly into the HDR target so all game content stays in HDR.
        draw_layer(cmd, target, width, height);
#if SONAR_WITH_UI
        // Render only the Sonarlib UI into the SDR rgba8_unorm overlay target and composite it cleanly over HDR.
        if (ui_) {
            if (gpu::Texture* overlay = post_->hdr_overlay_target(width, height)) {
                gpu::RenderPassDesc clear_desc{};
                clear_desc.color[0].texture = overlay;
                clear_desc.color[0].load = gpu::LoadOp::clear;
                clear_desc.color[0].store = gpu::StoreOp::store;
                clear_desc.color[0].clear = {0.0f, 0.0f, 0.0f, 0.0f};
                clear_desc.color[0].cycle = true;
                clear_desc.color_count = 1;
                if (gpu::RenderPass* clear_pass = device_->begin_render_pass(cmd, clear_desc))
                    device_->end_render_pass(clear_pass);
                ui_->draw_over(cmd, overlay, width, height);
                if (post_->composite_hdr_overlay(cmd, overlay, target, width, height, hdr_mode_))
                    return;
            }
            ui_->draw_over(cmd, target, width, height);
        }
#endif
        return;
    }
#if SONAR_WITH_UI
    // The 2D layer goes under the overlay, into its canvas when it has one.
    draw_layer(cmd, ui_ && ui_->bound_canvas() ? ui_->bound_canvas() : target, width, height);
    if (ui_)
        ui_->draw_over(cmd, target, width, height);
#else
    draw_layer(cmd, target, width, height);
#endif
}

void GpuSink::draw_layer(gpu::CommandBuffer* cmd, gpu::Texture* target, uint32_t width, uint32_t height) {
    if (!layer_current_)
        return;
    gpu::DebugGroup group(*device_, cmd, "hud_2d_layer");
    const sl_resolved_frame& frame = layer_frame_;
    uint32_t first = 0;
    while (first < frame.view_count && !(frame.views[first].target == SL_TARGET_LAYER && drawable(frame.views[first])))
        ++first;
    if (first == frame.view_count)
        return;
    const gpu::Format format = device_->texture_desc(target).format;
    const auto f = static_cast<uint8_t>(format);
    if (!layer_format(f)) {
        if (!layer_format_logged_)
            SL_WARN("render", "the GPU sink cannot draw the 2D layer into a window of this format: it is not drawn");
        layer_format_logged_ = true;
        return;
    }
    // A window of a new format draws its layer once submit has made the pipelines for it.
    layer_formats_.fetch_or(uint64_t{1} << f, std::memory_order_relaxed);
    const Letterbox box = letterbox(target_width_, target_height_, width, height);
    if (!box.width || !box.height)
        return;
    // After a present that was not drawn, the layer's resources may still be staged; done once the window submits
    // cmd (submitted).
    if (!record_staged(cmd))
        return;
    run_morphs(cmd, *layer_current_);
    // The letterbox holds display_width_ x height_ logical pixels. The layer's views write their own records, which
    // the window's command buffer copies before its pass.
    const Mapping map{.x0 = box.x,
                      .y0 = box.y,
                      .x_num = box.width,
                      .x_den = display_width_,
                      .y_num = box.height,
                      .y_den = height_,
                      .bound_x0 = box.x,
                      .bound_y0 = box.y,
                      .bound_x1 = box.x + box.width,
                      .bound_y1 = box.y + box.height};
    Records& r = layer_records_;
    const SkinRefs& refs = skin_refs_[layer_current_->slot];
    const auto record = [&] {
        layer_draws_.clear();
        bool written = begin_records(r, frame.view_count);
        for (uint32_t v = first; written && v < frame.view_count; ++v) {
            if (frame.views[v].target != SL_TARGET_LAYER || !drawable(frame.views[v]))
                continue;
            const auto batch = static_cast<uint32_t>(layer_draws_.batches.size());
            if (prepare_view(*layer_current_, v, f, layer_draws_))
                written = write_view(r, frame, *layer_current_, v, map, f, layer_draws_, batch, r.views[v]);
        }
        return upload_records(r, cmd, written);
    };
    bool recorded = false;
    if (gpu_blend_ && !present_on_cpu_) {
        // The present's pair's template for this window, recorded again when the window or what it holds changes,
        // then a dispatch of its own at the present's alpha. Its skinned draws read the transforms the present wrote.
        Blending& b = blending_;
        if (b.serial == 0 || b.serial != frame.serial || b.previous_serial != frame.previous_serial)
            return; // the present was not drawn (logged)
        r.skins = b.transforms[b.current];
        r.skins_previous = nullptr;
        r.skins_ready = refs.count != 0 && b.shown && b.shown_count == frame.xform_count;
        PairKey key = pair_key(frame, map, f);
        key.skins = r.skins_ready;
        key.window_width = width;
        key.window_height = height;
        const bool cached = r.keyed && r.image && r.key == key;
        recorded = true;
        if (!cached) {
            r.gpu = true;
            recorded = record();
            r.map = map;
            r.key = key;
            r.keyed = recorded;
        }
        recorded =
            recorded && write_present_rows(r, frame, layer_draws_) && run_blend(cmd, r, frame, !cached, 0, false);
        if (!recorded) {
            r.keyed = false;
            return;
        }
    } else {
        // A frame drawn unpresented since the present left its own transforms for skinned draws: the present's again.
        if (skin_transforms_.serial != frame.serial)
            copy_transforms(cmd, frame, *layer_current_);
        r.gpu = false;
        r.keyed = false; // its calls and views are this frame's now
        r.skins = skin_transforms_.data;
        r.skins_previous = skin_transforms_.previous;
        r.skins_ready = skin_transforms_.ready && refs.count != 0;
        if (!record())
            return;
    }
    layer_unread_ = blend_hook_.presented != nullptr;
    gpu::RenderPassDesc desc{};
    desc.color[0].texture = target;
    desc.color[0].load = gpu::LoadOp::load;
    desc.color[0].store = gpu::StoreOp::store;
    desc.color_count = 1;
    gpu::RenderPass* pass = device_->begin_render_pass(cmd, desc);
    if (!pass) {
        if (!present_failed_logged_)
            SL_ERROR("render", "the GPU sink could not begin the 2D layer in a window: it is not drawn");
        present_failed_logged_ = true;
        r.keyed = false; // the window's command buffer may not be submitted
        return;
    }
    for (uint32_t v = first; v < frame.view_count; ++v)
        if (r.views[v].written)
            draw_view(cmd, pass, frame, *layer_current_, v, f, layer_draws_, r, r.views[v]);
    device_->end_render_pass(pass);
}

bool GpuSink::combiner_bindings(const sl_draw_desc& d, SamplerSet& out, uint32_t (&sizes)[SL_DRAW_MAX_TEXTURES],
                                uint32_t& swizzles, LastSampler& last, bool stand_ins) const {
    swizzles = 0;
    out.count = SL_DRAW_MAX_TEXTURES;
    for (uint32_t t = 0; t < SL_DRAW_MAX_TEXTURES; ++t) {
        out.textures[t] = nullptr;
        out.samplers[t] = white_sampler_;
        sizes[t] = 1u | 1u << 16;
        if (t >= d.texture_count || !d.textures[t].texture.id)
            continue; // an empty slot
        const TextureMirror& texture = textures_[handle_index(d.textures[t].texture.id)];
        if (!texture.texture)
            continue; // reported when it was made: it samples as white
        const TextureBinding binding = texture_binding(texture, d.textures[t].sampler, last, stand_ins);
        out.textures[t] = &texture;
        out.samplers[t] = binding.sampler;
        out.copy_linear[t] = binding.copy_linear;
        if (!out.samplers[t])
            return false;
        const bool replaced = binding.stand_in == stand_in_pack || binding.stand_in == stand_in_pack_levels;
        out.replaced |= uint32_t{replaced} << t;
        out.levels |= uint32_t{binding.stand_in == stand_in_levels} << t;
        swizzles |= (replaced ? uint32_t{swizzle_rgba} : texture.swizzle) << (2 * t);
        if (d.textures[t].sampler.wrap_u == SL_WRAP_REPEAT && d.textures[t].sampler.wrap_v == SL_WRAP_REPEAT &&
            (texture.mips > 1 || binding.stand_in == stand_in_levels || binding.stand_in == stand_in_pack_levels))
            swizzles |= uint32_t{1} << (16u + t);
        sizes[t] = texture.size;
    }
    return true;
}

sl_result GpuSink::read_pixels(void* out, size_t capacity, uint32_t row_bytes) {
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    if (row_bytes != 0 && row_bytes < target_width_ * 4)
        return SL_ERROR_INVALID_ARGUMENT;
    if (capacity < gpu::read_bytes(target_width_, target_height_, 4, row_bytes))
        return SL_ERROR_INVALID_ARGUMENT;
    // The target as the latest present left it: its pass, still to be drawn or drawn into a window's image alone,
    // drawn into it.
    flush_pending();
    if (main_stale_)
        replay_main();
    gpu::TextureRegion region{};
    region.texture = color_;
    region.width = target_width_;
    region.height = target_height_;
    const sl_result result = gpu::read_texture(*device_, region, out, row_bytes);
    if (result != SL_OK)
        return result == SL_ERROR_INVALID_ARGUMENT ? result : SL_ERROR_IO;
    // RGBA from a target in a window's B8G8R8A8.
    if (color_format_ == gpu::Format::bgra8_unorm) {
        const size_t row = row_bytes ? row_bytes : size_t{target_width_} * 4;
        for (uint32_t y = 0; y < target_height_; ++y) {
            uint8_t* p = static_cast<uint8_t*>(out) + y * row;
            for (uint32_t x = 0; x < target_width_; ++x, p += 4)
                std::swap(p[0], p[2]);
        }
    }
    return SL_OK;
}

sl_result GpuSink::read_motion(void* out, size_t capacity, uint32_t row_bytes) {
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    if (!motion_)
        return SL_ERROR_UNSUPPORTED;
    flush_pending();
    const uint32_t row = row_bytes ? row_bytes : target_width_ * 8;
    if (row < target_width_ * 8 || capacity < gpu::read_bytes(target_width_, target_height_, 8, row))
        return SL_ERROR_INVALID_ARGUMENT;
    // Each row lands in the first half of its place as half floats, then widens from its end.
    gpu::TextureRegion region{};
    region.texture = motion_;
    region.width = target_width_;
    region.height = target_height_;
    const sl_result result = gpu::read_texture(*device_, region, out, row);
    if (result != SL_OK)
        return SL_ERROR_IO;
    for (uint32_t y = 0; y < target_height_; ++y) {
        uint8_t* bytes = static_cast<uint8_t*>(out) + size_t{y} * row;
        for (uint32_t i = target_width_ * 2; i-- > 0;) {
            uint16_t h;
            std::memcpy(&h, bytes + size_t{i} * 2, sizeof h);
            const float f = from_half(h);
            std::memcpy(bytes + size_t{i} * 4, &f, sizeof f);
        }
    }
    return SL_OK;
}

sl_result GpuSink::wait_gpu(uint64_t* gpu_ns) {
    const std::lock_guard<std::mutex> drawing(draw_mutex_);
    flush_pending();
    // Every present the GPU was not found to have finished; those found finished have.
    gpu::Fence* fences[presents_in_flight];
    uint32_t count = 0;
    for (const InFlight& f : in_flight_)
        if (f.fence)
            fences[count++] = f.fence;
    if (count && !device_->wait(fences, count, true))
        return SL_ERROR_IO;
    if (gpu_ns)
        *gpu_ns = presents_.load(std::memory_order_relaxed) ? sl_time_now_ns() - submitted_ns_ : 0;
    return SL_OK;
}

} // namespace

void set_native_hook(const NativeHook* hook) {
    const std::lock_guard<std::mutex> lock(native_hook_lock);
    native_hook_set = hook ? *hook : NativeHook{};
}

void set_blend_hook(const BlendHook* hook) {
    const std::lock_guard<std::mutex> lock(native_hook_lock);
    blend_hook_set = hook ? *hook : BlendHook{};
}

PassCounts pass_counts() {
    return {passes_straight.load(std::memory_order_relaxed), load_clears.load(std::memory_order_relaxed),
            target_bgra.load(std::memory_order_relaxed)};
}

void set_light_grid_one_cell(bool on) { light_one_cell.store(on, std::memory_order_relaxed); }

void set_pass_switches(bool straight, bool first_clear) {
    pass_straight.store(straight, std::memory_order_relaxed);
    pass_first_clear.store(first_clear, std::memory_order_relaxed);
}

sl_result create_gpu_sink(const sl_render_desc& desc, uint32_t max_meshes, uint32_t max_materials,
                          uint32_t max_textures, bool hash, RenderSink** out, const char* driver_override,
                          bool ignore_env) {
    const uint32_t w = desc.width ? desc.width : default_width;
    const uint32_t h = desc.height ? desc.height : default_height;
    GpuSink* sink = mem_new<GpuSink>(hash, w, h);
    if (!sink)
        return SL_ERROR_OUT_OF_MEMORY;
    const sl_result result = sink->init(desc, max_meshes, max_materials, max_textures, driver_override, ignore_env);
    if (result != SL_OK) {
        const bool was_gl = sink->active_backend() == SL_GPU_BACKEND_GL;
        sink->destroy();
        if (!was_gl && allow_gl_fallback(desc, ignore_env)) {
            SL_WARN("render", "primary GPU backend failed during startup (%s); falling back to OpenGL",
                    sl_result_string(result));
            sl_render_desc gl_desc = desc;
            gl_desc.backend = SL_GPU_BACKEND_GL;
            GpuSink* fallback = mem_new<GpuSink>(hash, w, h);
            if (!fallback)
                return SL_ERROR_OUT_OF_MEMORY;
            const sl_result gl_result =
                fallback->init(gl_desc, max_meshes, max_materials, max_textures, nullptr, /*ignore_env=*/true);
            if (gl_result == SL_OK) {
                *out = fallback;
                return SL_OK;
            }
            fallback->destroy();
            return gl_result;
        }
        return result;
    }
    *out = sink;
    return SL_OK;
}

} // namespace sonar::render
