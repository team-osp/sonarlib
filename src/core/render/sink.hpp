// SPDX-License-Identifier: GPL-3.0-or-later
// Resources as the render module keeps them, and the sink interface frames go to (render.h, Sinks).
//
// A sink is where frames end: the null sink checks and hashes them; the GPU sink also mirrors resources into device
// objects and draws resolved frames. The renderer calls a sink from three threads, never at once for the same call:
// resource calls and submitted() on the game thread, prepare() on the preparation worker, fit_target(), present()
// and read_pixels() on the main thread, and draw_unpresented() and release_shown() on either the main or the game
// thread.
#pragma once

#include "render/frame.hpp"

#include <sonar/base/config.h>
#include <sonar/base/handle_pool.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/dev/render.h>
#include <sonar/render.h>

#include <cstdint>
#include <cstring>

namespace sonar::render {

#if defined(SL_PLATFORM_DREAMCAST)
constexpr uint32_t debug_name_max = 4; // compact on 16 MB Dreamcast
#else
constexpr uint32_t debug_name_max = 32; // including the NUL
#endif

// Bytes of one attribute of an sl_vertex_format; 0 for an unknown format.
inline uint32_t vertex_format_size(uint32_t format) {
    switch (format) {
    case SL_VERTEX_FLOAT1: return 4;
    case SL_VERTEX_FLOAT2: return 8;
    case SL_VERTEX_FLOAT3: return 12;
    case SL_VERTEX_FLOAT4: return 16;
    case SL_VERTEX_UNORM8X4:
    case SL_VERTEX_UINT8X4:
    case SL_VERTEX_SNORM16X2: return 4;
    case SL_VERTEX_SNORM16X4: return 8;
    }
    return 0;
}

// Whether a format holds weights (SL_VERTEX_WEIGHTS): FLOAT1 to FLOAT4 or UNORM8X4.
inline bool weights_format(uint32_t format) { return format <= SL_VERTEX_FLOAT4 || format == SL_VERTEX_UNORM8X4; }

// A vertex's four weights from its weights attribute at `at`, of a weights format: UNORM8X4 as v / 255, and a weight
// the format lacks 0.
inline void vertex_weights(const uint8_t* at, uint32_t format, float out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (format == SL_VERTEX_UNORM8X4) {
        for (uint32_t i = 0; i < 4; ++i)
            out[i] = static_cast<float>(at[i]) / 255.0f;
        return;
    }
    std::memcpy(out, at, size_t{format + 1} * sizeof(float));
}

// The attribute of a semantic in a mesh's attributes, the first if several: NULL without one.
inline const sl_vertex_attribute* mesh_attribute(const sl_vertex_attribute* attributes, uint32_t count,
                                                 sl_vertex_semantic semantic) {
    for (uint32_t a = 0; a < count; ++a)
        if (attributes[a].semantic == semantic)
            return &attributes[a];
    return nullptr;
}

// A mesh range's shape, as the scene's classes read it (classes.hpp): its local box's smallest side over its largest,
// and which axis that is.
struct MeshShape {
    uint32_t first;
    uint32_t count;
    float flat;
    uint8_t axis;
    uint8_t ok;      // 0: no position could be read
    float center[3]; // the box's center, in the mesh's units
    float largest;   // its largest side
    float quad;      // a particle set's largest quad side, in the view's units, which no transform scales; else 0
    // The mean of its color 0 over the same elements, 0 to 1: red, green and blue weighted by alpha, then the alpha;
    // colored 0 when it has no color 0 that can be read, and the mean is white.
    float color[4];
    uint8_t colored;
    // A flat range's level, in the mesh's units: along its thinnest axis, where the most of its sampled positions
    // lie, so a floor with a step or a rim has the level of its floor and not its box's middle; else the box's center
    // along that axis.
    float level;
    // Its box's half sides, in the mesh's units, the sphere around it of their length; and a particle set's largest
    // quad's half diagonal, in the view's units, which no transform scales, else 0.
    float half[3];
    float quad_half_diagonal;
};

// A piece of a range that gives light, a group of its triangles near each other (classes.cpp, find_glow_pieces): its
// box's center, largest side and half diagonal, in the mesh's units, the mean of its corners' color 0 as MeshShape's,
// and its triangles' area, in the mesh's units squared.
struct GlowPiece {
    float center[3];
    float largest;
    float color[4];
    uint8_t colored;
    float area;
    float half_diagonal;
};

// A piece of a reflective range's flat part, its triangles across its thin axis (MeshShape::axis) near each other
// (classes.cpp, find_pieces): its box's center and largest side, and its triangles' area across the axis, in the
// mesh's units. A floor laid around a room is many pieces around it, not one box whose middle is the room's.
struct ReflectPiece {
    float center[3];
    float largest;
    float area;
};

// A range's pieces in Mesh::glow_pieces or Mesh::reflect_pieces: the range, by first then count, and its pieces from
// piece_first.
struct GlowRange {
    uint32_t first;
    uint32_t count;
    uint32_t piece_first;
    uint32_t piece_count;
};

struct Mesh {
    uint32_t vertex_count = 0;
    uint32_t vertex_stride = 0;
    uint32_t index_count = 0;
    sl_index_format index_format = SL_INDEX_NONE;
    sl_primitive primitive = SL_PRIMITIVE_TRIANGLES;
    uint32_t attribute_count = 0;
#if defined(SL_PLATFORM_DREAMCAST)
    // Embedded console builds lower meshes once in FixedSink::mesh_created() and never replay or capture raw
    // attributes afterward; avoid keeping 192 B of dead attributes per pooled mesh slot.
    const sl_vertex_attribute* attributes_create = nullptr;
#else
    sl_vertex_attribute attributes[SL_MESH_MAX_ATTRIBUTES] = {};
#endif
    char name[debug_name_max] = {};
    // The highest joint its vertices name: SL_VERTEX_JOINTS' x, or with weights each joint of nonzero weight, or with
    // terms each term's joint of nonzero weight; 0 without joints or terms, or with NULL vertices and no terms.
    uint32_t highest_joint = 0;
    // Whether it has terms (sl_mesh_desc::term_starts), and how many.
    bool terms = false;
    bool has_joints = false;
    uint32_t term_count = 0;
    // With joints and vertices, the highest joint each element names, as highest_joint counts them: each index's
    // vertex's, or each vertex's without indices; for a model's sections' ranges (Model::highest_joints). Empty
    // otherwise.
    Vector<uint8_t> element_joints;
    // Its vertices, then its indices, as sl_mesh_create read them, zero where they were NULL: kept while it lives, so
    // that what a setting turned on later needs of it is made from them (the scene's classes, the scene of rays) as
    // for a mesh made after, and for captures. Sinks have the data at mesh_created too.
    Vector<uint8_t> data;
    // With terms, the terms' starts, vertex_count + 1 of them, and the terms, as sl_mesh_create read them; empty
    // otherwise.
    Vector<uint32_t> term_starts;
    Vector<sl_mesh_term> term_list;
    // Its morph targets (sl_mesh_desc.morph_target_count), their flags, and whether they have normal deltas.
    uint32_t morph_target_count = 0;
    uint32_t morph_flags = 0;
    bool morph_normals = false;
    // As data, its targets' deltas: morph_target_count * vertex_count position deltas of 3 floats, or
    // morph_target_count * term_count with terms, then as many normal deltas where it has them; empty without targets.
    Vector<float> morph;
    // While classes are wanted, the shapes of the ranges drawn, by first then count, the pieces of the ranges that
    // give light, and the pieces of the reflective ranges' flat parts.
    Vector<MeshShape> shapes;
    Vector<GlowRange> glow_ranges;
    Vector<GlowPiece> glow_pieces;
    Vector<GlowRange> reflect_ranges;
    Vector<ReflectPiece> reflect_pieces;
    // Once released, frames up to last_serial, the last frame begun at the release, may still draw it.
    // used_serial tracks the newest frame serial at creation or draw so stale resources with no live frame
    // reference can be collected immediately upon release without waiting for newer in-flight frames.
    bool released = false;
    uint64_t last_serial = 0;
    uint64_t used_serial = 0;

    // What ranges count: indices, or vertices for an unindexed mesh.
    uint32_t element_count() const { return index_format == SL_INDEX_NONE ? vertex_count : index_count; }
};

inline const sl_vertex_attribute* mesh_attributes(const Mesh& m) {
#if defined(SL_PLATFORM_DREAMCAST)
    return m.attributes_create;
#else
    return m.attributes;
#endif
}

// Bytes of one level of a texture: width x height texels, or for a BC format the 4 x 4 blocks that cover them.
inline uint64_t texture_level_bytes(sl_texture_format format, uint32_t width, uint32_t height) {
    const uint64_t w = width, h = height;
    switch (format) {
    case SL_TEXTURE_RGBA8: return w * h * 4;
    case SL_TEXTURE_R8: return w * h;
    case SL_TEXTURE_RG8:
    case SL_TEXTURE_RGB565:
    case SL_TEXTURE_RGBA4444:
    case SL_TEXTURE_RGB5A1: return w * h * 2;
    case SL_TEXTURE_BC1: return ((w + 3) / 4) * ((h + 3) / 4) * 8;
    case SL_TEXTURE_BC2:
    case SL_TEXTURE_BC3:
    case SL_TEXTURE_BC7: return ((w + 3) / 4) * ((h + 3) / 4) * 16;
    }
    return 0;
}

// Levels a texture of these sides has down to 1 x 1.
inline uint32_t texture_max_levels(uint32_t width, uint32_t height) {
    uint32_t side = width > height ? width : height;
    uint32_t levels = 1;
    while (side > 1) {
        side /= 2;
        ++levels;
    }
    return levels;
}

// Whether sl_render_set_post takes a post chain: a known antialias, upscale and sharpen, a sharpness of 0 to 1.
inline bool valid_post(const sl_post_desc& post) {
    return raw(post.antialias) <= SL_ANTIALIAS_SMAA_ULTRA && raw(post.upscale) <= SL_UPSCALE_FSR1 &&
           raw(post.sharpen) <= SL_SHARPEN_RCAS && post.sharpness >= 0.0f && post.sharpness <= 1.0f;
}

// Whether sl_render_desc.samples and sl_render_set_samples take a count: 0 or 1 for one, 2, 4 or 8.
inline bool valid_samples(uint32_t samples) { return samples <= 2 || samples == 4 || samples == 8; }

// A level's side, from the largest level's.
inline uint32_t texture_level_side(uint32_t side, uint32_t level) {
    const uint32_t s = side >> level;
    return s ? s : 1;
}

struct Texture {
    uint32_t width = 0;
    uint32_t height = 0;
    sl_texture_format format = SL_TEXTURE_RGBA8;
    uint32_t mip_count = 1;
    uint32_t flags = 0; // SL_TEXTURE_*
    char name[debug_name_max] = {};
    bool released = false;
    uint64_t last_serial = 0;
    uint64_t used_serial = 0;
    // With SL_RENDER_CAPTURE_FRAMES, its content hash for captures (render/capture.hpp, texture_hash); 0 otherwise.
    uint64_t hash = 0;
    // Its texture pack's entry (sl_texture_desc.pack, sl_texture_set_pack), when one replaces it; 0 otherwise. Of
    // packs no longer in use once they change.
    uint64_t pack = 0;
    // While the scene's classes are wanted (sl_texture_set_names): its first name, as its place in the classes' names
    // + 1 (Classes::texture_name), the rule its names found, as the rule's index + 1, and the names generation they
    // were given in; 0 for none and otherwise.
    uint32_t class_name = 0;
    uint32_t rule = 0;
    uint32_t names_generation = 0;
    // Made as it is made, from the texels it was given: its mean color, weighted by alpha, as light_color_set |
    // 0xRRGGBB, its mean alpha and its glow, the color its bright texels add (lights.hpp, texture_mean); 0 for none.
    uint32_t mean_color = 0;
    uint8_t mean_alpha = 0;
    uint32_t glow_color = 0;
    // Made as its means are: its paint's busyness (reflections.hpp, paint_detail); detail_unmeasured for a format or
    // texture it does not measure.
    uint8_t paint_detail = 255;
    // Raw texels (all mip levels), kept on GPU sinks so a live backend switch can replay every live texture onto the
    // new GPU device without restarting. Empty on null sinks and copy targets.
    Vector<uint8_t> data;

    // Bytes of every level together, as sl_texture_desc.data holds them.
    uint64_t data_bytes() const {
        uint64_t bytes = 0;
        for (uint32_t level = 0; level < mip_count; ++level)
            bytes += texture_level_bytes(format, texture_level_side(width, level), texture_level_side(height, level));
        return bytes;
    }
};

// The textures' detail: levels made for textures of one level, the anisotropy, 0 for off or 2 to 16, and a bias added
// to each texture's own, in hundredths of a level from -200 to 200.
struct TextureDetail {
    bool mipmaps = false;
    uint8_t anisotropy = 0;
    int16_t lod_bias = 0;
    bool operator==(const TextureDetail&) const = default;
};

// sl_effects_tuning's defaults (render.h).
inline constexpr sl_effects_tuning default_effects_tuning = {.bloom_threshold = 0.78f,
                                                             .bloom_knee = 0.22f,
                                                             .bloom_subtle = 1.10f,
                                                             .bloom_strong = 2.00f,
                                                             .occlusion_radius = 0.04f,
                                                             .occlusion_strength = 1.0f,
                                                             .occlusion_fade = 0.5f,
                                                             .bloom_faint = 0.55f,
                                                             .shadow_prelit = 0.0f,
                                                             .reflection_strength = 1.0f};

struct EffectParams {
    float scatter_bias = 0.0f;
    float emission_exposure = 0.15f;
    float ambient_floor = 0.0f;
    uint32_t debug_view = 0;
    bool no_dither = false;
    bool operator==(const EffectParams&) const = default;
};

// The effects (render.h, sl_render_set_bloom): bloom's level, ambient occlusion, and the port's tuning with each 0
// replaced by its default. The tuning's shadow_prelit is the shadows', and reflection_strength the reflections', each
// on by its own setting.
struct Effects {
    sl_bloom bloom = SL_BLOOM_OFF;
    bool occlusion = false;
    bool bounce = false;
    bool vibrancy = false;
    // The scene kept at the point for the next present's reflective draws (reflections.hpp, ScreenHistory): while
    // reflections are on.
    bool history = false;
    bool effect_bloom = false;
    sl_effects_tuning tuning = default_effects_tuning;
    EffectParams effect_params{};
    bool on() const {
        return bloom != SL_BLOOM_OFF || occlusion || bounce || vibrancy || history || effect_bloom ||
               effect_params.debug_view >= 2u;
    }
    bool operator==(const Effects& other) const {
        const sl_effects_tuning &a = tuning, &b = other.tuning;
        return bloom == other.bloom && occlusion == other.occlusion && bounce == other.bounce &&
               vibrancy == other.vibrancy && history == other.history && effect_bloom == other.effect_bloom &&
               effect_params == other.effect_params && a.bloom_threshold == b.bloom_threshold &&
               a.bloom_knee == b.bloom_knee && a.bloom_subtle == b.bloom_subtle && a.bloom_strong == b.bloom_strong &&
               a.occlusion_radius == b.occlusion_radius && a.occlusion_strength == b.occlusion_strength &&
               a.occlusion_fade == b.occlusion_fade && a.bloom_faint == b.bloom_faint &&
               a.shadow_prelit == b.shadow_prelit && a.reflection_strength == b.reflection_strength;
    }
};

struct Material {
    sl_blend blend = SL_BLEND_OPAQUE;
    sl_cull cull = SL_CULL_BACK;
    uint32_t flags = 0;
    float alpha_cutoff = 0.0f;
    sl_blend_equation blend_equation = {};            // SL_BLEND_CUSTOM's; zeroed for the other blends
    sl_depth_compare depth_compare = SL_DEPTH_LEQUAL; // LEQUAL with SL_MATERIAL_NO_DEPTH_TEST
    float depth_offset = 0.0f;                        // added to clip z times w
    bool has_combiner = false;
#if !defined(SL_PLATFORM_CONSOLE)
    sl_combiner_desc combiner = {}; // its stages past the count zeroed
#else
    // Embedded console builds lower materials once in FixedSink::material_created() and never replay or capture
    // raw combiners afterward; avoid keeping ~640 B of dead sl_combiner_desc per pooled material slot.
    const sl_combiner_desc* combiner_create = nullptr;
#endif
    char name[debug_name_max] = {};
    bool released = false;
    uint64_t last_serial = 0;
};

inline const sl_combiner_desc& material_combiner(const Material& m) {
#if !defined(SL_PLATFORM_CONSOLE)
    return m.combiner;
#else
    static const sl_combiner_desc empty{};
    return m.combiner_create ? *m.combiner_create : empty;
#endif
}

// Block size for resource handle pools: tighter on low-RAM consoles so crossing 256 materials/meshes does not allocate
// another 256-slot block at once.
#if defined(SL_PLATFORM_DREAMCAST)
constexpr uint32_t resource_pool_block = 16;
#elif defined(SL_PLATFORM_CONSOLE)
constexpr uint32_t resource_pool_block = 64;
#else
constexpr uint32_t resource_pool_block = 256;
#endif

// The game thread's resource tables.
struct Resources {
    HandlePool<Mesh, resource_pool_block> meshes;
    HandlePool<Material, resource_pool_block> materials;
    HandlePool<Texture, resource_pool_block> textures;

    // The resource a frame of `serial` may use: alive, and not released before that frame began. nullptr for a
    // zero, stale or released handle.
    const Mesh* mesh(uint32_t id, uint64_t serial) const {
        const Mesh* m = meshes.get(id);
        return m && (!m->released || serial <= m->last_serial) ? m : nullptr;
    }
    const Material* material(uint32_t id, uint64_t serial) const {
        const Material* m = materials.get(id);
        return m && (!m->released || serial <= m->last_serial) ? m : nullptr;
    }
    const Texture* texture(uint32_t id, uint64_t serial) const {
        const Texture* t = textures.get(id);
        return t && (!t->released || serial <= t->last_serial) ? t : nullptr;
    }
};

// How a present's transforms blend, for a sink that blends them itself (RenderSink::blends), which the presenter
// then leaves unblended (resolve.cpp). Per current transform, valid until the next present:
// - match: the previous frame's transform it blends from, or none: it shows its current world matrix;
// - relative: 1 for a joint of a joint, blended relative to its root (the transform's root, an earlier one);
// - cross: the index of the last present's transform it takes as its previous for motion vectors, after a new pair,
//   or none; set at a present that is not same_pair;
// - same: the same within the pair: its own index, or none for a transform with no id or one its frame repeats.
// same_pair: the last present showed the same current frame.
// shifts: the matched texture matrices whose scroll wrapped (render.h, sl_draw_desc::texture_xforms), each blended
// from its previous matrix with s and t added to its translation, m[0][3] and m[1][3]; shift_count of them, for the
// pair.
struct WrapShift {
    uint32_t xform;
    float s, t;
};
struct Pairing {
    const uint32_t* match = nullptr;
    const uint8_t* relative = nullptr;
    const uint32_t* cross = nullptr;
    const uint32_t* same = nullptr;
    bool same_pair = false;
    const WrapShift* shifts = nullptr;
    uint32_t shift_count = 0;
    // Per current transform: 1 where its looping motion restarted, so between the ticks it holds its current pose,
    // and 2 where it restarted and is shown in parts, its restarts entry (Renderer::judge_phase); null for none.
    const uint8_t* hold = nullptr;
    // Per current transform, read where hold is 2: its parts. restart_list names those transforms, restart_count of
    // them, for the pair.
    const Restart* restarts = nullptr;
    const uint32_t* restart_list = nullptr;
    uint32_t restart_count = 0;
};

// Why a sink can make no scene of rays (RenderSink::rays_missing): unbuilt, its build has no ray queries;
// unsupported, its GPU has none.
enum class RaysMissing : uint8_t { unbuilt, unsupported, backend };

// Configured GPU sink state preserved across a live backend switch (Renderer::switch_backend).
struct SinkState {
    bool hold_whole_scale = false;
    bool exact_held = false;
    bool lighting_held_off = false;
    bool shader_wait = false;
    TextureDetail detail{};
    Effects effects{};
    bool has_unfollowed = false;
    uint32_t scale = 1;
    uint32_t display_width = 0;
    uint32_t height = 0;
    uint32_t ui_scale = 100;
    sl_post_desc post{};
    uint32_t samples = 1;
    bool specialized = false;
    bool exact_asked = true;
    bool smooth_text = false;
    bool smooth_cutouts = false;
    uint32_t lighting_asked = 0;
    uint32_t shadows_asked = 0;
    uint32_t reflections_asked = 0;
    uint32_t fixed_draw_scale = 0;
    uint64_t asked_resolution_ns = 0;
};

class RenderSink {
  public:
    virtual ~RenderSink() = default;

    // Destroys and frees the sink, which mem_new made: mem_delete needs the dynamic type. Main thread.
    virtual void destroy() = 0;

    // Game thread. Destroyed only once no frame the sink may still see refers to the resource. A mesh's data, when
    // not null, is read during the call only: vertex_count * vertex_stride bytes of vertices, and index_count
    // indices of index_format; with Mesh::terms, vertex_count + 1 term starts and term_count terms, the terms null
    // when there are none; with morph targets, morph_target_count * vertex_count position deltas of 3 floats, or
    // morph_target_count * term_count with terms, and as many normal deltas or NULL.
    virtual void mesh_created(uint32_t id, const Mesh& mesh, const void* vertices, const void* indices,
                              const uint32_t* term_starts, const sl_mesh_term* terms, const float* morph_positions,
                              const float* morph_normals) = 0;
    virtual void mesh_destroyed(uint32_t id) = 0;
    virtual void material_created(uint32_t id, const Material& material) = 0;
    virtual void material_destroyed(uint32_t id) = 0;
    // A texture's data is read during the call only: every level, as Texture::data_bytes() counts them. A copy
    // target's may be null: it starts at zero.
    virtual void texture_created(uint32_t id, const Texture& texture, const void* data) = 0;
    virtual void texture_updated(uint32_t id, const Texture& texture, const void* data) {
        (void)id;
        (void)texture;
        (void)data;
    }
    virtual void texture_destroyed(uint32_t id) = 0;
    // Its texture pack's replacement for an alive texture given an entry (Texture::pack), in a format the sink samples
    // (can_sample): drawn in its place, with its own channels whatever the texture's format, from a present after the
    // call, at the texture's size, until the texture is destroyed or textures_unreplaced. data as texture_created's. At
    // most twice a texture between two textures_unreplaced: its file's one level first, then with levels_made, when the
    // pack loader makes its levels after it. The later takes the earlier's place from a present after it, and an
    // earlier one not yet in place never is.
    // levels_made: the pack loader made the replacement's levels past its first (TexturePacks::set_levels), drawn
    // by the texture detail's rules for made levels (set_texture_detail).
    virtual void texture_replaced(uint32_t id, const Texture& replacement, const void* data, bool levels_made) {
        (void)id;
        (void)replacement;
        (void)data;
        (void)levels_made;
    }
    // An alive texture given an entry that no replacement takes the place of: its load failed or was refused, or a
    // look-up after a change of packs found none. The sink may then give it made levels. Game thread.
    virtual void texture_kept(uint32_t id) { (void)id; }
    // The texture packs in use changed: every replacement handed over so far stops being drawn, from a frame
    // submitted after the call, and those not yet in place never are.
    virtual void textures_unreplaced() {}
    // Goldens' capture, before its present, with no frame being prepared: the replacements handed over so far are
    // drawn from that present on, its frame's too, though their draws were prepared without them. Main thread.
    virtual void settle_replacements() {}
    // Whether the sink draws a texture of this format, so a texture pack's replacement in it is not refused. Fixed
    // for the sink's life. Any thread.
    virtual bool can_sample(sl_texture_format format) const {
        (void)format;
        return true;
    }

    // Game thread, at sl_frame_submit, before the frame's derived data is ready (only its snaps and forgets are
    // sorted) and before the presenter can see it. Checks the frame and sets frame.problems, frame.draw_ok, and
    // frame.hash when hashing is on.
    virtual void submitted(Frame& frame, const Resources& resources) = 0;
    // Game thread, at sl_frame_submit after submitted and the scene's classes (Classes::submit, frame.classes), before
    // the preparation: claims what the classes decide, the pipelines of the draws that receive added lights.
    virtual void classified(const Frame& frame) { (void)frame; }
    // The preparation worker, once the frame's derived data is ready: works out ahead of present() what it can for
    // the frame, kept by its slot until the slot is reused. The game thread may meanwhile create resources and
    // submit the next frame.
    virtual void prepare(const Frame& frame) { (void)frame; }

    // Main thread, at each present before anything it draws, holding the renderer's present lock: makes the target
    // what the present draws into, at the size and settings that the bound window or the last sl_render_set_* calls
    // ask for. A frame the present draws unpresented first lands in that target, as its own present's would.
    virtual void fit_target() {}
    // Whether the sink blends a present's transforms itself, from its pairing: the presenter then blends only the
    // cameras and the blended draws, and frame.xforms, normal_xforms and previous_xforms hold the current frame's
    // world matrices unless the present's caller asked for its result. Fixed for the sink's life.
    virtual bool blends() const { return false; }
    // Main thread: present the resolved frame, resolved from `current` and `previous`, the frame it blends from, or
    // null. Both stay unchanged until the next present. Draws that failed the checks at submit are skipped: their
    // handles may name resources the game thread is replacing. pairing is null unless the sink blends().
    virtual void present(const sl_resolved_frame& frame, const Frame& current, const Frame* previous,
                         const Pairing* pairing) = 0;
    // Before the renderer lets go of the frames the last present showed, holding its present lock: at the next
    // present on the main thread (kept false), which draws the target again, or at a latch on the game thread (kept
    // true) that moves the pair past them, after which the target still shows them. A latch that keeps the pair, as
    // when a present ran since the last submit, calls nothing. A sink that draws a present later than present()
    // draws it here at the latest, and with kept, whatever of the target it still has to.
    virtual void release_shown(bool kept) { (void)kept; }
    // Draw the frame unpresented, resolved at alpha 1 from `current` alone, so its copies run before a later frame
    // binds their targets: a frame with copies replaced before any present showed it. The main thread at a present,
    // after its fit_target(), or the game thread at the submit that replaces it, into the target the last present
    // fitted, holding the renderer's present lock either way, so never during present(). What the next present and each
    // window show stays the last present's.
    virtual void draw_unpresented(const sl_resolved_frame& frame, const Frame& current) {
        (void)frame;
        (void)current;
    }
    // Main thread: sl_render_read_pixels, with out checked; the sink checks row_bytes and capacity against the
    // target's size, which only it holds still.
    virtual sl_result read_pixels(void* out, size_t capacity, uint32_t row_bytes) {
        (void)out;
        (void)capacity;
        (void)row_bytes;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_read_motion, with out checked, as read_pixels.
    virtual sl_result read_motion(void* out, size_t capacity, uint32_t row_bytes) {
        (void)out;
        (void)capacity;
        (void)row_bytes;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_wait_gpu, gpu_ns set to 0 already.
    virtual sl_result wait_gpu(uint64_t* gpu_ns) {
        (void)gpu_ns;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_scale, applied at the start of the next present().
    virtual sl_result set_scale(uint32_t scale) {
        (void)scale;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_aspect, applied at the start of the next present().
    virtual sl_result set_aspect(uint32_t width, uint32_t height) {
        (void)width;
        (void)height;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_ui_scale, applied at the start of the next present().
    virtual sl_result set_ui_scale(uint32_t percent) {
        (void)percent;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_post, checked, applied from each window's next present.
    virtual sl_result set_post(const sl_post_desc& post) {
        (void)post;
        return SL_ERROR_UNSUPPORTED;
    }
    // Any thread: the main target's size in pixels; false when the sink has none.
    virtual bool target_size(uint32_t& width, uint32_t& height) const {
        (void)width;
        (void)height;
        return false;
    }
    // Any thread: the main target's layout; false when the sink has none.
    virtual bool target_layout(sl_target_layout& layout) const {
        (void)layout;
        return false;
    }
    // Any thread: sl_render_get_widening, the display's width over the logical width; 1 when the sink has no display.
    virtual float widening() const { return 1.0f; }
    // Any thread: what sl_render_get_reach and sl_render_get_shadow_throw read, as the sink's last settings and key
    // light left them: whether the added lights are drawn, and where the key light throws a caster's shadow
    // (shadow_throw, in the caster's radii: the way and the share beside it; all 0 with shadows off or no key). None
    // from a sink that draws neither.
    struct Reach {
        bool lights = false;
        float shadow_share = 0.0f;
        float shadow_way[3] = {};
    };
    virtual Reach reach() const { return {}; }
    // Any thread: the main target's samples a pixel; 0 when the sink has none.
    virtual uint32_t samples() const { return 0; }
    // Any thread: sl_render_get_features, the SL_RENDER_FEATURE_* bits the sink can draw; set once at init.
    virtual uint32_t features() const { return 0; }
    // Any thread: sl_render_get_texture_caps, texture upload preferences for format caches.
    // Keep unheld GX textures warm for 60 s at 30 fps (30 s at 60 fps) so intermittent CI4/CI8 textures
    // (explosions, UI prompts, dialogue icons) do not thrash create/destroy/pack-replace every second.
    virtual sl_render_texture_caps texture_caps() const { return {0u, 1800u, 0u, 1u, 1u, 0u}; }
    // Any thread: why features() lacks SL_RENDER_FEATURE_RAYS: the build has no ray queries, or its GPU has none. Set
    // once at init.
    virtual RaysMissing rays_missing() const { return RaysMissing::unbuilt; }
    // Main thread: sl_render_set_samples, a checked count (valid_samples), applied at the start of the next
    // present().
    virtual sl_result set_samples(uint32_t samples) {
        (void)samples;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_specialized_shaders, applied at once.
    virtual sl_result set_specialized_shaders(bool on) {
        (void)on;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: the textures' detail, sl_render_set_mipmaps, sl_render_set_anisotropy and sl_render_set_lod_bias
    // or the followed window's, applied at once; called at each present with what it asks, the same mostly.
    virtual void set_texture_detail(const TextureDetail& detail) { (void)detail; }
    // Whether the sink draws the effects: false on the null sink, which refuses their calls.
    virtual bool draws_effects() const { return false; }
    // Main thread: the effects, sl_render_set_bloom, sl_render_set_ambient_occlusion and
    // sl_render_set_effects_tuning or the followed window's, from the next main pass; called at a present when they
    // change.
    virtual void set_effects(const Effects& effects) { (void)effects; }
    // Main thread: sl_render_set_exact_materials, applied at once.
    virtual sl_result set_exact_materials(bool on) {
        (void)on;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_smooth_text, applied at once.
    virtual sl_result set_smooth_text(bool on) {
        (void)on;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_smooth_cutouts, applied at once.
    virtual sl_result set_smooth_cutouts(bool on) {
        (void)on;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_trace_rays, its arguments unchecked but for the sink's own checks.
    virtual sl_result trace_rays(const sl_ray* rays, uint32_t count, uint32_t mask, sl_ray_hit* hits) {
        (void)rays;
        (void)count;
        (void)mask;
        (void)hits;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_lighting's flags, valid ones (render.h), applied at once.
    virtual sl_result set_lighting(uint32_t flags) {
        (void)flags;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_shadows's level, a defined one (render.h), applied at once.
    virtual sl_result set_shadows(uint32_t level) {
        (void)level;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_reflections's choice, a defined one (render.h), applied at once.
    virtual sl_result set_reflections(uint32_t mode) {
        (void)mode;
        return SL_ERROR_UNSUPPORTED;
    }
    // Any thread: sl_render_set_shader_wait.
    virtual sl_result set_shader_wait(bool on) {
        (void)on;
        return SL_ERROR_UNSUPPORTED;
    }
    // Any thread: sl_render_save_pipelines. A sink that keeps no pipelines has nothing to write.
    virtual sl_result save_pipelines_now() { return SL_OK; }
    // Main thread: sl_render_set_draw_scale, applied at the next present.
    virtual sl_result set_draw_scale(uint32_t sixteenths) {
        (void)sixteenths;
        return SL_ERROR_UNSUPPORTED;
    }
    // Main thread: sl_render_set_dynamic_resolution, applied at the next present.
    virtual sl_result set_dynamic_resolution(uint64_t target_ns) {
        (void)target_ns;
        return SL_ERROR_UNSUPPORTED;
    }
    // Any thread: the goldens library's hold of the whole render scale, applied at the next present: a followed
    // window's target at it, and the draw scale at its ceiling.
    virtual void hold_whole_scale(bool hold) { (void)hold; }
    // Main thread: the goldens library's hold of GX's exact steps, applied at once, or at the next present while
    // the target follows a window.
    virtual void hold_exact_materials(bool hold) { (void)hold; }
    // Main thread: the goldens library's hold of lighting off, as hold_exact_materials.
    virtual void hold_lighting_off(bool hold) { (void)hold; }
    // Any thread: fills the sink's own fields of out, which the renderer filled before.
    virtual void stats(sl_render_stats& out) const { (void)out; }
    // Main thread: saves and restores runtime-configured state across a live backend switch.
    virtual void save_state(SinkState& out) const { (void)out; }
    virtual void restore_state(const SinkState& in) { (void)in; }
    // Any thread: the active GPU driver name ("vulkan", "direct3d12", "metal", "opengl", "opengles"), or "" on null.
    virtual const char* backend_driver() const { return ""; }
    // Any thread: the active backend (SL_GPU_BACKEND_SDLGPU or SL_GPU_BACKEND_GL), or SL_GPU_BACKEND_AUTO on null.
    virtual sl_gpu_backend active_backend() const { return SL_GPU_BACKEND_AUTO; }
    // Main thread: drain queued device resource uploads while no frame is ready to present yet.
    virtual void drain_uploads() {}
};

} // namespace sonar::render
