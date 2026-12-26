// SPDX-License-Identifier: GPL-3.0-or-later
// The scene's classes (render/classes.hpp): each source of a draw's class in order, the analysis across ticks, rule
// files, the cost while not wanted and hidden classes, through the null sink, from a user directory each case makes
// below the build directory.
#include "render/classes.hpp"
#include "render/frame.hpp"
#include "render/lights.hpp"
#include "render/ray_place.hpp"
#include "render/reflections.hpp"

#include <sonar/dev/render.h>
#include <sonar/log.h>
#include <sonar/base/math.hpp>
#include <sonar/base/string.hpp>
#include <sonar/fs.h>
#include <sonar/render.h>
#include <sonar/settings.h>
#include <sonar/sonar.h>

#include "fs_test_util.hpp"
#include "sl_test.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace {

using sonar::Mat34;
using sonar::Mat44;
using sonar::Vec3;
using sonar::render::class_flags_text;
using sonar::render::class_name;
using sonar::render::class_reason_name;
using sonar::render::classes_hidden;
using sonar::render::classes_names_generation;
using sonar::render::classes_parse_hidden;
using sonar::render::classes_read;
using sonar::render::classes_reload;
using sonar::render::classes_set_hidden;
using sonar::render::classes_tsv;
using sonar::render::classes_want;
using sonar::render::classes_want_goldens;
using sonar::render::classes_want_lights;
using sonar::render::classes_want_page;
using sonar::render::classes_want_rays;
using sonar::render::classes_want_reflections;
using sonar::render::classes_want_shadows;
using sonar::render::classes_wanted;
using sonar::render::ClassesRow;
using sonar::render::ClassesSnapshot;
using sonar::render::ClassReason;
using sonar::render::ClassRule;
using sonar::render::DrawClass;
using sonar::render::load_rules;
using sonar::render::RuleSet;
using R = ClassReason;

constexpr uint32_t f_static = SL_DRAW_STATIC;
constexpr uint32_t f_lit = SL_DRAW_LIT;
constexpr uint32_t f_casts = SL_DRAW_CASTS_SHADOWS;
constexpr uint32_t f_receives = SL_DRAW_RECEIVES_SHADOWS;
constexpr uint32_t f_reflective = SL_DRAW_REFLECTIVE;
constexpr uint32_t f_order = SL_DRAW_ORDER_INDEPENDENT;
constexpr uint32_t no_depth_write = SL_MATERIAL_NO_DEPTH_WRITE;

// Wants and hidden classes are the module's, across inits: each case starts and ends with none.
void unwant() {
    classes_want(classes_want_page | classes_want_goldens | classes_want_lights | classes_want_shadows |
                     classes_want_reflections | classes_want_rays,
                 false);
    classes_set_hidden(0);
}

// The render module's scene classes lines, as the log gives them.
struct Lines {
    std::mutex mutex;
    std::vector<std::string> lines;

    static void sink(void* user, const sl_log_record* record) {
        auto& self = *static_cast<Lines*>(user);
        if (std::strcmp(record->module, "render") != 0 || std::strncmp(record->message, "scene classes", 13) != 0)
            return;
        std::lock_guard lock(self.mutex);
        self.lines.emplace_back(record->message);
    }
    void clear() {
        std::lock_guard lock(mutex);
        lines.clear();
    }
    bool has(std::string_view text) {
        std::lock_guard lock(mutex);
        for (const std::string& line : lines)
            if (line.find(text) != std::string::npos)
                return true;
        return false;
    }
    size_t count() {
        std::lock_guard lock(mutex);
        return lines.size();
    }
};

sl_render_stats stats() {
    sl_render_stats s{};
    sl_render_get_stats(&s);
    return s;
}

// sl_init with a game's ID, the file system with a user directory below the build directory, and the null sink's
// render module hashing its frames, for one case; sl_shutdown at its end.
class Scene {
  public:
    explicit Scene(const char* name, const char* game_id = "GAFE01", float world_meter = 0.0f,
                   float companion_shadow_reach = 0.0f)
        : dir_(name) {
        unwant();
        sl_init_desc init{};
        init.app_name = "classes-test";
        init.log_level = SL_LOG_ERROR;
        init.flags = SL_INIT_NO_LOG_FILE;
        init.game_id = game_id;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        const std::string root = dir_.str();
        sl_fs_desc fs{};
        fs.user_root = root.c_str();
        fs.io_threads = 1;
        REQUIRE_EQ(sl_fs_init(&fs), SL_OK);
        sl_log_set_console(0);
        sl_log_set_level("render", SL_LOG_INFO);
        REQUIRE_EQ(sl_log_add_sink(&Lines::sink, &lines, &sink_), SL_OK);
        sl_render_desc desc{};
        desc.flags = SL_RENDER_HASH_FRAMES;
        desc.world_meter = world_meter;
        desc.companion_shadow_reach = companion_shadow_reach;
        REQUIRE_EQ(sl_render_init(&desc), SL_OK);
    }
    ~Scene() {
        unwant();
        sl_shutdown();
        sl_log_remove_sink(sink_);
        sl_log_set_level("render", SL_LOG_DEFAULT);
        sl_log_set_console(1);
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    // Writes a file below user:classes.
    void rules(const std::string& path, const std::string& text) const {
        sonar::test::write_host_file(dir_ / ("classes/" + path).c_str(), text);
    }

    Lines lines;

  private:
    sonar::test::TempDir dir_;
    sl_log_sink sink_{};
};

// ---- Meshes, materials, textures and views --------------------------------------------------------------------

const sl_vertex_attribute position_attributes[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0}};
const sl_vertex_attribute jointed_attributes[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                                  {SL_VERTEX_JOINTS, SL_VERTEX_UINT8X4, 12}};

// A unit square lying in x and z, level; one standing in x and y; their two triangles.
const float flat_square_vertices[] = {0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1};
const float upright_square_vertices[] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
const uint16_t square_indices[] = {0, 1, 2, 0, 2, 3};
// A unit cube.
const float cube_vertices[] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1};
const uint16_t cube_indices[] = {0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1,
                                 3, 2, 6, 3, 6, 7, 0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2};

sl_mesh_desc mesh_desc(const float* positions, uint32_t vertex_count, const uint16_t* indices, uint32_t index_count) {
    sl_mesh_desc desc{};
    desc.vertex_count = vertex_count;
    desc.vertex_stride = 12;
    desc.attributes = position_attributes;
    desc.attribute_count = 1;
    desc.index_count = index_count;
    desc.index_format = SL_INDEX_U16;
    desc.primitive = SL_PRIMITIVE_TRIANGLES;
    desc.vertices = positions;
    desc.indices = indices;
    return desc;
}

sl_mesh_desc square_desc(const float* positions) { return mesh_desc(positions, 4, square_indices, 6); }
sl_mesh_desc cube_desc() { return mesh_desc(cube_vertices, 8, cube_indices, 36); }

sl_mesh make_mesh(const sl_mesh_desc& desc) {
    const sl_mesh mesh = sl_mesh_create(&desc);
    REQUIRE(mesh.id != 0);
    return mesh;
}

// The cube with joints: its top vertices joint 1, the rest joint 0.
sl_mesh make_jointed_cube() {
    struct Vertex {
        float position[3];
        uint8_t joints[4];
    };
    static_assert(sizeof(Vertex) == 16);
    Vertex vertices[8] = {};
    for (uint32_t v = 0; v < 8; ++v) {
        std::memcpy(vertices[v].position, &cube_vertices[v * 3], sizeof vertices[v].position);
        vertices[v].joints[0] = static_cast<uint8_t>(vertices[v].position[1] > 0.0f ? 1 : 0);
    }
    sl_mesh_desc desc = cube_desc();
    desc.vertex_stride = sizeof(Vertex);
    desc.attributes = jointed_attributes;
    desc.attribute_count = 2;
    desc.vertices = vertices;
    return make_mesh(desc);
}

sl_material make_material(sl_blend blend, uint32_t flags = 0, float depth_offset = 0.0f) {
    sl_material_desc desc{};
    desc.blend = blend;
    desc.cull = SL_CULL_NONE;
    desc.flags = flags;
    desc.depth_offset = depth_offset;
    const sl_material material = sl_material_create(&desc);
    REQUIRE(material.id != 0);
    return material;
}

sl_material custom_material(sl_blend_factor color_src, sl_blend_factor color_dst, uint32_t flags) {
    sl_material_desc desc{};
    desc.blend = SL_BLEND_CUSTOM;
    desc.cull = SL_CULL_NONE;
    desc.flags = flags;
    desc.blend_equation.color_src = static_cast<uint8_t>(color_src);
    desc.blend_equation.color_dst = static_cast<uint8_t>(color_dst);
    desc.blend_equation.color_op = SL_BLEND_OP_ADD;
    desc.blend_equation.alpha_src = SL_BLEND_FACTOR_ONE;
    desc.blend_equation.alpha_dst = SL_BLEND_FACTOR_ZERO;
    desc.blend_equation.alpha_op = SL_BLEND_OP_ADD;
    const sl_material material = sl_material_create(&desc);
    REQUIRE(material.id != 0);
    return material;
}

// An opaque combiner material of one channel, lit in lighting channel `lit` alone (COLOR0 to ALPHA1).
sl_material lit_material(uint32_t lit) {
    sl_combiner_desc c{};
    c.stage_count = 1;
    sl_combiner_stage& s = c.stages[0];
    s.color = {SL_CC_TEXC, SL_CC_ZERO, SL_CC_ZERO, SL_CC_RASC, SL_TEV_ADD, SL_TB_ZERO, SL_CS_SCALE_1, 1, SL_TEVPREV};
    s.alpha = {SL_CA_ZERO, SL_CA_ZERO, SL_CA_ZERO, SL_CA_KONST, SL_TEV_ADD, SL_TB_ZERO, SL_CS_SCALE_1, 1, SL_TEVPREV};
    s.texture = 0;
    s.texcoord = 0;
    s.channel = SL_COLOR0A0;
    s.konst_color = SL_KCSEL_1;
    s.konst_alpha = SL_KCSEL_K0_A;
    for (uint8_t t = 0; t < 4; ++t)
        for (uint8_t ch = 0; ch < 4; ++ch)
            c.swap[t][ch] = ch;
    c.channel_count = 1;
    c.lighting[lit] = {1, SL_CHANNEL_FROM_VERTEX, SL_CHANNEL_FROM_VERTEX, 0, SL_DIFFUSE_CLAMP, SL_ATTENUATION_NONE};
    sl_material_desc desc{};
    desc.blend = SL_BLEND_OPAQUE;
    desc.cull = SL_CULL_NONE;
    desc.combiner = &c;
    const sl_material material = sl_material_create(&desc);
    REQUIRE(material.id != 0);
    return material;
}

// An opaque, unlit combiner material whose coordinates come from the normals: an environment map.
sl_material env_material() {
    sl_combiner_desc c{};
    c.stage_count = 1;
    sl_combiner_stage& s = c.stages[0];
    s.color = {SL_CC_ZERO, SL_CC_ZERO, SL_CC_ZERO, SL_CC_TEXC, SL_TEV_ADD, SL_TB_ZERO, SL_CS_SCALE_1, 1, SL_TEVPREV};
    s.alpha = {SL_CA_ZERO, SL_CA_ZERO, SL_CA_ZERO, SL_CA_KONST, SL_TEV_ADD, SL_TB_ZERO, SL_CS_SCALE_1, 1, SL_TEVPREV};
    s.texture = 0;
    s.texcoord = 0;
    s.channel = SL_COLOR_ZERO;
    s.konst_alpha = SL_KCSEL_1;
    for (uint8_t t = 0; t < 4; ++t)
        for (uint8_t ch = 0; ch < 4; ++ch)
            c.swap[t][ch] = ch;
    c.texgen_count = 1;
    c.texgens[0] = {SL_TEXGEN_MATRIX, SL_TEXGEN_FROM_NORMAL, 0, 0, 0, 0};
    sl_material_desc desc{};
    desc.blend = SL_BLEND_OPAQUE;
    desc.cull = SL_CULL_NONE;
    desc.combiner = &c;
    const sl_material material = sl_material_create(&desc);
    REQUIRE(material.id != 0);
    return material;
}

// A square RGBA8 texture of `side` texels each way, one gray or a checker of one texel.
sl_texture make_paint(uint32_t side, bool checker) {
    std::vector<uint8_t> texels(size_t{side} * side * 4);
    for (uint32_t y = 0; y < side; ++y)
        for (uint32_t x = 0; x < side; ++x) {
            const uint8_t v = checker ? (((x ^ y) & 1) ? 230 : 20) : 128;
            uint8_t* t = &texels[(size_t{y} * side + x) * 4];
            t[0] = t[1] = t[2] = v;
            t[3] = 255;
        }
    sl_texture_desc desc{};
    desc.width = side;
    desc.height = side;
    desc.format = SL_TEXTURE_RGBA8;
    desc.data = texels.data();
    const sl_texture texture = sl_texture_create(&desc);
    REQUIRE(texture.id != 0);
    return texture;
}

sl_texture make_texture() {
    const uint8_t texel[4] = {255, 255, 255, 255};
    sl_texture_desc desc{};
    desc.width = 1;
    desc.height = 1;
    desc.format = SL_TEXTURE_RGBA8;
    desc.data = texel;
    const sl_texture texture = sl_texture_create(&desc);
    REQUIRE(texture.id != 0);
    return texture;
}

template <size_t N>
void set_names(sl_texture texture, const char* const (&names)[N]) {
    sl_texture_set_names(texture, names, static_cast<uint32_t>(N));
}

// A texture of the given RGBA8 texels in a row.
sl_texture make_texels(const uint8_t* texels, uint32_t count) {
    sl_texture_desc desc{};
    desc.width = count;
    desc.height = 1;
    desc.format = SL_TEXTURE_RGBA8;
    desc.data = texels;
    const sl_texture texture = sl_texture_create(&desc);
    REQUIRE(texture.id != 0);
    return texture;
}

// Two texels whose mean by alpha is (150, 100, 50): (200 * 255 + 0 * 85) / 340, 100, (0 * 255 + 200 * 85) / 340.
const uint8_t lamp_texels[8] = {200, 100, 0, 255, 0, 100, 200, 85};
// A texel of no alpha, so of no mean.
const uint8_t clear_texel[4] = {255, 255, 255, 0};

sl_texture_binding binding(sl_texture texture) {
    sl_texture_binding b{};
    b.texture = texture;
    return b;
}

sl_mat44 perspective() {
    Mat44 p;
    p.m[2][2] = -1.0f;
    p.m[2][3] = -0.2f;
    p.m[3][2] = -1.0f;
    p.m[3][3] = 0.0f;
    return p;
}

// A perspective view whose camera stands at x.
sl_view_desc world_view(float x, uint32_t flags = 0, sl_anchor anchor = SL_ANCHOR_CENTER) {
    sl_view_desc v{};
    v.camera.view = Mat34::from_translation(Vec3(-x, 0.0f, 0.0f));
    v.camera.projection = perspective();
    v.viewport = {0, 0, 640, 480, 0, 1};
    v.flags = flags;
    v.clear_depth = 1.0f;
    v.anchor = anchor;
    return v;
}

sl_view_desc ortho_view() {
    sl_view_desc v = world_view(0.0f);
    v.camera.projection = Mat44();
    return v;
}

uint64_t xid(uint32_t owner, uint32_t n = 0) { return SL_ID(owner, n); }

sl_draw_desc draw_of(sl_mesh mesh, sl_material material, const sl_xform* xforms = nullptr, uint32_t count = 0) {
    sl_draw_desc d{};
    d.mesh = mesh;
    d.material = material;
    d.xforms = xforms;
    d.xform_count = count;
    d.color = {1.0f, 1.0f, 1.0f, 1.0f};
    return d;
}

// One frame being recorded; its sl_frame stays readable after the submit, until the next begins.
struct Recorder {
    sl_frame* f;
    uint32_t draws = 0;

    Recorder() : f(sl_frame_begin()) { REQUIRE(f != nullptr); }

    sl_view view(const sl_view_desc& desc) {
        const sl_view v = sl_frame_view(f, &desc);
        REQUIRE(v.id != 0);
        return v;
    }
    sl_xform place(uint64_t id, float x, float y = 0.0f, float z = 0.0f, uint32_t flags = 0) {
        const Mat34 m = Mat34::from_translation(Vec3(x, y, z));
        const sl_xform xf = sl_xform_set(f, id, &m, flags);
        REQUIRE(xf.id != 0);
        return xf;
    }
    // Adds the draw, which is to be draw `index` of the frame.
    void draw_at(uint32_t index, sl_view v, const sl_draw_desc& d) {
        REQUIRE_EQ(draws, index);
        REQUIRE_EQ(sl_frame_draw(f, v, &d), SL_OK);
        ++draws;
    }
    void submit() { REQUIRE_EQ(sl_frame_submit(f), SL_OK); }
};

void check_class(const sl_frame* f, uint32_t i, uint32_t cls, R reason, uint32_t flags, int tick, const char* file,
                 int line) {
    char message[512];
    if (i >= f->classes.size()) {
        std::snprintf(message, sizeof message, "tick %d draw %u: not classed", tick, i);
        sonar::test::fail(file, line, message);
        return;
    }
    const DrawClass& c = f->classes[i];
    if (c.cls == cls && c.reason == static_cast<uint8_t>(reason) && c.flags == flags)
        return;
    char want[96], got[96];
    class_flags_text(flags, want);
    class_flags_text(c.flags, got);
    std::snprintf(message, sizeof message, "tick %d draw %u: %s, %s, %s; wanted %s, %s, %s", tick, i, class_name(c.cls),
                  class_reason_name(c.reason), got, class_name(cls), class_reason_name(static_cast<uint32_t>(reason)),
                  want);
    sonar::test::fail(file, line, message);
}

#define CHECK_CLASS(f, i, cls, reason, flags) check_class((f), (i), (cls), (reason), (flags), -1, __FILE__, __LINE__)
#define CHECK_CLASS_AT(tick, f, i, cls, reason, flags)                                                                 \
    check_class((f), (i), (cls), (reason), (flags), static_cast<int>(tick), __FILE__, __LINE__)

template <size_t N>
void check_ok(const sl_frame* f, const uint8_t (&want)[N], const char* file, int line) {
    char message[256];
    if (f->draw_ok.size() < N) {
        std::snprintf(message, sizeof message, "the frame has %zu draws checked, wanted %zu", f->draw_ok.size(), N);
        sonar::test::fail(file, line, message);
        return;
    }
    for (uint32_t i = 0; i < N; ++i)
        if (f->draw_ok[i] != want[i]) {
            std::snprintf(message, sizeof message, "draw %u: draw_ok %u, wanted %u", i, f->draw_ok[i], want[i]);
            sonar::test::fail(file, line, message);
        }
}

#define CHECK_OK(f, ...)                                                                                               \
    do {                                                                                                               \
        const uint8_t want_ok_[] = {__VA_ARGS__};                                                                      \
        check_ok((f), want_ok_, __FILE__, __LINE__);                                                                   \
    } while (0)

// The latest frame classed, copied out of classes_read.
struct Snapshot {
    bool valid = false;
    std::vector<ClassesRow> rows;
    uint32_t counts[sonar::render::class_count] = {};
    uint32_t unshaped = 0;
    uint32_t unnamed = 0;
    uint32_t rules = 0;
    uint32_t bad_lines = 0;
    bool loading = false;
    uint64_t serial = 0;
};

Snapshot read_snapshot() {
    Snapshot out;
    out.valid = classes_read(
        [](void* user, const ClassesSnapshot& s) {
            auto& o = *static_cast<Snapshot*>(user);
            o.rows.assign(s.rows.data(), s.rows.data() + s.row_count);
            std::memcpy(o.counts, s.counts, sizeof o.counts);
            o.unshaped = s.unshaped;
            o.unnamed = s.unnamed;
            o.rules = s.rules;
            o.bad_lines = s.bad_lines;
            o.loading = s.loading;
            o.serial = s.serial;
        },
        &out);
    return out;
}

constexpr std::string_view tsv_header = "# draw\tview\tclass\treason\tflags\tname\n";

// ---- Each source, in order ------------------------------------------------------------------------------------

TEST_CASE("classes come from each source in order") {
    Scene scene("classes_sources");
    scene.rules("GAFE01/case.txt", "# case 1's rules\n"
                                   "tex_water water +reflective -static\n"
                                   "tex_sky sky\n"
                                   "tex_effect effect +lit +casts_shadows\n");
    classes_want(classes_want_goldens, true);

    // Made while wanted, so their shapes are known.
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_mesh upright = make_mesh(square_desc(upright_square_vertices));
    const sl_mesh box = make_mesh(cube_desc());
    const sl_mesh jointed = make_jointed_cube();
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material alpha = make_material(SL_BLEND_ALPHA);
    const sl_material adds = make_material(SL_BLEND_ADD);
    const sl_material ground = make_material(SL_BLEND_ALPHA, no_depth_write);
    const sl_material decal = make_material(SL_BLEND_ALPHA, no_depth_write, -0.01f);
    const sl_material mask = make_material(SL_BLEND_ALPHA, no_depth_write | SL_MATERIAL_NO_COLOR_WRITE);
    const sl_material reads_dst = custom_material(SL_BLEND_FACTOR_SRC_ALPHA, SL_BLEND_FACTOR_DST_ALPHA, no_depth_write);
    const sl_material reads_inv = custom_material(SL_BLEND_FACTOR_INV_DST_ALPHA, SL_BLEND_FACTOR_ONE, no_depth_write);
    const sl_material backdrop = make_material(SL_BLEND_OPAQUE, no_depth_write);
    const sl_material lit = lit_material(0);
    const sl_material lit_alpha = lit_material(2);
    const sl_texture t_water = make_texture(), t_sky = make_texture(), t_plain = make_texture(),
                     t_second = make_texture(), t_unnamed = make_texture();

    // The first wanted submit loads a goldens run's rules at once; the textures are named after it.
    {
        Recorder r;
        r.submit();
    }
    CHECK(scene.lines.has("scene classes: 3 rules from 1 file in user:classes/GAFE01, 0 bad lines skipped"));
    REQUIRE(sl_texture_get_names_generation() != 0);
    const char* const water_names[] = {"tex_water"};
    const char* const sky_names[] = {"tex_sky"};
    const char* const plain_names[] = {"tex_plain"};
    const char* const second_names[] = {nullptr, "", "tex_unruled", "tex_effect"};
    set_names(t_water, water_names);
    set_names(t_sky, sky_names);
    set_names(t_plain, plain_names);
    set_names(t_second, second_names);
    const sl_texture_binding water_tex[1] = {binding(t_water)};
    const sl_texture_binding unnamed_tex[1] = {binding(t_unnamed)};
    const sl_texture_binding sky_second[2] = {binding(t_plain), binding(t_sky)};
    const sl_texture_binding second_tex[1] = {binding(t_second)};

    enum : uint32_t {
        d_water,
        d_decal,
        d_mask,
        d_reads_dst,
        d_reads_inv,
        d_moving_quad,
        d_moving,
        d_particles,
        d_frame_mesh,
        d_skinned,
        d_rigid,
        d_two,
        d_sky,
        d_world,
        d_loose,
        d_lit,
        d_lit_alpha,
        d_order,
        d_plain_ground,
        d_upright_decal,
        d_cube_decal,
        d_scroll_moving,
        d_kit_world,
        d_kit_water,
        d_kit_scroll,
        d_kit_glow,
        d_ruled,
        d_by_slot,
        d_second_name,
        d_hud_2d,
        d_hud_ortho,
        d_hud_left,
        d_hud_right,
        d_stretch_draw,
        d_centered_left,
        d_count
    };
    struct Expected {
        uint32_t draw;
        uint32_t cls;
        R reason;
        uint32_t flags;
    };
    const Expected expected[] = {
        {d_water, SL_DRAW_CLASS_WATER, R::scrolling, f_receives | f_reflective | f_static},
        {d_decal, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static},
        {d_mask, SL_DRAW_CLASS_BLOB_SHADOW, R::mask, f_static},
        {d_reads_dst, SL_DRAW_CLASS_BLOB_SHADOW, R::reads_alpha, f_static},
        {d_reads_inv, SL_DRAW_CLASS_BLOB_SHADOW, R::reads_alpha, f_static},
        {d_moving_quad, SL_DRAW_CLASS_BLOB_SHADOW, R::moving_quad, 0},
        {d_moving, SL_DRAW_CLASS_EFFECT, R::moving, 0},
        {d_particles, SL_DRAW_CLASS_EFFECT, R::particles, f_static},
        {d_frame_mesh, SL_DRAW_CLASS_EFFECT, R::frame_mesh, f_static},
        {d_skinned, SL_DRAW_CLASS_CHARACTER, R::skinned, f_casts | f_receives | f_static},
        {d_rigid, SL_DRAW_CLASS_CHARACTER, R::skinned, f_casts | f_receives | f_static},
        {d_two, SL_DRAW_CLASS_CHARACTER, R::skinned, f_casts | f_receives | f_static},
        {d_sky, SL_DRAW_CLASS_SKY, R::follows_camera, 0},
        // Of the world, what its material lights casts; a prelit part receives only. One painted plain is polished,
        // its texture measured as it is made, whatever is wanted.
        {d_world, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_reflective | f_static},
        {d_loose, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static},
        {d_lit, SL_DRAW_CLASS_WORLD, R::world, f_lit | f_casts | f_receives | f_static},
        {d_lit_alpha, SL_DRAW_CLASS_WORLD, R::world, f_lit | f_casts | f_receives | f_static},
        {d_order, SL_DRAW_CLASS_WORLD, R::world, f_order | f_receives | f_static},
        {d_plain_ground, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static},
        {d_upright_decal, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static},
        {d_cube_decal, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static},
        {d_scroll_moving, SL_DRAW_CLASS_EFFECT, R::moving, 0},
        {d_kit_world, SL_DRAW_CLASS_WORLD, R::kit, f_receives},
        {d_kit_water, SL_DRAW_CLASS_WATER, R::kit, f_receives | f_reflective | f_static},
        // The kit's world that the game scrolls under a blend that does not add, still: water; one that adds stays.
        {d_kit_scroll, SL_DRAW_CLASS_WATER, R::scrolling, f_receives | f_reflective | f_static},
        {d_kit_glow, SL_DRAW_CLASS_WORLD, R::kit, f_receives | f_static},
        {d_ruled, SL_DRAW_CLASS_WATER, R::rule, f_receives | f_reflective},
        {d_by_slot, SL_DRAW_CLASS_SKY, R::rule, f_static},
        {d_second_name, SL_DRAW_CLASS_EFFECT, R::rule, f_lit | f_casts | f_static},
        {d_hud_2d, SL_DRAW_CLASS_HUD, R::view_2d, f_static},
        {d_hud_ortho, SL_DRAW_CLASS_HUD, R::orthographic, f_static},
        {d_hud_left, SL_DRAW_CLASS_HUD, R::anchored, f_static},
        {d_hud_right, SL_DRAW_CLASS_HUD, R::anchored, f_static},
        {d_stretch_draw, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static},
        {d_centered_left, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static},
    };
    static_assert(sizeof expected / sizeof expected[0] == d_count);

    // Nine ticks of a camera walking half a unit a tick: what moves, moves a unit.
    const sl_frame* last = nullptr;
    uint32_t main_view = 0, view_2d = 0;
    for (uint32_t tick = 1; tick <= 9; ++tick) {
        const float camera = 0.5f * static_cast<float>(tick);
        const float walk = static_cast<float>(tick);
        Recorder r;
        const sl_view w = r.view(world_view(camera));
        const sl_view flat2d = r.view(world_view(0.0f, SL_VIEW_2D));
        const sl_view ortho = r.view(ortho_view());
        const sl_view wide = r.view(world_view(0.0f, 0, SL_ANCHOR_STRETCH));
        const sl_xform scroll[4] = {r.place(xid(30), 0.1f * walk, 0.0f, 0.0f, SL_XFORM_LERP),
                                    r.place(xid(31), 0.1f * walk, 0.0f, 0.0f, SL_XFORM_LERP),
                                    r.place(xid(32), 0.1f * walk, 0.0f, 0.0f, SL_XFORM_LERP),
                                    r.place(xid(33), 0.1f * walk, 0.0f, 0.0f, SL_XFORM_LERP)};
        const auto still = [&](uint32_t owner) { return r.place(xid(owner), 0.0f); };
        const auto moving = [&](uint32_t owner) { return r.place(xid(owner), walk); };
        sl_xform xf[2] = {};
        sl_draw_desc d{};

        // The hardware model, in its order.
        xf[0] = still(1);
        d = draw_of(flat, alpha, xf, 1);
        d.texture_xforms = &scroll[0];
        d.texture_xform_count = 1;
        r.draw_at(d_water, w, d);
        xf[0] = still(2);
        r.draw_at(d_decal, w, draw_of(flat, decal, xf, 1));
        xf[0] = still(3);
        r.draw_at(d_mask, w, draw_of(flat, mask, xf, 1));
        xf[0] = still(4);
        r.draw_at(d_reads_dst, w, draw_of(flat, reads_dst, xf, 1));
        xf[0] = still(5);
        r.draw_at(d_reads_inv, w, draw_of(flat, reads_inv, xf, 1));
        xf[0] = moving(6);
        r.draw_at(d_moving_quad, w, draw_of(flat, ground, xf, 1));
        xf[0] = moving(7);
        r.draw_at(d_moving, w, draw_of(box, alpha, xf, 1));
        sl_particle sparks[2] = {};
        for (uint32_t p = 0; p < 2; ++p) {
            sparks[p].id = p + 1;
            sparks[p].position = {static_cast<float>(p), 0.0f, 0.0f};
            sparks[p].size = {1.0f, 1.0f};
            sparks[p].color = {1.0f, 1.0f, 1.0f, 1.0f};
        }
        const sl_mesh spark_set = sl_frame_particles(r.f, xid(80), sparks, 2);
        REQUIRE(spark_set.id != 0);
        xf[0] = still(8);
        r.draw_at(d_particles, w, draw_of(spark_set, opaque, xf, 1));
        const sl_mesh_desc own_desc = cube_desc();
        const sl_mesh own = sl_frame_mesh(r.f, xid(81), &own_desc);
        REQUIRE(own.id != 0);
        xf[0] = still(9);
        r.draw_at(d_frame_mesh, w, draw_of(own, alpha, xf, 1));
        xf[0] = r.place(xid(10, 0), 0.0f);
        xf[1] = r.place(xid(10, 1), 0.0f, 1.0f);
        r.draw_at(d_skinned, w, draw_of(jointed, opaque, xf, 2));
        xf[0] = r.place(xid(10, 2), 0.0f); // the same owner's rigid part
        r.draw_at(d_rigid, w, draw_of(box, opaque, xf, 1));
        xf[0] = r.place(xid(11, 0), 0.0f);
        xf[1] = r.place(xid(11, 1), 0.0f, 1.0f);
        r.draw_at(d_two, w, draw_of(box, opaque, xf, 2));
        xf[0] = r.place(xid(12), camera, 0.0f, -10.0f); // its place from the camera held
        r.draw_at(d_sky, w, draw_of(box, backdrop, xf, 1));
        xf[0] = still(14);
        d = draw_of(box, opaque, xf, 1);
        d.textures = unnamed_tex;
        d.texture_count = 1;
        r.draw_at(d_world, w, d);
        r.draw_at(d_loose, w, draw_of(box, opaque));

        // The flags.
        xf[0] = still(16);
        r.draw_at(d_lit, w, draw_of(box, lit, xf, 1));
        xf[0] = still(17);
        r.draw_at(d_lit_alpha, w, draw_of(box, lit_alpha, xf, 1));
        xf[0] = still(18);
        d = draw_of(box, opaque, xf, 1);
        d.flags = SL_DRAW_ORDER_INDEPENDENT | SL_DRAW_REFLECTIVE | SL_DRAW_LIT; // the kit's order alone is kept
        r.draw_at(d_order, w, d);

        // Near misses of the model.
        xf[0] = still(19);
        r.draw_at(d_plain_ground, w, draw_of(flat, ground, xf, 1));
        xf[0] = still(20);
        r.draw_at(d_upright_decal, w, draw_of(upright, decal, xf, 1));
        xf[0] = still(21);
        r.draw_at(d_cube_decal, w, draw_of(box, decal, xf, 1));
        xf[0] = moving(22);
        d = draw_of(flat, alpha, xf, 1);
        d.texture_xforms = &scroll[1];
        d.texture_xform_count = 1;
        r.draw_at(d_scroll_moving, w, d);

        // The kit's class, over the model.
        xf[0] = moving(23);
        d = draw_of(box, alpha, xf, 1);
        d.cls = SL_DRAW_CLASS_WORLD;
        r.draw_at(d_kit_world, w, d);
        xf[0] = still(24);
        d = draw_of(flat, opaque, xf, 1);
        d.cls = SL_DRAW_CLASS_WATER;
        r.draw_at(d_kit_water, w, d);
        xf[0] = still(28);
        d = draw_of(flat, alpha, xf, 1);
        d.cls = SL_DRAW_CLASS_WORLD;
        d.texture_xforms = &scroll[2];
        d.texture_xform_count = 1;
        r.draw_at(d_kit_scroll, w, d);
        xf[0] = still(29);
        d = draw_of(flat, adds, xf, 1);
        d.cls = SL_DRAW_CLASS_WORLD;
        d.texture_xforms = &scroll[3];
        d.texture_xform_count = 1;
        r.draw_at(d_kit_glow, w, d);

        // A rule, over the kit's; by slot; by a texture's later name.
        xf[0] = still(25);
        d = draw_of(box, opaque, xf, 1);
        d.cls = SL_DRAW_CLASS_CHARACTER;
        d.textures = water_tex;
        d.texture_count = 1;
        r.draw_at(d_ruled, w, d);
        xf[0] = still(26);
        d = draw_of(box, opaque, xf, 1);
        d.textures = sky_second;
        d.texture_count = 2;
        r.draw_at(d_by_slot, w, d);
        xf[0] = still(27);
        d = draw_of(box, opaque, xf, 1);
        d.textures = second_tex;
        d.texture_count = 1;
        r.draw_at(d_second_name, w, d);

        // HUD, over a rule and the kit.
        d = draw_of(box, opaque);
        d.cls = SL_DRAW_CLASS_WORLD;
        d.textures = water_tex;
        d.texture_count = 1;
        r.draw_at(d_hud_2d, flat2d, d);
        d.cls = SL_DRAW_CLASS_CHARACTER;
        r.draw_at(d_hud_ortho, ortho, d);
        d = draw_of(box, opaque);
        d.anchor = SL_ANCHOR_LEFT;
        r.draw_at(d_hud_left, wide, d);
        d.anchor = static_cast<sl_anchor>(SL_ANCHOR_RIGHT | SL_ANCHOR_TOP);
        r.draw_at(d_hud_right, wide, d);
        d.anchor = SL_ANCHOR_STRETCH;
        r.draw_at(d_stretch_draw, wide, d);
        d.anchor = SL_ANCHOR_LEFT; // a view of the world not stretched: no HUD
        r.draw_at(d_centered_left, w, d);
        r.submit();
        last = r.f;
        main_view = sl_frame_number(w.id);
        view_2d = sl_frame_number(flat2d.id);
    }

    for (uint32_t i = 0; i < d_count; ++i)
        CHECK_EQ(last->draw_ok[i], uint8_t{1});
    for (const Expected& e : expected)
        CHECK_CLASS_AT(9, last, e.draw, e.cls, e.reason, e.flags);
    // What stops the added lights' rays: an opaque draw of the world or a character that writes depth, prelit or lit,
    // and what casts, an effect a rule makes cast among them; not water, a blended draw, one that writes no depth, nor
    // the sky.
    REQUIRE(last->classes.size() >= d_count);
    const auto occludes = [&](uint32_t i) { return last->classes[i].occludes != 0; };
    CHECK(occludes(d_world));
    CHECK(occludes(d_loose));
    CHECK(occludes(d_lit));
    CHECK(occludes(d_skinned));
    CHECK(occludes(d_second_name));
    CHECK(!occludes(d_kit_water));
    CHECK(!occludes(d_kit_world));
    CHECK(!occludes(d_plain_ground));
    CHECK(!occludes(d_sky));

    // The snapshot: each row as classed, with its first texture's first name and its rule's file and line.
    const Snapshot snap = read_snapshot();
    REQUIRE(snap.valid);
    REQUIRE_EQ(snap.rows.size(), size_t{d_count});
    for (uint32_t i = 0; i < d_count; ++i) {
        const ClassesRow& row = snap.rows[i];
        CHECK_EQ(row.draw, i);
        CHECK_EQ(row.cls, last->classes[i].cls);
        CHECK_EQ(row.reason, last->classes[i].reason);
        CHECK_EQ(row.flags, last->classes[i].flags);
    }
    CHECK_EQ(snap.rows[d_ruled].name, "tex_water");
    CHECK_EQ(snap.rows[d_ruled].rule, "GAFE01/case.txt:2");
    CHECK_EQ(snap.rows[d_by_slot].name, "tex_plain");
    CHECK_EQ(snap.rows[d_by_slot].rule, "GAFE01/case.txt:3");
    CHECK_EQ(snap.rows[d_second_name].name, "tex_unruled");
    CHECK_EQ(snap.rows[d_second_name].rule, "GAFE01/case.txt:4");
    CHECK_EQ(snap.rows[d_hud_2d].name, "tex_water");
    CHECK_EQ(snap.rows[d_hud_2d].rule, "");
    CHECK_EQ(snap.rows[d_hud_2d].view, view_2d);
    CHECK_EQ(snap.rows[d_world].name, "");
    CHECK_EQ(snap.rows[d_world].rule, "");
    CHECK_EQ(snap.rows[d_ruled].view, main_view);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_UNKNOWN], 0u);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_WORLD], 12u);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_CHARACTER], 3u);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_SKY], 2u);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_WATER], 4u);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_EFFECT], 5u);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_BLOB_SHADOW], 5u);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_HUD], 4u);
    CHECK_EQ(snap.unnamed, 1u); // t_unnamed
    CHECK_EQ(snap.unshaped, 0u);
    CHECK_EQ(snap.rules, 3u);
    CHECK_EQ(snap.bad_lines, 0u);
    CHECK(!snap.loading);

    // The goldens' TSV.
    sonar::String tsv;
    REQUIRE_EQ(classes_tsv(tsv), SL_OK);
    CHECK(tsv.view().substr(0, tsv_header.size()) == tsv_header);
    char line[256];
    std::snprintf(line, sizeof line, "\n%u\t%u\twater\trule\treceives_shadows|reflective\ttex_water\n",
                  static_cast<unsigned>(d_ruled), main_view);
    CHECK(tsv.view().find(line) != std::string_view::npos);
    std::snprintf(line, sizeof line, "\n%u\t%u\tworld\tworld\tstatic|receives_shadows|reflective\t-\n",
                  static_cast<unsigned>(d_world), main_view);
    CHECK(tsv.view().find(line) != std::string_view::npos);
    std::snprintf(line, sizeof line, "\n%u\t%u\tworld\tworld\tstatic|lit|casts_shadows|receives_shadows\t-\n",
                  static_cast<unsigned>(d_lit), main_view);
    CHECK(tsv.view().find(line) != std::string_view::npos);
    std::snprintf(line, sizeof line, "\n%u\t%u\tsky\tfollows_camera\t-\t-\n", static_cast<unsigned>(d_sky), main_view);
    CHECK(tsv.view().find(line) != std::string_view::npos);

    const sl_render_stats s = stats();
    CHECK_EQ(s.classes_rules, 3u);
    CHECK_EQ(s.classes_bad_lines, 0u);
    CHECK_EQ(s.classes_textures_named, uint64_t{4});
    CHECK_EQ(s.classes_frames, uint64_t{10});
    CHECK_EQ(s.classes_unshaped, uint64_t{0});
    CHECK_EQ(s.problems, 0u);
}

// ---- Across ticks ---------------------------------------------------------------------------------------------

TEST_CASE("classes across ticks") {
    Scene scene("classes_ticks");
    classes_want(classes_want_goldens, true);
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_mesh box = make_mesh(cube_desc());
    const sl_mesh other_box = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material alpha = make_material(SL_BLEND_ALPHA);
    const sl_material other_alpha = make_material(SL_BLEND_ALPHA);
    const sl_material add = make_material(SL_BLEND_ADD);
    const sl_material backdrop = make_material(SL_BLEND_OPAQUE, no_depth_write);

    // A transform that moves once: blended, an effect while it moves and for 30 classed frames after, so a tick on
    // which an animation holds its place does not flip it; neither static after. The opaque one casts from its move on,
    // a part of the world its maker could not shade under it.
    for (uint32_t tick = 0; tick <= 32; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const float x = tick == 0 ? 0.0f : 1.0f;
        const sl_xform blended[1] = {r.place(xid(40), x)};
        const sl_xform solid[1] = {r.place(xid(43), x)};
        r.draw_at(0, w, draw_of(box, alpha, blended, 1));
        r.draw_at(1, w, draw_of(box, opaque, solid, 1));
        r.submit();
        if (tick == 0) {
            CHECK_CLASS_AT(tick, r.f, 0, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
            CHECK_CLASS_AT(tick, r.f, 1, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        } else if (tick <= 30) {
            CHECK_CLASS_AT(tick, r.f, 0, SL_DRAW_CLASS_EFFECT, R::moving, 0);
            CHECK_CLASS_AT(tick, r.f, 1, SL_DRAW_CLASS_WORLD, R::world, f_casts | f_receives);
        } else {
            CHECK_CLASS_AT(tick, r.f, 0, SL_DRAW_CLASS_WORLD, R::world, f_receives);
            CHECK_CLASS_AT(tick, r.f, 1, SL_DRAW_CLASS_WORLD, R::world, f_casts | f_receives);
        }
    }

    // Transforms without an id are matched by mesh, range, material and their place among the frame's draws
    // alike, whatever the order of the others: two alike swapped have both moved.
    enum : uint32_t { b_a, b_b, b_c, b_d, b_e };
    struct Step {
        uint32_t which;
        float x;
    };
    const Step steps[4][5] = {
        {{b_a, 0.0f}, {b_b, 5.0f}, {b_c, 10.0f}, {b_d, 15.0f}, {b_e, 20.0f}},
        {{b_c, 10.0f}, {b_d, 15.0f}, {b_e, 20.0f}, {b_a, 0.0f}, {b_b, 5.0f}},
        {{b_a, 1.0f}, {b_b, 5.0f}, {b_c, 10.0f}, {b_d, 15.0f}, {b_e, 20.0f}},
        {{b_b, 5.0f}, {b_a, 1.0f}, {b_c, 10.0f}, {b_d, 15.0f}, {b_e, 20.0f}},
    };
    for (uint32_t tick = 0; tick < 4; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        for (uint32_t k = 0; k < 5; ++k) {
            const Step& step = steps[tick][k];
            const sl_xform xf[1] = {r.place(0, step.x)};
            sl_draw_desc d = draw_of(step.which == b_e ? other_box : box, step.which == b_d ? add : alpha, xf, 1);
            if (step.which == b_c)
                d.range = {0, 18};
            r.draw_at(k, w, d);
        }
        r.submit();
        for (uint32_t k = 0; k < 5; ++k) {
            const bool moved = (tick == 2 && k == 0) || (tick == 3 && k < 2);
            if (moved)
                CHECK_CLASS_AT(tick, r.f, k, SL_DRAW_CLASS_EFFECT, R::moving, 0);
            else
                CHECK_CLASS_AT(tick, r.f, k, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        }
    }

    // Texture matrices: moved by more than 1e-5 in an element since the tick before scrolls; by id, or without one
    // by their draw's key and slot, which a new material changes.
    const float scroll[5] = {0.0f, 0.25f, 0.25f, 0.25f + 4e-6f, 0.5f};
    for (uint32_t tick = 0; tick <= 4; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_xform tw[1] = {r.place(0, scroll[tick], 0.0f, 0.0f, SL_XFORM_LERP)};
        const sl_xform tv[1] = {r.place(xid(41), scroll[tick], 0.0f, 0.0f, SL_XFORM_LERP)};
        const sl_xform tu[1] = {r.place(0, scroll[tick], 0.0f, 0.0f, SL_XFORM_LERP)};
        const sl_xform pw[1] = {r.place(xid(44), 0.0f)};
        const sl_xform pv[1] = {r.place(xid(45), 0.0f)};
        const sl_xform pu[1] = {r.place(xid(46), 0.0f)};
        const sl_material later = tick == 4 ? other_alpha : alpha;
        sl_draw_desc d = draw_of(flat, alpha, pw, 1);
        d.texture_xforms = tw;
        d.texture_xform_count = 1;
        r.draw_at(0, w, d);
        d = draw_of(flat, later, pv, 1);
        d.texture_xforms = tv;
        d.texture_xform_count = 1;
        r.draw_at(1, w, d);
        d = draw_of(flat, later, pu, 1);
        d.texture_xforms = tu;
        d.texture_xform_count = 1;
        r.draw_at(2, w, d);
        r.submit();
        for (uint32_t k = 0; k < 3; ++k) {
            const bool scrolled = tick == 1 || (tick == 4 && k < 2);
            if (scrolled) {
                CHECK_CLASS_AT(tick, r.f, k, SL_DRAW_CLASS_WATER, R::scrolling, f_receives | f_reflective | f_static);
                // Water reflects sharp, at all of water's Fresnel share.
                CHECK_EQ(r.f->classes[k].strength, 1.0f);
                CHECK_EQ(r.f->classes[k].f0, sonar::render::reflect_f0);
            } else {
                CHECK_CLASS_AT(tick, r.f, k, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
                CHECK_EQ(r.f->classes[k].strength, 0.0f);
            }
        }
    }

    // A sky: no depth write, moving with its camera, its place from it held for 8 ticks in which both moved. A tick
    // the camera stands does not count nor restart the count; a cut restarts it. One that writes depth, or stands
    // still while the camera walks away, is never sky; the one that writes depth, held before the camera, casts
    // nothing, at the cut too.
    for (uint32_t tick = 0; tick < 20; ++tick) {
        const float camera = static_cast<float>(tick <= 4 ? 2 * tick : tick == 5 ? 8 : 2 * (tick - 1));
        Recorder r;
        const sl_view w = r.view(world_view(camera));
        if (tick == 11)
            REQUIRE_EQ(sl_view_snap(r.f, w), SL_OK);
        const sl_xform sky[1] = {r.place(xid(30), camera, 0.0f, -10.0f)};
        const sl_xform follower[1] = {r.place(xid(31), camera, 0.0f, -10.0f)};
        const sl_xform standing[1] = {r.place(xid(32), 0.0f, 0.0f, -10.0f)};
        r.draw_at(0, w, draw_of(box, backdrop, sky, 1));
        r.draw_at(1, w, draw_of(box, opaque, follower, 1));
        r.draw_at(2, w, draw_of(box, backdrop, standing, 1));
        r.submit();
        const uint32_t first = tick == 0 ? f_static : 0;
        if (tick == 9 || tick == 10 || tick == 19)
            CHECK_CLASS_AT(tick, r.f, 0, SL_DRAW_CLASS_SKY, R::follows_camera, 0);
        else
            CHECK_CLASS_AT(tick, r.f, 0, SL_DRAW_CLASS_WORLD, R::world, f_receives | first);
        CHECK_CLASS_AT(tick, r.f, 1, SL_DRAW_CLASS_WORLD, R::world, f_receives | first);
        CHECK_CLASS_AT(tick, r.f, 2, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
    }
}

TEST_CASE("a still draw far from a walking camera is never sky") {
    // The town's grass tufts and paths: still, blended, writing no depth, ~650 units off, drifting under 1 % a tick
    // from a camera that walks 2 units a tick. A sky that far off, moving with the camera, is one from its 8th tick.
    Scene scene("classes_far");
    classes_want(classes_want_goldens, true);
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_mesh upright = make_mesh(square_desc(upright_square_vertices));
    const sl_mesh box = make_mesh(cube_desc());
    const sl_material ground = make_material(SL_BLEND_ALPHA, no_depth_write);
    const sl_material backdrop = make_material(SL_BLEND_OPAQUE, no_depth_write);
    for (uint32_t tick = 0; tick <= 16; ++tick) {
        const float camera = 2.0f * static_cast<float>(tick);
        Recorder r;
        const sl_view w = r.view(world_view(camera));
        const sl_xform tuft[1] = {r.place(xid(50), 0.0f, 0.0f, -650.0f)};
        const sl_xform path[1] = {r.place(xid(51), 0.0f, 0.0f, -650.0f)};
        const sl_xform sky[1] = {r.place(xid(52), camera, 0.0f, -650.0f)};
        r.draw_at(0, w, draw_of(upright, ground, tuft, 1));
        r.draw_at(1, w, draw_of(flat, ground, path, 1));
        r.draw_at(2, w, draw_of(box, backdrop, sky, 1));
        r.submit();
        CHECK_CLASS_AT(tick, r.f, 0, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        CHECK_CLASS_AT(tick, r.f, 1, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        if (tick >= 8)
            CHECK_CLASS_AT(tick, r.f, 2, SL_DRAW_CLASS_SKY, R::follows_camera, 0);
        else
            CHECK_CLASS_AT(tick, r.f, 2, SL_DRAW_CLASS_WORLD, R::world, f_receives | (tick == 0 ? f_static : 0));
    }
}

// ---- Shapes ---------------------------------------------------------------------------------------------------

TEST_CASE("a mesh made before classes were wanted is classed by its shape, as one made after") {
    Scene scene("classes_unshaped");
    const sl_mesh early = make_mesh(square_desc(flat_square_vertices)); // its data kept all the same
    classes_want(classes_want_goldens, true);
    const sl_mesh late = make_mesh(square_desc(flat_square_vertices));
    const sl_material decal = make_material(SL_BLEND_ALPHA, no_depth_write, -0.01f);
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_mesh_desc own_desc = square_desc(flat_square_vertices);
    for (uint32_t frame = 0; frame < 2; ++frame) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_view hud = r.view(world_view(0.0f, SL_VIEW_2D));
        r.draw_at(0, w, draw_of(early, decal));
        r.draw_at(1, w, draw_of(late, decal));
        sl_draw_desc d = draw_of(early, opaque);
        d.cls = SL_DRAW_CLASS_WATER;
        r.draw_at(2, w, d);
        d.mesh = late;
        r.draw_at(3, w, d);
        r.draw_at(4, hud, draw_of(early, opaque));                  // HUD reads no shape
        const sl_mesh own = sl_frame_mesh(r.f, xid(61), &own_desc); // a frame mesh's is the frame's
        REQUIRE(own.id != 0);
        const sl_xform xf[1] = {r.place(xid(60), 0.0f)};
        r.draw_at(5, w, draw_of(own, decal, xf, 1));
        r.submit();
        CHECK_CLASS_AT(frame, r.f, 0, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_CLASS_AT(frame, r.f, 1, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_CLASS_AT(frame, r.f, 2, SL_DRAW_CLASS_WATER, R::kit, f_receives | f_reflective | f_static);
        CHECK_CLASS_AT(frame, r.f, 3, SL_DRAW_CLASS_WATER, R::kit, f_receives | f_reflective | f_static);
        CHECK_CLASS_AT(frame, r.f, 4, SL_DRAW_CLASS_HUD, R::view_2d, f_static);
        CHECK_CLASS_AT(frame, r.f, 5, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_EQ(stats().classes_unshaped, uint64_t{0});
    }
    const Snapshot snap = read_snapshot();
    REQUIRE(snap.valid);
    CHECK_EQ(snap.unshaped, 0u);
}

// ---- Rule files -----------------------------------------------------------------------------------------------

TEST_CASE("the rule files parse") {
    Scene scene("classes_rule_files");

    // One file's lines: comments, blanks, spaces and tabs, flags in either order, and each bad line skipped.
    {
        RuleSet set;
        REQUIRE(set.parse("GAFE01/a.txt", "# a comment line\n"
                                          "\n"
                                          "   \t\n"
                                          "tex_a world\n"
                                          "tex_b\tcharacter\t+lit   -static  # a comment after\n"
                                          "  tex_c sky +reflective -reflective\r\n"
                                          "tex_d water -casts_shadows +casts_shadows\n"
                                          "tex_e lava\n"
                                          "tex_f unknown\n"
                                          "tex_g effect +glow\n"
                                          "tex_h effect lit\n"
                                          "tex_i effect +order_independent\n"
                                          "tex_j\n"
                                          "tex_a hud\n"
                                          "tex_k blob_shadow +static +lit +casts_shadows +receives_shadows "
                                          "+reflective"));
        REQUIRE(set.parse("GAFE01/b.txt", "tex_b effect\n"));
        REQUIRE(set.finish());
        REQUIRE_EQ(set.rules.size(), size_t{7});
        CHECK_EQ(set.names.size(), size_t{5});
        CHECK_EQ(set.bad_lines, 6u);
        REQUIRE_EQ(set.files.size(), size_t{2});
        CHECK(set.file(0) == "GAFE01/a.txt");
        CHECK(set.file(1) == "GAFE01/b.txt");
        struct Want {
            const char* name;
            uint32_t index;
            uint32_t cls;
            uint32_t file;
            uint32_t line;
            uint32_t add;
            uint32_t remove;
        };
        const Want wants[] = {
            {"tex_a", 0, SL_DRAW_CLASS_WORLD, 0, 4, 0, 0},
            {"tex_b", 1, SL_DRAW_CLASS_CHARACTER, 0, 5, f_lit, f_static},
            {"tex_c", 2, SL_DRAW_CLASS_SKY, 0, 6, 0, f_reflective},
            {"tex_d", 3, SL_DRAW_CLASS_WATER, 0, 7, f_casts, 0},
            {"tex_a", 4, SL_DRAW_CLASS_HUD, 0, 14, 0, 0},
            {"tex_k", 5, SL_DRAW_CLASS_BLOB_SHADOW, 0, 15, f_static | f_lit | f_casts | f_receives | f_reflective, 0},
            {"tex_b", 6, SL_DRAW_CLASS_EFFECT, 1, 1, 0, 0},
        };
        for (const Want& want : wants) {
            const ClassRule& rule = set.rules[want.index];
            CHECK_EQ(set.chars.data() + rule.name, want.name);
            CHECK_EQ(uint32_t{rule.cls}, want.cls);
            CHECK_EQ(rule.file, want.file);
            CHECK_EQ(rule.line, want.line);
            CHECK_EQ(rule.add, want.add);
            CHECK_EQ(rule.remove, want.remove);
        }
        // A name ruled twice keeps its first rule.
        CHECK_EQ(set.find("tex_a"), 0u);
        CHECK_EQ(set.find("tex_b"), 1u);
        CHECK_EQ(set.find("tex_c"), 2u);
        CHECK_EQ(set.find("tex_d"), 3u);
        CHECK_EQ(set.find("tex_k"), 5u);
        const char* const skipped[] = {"tex_e", "tex_f", "tex_g", "tex_h", "tex_i", "tex_j", "tex_z"};
        for (const char* name : skipped)
            CHECK_EQ(set.find(name), UINT32_MAX);
        const char* const logged[] = {
            "scene classes: GAFE01/a.txt:8 is skipped: its class is not world, character, sky, water, effect, "
            "blob_shadow or hud",
            "scene classes: GAFE01/a.txt:9 is skipped: its class is not",
            "scene classes: GAFE01/a.txt:10 is skipped: a flag is not +/- static, lit, casts_shadows, "
            "receives_shadows, reflective or gives_light",
            "scene classes: GAFE01/a.txt:11 is skipped: a flag is not",
            "scene classes: GAFE01/a.txt:12 is skipped: a flag is not",
            "scene classes: GAFE01/a.txt:13 is skipped: it names no class",
            "scene classes: GAFE01/a.txt:14 names tex_a, ruled already at GAFE01/a.txt:4, whose rule is kept",
            "scene classes: GAFE01/b.txt:1 names tex_b, ruled already at GAFE01/a.txt:5, whose rule is kept",
        };
        for (const char* text : logged)
            CHECK(scene.lines.has(text));
        CHECK_EQ(scene.lines.count(), sizeof logged / sizeof logged[0]);
    }

    // A game's files: its ID's folder, else its first three characters'; every .txt in any case at any depth, in
    // the byte order of their paths.
    scene.rules("GAFE01/Upper.txt", "tex_upper world\ntex_both water\n");
    scene.rules("GAFE01/Z.TXT", "tex_z world\n");
    scene.rules("GAFE01/lower.txt", "tex_lower world\ntex_both sky\ntex_bad lava\n");
    scene.rules("GAFE01/sub/c.txt", "tex_c1 world\n");
    scene.rules("GAFE01/notes.md", "tex_md world\n");
    scene.rules("GAF/x.txt", "tex_gaf world\n");
    {
        scene.lines.clear();
        RuleSet set;
        REQUIRE(load_rules("user:classes", "GAFE01", set, nullptr, 0));
        REQUIRE_EQ(set.files.size(), size_t{4});
        CHECK(set.file(0) == "GAFE01/Upper.txt");
        CHECK(set.file(1) == "GAFE01/Z.TXT");
        CHECK(set.file(2) == "GAFE01/lower.txt");
        CHECK(set.file(3) == "GAFE01/sub/c.txt");
        CHECK_EQ(set.names.size(), size_t{5});
        CHECK_EQ(set.bad_lines, 1u);
        const uint32_t both = set.find("tex_both");
        REQUIRE(both != UINT32_MAX);
        CHECK_EQ(uint32_t{set.rules[both].cls}, uint32_t{SL_DRAW_CLASS_WATER});
        CHECK(set.find("tex_c1") != UINT32_MAX);
        CHECK_EQ(set.find("tex_md"), UINT32_MAX);
        CHECK_EQ(set.find("tex_gaf"), UINT32_MAX);
        CHECK(scene.lines.has("scene classes: 5 rules from 4 files in user:classes/GAFE01, 1 bad line skipped"));
        CHECK(scene.lines.has("scene classes: GAFE01/lower.txt:2 names tex_both, ruled already at GAFE01/Upper.txt:2, "
                              "whose rule is kept"));
        CHECK(scene.lines.has("scene classes: GAFE01/lower.txt:3 is skipped"));
    }
    {
        scene.lines.clear();
        RuleSet set;
        REQUIRE(load_rules("user:classes", "GAFP01", set, nullptr, 0));
        REQUIRE_EQ(set.files.size(), size_t{1});
        CHECK(set.file(0) == "GAF/x.txt");
        CHECK(set.find("tex_gaf") != UINT32_MAX);
        CHECK(scene.lines.has("scene classes: 1 rule from 1 file in user:classes/GAF, 0 bad lines skipped"));
    }
    {
        scene.lines.clear();
        RuleSet set;
        CHECK(load_rules("user:classes", "GZLE01", set, nullptr, 0));
        CHECK_EQ(set.rules.size(), size_t{0});
        CHECK(scene.lines.has("scene classes: no rule files in user:classes/GZLE01 or user:classes/GZL"));
    }
    {
        scene.lines.clear();
        RuleSet empty_id, no_id;
        CHECK(load_rules("user:classes", "", empty_id, nullptr, 0));
        CHECK(load_rules("user:classes", nullptr, no_id, nullptr, 0));
        CHECK_EQ(empty_id.rules.size() + no_id.rules.size(), size_t{0});
        CHECK(scene.lines.has("scene classes: the game gave no ID, so no rule file is read"));
        CHECK_EQ(scene.lines.count(), size_t{2});
    }
    {
        // A load no longer wanted stops.
        const std::atomic<uint64_t> serial{7};
        RuleSet set;
        CHECK(!load_rules("user:classes", "GAFE01", set, &serial, 6));
    }

    // Through the renderer: a goldens run loads them at its first submit, and again when asked.
    classes_want(classes_want_goldens, true);
    {
        Recorder r;
        r.submit();
    }
    sl_render_stats s = stats();
    CHECK_EQ(s.classes_rules, 5u);
    CHECK_EQ(s.classes_bad_lines, 1u);
    const uint32_t generation = classes_names_generation();
    CHECK(generation != 0);
    scene.lines.clear();
    scene.rules("GAFE01/more.txt", "tex_more world\n");
    classes_reload();
    {
        Recorder r;
        r.submit();
    }
    s = stats();
    CHECK_EQ(s.classes_rules, 6u);
    CHECK_EQ(s.classes_bad_lines, 1u);
    CHECK(classes_names_generation() != generation);
    CHECK(classes_names_generation() != 0);
    CHECK(scene.lines.has("scene classes: 6 rules from 5 files in user:classes/GAFE01, 1 bad line skipped"));
    const Snapshot snap = read_snapshot();
    REQUIRE(snap.valid);
    CHECK_EQ(snap.rules, 6u);
    CHECK_EQ(snap.bad_lines, 1u);
}

// ---- Not wanted -----------------------------------------------------------------------------------------------

TEST_CASE("nothing is done while classes are not wanted") {
    Scene scene("classes_unwanted");
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_material decal = make_material(SL_BLEND_ALPHA, no_depth_write, -0.01f);
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material alpha = make_material(SL_BLEND_ALPHA);
    const sl_texture texture = make_texture();
    const char* const names[] = {"tex_named"};
    const auto base = [&](Recorder& r, sl_view w) {
        r.draw_at(0, w, draw_of(flat, decal));
        r.draw_at(1, w, draw_of(cube, opaque));
    };
    const auto unclassed = [&]() {
        CHECK_EQ(classes_names_generation(), 0u);
        CHECK(!read_snapshot().valid);
        sonar::String tsv;
        CHECK_EQ(classes_tsv(tsv), SL_ERROR_NOT_FOUND);
    };

    // Not wanted: no side table, no generation, names ignored, nothing counted.
    uint64_t hash = 0;
    {
        Recorder r;
        base(r, r.view(world_view(0.0f)));
        r.submit();
        hash = sl_render_frame_hash();
        CHECK(hash != 0);
        CHECK(r.f->classes.empty());
    }
    unclassed();
    set_names(texture, names);
    sl_render_stats s = stats();
    CHECK_EQ(s.classes_textures_named, uint64_t{0});
    CHECK_EQ(s.classes_frames, uint64_t{0});
    CHECK_EQ(s.classes_unshaped, uint64_t{0});

    // The page wants them: classed from the next submit, the frame's hash as it was, the meshes made before by
    // their shapes.
    classes_want(classes_want_page, true);
    {
        Recorder r;
        base(r, r.view(world_view(0.0f)));
        r.submit();
        CHECK_EQ(sl_render_frame_hash(), hash);
        CHECK(r.f->classes.size() >= r.f->draw_count);
        CHECK_CLASS(r.f, 0, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_CLASS(r.f, 1, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
    }
    CHECK(classes_names_generation() != 0);
    {
        const Snapshot snap = read_snapshot();
        REQUIRE(snap.valid);
        CHECK_EQ(snap.rows.size(), size_t{2});
        CHECK_EQ(snap.unshaped, 0u);
        sonar::String tsv;
        REQUIRE_EQ(classes_tsv(tsv), SL_OK);
        CHECK(tsv.view().substr(0, tsv_header.size()) == tsv_header);
    }
    set_names(texture, names);
    s = stats();
    CHECK_EQ(s.classes_frames, uint64_t{1});
    CHECK_EQ(s.classes_unshaped, uint64_t{0});
    CHECK_EQ(s.classes_textures_named, uint64_t{1});

    // Made while wanted, a mesh is classed by its shape as well; a transform's moves are followed.
    const sl_mesh late = make_mesh(square_desc(flat_square_vertices));
    const sl_mesh late_cube = make_mesh(cube_desc());
    const auto more = [&](Recorder& r, sl_view w, float x) {
        r.draw_at(2, w, draw_of(late, decal));
        const sl_xform xf[1] = {r.place(xid(70), x)};
        r.draw_at(3, w, draw_of(late_cube, alpha, xf, 1));
    };
    {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        base(r, w);
        more(r, w, 0.0f);
        r.submit();
        CHECK_CLASS(r.f, 2, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_CLASS(r.f, 3, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
    }
    {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        base(r, w);
        more(r, w, 3.0f);
        r.submit();
        CHECK_CLASS(r.f, 2, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_CLASS(r.f, 3, SL_DRAW_CLASS_EFFECT, R::moving, 0);
    }
    s = stats();
    CHECK_EQ(s.classes_frames, uint64_t{3});
    CHECK_EQ(s.classes_unshaped, uint64_t{0});

    // No longer wanted: at the next submit everything is freed, and the frame is as it was.
    classes_want(classes_want_page, false);
    {
        Recorder r;
        base(r, r.view(world_view(0.0f)));
        r.submit();
        CHECK_EQ(sl_render_frame_hash(), hash);
        CHECK(r.f->classes.empty());
    }
    unclassed();
    set_names(texture, names);
    s = stats();
    CHECK_EQ(s.classes_frames, uint64_t{3});
    CHECK_EQ(s.classes_unshaped, uint64_t{0});
    CHECK_EQ(s.classes_textures_named, uint64_t{1});
    CHECK_EQ(s.classes_rules, 0u);

    // Wanted again: the meshes' shapes known as before, as a mesh keeps its data while it lives, and the moves start
    // again.
    classes_want(classes_want_page, true);
    {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        base(r, w);
        more(r, w, 6.0f);
        r.submit();
        CHECK_CLASS(r.f, 2, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_CLASS(r.f, 3, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
    }
    s = stats();
    CHECK_EQ(s.classes_frames, uint64_t{4});
    CHECK_EQ(s.classes_unshaped, uint64_t{0});
}

// ---- Lights given ---------------------------------------------------------------------------------------------

// One light the frame gives, as wanted.
struct WantLight {
    uint32_t draw;
    float at[3]; // its place by its transform
    float reach;
    float color[3];
};

// A light's color part from the one its draw shows, 0 to 255, as the classes make it: a fixed light's, a map's static
// glow's, 0.6 of it in linear light; a moving one's, its glow's light times its tint as it is (the color it shows over
// white), so the glow in linear light where its texture's glow sets the color over white, and the color as it is where
// no texture does.
constexpr float test_fixed_intensity = 0.52f;
constexpr float test_moving_intensity = 1.00f;
float fixed_part(float shown) { return test_fixed_intensity * std::pow(shown / 255.0f, 2.2f); }
float linear_part(float shown) { return test_moving_intensity * std::pow(shown / 255.0f, 2.2f); }
float tinted_part(float shown) { return test_moving_intensity * (shown / 255.0f); }
// A fixed light's reach from its reach in sides, by its brightest part: that over fixed_intensity, square-rooted, at
// least 0.4.
float fixed_reach(float sides_reach, float peak) {
    return sides_reach * std::clamp(std::sqrt(peak / test_fixed_intensity), 0.4f, 1.0f);
}

void check_lights(const sl_frame* f, const WantLight* want, size_t count, const char* file, int line) {
    char message[512];
    if (f->given_lights.size() != count) {
        std::snprintf(message, sizeof message, "the frame gives %zu lights, wanted %zu", f->given_lights.size(), count);
        sonar::test::fail(file, line, message);
        return;
    }
    // Placed as a present places them, from the frame's transforms.
    std::vector<sl_mat34> worlds(f->xform_count);
    for (uint32_t k = 0; k < f->xform_count; ++k)
        worlds[k] = f->xforms[k].world;
    sl_resolved_frame resolved{};
    resolved.xform_count = f->xform_count;
    resolved.xforms = worlds.data();
    sonar::Vector<sonar::render::PlacedLight> placed;
    REQUIRE(sonar::render::place_lights(resolved, *f, nullptr, nullptr, placed));
    REQUIRE_EQ(placed.size(), count);
    const auto near = [](float a, float b) { return std::fabs(a - b) <= 1e-5f; };
    for (size_t i = 0; i < count; ++i) {
        const sonar::render::FrameLight& l = f->given_lights[i];
        const sonar::render::PlacedLight& p = placed[i];
        const WantLight& w = want[i];
        bool same = l.draw == w.draw && near(p.reach, w.reach) && near(l.reach, w.reach) && p.size == l.size;
        for (int k = 0; k < 3; ++k)
            same = same && near(p.position[k], w.at[k]) && near(p.color[k], w.color[k]) && near(l.color[k], w.color[k]);
        if (same)
            continue;
        std::snprintf(message, sizeof message,
                      "light %zu: draw %u at (%g, %g, %g) reach %g color (%g, %g, %g); wanted draw %u at (%g, %g, %g) "
                      "reach %g color (%g, %g, %g)",
                      i, l.draw, double{p.position[0]}, double{p.position[1]}, double{p.position[2]}, double{p.reach},
                      double{p.color[0]}, double{p.color[1]}, double{p.color[2]}, w.draw, double{w.at[0]},
                      double{w.at[1]}, double{w.at[2]}, double{w.reach}, double{w.color[0]}, double{w.color[1]},
                      double{w.color[2]});
        sonar::test::fail(file, line, message);
    }
}

#define CHECK_LIGHTS(f, want) check_lights((f), (want), sizeof(want) / sizeof((want)[0]), __FILE__, __LINE__)

TEST_CASE("what gives light") {
    // The model's additive effects, the kit's flag and the rules' +gives_light, each light at its box's center by its
    // draw's first transform, its color the rule's or the one its draw shows (the next case) in linear light, its reach
    // the rule's or four times its box's largest side by its transform's scale, for a static draw of the world's, a
    // map's fixture, twenty times by its brightness at 0.6 of its color; the brightest max_given_lights at the camera
    // of the first view of the world kept.
    Scene scene("classes_lights");
    scene.rules("GAFE01/lights.txt", "tex_lamp world +gives_light\n"
                                     "tex_red world +gives_light light=FF0000 reach=3\n"
                                     "tex_bad world +gives_light light=12345 reach=-1 light=GG0000\n"
                                     "tex_hud hud +gives_light\n");
    classes_want(classes_want_goldens | classes_want_lights, true);

    // Made while wanted, so their shapes and means are known.
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material add = make_material(SL_BLEND_ADD, no_depth_write);
    const sl_material add_custom = custom_material(SL_BLEND_FACTOR_SRC_ALPHA, SL_BLEND_FACTOR_ONE, no_depth_write);
    const sl_material alpha = make_material(SL_BLEND_ALPHA, no_depth_write);
    const sl_texture t_white = make_texture(), t_lamp = make_texels(lamp_texels, 2),
                     t_glow = make_texels(lamp_texels, 2), t_red = make_texture(), t_bad = make_texels(lamp_texels, 2),
                     t_hud = make_texture(), t_clear = make_texels(clear_texel, 1);
    {
        Recorder r;
        r.submit();
    }
    CHECK(scene.lines.has("scene classes: 4 rules from 1 file in user:classes/GAFE01, 0 bad lines skipped"));
    const char* const logged[] = {
        "scene classes: GAFE01/lights.txt:3: light=12345 is skipped: a light is six hex digits, RRGGBB",
        "scene classes: GAFE01/lights.txt:3: reach=-1 is skipped: a reach is a number above 0",
        "scene classes: GAFE01/lights.txt:3: light=GG0000 is skipped: a light is six hex digits, RRGGBB",
    };
    for (const char* text : logged)
        CHECK(scene.lines.has(text));
    const char* const lamp_names[] = {"tex_lamp"};
    const char* const red_names[] = {"tex_red"};
    const char* const bad_names[] = {"tex_bad"};
    const char* const hud_names[] = {"tex_hud"};
    set_names(t_lamp, lamp_names);
    set_names(t_red, red_names);
    set_names(t_bad, bad_names);
    set_names(t_hud, hud_names);

    enum : uint32_t { d_bad, d_kit, d_add, d_custom, d_lamp, d_red, d_hud, d_clear, d_bare, d_alpha_effect, d_count };
    const sl_render_stats before = stats();
    {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const auto textured = [](sl_draw_desc d, const sl_texture_binding* t) {
            d.textures = t;
            d.texture_count = 1;
            return d;
        };
        const sl_texture_binding white[1] = {binding(t_white)}, lamp[1] = {binding(t_lamp)},
                                 glow[1] = {binding(t_glow)}, red[1] = {binding(t_red)}, bad[1] = {binding(t_bad)},
                                 hud[1] = {binding(t_hud)}, clear[1] = {binding(t_clear)};
        // A rule's light with no transform, of the bad tokens: its texture's glow, the reach by its box.
        r.draw_at(d_bad, w, textured(draw_of(cube, opaque), bad));
        // The kit's flag.
        const sl_xform kit_xf[1] = {r.place(xid(80), 1.0f)};
        sl_draw_desc kit = textured(draw_of(cube, opaque, kit_xf, 1), white);
        kit.flags = SL_DRAW_GIVES_LIGHT;
        r.draw_at(d_kit, w, kit);
        // The model's additive effects, by SL_BLEND_ADD and by a custom blend that adds its color. A light reads its
        // texture's glow at full alpha: the lamp's texels add (200, 100, 0) and a third of (0, 100, 200), which in
        // linear light by their luminance give (195, 98, 17) encoded again, where their mean (150, 100, 50) by their
        // mean alpha 170 gave (100, 67, 33).
        const sl_xform add_xf[1] = {r.place(xid(81), 2.0f)};
        sl_draw_desc glowing = textured(draw_of(cube, add, add_xf, 1), glow);
        glowing.cls = SL_DRAW_CLASS_EFFECT;
        r.draw_at(d_add, w, glowing);
        const sl_xform custom_xf[1] = {r.place(xid(82), 3.0f)};
        sl_draw_desc custom = textured(draw_of(cube, add_custom, custom_xf, 1), white);
        custom.cls = SL_DRAW_CLASS_EFFECT;
        custom.color = {1.0f, 100.0f / 255.0f, 0.0f, 1.0f}; // orange: an effect's glow near grey gives none (below)
        r.draw_at(d_custom, w, custom);
        // A rule's +gives_light, scaled by 2 from 4 along x: its center (5, 1, 1), its reach 40, a static draw's of the
        // world's.
        const Mat34 scaled =
            Mat34::from_translation(Vec3(4.0f, 0.0f, 0.0f)) * Mat34::from_scale(Vec3(2.0f, 2.0f, 2.0f));
        const sl_xform lamp_xf[1] = {sl_xform_set(r.f, xid(83), &scaled, 0)};
        REQUIRE(lamp_xf[0].id != 0);
        r.draw_at(d_lamp, w, textured(draw_of(cube, opaque, lamp_xf, 1), lamp));
        // A rule's light and reach.
        const sl_xform red_xf[1] = {r.place(xid(84), 6.0f)};
        r.draw_at(d_red, w, textured(draw_of(cube, opaque, red_xf, 1), red));
        // A HUD's draw gives none, its rule's flag kept.
        const sl_xform hud_xf[1] = {r.place(xid(85), 7.0f)};
        r.draw_at(d_hud, w, textured(draw_of(cube, opaque, hud_xf, 1), hud));
        // No color: a texture of no alpha. A draw of no texture shows its own color.
        const sl_xform clear_xf[1] = {r.place(xid(86), 8.0f)};
        sl_draw_desc cleared = textured(draw_of(cube, opaque, clear_xf, 1), clear);
        cleared.flags = SL_DRAW_GIVES_LIGHT;
        r.draw_at(d_clear, w, cleared);
        const sl_xform bare_xf[1] = {r.place(xid(87), 9.0f)};
        sl_draw_desc bare = draw_of(cube, opaque, bare_xf, 1);
        bare.flags = SL_DRAW_GIVES_LIGHT;
        r.draw_at(d_bare, w, bare);
        // An effect that blends by alpha gives none.
        sl_draw_desc blended = textured(draw_of(cube, alpha), white);
        blended.cls = SL_DRAW_CLASS_EFFECT;
        r.draw_at(d_alpha_effect, w, blended);
        r.submit();

        REQUIRE(r.f->classes.size() >= d_count);
        for (uint32_t i = 0; i < d_count; ++i) {
            const bool gives = i != d_alpha_effect;
            if (((r.f->classes[i].flags & SL_DRAW_GIVES_LIGHT) != 0) != gives)
                sonar::test::fail(__FILE__, __LINE__, ("draw " + std::to_string(i) + "'s gives_light").c_str());
        }
        CHECK_EQ(uint32_t{r.f->classes[d_hud].cls}, uint32_t{SL_DRAW_CLASS_HUD});
        // Brightest at the camera first, which stands at 0: each light's brightest part times its coverage, its
        // cube's six sides of area against a fifth of its reach squared, at most 1, over 1 + (d/r)^2. The effects of
        // reach 4 cover theirs whole; the world's static draws, at 0.6 of their colors and reaching twenty times their
        // largest side less by their brightness, cover 6 / 16 of it (white), 6 / 8.87 (the lamp's glow); the red
        // rule's light of reach 3, its cube whole, falls off soonest.
        const float glow_fixed[3] = {fixed_part(195), fixed_part(98), fixed_part(17)};
        const float glow_reach = fixed_reach(20.0f, glow_fixed[0]);
        const WantLight want[] = {
            {d_custom, {3.5f, 0.5f, 0.5f}, 4.0f, {test_moving_intensity, tinted_part(100), 0.0f}},
            {d_add, {2.5f, 0.5f, 0.5f}, 4.0f, {linear_part(195), linear_part(98), linear_part(17)}},
            {d_kit, {1.5f, 0.5f, 0.5f}, 20.0f, {test_fixed_intensity, test_fixed_intensity, test_fixed_intensity}},
            {d_bare, {9.5f, 0.5f, 0.5f}, 20.0f, {test_fixed_intensity, test_fixed_intensity, test_fixed_intensity}},
            {d_bad, {0.5f, 0.5f, 0.5f}, glow_reach, {glow_fixed[0], glow_fixed[1], glow_fixed[2]}},
            {d_lamp,
             {5.0f, 1.0f, 1.0f},
             fixed_reach(40.0f, glow_fixed[0]),
             {glow_fixed[0], glow_fixed[1], glow_fixed[2]}},
            {d_red, {6.5f, 0.5f, 0.5f}, 3.0f, {test_fixed_intensity, 0.0f, 0.0f}},
        };
        CHECK_LIGHTS(r.f, want);
        CHECK_EQ(r.f->given_lights[4].xform, UINT32_MAX);
        REQUIRE(r.f->given_lights[2].xform < r.f->xform_count);
        CHECK_EQ(r.f->xforms[r.f->given_lights[2].xform].id, xid(80));
        for (int k = 0; k < 3; ++k)
            CHECK_EQ(r.f->given_lights[5].center[k], 0.5f);
        // Each an area light, the sphere around its box: half the box's diagonal by its transform's scale
        // (FrameLight::size), a unit cube's half of the square root of 3.
        const float half = std::sqrt(0.75f);
        const float sizes[] = {half, half, half, half, half, 2.0f * half, half};
        for (size_t k = 0; k < 7; ++k)
            CHECK_EQ(r.f->given_lights[k].size, sizes[k]);
    }
    sl_render_stats after = stats();
    CHECK_EQ(after.lights_added - before.lights_added, uint64_t{7});
    CHECK_EQ(after.lights_dropped - before.lights_dropped, uint64_t{0});
    CHECK_EQ(after.lights_unshaped - before.lights_unshaped, uint64_t{1});

    // One more than max_given_lights, each farther than the one before: the farthest is dropped.
    const uint32_t many = sonar::render::max_given_lights + 1;
    {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        // A cut, so the last frame's lights go at once rather than fading out among these (fade_lights).
        REQUIRE_EQ(sl_view_snap(r.f, w), SL_OK);
        const sl_texture_binding white[1] = {binding(t_white)};
        for (uint32_t i = 0; i < many; ++i) {
            const sl_xform xf[1] = {r.place(xid(90, i), static_cast<float>(i + 1))};
            sl_draw_desc d = draw_of(cube, opaque, xf, 1);
            d.textures = white;
            d.texture_count = 1;
            d.flags = SL_DRAW_GIVES_LIGHT;
            r.draw_at(i, w, d);
        }
        r.submit();
        REQUIRE_EQ(r.f->given_lights.size(), size_t{sonar::render::max_given_lights});
        for (uint32_t i = 0; i < sonar::render::max_given_lights; ++i)
            CHECK_EQ(r.f->given_lights[i].draw, i);
    }
    const sl_render_stats last = stats();
    CHECK_EQ(last.lights_added - after.lights_added, uint64_t{sonar::render::max_given_lights});
    CHECK_EQ(last.lights_dropped - after.lights_dropped, uint64_t{1});
    CHECK_EQ(last.lights_unshaped - after.lights_unshaped, uint64_t{0});
}

// An additive material of one combiner stage whose channel lights nothing, its texture times its vertex color, fogged
// by `fog`.
sl_material glow_material(uint8_t fog) {
    sl_combiner_desc c{};
    c.stage_count = 1;
    sl_combiner_stage& s = c.stages[0];
    s.color = {SL_CC_ZERO, SL_CC_TEXC, SL_CC_RASC, SL_CC_ZERO, SL_TEV_ADD, SL_TB_ZERO, SL_CS_SCALE_1, 1, SL_TEVPREV};
    s.alpha = {SL_CA_ZERO, SL_CA_TEXA, SL_CA_RASA, SL_CA_ZERO, SL_TEV_ADD, SL_TB_ZERO, SL_CS_SCALE_1, 1, SL_TEVPREV};
    s.texture = 0;
    s.texcoord = 0;
    s.channel = SL_COLOR0A0;
    for (uint8_t t = 0; t < 4; ++t)
        for (uint8_t ch = 0; ch < 4; ++ch)
            c.swap[t][ch] = ch;
    c.channel_count = 1;
    c.lighting[0].material_source = c.lighting[2].material_source = SL_CHANNEL_FROM_VERTEX;
    c.fog = fog;
    sl_material_desc desc{};
    desc.blend = SL_BLEND_ADD;
    desc.cull = SL_CULL_NONE;
    desc.flags = no_depth_write;
    desc.combiner = &c;
    const sl_material material = sl_material_create(&desc);
    REQUIRE(material.id != 0);
    return material;
}

TEST_CASE("what glows: every additive effect, and a map's fogged glows") {
    // Of effects, a frame mesh's and particles' too, each light colored by its vertex colors' mean as well, as they
    // are, its tint; a particle set's reach by its largest quad where that is larger than its box. Of the world, a
    // static additive draw its material fogs, a fixed light at 0.6 of its color in linear light, reaching twenty times
    // its largest side by its brightness; an unfogged one gives none. A range of glows apart from each other, a map's
    // lamps' halos of one material, gives a light at each.
    Scene scene("classes_glows");
    classes_want(classes_want_goldens | classes_want_lights, true);
    struct Vertex {
        float position[3];
        uint8_t color[4];
    };
    static_assert(sizeof(Vertex) == 16);
    Vertex vertices[8] = {};
    for (uint32_t v = 0; v < 8; ++v) {
        std::memcpy(vertices[v].position, &cube_vertices[v * 3], sizeof vertices[v].position);
        // Orange where opaque; the four of alpha 0, half the cube's 36 elements, take nothing from the hue and halve
        // the strength.
        const bool clear = v >= 4;
        vertices[v].color[0] = clear ? 0 : 200;
        vertices[v].color[1] = clear ? 255 : 100;
        vertices[v].color[2] = clear ? 255 : 0;
        vertices[v].color[3] = clear ? 0 : 255;
    }
    const sl_vertex_attribute colored_attributes[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                                      {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4, 12}};
    sl_mesh_desc colored = cube_desc();
    colored.vertex_stride = sizeof(Vertex);
    colored.attributes = colored_attributes;
    colored.attribute_count = 2;
    colored.vertices = vertices;
    const sl_mesh retained = make_mesh(colored);
    // Two unit quads upright, 10 apart, orange.
    Vertex halo_vertices[8] = {};
    for (uint32_t v = 0; v < 8; ++v) {
        const uint32_t corner = v & 3;
        halo_vertices[v].position[0] = (v >= 4 ? 10.0f : 0.0f) + (corner == 1 || corner == 2 ? 1.0f : 0.0f);
        halo_vertices[v].position[1] = corner >= 2 ? 1.0f : 0.0f;
        halo_vertices[v].color[0] = 200;
        halo_vertices[v].color[1] = 100;
        halo_vertices[v].color[3] = 255;
    }
    const uint16_t halo_indices[12] = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
    sl_mesh_desc halos_desc = colored;
    halos_desc.vertices = halo_vertices;
    halos_desc.vertex_count = 8;
    halos_desc.indices = halo_indices;
    halos_desc.index_count = 12;
    const sl_mesh halos = make_mesh(halos_desc);
    const sl_material add = make_material(SL_BLEND_ADD, no_depth_write);
    const sl_material fogged = glow_material(SL_FOG_EXP);
    const sl_material unfogged = glow_material(SL_FOG_NONE);

    enum : uint32_t { d_frame, d_sparks, d_glow, d_beam, d_halos, d_object, d_count };
    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const sl_mesh own = sl_frame_mesh(r.f, xid(110), &colored);
    REQUIRE(own.id != 0);
    r.draw_at(d_frame, w, draw_of(own, add));
    sl_particle sparks[2] = {};
    for (uint32_t p = 0; p < 2; ++p) {
        sparks[p].id = p + 1;
        sparks[p].position = {10.0f + static_cast<float>(p), 0.0f, 0.0f};
        sparks[p].size = {3.0f, 2.0f};
        sparks[p].color = {0.0f, 1.0f, 0.5f, 0.5f};
    }
    const sl_mesh spark_set = sl_frame_particles(r.f, xid(111), sparks, 2);
    REQUIRE(spark_set.id != 0);
    r.draw_at(d_sparks, w, draw_of(spark_set, add));
    const sl_xform glow_xf[1] = {r.place(xid(112), 20.0f)};
    r.draw_at(d_glow, w, draw_of(retained, fogged, glow_xf, 1));
    const sl_xform beam_xf[1] = {r.place(xid(113), 30.0f)};
    r.draw_at(d_beam, w, draw_of(retained, unfogged, beam_xf, 1));
    const sl_xform halos_xf[1] = {r.place(xid(114), 40.0f)};
    r.draw_at(d_halos, w, draw_of(halos, fogged, halos_xf, 1));
    // An object's glow, a door's panel: the kit's world, unfogged, its mesh its own each tick, so not static.
    const sl_mesh panel = sl_frame_mesh(r.f, xid(115), &colored);
    REQUIRE(panel.id != 0);
    sl_draw_desc object = draw_of(panel, unfogged);
    object.cls = SL_DRAW_CLASS_WORLD;
    r.draw_at(d_object, w, object);
    r.submit();

    REQUIRE(r.f->classes.size() >= d_count);
    CHECK_CLASS(r.f, d_frame, SL_DRAW_CLASS_EFFECT, R::frame_mesh, SL_DRAW_GIVES_LIGHT);
    CHECK_CLASS(r.f, d_sparks, SL_DRAW_CLASS_EFFECT, R::particles, SL_DRAW_GIVES_LIGHT);
    CHECK_CLASS(r.f, d_glow, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | SL_DRAW_GIVES_LIGHT);
    CHECK_CLASS(r.f, d_beam, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives);
    // The particles' color: green and half blue by their alpha, the blend's share of it. The fogged glow's, orange of
    // (100, 50, 0), is dim enough that its reach is the least, 0.4 of twenty sides.
    const float halo_peak = fixed_part(200);
    const WantLight want[] = {
        {d_frame, {0.5f, 0.5f, 0.5f}, 4.0f, {tinted_part(100), tinted_part(50), 0.0f}},
        {d_object, {0.5f, 0.5f, 0.5f}, 4.0f, {tinted_part(100), tinted_part(50), 0.0f}},
        {d_sparks, {10.5f, 0.0f, 0.0f}, 12.0f, {0.0f, tinted_part(128), tinted_part(64)}},
        {d_halos, {40.5f, 0.5f, 0.0f}, fixed_reach(20.0f, halo_peak), {halo_peak, fixed_part(100), 0.0f}},
        {d_glow, {20.5f, 0.5f, 0.5f}, 8.0f, {fixed_part(100), fixed_part(50), 0.0f}},
        {d_halos, {50.5f, 0.5f, 0.0f}, fixed_reach(20.0f, halo_peak), {halo_peak, fixed_part(100), 0.0f}},
    };
    CHECK_CLASS(r.f, d_halos, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | SL_DRAW_GIVES_LIGHT);
    CHECK_CLASS(r.f, d_object, SL_DRAW_CLASS_WORLD, R::kit, f_receives | SL_DRAW_GIVES_LIGHT);
    CHECK_LIGHTS(r.f, want);
    REQUIRE_EQ(r.f->given_lights.size(), size_t{6});
    using sonar::render::LightKind;
    CHECK(r.f->given_lights[0].kind == LightKind::moving);
    CHECK(r.f->given_lights[1].kind == LightKind::moving);
    CHECK(r.f->given_lights[2].kind == LightKind::moving);
    CHECK(r.f->given_lights[3].kind == LightKind::fixed);
}

TEST_CASE("a frame mesh's glows apart, each by its own colors") {
    // A game's per-frame mesh holds an effect's sparks together: each group of its triangles apart from the others
    // gives a light at its box's center, reaching four times its largest side, its color the one it shows by its own
    // vertex colors, as they are. One group lights as the whole mesh does.
    Scene scene("classes_frame_glows");
    classes_want(classes_want_goldens | classes_want_lights, true);
    struct Vertex {
        float position[3];
        uint8_t color[4];
    };
    // Two unit quads upright, 10 apart: an orange one and a blue one of half alpha.
    Vertex vertices[8] = {};
    for (uint32_t v = 0; v < 8; ++v) {
        const uint32_t corner = v & 3;
        const bool blue = v >= 4;
        vertices[v].position[0] = (blue ? 10.0f : 0.0f) + (corner == 1 || corner == 2 ? 1.0f : 0.0f);
        vertices[v].position[1] = corner >= 2 ? 1.0f : 0.0f;
        vertices[v].color[0] = blue ? 0 : 200;
        vertices[v].color[1] = blue ? 0 : 100;
        vertices[v].color[2] = blue ? 255 : 0;
        vertices[v].color[3] = blue ? 128 : 255;
    }
    const uint16_t indices[12] = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
    const sl_vertex_attribute attributes[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                              {SL_VERTEX_COLOR, SL_VERTEX_UNORM8X4, 12}};
    sl_mesh_desc two = cube_desc();
    two.vertex_stride = sizeof(Vertex);
    two.attributes = attributes;
    two.attribute_count = 2;
    two.vertices = vertices;
    two.vertex_count = 8;
    two.indices = indices;
    two.index_count = 12;
    sl_mesh_desc one = two;
    one.vertex_count = 4;
    one.index_count = 6;
    const sl_material add = make_material(SL_BLEND_ADD, no_depth_write);

    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const sl_mesh sparks = sl_frame_mesh(r.f, xid(120), &two);
    REQUIRE(sparks.id != 0);
    r.draw_at(0, w, draw_of(sparks, add));
    const sl_xform far_xf[1] = {r.place(xid(121), 30.0f)};
    const sl_mesh lone = sl_frame_mesh(r.f, xid(122), &one);
    REQUIRE(lone.id != 0);
    r.draw_at(1, w, draw_of(lone, add, far_xf, 1));
    r.submit();
    // The blue quad's color by its alpha, the blend's share of it.
    const WantLight want[] = {
        {0, {0.5f, 0.5f, 0.0f}, 4.0f, {tinted_part(200), tinted_part(100), 0.0f}},
        {0, {10.5f, 0.5f, 0.0f}, 4.0f, {0.0f, 0.0f, tinted_part(128)}},
        {1, {30.5f, 0.5f, 0.0f}, 4.0f, {tinted_part(200), tinted_part(100), 0.0f}},
    };
    CHECK_LIGHTS(r.f, want);
}

TEST_CASE("an effect's glow near grey gives no light") {
    // Spray, mist and rain show the light around them: an effect's light is weighed by how colored its glow shows, 1
    // less its least channel over its greatest, none to 0.1 and all from 0.25, smoothly between. White, and a grey of
    // a little blue, give none; a pale red a part; orange all.
    Scene scene("classes_pale_glows");
    classes_want(classes_want_goldens | classes_want_lights, true);
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_material add = make_material(SL_BLEND_ADD, no_depth_write);
    enum : uint32_t { d_white, d_pale, d_part, d_orange, d_count };
    const sl_vec4 colors[d_count] = {{1.0f, 1.0f, 1.0f, 1.0f},
                                     {230.0f / 255.0f, 240.0f / 255.0f, 1.0f, 1.0f},
                                     {1.0f, 209.0f / 255.0f, 209.0f / 255.0f, 1.0f},
                                     {1.0f, 100.0f / 255.0f, 0.0f, 1.0f}};
    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    for (uint32_t i = 0; i < d_count; ++i) {
        const sl_xform xf[1] = {r.place(xid(125, i), static_cast<float>(i + 1))};
        sl_draw_desc d = draw_of(cube, add, xf, 1);
        d.cls = SL_DRAW_CLASS_EFFECT;
        d.color = colors[i];
        r.draw_at(i, w, d);
    }
    r.submit();
    const float t = (1.0f - 209.0f / 255.0f - 0.1f) / 0.15f, part = t * t * (3.0f - 2.0f * t);
    const WantLight want[] = {
        {d_orange, {4.5f, 0.5f, 0.5f}, 4.0f, {test_moving_intensity, tinted_part(100), 0.0f}},
        {d_part,
         {3.5f, 0.5f, 0.5f},
         4.0f,
         {part * test_moving_intensity, part * tinted_part(209), part * tinted_part(209)}},
    };
    CHECK_LIGHTS(r.f, want);
}

TEST_CASE("a light comes and goes by steps") {
    // The game's culling or its draw distance adds and drops what gives light: a draw's light new to its view comes in
    // from a sixth of its light, a sixth more a frame, and one gone stays at its last place, an eighth less a frame,
    // the last frame's light of its view and kind nearest it within half its reach being the same light. All of a
    // view's come at once on its first frame, after a cut and when lights are turned on. An effect's light comes and
    // goes with its effect, and a kit's light of the scene is the frame's as given.
    Scene scene("classes_light_fades");
    classes_want(classes_want_goldens | classes_want_lights, true);
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material add = make_material(SL_BLEND_ADD, no_depth_write);
    // Static draws of the world's that give light, at x for each of `at` that is 0 or more (a map's fixture, at 0.6 of
    // white, reaching 20), the orange effect's at 80 and the kit's light of the scene at 60, reaching 4, if wanted.
    const auto frame = [&](std::initializer_list<float> at, bool effect, bool scene_light) {
        auto r = std::make_unique<Recorder>();
        const sl_view w = r->view(world_view(0.0f));
        uint32_t n = 0;
        for (const float x : at) {
            if (x < 0.0f)
                continue;
            const sl_xform xf[1] = {r->place(xid(127, static_cast<uint32_t>(x)), x)};
            sl_draw_desc d = draw_of(cube, opaque, xf, 1);
            d.flags = SL_DRAW_GIVES_LIGHT;
            r->draw_at(n++, w, d);
        }
        if (effect) {
            const sl_xform xf[1] = {r->place(xid(126), 80.0f)};
            sl_draw_desc d = draw_of(cube, add, xf, 1);
            d.cls = SL_DRAW_CLASS_EFFECT;
            d.color = {1.0f, 100.0f / 255.0f, 0.0f, 1.0f};
            r->draw_at(n++, w, d);
        }
        if (scene_light) {
            sl_scene_light_desc light{};
            light.struct_size = sizeof light;
            light.position = {60.0f, 0.0f, 0.0f};
            light.radius = 4.0f;
            light.color = {1.0f, 0.5f, 0.25f};
            REQUIRE_EQ(sl_frame_scene_light(r->f, w, &light), SL_OK);
        }
        r->submit();
        return r;
    };
    const uint32_t none = UINT32_MAX;
    const float fi = test_fixed_intensity;
    const float in = fi / 6.0f, out = fi * (1.0f - 1.0f / 8.0f);
    {
        // The view's first frame: at once.
        const auto r = frame({1.0f}, false, false);
        const WantLight want[] = {{0, {1.5f, 0.5f, 0.5f}, 20.0f, {fi, fi, fi}}};
        CHECK_LIGHTS(r->f, want);
    }
    {
        // The first again; a second, new, from a sixth; the kit's and the effect's at once.
        const auto r = frame({1.0f, 40.0f}, true, true);
        const WantLight want[] = {{0, {1.5f, 0.5f, 0.5f}, 20.0f, {fi, fi, fi}},
                                  {1, {40.5f, 0.5f, 0.5f}, 20.0f, {in, in, in}},
                                  {none, {60.0f, 0.0f, 0.0f}, 4.0f, {1.0f, 0.5f, 0.25f}},
                                  {2, {80.5f, 0.5f, 0.5f}, 4.0f, {test_moving_intensity, tinted_part(100), 0.0f}}};
        CHECK_LIGHTS(r->f, want);
    }
    {
        // The first gone, an eighth less at its last place; the second a sixth more; the kit's and the effect's gone.
        const auto r = frame({-1.0f, 40.0f}, false, false);
        const WantLight want[] = {{none, {1.5f, 0.5f, 0.5f}, 20.0f, {out, out, out}},
                                  {0, {40.5f, 0.5f, 0.5f}, 20.0f, {2.0f * in, 2.0f * in, 2.0f * in}}};
        CHECK_LIGHTS(r->f, want);
    }
    {
        // Lights turned off for a frame and on again: all at once, the new one too, as a run started with them.
        classes_want(classes_want_lights, false);
        (void)frame({40.0f}, false, false);
        classes_want(classes_want_lights, true);
        const auto r = frame({20.0f, 40.0f}, false, false);
        const WantLight want[] = {{0, {20.5f, 0.5f, 0.5f}, 20.0f, {fi, fi, fi}},
                                  {1, {40.5f, 0.5f, 0.5f}, 20.0f, {fi, fi, fi}}};
        CHECK_LIGHTS(r->f, want);
    }
    {
        // A cut: the gone light is dropped and the second is whole at once.
        auto r = std::make_unique<Recorder>();
        const sl_view w = r->view(world_view(0.0f));
        REQUIRE_EQ(sl_view_snap(r->f, w), SL_OK);
        const sl_xform xf[1] = {r->place(xid(127, 40), 40.0f)};
        sl_draw_desc d = draw_of(cube, opaque, xf, 1);
        d.flags = SL_DRAW_GIVES_LIGHT;
        r->draw_at(0, w, d);
        r->submit();
        const WantLight want[] = {{0, {40.5f, 0.5f, 0.5f}, 20.0f, {fi, fi, fi}}};
        CHECK_LIGHTS(r->f, want);
    }
}

TEST_CASE("the lights of views of one lens") {
    // A game may draw its world in a view by the scene's camera and its effects in another of the same target,
    // projection and viewport whose camera does not move, their vertices in eye space. A light is its draw's view's:
    // the nearest are those nearest the eye of each one's view, and each view of its lens takes it at its place in the
    // eye, a view of another lens at its place in the world by its own camera.
    using sonar::render::LightsWriter;
    using sonar::render::PlacedLight;
    using sonar::render::same_lens;
    Scene scene("classes_lens");
    classes_want(classes_want_goldens | classes_want_lights, true);
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_material add = make_material(SL_BLEND_ADD, no_depth_write);

    // The world's camera at x 100; an effect 5 before the eye, and a glow of the world 50 from the camera, which is
    // 95 from the world's origin where the effect's place, read in the world, would be.
    const sl_view_desc world = world_view(100.0f), eye = world_view(0.0f);
    {
        Recorder r;
        const sl_view w = r.view(world);
        const sl_view e = r.view(eye);
        const sl_xform glow_xf[1] = {r.place(xid(130), 150.0f)};
        sl_draw_desc glow = draw_of(cube, add, glow_xf, 1);
        glow.cls = SL_DRAW_CLASS_EFFECT;
        glow.color = {1.0f, 0.5f, 0.0f, 1.0f};
        r.draw_at(0, w, glow);
        const sl_xform spark_xf[1] = {r.place(xid(131), 0.0f, 0.0f, -5.0f)};
        sl_draw_desc spark = draw_of(cube, add, spark_xf, 1);
        spark.cls = SL_DRAW_CLASS_EFFECT;
        spark.color = glow.color;
        r.draw_at(1, e, spark);
        r.submit();
        REQUIRE_EQ(r.f->given_lights.size(), size_t{2});
        CHECK_EQ(r.f->given_lights[0].draw, 1u);
        CHECK_EQ(r.f->given_lights[0].view, 1u);
        CHECK_EQ(r.f->given_lights[1].draw, 0u);
        CHECK_EQ(r.f->given_lights[1].view, 0u);
    }

    sl_view_desc other = world;
    other.viewport = {0, 0, 320, 240, 0, 1};
    CHECK(same_lens(world, eye));
    CHECK(!same_lens(world, other));
    CHECK(!same_lens(world, world_view(0.0f, SL_VIEW_2D)));
    // The effect's light at (3, 0, -10) in the eye view's world, the eye; the world's at (103, 0, -20) in its.
    const sl_view_desc views[3] = {world, eye, other};
    PlacedLight lights[2] = {};
    lights[0] = PlacedLight{{3.0f, 0.0f, -10.0f}, 2.0f, {255.0f, 0.0f, 0.0f}, 0.0f, 1};
    lights[1] = PlacedLight{{103.0f, 0.0f, -20.0f}, 2.0f, {0.0f, 255.0f, 0.0f}, 0.0f, 0};
    LightsWriter writer;
    REQUIRE(writer.write(lights, 2, views, 3, true));
    const sonar::Vector<uint32_t>& words = writer.words();
    const auto place = [&](uint32_t v, uint32_t i) {
        const uint32_t header = words[v];
        const uint32_t first = words[size_t{header + sonar::render::light_header_rows - 1} * 4];
        float at[3];
        std::memcpy(at, &words[first + size_t{i} * 8], sizeof at);
        return Vec3(at[0], at[1], at[2]);
    };
    const auto check_place = [&](uint32_t v, uint32_t i, Vec3 want) {
        const Vec3 at = place(v, i);
        if (at.x == want.x && at.y == want.y && at.z == want.z)
            return;
        char message[160];
        std::snprintf(message, sizeof message, "view %u light %u at (%g, %g, %g), wanted (%g, %g, %g)", v, i,
                      double{at.x}, double{at.y}, double{at.z}, double{want.x}, double{want.y}, double{want.z});
        sonar::test::fail(__FILE__, __LINE__, message);
    };
    for (uint32_t v = 0; v < 2; ++v) {
        check_place(v, 0, Vec3(3.0f, 0.0f, -10.0f));
        check_place(v, 1, Vec3(3.0f, 0.0f, -20.0f));
    }
    check_place(2, 0, Vec3(-97.0f, 0.0f, -10.0f));
    check_place(2, 1, Vec3(3.0f, 0.0f, -20.0f));
}

TEST_CASE("an actor's light lights its owner's draws alone") {
    // A kit's light of the scene with SL_SCENE_LIGHT_OWNER_ONLY takes the innermost owner open around it: the first
    // owners such lights name take a tag each from 1, and each draw the tag of the innermost tagged owner it was
    // recorded in, in any of the owner's begins, before the light or after it, the owners nested in it with no light
    // of their own included.
    Scene scene("classes_owner_lights");
    classes_want(classes_want_goldens | classes_want_lights, true);
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    sl_scene_light_desc light{};
    light.radius = 20.0f;
    light.color = {0.5f, 0.5f, 0.5f};
    const auto give = [&](float red, uint32_t flags) {
        light.color.x = red;
        light.flags = flags;
        REQUIRE_EQ(sl_frame_scene_light(r.f, w, &light), SL_OK);
    };
    const auto draw = [&](uint32_t index, uint32_t n) {
        const sl_xform xf[1] = {r.place(xid(140, n), static_cast<float>(n))};
        r.draw_at(index, w, draw_of(cube, opaque, xf, 1));
    };
    draw(0, 0); // the floor
    sl_owner_begin_keyed(r.f, 100);
    draw(1, 1);
    sl_owner_begin(r.f, 200); // a part of 100's with no light of its own
    draw(2, 2);
    sl_owner_end(r.f);
    sl_owner_end(r.f);
    sl_owner_begin_keyed(r.f, 300);
    draw(3, 3);
    give(0.1f, SL_SCENE_LIGHT_OWNER_ONLY); // 300's: tag 1
    sl_owner_end(r.f);
    sl_owner_begin_keyed(r.f, 100);        // again, as a game's walk for shadows
    give(0.2f, SL_SCENE_LIGHT_OWNER_ONLY); // 100's: tag 2
    sl_owner_begin_keyed(r.f, 400);
    give(0.3f, SL_SCENE_LIGHT_OWNER_ONLY); // 400's: tag 3, its draws its own
    draw(4, 4);
    sl_owner_end(r.f);
    draw(5, 5);
    sl_owner_end(r.f);
    give(0.4f, 0); // a light of all
    draw(6, 6);
    r.submit();

    CHECK_EQ(r.f->light_owner_count, 3u);
    REQUIRE_EQ(r.f->draw_light_owners.size(), size_t{7});
    const uint8_t want_tags[7] = {0, 2, 2, 1, 3, 2, 0};
    for (uint32_t i = 0; i < 7; ++i)
        if (r.f->draw_light_owners[i] != want_tags[i])
            sonar::test::fail(__FILE__, __LINE__, ("draw " + std::to_string(i) + "'s tag").c_str());
    // Each light's tag, by its red.
    REQUIRE_EQ(r.f->given_lights.size(), size_t{4});
    for (const sonar::render::FrameLight& l : r.f->given_lights) {
        const uint32_t want = l.color[0] == 0.1f ? 1u : l.color[0] == 0.2f ? 2u : l.color[0] == 0.3f ? 3u : 0u;
        CHECK_EQ(l.owner, want);
    }
}

TEST_CASE("a frame with no actor's light tags no draws") {
    Scene scene("classes_owner_lights_none");
    classes_want(classes_want_goldens | classes_want_lights, true);
    const sl_mesh cube = make_mesh(cube_desc());
    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    sl_owner_begin_keyed(r.f, 100);
    const sl_xform xf[1] = {r.place(xid(141), 0.0f)};
    r.draw_at(0, w, draw_of(cube, make_material(SL_BLEND_OPAQUE), xf, 1));
    sl_scene_light_desc light{};
    light.radius = 20.0f;
    light.color = {0.5f, 0.5f, 0.5f};
    REQUIRE_EQ(sl_frame_scene_light(r.f, w, &light), SL_OK);
    sl_owner_end(r.f);
    r.submit();
    CHECK_EQ(r.f->light_owner_count, 0u);
    CHECK(r.f->draw_light_owners.empty());
    REQUIRE_EQ(r.f->given_lights.size(), size_t{1});
    CHECK_EQ(r.f->given_lights[0].owner, 0u);
}

TEST_CASE("each owner tag's header bins the lights of all draws and its owner's") {
    // Tag 0's header, which the draws of no tagged owner read, bins the lights of all draws alone; tag t's those and
    // the lights of its owner, at the light rows of tag 0's. Each view's slot is at tag * views + view.
    using sonar::render::light_cell_first_bits;
    using sonar::render::light_header_rows;
    using sonar::render::LightsWriter;
    using sonar::render::PlacedLight;
    const sl_view_desc views[2] = {world_view(0.0f), world_view(0.0f, SL_VIEW_2D)};
    PlacedLight lights[3] = {};
    lights[0] = PlacedLight{{0.0f, 0.0f, -10.0f}, 2.0f, {1.0f, 0.0f, 0.0f}, 0.0f, 0, 1.0f, 0};
    lights[1] = PlacedLight{{0.0f, 0.0f, -10.0f}, 2.0f, {0.0f, 1.0f, 0.0f}, 0.0f, 0, 1.0f, 2};
    lights[2] = PlacedLight{{0.0f, 0.0f, -10.0f}, 2.0f, {0.0f, 0.0f, 1.0f}, 0.0f, 0, 1.0f, 3}; // past the tags
    LightsWriter writer;
    REQUIRE(writer.write(lights, 3, views, 2, true, 2));
    const sonar::Vector<uint32_t>& words = writer.words();
    // The lights a slot's header bins, as a mask by index, and its light rows' word.
    const auto binned = [&](uint32_t slot, uint32_t* light_words) {
        const uint32_t* offsets = &words[size_t{words[slot] + light_header_rows - 1} * 4];
        *light_words = offsets[0];
        const uint32_t cell = words[offsets[1]];
        const uint32_t first = cell & ((1u << light_cell_first_bits) - 1), count = cell >> light_cell_first_bits;
        uint32_t mask = 0;
        for (uint32_t k = first; k < first + count; ++k)
            mask |= 1u << (words[offsets[2] + k / 4] >> (8 * (k & 3)) & 0xFFu);
        return mask;
    };
    uint32_t rows[3] = {};
    CHECK_EQ(binned(0, &rows[0]), 0x1u);
    CHECK_EQ(binned(2, &rows[1]), 0x1u);
    CHECK_EQ(binned(4, &rows[2]), 0x3u);
    CHECK_EQ(rows[1], rows[0]);
    CHECK_EQ(rows[2], rows[0]);
    // The 2D view's slots, at each tag, have the empty header.
    for (uint32_t t = 0; t < 3; ++t)
        CHECK_EQ(words[t * 2 + 1], words[1]);
    CHECK_EQ(binned(1, &rows[0]), 0u);
    // Each of the world view's headers names in its row 3 the view's ray stops, then 0: the least a ray toward each
    // light stops short of it, in eye space, its size or the length given, the larger, at world_view's scale of 1; -1
    // for lights 1 and 2, which light their owners alone.
    const auto stops = [](const sonar::Vector<uint32_t>& w, uint32_t slot, float* out) {
        const uint32_t* row = &w[size_t{w[slot] + 3} * 4];
        CHECK_EQ(row[3], 0u);
        std::memcpy(out, &w[row[2]], 3 * sizeof *out);
    };
    const auto check_stops = [&](const LightsWriter& w, float first) {
        for (uint32_t t = 0; t < 3; ++t) {
            float stop[3] = {};
            stops(w.words(), t * 2, stop);
            CHECK_EQ(stop[0], first);
            CHECK_EQ(stop[1], -1.0f);
            CHECK_EQ(stop[2], -1.0f);
        }
    };
    check_stops(writer, 0.0f);
    LightsWriter stopping;
    REQUIRE(stopping.write(lights, 3, views, 2, true, 2, 5.0f));
    check_stops(stopping, 5.0f);
    lights[0].size = 3.0f; // within the least
    REQUIRE(stopping.write(lights, 3, views, 2, true, 2, 5.0f));
    check_stops(stopping, 5.0f);
    lights[0].size = 7.0f; // a glow wider than it
    REQUIRE(stopping.write(lights, 3, views, 2, true, 2, 5.0f));
    check_stops(stopping, 7.0f);
    // An empty buffer has a slot for each view at each tag too.
    std::vector<uint32_t> empty(sonar::render::empty_lights_words(2, 2));
    sonar::render::write_empty_lights(empty.data(), 2, 2);
    for (uint32_t slot = 1; slot < 6; ++slot)
        CHECK_EQ(empty[slot], empty[0]);
}

TEST_CASE("each view's header names the world's up in its eye space, with no lights too") {
    // Row 4 of a view's header is +Y in its eye space at unit length, then 0, which the map's relief reads in its
    // baked light; a view that bins lights has its header while none are given, of one cell with none. A 2D view has
    // the empty header, of no up.
    using sonar::render::light_cell_first_bits;
    using sonar::render::light_header_rows;
    using sonar::render::LightsWriter;
    using sonar::render::PlacedLight;
    sl_view_desc turned = world_view(0.0f);
    // A camera rolled a quarter turn about its forward axis, at twice the world's scale: up is the eye's +x.
    turned.camera.view = Mat34(0.0f, 2.0f, 0.0f, 0.0f, -2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f);
    const sl_view_desc views[3] = {world_view(5.0f), turned, world_view(0.0f, SL_VIEW_2D)};
    const auto up = [](const sonar::Vector<uint32_t>& words, uint32_t slot) {
        float row[4] = {};
        std::memcpy(row, &words[size_t{words[slot] + 4} * 4], sizeof row);
        return std::array<float, 4>{row[0], row[1], row[2], row[3]};
    };
    PlacedLight light{{0.0f, 0.0f, -10.0f}, 2.0f, {1.0f, 0.0f, 0.0f}, 0.0f, 0, 1.0f, 0};
    for (uint32_t given = 0; given < 2; ++given) {
        LightsWriter writer;
        REQUIRE(writer.write(&light, given, views, 3, false));
        const sonar::Vector<uint32_t>& words = writer.words();
        CHECK(words[0] != words[2]);
        CHECK(words[1] != words[2]);
        CHECK((up(words, 0) == std::array<float, 4>{0.0f, 1.0f, 0.0f, 0.0f}));
        CHECK((up(words, 1) == std::array<float, 4>{1.0f, 0.0f, 0.0f, 0.0f}));
        CHECK((up(words, 2) == std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f}));
        // Its cells: the grid's with a light, one with none without.
        const uint32_t* offsets = &words[size_t{words[0] + light_header_rows - 1} * 4];
        const uint32_t dims = offsets[3];
        if (given == 0) {
            CHECK_EQ(dims, 1u | 1u << 8 | 1u << 16);
            CHECK_EQ(words[offsets[1]] >> light_cell_first_bits, 0u);
        } else {
            CHECK(dims != (1u | 1u << 8 | 1u << 16));
        }
    }
}

TEST_CASE("lights near each other are one") {
    // A glow drawn in layers, a fixture's halos, an effect's sparks: lights of one view, kind and owner within half the
    // smaller reach of the first kept before them are one, at their places' mean by power (their brightest part times
    // their coverage), their colors times their coverages over the coverages' sum or 1, reaching as far as the farthest
    // reaching of them, as wide as the sphere about their place that holds each of theirs; others are kept as they
    // are. Each kept in the order of its lights' places along a slant, here along x, then the rest of what they are:
    // the actor's light, at the glow's place and darker, first; another view's before a fixed light, both at 0.5.
    using sonar::render::merge_lights;
    using sonar::render::PlacedLight;
    sonar::Vector<PlacedLight> lights;
    const auto add = [&](float x, float reach, float r, float g, float b, float kind, uint32_t view,
                         float coverage = 1.0f, float size = 0.0f) {
        REQUIRE(lights.push_back(PlacedLight{{x, 0.0f, 0.0f}, reach, {r, g, b}, kind, view, coverage, 0, size}));
    };
    add(0.0f, 4.0f, 0.8f, 0.4f, 0.0f, 0.0f, 0, 1.0f, 1.0f);   // a glow
    add(1.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0);               // a layer of it, black: no power
    add(1.5f, 8.0f, 0.4f, 0.0f, 0.0f, 0.0f, 0, 1.0f, 2.0f);   // another, within half the glow's reach
    add(0.5f, 4.0f, 0.2f, 0.2f, 0.2f, 0.0f, 1);               // another view's
    add(0.5f, 4.0f, 0.2f, 0.2f, 0.2f, 1.0f, 0, 1.0f, 0.75f);  // a fixed light
    add(3.0f, 4.0f, 0.2f, 0.2f, 0.2f, 0.0f, 0);               // past half of the smaller reach from the mean
    add(20.0f, 4.0f, 0.8f, 0.0f, 0.0f, 0.0f, 0, 0.25f, 0.5f); // two sparks, of a quarter and half of a light's coverage
    add(21.0f, 4.0f, 0.0f, 0.8f, 0.0f, 0.0f, 0, 0.5f, 0.5f);
    // An actor's light at the glow's place, which lights its owner's draws alone: kept apart.
    REQUIRE(lights.push_back(PlacedLight{{0.0f, 0.0f, 0.0f}, 4.0f, {0.1f, 0.1f, 0.1f}, 0.0f, 0, 1.0f, 1}));
    merge_lights(lights);
    REQUIRE_EQ(lights.size(), size_t{6});
    CHECK_EQ(lights[0].owner, 1u);
    CHECK_EQ(lights[0].color[0], 0.1f);
    // The mean by power: (0 * 0.8 + 1.5 * 0.4) / 1.2; the colors' sum over the three lights' coverages.
    CHECK(std::fabs(lights[1].position[0] - 0.5f) < 1e-6f);
    CHECK(std::fabs(lights[1].color[0] - 0.4f) < 1e-6f);
    CHECK(std::fabs(lights[1].color[1] - 0.4f / 3.0f) < 1e-6f);
    CHECK_EQ(lights[1].color[2], 0.0f);
    CHECK_EQ(lights[1].reach, 8.0f);
    CHECK_EQ(lights[1].coverage, 1.0f);
    // As wide as its farthest edge from its place: the third light's, 1 from it and 2 wide.
    CHECK(std::fabs(lights[1].size - 3.0f) < 1e-6f);
    CHECK_EQ(lights[2].size, 0.0f);
    CHECK_EQ(lights[3].size, 0.75f);
    CHECK_EQ(lights[1].view, 0u);
    CHECK_EQ(lights[2].view, 1u);
    CHECK_EQ(lights[3].kind, 1.0f);
    CHECK_EQ(lights[4].position[0], 3.0f);
    CHECK_EQ(lights[4].reach, 4.0f);
    // The sparks light by their coverages, under 1 together: (0.8 * 0.25, 0.8 * 0.5), at (20 * 0.2 + 21 * 0.4) / 0.6.
    CHECK(std::fabs(lights[5].position[0] - 62.0f / 3.0f) < 1e-5f);
    CHECK(std::fabs(lights[5].color[0] - 0.2f) < 1e-6f);
    CHECK(std::fabs(lights[5].color[1] - 0.4f) < 1e-6f);
    CHECK_EQ(lights[5].reach, 4.0f);
    CHECK(std::fabs(lights[5].size - (62.0f / 3.0f - 20.0f + 0.5f)) < 1e-5f);
}

TEST_CASE("lights merge the same in any order") {
    // The classes give lights by how bright each is at the camera, which a step or a turn reorders. Three in a row,
    // each within half its reach of the next but the ends not: the middle one joined whichever end came first, and the
    // light it gave jumped from one end to the other between two presents, flickering on what it lit (the Hunter's
    // Guild's counter in Phantasy Star Online). Merged in the order of their places, it joins the first end, there,
    // whatever their order; with them, an effect's sparks and another view's light, all merged alike in each order.
    using sonar::render::merge_lights;
    using sonar::render::PlacedLight;
    const PlacedLight given[] = {
        {{0.0f, 2.0f, 5.0f}, 4.0f, {0.6f, 0.5f, 0.2f}, 1.0f, 0, 1.0f, 0, 0.5f},
        {{1.8f, 2.0f, 5.0f}, 4.0f, {0.6f, 0.5f, 0.2f}, 1.0f, 0, 1.0f, 0, 0.5f},
        {{3.6f, 2.0f, 5.0f}, 4.0f, {0.6f, 0.5f, 0.2f}, 1.0f, 0, 1.0f, 0, 0.5f},
        {{20.0f, 0.0f, 0.0f}, 4.0f, {0.8f, 0.0f, 0.0f}, 0.0f, 0, 0.25f, 0, 0.5f},
        {{21.0f, 0.0f, 0.0f}, 4.0f, {0.0f, 0.8f, 0.0f}, 0.0f, 0, 0.5f, 0, 0.5f},
        {{1.8f, 2.0f, 5.0f}, 4.0f, {0.6f, 0.5f, 0.2f}, 1.0f, 1, 1.0f, 0, 0.5f},
    };
    constexpr size_t n = std::size(given);
    size_t order[n];
    for (size_t i = 0; i < n; ++i)
        order[i] = i;
    sonar::Vector<PlacedLight> first;
    int orders = 0;
    do {
        sonar::Vector<PlacedLight> lights;
        for (size_t i : order)
            REQUIRE(lights.push_back(given[i]));
        merge_lights(lights);
        if (orders++ == 0) {
            first = std::move(lights);
            continue;
        }
        REQUIRE_EQ(lights.size(), first.size());
        for (size_t k = 0; k < lights.size(); ++k)
            CHECK(std::memcmp(&lights[k], &first[k], sizeof(PlacedLight)) == 0);
    } while (std::next_permutation(order, order + n));
    CHECK_EQ(orders, 720);
    // The row's first two at their mean, the third apart; the sparks one; the other view's light its own.
    REQUIRE_EQ(first.size(), size_t{4});
    CHECK(std::fabs(first[0].position[0] - 0.9f) < 1e-6f);
    CHECK(std::fabs(first[0].color[0] - 0.6f) < 1e-6f);
    CHECK(std::fabs(first[0].size - 1.4f) < 1e-6f);
    CHECK_EQ(first[1].view, 1u);
    CHECK_EQ(first[2].position[0], 3.6f);
    CHECK(std::fabs(first[3].position[0] - 62.0f / 3.0f) < 1e-5f);
}

TEST_CASE("lights a level lines up merge the same at any rounding") {
    // Three in a column, each within half its reach of the next but the ends not, as a level lines up a fixture's
    // lights: one x but for a rounding, which a present's blend of a fixed light's transforms changes. Ordered by x
    // first, the rounding would choose the end the middle one joins, from one present to the next; along the slant,
    // the lowest comes first at any rounding, and the middle joins it.
    using sonar::render::merge_lights;
    using sonar::render::PlacedLight;
    const float at = 228.0f, below = std::nextafter(at, 0.0f), above = std::nextafter(at, 512.0f);
    const float xs[][3] = {{at, at, at}, {at, at, below}, {above, at, at}, {above, below, at}, {at, above, below}};
    for (const auto& x : xs) {
        sonar::Vector<PlacedLight> lights;
        for (int k = 0; k < 3; ++k)
            REQUIRE(lights.push_back(
                PlacedLight{{x[k], 1.6f * static_cast<float>(k), 291.0f}, 4.0f, {0.5f, 0.5f, 0.5f}, 1.0f, 0}));
        merge_lights(lights);
        REQUIRE_EQ(lights.size(), size_t{2});
        CHECK(std::fabs(lights[0].position[1] - 0.8f) < 1e-5f);
        CHECK(std::fabs(lights[1].position[1] - 3.2f) < 1e-5f);
    }
}

TEST_CASE("split-screen duplicate world lights deduplicate without starving distinct rooms") {
    using sonar::render::dedup_split_view_lights;
    using sonar::render::PlacedLight;
    sl_view_desc views[4]{};
    const float coords[4][2] = {{0.0f, 0.0f}, {320.0f, 0.0f}, {0.0f, 240.0f}, {320.0f, 240.0f}};
    for (int i = 0; i < 4; ++i) {
        views[i] = world_view(static_cast<float>(i) * 10.0f);
        views[i].viewport = {coords[i][0], coords[i][1], 320.0f, 240.0f, 0.0f, 1.0f};
    }
    sonar::Vector<PlacedLight> lights;
    // Same world lamp seen by all 4 split-screen players + unique lamp seen only by P4 in another room.
    for (uint32_t v = 0; v < 4; ++v)
        REQUIRE(lights.push_back(PlacedLight{{10.0f, 2.0f, 5.0f}, 8.0f, {0.6f, 0.4f, 0.2f}, 1.0f, v, 1.0f, 0, 0.5f}));
    REQUIRE(lights.push_back(PlacedLight{{90.0f, 2.0f, 5.0f}, 8.0f, {0.1f, 0.5f, 0.9f}, 1.0f, 3, 1.0f, 0, 0.5f}));
    dedup_split_view_lights(lights, views, 4);
    REQUIRE_EQ(lights.size(), size_t{2});
    CHECK_EQ(lights[0].position[0], 10.0f);
    CHECK(std::fabs(lights[0].color[0] - 0.6f) < 1e-6f);
    CHECK_EQ(lights[1].position[0], 90.0f);
    CHECK_EQ(lights[1].view, 3u);
}

TEST_CASE("the color a draw shows") {
    // A light no rule colors takes the color its draw shows, its combiner run once at its textures' means, scaled as
    // its blend scales the source. A house's window in Animal Crossing glows while the house's light is on: its color
    // REG1's, its alpha its texture's times REG0's, which is 0 while it is off.
    using sonar::render::light_color_set;
    using sonar::render::Material;
    using sonar::render::shown_light;
    using sonar::render::TextureMean;
    Material window;
    window.blend = SL_BLEND_ALPHA;
    window.has_combiner = true;
    sl_combiner_desc& c = window.combiner;
    c.stage_count = 1;
    for (int t = 0; t < 4; ++t)
        for (int k = 0; k < 4; ++k)
            c.swap[t][k] = static_cast<uint8_t>(k);
    sl_combiner_stage& s = c.stages[0];
    s.color = {SL_CC_ZERO, SL_CC_ZERO, SL_CC_ZERO, SL_CC_C1, SL_TEV_ADD, SL_TB_ZERO, SL_CS_SCALE_1, 1, SL_TEVPREV};
    s.alpha = {SL_CA_ZERO, SL_CA_TEXA, SL_CA_A0, SL_CA_ZERO, SL_TEV_ADD, SL_TB_ZERO, SL_CS_SCALE_1, 1, SL_TEVPREV};
    s.texture = 0;
    s.channel = SL_COLOR_ZERO;
    sl_combiner_params p{};
    p.registers[SL_TEVREG1][0] = 255;
    p.registers[SL_TEVREG1][1] = 255;
    p.registers[SL_TEVREG1][2] = 150;
    sl_draw_desc d{};
    d.combiner_params = &p;
    TextureMean mean;
    mean.alpha = 102;
    CHECK_EQ(shown_light(window, d, &mean, 1), 0u); // its light off
    // On: 255 and 150 times 102/255 times 120/255.
    p.registers[SL_TEVREG0][3] = 120;
    CHECK_EQ(shown_light(window, d, &mean, 1), light_color_set | 0x30301Cu);
    // A texture the draw does not bind reads 255; one with no mean gives none.
    CHECK_EQ(shown_light(window, d, nullptr, 0), light_color_set | 0x787847u);
    mean.known = false;
    CHECK_EQ(shown_light(window, d, &mean, 1), 0u);

    // A tree's bulb, opaque: its texture's color times REG1's.
    Material bulb = window;
    bulb.blend = SL_BLEND_OPAQUE;
    bulb.combiner.stages[0].color = {SL_CC_ZERO, SL_CC_TEXC,    SL_CC_C1, SL_CC_ZERO, SL_TEV_ADD,
                                     SL_TB_ZERO, SL_CS_SCALE_1, 1,        SL_TEVPREV};
    bulb.combiner.stages[0].alpha = {SL_CA_ZERO, SL_CA_ZERO,    SL_CA_ZERO, SL_CA_TEXA, SL_TEV_ADD,
                                     SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    p.registers[SL_TEVREG1][0] = 100;
    p.registers[SL_TEVREG1][2] = 255;
    TextureMean lamp;
    lamp.rgb[0] = 200, lamp.rgb[1] = 100, lamp.rgb[2] = 0;
    CHECK_EQ(shown_light(bulb, d, &lamp, 1), light_color_set | 0x4E6400u);
    // A custom equation that subtracts gives none.
    bulb.blend = SL_BLEND_CUSTOM;
    bulb.blend_equation = {SL_BLEND_FACTOR_ONE, SL_BLEND_FACTOR_ONE, SL_BLEND_OP_SUBTRACT, 0, 0, 0};
    CHECK_EQ(shown_light(bulb, d, &lamp, 1), 0u);

    // Without a combiner, the draw's color times texture 0's means, and times the rasterized color where given.
    Material plain;
    d.color = {0.5f, 1.0f, 0.0f, 1.0f};
    CHECK_EQ(shown_light(plain, d, &lamp, 1), light_color_set | 0x646400u);
    const float ras[4] = {0.5f, 1.0f, 1.0f, 1.0f};
    CHECK_EQ(shown_light(plain, d, &lamp, 1, ras), light_color_set | 0x326400u);

    // A saber's blade in Phantasy Star Online, added: a white glow times its rasterized color, which its one lighting
    // channel, unlit, takes from the draw's material color, green, not from the mesh.
    Material blade = bulb;
    blade.blend = SL_BLEND_ADD;
    sl_combiner_desc& bc = blade.combiner;
    bc.stages[0].color = {SL_CC_ZERO, SL_CC_TEXC,    SL_CC_RASC, SL_CC_ZERO, SL_TEV_ADD,
                          SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    bc.stages[0].alpha = {SL_CA_ZERO, SL_CA_TEXA,    SL_CA_RASA, SL_CA_ZERO, SL_TEV_ADD,
                          SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    bc.stages[0].channel = SL_COLOR0A0;
    bc.channel_count = 1;
    bc.lighting[0] = {0, SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER, 0, SL_DIFFUSE_CLAMP, SL_ATTENUATION_NONE};
    bc.lighting[2] = bc.lighting[0];
    const uint8_t green[4] = {64, 255, 32, 255};
    std::memcpy(p.material[0], green, sizeof green);
    TextureMean glow;
    CHECK_EQ(shown_light(blade, d, &glow, 1, ras), light_color_set | 0x40FF20u);
    // From the mesh's colors where its source is the vertex's; lit, as fully lit, its material color.
    bc.lighting[0].material_source = bc.lighting[2].material_source = SL_CHANNEL_FROM_VERTEX;
    CHECK_EQ(shown_light(blade, d, &glow, 1, ras), light_color_set | 0x80FFFFu);
    bc.lighting[0] = bc.lighting[2] = {1, SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER,
                                       1, SL_DIFFUSE_CLAMP,         SL_ATTENUATION_NONE};
    CHECK_EQ(shown_light(blade, d, &glow, 1, ras), light_color_set | 0x40FF20u);
    // Through the stage's swap table: blue's source for red.
    bc.swap[1][0] = 2;
    bc.stages[0].ras_swap = 1;
    CHECK_EQ(shown_light(blade, d, &glow, 1, ras), light_color_set | 0x20FF20u);
    bc.stages[0].ras_swap = 0;
    // Color 1 past the channel count is zero; without channels, the mesh's colors as they are.
    bc.stages[0].channel = SL_COLOR1A1;
    CHECK_EQ(shown_light(blade, d, &glow, 1, ras), 0u);
    bc.channel_count = 0;
    CHECK_EQ(shown_light(blade, d, &glow, 1, ras), light_color_set | 0x80FFFFu);
}
TEST_CASE("nothing is done while lighting is off") {
    // While the sink adds no lights, no frame keeps lights; while it does, the frame's hash is as it was. A texture's
    // means are taken as it is made, whatever is wanted, so one made before lights were wanted gives one too.
    Scene scene("classes_lights_off");
    const sl_mesh unshaped_cube = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_texture t_off = make_texture();
    const auto frame = [&](sl_mesh cube, const sl_texture* textures, uint32_t count) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        std::vector<sl_texture_binding> bindings(count);
        for (uint32_t i = 0; i < count; ++i) {
            bindings[i] = binding(textures[i]);
            const sl_xform xf[1] = {r.place(xid(100, i), static_cast<float>(i + 1))};
            sl_draw_desc d = draw_of(cube, opaque, xf, 1);
            d.textures = &bindings[i];
            d.texture_count = 1;
            d.flags = SL_DRAW_GIVES_LIGHT;
            r.draw_at(i, w, d);
        }
        r.submit();
        return r.f;
    };

    // Not wanted: no lights kept, nothing counted.
    const sl_render_stats before = stats();
    const sl_frame* f = frame(unshaped_cube, &t_off, 1);
    const uint64_t hash = sl_render_frame_hash();
    CHECK(hash != 0);
    CHECK(f->given_lights.empty());
    CHECK_EQ(f->given_lights.capacity(), size_t{0});

    // Classes wanted for the page, lights not: still none kept, the frame's hash as it was.
    classes_want(classes_want_page, true);
    f = frame(unshaped_cube, &t_off, 1);
    CHECK_EQ(sl_render_frame_hash(), hash);
    CHECK_EQ(f->given_lights.capacity(), size_t{0});
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_texture t_page = make_texture();
    sl_render_stats s = stats();
    CHECK_EQ(s.lights_added, before.lights_added);
    CHECK_EQ(s.lights_unshaped, before.lights_unshaped);

    // Lights wanted: the textures made before have their means as the one made now has, so each draw gives one.
    classes_want(classes_want_lights, true);
    const sl_texture t_on = make_texture();
    const sl_texture textures[3] = {t_off, t_page, t_on};
    f = frame(cube, textures, 3);
    const uint64_t lit_hash = sl_render_frame_hash();
    REQUIRE_EQ(f->given_lights.size(), size_t{3});
    for (uint32_t i = 0; i < 3; ++i)
        CHECK_EQ(f->given_lights[i].draw, i);
    s = stats();
    CHECK_EQ(s.lights_added - before.lights_added, uint64_t{3});
    CHECK_EQ(s.lights_unshaped - before.lights_unshaped, uint64_t{0});

    // No longer wanted: at the next submit the lights are freed, the frame's hash as it was with them.
    classes_want(classes_want_lights, false);
    f = frame(cube, textures, 3);
    CHECK_EQ(sl_render_frame_hash(), lit_hash);
    CHECK_EQ(f->given_lights.capacity(), size_t{0});
    classes_want(classes_want_page, false);
    f = frame(cube, textures, 3);
    CHECK_EQ(sl_render_frame_hash(), lit_hash);
    CHECK_EQ(stats().lights_added - before.lights_added, uint64_t{3});
}

TEST_CASE("the blob shadows hidden") {
    // While the GPU sink draws shadows, the classes are wanted and a blob shadow's draw is hidden, but for one whose
    // shown color is bright, a luminance above one half: a glow the model takes for a shadow. A texture made before
    // shadows were turned on has its means as one made after: a white one is kept. The user's mask is not changed, and
    // the frame's hash is the same; with shadows off, nothing is hidden.
    using sonar::render::shown_luminance;
    CHECK_EQ(shown_luminance(0), 0.0f);
    CHECK_EQ(shown_luminance(sonar::render::light_color_set | 0xFFFFFFu), 1.0f);
    CHECK(std::fabs(shown_luminance(sonar::render::light_color_set | 0x00FF00u) - 0.7152f) < 1e-6f);

    Scene scene("classes_blob_shadows");
    const sl_mesh box = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material decal = make_material(SL_BLEND_ALPHA, no_depth_write, -0.01f);
    const sl_texture t_before = make_texture(); // white, made before shadows: measured all the same
    CHECK(!classes_wanted());
    classes_want(classes_want_shadows, true);
    CHECK(classes_wanted());
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const uint8_t dark_texels[8] = {0, 0, 0, 255, 40, 40, 40, 128}; // a shadow's: (13, 13, 13), shown at 77% alpha
    const uint8_t glow_texels[4] = {255, 255, 150, 255};            // a window's glow at night
    const sl_texture t_dark = make_texels(dark_texels, 2), t_glow = make_texels(glow_texels, 1);
    const auto record = [&]() {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_texture_binding dark[1] = {binding(t_dark)}, glow[1] = {binding(t_glow)},
                                 before[1] = {binding(t_before)};
        const auto textured = [](sl_draw_desc d, const sl_texture_binding* t) {
            d.textures = t;
            d.texture_count = 1;
            return d;
        };
        r.draw_at(0, w, draw_of(box, opaque));
        r.draw_at(1, w, textured(draw_of(flat, decal), dark)); // the model's decal
        r.draw_at(2, w, textured(draw_of(flat, decal), glow));
        r.draw_at(3, w, textured(draw_of(flat, decal), before));
        sl_draw_desc kit = textured(draw_of(box, opaque), dark); // the kit's class
        kit.cls = SL_DRAW_CLASS_BLOB_SHADOW;
        r.draw_at(4, w, kit);
        r.submit();
        return r.f;
    };
    const auto classed = [&](const sl_frame* f) {
        CHECK_CLASS(f, 1, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_CLASS(f, 2, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
        CHECK_CLASS(f, 3, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
    };

    // Shadows on: the dark one and the kit's are hidden, the glow and the white one made before kept.
    const sl_render_stats before = stats();
    const sl_frame* f = record();
    CHECK_OK(f, 1, 0, 1, 1, 0);
    classed(f);
    CHECK_EQ(f->classes[4].cls, uint8_t{SL_DRAW_CLASS_BLOB_SHADOW});
    CHECK_EQ(classes_hidden(), 0u);
    CHECK_EQ(stats().blob_shadows_hidden - before.blob_shadows_hidden, uint64_t{2});
    const uint64_t hash = sl_render_frame_hash();
    CHECK(hash != 0);

    // With the user's mask hiding the HUD, the same; the mask as it was.
    sl_render_set_hidden_classes(1u << SL_DRAW_CLASS_HUD);
    f = record();
    CHECK_OK(f, 1, 0, 1, 1, 0);
    CHECK_EQ(classes_hidden(), 1u << SL_DRAW_CLASS_HUD);
    sl_render_set_hidden_classes(0);

    // Off, with classes still wanted for the page: none hidden, nothing counted, the frame's hash the same.
    classes_want(classes_want_page, true);
    classes_want(classes_want_shadows, false);
    const uint64_t counted = stats().blob_shadows_hidden;
    f = record();
    CHECK_OK(f, 1, 1, 1, 1, 1);
    classed(f);
    CHECK_EQ(sl_render_frame_hash(), hash);
    // Not wanted at all: the same.
    classes_want(classes_want_page, false);
    CHECK(!classes_wanted());
    f = record();
    CHECK_OK(f, 1, 1, 1, 1, 1);
    CHECK_EQ(sl_render_frame_hash(), hash);
    CHECK_EQ(stats().blob_shadows_hidden, counted);
}

TEST_CASE("the game's shadow map and the casting characters") {
    // A view marked SL_VIEW_SHADOW_MAP: each of its draws is a blob shadow by shadow_map, whatever its shape, and keeps
    // only the kit's order; while shadows are on they are hidden, so the scene has one set of shadows, and the
    // characters of the world's view that cast are the frame's casters, an owner's draws merged into the sphere around
    // their box. With shadows off the game's shadow map draws, and the frame has no casters.
    Scene scene("classes_shadow_map");
    classes_want(classes_want_shadows, true); // before the mesh, so its data is kept for its shape
    const sl_mesh box = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const auto record = [&]() {
        Recorder r;
        const sl_view map = r.view(world_view(0.0f, SL_VIEW_SHADOW_MAP));
        const sl_view w = r.view(world_view(0.0f));
        sl_xform xf[2];
        // The game's casters in its shadow map: one a character's own, one marked order independent.
        xf[0] = r.place(xid(10, 0), 0.0f);
        xf[1] = r.place(xid(10, 1), 0.0f, 1.0f);
        r.draw_at(0, map, draw_of(box, opaque, xf, 2));
        sl_draw_desc d = draw_of(box, opaque);
        d.flags = SL_DRAW_ORDER_INDEPENDENT | SL_DRAW_LIT;
        r.draw_at(1, map, d);
        // The scene: owner 10 in two draws, the second 2 along x, so its box is (0, 0, 0) to (3, 1, 1); owner 11 at 5.
        r.draw_at(2, w, draw_of(box, opaque, xf, 2));
        xf[0] = r.place(xid(10, 2), 2.0f);
        r.draw_at(3, w, draw_of(box, opaque, xf, 1));
        xf[0] = r.place(xid(11, 0), 5.0f);
        xf[1] = r.place(xid(11, 1), 5.0f, 1.0f);
        r.draw_at(4, w, draw_of(box, opaque, xf, 2));
        r.draw_at(5, w, draw_of(box, opaque)); // the world: casts nothing
        r.submit();
        return r.f;
    };
    const auto classed = [&](const sl_frame* f) {
        CHECK_CLASS(f, 0, SL_DRAW_CLASS_BLOB_SHADOW, R::shadow_map, 0);
        CHECK_CLASS(f, 1, SL_DRAW_CLASS_BLOB_SHADOW, R::shadow_map, f_order);
        CHECK_CLASS(f, 2, SL_DRAW_CLASS_CHARACTER, R::skinned, f_casts | f_receives | f_static);
        CHECK_CLASS(f, 3, SL_DRAW_CLASS_CHARACTER, R::skinned, f_casts | f_receives | f_static);
        CHECK_CLASS(f, 4, SL_DRAW_CLASS_CHARACTER, R::skinned, f_casts | f_receives | f_static);
        CHECK_CLASS(f, 5, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
    };

    // Shadows on: the shadow map's draws hidden and counted; two casters, by owner.
    const sl_render_stats before = stats();
    const sl_frame* f = record();
    classed(f);
    CHECK_OK(f, 0, 0, 1, 1, 1, 1);
    CHECK_EQ(stats().blob_shadows_hidden - before.blob_shadows_hidden, uint64_t{2});
    REQUIRE_EQ(f->shadow_casters.size(), size_t{2});
    const sonar::render::FrameCaster& ten = f->shadow_casters[0];
    CHECK_EQ(ten.center[0], 1.5f);
    CHECK_EQ(ten.center[1], 0.5f);
    CHECK_EQ(ten.center[2], 0.5f);
    CHECK(std::fabs(ten.radius - 0.5f * std::sqrt(11.0f)) < 1e-6f);
    const sonar::render::FrameCaster& eleven = f->shadow_casters[1];
    CHECK_EQ(eleven.center[0], 5.5f);
    CHECK(std::fabs(eleven.radius - 0.5f * std::sqrt(3.0f)) < 1e-6f);
    CHECK(ten.owner != 0);
    CHECK(eleven.owner != 0);
    CHECK(ten.owner != eleven.owner);

    // Off, with classes still wanted for the page: the shadow map draws as the game drew it, and nothing is cast.
    classes_want(classes_want_page, true);
    classes_want(classes_want_shadows, false);
    const uint64_t counted = stats().blob_shadows_hidden;
    f = record();
    classed(f);
    CHECK_OK(f, 1, 1, 1, 1, 1, 1);
    CHECK_EQ(f->shadow_casters.capacity(), size_t{0});
    CHECK_EQ(stats().blob_shadows_hidden, counted);
    classes_want(classes_want_page, false);
}

TEST_CASE("an owner's dark effect on the ground is its character's blob shadow") {
    // While shadows are drawn, an effect or a part of the world laid on the ground (blended, flat, level, no depth
    // write) in a blend that does not add and a dark color is a blob shadow by owned_ground, hidden and counted, where
    // the innermost owner it was recorded in draws a character in any of its runs, as a game that draws an object's
    // shadow and later its model apart does. Not one whose owner draws none (a mark left on the ground), one in no
    // owner, one inside an owner of its own that draws none, one that shows a bright color or adds, nor one a rule
    // file classes. With shadows off each is the effect its kit says, drawn.
    Scene scene("classes_owned_ground");
    scene.rules("GAFE01/case.txt", "tex_ruled effect\n");
    classes_want(classes_want_goldens | classes_want_shadows, true); // before the meshes, so their data is kept
    {
        Recorder r;
        r.submit();
    }
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_mesh box = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material ground = make_material(SL_BLEND_ALPHA, no_depth_write);
    const sl_material adds = make_material(SL_BLEND_ADD, no_depth_write);
    const uint8_t dark_texels[8] = {0, 0, 0, 255, 40, 40, 40, 128};
    const uint8_t glow_texels[4] = {255, 255, 150, 255};
    const sl_texture t_dark = make_texels(dark_texels, 2), t_glow = make_texels(glow_texels, 1),
                     t_ruled = make_texels(dark_texels, 2);
    const char* const ruled_names[] = {"tex_ruled"};
    set_names(t_ruled, ruled_names);
    enum : uint32_t {
        d_shade,     // owner 100's, before its character
        d_character, // owner 100's
        d_glow,      // owner 100's, bright
        d_adds,      // owner 100's, adding
        d_ruled,     // owner 100's, by a rule
        d_world,     // owner 100's, classed world by its kit
        d_mark,      // owner 200's, which draws no character
        d_loose,     // in no owner
        d_apart,     // owner 300's, whose character is drawn in a later run
        d_inner,     // owner 401's, inside 400, which draws none
        d_outer,     // owner 400's character
        d_later,     // owner 300's character
        d_count
    };
    const auto record = [&]() {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_texture_binding dark[1] = {binding(t_dark)}, glow[1] = {binding(t_glow)},
                                 ruled[1] = {binding(t_ruled)};
        const auto effect = [&](sl_material material, const sl_texture_binding* t,
                                uint32_t cls = SL_DRAW_CLASS_EFFECT) {
            sl_draw_desc d = draw_of(flat, material);
            d.textures = t;
            d.texture_count = 1;
            d.cls = static_cast<sl_draw_class>(cls);
            return d;
        };
        const auto character = [&](uint32_t owner) {
            static sl_xform xf[2];
            xf[0] = r.place(xid(owner, 0), 0.0f);
            xf[1] = r.place(xid(owner, 1), 0.0f, 1.0f);
            return draw_of(box, opaque, xf, 2);
        };
        sl_owner_begin_keyed(r.f, 100);
        r.draw_at(d_shade, w, effect(ground, dark));
        r.draw_at(d_character, w, character(10));
        r.draw_at(d_glow, w, effect(ground, glow));
        r.draw_at(d_adds, w, effect(adds, dark));
        r.draw_at(d_ruled, w, effect(ground, ruled));
        r.draw_at(d_world, w, effect(ground, dark, SL_DRAW_CLASS_WORLD));
        sl_owner_end(r.f);
        sl_owner_begin_keyed(r.f, 200);
        r.draw_at(d_mark, w, effect(ground, dark));
        sl_owner_end(r.f);
        r.draw_at(d_loose, w, effect(ground, dark));
        sl_owner_begin_keyed(r.f, 300);
        r.draw_at(d_apart, w, effect(ground, dark));
        sl_owner_end(r.f);
        sl_owner_begin_keyed(r.f, 400);
        sl_owner_begin_keyed(r.f, 401);
        r.draw_at(d_inner, w, effect(ground, dark));
        sl_owner_end(r.f);
        r.draw_at(d_outer, w, character(11));
        sl_owner_end(r.f);
        sl_owner_begin_keyed(r.f, 300);
        r.draw_at(d_later, w, character(12));
        sl_owner_end(r.f);
        r.submit();
        return r.f;
    };
    const auto kept = [&](const sl_frame* f) {
        CHECK_CLASS(f, d_character, SL_DRAW_CLASS_CHARACTER, R::skinned, f_casts | f_receives | f_static);
        CHECK_CLASS(f, d_glow, SL_DRAW_CLASS_EFFECT, R::kit, f_static);
        CHECK_CLASS(f, d_adds, SL_DRAW_CLASS_EFFECT, R::kit, f_static | SL_DRAW_GIVES_LIGHT);
        CHECK_CLASS(f, d_ruled, SL_DRAW_CLASS_EFFECT, R::rule, f_static);
        CHECK_CLASS(f, d_mark, SL_DRAW_CLASS_EFFECT, R::kit, f_static);
        CHECK_CLASS(f, d_loose, SL_DRAW_CLASS_EFFECT, R::kit, f_static);
        CHECK_CLASS(f, d_inner, SL_DRAW_CLASS_EFFECT, R::kit, f_static);
    };

    // Shadows on: the three hidden and counted.
    const sl_render_stats before = stats();
    const sl_frame* f = record();
    kept(f);
    CHECK_CLASS(f, d_shade, SL_DRAW_CLASS_BLOB_SHADOW, R::owned_ground, f_static);
    CHECK_CLASS(f, d_world, SL_DRAW_CLASS_BLOB_SHADOW, R::owned_ground, f_static);
    CHECK_CLASS(f, d_apart, SL_DRAW_CLASS_BLOB_SHADOW, R::owned_ground, f_static);
    CHECK_OK(f, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1);
    CHECK_EQ(stats().blob_shadows_hidden - before.blob_shadows_hidden, uint64_t{3});
    const Snapshot snap = read_snapshot();
    REQUIRE(snap.valid);
    CHECK_EQ(snap.counts[SL_DRAW_CLASS_BLOB_SHADOW], 3u);
    sonar::String tsv;
    REQUIRE_EQ(classes_tsv(tsv), SL_OK);
    CHECK(tsv.view().find("\tblob_shadow\towned_ground\tstatic\t") != std::string_view::npos);

    // Off: each the kit's, drawn, nothing counted.
    classes_want(classes_want_shadows, false);
    const uint64_t counted = stats().blob_shadows_hidden;
    f = record();
    kept(f);
    CHECK_CLASS(f, d_shade, SL_DRAW_CLASS_EFFECT, R::kit, f_static);
    CHECK_CLASS(f, d_world, SL_DRAW_CLASS_WORLD, R::kit, f_receives | f_static);
    CHECK_CLASS(f, d_apart, SL_DRAW_CLASS_EFFECT, R::kit, f_static);
    CHECK_OK(f, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    CHECK_EQ(stats().blob_shadows_hidden, counted);
    static_assert(d_count == 12);
}

TEST_CASE("what the game moves of the world casts") {
    // Of the world, what its material lights casts, and an opaque part that writes depth once the game has moved it:
    // its maker could not shade the world under it. Not before its first move, not a blended one, and not one held
    // before the moving camera.
    Scene scene("classes_moved_casts");
    classes_want(classes_want_goldens, true);
    const sl_mesh box = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material alpha = make_material(SL_BLEND_ALPHA);
    for (uint32_t tick = 0; tick <= 4; ++tick) {
        Recorder r;
        const float camera = tick >= 3 ? 1.0f * static_cast<float>(tick) : 0.0f;
        const sl_view w = r.view(world_view(camera));
        const float x = tick >= 2 ? 2.0f * static_cast<float>(tick) : 0.0f; // still, then flying past the camera
        const sl_xform ship[1] = {r.place(xid(60), x, 5.0f)};
        const sl_xform glass[1] = {r.place(xid(61), x, 5.0f)};
        const sl_xform house[1] = {r.place(xid(62), 3.0f)};
        const sl_xform held[1] = {r.place(xid(63), camera + 2.0f)};
        r.draw_at(0, w, draw_of(box, opaque, ship, 1));
        r.draw_at(1, w, draw_of(box, alpha, glass, 1));
        r.draw_at(2, w, draw_of(box, opaque, house, 1));
        r.draw_at(3, w, draw_of(box, opaque, held, 1));
        r.submit();
        CHECK_CLASS_AT(tick, r.f, 0, SL_DRAW_CLASS_WORLD, R::world,
                       tick >= 2 ? f_casts | f_receives : f_receives | f_static);
        if (tick >= 2)
            CHECK_CLASS_AT(tick, r.f, 1, SL_DRAW_CLASS_EFFECT, R::moving, 0);
        else
            CHECK_CLASS_AT(tick, r.f, 1, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        CHECK_CLASS_AT(tick, r.f, 2, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        CHECK_CLASS_AT(tick, r.f, 3, SL_DRAW_CLASS_WORLD, R::world, f_receives | (tick <= 2 ? f_static : 0));
    }
}

TEST_CASE("what a cut places anew has not moved") {
    // A part of the world whose transform is at another place across a cut or a scene load, a new place the game shows
    // (a scene of the gpu tests, a floor it loads), has not moved: it stays static and casts nothing, as the opaque
    // one, and stays world, as the blended one; even with the classes kept from scene to scene, as the scene of rays
    // keeps them. What the game moves after the cut casts from its move, as before it, but not at the scene load.
    Scene scene("classes_cut_places");
    classes_want(classes_want_goldens, true);
    const sl_mesh box = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material alpha = make_material(SL_BLEND_ALPHA);
    for (uint32_t tick = 0; tick <= 7; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        if (tick == 2)
            REQUIRE_EQ(sl_view_snap(r.f, w), SL_OK);
        if (tick == 6)
            sl_frame_snap_all(r.f);
        const float x = tick < 2 ? 0.0f : tick < 6 ? 10.0f : 20.0f;
        const float ship_x = tick >= 4 ? 2.0f * static_cast<float>(tick) : 0.0f; // still, then flying after the cut
        const sl_xform slab[1] = {r.place(xid(70), x, -1.0f)};
        const sl_xform pane[1] = {r.place(xid(71), x, 1.0f)};
        const sl_xform ship[1] = {r.place(xid(72), ship_x, 5.0f)};
        r.draw_at(0, w, draw_of(box, opaque, slab, 1));
        r.draw_at(1, w, draw_of(box, alpha, pane, 1));
        r.draw_at(2, w, draw_of(box, opaque, ship, 1));
        r.submit();
        CHECK_CLASS_AT(tick, r.f, 0, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        CHECK_CLASS_AT(tick, r.f, 1, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        CHECK_CLASS_AT(tick, r.f, 2, SL_DRAW_CLASS_WORLD, R::world,
                       tick < 4    ? f_receives | f_static
                       : tick == 6 ? f_receives
                                   : f_casts | f_receives);
    }
}

// ---- Hidden classes -------------------------------------------------------------------------------------------

TEST_CASE("hidden classes") {
    Scene scene("classes_hidden");

    // The setting's names.
    CHECK_EQ(classes_parse_hidden(""), 0u);
    CHECK_EQ(classes_parse_hidden("hud"), 0x80u);
    CHECK_EQ(classes_parse_hidden(" hud , blob_shadow ,,"), 0xC0u);
    CHECK_EQ(classes_parse_hidden("world,character,sky,water,effect,blob_shadow,hud"), 0xFEu);
    CHECK(!scene.lines.has("is not a class to hide"));
    CHECK_EQ(classes_parse_hidden("hud,lava, sky"), 0x88u);
    CHECK(scene.lines.has("scene classes: 'lava' is not a class to hide"));
    CHECK_EQ(classes_parse_hidden("unknown"), 0u);
    CHECK(scene.lines.has("scene classes: 'unknown' is not a class to hide"));

    // The mask: unknown and the bits past HUD are never hidden; a hidden class wants classes.
    classes_set_hidden(0xFFFFFFFFu);
    CHECK_EQ(classes_hidden(), 0xFEu);
    sl_render_set_hidden_classes(1);
    CHECK_EQ(classes_hidden(), 0u);
    CHECK(!classes_wanted());
    sl_render_set_hidden_classes(1u << SL_DRAW_CLASS_HUD);
    CHECK(classes_wanted());
    sl_render_set_hidden_classes(0);
    CHECK(!classes_wanted());

    classes_want(classes_want_goldens, true);
    const sl_mesh box = make_mesh(cube_desc());
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material decal = make_material(SL_BLEND_ALPHA, no_depth_write, -0.01f);
    const auto record = [&]() {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_view hud = r.view(world_view(0.0f, SL_VIEW_2D));
        r.draw_at(0, hud, draw_of(box, opaque));
        r.draw_at(1, w, draw_of(box, opaque));
        r.draw_at(2, w, draw_of(box, sl_material{0})); // refused by the sink
        r.draw_at(3, w, draw_of(flat, decal));
        r.submit();
        return r.f;
    };
    const auto classed = [&](const sl_frame* f) {
        CHECK_CLASS(f, 0, SL_DRAW_CLASS_HUD, R::view_2d, f_static);
        CHECK_CLASS(f, 1, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        CHECK_CLASS(f, 2, SL_DRAW_CLASS_UNKNOWN, R::refused, 0);
        CHECK_CLASS(f, 3, SL_DRAW_CLASS_BLOB_SHADOW, R::decal, f_static);
    };
    const sl_frame* f = record();
    CHECK_OK(f, 1, 1, 0, 1);
    classed(f);
    const uint64_t hash = sl_render_frame_hash();

    // By the setting: the hidden classes' draws are refused from the next submit; the hash keeps them.
    const sl_setting setting = sl_settings_find("sonar.video.hidden_classes");
    REQUIRE(setting.id != 0);
    REQUIRE_EQ(sl_settings_set_string(setting, "hud,blob_shadow"), SL_OK);
    CHECK_EQ(classes_hidden(), 0xC0u);
    f = record();
    CHECK_OK(f, 0, 1, 0, 0);
    classed(f);
    CHECK_EQ(sl_render_frame_hash(), hash);

    // By the C API.
    sl_render_set_hidden_classes(1u << SL_DRAW_CLASS_WORLD);
    f = record();
    CHECK_OK(f, 1, 0, 0, 1);
    classed(f);

    // A bad name in the setting is logged and skipped.
    scene.lines.clear();
    REQUIRE_EQ(sl_settings_set_string(setting, "water, lava"), SL_OK);
    CHECK(scene.lines.has("scene classes: 'lava' is not a class to hide"));
    CHECK_EQ(classes_hidden(), 1u << SL_DRAW_CLASS_WATER);
    f = record();
    CHECK_OK(f, 1, 1, 0, 1);

    // A hidden class alone wants classes.
    classes_want(classes_want_goldens, false);
    sl_render_set_hidden_classes(1u << SL_DRAW_CLASS_HUD);
    f = record();
    CHECK_OK(f, 0, 1, 0, 1);
    classed(f);

    // Shown again, by the setting: nothing wants classes.
    REQUIRE_EQ(sl_settings_set_string(setting, ""), SL_OK);
    CHECK_EQ(classes_hidden(), 0u);
    CHECK(!classes_wanted());
    f = record();
    CHECK_OK(f, 1, 1, 0, 1);
    CHECK(f->classes.empty());
    CHECK_EQ(classes_names_generation(), 0u);
}

} // namespace

TEST_CASE("what reflects: level water, and a glossy surface at any angle") {
    // While reflections are drawn, an opaque part of the world reflects where its maker gave it a shine, an
    // environment map, or its paint is smooth, a floor, a wall or a ceiling alike, a texture made before reflections
    // were wanted as one made after; busy paint does not. One that stands, a wall or a ceiling over the eye, reflects
    // at its paint's roughness, as one whose paint cannot be measured does, where a floor of that paint does not. Only
    // the floors have a plane to mirror, each emitted with a polished surface's f0; the walls and the ceiling read the
    // screen at their highlight's roughness, their paint's, which reflections alone give them.
    Scene scene("classes_polished");
    const sl_texture t_early = make_paint(8, false);
    classes_want(classes_want_goldens | classes_want_reflections, true);
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_mesh upright = make_mesh(square_desc(upright_square_vertices));
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material shiny = env_material();
    const sl_texture t_smooth = make_paint(8, false), t_busy = make_paint(8, true),
                     t_plain = make_texels(clear_texel, 1);
    const sl_texture_binding smooth_tex[1] = {binding(t_smooth)}, busy_tex[1] = {binding(t_busy)},
                             early_tex[1] = {binding(t_early)}, plain_tex[1] = {binding(t_plain)};

    enum : uint32_t {
        d_smooth,
        d_busy,
        d_shiny,
        d_wall,
        d_early,
        d_busy_wall,
        d_shiny_wall,
        d_plain_wall,
        d_plain_floor,
        d_ceiling,
        d_count
    };
    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const auto place = [&](uint32_t index, sl_mesh mesh, sl_material material, const sl_texture_binding* tex, float x,
                           float y = 0.0f) {
        const sl_xform xf[1] = {r.place(xid(200 + index), x, y)};
        sl_draw_desc d = draw_of(mesh, material, xf, 1);
        d.textures = tex;
        d.texture_count = 1;
        r.draw_at(index, w, d);
    };
    place(d_smooth, flat, opaque, smooth_tex, 10.0f);
    place(d_busy, flat, opaque, busy_tex, 20.0f);
    place(d_shiny, flat, shiny, busy_tex, 30.0f);
    place(d_wall, upright, opaque, smooth_tex, 40.0f);
    place(d_early, flat, opaque, early_tex, 50.0f);
    place(d_busy_wall, upright, opaque, busy_tex, 60.0f);
    place(d_shiny_wall, upright, shiny, busy_tex, 70.0f);
    place(d_plain_wall, upright, opaque, plain_tex, 80.0f);
    place(d_plain_floor, flat, opaque, plain_tex, 90.0f);
    place(d_ceiling, flat, opaque, smooth_tex, 100.0f, 5.0f);
    r.submit();

    REQUIRE(r.f->classes.size() >= d_count);
    CHECK_CLASS(r.f, d_smooth, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_CLASS(r.f, d_busy, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives);
    CHECK_CLASS(r.f, d_shiny, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_CLASS(r.f, d_wall, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_CLASS(r.f, d_early, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_CLASS(r.f, d_busy_wall, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives);
    CHECK_CLASS(r.f, d_shiny_wall, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_CLASS(r.f, d_plain_wall, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_CLASS(r.f, d_plain_floor, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives);
    CHECK_CLASS(r.f, d_ceiling, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_EQ(r.f->classes[d_smooth].plane, uint8_t{1});
    CHECK_EQ(r.f->classes[d_shiny].plane, uint8_t{1});
    CHECK_EQ(r.f->classes[d_early].plane, uint8_t{1});
    CHECK_EQ(r.f->classes[d_wall].plane, uint8_t{0});
    CHECK_EQ(r.f->classes[d_shiny_wall].plane, uint8_t{0});
    CHECK_EQ(r.f->classes[d_plain_wall].plane, uint8_t{0});
    CHECK_EQ(r.f->classes[d_ceiling].plane, uint8_t{0});
    // A wall is at a floor of its paint's step, and reflects at its highlight's roughness, its paint's, a metal's at
    // the glossiest step's; a floor with its plane at its step's.
    using sonar::render::reflective_roughness;
    const auto byte = [](float v) { return static_cast<uint8_t>(std::lround(v * 255.0f)); };
    CHECK_EQ(r.f->classes[d_wall].rough, r.f->classes[d_smooth].rough);
    CHECK_EQ(r.f->classes[d_ceiling].rough, r.f->classes[d_smooth].rough);
    CHECK_EQ(r.f->classes[d_plain_wall].rough, sonar::render::roughness_step(sonar::render::detail_unmeasured));
    CHECK_EQ(r.f->classes[d_shiny].rough, uint8_t{1});
    CHECK_EQ(r.f->classes[d_shiny_wall].rough, uint8_t{1});
    const auto reflects_at = [&](uint32_t k) {
        const sonar::render::DrawClass& c = r.f->classes[k];
        return reflective_roughness(c.rough, c.plane, c.shine[0]);
    };
    for (const uint32_t k : {d_wall, d_ceiling}) {
        CHECK_EQ(r.f->classes[k].shine[0], byte(0.45f));
        CHECK_NEAR(reflects_at(k), 0.45f, 0.5f / 255.0f);
    }
    CHECK_EQ(r.f->classes[d_plain_wall].shine[0], byte(0.6f));
    CHECK_NEAR(reflects_at(d_shiny_wall), sonar::render::reflect_roughness[1], 0.5f / 255.0f);
    for (const uint32_t k : {d_smooth, d_shiny, d_early})
        CHECK_EQ(reflects_at(k), sonar::render::reflect_roughness[r.f->classes[k].rough]);
    for (const uint32_t k : {d_busy, d_busy_wall, d_plain_floor})
        CHECK_EQ(r.f->classes[k].shine[0], uint8_t{0});
    // Each at the strength its data gives, a dielectric's f0: the smoothest paint and a surface all environment map
    // take all of it, a floor its polish, 1 less its roughness, of that, a wall and a ceiling all; paint that cannot
    // be measured, at 0.6, all of it on a wall; busy paint none.
    for (const uint32_t k : {d_smooth, d_shiny, d_early}) {
        CHECK_NEAR(r.f->classes[k].strength, 1.0f - sonar::render::reflect_roughness[r.f->classes[k].rough], 1e-6);
        CHECK_EQ(r.f->classes[k].f0, sonar::render::polished_f0);
    }
    for (const uint32_t k : {d_wall, d_shiny_wall, d_plain_wall, d_ceiling}) {
        CHECK_NEAR(r.f->classes[k].strength, 1.0, 1e-6);
        CHECK_EQ(r.f->classes[k].f0, sonar::render::polished_f0);
    }
    for (const uint32_t k : {d_busy, d_busy_wall, d_plain_floor}) {
        CHECK_EQ(r.f->classes[k].strength, 0.0f);
        CHECK_EQ(r.f->classes[k].f0, 0.0f);
    }
    REQUIRE_EQ(r.f->reflectors.size(), size_t{3});
    CHECK_EQ(r.f->reflectors[0].draw, uint32_t{d_smooth});
    CHECK_EQ(r.f->reflectors[1].draw, uint32_t{d_shiny});
    CHECK_EQ(r.f->reflectors[2].draw, uint32_t{d_early});
    for (const auto& reflector : r.f->reflectors)
        CHECK_EQ(reflector.f0, sonar::render::polished_f0);
}

TEST_CASE("the added lights' highlight on a surface, from its own data") {
    // While lights are wanted, an opaque draw of the world that writes depth takes the highlight its data gives: as
    // rough as its paint is busy, of no metal, f0 0.04; one all environment map a metal's, at the glossiest
    // reflection's roughness and f0 the color it shows. A blended draw takes none.
    Scene scene("classes_shine");
    classes_want(classes_want_goldens | classes_want_lights, true);
    const sl_mesh upright = make_mesh(square_desc(upright_square_vertices));
    const sl_material opaque = make_material(SL_BLEND_OPAQUE), alpha = make_material(SL_BLEND_ALPHA);
    const sl_material shiny = env_material();
    const sl_texture t_smooth = make_paint(8, false), t_busy = make_paint(8, true);
    const sl_texture_binding smooth_tex[1] = {binding(t_smooth)}, busy_tex[1] = {binding(t_busy)};

    enum : uint32_t { d_smooth, d_busy, d_shiny, d_blended, d_count };
    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const auto place = [&](uint32_t index, sl_material material, const sl_texture_binding* tex, float x) {
        const sl_xform xf[1] = {r.place(xid(300 + index), x)};
        sl_draw_desc d = draw_of(upright, material, xf, 1);
        d.textures = tex;
        d.texture_count = 1;
        r.draw_at(index, w, d);
    };
    place(d_smooth, opaque, smooth_tex, 10.0f);
    place(d_busy, opaque, busy_tex, 20.0f);
    place(d_shiny, shiny, busy_tex, 30.0f);
    place(d_blended, alpha, smooth_tex, 40.0f);
    r.submit();

    REQUIRE(r.f->classes.size() >= d_count);
    const auto byte = [](float v) { return static_cast<uint8_t>(std::lround(v * 255.0f)); };
    const uint8_t* smooth = r.f->classes[d_smooth].shine;
    const uint8_t* busy = r.f->classes[d_busy].shine;
    const uint8_t* metal = r.f->classes[d_shiny].shine;
    CHECK_EQ(smooth[0], byte(0.45f));
    CHECK(busy[0] > smooth[0]);
    for (int k = 1; k < 4; ++k) {
        CHECK_EQ(smooth[k], byte(sonar::render::polished_f0));
        CHECK_EQ(busy[k], byte(sonar::render::polished_f0));
    }
    CHECK_EQ(metal[0], byte(sonar::render::reflect_roughness[1]));
    CHECK(metal[1] > byte(sonar::render::polished_f0));
    CHECK_EQ(metal[2], metal[1]);
    CHECK_EQ(metal[3], metal[1]);
    for (int k = 0; k < 4; ++k)
        CHECK_EQ(r.f->classes[d_blended].shine[k], uint8_t{0});
}

namespace {

// A material whose stage 0 shows texture 0 and whose stage 1 adds texture 1: read at coordinates made from the normals,
// an environment map (env), or at the mesh's own (overlay); or (ripple) whose one stage reads texture 0 offset by an
// indirect lookup of texture 1. Opaque, with no flags, unless given.
enum class Reads { env, overlay, ripple };
sl_material two_texture_material(Reads reads, sl_blend blend = SL_BLEND_OPAQUE, uint32_t flags = 0) {
    const bool ripple = reads == Reads::ripple;
    sl_combiner_desc c{};
    for (uint8_t t = 0; t < 4; ++t)
        for (uint8_t ch = 0; ch < 4; ++ch)
            c.swap[t][ch] = ch;
    c.texgen_count = 2;
    c.texgens[0] = {SL_TEXGEN_MATRIX, SL_TEXGEN_FROM_TEXCOORD0, 0, 0, 0, 0};
    c.texgens[1] = c.texgens[0];
    if (reads == Reads::env)
        c.texgens[1].source = SL_TEXGEN_FROM_NORMAL;
    c.stage_count = ripple ? 1 : 2;
    for (uint8_t k = 0; k < c.stage_count; ++k) {
        sl_combiner_stage& s = c.stages[k];
        if (k == 0)
            s.color = {SL_CC_ZERO, SL_CC_ZERO,    SL_CC_ZERO, SL_CC_TEXC, SL_TEV_ADD,
                       SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        else
            s.color = {SL_CC_TEXC, SL_CC_ZERO,    SL_CC_ZERO, SL_CC_CPREV, SL_TEV_ADD,
                       SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        s.alpha = {SL_CA_ZERO, SL_CA_ZERO,    SL_CA_ZERO, SL_CA_KONST, SL_TEV_ADD,
                   SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
        s.konst_alpha = SL_KCSEL_1;
        s.texture = k;
        s.texcoord = k;
        s.channel = SL_COLOR_ZERO;
    }
    if (ripple) {
        c.indirect_count = 1;
        c.indirects[0] = {1, 1, 0, 0};
        c.stages[0].indirect.lookup = 0;
        c.stages[0].indirect.matrix = SL_ITM_0;
    }
    sl_material_desc desc{};
    desc.blend = blend;
    desc.cull = SL_CULL_NONE;
    desc.flags = flags;
    desc.combiner = &c;
    const sl_material material = sl_material_create(&desc);
    REQUIRE(material.id != 0);
    return material;
}

sl_texture copy_target_64() {
    sl_texture_desc desc{};
    desc.width = 64;
    desc.height = 64;
    desc.format = SL_TEXTURE_RGBA8;
    desc.flags = SL_TEXTURE_COPY_TARGET;
    const sl_texture texture = sl_texture_create(&desc);
    REQUIRE(texture.id != 0);
    return texture;
}

} // namespace

TEST_CASE("a surface's strength from its own data, and none where it reads the frame") {
    // A floor whose environment map gives a seventh of what it shows reflects that seventh at a grazing angle, its
    // most: a strength of that share over a polished surface's most. One whose map gives under a 32nd reflects
    // nothing. A smooth floor that reads a copy of the frame shows the game's own reflection there, and one that reads
    // it offset by a ripple is water that the game draws itself: neither takes the enhancement's. A smooth floor that
    // reads a copy of the game's shadow map, its shadows projected on it, reflects as one that does not.
    using sonar::render::grazing_share;
    using sonar::render::polished_f0;
    Scene scene("classes_strength");
    classes_want(classes_want_goldens | classes_want_reflections, true);
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_material env = two_texture_material(Reads::env), overlay = two_texture_material(Reads::overlay),
                      ripple = two_texture_material(Reads::ripple);
    const uint8_t paint_192[4] = {192, 192, 192, 255}, paint_240[4] = {240, 240, 240, 255},
                  map_32[4] = {32, 32, 32, 255}, map_4[4] = {4, 4, 4, 255};
    const sl_texture p192 = make_texels(paint_192, 1), p240 = make_texels(paint_240, 1), m32 = make_texels(map_32, 1),
                     m4 = make_texels(map_4, 1), smooth = make_paint(8, false);
    const sl_texture picture = copy_target_64(), shadow_map = copy_target_64();
    const sl_texture_binding seventh[2] = {binding(p192), binding(m32)}, faint[2] = {binding(p240), binding(m4)},
                             mirror[2] = {binding(smooth), binding(picture)},
                             warp[2] = {binding(picture), binding(m32)},
                             shadowed[2] = {binding(smooth), binding(shadow_map)};

    enum : uint32_t { d_seventh, d_faint, d_mirror, d_warp, d_shadowed, d_count };
    Recorder r;
    const sl_view caster = r.view(world_view(0.0f, SL_VIEW_SHADOW_MAP));
    const sl_view w = r.view(world_view(0.0f));
    const auto copy_into = [&](sl_view v, sl_texture texture) {
        sl_copy_desc c{};
        c.view = v;
        c.source = {0, 0, 64, 64};
        c.texture = texture;
        c.format = SL_COPY_RGBA8;
        REQUIRE_EQ(sl_frame_copy(r.f, &c), SL_OK);
    };
    copy_into(caster, shadow_map);
    copy_into(w, picture);
    const auto place = [&](uint32_t index, sl_material material, const sl_texture_binding* tex, float x) {
        const sl_xform xf[1] = {r.place(xid(300 + index), x)};
        sl_draw_desc d = draw_of(flat, material, xf, 1);
        d.textures = tex;
        d.texture_count = 2;
        r.draw_at(index, w, d);
    };
    place(d_seventh, env, seventh, 10.0f);
    place(d_faint, env, faint, 20.0f);
    place(d_mirror, overlay, mirror, 30.0f);
    place(d_warp, ripple, warp, 40.0f);
    place(d_shadowed, overlay, shadowed, 50.0f);
    r.submit();

    REQUIRE(r.f->classes.size() >= d_count);
    CHECK_CLASS(r.f, d_seventh, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_EQ(r.f->classes[d_seventh].rough, uint8_t{1});
    CHECK_EQ(r.f->classes[d_seventh].f0, polished_f0);
    CHECK_NEAR(r.f->classes[d_seventh].strength, (1.0f - 192.0f / 224.0f) / grazing_share(polished_f0, 1), 1e-3);
    CHECK_CLASS(r.f, d_faint, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives);
    CHECK_EQ(r.f->classes[d_faint].strength, 0.0f);
    CHECK_CLASS(r.f, d_mirror, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives);
    CHECK_CLASS(r.f, d_warp, SL_DRAW_CLASS_WATER, R::warped, f_static | f_receives);
    CHECK_CLASS(r.f, d_shadowed, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    CHECK_NEAR(r.f->classes[d_shadowed].strength,
               1.0f - sonar::render::reflect_roughness[r.f->classes[d_shadowed].rough], 1e-6);
    REQUIRE_EQ(r.f->reflectors.size(), size_t{2});
    CHECK_EQ(r.f->reflectors[0].draw, uint32_t{d_seventh});
    CHECK_EQ(r.f->reflectors[1].draw, uint32_t{d_shadowed});
}

TEST_CASE("a kit that states its indirect lookups has water by them, not by a scroll") {
    // A blended surface the game scrolls, standing still, is water when its material does not state its indirect
    // lookups, classed by the frame or a kit's world. One whose kit states them (SL_MATERIAL_INDIRECT_STATED) and
    // gives none is a layer of the map, not water; one whose stated lookup warps its scrolled coordinates is.
    Scene scene("classes_indirect_stated");
    classes_want(classes_want_goldens, true);
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_material unstated = two_texture_material(Reads::overlay, SL_BLEND_ALPHA),
                      stated = two_texture_material(Reads::overlay, SL_BLEND_ALPHA, SL_MATERIAL_INDIRECT_STATED),
                      ripple = two_texture_material(Reads::ripple, SL_BLEND_ALPHA, SL_MATERIAL_INDIRECT_STATED);
    const uint8_t paint[4] = {192, 192, 192, 255}, map[4] = {32, 32, 32, 255};
    const sl_texture t_paint = make_texels(paint, 1), t_map = make_texels(map, 1);
    const sl_texture_binding textures[2] = {binding(t_paint), binding(t_map)};

    enum : uint32_t { d_unstated, d_stated, d_kit_unstated, d_kit_stated, d_ripple, d_count };
    const sl_material materials[d_count] = {unstated, stated, unstated, stated, ripple};
    for (uint32_t tick = 0; tick <= 1; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        for (uint32_t k = 0; k < d_count; ++k) {
            const sl_xform xf[1] = {r.place(xid(500 + k), 10.0f * static_cast<float>(k))};
            const sl_xform scroll[1] = {
                r.place(xid(510 + k), 0.25f * static_cast<float>(tick), 0.0f, 0.0f, SL_XFORM_LERP)};
            sl_draw_desc d = draw_of(flat, materials[k], xf, 1);
            d.textures = textures;
            d.texture_count = 2;
            d.texture_xforms = scroll;
            d.texture_xform_count = 1;
            if (k == d_kit_unstated || k == d_kit_stated)
                d.cls = SL_DRAW_CLASS_WORLD;
            r.draw_at(k, w, d);
        }
        r.submit();
        if (tick == 0)
            continue;
        REQUIRE(r.f->classes.size() >= d_count);
        CHECK_CLASS(r.f, d_unstated, SL_DRAW_CLASS_WATER, R::scrolling, f_receives | f_reflective | f_static);
        CHECK_CLASS(r.f, d_stated, SL_DRAW_CLASS_WORLD, R::world, f_receives | f_static);
        CHECK_CLASS(r.f, d_kit_unstated, SL_DRAW_CLASS_WATER, R::scrolling, f_receives | f_reflective | f_static);
        CHECK_CLASS(r.f, d_kit_stated, SL_DRAW_CLASS_WORLD, R::kit, f_receives | f_static);
        CHECK_CLASS(r.f, d_ripple, SL_DRAW_CLASS_WATER, R::warped, f_receives | f_reflective | f_static);
    }
}

TEST_CASE("a floor's plane is at its floor, not midway up its rim") {
    // A polished floor 10 wide with a rim 0.8 high along one edge is flat, its box 0.8 thick: its plane is where most
    // of it lies, the floor's level, and not the box's middle, which no part of it is on.
    Scene scene("classes_floor_level");
    classes_want(classes_want_goldens | classes_want_reflections, true);
    static const float vertices[] = {0,  0, 0, 5,  0,  0, 10, 0, 0,    0, 0,  5,    5, 0,  5,    10, 0, 5,    0, 0,
                                     10, 5, 0, 10, 10, 0, 10, 0, 0.8f, 0, 10, 0.8f, 0, 10, 0.8f, 1,  0, 0.8f, 1};
    static const uint16_t indices[] = {0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5,  4,  3, 4,  7,
                                       3, 7, 6, 4, 5, 8, 4, 8, 7, 9, 10, 11, 9, 11, 12};
    const sl_mesh floor = make_mesh(mesh_desc(vertices, 13, indices, 30));
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_texture t_smooth = make_paint(8, false);
    const sl_texture_binding smooth_tex[1] = {binding(t_smooth)};

    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const sl_xform xf[1] = {r.place(xid(300), 10.0f)};
    sl_draw_desc d = draw_of(floor, opaque, xf, 1);
    d.textures = smooth_tex;
    d.texture_count = 1;
    r.draw_at(0, w, d);
    r.submit();

    CHECK_CLASS(r.f, 0, SL_DRAW_CLASS_WORLD, R::world, f_static | f_receives | f_reflective);
    REQUIRE_EQ(r.f->reflectors.size(), size_t{1});
    CHECK_EQ(r.f->reflectors[0].axis, uint8_t{1});
    CHECK_EQ(r.f->reflectors[0].center[0], 5.0f);
    CHECK_EQ(r.f->reflectors[0].center[1], 0.0f);
    CHECK_EQ(r.f->reflectors[0].center[2], 5.0f);
    // Its area across its plane: the floor's 100 and the rim's 10, its pieces' largest side the floor's.
    CHECK_EQ(r.f->reflectors[0].area, 110.0f);
    CHECK_EQ(r.f->reflectors[0].side, 10.0f);
}

TEST_CASE("the draws rays see: a range of count 0 reaches its mesh's end") {
    // As the sink draws it: the whole cube from 0, its last 24 indices from 12, and 12 from 6 as given. Shadows want
    // the classes, as rays do, so the draws are classed.
    Scene scene("classes_rays");
    classes_want(classes_want_shadows, true);
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    struct Want {
        uint32_t first, count;
    };
    const sl_range ranges[] = {{0, 0}, {12, 0}, {6, 12}};
    const Want want[] = {{0, 36}, {12, 24}, {6, 12}};
    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    for (uint32_t i = 0; i < 3; ++i) {
        const sl_xform xf[1] = {r.place(xid(300 + i), 10.0f * static_cast<float>(i + 1))};
        sl_draw_desc d = draw_of(cube, opaque, xf, 1);
        d.cls = SL_DRAW_CLASS_WORLD;
        d.range = ranges[i];
        r.draw_at(i, w, d);
    }
    r.submit();

    std::vector<sl_mat34> worlds(r.f->xform_count);
    for (uint32_t k = 0; k < r.f->xform_count; ++k)
        worlds[k] = r.f->xforms[k].world;
    sl_resolved_frame resolved{};
    resolved.xform_count = r.f->xform_count;
    resolved.xforms = worlds.data();
    sonar::Vector<sonar::render::RayDraw> placed;
    sonar::Vector<uint32_t> handles;
    REQUIRE(sonar::render::place_ray_draws(
        resolved, *r.f, nullptr, nullptr,
        [&](uint32_t id) {
            return id == cube.id ? sonar::render::RayMesh{sonar::render::RayKind::rigid, 36} : sonar::render::RayMesh{};
        },
        [](const sl_draw_desc&) { return sonar::render::RayCover::opaque; }, placed, handles));
    REQUIRE_EQ(placed.size(), size_t{3});
    for (uint32_t i = 0; i < 3; ++i) {
        CHECK_EQ(placed[i].draw, i);
        CHECK_EQ(placed[i].first, want[i].first);
        CHECK_EQ(placed[i].count, want[i].count);
        // Prelit, opaque and writing depth: it casts no shadow of the key light, and stops the added lights' rays.
        CHECK_EQ(uint32_t{placed[i].mask}, SL_RAY_MASK_WORLD | SL_RAY_MASK_OCCLUDES);
    }
    CHECK(handles.empty());
    classes_want(classes_want_shadows, false);
}

TEST_CASE("the draws rays see: a cut-out laid on a floor stops no rays") {
    // A floor of side 10, solid; on it a cut-out 0.05 above, within 1% of the floor's side with no world_meter; one 2
    // above; one 0.05 above but outside the floor's box; and one 0.05 above under another transform.
    Scene scene("classes_layers");
    classes_want(classes_want_rays, true);
    const float floor_vertices[] = {0, 0, 0, 10, 0, 0, 10, 0, 10, 0, 0, 10};
    const float laid_vertices[] = {2, 0.05f, 2, 6, 0.05f, 2, 6, 0.05f, 6, 2, 0.05f, 6};
    const float raised_vertices[] = {2, 2, 2, 6, 2, 2, 6, 2, 6, 2, 2, 6};
    const float beside_vertices[] = {12, 0.05f, 2, 16, 0.05f, 2, 16, 0.05f, 6, 12, 0.05f, 6};
    const sl_mesh floor = make_mesh(square_desc(floor_vertices));
    const sl_mesh laid = make_mesh(square_desc(laid_vertices));
    const sl_mesh raised = make_mesh(square_desc(raised_vertices));
    const sl_mesh beside = make_mesh(square_desc(beside_vertices));
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    sl_material_desc cut{};
    cut.blend = SL_BLEND_OPAQUE;
    cut.cull = SL_CULL_NONE;
    cut.alpha_cutoff = 0.5f;
    const sl_material cutout = sl_material_create(&cut);
    REQUIRE(cutout.id != 0);
    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const sl_xform here[1] = {r.place(xid(310), 0.0f)};
    const sl_xform there[1] = {r.place(xid(311), 50.0f)};
    const sl_mesh meshes[] = {floor, laid, raised, beside, laid};
    for (uint32_t i = 0; i < 5; ++i) {
        sl_draw_desc d = draw_of(meshes[i], i == 0 ? opaque : cutout, i == 4 ? there : here, 1);
        d.cls = SL_DRAW_CLASS_WORLD;
        r.draw_at(i, w, d);
    }
    r.submit();
    REQUIRE(r.f->classes.size() >= size_t{5});
    const uint8_t want_layer[] = {0, 1, 0, 0, 0};
    for (uint32_t i = 0; i < 5; ++i) {
        CHECK_EQ(r.f->classes[i].occludes, 1);
        CHECK_EQ(r.f->classes[i].layer, want_layer[i]);
    }

    std::vector<sl_mat34> worlds(r.f->xform_count);
    for (uint32_t k = 0; k < r.f->xform_count; ++k)
        worlds[k] = r.f->xforms[k].world;
    sl_resolved_frame resolved{};
    resolved.xform_count = r.f->xform_count;
    resolved.xforms = worlds.data();
    sonar::Vector<sonar::render::RayDraw> placed;
    sonar::Vector<uint32_t> handles;
    REQUIRE(sonar::render::place_ray_draws(
        resolved, *r.f, nullptr, nullptr,
        [](uint32_t) { return sonar::render::RayMesh{sonar::render::RayKind::rigid, 6}; },
        [&](const sl_draw_desc& d) {
            return d.material.id == cutout.id ? sonar::render::RayCover::cutout : sonar::render::RayCover::opaque;
        },
        placed, handles));
    REQUIRE_EQ(placed.size(), size_t{5});
    // The floor and every cut-out that is no layer stop the added lights' rays; the layer is seen, and stops none.
    const uint32_t want_mask[] = {SL_RAY_MASK_WORLD | SL_RAY_MASK_OCCLUDES, SL_RAY_MASK_CUTOUT,
                                  SL_RAY_MASK_CUTOUT | SL_RAY_MASK_OCCLUDES, SL_RAY_MASK_CUTOUT | SL_RAY_MASK_OCCLUDES,
                                  SL_RAY_MASK_CUTOUT | SL_RAY_MASK_OCCLUDES};
    for (uint32_t i = 0; i < 5; ++i) {
        CHECK_EQ(placed[i].draw, i);
        CHECK_EQ(uint32_t{placed[i].mask}, want_mask[i]);
    }
    classes_want(classes_want_rays, false);
}

TEST_CASE("classes: a camera-centered skybox stays sky despite rounding noise, and smooth characters reflect") {
    Scene scene("classes_sky_and_char");
    classes_want(classes_want_shadows | classes_want_reflections, true);
    const sl_mesh box = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);
    const sl_material backdrop = make_material(SL_BLEND_OPAQUE, no_depth_write);
    const sl_texture smooth_tex = make_texture();
    sl_texture_binding bind{};
    bind.texture = smooth_tex;

    // Submit ten frames where the camera moves smoothly and the skybox tracks the camera origin with tiny float
    // jitter (1e-4 units), which previously failed holds() when rel == 0 had zero tolerance.
    for (int f = 0; f < 10; ++f) {
        const float cam_x = static_cast<float>(f) * 0.5f;
        const float jitter = (f == 0) ? 0.0f : (f & 1 ? 1e-4f : -1e-4f);
        Recorder r;
        const sl_view w = r.view(world_view(cam_x));
        const sl_xform sky_xf[1] = {r.place(xid(400), cam_x + jitter)};
        sl_draw_desc sky = draw_of(box, backdrop, sky_xf, 1);
        r.draw_at(0, w, sky);

        const sl_xform char_xf[1] = {r.place(xid(401), 0.0f)};
        sl_draw_desc ch = draw_of(box, opaque, char_xf, 1);
        ch.cls = SL_DRAW_CLASS_CHARACTER;
        ch.textures = &bind;
        ch.texture_count = 1;
        r.draw_at(1, w, ch);
        r.submit();
        if (f == 9) {
            REQUIRE(r.f->classes.size() >= size_t{2});
            CHECK_EQ(r.f->classes[0].cls, SL_DRAW_CLASS_SKY);
            CHECK_EQ(r.f->classes[0].reason, static_cast<uint8_t>(R::follows_camera));
            CHECK_EQ(r.f->classes[0].flags & SL_DRAW_CASTS_SHADOWS, 0u);
            CHECK_EQ(r.f->classes[1].cls, SL_DRAW_CLASS_CHARACTER);
            CHECK((r.f->classes[1].flags & SL_DRAW_REFLECTIVE) != 0);
            CHECK_EQ(r.f->classes[1].plane, uint8_t{0});
        }
    }
    classes_want(classes_want_shadows | classes_want_reflections, false);
}

TEST_CASE("classes: static mesh instances stay static when slots permute or cull") {
    Scene scene("classes_static_slot_shift");
    classes_want(classes_want_shadows, true);
    const sl_mesh room = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);

    // Frame 0: three static rooms of the same retained mesh in slots 0..2, plus a fourth instance that will genuinely
    // move on frame 4.
    const float slots[5][4] = {
        {0.0f, 100.0f, 200.0f, 500.0f}, // frame 0: initial
        {100.0f, 200.0f, 0.0f, 500.0f}, // frame 1: cyclic permutation across distinct named slots
        {200.0f, 0.0f, -1.0f, 500.0f},  // frame 2: room at 100 culled; remaining slots shift
        {100.0f, 200.0f, 0.0f, 500.0f}, // frame 3: room at 100 re-enters in front of slot 0
        {100.0f, 200.0f, 0.0f, 505.0f}, // frame 4: fourth instance genuinely moves from 500 to 505
    };
    for (int f = 0; f < 5; ++f) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        uint32_t out = 0;
        for (uint32_t s = 0; s < 3; ++s) {
            if (slots[f][s] < 0.0f)
                continue;
            const sl_xform xf[1] = {r.place(xid(500 + s), slots[f][s])};
            r.draw_at(out++, w, draw_of(room, opaque, xf, 1));
        }
        const sl_xform mover[1] = {r.place(xid(510), slots[f][3])};
        const uint32_t mover_idx = out++;
        r.draw_at(mover_idx, w, draw_of(room, opaque, mover, 1));
        r.submit();
        for (uint32_t k = 0; k < mover_idx; ++k) {
            CHECK_EQ(r.f->classes[k].flags & f_static, f_static);
            CHECK_EQ(r.f->classes[k].flags & f_casts, 0u);
        }
        if (f < 4) {
            CHECK_EQ(r.f->classes[mover_idx].flags & f_static, f_static);
            CHECK_EQ(r.f->classes[mover_idx].flags & f_casts, 0u);
        } else {
            CHECK_EQ(r.f->classes[mover_idx].flags & f_static, 0u);
            CHECK_EQ(r.f->classes[mover_idx].flags & f_casts, f_casts);
        }
    }
    classes_want(classes_want_shadows, false);
}

TEST_CASE("classes: shaped water reflects whether level or vertical, with liquid shine") {
    Scene scene("classes_water_universal");
    classes_want(classes_want_reflections, true);
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_mesh upright = make_mesh(square_desc(upright_square_vertices));
    const sl_material alpha = make_material(SL_BLEND_ALPHA);

    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const sl_xform xf0[1] = {r.place(xid(600), 0.0f)};
    sl_draw_desc lake = draw_of(flat, alpha, xf0, 1);
    lake.cls = SL_DRAW_CLASS_WATER;
    r.draw_at(0, w, lake);

    const sl_xform xf1[1] = {r.place(xid(601), 5.0f)};
    sl_draw_desc waterfall = draw_of(upright, alpha, xf1, 1);
    waterfall.cls = SL_DRAW_CLASS_WATER;
    r.draw_at(1, w, waterfall);
    r.submit();

    REQUIRE(r.f->classes.size() >= size_t{2});
    // Level flat water reflects and participates in planar mirror selection.
    CHECK_EQ(r.f->classes[0].cls, SL_DRAW_CLASS_WATER);
    CHECK((r.f->classes[0].flags & SL_DRAW_REFLECTIVE) != 0);
    CHECK_EQ(r.f->classes[0].plane, uint8_t{1});
    CHECK(r.f->classes[0].shine[0] > 0u);
    CHECK(r.f->classes[0].shine[0] < 40u);
    CHECK(r.f->classes[0].shine[1] > 0u);
    // Vertical/sloped water (waterfalls, sloped rivers) also reflects via screen/probe/rays without claiming a flat
    // horizontal mirror plane, and carries the same liquid shine.
    CHECK_EQ(r.f->classes[1].cls, SL_DRAW_CLASS_WATER);
    CHECK((r.f->classes[1].flags & SL_DRAW_REFLECTIVE) != 0);
    CHECK_EQ(r.f->classes[1].plane, uint8_t{0});
    CHECK(r.f->classes[1].shine[0] > 0u);
    CHECK(r.f->classes[1].shine[0] < 40u);
    CHECK(r.f->classes[1].shine[1] > 0u);
    classes_want(classes_want_reflections, false);
}

TEST_CASE("classes: moving vivid alpha-blended projectile gives light, pale smoke and static do not") {
    Scene scene("classes_vivid_projectile_light");
    classes_want(classes_want_lights, true);
    const sl_mesh quad = make_mesh(square_desc(upright_square_vertices));
    const sl_material alpha_nodw = make_material(SL_BLEND_ALPHA, SL_MATERIAL_NO_DEPTH_WRITE);
    const uint8_t vivid_green[4] = {4, 187, 25, 255};
    const uint8_t pale_smoke[4] = {200, 195, 190, 255};
    const sl_texture t_bolt = make_texels(vivid_green, 1);
    const sl_texture t_smoke = make_texels(pale_smoke, 1);
    const sl_texture_binding b_bolt[1] = {binding(t_bolt)};
    const sl_texture_binding b_smoke[1] = {binding(t_smoke)};

    for (uint32_t tick = 0; tick <= 1; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        // 0: moving vivid green projectile (photon bullet)
        const sl_xform xf0[1] = {r.place(xid(700), 2.0f * static_cast<float>(tick), 1.0f, 0.0f)};
        sl_draw_desc bolt = draw_of(quad, alpha_nodw, xf0, 1);
        bolt.textures = b_bolt;
        bolt.texture_count = 1;
        r.draw_at(0, w, bolt);
        // 1: moving pale grey smoke
        const sl_xform xf1[1] = {r.place(xid(701), 2.0f * static_cast<float>(tick), 1.0f, 5.0f)};
        sl_draw_desc smoke = draw_of(quad, alpha_nodw, xf1, 1);
        smoke.textures = b_smoke;
        smoke.texture_count = 1;
        r.draw_at(1, w, smoke);
        // 2: static vivid green banner/panel
        const sl_xform xf2[1] = {r.place(xid(702), 0.0f, 1.0f, 10.0f)};
        sl_draw_desc still = draw_of(quad, alpha_nodw, xf2, 1);
        still.textures = b_bolt;
        still.texture_count = 1;
        r.draw_at(2, w, still);
        r.submit();
        if (tick == 0)
            continue;
        REQUIRE(r.f->classes.size() >= size_t{3});
        CHECK_EQ(r.f->classes[0].cls, SL_DRAW_CLASS_EFFECT);
        CHECK((r.f->classes[0].flags & SL_DRAW_GIVES_LIGHT) != 0);
        CHECK_EQ(r.f->classes[1].cls, SL_DRAW_CLASS_EFFECT);
        CHECK_EQ(r.f->classes[1].flags & SL_DRAW_GIVES_LIGHT, 0u);
        CHECK_EQ(r.f->classes[2].flags & SL_DRAW_GIVES_LIGHT, 0u);
        REQUIRE_EQ(r.f->given_lights.size(), size_t{1});
        CHECK(r.f->given_lights[0].color[1] > 0.1f);
    }
    classes_want(classes_want_lights, false);
}

TEST_CASE("classes: SRC_ALPHA+ONE indirect-warped water is classified as reflective water, not world glow") {
    Scene scene("classes_additive_warped_water");
    classes_want(classes_want_reflections, true);
    classes_want(classes_want_lights, true);
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_material water_mat =
        two_texture_material(Reads::ripple, SL_BLEND_ADD, SL_MATERIAL_NO_DEPTH_WRITE | SL_MATERIAL_INDIRECT_STATED);
    const uint8_t paint[4] = {120, 160, 140, 255}, map[4] = {64, 64, 64, 255};
    const sl_texture t0 = make_texels(paint, 1), t1 = make_texels(map, 1);
    const sl_texture_binding textures[2] = {binding(t0), binding(t1)};

    for (uint32_t tick = 0; tick <= 1; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_xform xf[1] = {r.place(xid(710), 0.0f)};
        const sl_xform scroll[1] = {r.place(xid(711), 0.25f * static_cast<float>(tick), 0.0f, 0.0f, SL_XFORM_LERP)};
        sl_draw_desc d = draw_of(flat, water_mat, xf, 1);
        d.cls = SL_DRAW_CLASS_WORLD;
        d.textures = textures;
        d.texture_count = 2;
        d.texture_xforms = scroll;
        d.texture_xform_count = 1;
        r.draw_at(0, w, d);
        r.submit();
        if (tick == 0)
            continue;
        REQUIRE(r.f->classes.size() >= size_t{1});
        CHECK_EQ(r.f->classes[0].cls, SL_DRAW_CLASS_WATER);
        CHECK_EQ(r.f->classes[0].reason, static_cast<uint8_t>(R::warped));
        CHECK((r.f->classes[0].flags & SL_DRAW_REFLECTIVE) != 0);
        CHECK_EQ(r.f->classes[0].flags & SL_DRAW_GIVES_LIGHT, 0u);
    }
    classes_want(classes_want_lights, false);
    classes_want(classes_want_reflections, false);
}

TEST_CASE("classes: compact moving companion near a character promotes only when companion_shadow_reach is set") {
    const float small_verts[8][3] = {
        {-0.15f, -0.15f, -0.15f}, {0.15f, -0.15f, -0.15f}, {-0.15f, 0.15f, -0.15f}, {0.15f, 0.15f, -0.15f},
        {-0.15f, -0.15f, 0.15f},  {0.15f, -0.15f, 0.15f},  {-0.15f, 0.15f, 0.15f},  {0.15f, 0.15f, 0.15f},
    };
    // Default (companion_shadow_reach = 0): nearby compact world props stay SL_DRAW_CLASS_WORLD.
    {
        Scene scene("classes_companion_off");
        classes_want(classes_want_shadows, true);
        const sl_mesh body = make_mesh(cube_desc());
        sl_mesh_desc small_desc = cube_desc();
        small_desc.vertices = small_verts;
        const sl_mesh companion = make_mesh(small_desc);
        const sl_material opaque = make_material(SL_BLEND_OPAQUE);
        for (uint32_t tick = 0; tick <= 1; ++tick) {
            Recorder r;
            const sl_view w = r.view(world_view(0.0f));
            const sl_xform char_xf[1] = {r.place(xid(800), 0.0f, 0.0f, -10.0f)};
            sl_draw_desc ch = draw_of(body, opaque, char_xf, 1);
            ch.cls = SL_DRAW_CLASS_CHARACTER;
            r.draw_at(0, w, ch);
            const sl_xform comp_xf[1] = {r.place(xid(801), 0.5f, 0.4f + 0.05f * static_cast<float>(tick), -10.0f)};
            r.draw_at(1, w, draw_of(companion, opaque, comp_xf, 1));
            r.submit();
            if (tick == 1) {
                REQUIRE(r.f->classes.size() >= size_t{2});
                CHECK_EQ(r.f->classes[1].cls, SL_DRAW_CLASS_WORLD);
            }
        }
        classes_want(classes_want_shadows, false);
    }
    // Opt-in (companion_shadow_reach = 1.5): compact moving companion near a character promotes to CHARACTER.
    {
        Scene scene("classes_companion_character", "GAFE01", 0.0f, 1.5f);
        classes_want(classes_want_shadows, true);
        const sl_mesh body = make_mesh(cube_desc());
        sl_mesh_desc small_desc = cube_desc();
        small_desc.vertices = small_verts;
        const sl_mesh companion = make_mesh(small_desc);
        const sl_material opaque = make_material(SL_BLEND_OPAQUE);

        for (uint32_t tick = 0; tick <= 1; ++tick) {
            Recorder r;
            const sl_view w = r.view(world_view(0.0f));
            const sl_xform char_xf[1] = {r.place(xid(800), 0.0f, 0.0f, -10.0f)};
            sl_draw_desc ch = draw_of(body, opaque, char_xf, 1);
            ch.cls = SL_DRAW_CLASS_CHARACTER;
            r.draw_at(0, w, ch);
            // Hovering unlit companion right beside the character's shoulder.
            const sl_xform comp_xf[1] = {r.place(xid(801), 0.5f, 0.4f + 0.05f * static_cast<float>(tick), -10.0f)};
            r.draw_at(1, w, draw_of(companion, opaque, comp_xf, 1));
            // Distant moving world object stays world.
            const sl_xform far_xf[1] = {r.place(xid(802), 20.0f + 0.1f * static_cast<float>(tick), 0.0f, -10.0f)};
            r.draw_at(2, w, draw_of(companion, opaque, far_xf, 1));
            r.submit();
            if (tick == 0)
                continue;
            REQUIRE(r.f->classes.size() >= size_t{3});
            CHECK_EQ(r.f->classes[0].cls, SL_DRAW_CLASS_CHARACTER);
            CHECK_EQ(r.f->classes[1].cls, SL_DRAW_CLASS_CHARACTER);
            CHECK((r.f->classes[1].flags & SL_DRAW_CASTS_SHADOWS) != 0);
            CHECK_EQ(r.f->classes[2].cls, SL_DRAW_CLASS_WORLD);
        }
        classes_want(classes_want_shadows, false);
    }
}

TEST_CASE("classes: overhead moving world objects keep casting shadows") {
    Scene scene("classes_overhead_ships", "GAFE01", 10.0f);
    classes_want(classes_want_shadows, true);
    const sl_mesh ship = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);

    for (uint32_t tick = 0; tick <= 2; ++tick) {
        Recorder r;
        // Tick 2 moves the camera by the exact same delta as the ship (simulating coincidental camera-matched pan):
        // once the ship has proven independent world travel (free_moved), it must keep casting and stay sky_casts.
        const float cam_x = tick == 2 ? 5.0f : 0.0f;
        const sl_view w = r.view(world_view(cam_x));
        // Overhead flying ship moving well above the camera deck (10 meters above camera).
        const sl_xform ship_xf[1] = {r.place(xid(810), 5.0f * static_cast<float>(tick), 100.0f, -20.0f)};
        r.draw_at(0, w, draw_of(ship, opaque, ship_xf, 1));
        r.submit();
        if (tick == 0)
            continue;
        REQUIRE(r.f->classes.size() >= size_t{1});
        CHECK_EQ(r.f->classes[0].cls, SL_DRAW_CLASS_WORLD);
        CHECK((r.f->classes[0].flags & SL_DRAW_CASTS_SHADOWS) != 0);
        CHECK_EQ(r.f->classes[0].sky_casts, uint8_t{1});
    }
    classes_want(classes_want_shadows, false);
}

TEST_CASE("classes: wide and elongated glows emit lights and upright effects get soft_particle") {
    Scene scene("classes_wide_glows_and_soft_effects", "GAFE01", 10.0f);
    classes_want(classes_want_lights, true);
    classes_want(classes_want_shadows, true);
    // Elongated laser fence beam (60u wide x 4u tall x 4u deep) — wider than a single 40u reach.
    const float beam_verts[8][3] = {
        {-30.0f, -2.0f, -2.0f}, {30.0f, -2.0f, -2.0f}, {-30.0f, 2.0f, -2.0f}, {30.0f, 2.0f, -2.0f},
        {-30.0f, -2.0f, 2.0f},  {30.0f, -2.0f, 2.0f},  {-30.0f, 2.0f, 2.0f},  {30.0f, 2.0f, 2.0f},
    };
    sl_mesh_desc beam_desc = cube_desc();
    beam_desc.vertices = beam_verts;
    const sl_mesh beam = make_mesh(beam_desc);
    const sl_mesh flat = make_mesh(square_desc(flat_square_vertices));
    const sl_material add_mat = make_material(SL_BLEND_ADD, SL_MATERIAL_NO_DEPTH_WRITE);
    const sl_material alpha_mat = make_material(SL_BLEND_ALPHA, SL_MATERIAL_NO_DEPTH_WRITE);
    const uint8_t orange[4] = {255, 110, 20, 255};
    const sl_texture glow_tex = make_texels(orange, 1);
    const sl_texture_binding glow_bind[1] = {binding(glow_tex)};

    for (uint32_t tick = 0; tick <= 1; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_xform beam_xf[1] = {r.place(xid(820), 0.0f, 5.0f, -25.0f)};
        const sl_xform scroll[1] = {r.place(xid(821), 0.2f * static_cast<float>(tick), 0.0f, 0.0f, SL_XFORM_LERP)};
        // 0: elongated scrolling additive laser beam -> 3 lights along its long axis.
        sl_draw_desc d0 = draw_of(beam, add_mat, beam_xf, 1);
        d0.textures = glow_bind;
        d0.texture_count = 1;
        d0.texture_xforms = scroll;
        d0.texture_xform_count = 1;
        r.draw_at(0, w, d0);
        // 1: upright additive moving fireball effect -> soft_particle == 1.
        const sl_xform fire_xf[1] = {r.place(xid(822), 2.0f * static_cast<float>(tick), 5.0f, -15.0f)};
        sl_draw_desc d1 = draw_of(make_mesh(cube_desc()), add_mat, fire_xf, 1);
        d1.cls = SL_DRAW_CLASS_EFFECT;
        r.draw_at(1, w, d1);
        // 2: floor-flat level effect -> soft_particle == 0 (never fades out against the floor it sits on).
        const sl_xform floor_xf[1] = {r.place(xid(823), 0.0f, 0.0f, -15.0f)};
        sl_draw_desc d2 = draw_of(flat, alpha_mat, floor_xf, 1);
        d2.cls = SL_DRAW_CLASS_EFFECT;
        r.draw_at(2, w, d2);
        // 3: frame-mesh flat ground decal (blood/oil pool) -> receives shadows, soft_particle == 0.
        sl_mesh_desc decal_desc = square_desc(flat_square_vertices);
        const sl_mesh decal_mesh = sl_frame_mesh(r.f, xid(824), &decal_desc);
        sl_draw_desc d3 = draw_of(decal_mesh, alpha_mat, floor_xf, 1);
        r.draw_at(3, w, d3);
        r.submit();
        if (tick == 0)
            continue;
        REQUIRE(r.f->classes.size() >= size_t{4});
        CHECK((r.f->classes[0].flags & SL_DRAW_GIVES_LIGHT) != 0);
        CHECK_EQ(r.f->classes[1].soft_particle, uint8_t{1});
        CHECK_EQ(r.f->classes[2].soft_particle, uint8_t{0});
        CHECK_EQ(r.f->classes[3].cls, SL_DRAW_CLASS_EFFECT);
        CHECK((r.f->classes[3].flags & SL_DRAW_RECEIVES_SHADOWS) != 0);
        CHECK_EQ(r.f->classes[3].soft_particle, uint8_t{0});
        // Laser beam emits 3 taps along its 60u span.
        CHECK(r.f->given_lights.size() >= size_t{3});
    }
    classes_want(classes_want_shadows, false);
    classes_want(classes_want_lights, false);
}

TEST_CASE("classes: static unfogged teleporter glows, lit vivid effects, and distinct fixed hues") {
    Scene scene("classes_teleporter_and_rico_lights", "GAFE01", 10.0f);
    classes_want(classes_want_lights, true);
    const sl_mesh quad = make_mesh(square_desc(upright_square_vertices));
    const sl_material m_warp = glow_material(SL_FOG_NONE);
    // Lit alpha-blended combiner material (Rico message cone effect with GX lighting enabled).
    sl_combiner_desc comb_lit{};
    comb_lit.stage_count = 1;
    comb_lit.stages[0].color = {SL_CC_ZERO, SL_CC_TEXC,    SL_CC_RASC, SL_CC_ZERO, SL_TEV_ADD,
                                SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    comb_lit.stages[0].alpha = {SL_CA_ZERO, SL_CA_TEXA,    SL_CA_RASA, SL_CA_ZERO, SL_TEV_ADD,
                                SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    comb_lit.stages[0].texture = 0;
    comb_lit.stages[0].texcoord = 0;
    comb_lit.stages[0].channel = SL_COLOR0A0;
    for (uint8_t t = 0; t < 4; ++t)
        for (uint8_t ch = 0; ch < 4; ++ch)
            comb_lit.swap[t][ch] = ch;
    comb_lit.channel_count = 1;
    comb_lit.lighting[0].lit = 1;
    comb_lit.lighting[0].material_source = comb_lit.lighting[2].material_source = SL_CHANNEL_FROM_VERTEX;
    comb_lit.fog = SL_FOG_NONE;
    sl_material_desc alpha_lit{};
    alpha_lit.blend = SL_BLEND_ALPHA;
    alpha_lit.cull = SL_CULL_NONE;
    alpha_lit.flags = no_depth_write;
    alpha_lit.combiner = &comb_lit;
    const sl_material m_rico = sl_material_create(&alpha_lit);

    const uint8_t cyan[4] = {40, 235, 255, 255};
    const uint8_t gold[4] = {255, 220, 30, 255};
    const sl_texture t_cyan = make_texels(cyan, 1);
    const sl_texture t_gold = make_texels(gold, 1);
    const sl_texture_binding b_cyan[1] = {binding(t_cyan)};
    const sl_texture_binding b_gold[1] = {binding(t_gold)};

    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const sl_xform xf0[1] = {r.place(xid(840), 0.0f, 5.0f, -20.0f)};
    sl_draw_desc d_warp = draw_of(quad, m_warp, xf0, 1);
    d_warp.cls = SL_DRAW_CLASS_WORLD;
    d_warp.textures = b_cyan;
    d_warp.texture_count = 1;
    r.draw_at(0, w, d_warp);

    const sl_xform xf1[1] = {r.place(xid(841), 15.0f, 5.0f, -20.0f)};
    sl_draw_desc d_rico = draw_of(quad, m_rico, xf1, 1);
    d_rico.cls = SL_DRAW_CLASS_EFFECT;
    d_rico.textures = b_gold;
    d_rico.texture_count = 1;
    r.draw_at(1, w, d_rico);
    r.submit();

    REQUIRE(r.f->classes.size() >= size_t{2});
    CHECK((r.f->classes[0].flags & SL_DRAW_GIVES_LIGHT) != 0);
    CHECK((r.f->classes[1].flags & SL_DRAW_GIVES_LIGHT) != 0);
    CHECK_EQ(r.f->given_lights.size(), size_t{2});

    // Adjacent fixed map fixtures of contrasting hues stay distinct in merge_lights instead of averaging to white.
    using sonar::render::merge_lights;
    using sonar::render::PlacedLight;
    sonar::Vector<PlacedLight> fixed_pair;
    REQUIRE(
        fixed_pair.push_back(PlacedLight{{0.0f, 0.0f, 0.0f}, 110.0f, {0.05f, 0.70f, 0.72f}, 1.0f, 0, 1.0f, 0, 2.0f}));
    REQUIRE(
        fixed_pair.push_back(PlacedLight{{20.0f, 0.0f, 0.0f}, 110.0f, {0.72f, 0.45f, 0.02f}, 1.0f, 0, 1.0f, 0, 2.0f}));
    merge_lights(fixed_pair);
    CHECK_EQ(fixed_pair.size(), size_t{2});
    classes_want(classes_want_lights, false);
}

TEST_CASE("classes: improved effects classify archetypes and emit universal dynamic effect lights") {
    using sonar::render::classes_want_improved_effects;
    using sonar::render::effect_fx_emissive;
    using sonar::render::effect_fx_none;
    using sonar::render::effect_fx_streak;
    using sonar::render::effect_fx_volumetric;
    Scene scene("classes_improved_effects", "GAFE01", 10.0f);
    // Only improved_effects on (added_lights off): dynamic effects emit lights, static world lamps do not.
    classes_want(classes_want_improved_effects, true);

    const sl_mesh quad = make_mesh(square_desc(upright_square_vertices));
    // Elongated 18u photon blade (1.8m at world_meter=10): aspect ratio > 2.2x.
    const float blade_verts[8][3] = {
        {-9.0f, -0.5f, -0.5f}, {9.0f, -0.5f, -0.5f}, {-9.0f, 0.5f, -0.5f}, {9.0f, 0.5f, -0.5f},
        {-9.0f, -0.5f, 0.5f},  {9.0f, -0.5f, 0.5f},  {-9.0f, 0.5f, 0.5f},  {9.0f, 0.5f, 0.5f},
    };
    sl_mesh_desc blade_desc = cube_desc();
    blade_desc.vertices = blade_verts;
    const sl_mesh blade = make_mesh(blade_desc);

    const sl_material add_mat = make_material(SL_BLEND_ADD, SL_MATERIAL_NO_DEPTH_WRITE);
    const sl_material alpha_mat = make_material(SL_BLEND_ALPHA, SL_MATERIAL_NO_DEPTH_WRITE);
    const sl_material world_lamp = glow_material(SL_FOG_LINEAR);
    // Lit blended combiner material (photon sword blade with GX lighting enabled).
    sl_combiner_desc comb_lit{};
    comb_lit.stage_count = 1;
    comb_lit.stages[0].color = {SL_CC_ZERO, SL_CC_TEXC,    SL_CC_RASC, SL_CC_ZERO, SL_TEV_ADD,
                                SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    comb_lit.stages[0].alpha = {SL_CA_ZERO, SL_CA_TEXA,    SL_CA_RASA, SL_CA_ZERO, SL_TEV_ADD,
                                SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    comb_lit.stages[0].texture = 0;
    comb_lit.stages[0].texcoord = 0;
    comb_lit.stages[0].channel = SL_COLOR0A0;
    for (uint8_t t = 0; t < 4; ++t)
        for (uint8_t ch = 0; ch < 4; ++ch)
            comb_lit.swap[t][ch] = ch;
    comb_lit.channel_count = 1;
    comb_lit.lighting[0].lit = 1;
    comb_lit.lighting[0].material_source = comb_lit.lighting[2].material_source = SL_CHANNEL_FROM_VERTEX;
    comb_lit.fog = SL_FOG_NONE;
    sl_material_desc md_blade{};
    md_blade.blend = SL_BLEND_ALPHA;
    md_blade.cull = SL_CULL_NONE;
    md_blade.flags = SL_MATERIAL_NO_DEPTH_WRITE;
    md_blade.combiner = &comb_lit;
    const sl_material blade_mat = sl_material_create(&md_blade);
    REQUIRE(blade_mat.id != 0);

    const uint8_t fire_px[4] = {255, 110, 20, 255};
    const uint8_t smoke_px[4] = {120, 120, 125, 200};
    const uint8_t flash_px[4] = {255, 250, 245, 255};
    const uint8_t green_px[4] = {30, 255, 90, 255};
    const sl_texture_binding b_fire[1] = {binding(make_texels(fire_px, 1))};
    const sl_texture_binding b_smoke[1] = {binding(make_texels(smoke_px, 1))};
    const sl_texture_binding b_flash[1] = {binding(make_texels(flash_px, 1))};
    const sl_texture_binding b_green[1] = {binding(make_texels(green_px, 1))};

    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const sl_xform xf0[1] = {r.place(xid(900), 0.0f, 5.0f, -20.0f)};
    const sl_xform xf1[1] = {r.place(xid(901), 15.0f, 5.0f, -20.0f)};
    const sl_xform xf2[1] = {r.place(xid(902), 30.0f, 5.0f, -20.0f)};
    const sl_xform xf3[1] = {r.place(xid(903), 45.0f, 5.0f, -20.0f)};
    const sl_xform xf4[1] = {r.place(xid(904), -15.0f, 5.0f, -20.0f)};
    const sl_xform xf5[1] = {r.place(xid(905), -30.0f, 5.0f, -20.0f)};
    const sl_xform xf6[1] = {r.place(xid(906), -45.0f, 5.0f, -20.0f)};

    // 0: textured additive fireball -> emissive + light.
    sl_draw_desc d0 = draw_of(quad, add_mat, xf0, 1);
    d0.cls = SL_DRAW_CLASS_EFFECT;
    d0.textures = b_fire;
    d0.texture_count = 1;
    r.draw_at(0, w, d0);

    // 1: textured alpha-blended smoke -> volumetric, no light.
    sl_draw_desc d1 = draw_of(quad, alpha_mat, xf1, 1);
    d1.cls = SL_DRAW_CLASS_EFFECT;
    d1.textures = b_smoke;
    d1.texture_count = 1;
    r.draw_at(1, w, d1);

    // 2: untextured grey rain streak -> streak, no light.
    sl_draw_desc d2 = draw_of(quad, add_mat, xf2, 1);
    d2.cls = SL_DRAW_CLASS_EFFECT;
    d2.color = {0.75f, 0.78f, 0.80f, 0.6f};
    r.draw_at(2, w, d2);

    // 3: untextured vivid cyan photon sword trail -> streak + light.
    sl_draw_desc d3 = draw_of(quad, alpha_mat, xf3, 1);
    d3.cls = SL_DRAW_CLASS_EFFECT;
    d3.color = {0.1f, 0.85f, 1.0f, 0.9f};
    r.draw_at(3, w, d3);

    // 4: lit vivid green character photon sword blade (elongated 18u) -> emissive + 3 capsule lights.
    sl_draw_desc d4 = draw_of(blade, blade_mat, xf4, 1);
    d4.cls = SL_DRAW_CLASS_CHARACTER;
    d4.textures = b_green;
    d4.texture_count = 1;
    r.draw_at(4, w, d4);

    // 5: white-hot textured additive explosion flash -> emissive + flash light.
    sl_draw_desc d5 = draw_of(quad, add_mat, xf5, 1);
    d5.cls = SL_DRAW_CLASS_EFFECT;
    d5.textures = b_flash;
    d5.texture_count = 1;
    r.draw_at(5, w, d5);

    // 6: static world map lamp -> NOT emitted when only improved_effects is on (added_lights off).
    sl_draw_desc d6 = draw_of(quad, world_lamp, xf6, 1);
    d6.cls = SL_DRAW_CLASS_WORLD;
    d6.textures = b_fire;
    d6.texture_count = 1;
    r.draw_at(6, w, d6);

    // 7: subtractive dark-magic effect -> volumetric (no bright light emitted).
    sl_material_desc md_sub{};
    md_sub.blend = SL_BLEND_CUSTOM;
    md_sub.blend_equation = {SL_BLEND_OP_SUBTRACT, SL_BLEND_FACTOR_SRC_ALPHA, SL_BLEND_FACTOR_ONE,
                             SL_BLEND_OP_ADD,      SL_BLEND_FACTOR_ONE,       SL_BLEND_FACTOR_ONE};
    md_sub.cull = SL_CULL_NONE;
    md_sub.flags = SL_MATERIAL_NO_DEPTH_WRITE;
    const sl_material sub_mat = sl_material_create(&md_sub);
    REQUIRE(sub_mat.id != 0);
    const sl_xform xf7[1] = {r.place(xid(907), 60.0f, 5.0f, -20.0f)};
    sl_draw_desc d7 = draw_of(quad, sub_mat, xf7, 1);
    d7.cls = SL_DRAW_CLASS_EFFECT;
    d7.textures = b_fire;
    d7.texture_count = 1;
    r.draw_at(7, w, d7);

    r.submit();
    REQUIRE(r.f->classes.size() >= size_t{8});
    CHECK_EQ(r.f->classes[0].effect_fx, effect_fx_emissive);
    CHECK((r.f->classes[0].flags & SL_DRAW_GIVES_LIGHT) != 0);
    CHECK_EQ(r.f->classes[1].effect_fx, effect_fx_volumetric);
    CHECK((r.f->classes[1].flags & SL_DRAW_GIVES_LIGHT) == 0);
    CHECK_EQ(r.f->classes[2].effect_fx, effect_fx_streak);
    CHECK_EQ(r.f->classes[3].effect_fx, effect_fx_streak);
    CHECK((r.f->classes[3].flags & SL_DRAW_GIVES_LIGHT) != 0);
    CHECK_EQ(r.f->classes[4].effect_fx, effect_fx_emissive);
    CHECK((r.f->classes[4].flags & SL_DRAW_GIVES_LIGHT) != 0);
    CHECK_EQ(r.f->classes[5].effect_fx, effect_fx_emissive);
    CHECK_EQ(r.f->classes[6].effect_fx, effect_fx_none);
    CHECK_EQ(r.f->classes[7].effect_fx, effect_fx_volumetric);
    CHECK((r.f->classes[7].flags & SL_DRAW_GIVES_LIGHT) == 0);
    // Count emitted lights per draw: fireball (1) + cyan trail (1) + elongated blade (3) + white-hot flash (1) = 6;
    // smoke (0), grey rain (0), static world lamp (0), subtractive dark magic (0).
    uint32_t by_draw[8] = {};
    for (const sonar::render::FrameLight& l : r.f->given_lights)
        if (l.draw < 8)
            ++by_draw[l.draw];
    CHECK_EQ(by_draw[0], 1u);
    CHECK_EQ(by_draw[1], 0u);
    CHECK_EQ(by_draw[2], 0u);
    CHECK_EQ(by_draw[3], 1u);
    CHECK_EQ(by_draw[4], 3u);
    CHECK_EQ(by_draw[5], 1u);
    CHECK_EQ(by_draw[6], 0u);
    CHECK_EQ(by_draw[7], 0u);
    classes_want(classes_want_improved_effects, false);
}

TEST_CASE("classes: giant camera-enclosing unfogged sky shell promotes cleanly to SL_DRAW_CLASS_SKY") {
    Scene scene("classes_sky_shell", "GAFE01", 10.0f);
    // A giant 3000-unit static dome enclosing the camera with SL_FOG_NONE (like a space station starfield dome).
    const float dome_verts[6 * 3] = {
        -1500.0f, -1500.0f, -1500.0f, 1500.0f, -1500.0f, -1500.0f, 0.0f, 1500.0f, -1500.0f,
        -1500.0f, -1500.0f, 1500.0f,  1500.0f, -1500.0f, 1500.0f,  0.0f, 1500.0f, 1500.0f,
    };
    const sl_vertex_attribute attr = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    sl_mesh_desc md{};
    md.primitive = SL_PRIMITIVE_TRIANGLES;
    md.vertex_count = 6;
    md.vertex_stride = 3 * sizeof(float);
    md.attributes = &attr;
    md.attribute_count = 1;
    md.vertices = dome_verts;
    const sl_mesh dome = make_mesh(md);

    sl_combiner_desc comb{};
    comb.stage_count = 1;
    comb.stages[0].color = {SL_CC_ZERO, SL_CC_TEXC,    SL_CC_RASC, SL_CC_ZERO, SL_TEV_ADD,
                            SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    comb.stages[0].alpha = {SL_CA_ZERO, SL_CA_TEXA,    SL_CA_RASA, SL_CA_ZERO, SL_TEV_ADD,
                            SL_TB_ZERO, SL_CS_SCALE_1, 1,          SL_TEVPREV};
    comb.stages[0].texture = 0;
    comb.stages[0].texcoord = 0;
    comb.stages[0].channel = SL_COLOR0A0;
    for (uint8_t t = 0; t < 4; ++t)
        for (uint8_t ch = 0; ch < 4; ++ch)
            comb.swap[t][ch] = ch;
    comb.channel_count = 1;
    comb.lighting[0].material_source = comb.lighting[2].material_source = SL_CHANNEL_FROM_VERTEX;
    comb.fog = SL_FOG_NONE;
    sl_material_desc matd{};
    matd.blend = SL_BLEND_OPAQUE;
    matd.combiner = &comb;
    const sl_material sky_mat = sl_material_create(&matd);
    REQUIRE(sky_mat.id != 0);

    const uint8_t texels[16] = {200, 200, 200, 255, 40, 40, 40, 255, 200, 200, 200, 255, 40, 40, 40, 255};
    const sl_texture_binding bind[1] = {binding(make_texels(texels, 2))};

    Recorder r;
    const sl_view w = r.view(world_view(0.0f));
    const sl_xform xf[1] = {r.place(xid(950), 0.0f, 0.0f, 0.0f)};
    sl_draw_desc d = draw_of(dome, sky_mat, xf, 1);
    d.cls = SL_DRAW_CLASS_WORLD;
    d.textures = bind;
    d.texture_count = 1;
    r.draw_at(0, w, d);
    classes_want(classes_want_page, true);
    r.submit();
    classes_want(classes_want_page, false);
    REQUIRE(r.f->classes.size() >= size_t{1});
    CHECK_EQ(r.f->classes[0].cls, SL_DRAW_CLASS_SKY);
    CHECK((r.f->classes[0].flags & SL_DRAW_CASTS_SHADOWS) == 0);
    CHECK((r.f->classes[0].flags & SL_DRAW_RECEIVES_SHADOWS) == 0);
    CHECK((r.f->classes[0].flags & SL_DRAW_REFLECTIVE) == 0);
    CHECK((r.f->classes[0].flags & SL_DRAW_GIVES_LIGHT) == 0);
    CHECK_EQ(r.f->classes[0].occludes, uint8_t{0});
}

TEST_CASE("classes: Stage 3C effect light clustering, host dedup, temporal smoothing, hints, and reflection proxies") {
    Scene scene("classes_stage3c_effects", "GAFE01", 10.0f);
    classes_want(sonar::render::classes_want_improved_effects, true);
    classes_want(sonar::render::classes_want_reflections, true);

    static const float quad_verts[6 * 3] = {
        -2.0f, -2.0f, 0.0f, 2.0f, -2.0f, 0.0f, 2.0f,  2.0f, 0.0f,
        -2.0f, -2.0f, 0.0f, 2.0f, 2.0f,  0.0f, -2.0f, 2.0f, 0.0f,
    };
    const sl_vertex_attribute attr = {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0};
    sl_mesh_desc qd{};
    qd.primitive = SL_PRIMITIVE_TRIANGLES;
    qd.vertex_count = 6;
    qd.vertex_stride = 3 * sizeof(float);
    qd.attributes = &attr;
    qd.attribute_count = 1;
    qd.vertices = quad_verts;
    const sl_mesh quad = make_mesh(qd);

    sl_material_desc md_add{};
    md_add.blend = SL_BLEND_ADD;
    md_add.cull = SL_CULL_NONE;
    md_add.flags = SL_MATERIAL_NO_DEPTH_WRITE;
    const sl_material add_mat = sl_material_create(&md_add);
    REQUIRE(add_mat.id != 0);

    const uint8_t white_px[4] = {255, 255, 255, 255};
    const uint8_t fire_px[4] = {255, 110, 20, 255};
    const sl_texture_binding b_white[1] = {binding(make_texels(white_px, 1))};
    const sl_texture_binding b_fire[1] = {binding(make_texels(fire_px, 1))};

    // Frame 1: 3 overlapping fireballs at (0, 5, -20) should cluster into 1 light with summed emission > single sprite,
    // plus a 4th fireball with SL_DRAW_EFFECT_SCATTERING at (40, 5, -20) that emits neither light nor proxy.
    float single_peak = 0.0f;
    {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_xform xf0[1] = {r.place(xid(960), 0.0f, 5.0f, -20.0f)};
        sl_draw_desc d0 = draw_of(quad, add_mat, xf0, 1);
        d0.cls = SL_DRAW_CLASS_EFFECT;
        d0.textures = b_fire;
        d0.texture_count = 1;
        r.draw_at(0, w, d0);
        r.submit();
        REQUIRE_EQ(r.f->given_lights.size(), size_t{1});
        single_peak =
            std::max({r.f->given_lights[0].color[0], r.f->given_lights[0].color[1], r.f->given_lights[0].color[2]});
        // Flat retained billboard quad emits a non-degenerate reflection proxy with half[2] >= min floor.
        REQUIRE_EQ(r.f->effect_reflectors.size(), size_t{1});
        CHECK(r.f->effect_reflectors[0].half[2] > 0.5f);
    }

    // Frame 2 (same camera -> temporally matched): 3 overlapping fireballs cluster into 1 brighter smoothed light;
    // scattering-hinted fireball emits 0 lights and 0 proxies.
    float cluster_peak = 0.0f;
    {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_xform xf0[1] = {r.place(xid(961), 0.0f, 5.0f, -20.0f)};
        const sl_xform xf1[1] = {r.place(xid(962), 1.0f, 5.0f, -20.0f)};
        const sl_xform xf2[1] = {r.place(xid(963), -1.0f, 5.0f, -20.0f)};
        const sl_xform xf3[1] = {r.place(xid(964), 40.0f, 5.0f, -20.0f)};
        for (uint32_t k = 0; k < 3; ++k) {
            sl_draw_desc d = draw_of(quad, add_mat, k == 0 ? xf0 : (k == 1 ? xf1 : xf2), 1);
            d.cls = SL_DRAW_CLASS_EFFECT;
            d.textures = b_fire;
            d.texture_count = 1;
            r.draw_at(k, w, d);
        }
        sl_draw_desc d_scat = draw_of(quad, add_mat, xf3, 1);
        d_scat.cls = SL_DRAW_CLASS_EFFECT;
        d_scat.flags = SL_DRAW_EFFECT_SCATTERING;
        d_scat.textures = b_fire;
        d_scat.texture_count = 1;
        r.draw_at(3, w, d_scat);
        r.submit();
        REQUIRE_EQ(r.f->given_lights.size(), size_t{1});
        cluster_peak =
            std::max({r.f->given_lights[0].color[0], r.f->given_lights[0].color[1], r.f->given_lights[0].color[2]});
        CHECK(cluster_peak > single_peak * 1.25f);
        CHECK_EQ(r.f->effect_reflectors.size(), size_t{3});
    }

    // Frame 3: Fireballs extinguished (no draws) -> smooth temporal decay trail lingers at ~0.62x instead of popping.
    {
        Recorder r;
        (void)r.view(world_view(0.0f));
        r.submit();
        REQUIRE_EQ(r.f->given_lights.size(), size_t{1});
        const float decay_peak =
            std::max({r.f->given_lights[0].color[0], r.f->given_lights[0].color[1], r.f->given_lights[0].color[2]});
        CHECK_NEAR(decay_peak, cluster_peak * 0.62f, 0.02f);
        CHECK(r.f->effect_reflectors.empty());
    }

    // Frame 4a (added_lights OFF, improved_effects ON): host scene lights (SL_SCENE_LIGHT_*) and static world fixtures
    // are skipped; host-light dedup is inactive so both draw 0 and draw 1 emit engine effect cluster lights.
    {
        Recorder r;
        const sl_view w = r.view(world_view(500.0f)); // camera cut resets prior decay trail
        sl_scene_light_desc host_world{};
        host_world.position = {0.0f, 5.0f, -20.0f};
        host_world.radius = 25.0f;
        host_world.color = {1.0f, 0.5f, 0.1f};
        REQUIRE_EQ(sl_frame_scene_light(r.f, w, &host_world), SL_OK);

        const sl_xform xf_a[1] = {r.place(xid(970), 2.0f, 5.0f, -20.0f)};
        sl_draw_desc da = draw_of(quad, add_mat, xf_a, 1);
        da.cls = SL_DRAW_CLASS_EFFECT;
        da.textures = b_fire;
        da.texture_count = 1;
        r.draw_at(0, w, da);

        const sl_xform xf_b[1] = {r.place(xid(971), 50.0f, 5.0f, -20.0f)};
        sl_draw_desc db = draw_of(quad, add_mat, xf_b, 1);
        db.cls = SL_DRAW_CLASS_EFFECT;
        db.textures = b_white;
        db.texture_count = 1;
        db.color = {1.0f, 0.4f, 0.05f, 1.0f};
        r.draw_at(1, w, db);

        const sl_xform xf_w[1] = {r.place(xid(974), -40.0f, 5.0f, -20.0f)};
        sl_draw_desc dw = draw_of(quad, add_mat, xf_w, 1);
        dw.cls = SL_DRAW_CLASS_WORLD;
        dw.flags = SL_DRAW_GIVES_LIGHT;
        dw.textures = b_fire;
        dw.texture_count = 1;
        r.draw_at(2, w, dw);

        r.submit();
        uint32_t engine_draw0 = 0, engine_draw1 = 0, world_draw2 = 0, host_lights = 0;
        for (const sonar::render::FrameLight& l : r.f->given_lights) {
            if (l.draw == 0)
                ++engine_draw0;
            else if (l.draw == 1)
                ++engine_draw1;
            else if (l.draw == 2)
                ++world_draw2;
            else if (l.draw == UINT32_MAX)
                ++host_lights;
        }
        CHECK_EQ(engine_draw0, 1u);
        CHECK_EQ(engine_draw1, 1u);
        CHECK_EQ(world_draw2, 0u);
        CHECK_EQ(host_lights, 0u);
    }

    // Frame 4b (added_lights ON, improved_effects ON): host-supplied world scene light (SL_SCENE_LIGHT_OWNER_ONLY == 0)
    // at (0, 5, -20) is emitted and suppresses overlapping engine effect cluster, while an owner-only scene light at
    // (50, 5, -20) does NOT suppress draw 1's effect cluster, and the static world fixture IS emitted.
    classes_want(sonar::render::classes_want_lights, true);
    {
        Recorder r;
        const sl_view w = r.view(world_view(900.0f)); // camera cut resets prior decay trail
        sl_scene_light_desc host_world{};
        host_world.position = {0.0f, 5.0f, -20.0f};
        host_world.radius = 25.0f;
        host_world.color = {1.0f, 0.5f, 0.1f};
        REQUIRE_EQ(sl_frame_scene_light(r.f, w, &host_world), SL_OK);

        sl_owner_begin_keyed(r.f, 700);
        sl_scene_light_desc host_owner{};
        host_owner.position = {50.0f, 5.0f, -20.0f};
        host_owner.radius = 25.0f;
        host_owner.color = {0.2f, 0.5f, 1.0f};
        host_owner.flags = SL_SCENE_LIGHT_OWNER_ONLY;
        REQUIRE_EQ(sl_frame_scene_light(r.f, w, &host_owner), SL_OK);
        sl_owner_end(r.f);

        const sl_xform xf_a[1] = {r.place(xid(970), 2.0f, 5.0f, -20.0f)};
        sl_draw_desc da = draw_of(quad, add_mat, xf_a, 1);
        da.cls = SL_DRAW_CLASS_EFFECT;
        da.textures = b_fire;
        da.texture_count = 1;
        r.draw_at(0, w, da);

        const sl_xform xf_b[1] = {r.place(xid(971), 50.0f, 5.0f, -20.0f)};
        sl_draw_desc db = draw_of(quad, add_mat, xf_b, 1);
        db.cls = SL_DRAW_CLASS_EFFECT;
        db.textures = b_white;
        db.texture_count = 1;
        db.color = {1.0f, 0.4f, 0.05f, 1.0f};
        r.draw_at(1, w, db);

        const sl_xform xf_w[1] = {r.place(xid(974), -40.0f, 5.0f, -20.0f)};
        sl_draw_desc dw = draw_of(quad, add_mat, xf_w, 1);
        dw.cls = SL_DRAW_CLASS_WORLD;
        dw.flags = SL_DRAW_GIVES_LIGHT;
        dw.textures = b_fire;
        dw.texture_count = 1;
        r.draw_at(2, w, dw);

        r.submit();
        // Expect: host_world + host_owner + world fixture (draw 2) + engine cluster for draw 1 (draw 0 suppressed!).
        uint32_t engine_draw0 = 0, engine_draw1 = 0, world_draw2 = 0, host_lights = 0;
        for (const sonar::render::FrameLight& l : r.f->given_lights) {
            if (l.draw == 0)
                ++engine_draw0;
            else if (l.draw == 1)
                ++engine_draw1;
            else if (l.draw == 2)
                ++world_draw2;
            else if (l.draw == UINT32_MAX)
                ++host_lights;
        }
        CHECK_EQ(engine_draw0, 0u);
        CHECK_EQ(engine_draw1, 1u);
        CHECK_EQ(world_draw2, 1u);
        CHECK_EQ(host_lights, 2u);
        // Check that draw 1's reflector carries tint separate from white texture.
        bool saw_draw1_proxy = false;
        for (const sonar::render::FrameEffectReflector& er : r.f->effect_reflectors) {
            if (er.draw == 1) {
                saw_draw1_proxy = true;
                CHECK((er.tint & 255u) > 200u);
                CHECK(((er.tint >> 16) & 255u) < 40u);
            }
        }
        CHECK(saw_draw1_proxy);
    }

    // 5. Orthogonal 4-state live toggle transitions reset decaying history cleanly on each half independently.
    {
        // Seed BOTH a moving world fixture light (kept_lights) and an effect cluster light (kept_effect_lights).
        {
            Recorder r_seed;
            sl_frame_snap_all(r_seed.f);
            const sl_view w_seed = r_seed.view(world_view(900.0f));
            const sl_xform xf_e[1] = {r_seed.place(xid(972), 10.0f, 5.0f, -20.0f)};
            sl_draw_desc de = draw_of(quad, add_mat, xf_e, 1);
            de.cls = SL_DRAW_CLASS_EFFECT;
            de.textures = b_fire;
            de.texture_count = 1;
            r_seed.draw_at(0, w_seed, de);
            const sl_xform xf_w[1] = {r_seed.place(xid(975), -40.0f, 5.0f, -20.0f)};
            sl_draw_desc dw = draw_of(quad, add_mat, xf_w, 1);
            dw.cls = SL_DRAW_CLASS_WORLD;
            dw.flags = SL_DRAW_GIVES_LIGHT;
            dw.textures = b_fire;
            dw.texture_count = 1;
            r_seed.draw_at(1, w_seed, dw);
            r_seed.submit();
            CHECK(!r_seed.f->effect_reflectors.empty());
            CHECK_EQ(r_seed.f->given_lights.size(), size_t{2});
        }

        // Toggle improved_effects OFF while added_lights stays ON: reflectors and effect cluster decay clear
        // immediately while world fixtures and host lights continue emitting cleanly.
        classes_want(sonar::render::classes_want_improved_effects, false);
        {
            Recorder r_added_only;
            const sl_view w_off = r_added_only.view(world_view(900.0f));
            const sl_xform xf_w[1] = {r_added_only.place(xid(975), -40.0f, 5.0f, -20.0f)};
            sl_draw_desc dw = draw_of(quad, add_mat, xf_w, 1);
            dw.cls = SL_DRAW_CLASS_WORLD;
            dw.flags = SL_DRAW_GIVES_LIGHT;
            dw.textures = b_fire;
            dw.texture_count = 1;
            r_added_only.draw_at(0, w_off, dw);
            r_added_only.submit();
            CHECK(r_added_only.f->effect_reflectors.empty());
            REQUIRE_EQ(r_added_only.f->given_lights.size(), size_t{1});
            CHECK_EQ(r_added_only.f->given_lights[0].draw, 0u);
        }

        // Toggle improved_effects ON and added_lights OFF: world fixtures and legacy kept_lights clear immediately
        // while emissive effect clusters and reflectors are restored cleanly.
        classes_want(sonar::render::classes_want_improved_effects, true);
        classes_want(sonar::render::classes_want_lights, false);
        {
            Recorder r_fx_only;
            const sl_view w_fx = r_fx_only.view(world_view(900.0f));
            const sl_xform xf_e[1] = {r_fx_only.place(xid(973), 10.0f, 5.0f, -20.0f)};
            sl_draw_desc de = draw_of(quad, add_mat, xf_e, 1);
            de.cls = SL_DRAW_CLASS_EFFECT;
            de.textures = b_fire;
            de.texture_count = 1;
            r_fx_only.draw_at(0, w_fx, de);
            const sl_xform xf_w[1] = {r_fx_only.place(xid(975), -40.0f, 5.0f, -20.0f)};
            sl_draw_desc dw = draw_of(quad, add_mat, xf_w, 1);
            dw.cls = SL_DRAW_CLASS_WORLD;
            dw.flags = SL_DRAW_GIVES_LIGHT;
            dw.textures = b_fire;
            dw.texture_count = 1;
            r_fx_only.draw_at(1, w_fx, dw);
            r_fx_only.submit();
            CHECK(!r_fx_only.f->effect_reflectors.empty());
            REQUIRE_EQ(r_fx_only.f->given_lights.size(), size_t{1});
            CHECK_EQ(r_fx_only.f->given_lights[0].draw, 0u);
        }

        // Toggle BOTH OFF: zero lights and zero effect reflectors.
        classes_want(sonar::render::classes_want_improved_effects, false);
        {
            Recorder r_off2;
            const sl_view w_off2 = r_off2.view(world_view(900.0f));
            const sl_xform xf[1] = {r_off2.place(xid(972), 10.0f, 5.0f, -20.0f)};
            sl_draw_desc d = draw_of(quad, add_mat, xf, 1);
            d.cls = SL_DRAW_CLASS_EFFECT;
            d.textures = b_fire;
            d.texture_count = 1;
            r_off2.draw_at(0, w_off2, d);
            r_off2.submit();
            CHECK(r_off2.f->effect_reflectors.empty());
            CHECK(r_off2.f->given_lights.empty());
        }
    }

    classes_want(sonar::render::classes_want_lights, false);
    classes_want(sonar::render::classes_want_improved_effects, false);
    classes_want(sonar::render::classes_want_reflections, false);
}

TEST_CASE("fade_lights preserves brightness across pre-scene view index shifts and LightsWriter clips behind boxes") {
    using sonar::render::light_cell_first_bits;
    using sonar::render::light_grid_x;
    using sonar::render::light_grid_y;
    using sonar::render::light_grid_z;
    using sonar::render::light_header_rows;
    using sonar::render::LightsWriter;
    using sonar::render::PlacedLight;

    Scene scene("classes_view_shift_fade");
    classes_want(classes_want_goldens | classes_want_lights, true);
    const sl_mesh cube = make_mesh(cube_desc());
    const sl_material add = make_material(SL_BLEND_ADD, no_depth_write);

    sl_view_desc main_view = world_view(0.0f);
    main_view.id = 0x5CE01u;
    sl_view_desc pre_hud = world_view(0.0f, SL_VIEW_2D);
    pre_hud.id = 0x2D01u;

    auto emit_frame = [&](bool with_pre_view) -> float {
        Recorder r;
        if (with_pre_view)
            (void)r.view(pre_hud);
        const sl_view w = r.view(main_view);
        const sl_xform xf[1] = {r.place(xid(990), 0.0f, 2.0f, -15.0f)};
        sl_draw_desc d = draw_of(cube, add, xf, 1);
        d.cls = SL_DRAW_CLASS_WORLD;
        d.flags = SL_DRAW_GIVES_LIGHT;
        d.color = {1.0f, 0.8f, 0.4f, 1.0f};
        r.draw_at(0, w, d);
        r.submit();
        REQUIRE_EQ(r.f->given_lights.size(), size_t{1});
        return r.f->given_lights[0].fade;
    };

    // Frame 1: fresh view starts at full brightness (fade = 1.0).
    CHECK_EQ(emit_frame(false), 1.0f);
    // Frame 2: inserting a pre-scene view shifts main_view from index 0 to index 1 while view.id stays stable;
    // the light must match its previous state and stay at fade = 1.0 without duplicating stale kept lights.
    CHECK_EQ(emit_frame(true), 1.0f);
    // Frame 3: removing the pre-scene view shifts main_view back to index 0; fade still stays 1.0.
    CHECK_EQ(emit_frame(false), 1.0f);

    // Near-plane clipping in LightsWriter: an off-screen light straddling w <= 0 must be culled completely, and a
    // left-side light straddling w <= 0 must only populate left-half X cells rather than all 16 columns.
    const sl_view_desc v = world_view(0.0f);
    PlacedLight lights[2] = {};
    // Light 0: center at (-350, 0, -50), reach 140 -> back corners have z = +90 (w = -90 < 0), and x in [-490, -210]
    // lies completely outside the 90-degree frustum (|x| <= w) at w <= 190.
    lights[0] = PlacedLight{{-350.0f, 0.0f, -50.0f}, 140.0f, {1.0f, 1.0f, 1.0f}, 0.0f, 0};
    // Light 1: center at (-145, 0, -50), reach 140 -> x_max = -5 < 0 (strictly left of screen center x = 0!), while
    // back corners straddle w < 0. Must populate some left cells and zero right-half cells (x >= light_grid_x / 2).
    lights[1] = PlacedLight{{-145.0f, 0.0f, -50.0f}, 140.0f, {1.0f, 1.0f, 1.0f}, 0.0f, 0};

    LightsWriter writer;
    REQUIRE(writer.write(lights, 2, &v, 1, false));
    const sonar::Vector<uint32_t>& words = writer.words();
    const uint32_t header = words[0];
    const uint32_t light_words = (header + light_header_rows) * 4u;
    const uint32_t cell_words = light_words + 2u * 8u + 2u;
    const uint32_t cell_count = light_grid_x * light_grid_y * light_grid_z;
    const uint32_t index_words = cell_words + cell_count;
    uint32_t left_hits = 0, right_hits = 0, offscreen_hits = 0;
    for (uint32_t cz = 0; cz < light_grid_z; ++cz) {
        for (uint32_t cy = 0; cy < light_grid_y; ++cy) {
            for (uint32_t cx = 0; cx < light_grid_x; ++cx) {
                const uint32_t cell = words[cell_words + (cz * light_grid_y + cy) * light_grid_x + cx];
                const uint32_t first = cell & ((1u << light_cell_first_bits) - 1u);
                const uint32_t cnt = cell >> light_cell_first_bits;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t place = first + k;
                    const uint32_t idx = (words[index_words + (place >> 2)] >> ((place & 3u) << 3)) & 0xFFu;
                    if (idx == 0u)
                        ++offscreen_hits;
                    else if (cx < light_grid_x / 2u)
                        ++left_hits;
                    else
                        ++right_hits;
                }
            }
        }
    }
    CHECK_EQ(offscreen_hits, 0u);
    CHECK(left_hits > 0u);
    CHECK_EQ(right_hits, 0u);
    classes_want(classes_want_goldens | classes_want_lights, false);
}

TEST_CASE("classes: static world far from origin stays static under float32 roundoff") {
    Scene scene("classes_distant_origin_static");
    classes_want(classes_want_shadows, true);
    const sl_mesh room = make_mesh(cube_desc());
    const sl_material opaque = make_material(SL_BLEND_OPAQUE);

    // At |t| = 10000, one float32 ULP is ~1.19e-3 (> moved_distance = 1e-3). Slight camera-induced wobble from
    // inverse(view) * modelview must not promote static prelit room geometry to moving shadow casters, while a
    // genuine move above the scale-aware tolerance must still cast.
    const float xs[4] = {-10000.0f, -10000.002f, -9999.998f, -9999.95f};
    for (int tick = 0; tick < 4; ++tick) {
        Recorder r;
        const sl_view w = r.view(world_view(0.0f));
        const sl_xform xf[1] = {r.place(xid(910), xs[tick])};
        r.draw_at(0, w, draw_of(room, opaque, xf, 1));
        r.submit();
        if (tick < 3) {
            CHECK_EQ(r.f->classes[0].flags & f_static, f_static);
            CHECK_EQ(r.f->classes[0].flags & f_casts, 0u);
        } else {
            CHECK_EQ(r.f->classes[0].flags & f_static, 0u);
            CHECK_EQ(r.f->classes[0].flags & f_casts, f_casts);
        }
    }
    classes_want(classes_want_shadows, false);
}
