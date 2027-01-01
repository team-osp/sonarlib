// SPDX-License-Identifier: GPL-3.0-or-later
// The render module through its C API (render.h): resources and deferred release, frame recording and its
// capacities, the null sink's checks and hashes, matching and blending by identity, the preparation's memo, and the
// two threads meeting only at submission. Also the GPU sink's texture conversions, which need no GPU.
#include "render/classes.hpp"
#include "render/dynamic_resolution.hpp"
#include "render/effects.hpp"
#include "render/place.hpp"
#include "render/render.hpp"
#include "render/sampler_key.hpp"
#include "render/texture_convert.hpp"
#include "render/texture_levels.hpp"

#include <sonar/dev/alloc.h>
#include <sonar/dev/render.h>
#include <sonar/log.h>
#include <sonar/base/math.hpp>
#include <sonar/render.h>
#include <sonar/settings.h>
#include <sonar/sonar.h>

#include "sl_test.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern "C" int sl_test_render_c(void);

namespace {

using sonar::Mat34;
using sonar::Mat44;
using sonar::Quat;
using sonar::Vec3;

constexpr float pi = 3.14159265f;

// sl_init and sl_render_init for one test case; sl_shutdown at its end.
class Library {
  public:
    explicit Library(sl_render_desc desc = hashing()) {
        sl_init_desc init{};
        init.app_name = "render-test";
        init.log_level = SL_LOG_ERROR; // the cases below provoke the sink's warnings on purpose
        init.flags = SL_INIT_NO_LOG_FILE;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        started_ = sl_render_init(&desc);
    }
    ~Library() { sl_shutdown(); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    sl_result started() const { return started_; }

    static sl_render_desc hashing() {
        sl_render_desc desc{};
        desc.flags = SL_RENDER_HASH_FRAMES;
        return desc;
    }

  private:
    sl_result started_;
};

const sl_vertex_attribute cube_attributes[] = {
    {SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
    {SL_VERTEX_NORMAL, SL_VERTEX_FLOAT3, 12},
};

sl_mesh_desc cube_desc() {
    sl_mesh_desc desc{};
    desc.vertex_count = 24;
    desc.vertex_stride = 24;
    desc.attributes = cube_attributes;
    desc.attribute_count = 2;
    desc.index_count = 36;
    desc.index_format = SL_INDEX_U16;
    desc.debug_name = "cube";
    return desc;
}

sl_mesh make_mesh() {
    const sl_mesh_desc desc = cube_desc();
    return sl_mesh_create(&desc);
}

sl_material make_material() {
    sl_material_desc desc{};
    desc.debug_name = "plain";
    return sl_material_create(&desc);
}

sl_render_stats stats() {
    sl_render_stats s;
    sl_render_get_stats(&s);
    return s;
}

Mat34 place(float x, float y, float z, float turn_y = 0.0f) {
    Mat34 m = Mat34::from_axis_angle({0.0f, 1.0f, 0.0f}, turn_y);
    m.set_column(3, {x, y, z});
    return m;
}

sl_view_desc view_desc(uint64_t id = 0) {
    sl_view_desc desc{};
    desc.camera.view = Mat34{};
    desc.camera.projection = Mat44{};
    desc.viewport = {0.0f, 0.0f, 640.0f, 480.0f, 0.0f, 1.0f};
    desc.id = id;
    return desc;
}

// A perspective view's: its projection's last row (0, 0, -1, 0), clip w the depth. The transforms placing its draws
// snap by distance; an orthographic view's, view_desc's identity among them, snap only by turn, marks and identity.
sl_view_desc perspective_view_desc(uint64_t id = 0) {
    sl_view_desc desc = view_desc(id);
    desc.camera.projection.m[2][2] = -1.0f;
    desc.camera.projection.m[2][3] = -0.2f;
    desc.camera.projection.m[3][2] = -1.0f;
    desc.camera.projection.m[3][3] = 0.0f;
    return desc;
}

sl_draw_desc draw_desc(sl_mesh mesh, sl_material material, const sl_xform* xforms, uint32_t count) {
    sl_draw_desc desc{};
    desc.mesh = mesh;
    desc.material = material;
    desc.xforms = xforms;
    desc.xform_count = count;
    desc.color = {1.0f, 1.0f, 1.0f, 1.0f};
    return desc;
}

// Texels enough for any texture these cases make: 8 x 8 RGBA8 with every level.
const uint8_t texels[8 * 8 * 4 * 2] = {};

sl_texture_desc texture_desc(uint32_t width, uint32_t height, sl_texture_format format, uint32_t mips = 0) {
    sl_texture_desc desc{};
    desc.width = width;
    desc.height = height;
    desc.format = format;
    desc.mip_count = mips;
    desc.data = texels;
    desc.debug_name = "texels";
    return desc;
}

sl_texture make_texture() {
    const sl_texture_desc desc = texture_desc(4, 4, SL_TEXTURE_RGBA8);
    return sl_texture_create(&desc);
}

sl_texture_binding binding(sl_texture texture) {
    sl_texture_binding b{};
    b.texture = texture;
    return b;
}

bool same(const sl_mat34& a, const sl_mat34& b) { return std::memcmp(&a, &b, sizeof a) == 0; }
bool same(const sl_camera& a, const sl_camera& b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// Records the given transforms, one draw each, in one view, into a frame begun, and submits it.
void record_and_submit(sl_frame* f, sl_mesh mesh, sl_material material, const uint64_t* ids, const Mat34* worlds,
                       uint32_t count) {
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    for (uint32_t i = 0; i < count; ++i) {
        const sl_xform x = sl_xform_set(f, ids[i], &worlds[i], 0);
        const sl_draw_desc dd = draw_desc(mesh, material, &x, 1);
        CHECK_EQ(sl_frame_draw(f, view, &dd), SL_OK);
    }
    CHECK_EQ(sl_frame_submit(f), SL_OK);
}

// Records one frame of the given transforms, one draw each, in one view, and submits it.
void submit_frame(sl_mesh mesh, sl_material material, const uint64_t* ids, const Mat34* worlds, uint32_t count) {
    record_and_submit(sl_frame_begin(), mesh, material, ids, worlds, count);
}

} // namespace

TEST_CASE("the render module starts after sl_init and stops with sl_shutdown") {
    CHECK_EQ(sl_render_init(nullptr), SL_ERROR_NOT_INITIALIZED);
    sl_render_desc bad{};
    bad.snap_distance = -1.0f;
    {
        Library lib(bad);
        CHECK_EQ(lib.started(), SL_ERROR_INVALID_ARGUMENT);
        bad.snap_distance = INFINITY; // an unknown sink is render_c.c's: C++ cannot store one
        CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad.snap_distance = 0.0f;
        bad.render_scale = 17;
        CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad.render_scale = 0;
        bad.samples = 3;
        CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad.samples = 16;
        CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad.samples = 0;
        bad.max_pipelines = 65537;
        CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad.max_pipelines = 0;
        bad.max_samplers = 65537;
        CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad.max_samplers = 0;
        bad.max_specializations = 32769;
        CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad.max_specializations = 0;
        bad.frames_in_flight = 4;
        CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad.frames_in_flight = 0;
        for (const float meter : {-1.0f, INFINITY, NAN}) {
            bad.world_meter = meter;
            CHECK_EQ(sl_render_init(&bad), SL_ERROR_INVALID_ARGUMENT);
        }
        bad.world_meter = 0.0f;
        uint32_t w = 0, h = 0;
        CHECK_EQ(sl_render_get_target_size(&w, &h), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_render_get_samples(&w), SL_ERROR_NOT_INITIALIZED);
        CHECK(!sl_render_is_initialized());
        CHECK(!sl_frame_begin());
        CHECK_EQ(sl_render_present(1.0f), SL_ERROR_NOT_INITIALIZED);
        uint64_t gpu_ns = 1;
        CHECK_EQ(sl_render_wait_gpu(&gpu_ns), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(gpu_ns, 0u);
        REQUIRE_EQ(sl_render_init(nullptr), SL_OK);
        CHECK_EQ(sl_render_init(nullptr), SL_ERROR_ALREADY_INITIALIZED);
        CHECK(sl_render_is_initialized());
        CHECK_EQ(sl_render_get_target_size(&w, &h), SL_ERROR_UNSUPPORTED); // the null sink has none
        CHECK_EQ(sl_render_get_target_size(nullptr, &h), SL_ERROR_INVALID_ARGUMENT);
        CHECK_EQ(sl_render_get_samples(&w), SL_ERROR_UNSUPPORTED);
        CHECK_EQ(sl_render_get_samples(nullptr), SL_ERROR_INVALID_ARGUMENT);
        CHECK(make_mesh().id != 0);
        CHECK(sl_frame_begin() != nullptr);
    }
    // sl_shutdown stopped it, the open frame and the mesh with it.
    CHECK(!sl_render_is_initialized());
    CHECK_EQ(stats().meshes, 0u);
    Library again;
    CHECK_EQ(again.started(), SL_OK);
    CHECK_EQ(stats().meshes, 0u);
    sl_render_shutdown();
    CHECK(!sl_render_is_initialized());
}

TEST_CASE("a hold's calls do as others, holds nest, and a shutdown waits for a hold on another thread") {
    const uint64_t ids[] = {1, 2};
    const Mat34 worlds[] = {place(0.0f, 0.0f, 0.0f), place(1.0f, 0.0f, 0.0f)};
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    submit_frame(mesh, material, ids, worlds, 2);
    const uint64_t outside = sl_render_frame_hash();

    // In a hold, nested, the same frame hashes the same; an end without a hold does nothing.
    sl_render_hold_begin();
    sl_render_hold_begin();
    submit_frame(mesh, material, ids, worlds, 2);
    CHECK_EQ(sl_render_frame_hash(), outside);
    sl_render_hold_end();
    CHECK(make_mesh().id != 0);
    sl_render_hold_end();
    sl_render_hold_end();
    CHECK(make_mesh().id != 0);

    // A shutdown on the main thread waits while a game thread holds, past the hold's inner end, and the hold's calls
    // still draw.
    std::atomic<bool> holding{false}, stopped{false};
    bool drew = false, waited = false;
    std::thread game([&] {
        sl_render_hold_begin();
        sl_render_hold_begin();
        sl_render_hold_end();
        holding.store(true);
        while (sl_render_is_initialized())
            std::this_thread::yield();
        sl_frame* f = sl_frame_begin();
        if (f) {
            const sl_view_desc vd = view_desc();
            const sl_view view = sl_frame_view(f, &vd);
            const sl_xform x = sl_xform_set(f, ids[0], &worlds[0], 0);
            const sl_draw_desc dd = draw_desc(mesh, material, &x, 1);
            drew = sl_frame_draw(f, view, &dd) == SL_OK && sl_frame_submit(f) == SL_OK;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        waited = !stopped.load();
        sl_render_hold_end();
    });
    while (!holding.load())
        std::this_thread::yield();
    sl_render_shutdown();
    stopped.store(true);
    game.join();
    CHECK(drew);
    CHECK(waited);
    CHECK(!sl_render_is_initialized());

    // Begun after a shutdown or before an init, a hold holds no renderer until it ends.
    sl_render_hold_begin();
    CHECK(!sl_frame_begin());
    sl_render_desc desc = Library::hashing();
    REQUIRE_EQ(sl_render_init(&desc), SL_OK);
    CHECK_EQ(make_mesh().id, 0u);
    sl_render_hold_end();
    CHECK(make_mesh().id != 0);

    // A shutdown inside the thread's own hold returns, and the hold's later calls find no renderer; the next init's
    // shutdown waits for nothing it left.
    sl_render_hold_begin();
    CHECK(make_mesh().id != 0);
    sl_render_shutdown();
    CHECK(!sl_render_is_initialized());
    CHECK(!sl_frame_begin());
    sl_render_hold_end();
    REQUIRE_EQ(sl_render_init(&desc), SL_OK);
    CHECK(make_mesh().id != 0);
    sl_render_shutdown();
    CHECK(!sl_render_is_initialized());
}

TEST_CASE("meshes and materials are checked when they are created") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_mesh_desc desc = cube_desc();
    CHECK(sl_mesh_create(&desc).id != 0);
    CHECK_EQ(sl_mesh_create(nullptr).id, 0u);

    desc.attribute_count = 0;
    CHECK_EQ(sl_mesh_create(&desc).id, 0u);
    desc = cube_desc();
    desc.vertex_stride = 20; // the normal ends at 24
    CHECK_EQ(sl_mesh_create(&desc).id, 0u);
    desc = cube_desc();
    desc.index_count = 0;
    CHECK_EQ(sl_mesh_create(&desc).id, 0u);
    desc = cube_desc();
    desc.index_format = SL_INDEX_NONE; // with an index count
    CHECK_EQ(sl_mesh_create(&desc).id, 0u);

    const uint16_t indices[3] = {0, 23, 24};
    desc = cube_desc();
    desc.index_count = 3;
    desc.indices = indices;
    CHECK_EQ(sl_mesh_create(&desc).id, 0u); // 24 is past the vertices
    desc.index_count = 2;
    CHECK(sl_mesh_create(&desc).id != 0);

    sl_material_desc material{};
    material.alpha_cutoff = NAN;
    CHECK_EQ(sl_material_create(&material).id, 0u);
    material.alpha_cutoff = 0.5f;
    material.depth_offset = NAN;
    CHECK_EQ(sl_material_create(&material).id, 0u);
    material.depth_offset = std::numeric_limits<float>::infinity();
    CHECK_EQ(sl_material_create(&material).id, 0u);
    material.depth_offset = -0.0001f;
    // A depth compare must be known unless the material skips the test.
    material.depth_compare = static_cast<sl_depth_compare>(SL_DEPTH_NEVER + 1);
    CHECK_EQ(sl_material_create(&material).id, 0u);
    material.flags = SL_MATERIAL_NO_DEPTH_TEST;
    CHECK(sl_material_create(&material).id != 0);
    material.flags = 0;
    material.depth_compare = SL_DEPTH_NEVER;
    CHECK(sl_material_create(&material).id != 0);
    material.depth_compare = SL_DEPTH_LEQUAL;
    material.blend = static_cast<sl_blend>(SL_BLEND_CUSTOM + 1);
    CHECK_EQ(sl_material_create(&material).id, 0u);
    // A custom blend's factors and ops must be known; the other blends ignore the equation.
    material.blend = SL_BLEND_CUSTOM;
    material.blend_equation = {SL_BLEND_FACTOR_INV_DST_ALPHA + 1,
                               SL_BLEND_FACTOR_ZERO,
                               SL_BLEND_OP_ADD,
                               SL_BLEND_FACTOR_ONE,
                               SL_BLEND_FACTOR_ZERO,
                               SL_BLEND_OP_ADD};
    CHECK_EQ(sl_material_create(&material).id, 0u);
    material.blend_equation.color_src = SL_BLEND_FACTOR_ONE;
    material.blend_equation.alpha_op = SL_BLEND_OP_SUBTRACT + 1;
    CHECK_EQ(sl_material_create(&material).id, 0u);
    material.blend = SL_BLEND_ALPHA;
    CHECK(sl_material_create(&material).id != 0);
    CHECK_EQ(stats().meshes, 2u);
    CHECK_EQ(stats().materials, 3u);
}

TEST_CASE("a frame records within its capacities and refuses what does not fit") {
    sl_render_desc desc{};
    desc.max_views = 2;
    desc.max_draws = 3;
    desc.max_xforms = 4;
    desc.max_xform_refs = 5;
    desc.max_snaps = 1;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    CHECK(!sl_frame_begin()); // one frame records at a time
    const sl_view_desc vd = view_desc();
    const sl_view v1 = sl_frame_view(f, &vd);
    const sl_view v2 = sl_frame_view(f, &vd);
    CHECK(v1.id != 0);
    CHECK(v2.id != 0);
    CHECK(v2.id != v1.id);
    CHECK_EQ(sl_frame_view(f, &vd).id, 0u); // overflow 1

    sl_xform x[4];
    for (uint32_t i = 0; i < 4; ++i) {
        const Mat34 m = place(static_cast<float>(i), 0.0f, 0.0f);
        x[i] = sl_xform_set(f, 0, &m, 0);
        CHECK(x[i].id != 0);
    }
    const Mat34 extra;
    CHECK_EQ(sl_xform_set(f, 0, &extra, 0).id, 0u); // overflow 2
    CHECK_EQ(sl_xform_set(f, 0, nullptr, 0).id, 0u);

    const sl_draw_desc two = draw_desc(mesh, material, x, 2);
    const sl_draw_desc one = draw_desc(mesh, material, x + 2, 1);
    CHECK_EQ(sl_frame_draw(f, v1, &two), SL_OK);
    CHECK_EQ(sl_frame_draw(f, v2, &two), SL_OK);
    // Six references: the list starts at max_xform_refs, 5, and grows; the draws before keep theirs.
    CHECK_EQ(sl_frame_draw(f, v1, &one), SL_OK);
    CHECK_EQ(sl_frame_draw(f, v1, &one), SL_ERROR_BUSY); // overflow 3: four draws
    const sl_draw_desc none{};
    CHECK_EQ(sl_frame_draw(f, v1, &none), SL_ERROR_BUSY); // overflow 4: four draws

    const sl_xform stale[1] = {{9}};
    const sl_draw_desc bad_xform = draw_desc(mesh, material, stale, 1);
    CHECK_EQ(sl_frame_draw(f, v1, &bad_xform), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_frame_draw(f, sl_view{3}, &one), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_frame_draw(f, v1, nullptr), SL_ERROR_INVALID_ARGUMENT);

    CHECK_EQ(sl_xform_snap(f, SL_ID(1, 0)), SL_OK);
    CHECK_EQ(sl_xform_snap(f, SL_ID(1, 1)), SL_ERROR_BUSY); // overflow 5
    CHECK_EQ(sl_xform_snap(f, 0), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_view_snap(f, sl_view{5}), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_owner_forget(3), SL_OK);
    CHECK_EQ(sl_owner_forget(4), SL_ERROR_BUSY); // overflow 6

    CHECK_EQ(sl_frame_submit(nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    // The pointer is spent: the frame is the presenter's now.
    CHECK_EQ(sl_frame_draw(f, v1, &one), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_frame_submit(f), SL_ERROR_INVALID_ARGUMENT);

    const sl_render_stats s = stats();
    CHECK_EQ(s.overflows, 6u);
    CHECK_EQ(s.frames_submitted, 1u);
    CHECK_EQ(s.frames_invalid, 0u); // the refused calls left nothing wrong in the frame
    // Refused as invalid: the stale transform, the view, the snap of id 0, the cut, then the spent frame twice and
    // the NULL frame.
    CHECK_EQ(s.problems, 7u);

    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    CHECK_EQ(r.view_count, 2u);
    CHECK_EQ(r.xform_count, 4u);
    CHECK_EQ(r.draw_count, 3u);
    CHECK_EQ(r.draws[1].view.id, 2u);
    CHECK_EQ(r.draws[2].desc.xform_count, 1u);
    CHECK_EQ(r.draws[2].desc.xforms[0].id, 3u);
    // The null sink encodes nothing, so counts no draws, calls, bindings or pushes, and has no GPU to wait for.
    uint64_t gpu_ns = 1;
    CHECK_EQ(sl_render_wait_gpu(&gpu_ns), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(gpu_ns, 0u);
    CHECK_EQ(sl_render_wait_gpu(nullptr), SL_ERROR_UNSUPPORTED);
    const sl_render_stats drawn = stats();
    CHECK_EQ(drawn.draws, 0u);
    CHECK_EQ(drawn.draw_calls, 0u);
    CHECK_EQ(drawn.pipeline_binds, 0u);
    CHECK_EQ(drawn.buffer_binds, 0u);
    CHECK_EQ(drawn.texture_binds, 0u);
    CHECK_EQ(drawn.storage_binds, 0u);
    CHECK_EQ(drawn.uniform_pushes, 0u);
    CHECK_EQ(drawn.gpu_waits, 0u);
    CHECK_EQ(drawn.gpu_wait_ns, 0u);
}

TEST_CASE("the null sink reports stale handles, bad ranges, repeated ids and unbalanced owners") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t ids[2] = {SL_ID(1, 0), SL_ID(2, 0)};
    const Mat34 worlds[2] = {place(0, 0, 0), place(1, 0, 0)};
    submit_frame(mesh, material, ids, worlds, 2);
    CHECK_EQ(stats().frames_invalid, 0u);
    CHECK_EQ(stats().problems, 0u);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    const Mat34 m;
    const sl_xform x = sl_xform_set(f, SL_ID(5, 0), &m, 0);
    (void)sl_xform_set(f, SL_ID(5, 0), &m, 0); // 1: a repeated id
    sl_draw_desc d = draw_desc(sl_mesh{0x12345}, material, &x, 1);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 2: a stale mesh
    d = draw_desc(mesh, sl_material{0}, &x, 1);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 3: no material
    d = draw_desc(mesh, material, &x, 1);
    d.range = {30, 10};
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 4: past the 36 indices
    d.range = {36, 0};
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 5: empty
    d.range = {30, 6};
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // fine: the last six
    sl_owner_end(f);                             // 6: no owner open
    sl_owner_begin(f, 9);                        // 7: never ended
    Mat34 broken;
    broken.m[1][3] = NAN;
    (void)sl_xform_set(f, 0, &broken, 0); // 8: not finite
    sl_view_desc layer = view_desc();
    layer.target = SL_TARGET_LAYER;
    (void)sl_frame_view(f, &layer); // fine: the 2D layer
    layer.target = SL_TARGET_LAYER + 1;
    (void)sl_frame_view(f, &layer); // 9: no such target
    sl_view_desc own = view_desc();
    own.flags |= SL_VIEW_2D;
    own.anchor = SL_ANCHOR_LEFT;
    own.ui_scale = 100;
    own.ui_offset_y = 7;
    (void)sl_frame_view(f, &own); // fine: a menu at its own size, moved
    own.ui_scale = 151;
    (void)sl_frame_view(f, &own); // 10: no such UI scale
    own.ui_scale = 0;
    own.flags &= ~SL_VIEW_2D;
    (void)sl_frame_view(f, &own); // 11: an offset on a view that is not of the game's 2D
    sl_view_desc over = view_desc();
    over.flags = SL_VIEW_OVER_SCENE;
    (void)sl_frame_view(f, &over); // fine: a view over the scene
    over.flags |= SL_VIEW_2D;
    (void)sl_frame_view(f, &over); // 12: over the scene and the game's 2D both
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    // The repeated id counts once the frame is prepared, which the present waits for.
    CHECK_EQ(sl_render_present(1.0f), SL_OK);

    const sl_render_stats s = stats();
    CHECK_EQ(s.frames_submitted, 2u);
    CHECK_EQ(s.frames_invalid, 1u);
    CHECK_EQ(s.problems, 12u);
}

TEST_CASE("textures are checked when they are created and released as meshes are") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_texture_desc desc = texture_desc(4, 2, SL_TEXTURE_RGBA8, 3); // 4 x 2, 2 x 1, 1 x 1
    const sl_texture full = sl_texture_create(&desc);
    CHECK(full.id != 0);
    CHECK_EQ(sl_texture_create(nullptr).id, 0u);
    desc.mip_count = 4; // one level past 1 x 1
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc = texture_desc(0, 4, SL_TEXTURE_R8);
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc = texture_desc(4, 0, SL_TEXTURE_R8);
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc = texture_desc(16385, 1, SL_TEXTURE_R8);
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc = texture_desc(1, 16385, SL_TEXTURE_R8);
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc = texture_desc(4, 4, SL_TEXTURE_RG8);
    desc.data = nullptr;
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    // An unknown format is render_c.c's: C++ cannot store one. Every known format takes a full chain.
    for (const sl_texture_format format :
         {SL_TEXTURE_RGBA8, SL_TEXTURE_R8, SL_TEXTURE_RG8, SL_TEXTURE_RGB565, SL_TEXTURE_BC1}) {
        desc = texture_desc(8, 8, format, 4);
        CHECK(sl_texture_create(&desc).id != 0);
    }
    desc = texture_desc(16384, 1, SL_TEXTURE_R8, 15);
    desc.data = nullptr; // the null sink reads nothing, but a texture needs its data all the same
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    CHECK_EQ(stats().textures, 6u);

    // Released while a frame that binds it records: that frame may still use it.
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
    const sl_texture_binding b = binding(full);
    d.textures = &b;
    d.texture_count = 1;
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    sl_texture_release(full);
    sl_texture_release(full); // twice is harmless
    sl_texture_release(sl_texture{0});
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().problems, 0u);
    CHECK_EQ(stats().textures, 6u);
    CHECK_EQ(stats().pending_releases, 1u);

    // A later frame that binds it is wrong, and once no frame can use it, it is gone.
    f = sl_frame_begin();
    REQUIRE(f);
    const sl_view later = sl_frame_view(f, &vd);
    CHECK_EQ(sl_frame_draw(f, later, &d), SL_OK);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().problems, 1u);
    REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
    for (int i = 0; i < 3; ++i) {
        f = sl_frame_begin();
        REQUIRE(f);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
    }
    CHECK_EQ(stats().pending_releases, 0u);
    CHECK_EQ(stats().textures, 5u);
}

TEST_CASE("draws bind textures, the frame's texture references grow past their start, and the null sink checks them") {
    sl_render_desc desc = Library::hashing();
    desc.max_draws = 8;
    desc.max_texture_refs = 3;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const sl_texture texture = make_texture();
    const sl_texture released = make_texture();
    sl_texture_release(released); // no frame records, so it goes now

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_texture_binding bindings[SL_DRAW_MAX_TEXTURES + 1];
    for (sl_texture_binding& b : bindings)
        b = binding(texture);
    sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
    d.textures = bindings;
    d.texture_count = SL_DRAW_MAX_TEXTURES + 1;
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_ERROR_INVALID_ARGUMENT); // refused 1: too many
    d.textures = nullptr;
    d.texture_count = 1;
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_ERROR_INVALID_ARGUMENT); // refused 2: a count without bindings
    d.textures = bindings;
    d.texture_count = 2;
    bindings[1].sampler.wrap_u = SL_WRAP_MIRROR;
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // four references: the list grows from 3
    bindings[0].texture = sl_texture{0x12345};
    d.texture_count = 1;
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // problem 1: a stale texture
    bindings[0].texture = sl_texture{0};
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    CHECK_EQ(stats().overflows, 0u);
    CHECK_EQ(sl_frame_submit(f), SL_OK);

    sl_render_stats s = stats();
    CHECK_EQ(s.problems, 3u);
    CHECK_EQ(s.frames_invalid, 1u);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 4u);
    // Copied at sl_frame_draw: the bindings changed since, and the first draw's moved with the list.
    for (uint32_t i = 0; i < 2; ++i) {
        REQUIRE_EQ(r.draws[i].desc.texture_count, 2u);
        CHECK_EQ(r.draws[i].desc.textures[0].texture.id, texture.id);
        CHECK_EQ(r.draws[i].desc.textures[1].sampler.wrap_u, SL_WRAP_MIRROR);
    }
    CHECK(r.draws[1].desc.textures == r.draws[0].desc.textures + 2);
    CHECK_EQ(r.draws[2].desc.textures[0].texture.id, 0x12345u);
    CHECK_EQ(r.draws[3].desc.textures[0].texture.id, 0u);

    // A released or stale texture, and a sampler with values that are not finite, are problems at submit. The zero
    // handle leaves its slot empty, and its sampler is not checked.
    f = sl_frame_begin();
    REQUIRE(f);
    const sl_view later = sl_frame_view(f, &vd);
    d.texture_count = 1;
    bindings[0] = binding(sl_texture{0});
    bindings[0].sampler.lod_bias = NAN;
    CHECK_EQ(sl_frame_draw(f, later, &d), SL_OK);
    bindings[0] = binding(released);
    CHECK_EQ(sl_frame_draw(f, later, &d), SL_OK); // problem 1
    bindings[0] = binding(texture);
    bindings[0].sampler.lod_bias = NAN;
    CHECK_EQ(sl_frame_draw(f, later, &d), SL_OK); // problem 2
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    s = stats();
    CHECK_EQ(s.problems, 5u);
    CHECK_EQ(s.frames_invalid, 2u);

    // Without max_texture_refs, a frame's list starts at its draws, and grows past them.
    sl_shutdown();
    sl_render_desc small{};
    small.max_draws = 4;
    Library defaults(small);
    REQUIRE_EQ(defaults.started(), SL_OK);
    const sl_mesh mesh2 = make_mesh();
    const sl_material material2 = make_material();
    const sl_texture texture2 = make_texture();
    f = sl_frame_begin();
    REQUIRE(f);
    const sl_view view2 = sl_frame_view(f, &vd);
    for (sl_texture_binding& b : bindings)
        b = binding(texture2);
    d = draw_desc(mesh2, material2, nullptr, 0);
    d.textures = bindings;
    d.texture_count = 3;
    CHECK_EQ(sl_frame_draw(f, view2, &d), SL_OK);
    d.texture_count = 2;
    CHECK_EQ(sl_frame_draw(f, view2, &d), SL_OK);
    d.texture_count = 1;
    CHECK_EQ(sl_frame_draw(f, view2, &d), SL_OK);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().problems, 0u);
    CHECK_EQ(stats().overflows, 0u);
}

TEST_CASE("a frame's hash covers its draws' texture bindings") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const sl_texture a = make_texture();
    const sl_texture b = make_texture();
    auto record = [&](const sl_texture_binding* bindings, uint32_t count) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
        d.textures = bindings;
        d.texture_count = count;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        return sl_render_frame_hash();
    };
    sl_texture_binding bound = binding(a);
    const uint64_t first = record(&bound, 1);
    CHECK_EQ(record(&bound, 1), first);
    CHECK(record(nullptr, 0) != first);
    CHECK_EQ(record(&bound, 0), record(nullptr, 0)); // a pointer without a count binds nothing
    bound.texture = b;
    CHECK(record(&bound, 1) != first);
    bound.texture = a;
    bound.sampler.wrap_v = SL_WRAP_CLAMP;
    CHECK(record(&bound, 1) != first);
    bound.sampler.wrap_v = SL_WRAP_REPEAT;
    bound.sampler.mip_filter = SL_FILTER_NEAREST;
    CHECK(record(&bound, 1) != first);
    bound.sampler.mip_filter = SL_FILTER_LINEAR;
    bound.sampler.lod_bias = std::nextafter(0.0f, 1.0f); // one bit of one float
    CHECK(record(&bound, 1) != first);
    bound.sampler.lod_bias = 0.0f;
    CHECK_EQ(record(&bound, 1), first);
    CHECK_EQ(stats().problems, 0u);
}

sl_texture make_copy_target(uint32_t width, uint32_t height) {
    sl_texture_desc desc = texture_desc(width, height, SL_TEXTURE_RGBA8);
    desc.data = nullptr;
    desc.flags = SL_TEXTURE_COPY_TARGET;
    return sl_texture_create(&desc);
}

sl_copy_desc copy_desc(sl_view view, sl_texture texture) {
    sl_copy_desc desc{};
    desc.view = view;
    desc.texture = texture;
    desc.format = SL_COPY_RGBA8;
    return desc;
}

TEST_CASE("copy targets are RGBA8 of one level, and need no data") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    CHECK(make_copy_target(64, 32).id != 0);
    sl_texture_desc desc = texture_desc(8, 8, SL_TEXTURE_RGBA8);
    desc.flags = SL_TEXTURE_COPY_TARGET;
    CHECK(sl_texture_create(&desc).id != 0); // with data: what it holds before the first copy
    desc.mip_count = 2;
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc.mip_count = 1;
    desc.format = SL_TEXTURE_R8;
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc.format = SL_TEXTURE_RGBA8;
    desc.flags = 0x4;
    CHECK_EQ(sl_texture_create(&desc).id, 0u); // an unknown flag
    desc.flags = 0;
    desc.data = nullptr;
    CHECK_EQ(sl_texture_create(&desc).id, 0u); // only copy targets and dynamic textures go without data
}

TEST_CASE("dynamic textures update in place and validate their flags") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_texture_desc desc = texture_desc(8, 8, SL_TEXTURE_RGBA8);
    desc.flags = SL_TEXTURE_DYNAMIC;
    desc.data = nullptr;
    const sl_texture dyn = sl_texture_create(&desc);
    REQUIRE(dyn.id != 0);
    uint8_t pixels[8 * 8 * 4] = {};
    pixels[0] = 255;
    CHECK_EQ(sl_texture_update(dyn, pixels), SL_OK);
    CHECK_EQ(sl_texture_update(dyn, nullptr), SL_ERROR_INVALID_ARGUMENT);
    // Static and copy-target textures cannot be updated in place.
    const sl_texture stat = make_texture();
    CHECK_EQ(sl_texture_update(stat, pixels), SL_ERROR_INVALID_ARGUMENT);
    const sl_texture copy = make_copy_target(8, 8);
    CHECK_EQ(sl_texture_update(copy, pixels), SL_ERROR_INVALID_ARGUMENT);
    // Cannot combine copy target and dynamic, or use mips or compressed formats.
    desc.flags = SL_TEXTURE_COPY_TARGET | SL_TEXTURE_DYNAMIC;
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc.flags = SL_TEXTURE_DYNAMIC;
    desc.mip_count = 2;
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    desc.mip_count = 1;
    desc.format = SL_TEXTURE_BC1;
    CHECK_EQ(sl_texture_create(&desc).id, 0u);
    sl_texture_release(dyn);
    CHECK_EQ(sl_texture_update(dyn, pixels), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("copies record within max_copies and refuse what GX cannot do") {
    sl_render_desc rd = Library::hashing();
    rd.max_copies = 2;
    Library lib(rd);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_texture target = make_copy_target(640, 480);
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_copy_desc c = copy_desc(view, target);
    CHECK_EQ(sl_frame_copy(nullptr, &c), SL_ERROR_INVALID_ARGUMENT); // problem 1: not the frame recording
    CHECK_EQ(sl_frame_copy(f, nullptr), SL_ERROR_INVALID_ARGUMENT);
    auto refused = [&](sl_copy_desc bad) { return sl_frame_copy(f, &bad) == SL_ERROR_INVALID_ARGUMENT; };
    sl_copy_desc bad = c;
    bad.view = sl_view{0};
    CHECK(refused(bad)); // 2
    bad.view = sl_view{2};
    CHECK(refused(bad)); // 3: not of this frame
    bad = c;
    bad.format = static_cast<sl_copy_format>(13);
    CHECK(refused(bad)); // 4
    bad.format = static_cast<sl_copy_format>(14);
    CHECK(refused(bad)); // 5
    bad = c;
    bad.flags = 0x200;
    CHECK(refused(bad)); // 6
    bad = c;
    bad.filter[0] = 127;
    CHECK(refused(bad)); // 7: two 6-bit coefficients make at most 126
    bad.filter[0] = 0;
    bad.filter[1] = 190;
    CHECK(refused(bad)); // 8: three make at most 189
    bad = c;
    bad.gamma = -1.0f;
    CHECK(refused(bad)); // 9
    bad.gamma = NAN;
    CHECK(refused(bad)); // 10
    sl_view_desc layer = view_desc();
    layer.target = SL_TARGET_LAYER;
    bad = c;
    bad.view = sl_frame_view(f, &layer);
    REQUIRE(bad.view.id != 0);
    CHECK(refused(bad)); // 11: copies read the main target alone
    c.flags = SL_COPY_FLAG_FILTER | SL_COPY_FLAG_CLAMP_TOP | SL_COPY_FLAG_CLEAR_COLOR | SL_COPY_FLAG_CLEAR_DEPTH;
    c.filter[0] = 126;
    c.filter[1] = 189;
    c.filter[2] = 126;
    c.gamma = 2.2f;
    CHECK_EQ(sl_frame_copy(f, &c), SL_OK);
    c.format = SL_COPY_XFB;
    CHECK_EQ(sl_frame_copy(f, &c), SL_OK);
    CHECK_EQ(sl_frame_copy(f, &c), SL_ERROR_BUSY);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    const sl_render_stats s = stats();
    CHECK_EQ(s.problems, 11u);
    CHECK_EQ(s.overflows, 1u);
    CHECK_EQ(s.frames_invalid, 0u);

    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.copy_count, 2u);
    CHECK_EQ(r.copies[0].format, SL_COPY_RGBA8);
    CHECK_EQ(r.copies[1].format, SL_COPY_XFB);
    CHECK_EQ(r.copies[1].filter[1], 189);
}

TEST_CASE("the null sink checks each copy's texture and source against the main target") {
    sl_render_desc rd = Library::hashing();
    rd.width = 320;
    rd.height = 240;
    Library lib(rd);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_texture whole = make_copy_target(320, 240);
    const sl_texture small = make_copy_target(64, 64);
    const sl_texture wide = make_copy_target(427, 240);
    const sl_texture plain = make_texture();
    // The problems the sink finds in a frame of this one copy.
    auto problems = [](const sl_copy_desc& in) {
        const uint64_t before = stats().problems;
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        sl_copy_desc c = in;
        c.view = sl_frame_view(f, &vd);
        CHECK_EQ(sl_frame_copy(f, &c), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        return stats().problems - before;
    };
    // problems() gives it the frame's view.
    sl_copy_desc c = copy_desc(sl_view{0}, whole);
    CHECK_EQ(problems(c), 0u); // all of the target
    c.source = {300, 200, 20, 40};
    CHECK_EQ(problems(c), 0u);
    // The columns may lie past the frame's sides while one is inside; the rows may not.
    c.source = {301, 200, 20, 40};
    CHECK_EQ(problems(c), 0u); // past the right edge
    c.source = {-1, 0, 20, 40};
    CHECK_EQ(problems(c), 0u); // past the left
    c.texture = wide;
    c.source = {-53, 0, 427, 240};
    CHECK_EQ(problems(c), 0u); // past both, as a wider display's copy
    c.texture = whole;
    c.source = {320, 0, 20, 40};
    CHECK_EQ(problems(c), 1u); // no column inside
    c.source = {-20, 0, 20, 40};
    CHECK_EQ(problems(c), 1u);
    c.source = {0, 201, 20, 40};
    CHECK_EQ(problems(c), 1u); // past the bottom
    c.source = {0, -1, 20, 40};
    CHECK_EQ(problems(c), 1u); // past the top
    c.source = {0, 0, 20, 0};
    CHECK_EQ(problems(c), 1u); // empty
    c.source = {0, 0, 1, 1};
    c.flags = SL_COPY_FLAG_HALF;
    CHECK_EQ(problems(c), 1u); // nothing left to halve
    c.texture = small;
    c.source = {0, 0, 128, 128};
    CHECK_EQ(problems(c), 0u); // halved, it fits
    c.flags = 0;
    CHECK_EQ(problems(c), 1u); // whole, it does not
    c.source = {};
    c.texture = plain;
    CHECK_EQ(problems(c), 1u); // not a copy target
    c.texture = sl_texture{0};
    CHECK_EQ(problems(c), 1u);
    c.texture = whole;
    c.clear_depth = INFINITY;
    CHECK_EQ(problems(c), 1u);
    c.clear_depth = 1.0f;
    c.clear_color.y = NAN;
    CHECK_EQ(problems(c), 1u);
    c.clear_color.y = 0.0f;
    sl_texture_release(whole);
    CHECK_EQ(problems(c), 1u); // released
}

TEST_CASE("a frame's hash covers its copies") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_texture a = make_copy_target(640, 480);
    const sl_texture b = make_copy_target(640, 480);
    // The copy is of the frame's view.
    auto record = [](const sl_copy_desc* copy) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        if (copy) {
            sl_copy_desc c = *copy;
            c.view = view;
            CHECK_EQ(sl_frame_copy(f, &c), SL_OK);
        }
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        return sl_render_frame_hash();
    };
    sl_copy_desc c = copy_desc(sl_view{0}, a);
    c.source = {8, 16, 32, 64};
    const uint64_t first = record(&c);
    CHECK_EQ(record(&c), first);
    CHECK(record(nullptr) != first);
    auto differs = [&](auto change) {
        sl_copy_desc changed = c;
        change(changed);
        return record(&changed) != first;
    };
    CHECK(differs([&](sl_copy_desc& d) { d.texture = b; }));
    CHECK(differs([](sl_copy_desc& d) { d.source.y = 17; }));
    CHECK(differs([](sl_copy_desc& d) { d.source.height = 63; }));
    CHECK(differs([](sl_copy_desc& d) { d.format = SL_COPY_RGB565; }));
    CHECK(differs([](sl_copy_desc& d) { d.flags = SL_COPY_FLAG_INTENSITY; }));
    CHECK(differs([](sl_copy_desc& d) { d.filter[2] = 1; }));
    CHECK(differs([](sl_copy_desc& d) { d.gamma = 1.7f; }));
    CHECK(differs([](sl_copy_desc& d) { d.clear_color.w = 1.0f; }));
    CHECK(differs([](sl_copy_desc& d) { d.clear_depth = std::nextafter(0.0f, 1.0f); }));
    CHECK_EQ(record(&c), first);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("a frame refuses the views, transforms and lights of an earlier frame") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const sl_texture target = make_copy_target(640, 480);
    const sl_view_desc vd = view_desc();
    const Mat34 m;
    sl_light_desc ld{};
    ld.color[0] = 255;

    // The earlier frame's handles, each the first of its kind, as the next frame's will be.
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view old_view = sl_frame_view(f, &vd);
    const sl_xform old_xform = sl_xform_set(f, 0, &m, 0);
    ld.xform = old_xform;
    const sl_light old_light = sl_frame_light(f, &ld);
    REQUIRE(old_view.id != 0);
    REQUIRE(old_xform.id != 0);
    REQUIRE(old_light.id != 0);
    CHECK_EQ(sl_frame_submit(f), SL_OK);

    f = sl_frame_begin();
    REQUIRE(f);
    const sl_view view = sl_frame_view(f, &vd);
    const sl_xform xform = sl_xform_set(f, 0, &m, 0);
    ld.xform = xform;
    const sl_light light = sl_frame_light(f, &ld);
    REQUIRE(light.id != 0);
    CHECK(view.id != old_view.id);
    CHECK(xform.id != old_xform.id);
    CHECK(light.id != old_light.id);
    const uint64_t problems = stats().problems;

    auto draw = [&](sl_view v, sl_xform x, sl_xform texture, sl_light l) {
        sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        d.texture_xforms = &texture;
        d.texture_xform_count = 1;
        d.lights = &l;
        d.light_count = 1;
        return sl_frame_draw(f, v, &d);
    };
    CHECK_EQ(draw(old_view, xform, xform, light), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(draw(view, old_xform, xform, light), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(draw(view, xform, old_xform, light), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(draw(view, xform, xform, old_light), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_joint(f, 0, &m, old_xform, 0).id, 0u);
    CHECK_EQ(sl_xform_set_normal(f, old_xform, &m), SL_ERROR_INVALID_ARGUMENT);
    ld.xform = old_xform;
    CHECK_EQ(sl_frame_light(f, &ld).id, 0u);
    sl_copy_desc c = copy_desc(old_view, target);
    CHECK_EQ(sl_frame_copy(f, &c), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_view_snap(f, old_view), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, problems + 9);

    // This frame's own are taken, and recorded by their numbers in the frame.
    CHECK_EQ(draw(view, xform, xform, light), SL_OK);
    CHECK(sl_xform_set_joint(f, 0, &m, xform, 0).id != 0);
    CHECK_EQ(sl_xform_set_normal(f, xform, &m), SL_OK);
    c.view = view;
    CHECK_EQ(sl_frame_copy(f, &c), SL_OK);
    CHECK_EQ(sl_view_snap(f, view), SL_OK);
    CHECK_EQ(stats().problems, problems + 9);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().frames_invalid, 0u);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 1u);
    CHECK_EQ(r.draws[0].view.id, 1u);
    CHECK_EQ(r.draws[0].desc.xforms[0].id, 1u);
    CHECK_EQ(r.draws[0].desc.texture_xforms[0].id, 1u);
    CHECK_EQ(r.draws[0].desc.lights[0].id, 1u);
    REQUIRE_EQ(r.copy_count, 1u);
    CHECK_EQ(r.copies[0].view.id, 1u);
    REQUIRE_EQ(r.light_count, 1u);
    CHECK_EQ(r.lights[0].xform.id, 1u);
}

// A frame of one view, with a copy of the view into `into` unless that is the zero handle.
void submit_copying(sl_texture into) {
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    if (into.id) {
        const sl_copy_desc c = copy_desc(view, into);
        CHECK_EQ(sl_frame_copy(f, &c), SL_OK);
    }
    CHECK_EQ(sl_frame_submit(f), SL_OK);
}

uint64_t drawn_unpresented() { return stats().frames_drawn_unpresented; }

TEST_CASE("a frame with copies that no present shows is drawn unpresented, once") {
    // Each part starts a library of its own, so its count starts from 0, as after any shutdown and init.
    auto part = [](auto run) {
        Library lib;
        REQUIRE_EQ(lib.started(), SL_OK);
        CHECK_EQ(drawn_unpresented(), 0u);
        run(make_copy_target(640, 480));
    };
    // Replaced once before a present: the present that blends from it draws it.
    part([](sl_texture target) {
        submit_copying(target);
        submit_copying(target);
        CHECK_EQ(drawn_unpresented(), 0u);
        REQUIRE_EQ(sl_render_present(0.5f), SL_OK);
        CHECK_EQ(drawn_unpresented(), 1u);
        REQUIRE_EQ(sl_render_present(0.75f), SL_OK); // the same pair again
        CHECK_EQ(drawn_unpresented(), 1u);
    });
    // Each frame presented: none.
    part([](sl_texture target) {
        for (uint32_t n = 0; n < 4; ++n) {
            submit_copying(target);
            REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
        }
        CHECK_EQ(drawn_unpresented(), 0u);
    });
    // Replaced twice: the submit that replaces the first draws it, the present the second.
    part([](sl_texture target) {
        submit_copying(target);
        submit_copying(target);
        CHECK_EQ(drawn_unpresented(), 0u);
        submit_copying(target);
        CHECK_EQ(drawn_unpresented(), 1u);
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
        CHECK_EQ(drawn_unpresented(), 2u);
    });
    // No copies, or only one the sink refused: nothing to draw.
    part([](sl_texture) {
        const sl_texture plain = make_texture();
        for (uint32_t n = 0; n < 3; ++n)
            submit_copying(n % 2 ? plain : sl_texture{0});
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
        CHECK_EQ(drawn_unpresented(), 0u);
        CHECK_EQ(stats().problems, 1u); // the refused copy
    });
    // Presented as current, then replaced by two submits: its copies ran.
    part([](sl_texture target) {
        submit_copying(target);
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
        submit_copying(sl_texture{0});
        submit_copying(sl_texture{0});
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
        CHECK_EQ(drawn_unpresented(), 0u);
    });
}

TEST_CASE("a game thread's dropped frames run their copies while the main thread presents") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_texture target = make_copy_target(640, 480);
    constexpr uint32_t frames = 600;
    std::atomic<uint32_t> submitted{0};
    std::thread game([&] {
        for (uint32_t n = 1; n <= frames; ++n) {
            submit_copying(target);
            submitted.store(n);
        }
    });
    // A present every third submit, so most frames are replaced before one shows them.
    uint32_t presented_at = 0, failures = 0;
    while (presented_at < frames) {
        const uint32_t n = submitted.load();
        if (n < presented_at + 3 && n < frames) {
            std::this_thread::yield();
            continue;
        }
        if (sl_render_present(1.0f) != SL_OK)
            ++failures;
        presented_at = n;
    }
    game.join();
    CHECK_EQ(failures, 0u);
    const sl_render_stats s = stats();
    CHECK_EQ(s.frames_submitted, uint64_t{frames});
    CHECK(s.frames_drawn_unpresented > 0u);
    CHECK(s.frames_drawn_unpresented < uint64_t{frames});
    CHECK_EQ(s.problems, 0u);
}

// One stage that adds texture 0 to the rasterized color, and three swap tables past the identity.
sl_combiner_desc combiner_desc() {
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
            c.swap[t][ch] = static_cast<uint8_t>((ch + t) % 4);
    return c;
}

TEST_CASE("combiners are checked when their materials are created") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_combiner_desc c = combiner_desc();
    sl_material_desc desc{};
    desc.combiner = &c;
    CHECK(sl_material_create(&desc).id != 0);
    // Every comparison, with neither bias nor scale, and the konst selections that read 0.
    for (uint8_t op = SL_TEV_COMP_R8_GT; op <= SL_TEV_COMP_RGB8_EQ; ++op) {
        c.stages[0].color.op = op;
        c.stages[0].alpha.op = op;
        CHECK(sl_material_create(&desc).id != 0);
    }
    c = combiner_desc();
    c.stages[0].konst_color = 8;
    c.stages[0].konst_alpha = SL_KCSEL_K3;
    c.stages[0].texture = SL_COMBINER_NO_TEXTURE;
    c.stages[0].channel = SL_ALPHA_BUMPN;
    c.stage_count = SL_COMBINER_MAX_STAGES;
    for (uint32_t i = 1; i < SL_COMBINER_MAX_STAGES; ++i)
        c.stages[i] = c.stages[0];
    CHECK(sl_material_create(&desc).id != 0);
    // Stages past the count are not read.
    c = combiner_desc();
    c.stages[1].color.op = 99;
    CHECK(sl_material_create(&desc).id != 0);
    // Every comparison and op of the alpha test, whose fields are not read while it is off.
    c = combiner_desc();
    c.alpha_test = 1;
    for (uint8_t comp = SL_ALPHA_COMPARE_NEVER; comp <= SL_ALPHA_COMPARE_ALWAYS; ++comp) {
        c.alpha_comp[0] = comp;
        c.alpha_comp[1] = static_cast<uint8_t>(SL_ALPHA_COMPARE_ALWAYS - comp);
        c.alpha_op = static_cast<uint8_t>(comp & 3);
        c.alpha_ref[0] = static_cast<uint8_t>(comp * 30);
        CHECK(sl_material_create(&desc).id != 0);
    }
    c.alpha_test = 0;
    c.alpha_comp[0] = 99;
    c.alpha_op = 99;
    CHECK(sl_material_create(&desc).id != 0);
    // Every fog function, with and without ORTHO and the range adjustment.
    c = combiner_desc();
    for (uint8_t fog : {SL_FOG_NONE, SL_FOG_LINEAR, SL_FOG_EXP, SL_FOG_EXP2, SL_FOG_REVEXP, SL_FOG_REVEXP2}) {
        c.fog = fog;
        c.fog_range = 0;
        CHECK(sl_material_create(&desc).id != 0);
        c.fog = static_cast<uint8_t>(fog | SL_FOG_ORTHO);
        c.fog_range = 1;
        CHECK(sl_material_create(&desc).id != 0);
    }
    // Every indirect lookup at its largest values, and a stage's use of one, a lookup past the count included;
    // lookups past the count are not read.
    c = combiner_desc();
    c.indirect_count = SL_COMBINER_MAX_INDIRECTS;
    for (sl_combiner_indirect& ind : c.indirects)
        ind = {SL_DRAW_MAX_TEXTURES - 1, 7, 15, 15};
    c.stages[0].indirect = {3, SL_ITF_3, SL_ITB_STU, SL_ITBA_U, 15, 7, 7, 1};
    CHECK(sl_material_create(&desc).id != 0);
    c.indirect_count = 1;
    c.indirects[1].texture = 99;
    CHECK(sl_material_create(&desc).id != 0);
    // Every generator type and source, with each flag; generators past the count are not read.
    c = combiner_desc();
    c.texgen_count = SL_COMBINER_MAX_TEXGENS;
    for (uint8_t n = 0; n < SL_COMBINER_MAX_TEXGENS; ++n)
        c.texgens[n] = {SL_TEXGEN_MATRIX, static_cast<uint8_t>(SL_TEXGEN_FROM_TEXCOORD0 + n), 1, 1, 1, 0};
    CHECK(sl_material_create(&desc).id != 0);
    for (uint8_t source = SL_TEXGEN_FROM_POSITION; source <= SL_TEXGEN_FROM_TANGENT; ++source)
        c.texgens[source] = {SL_TEXGEN_MATRIX, source, static_cast<uint8_t>(source & 1), 0, 0, 0};
    c.texgens[6] = {SL_TEXGEN_COLOR0, 0, 0, 0, 0, 0};
    c.texgens[7] = {SL_TEXGEN_COLOR1, 0, 0, 0, 0, 0};
    CHECK(sl_material_create(&desc).id != 0);
    c.texgen_count = 1;
    c.texgens[1].type = 99;
    CHECK(sl_material_create(&desc).id != 0);
    // Emboss from an earlier generator, and every lighting value.
    c.texgen_count = 2;
    c.texgens[1] = {SL_TEXGEN_EMBOSS, 0, 0, 0, 0, SL_COMBINER_MAX_LIGHTS - 1};
    c.channel_count = 2;
    c.lighting[0] = {1, SL_CHANNEL_FROM_VERTEX, SL_CHANNEL_FROM_VERTEX, 0xFF, SL_DIFFUSE_CLAMP, SL_ATTENUATION_NONE};
    c.lighting[3] = {0, SL_CHANNEL_FROM_REGISTER, SL_CHANNEL_FROM_REGISTER, 0, SL_DIFFUSE_SIGN, SL_ATTENUATION_SPOT};
    CHECK(sl_material_create(&desc).id != 0);

    const auto refused = [&desc](void (*change)(sl_combiner_desc&)) {
        sl_combiner_desc bad = combiner_desc();
        change(bad);
        desc.combiner = &bad;
        const bool zero = sl_material_create(&desc).id == 0;
        desc.combiner = nullptr;
        return zero;
    };
    CHECK(refused([](sl_combiner_desc& b) { b.stage_count = 0; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stage_count = SL_COMBINER_MAX_STAGES + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].color.a = 16; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].color.d = 16; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].alpha.b = 8; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].alpha.c = 8; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].color.op = 2; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].alpha.op = 16; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].color.bias = 3; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].alpha.scale = 4; }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.stages[0].color.op = SL_TEV_COMP_GR16_EQ;
        b.stages[0].color.bias = SL_TB_ADDHALF;
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.stages[0].alpha.op = SL_TEV_COMP_A8_GT;
        b.stages[0].alpha.scale = SL_CS_SCALE_2;
    }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].color.clamp = 2; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].alpha.dest = 4; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].texture = SL_DRAW_MAX_TEXTURES; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].texcoord = 8; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].channel = 3; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].channel = 9; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].konst_color = 0x20; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].konst_alpha = 0x20; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].ras_swap = 4; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].tex_swap = 4; }));
    CHECK(refused([](sl_combiner_desc& b) { b.swap[3][2] = 4; }));
    CHECK(refused([](sl_combiner_desc& b) { b.alpha_test = 2; }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.alpha_test = 1;
        b.alpha_comp[1] = SL_ALPHA_COMPARE_ALWAYS + 1;
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.alpha_test = 1;
        b.alpha_op = SL_AOP_XNOR + 1;
    }));
    CHECK(refused([](sl_combiner_desc& b) { b.fog = 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.fog = SL_FOG_ORTHO | 3; }));
    CHECK(refused([](sl_combiner_desc& b) { b.fog = 16 | SL_FOG_LINEAR; }));
    CHECK(refused([](sl_combiner_desc& b) { b.fog_range = 2; }));
    CHECK(refused([](sl_combiner_desc& b) { b.output = SL_COMBINER_OUTPUT_RGBA6_DITHER + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.constant_alpha = 2; }));
    CHECK(refused([](sl_combiner_desc& b) { b.write = SL_COMBINER_WRITE_INVERTED + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.depth_texture = SL_COMBINER_DEPTH_TEXTURE_REPLACE + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.depth_format = SL_COMBINER_DEPTH_Z24X8 + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.early_depth = 2; }));
    CHECK(refused([](sl_combiner_desc& b) { b.indirect_count = SL_COMBINER_MAX_INDIRECTS + 1; }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.indirect_count = 2;
        b.indirects[1].texture = SL_DRAW_MAX_TEXTURES;
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.indirect_count = 1;
        b.indirects[0].texcoord = 8;
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.indirect_count = 1;
        b.indirects[0].scale_s = 16;
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.indirect_count = 1;
        b.indirects[0].scale_t = 16;
    }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].indirect.lookup = SL_COMBINER_MAX_INDIRECTS; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].indirect.format = SL_ITF_3 + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].indirect.bias = SL_ITB_STU + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].indirect.bump_alpha = SL_ITBA_U + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].indirect.matrix = 16; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].indirect.wrap_s = 8; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].indirect.wrap_t = 8; }));
    CHECK(refused([](sl_combiner_desc& b) { b.stages[0].indirect.add_prev = 2; }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.stage_count = SL_COMBINER_MAX_STAGES;
        for (sl_combiner_stage& stage : b.stages)
            stage = b.stages[0];
        b.stages[SL_COMBINER_MAX_STAGES - 1].color.op = 2; // the last stage counts too
    }));
    CHECK(refused([](sl_combiner_desc& b) { b.texgen_count = SL_COMBINER_MAX_TEXGENS + 1; }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 2;
        b.texgens[1] = {SL_TEXGEN_EMBOSS, 1, 0, 0, 0, 0}; // emboss reads an earlier generator
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 2;
        b.texgens[1] = {SL_TEXGEN_EMBOSS, 0, 0, 0, 0, SL_COMBINER_MAX_LIGHTS};
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 2;
        b.texgens[1] = {SL_TEXGEN_EMBOSS, 0, 1, 0, 0, 0};
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 2;
        b.texgens[1] = {SL_TEXGEN_EMBOSS, 0, 0, 1, 0, 0};
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 2;
        b.texgens[1] = {SL_TEXGEN_EMBOSS, 0, 0, 0, 1, 0};
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 1;
        b.texgens[0].light = 1; // only emboss names a light
    }));
    CHECK(refused([](sl_combiner_desc& b) { b.channel_count = 3; }));
    CHECK(refused([](sl_combiner_desc& b) { b.lighting[0].lit = 2; }));
    CHECK(refused([](sl_combiner_desc& b) { b.lighting[1].material_source = 2; }));
    CHECK(refused([](sl_combiner_desc& b) { b.lighting[2].ambient_source = 2; }));
    CHECK(refused([](sl_combiner_desc& b) { b.lighting[3].diffuse = SL_DIFFUSE_CLAMP + 1; }));
    CHECK(refused([](sl_combiner_desc& b) { b.lighting[3].attenuation = SL_ATTENUATION_NONE + 1; }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 1;
        b.texgens[0].source = SL_TEXGEN_FROM_TEXCOORD0 + 8;
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 1;
        b.texgens[0] = {SL_TEXGEN_COLOR1, SL_TEXGEN_FROM_NORMAL, 0, 0, 0, 0};
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 1;
        b.texgens[0].projected = 2;
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 1;
        b.texgens[0].abc1 = 2;
    }));
    CHECK(refused([](sl_combiner_desc& b) {
        b.texgen_count = 1;
        b.texgens[0].normalize = 2;
    }));
    CHECK_EQ(stats().materials, 38u);
}

TEST_CASE("draws copy their combiner parameters, and a frame's hash covers them") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_combiner_desc c = combiner_desc();
    sl_material_desc md{};
    md.combiner = &c;
    const sl_material material = sl_material_create(&md);
    REQUIRE(material.id != 0);
    auto record = [&](const sl_combiner_params* params, sl_resolved_frame* resolved) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
        d.combiner_params = params;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        d.combiner_params = nullptr;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        const uint64_t hash = sl_render_frame_hash();
        if (resolved)
            REQUIRE_EQ(sl_render_present_resolved(1.0f, resolved), SL_OK);
        return hash;
    };
    sl_combiner_params params{};
    params.registers[2][1] = -1024;
    params.konst[3][3] = 1023;
    sl_resolved_frame r;
    const uint64_t first = record(&params, &r);
    REQUIRE_EQ(r.draw_count, 2u);
    // Copied at sl_frame_draw, into the frame: the caller's may change since.
    REQUIRE(r.draws[0].desc.combiner_params != nullptr);
    CHECK(r.draws[0].desc.combiner_params != &params);
    CHECK_EQ(r.draws[0].desc.combiner_params->registers[2][1], -1024);
    CHECK_EQ(r.draws[0].desc.combiner_params->konst[3][3], 1023);
    CHECK_EQ(r.draws[0].desc.combiner_params->konst[0][0], 0);
    CHECK(r.draws[1].desc.combiner_params == nullptr);

    CHECK_EQ(record(&params, nullptr), first);
    params.konst[3][3] = 1022;
    CHECK(record(&params, nullptr) != first);
    params.konst[3][3] = 1023;
    params.registers[0][0] = 1;
    CHECK(record(&params, nullptr) != first);
    // So do the fog's values.
    params.registers[0][0] = 0;
    REQUIRE_EQ(record(&params, nullptr), first);
    const auto changed = [&](void (*change)(sl_combiner_params&)) {
        sl_combiner_params other = params;
        change(other);
        return record(&other, nullptr) != first;
    };
    CHECK(changed([](sl_combiner_params& o) { o.fog_a = 0.5f; }));
    CHECK(changed([](sl_combiner_params& o) { o.fog_c = -1.0f; }));
    CHECK(changed([](sl_combiner_params& o) { o.fog_b_magnitude = 1; }));
    CHECK(changed([](sl_combiner_params& o) { o.fog_b_shift = 1; }));
    CHECK(changed([](sl_combiner_params& o) { o.fog_range_k[9] = 64; }));
    CHECK(changed([](sl_combiner_params& o) { o.fog_range_center = -1; }));
    CHECK(changed([](sl_combiner_params& o) { o.fog_color[2] = 1; }));
    // And the indirect matrices and the coordinates' sizes.
    CHECK(changed([](sl_combiner_params& o) { o.ind_matrix[2][1][2] = -1; }));
    CHECK(changed([](sl_combiner_params& o) { o.ind_scale_exp[2] = 1; }));
    CHECK(changed([](sl_combiner_params& o) { o.texcoord_size[7][1] = 64; }));
    // And the lighting channels' colors.
    CHECK(changed([](sl_combiner_params& o) { o.ambient[1][3] = 1; }));
    CHECK(changed([](sl_combiner_params& o) { o.material[0][2] = 1; }));
    // NULL reads as zeros, but the hash keeps what was recorded.
    const sl_combiner_params zeros{};
    CHECK(record(&zeros, nullptr) != record(nullptr, nullptr));
    CHECK_EQ(stats().problems, 0u);
    // Fog values that are not finite are a problem: the draw is not drawn.
    params.fog_a = std::numeric_limits<float>::infinity();
    record(&params, nullptr);
    CHECK_EQ(stats().problems, 1u);
    params.fog_a = 0.0f;
    params.fog_c = std::numeric_limits<float>::quiet_NaN();
    record(&params, nullptr);
    CHECK_EQ(stats().problems, 2u);
}

TEST_CASE("draws reference texture matrices among the frame's transforms, and a frame's hash covers them") {
    sl_render_desc rd = Library::hashing();
    rd.max_xform_refs = 20;
    Library lib(rd);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    auto record = [&](const uint32_t* ids, uint32_t count, sl_resolved_frame* resolved) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 place_it = place(1, 2, 3), scroll = place(0.5f, 0, 0);
        const sl_xform x = sl_xform_set(f, 0, &place_it, 0);
        sl_xform_set(f, 0, &scroll, SL_XFORM_LERP);
        // ids[i] is a transform's number in the frame, 0 the identity: the frame's transforms count up from the
        // first's handle, so 3 is one the frame has not set.
        sl_xform texture[2 * SL_COMBINER_MAX_TEXGENS + 1];
        for (uint32_t i = 0; i < count; ++i)
            texture[i] = {ids[i] ? x.id + ids[i] - 1 : 0};
        sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        d.texture_xforms = count ? texture : nullptr;
        d.texture_xform_count = count;
        const sl_result result = sl_frame_draw(f, view, &d);
        for (sl_xform& t : texture)
            t = {7}; // the caller's may change since
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        const uint64_t hash = sl_render_frame_hash();
        if (resolved)
            REQUIRE_EQ(sl_render_present_resolved(1.0f, resolved), SL_OK);
        return result == SL_OK ? hash : 0;
    };
    const uint32_t ids[3] = {2, 0, 1};
    sl_resolved_frame r;
    const uint64_t first = record(ids, 3, &r);
    REQUIRE(first != 0);
    REQUIRE_EQ(r.draw_count, 1u);
    REQUIRE_EQ(r.draws[0].desc.texture_xform_count, 3u);
    REQUIRE(r.draws[0].desc.texture_xforms != nullptr);
    CHECK_EQ(r.draws[0].desc.texture_xforms[0].id, 2u);
    CHECK_EQ(r.draws[0].desc.texture_xforms[1].id, 0u); // the identity
    CHECK_EQ(r.draws[0].desc.texture_xforms[2].id, 1u);
    CHECK_EQ(r.draws[0].desc.xforms[0].id, 1u);

    CHECK_EQ(record(ids, 3, nullptr), first);
    const uint32_t other[3] = {2, 0, 2};
    CHECK(record(other, 3, nullptr) != first);
    CHECK(record(ids, 2, nullptr) != first);
    CHECK(record(nullptr, 0, nullptr) != first);
    // All sixteen, with the frame's only two transforms.
    uint32_t all[2 * SL_COMBINER_MAX_TEXGENS + 1];
    for (uint32_t i = 0; i < 2 * SL_COMBINER_MAX_TEXGENS + 1; ++i)
        all[i] = i & 1 ? 2 : 0;
    CHECK(record(all, 2 * SL_COMBINER_MAX_TEXGENS, nullptr) != 0);
    CHECK_EQ(stats().problems, 0u);
    // Seventeen, a transform not of the frame and a count without entries are refused.
    CHECK_EQ(record(all, 2 * SL_COMBINER_MAX_TEXGENS + 1, nullptr), 0u);
    const uint32_t stale[1] = {3};
    CHECK_EQ(record(stale, 1, nullptr), 0u);
    {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
        d.texture_xform_count = 1;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_ERROR_INVALID_ARGUMENT);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    }
    CHECK_EQ(stats().problems, 3u);
    // They count with the draw's transforms toward max_xform_refs, which a second draw's 1 + 16 grow past.
    CHECK_EQ(stats().overflows, 0u);
    {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 m;
        const sl_xform x = sl_xform_set(f, 0, &m, 0);
        sl_xform texture[2 * SL_COMBINER_MAX_TEXGENS] = {};
        sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        d.texture_xforms = texture;
        d.texture_xform_count = 2 * SL_COMBINER_MAX_TEXGENS;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // the list grows past max_xform_refs
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        sl_resolved_frame grown;
        REQUIRE_EQ(sl_render_present_resolved(1.0f, &grown), SL_OK);
        REQUIRE_EQ(grown.draw_count, 2u);
        for (uint32_t i = 0; i < 2; ++i) {
            CHECK_EQ(grown.draws[i].desc.xforms[0].id, 1u);
            CHECK(grown.draws[i].desc.texture_xforms == grown.draws[i].desc.xforms + 1);
        }
    }
    CHECK_EQ(stats().overflows, 0u);
}

TEST_CASE("a texture matrix blends by id, and snaps with a cut of its draw's view") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t id = SL_ID(1, 0), scroll_id = SL_ID(2, 0);
    auto record = [&](float scroll, bool cut) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 still = place(0, 0, 0), moved = place(scroll, 0, 0);
        const sl_xform x = sl_xform_set(f, id, &still, 0);
        const sl_xform t = sl_xform_set(f, scroll_id, &moved, SL_XFORM_LERP);
        sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        d.texture_xforms = &t;
        d.texture_xform_count = 1;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        if (cut)
            CHECK_EQ(sl_view_snap(f, view), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    record(0.0f, false);
    record(1.0f, false);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.25f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, 2u);
    CHECK(same(r.xforms[1], place(0.25f, 0, 0)));
    record(3.0f, true);
    REQUIRE_EQ(sl_render_present_resolved(0.25f, &r), SL_OK);
    CHECK(same(r.xforms[1], place(3.0f, 0, 0)));
    CHECK_EQ(r.snap_counts[SL_SNAP_CUT], 2u);
}

TEST_CASE("a texture scroll that wraps blends the short way") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_texture texture = make_texture();
    // Generator 0 takes the position through its texture matrix and post matrix, for slot 0's lookup and, with two
    // stages, slot 1's.
    auto material = [](uint8_t projected, uint32_t stages) {
        sl_combiner_desc c = combiner_desc();
        c.texgen_count = 1;
        c.texgens[0] = {SL_TEXGEN_MATRIX, SL_TEXGEN_FROM_POSITION, projected, 0, 0, 0};
        if (stages == 2) {
            c.stage_count = 2;
            c.stages[1] = c.stages[0];
            c.stages[1].texture = 1;
        }
        sl_material_desc desc{};
        desc.combiner = &c;
        const sl_material m = sl_material_create(&desc);
        REQUIRE(m.id != 0);
        return m;
    };
    const sl_material one = material(0, 1), two = material(0, 2), projected = material(1, 1);
    auto bound = [&](sl_wrap u, sl_wrap v) {
        sl_texture_binding b = binding(texture);
        b.sampler.wrap_u = u;
        b.sampler.wrap_v = v;
        return b;
    };
    // Two frames of a draw whose texture matrix, and with post its post matrix too, moves its translation from
    // `from` to `to` in s and in t; then the present at 0.5: the texture matrix's and the post matrix's.
    uint64_t owner = 1;
    struct Blended {
        sl_mat34 matrix, post;
    };
    auto blend = [&](sl_material m, std::initializer_list<sl_texture_binding> textures, bool post, float from,
                     float to) {
        const uint64_t id = SL_ID(owner, 0), post_id = SL_ID(owner, 1);
        ++owner;
        sl_xform tx[SL_COMBINER_MAX_TEXGENS + 1] = {};
        for (const float at : {from, to}) {
            sl_frame* f = sl_frame_begin();
            REQUIRE(f);
            const sl_view_desc vd = view_desc();
            const sl_view view = sl_frame_view(f, &vd);
            const Mat34 still = place(0, 0, 0), scroll = place(at, at, 0);
            const sl_xform x = sl_xform_set(f, 0, &still, 0);
            tx[0] = sl_xform_set(f, id, &scroll, SL_XFORM_LERP);
            if (post)
                tx[SL_COMBINER_MAX_TEXGENS] = sl_xform_set(f, post_id, &scroll, SL_XFORM_LERP);
            sl_draw_desc d = draw_desc(mesh, m, &x, 1);
            d.textures = textures.begin();
            d.texture_count = static_cast<uint32_t>(textures.size());
            d.texture_xforms = tx;
            d.texture_xform_count = post ? SL_COMBINER_MAX_TEXGENS + 1 : 1;
            CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
            CHECK_EQ(sl_frame_submit(f), SL_OK);
        }
        sl_resolved_frame r;
        REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
        const uint32_t scrolled = sl_frame_number(tx[0].id) - 1;
        CHECK_EQ(r.snaps[scrolled], SL_SNAP_NONE);
        return Blended{r.xforms[scrolled],
                       post ? r.xforms[sl_frame_number(tx[SL_COMBINER_MAX_TEXGENS].id) - 1] : sl_mat34{}};
    };
    const sl_texture_binding repeat = bound(SL_WRAP_REPEAT, SL_WRAP_REPEAT);
    const sl_texture_binding clamp = bound(SL_WRAP_CLAMP, SL_WRAP_CLAMP);
    const sl_texture_binding mirror = bound(SL_WRAP_MIRROR, SL_WRAP_MIRROR);
    // Repeating, from 0.9 to 0.1 it blends from -0.1: 0.0 at 0.5, the same picture as 1.0.
    Blended b = blend(one, {repeat}, false, 0.9f, 0.1f);
    CHECK_NEAR(b.matrix.m[0][3], 0.0, 1e-6);
    CHECK_NEAR(b.matrix.m[1][3], 0.0, 1e-6);
    CHECK_EQ(b.matrix.m[2][3], 0.0f);
    CHECK_EQ(b.matrix.m[0][0], 1.0f);
    // Clamped, or one of each, or a projected generator: 0.5, blended linearly.
    for (const Blended& c : {blend(one, {clamp}, false, 0.9f, 0.1f), blend(two, {repeat, clamp}, false, 0.9f, 0.1f),
                             blend(projected, {repeat}, false, 0.9f, 0.1f)}) {
        CHECK_NEAR(c.matrix.m[0][3], 0.5, 1e-6);
        CHECK_NEAR(c.matrix.m[1][3], 0.5, 1e-6);
    }
    // Repeating and mirrored: the same picture every two.
    b = blend(two, {repeat, mirror}, false, 1.9f, 0.1f);
    CHECK_NEAR(b.matrix.m[0][3], 0.0, 1e-6);
    b = blend(two, {repeat, mirror}, false, 0.9f, 0.1f);
    CHECK_NEAR(b.matrix.m[0][3], 0.5, 1e-6);
    // Mirrored, the picture repeats every two: from 1.9 to 0.1 it is 0.0 at 0.5, and from 0.9 to 0.1, 0.5.
    b = blend(one, {mirror}, false, 1.9f, 0.1f);
    CHECK_NEAR(b.matrix.m[0][3], 0.0, 1e-6);
    CHECK_NEAR(b.matrix.m[1][3], 0.0, 1e-6);
    b = blend(one, {mirror}, false, 0.9f, 0.1f);
    CHECK_NEAR(b.matrix.m[0][3], 0.5, 1e-6);
    // A change of 0.3 blends linearly.
    b = blend(one, {repeat}, false, 0.2f, 0.5f);
    CHECK_NEAR(b.matrix.m[0][3], 0.35, 1e-6);
    // Each axis by its own wraps.
    b = blend(one, {bound(SL_WRAP_REPEAT, SL_WRAP_CLAMP)}, false, 0.9f, 0.1f);
    CHECK_NEAR(b.matrix.m[0][3], 0.0, 1e-6);
    CHECK_NEAR(b.matrix.m[1][3], 0.5, 1e-6);
    // With a post matrix, the post matrix gives the last coordinates, and the texture matrix blends linearly.
    b = blend(one, {repeat}, true, 0.9f, 0.1f);
    CHECK_NEAR(b.matrix.m[0][3], 0.5, 1e-6);
    CHECK_NEAR(b.post.m[0][3], 0.0, 1e-6);
    CHECK_NEAR(b.post.m[1][3], 0.0, 1e-6);
    // A material without a combiner has no generators: blended linearly.
    b = blend(make_material(), {repeat}, false, 0.9f, 0.1f);
    CHECK_NEAR(b.matrix.m[0][3], 0.5, 1e-6);

    // Presented at 0 and at 1, a wrapped scroll is its frames' own matrices.
    b = blend(one, {repeat}, false, 0.9f, 0.1f);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    CHECK_EQ(r.xforms[1].m[0][3], 0.9f);
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    CHECK_EQ(r.xforms[1].m[0][3], 0.1f);
}

TEST_CASE("the debug log names an unexplained snap") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    struct Lines {
        std::vector<std::string> lines;
        static void sink(void* user, const sl_log_record* record) {
            if (std::strcmp(record->module, "render") == 0 && std::strstr(record->message, "unexplained snap"))
                static_cast<Lines*>(user)->lines.emplace_back(record->message);
        }
    } lines;
    sl_log_set_console(0);
    sl_log_sink sink{};
    REQUIRE_EQ(sl_log_add_sink(&Lines::sink, &lines, &sink), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t id = SL_ID(5, 0);
    const uint64_t ids[2] = {SL_ID(5, 1), id};
    auto turn = [&](float angle) {
        const Mat34 worlds[2] = {place(0, 0, 0), place(0, 0, 0, angle)};
        submit_frame(mesh, material, ids, worlds, 2);
    };
    // At debug: the frame, the cause, the transform and its id, its owner's part and the view.
    sl_log_set_level("render", SL_LOG_DEBUG);
    turn(0.0f);
    turn(2.0f);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_ROTATION], 1u);
    REQUIRE_EQ(lines.lines.size(), 1u);
    char want[160];
    std::snprintf(want, sizeof want, ", rotation, transform 2 id %016llx owner %llx, view 1",
                  static_cast<unsigned long long>(id), static_cast<unsigned long long>(id >> 24));
    CHECK(lines.lines[0].find(want) != std::string::npos);
    CHECK(lines.lines[0].find("unexplained snap: frame ") == 0);
    // At info, nothing.
    sl_log_set_level("render", SL_LOG_INFO);
    turn(0.0f);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_ROTATION], 1u);
    CHECK_EQ(lines.lines.size(), 1u);
    sl_log_remove_sink(sink);
    sl_log_set_level("render", SL_LOG_DEFAULT);
    sl_log_set_console(1);
}

TEST_CASE("a transform scaled to nothing turns with its pair") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t ids[2] = {SL_ID(6, 1), SL_ID(6, 2)};
    // Scaled to nothing on every axis, its decomposition's rotation is the identity, which is no orientation of the
    // model's: grown from nothing to 120 degrees, it is not a turn, and it grows at 120 degrees.
    Mat34 nothing = place(2, 0, 0);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            nothing.m[i][j] = 0.0f;
    const float angle = 2.0f * pi / 3.0f;
    const Mat34 grown = place(4, 0, 0, angle);
    const auto pair = [&](const Mat34& from, const Mat34& to) {
        const Mat34 a[2] = {place(0, 0, 0), from};
        const Mat34 b[2] = {place(0, 0, 0), to};
        submit_frame(mesh, material, ids, a, 2);
        submit_frame(mesh, material, ids, b, 2);
    };
    const auto halfway = [&]() {
        sl_resolved_frame r;
        REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
        CHECK_EQ(r.snap_counts[SL_SNAP_ROTATION], 0u);
        CHECK_EQ(r.snap_counts[SL_SNAP_UNMATCHED], 0u);
        // Half its size, at the orientation it has, halfway along.
        const Mat34 m = r.xforms[1];
        CHECK_NEAR(m.m[0][3], 3.0, 1e-6);
        CHECK_NEAR(m.m[0][0], 0.5 * std::cos(angle), 1e-6);
        CHECK_NEAR(m.m[0][2], 0.5 * std::sin(angle), 1e-6);
        CHECK_NEAR(m.m[2][0], -0.5 * std::sin(angle), 1e-6);
        CHECK_NEAR(m.m[1][1], 0.5, 1e-6);
        CHECK_NEAR(m.m[0][1], 0.0, 1e-6);
        // At 0 and 1, the frames' own.
        REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
        return r.xforms[1];
    };
    pair(nothing, grown);
    CHECK(same(halfway(), grown));
    // Shrunk to nothing, the same.
    pair(grown, nothing);
    CHECK(same(halfway(), nothing));
    // Nothing to nothing: still nothing, moved halfway.
    Mat34 moved = nothing;
    moved.m[0][3] = 6.0f;
    pair(nothing, moved);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_ROTATION], 0u);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            CHECK_EQ(r.xforms[1].m[i][j], 0.0f);
    CHECK_NEAR(r.xforms[1].m[0][3], 4.0, 1e-6);
    // The base blend agrees.
    const Mat34 base = interpolate(nothing, grown, 0.5f);
    CHECK_NEAR(base.m[0][0], 0.5 * std::cos(angle), 1e-6);
    CHECK_NEAR(base.m[0][2], 0.5 * std::sin(angle), 1e-6);
    CHECK_NEAR(base.m[1][1], 0.5, 1e-6);
}

TEST_CASE("a transform with a single axis snaps and blends by that axis's turn alone") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t ids[2] = {SL_ID(8, 1), SL_ID(8, 2)};
    // Only z is there, as in a light's direction alone. The axes its decomposition picks around z switch where z
    // crosses |x| = 0.9; stepped across that by turns of about a degree, no step is a turn of 90 degrees.
    const auto direction = [](int step) {
        const float x = 0.85f + 0.002f * static_cast<float>(step);
        return Vec3{x, 0.3f, std::sqrt(1.0f - x * x - 0.09f)};
    };
    const auto submit = [&](int step) {
        Mat34 pointing = place(1, 2, 3);
        pointing.set_column(0, {});
        pointing.set_column(1, {});
        pointing.set_column(2, direction(step));
        const Mat34 worlds[2] = {place(0, 0, 0), pointing};
        submit_frame(mesh, material, ids, worlds, 2);
    };
    submit(0);
    uint32_t turns = 0;
    for (int step = 1; step <= 50; ++step) {
        submit(step);
        sl_resolved_frame r;
        REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
        turns += r.snap_counts[SL_SNAP_ROTATION];
        // Halfway along the arc between the two directions.
        const Vec3 halfway = sonar::normalize(direction(step - 1) + direction(step));
        const float want[3] = {halfway.x, halfway.y, halfway.z};
        const Mat34 m = r.xforms[1];
        for (int i = 0; i < 3; ++i) {
            CHECK_NEAR(m.m[i][2], want[i], 1e-5);
            CHECK_EQ(m.m[i][0], 0.0f);
            CHECK_EQ(m.m[i][1], 0.0f);
        }
    }
    CHECK_EQ(turns, 0u);
    // A real turn of the axis past 90 degrees still snaps.
    Mat34 back = place(1, 2, 3);
    back.set_column(0, {});
    back.set_column(1, {});
    back.set_column(2, -direction(50));
    const Mat34 worlds[2] = {place(0, 0, 0), back};
    submit_frame(mesh, material, ids, worlds, 2);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_ROTATION], 1u);
}

TEST_CASE("frames hold lights at their transforms, draws reference them, and a frame's hash covers both") {
    sl_render_desc rd = Library::hashing();
    rd.max_lights = 2;
    rd.max_light_refs = 10;
    Library lib(rd);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    sl_light_desc ld{};
    ld.color[0] = 255;
    ld.color[1] = 128;
    ld.angle_attenuation[0] = 1.0f;
    ld.distance_attenuation[0] = 1.0f;
    ld.distance_attenuation[2] = 0.25f;
    auto record = [&](const sl_light_desc& desc, const uint32_t* ids, uint32_t count, sl_resolved_frame* resolved) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 place_it = place(1, 2, 3), lamp = place(0, 5, 0);
        const sl_xform x = sl_xform_set(f, 0, &place_it, 0);
        sl_light_desc l = desc;
        l.xform = sl_xform_set(f, 0, &lamp, SL_XFORM_LERP);
        const sl_light made = sl_frame_light(f, &l);
        CHECK(made.id != 0);
        l.color[0] = 7; // the caller's may change since
        // ids[i] is a light's number in the frame, 0 none: the frame's lights count up from the first's handle, so
        // 2 is a light the frame has not added.
        sl_light refs[SL_COMBINER_MAX_LIGHTS + 1];
        for (uint32_t i = 0; i < count; ++i)
            refs[i] = {ids[i] ? made.id + ids[i] - 1 : 0};
        sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        d.lights = count ? refs : nullptr;
        d.light_count = count;
        const sl_result result = sl_frame_draw(f, view, &d);
        for (sl_light& r : refs)
            r = {9};
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        const uint64_t hash = sl_render_frame_hash();
        if (resolved)
            REQUIRE_EQ(sl_render_present_resolved(1.0f, resolved), SL_OK);
        return result == SL_OK ? hash : 0;
    };
    const uint32_t ids[2] = {1, 0};
    sl_resolved_frame r;
    const uint64_t first = record(ld, ids, 2, &r);
    REQUIRE(first != 0);
    REQUIRE_EQ(r.light_count, 1u);
    REQUIRE(r.lights != nullptr);
    CHECK_EQ(r.lights[0].xform.id, 2u);
    CHECK_EQ(r.lights[0].color[0], 255);
    CHECK_EQ(r.lights[0].distance_attenuation[2], 0.25f);
    REQUIRE_EQ(r.draw_count, 1u);
    REQUIRE_EQ(r.draws[0].desc.light_count, 2u);
    REQUIRE(r.draws[0].desc.lights != nullptr);
    CHECK_EQ(r.draws[0].desc.lights[0].id, 1u);
    CHECK_EQ(r.draws[0].desc.lights[1].id, 0u); // adds nothing

    CHECK_EQ(record(ld, ids, 2, nullptr), first);
    CHECK(record(ld, ids, 1, nullptr) != first);
    CHECK(record(ld, nullptr, 0, nullptr) != first);
    const uint32_t swapped[2] = {0, 1};
    CHECK(record(ld, swapped, 2, nullptr) != first);
    const auto changed = [&](void (*change)(sl_light_desc&)) {
        sl_light_desc other = ld;
        change(other);
        return record(other, ids, 2, nullptr) != first;
    };
    CHECK(changed([](sl_light_desc& l) { l.color[3] = 1; }));
    CHECK(changed([](sl_light_desc& l) { l.angle_attenuation[1] = 0.5f; }));
    CHECK(changed([](sl_light_desc& l) { l.distance_attenuation[0] = 2.0f; }));
    // All eight, naming the frame's only light.
    const uint32_t all[SL_COMBINER_MAX_LIGHTS + 1] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    CHECK(record(ld, all, SL_COMBINER_MAX_LIGHTS, nullptr) != 0);
    CHECK_EQ(stats().problems, 0u);
    // Nine, a light not of the frame and a count without entries are refused.
    CHECK_EQ(record(ld, all, SL_COMBINER_MAX_LIGHTS + 1, nullptr), 0u);
    const uint32_t stale[1] = {2};
    CHECK_EQ(record(ld, stale, 1, nullptr), 0u);
    {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
        d.light_count = 1;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_ERROR_INVALID_ARGUMENT);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    }
    CHECK_EQ(stats().problems, 3u);
    // A light needs a transform of the frame and finite coefficients.
    {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const Mat34 m;
        sl_light_desc l = ld;
        CHECK_EQ(sl_frame_light(f, &l).id, 0u);
        const sl_xform x = sl_xform_set(f, 0, &m, 0);
        l.xform = sl_xform{x.id + 1}; // the frame's second transform, which it has not set
        CHECK_EQ(sl_frame_light(f, &l).id, 0u);
        l.xform = x;
        l.angle_attenuation[2] = std::numeric_limits<float>::infinity();
        CHECK_EQ(sl_frame_light(f, &l).id, 0u);
        l.angle_attenuation[2] = 0.0f;
        l.distance_attenuation[1] = std::numeric_limits<float>::quiet_NaN();
        CHECK_EQ(sl_frame_light(f, &l).id, 0u);
        CHECK_EQ(sl_frame_light(nullptr, &l).id, 0u);
        CHECK_EQ(stats().problems, 8u);
        // Past max_lights, an overflow.
        l.distance_attenuation[1] = 0.0f;
        const sl_light one = sl_frame_light(f, &l);
        CHECK(one.id != 0);
        const sl_light two = sl_frame_light(f, &l);
        CHECK(two.id != 0);
        CHECK(two.id != one.id);
        CHECK_EQ(stats().overflows, 0u);
        CHECK_EQ(sl_frame_light(f, &l).id, 0u);
        CHECK_EQ(stats().overflows, 1u);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    }
    // References count toward max_light_refs, 10: a second draw's 8 grow the list past it.
    {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const sl_light none[SL_COMBINER_MAX_LIGHTS] = {};
        sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
        d.lights = none;
        d.light_count = SL_COMBINER_MAX_LIGHTS;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        sl_resolved_frame grown;
        REQUIRE_EQ(sl_render_present_resolved(1.0f, &grown), SL_OK);
        REQUIRE_EQ(grown.draw_count, 2u);
        CHECK_EQ(grown.draws[0].desc.light_count, uint32_t{SL_COMBINER_MAX_LIGHTS});
        CHECK(grown.draws[1].desc.lights == grown.draws[0].desc.lights + SL_COMBINER_MAX_LIGHTS);
    }
    CHECK_EQ(stats().overflows, 1u);
}

TEST_CASE("a kit's lights of the scene are checked and kept to 256 a frame") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_scene_light_desc d{};
    d.position = {1.0f, 2.0f, 3.0f};
    d.radius = 110.0f;
    d.color = {0.6f, 0.4f, 0.1f};
    d.flags = SL_SCENE_LIGHT_FIXED;
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    const Mat34 m;
    const sl_xform x = sl_xform_set(f, 0, &m, 0);
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_OK);
    d.xform = x;
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_OK);
    CHECK_EQ(stats().problems, 0u);
    // A NULL desc is refused uncounted; each other refusal is a problem.
    CHECK_EQ(sl_frame_scene_light(f, view, nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, 0u);
    const auto refused = [&](void (*change)(sl_scene_light_desc&)) {
        sl_scene_light_desc bad = d;
        change(bad);
        return sl_frame_scene_light(f, view, &bad) == SL_ERROR_INVALID_ARGUMENT;
    };
    CHECK(refused([](sl_scene_light_desc& l) { l.xform = sl_xform{l.xform.id + 1}; })); // not set in this frame
    CHECK(refused([](sl_scene_light_desc& l) { l.position.y = NAN; }));
    CHECK(refused([](sl_scene_light_desc& l) { l.radius = 0.0f; })); // no world_meter for the library's reach
    CHECK(refused([](sl_scene_light_desc& l) { l.radius = -1.0f; }));
    CHECK(refused([](sl_scene_light_desc& l) { l.radius = INFINITY; }));
    CHECK(refused([](sl_scene_light_desc& l) { l.color.z = -0.1f; }));
    CHECK(refused([](sl_scene_light_desc& l) { l.color.x = INFINITY; }));
    CHECK(refused([](sl_scene_light_desc& l) { l.flags = 0x4u; }));
    CHECK(refused([](sl_scene_light_desc& l) { l.flags |= SL_SCENE_LIGHT_OWNER_ONLY; })); // outside every owner
    CHECK_EQ(sl_frame_scene_light(f, sl_view{view.id + 1}, &d), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_frame_scene_light(nullptr, view, &d), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, 11u);
    // Up to 256 a frame; past them an overflow.
    for (uint32_t i = 2; i < 256; ++i)
        CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_OK);
    CHECK_EQ(stats().overflows, 0u);
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_ERROR_BUSY);
    CHECK_EQ(stats().overflows, 1u);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    // A new frame starts with none.
    f = sl_frame_begin();
    REQUIRE(f);
    const sl_view again = sl_frame_view(f, &vd);
    d.xform = sl_xform{0};
    CHECK_EQ(sl_frame_scene_light(f, again, &d), SL_OK);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().overflows, 1u);
}

TEST_CASE("a kit's light of an owner's draws alone takes an owner kept open around it") {
    // Inside a plain or a keyed owner it is taken; nested past max_owner_depth, where the owner is not kept, it is
    // refused as a problem, as it is outside every owner.
    sl_render_desc desc = Library::hashing();
    desc.max_owner_depth = 1;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_scene_light_desc d{};
    d.radius = 50.0f;
    d.color = {1.0f, 0.5f, 0.0f};
    d.flags = SL_SCENE_LIGHT_OWNER_ONLY;
    sl_owner_begin(f, 7);
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_OK);
    sl_owner_begin(f, 8); // past max_owner_depth
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_ERROR_INVALID_ARGUMENT);
    sl_owner_end(f);
    sl_owner_end(f);
    sl_owner_begin_keyed(f, 9);
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_OK);
    sl_owner_end(f);
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, 2u);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    // The nesting past max_owner_depth is a problem of its own at submit.
    CHECK_EQ(stats().problems, 3u);
}

TEST_CASE("a kit's light of the scene of radius 0 takes the library's reach by the world's units") {
    // With world_meter, a radius of 0 is the reach the library gives its kind, a fixed light's or a moving one's;
    // one below 0 is still refused.
    sl_render_desc desc = Library::hashing();
    desc.world_meter = 10.0f;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_scene_light_desc d{};
    d.color = {1.0f, 0.5f, 0.0f};
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_OK);
    d.flags = SL_SCENE_LIGHT_FIXED;
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_OK);
    d.radius = -1.0f;
    CHECK_EQ(sl_frame_scene_light(f, view, &d), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, 1u);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
}

TEST_CASE("a light blends with its transform by id, and snaps with a cut of its draw's view") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t id = SL_ID(1, 0), lamp_id = SL_ID(2, 0);
    auto record = [&](float lamp_x, bool cut) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 still = place(0, 0, 0), lamp = place(lamp_x, 0, 0);
        const sl_xform x = sl_xform_set(f, id, &still, 0);
        sl_light_desc ld{};
        ld.xform = sl_xform_set(f, lamp_id, &lamp, SL_XFORM_LERP);
        const sl_light light = sl_frame_light(f, &ld);
        sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        d.lights = &light;
        d.light_count = 1;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        if (cut)
            CHECK_EQ(sl_view_snap(f, view), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    record(0.0f, false);
    record(1.0f, false);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.25f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, 2u);
    REQUIRE_EQ(r.light_count, 1u);
    CHECK_EQ(r.lights[0].xform.id, 2u);
    CHECK(same(r.xforms[1], place(0.25f, 0, 0)));
    record(3.0f, true);
    REQUIRE_EQ(sl_render_present_resolved(0.25f, &r), SL_OK);
    CHECK(same(r.xforms[1], place(3.0f, 0, 0)));
    CHECK_EQ(r.snap_counts[SL_SNAP_CUT], 2u);
}

TEST_CASE("RGB565 and BC1 convert to RGBA8 for GPUs that cannot sample them") {
    using sonar::render::bc1_to_rgba8;
    using sonar::render::rgb565_to_rgba8;
    // Little-endian, red in the top 5 bits: red, green, blue, and the middle of each channel.
    const uint8_t rgb565[8] = {0x00, 0xf8, 0xe0, 0x07, 0x1f, 0x00, 0x10, 0x84};
    uint8_t out[16 * 4] = {};
    rgb565_to_rgba8(rgb565, 2, 2, out);
    const uint8_t expected565[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 132, 130, 132, 255};
    CHECK(std::memcmp(out, expected565, sizeof expected565) == 0);

    // Red then blue: four colors, row 0 using each in turn and the rest the first.
    const uint8_t four[8] = {0x00, 0xf8, 0x1f, 0x00, 0xe4, 0x00, 0x00, 0x00};
    bc1_to_rgba8(four, 4, 4, out);
    const uint8_t row0[16] = {255, 0, 0, 255, 0, 0, 255, 255, 170, 0, 85, 255, 85, 0, 170, 255};
    CHECK(std::memcmp(out, row0, sizeof row0) == 0);
    for (uint32_t i = 4; i < 16; ++i) {
        CHECK_EQ(out[i * 4 + 0], 255);
        CHECK_EQ(out[i * 4 + 3], 255);
    }
    // Blue then red, the first smaller: three colors and transparent black, cut to a 2 x 2 level.
    const uint8_t three[8] = {0x1f, 0x00, 0x00, 0xf8, 0x00, 0x0e, 0x00, 0x00};
    bc1_to_rgba8(three, 2, 2, out);
    const uint8_t expected3[16] = {0, 0, 255, 255, 0, 0, 255, 255, 128, 0, 128, 255, 0, 0, 0, 0};
    CHECK(std::memcmp(out, expected3, sizeof expected3) == 0);
    // Two blocks across a 6 x 1 level: the second block starts at texel 4.
    const uint8_t two[16] = {0x00, 0xf8, 0x00, 0xf8, 0, 0, 0, 0, 0xe0, 0x07, 0xe0, 0x07, 0, 0, 0, 0};
    bc1_to_rgba8(two, 6, 1, out);
    CHECK_EQ(out[3 * 4 + 0], 255);
    CHECK_EQ(out[4 * 4 + 0], 0);
    CHECK_EQ(out[5 * 4 + 1], 255);
}

TEST_CASE("BC2 and BC3 convert to RGBA8 for a pack's levels") {
    using sonar::render::bc2_to_rgba8;
    using sonar::render::bc3_to_rgba8;
    uint8_t out[16 * 4] = {};
    // Blue then red, the first smaller, which BC1 would read as three colors: BC2 has four. Alphas 0, 1, 8 and 15
    // widened by 17 along row 0, the rest 0.
    const uint8_t bc2[16] = {0x10, 0xf8, 0, 0, 0, 0, 0, 0, 0x1f, 0x00, 0x00, 0xf8, 0xe4, 0, 0, 0};
    bc2_to_rgba8(bc2, 4, 4, out);
    const uint8_t row2[16] = {0, 0, 255, 0, 255, 0, 0, 17, 85, 0, 170, 136, 170, 0, 85, 255};
    CHECK(std::memcmp(out, row2, sizeof row2) == 0);
    const uint8_t blue_clear[4] = {0, 0, 255, 0};
    CHECK(std::memcmp(out + 4 * 4, blue_clear, 4) == 0);

    // Alpha 255 then 0, the first larger: the six others a seventh apart, rounded. Texels 0 to 7 take indices 0 to 7,
    // the rest index 0; the color is green throughout.
    const uint8_t seven[16] = {255, 0, 0x88, 0xc6, 0xfa, 0, 0, 0, 0xe0, 0x07, 0xe0, 0x07, 0, 0, 0, 0};
    bc3_to_rgba8(seven, 4, 4, out);
    const uint8_t alphas7[16] = {255, 0, 219, 182, 146, 109, 73, 36, 255, 255, 255, 255, 255, 255, 255, 255};
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK_EQ(out[i * 4 + 1], 255);
        CHECK_EQ(out[i * 4 + 3], alphas7[i]);
    }
    // Alpha 0 then 255: the four others a fifth apart, then 0 and 255.
    const uint8_t five[16] = {0, 255, 0x88, 0xc6, 0xfa, 0, 0, 0, 0xe0, 0x07, 0xe0, 0x07, 0, 0, 0, 0};
    bc3_to_rgba8(five, 4, 4, out);
    const uint8_t alphas5[8] = {0, 255, 51, 102, 153, 204, 0, 255};
    for (uint32_t i = 0; i < 8; ++i)
        CHECK_EQ(out[i * 4 + 3], alphas5[i]);
}

TEST_CASE("a texture's made levels are each texel the rounded mean of the four above it") {
    using sonar::render::make_levels;
    // 4 x 4: red steps by 10 along the rows; green has one texel of 1, 2, 3 and 6 in each quarter, so the means of
    // 0.25, 0.5, 0.75 and 1.5 round to 0, 1, 1 and 2; alpha is 0, 85, 170 and 255 across.
    sonar::Vector<uint8_t> bytes;
    REQUIRE(bytes.resize(4 * 4 * 4));
    for (uint32_t y = 0; y < 4; ++y)
        for (uint32_t x = 0; x < 4; ++x) {
            uint8_t* t = bytes.data() + (y * 4 + x) * 4;
            t[0] = static_cast<uint8_t>(10 * (y * 4 + x));
            t[1] = 0;
            t[2] = 255;
            t[3] = static_cast<uint8_t>(85 * x);
        }
    bytes[(0 * 4 + 0) * 4 + 1] = 1;
    bytes[(0 * 4 + 2) * 4 + 1] = 2;
    bytes[(2 * 4 + 0) * 4 + 1] = 3;
    bytes[(2 * 4 + 2) * 4 + 1] = 6;
    sl_texture_format format = SL_TEXTURE_RGBA8;
    uint32_t levels = 0;
    REQUIRE(make_levels(&format, 4, 4, &bytes, &levels));
    CHECK_EQ(format, SL_TEXTURE_RGBA8);
    CHECK_EQ(levels, 3u);
    REQUIRE_EQ(bytes.size(), size_t{(16 + 4 + 1) * 4});
    const uint8_t first_texel[4] = {0, 1, 255, 0};
    CHECK(std::memcmp(bytes.data(), first_texel, 4) == 0); // the first level is kept
    const uint8_t second[16] = {25, 0, 255, 43, 45, 1, 255, 213, 105, 1, 255, 43, 125, 2, 255, 213};
    CHECK(std::memcmp(bytes.data() + 64, second, sizeof second) == 0);
    const uint8_t third[4] = {75, 1, 255, 128};
    CHECK(std::memcmp(bytes.data() + 80, third, sizeof third) == 0);

    // 3 x 5 halves to 1 x 2, the third column and fifth row left out, then to 1 x 1, its one column read twice.
    REQUIRE(bytes.resize(3 * 5 * 4));
    for (uint32_t y = 0; y < 5; ++y)
        for (uint32_t x = 0; x < 3; ++x) {
            uint8_t* t = bytes.data() + (y * 3 + x) * 4;
            t[0] = static_cast<uint8_t>(10 * x + 50 * y);
            t[1] = t[2] = t[3] = 255;
        }
    REQUIRE(make_levels(&format, 3, 5, &bytes, &levels));
    CHECK_EQ(levels, 3u);
    REQUIRE_EQ(bytes.size(), size_t{(15 + 2 + 1) * 4});
    CHECK_EQ(bytes[60], 30);
    CHECK_EQ(bytes[64], 130);
    CHECK_EQ(bytes[68], 80);
    CHECK_EQ(bytes[71], 255);

    // 8 x 1: its one row read twice, down to 1 x 1.
    const uint8_t row[8] = {0, 3, 10, 20, 30, 41, 100, 255};
    REQUIRE(bytes.resize(8 * 4));
    for (uint32_t x = 0; x < 8; ++x) {
        uint8_t* t = bytes.data() + x * 4;
        t[0] = row[x];
        t[1] = t[2] = t[3] = 0;
    }
    REQUIRE(make_levels(&format, 8, 1, &bytes, &levels));
    CHECK_EQ(levels, 4u);
    REQUIRE_EQ(bytes.size(), size_t{(8 + 4 + 2 + 1) * 4});
    const uint8_t reds[7] = {2, 15, 36, 178, 9, 107, 58};
    for (uint32_t i = 0; i < 7; ++i)
        CHECK_EQ(bytes[(8 + i) * 4], reds[i]);

    // Refused, the bytes as they were: another format, both sides 1, and too few bytes.
    REQUIRE(bytes.resize(16));
    format = SL_TEXTURE_R8;
    CHECK(!make_levels(&format, 4, 4, &bytes, &levels));
    format = SL_TEXTURE_RGBA8;
    CHECK(!make_levels(&format, 1, 1, &bytes, &levels));
    CHECK(!make_levels(&format, 4, 2, &bytes, &levels));
    CHECK_EQ(bytes.size(), size_t{16});
    CHECK_EQ(format, SL_TEXTURE_RGBA8);
}

#if SONAR_TEST_BASISU
TEST_CASE("a block texture's made levels are BC7, a BC7 file's first level kept") {
    using sonar::render::bc1_to_rgba8;
    using sonar::render::bc7_to_rgba8;
    using sonar::render::halve_rgba8;
    using sonar::render::make_levels;
    using sonar::render::rgba8_to_bc7;
    // An 8 x 8 gradient along one line of colors, as BC7 holds a block best, encoded to stand for a pack's file.
    uint8_t rgba[8 * 8 * 4];
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x) {
            uint8_t* t = rgba + (y * 8 + x) * 4;
            t[0] = static_cast<uint8_t>(16 * (x + y));
            t[1] = static_cast<uint8_t>(255 - 16 * (x + y));
            t[2] = static_cast<uint8_t>(128 + 8 * (x + y));
            t[3] = 255;
        }
    uint8_t file[4 * 16];
    rgba8_to_bc7(rgba, 8, 8, file);
    sonar::Vector<uint8_t> bytes;
    REQUIRE(bytes.resize(sizeof file));
    std::memcpy(bytes.data(), file, sizeof file);
    sl_texture_format format = SL_TEXTURE_BC7;
    uint32_t levels = 0;
    REQUIRE(make_levels(&format, 8, 8, &bytes, &levels));
    CHECK_EQ(format, SL_TEXTURE_BC7);
    CHECK_EQ(levels, 4u);
    REQUIRE_EQ(bytes.size(), size_t{(4 + 1 + 1 + 1) * 16});
    CHECK(std::memcmp(bytes.data(), file, sizeof file) == 0);
    // Each made level decodes to within 8 of the rounded means of the file's decoded first level: about half the
    // step between BC7's 16 weights across these colors.
    uint8_t chain[(64 + 16 + 4 + 1) * 4], made[64 * 4];
    bc7_to_rgba8(file, 8, 8, chain);
    uint8_t* level = chain;
    const uint8_t* blocks = bytes.data() + sizeof file;
    for (uint32_t l = 1, side = 8; l < 4; ++l, side /= 2) {
        uint8_t* next = level + side * side * 4;
        halve_rgba8(level, side, side, next);
        bc7_to_rgba8(blocks, side / 2, side / 2, made);
        int worst = 0;
        for (uint32_t i = 0; i < side / 2 * side / 2 * 4; ++i)
            worst = std::max(worst, std::abs(int{made[i]} - int{next[i]}));
        CHECK(worst <= 8);
        level = next;
        blocks += 16;
    }

    // BC1 becomes BC7 throughout: a 4 x 4 block of one color stays that color at every level, as BC7 holds any one
    // color exactly.
    const uint8_t bc1[8] = {0x00, 0xf8, 0x00, 0xf8, 0, 0, 0, 0}; // red
    REQUIRE(bytes.resize(sizeof bc1));
    std::memcpy(bytes.data(), bc1, sizeof bc1);
    format = SL_TEXTURE_BC1;
    REQUIRE(make_levels(&format, 4, 4, &bytes, &levels));
    CHECK_EQ(format, SL_TEXTURE_BC7);
    CHECK_EQ(levels, 3u);
    REQUIRE_EQ(bytes.size(), size_t{3 * 16});
    uint8_t red[16 * 4];
    bc1_to_rgba8(bc1, 4, 4, red);
    for (uint32_t l = 0, side = 4; l < 3; ++l, side /= 2) {
        bc7_to_rgba8(bytes.data() + l * 16, side, side, made);
        CHECK(std::memcmp(made, red, size_t{side} * side * 4) == 0);
    }
}
#endif

TEST_CASE("the textures' detail changes a draw's sampler and bias by its rules") {
    using namespace sonar::render;
    const auto key = [](sl_filter min, sl_filter mag, sl_filter mip, float min_lod = 0.0f, float max_lod = 0.0f) {
        sl_sampler_desc desc{};
        desc.wrap_u = SL_WRAP_CLAMP;
        desc.wrap_v = SL_WRAP_MIRROR;
        desc.min_filter = min;
        desc.mag_filter = mag;
        desc.mip_filter = mip;
        desc.min_lod = min_lod;
        desc.max_lod = max_lod;
        return sampler_key(desc);
    };
    const sl_filter filters[] = {SL_FILTER_LINEAR, SL_FILTER_NEAREST};
    const uint32_t stand_ins[] = {stand_in_none, stand_in_pack, stand_in_pack_levels, stand_in_levels};
    // Off, every sampler is the game's.
    for (const sl_filter min : filters)
        for (const sl_filter mag : filters)
            for (const sl_filter mip : filters)
                for (const float max_lod : {0.0f, 0.25f, 3.0f}) {
                    const SamplerKey game = key(min, mag, mip, 0.0f, max_lod);
                    for (const uint32_t anisotropy : {0u, 1u})
                        for (const uint32_t stand_in : {stand_in_none, stand_in_pack})
                            CHECK(detail_key(game, stand_in, anisotropy) == game);
                    // Made levels with a nearest minifying filter: a game texture's first level alone, as the game's.
                    if (min == SL_FILTER_NEAREST)
                        CHECK(detail_key(game, stand_in_levels, 0) == game);
                }
    // Made levels with a linear minifying filter: every level, by a linear level filter.
    for (const uint32_t stand_in : {stand_in_levels, stand_in_pack_levels})
        for (const sl_filter mip : filters) {
            SamplerKey expected = key(SL_FILTER_LINEAR, SL_FILTER_NEAREST, SL_FILTER_LINEAR);
            CHECK(detail_key(key(SL_FILTER_LINEAR, SL_FILTER_NEAREST, mip, 0.0f, 0.25f), stand_in, 0) == expected);
            CHECK(detail_key(key(SL_FILTER_LINEAR, SL_FILTER_NEAREST, mip, 1.0f, 2.0f), stand_in, 0) == expected);
        }
    // A pack's made levels with a nearest one: the first level alone, by LOD 0 to 0.25 and a nearest level filter.
    const SamplerKey pack_first = key(SL_FILTER_NEAREST, SL_FILTER_LINEAR, SL_FILTER_NEAREST, 0.0f, 0.25f);
    CHECK(detail_key(key(SL_FILTER_NEAREST, SL_FILTER_LINEAR, SL_FILTER_LINEAR), stand_in_pack_levels, 0) ==
          pack_first);

    // Anisotropy: both filters linear, the level filter linear unless a first level is sampled alone, its count in
    // the key; none with both filters nearest.
    for (const uint32_t anisotropy : {2u, 4u, 8u, 16u})
        for (const uint32_t stand_in : stand_ins) {
            const SamplerKey nearest = key(SL_FILTER_NEAREST, SL_FILTER_NEAREST, SL_FILTER_NEAREST, 0.0f, 0.25f);
            if (stand_in != stand_in_pack_levels)
                CHECK(detail_key(nearest, stand_in, anisotropy) == nearest);
            for (const float max_lod : {0.0f, 0.75f, 3.0f}) {
                SamplerKey expected = key(SL_FILTER_LINEAR, SL_FILTER_LINEAR, SL_FILTER_LINEAR, 0.0f, max_lod);
                expected.anisotropy = static_cast<uint8_t>(anisotropy);
                if (stand_in == stand_in_levels || stand_in == stand_in_pack_levels)
                    expected.min_lod = expected.max_lod = 0; // every level
                CHECK(detail_key(key(SL_FILTER_LINEAR, SL_FILTER_NEAREST, SL_FILTER_NEAREST, 0.0f, max_lod), stand_in,
                                 anisotropy) == expected);
            }
            if (stand_in == stand_in_none || stand_in == stand_in_pack) {
                SamplerKey first = key(SL_FILTER_LINEAR, SL_FILTER_LINEAR, SL_FILTER_NEAREST, 0.0f, 0.5f);
                first.anisotropy = static_cast<uint8_t>(anisotropy);
                CHECK(detail_key(key(SL_FILTER_NEAREST, SL_FILTER_LINEAR, SL_FILTER_NEAREST, 0.0f, 0.5f), stand_in,
                                 anisotropy) == first);
            }
        }
    SamplerKey pack_anisotropic = key(SL_FILTER_LINEAR, SL_FILTER_LINEAR, SL_FILTER_NEAREST, 0.0f, 0.25f);
    pack_anisotropic.anisotropy = 16;
    CHECK(detail_key(key(SL_FILTER_NEAREST, SL_FILTER_LINEAR, SL_FILTER_LINEAR), stand_in_pack_levels, 16) ==
          pack_anisotropic);
    // Both nearest stays itself even on a pack's made levels but for which level it reads.
    CHECK(detail_key(key(SL_FILTER_NEAREST, SL_FILTER_NEAREST, SL_FILTER_LINEAR), stand_in_pack_levels, 16) ==
          key(SL_FILTER_NEAREST, SL_FILTER_NEAREST, SL_FILTER_NEAREST, 0.0f, 0.25f));

    // The bias: the game's as it is at 0, -0 included, else the hundredths added.
    CHECK(std::signbit(detail_bias(-0.0f, 0)));
    CHECK_EQ(detail_bias(0.5f, 0), 0.5f);
    CHECK_EQ(detail_bias(1.0f, 100), 2.0f);
    CHECK_EQ(detail_bias(0.25f, -50), -0.25f);
    CHECK_EQ(detail_bias(-2.0f, -200), -4.0f);
}

TEST_CASE("the texture detail calls") {
    CHECK_EQ(sl_render_set_mipmaps(1), SL_ERROR_NOT_INITIALIZED); // stopped
    CHECK_EQ(sl_render_set_anisotropy(16), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_render_set_lod_bias(1.0f), SL_ERROR_NOT_INITIALIZED);
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    // The null sink takes them all: a pack's levels are made on its workers whatever the sink.
    for (const int on : {1, 0})
        CHECK_EQ(sl_render_set_mipmaps(on), SL_OK);
    for (const uint32_t samples : {0u, 1u, 2u, 4u, 8u, 16u})
        CHECK_EQ(sl_render_set_anisotropy(samples), SL_OK);
    for (const uint32_t samples : {3u, 5u, 6u, 12u, 32u, UINT32_MAX})
        CHECK_EQ(sl_render_set_anisotropy(samples), SL_ERROR_INVALID_ARGUMENT);
    for (const float levels : {-2.0f, -0.004f, 0.0f, 1.0f, 2.0f})
        CHECK_EQ(sl_render_set_lod_bias(levels), SL_OK);
    const float inf = std::numeric_limits<float>::infinity();
    for (const float levels : {-2.01f, 2.01f, inf, -inf, std::numeric_limits<float>::quiet_NaN()})
        CHECK_EQ(sl_render_set_lod_bias(levels), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().mipmapped, 0u); // the null sink gives its textures none
}

TEST_CASE("the effect calls") {
    CHECK_EQ(sl_render_set_bloom(SL_BLOOM_STRONG), SL_ERROR_NOT_INITIALIZED); // stopped
    CHECK_EQ(sl_render_set_ambient_occlusion(1), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_render_set_effects_tuning(nullptr), SL_ERROR_NOT_INITIALIZED);
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    // A tuning out of its range is refused before anything else. (Every value of sl_bloom C++ can hold is a choice;
    // the one a C caller passes past them is refused as well.)
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    struct Field {
        float sl_effects_tuning::* field;
        float most;
    };
    const Field fields[] = {
        {&sl_effects_tuning::bloom_threshold, 1.0f},   {&sl_effects_tuning::bloom_knee, 1.0f},
        {&sl_effects_tuning::bloom_subtle, 8.0f},      {&sl_effects_tuning::bloom_strong, 8.0f},
        {&sl_effects_tuning::occlusion_radius, 0.25f}, {&sl_effects_tuning::occlusion_strength, 4.0f},
        {&sl_effects_tuning::occlusion_fade, 1.0f},    {&sl_effects_tuning::bloom_faint, 8.0f},
        {&sl_effects_tuning::shadow_prelit, 1.0f},
    };
    for (const Field& f : fields) {
        for (const float bad : {-0.01f, f.most * 1.01f, inf, -inf, nan}) {
            sl_effects_tuning tuning{};
            tuning.*f.field = bad;
            CHECK_EQ(sl_render_set_effects_tuning(&tuning), SL_ERROR_INVALID_ARGUMENT);
        }
    }
    // The null sink draws nothing, so it has no effects to draw or tune.
    for (const sl_bloom bloom : {SL_BLOOM_OFF, SL_BLOOM_FAINT, SL_BLOOM_SUBTLE, SL_BLOOM_STRONG})
        CHECK_EQ(sl_render_set_bloom(bloom), SL_ERROR_UNSUPPORTED);
    for (const int on : {0, 1})
        CHECK_EQ(sl_render_set_ambient_occlusion(on), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(sl_render_set_effects_tuning(nullptr), SL_ERROR_UNSUPPORTED);
    sl_effects_tuning most{.bloom_threshold = 1.0f,
                           .bloom_knee = 1.0f,
                           .bloom_subtle = 8.0f,
                           .bloom_strong = 8.0f,
                           .occlusion_radius = 0.25f,
                           .occlusion_strength = 4.0f,
                           .occlusion_fade = 1.0f,
                           .bloom_faint = 8.0f,
                           .shadow_prelit = 1.0f,
                           .reflection_strength = 2.0f};
    CHECK_EQ(sl_render_set_effects_tuning(&most), SL_ERROR_UNSUPPORTED);
    const sl_render_stats s = stats();
    CHECK_EQ(s.bloom_presents, 0u);
    CHECK_EQ(s.occlusion_presents, 0u);
    CHECK_EQ(s.effects_unplaced, 0u);
}

namespace effect {

// A perspective view, a 2D one, an orthographic one not 2D, and an orthographic one over the scene.
constexpr uint32_t scene = 0, flat = 1, ortho = 2, over = 3;

sl_view_desc view(uint32_t kind, uint32_t target = SL_TARGET_MAIN, sl_anchor anchor = SL_ANCHOR_CENTER) {
    sl_view_desc v{};
    v.target = target;
    v.anchor = anchor;
    v.flags = kind == flat ? SL_VIEW_2D : kind == over ? SL_VIEW_OVER_SCENE : 0u;
    v.camera.projection.m[0][0] = v.camera.projection.m[1][1] = 1.0f;
    if (kind == scene) {
        v.camera.projection.m[2][2] = -1.0f;
        v.camera.projection.m[2][3] = -1.0f;
        v.camera.projection.m[3][2] = -1.0f;
    } else {
        v.camera.projection.m[2][2] = -1.0f;
        v.camera.projection.m[3][3] = 1.0f;
    }
    return v;
}

// The effect point of views, each drawn unless drawn says otherwise and held where held says so.
sonar::render::EffectPoint point(std::initializer_list<sl_view_desc> views, const std::vector<bool>& drawn = {},
                                 const std::vector<bool>& held = {}) {
    const std::vector<sl_view_desc> v(views);
    return sonar::render::effect_point(
        v.data(), static_cast<uint32_t>(v.size()),
        [&](uint32_t i) { return v[i].target == SL_TARGET_MAIN && (drawn.empty() || drawn[i]); },
        [&](uint32_t i) { return !held.empty() && held[i]; });
}

} // namespace effect

TEST_CASE("the effect point and the scene view") {
    using effect::flat;
    using effect::ortho;
    using effect::over;
    using effect::point;
    using effect::scene;
    using effect::view;
    using sonar::render::EffectPoint;
    const uint32_t none = EffectPoint::no_scene;
    { // a scene, then its 2D: between them
        const EffectPoint at = point({view(scene), view(flat), view(flat)});
        CHECK_EQ(at.before, 1u);
        CHECK_EQ(at.scene, 0u);
    }
    { // a 2D backdrop, the scene and its 2D: the backdrop takes the effects with the scene
        const EffectPoint at = point({view(flat), view(scene), view(flat)});
        CHECK_EQ(at.before, 2u);
        CHECK_EQ(at.scene, 1u);
    }
    { // no 2D view: after the last, from the last perspective view
        const EffectPoint at = point({view(scene), view(scene)});
        CHECK_EQ(at.before, 2u);
        CHECK_EQ(at.scene, 1u);
    }
    { // 2D alone: after the last, with no scene
        const EffectPoint at = point({view(flat), view(flat)});
        CHECK_EQ(at.before, 2u);
        CHECK_EQ(at.scene, none);
    }
    { // an orthographic view not marked 2D places the point, but is no scene
        const EffectPoint at = point({view(ortho), view(flat)});
        CHECK_EQ(at.before, 1u);
        CHECK_EQ(at.scene, none);
        const EffectPoint after = point({view(scene), view(ortho), view(flat)});
        CHECK_EQ(after.before, 2u);
        CHECK_EQ(after.scene, 0u);
    }
    { // views of other targets and views not drawn are passed over
        const EffectPoint at = point({view(scene), view(flat, SL_TARGET_LAYER), view(scene), view(flat)});
        CHECK_EQ(at.before, 3u);
        CHECK_EQ(at.scene, 2u);
        const EffectPoint undrawn =
            point({view(scene), view(flat), view(scene), view(flat)}, {true, false, false, true});
        CHECK_EQ(undrawn.before, 3u);
        CHECK_EQ(undrawn.scene, 0u);
        const EffectPoint layer = point({view(scene, SL_TARGET_LAYER), view(flat)});
        CHECK_EQ(layer.before, 2u);
        CHECK_EQ(layer.scene, none);
    }
    { // no view over the scene: none drawn at the point
        const EffectPoint at = point({view(scene), view(ortho), view(flat)});
        CHECK_EQ(at.over_from, 2u);
        const sl_view_desc both[] = {view(scene), view(scene)};
        const EffectPoint end = point({both[0], both[1]});
        CHECK_EQ(end.before, 2u);
        CHECK(!sonar::render::drawn_at_point(end, both[0], 0));
        CHECK(!sonar::render::drawn_at_point(end, both[1], 1));
    }
    { // views over the scene before its 2D are drawn at the point, after the effects, and are never the scene view
        const EffectPoint at = point({view(scene), view(over), view(ortho, SL_TARGET_LAYER), view(over), view(flat)});
        CHECK_EQ(at.before, 4u);
        CHECK_EQ(at.scene, 0u);
        CHECK_EQ(at.over_from, 1u);
        const sl_view_desc v[] = {view(scene), view(over), view(flat)};
        CHECK(!sonar::render::drawn_at_point(at, v[0], 0));
        CHECK(sonar::render::drawn_at_point(at, v[1], 1));
        CHECK(sonar::render::drawn_at_point(at, v[1], 3));
        CHECK(!sonar::render::drawn_at_point(at, v[1], 4));
        CHECK(!sonar::render::drawn_at_point(at, v[2], 2));
        const EffectPoint end = point({view(flat), view(scene), view(over), view(over)});
        CHECK_EQ(end.before, 4u);
        CHECK_EQ(end.scene, 1u);
        CHECK_EQ(end.over_from, 2u);
        sl_view_desc perspective = view(scene);
        perspective.flags = SL_VIEW_OVER_SCENE;
        const EffectPoint flagged = point({view(scene), perspective, view(flat)});
        CHECK_EQ(flagged.before, 2u);
        CHECK_EQ(flagged.scene, 0u);
        CHECK_EQ(flagged.over_from, 1u);
    }
    { // a view of the scene after them keeps its place before the effects, and they still come after
        const EffectPoint at = point({view(scene), view(over), view(scene), view(over), view(flat)});
        CHECK_EQ(at.before, 4u);
        CHECK_EQ(at.scene, 2u);
        CHECK_EQ(at.over_from, 1u);
    }
    { // one before a view a copy follows, one that clears or one marked neither and not in perspective, a fade across
      // the scene, stays where it is
        const EffectPoint unmarked = point({view(scene), view(over), view(ortho), view(over), view(flat)});
        CHECK_EQ(unmarked.before, 4u);
        CHECK_EQ(unmarked.scene, 0u);
        CHECK_EQ(unmarked.over_from, 3u);
        const EffectPoint held = point({view(scene), view(over), view(scene), view(over), view(flat)}, {},
                                       {false, false, true, false, false});
        CHECK_EQ(held.before, 4u);
        CHECK_EQ(held.over_from, 3u);
        const EffectPoint own = point({view(scene), view(over), view(flat)}, {}, {false, true, false});
        CHECK_EQ(own.over_from, 2u);
        sl_view_desc clears = view(scene);
        clears.flags |= SL_VIEW_CLEAR_DEPTH;
        const EffectPoint cleared = point({view(scene), view(over), clears, view(over), view(flat)});
        CHECK_EQ(cleared.over_from, 3u);
        const EffectPoint undrawn = point({view(scene), view(over), view(scene), view(over), view(flat)},
                                          {true, true, false, true, true}, {false, false, true, false, false});
        CHECK_EQ(undrawn.over_from, 1u);
    }
    { // before any view of the scene they are passed over, as 2D views are, and stay where they are
        const EffectPoint at = point({view(over), view(flat)});
        CHECK_EQ(at.before, 2u);
        CHECK_EQ(at.scene, none);
        CHECK_EQ(at.over_from, 2u);
        const EffectPoint backdrop = point({view(over), view(scene), view(flat)});
        CHECK_EQ(backdrop.before, 2u);
        CHECK_EQ(backdrop.scene, 1u);
        CHECK_EQ(backdrop.over_from, 2u);
    }
    { // a stretched scene with a 2D view anchored left
        const EffectPoint at =
            point({view(scene, SL_TARGET_MAIN, SL_ANCHOR_STRETCH), view(flat, SL_TARGET_MAIN, SL_ANCHOR_LEFT)});
        CHECK_EQ(at.before, 1u);
        CHECK_EQ(at.scene, 0u);
    }
    { // the HUD's draws: from the first view of the scene, a view that clears from its clear, past what a copy holds
      // and a fade covers; with no scene, none
        CHECK_EQ(point({view(scene), view(flat)}).hud_from, 0u);
        CHECK_EQ(point({view(flat), view(scene), view(over), view(flat)}).hud_from, 1u);
        sl_view_desc clears = view(scene);
        clears.flags |= SL_VIEW_CLEAR_DEPTH;
        const EffectPoint cleared = point({view(scene), view(over), clears, view(flat)});
        CHECK_EQ(cleared.hud_from, 2u);
        CHECK_EQ(cleared.over_from, 3u);
        const EffectPoint held =
            point({view(scene), view(scene), view(scene), view(flat)}, {}, {false, true, false, false});
        CHECK_EQ(held.hud_from, 2u);
        CHECK_EQ(point({view(scene), view(ortho), view(flat)}).hud_from, 2u);
        CHECK_EQ(point({view(scene), view(ortho)}).hud_from, 2u);
        CHECK_EQ(point({view(flat), view(flat)}).hud_from, 2u);
        CHECK_EQ(point({view(over), view(flat)}).hud_from, 2u);
        sl_view_desc map = view(scene);
        map.flags = SL_VIEW_SHADOW_MAP;
        const EffectPoint shadowed = point({map, view(scene), view(flat)});
        CHECK_EQ(shadowed.hud_from, 1u);
        const EffectPoint at = point({view(scene), view(over), view(ortho, SL_TARGET_LAYER), view(scene), view(flat)});
        CHECK_EQ(at.hud_from, 0u);
        CHECK(sonar::render::hud_at_point(at, view(scene), 0));
        CHECK(sonar::render::hud_at_point(at, view(scene), 3));
        CHECK(!sonar::render::hud_at_point(at, view(over), 1));
        CHECK(!sonar::render::hud_at_point(at, view(flat), 4));
        CHECK(!sonar::render::hud_at_point(at, map, 0));
        CHECK(!sonar::render::hud_at_point(shadowed, view(scene), 2));
    }
    { // no views
        const EffectPoint at =
            sonar::render::effect_point(nullptr, 0, [](uint32_t) { return true; }, [](uint32_t) { return false; });
        CHECK_EQ(at.before, 0u);
        CHECK_EQ(at.scene, none);
        CHECK_EQ(at.over_from, 0u);
    }
}

TEST_CASE("effect_points finds disjoint split-screen tiles batched or interleaved") {
    using effect::flat;
    using effect::over;
    using effect::scene;
    using effect::view;
    using sonar::render::EffectPoints;
    const auto tile_view = [](auto k, float x, float y, float w, float h) {
        sl_view_desc d = view(k);
        d.viewport = {x, y, w, h, 0.0f, 1.0f};
        return d;
    };
    const auto run = [](std::initializer_list<sl_view_desc> views) {
        const std::vector<sl_view_desc> v(views);
        return sonar::render::effect_points(
            v.data(), static_cast<uint32_t>(v.size()), [&](uint32_t i) { return v[i].target == SL_TARGET_MAIN; },
            [](uint32_t) { return false; });
    };
    { // 4P batched 3D tiles before 2D HUD
        const EffectPoints pts =
            run({tile_view(scene, 0, 0, 320, 240), tile_view(over, 0, 0, 320, 240), tile_view(scene, 320, 0, 320, 240),
                 tile_view(scene, 0, 240, 320, 240), tile_view(scene, 320, 240, 320, 240), view(flat)});
        REQUIRE_EQ(pts.count, 4u);
        CHECK_EQ(pts.points[0].scene, 0u);
        CHECK_EQ(pts.points[0].before, 2u);
        CHECK_EQ(pts.points[0].over_from, 1u);
        CHECK_EQ(pts.points[1].scene, 2u);
        CHECK_EQ(pts.points[1].before, 3u);
        CHECK_EQ(pts.points[2].scene, 3u);
        CHECK_EQ(pts.points[2].before, 4u);
        CHECK_EQ(pts.points[3].scene, 4u);
        CHECK_EQ(pts.points[3].before, 5u);
    }
    { // 2P interleaved with scissor-offset overlapping viewports but disjoint scissors
        sl_view_desc p0 = tile_view(scene, 0, -106, 640, 480);
        p0.scissor = {0, 0, 640, 240};
        sl_view_desc p1 = tile_view(scene, 0, 124, 640, 480);
        p1.scissor = {0, 240, 640, 240};
        const EffectPoints pts = run({p0, view(flat), p1, view(flat)});
        REQUIRE_EQ(pts.count, 2u);
        CHECK_EQ(pts.points[0].scene, 0u);
        CHECK_EQ(pts.points[0].before, 1u);
        CHECK_EQ(pts.points[1].scene, 2u);
        CHECK_EQ(pts.points[1].before, 3u);
    }
    { // 1P with a post-2D overlapping perspective view keeps a single effect point
        const EffectPoints pts = run({view(scene), view(flat), view(scene)});
        REQUIRE_EQ(pts.count, 1u);
        CHECK_EQ(pts.points[0].scene, 0u);
        CHECK_EQ(pts.points[0].before, 1u);
    }
}

TEST_CASE("a depth gives back the w it was drawn at") {
    // GX's perspective projection as emu64 makes it (record.cpp, projection): C_MTXPerspective's rows with GX's depth,
    // -w to 0, moved to 0 to w by adding row 3 to row 2.
    const auto gx = [](float n, float f) {
        sl_mat44 p{};
        p.m[0][0] = p.m[1][1] = 1.0f;
        p.m[2][2] = -n / (f - n) - 1.0f;
        p.m[2][3] = -(f * n) / (f - n);
        p.m[3][2] = -1.0f;
        return p;
    };
    // A 0-to-1 projection looking down +z, its w the eye's z.
    const auto forward = [](float n, float f) {
        sl_mat44 p{};
        p.m[0][0] = p.m[1][1] = 1.0f;
        p.m[2][2] = f / (f - n);
        p.m[2][3] = -(f * n) / (f - n);
        p.m[3][2] = 1.0f;
        return p;
    };
    struct Case {
        sl_mat44 p;
        float near, far, sign; // the eye's z is sign · w
    };
    const Case cases[] = {{gx(1.0f, 1000.0f), 1.0f, 1000.0f, -1.0f},
                          {gx(10.0f, 30000.0f), 10.0f, 30000.0f, -1.0f},
                          {forward(0.5f, 500.0f), 0.5f, 500.0f, 1.0f}};
    const float ranges[][2] = {{0.0f, 1.0f}, {0.25f, 0.75f}, {0.5f, 1.0f}};
    for (const Case& c : cases) {
        for (const auto& range : ranges) {
            const sonar::render::DepthToW to = sonar::render::depth_to_w(c.p, range[0], range[1]);
            REQUIRE(to.valid);
            // The far plane only to the float projection's own precision: p22 holds f / (f - n) to a float's.
            CHECK_NEAR(to.far, c.far, 1e-3 * c.far);
            // Distances up to 30 times the near plane's: past that a float depth no longer holds w to 1e-5.
            for (const float times : {1.0f, 1.5f, 2.0f, 3.0f, 5.0f, 10.0f, 20.0f, 30.0f}) {
                const double w = double{c.near} * times;
                const double z = c.sign * w;
                const double clip_z = double{c.p.m[2][2]} * z + c.p.m[2][3];
                const double clip_w = double{c.p.m[3][2]} * z + c.p.m[3][3];
                REQUIRE(std::fabs(clip_w - w) < 1e-9 * w);
                const float depth = static_cast<float>(range[0] + clip_z / clip_w * (double{range[1]} - range[0]));
                const float got = sonar::render::depth_w(to, depth);
                CHECK_NEAR(double{got}, w, 1e-5 * w);
            }
            // The far plane and past it, the far clear, give 0.
            CHECK_EQ(sonar::render::depth_w(to, range[1]), 0.0f);
            CHECK_EQ(sonar::render::depth_w(to, range[1] + 0.01f), 0.0f);
        }
    }
    // An orthographic projection, or no depth range, has no w by depth.
    sl_mat44 ortho{};
    ortho.m[0][0] = ortho.m[1][1] = ortho.m[3][3] = 1.0f;
    ortho.m[2][2] = -1.0f;
    CHECK(!sonar::render::depth_to_w(ortho, 0.0f, 1.0f).valid);
    CHECK(!sonar::render::depth_to_w(gx(1.0f, 100.0f), 0.5f, 0.5f).valid);
    CHECK_EQ(sonar::render::depth_w(sonar::render::depth_to_w(ortho, 0.0f, 1.0f), 0.5f), 0.0f);
}

TEST_CASE("a released resource lives until no queued or presented frame can use it") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh kept = make_mesh();
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t id = SL_ID(1, 0);
    const Mat34 world;

    // Released while the frame that draws it records: that frame may still use it.
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    const sl_xform x = sl_xform_set(f, id, &world, 0);
    const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    sl_mesh_release(mesh);
    sl_mesh_release(mesh);               // twice is harmless
    CHECK_EQ(sl_frame_submit(f), SL_OK); // frame 1
    CHECK_EQ(stats().problems, 0u);
    CHECK_EQ(stats().meshes, 2u);
    CHECK_EQ(stats().pending_releases, 1u);

    submit_frame(kept, material, &id, &world, 1); // frame 2; frame 1 is still the presenter's previous
    CHECK_EQ(stats().pending_releases, 1u);
    REQUIRE_EQ(sl_render_present(0.5f), SL_OK);   // holds frames 1 and 2
    submit_frame(kept, material, &id, &world, 1); // frame 3
    submit_frame(kept, material, &id, &world, 1); // frame 4: the latest are 3 and 4, but 1 is still held
    CHECK_EQ(stats().pending_releases, 1u);
    REQUIRE_EQ(sl_render_present(0.5f), SL_OK);   // lets go of 1 and 2
    submit_frame(kept, material, &id, &world, 1); // frame 5: its begin destroys the mesh
    CHECK_EQ(stats().pending_releases, 0u);
    CHECK_EQ(stats().meshes, 1u);
    CHECK_EQ(stats().problems, 0u);

    // Drawing a mesh released before the frame began is a problem, and so is drawing a destroyed one.
    const sl_mesh late = make_mesh();
    sl_mesh_release(late);
    submit_frame(late, material, &id, &world, 1);
    CHECK_EQ(stats().problems, 1u);
    submit_frame(mesh, material, &id, &world, 1);
    CHECK_EQ(stats().problems, 2u);

    // Released between frames, a resource waits for the frames in use, then for none.
    sl_material_release(material);
    CHECK_EQ(stats().materials, 1u);
    CHECK_EQ(stats().pending_releases, 2u);     // the material and `late`
    REQUIRE_EQ(sl_render_present(1.0f), SL_OK); // lets go of 3 and 4, holds 6 and 7
    sl_frame* next = sl_frame_begin();          // frame 8: frame 7 still draws the material
    REQUIRE(next);
    CHECK_EQ(stats().pending_releases, 1u);
    CHECK_EQ(stats().meshes, 1u);
    CHECK_EQ(sl_frame_submit(next), SL_OK);
}

TEST_CASE("latched at each tick, presents never decide when a released resource goes") {
    uint32_t reused[2] = {};
    for (const bool presents : {false, true}) {
        Library lib;
        REQUIRE_EQ(lib.started(), SL_OK);
        const sl_mesh kept = make_mesh();
        const sl_mesh mesh = make_mesh();
        const sl_material material = make_material();
        const uint64_t id = SL_ID(1, 0);
        const Mat34 world;

        submit_frame(mesh, material, &id, &world, 1); // frame 1
        sl_mesh_release(mesh);
        submit_frame(kept, material, &id, &world, 1); // frame 2
        sonar::render_tick_boundary(0, true);         // 1 is in use until the next latch
        submit_frame(kept, material, &id, &world, 1); // frame 3
        submit_frame(kept, material, &id, &world, 1); // frame 4
        // Unlatched, this present would let go of 1 and 2, and frame 5's begin would destroy the mesh.
        if (presents)
            REQUIRE_EQ(sl_render_present(0.5f), SL_OK);
        submit_frame(kept, material, &id, &world, 1); // frame 5
        CHECK_EQ(stats().pending_releases, 1u);
        CHECK_EQ(stats().meshes, 2u);
        sonar::render_tick_boundary(33'000'000, true); // now 4, which the presenter moves past
        submit_frame(kept, material, &id, &world, 1);  // frame 6: its begin destroys the mesh
        CHECK_EQ(stats().pending_releases, 0u);
        CHECK_EQ(stats().meshes, 1u);
        reused[presents] = make_mesh().id;
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
        CHECK_EQ(stats().problems, 0u);
    }
    CHECK_EQ(reused[0], reused[1]);
}

TEST_CASE("transforms blend by identity between the two latest frames") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    CHECK_EQ(sl_render_present(1.0f), SL_ERROR_NOT_FOUND);

    const uint64_t a = SL_ID(1, 0), b = SL_ID(2, 0), c = SL_ID(3, 0);
    const uint64_t first_ids[4] = {a, b, 0, SL_ID(4, 0)};
    const Mat34 first[4] = {place(0, 0, 0), place(10, 0, 0), place(5, 5, 5), place(7, 0, 0)};
    submit_frame(mesh, material, first_ids, first, 4);

    // One frame: nothing to blend with.
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.serial, 1u);
    CHECK_EQ(r.previous_serial, 0u);
    CHECK_EQ(r.snap_counts[SL_SNAP_UNMATCHED], 4u);
    for (uint32_t i = 0; i < 4; ++i)
        CHECK(same(r.xforms[i], first[i]));

    // a moves and turns, b teleports, c is new, the fourth has no id, and SL_ID(4, 0) is gone.
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    const Mat34 second[4] = {place(2, 0, 0, pi / 3), place(-10, 0, 0), place(1, 1, 1), place(6, 6, 6)};
    const uint64_t second_ids[4] = {a, b, c, 0};
    sl_xform x[4];
    for (uint32_t i = 0; i < 4; ++i)
        x[i] = sl_xform_set(f, second_ids[i], &second[i], 0);
    CHECK_EQ(sl_xform_snap(f, b), SL_OK);
    const sl_draw_desc d = draw_desc(mesh, material, x, 4);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    CHECK_EQ(sl_frame_submit(f), SL_OK);

    // Alpha 1 is the current frame, bit for bit.
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    CHECK_EQ(r.serial, 2u);
    CHECK_EQ(r.previous_serial, 1u);
    CHECK_EQ(r.alpha, 1.0f);
    REQUIRE_EQ(r.xform_count, 4u);
    for (uint32_t i = 0; i < 4; ++i)
        CHECK(same(r.xforms[i], second[i]));
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.snaps[1], uint8_t{SL_SNAP_EXPLICIT});
    CHECK_EQ(r.snaps[2], uint8_t{SL_SNAP_UNMATCHED});
    CHECK_EQ(r.snaps[3], uint8_t{SL_SNAP_UNMATCHED});
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 1u);
    CHECK_EQ(r.snap_counts[SL_SNAP_UNMATCHED], 2u);
    CHECK_EQ(r.snap_counts[SL_SNAP_EXPLICIT], 1u);
    // Past 1 is clamped.
    REQUIRE_EQ(sl_render_present_resolved(3.0f, &r), SL_OK);
    CHECK_EQ(r.alpha, 1.0f);
    CHECK(same(r.xforms[0], second[0]));

    // Alpha 0 is the previous frame, bit for bit, where matched; the snapped show the current frame.
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    CHECK(same(r.xforms[0], first[0]));
    for (uint32_t i = 1; i < 4; ++i)
        CHECK(same(r.xforms[i], second[i]));
    REQUIRE_EQ(sl_render_present_resolved(-1.0f, &r), SL_OK);
    CHECK(same(r.xforms[0], first[0]));

    // Halfway: translation lerped, rotation slerped.
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    const Mat34 mid = r.xforms[0];
    CHECK_NEAR(mid.m[0][3], 1.0, 1e-6);
    CHECK_NEAR(mid.m[0][0], std::cos(pi / 6), 1e-5);
    CHECK_NEAR(mid.m[0][2], std::sin(pi / 6), 1e-5);
    CHECK_NEAR(mid.m[1][1], 1.0, 1e-5);
    CHECK(same(r.xforms[1], second[1]));
    CHECK_EQ(r.draw_count, 1u);
    CHECK_EQ(r.draws[0].desc.xform_count, 4u);
}

TEST_CASE("normal matrices are set once per transform, resolve as their transforms' and blend by element") {
    const Mat34 turned = place(0, 0, 0, pi / 2), tilted = place(9, 9, 9, pi / 5);
    sl_mat34 scaled = place(0, 0, 0);
    scaled.m[0][0] = 3.0f;
    scaled.m[2][1] = -2.0f;
    CHECK_EQ(sl_xform_set_normal(nullptr, sl_xform{1}, &turned), SL_ERROR_NOT_INITIALIZED);

    // In a fresh library, so the handles come out the same: one draw of one transform, with or without a normal
    // matrix. Without, the pinned hashes of the cases above and below hold.
    const auto hashed = [&](const sl_mat34* normal) {
        Library lib;
        REQUIRE_EQ(lib.started(), SL_OK);
        const sl_mesh mesh = make_mesh();
        const sl_material material = make_material();
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 at = place(1, 2, 3);
        const sl_xform x = sl_xform_set(f, 0, &at, 0);
        if (normal)
            CHECK_EQ(sl_xform_set_normal(f, x, normal), SL_OK);
        const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        CHECK_EQ(stats().problems, 0u);
        return sl_render_frame_hash();
    };
    const uint64_t without = hashed(nullptr);
    const uint64_t with = hashed(&scaled); // exact elements, so the same on every host
    CHECK(without != 0);
    CHECK(with != without);
    CHECK_EQ(hashed(&scaled), with);
    sl_mat34 nudged = scaled;
    nudged.m[2][3] = std::nextafter(0.0f, 1.0f); // its translation is ignored, but hashed as recorded
    CHECK(hashed(&nudged) != with);
    // Pinned: a change to the encoding changes it on purpose.
    CHECK_EQ(with, 0xbb05a220b66b1418ull);

    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t ids[3] = {SL_ID(1, 0), SL_ID(2, 0), SL_ID(3, 0)};
    // Records the three transforms, one draw of them, the given normal matrices (NULL for none) and the snap of
    // the first when asked.
    const auto record = [&](const Mat34* worlds, const sl_mat34* const* normals, bool snap_first) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_xform x[3];
        for (uint32_t i = 0; i < 3; ++i)
            x[i] = sl_xform_set(f, ids[i], &worlds[i], 0);
        for (uint32_t i = 0; i < 3; ++i)
            if (normals[i])
                CHECK_EQ(sl_xform_set_normal(f, x[i], normals[i]), SL_OK);
        if (snap_first)
            CHECK_EQ(sl_xform_snap(f, ids[0]), SL_OK);
        const sl_draw_desc d = draw_desc(mesh, material, x, 3);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };

    // Refusals: each counts as a problem but the NULL normal.
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    const Mat34 first[3] = {place(0, 0, 0), place(4, 0, 0), place(8, 0, 0)};
    sl_xform x[3];
    for (uint32_t i = 0; i < 3; ++i)
        x[i] = sl_xform_set(f, ids[i], &first[i], 0);
    const uint64_t problems = stats().problems;
    CHECK_EQ(sl_xform_set_normal(f, x[0], nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, problems);
    CHECK_EQ(sl_xform_set_normal(nullptr, x[0], &turned), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_normal(f, sl_xform{0}, &turned), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_normal(f, sl_xform{4}, &turned), SL_ERROR_INVALID_ARGUMENT); // not of this frame
    sl_mat34 bad = turned;
    bad.m[1][2] = NAN;
    CHECK_EQ(sl_xform_set_normal(f, x[0], &bad), SL_ERROR_INVALID_ARGUMENT);
    bad = turned;
    bad.m[0][3] = INFINITY; // the translation too
    CHECK_EQ(sl_xform_set_normal(f, x[0], &bad), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_normal(f, x[0], &turned), SL_OK);
    CHECK_EQ(sl_xform_set_normal(f, x[0], &turned), SL_ERROR_INVALID_ARGUMENT); // once per transform
    const sl_draw_desc d = draw_desc(mesh, material, x, 3);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(sl_xform_set_normal(f, x[1], &turned), SL_ERROR_INVALID_ARGUMENT); // not being recorded
    CHECK_EQ(stats().problems, problems + 7);
    CHECK_EQ(stats().frames_invalid, 0u);

    // Set and unset: the set one as recorded, the others their transforms' own matrices.
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE(r.normal_xforms);
    CHECK(same(r.normal_xforms[0], turned));
    CHECK(same(r.normal_xforms[1], r.xforms[1]));
    CHECK(same(r.normal_xforms[2], r.xforms[2]));

    // Both frames set the first's, the current only the second's, and neither the third's.
    const Mat34 second[3] = {place(2, 0, 0, pi / 3), place(6, 0, 0), place(10, 0, 0, pi / 4)};
    const sl_mat34* const normals[3] = {&scaled, &tilted, nullptr};
    record(second, normals, false);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE(r.normal_xforms);
    sl_mat34 mid;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j)
            mid.m[i][j] = sonar::lerp(turned.m[i][j], scaled.m[i][j], 0.5f);
    CHECK(same(r.normal_xforms[0], mid));
    CHECK(same(r.normal_xforms[1], tilted));
    CHECK(same(r.normal_xforms[2], r.xforms[2])); // blended as its transform
    CHECK(!same(r.xforms[2], second[2]));
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    CHECK(same(r.normal_xforms[0], scaled));

    // A snapped transform does not blend, so neither does its normal matrix.
    const sl_mat34* const first_only[3] = {&turned, nullptr, nullptr};
    record(first, first_only, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE(r.normal_xforms);
    CHECK(same(r.normal_xforms[0], turned));
    CHECK(same(r.normal_xforms[1], r.xforms[1]));

    // A frame that sets none resolves none, though the frame before set some.
    const sl_mat34* const none[3] = {};
    record(second, none, false);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK(!r.normal_xforms);
    CHECK_EQ(stats().problems, problems + 7);
}

TEST_CASE("snaps by flag, forget, camera cut, snap all, turn, distance and repeated ids") {
    sl_render_desc desc = Library::hashing();
    desc.snap_distance = 5.0f;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t flagged = SL_ID(20, 0), turned = SL_ID(21, 0), moved = SL_ID(22, 0), grown = SL_ID(23, 0);
    const uint64_t cut_one = SL_ID(24, 0);

    // Records: owners 7 and 8 with two and one transforms by ordinal, then the transforms above. The camera views
    // are cut when `cut` is set.
    auto record = [&](float step, bool cut, bool snap_everything, bool explicit_owner_ids) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = perspective_view_desc();
        const sl_view main_view = sl_frame_view(f, &vd);
        const sl_view other = sl_frame_view(f, &vd);
        sl_xform x[8];
        const Mat34 at = place(step, 0, 0);
        if (explicit_owner_ids) {
            x[0] = sl_xform_set(f, SL_ID(7, 0), &at, 0);
            x[1] = sl_xform_set(f, SL_ID(7, 1), &at, 0);
            x[2] = sl_xform_set(f, SL_ID(8, 0), &at, 0);
        } else {
            sl_owner_begin(f, 7);
            x[0] = sl_xform_set(f, 0, &at, 0);
            sl_owner_begin(f, 8);
            x[2] = sl_xform_set(f, 0, &at, 0);
            sl_owner_end(f);
            x[1] = sl_xform_set(f, 0, &at, 0);
            sl_owner_end(f);
        }
        x[3] = sl_xform_set(f, flagged, &at, step > 0 ? SL_XFORM_SNAP : 0);
        const Mat34 turn = place(0, 0, 0, step * 2 * pi / 3); // 120 degrees per step
        x[4] = sl_xform_set(f, turned, &turn, 0);
        const Mat34 away = place(step * 6, 0, 0); // 6 units per step: past 5
        x[5] = sl_xform_set(f, moved, &away, 0);
        Mat34 big = Mat34::from_scale({2, 2, 2});
        big.set_column(3, {step * 6, 0, 0}); // 6 units, but scale 2 allows 10
        x[6] = sl_xform_set(f, grown, &big, 0);
        x[7] = sl_xform_set(f, cut_one, &at, 0);
        const sl_draw_desc main_draw = draw_desc(mesh, material, x, 7);
        const sl_draw_desc other_draw = draw_desc(mesh, material, x + 7, 1);
        CHECK_EQ(sl_frame_draw(f, main_view, &main_draw), SL_OK);
        CHECK_EQ(sl_frame_draw(f, other, &other_draw), SL_OK);
        if (cut)
            CHECK_EQ(sl_view_snap(f, other), SL_OK);
        if (snap_everything)
            sl_frame_snap_all(f);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };

    record(0, false, false, false);
    CHECK_EQ(sl_owner_forget(7), SL_OK); // between frames: applies to the next submitted
    record(1, true, false, false);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, 8u);
    // Set in the order SL_ID(7, 0), SL_ID(8, 0), SL_ID(7, 1).
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_FORGET});
    CHECK_EQ(r.snaps[1], uint8_t{SL_SNAP_NONE}); // owner 8, nested in 7, keeps its ids
    CHECK_EQ(r.snaps[2], uint8_t{SL_SNAP_FORGET});
    CHECK_EQ(r.snaps[3], uint8_t{SL_SNAP_EXPLICIT});
    CHECK_EQ(r.snaps[4], uint8_t{SL_SNAP_ROTATION});
    CHECK_EQ(r.snaps[5], uint8_t{SL_SNAP_DISTANCE});
    CHECK_EQ(r.snaps[6], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.snaps[7], uint8_t{SL_SNAP_CUT});
    CHECK_NEAR(r.xforms[1].m[0][3], 0.5, 1e-6);
    CHECK_NEAR(r.xforms[6].m[0][3], 3.0, 1e-6);

    // The owners' ordinals gave SL_ID(owner, n): the same ids given explicitly, in another order, match them.
    record(2, false, false, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.snaps[1], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.snaps[2], uint8_t{SL_SNAP_NONE});
    CHECK_NEAR(r.xforms[0].m[0][3], 1.5, 1e-6);

    record(3, false, true, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_ALL], 8u);

    // An id set twice snaps both, in the frame it repeats in and in the next.
    const uint64_t ids[3] = {SL_ID(30, 0), SL_ID(30, 0), SL_ID(31, 0)};
    const Mat34 worlds[3] = {place(0, 0, 0), place(1, 0, 0), place(2, 0, 0)};
    submit_frame(mesh, material, ids, worlds, 3);
    submit_frame(mesh, material, ids + 2, worlds + 2, 1);
    submit_frame(mesh, material, ids, worlds, 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_UNMATCHED});
    submit_frame(mesh, material, ids, worlds, 3);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_DUPLICATE});
    CHECK_EQ(r.snaps[1], uint8_t{SL_SNAP_DUPLICATE});
    submit_frame(mesh, material, ids, worlds, 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_DUPLICATE});
}

TEST_CASE("keyed owners that share a key pair by owner in either order, until one is retired") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t a = 100, b = 200, key = 7;
    // Records a frame of the transforms `set` sets, drawn by one draw.
    const auto record = [&](auto&& set) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = perspective_view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        std::vector<sl_xform> x;
        set(f, x);
        const sl_draw_desc d = draw_desc(mesh, material, x.data(), static_cast<uint32_t>(x.size()));
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    // Owners a and b draw the same key, a twice and b once, a walked first unless `swapped`; then a is begun again,
    // as by a game that walks its objects once more for their shadows, and draws it a third time. Each transform sits
    // at x = step + its place: a's at 0, 10 and 30, b's at 20. places takes them in the order they were set.
    const auto walk = [&](float step, bool swapped, std::vector<float>& places) {
        places.clear();
        record([&](sl_frame* f, std::vector<sl_xform>& x) {
            const auto draw = [&](uint64_t owner, std::initializer_list<float> at) {
                sl_owner_begin_keyed(f, owner);
                for (float place_x : at) {
                    const uint64_t id = sl_owner_id(f, key);
                    CHECK(id != 0);
                    const Mat34 world = place(step + place_x, 0, 0);
                    x.push_back(sl_xform_set(f, id, &world, 0));
                    places.push_back(place_x);
                }
                sl_owner_end(f);
            };
            if (swapped) {
                draw(b, {20});
                draw(a, {0, 10});
            } else {
                draw(a, {0, 10});
                draw(b, {20});
            }
            draw(a, {30});
        });
    };
    std::vector<float> places;
    walk(0, false, places);
    walk(1, true, places);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, 4u);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK_EQ(r.snaps[i], uint8_t{SL_SNAP_NONE});
        CHECK_NEAR(r.xforms[i].m[0][3], 0.5 + places[i], 1e-5);
    }

    // Retired, a's ids are new: its transforms pair with nothing before, b's still blend; and from then on a's pair
    // with themselves again.
    CHECK_EQ(sl_owner_retire(a), SL_OK);
    walk(2, false, places);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t i = 0; i < 4; ++i)
        CHECK_EQ(r.snaps[i], places[i] == 20 ? uint8_t{SL_SNAP_NONE} : uint8_t{SL_SNAP_UNMATCHED});
    CHECK_NEAR(r.xforms[2].m[0][3], 1.5 + 20, 1e-5);
    walk(3, true, places);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 4u);

    // Outside every owner a key's ids are SL_ID(key, n). An id-0 transform inside a keyed owner takes the ids of the
    // plain owner around it: the next frame's SL_ID(9, 0) given explicitly pairs with it.
    record([&](sl_frame* f, std::vector<sl_xform>& x) {
        CHECK_EQ(sl_owner_id(f, key), SL_ID(key, 0));
        CHECK_EQ(sl_owner_id(f, key), SL_ID(key, 1));
        sl_owner_begin(f, 9);
        sl_owner_begin_keyed(f, a);
        const Mat34 world = place(0, 0, 0);
        x.push_back(sl_xform_set(f, 0, &world, 0));
        sl_owner_end(f);
        sl_owner_end(f);
    });
    record([&](sl_frame* f, std::vector<sl_xform>& x) {
        const Mat34 world = place(1, 0, 0);
        x.push_back(sl_xform_set(f, SL_ID(9, 0), &world, 0));
    });
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_NONE});
    CHECK_NEAR(r.xforms[0].m[0][3], 0.5, 1e-6);

    // No frame: no id, and a problem each.
    const uint64_t problems = stats().problems;
    CHECK_EQ(sl_owner_id(nullptr, key), 0u);
    sl_owner_begin_keyed(nullptr, a);
    CHECK_EQ(stats().problems, problems + 2);
}

TEST_CASE("a history gap snaps everything, and a view whose transforms mostly jump is a detected cut") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t ids[5] = {SL_ID(40, 0), SL_ID(40, 1), SL_ID(40, 2), SL_ID(40, 3), SL_ID(40, 4)};
    Mat34 still[5], turned[5], some_turned[5];
    for (uint32_t i = 0; i < 5; ++i) {
        still[i] = place(static_cast<float>(i), 0, 0);
        turned[i] = place(static_cast<float>(i), 0, 0, pi); // half a turn: past 90 degrees
    }
    sl_resolved_frame r;

    // Frames begun before any tick have no time, so they never gap.
    submit_frame(mesh, material, ids, still, 5);
    submit_frame(mesh, material, ids, still, 5);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 5u);

    // 250 ms of simulation time between two frames still blends; a nanosecond more matches nothing.
    sonar::render_tick_boundary(1'000'000'000);
    submit_frame(mesh, material, ids, still, 5);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 5u);
    sonar::render_tick_boundary(1'250'000'000);
    submit_frame(mesh, material, ids, still, 5);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 5u);
    sonar::render_tick_boundary(1'500'000'001);
    submit_frame(mesh, material, ids, still, 5);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_GAP], 5u);
    CHECK(same(r.xforms[4], still[4]));
    CHECK_EQ(r.view_count, 1u);

    // Two of five turning are two objects turning.
    for (uint32_t i = 0; i < 5; ++i)
        some_turned[i] = i < 2 ? turned[i] : still[i];
    submit_frame(mesh, material, ids, some_turned, 5);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_ROTATION], 2u);
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 3u);
    CHECK_EQ(r.snap_counts[SL_SNAP_AUTO_CUT], 0u);

    // Three of five is most of the view: a cut, and everything it draws snaps as one.
    submit_frame(mesh, material, ids, still, 5);
    some_turned[2] = turned[2];
    submit_frame(mesh, material, ids, some_turned, 5);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_AUTO_CUT], 5u);
    for (uint32_t i = 0; i < 5; ++i)
        CHECK(same(r.xforms[i], some_turned[i]));

    // Below four uses, even all of them jumping is not a cut.
    submit_frame(mesh, material, ids, still, 3);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_ROTATION], 3u);
    CHECK_EQ(r.snap_counts[SL_SNAP_AUTO_CUT], 0u);
}

TEST_CASE("a tick that submits no frame holds the latest one at alpha 1") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t id = SL_ID(41, 0);
    const Mat34 at[3] = {place(0, 0, 0), place(1, 0, 0), place(2, 0, 0)};
    sl_resolved_frame r;
    sonar::render_tick_boundary(0);
    submit_frame(mesh, material, &id, &at[0], 1);
    sonar::render_tick_boundary(33'000'000);
    submit_frame(mesh, material, &id, &at[1], 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.alpha, 0.5f);
    CHECK_NEAR(r.xforms[0].m[0][3], 0.5, 1e-6);

    // The next tick began and submitted nothing (a load): blending would replay the last step every tick.
    sonar::render_tick_boundary(66'000'000);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.alpha, 1.0f);
    CHECK(same(r.xforms[0], at[1]));
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_NONE});

    // Its frame blends again.
    submit_frame(mesh, material, &id, &at[2], 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.alpha, 0.5f);
    CHECK_NEAR(r.xforms[0].m[0][3], 1.5, 1e-6);
}

TEST_CASE("a present shown late blends the pair of the tick its alpha is in, and holds no longer") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t id = SL_ID(43, 0);
    const Mat34 at[5] = {place(0, 0, 0), place(1, 0, 0), place(2, 0, 0), place(3, 0, 0), place(4, 0, 0)};
    sl_resolved_frame r;
    sonar::render_tick_boundary(0);
    submit_frame(mesh, material, &id, &at[0], 1);
    sonar::render_tick_boundary(33'000'000);
    submit_frame(mesh, material, &id, &at[1], 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_NEAR(r.xforms[0].m[0][3], 0.5, 1e-6);
    CHECK_EQ(stats().presents_held, 0u);

    // The next tick has begun and its frame is not in yet. Unnamed, as with the delay off, the present holds.
    sonar::render_tick_boundary(66'000'000);
    REQUIRE_EQ(sl_render_present_resolved(0.1f, &r), SL_OK);
    CHECK_EQ(r.alpha, 1.0f);
    CHECK(same(r.xforms[0], at[1]));
    CHECK_EQ(stats().presents_held, 1u);
    // Shown late, its alpha is in the tick before, whose pair is the latest: blended, not held.
    sonar::render_show_tick(33'000'000);
    REQUIRE_EQ(sl_render_present_resolved(0.85f, &r), SL_OK);
    CHECK_EQ(r.alpha, 0.85f);
    CHECK_NEAR(r.xforms[0].m[0][3], 0.85, 1e-6);
    CHECK_EQ(stats().presents_held, 1u);

    // The frame comes. A present still in the tick before keeps the pair it showed; one in the new tick moves on.
    submit_frame(mesh, material, &id, &at[2], 1);
    sonar::render_show_tick(33'000'000);
    REQUIRE_EQ(sl_render_present_resolved(0.95f, &r), SL_OK);
    CHECK_NEAR(r.xforms[0].m[0][3], 0.95, 1e-6);
    sonar::render_show_tick(66'000'000);
    REQUIRE_EQ(sl_render_present_resolved(0.05f, &r), SL_OK);
    CHECK_NEAR(r.xforms[0].m[0][3], 1.05, 1e-6);
    // The name is for one present: the next, unnamed, is today's.
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_NEAR(r.xforms[0].m[0][3], 1.5, 1e-6);
    CHECK_EQ(stats().presents_held, 1u);

    // Two frames came with no present between: the pair shown last is not the named tick's, so the latest pair shows
    // its older frame, the named tick's.
    sonar::render_tick_boundary(99'000'000);
    submit_frame(mesh, material, &id, &at[3], 1);
    sonar::render_tick_boundary(132'000'000);
    submit_frame(mesh, material, &id, &at[4], 1);
    sonar::render_show_tick(99'000'000);
    REQUIRE_EQ(sl_render_present_resolved(0.9f, &r), SL_OK);
    CHECK_EQ(r.alpha, 0.0f);
    CHECK(same(r.xforms[0], at[3]));

    // A named tick whose frame is not in holds, as unnamed.
    sonar::render_tick_boundary(165'000'000);
    sonar::render_show_tick(165'000'000);
    REQUIRE_EQ(sl_render_present_resolved(0.3f, &r), SL_OK);
    CHECK_EQ(r.alpha, 1.0f);
    CHECK(same(r.xforms[0], at[4]));
    CHECK_EQ(stats().presents_held, 2u);
}

TEST_CASE("a frame begun in one tick and submitted in the next is that tick's, and blends") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t id = SL_ID(42, 0);
    const Mat34 at[2] = {place(0, 0, 0), place(1, 0, 0)};
    sl_resolved_frame r;
    sonar::render_tick_boundary(0);
    submit_frame(mesh, material, &id, &at[0], 1);
    sonar::render_tick_boundary(33'000'000);
    sl_frame* f = sl_frame_begin();
    // The game waits for the retrace with its frame begun, as Animal Crossing's does, and submits it in the next tick.
    sonar::render_tick_boundary(66'000'000);
    record_and_submit(f, mesh, material, &id, &at[1], 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.alpha, 0.5f);
    CHECK_NEAR(r.xforms[0].m[0][3], 0.5, 1e-6);
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_NONE});

    // A tick since its submit with no frame holds it.
    sonar::render_tick_boundary(99'000'000);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.alpha, 1.0f);
    CHECK(same(r.xforms[0], at[1]));
}

TEST_CASE("a frame begun before a load and submitted after it gaps from the frame before") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t ids[3] = {SL_ID(43, 0), SL_ID(43, 1), SL_ID(43, 2)};
    const Mat34 at[3] = {place(0, 0, 0), place(1, 0, 0), place(2, 0, 0)};
    sl_resolved_frame r;
    sonar::render_tick_boundary(1'000'000'000);
    submit_frame(mesh, material, ids, at, 3);
    sl_frame* f = sl_frame_begin();
    sonar::render_tick_boundary(1'100'000'000);
    sonar::render_tick_boundary(1'200'000'000);
    sonar::render_tick_boundary(1'300'000'000);
    record_and_submit(f, mesh, material, ids, at, 3);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_GAP], 3u);
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 0u);
}

TEST_CASE("a joint blends relative to its root, so a fast turn swings it with the body") {
    sl_render_desc desc = Library::hashing();
    desc.snap_distance = 1.5f;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const Mat34 out_one = Mat34::from_translation({1, 0, 0});

    // A body turning about y, an arm one unit out along its x, and a hand one unit further. The last transform is
    // the arm's matrix again, set in world space.
    Mat34 recorded[4];
    auto frame = [&](float turn, uint64_t body_id) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = perspective_view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        recorded[0] = place(0, 0, 0, turn);
        recorded[1] = recorded[0] * out_one;
        recorded[2] = recorded[1] * out_one;
        recorded[3] = recorded[1];
        sl_xform x[4];
        x[0] = sl_xform_set(f, body_id, &recorded[0], 0);
        x[1] = sl_xform_set_joint(f, SL_ID(1, 1), &recorded[1], x[0], 0);
        x[2] = sl_xform_set_joint(f, SL_ID(1, 2), &recorded[2], x[1], 0); // a joint's joint: relative to the body
        x[3] = sl_xform_set(f, SL_ID(1, 3), &recorded[3], 0);
        const sl_draw_desc d = draw_desc(mesh, material, x, 4);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    auto reach = [](const sl_mat34& m) { return std::hypot(m.m[0][3], m.m[1][3], m.m[2][3]); };
    sl_resolved_frame r;

    // An 80 degree turn: the joints keep their reach halfway; the world-space arm cuts the corner. The hand moves
    // 2.6 units in the world, past the snap distance, but not at all relative to the body.
    frame(0, SL_ID(1, 0));
    const Mat34 first[4] = {recorded[0], recorded[1], recorded[2], recorded[3]};
    frame(80 * pi / 180, SL_ID(1, 0));
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 4u);
    CHECK_NEAR(reach(r.xforms[1]), 1.0, 1e-5);
    CHECK_NEAR(reach(r.xforms[2]), 2.0, 1e-5);
    CHECK_NEAR(reach(r.xforms[3]), std::cos(40 * pi / 180), 1e-5);
    CHECK_NEAR(r.xforms[1].m[0][3], std::cos(40 * pi / 180), 1e-5); // where the turning body points
    CHECK_NEAR(r.xforms[1].m[2][3], -std::sin(40 * pi / 180), 1e-5);
    // The ends are the recorded matrices, bit for bit.
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    for (uint32_t i = 0; i < 4; ++i)
        CHECK(same(r.xforms[i], recorded[i]));
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    for (uint32_t i = 0; i < 4; ++i)
        CHECK(same(r.xforms[i], first[i]));

    // A 100 degree turn snaps the body and the world-space arm. The joints did not move relative to the body, so
    // they blend, and land where the snapped body puts them.
    frame(180 * pi / 180, SL_ID(1, 0));
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_ROTATION});
    CHECK_EQ(r.snaps[1], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.snaps[2], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.snaps[3], uint8_t{SL_SNAP_ROTATION});
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j)
            CHECK_NEAR(r.xforms[2].m[i][j], recorded[2].m[i][j], 1e-5);

    // A root with another identity: the joints blend in world space, as the copy does, and the hand's world move
    // snaps it.
    frame(260 * pi / 180, SL_ID(2, 0));
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snaps[0], uint8_t{SL_SNAP_UNMATCHED});
    CHECK_EQ(r.snaps[1], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.snaps[2], uint8_t{SL_SNAP_DISTANCE});
    CHECK(same(r.xforms[1], r.xforms[3]));

    // A root must be an earlier transform of the frame; none is sl_xform_set.
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const Mat34 m = place(1, 2, 3);
    const uint64_t problems = stats().problems;
    CHECK_EQ(sl_xform_set_joint(f, 0, &m, sl_xform{1}, 0).id, 0u);
    CHECK_EQ(stats().problems, problems + 1);
    const sl_xform root = sl_xform_set_joint(f, 0, &m, sl_xform{0}, 0);
    CHECK(root.id != 0);
    CHECK_EQ(sl_xform_set_joint(f, 0, &m, sl_xform{root.id + 1}, 0).id, 0u); // the frame's second, not set yet
    CHECK_EQ(sl_xform_set_joint(f, 0, nullptr, root, 0).id, 0u);
    const sl_xform joint = sl_xform_set_joint(f, 0, &m, root, 0);
    CHECK(joint.id != 0);
    CHECK(joint.id != root.id);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
}

TEST_CASE("a looping motion's wrap holds the pose it restarts to, and a loop that closes blends on") {
    CHECK_EQ(sl_xform_set_phase(nullptr, sl_xform{1}, 0.0f, 31.0f), SL_ERROR_NOT_INITIALIZED);
    // A frame's hash covers its phases, and only when it has some.
    const auto hashed = [](float phase, float period) {
        Library lib;
        REQUIRE_EQ(lib.started(), SL_OK);
        const sl_mesh mesh = make_mesh();
        const sl_material material = make_material();
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 at = place(1, 2, 3);
        const sl_xform x = sl_xform_set(f, 0, &at, 0);
        if (period > 0.0f)
            CHECK_EQ(sl_xform_set_phase(f, x, phase, period), SL_OK);
        const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        return sl_render_frame_hash();
    };
    const uint64_t without = hashed(0.0f, 0.0f);
    CHECK(hashed(4.0f, 31.0f) != without);
    CHECK(hashed(4.0f, 31.0f) != hashed(8.0f, 31.0f));
    CHECK(hashed(4.0f, 31.0f) != hashed(4.0f, 30.0f));

    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();

    // A gate's motion of 31 frames, posed 4 frames a tick, back to 0 past 30 (a Forest warp's run_task): a root that
    // moves along x; a beam joint that rises along the motion and starts again at the bottom, with its phase; a ring
    // joint that turns a whole turn a loop, so the loop closes, with its phase; the beam again as a transform in world
    // space, with a normal matrix and its phase counted on past the loop's end, as a game may count it; and the beam
    // joint without a phase.
    constexpr float period = 31.0f;
    const auto beam = [](float frame) { return -10.0f + 0.258f * frame; };
    const auto ring = [](float frame) { return 2.0f * pi * frame / 31.0f; };
    Mat34 recorded[5];
    sl_mat34 normal;
    auto frame = [&](uint32_t tick, float at) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        recorded[0] = place(0.1f * static_cast<float>(tick), 0, 0);
        recorded[1] = recorded[0] * place(0, beam(at), 0);
        recorded[2] = recorded[0] * place(0, 0, 0, ring(at));
        recorded[3] = place(5, beam(at), 0);
        recorded[4] = recorded[1];
        normal = place(0, 0, 0, 0.01f * at);
        sl_xform x[5];
        x[0] = sl_xform_set(f, SL_ID(1, 0), &recorded[0], 0);
        x[1] = sl_xform_set_joint(f, SL_ID(1, 1), &recorded[1], x[0], 0);
        x[2] = sl_xform_set_joint(f, SL_ID(1, 2), &recorded[2], x[0], 0);
        x[3] = sl_xform_set(f, SL_ID(1, 3), &recorded[3], 0);
        x[4] = sl_xform_set_joint(f, SL_ID(1, 4), &recorded[4], x[0], 0);
        for (uint32_t i = 0; i < 3; ++i)
            CHECK_EQ(sl_xform_set_phase(f, x[i], at, period), SL_OK);
        CHECK_EQ(sl_xform_set_phase(f, x[3], at + (tick >= 4 ? period : 0.0f), period), SL_OK);
        CHECK_EQ(sl_xform_set_normal(f, x[3], &normal), SL_OK);
        const sl_draw_desc d = draw_desc(mesh, material, x, 5);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    const auto near = [](const sl_mat34& a, const sl_mat34& b) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 4; ++j)
                if (std::fabs(a.m[i][j] - b.m[i][j]) > 1e-4f)
                    return false;
        return true;
    };
    sl_resolved_frame r;

    // Ticks at frames 16, 20, 24 and 28, each pair presented: between the ticks the beam lies on its motion forward.
    const float frames[] = {16, 20, 24, 28};
    for (uint32_t tick = 0; tick < 4; ++tick) {
        frame(tick, frames[tick]);
        REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    }
    CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 5u);
    CHECK(near(r.xforms[1], place(0.25f, beam(26), 0)));
    CHECK(near(r.xforms[3], place(5, beam(26), 0)));
    const Mat34 last[5] = {recorded[0], recorded[1], recorded[2], recorded[3], recorded[4]};

    // The wrap, 28 to 0, the beam back at the bottom: between the ticks the beam and the transform in world space show
    // the bottom the console showed at the tick, the beam under its moving root, never a pose between the top and the
    // bottom; the ring turns on forward across the wrap, to its whole turn; the beam without a phase blends back as
    // before. Nothing snaps.
    frame(4, 0);
    for (const float t : {0.25f, 0.5f, 0.75f}) {
        REQUIRE_EQ(sl_render_present_resolved(t, &r), SL_OK);
        CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 5u);
        const float root = 0.3f + 0.1f * t;
        CHECK(near(r.xforms[0], place(root, 0, 0)));
        CHECK(near(r.xforms[1], place(root, beam(0), 0)));
        CHECK(near(r.xforms[2], place(root, 0, 0, ring(28.0f + 3.0f * t))));
        CHECK(near(r.xforms[3], recorded[3]));
        CHECK(near(r.xforms[4], place(root, beam(28) + (beam(0) - beam(28)) * t, 0)));
        REQUIRE(r.normal_xforms);
        CHECK(same(r.normal_xforms[3], normal));
    }
    // The ends are the recorded matrices, bit for bit.
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    for (uint32_t i = 0; i < 5; ++i)
        CHECK(same(r.xforms[i], recorded[i]));
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    for (uint32_t i = 0; i < 5; ++i)
        CHECK(same(r.xforms[i], last[i]));

    // The next pair, 0 to 4, does not wrap: the beam rises along its motion again.
    frame(5, 4);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK(near(r.xforms[1], place(0.45f, beam(2), 0)));
    CHECK(near(r.xforms[3], place(5, beam(2), 0)));

    // A door's motion, open and at rest at its last frame, then closing by 1.8 frames a tick (TObjDoor's run_task):
    // its phase runs back by a step, not over half the loop, so it has not wrapped and blends as any transform.
    const auto door = [&](float at) {
        sl_frame* df = sl_frame_begin();
        REQUIRE(df);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(df, &vd);
        const Mat34 m = place(0, 0, 0.5f * at);
        const sl_xform x = sl_xform_set(df, SL_ID(1, 5), &m, 0);
        CHECK_EQ(sl_xform_set_phase(df, x, at, period), SL_OK);
        const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        CHECK_EQ(sl_frame_draw(df, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(df), SL_OK);
        REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    };
    door(30.0f);
    door(30.0f);
    door(28.2f);
    CHECK(near(r.xforms[0], place(0, 0, 0.5f * 29.1f)));
    door(26.4f);
    CHECK(near(r.xforms[0], place(0, 0, 0.5f * 27.3f)));

    // A phase is set once per transform, finite, in a loop of a finite length above 0, of a transform of the frame
    // being recorded; each refusal counts as a problem.
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const Mat34 m = place(1, 2, 3);
    const sl_xform x = sl_xform_set(f, 0, &m, 0);
    const uint64_t problems = stats().problems;
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    CHECK_EQ(sl_xform_set_phase(nullptr, x, 0.0f, period), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_phase(f, sl_xform{0}, 0.0f, period), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_phase(f, sl_xform{x.id + 1}, 0.0f, period), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_phase(f, x, nan, period), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_phase(f, x, inf, period), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_phase(f, x, 0.0f, 0.0f), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_phase(f, x, 0.0f, -1.0f), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_phase(f, x, 0.0f, inf), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_xform_set_phase(f, x, 0.0f, nan), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, problems + 9);
    CHECK_EQ(sl_xform_set_phase(f, x, -2.5f, period), SL_OK);
    CHECK_EQ(sl_xform_set_phase(f, x, 3.0f, period), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, problems + 10);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
}

TEST_CASE("with smooth motion, a looping motion's restart goes on to its loop's end and comes in from its start") {
    CHECK_EQ(sl_render_set_smooth_motion(1), SL_ERROR_NOT_INITIALIZED);
    const auto near = [](const sl_mat34& a, const sl_mat34& b, float within) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 4; ++j)
                if (!(std::fabs(a.m[i][j] - b.m[i][j]) <= within))
                    return false;
        return true;
    };
    // A loop of period frames posed at places, one a tick, the last back past its start: a root that moves along x, a
    // beam joint whose height is motion(frame), and a transform in world space at that height that turns by spin a
    // frame (less than a quarter turn back at the wrap, which would snap it for turning), with a normal matrix and its
    // phase counted on past the loop's end. Each pair is presented at 0.5; the wrap's at the quarters, then at 1 and 0.
    // shown(t) gives the frame expected at t, or the beam's height at t when within is above 0, the most it may be off
    // by. A wrap that restarts keeps the current normal matrices; one that blends on blends them.
    struct Loop {
        float period;
        std::vector<float> places;
        float (*motion)(float);
        float spin;
        bool restarts;
    };
    const auto run = [&](const Loop& loop, bool smooth, auto shown, float within) {
        Library lib;
        REQUIRE_EQ(lib.started(), SL_OK);
        REQUIRE_EQ(sl_render_set_smooth_motion(smooth ? 1 : 0), SL_OK);
        const sl_mesh mesh = make_mesh();
        const sl_material material = make_material();
        Mat34 recorded[3], last[3];
        sl_mat34 normal;
        const auto frame = [&](uint32_t tick, float at) {
            sl_frame* f = sl_frame_begin();
            REQUIRE(f);
            const sl_view_desc vd = view_desc();
            const sl_view view = sl_frame_view(f, &vd);
            recorded[0] = place(0.1f * static_cast<float>(tick), 0, 0);
            recorded[1] = recorded[0] * place(0, loop.motion(at), 0);
            recorded[2] = place(5, loop.motion(at), 0, loop.spin * at);
            normal = place(0, 0, 0, 0.01f * at);
            sl_xform x[3];
            x[0] = sl_xform_set(f, SL_ID(1, 0), &recorded[0], 0);
            x[1] = sl_xform_set_joint(f, SL_ID(1, 1), &recorded[1], x[0], 0);
            x[2] = sl_xform_set(f, SL_ID(1, 2), &recorded[2], 0);
            for (uint32_t i = 0; i < 2; ++i)
                CHECK_EQ(sl_xform_set_phase(f, x[i], at, loop.period), SL_OK);
            const float counted = tick + 1 == loop.places.size() ? at + loop.period : at;
            CHECK_EQ(sl_xform_set_phase(f, x[2], counted, loop.period), SL_OK);
            CHECK_EQ(sl_xform_set_normal(f, x[2], &normal), SL_OK);
            const sl_draw_desc d = draw_desc(mesh, material, x, 3);
            CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
            CHECK_EQ(sl_frame_submit(f), SL_OK);
        };
        sl_resolved_frame r;
        const auto ticks = static_cast<uint32_t>(loop.places.size());
        for (uint32_t tick = 0; tick + 1 < ticks; ++tick) {
            frame(tick, loop.places[tick]);
            REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
            std::copy(recorded, recorded + 3, last);
        }
        frame(ticks - 1, loop.places.back());
        for (const float t : {0.25f, 0.5f, 0.75f}) {
            REQUIRE_EQ(sl_render_present_resolved(t, &r), SL_OK);
            CHECK_EQ(r.snap_counts[SL_SNAP_NONE], 3u);
            const float root = 0.1f * static_cast<float>(ticks - 2) + 0.1f * t;
            CHECK(near(r.xforms[0], place(root, 0, 0), 1e-4f));
            const float height = within > 0.0f ? shown(t) : loop.motion(shown(t));
            const float slack = std::max(within, 1e-4f);
            CHECK(near(r.xforms[1], place(root, height, 0), slack));
            if (within == 0.0f)
                CHECK(near(r.xforms[2], place(5, height, 0, loop.spin * shown(t)), 1e-4f));
            REQUIRE(r.normal_xforms);
            if (loop.restarts)
                CHECK(same(r.normal_xforms[2], normal));
        }
        // The ends are the recorded matrices, bit for bit.
        REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
        for (uint32_t i = 0; i < 3; ++i)
            CHECK(same(r.xforms[i], recorded[i]));
        REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
        for (uint32_t i = 0; i < 3; ++i)
            CHECK(same(r.xforms[i], last[i]));
    };
    const auto rising = [](float frame) { return -10.0f + 0.258f * frame; };
    // A Forest warp's gate (period 31, 4 frames a tick, 28 back to 0): on to the loop's last key, 30, at 0.5, held
    // there, then the start at the tick. Off, the start for the whole pair.
    const Loop forest{31.0f, {16, 20, 24, 28, 0}, rising, 0.02f, true};
    run(forest, true, [](float t) { return t <= 0.5f ? 28.0f + 4.0f * t : 30.0f; }, 0.0f);
    run(forest, false, [](float) { return 0.0f; }, 0.0f);
    // Pioneer 2's transporter (period 30, 27 to 2: the game wraps it by 29): on to 29 at 0.5, then in from 2 less a
    // step, 1 at 0.75.
    const Loop city{30.0f, {15, 19, 23, 27, 2}, rising, 0.02f, true};
    run(city, true, [](float t) { return t <= 0.5f ? 27.0f + 4.0f * t : -2.0f + 4.0f * t; }, 0.0f);
    run(city, false, [](float) { return 2.0f; }, 0.0f);
    // A loop that wraps exactly, 28 to 0 in 32: on to 31 at 0.75, held a quarter, the start at the tick.
    const Loop exact{32.0f, {20, 24, 28, 0}, rising, 0.02f, true};
    run(exact, true, [](float t) { return t <= 0.75f ? 28.0f + 4.0f * t : 31.0f; }, 0.0f);
    // A motion that speeds up, or slows down to its loop's end, goes on at the step before: off its own course by less
    // than one step, where the hold is off by the loop's whole height.
    const auto faster = [](float frame) { return 0.01f * frame * frame; };
    const auto slower = [](float frame) { return 10.0f - 0.01f * (31.0f - frame) * (31.0f - frame); };
    const auto at = [](float (*motion)(float)) {
        return [motion](float t) { return motion(t <= 0.5f ? 28.0f + 4.0f * t : 30.0f); };
    };
    run({31.0f, {16, 20, 24, 28, 0}, faster, 0.0f, true}, true, at(faster), faster(28) - faster(24));
    run({31.0f, {16, 20, 24, 28, 0}, slower, 0.0f, true}, true, at(slower), slower(28) - slower(24));
    // A loop that closes but turns at its wrap, as an idle loop's joints may. One that steps back by less than one and
    // a half times the step before blends on as with smooth motion off. One that steps back further, slow before the
    // turn and fast after it, is taken for a restart and held, off; on, it goes on and comes in without leaving its two
    // poses' span by more than the step before.
    const auto wave = [](float frame) { return 10.0f * std::cos(2.0f * pi * frame / 30.0f); };
    const Loop waving{30.0f, {17, 21, 25, 29, 3}, wave, 0.0f, false};
    run(waving, true, [wave](float t) { return wave(29) + (wave(3) - wave(29)) * t; }, 1e-4f);
    const auto turn = [](float frame) { return frame < 5.0f ? 10.0f - 2.0f * frame : 0.4f * (frame - 5.0f); };
    const Loop turning{30.0f, {17, 21, 25, 29, 3}, turn, 0.0f, true};
    run(turning, false, [](float) { return 3.0f; }, 0.0f);
    const float band = 0.5f * (turn(29) - turn(3)) + (turn(29) - turn(25));
    run(turning, true, [turn](float) { return 0.5f * (turn(29) + turn(3)); }, band);

    // Not with a renderer stopped; a window followed refuses it (window_test).
    CHECK_EQ(sl_render_set_smooth_motion(0), SL_ERROR_NOT_INITIALIZED);
}

TEST_CASE("cameras blend by their eye, and views without ids match by place") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_camera cams[2];
    Mat34 eyes[2] = {place(0, 0, 10), place(4, 0, 10, pi / 4)};
    for (int i = 0; i < 2; ++i) {
        Mat34 view;
        REQUIRE(sonar::inverse_affine(eyes[i], view));
        cams[i].view = view;
        cams[i].projection = Mat44{};
        cams[i].projection.m[0][0] = i ? 2.0f : 1.0f;
    }
    for (int i = 0; i < 2; ++i) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        sl_view_desc vd = view_desc();
        vd.camera = cams[i];
        (void)sl_frame_view(f, &vd);
        vd.id = 77; // by id, in another place
        (void)sl_frame_view(f, &vd);
        if (i == 1) {
            vd.id = 0;
            (void)sl_frame_view(f, &vd); // new: no view in this place before
        }
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    }
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.view_count, 3u);
    for (uint32_t v = 0; v < 3; ++v)
        CHECK(same(r.views[v].camera, cams[1]));
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    CHECK(same(r.views[0].camera, cams[0]));
    CHECK(same(r.views[1].camera, cams[0]));
    CHECK(same(r.views[2].camera, cams[1]));
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t v = 0; v < 2; ++v) {
        Mat34 eye;
        REQUIRE(sonar::inverse_affine(Mat34(r.views[v].camera.view), eye));
        CHECK_NEAR(eye.m[0][3], 2.0, 1e-5);
        CHECK_NEAR(eye.m[2][3], 10.0, 1e-5);
        CHECK_NEAR(eye.m[0][0], std::cos(pi / 8), 1e-5);
        CHECK_NEAR(r.views[v].camera.projection.m[0][0], 1.5, 1e-6);
    }

    // A scene load cuts every camera along with everything else.
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    sl_view_desc vd = view_desc();
    vd.camera = cams[0];
    (void)sl_frame_view(f, &vd);
    vd.id = 77;
    (void)sl_frame_view(f, &vd);
    sl_frame_snap_all(f);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    REQUIRE_EQ(r.view_count, 2u);
    CHECK(same(r.views[0].camera, cams[0]));
    CHECK(same(r.views[1].camera, cams[0]));
}

TEST_CASE("views with no id pair by place only when alike") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    // The scene's view in perspective, or the game's 2D, orthographic, its camera's eye at x.
    auto view = [](bool flat, float x) {
        sl_view_desc vd = flat ? view_desc() : perspective_view_desc();
        vd.flags = flat ? SL_VIEW_2D : 0u;
        vd.camera.view = place(x, 0, 0);
        return vd;
    };
    auto record = [](std::initializer_list<sl_view_desc> views) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        for (const sl_view_desc& vd : views)
            (void)sl_frame_view(f, &vd);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    sl_resolved_frame r;
    record({view(false, 0), view(true, 10), view(true, 20)});
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    // A 2D view put before the scene's: at the first two places the views are not alike, and are not paired.
    record({view(true, 30), view(false, 40), view(true, 50)});
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    REQUIRE_EQ(r.view_count, 3u);
    CHECK(same(r.views[0].camera, view(true, 30).camera));
    CHECK(same(r.views[1].camera, view(false, 40).camera));
    CHECK(same(r.views[2].camera, view(true, 20).camera));
    CHECK(same(r.previous_cameras[0], view(true, 30).camera));
    CHECK(same(r.previous_cameras[1], view(false, 40).camera));
    CHECK(same(r.previous_cameras[2], view(true, 20).camera));
    CHECK_EQ(r.view_history[0], 0u);
    CHECK_EQ(r.view_history[1], 0u);
    CHECK_EQ(r.view_history[2], 1u);
    // Alike at each place, they pair and blend as before.
    record({view(true, 60), view(false, 70), view(true, 80)});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t v = 0; v < 3; ++v) {
        CHECK_NEAR(r.views[v].camera.view.m[0][3], 45.0 + 10.0 * v, 1e-4);
        CHECK_EQ(r.view_history[v], 1u);
    }
    // A view of another target, or orthographic where it was in perspective, is not alike either.
    sl_view_desc other = view(true, 90);
    other.target = SL_TARGET_LAYER;
    sl_view_desc flat_scene = view(false, 100);
    flat_scene.camera.projection = Mat44{};
    record({other, flat_scene, view(true, 110)});
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    CHECK(same(r.views[0].camera, other.camera));
    CHECK(same(r.views[1].camera, flat_scene.camera));
    CHECK(same(r.views[2].camera, view(true, 80).camera));
}

// The reference blend of two cameras, decomposing both at each call: the eyes by interpolate(), the projection
// element by element.
sl_camera camera_between(const sl_camera& a, const sl_camera& b, float t) {
    sl_camera r = b;
    Mat34 eye_a, eye_b, view;
    if (sonar::inverse_affine(Mat34(a.view), eye_a) && sonar::inverse_affine(Mat34(b.view), eye_b) &&
        sonar::inverse_affine(sonar::interpolate(eye_a, eye_b, t), view))
        r.view = view;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            r.projection.m[i][j] = sonar::lerp(a.projection.m[i][j], b.projection.m[i][j], t);
    return r;
}

TEST_CASE("a present's cameras blend from their pair, byte for byte as each present decomposing them") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_camera cams[4];
    const Mat34 eyes[3] = {place(0, 0, 10), place(4, 1, 10, pi / 4), place(-3, 2, 7, 2.5f)};
    for (int i = 0; i < 3; ++i) {
        Mat34 view;
        REQUIRE(sonar::inverse_affine(eyes[i], view));
        cams[i] = perspective_view_desc().camera;
        cams[i].view = view;
        cams[i].projection.m[0][0] = 1.0f + 0.375f * static_cast<float>(i);
        cams[i].projection.m[1][1] = 1.25f - 0.125f * static_cast<float>(i);
    }
    cams[3] = cams[2];
    cams[3].view = sl_mat34{}; // cannot be inverted
    const auto submit = [](const sl_camera& camera) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        sl_view_desc vd = view_desc(9);
        vd.camera = camera;
        (void)sl_frame_view(f, &vd);
        vd.id = 0; // and one matched by place
        (void)sl_frame_view(f, &vd);
        REQUIRE_EQ(sl_frame_submit(f), SL_OK);
    };
    sl_resolved_frame r;
    const auto check = [&](float alpha, const sl_camera& a, const sl_camera& b) {
        REQUIRE_EQ(sl_render_present_resolved(alpha, &r), SL_OK);
        REQUIRE_EQ(r.view_count, 2u);
        const sl_camera expected = alpha <= 0.0f ? a : alpha >= 1.0f ? b : camera_between(a, b, alpha);
        for (uint32_t v = 0; v < 2; ++v)
            CHECK(same(r.views[v].camera, expected));
    };
    submit(cams[0]);
    submit(cams[1]);
    // A present at 1 first makes no pair; the first between 0 and 1 makes it, and the later ones blend from it.
    check(1.0f, cams[0], cams[1]);
    for (const float t : {0.5f, 0.125f, 0.875f, 0.001f, 0.0f, 0.999f, 1.0f, 0.5f})
        check(t, cams[0], cams[1]);
    // Each pair makes its own.
    submit(cams[2]);
    for (const float t : {0.25f, 0.75f, 0.0f, 0.5f})
        check(t, cams[1], cams[2]);
    // A view matrix that cannot be inverted keeps the current camera's view, the projection still blending.
    submit(cams[3]);
    for (const float t : {0.5f, 0.25f}) {
        check(t, cams[2], cams[3]);
        CHECK(std::memcmp(&r.views[0].camera.view, &cams[3].view, sizeof cams[3].view) == 0);
    }
    submit(cams[2]);
    check(0.5f, cams[3], cams[2]);
}

TEST_CASE("a draw's color and combiner parameters blend through its first transform") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh(), other_mesh = make_mesh();
    const sl_material material = make_material();
    const sl_combiner_desc c = combiner_desc();
    sl_material_desc md{};
    md.combiner = &c;
    const sl_material combiner = sl_material_create(&md);
    REQUIRE(combiner.id != 0);
    const sl_vec4 red = {1.0f, 0.0f, 0.0f, 1.0f}, blue = {0.0f, 0.0f, 1.0f, 1.0f};

    sl_combiner_params from{}, to{};
    from.konst[0][0] = -100;
    to.konst[0][0] = 100;
    from.registers[1][2] = 200;
    from.registers[0][0] = 0x7ff; // -1 in 11 bits, halfway to 1 is 0
    to.registers[0][0] = 1;
    from.fog_a = 1.0f;
    to.fog_a = 3.0f;
    from.fog_b_magnitude = 100;
    to.fog_b_magnitude = 300;
    from.fog_b_shift = to.fog_b_shift = 3;
    from.fog_c = 1.0f;
    to.fog_c = 2.0f;
    from.fog_color[0] = 0;
    to.fog_color[0] = 200;
    from.ind_matrix[0][0][0] = -512;
    to.ind_matrix[0][0][0] = 512;
    from.ind_scale_exp[0] = to.ind_scale_exp[0] = 2;
    from.ind_matrix[1][0][0] = 10; // another scale: no blend
    to.ind_matrix[1][0][0] = 20;
    from.ind_scale_exp[1] = 1;
    to.ind_scale_exp[1] = 2;
    from.texcoord_size[0][0] = 64;
    to.texcoord_size[0][0] = 128;

    // Per frame: on a, a plain draw and a combiner draw; on b, one that stays the same; on c, one whose transform
    // snaps; on e, one whose mesh changes; and one with no transform.
    const uint64_t a = SL_ID(1, 0), b = SL_ID(2, 0), cid = SL_ID(3, 0), e = SL_ID(4, 0);
    const auto record = [&](const sl_vec4& color, const sl_combiner_params& params, bool second) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 world = place(0, 0, 0);
        const sl_xform xa = sl_xform_set(f, a, &world, 0), xb = sl_xform_set(f, b, &world, 0);
        const sl_xform xc = sl_xform_set(f, cid, &world, 0), xe = sl_xform_set(f, e, &world, 0);
        if (second)
            CHECK_EQ(sl_xform_snap(f, cid), SL_OK);
        sl_draw_desc d = draw_desc(mesh, material, &xa, 1);
        d.color = color;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        d.material = combiner;
        d.combiner_params = &params;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        d = draw_desc(mesh, material, &xb, 1);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        d = draw_desc(mesh, material, &xc, 1);
        d.color = color;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        d = draw_desc(second ? other_mesh : mesh, material, &xe, 1);
        d.color = color;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        d = draw_desc(mesh, material, nullptr, 0);
        d.color = color;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    const auto color_is = [](const sl_vec4& got, const sl_vec4& want) {
        return std::memcmp(&got, &want, sizeof got) == 0;
    };
    record(red, from, false);
    record(blue, to, true);
    sl_resolved_frame r;

    // Alpha 1 is the current frame's draws, as recorded.
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 6u);
    CHECK(r.draw_blends == nullptr);
    CHECK(color_is(r.draws[0].desc.color, blue));
    CHECK_EQ(r.draws[1].desc.combiner_params->konst[0][0], 100);

    // Halfway: only a's draws blend.
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE(r.draw_blends != nullptr);
    const uint8_t blends[6] = {1, 1, 0, 0, 0, 0};
    for (uint32_t i = 0; i < 6; ++i)
        CHECK_EQ(r.draw_blends[i], blends[i]);
    CHECK(color_is(r.draws[0].desc.color, {0.5f, 0.0f, 0.5f, 1.0f}));
    const sl_combiner_params& mid = *r.draws[1].desc.combiner_params;
    CHECK_EQ(mid.konst[0][0], 0);
    CHECK_EQ(mid.registers[1][2], 100);
    CHECK_EQ(mid.registers[0][0], 0);
    CHECK_EQ(mid.fog_a, 2.0f);
    CHECK_EQ(mid.fog_c, 1.5f);
    CHECK_EQ(mid.fog_b_magnitude, 200u);
    CHECK_EQ(mid.fog_color[0], 100);
    CHECK_EQ(mid.ind_matrix[0][0][0], 0);
    CHECK_EQ(mid.ind_matrix[1][0][0], 20);
    CHECK_EQ(mid.ind_scale_exp[1], 2);
    CHECK_EQ(mid.texcoord_size[0][0], 128);
    for (uint32_t i = 3; i < 6; ++i)
        CHECK(color_is(r.draws[i].desc.color, blue));

    // Alpha 0 is the previous frame's values, bit for bit.
    REQUIRE_EQ(sl_render_present_resolved(0.0f, &r), SL_OK);
    REQUIRE(r.draw_blends != nullptr);
    CHECK(color_is(r.draws[0].desc.color, red));
    CHECK_EQ(std::memcmp(r.draws[1].desc.combiner_params, &from, sizeof from), 0);

    // The same values again: nothing blends.
    record(blue, to, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK(r.draw_blends == nullptr);
    CHECK(color_is(r.draws[0].desc.color, blue));
}

TEST_CASE("each present has what the last one showed, and whether it is the same object's history") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const uint64_t a = SL_ID(1, 0), b = SL_ID(2, 0), c = SL_ID(3, 0), d = SL_ID(4, 0);
    const uint64_t first_ids[5] = {a, b, d, d, 0};
    const Mat34 first[5] = {place(0, 0, 0), place(10, 0, 0), place(1, 0, 0), place(2, 0, 0), place(5, 5, 5)};
    submit_frame(mesh, material, first_ids, first, 5);

    // The first present has no history: previous is current, so nothing moves.
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t i = 0; i < 5; ++i) {
        CHECK_EQ(r.xform_history[i], 0u);
        CHECK(same(r.previous_xforms[i], r.xforms[i]));
    }
    // Again on the same pair: what has an id once continues; repeated ids and transforms without one never do.
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.xform_history[0], 1u);
    CHECK_EQ(r.xform_history[1], 1u);
    for (uint32_t i = 2; i < 5; ++i)
        CHECK_EQ(r.xform_history[i], 0u);
    for (uint32_t i = 0; i < 5; ++i)
        CHECK(same(r.previous_xforms[i], first[i]));

    // a moves on, b turns half around and snaps, c is new.
    const uint64_t second_ids[4] = {a, b, c, 0};
    const Mat34 second[4] = {place(2, 0, 0), place(10, 0, 0, pi), place(3, 0, 0), place(6, 6, 6)};
    submit_frame(mesh, material, second_ids, second, 4);
    REQUIRE_EQ(sl_render_present_resolved(0.25f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, 4u);
    CHECK_EQ(r.snaps[1], uint8_t{SL_SNAP_ROTATION});
    CHECK_NEAR(r.xforms[0].m[0][3], 0.5, 1e-6);
    CHECK_EQ(r.xform_history[0], 1u);
    CHECK(same(r.previous_xforms[0], first[0]));
    for (uint32_t i = 1; i < 4; ++i) {
        CHECK_EQ(r.xform_history[i], 0u);
        CHECK(same(r.previous_xforms[i], second[i]));
    }
    // Within the pair, the snapped and the new continue from what the last present showed.
    REQUIRE_EQ(sl_render_present_resolved(0.75f, &r), SL_OK);
    CHECK_NEAR(r.previous_xforms[0].m[0][3], 0.5, 1e-6);
    CHECK_NEAR(r.xforms[0].m[0][3], 1.5, 1e-6);
    CHECK_EQ(r.xform_history[1], 1u);
    CHECK_EQ(r.xform_history[2], 1u);
    CHECK_EQ(r.xform_history[3], 0u);
    CHECK(same(r.previous_xforms[1], second[1]));

    // Across the next pair, from the last present's blend.
    const Mat34 third[3] = {place(4, 0, 0), place(10, 0, 0, pi), place(3, 0, 0)};
    submit_frame(mesh, material, second_ids, third, 3);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_NEAR(r.previous_xforms[0].m[0][3], 1.5, 1e-6);
    CHECK_NEAR(r.xforms[0].m[0][3], 3.0, 1e-6);
    for (uint32_t i = 0; i < 3; ++i)
        CHECK_EQ(r.xform_history[i], 1u);
}

TEST_CASE("each present has every view's last shown camera, matched as views match") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    sl_camera cams[3];
    for (int i = 0; i < 3; ++i) {
        Mat34 view;
        REQUIRE(sonar::inverse_affine(place(float(i) * 2, 0, 10), view));
        cams[i].view = view;
        cams[i].projection = Mat44{};
    }
    // Views: one matched by place, one by id that moves to another place, and one by id that cuts.
    auto submit = [&](int i, bool cut) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        sl_view_desc vd = view_desc();
        vd.camera = cams[i];
        (void)sl_frame_view(f, &vd);
        vd.id = 9;
        const sl_view nine = sl_frame_view(f, &vd);
        if (cut)
            CHECK_EQ(sl_view_snap(f, nine), SL_OK);
        if (i != 0) {
            vd.id = 0;
            (void)sl_frame_view(f, &vd);
        }
        vd.id = 77;
        (void)sl_frame_view(f, &vd);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    submit(0, false);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.view_count, 3u);
    for (uint32_t v = 0; v < 3; ++v)
        CHECK_EQ(r.view_history[v], 0u);
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    for (uint32_t v = 0; v < 3; ++v) {
        CHECK_EQ(r.view_history[v], 1u);
        CHECK(same(r.previous_cameras[v], cams[0]));
    }

    // Views 0 (by place) and 77 (now at 3) continue, 9 cuts, and the new one at 2 has no view there before.
    submit(1, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.view_count, 4u);
    CHECK_EQ(r.view_history[0], 1u);
    CHECK_EQ(r.view_history[1], 0u);
    CHECK_EQ(r.view_history[2], 0u);
    CHECK_EQ(r.view_history[3], 1u);
    CHECK(same(r.previous_cameras[0], cams[0]));
    CHECK(same(r.previous_cameras[1], cams[1]));
    CHECK(same(r.previous_cameras[2], cams[1]));
    CHECK(same(r.previous_cameras[3], cams[0]));
    Mat34 eye;
    REQUIRE(sonar::inverse_affine(Mat34(r.views[0].camera.view), eye));
    CHECK_NEAR(eye.m[0][3], 1.0, 1e-5);
}

const sl_vertex_attribute quad_attributes[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0}};
const float quad_vertices[12] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
const uint16_t quad_indices[6] = {0, 1, 2, 0, 2, 3};

// A frame mesh: a quad of four positions and six indices, 64 bytes in the frame.
sl_mesh_desc quad_desc() {
    sl_mesh_desc desc{};
    desc.vertex_count = 4;
    desc.vertex_stride = 12;
    desc.attributes = quad_attributes;
    desc.attribute_count = 1;
    desc.index_count = 6;
    desc.index_format = SL_INDEX_U16;
    desc.vertices = quad_vertices;
    desc.indices = quad_indices;
    return desc;
}

// Unindexed lines through the quad's first `count` corners: 12 bytes each, rounded up to 16 in the frame.
sl_mesh_desc lines_desc(uint32_t count) {
    sl_mesh_desc desc = quad_desc();
    desc.vertex_count = count;
    desc.index_count = 0;
    desc.index_format = SL_INDEX_NONE;
    desc.indices = nullptr;
    desc.primitive = SL_PRIMITIVE_LINES;
    return desc;
}

TEST_CASE("frame meshes record within their caps and keep a copy of their data") {
    sl_render_desc desc = Library::hashing();
    desc.max_frame_meshes = 3;
    desc.max_frame_mesh_bytes = 160;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    float vertices[12];
    std::memcpy(vertices, quad_vertices, sizeof vertices);
    sl_mesh_desc quad = quad_desc();
    quad.vertices = vertices;
    const sl_mesh a = sl_frame_mesh(f, SL_ID(1, 0), &quad);
    CHECK_EQ(a.id, 1u);
    vertices[0] = 5.0f; // the frame has the first quad as it was
    const sl_mesh b = sl_frame_mesh(f, SL_ID(2, 0), &quad);
    CHECK_EQ(b.id, 2u);
    CHECK_EQ(sl_frame_mesh(f, SL_ID(3, 0), &quad).id, 0u); // overflow 1: 192 bytes
    const sl_mesh_desc two = lines_desc(2);
    const sl_mesh c = sl_frame_mesh(f, 0, &two); // 32 bytes: 160 in all
    CHECK_EQ(c.id, 3u);
    const sl_mesh_desc one = lines_desc(1);
    CHECK_EQ(sl_frame_mesh(f, 0, &one).id, 0u); // overflow 2: a fourth mesh
    CHECK_EQ(sl_frame_mesh(f, 0, nullptr).id, 0u);
    sl_mesh_desc bad = quad;
    bad.vertices = nullptr;
    CHECK_EQ(sl_frame_mesh(f, 0, &bad).id, 0u); // problem 1
    bad = quad;
    bad.indices = nullptr;
    CHECK_EQ(sl_frame_mesh(f, 0, &bad).id, 0u); // problem 2
    bad = quad;
    bad.vertex_stride = 0;
    CHECK_EQ(sl_frame_mesh(f, 0, &bad).id, 0u); // problem 3
    const Mat34 at = place(0, 0, 0);
    const sl_xform x = sl_xform_set(f, SL_ID(9, 0), &at, 0);
    for (const sl_mesh mesh : {a, b, c}) {
        const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    }
    CHECK_EQ(sl_frame_submit(f), SL_OK);

    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.frame_mesh_count, 3u);
    CHECK_EQ(r.frame_meshes[0].vertex_count, 4u);
    CHECK_EQ(static_cast<const float*>(r.frame_meshes[0].vertices)[0], 0.0f);
    CHECK_EQ(static_cast<const float*>(r.frame_meshes[1].vertices)[0], 5.0f);
    CHECK(r.frame_meshes[0].vertices != vertices);
    CHECK_EQ(std::memcmp(r.frame_meshes[1].indices, quad_indices, sizeof quad_indices), 0);
    CHECK_EQ(r.frame_meshes[2].primitive, SL_PRIMITIVE_LINES);
    CHECK(!r.frame_meshes[2].indices);
    CHECK(!r.frame_meshes[0].debug_name);
    CHECK_EQ(r.frame_meshes[0].attributes[0].format, SL_VERTEX_FLOAT3);
    // Nothing was before them.
    for (uint32_t i = 0; i < 3; ++i)
        CHECK_EQ(r.frame_mesh_snaps[i], uint8_t{SL_SNAP_UNMATCHED});
    CHECK(!r.previous_frame_meshes[0].vertices);

    const sl_render_stats st = stats();
    CHECK_EQ(st.overflows, 2u);
    CHECK_EQ(st.problems, 3u);
    CHECK_EQ(st.frames_invalid, 0u);
}

TEST_CASE("frame meshes match by id and vertex layout, and snap as transforms do") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    const uint64_t kept = SL_ID(50, 0), cut = SL_ID(52, 0), snapped = SL_ID(53, 0), reshaped = SL_ID(54, 0);

    // Meshes in this order: kept, cut (drawn in the other view), snapped, reshaped (lines through two corners, or
    // through `corners`), owner 55's first, and one without an id.
    auto record = [&](bool second, bool snap_everything, uint32_t corners) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view main_view = sl_frame_view(f, &vd);
        const sl_view other = sl_frame_view(f, &vd);
        const sl_mesh_desc quad = quad_desc();
        const sl_mesh_desc lines = lines_desc(corners);
        sl_mesh m[6];
        m[0] = sl_frame_mesh(f, kept, &quad);
        m[1] = sl_frame_mesh(f, cut, &quad);
        m[2] = sl_frame_mesh(f, snapped, &quad);
        m[3] = sl_frame_mesh(f, reshaped, &lines);
        sl_owner_begin(f, 55);
        const Mat34 at = place(0, 0, 0);
        const sl_xform x = sl_xform_set(f, 0, &at, 0); // SL_ID(55, 0) too: they are counted apart
        m[4] = sl_frame_mesh(f, 0, &quad);
        sl_owner_end(f);
        m[5] = sl_frame_mesh(f, 0, &quad);
        for (uint32_t i = 0; i < 6; ++i) {
            const sl_draw_desc d = draw_desc(m[i], material, &x, 1);
            CHECK_EQ(sl_frame_draw(f, i == 1 ? other : main_view, &d), SL_OK);
        }
        if (second) {
            CHECK_EQ(sl_xform_snap(f, snapped), SL_OK);
            CHECK_EQ(sl_view_snap(f, other), SL_OK);
        }
        if (snap_everything)
            sl_frame_snap_all(f);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };

    record(false, false, 2);
    CHECK_EQ(sl_owner_forget(55), SL_OK);
    record(true, false, 4);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.frame_mesh_count, 6u);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.frame_mesh_snaps[1], uint8_t{SL_SNAP_CUT});
    CHECK_EQ(r.frame_mesh_snaps[2], uint8_t{SL_SNAP_EXPLICIT});
    CHECK_EQ(r.frame_mesh_snaps[3], uint8_t{SL_SNAP_UNMATCHED}); // four corners where there were two
    CHECK_EQ(r.frame_mesh_snaps[4], uint8_t{SL_SNAP_FORGET});
    CHECK_EQ(r.frame_mesh_snaps[5], uint8_t{SL_SNAP_UNMATCHED});
    // Only a match has a previous mesh: the last frame's, in that frame's storage.
    CHECK_EQ(r.previous_frame_meshes[0].vertex_count, 4u);
    CHECK(r.previous_frame_meshes[0].vertices);
    CHECK(r.previous_frame_meshes[0].vertices != r.frame_meshes[0].vertices);
    for (uint32_t i = 1; i < 6; ++i)
        CHECK(!r.previous_frame_meshes[i].vertices);

    // The owner's ordinal gave SL_ID(55, 0): forgotten for one frame only, it matches again.
    record(false, false, 4);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t i = 0; i < 5; ++i)
        CHECK_EQ(r.frame_mesh_snaps[i], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.frame_mesh_snaps[5], uint8_t{SL_SNAP_UNMATCHED});

    record(false, true, 4);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t i = 0; i < 6; ++i)
        CHECK_EQ(r.frame_mesh_snaps[i], uint8_t{SL_SNAP_ALL});

    // An id given twice snaps both, in the frame it repeats in and in the next.
    auto record_ids = [&](const uint64_t* ids, uint32_t count) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_mesh_desc quad = quad_desc();
        for (uint32_t i = 0; i < count; ++i)
            CHECK(sl_frame_mesh(f, ids[i], &quad).id);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    const uint64_t ids[2] = {SL_ID(56, 0), SL_ID(56, 0)};
    record_ids(ids, 1);
    record_ids(ids, 2);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_DUPLICATE});
    CHECK_EQ(r.frame_mesh_snaps[1], uint8_t{SL_SNAP_DUPLICATE});
    record_ids(ids, 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_DUPLICATE});
    record_ids(ids, 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});

    // A history gap.
    sonar::render_tick_boundary(1'000'000'000);
    record_ids(ids, 1);
    sonar::render_tick_boundary(1'500'000'001);
    record_ids(ids, 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_GAP});
    CHECK(!r.previous_frame_meshes[0].vertices);
}

TEST_CASE("a frame mesh drawn in a view detected as cut snaps with it") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    auto record = [&](float turn) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const sl_mesh_desc quad = quad_desc();
        const sl_mesh mesh = sl_frame_mesh(f, SL_ID(60, 0), &quad);
        sl_xform x[4];
        for (uint32_t i = 0; i < 4; ++i) {
            const Mat34 at = place(static_cast<float>(i), 0, 0, turn);
            x[i] = sl_xform_set(f, SL_ID(61, i), &at, 0);
        }
        const sl_draw_desc d = draw_desc(mesh, material, x, 4);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    record(0);
    record(0);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    record(pi);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.snap_counts[SL_SNAP_AUTO_CUT], 4u);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_AUTO_CUT});
    CHECK(!r.previous_frame_meshes[0].vertices);
}

// A 2D frame mesh's vertices: x, y, s and t, as floats.
const sl_vertex_attribute flat_attributes[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT2, 0},
                                               {SL_VERTEX_TEXCOORD, SL_VERTEX_FLOAT2, 8}};

// Appends the two triangles of a rectangle from x0, y0 to x1, y1 that shows coordinates s0, t0 to s1, t1.
void flat_rect(std::vector<float>& out, float x0, float y0, float x1, float y1, float s0, float t0, float s1,
               float t1) {
    const float corners[6][4] = {{x0, y0, s0, t0}, {x1, y0, s1, t0}, {x1, y1, s1, t1},
                                 {x0, y0, s0, t0}, {x1, y1, s1, t1}, {x0, y1, s0, t1}};
    for (const auto& c : corners)
        out.insert(out.end(), c, c + 4);
}

TEST_CASE("with smooth motion, a marked 2D frame mesh whose id changed pairs by place where it shows a crop") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    REQUIRE_EQ(sl_render_set_smooth_motion(1), SL_OK);
    const sl_material material = make_material(), other_material = make_material();
    // A tick's frame meshes, each drawn marked 2D, without transforms, by the first material or the other. A kit's id
    // hashes a mesh's coordinates and vertex count, as here, so each of these changes its id.
    struct Flat {
        uint64_t id;
        std::vector<float> vertices;
        bool other = false;
    };
    const auto record = [&](const std::vector<Flat>& meshes) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        for (const Flat& m : meshes) {
            sl_mesh_desc desc{};
            desc.vertex_count = static_cast<uint32_t>(m.vertices.size() / 4);
            desc.vertex_stride = 16;
            desc.attributes = flat_attributes;
            desc.attribute_count = 2;
            desc.vertices = m.vertices.data();
            sl_draw_desc d = draw_desc(sl_frame_mesh(f, m.id, &desc), m.other ? other_material : material, nullptr, 0);
            d.flags = SL_DRAW_SMOOTH_2D;
            CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        }
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    const auto rect = [](float x0, float y0, float x1, float y1, float s0, float t0, float s1, float t1) {
        std::vector<float> v;
        flat_rect(v, x0, y0, x1, y1, s0, t0, s1, t1);
        return v;
    };
    sl_resolved_frame r;

    // A window that opens shows more of its picture at a larger place: it pairs, its previous mesh the last frame's.
    // A glyph turned another in place, and a mesh moved apart from where it was, do not.
    record({{SL_ID(70, 0), rect(0, 0, 10, 10, 0, 0, 0.5f, 0.5f)},
            {SL_ID(70, 1), rect(30, 0, 40, 10, 0, 0, 0.25f, 0.25f)},
            {SL_ID(70, 2), rect(100, 100, 110, 110, 0, 0, 1, 1)}});
    record({{SL_ID(71, 0), rect(0, 0, 20, 20, 0, 0, 1, 1)},
            {SL_ID(71, 1), rect(30, 0, 40, 10, 0.5f, 0, 0.75f, 0.25f)},
            {SL_ID(71, 2), rect(200, 200, 210, 210, 0, 0, 1, 1)}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.frame_mesh_count, 3u);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.previous_frame_meshes[0].vertex_count, 6u);
    REQUIRE(r.previous_frame_meshes[0].vertices);
    const auto* was = static_cast<const float*>(r.previous_frame_meshes[0].vertices);
    CHECK_EQ(was[2 * 4], 10.0f); // the last frame's second corner
    CHECK_EQ(was[2 * 4 + 2], 0.5f);
    CHECK_EQ(r.frame_mesh_snaps[1], uint8_t{SL_SNAP_UNMATCHED});
    CHECK_EQ(r.frame_mesh_snaps[2], uint8_t{SL_SNAP_UNMATCHED});
    for (uint32_t i = 1; i < 3; ++i)
        CHECK(!r.previous_frame_meshes[i].vertices);

    // Drawn by another material it is another thing, and does not pair.
    record({{SL_ID(72, 0), rect(0, 0, 10, 10, 0, 0, 0.5f, 0.5f)}});
    record({{SL_ID(72, 1), rect(0, 0, 20, 20, 0, 0, 1, 1), true}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_UNMATCHED});

    // A window that grows a slice: of another vertex count, its previous vertices are made, each triangle that pairs
    // with one of the last frame's that one's, the new slice's its own.
    const std::vector<float> one = rect(0, 0, 10, 10, 0, 0, 0.5f, 0.5f);
    std::vector<float> two = rect(0, 0, 20, 10, 0, 0, 1, 0.5f);
    flat_rect(two, 0, 10, 20, 20, 0, 0.5f, 1, 1);
    record({{SL_ID(73, 0), one}});
    record({{SL_ID(73, 1), two}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    REQUIRE_EQ(r.previous_frame_meshes[0].vertex_count, 12u);
    REQUIRE(r.previous_frame_meshes[0].vertices);
    CHECK(r.previous_frame_meshes[0].vertices != r.frame_meshes[0].vertices);
    was = static_cast<const float*>(r.previous_frame_meshes[0].vertices);
    CHECK(std::equal(one.begin(), one.end(), was));
    CHECK(std::equal(two.begin() + 24, two.end(), was + 24));

    // A window that opens a slice between its ends, drawn edge to edge the tick before: each end pairs with its last
    // place, and the slice, each of whose corners lies at an end's, grows out of the seam between them, from no width,
    // so that no gap opens between the ends while they blend. It shows its own part of the picture.
    std::vector<float> ends = rect(0, 0, 10, 10, 0, 0, 0.25f, 1);
    flat_rect(ends, 10, 0, 20, 10, 0.75f, 0, 1, 1);
    std::vector<float> opened = rect(0, 0, 12, 10, 0, 0, 0.25f, 1);
    flat_rect(opened, 18, 0, 30, 10, 0.75f, 0, 1, 1);
    flat_rect(opened, 12, 0, 18, 10, 0.25f, 0, 0.75f, 1);
    record({{SL_ID(76, 0), ends}});
    record({{SL_ID(76, 1), opened}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    REQUIRE_EQ(r.previous_frame_meshes[0].vertex_count, 18u);
    REQUIRE(r.previous_frame_meshes[0].vertices);
    was = static_cast<const float*>(r.previous_frame_meshes[0].vertices);
    CHECK(std::equal(ends.begin(), ends.end(), was));
    for (uint32_t i = 12; i < 18; ++i) {
        CHECK_EQ(was[i * 4], 10.0f);
        CHECK_EQ(was[i * 4 + 1], opened[i * 4 + 1]);
        CHECK_EQ(was[i * 4 + 2], opened[i * 4 + 2]);
        CHECK_EQ(was[i * 4 + 3], opened[i * 4 + 3]);
    }

    // With smooth motion off, nothing marked pairs, by place or by id.
    REQUIRE_EQ(sl_render_set_smooth_motion(0), SL_OK);
    record({{SL_ID(74, 0), rect(0, 0, 10, 10, 0, 0, 0.5f, 0.5f)}, {SL_ID(74, 1), one}});
    record({{SL_ID(75, 0), rect(0, 0, 20, 20, 0, 0, 1, 1)}, {SL_ID(74, 1), one}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t i = 0; i < 2; ++i) {
        CHECK_EQ(r.frame_mesh_snaps[i], uint8_t{SL_SNAP_UNMATCHED});
        CHECK(!r.previous_frame_meshes[i].vertices);
    }
}

TEST_CASE("perspective 2D HUD views stay invariant across FOV and draw-depth shifts") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    const sl_vertex_attribute attrs[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                         {SL_VERTEX_TEXCOORD, SL_VERTEX_FLOAT2, 12}};
    struct PerspVert {
        float x, y, z, u, v;
    };
    auto make_persp_view = [](float p00, float p11) {
        sl_view_desc vd = perspective_view_desc();
        vd.id = SL_ID(91, 0);
        vd.flags = SL_VIEW_2D;
        vd.camera.projection.m[0][0] = p00;
        vd.camera.projection.m[1][1] = p11;
        return vd;
    };
    // Small corner HUD quad at NDC [-0.90, -0.88] x [0.80, 0.82], scaled into eye space by depth -z and 1/proj.
    auto make_quad = [](float p00, float p11, float z) {
        const float w = -z;
        const float x0 = -0.90f * w / p00, x1 = -0.88f * w / p00;
        const float y0 = 0.80f * w / p11, y1 = 0.82f * w / p11;
        return std::vector<PerspVert>{
            {x0, y0, z, 0, 0}, {x1, y0, z, 1, 0}, {x1, y1, z, 1, 1},
            {x0, y0, z, 0, 0}, {x1, y1, z, 1, 1}, {x0, y1, z, 0, 1},
        };
    };
    auto record = [&](float p00, float p11, float z) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = make_persp_view(p00, p11);
        const sl_view view = sl_frame_view(f, &vd);
        const std::vector<PerspVert> verts = make_quad(p00, p11, z);
        sl_mesh_desc md{};
        md.vertex_count = static_cast<uint32_t>(verts.size());
        md.vertex_stride = sizeof(PerspVert);
        md.attributes = attrs;
        md.attribute_count = 2;
        md.vertices = verts.data();
        sl_draw_desc d = draw_desc(sl_frame_mesh(f, SL_ID(92, 0), &md), material, nullptr, 0);
        d.flags = SL_DRAW_SMOOTH_2D;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };

    sl_resolved_frame r;
    // With smooth motion on, a small corner HUD quad still matches across both an FOV change and a draw_depth shift
    // because its projected NDC box did not move.
    REQUIRE_EQ(sl_render_set_smooth_motion(1), SL_OK);
    record(1.1f, 1.3f, -1.9f);
    record(1.7f, 2.0f, -2.5f);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.frame_mesh_count, 1u);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    CHECK(r.previous_frame_meshes[0].vertices != nullptr);

    // With smooth motion off, SL_DRAW_SMOOTH_2D meshes render at current vertices, so a SL_VIEW_2D view whose
    // projection changed snaps to the current projection instead of bouncing unblended vertices against the old FOV.
    REQUIRE_EQ(sl_render_set_smooth_motion(0), SL_OK);
    record(1.1f, 1.3f, -1.9f);
    record(1.7f, 2.0f, -2.2f);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.view_count, 1u);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_UNMATCHED});
    CHECK_NEAR(r.views[0].camera.projection.m[0][0], 1.7f, 1e-6f);
    CHECK_NEAR(r.views[0].camera.projection.m[1][1], 2.0f, 1e-6f);
}

// A particle at x, with its id.
sl_particle particle(uint64_t id, float x) {
    sl_particle p{};
    p.id = id;
    p.position = {x, 0.0f, 0.0f};
    p.size = {1.0f, 1.0f};
    p.color = {1.0f, 1.0f, 1.0f, 1.0f};
    return p;
}

TEST_CASE("a particle set is a frame mesh whose particles each blend from their own previous record") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    const uint64_t set = SL_ID(70, 0);
    // Records the set, or a quad with its id instead, and returns the frame's hash.
    auto record = [&](const sl_particle* particles, uint32_t count, bool as_quad = false) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const sl_mesh_desc quad = quad_desc();
        const sl_mesh mesh = as_quad ? sl_frame_mesh(f, set, &quad) : sl_frame_particles(f, set, particles, count);
        CHECK(mesh.id);
        const sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        return sl_render_frame_hash();
    };
    auto previous_x = [](const sl_resolved_frame& r, uint32_t k) {
        return static_cast<const sl_particle*>(r.previous_frame_meshes[0].vertices)[k].position.x;
    };

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_particle one = particle(1, 0.0f);
    CHECK_EQ(sl_frame_particles(f, set, nullptr, 1).id, 0u);
    CHECK_EQ(sl_frame_particles(f, set, &one, 0).id, 0u);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().problems, 2u);
    CHECK_EQ(sl_render_present(1.0f), SL_OK);

    // 30 twice, then 0: neither has a previous record of its own.
    const sl_particle before[5] = {particle(10, 1), particle(20, 2), particle(0, 3), particle(30, 4), particle(30, 5)};
    const sl_particle after[5] = {particle(30, 6), particle(20, 7), particle(40, 8), particle(0, 9), particle(10, 10)};
    const uint64_t hash = record(before, 5);
    CHECK_EQ(record(before, 5), hash);
    record(after, 5);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.frame_mesh_count, 1u);
    CHECK_EQ(r.frame_meshes[0].primitive, SL_PRIMITIVE_PARTICLES);
    CHECK_EQ(r.frame_meshes[0].vertex_count, 5u);
    CHECK_EQ(r.frame_meshes[0].vertex_stride, uint32_t{sizeof(sl_particle)});
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    REQUIRE(r.previous_frame_meshes[0].vertices);
    CHECK_EQ(r.previous_frame_meshes[0].vertex_count, 5u);
    CHECK_EQ(previous_x(r, 0), 6.0f); // 30 was there twice
    CHECK_EQ(previous_x(r, 1), 2.0f); // 20
    CHECK_EQ(previous_x(r, 2), 8.0f); // 40 is new
    CHECK_EQ(previous_x(r, 3), 9.0f); // 0 is none
    CHECK_EQ(previous_x(r, 4), 1.0f); // 10
    CHECK_EQ(static_cast<const sl_particle*>(r.previous_frame_meshes[0].vertices)[4].id, 10u);

    // The set matches whatever its count, but not a mesh with its id, either way round.
    const sl_particle fewer[1] = {particle(20, 11)};
    record(fewer, 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(previous_x(r, 0), 7.0f);
    record(nullptr, 0, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_UNMATCHED});
    record(fewer, 1);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_UNMATCHED});
    CHECK(!r.previous_frame_meshes[0].vertices);

    // The hash covers every field.
    sl_particle turned[5];
    std::memcpy(turned, before, sizeof turned);
    turned[2].rotation = std::nextafter(0.0f, 1.0f);
    CHECK(record(turned, 5) != hash);
    std::memcpy(turned, before, sizeof turned);
    turned[2].id = 1;
    CHECK(record(turned, 5) != hash);
    std::memcpy(turned, before, sizeof turned);
    turned[4].color.w = 0.5f;
    CHECK(record(turned, 5) != hash);
    CHECK_EQ(stats().frames_invalid, 0u);
    CHECK_EQ(stats().problems, 2u);
}

TEST_CASE("the null sink checks draws of frame meshes, and a frame's hash covers the meshes") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    const sl_mesh pooled = make_mesh();
    auto record = [&](uint64_t id, const float* vertices, const uint16_t* indices, sl_mesh drawn, sl_range range) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_mesh_desc quad = quad_desc();
        quad.vertices = vertices;
        quad.indices = indices;
        const sl_mesh mesh = sl_frame_mesh(f, id, &quad);
        sl_draw_desc d = draw_desc(drawn.id ? drawn : mesh, material, nullptr, 0);
        d.range = range;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        d = draw_desc(pooled, material, nullptr, 0);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        return sl_render_frame_hash();
    };
    const uint64_t first = record(SL_ID(1, 0), quad_vertices, quad_indices, {}, {});
    CHECK_EQ(record(SL_ID(1, 0), quad_vertices, quad_indices, {}, {}), first);
    CHECK(record(SL_ID(2, 0), quad_vertices, quad_indices, {}, {}) != first);
    float vertices[12];
    std::memcpy(vertices, quad_vertices, sizeof vertices);
    vertices[4] = std::nextafter(0.0f, 1.0f); // one bit of one position
    CHECK(record(SL_ID(1, 0), vertices, quad_indices, {}, {}) != first);
    uint16_t indices[6];
    std::memcpy(indices, quad_indices, sizeof indices);
    indices[5] = 1;
    CHECK(record(SL_ID(1, 0), quad_vertices, indices, {}, {}) != first);
    CHECK_EQ(stats().frames_invalid, 0u);
    CHECK_EQ(stats().problems, 0u);

    (void)record(SL_ID(1, 0), quad_vertices, quad_indices, {}, {0, 7}); // past the six indices
    CHECK_EQ(stats().frames_invalid, 1u);
    (void)record(SL_ID(1, 0), quad_vertices, quad_indices, {}, {0, 6});
    CHECK_EQ(stats().frames_invalid, 1u);
    (void)record(SL_ID(1, 0), quad_vertices, quad_indices, sl_mesh{2}, {}); // the frame has one
    CHECK_EQ(sl_render_present(1.0f), SL_OK);
    CHECK_EQ(stats().frames_invalid, 2u);
    CHECK_EQ(stats().problems, 2u);
}

TEST_CASE("a mesh's joints are UINT8X4 of triangles, and a draw of it needs a transform for each joint") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    // A quad whose first two corners name joint 0 and the others joint 2 in x, at weight 1; y to w name 7 at weight
    // 0, which adds nothing. Its highest joint is 2, so a draw of it needs three transforms.
    struct Vertex {
        float position[3];
        uint8_t joints[4];
        uint8_t weights[4];
    };
    const Vertex vertices[4] = {{{0, 0, 0}, {0, 7, 7, 7}, {255, 0, 0, 0}},
                                {{1, 0, 0}, {0, 7, 7, 7}, {255, 0, 0, 0}},
                                {{1, 1, 0}, {2, 7, 7, 7}, {255, 0, 0, 0}},
                                {{0, 1, 0}, {2, 7, 7, 7}, {255, 0, 0, 0}}};
    sl_vertex_attribute attributes[3] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                         {SL_VERTEX_JOINTS, SL_VERTEX_UINT8X4, 12},
                                         {SL_VERTEX_WEIGHTS, SL_VERTEX_UNORM8X4, 16}};
    sl_mesh_desc desc = quad_desc();
    desc.vertex_stride = sizeof(Vertex);
    desc.attributes = attributes;
    desc.attribute_count = 3;
    desc.vertices = vertices;
    desc.debug_name = "skinned quad";
    const sl_mesh skinned = sl_mesh_create(&desc);
    CHECK(skinned.id != 0);
    // NULL vertices name joint 0 alone: one transform is enough.
    sl_mesh_desc zeros = desc;
    zeros.vertices = nullptr;
    const sl_mesh zeroed = sl_mesh_create(&zeros);
    CHECK(zeroed.id != 0);

    // Refused: joints in another format, and joints on lines or points.
    sl_mesh_desc bad = desc;
    attributes[1].format = SL_VERTEX_UNORM8X4;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    attributes[1].format = SL_VERTEX_UINT8X4;
    bad.index_count = 0;
    bad.index_format = SL_INDEX_NONE;
    bad.indices = nullptr;
    bad.primitive = SL_PRIMITIVE_LINES;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    bad.primitive = SL_PRIMITIVE_POINTS;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    bad.primitive = SL_PRIMITIVE_TRIANGLES;
    CHECK(sl_mesh_create(&bad).id != 0); // the same, unindexed, of triangles
    CHECK_EQ(stats().problems, 0u);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    CHECK_EQ(sl_frame_mesh(f, 0, &desc).id, 0u); // problem 1: a frame mesh has no joints
    const Mat34 at = place(0, 0, 0);
    const sl_xform x[3] = {sl_xform_set(f, SL_ID(1, 0), &at, 0), sl_xform_set(f, SL_ID(2, 0), &at, 0),
                           sl_xform_set(f, SL_ID(3, 0), &at, 0)};
    sl_draw_desc d = draw_desc(skinned, material, x, 2);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 0, problem 2: joint 2 has no transform
    d = draw_desc(skinned, material, x, 3);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 1
    d = draw_desc(zeroed, material, x, 1);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 2
    d = draw_desc(zeroed, material, nullptr, 0);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 3, problem 3: joint 0 has none
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(f->draw_ok[0], uint8_t{0});
    CHECK_EQ(f->draw_ok[1], uint8_t{1});
    CHECK_EQ(f->draw_ok[2], uint8_t{1});
    CHECK_EQ(f->draw_ok[3], uint8_t{0});
    CHECK_EQ(sl_render_present(1.0f), SL_OK);
    CHECK_EQ(stats().problems, 3u);
    CHECK_EQ(stats().frames_invalid, 1u);
}

TEST_CASE("a mesh's weights are FLOAT1 to FLOAT4 or UNORM8X4 beside joints, and only joints they weigh count") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    // Joint 200 at weight 0 adds nothing; joint 3 at -0.5 and joint 5 at NaN count, as any weight but 0 does. With
    // all four weights the highest joint is 5; with x alone (FLOAT1) it is 1.
    struct Vertex {
        float position[3];
        uint8_t joints[4];
        float weights[4];
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Vertex vertices[4] = {{{0, 0, 0}, {0, 200, 1, 3}, {0.25f, 0.0f, 0.75f, -0.5f}},
                                {{1, 0, 0}, {1, 200, 0, 0}, {1.0f, 0.0f, 0.0f, 0.0f}},
                                {{1, 1, 0}, {0, 5, 0, 0}, {0.5f, nan, 0.0f, 0.0f}},
                                {{0, 1, 0}, {0, 0, 0, 0}, {0.0f, 0.0f, 0.0f, 0.0f}}};
    sl_vertex_attribute attributes[3] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                         {SL_VERTEX_JOINTS, SL_VERTEX_UINT8X4, 12},
                                         {SL_VERTEX_WEIGHTS, SL_VERTEX_FLOAT4, 16}};
    sl_mesh_desc desc = quad_desc();
    desc.vertex_stride = sizeof(Vertex);
    desc.attributes = attributes;
    desc.attribute_count = 3;
    desc.vertices = vertices;
    desc.debug_name = "weighted quad";
    const sl_mesh weighted = sl_mesh_create(&desc);
    CHECK(weighted.id != 0);
    attributes[2].format = SL_VERTEX_FLOAT1;
    const sl_mesh first_weight = sl_mesh_create(&desc);
    CHECK(first_weight.id != 0);
    for (const sl_vertex_format format : {SL_VERTEX_FLOAT2, SL_VERTEX_FLOAT3, SL_VERTEX_UNORM8X4}) {
        attributes[2].format = format;
        CHECK(sl_mesh_create(&desc).id != 0);
    }

    // Refused: weights in another format, and weights without joints.
    for (const sl_vertex_format format : {SL_VERTEX_UINT8X4, SL_VERTEX_SNORM16X2, SL_VERTEX_SNORM16X4}) {
        attributes[2].format = format;
        CHECK_EQ(sl_mesh_create(&desc).id, 0u);
    }
    attributes[2].format = SL_VERTEX_FLOAT4;
    sl_mesh_desc bad = desc;
    const sl_vertex_attribute no_joints[2] = {attributes[0], attributes[2]};
    bad.attributes = no_joints;
    bad.attribute_count = 2;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    CHECK_EQ(stats().problems, 0u);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    const Mat34 at = place(0, 0, 0);
    sl_xform x[6];
    for (uint32_t i = 0; i < 6; ++i)
        x[i] = sl_xform_set(f, SL_ID(i + 1, 0), &at, 0);
    sl_draw_desc d = draw_desc(weighted, material, x, 5);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 0, problem 1: joint 5 has no transform
    d = draw_desc(weighted, material, x, 6);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 1
    d = draw_desc(first_weight, material, x, 1);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 2, problem 2: joint 1 has none
    d = draw_desc(first_weight, material, x, 2);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 3
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(f->draw_ok[0], uint8_t{0});
    CHECK_EQ(f->draw_ok[1], uint8_t{1});
    CHECK_EQ(f->draw_ok[2], uint8_t{0});
    CHECK_EQ(f->draw_ok[3], uint8_t{1});
    CHECK_EQ(sl_render_present(1.0f), SL_OK);
    CHECK_EQ(stats().problems, 2u);
}

TEST_CASE("a mesh's terms are of triangles without joints or weights, and only the joints of nonzero weight count") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    // Vertex 0 has one term, of joint 1; vertex 1 two, joint 200 at weight 0, which adds nothing, and joint 0; vertex
    // 2 one of joint 4 at -0.25, which counts as any weight but 0 does; vertex 3 none. The highest joint is 4.
    const uint32_t starts[5] = {0, 1, 3, 4, 4};
    const sl_mesh_term terms[4] = {{1, 1.0f, {0, 0, 0}, {0, 0, 1}},
                                   {200, 0.0f, {1, 0, 0}, {0, 0, 1}},
                                   {0, 1.0f, {1, 0, 0}, {0, 0, 1}},
                                   {4, -0.25f, {1, 1, 0}, {0, 0, 1}}};
    sl_mesh_desc desc = quad_desc();
    desc.term_starts = starts;
    desc.terms = terms;
    desc.term_count = 4;
    desc.debug_name = "termed quad";
    const sl_mesh termed = sl_mesh_create(&desc);
    CHECK(termed.id != 0);
    sl_mesh_desc unindexed = desc;
    unindexed.index_count = 0;
    unindexed.index_format = SL_INDEX_NONE;
    unindexed.indices = nullptr;
    CHECK(sl_mesh_create(&unindexed).id != 0);
    // No terms at all: every vertex at the origin, no joint named.
    const uint32_t empty[5] = {};
    sl_mesh_desc none = desc;
    none.term_starts = empty;
    none.terms = nullptr;
    none.term_count = 0;
    const sl_mesh untermed = sl_mesh_create(&none);
    CHECK(untermed.id != 0);

    // Refused: terms beside joints, and so weights, or on lines or points; starts not from 0, going down, or not ending
    // at the term count; NULL terms with a count; a joint past 255; terms or a count without starts.
    const sl_vertex_attribute with_joints[2] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                                {SL_VERTEX_JOINTS, SL_VERTEX_UINT8X4, 8}};
    sl_mesh_desc bad = none;
    bad.attributes = with_joints;
    bad.attribute_count = 2;
    bad.term_starts = nullptr;
    CHECK(sl_mesh_create(&bad).id != 0); // joints over the corners' z, 0, without terms
    bad.term_starts = empty;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    for (const sl_primitive primitive : {SL_PRIMITIVE_LINES, SL_PRIMITIVE_POINTS}) {
        bad = unindexed;
        bad.primitive = primitive;
        CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    }
    const uint32_t late[5] = {1, 1, 3, 4, 4}, down[5] = {0, 2, 1, 4, 4}, short_end[5] = {0, 1, 3, 3, 3};
    for (const uint32_t* wrong : {late, down, short_end}) {
        bad = desc;
        bad.term_starts = wrong;
        CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    }
    bad = desc;
    bad.terms = nullptr;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    sl_mesh_term far[4] = {terms[0], terms[1], terms[2], terms[3]};
    far[1].joint = 256;
    bad = desc;
    bad.terms = far;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    bad = desc;
    bad.term_starts = nullptr;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    bad.terms = nullptr;
    CHECK_EQ(sl_mesh_create(&bad).id, 0u);
    CHECK_EQ(stats().problems, 0u);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    CHECK_EQ(sl_frame_mesh(f, 0, &desc).id, 0u); // problem 1: a frame mesh has no terms
    const Mat34 at = place(0, 0, 0);
    sl_xform x[5];
    for (uint32_t i = 0; i < 5; ++i)
        x[i] = sl_xform_set(f, SL_ID(i + 1, 0), &at, 0);
    sl_draw_desc d = draw_desc(termed, material, x, 4);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 0, problem 2: joint 4 has no transform
    d = draw_desc(termed, material, x, 5);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 1
    d = draw_desc(untermed, material, x, 1);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 2
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(f->draw_ok[0], uint8_t{0});
    CHECK_EQ(f->draw_ok[1], uint8_t{1});
    CHECK_EQ(f->draw_ok[2], uint8_t{1});
    CHECK_EQ(sl_render_present(1.0f), SL_OK);
    CHECK_EQ(stats().problems, 2u);
}
namespace {

const sl_vec4 red = {1.0f, 0.0f, 0.0f, 1.0f}, green = {0.0f, 1.0f, 0.0f, 1.0f}, blue = {0.0f, 0.0f, 1.0f, 1.0f};
const sl_vec4 white = {1.0f, 1.0f, 1.0f, 1.0f};

bool same_color(const sl_vec4& a, const sl_vec4& b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// Whether two resolved draws are recorded the same: view, mesh, range, material, transforms, textures, values,
// class, flags, anchor, texture matrices, lights and morph weights.
bool same_draw(const sl_resolved_draw& a, const sl_resolved_draw& b) {
    const sl_draw_desc& x = a.desc;
    const sl_draw_desc& y = b.desc;
    bool same = a.view.id == b.view.id && x.mesh.id == y.mesh.id && x.range.first == y.range.first &&
                x.range.count == y.range.count && x.material.id == y.material.id && x.xform_count == y.xform_count &&
                x.texture_count == y.texture_count && same_color(x.color, y.color) &&
                (x.combiner_params == nullptr) == (y.combiner_params == nullptr) && x.cls == y.cls &&
                x.flags == y.flags && x.anchor == y.anchor && x.texture_xform_count == y.texture_xform_count &&
                x.light_count == y.light_count && x.morph_weight_count == y.morph_weight_count;
    for (uint32_t i = 0; same && i < x.xform_count; ++i)
        same = x.xforms[i].id == y.xforms[i].id;
    for (uint32_t i = 0; same && i < x.texture_count; ++i)
        same = std::memcmp(&x.textures[i], &y.textures[i], sizeof x.textures[i]) == 0;
    for (uint32_t i = 0; same && i < x.texture_xform_count; ++i)
        same = x.texture_xforms[i].id == y.texture_xforms[i].id;
    for (uint32_t i = 0; same && i < x.light_count; ++i)
        same = x.lights[i].id == y.lights[i].id;
    for (uint32_t i = 0; same && i < x.morph_weight_count; ++i)
        same = x.morph_weights[i] == y.morph_weights[i];
    return same &&
           (!x.combiner_params || std::memcmp(x.combiner_params, y.combiner_params, sizeof *x.combiner_params) == 0);
}

// What a figure model is made of: two meshes, a material, a texture binding and combiner values.
struct Figure {
    sl_mesh a = make_mesh(), b = make_mesh();
    sl_material material = make_material();
    sl_texture_binding texture = binding(make_texture());
    sl_combiner_params params{};

    Figure() { params.konst[0][0] = 7; }

    // Three sections over the two meshes and three joints: all of mesh a by every joint, textured, with combiner
    // values, as a lit character; part of mesh b by joints 2 and 0; and the start of mesh a by joint 1. The desc
    // lives on this function's stack, so the model works from its own copy.
    sl_model create() const {
        const sl_mesh meshes[2] = {a, b};
        const uint32_t map1[2] = {2, 0}, map2[1] = {1};
        const sl_texture_binding bound = texture;
        const sl_combiner_params values = params;
        sl_model_section s[3]{};
        s[0].range = {0, 36};
        s[0].material = material;
        s[0].textures = &bound;
        s[0].texture_count = 1;
        s[0].color = red;
        s[0].combiner_params = &values;
        s[0].cls = SL_DRAW_CLASS_CHARACTER;
        s[0].flags = SL_DRAW_LIT;
        s[1].mesh = 1;
        s[1].range = {6, 12};
        s[1].material = material;
        s[1].joints = map1;
        s[1].joint_count = 2;
        s[1].color = green;
        s[2].range = {0, 6};
        s[2].material = material;
        s[2].joints = map2;
        s[2].joint_count = 1;
        s[2].color = blue;
        sl_model_desc desc{};
        desc.meshes = meshes;
        desc.mesh_count = 2;
        desc.sections = s;
        desc.section_count = 3;
        desc.joint_count = 3;
        desc.debug_name = "figure";
        return sl_model_create(&desc);
    }

    // The three sections' draws by joints j, as sl_frame_draw takes them, written out by hand; `mapped` holds the
    // three transforms the joint maps pick.
    void draws(const sl_xform* j, sl_xform* mapped, sl_draw_desc* out) const {
        mapped[0] = j[2];
        mapped[1] = j[0];
        mapped[2] = j[1];
        out[0] = draw_desc(a, material, j, 3);
        out[0].range = {0, 36};
        out[0].textures = &texture;
        out[0].texture_count = 1;
        out[0].color = red;
        out[0].combiner_params = &params;
        out[0].cls = SL_DRAW_CLASS_CHARACTER;
        out[0].flags = SL_DRAW_LIT;
        out[1] = draw_desc(b, material, mapped, 2);
        out[1].range = {6, 12};
        out[1].color = green;
        out[2] = draw_desc(a, material, mapped + 2, 1);
        out[2].range = {0, 6};
        out[2].color = blue;
    }
};

// Three joints with ids SL_ID(1, 0) to SL_ID(1, 2), at the same place every frame.
void set_joints(sl_frame* f, sl_xform* j) {
    for (uint32_t n = 0; n < 3; ++n) {
        const Mat34 world = place(static_cast<float>(n), 0.0f, 0.0f);
        j[n] = sl_xform_set(f, SL_ID(1, n), &world, 0);
    }
}

sl_instance_desc instance_desc(sl_model model, const sl_xform* joints, uint64_t id = 0) {
    sl_instance_desc desc{};
    desc.model = model;
    desc.joints = joints;
    desc.joint_count = 3;
    desc.id = id;
    return desc;
}

uint8_t blended(const sl_resolved_frame& r, uint32_t d) { return r.draw_blends ? r.draw_blends[d] : 0; }

} // namespace

TEST_CASE("an instance records the draws its sections give, as sl_frame_draw records them one by one") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const Figure fig;
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);
    CHECK_EQ(stats().models, 1u);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    (void)sl_frame_view(f, &vd);
    const sl_view view = sl_frame_view(f, &vd);
    sl_xform j[3], mapped[3];
    set_joints(f, j);
    sl_instance_desc id = instance_desc(model, j);
    id.anchor = SL_ANCHOR_RIGHT;
    CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
    sl_draw_desc d[3];
    fig.draws(j, mapped, d);
    for (sl_draw_desc& draw : d) {
        draw.anchor = SL_ANCHOR_RIGHT;
        CHECK_EQ(sl_frame_draw(f, view, &draw), SL_OK);
    }
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().problems, 0u);

    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 6u);
    for (uint32_t i = 0; i < 3; ++i)
        CHECK(same_draw(r.draws[i], r.draws[i + 3]));
    // By hand: the joint maps pick joints 2 and 0, then 1.
    CHECK_EQ(r.draws[1].desc.xform_count, 2u);
    CHECK_EQ(r.draws[1].desc.xforms[0].id, sl_frame_number(j[2].id));
    CHECK_EQ(r.draws[1].desc.xforms[1].id, sl_frame_number(j[0].id));
    CHECK_EQ(r.draws[2].desc.xform_count, 1u);
    CHECK_EQ(r.draws[2].desc.xforms[0].id, sl_frame_number(j[1].id));
    CHECK_EQ(r.draws[0].desc.combiner_params->konst[0][0], 7);
}

TEST_CASE("a model's section needs a transform for each joint its range names, not each its mesh's") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_material material = make_material();
    // The first two corners name joint 0, the others joint 2; indices 0 to 2 name corners 0 and 1 alone, 3 to 5
    // corners 2 and 3. The mesh's highest joint is 2.
    struct Vertex {
        float position[3];
        uint8_t joints[4];
    };
    const Vertex vertices[4] = {
        {{0, 0, 0}, {0, 0, 0, 0}}, {{1, 0, 0}, {0, 0, 0, 0}}, {{1, 1, 0}, {2, 0, 0, 0}}, {{0, 1, 0}, {2, 0, 0, 0}}};
    const uint16_t indices[6] = {0, 1, 1, 2, 3, 3};
    const sl_vertex_attribute attributes[2] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                               {SL_VERTEX_JOINTS, SL_VERTEX_UINT8X4, 12}};
    sl_mesh_desc md = quad_desc();
    md.vertex_stride = sizeof(Vertex);
    md.attributes = attributes;
    md.attribute_count = 2;
    md.vertices = vertices;
    md.indices = indices;
    md.debug_name = "two parts";
    const sl_mesh mesh = sl_mesh_create(&md);
    REQUIRE(mesh.id != 0);
    // Section 0 draws the first part by a map of one joint; section 1 the second by three, from index 3 to the end;
    // section 2 the second by two, which joint 2 is beyond: the one problem.
    const uint32_t one[1] = {1}, three[3] = {0, 1, 2}, two[2] = {2, 0};
    sl_model_section s[3]{};
    s[0].range = {0, 3};
    s[0].joints = one;
    s[0].joint_count = 1;
    s[1].range = {3, 0};
    s[1].joints = three;
    s[1].joint_count = 3;
    s[2].range = {3, 3};
    s[2].joints = two;
    s[2].joint_count = 2;
    for (sl_model_section& section : s)
        section.material = material;
    sl_model_desc desc{};
    desc.meshes = &mesh;
    desc.mesh_count = 1;
    desc.sections = s;
    desc.section_count = 3;
    desc.joint_count = 3;
    desc.debug_name = "two parts";
    const sl_model model = sl_model_create(&desc);
    REQUIRE(model.id != 0);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_xform j[3];
    set_joints(f, j);
    const sl_instance_desc id = instance_desc(model, j);
    CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK); // draws 0 to 2
    // A plain draw of the mesh still needs one past the mesh's highest joint.
    sl_draw_desc d = draw_desc(mesh, material, j, 1);
    d.range = {0, 3};
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 3: problem 2
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(f->draw_ok[0], uint8_t{1});
    CHECK_EQ(f->draw_ok[1], uint8_t{1});
    CHECK_EQ(f->draw_ok[2], uint8_t{0});
    CHECK_EQ(f->draw_ok[3], uint8_t{0});
    CHECK_EQ(sl_render_present(1.0f), SL_OK);
    CHECK_EQ(stats().problems, 2u);
    CHECK_EQ(stats().frames_invalid, 1u);
}

TEST_CASE("each instance override replaces its own field, and a skipped section draws nothing") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const Figure fig;
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);
    const sl_material other = make_material();
    sl_combiner_params values{};
    values.konst[0][0] = 9;
    const sl_texture_binding textures[2] = {binding(make_texture()), binding(make_texture())};
    const sl_vec4 yellow = {1.0f, 1.0f, 0.0f, 1.0f};

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_xform j[3], mapped[3];
    set_joints(f, j);
    const Mat34 turn = place(0.0f, 0.0f, 0.0f, 0.5f);
    const sl_xform matrices[2] = {sl_xform_set(f, 0, &turn, 0), {0}};
    sl_light_desc ld{};
    ld.xform = j[0];
    ld.color[3] = 255;
    const sl_light light = sl_frame_light(f, &ld);
    const sl_mesh_desc quad = quad_desc();
    const sl_mesh own = sl_frame_mesh(f, 0, &quad);
    REQUIRE(own.id != 0);
    sl_draw_desc base[3];
    fig.draws(j, mapped, base);

    // One instance per override, of section 0 alone, each followed by section 0's draw with that field changed; the
    // last marks the section order-independent, and the others mark none.
    constexpr uint32_t kinds = 8;
    for (uint32_t k = 0; k < kinds; ++k) {
        sl_instance_section s[3]{};
        s[1].flags = s[2].flags = SL_INSTANCE_SECTION_SKIP;
        sl_draw_desc want = base[0];
        switch (k) {
        case 0: s[0].material = want.material = other; break;
        case 1:
            s[0].color = &yellow;
            want.color = yellow;
            break;
        case 2: s[0].combiner_params = want.combiner_params = &values; break;
        case 3:
            s[0].textures = want.textures = textures;
            s[0].texture_count = want.texture_count = 2;
            break;
        case 4:
            s[0].texture_xforms = want.texture_xforms = matrices;
            s[0].texture_xform_count = want.texture_xform_count = 2;
            break;
        case 5:
            s[0].lights = want.lights = &light;
            s[0].light_count = want.light_count = 1;
            break;
        case 6:
            s[0].mesh = want.mesh = own;
            s[0].range = want.range = {0, 6};
            break;
        default:
            s[0].flags = SL_INSTANCE_SECTION_ORDER_INDEPENDENT;
            want.flags |= SL_DRAW_ORDER_INDEPENDENT;
            break;
        }
        sl_instance_desc id = instance_desc(model, j);
        id.sections = s;
        CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
        CHECK_EQ(sl_frame_draw(f, view, &want), SL_OK);
    }
    // Sections that override nothing are the model's own, as NULL sections are.
    const sl_instance_section none[3]{};
    sl_instance_desc id = instance_desc(model, j);
    id.sections = none;
    CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
    for (const sl_draw_desc& draw : base)
        CHECK_EQ(sl_frame_draw(f, view, &draw), SL_OK);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().problems, 0u);

    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 2 * kinds + 6);
    for (uint32_t k = 0; k < kinds; ++k)
        CHECK(same_draw(r.draws[2 * k], r.draws[2 * k + 1]));
    for (uint32_t k = 0; k < kinds; ++k)
        CHECK_EQ(r.draws[2 * k].desc.flags & SL_DRAW_ORDER_INDEPENDENT,
                 k == kinds - 1 ? SL_DRAW_ORDER_INDEPENDENT : 0u);
    for (uint32_t i = 0; i < 3; ++i)
        CHECK(same_draw(r.draws[2 * kinds + i], r.draws[2 * kinds + 3 + i]));
}

TEST_CASE("an instance's class replaces its sections', its flags add to theirs, and one of the first size works") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const Figure fig;
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_xform j[3], mapped[3];
    set_joints(f, j);
    sl_draw_desc base[3];
    fig.draws(j, mapped, base);
    // Section 0 is a lit character, the others unknown and without flags.
    sl_instance_desc id = instance_desc(model, j);
    id.cls = SL_DRAW_CLASS_WORLD;
    id.flags = SL_DRAW_CASTS_SHADOWS;
    CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
    for (sl_draw_desc draw : base) {
        draw.cls = SL_DRAW_CLASS_WORLD;
        draw.flags |= SL_DRAW_CASTS_SHADOWS;
        CHECK_EQ(sl_frame_draw(f, view, &draw), SL_OK);
    }
    // Flags alone keep each section's class.
    id.cls = SL_DRAW_CLASS_UNKNOWN;
    id.flags = SL_DRAW_RECEIVES_SHADOWS;
    CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
    for (sl_draw_desc draw : base) {
        draw.flags |= SL_DRAW_RECEIVES_SHADOWS;
        CHECK_EQ(sl_frame_draw(f, view, &draw), SL_OK);
    }
    // A caller built before cls and flags: its struct ends before them, and the bytes past it are not read.
    sl_instance_desc old = instance_desc(model, j);
    old.struct_size = offsetof(sl_instance_desc, cls);
    old.cls = SL_DRAW_CLASS_SKY;
    old.flags = SL_DRAW_CASTS_SHADOWS;
    CHECK_EQ(sl_frame_instance(f, view, &old), SL_OK);
    for (const sl_draw_desc& draw : base)
        CHECK_EQ(sl_frame_draw(f, view, &draw), SL_OK);
    // Shorter than the first size: refused.
    old.struct_size = offsetof(sl_instance_desc, cls) - 8;
    CHECK_EQ(sl_frame_instance(f, view, &old), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().problems, 0u);

    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 18u);
    for (uint32_t k = 0; k < 3; ++k)
        for (uint32_t i = 0; i < 3; ++i)
            CHECK(same_draw(r.draws[6 * k + i], r.draws[6 * k + 3 + i]));
    CHECK_EQ(r.draws[0].desc.cls, SL_DRAW_CLASS_WORLD);
    CHECK_EQ(r.draws[6].desc.cls, SL_DRAW_CLASS_CHARACTER);
    CHECK_EQ(r.draws[7].desc.cls, SL_DRAW_CLASS_UNKNOWN);
    CHECK_EQ(r.draws[12].desc.cls, SL_DRAW_CLASS_CHARACTER);
    CHECK_EQ(r.draws[13].desc.flags, 0u);
}

TEST_CASE("a mesh's morph targets are checked as it is made, and draws' and instances' weights are copied and hashed") {
    sl_render_desc rd = Library::hashing();
    rd.max_morph_weights = 6;
    Library lib(rd);
    REQUIRE_EQ(lib.started(), SL_OK);
    // The cube with two targets, position and normal deltas each.
    std::vector<float> positions(2 * 24 * 3, 0.25f), normals(2 * 24 * 3, -0.5f);
    const auto morph_desc = [&] {
        sl_mesh_desc d = cube_desc();
        d.morph_positions = positions.data();
        d.morph_normals = normals.data();
        d.morph_target_count = 2;
        d.morph_flags = SL_MESH_MORPH_NORMALIZE;
        return d;
    };
    const auto made = [&](void (*change)(sl_mesh_desc&)) {
        sl_mesh_desc d = morph_desc();
        change(d);
        const sl_mesh m = sl_mesh_create(&d);
        if (m.id)
            sl_mesh_release(m);
        return m.id != 0;
    };
    CHECK(made([](sl_mesh_desc&) {}));
    CHECK(made([](sl_mesh_desc& d) { d.morph_normals = nullptr; }));
    CHECK(made([](sl_mesh_desc& d) { d.morph_flags = 0; }));
    // Refused: too many targets, no position deltas, an unknown flag, flags without targets.
    CHECK(!made([](sl_mesh_desc& d) { d.morph_target_count = SL_MESH_MAX_MORPH_TARGETS + 1; }));
    CHECK(!made([](sl_mesh_desc& d) { d.morph_positions = nullptr; }));
    CHECK(!made([](sl_mesh_desc& d) { d.morph_flags = 2; }));
    CHECK(!made([](sl_mesh_desc& d) {
        d.morph_target_count = 0;
        d.morph_positions = d.morph_normals = nullptr;
    }));
    // A position not of three floats, normal deltas without a normal of three floats, and a stride not of words.
    static const sl_vertex_attribute packed[] = {{SL_VERTEX_POSITION, SL_VERTEX_SNORM16X4, 0},
                                                 {SL_VERTEX_NORMAL, SL_VERTEX_FLOAT3, 12}};
    static const sl_vertex_attribute no_normal[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0}};
    CHECK(!made([](sl_mesh_desc& d) { d.attributes = packed; }));
    CHECK(!made([](sl_mesh_desc& d) {
        d.attributes = no_normal;
        d.attribute_count = 1;
    }));
    CHECK(made([](sl_mesh_desc& d) {
        d.attributes = no_normal;
        d.attribute_count = 1;
        d.morph_normals = nullptr;
    }));
    CHECK(!made([](sl_mesh_desc& d) { d.vertex_stride = 26; }));
    // A delta not finite.
    positions[100] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!made([](sl_mesh_desc&) {}));
    positions[100] = 0.25f;
    normals[143] = std::numeric_limits<float>::infinity();
    CHECK(!made([](sl_mesh_desc&) {}));
    CHECK(made([](sl_mesh_desc& d) { d.morph_normals = nullptr; }));
    normals[143] = -0.5f;
    // A caller built before the targets: its struct ends before them, and the bytes past it are not read.
    {
        sl_mesh_desc old = morph_desc();
        old.struct_size = offsetof(sl_mesh_desc, morph_positions);
        old.morph_target_count = SL_MESH_MAX_MORPH_TARGETS + 1;
        const sl_mesh m = sl_mesh_create(&old);
        CHECK(m.id != 0);
        sl_mesh_release(m);
    }
    const sl_mesh_desc md = morph_desc();
    const sl_mesh mesh = sl_mesh_create(&md);
    REQUIRE(mesh.id != 0);
    const sl_material material = make_material();

    // One draw with weights; the frame's hash covers them, and a frame without weights hashes as before them.
    auto record = [&](const float* weights, uint32_t count, sl_resolved_frame* resolved, uint32_t size = 0) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 at = place(1, 2, 3);
        const sl_xform x = sl_xform_set(f, 0, &at, 0);
        sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        d.morph_weights = weights;
        d.morph_weight_count = count;
        if (size)
            d.struct_size = size;
        const sl_result result = sl_frame_draw(f, view, &d);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        const uint64_t hash = sl_render_frame_hash();
        if (resolved)
            REQUIRE_EQ(sl_render_present_resolved(1.0f, resolved), SL_OK);
        return result == SL_OK ? hash : 0;
    };
    float weights[3] = {0.5f, -1.0f, 2.0f};
    sl_resolved_frame r;
    const uint64_t none = record(nullptr, 0, &r);
    REQUIRE(none != 0);
    REQUIRE_EQ(r.draw_count, 1u);
    CHECK_EQ(r.draws[0].desc.morph_weight_count, 0u);
    CHECK(r.draws[0].desc.morph_weights == nullptr);
    const uint64_t first = record(weights, 2, &r);
    REQUIRE(first != 0);
    CHECK(first != none);
    REQUIRE_EQ(r.draws[0].desc.morph_weight_count, 2u);
    REQUIRE(r.draws[0].desc.morph_weights != nullptr);
    CHECK(r.draws[0].desc.morph_weights != weights); // copied
    CHECK_EQ(r.draws[0].desc.morph_weights[0], 0.5f);
    CHECK_EQ(r.draws[0].desc.morph_weights[1], -1.0f);
    CHECK_EQ(record(weights, 2, nullptr), first);
    CHECK(record(weights, 3, nullptr) != first);
    weights[1] = -0.75f;
    CHECK(record(weights, 2, nullptr) != first);
    // A desc of the size before the weights gives none, whatever follows it.
    CHECK_EQ(record(weights, 2, nullptr, offsetof(sl_draw_desc, morph_weights)), none);
    CHECK_EQ(stats().problems, 0u);
    // Refused: a count without weights, more than SL_MESH_MAX_MORPH_TARGETS, a weight not finite.
    CHECK_EQ(record(nullptr, 1, nullptr), 0u);
    float many[SL_MESH_MAX_MORPH_TARGETS + 1] = {};
    CHECK_EQ(record(many, SL_MESH_MAX_MORPH_TARGETS + 1, nullptr), 0u);
    weights[2] = std::numeric_limits<float>::infinity();
    CHECK_EQ(record(weights, 3, nullptr), 0u);
    CHECK_EQ(stats().problems, 3u);
    // A frame mesh has no morph targets.
    {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        static const float vertices[24 * 6] = {};
        static const uint16_t indices[36] = {};
        sl_mesh_desc fd = morph_desc();
        fd.vertices = vertices;
        fd.indices = indices;
        CHECK_EQ(sl_frame_mesh(f, SL_ID(1, 0), &fd).id, 0u);
        fd.morph_positions = fd.morph_normals = nullptr;
        fd.morph_target_count = 0;
        fd.morph_flags = 0;
        CHECK(sl_frame_mesh(f, SL_ID(1, 0), &fd).id != 0);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    }
    CHECK_EQ(stats().problems, 4u);

    // The frame's weights start at max_morph_weights, 6, an instance's counting once for all its draws; past them the
    // list grows, and the draws recorded before keep their weights.
    const Figure fig;
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);
    {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_xform j[3], mapped[3];
        set_joints(f, j);
        const float four[4] = {0.125f, 0.25f, 0.5f, 1.0f};
        sl_instance_desc id = instance_desc(model, j);
        id.morph_weights = four;
        id.morph_weight_count = 4;
        CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
        sl_draw_desc base[3];
        fig.draws(j, mapped, base);
        base[0].morph_weights = four;
        base[0].morph_weight_count = 2;
        CHECK_EQ(sl_frame_draw(f, view, &base[0]), SL_OK);
        CHECK_EQ(sl_frame_draw(f, view, &base[0]), SL_OK);
        CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
        CHECK_EQ(stats().overflows, 0u);
        // An instance with a weight not finite is refused whole.
        const float bad[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
        id.morph_weights = bad;
        id.morph_weight_count = 2;
        CHECK_EQ(sl_frame_instance(f, view, &id), SL_ERROR_INVALID_ARGUMENT);
        // Without weights, an instance takes none of the frame's.
        id.morph_weights = nullptr;
        id.morph_weight_count = 0;
        CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
        REQUIRE_EQ(r.draw_count, 11u);
        for (uint32_t i = 0; i < 3; ++i) {
            REQUIRE_EQ(r.draws[i].desc.morph_weight_count, 4u);
            CHECK(r.draws[i].desc.morph_weights == r.draws[0].desc.morph_weights); // one copy
            CHECK_EQ(r.draws[i].desc.morph_weights[3], 1.0f);
            REQUIRE_EQ(r.draws[5 + i].desc.morph_weight_count, 4u);
            CHECK(r.draws[5 + i].desc.morph_weights == r.draws[0].desc.morph_weights + 8); // after the draws' 2 + 2
            CHECK_EQ(r.draws[5 + i].desc.morph_weights[2], 0.5f);
            CHECK_EQ(r.draws[8 + i].desc.morph_weight_count, 0u);
        }
        for (uint32_t i = 3; i < 5; ++i) {
            REQUIRE_EQ(r.draws[i].desc.morph_weight_count, 2u);
            CHECK_EQ(r.draws[i].desc.morph_weights[1], 0.25f);
        }
    }
    CHECK_EQ(stats().problems, 5u);
    sl_model_release(model);
    sl_mesh_release(mesh);
}

TEST_CASE("instances with ids match by id, model and section, whatever order they are recorded in") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const Figure fig;
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);
    const sl_material other = make_material();

    // Each instance draws all three sections in one color, by the same joints, so only ids tell them apart.
    struct Shot {
        uint64_t id;
        sl_vec4 color;
        sl_material material; // 0: the sections'
    };
    const auto record = [&](std::initializer_list<Shot> shots, uint64_t snap = 0) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_xform j[3];
        set_joints(f, j);
        if (snap)
            CHECK_EQ(sl_xform_snap(f, snap), SL_OK);
        for (const Shot& shot : shots) {
            sl_instance_section s[3]{};
            for (sl_instance_section& section : s) {
                section.color = &shot.color;
                section.material = shot.material;
            }
            sl_instance_desc id = instance_desc(model, j, shot.id);
            id.sections = s;
            CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
        }
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    const uint64_t a = SL_ID(5, 0), b = SL_ID(6, 0);
    const sl_vec4 a_half = {0.5f, 0.5f, 0.0f, 1.0f}; // red to green
    const sl_vec4 b_half = {0.5f, 0.5f, 1.0f, 1.0f}; // blue to white
    sl_resolved_frame r;

    // Recorded the other way round, each blends with its own previous draws.
    record({{a, red, {0}}, {b, blue, {0}}});
    record({{b, white, {0}}, {a, green, {0}}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 6u);
    for (uint32_t s = 0; s < 3; ++s) {
        CHECK_EQ(blended(r, s), 1);
        CHECK_EQ(blended(r, 3 + s), 1);
        CHECK(same_color(r.draws[s].desc.color, b_half));
        CHECK(same_color(r.draws[3 + s].desc.color, a_half));
    }

    // A snapped joint snaps the draws it is first transform of, section 0's; another material blends nothing.
    record({{b, blue, {0}}, {a, red, other}}, SL_ID(1, 0));
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    const uint8_t snapped[6] = {0, 1, 1, 0, 0, 0};
    for (uint32_t d = 0; d < 6; ++d)
        CHECK_EQ(blended(r, d), snapped[d]);

    // An id given to two instances matches nothing, in its frame or the next.
    record({{a, white, {0}}, {a, white, {0}}, {b, white, {0}}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 9u);
    for (uint32_t d = 0; d < 9; ++d)
        CHECK_EQ(blended(r, d), d >= 6 ? 1 : 0);
    record({{a, red, {0}}, {b, red, {0}}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t d = 0; d < 6; ++d)
        CHECK_EQ(blended(r, d), d >= 3 ? 1 : 0);

    // A forgotten owner's instances match nothing.
    record({{a, white, {0}}, {b, white, {0}}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    CHECK_EQ(blended(r, 0), 1);
    CHECK_EQ(sl_owner_forget(5), SL_OK);
    record({{a, red, {0}}, {b, red, {0}}});
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t d = 0; d < 6; ++d)
        CHECK_EQ(blended(r, d), d >= 3 ? 1 : 0);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("an instance's id 0 is SL_ID(owner, n) with its own count, and outside owners it matches as plain draws") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const Figure fig;
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);
    struct Shot {
        uint64_t id;
        sl_vec4 color;
    };
    // Plain: section 0's draw before the instances. Owned: the instances under owner 9, after a transform and a
    // frame mesh of id 0 there.
    const auto record = [&](std::initializer_list<Shot> shots, bool owned, bool plain = false) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_xform j[3], mapped[3];
        set_joints(f, j);
        if (plain) {
            sl_draw_desc d[3];
            fig.draws(j, mapped, d);
            d[0].color = green;
            CHECK_EQ(sl_frame_draw(f, view, &d[0]), SL_OK);
        }
        if (owned) {
            sl_owner_begin(f, 9);
            const Mat34 world;
            CHECK(sl_xform_set(f, 0, &world, 0).id != 0);
            const sl_mesh_desc quad = quad_desc();
            CHECK(sl_frame_mesh(f, 0, &quad).id != 0);
        }
        for (const Shot& shot : shots) {
            sl_instance_section s[3]{};
            for (sl_instance_section& section : s)
                section.color = &shot.color;
            sl_instance_desc id = instance_desc(model, j, shot.id);
            id.sections = s;
            CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
        }
        if (owned)
            sl_owner_end(f);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    sl_resolved_frame r;

    // Under owner 9 the two instances are SL_ID(9, 0) and SL_ID(9, 1), whatever its transforms and frame meshes
    // took: given those ids outside it, in the other order, each blends with its own.
    record({{0, red}, {0, blue}}, true);
    record({{SL_ID(9, 1), white}, {SL_ID(9, 0), green}}, false);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 6u);
    for (uint32_t s = 0; s < 3; ++s) {
        CHECK_EQ(blended(r, s), 1);
        CHECK(same_color(r.draws[s].desc.color, {0.5f, 0.5f, 1.0f, 1.0f}));
        CHECK(same_color(r.draws[3 + s].desc.color, {0.5f, 0.5f, 0.0f, 1.0f}));
    }

    // Outside owners, id 0 is none: the draws match through their first transforms as plain draws do, so a plain
    // draw recorded first takes section 0's place among joint 0's draws.
    record({{0, red}}, false);
    record({{0, white}}, false, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 4u);
    const uint8_t plain[4] = {1, 0, 1, 1};
    for (uint32_t d = 0; d < 4; ++d)
        CHECK_EQ(blended(r, d), plain[d]);
    CHECK(same_color(r.draws[0].desc.color, {0.5f, 0.5f, 0.0f, 1.0f}));
    CHECK(same_color(r.draws[2].desc.color, {1.0f, 0.5f, 0.5f, 1.0f}));

    // The draws of an instance with an id are left out of that: a plain draw after one blends with nothing.
    record({{SL_ID(4, 0), red}}, false);
    record({{SL_ID(4, 0), white}}, false, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    const uint8_t apart[4] = {0, 1, 1, 1};
    for (uint32_t d = 0; d < 4; ++d)
        CHECK_EQ(blended(r, d), apart[d]);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("sl_owner_snap snaps the owner's transforms, frame meshes and instances, set before or after it") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const Figure fig;
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    // Joints SL_ID(1, n), then owner 9's two transforms, frame mesh and instance by its counts, then owner 10's
    // transform. With `snap`, sl_owner_snap(9) comes between owner 9's two transforms.
    const auto record = [&](float step, const sl_vec4& color, bool snap) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_xform j[3];
        set_joints(f, j);
        const Mat34 at = place(step, 0, 0);
        sl_owner_begin(f, 9);
        const sl_xform a = sl_xform_set(f, 0, &at, 0);
        if (snap)
            CHECK_EQ(sl_owner_snap(f, 9), SL_OK);
        const sl_xform b = sl_xform_set(f, 0, &at, 0);
        const sl_mesh_desc quad = quad_desc();
        const sl_mesh quad_mesh = sl_frame_mesh(f, 0, &quad);
        sl_instance_section s[3]{};
        for (sl_instance_section& section : s)
            section.color = &color;
        sl_instance_desc id = instance_desc(model, j);
        id.sections = s;
        CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK);
        sl_owner_end(f);
        const sl_xform c = sl_xform_set(f, SL_ID(10, 0), &at, 0);
        const sl_draw_desc da = draw_desc(mesh, material, &a, 1);
        const sl_draw_desc db = draw_desc(mesh, material, &b, 1);
        const sl_draw_desc dq = draw_desc(quad_mesh, material, &a, 1);
        const sl_draw_desc dc = draw_desc(mesh, material, &c, 1);
        CHECK_EQ(sl_frame_draw(f, view, &da), SL_OK);
        CHECK_EQ(sl_frame_draw(f, view, &db), SL_OK);
        CHECK_EQ(sl_frame_draw(f, view, &dq), SL_OK);
        CHECK_EQ(sl_frame_draw(f, view, &dc), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    sl_resolved_frame r;

    // Without the snap everything matches: the transforms and the frame mesh blend, and so do the instance's draws.
    record(0, red, false);
    record(1, white, false);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, 6u);
    REQUIRE_EQ(r.draw_count, 7u);
    REQUIRE_EQ(r.frame_mesh_count, 1u);
    for (uint32_t i = 0; i < 6; ++i)
        CHECK_EQ(r.snaps[i], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_NONE});
    for (uint32_t d = 0; d < 3; ++d)
        CHECK_EQ(blended(r, d), 1);

    // Owner 9 snapped after its first transform was set: all it has shows this frame, owner 10's still blends.
    record(2, red, true);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    for (uint32_t i = 0; i < 3; ++i)
        CHECK_EQ(r.snaps[i], uint8_t{SL_SNAP_NONE}); // the instance's joints, owner 1's
    CHECK_EQ(r.snaps[3], uint8_t{SL_SNAP_EXPLICIT});
    CHECK_EQ(r.snaps[4], uint8_t{SL_SNAP_EXPLICIT});
    CHECK_EQ(r.snaps[5], uint8_t{SL_SNAP_NONE});
    CHECK_EQ(r.snap_counts[SL_SNAP_EXPLICIT], 2u);
    CHECK_EQ(r.frame_mesh_snaps[0], uint8_t{SL_SNAP_EXPLICIT});
    for (uint32_t d = 0; d < 3; ++d)
        CHECK_EQ(blended(r, d), 0);
    CHECK(same(r.xforms[3], place(2, 0, 0)));
    CHECK_NEAR(r.xforms[5].m[0][3], 1.5, 1e-6);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("sl_owner_snap and sl_xform_snap share max_snaps") {
    sl_render_desc desc = Library::hashing();
    desc.max_snaps = 2;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    // One call of each, then either is refused; the next frame starts again.
    for (const bool owner_last : {false, true}) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        CHECK_EQ(sl_owner_snap(f, 3), SL_OK);
        CHECK_EQ(sl_xform_snap(f, SL_ID(4, 0)), SL_OK);
        const uint64_t overflows = stats().overflows;
        CHECK_EQ(owner_last ? sl_owner_snap(f, 5) : sl_xform_snap(f, SL_ID(5, 0)), SL_ERROR_BUSY);
        CHECK_EQ(stats().overflows, overflows + 1);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    }
    CHECK_EQ(sl_owner_snap(nullptr, 3), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().overflows, 2u);
}

TEST_CASE("the snap distance applies only to transforms that place a draw") {
    sl_render_desc desc = Library::hashing();
    desc.snap_distance = 10.0f;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    // Each transform moves 50 a frame: a light's, a texture matrix, one no draw uses, one of a draw's, and the root
    // of a joint a draw uses, which moves with it.
    const auto record = [&](float step) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = perspective_view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 at = place(step * 50, 0, 0);
        sl_light_desc ld{};
        ld.xform = sl_xform_set(f, SL_ID(1, 0), &at, 0);
        const sl_light light = sl_frame_light(f, &ld);
        const sl_xform texture = sl_xform_set(f, SL_ID(1, 1), &at, 0);
        sl_xform_set(f, SL_ID(1, 2), &at, 0);
        const sl_xform placed = sl_xform_set(f, SL_ID(1, 3), &at, 0);
        const sl_xform root = sl_xform_set(f, SL_ID(1, 4), &at, 0);
        const Mat34 above = place(step * 50, 1, 0);
        const sl_xform joint = sl_xform_set_joint(f, SL_ID(1, 5), &above, root, 0);
        sl_draw_desc d = draw_desc(mesh, material, &placed, 1);
        d.texture_xforms = &texture;
        d.texture_xform_count = 1;
        d.lights = &light;
        d.light_count = 1;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        const sl_draw_desc by_joint = draw_desc(mesh, material, &joint, 1);
        CHECK_EQ(sl_frame_draw(f, view, &by_joint), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    record(0);
    record(1);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, 6u);
    const uint8_t causes[6] = {SL_SNAP_NONE,     SL_SNAP_NONE,     SL_SNAP_NONE,
                               SL_SNAP_DISTANCE, SL_SNAP_DISTANCE, SL_SNAP_NONE};
    for (uint32_t i = 0; i < 6; ++i)
        CHECK_EQ(r.snaps[i], causes[i]);
    for (uint32_t i = 0; i < 3; ++i)
        CHECK_NEAR(r.xforms[i].m[0][3], 25.0, 1e-5);
    CHECK_NEAR(r.xforms[3].m[0][3], 50.0, 1e-5);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("the snap distance applies only in perspective views") {
    sl_render_desc desc = Library::hashing();
    desc.snap_distance = 10.0f;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    // Each transform moves 50 a frame: one placing a draw in an orthographic view, one placing a draw in a
    // perspective view, and one placing a draw in each.
    const auto record = [&](float step) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc od = view_desc();
        const sl_view ortho = sl_frame_view(f, &od);
        const sl_view_desc pd = perspective_view_desc();
        const sl_view perspective = sl_frame_view(f, &pd);
        const Mat34 at = place(step * 50, 0, 0);
        const sl_xform flat = sl_xform_set(f, SL_ID(1, 0), &at, 0);
        const sl_xform deep = sl_xform_set(f, SL_ID(1, 1), &at, 0);
        const sl_xform both = sl_xform_set(f, SL_ID(1, 2), &at, 0);
        const sl_draw_desc a = draw_desc(mesh, material, &flat, 1);
        CHECK_EQ(sl_frame_draw(f, ortho, &a), SL_OK);
        const sl_draw_desc b = draw_desc(mesh, material, &deep, 1);
        CHECK_EQ(sl_frame_draw(f, perspective, &b), SL_OK);
        const sl_draw_desc c = draw_desc(mesh, material, &both, 1);
        CHECK_EQ(sl_frame_draw(f, ortho, &c), SL_OK);
        CHECK_EQ(sl_frame_draw(f, perspective, &c), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    record(0);
    record(1);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, 3u);
    CHECK_EQ(r.snaps[0], SL_SNAP_NONE);
    CHECK_EQ(r.snaps[1], SL_SNAP_DISTANCE);
    CHECK_EQ(r.snaps[2], SL_SNAP_DISTANCE);
    CHECK_NEAR(r.xforms[0].m[0][3], 25.0, 1e-5);
    CHECK_NEAR(r.xforms[1].m[0][3], 50.0, 1e-5);
    CHECK_NEAR(r.xforms[2].m[0][3], 50.0, 1e-5);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("an orthographic view cuts by turns alone") {
    sl_render_desc desc = Library::hashing();
    desc.snap_distance = 10.0f;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    // Eight transforms, each placing a draw in an orthographic view, moving 50 a frame and turning by `turn`.
    constexpr uint32_t count = 8;
    const auto record = [&](float step, float turn) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        for (uint32_t i = 0; i < count; ++i) {
            const Mat34 at = place(step * 50 + static_cast<float>(i), 0, 0, turn);
            const sl_xform x = sl_xform_set(f, SL_ID(2, i), &at, 0);
            const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
            CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        }
        CHECK_EQ(sl_frame_submit(f), SL_OK);
    };
    // All of them moving far in a frame: no cut, and each blends.
    record(0, 0);
    record(1, 0);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, count);
    for (uint32_t i = 0; i < count; ++i) {
        CHECK_EQ(r.snaps[i], SL_SNAP_NONE);
        CHECK_NEAR(r.xforms[i].m[0][3], 25.0 + i, 1e-4);
    }
    // All of them turning past 90 degrees in a frame: a cut nobody marked.
    record(1, 2.0f);
    REQUIRE_EQ(sl_render_present_resolved(0.5f, &r), SL_OK);
    REQUIRE_EQ(r.xform_count, count);
    for (uint32_t i = 0; i < count; ++i)
        CHECK_EQ(r.snaps[i], SL_SNAP_AUTO_CUT);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("models refuse what they cannot draw, instances what sl_frame_draw refuses, and nothing is half recorded") {
    sl_model_section section{};
    section.material = sl_material{1};
    const sl_mesh mesh{1};
    sl_model_desc good{};
    good.meshes = &mesh;
    good.mesh_count = 1;
    good.sections = &section;
    good.section_count = 1;
    good.joint_count = 1;
    CHECK_EQ(sl_model_create(&good).id, 0u); // the module is stopped

    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const uint32_t joint = 0, past = 1;
    sl_texture_binding bound[SL_DRAW_MAX_TEXTURES + 1] = {};
    for (uint32_t k = 0; k < 10; ++k) {
        sl_model_desc desc = good;
        sl_model_section s = section;
        desc.sections = &s;
        switch (k) {
        case 0: desc.mesh_count = 0; break;
        case 1: desc.meshes = nullptr; break;
        case 2: desc.section_count = 0; break;
        case 3: desc.sections = nullptr; break;
        case 4:
            s.mesh = 1; // past mesh_count
            break;
        case 5: desc.joint_count = 0; break;
        case 6:
            s.joints = &past;
            s.joint_count = 1;
            break;
        case 7: s.joint_count = 1; break;
        case 8:
            s.textures = bound;
            s.texture_count = SL_DRAW_MAX_TEXTURES + 1;
            break;
        default: s.texture_count = 1; break;
        }
        CHECK_EQ(sl_model_create(&desc).id, 0u);
    }
    CHECK_EQ(sl_model_create(nullptr).id, 0u);
    section.joints = &joint;
    section.joint_count = 1;
    CHECK(sl_model_create(&good).id != 0); // the same with a joint map that fits
    CHECK_EQ(stats().models, 1u);
    CHECK_EQ(stats().problems, 0u);

    const Figure fig;
    const sl_model model = fig.create(), released = fig.create();
    REQUIRE(model.id != 0);
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_xform j[3];
    set_joints(f, j);
    sl_model_release(released);
    const sl_xform zero[3] = {{0}, j[1], j[2]}, stranger[3] = {j[0], {9}, j[2]};
    const sl_xform matrices[2 * SL_COMBINER_MAX_TEXGENS + 1] = {};
    const sl_light lights[SL_COMBINER_MAX_LIGHTS + 1] = {};
    const sl_xform bad_matrix = {9};
    const sl_light bad_light = {1};
    constexpr uint32_t refusals = 17;
    for (uint32_t k = 0; k < refusals; ++k) {
        sl_instance_desc desc = instance_desc(model, j);
        sl_instance_section s[3]{};
        desc.sections = s;
        sl_view in = view;
        switch (k) {
        case 0: in = sl_view{0}; break;
        case 1: in = sl_view{2}; break;
        case 2: desc.model = sl_model{0}; break;
        case 3:
            desc.model = sl_model{model.id + (1u << 20)}; // stale: another generation
            break;
        case 4: desc.model = released; break;
        case 5: desc.joint_count = 2; break;
        case 6: desc.joints = nullptr; break;
        case 7: desc.joints = zero; break;
        case 8: desc.joints = stranger; break;
        case 9:
            s[2].textures = bound;
            s[2].texture_count = SL_DRAW_MAX_TEXTURES + 1;
            break;
        case 10: s[2].texture_count = 1; break;
        case 11:
            s[1].texture_xforms = matrices;
            s[1].texture_xform_count = 2 * SL_COMBINER_MAX_TEXGENS + 1;
            break;
        case 12: s[1].texture_xform_count = 1; break;
        case 13:
            s[1].texture_xforms = &bad_matrix;
            s[1].texture_xform_count = 1;
            break;
        case 14:
            s[0].lights = lights;
            s[0].light_count = SL_COMBINER_MAX_LIGHTS + 1;
            break;
        case 15: s[0].light_count = 1; break;
        default:
            s[0].lights = &bad_light;
            s[0].light_count = 1;
            break;
        }
        CHECK_EQ(sl_frame_instance(f, in, &desc), SL_ERROR_INVALID_ARGUMENT);
    }
    const sl_instance_desc fine = instance_desc(model, j);
    CHECK_EQ(sl_frame_instance(f, view, nullptr), SL_ERROR_INVALID_ARGUMENT); // not counted, as sl_frame_draw's
    CHECK_EQ(sl_frame_instance(nullptr, view, &fine), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(stats().problems, refusals + 1);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(sl_frame_instance(f, view, &fine), SL_ERROR_INVALID_ARGUMENT); // the frame is spent
    CHECK_EQ(stats().problems, refusals + 2);
    CHECK_EQ(stats().overflows, 0u);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    CHECK_EQ(r.draw_count, 0u);
}

TEST_CASE("an instance that does not fit the frame's draws records nothing; past the reference lists they grow") {
    // The figure takes 3 draws, 6 transform references and 1 texture reference: once leaves 2 draws, and 6, 2 and 1
    // of the lists as they start.
    sl_render_desc desc = Library::hashing();
    desc.max_draws = 5;
    desc.max_xform_refs = 12;
    desc.max_texture_refs = 3;
    desc.max_light_refs = 1;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const Figure fig;
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);
    const sl_xform identity[4] = {};
    const sl_texture_binding textures[3] = {fig.texture, fig.texture, fig.texture};
    const sl_light lights[2] = {{0}, {0}};

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_xform j[3];
    set_joints(f, j);
    const sl_instance_desc whole = instance_desc(model, j);
    CHECK_EQ(sl_frame_instance(f, view, &whole), SL_OK);
    CHECK_EQ(sl_frame_instance(f, view, &whole), SL_ERROR_BUSY); // 3 draws, 2 left
    CHECK_EQ(stats().overflows, 1u);
    // Section 0 alone, with more than is left of each list: the lists grow, and the third finds the draws full.
    for (uint32_t k = 0; k < 3; ++k) {
        sl_instance_section s[3]{};
        s[1].flags = s[2].flags = SL_INSTANCE_SECTION_SKIP;
        if (k == 0) {
            s[0].texture_xforms = identity; // 3 + 4 transforms
            s[0].texture_xform_count = 4;
        } else {
            s[0].textures = textures;
            s[0].texture_count = 3;
            s[0].lights = lights;
            s[0].light_count = 2;
        }
        sl_instance_desc one = whole;
        one.sections = s;
        CHECK_EQ(sl_frame_instance(f, view, &one), k < 2 ? SL_OK : SL_ERROR_BUSY);
    }
    CHECK_EQ(stats().overflows, 2u);
    CHECK_EQ(stats().problems, 0u);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    sl_resolved_frame r;
    REQUIRE_EQ(sl_render_present_resolved(1.0f, &r), SL_OK);
    REQUIRE_EQ(r.draw_count, 5u);
    // The whole's draws kept their references through the lists' moves.
    REQUIRE_EQ(r.draws[0].desc.xform_count, 3u);
    CHECK_EQ(r.draws[0].desc.xforms[2].id, sl_frame_number(j[2].id));
    REQUIRE_EQ(r.draws[1].desc.xform_count, 2u);
    CHECK_EQ(r.draws[1].desc.xforms[0].id, sl_frame_number(j[2].id));
    CHECK_EQ(r.draws[1].desc.xforms[1].id, sl_frame_number(j[0].id));
    for (uint32_t i : {0u, 3u, 4u}) {
        REQUIRE(r.draws[i].desc.texture_count >= 1u);
        CHECK_EQ(r.draws[i].desc.textures[0].texture.id, fig.texture.texture.id);
    }
    CHECK_EQ(r.draws[3].desc.texture_xform_count, 4u);
    CHECK_EQ(r.draws[4].desc.texture_count, 3u);
    CHECK_EQ(r.draws[4].desc.light_count, 2u);
}

TEST_CASE("models count until a released one is destroyed, within max_models") {
    sl_render_desc desc = Library::hashing();
    desc.max_models = 1;
    Library lib(desc);
    REQUIRE_EQ(lib.started(), SL_OK);
    const Figure fig;
    const uint64_t id = SL_ID(1, 0);
    const Mat34 world;
    CHECK_EQ(stats().models, 0u);
    const sl_model model = fig.create();
    REQUIRE(model.id != 0);
    CHECK_EQ(stats().models, 1u);
    CHECK_EQ(fig.create().id, 0u); // max_models

    // Released while a frame records an instance of it: that frame may still use it.
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_xform j[3];
    set_joints(f, j);
    const sl_instance_desc instance = instance_desc(model, j);
    CHECK_EQ(sl_frame_instance(f, view, &instance), SL_OK);
    sl_model_release(model);
    sl_model_release(model);             // twice is harmless
    CHECK_EQ(sl_frame_submit(f), SL_OK); // frame 1
    CHECK_EQ(stats().models, 1u);
    CHECK_EQ(stats().pending_releases, 1u);
    CHECK_EQ(fig.create().id, 0u); // pending release still counts

    // As the release of a mesh: frame 1 is held until the presenter lets go of it.
    submit_frame(fig.a, fig.material, &id, &world, 1); // frame 2
    REQUIRE_EQ(sl_render_present(0.5f), SL_OK);        // holds frames 1 and 2
    submit_frame(fig.a, fig.material, &id, &world, 1); // frame 3
    submit_frame(fig.a, fig.material, &id, &world, 1); // frame 4
    CHECK_EQ(stats().models, 1u);
    REQUIRE_EQ(sl_render_present(0.5f), SL_OK);        // lets go of 1 and 2
    submit_frame(fig.a, fig.material, &id, &world, 1); // frame 5: its begin destroys the model
    CHECK_EQ(stats().models, 0u);
    CHECK_EQ(stats().pending_releases, 0u);
    CHECK(fig.create().id != 0);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("a frame's hash covers its instance draws' ids, models and sections, and only when it has some") {
    // In a fresh library, so the handles come out the same: the figure's draws recorded plain, plain after a model
    // exists, or as an instance with the given id.
    enum Kind { plain, plain_with_model, instance };
    const auto record = [](Kind kind, uint64_t id = 0) {
        Library lib;
        REQUIRE_EQ(lib.started(), SL_OK);
        const Figure fig;
        const sl_model model = kind == plain ? sl_model{0} : fig.create();
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_xform j[3], mapped[3];
        set_joints(f, j);
        if (kind == instance) {
            const sl_instance_desc desc = instance_desc(model, j, id);
            CHECK_EQ(sl_frame_instance(f, view, &desc), SL_OK);
        } else {
            sl_draw_desc d[3];
            fig.draws(j, mapped, d);
            for (const sl_draw_desc& draw : d)
                CHECK_EQ(sl_frame_draw(f, view, &draw), SL_OK);
        }
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        CHECK_EQ(stats().problems, 0u);
        return sl_render_frame_hash();
    };
    const uint64_t before = record(plain);
    CHECK(before != 0);
    CHECK_EQ(record(plain_with_model), before);
    const uint64_t with = record(instance, SL_ID(3, 0));
    CHECK(with != before); // the same draws, with their instance's
    CHECK(record(instance, SL_ID(3, 1)) != with);
    CHECK(record(instance) != with);
    CHECK(record(instance) != before); // an instance without an id still has its model and sections
    // Pinned: a change to the encoding changes it on purpose.
    CHECK_EQ(with, 0xf577ac40c25bc22bull);
}

TEST_CASE("frame hashes cover the recorded values and nothing else, the same on every host") {
    auto record = [](float x, bool reverse_snaps, bool joint = true, sl_anchor anchor = SL_ANCHOR_LEFT) {
        const sl_mesh mesh = make_mesh();
        const sl_material material = make_material();
        const sl_texture copy_target = make_copy_target(64, 64);
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        sl_view_desc vd = view_desc(5);
        vd.flags = SL_VIEW_CLEAR_COLOR | SL_VIEW_CLEAR_DEPTH;
        vd.clear_color = {0.25f, 0.5f, 0.75f, 1.0f};
        vd.clear_depth = 1.0f;
        vd.scissor = {-4, 8, 100, 50};
        vd.anchor = SL_ANCHOR_STRETCH;
        const sl_view view = sl_frame_view(f, &vd);
        sl_owner_begin(f, 1);
        // Literals only, no sin or cos: the inputs must be the same on every host too.
        const Mat34 a(0.6f, 0.0f, 0.8f, x, 0.0f, 1.0f, 0.0f, 2.0f, -0.8f, 0.0f, 0.6f, 3.0f);
        const Mat34 b = Mat34::from_scale({1, 2, 3});
        sl_xform xs[2];
        xs[0] = sl_xform_set(f, 0, &a, 0);
        xs[1] = joint ? sl_xform_set_joint(f, 0, &b, xs[0], SL_XFORM_LERP) : sl_xform_set(f, 0, &b, SL_XFORM_LERP);
        sl_owner_end(f);
        sl_light_desc ld{};
        ld.xform = xs[0];
        ld.color[0] = 200;
        ld.color[3] = 255;
        ld.angle_attenuation[0] = 1.0f;
        ld.distance_attenuation[1] = 0.5f;
        const sl_light light = sl_frame_light(f, &ld);
        sl_draw_desc d = draw_desc(mesh, material, xs, 2);
        d.lights = &light;
        d.light_count = 1;
        d.range = {6, 12};
        d.cls = SL_DRAW_CLASS_CHARACTER;
        d.flags = SL_DRAW_LIT | SL_DRAW_CASTS_SHADOWS;
        d.anchor = anchor;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        d.xform_count = 1;
        d.color = {0.5f, 0, 0, 1};
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        sl_copy_desc c = copy_desc(view, copy_target);
        c.source = {16, 32, 64, 48};
        c.format = SL_COPY_RGB5A3;
        c.flags = SL_COPY_FLAG_HALF | SL_COPY_FLAG_FILTER | SL_COPY_FLAG_CLEAR_COLOR;
        c.filter[0] = 10;
        c.filter[1] = 44;
        c.filter[2] = 10;
        c.gamma = 1.7f;
        c.clear_color = {0.0f, 0.25f, 0.5f, 1.0f};
        c.clear_depth = 0.5f;
        CHECK_EQ(sl_frame_copy(f, &c), SL_OK);
        CHECK_EQ(sl_xform_snap(f, reverse_snaps ? SL_ID(1, 1) : SL_ID(1, 0)), SL_OK);
        CHECK_EQ(sl_xform_snap(f, reverse_snaps ? SL_ID(1, 0) : SL_ID(1, 1)), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        CHECK_EQ(stats().problems, 0u);
        return sl_render_frame_hash();
    };
    uint64_t first, again, reversed, moved, unjointed, reanchored;
    {
        Library lib;
        REQUIRE_EQ(lib.started(), SL_OK);
        CHECK_EQ(sl_render_frame_hash(), 0u);
        first = record(1.0f, false);
    }
    {
        // Fresh, so the handles come out the same.
        Library lib;
        again = record(1.0f, false);
    }
    {
        Library lib;
        reversed = record(1.0f, true);
    }
    {
        Library lib;
        moved = record(std::nextafter(1.0f, 2.0f), false);
    }
    {
        Library lib;
        unjointed = record(1.0f, false, false);
    }
    {
        Library lib;
        reanchored = record(1.0f, false, true, SL_ANCHOR_RIGHT);
    }
    // Pinned: a change to the encoding changes it on purpose, with hash_seed in null_sink.cpp.
    constexpr uint64_t expected = 0x4964758af87a2bb1ull;
    CHECK_EQ(first, expected);
    CHECK_EQ(again, first);
    CHECK_EQ(reversed, first); // snaps are a set
    CHECK(moved != first);     // one bit of one float
    CHECK(unjointed != first); // a joint's root
    CHECK(reanchored != first);
    {
        Library lib(sl_render_desc{});
        (void)record(1.0f, false);
        CHECK_EQ(sl_render_frame_hash(), 0u); // hashing is off
    }
}

TEST_CASE("the hash is unchanged without owner snaps, and covers them with") {
    // One draw by owner 3's transform, with these owner snaps after it.
    auto record = [](std::initializer_list<uint64_t> owners) {
        Library lib;
        REQUIRE_EQ(lib.started(), SL_OK);
        const sl_mesh mesh = make_mesh();
        const sl_material material = make_material();
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        sl_owner_begin(f, 3);
        const Mat34 at(0.6f, 0.0f, 0.8f, 1.0f, 0.0f, 1.0f, 0.0f, 2.0f, -0.8f, 0.0f, 0.6f, 3.0f);
        const sl_xform x = sl_xform_set(f, 0, &at, 0);
        sl_owner_end(f);
        const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        for (const uint64_t owner : owners)
            CHECK_EQ(sl_owner_snap(f, owner), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        CHECK_EQ(stats().problems, 0u);
        return sl_render_frame_hash();
    };
    // Pinned from before sl_owner_snap: a frame without owner snaps hashes as it did.
    constexpr uint64_t without = 0x3c5d8894d6270399ull;
    const uint64_t three = record({3}), four = record({4}), both = record({3, 4});
    CHECK_EQ(record({}), without);
    CHECK(three != without);
    CHECK(four != three);
    CHECK(both != three);
    CHECK(both != four);
    CHECK_EQ(record({4, 3}), both); // owner snaps are a set
}

TEST_CASE("each view draws in turn, order-independent runs grouped by state and the rest in place") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    const sl_texture texture = make_texture();
    REQUIRE(mesh.id);
    REQUIRE(material.id);
    REQUIRE(texture.id);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view a = sl_frame_view(f, &vd), b = sl_frame_view(f, &vd);
    const Mat34 world = place(0, 0, 0), elsewhere = place(4, 0, 0);
    const sl_xform x = sl_xform_set(f, 0, &world, 0), y = sl_xform_set(f, 0, &elsewhere, 0);
    const sl_texture_binding bound = binding(texture);
    sl_light_desc ld{};
    ld.xform = x;
    const sl_light light = sl_frame_light(f, &ld);

    // Kinds of draw: x and y are one state, as transforms and anchors never part a batch; the others each differ
    // in one field from x.
    enum Kind : uint32_t { kx, ky, kcolor, ktexture, kflag, klight };
    auto record = [&](sl_view view, Kind kind, uint32_t flags) {
        sl_draw_desc d = draw_desc(mesh, material, kind == ky ? &y : &x, 1);
        d.flags = flags | (kind == kflag ? SL_DRAW_LIT : 0u);
        if (kind == ky)
            d.anchor = SL_ANCHOR_LEFT;
        if (kind == kcolor)
            d.color.x = 0.5f;
        if (kind == ktexture) {
            d.textures = &bound;
            d.texture_count = 1;
        }
        if (kind == klight) {
            d.lights = &light;
            d.light_count = 1;
        }
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    };
    const uint32_t oi = SL_DRAW_ORDER_INDEPENDENT;
    record(b, kx, oi);       // 0
    record(a, kx, 0);        // 1
    record(a, kx, oi);       // 2: a run of 2 to 8 in view a, with view b's draws recorded between
    record(a, kcolor, oi);   // 3
    record(b, kx, 0);        // 4
    record(a, ky, oi);       // 5
    record(a, ktexture, oi); // 6
    record(a, kflag, oi);    // 7
    record(a, klight, oi);   // 8
    record(a, kx, oi);       // 9
    record(a, kx, 0);        // 10: ends the run, so 11 is a run of its own
    record(a, ky, oi);       // 11
    record(b, kx, oi);       // 12
    REQUIRE_EQ(sl_frame_submit(f), SL_OK);
    REQUIRE_EQ(sl_render_present(1.0f), SL_OK); // which waits for the frame to be prepared

    REQUIRE_EQ(f->view_first[0], 0u);
    REQUIRE_EQ(f->view_first[1], 10u);
    REQUIRE_EQ(f->view_first[2], 13u);
    const uint32_t* order = f->order.data();
    const uint32_t* batch = f->batch.data();
    // In place around the run, and the run's draws all within it.
    CHECK_EQ(order[0], 1u);
    CHECK_EQ(batch[0], 1u);
    CHECK_EQ(order[8], 10u);
    CHECK_EQ(batch[8], 1u);
    CHECK_EQ(order[9], 11u);
    CHECK_EQ(batch[9], 1u);
    uint32_t seen = 0;
    uint32_t k = 1;
    while (k < 8) {
        const uint32_t n = batch[k];
        REQUIRE(n >= 1);
        REQUIRE(k + n <= 8);
        for (uint32_t j = k; j < k + n; ++j)
            seen |= 1u << order[j];
        if (n > 1) {
            // Only x's state repeats: 2, 5 and 9, by index.
            REQUIRE_EQ(n, 3u);
            CHECK_EQ(order[k], 2u);
            CHECK_EQ(order[k + 1], 5u);
            CHECK_EQ(order[k + 2], 9u);
        }
        k += n;
    }
    CHECK_EQ(seen, 0b11'1110'1100u);
    // View b: an order-independent draw on each side of one in order, so three batches of one.
    const uint32_t in_b[3] = {0, 4, 12};
    for (uint32_t i = 0; i < 3; ++i) {
        CHECK_EQ(order[10 + i], in_b[i]);
        CHECK_EQ(batch[10 + i], 1u);
    }
}

TEST_CASE("an order-independent run's batches part where the frame classes its draws apart as the HUD's") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    REQUIRE(mesh.id);
    REQUIRE(material.id);
    using sonar::render::classes_want;
    using sonar::render::classes_want_effects;

    // Four draws of one state in a perspective view stretched to the window: the two anchored at its left edge are
    // the HUD's (classes.hpp, the anchored reason), the two at its centre the world's. An anchor alone never parts a
    // batch; a frame classed for the effects parts it there, as the GPU sink draws the HUD's at the effect point.
    auto batches = [&](bool classed) {
        classes_want(classes_want_effects, classed);
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        sl_view_desc vd = perspective_view_desc();
        vd.anchor = SL_ANCHOR_STRETCH;
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 at = place(0, 0, -4);
        const sl_xform x = sl_xform_set(f, 0, &at, 0);
        for (const sl_anchor anchor : {SL_ANCHOR_CENTER, SL_ANCHOR_CENTER, SL_ANCHOR_LEFT, SL_ANCHOR_LEFT}) {
            sl_draw_desc d = draw_desc(mesh, material, &x, 1);
            d.flags = SL_DRAW_ORDER_INDEPENDENT;
            d.anchor = anchor;
            CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        }
        REQUIRE_EQ(sl_frame_submit(f), SL_OK);
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK); // which waits for the frame to be prepared
        CHECK_EQ(stats().problems, 0u);
        // Each batch's size, and whether its draws are the HUD's.
        std::vector<std::pair<uint32_t, bool>> out;
        for (uint32_t k = 0; k < f->draw_count; k += f->batch[k]) {
            REQUIRE(f->batch[k] >= 1);
            const uint32_t n = f->batch[k];
            const bool hud = classed && f->classes[f->order[k]].cls == SL_DRAW_CLASS_HUD;
            for (uint32_t j = k; j < k + n && classed; ++j)
                CHECK_EQ(f->classes[f->order[j]].cls == SL_DRAW_CLASS_HUD, hud);
            out.emplace_back(n, hud);
        }
        return out;
    };
    const auto unclassed = batches(false);
    REQUIRE_EQ(unclassed.size(), size_t{1});
    CHECK_EQ(unclassed[0].first, 4u);
    const auto classed = batches(true);
    classes_want(classes_want_effects, false);
    REQUIRE_EQ(classed.size(), size_t{2});
    CHECK_EQ(classed[0].first, 2u);
    CHECK_EQ(classed[1].first, 2u);
    CHECK(classed[0].second != classed[1].second);
}

TEST_CASE(
    "an order-independent run is grouped by material and textures, the groups in the order of their first draws") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material ma = make_material(), mb = make_material(), mc = make_material();
    const sl_texture t1 = make_texture(), t2 = make_texture();
    REQUIRE(mesh.id);
    REQUIRE(ma.id);
    REQUIRE(mb.id);
    REQUIRE(mc.id);
    REQUIRE(t1.id);
    REQUIRE(t2.id);
    REQUIRE((ma.id != mb.id && mb.id != mc.id && ma.id != mc.id));

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    const Mat34 world = place(0, 0, 0), elsewhere = place(4, 0, 0);
    const sl_xform x = sl_xform_set(f, 0, &world, 0), y = sl_xform_set(f, 0, &elsewhere, 0);
    const sl_texture_binding b1 = binding(t1), b2 = binding(t2);
    // A draw of a material, with a texture or none, at x or y, which never part a batch, or in another color.
    auto record = [&](sl_material material, const sl_texture_binding* texture, bool at_y, bool colored) {
        sl_draw_desc d = draw_desc(mesh, material, at_y ? &y : &x, 1);
        d.flags = SL_DRAW_ORDER_INDEPENDENT;
        d.textures = texture;
        d.texture_count = texture ? 1 : 0;
        if (colored)
            d.color.x = 0.5f;
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
    };
    // Four groups, interleaved: B (0, 4, 6), A with t1 (1, 3, 8), C (2, 7), A with t2 (5).
    record(mb, nullptr, false, false); // 0
    record(ma, &b1, false, false);     // 1
    record(mc, nullptr, false, false); // 2
    record(ma, &b1, true, false);      // 3: one state with 1
    record(mb, nullptr, false, true);  // 4
    record(ma, &b2, false, false);     // 5: A, but another texture
    record(mb, nullptr, true, false);  // 6: one state with 0
    record(mc, nullptr, true, false);  // 7: one state with 2
    record(ma, &b1, false, true);      // 8
    REQUIRE_EQ(sl_frame_submit(f), SL_OK);
    REQUIRE_EQ(sl_render_present(1.0f), SL_OK); // which waits for the frame to be prepared
    CHECK_EQ(stats().problems, 0u);

    REQUIRE_EQ(f->view_first[1], 9u);
    const uint32_t* order = f->order.data();
    const uint32_t* batch = f->batch.data();
    // Each group's draws at its place: the draws of one state a batch, by index, and the group's other draw on its
    // own, before or after it as their states' hashes fall.
    struct Group {
        uint32_t first, size, pair[2], single;
    };
    const Group groups[4] = {{0, 3, {0, 6}, 4}, {3, 3, {1, 3}, 8}, {6, 2, {2, 7}, UINT32_MAX}, {8, 1, {5, 5}, 5}};
    for (const Group& g : groups) {
        uint32_t k = g.first;
        if (g.size == 1) {
            CHECK_EQ(order[k], g.single);
            CHECK_EQ(batch[k], 1u);
            continue;
        }
        if (g.size == 3 && order[k] == g.single) {
            CHECK_EQ(batch[k], 1u);
            ++k;
        }
        CHECK_EQ(order[k], g.pair[0]);
        CHECK_EQ(order[k + 1], g.pair[1]);
        CHECK_EQ(batch[k], 2u);
        k += 2;
        if (g.size == 3 && k < g.first + g.size) {
            CHECK_EQ(order[k], g.single);
            CHECK_EQ(batch[k], 1u);
        }
    }
}

namespace {

using sonar::render::Renderer;

// What one renderer draws with, made in the same order in each, so that their handles are the same.
struct MemoResources {
    sl_mesh mesh{};
    sl_material ma{}, mb{};
    sl_model model{};

    explicit MemoResources(Renderer& r) {
        mesh = r.mesh_create(cube_desc());
        sl_material_desc material{};
        material.debug_name = "a";
        ma = r.material_create(material);
        material.debug_name = "b";
        mb = r.material_create(material);
        sl_model_section s[2]{};
        s[0].range = {0, 36};
        s[0].material = ma;
        s[1].range = {0, 6};
        s[1].material = mb;
        sl_model_desc desc{};
        desc.meshes = &mesh;
        desc.mesh_count = 1;
        desc.sections = s;
        desc.section_count = 2;
        desc.joint_count = 1;
        desc.debug_name = "two sections";
        model = r.model_create(desc);
    }
};

std::unique_ptr<Renderer> memo_renderer() {
    sl_render_desc desc{};
    desc.max_views = 4;
    desc.max_draws = 32;
    desc.max_xforms = 16;
    desc.max_frame_meshes = 4;
    desc.max_frame_mesh_bytes = 1024;
    auto r = std::make_unique<Renderer>();
    REQUIRE_EQ(r->init(desc), SL_OK);
    return r;
}

// Frame k of a run, each changed from the one before it as follows:
//   1: not at all;
//   2: its frame meshes given in the other order, and a transform with no id added;
//   3: transform 1 moved, and the frame prepared while another preparation has taken the memo;
//   4: the root turned, its joint's world the same, and a draw's color changed within an order-independent run;
//   5: transforms 0 and 1 set in the other order, and the root's world one that cannot be inverted;
//   6: the root turned again, and an instance added whose id sorts first;
//   7: the views' boundary moved, each place's draw, order independence, material and state the same.
constexpr uint32_t memo_frames = 8;

sonar::render::Frame* record_memo_frame(Renderer& r, const MemoResources& res, uint32_t k) {
    sonar::render::Frame* f = r.frame_begin();
    REQUIRE(f);
    const sl_view a = r.frame_view(f, perspective_view_desc(1)), b = r.frame_view(f, view_desc(2));
    const Mat34 at0 = place(0, 0, 0), at1 = place(k >= 3 ? 2.0f : 1.0f, 0, 0), joint = place(1, 2, 3);
    sl_mat34 root = place(0, 0, 0, k == 4 ? 0.5f : k >= 6 ? 1.0f : 0.0f);
    if (k == 5)
        root = sl_mat34{};
    sl_xform t0{}, t1{};
    if (k == 5) {
        t1 = r.xform_set(f, SL_ID(1, 1), at1, 0);
        t0 = r.xform_set(f, SL_ID(1, 0), at0, 0);
    } else {
        t0 = r.xform_set(f, SL_ID(1, 0), at0, 0);
        t1 = r.xform_set(f, SL_ID(1, 1), at1, 0);
    }
    const sl_xform rx = r.xform_set(f, SL_ID(2, 0), root, 0);
    const sl_xform jx = r.xform_set(f, SL_ID(2, 1), joint, 0, rx);
    if (k >= 2)
        (void)r.xform_set(f, 0, at1, 0);
    const sl_mesh m0 = r.frame_mesh(f, k == 2 ? SL_ID(3, 1) : SL_ID(3, 0), quad_desc());
    const sl_mesh m1 = r.frame_mesh(f, k == 2 ? SL_ID(3, 0) : SL_ID(3, 1), quad_desc());

    CHECK_EQ(r.draw(f, a, draw_desc(m0, res.ma, &t0, 1)), SL_OK);
    sl_instance_desc in{};
    in.model = res.model;
    in.joints = &jx;
    in.joint_count = 1;
    if (k >= 6) {
        in.id = SL_ID(4, 0);
        CHECK_EQ(r.instance(f, a, in), SL_OK);
    }
    in.id = SL_ID(4, 1);
    CHECK_EQ(r.instance(f, a, in), SL_OK);
    // Five order-independent draws, the first three in view a and the rest in view b, or two and three in frame 7.
    const sl_material materials[5] = {res.mb, res.ma, res.mb, res.ma, res.mb};
    for (uint32_t i = 0; i < 5; ++i) {
        sl_draw_desc d = draw_desc(res.mesh, materials[i], i % 2 ? &jx : &t1, 1);
        d.flags = SL_DRAW_ORDER_INDEPENDENT;
        if (i == 1 && k >= 4)
            d.color.x = 0.5f;
        CHECK_EQ(r.draw(f, i < (k == 7 ? 2u : 3u) ? a : b, d), SL_OK);
    }
    CHECK_EQ(r.draw(f, b, draw_desc(m1, res.ma, &t1, 1)), SL_OK);
    return f;
}

// What a frame's preparation derives from its records, copied out of the frame.
struct Prepared {
    std::vector<sonar::Trs> trs, local; // local: a default Trs where no root is left
    std::vector<uint32_t> roots, view_first, order, batches;
    std::vector<sonar::render::IdIndex> sorted, mesh_sorted;
    std::vector<sonar::render::InstanceKey> instances;
    std::vector<uint8_t> causes, places, mesh_causes;
};

Prepared prepared(const sonar::render::Frame& f) {
    Prepared p;
    for (uint32_t i = 0; i < f.xform_count; ++i) {
        p.trs.push_back(f.trs[i]);
        p.roots.push_back(f.xforms[i].root);
        p.local.push_back(f.xforms[i].root ? f.local[i] : sonar::Trs{});
        p.causes.push_back(f.snap_cause[i]);
        p.places.push_back(f.places[i]);
    }
    p.sorted.assign(f.sorted.data(), f.sorted.data() + f.sorted_count);
    p.mesh_sorted.assign(f.mesh_sorted.data(), f.mesh_sorted.data() + f.mesh_sorted_count);
    p.mesh_causes.assign(f.mesh_snap_cause.data(), f.mesh_snap_cause.data() + f.mesh_count);
    p.instances.assign(f.instance_sorted.data(), f.instance_sorted.data() + f.instance_sorted_count);
    p.view_first.assign(f.view_first.data(), f.view_first.data() + f.view_count + 1);
    p.order.assign(f.order.data(), f.order.data() + f.draw_count);
    // Each batch's first place and length, where batch is set.
    for (uint32_t k = 0; k < f.draw_count; k += f.batch[k]) {
        REQUIRE(f.batch[k] >= 1);
        p.batches.push_back(k);
        p.batches.push_back(f.batch[k]);
    }
    return p;
}

static_assert(sizeof(sonar::Trs) == 10 * sizeof(float), "a Trs is its floats alone");

void check_same(const Prepared& a, const Prepared& b) {
    const auto same_trs = [](const sonar::Trs& x, const sonar::Trs& y) { return std::memcmp(&x, &y, sizeof x) == 0; };
    const auto same_id = [](const sonar::render::IdIndex& x, const sonar::render::IdIndex& y) {
        return x.id == y.id && x.index == y.index;
    };
    const auto same_instance = [](const sonar::render::InstanceKey& x, const sonar::render::InstanceKey& y) {
        return x.id == y.id && x.model == y.model && x.section == y.section && x.draw == y.draw &&
               x.repeated == y.repeated;
    };
    CHECK(std::equal(a.trs.begin(), a.trs.end(), b.trs.begin(), b.trs.end(), same_trs));
    CHECK(std::equal(a.local.begin(), a.local.end(), b.local.begin(), b.local.end(), same_trs));
    CHECK(a.roots == b.roots);
    CHECK(a.causes == b.causes);
    CHECK(a.places == b.places);
    CHECK(std::equal(a.sorted.begin(), a.sorted.end(), b.sorted.begin(), b.sorted.end(), same_id));
    CHECK(std::equal(a.mesh_sorted.begin(), a.mesh_sorted.end(), b.mesh_sorted.begin(), b.mesh_sorted.end(), same_id));
    CHECK(a.mesh_causes == b.mesh_causes);
    CHECK(std::equal(a.instances.begin(), a.instances.end(), b.instances.begin(), b.instances.end(), same_instance));
    CHECK(a.view_first == b.view_first);
    CHECK(a.order == b.order);
    CHECK(a.batches == b.batches);
}

} // namespace

TEST_CASE("a renderer prepares each frame the same as a second one that prepares that frame first, its memo empty") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const std::unique_ptr<Renderer> kept = memo_renderer();
    const MemoResources kept_resources(*kept);
    REQUIRE(kept_resources.model.id);
    std::vector<uint32_t> orders[memo_frames];
    for (uint32_t k = 0; k < memo_frames; ++k) {
        sonar::render::Frame* f = record_memo_frame(*kept, kept_resources, k);
        {
            std::unique_lock<std::mutex> taken(kept->memo_lock(), std::defer_lock);
            if (k == 3)
                taken.lock(); // as another preparation would: this one prepares without the memo
            REQUIRE_EQ(kept->submit(f), SL_OK);
            REQUIRE_EQ(kept->present(1.0f, nullptr), SL_OK); // which waits for the frame to be prepared
        }
        const Prepared with = prepared(*f);
        orders[k] = with.order;

        const std::unique_ptr<Renderer> fresh = memo_renderer();
        const MemoResources fresh_resources(*fresh);
        sonar::render::Frame* g = record_memo_frame(*fresh, fresh_resources, k);
        REQUIRE_EQ(fresh->submit(g), SL_OK);
        REQUIRE_EQ(fresh->present(1.0f, nullptr), SL_OK);
        check_same(with, prepared(*g));

        sl_render_stats s{};
        kept->stats(s);
        CHECK_EQ(s.problems, 0u);
    }
    // The views' boundary alone moved the order, by hand: in frame 6, draws 0 to 4 in place, view a's run (5, 6, 7)
    // of materials b, a, b grouped as 5, 7, 6, view b's run (8, 9) of a, b as it is, and 10; in frame 7, view a's run
    // (5, 6) as it is, and view b's (7, 8, 9) of b, a, b as 7, 9, 8.
    CHECK(orders[6] == std::vector<uint32_t>({0, 1, 2, 3, 4, 5, 7, 6, 8, 9, 10}));
    CHECK(orders[7] == std::vector<uint32_t>({0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10}));
}

TEST_CASE("recording, submitting and presenting allocate nothing after warm-up") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    auto frame = [&](uint32_t n) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        for (uint32_t i = 0; i < 200; ++i) {
            sl_owner_begin(f, i);
            const Mat34 m = place(static_cast<float>(n + i), 0, 0, 0.01f * static_cast<float>(n));
            const sl_xform x = sl_xform_set(f, 0, &m, 0);
            const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
            CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
            sl_owner_end(f);
        }
        if (n % 7 == 0)
            CHECK_EQ(sl_xform_snap(f, SL_ID(3, 0)), SL_OK);
        if (n % 11 == 0)
            CHECK_EQ(sl_owner_forget(4), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        CHECK_EQ(sl_render_present(0.25f), SL_OK);
        CHECK_EQ(sl_render_present(0.75f), SL_OK);
    };
    for (uint32_t n = 0; n < 8; ++n)
        frame(n);
    sl_mem_thread_reset();
    for (uint32_t n = 8; n < 108; ++n)
        frame(n);
    CHECK_EQ(sl_mem_thread_allocations(), uint64_t{0});
    CHECK_EQ(stats().problems, 0u);
    CHECK(sl_render_frame_hash() != 0);
}

TEST_CASE("the game thread records while the main thread presents, and neither waits") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    constexpr uint32_t frames = 3000;
    std::atomic<bool> done{false};
    std::atomic<uint32_t> game_failures{0};

    // Frame n puts its transform at x = n, so any image shows which frames it came from.
    std::thread game([&] {
        for (uint32_t n = 1; n <= frames; ++n) {
            sl_frame* f = sl_frame_begin();
            if (!f) {
                game_failures.fetch_add(1);
                continue;
            }
            const sl_view_desc vd = view_desc();
            const sl_view view = sl_frame_view(f, &vd);
            const Mat34 m = place(static_cast<float>(n), 0, 0);
            const sl_xform x = sl_xform_set(f, SL_ID(1, 0), &m, 0);
            const sl_draw_desc d = draw_desc(mesh, material, &x, 1);
            if (sl_frame_draw(f, view, &d) != SL_OK || sl_frame_submit(f) != SL_OK)
                game_failures.fetch_add(1);
        }
        done.store(true);
    });

    uint64_t last_serial = 0;
    uint32_t presents = 0, torn = 0;
    while (!done.load() || last_serial < frames) {
        const float alpha = presents % 2 ? 1.0f : 0.5f;
        sl_resolved_frame r;
        if (sl_render_present_resolved(alpha, &r) != SL_OK)
            continue; // nothing submitted yet
        ++presents;
        const float x = r.xforms[0].m[0][3];
        const float expected = r.previous_serial == 0 || alpha == 1.0f ? static_cast<float>(r.serial)
                                                                       : static_cast<float>(r.serial) - 0.5f;
        if (r.serial < last_serial || (r.previous_serial && r.previous_serial + 1 != r.serial) || x != expected ||
            r.draw_count != 1 || r.draws[0].desc.xforms[0].id != 1)
            ++torn;
        last_serial = r.serial;
    }
    game.join();
    CHECK_EQ(game_failures.load(), 0u);
    CHECK_EQ(torn, 0u);
    CHECK_EQ(last_serial, uint64_t{frames});
    CHECK_EQ(stats().frames_submitted, uint64_t{frames});
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("a view's anchor on a wider display") {
    // It reads only its arguments: no render module runs here.
    const auto anchor = [](const sl_view_desc& v) { return static_cast<int>(sl_view_default_anchor(&v, 640)); };
    const int stretch = SL_ANCHOR_STRETCH, center = SL_ANCHOR_CENTER;
    const sl_viewport whole_viewport = {0.0f, 0.0f, 640.0f, 480.0f, 0.0f, 1.0f};
    const sl_rect whole_scissor = {0, 0, 640, 480};
    const sl_viewport past_viewport = {-8.0f, -8.0f, 656.0f, 496.0f, 0.0f, 1.0f};
    const sl_rect past_scissor = {-8, -8, 656, 496};

    // A perspective and an orthographic projection, each with no viewport and no scissor, with both the whole frame,
    // and with both reaching past the frame on each side: the perspective stretches, the orthographic never does.
    for (const bool perspective : {true, false}) {
        sl_view_desc v = perspective ? perspective_view_desc() : view_desc();
        const int expected = perspective ? stretch : center;
        v.viewport = {};
        v.scissor = {};
        CHECK_EQ(anchor(v), expected);
        v.viewport = whole_viewport;
        v.scissor = whole_scissor;
        CHECK_EQ(anchor(v), expected);
        v.viewport = past_viewport;
        v.scissor = past_scissor;
        CHECK_EQ(anchor(v), expected);
    }
    // An orthographic projection with other values in its first three rows is orthographic still, and a perspective
    // is one by any of its last row's first three columns.
    sl_view_desc ortho = view_desc();
    ortho.camera.projection.m[0][0] = 2.0f / 640.0f;
    ortho.camera.projection.m[0][3] = -1.0f;
    ortho.camera.projection.m[1][1] = -2.0f / 480.0f;
    ortho.camera.projection.m[1][3] = 1.0f;
    ortho.camera.projection.m[2][2] = 0.5f;
    CHECK_EQ(anchor(ortho), center);
    for (uint32_t column = 0; column < 3; ++column) {
        sl_view_desc v = view_desc();
        v.camera.projection.m[3][column] = 0.25f;
        CHECK_EQ(anchor(v), stretch);
    }

    // A perspective view of part of the width is centered: a model in a menu's box, the left half, a viewport that
    // begins at column 1, and a scissor inside the frame.
    sl_view_desc box = perspective_view_desc();
    box.viewport = {192.0f, 112.0f, 256.0f, 256.0f, 0.0f, 1.0f};
    CHECK_EQ(anchor(box), center);
    sl_view_desc half = perspective_view_desc();
    half.viewport = {0.0f, 0.0f, 320.0f, 480.0f, 0.0f, 1.0f};
    CHECK_EQ(anchor(half), center);
    sl_view_desc inset = perspective_view_desc();
    inset.viewport = {1.0f, 0.0f, 639.0f, 480.0f, 0.0f, 1.0f};
    CHECK_EQ(anchor(inset), center);
    sl_view_desc cut = perspective_view_desc();
    cut.scissor = {16, 0, 608, 480};
    CHECK_EQ(anchor(cut), center);
    // The whole width at a part of the height is the whole width.
    sl_view_desc band = perspective_view_desc();
    band.viewport = {0.0f, 60.0f, 640.0f, 360.0f, 0.0f, 1.0f};
    band.scissor = {0, 60, 640, 360};
    CHECK_EQ(anchor(band), stretch);
    // A viewport of no height is the whole target, as one of no width is, whatever its other fields say.
    sl_view_desc flat = perspective_view_desc();
    flat.viewport = {192.0f, 112.0f, 256.0f, 0.0f, 0.0f, 1.0f};
    CHECK_EQ(anchor(flat), stretch);

    // Nothing to read, and no width.
    const sl_view_desc world = perspective_view_desc();
    CHECK_EQ(static_cast<int>(sl_view_default_anchor(nullptr, 640)), center);
    CHECK_EQ(static_cast<int>(sl_view_default_anchor(&world, 0)), center);
    // The width is the caller's: the same view is a part of a wider frame.
    CHECK_EQ(static_cast<int>(sl_view_default_anchor(&world, 641)), center);

    // The columns' half of the rule alone, which an orthographic view passes too: no viewport and no scissor, both
    // the whole frame, and both reaching past it.
    const auto spans = [](const sl_view_desc& v) { return sl_view_spans_width(&v, 640); };
    sl_view_desc flat_view = view_desc();
    flat_view.viewport = {};
    flat_view.scissor = {};
    CHECK_EQ(spans(flat_view), 1);
    flat_view.viewport = whole_viewport;
    flat_view.scissor = whole_scissor;
    CHECK_EQ(spans(flat_view), 1);
    flat_view.viewport = past_viewport;
    flat_view.scissor = past_scissor;
    CHECK_EQ(spans(flat_view), 1);
    // A part of the columns: the left half, a viewport that begins at column 1, and a scissor inside the frame.
    sl_view_desc part = view_desc();
    part.viewport = {0.0f, 0.0f, 320.0f, 480.0f, 0.0f, 1.0f};
    CHECK_EQ(spans(part), 0);
    part.viewport = {1.0f, 0.0f, 639.0f, 480.0f, 0.0f, 1.0f};
    CHECK_EQ(spans(part), 0);
    part.viewport = {};
    part.scissor = {16, 0, 608, 480};
    CHECK_EQ(spans(part), 0);
    // A viewport of no height is the whole target.
    part.scissor = {};
    part.viewport = {192.0f, 112.0f, 256.0f, 0.0f, 0.0f, 1.0f};
    CHECK_EQ(spans(part), 1);
    // Nothing to read, and no width.
    CHECK_EQ(sl_view_spans_width(nullptr, 640), 0);
    CHECK_EQ(sl_view_spans_width(&flat_view, 0), 0);
}

TEST_CASE("a rectangle's nearest anchor") {
    const auto of = [](float x, float y, float w, float h) {
        return static_cast<int>(sl_anchor_of_rect(x, y, w, h, 640, 480));
    };
    const int left = SL_ANCHOR_LEFT, right = SL_ANCHOR_RIGHT, center = SL_ANCHOR_CENTER;
    const int top = SL_ANCHOR_TOP, bottom = SL_ANCHOR_BOTTOM;
    // The corners, the edges' middles and the middle, by the center's third of each axis.
    CHECK_EQ(of(16, 16, 200, 80), left | top);
    CHECK_EQ(of(424, 400, 200, 64), right | bottom);
    CHECK_EQ(of(440, 16, 184, 120), right | top);
    CHECK_EQ(of(16, 380, 160, 84), left | bottom);
    CHECK_EQ(of(170, 420, 300, 40), center | bottom);
    CHECK_EQ(of(16, 200, 100, 80), left);
    CHECK_EQ(of(220, 160, 200, 160), center);
    // The thirds' lines are the middle's: on a frame of 600 by 480, a center at column 200 or 400, or row 160 or 320.
    const auto of_600 = [](float x, float y) { return static_cast<int>(sl_anchor_of_rect(x, y, 0, 0, 600, 480)); };
    CHECK_EQ(of_600(200, 160), center);
    CHECK_EQ(of_600(400, 320), center);
    CHECK_EQ(of_600(199.5f, 159.5f), left | top);
    CHECK_EQ(of_600(400.5f, 320.5f), right | bottom);
    CHECK_EQ(of(212, 158, 0, 0), left | top);
    CHECK_EQ(of(428, 322, 0, 0), right | bottom);
    // A negative size reads the other way from x and y: the same rectangle as from its other corner.
    CHECK_EQ(of(624, 464, -200, -64), right | bottom);
    CHECK_EQ(of(216, 96, -200, -80), left | top);
    // Past the frame, a rectangle keeps to the side it is on.
    CHECK_EQ(of(-100, -50, 40, 20), left | top);
    CHECK_EQ(of(700, 500, 40, 20), right | bottom);
    // Nothing to place against, and values that are not finite.
    CHECK_EQ(static_cast<int>(sl_anchor_of_rect(16, 16, 200, 80, 0, 480)), center);
    CHECK_EQ(static_cast<int>(sl_anchor_of_rect(16, 16, 200, 80, 640, 0)), center);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    CHECK_EQ(of(nan, 16, 200, 80), center);
    CHECK_EQ(of(16, 16, inf, 80), center);
    CHECK_EQ(of(inf, 16, -inf, 80), center);
    // Two floats near their limit, whose float sum would overflow, still have a finite center.
    CHECK_EQ(of(3e38f, 16, 3e38f, 80), right | top);
    // The frame is the caller's: the bottom right's rectangle of 640 by 480 is in the left third of 1920 by 1080, and
    // in its middle row.
    CHECK_EQ(static_cast<int>(sl_anchor_of_rect(424, 400, 200, 64, 1920, 1080)), left);
}

TEST_CASE("the UI scale an anchor's 2D is drawn at") {
    const uint32_t left = SL_ANCHOR_LEFT, right = SL_ANCHOR_RIGHT, center = SL_ANCHOR_CENTER;
    const uint32_t top = SL_ANCHOR_TOP, bottom = SL_ANCHOR_BOTTOM;
    // At a corner the setting, elsewhere at most the game's own 100.
    CHECK_EQ(sl_anchor_ui_scale(left | top, 150), 150u);
    CHECK_EQ(sl_anchor_ui_scale(right | bottom, 69), 69u);
    CHECK_EQ(sl_anchor_ui_scale(center, 150), 100u);
    CHECK_EQ(sl_anchor_ui_scale(center, 69), 69u);
    CHECK_EQ(sl_anchor_ui_scale(center | bottom, 150), 100u);
    CHECK_EQ(sl_anchor_ui_scale(left, 150), 100u);
    // The setting held to its range, and an anchor core does not take.
    CHECK_EQ(sl_anchor_ui_scale(left | top, 10), 50u);
    CHECK_EQ(sl_anchor_ui_scale(left | top, 400), 150u);
    CHECK_EQ(sl_anchor_ui_scale(center, 0), 50u);
    CHECK_EQ(sl_anchor_ui_scale(left | top | bottom, 69), 100u);
    CHECK_EQ(sl_anchor_ui_scale(0x40u, 69), 100u);
}

TEST_CASE("a view tied to a rectangle of the game's 2D") {
    // A radar's view: a perspective camera drawn into a corner's square of the console's 640 x 480.
    sl_view_desc v = perspective_view_desc();
    v.flags = SL_VIEW_CLEAR_DEPTH;
    v.anchor = SL_ANCHOR_STRETCH;
    v.viewport = {224.0f, -112.0f, 640.0f, 480.0f, 0.0f, 1.0f};
    v.scissor = {480, 64, 128, 128};
    const sl_view_desc before = v;
    REQUIRE(sl_view_tie_to_rect(&v, 480, 64, 128, 128, 640, 480) == SL_OK);
    // It takes the 2D's flag and the rectangle's anchor, and keeps its other flags, its camera and its rectangles.
    CHECK_EQ(v.flags, SL_VIEW_CLEAR_DEPTH | SL_VIEW_2D);
    CHECK_EQ(static_cast<int>(v.anchor), SL_ANCHOR_RIGHT | SL_ANCHOR_TOP);
    CHECK(std::memcmp(&v.camera, &before.camera, sizeof v.camera) == 0);
    CHECK(std::memcmp(&v.viewport, &before.viewport, sizeof v.viewport) == 0);
    CHECK(std::memcmp(&v.scissor, &before.scissor, sizeof v.scissor) == 0);
    CHECK_EQ(v.id, before.id);
    CHECK_EQ(v.target, before.target);
    // The anchor is the rectangle's, as sl_anchor_of_rect gives it, not the view's: a map across the middle centers.
    REQUIRE(sl_view_tie_to_rect(&v, 96, 176, 448, 128, 640, 480) == SL_OK);
    CHECK_EQ(static_cast<int>(v.anchor), SL_ANCHOR_CENTER);
    REQUIRE(sl_view_tie_to_rect(&v, 32, 288, 448, 128, 640, 480) == SL_OK);
    CHECK_EQ(static_cast<int>(v.anchor), SL_ANCHOR_CENTER | SL_ANCHOR_BOTTOM);
    // Nothing to tie, and a desc of another size, which it leaves as it was.
    CHECK_EQ(sl_view_tie_to_rect(nullptr, 480, 64, 128, 128, 640, 480), SL_ERROR_INVALID_ARGUMENT);
    sl_view_desc other = before;
    other.struct_size = 8;
    CHECK_EQ(sl_view_tie_to_rect(&other, 480, 64, 128, 128, 640, 480), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(other.flags, before.flags);
    CHECK_EQ(other.anchor, before.anchor);
    // A desc built before the view's own UI scale and offset is tied, and so is read whole.
    sl_view_desc older = before;
    older.struct_size = static_cast<uint32_t>(offsetof(sl_view_desc, ui_scale));
    CHECK_EQ(sl_view_tie_to_rect(&older, 480, 64, 128, 128, 640, 480), SL_OK);
    CHECK_EQ(static_cast<int>(older.anchor), SL_ANCHOR_RIGHT | SL_ANCHOR_TOP);
    CHECK_EQ(sl_view_default_anchor(&older, 640), SL_ANCHOR_CENTER);
}

TEST_CASE("a 2D view's place on the display") {
    // Numbers alone: no render module runs here. A logical 640 x 480, which a 21:9 display shows on 1120 columns.
    namespace render = sonar::render;
    using render::Display;
    using render::Place;
    const uint32_t center = SL_ANCHOR_CENTER, left = SL_ANCHOR_LEFT, right = SL_ANCHOR_RIGHT;
    const uint32_t top = SL_ANCHOR_TOP, bottom = SL_ANCHOR_BOTTOM;
    CHECK_EQ(render::display_width(640, 480, 21, 9), 1120u);
    CHECK_EQ(render::display_width(640, 480, 16, 9), 854u);
    CHECK_EQ(render::display_width(640, 480, 4, 3), 640u);

    // Where a place draws a logical point, which both of its forms must agree on: the whole 200ths a scissor is
    // made of, and the fractions a viewport is.
    struct Point {
        double x, y;
    };
    const auto check = [](const Place& at, Point logical, Point drawn) {
        CHECK(!at.stretched);
        CHECK_EQ(at.column200(static_cast<int64_t>(logical.x)), static_cast<int64_t>(drawn.x * 200.0));
        CHECK_EQ(at.row200(static_cast<int64_t>(logical.y)), static_cast<int64_t>(drawn.y * 200.0));
        CHECK_EQ(at.column(logical.x), drawn.x);
        CHECK_EQ(at.row(logical.y), drawn.y);
    };

    // At the game's size a 2D view's frame begins at the display's left edge, in its middle, or 640 columns before
    // its right edge, as any other view's does. Rows stay.
    const Display wide{640, 480, 1120, 100};
    check(render::place(wide, left, true), {0, 0}, {0, 0});
    check(render::place(wide, center, true), {0, 0}, {240, 0});
    check(render::place(wide, right, true), {0, 0}, {480, 0});
    check(render::place(wide, right, true), {640, 480}, {1120, 480});
    check(render::place(wide, left, false), {0, 0}, {0, 0});
    check(render::place(wide, center, false), {0, 0}, {240, 0});
    check(render::place(wide, right, false), {0, 0}, {480, 0});
    CHECK_EQ(render::place(wide, right, true).offset(), 480);
    CHECK_EQ(render::place(wide, right, false).offset(), 480);
    // A 16:9 display, 854 columns: the right edge at its own.
    const Display sixteen_nine{640, 480, 854, 100};
    check(render::place(sixteen_nine, right | bottom, true), {640, 480}, {854, 480});
    check(render::place(sixteen_nine, center, true), {0, 0}, {107, 0});

    // At a scale of 100, the flag and the rows change no place.
    for (const uint32_t column : {center, left, right})
        for (const uint32_t row : {uint32_t{0}, top, bottom}) {
            const Place flagged = render::place(wide, column | row, true);
            const Place bare = render::place(wide, column, false);
            for (const int64_t at : {int64_t{0}, int64_t{37}, int64_t{640}}) {
                CHECK_EQ(flagged.column200(at), bare.column200(at));
                CHECK_EQ(flagged.row200(at), bare.row200(at));
                CHECK_EQ(flagged.column(static_cast<double>(at)), bare.column(static_cast<double>(at)));
                CHECK_EQ(flagged.row(static_cast<double>(at)), static_cast<double>(at));
            }
            CHECK_EQ(flagged.offset(), bare.offset());
        }

    // At half size the frame is drawn toward the corner, edge or middle its anchor holds.
    const Display half{640, 480, 1120, 50};
    check(render::place(half, right | bottom, true), {0, 0}, {800, 240});
    check(render::place(half, right | bottom, true), {640, 480}, {1120, 480});
    check(render::place(half, left | top, true), {0, 0}, {0, 0});
    check(render::place(half, left | top, true), {640, 480}, {320, 240});
    check(render::place(half, center, true), {0, 0}, {400, 120});
    check(render::place(half, center, true), {640, 480}, {720, 360});
    // A view that is not 2D is not scaled, and its rows are not held.
    check(render::place(half, right | bottom, false), {0, 0}, {480, 0});
    const Display three_quarters{640, 480, 1120, 75};
    check(render::place(three_quarters, left, true), {640, 480}, {480, 420});

    // A display no wider than the frame, at 4:3, leaves every anchor where the frame is: the console's places.
    const Display narrow{640, 480, 640, 100};
    for (const uint32_t column : {center, left, right})
        for (const bool two_d : {false, true})
            check(render::place(narrow, column | bottom, two_d), {0, 0}, {0, 0});

    // A stretched view has no place of this kind, with the flag or without.
    CHECK(render::place(half, SL_ANCHOR_STRETCH, true).stretched);
    CHECK(render::place(half, SL_ANCHOR_STRETCH | top, false).stretched);

    // An anchor is a column and at most one row.
    for (const uint32_t column : {center, left, right, uint32_t{SL_ANCHOR_STRETCH}})
        for (const uint32_t row : {uint32_t{0}, top, bottom})
            CHECK(render::anchor_valid(column | row));
    CHECK(!render::anchor_valid(top | bottom));
    CHECK(!render::anchor_valid(4));
    CHECK(!render::anchor_valid(top | 4));
    CHECK(!render::anchor_valid(left | 0x40));
    CHECK(!render::anchor_valid(0x80000000u | right));
}

TEST_CASE("the HUD at the corners above 100") {
    // Numbers alone: a logical 640 x 480 on 1120 columns, at the UI scale's whole range.
    namespace render = sonar::render;
    using render::Display;
    using render::DrawPlace;
    using render::Mapping;
    using render::PixelRect;
    using render::Place;
    const uint32_t center = SL_ANCHOR_CENTER, left = SL_ANCHOR_LEFT, right = SL_ANCHOR_RIGHT;
    const uint32_t top = SL_ANCHOR_TOP, bottom = SL_ANCHOR_BOTTOM, stretch = SL_ANCHOR_STRETCH;
    CHECK_EQ(render::min_ui_scale, 50u);
    CHECK_EQ(render::max_ui_scale, 150u);

    struct Point {
        double x, y;
    };
    const auto check = [](const Place& at, Point logical, Point drawn) {
        CHECK(!at.stretched);
        CHECK_EQ(at.column200(static_cast<int64_t>(logical.x)), static_cast<int64_t>(drawn.x * 200.0));
        CHECK_EQ(at.row200(static_cast<int64_t>(logical.y)), static_cast<int64_t>(drawn.y * 200.0));
        CHECK_EQ(at.column(logical.x), drawn.x);
        CHECK_EQ(at.row(logical.y), drawn.y);
    };

    // A corner is a side and a row; an edge, the middle, a stretched anchor and a row alone are not.
    for (const uint32_t column : {left, right})
        for (const uint32_t row : {top, bottom})
            CHECK(render::anchor_corner(column | row));
    for (const uint32_t anchor : {left, right, center, center | top, center | bottom, stretch, stretch | top})
        CHECK(!render::anchor_corner(anchor));

    // To 100 every anchor takes the scale, as before there was more.
    for (uint32_t scale = render::min_ui_scale; scale <= 100; ++scale) {
        const Display on{640, 480, 1120, scale};
        for (const uint32_t column : {center, left, right})
            for (const uint32_t row : {uint32_t{0}, top, bottom}) {
                CHECK_EQ(render::anchor_ui_scale(on, column | row), scale);
                CHECK_EQ(render::place(on, column | row, true).percent, scale);
            }
    }

    // At 150 a 2D view at a corner is drawn about the display's corner, half again as large: its far edges past the
    // display's, at a right corner before the display's left edge.
    const Display wide{640, 480, 1120, 150};
    CHECK_EQ(render::place(wide, left | top, true).percent, 150u);
    check(render::place(wide, left | top, true), {0, 0}, {0, 0});
    check(render::place(wide, left | top, true), {640, 480}, {960, 720});
    check(render::place(wide, right | bottom, true), {640, 480}, {1120, 480});
    check(render::place(wide, right | bottom, true), {0, 0}, {160, -240});
    check(render::place(wide, right | top, true), {0, 0}, {160, 0});
    check(render::place(wide, right | top, true), {640, 480}, {1120, 720});
    check(render::place(wide, left | bottom, true), {0, 0}, {0, -240});
    check(render::place(wide, left | bottom, true), {640, 480}, {960, 480});
    // Between, by the same rule.
    check(render::place({640, 480, 1120, 125}, left | top, true), {640, 480}, {800, 600});
    // Everything else is drawn at 100: the middle, at the display's middle, an edge's middle row against the edge.
    for (const uint32_t anchor : {center, center | top, center | bottom, left, right}) {
        const Place held = render::place(wide, anchor, true);
        const Place game = render::place({640, 480, 1120, 100}, anchor, true);
        CHECK_EQ(held.percent, 100u);
        for (const int64_t at : {int64_t{0}, int64_t{37}, int64_t{640}}) {
            CHECK_EQ(held.column200(at), game.column200(at));
            CHECK_EQ(held.row200(at), game.row200(at));
        }
    }
    check(render::place(wide, center, true), {0, 0}, {240, 0});
    check(render::place(wide, right, true), {640, 480}, {1120, 480});
    // A view that is not 2D stays at its size, a corner's too.
    check(render::place(wide, right | bottom, false), {0, 0}, {480, 0});
    CHECK(render::place(wide, stretch | top, true).stretched);

    // A draw in a stretched view at a corner is scaled about the corner of the widened viewport, x from -1 to 1 and
    // y from 1 down to -1: its corner's edges stay and the far ones move inward by half again the frame's share.
    const auto x_of = [](const DrawPlace& to, float x) { return to.a * x + to.b; };
    const auto y_of = [](const DrawPlace& to, float y) { return to.rows ? to.s * y + to.r : y; };
    const DrawPlace left_bottom = render::draw_place(wide, left | bottom);
    CHECK(!left_bottom.stretched);
    CHECK(left_bottom.rows);
    CHECK_EQ(left_bottom.s, 1.5f);
    CHECK(std::fabs(x_of(left_bottom, -1.0f) - -1.0f) < 1e-6f);
    CHECK(std::fabs(x_of(left_bottom, 1.0f) - (960.0f / 560.0f - 1.0f)) < 1e-6f); // column 960 of 1120
    CHECK(std::fabs(y_of(left_bottom, -1.0f) - -1.0f) < 1e-6f);
    CHECK(std::fabs(y_of(left_bottom, 1.0f) - 2.0f) < 1e-6f); // row -240
    const DrawPlace right_top = render::draw_place(wide, right | top);
    CHECK(std::fabs(x_of(right_top, 1.0f) - 1.0f) < 1e-6f);
    CHECK(std::fabs(x_of(right_top, -1.0f) - (160.0f / 560.0f - 1.0f)) < 1e-6f); // column 160
    CHECK(std::fabs(y_of(right_top, 1.0f) - 1.0f) < 1e-6f);
    CHECK(std::fabs(y_of(right_top, -1.0f) - -2.0f) < 1e-6f); // row 720
    // An edge's middle row in a stretched view is held at 100, against the edge; the middle is the projection's.
    const DrawPlace edge = render::draw_place(wide, left);
    const DrawPlace edge_game = render::draw_place({640, 480, 1120, 100}, left);
    CHECK(!edge.rows);
    CHECK_EQ(edge.a, edge_game.a);
    CHECK_EQ(edge.b, edge_game.b);
    const DrawPlace middle = render::draw_place(wide, center | bottom);
    CHECK(!middle.rows);
    CHECK_EQ(middle.a, 640.0f / 1120.0f);
    CHECK_EQ(middle.b, 0.0f);
    // To 100 a draw's place is the scale's, at a corner or an edge.
    for (const uint32_t scale : {50u, 75u, 100u})
        for (const uint32_t anchor : {left, left | top, right | bottom}) {
            const DrawPlace to = render::draw_place({640, 480, 1120, scale}, anchor);
            CHECK_EQ(to.rows, scale != 100);
            if (to.rows)
                CHECK_EQ(to.s, static_cast<float>(scale) / 100.0f);
        }
}

TEST_CASE("a 2D view at a UI scale and offset of its own") {
    // Numbers alone: a menu kept at the game's size, or above it, while the HUD follows the setting.
    namespace render = sonar::render;
    using render::Display;
    using render::Place;
    using render::ViewScale;
    const uint32_t left = SL_ANCHOR_LEFT, right = SL_ANCHOR_RIGHT, center = SL_ANCHOR_CENTER;
    const uint32_t top = SL_ANCHOR_TOP, bottom = SL_ANCHOR_BOTTOM;
    const Display small{640, 480, 854, 69};
    // The display's rule: the corner at the setting, the middle at most 100.
    CHECK_EQ(render::place(small, left | top, true).percent, 69u);
    CHECK_EQ(render::place(small, left, true).percent, 69u);
    // Its own scale, at any anchor, about the same column and row.
    const Place menu = render::place(small, left | top, true, ViewScale{100, 0, 0});
    CHECK_EQ(menu.percent, 100u);
    CHECK_EQ(menu.column(28.0), 28.0);
    CHECK_EQ(menu.row(85.0), 85.0);
    const Place big = render::place(small, right | bottom, true, ViewScale{120, 0, 0});
    CHECK_EQ(big.percent, 120u);
    CHECK_EQ(big.column(640.0), 854.0);
    CHECK_EQ(big.row(480.0), 480.0);
    CHECK_EQ(big.column(540.0), 854.0 - 120.0);
    CHECK_EQ(render::place(small, center, true, ViewScale{150, 0, 0}).percent, 150u);
    // Out of range it is the display's rule.
    CHECK(!render::view_ui_scale_valid(49));
    CHECK(!render::view_ui_scale_valid(151));
    CHECK(render::view_ui_scale_valid(0));
    CHECK_EQ(render::place(small, left | top, true, ViewScale{151, 0, 0}).percent, 69u);
    // The offset moves the frame by whole logical pixels after the scale, in both forms, at 100 and not.
    const Place moved = render::place(small, left, true, ViewScale{100, -3, 12});
    CHECK_EQ(moved.column(28.0), 25.0);
    CHECK_EQ(moved.row(85.0), 97.0);
    CHECK_EQ(moved.column200(28), 25 * 200);
    CHECK_EQ(moved.row200(85), 97 * 200);
    CHECK_EQ(moved.offset(), -3);
    const Place scaled = render::place(small, left | top, true, ViewScale{0, 4, 6});
    CHECK_EQ(scaled.column(100.0), 69.0 + 4.0);
    CHECK_EQ(scaled.row(100.0), 69.0 + 6.0);
    CHECK_EQ(scaled.row200(100), (69 + 6) * 200);
    // A view that is not 2D, or a stretched one, takes neither.
    const Place bare = render::place(small, right, false, ViewScale{120, 5, 5});
    CHECK_EQ(bare.percent, 100u);
    CHECK_EQ(bare.row(10.0), 10.0);
    CHECK_EQ(bare.offset(), 214);
    CHECK(render::place(small, SL_ANCHOR_STRETCH, true, ViewScale{120, 5, 5}).stretched);
}

TEST_CASE("a placed scissor stays inside its target") {
    namespace render = sonar::render;
    using render::Display;
    using render::Mapping;
    using render::PixelRect;
    const uint32_t left = SL_ANCHOR_LEFT, right = SL_ANCHOR_RIGHT, top = SL_ANCHOR_TOP, bottom = SL_ANCHOR_BOTTOM;
    const auto rect = [](const Display& on, uint32_t anchor, const Mapping& map, int64_t x0, int64_t y0, int64_t x1,
                         int64_t y1) {
        return render::placed_rect(on, render::place(on, anchor, true), map, x0, y0, x1, y1);
    };
    // A 2x target of 1120 x 480 logical pixels: 2240 x 960.
    const Mapping twice{0, 0, 2, 1, 2, 1, 0, 0, 2240, 960};
    const Display wide{640, 480, 1120, 150};
    // The far sides of a corner's frame run past the display, and are held to the target.
    CHECK((rect(wide, left | top, twice, 0, 0, 640, 480) == PixelRect{0, 0, 1920, 960}));
    CHECK((rect(wide, right | bottom, twice, 0, 0, 640, 480) == PixelRect{320, 0, 1920, 960}));
    CHECK((rect(wide, left | top, twice, 0, 0, 320, 240) == PixelRect{0, 0, 960, 720}));
    // A display no wider than the frame: a right corner's frame begins 320 columns before it, and a scissor wholly
    // outside is empty at the target's edge.
    const Display narrow{640, 480, 640, 150};
    const Mapping once{0, 0, 1, 1, 1, 1, 0, 0, 640, 480};
    CHECK((rect(narrow, right | bottom, once, 0, 0, 640, 480) == PixelRect{0, 0, 640, 480}));
    CHECK((rect(narrow, right | bottom, once, 0, 0, 320, 480) == PixelRect{0, 0, 160, 480}));
    CHECK((rect(narrow, right | bottom, once, 0, 0, 100, 100) == PixelRect{0, 0, 0, 0}));
    CHECK((rect(narrow, right | bottom, once, 600, 400, 640, 480) == PixelRect{580, 360, 60, 120}));
    // A window's layer: the display letterboxed at 10, 20 at 1.5 pixels a logical pixel, held to that box.
    const Mapping box{10, 20, 3, 2, 3, 2, 10, 20, 10 + 1680, 20 + 720};
    CHECK((rect(wide, left | top, box, 0, 0, 640, 480) == PixelRect{10, 20, 1440, 720}));
    CHECK((rect(wide, right | top, box, 0, 0, 640, 480) == PixelRect{250, 20, 1440, 720}));
    // To 100 nothing reaches the bounds: the rectangles are as unheld, a stretched view's across the display.
    for (const uint32_t scale : {50u, 75u, 100u}) {
        const Display on{640, 480, 1120, scale};
        for (const uint32_t anchor : {left | top, right | bottom, uint32_t{SL_ANCHOR_CENTER}, right}) {
            const render::Place at = render::place(on, anchor, true);
            const int64_t x0 = at.column200(0) * 2 / 200, x1 = (at.column200(640) * 2 + 199) / 200;
            const int64_t y0 = at.row200(0) * 2 / 200, y1 = (at.row200(480) * 2 + 199) / 200;
            CHECK((rect(on, anchor, twice, 0, 0, 640, 480) == PixelRect{x0, y0, x1 - x0, y1 - y0}));
        }
    }
    CHECK((render::placed_rect(wide, render::place(wide, SL_ANCHOR_STRETCH, true), twice, 0, 0, 640, 480) ==
           PixelRect{0, 0, 2240, 960}));
}

TEST_CASE("the scale a window asks for") {
    // Numbers alone again: a logical frame 480 rows tall, whose size allows a scale of 16 at most, and a display
    // whose columns fit a target at any of them unless a check says otherwise.
    namespace render = sonar::render;
    const auto scale = [](uint32_t rows, uint32_t render_scale, uint32_t supersampling, uint32_t fits = 16) {
        return render::window_scale(480, rows, render_scale, supersampling, 16, fits);
    };

    // With the factor off, the smallest scale at which the target's rows cover the letterbox's, or the render scale
    // itself when it is set, held to the most.
    CHECK_EQ(scale(480, 0, 1), 1u);
    CHECK_EQ(scale(960, 0, 1), 2u);
    CHECK_EQ(scale(1080, 0, 1), 3u);
    CHECK_EQ(scale(481, 0, 1), 2u);
    CHECK_EQ(scale(1080, 1, 1), 1u);
    CHECK_EQ(scale(480, 5, 1), 5u);
    CHECK_EQ(scale(480, 40, 1), 16u);
    // The columns hold nothing back then: the scale is kept and the aspect gives way.
    CHECK_EQ(scale(1080, 0, 1, 2), 3u);
    CHECK_EQ(scale(480, 5, 1, 2), 5u);
    // A factor of 0 is 1.
    CHECK_EQ(scale(960, 0, 0), 2u);
    CHECK_EQ(scale(1080, 4, 0), 4u);

    // Above 1, the smallest at which they cover the factor times the letterbox's rows, whatever the render scale
    // says.
    CHECK_EQ(scale(960, 0, 2), 4u);
    CHECK_EQ(scale(960, 1, 2), 4u);
    CHECK_EQ(scale(1080, 0, 2), 5u); // 2400 rows cover 2160
    CHECK_EQ(scale(1080, 0, 3), 7u); // 3360 cover 3240
    CHECK_EQ(scale(1080, 0, 4), 9u); // 4320, exactly
    CHECK_EQ(scale(2160, 0, 4), 16u);

    // The factor gives way where the display's columns fit no larger target, and never below the scale the window
    // takes with the factor off.
    CHECK_EQ(scale(1920, 0, 4, 14), 14u);
    CHECK_EQ(scale(1920, 0, 2, 14), 8u);
    CHECK_EQ(scale(1920, 0, 4, 3), 4u);
}

TEST_CASE("the target a followed window asks for") {
    // Numbers alone again: the target a followed window asks for at the render scale 0, with the scale and the
    // display worked as the sink's follow works them, and the ceiling at that target.
    namespace render = sonar::render;
    using render::TargetSize;
    struct Followed {
        uint32_t scale, display;
        TargetSize target;
        uint32_t ceiling;
    };
    const auto follow = [](uint32_t width, uint32_t height, uint32_t display, uint32_t window_width,
                           uint32_t window_height, uint32_t supersampling) {
        const uint32_t most = std::min({uint32_t{16}, render::max_size / width, render::max_size / height});
        const uint32_t rows = sonar::letterbox(display, height, window_width, window_height).height;
        const uint32_t scale = render::window_scale(height, rows, 0, supersampling, most, render::max_size / display);
        const uint32_t widest = width + (render::max_size / scale - width) / 2 * 2;
        const uint32_t shown = std::min(display, widest);
        const TargetSize target =
            render::followed_target(shown, height, window_width, window_height, supersampling, scale);
        return Followed{scale, shown, target, render::draw_scale_ceiling(shown, height, target.width, target.height)};
    };

    // Worked by hand: the box, a whole multiple of it, or the whole scale's target under 1x.
    struct Row {
        uint32_t width, height, display, window_width, window_height, supersampling;
        uint32_t scale, target_width, target_height, ceiling;
    };
    constexpr Row rows[] = {
        {640, 480, 854, 1920, 1080, 1, 3, 1920, 1079, 35},
        {640, 480, 640, 1280, 959, 1, 2, 1279, 959, 31},
        {640, 480, 640, 1282, 961, 1, 3, 1281, 961, 32},
        {640, 480, 640, 1280, 961, 1, 2, 1280, 960, 32}, // a whole multiple
        {640, 480, 854, 1708, 960, 1, 2, 1708, 960, 32},
        {640, 480, 854, 3840, 2160, 1, 5, 3840, 2158, 71},
        {640, 480, 854, 1920, 1080, 2, 5, 3840, 2158, 71}, // twice the box
        {640, 480, 640, 1282, 961, 2, 5, 2562, 1922, 64},
        {160, 120, 160, 320, 240, 2, 4, 640, 480, 64},
        {640, 480, 854, 640, 360, 1, 1, 854, 480, 16}, // under 1x: the whole scale's
    };
    for (const Row& row : rows) {
        const Followed got =
            follow(row.width, row.height, row.display, row.window_width, row.window_height, row.supersampling);
        CHECK_EQ(got.scale, row.scale);
        CHECK_EQ(got.target.width, row.target_width);
        CHECK_EQ(got.target.height, row.target_height);
        CHECK_EQ(got.ceiling, row.ceiling);
    }
    // At a whole-scale target the ceiling is 16 times the scale.
    CHECK_EQ(render::draw_scale_ceiling(854, 480, 2562, 1440), 48u);
    CHECK_EQ(render::draw_scale_ceiling(640, 480, 640, 480), 16u);

    // Every window from 1 x 1 to 2560 x 1600, and the table's larger ones, at displays of 640, 854 and 1120 columns
    // and factors from 1 to 4.
    const auto same = [](const sonar::Letterbox& a, const sonar::Letterbox& b) {
        return a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height;
    };
    int named = 0;
    uint64_t wrong = 0;
    const auto check_window = [&](uint32_t display, uint32_t supersampling, uint32_t window_width,
                                  uint32_t window_height) {
        const Followed got = follow(640, 480, display, window_width, window_height, supersampling);
        const sonar::Letterbox box = sonar::letterbox(got.display, 480, window_width, window_height);
        const TargetSize whole{got.display * got.scale, 480 * got.scale};
        // The target's letterbox is the box, at its place, and so is the whole scale's.
        bool right = same(sonar::letterbox(got.target.width, got.target.height, window_width, window_height), box) &&
                     same(sonar::letterbox(whole.width, whole.height, window_width, window_height), box);
        // A multiple of the box from 1 to the factor, or the whole scale's, and never under the display.
        const uint32_t multiple = box.width ? got.target.width / box.width : 0;
        right =
            right && (got.target == whole || (multiple >= 1 && multiple <= supersampling &&
                                              got.target == TargetSize{multiple * box.width, multiple * box.height}));
        right = right && got.target.width >= got.display && got.target.height >= 480;
        // The ceiling is from 16 to 16 times the scale. The drawn region grows with the draw scale, so where the
        // largest below the ceiling fits within the target, every one does; so does drawn_pixels' at the ceiling.
        right = right && got.ceiling >= 16 && got.ceiling <= 16 * got.scale;
        for (const uint32_t n : {got.ceiling - 1, got.ceiling})
            if (n >= 16)
                right = right && render::drawn_pixels(got.display, n) <= got.target.width &&
                        render::drawn_pixels(480, n) <= got.target.height;
        if (!right) {
            ++wrong;
            if (named++ < 4) {
                char message[160];
                std::snprintf(message, sizeof(message),
                              "display %u, factor %u, window %u x %u: target %u x %u at scale %u, ceiling %u", display,
                              supersampling, window_width, window_height, got.target.width, got.target.height,
                              got.scale, got.ceiling);
                ::sonar::test::fail(__FILE__, __LINE__, message);
            }
        }
    };
    for (const uint32_t display : {640u, 854u, 1120u})
        for (uint32_t supersampling = 1; supersampling <= 4; ++supersampling) {
            for (uint32_t window_width = 1; window_width <= 2560; ++window_width)
                for (uint32_t window_height = 1; window_height <= 1600; ++window_height)
                    check_window(display, supersampling, window_width, window_height);
            check_window(display, supersampling, 3840, 2160);
        }
    CHECK_EQ(wrong, uint64_t{0});
}

TEST_CASE("a draw's place in a stretched view") {
    // Numbers alone again. The display's column a draw's clip x lands on, in a stretched view whose viewport is
    // view_width logical columns from view_x: the viewport is 1120 / 640 as wide on the display.
    namespace render = sonar::render;
    using render::Display;
    using render::DrawPlace;
    struct Viewport {
        float x, width;
    };
    const Viewport whole{0.0f, 640.0f}, left_half{0.0f, 320.0f}, right_half{320.0f, 320.0f};
    const auto column = [](const DrawPlace& to, Viewport view, float clip_x) {
        const double widened = 1120.0 / 640.0;
        return view.x * widened + (static_cast<double>(to.a * clip_x + to.b) + 1.0) / 2.0 * view.width * widened;
    };
    const auto row = [](const DrawPlace& to, float clip_y) {
        return (1.0 - static_cast<double>(to.rows ? to.s * clip_y + to.r : clip_y)) / 2.0 * 480.0;
    };
    const auto place = [](const Display& on, uint32_t anchor) { return render::draw_place(on, anchor); };
    const uint32_t left = SL_ANCHOR_LEFT, right = SL_ANCHOR_RIGHT;

    // At a scale of 100 it is the widened projection's, moved by a whole half of the added width, to the bit.
    const Display plain{640, 480, 1120, 100};
    const float a = 640.0f / 1120.0f;
    DrawPlace to = place(plain, SL_ANCHOR_CENTER | SL_ANCHOR_TOP);
    CHECK(!to.stretched);
    CHECK_EQ(to.a, a);
    CHECK_EQ(to.b, 0.0f);
    CHECK(!to.rows);
    to = place(plain, left | SL_ANCHOR_BOTTOM);
    CHECK_EQ(to.a, a);
    CHECK_EQ(to.b, a - 1.0f);
    CHECK(!to.rows);
    to = place(plain, right);
    CHECK_EQ(to.a, a);
    CHECK_EQ(to.b, 1.0f - a);
    CHECK(!to.rows);
    CHECK(place(plain, SL_ANCHOR_STRETCH).stretched);

    // A left draw's left edge and a right draw's right edge stand on the display's, each 640 columns wide.
    to = place(plain, left);
    CHECK_NEAR(column(to, whole, -1.0f), 0.0, 1e-3);
    CHECK_NEAR(column(to, whole, 1.0f), 640.0, 1e-3);
    to = place(plain, right);
    CHECK_NEAR(column(to, whole, -1.0f), 480.0, 1e-3);
    CHECK_NEAR(column(to, whole, 1.0f), 1120.0, 1e-3);
    // Two views side by side: each one's draws stand against its own widened viewport's edges, the outer one the
    // display's and the inner one its middle column.
    CHECK_NEAR(column(place(plain, left), left_half, -1.0f), 0.0, 1e-3);
    CHECK_NEAR(column(place(plain, right), left_half, 1.0f), 560.0, 1e-3);
    CHECK_NEAR(column(place(plain, left), right_half, -1.0f), 560.0, 1e-3);
    CHECK_NEAR(column(place(plain, right), right_half, 1.0f), 1120.0, 1e-3);
    CHECK_NEAR(column(place(plain, right), right_half, -1.0f), 800.0, 1e-3);
    // A centered draw, and a stretched one, take no scale.
    const Display half{640, 480, 1120, 50};
    to = place(half, SL_ANCHOR_CENTER | SL_ANCHOR_BOTTOM);
    CHECK_EQ(to.a, a);
    CHECK_EQ(to.b, 0.0f);
    CHECK(!to.rows);
    CHECK(place(half, SL_ANCHOR_STRETCH).stretched);

    // At half size a draw holds its edge and the row its anchor names: the bottom, the top or the middle.
    to = place(half, left | SL_ANCHOR_BOTTOM);
    CHECK(to.rows);
    CHECK_NEAR(column(to, whole, -1.0f), 0.0, 1e-3);
    CHECK_NEAR(column(to, whole, 1.0f), 320.0, 1e-3);
    CHECK_NEAR(row(to, -1.0f), 480.0, 1e-3);
    CHECK_NEAR(row(to, 1.0f), 240.0, 1e-3);
    to = place(half, right | SL_ANCHOR_TOP);
    CHECK_NEAR(column(to, whole, -1.0f), 800.0, 1e-3);
    CHECK_NEAR(column(to, whole, 1.0f), 1120.0, 1e-3);
    CHECK_NEAR(row(to, 1.0f), 0.0, 1e-3);
    CHECK_NEAR(row(to, -1.0f), 240.0, 1e-3);
    to = place(half, right);
    CHECK_NEAR(row(to, 1.0f), 120.0, 1e-3);
    CHECK_NEAR(row(to, -1.0f), 360.0, 1e-3);
    // In the right half's view, a left draw stands at the view's own left edge, the display's middle column.
    to = place(half, left);
    CHECK_NEAR(column(to, right_half, -1.0f), 560.0, 1e-3);
    CHECK_NEAR(column(to, right_half, 1.0f), 720.0, 1e-3);
}

TEST_CASE("an edges view's vertices on a wider display") {
    // Numbers alone. A centered view of the game's 2D with SL_VIEW_EDGES, its viewport the logical 640 x 480 frame,
    // on a 21:9 display of 1120 columns: a vertex's clip x in the game's viewport, folded into the display's columns
    // as apply_columns() folds it and moved as the vertex shader moves it (render::edge_x), lands on the display's
    // column (x + 1) / 2 * 1120.
    namespace render = sonar::render;
    for (const uint32_t scale : {100u, 75u}) {
        const render::Display wide{640, 480, 1120, scale};
        const render::Place at = render::place(wide, SL_ANCHOR_CENTER, true);
        const render::EdgesPlace e = render::edges_place(wide, at, 0.0, 640.0);
        CHECK(!e.fold.stretched);
        CHECK(!e.fold.rows);
        const auto drawn = [&e](double x, float w) {
            const float clip = static_cast<float>(x / 320.0 - 1.0) * w;
            const float folded = e.fold.a * clip + e.fold.b * w;
            return (static_cast<double>(render::edge_x(e, folded, w) / w) + 1.0) / 2.0 * 1120.0;
        };
        // A logical pixel is the scale's share of a display column.
        const double pixel = scale / 100.0;
        for (const float w : {1.0f, 2.0f}) {
            // The frame's edges at the display's, the middle at its middle.
            CHECK_NEAR(drawn(0.0, w), 0.0, 1e-3);
            CHECK_NEAR(drawn(640.0, w), 1120.0, 1e-3);
            CHECK_NEAR(drawn(320.0, w), 560.0, 1e-3);
            // Five pixels past the left edge, five past the display's; the right likewise.
            CHECK_NEAR(drawn(-5.0, w), -5.0 * pixel, 1e-3);
            CHECK_NEAR(drawn(645.0, w), 1120.0 + 5.0 * pixel, 1e-3);
            // Within one logical pixel of an edge, at the display's edge.
            CHECK_NEAR(drawn(0.5, w), 0.0, 1e-3);
            CHECK_NEAR(drawn(0.75, w), 0.0, 1e-3);
            CHECK_NEAR(drawn(639.25, w), 1120.0, 1e-3);
            // Two pixels in, where the plain view puts it: 242 at 100, 321.5 at 75.
            CHECK_NEAR(drawn(2.0, w), at.column(2.0), 1e-3);
            CHECK_NEAR(drawn(638.0, w), at.column(638.0), 1e-3);
            CHECK_NEAR(drawn(270.0, w), at.column(270.0), 1e-3);
            CHECK_NEAR(drawn(370.0, w), at.column(370.0), 1e-3);
        }
        CHECK_NEAR(at.column(2.0), scale == 100 ? 242.0 : 321.5, 1e-9);
    }
}

TEST_CASE("a tiled 2D view places anchors, UI scale, and edges inside its split-screen tile") {
    namespace render = sonar::render;
    const render::Display wide16{640, 480, 854, 125};
    // 4P top-left and bottom-right quadrants at 16:9 with 125% UI scale
    const sl_rect q0{0, 0, 320, 240};
    const sl_rect q3{320, 240, 320, 240};
    const render::Place tl = render::place(wide16, SL_ANCHOR_LEFT | SL_ANCHOR_TOP, true, {}, q0);
    CHECK_EQ(tl.percent, 125u);
    CHECK_NEAR(tl.column(0.0), 0.0, 1e-9);
    CHECK_NEAR(tl.row(0.0), 0.0, 1e-9);
    CHECK_NEAR(tl.column(80.0), 100.0, 1e-9);
    CHECK_NEAR(tl.row(40.0), 50.0, 1e-9);
    const render::Place br = render::place(wide16, SL_ANCHOR_RIGHT | SL_ANCHOR_BOTTOM, true, {}, q3);
    CHECK_EQ(br.percent, 125u);
    CHECK_NEAR(br.column(640.0), 854.0, 1e-9);
    CHECK_NEAR(br.row(480.0), 480.0, 1e-9);
    // 3P bottom-center tile (160..480) maps proportionally to [213.5..640.5] on 854 columns (exact odd held_x2)
    const sl_rect p3{160, 240, 320, 240};
    const render::Display wide16_100{640, 480, 854, 100};
    const render::Place p3_left = render::place(wide16_100, SL_ANCHOR_LEFT | SL_ANCHOR_TOP, true, {}, p3);
    const render::Place p3_right = render::place(wide16_100, SL_ANCHOR_RIGHT | SL_ANCHOR_BOTTOM, true, {}, p3);
    const render::Place p3_center = render::place(wide16_100, SL_ANCHOR_CENTER, true, {}, p3);
    CHECK_NEAR(p3_left.column(160.0), 213.5, 1e-9);
    CHECK_NEAR(p3_right.column(480.0), 640.5, 1e-9);
    CHECK_NEAR(p3_center.column(320.0), 427.0, 1e-9);
    CHECK_NEAR(p3_center.row(360.0), 360.0, 1e-9);
    // Tiled SL_VIEW_EDGES stretches a rule spanning q0 [0..320] strictly to q0's widened edges [0..427]
    const render::Place q0_mid = render::place(wide16_100, SL_ANCHOR_CENTER, true, {}, q0);
    const render::EdgesPlace ep = render::edges_place(wide16_100, q0_mid, 0.0, 320.0, q0);
    const auto q0_drawn = [&ep](double x) {
        const float clip = static_cast<float>(x / 160.0 - 1.0);
        const float folded = ep.fold.a * clip + ep.fold.b;
        return (static_cast<double>(render::edge_x(ep, folded, 1.0f)) + 1.0) * 0.5 * 427.0;
    };
    CHECK_NEAR(q0_drawn(0.0), 0.0, 1e-3);
    CHECK_NEAR(q0_drawn(320.0), 427.0, 1e-3);
    CHECK_NEAR(q0_drawn(160.0), 213.5, 1e-3);
}

TEST_CASE("anchors with rows, the 2D flag and the edges flag are checked and hashed") {
    // One frame of a view and a draw in it, presented on the null sink: its hash, and what its check counted.
    struct Recorded {
        uint64_t hash, problems, invalid;
    };
    const auto record = [](uint32_t view_anchor, uint32_t flags, uint32_t draw_anchor) {
        Library lib; // fresh, so the handles come out the same
        REQUIRE_EQ(lib.started(), SL_OK);
        const sl_mesh mesh = make_mesh();
        const sl_material material = make_material();
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        sl_view_desc vd = view_desc();
        vd.flags = flags;
        std::memcpy(&vd.anchor, &view_anchor, sizeof view_anchor); // any bits, as C may store them
        const sl_view view = sl_frame_view(f, &vd);
        const Mat34 world;
        const sl_xform x = sl_xform_set(f, 0, &world, 0);
        sl_draw_desc d = draw_desc(mesh, material, &x, 1);
        std::memcpy(&d.anchor, &draw_anchor, sizeof draw_anchor);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        CHECK_EQ(sl_render_present(1.0f), SL_OK);
        const sl_render_stats s = stats();
        return Recorded{sl_render_frame_hash(), s.problems, s.frames_invalid};
    };
    const uint32_t top = SL_ANCHOR_TOP, bottom = SL_ANCHOR_BOTTOM;

    // Every column with every row, on a view with the flag and on a draw, is an anchor.
    for (const uint32_t column : {SL_ANCHOR_CENTER, SL_ANCHOR_LEFT, SL_ANCHOR_RIGHT, SL_ANCHOR_STRETCH})
        for (const uint32_t row : {uint32_t{0}, top, bottom}) {
            const Recorded r = record(column | row, SL_VIEW_2D, column | row);
            CHECK_EQ(r.problems, 0u);
            CHECK_EQ(r.invalid, 0u);
        }
    // Both rows, a bit above the rows, and a column above the last under a row are not, as a bare unknown column
    // is not: a view's is reported, and a draw's is reported and not drawn.
    for (const uint32_t unknown : {top | bottom, uint32_t{SL_ANCHOR_LEFT} | 0x40u, top | 4u, uint32_t{4}}) {
        Recorded r = record(unknown, 0, SL_ANCHOR_CENTER);
        CHECK_EQ(r.problems, 1u);
        CHECK_EQ(r.invalid, 1u);
        r = record(SL_ANCHOR_STRETCH, 0, unknown);
        CHECK_EQ(r.problems, 1u);
        CHECK_EQ(r.invalid, 1u);
    }

    // The hash covers a view's row, a draw's row and the flag.
    const uint64_t base = record(SL_ANCHOR_RIGHT, 0, SL_ANCHOR_LEFT).hash;
    CHECK(base != 0u);
    CHECK_EQ(record(SL_ANCHOR_RIGHT, 0, SL_ANCHOR_LEFT).hash, base);
    CHECK(record(SL_ANCHOR_RIGHT | bottom, 0, SL_ANCHOR_LEFT).hash != base);
    CHECK(record(SL_ANCHOR_RIGHT, 0, SL_ANCHOR_LEFT | top).hash != base);
    CHECK(record(SL_ANCHOR_RIGHT, SL_VIEW_2D, SL_ANCHOR_LEFT).hash != base);

    // The edges flag on a view of the game's 2D is taken and hashed; on a view without SL_VIEW_2D it is reported.
    Recorded r = record(SL_ANCHOR_CENTER, SL_VIEW_2D | SL_VIEW_EDGES, SL_ANCHOR_CENTER);
    CHECK_EQ(r.problems, 0u);
    CHECK_EQ(r.invalid, 0u);
    CHECK(r.hash != record(SL_ANCHOR_CENTER, SL_VIEW_2D, SL_ANCHOR_CENTER).hash);
    r = record(SL_ANCHOR_CENTER, SL_VIEW_EDGES, SL_ANCHOR_CENTER);
    CHECK_EQ(r.problems, 1u);
    CHECK_EQ(r.invalid, 1u);
}

TEST_CASE("the 2D's scale needs a display") {
    CHECK_EQ(sl_render_set_ui_scale(75), SL_ERROR_NOT_INITIALIZED); // stopped
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    CHECK_EQ(sl_render_set_ui_scale(75), SL_ERROR_UNSUPPORTED); // the null sink places nothing
    sl_target_layout layout{};
    CHECK_EQ(sl_render_get_target_layout(&layout), SL_ERROR_UNSUPPORTED);
}

TEST_CASE("the samples call") {
    CHECK_EQ(sl_render_set_samples(4), SL_ERROR_NOT_INITIALIZED); // stopped
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    // A number that is no count is refused before anything else.
    for (const uint32_t samples : {3u, 16u, UINT32_MAX})
        CHECK_EQ(sl_render_set_samples(samples), SL_ERROR_INVALID_ARGUMENT);
    // The null sink has no target to change.
    for (const uint32_t samples : {0u, 1u, 2u, 4u, 8u})
        CHECK_EQ(sl_render_set_samples(samples), SL_ERROR_UNSUPPORTED);
}

TEST_CASE("the specialized shader calls") {
    for (const int on : {0, 1}) { // stopped
        CHECK_EQ(sl_render_set_specialized_shaders(on), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_render_set_exact_materials(on), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_render_set_smooth_text(on), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_render_set_smooth_cutouts(on), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_render_set_shader_wait(on), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_render_set_lighting(on ? SL_LIGHTING_PER_PIXEL : 0u), SL_ERROR_NOT_INITIALIZED);
    }
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    // The null sink draws nothing, so it has no shader to choose, no materials' math, no text or cutout to smooth and
    // no shader to wait for.
    for (const int on : {0, 1}) {
        CHECK_EQ(sl_render_set_specialized_shaders(on), SL_ERROR_UNSUPPORTED);
        CHECK_EQ(sl_render_set_exact_materials(on), SL_ERROR_UNSUPPORTED);
        CHECK_EQ(sl_render_set_smooth_text(on), SL_ERROR_UNSUPPORTED);
        CHECK_EQ(sl_render_set_smooth_cutouts(on), SL_ERROR_UNSUPPORTED);
        CHECK_EQ(sl_render_set_shader_wait(on), SL_ERROR_UNSUPPORTED);
        CHECK_EQ(sl_render_set_lighting(on ? SL_LIGHTING_PER_PIXEL : 0u), SL_ERROR_UNSUPPORTED);
    }
    CHECK_EQ(sl_render_set_lighting(SL_LIGHTING_MADE_NORMALS), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(sl_render_set_lighting(SL_LIGHTING_PER_PIXEL | SL_LIGHTING_MADE_NORMALS), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(sl_render_set_lighting(SL_LIGHTING_ADDED), SL_ERROR_UNSUPPORTED);
    CHECK_EQ(sl_render_set_lighting(SL_LIGHTING_ADDED | SL_LIGHTING_MADE_NORMALS), SL_ERROR_UNSUPPORTED);
    // A flag render.h does not define is refused before the sink is asked.
    for (const uint32_t flags : {0x40000000u, 0x80000000u | SL_LIGHTING_PER_PIXEL})
        CHECK_EQ(sl_render_set_lighting(flags), SL_ERROR_INVALID_ARGUMENT);
    sl_render_stats stats{};
    sl_render_get_stats(&stats);
    CHECK_EQ(stats.pipelines_specialized, 0u);
    CHECK_EQ(stats.pipelines_specializing, 0u);
    CHECK_EQ(stats.pipelines_specialized_warmed, 0u);
    CHECK_EQ(stats.draws_specialized, 0u);
    CHECK_EQ(stats.draws_unspecialized, 0u);
    CHECK_EQ(stats.normals_made, 0u);
    CHECK_EQ(stats.normals_missing, 0u);
    CHECK_EQ(stats.lights_added, 0u);
    CHECK_EQ(stats.lights_dropped, 0u);
    CHECK_EQ(stats.lights_unshaped, 0u);
}

TEST_CASE("the dynamic resolution calls") {
    CHECK_EQ(sl_render_set_draw_scale(24), SL_ERROR_NOT_INITIALIZED); // stopped
    CHECK_EQ(sl_render_set_dynamic_resolution(16'000'000), SL_ERROR_NOT_INITIALIZED);
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    // The null sink draws nothing, so it has no scale to draw at and no GPU to time.
    for (const uint32_t n : {0u, 16u, 24u, 256u})
        CHECK_EQ(sl_render_set_draw_scale(n), SL_ERROR_UNSUPPORTED);
    for (const uint64_t ns : {uint64_t{0}, uint64_t{16'000'000}})
        CHECK_EQ(sl_render_set_dynamic_resolution(ns), SL_ERROR_UNSUPPORTED);
    sl_render_stats stats{};
    sl_render_get_stats(&stats);
    CHECK_EQ(stats.presents_timed, 0u);
    CHECK_EQ(stats.presents_over, 0u);
    CHECK_EQ(stats.gpu_present_ns, 0u);
    CHECK_EQ(stats.resolution_target_ns, 0u);
    CHECK_EQ(stats.draw_scale_changes, 0u);
    CHECK_EQ(stats.draw_scale, 0u);
}

TEST_CASE("the widening is 1 with nothing to widen") {
    CHECK_EQ(sl_render_get_widening(), 1.0f); // stopped
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    CHECK_EQ(sl_render_get_widening(), 1.0f); // the null sink shows nothing
}

TEST_CASE("nothing outside the view lights it or shades it with nothing drawing lights or shadows") {
    float way[3] = {1.0f, 1.0f, 1.0f};
    const auto none = [&] {
        CHECK_EQ(sl_render_get_reach(10.0f), 0.0f);
        CHECK_EQ(sl_render_get_shadow_throw(way), 0.0f);
        CHECK_EQ(way[0], 0.0f);
        CHECK_EQ(way[1], 0.0f);
        CHECK_EQ(way[2], 0.0f);
        way[0] = way[1] = way[2] = 1.0f;
    };
    none(); // stopped
    CHECK_EQ(sl_render_get_shadow_throw(nullptr), 0.0f);
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    none(); // the null sink draws neither
    sl_frame* frame = sl_frame_begin();
    REQUIRE(frame != nullptr);
    none();
    REQUIRE_EQ(sl_frame_submit(frame), SL_OK);
}

TEST_CASE("a frame's hash covers its unseen draws, and one without any keeps its hash") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material material = make_material();
    // unseen: -1 no call, else the mark the frame's second draw takes; the third is seen.
    auto record = [&](int unseen) {
        sl_frame* f = sl_frame_begin();
        REQUIRE(f);
        const sl_view_desc vd = view_desc();
        const sl_view view = sl_frame_view(f, &vd);
        const sl_draw_desc d = draw_desc(mesh, material, nullptr, 0);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        if (unseen >= 0)
            sl_frame_unseen(f, unseen);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        sl_frame_unseen(f, 0);
        CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);
        CHECK_EQ(sl_frame_submit(f), SL_OK);
        return sl_render_frame_hash();
    };
    const uint64_t without = record(-1);
    CHECK_EQ(record(0), without);
    const uint64_t marked = record(1);
    CHECK(marked != without);
    CHECK_EQ(record(7), marked);
    CHECK_EQ(record(-1), without);
    CHECK_EQ(stats().problems, 0u);
}

TEST_CASE("a draw kept for its light alone is recorded only when it may give light") {
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    const sl_mesh mesh = make_mesh();
    const sl_material plain = make_material();
    sl_material_desc md{};
    md.blend = SL_BLEND_ADD;
    md.debug_name = "glow";
    const sl_material glow = sl_material_create(&md);
    REQUIRE(glow.id != 0);
    // A model of a plain section and a glowing one.
    sl_model_section s[2]{};
    s[0].range = {0, 6};
    s[0].material = plain;
    s[1].range = {6, 6};
    s[1].material = glow;
    sl_model_desc desc{};
    desc.meshes = &mesh;
    desc.mesh_count = 1;
    desc.sections = s;
    desc.section_count = 2;
    desc.joint_count = 3;
    desc.debug_name = "lamp";
    const sl_model model = sl_model_create(&desc);
    REQUIRE(model.id != 0);

    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    const sl_view_desc vd = view_desc();
    const sl_view view = sl_frame_view(f, &vd);
    sl_xform j[3];
    set_joints(f, j);
    const sl_draw_desc d = draw_desc(mesh, plain, nullptr, 0);
    const sl_draw_desc g = draw_desc(mesh, glow, nullptr, 0);
    sl_draw_desc flagged = d;
    flagged.flags = SL_DRAW_GIVES_LIGHT;
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 0, seen
    CHECK_EQ(sl_frame_unseen_light(f, 1), 0u);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK);       // left out
    CHECK_EQ(sl_frame_draw(f, view, &g), SL_OK);       // 1
    CHECK_EQ(sl_frame_draw(f, view, &flagged), SL_OK); // 2
    CHECK_EQ(sl_frame_unseen_light(f, 1), 2u);
    const sl_instance_desc id = instance_desc(model, j);
    CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK); // 3, its glowing section alone
    CHECK_EQ(sl_frame_unseen_light(f, 0), 3u);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 4, seen
    sl_frame_unseen(f, 1);
    CHECK_EQ(sl_frame_draw(f, view, &d), SL_OK); // 5, unseen whatever it gives
    CHECK_EQ(sl_frame_unseen_light(f, 0), 3u);
    CHECK_EQ(sl_frame_instance(f, view, &id), SL_OK); // 6 and 7, seen
    REQUIRE_EQ(f->draw_count, 8u);
    const uint8_t unseen[8] = {0, 1, 1, 1, 0, 1, 0, 0};
    for (uint32_t n = 0; n < 8; ++n)
        CHECK_EQ(f->unseen[n], unseen[n]);
    CHECK_EQ(f->instance_count, 2u);
    CHECK_EQ(sl_frame_submit(f), SL_OK);
    CHECK_EQ(stats().problems, 0u);
    CHECK_EQ(sl_frame_unseen_light(nullptr, 1), 0u);
    CHECK_EQ(stats().problems, 1u);
}

TEST_CASE("the null sink has no features, and gates no video setting") {
    CHECK_EQ(sl_render_get_features(), 0u); // stopped
    Library lib;
    REQUIRE_EQ(lib.started(), SL_OK);
    CHECK_EQ(sl_render_get_features(), 0u); // the null sink draws nothing
    // A gated setting marked unavailable is available again from the next start, and from a stop, on the null sink.
    sl_render_shutdown();
    sl_setting_desc desc{};
    desc.key = "sonar.video.bloom";
    desc.type = SL_SETTING_INT;
    desc.apply = SL_SETTING_APPLY_NOW;
    sl_setting bloom{};
    REQUIRE_EQ(sl_settings_register(&desc, &bloom), SL_OK);
    sl_setting_info info{};
    REQUIRE_EQ(sl_settings_set_available(bloom, 0, "not now"), SL_OK);
    const sl_render_desc hashing = Library::hashing();
    REQUIRE_EQ(sl_render_init(&hashing), SL_OK);
    REQUIRE_EQ(sl_settings_get_info(bloom, &info), SL_OK);
    CHECK_EQ(info.unavailable, 0);
    REQUIRE_EQ(sl_settings_set_available(bloom, 0, "not now"), SL_OK);
    sl_render_shutdown();
    REQUIRE_EQ(sl_settings_get_info(bloom, &info), SL_OK);
    CHECK_EQ(info.unavailable, 0);
}

TEST_CASE("the render header compiles and works as C") { CHECK_EQ(sl_test_render_c(), 0); }
