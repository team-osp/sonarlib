// SPDX-License-Identifier: GPL-3.0-or-later
// The presenter's half of the renderer (render.hpp): matching a pair of frames and blending it at alpha.
#include "render/render.hpp"
#include "runtime/window.hpp"

#include <sonar/dev/render.h>
#include <sonar/log.h>
#include <sonar/base/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>

namespace sonar::render {

sl_mat34 lerp_elements(const sl_mat34& a, const sl_mat34& b, float t) {
    sl_mat34 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j)
            r.m[i][j] = lerp(a.m[i][j], b.m[i][j], t);
    return r;
}

Trs mix_trs(const Trs& a, const Trs& b, float t) {
    Trs r;
    r.translation = lerp(a.translation, b.translation, t);
    const BlendRotations rotations = blend_rotations(a, b);
    r.rotation = slerp(rotations.a, rotations.b, t);
    r.scale = lerp(a.scale, b.scale, t);
    return r;
}

Mat34 blend_trs(const Trs& a, const Trs& b, float t) { return compose(mix_trs(a, b, t)); }

RestartEnds restart_ends(const Restart& r, const Trs& a, const Trs& b, float t) {
    switch (restart_part(r, t)) {
    case 0: return {a, r.x1};
    case 1: {
        const Trs held = mix_trs(a, r.x1, r.s1);
        return {held, held};
    }
    default: return {r.x2, b};
    }
}

Mat34 blend_restart(const Restart& r, const Trs& a, const Trs& b, float t) {
    const RestartEnds ends = restart_ends(r, a, b, t);
    return blend_trs(ends.from, ends.to, t);
}

namespace {

// |dot| of two unit quaternions is cos(angle / 2): below cos(45 degrees), the rotation turned more than 90.
constexpr float max_turn_dot = 0.70710678f;

// More simulation time than this between two frames is a history gap: nothing blends across it.
constexpr uint64_t max_gap_ns = 250'000'000;

// A view's camera cut is detected when more than half of the uses of transforms the previous frame had turned
// or moved too far, and there are at least this many uses: one or two jumping objects are not a cut.
constexpr uint32_t min_cut_uses = 4;

bool jumped(uint8_t cause) { return cause == SL_SNAP_ROTATION || cause == SL_SNAP_DISTANCE; }

// The snaps measure.h counts as unexplained: a cause the game did not give.
bool unexplained(uint8_t cause) { return jumped(cause) || cause == SL_SNAP_DUPLICATE || cause == SL_SNAP_AUTO_CUT; }

// A texture scroll's wrap (render.h, sl_draw_desc::texture_xforms), per axis in two bits of Renderer::xform_wrap_,
// s in bits 0 and 1 and t in 2 and 3: the repeat every texture its coordinates reach has, in whole coordinates, or
// none. Bit 7 marks a candidate while wrap_scrolls reads the draws.
constexpr uint8_t wrap_unseen = 0, wrap_repeat = 1, wrap_mirror = 2, wrap_none = 3;
constexpr uint8_t wrap_candidate = 0x80;

// A sampler's axis: a repeat of 1, a mirror's of 2, or none for a clamp.
uint8_t wrap_of(const sl_wrap& wrap) {
    switch (raw(wrap)) {
    case SL_WRAP_REPEAT: return wrap_repeat;
    case SL_WRAP_MIRROR: return wrap_mirror;
    default: return wrap_none;
    }
}

// Two uses of one axis: none when either has none, else the longer repeat, which is a whole number of the other's.
uint8_t join_wrap(uint8_t a, uint8_t b) { return a == wrap_none || b == wrap_none ? wrap_none : std::max(a, b); }

// The whole repeats nearest a change of the translation, for an axis's wrap; 0 for none.
float whole_repeats(float change, uint8_t wrap) {
    if (wrap != wrap_repeat && wrap != wrap_mirror)
        return 0.0f;
    const float period = wrap == wrap_mirror ? 2.0f : 1.0f;
    return std::nearbyint(change / period) * period;
}

float largest_scale(const Vec3& s) { return std::max({std::fabs(s.x), std::fabs(s.y), std::fabs(s.z)}); }

// How a transform moved from a to b (MotionStep): the turn between the rotations its blend runs between
// (blend_rotations), so one scaled to nothing turns with the other.
MotionStep motion_step(const Trs& a, const Trs& b) {
    MotionStep step;
    step.translation = b.translation - a.translation;
    const BlendRotations rotations = blend_rotations(a, b);
    Quat turn = rotations.b * conjugate(rotations.a);
    if (turn.w < 0.0f)
        turn = -turn;
    step.rotation = turn.xyz();
    step.scale = b.scale - a.scale;
    step.valid = 1;
    return step;
}

// A part of a motion's step restarts against the step before it when it is longer than the floor, does not go the way
// the step before went, and is over 1.5 times as long: the pose went back to the loop's start. A loop that closes,
// its last pose leading into its first, keeps going its way, or turns at a step no longer than the one before.
bool restarts(const Vec3& was, const Vec3& is, float floor) {
    const float is_sq = length_sq(is);
    return is_sq > floor * floor && dot(is, was) <= 0.0f && is_sq > 2.25f * length_sq(was);
}

// Where a motion's frame is in its loop, from 0 to the period: a game may count its frame on past the loop's end.
float loop_place(float at, float period) {
    const float place = std::fmod(at, period);
    return place < 0.0f ? place + period : place;
}

// A motion's frame wrapped from was to is when its place in the loop moved by over half the loop: back, as a loop
// played forward wraps, or forward, as one played backward does. A motion that runs back by a step, as a door closes,
// has not wrapped.
bool wrapped(float was, float is, float period) {
    return std::fabs(loop_place(is, period) - loop_place(was, period)) > 0.5f * period;
}

// A step's turn (MotionStep::rotation, its quaternion's vector part with w at least 0) as the quaternion.
Quat step_turn(const Vec3& v) { return {v.x, v.y, v.z, std::sqrt(std::max(0.0f, 1.0f - length_sq(v)))}; }

// What blending two cameras depends on alone: the eyes (the views' inverses) decomposed, so an orbiting camera's
// eye moves along the blend rather than its view translation.
void pair_cameras(const sl_camera& a, const sl_camera& b, CameraPair& out) {
    Mat34 eye_a, eye_b;
    out.inverts = inverse_affine(a.view, eye_a) && inverse_affine(b.view, eye_b);
    if (!out.inverts)
        return;
    const Trs ta = decompose(eye_a), tb = decompose(eye_b);
    out.translation[0] = ta.translation;
    out.translation[1] = tb.translation;
    out.scale[0] = ta.scale;
    out.scale[1] = tb.scale;
    out.rotation = slerp_pair(ta.rotation, tb.rotation);
}

// The camera between two at 0 < t < 1: the eyes blended from their pair as interpolate() blends two transforms, the
// projection element by element. The current camera's view when either view or the blended eye cannot be inverted.
sl_camera blend_camera(const CameraPair& pair, const sl_camera& a, const sl_camera& b, float t) {
    sl_camera r = b;
    if (pair.inverts) {
        Trs eye;
        eye.translation = lerp(pair.translation[0], pair.translation[1], t);
        eye.rotation = slerp_at(pair.rotation, t);
        eye.scale = lerp(pair.scale[0], pair.scale[1], t);
        Mat34 view;
        if (inverse_affine(compose(eye), view))
            r.view = view;
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            r.projection.m[i][j] = lerp(a.projection.m[i][j], b.projection.m[i][j], t);
    return r;
}

// A combiner register's or indirect matrix entry's value: its low 11 bits, signed, as the GPU reads them.
int signed11(int16_t v) { return static_cast<int16_t>(static_cast<uint16_t>(v) << 5) >> 5; }

// Integers blend in double, rounded to the nearest: exact for 24 bits, the widest a parameter has.
int64_t lerp_int(int64_t a, int64_t b, float t) {
    return a + std::llround(static_cast<double>(b - a) * static_cast<double>(t));
}

// Whether both draws have combiner parameters, which then blend; a draw that gains or loses them takes the
// current frame's.
// Whether a frame mesh's vertices line up with another's, so they can blend: the same count, stride and attributes.
// Particle sets line up with each other whatever their counts, as their particles match one by one.
bool same_vertices(const sl_mesh_desc& a, const sl_mesh_desc& b) {
    const bool particles = raw(a.primitive) == SL_PRIMITIVE_PARTICLES;
    if (particles || raw(b.primitive) == SL_PRIMITIVE_PARTICLES)
        return particles && raw(b.primitive) == SL_PRIMITIVE_PARTICLES;
    return a.vertex_count == b.vertex_count && a.vertex_stride == b.vertex_stride &&
           a.attribute_count == b.attribute_count &&
           std::memcmp(a.attributes, b.attributes, sizeof(sl_vertex_attribute) * a.attribute_count) == 0;
}

// The x and y of a frame mesh's attribute, its positions or its texture coordinates 0, in a format read so: floats, or
// snorm16 as the GPU reads them. When perspective is non-null (a 3D position attribute drawn through a perspective
// projection), read() projects into NDC (x/w, y/w) so screen-space comparisons stay invariant to camera FOV and draw
// depth changes.
struct Planar {
    const uint8_t* first = nullptr; // the first vertex's
    uint32_t stride = 0;
    uint32_t size = 0; // bytes of a vertex's
    bool snorm = false;
    const sl_mat44* perspective = nullptr;

    void read(uint32_t i, float xy[2]) const {
        const uint8_t* v = first + size_t{i} * stride;
        if (snorm) {
            int16_t s[2];
            std::memcpy(s, v, sizeof s);
            xy[0] = std::max(static_cast<float>(s[0]) / 32767.0f, -1.0f);
            xy[1] = std::max(static_cast<float>(s[1]) / 32767.0f, -1.0f);
        } else if (perspective) {
            float p[3];
            std::memcpy(p, v, sizeof p);
            const sl_mat44& m = *perspective;
            const float w = m.m[3][0] * p[0] + m.m[3][1] * p[1] + m.m[3][2] * p[2] + m.m[3][3];
            if (std::fabs(w) > 1e-6f) {
                xy[0] = (m.m[0][0] * p[0] + m.m[0][1] * p[1] + m.m[0][2] * p[2] + m.m[0][3]) / w;
                xy[1] = (m.m[1][0] * p[0] + m.m[1][1] * p[1] + m.m[1][2] * p[2] + m.m[1][3]) / w;
            } else {
                xy[0] = p[0];
                xy[1] = p[1];
            }
        } else {
            std::memcpy(xy, v, sizeof(float) * 2);
        }
    }
    // The box vertices first_vertex to first_vertex + count - 1 span: least x, least y, greatest x, greatest y.
    void box(uint32_t first_vertex, uint32_t count, float out[4]) const {
        out[0] = out[1] = std::numeric_limits<float>::infinity();
        out[2] = out[3] = -std::numeric_limits<float>::infinity();
        for (uint32_t i = first_vertex; i < first_vertex + count; ++i) {
            float xy[2];
            read(i, xy);
            out[0] = std::min(out[0], xy[0]);
            out[1] = std::min(out[1], xy[1]);
            out[2] = std::max(out[2], xy[0]);
            out[3] = std::max(out[3], xy[1]);
        }
    }
};

// A frame mesh's attribute of one meaning, read as Planar: false where it has none or one in no format Planar reads.
bool planar(const sl_mesh_desc& m, uint32_t semantic, Planar& out, const sl_mat44* proj = nullptr) {
    const sl_vertex_attribute* attribute = nullptr;
    for (uint32_t a = 0; a < m.attribute_count && !attribute; ++a)
        if (raw(m.attributes[a].semantic) == semantic)
            attribute = &m.attributes[a];
    if (!attribute || !m.vertices)
        return false;
    const uint32_t format = raw(attribute->format);
    out.snorm = format == SL_VERTEX_SNORM16X2 || format == SL_VERTEX_SNORM16X4;
    if (!out.snorm && format != SL_VERTEX_FLOAT2 && format != SL_VERTEX_FLOAT3 && format != SL_VERTEX_FLOAT4)
        return false;
    out.first = static_cast<const uint8_t*>(m.vertices) + attribute->offset;
    out.stride = m.vertex_stride;
    out.size = vertex_format_size(format);
    out.perspective =
        (!out.snorm && proj && !orthographic(*proj) && (format == SL_VERTEX_FLOAT3 || format == SL_VERTEX_FLOAT4))
            ? proj
            : nullptr;
    return true;
}

// Whether two boxes of 2D positions lie near enough for one to blend into the other: on each axis, their centers
// closer than the larger of their sizes, so that they overlap once the smaller is grown about its center to the
// larger's size. For boxes of one size that is their overlapping: boxes that only touch edge to edge, as a list's
// rows do, are not near, and a box that grows out of a smaller one, as a window opening, stays near it.
bool near_boxes(const float a[4], const float b[4]) {
    for (int k = 0; k < 2; ++k) {
        const float apart = std::fabs(a[k] + a[k + 2] - b[k] - b[k + 2]) * 0.5f;
        const float size = std::max(a[k + 2] - a[k], b[k + 2] - b[k]);
        if (!(apart < size) && apart != 0.0f)
            return false;
    }
    return true;
}

// The vertices of each primitive of a frame mesh that draws triangles or lines without indices; 0 for any other.
uint32_t primitive_vertices(const sl_mesh_desc& m) {
    if (m.index_count || m.vertex_count == 0)
        return 0;
    const uint32_t n = raw(m.primitive) == SL_PRIMITIVE_TRIANGLES ? 3 : raw(m.primitive) == SL_PRIMITIVE_LINES ? 2 : 0;
    return n && m.vertex_count % n == 0 ? n : 0;
}

// The side of its box a coordinate lies at on one axis: 0 its least, 1 its greatest, 2 between them; 3 where the box
// has no size on the axis, which any side matches.
uint32_t box_side(float x, float least, float greatest) {
    return least == greatest ? 3u : x == least ? 0u : x == greatest ? 1u : 2u;
}

// Whether a primitive of n vertices, from coordinates a at vertex ia and b at ib, shows one part of a texture at two
// crops: on each axis the boxes of its texture coordinates nest, one inside the other, and each vertex lies at the
// same side of both (box_side()). A window's corner that shows more or less of its picture as the window grows is
// so, and coordinates that are the same; coordinates moved to another part of the texture, a glyph turned another or
// a flipbook's next frame, are not.
bool cropped(const Planar& a, uint32_t ia, const Planar& b, uint32_t ib, uint32_t n) {
    float x[4], y[4];
    a.box(ia, n, x);
    b.box(ib, n, y);
    for (int k = 0; k < 2; ++k)
        if (!(x[k] <= y[k] && y[k + 2] <= x[k + 2]) && !(y[k] <= x[k] && x[k + 2] <= y[k + 2]))
            return false;
    for (uint32_t v = 0; v < n; ++v) {
        float s[2], t[2];
        a.read(ia + v, s);
        b.read(ib + v, t);
        for (int k = 0; k < 2; ++k) {
            const uint32_t u = box_side(s[k], x[k], x[k + 2]), w = box_side(t[k], y[k], y[k + 2]);
            if (u != w && u != 3 && w != 3)
                return false;
        }
    }
    return true;
}

// The most primitives a pair of marked 2D frame meshes whose vertex counts differ pairs one by one (regroup()), and the
// most such pairs a pair of frames tries (Renderer::pair_by_place()). Desktop runs allow up to 1024 primitives (512
// quads) so long typewriter conversations and multi-line scrolling message boxes stay interpolated past 64 glyphs.
#if defined(SL_PLATFORM_CONSOLE)
constexpr uint32_t max_regroup = 128;
#else
constexpr uint32_t max_regroup = 1024;
#endif
constexpr uint32_t max_regroup_full_scan = 128;
constexpr uint32_t max_regroup_window = 64;
constexpr uint32_t max_regroups = 32;

// Writes to `out` the previous vertices of a marked 2D frame mesh paired by place with one of another vertex count,
// as a window's that grows a slice: each of its primitives the previous mesh's primitive near it (near_boxes()) at a
// crop of its texture (cropped()) whose corners lie closest to its own, where no other of its primitives lies closer
// to that one. When `fill_seams` is true (non-text UI panels), a primitive that pairs with none and has each vertex
// where a paired one has one, as the slice a window opens between two it drew edge to edge, takes those vertices'
// previous places, so grows out of the seam rather than show at its full size beside them; its texture coordinates are
// its own, as are the vertices of any other. Returns how many paired; 0 where either mesh draws other than triangles
// or lines without indices, or more than max_regroup of them.
uint32_t regroup(const sl_mesh_desc& prev, const sl_mesh_desc& cur, uint8_t* out, bool fill_seams,
                 const sl_mat44* prev_proj = nullptr, const sl_mat44* cur_proj = nullptr) {
    std::memcpy(out, cur.vertices, size_t{cur.vertex_stride} * cur.vertex_count);
    const uint32_t n = primitive_vertices(cur);
    Planar p, c, pu, cu;
    if (!n || primitive_vertices(prev) != n || prev.vertex_count / n > max_regroup ||
        cur.vertex_count / n > max_regroup || !planar(prev, SL_VERTEX_POSITION, p, prev_proj) ||
        !planar(cur, SL_VERTEX_POSITION, c, cur_proj))
        return 0;
    const bool textured = planar(prev, SL_VERTEX_TEXCOORD, pu) && planar(cur, SL_VERTEX_TEXCOORD, cu);
    const uint32_t prev_count = prev.vertex_count / n, cur_count = cur.vertex_count / n;
    float prev_boxes[max_regroup][4], cur_boxes[max_regroup][4];
    float prev_distance[max_regroup], cur_distance[max_regroup];
    uint32_t prev_best[max_regroup], cur_best[max_regroup];
    for (uint32_t j = 0; j < prev_count; ++j) {
        p.box(j * n, n, prev_boxes[j]);
        prev_distance[j] = std::numeric_limits<float>::infinity();
        prev_best[j] = UINT32_MAX;
    }
    for (uint32_t k = 0; k < cur_count; ++k) {
        c.box(k * n, n, cur_boxes[k]);
        cur_distance[k] = std::numeric_limits<float>::infinity();
        cur_best[k] = UINT32_MAX;
    }
    const bool windowed = prev_count > max_regroup_full_scan || cur_count > max_regroup_full_scan;
    for (uint32_t k = 0; k < cur_count; ++k) {
        const uint32_t j_begin = windowed && k > max_regroup_window ? k - max_regroup_window : 0u;
        const uint32_t j_end = windowed ? std::min(prev_count, k + max_regroup_window + 1u) : prev_count;
        for (uint32_t j = j_begin; j < j_end; ++j) {
            if (!near_boxes(prev_boxes[j], cur_boxes[k]) || (textured && !cropped(pu, j * n, cu, k * n, n)))
                continue;
            float distance = 0.0f;
            for (uint32_t v = 0; v < n; ++v) {
                float a[2], b[2];
                p.read(j * n + v, a);
                c.read(k * n + v, b);
                distance += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]);
            }
            if (distance < cur_distance[k]) {
                cur_distance[k] = distance;
                cur_best[k] = j;
            }
            if (distance < prev_distance[j]) {
                prev_distance[j] = distance;
                prev_best[j] = k;
            }
        }
    }
    uint32_t paired = 0;
    uint32_t from[max_regroup]; // each current primitive's paired previous one, or UINT32_MAX
    for (uint32_t k = 0; k < cur_count; ++k) {
        const uint32_t j = cur_best[k];
        from[k] = j != UINT32_MAX && prev_best[j] == k ? j : UINT32_MAX;
        if (from[k] == UINT32_MAX)
            continue;
        std::memcpy(out + size_t{k} * n * cur.vertex_stride,
                    static_cast<const uint8_t*>(prev.vertices) + size_t{j} * n * prev.vertex_stride,
                    size_t{n} * cur.vertex_stride);
        ++paired;
    }
    if (!fill_seams || !paired || paired == cur_count)
        return paired;
    // The unpaired that lie at a seam: each vertex within a 4096th of the mesh's larger side of a paired one's.
    float whole[4];
    c.box(0, cur.vertex_count, whole);
    const float near = std::max(whole[2] - whole[0], whole[3] - whole[1]) / 4096.0f;
    const size_t at = static_cast<size_t>(c.first - static_cast<const uint8_t*>(cur.vertices));
    for (uint32_t k = 0; k < cur_count; ++k) {
        if (from[k] != UINT32_MAX)
            continue;
        uint32_t seam[3]; // the previous vertex each of its vertices takes its place from
        uint32_t v = 0;
        for (; v < n; ++v) {
            float a[2];
            c.read(k * n + v, a);
            seam[v] = UINT32_MAX;
            for (uint32_t q = 0; q < cur_count && seam[v] == UINT32_MAX; ++q)
                for (uint32_t w = 0; w < n && from[q] != UINT32_MAX; ++w) {
                    float b[2];
                    c.read(q * n + w, b);
                    if (std::fabs(a[0] - b[0]) <= near && std::fabs(a[1] - b[1]) <= near) {
                        seam[v] = from[q] * n + w;
                        break;
                    }
                }
            if (seam[v] == UINT32_MAX)
                break;
        }
        for (uint32_t w = 0; v == n && w < n; ++w)
            std::memcpy(out + size_t{k * n + w} * cur.vertex_stride + at,
                        static_cast<const uint8_t*>(prev.vertices) + size_t{seam[w]} * prev.vertex_stride + at, c.size);
    }
    return paired;
}

// Whether a marked 2D frame mesh of the previous frame blends into one of the current frame of the same vertex
// count: their boxes near (near_boxes()) and each of their primitives at a crop of its texture (cropped()).
bool blends_in_place(const sl_mesh_desc& prev, const sl_mesh_desc& cur, const sl_mat44* prev_proj = nullptr,
                     const sl_mat44* cur_proj = nullptr) {
    const uint32_t n = primitive_vertices(cur);
    Planar p, c;
    if (!n || !planar(prev, SL_VERTEX_POSITION, p, prev_proj) || !planar(cur, SL_VERTEX_POSITION, c, cur_proj))
        return false;
    float a[4], b[4];
    p.box(0, prev.vertex_count, a);
    c.box(0, cur.vertex_count, b);
    if (!near_boxes(a, b))
        return false;
    Planar pu, cu;
    if (!planar(prev, SL_VERTEX_TEXCOORD, pu) || !planar(cur, SL_VERTEX_TEXCOORD, cu))
        return true;
    for (uint32_t i = 0; i < cur.vertex_count; i += n)
        if (!cropped(pu, i, cu, i, n))
            return false;
    return true;
}

// Whether two marked 2D frame meshes' boxes lie near (near_boxes()).
bool near_meshes(const sl_mesh_desc& prev, const sl_mesh_desc& cur, const sl_mat44* prev_proj = nullptr,
                 const sl_mat44* cur_proj = nullptr) {
    Planar p, c;
    if (!planar(prev, SL_VERTEX_POSITION, p, prev_proj) || !planar(cur, SL_VERTEX_POSITION, c, cur_proj))
        return false;
    float a[4], b[4];
    p.box(0, prev.vertex_count, a);
    c.box(0, cur.vertex_count, b);
    return near_boxes(a, b);
}

// What a marked 2D frame mesh is drawn as, for pairing by place (Renderer::pair_by_place()): its draw's view, by
// the previous frame's index of it, material, textures and how they are sampled, flags, class and anchor, and its own
// primitive and vertex layout.
uint64_t place_family(const sl_draw_desc& d, const sl_mesh_desc& m, uint32_t view) {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto mix = [&h](const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i)
            h = (h ^ bytes[i]) * 0x100000001b3ull;
    };
    const uint32_t words[] = {view,          d.material.id,    d.texture_count, d.flags,          raw(d.cls),
                              raw(d.anchor), raw(m.primitive), m.vertex_stride, m.attribute_count};
    mix(words, sizeof words);
    for (uint32_t t = 0; t < d.texture_count; ++t) {
        mix(&d.textures[t].texture.id, sizeof d.textures[t].texture.id);
        mix(&d.textures[t].sampler, sizeof d.textures[t].sampler);
    }
    mix(m.attributes, sizeof(sl_vertex_attribute) * m.attribute_count);
    return h;
}

// Whether the particle at k of a set's sorted particles has an id no other particle of the set has.
bool unique_particle(const IdIndex* sorted, uint32_t count, uint32_t k) {
    return sorted[k].id != 0 && (k == 0 || sorted[k - 1].id != sorted[k].id) &&
           (k + 1 == count || sorted[k + 1].id != sorted[k].id);
}

// Writes to `out` each particle of the current set's previous record: the previous set's particle of its id, when
// that id is the only one of its kind in both sets, else its own.
void gather_particles(const Frame& prev, uint32_t p, const Frame& cur, uint32_t c, uint8_t* out) {
    const sl_mesh_desc& a = prev.mesh_descs[p];
    const sl_mesh_desc& b = cur.mesh_descs[c];
    const auto* previous = static_cast<const sl_particle*>(a.vertices);
    const auto* current = static_cast<const sl_particle*>(b.vertices);
    std::memcpy(out, current, sizeof(sl_particle) * b.vertex_count);
    const IdIndex* ps = prev.particle_sorted.data() + prev.mesh_particles[p];
    const IdIndex* cs = cur.particle_sorted.data() + cur.mesh_particles[c];
    for (uint32_t k = 0, j = 0; k < b.vertex_count; ++k) {
        while (j < a.vertex_count && ps[j].id < cs[k].id)
            ++j;
        if (j < a.vertex_count && ps[j].id == cs[k].id && unique_particle(cs, b.vertex_count, k) &&
            unique_particle(ps, a.vertex_count, j))
            std::memcpy(out + sizeof(sl_particle) * cs[k].index, previous + ps[j].index, sizeof(sl_particle));
    }
}

bool both_params(const sl_draw_desc& a, const sl_draw_desc& b) { return a.combiner_params && b.combiner_params; }

// Whether a draw's blendable values differ between two frames, so blending them shows something new.
bool params_changed(const sl_draw_desc& a, const sl_draw_desc& b) {
    return std::memcmp(&a.color, &b.color, sizeof a.color) != 0 ||
           (both_params(a, b) && std::memcmp(a.combiner_params, b.combiner_params, sizeof(sl_combiner_params)) != 0);
}

// A combiner's parameters between two draws' at 0 < t < 1: colors, registers, fog and indirect matrices lerped, rounded
// where they are integers. A value with no blend, such as a fog b of another shift, or a fog coefficient that is not
// finite, is the current one.
void blend_params(const sl_combiner_params& a, const sl_combiner_params& b, float t, sl_combiner_params& out) {
    out = b;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            out.registers[r][c] =
                static_cast<int16_t>(lerp_int(signed11(a.registers[r][c]), signed11(b.registers[r][c]), t));
            out.konst[r][c] = static_cast<int16_t>(lerp_int(signed11(a.konst[r][c]), signed11(b.konst[r][c]), t));
        }
    if (std::isfinite(a.fog_a) && std::isfinite(b.fog_a))
        out.fog_a = lerp(a.fog_a, b.fog_a, t);
    if (std::isfinite(a.fog_c) && std::isfinite(b.fog_c))
        out.fog_c = lerp(a.fog_c, b.fog_c, t);
    if (a.fog_b_shift == b.fog_b_shift)
        out.fog_b_magnitude =
            static_cast<uint32_t>(lerp_int(a.fog_b_magnitude & 0xFFFFFFu, b.fog_b_magnitude & 0xFFFFFFu, t));
    for (int n = 0; n < 10; ++n)
        out.fog_range_k[n] = static_cast<uint16_t>(lerp_int(a.fog_range_k[n], b.fog_range_k[n], t));
    out.fog_range_center = static_cast<int16_t>(lerp_int(a.fog_range_center, b.fog_range_center, t));
    for (int c = 0; c < 3; ++c)
        out.fog_color[c] = static_cast<uint8_t>(lerp_int(a.fog_color[c], b.fog_color[c], t));
    for (int m = 0; m < 3; ++m)
        if (a.ind_scale_exp[m] == b.ind_scale_exp[m])
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 3; ++c)
                    out.ind_matrix[m][r][c] = static_cast<int16_t>(
                        lerp_int(signed11(a.ind_matrix[m][r][c]), signed11(b.ind_matrix[m][r][c]), t));
    for (int n = 0; n < 2; ++n)
        for (int c = 0; c < 4; ++c) {
            out.ambient[n][c] = static_cast<uint8_t>(lerp_int(a.ambient[n][c], b.ambient[n][c], t));
            out.material[n][c] = static_cast<uint8_t>(lerp_int(a.material[n][c], b.material[n][c], t));
        }
}

} // namespace

TexgenUse texgen_use(const Material& material) {
    TexgenUse use;
    const sl_combiner_desc& c = material_combiner(material);
    const uint32_t count = std::min<uint32_t>(c.texgen_count, SL_COMBINER_MAX_TEXGENS);
    if (!material.has_combiner || count == 0)
        return use;
    use.count = static_cast<uint8_t>(count);
    // By coordinates: the slots sampled at them, and those a stage offsets by a dynamic matrix, whose offset is the
    // coordinates' own; a stage that adds the previous stage's coordinates moves any it reaches.
    uint8_t slots[SL_COMBINER_MAX_TEXGENS] = {};
    uint32_t offset = 0;
    bool add_prev = false;
    const uint32_t indirects = std::min<uint32_t>(c.indirect_count, SL_COMBINER_MAX_INDIRECTS);
    for (uint32_t s = 0; s < std::min<uint32_t>(c.stage_count, SL_COMBINER_MAX_STAGES); ++s) {
        const sl_combiner_stage& stage = c.stages[s];
        const uint32_t k = stage.texcoord & 7u;
        if (stage.texture != SL_COMBINER_NO_TEXTURE)
            slots[k] |= static_cast<uint8_t>(1u << (stage.texture & 7u));
        const uint32_t kind = stage.indirect.matrix >> 2 & 3u;
        if (stage.indirect.lookup < indirects && (stage.indirect.matrix & 3u) && (kind == 1 || kind == 2))
            offset |= 1u << k;
        add_prev = add_prev || stage.indirect.add_prev;
    }
    for (uint32_t i = 0; i < indirects; ++i)
        slots[c.indirects[i].texcoord & 7u] |= static_cast<uint8_t>(1u << (c.indirects[i].texture & 7u));
    // An emboss generator's coordinates are its source's moved, so what samples them reaches its source's: last to
    // first, as a source is always earlier.
    for (uint32_t g = count; g-- > 0;) {
        const sl_combiner_texgen& gen = c.texgens[g];
        if (gen.type == SL_TEXGEN_EMBOSS && gen.source < g) {
            slots[gen.source] |= slots[g];
            offset |= (offset >> g & 1u) << gen.source;
        }
    }
    for (uint32_t n = 0; n < count; ++n) {
        const sl_combiner_texgen& gen = c.texgens[n];
        use.slots[n] = slots[n];
        const bool moves = gen.type == SL_TEXGEN_MATRIX && !gen.projected && !add_prev && !(offset >> n & 1u);
        if (moves)
            use.post_last |= static_cast<uint8_t>(1u << n);
        if (moves && !gen.normalize && gen.source != SL_TEXGEN_FROM_COLOR)
            use.matrix_last |= static_cast<uint8_t>(1u << n);
    }
    return use;
}

// Pairs the current frame's marked 2D frame meshes (SL_DRAW_SMOOTH_2D) that the id join left unmatched with the
// previous frame's that no current mesh matched, by place. A kit makes such a mesh's id from what it shows, its
// texture coordinates and vertex count among it, so a mesh cropped anew each tick, as a window's corners while it
// opens, or one that gains a slice, takes a new id each tick. Each has an id and is drawn by one draw without
// transforms, in a view that matched; a pair is drawn alike, in the same view, material, textures, flags, class and
// anchor, with the same primitive and vertex layout (place_family()), and pairs in the order the frames recorded
// them: each current mesh with the first previous one after the last paired that blends into it. Of one vertex
// count, it does where their boxes lie near and each primitive shows its texture at a crop of the other's
// (blends_in_place()); of two, where some of its primitives pair one by one (regroup()), at most max_regroups tried
// a pair of frames. The rest stay unmatched.
void Renderer::pair_by_place(const Frame& prev, const Frame& cur) {
    std::fill_n(prev_taken_.data(), prev.mesh_count, uint8_t{0});
    for (uint32_t i = 0; i < cur.mesh_count; ++i)
        if (mesh_match_[i] != none)
            prev_taken_[mesh_match_[i]] = 1;
    uint32_t cur_count = 0, prev_count = 0;
    for (uint32_t i = 0; i < cur.mesh_count; ++i)
        if (cur.mesh_ids[i] && cur.mesh_smooth[i] && mesh_cause_[i] == SL_SNAP_NONE && mesh_match_[i] == none)
            placed_[cur_count++] = {0, i};
    for (uint32_t j = 0; cur_count && j < prev.mesh_count; ++j)
        if (prev.mesh_ids[j] && prev.mesh_smooth[j] && !prev_taken_[j])
            prev_placed_[prev_count++] = {0, j};
    if (cur_count == 0 || prev_count == 0)
        return;
    // Each frame mesh's draw: none where no draw draws it, many where more than one does.
    constexpr uint32_t many = none - 1;
    const auto only_draws = [](const Frame& f, Vector<uint32_t>& out) {
        std::fill_n(out.data(), f.mesh_count, none);
        for (uint32_t d = 0; d < f.draw_count; ++d) {
            const uint32_t id = f.draws[d].desc.mesh.id;
            if (is_frame_mesh(id) && id <= f.mesh_count)
                out[id - 1] = out[id - 1] == none ? d : many;
        }
    };
    only_draws(cur, place_draws_);
    only_draws(prev, prev_place_draws_);
    // Each candidate's family, those without one dropped, then the candidates by family in recorded order. A current
    // mesh's view is named by the previous frame's index of it.
    const auto families = [](const Frame& f, const Vector<uint32_t>& draws, Placed* placed, uint32_t count,
                             const auto& view_of) {
        uint32_t kept = 0;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t d = draws[placed[k].mesh];
            if (d >= many || f.draws[d].desc.xform_count != 0)
                continue;
            const uint32_t view = view_of(f.draws[d].view.id - 1);
            if (view == none)
                continue;
            placed[kept++] = {place_family(f.draws[d].desc, f.mesh_descs[placed[k].mesh], view), placed[k].mesh};
        }
        std::sort(placed, placed + kept, [](const Placed& a, const Placed& b) {
            return a.family != b.family ? a.family < b.family : a.mesh < b.mesh;
        });
        return kept;
    };
    cur_count = families(cur, place_draws_, placed_.data(), cur_count, [this](uint32_t v) { return view_match_[v]; });
    prev_count = families(prev, prev_place_draws_, prev_placed_.data(), prev_count, [](uint32_t u) { return u; });
    uint32_t regroups = 0;
    for (uint32_t k = 0, q = 0; k < cur_count;) {
        const uint64_t family = placed_[k].family;
        while (q < prev_count && prev_placed_[q].family < family)
            ++q;
        uint32_t end = q;
        while (end < prev_count && prev_placed_[end].family == family)
            ++end;
        for (uint32_t from = q; k < cur_count && placed_[k].family == family; ++k) {
            const uint32_t c = placed_[k].mesh;
            const sl_mesh_desc& m = cur.mesh_descs[c];
            const sl_mat44* cur_proj = &cur.views[cur.draws[place_draws_[c]].view.id - 1].camera.projection;
            for (uint32_t r = from; r < end; ++r) {
                const uint32_t pm = prev_placed_[r].mesh;
                const sl_mesh_desc& a = prev.mesh_descs[pm];
                const sl_mat44* prev_proj =
                    &prev.views[prev.draws[prev_place_draws_[pm]].view.id - 1].camera.projection;
                bool pairs = false;
                if (a.vertex_count == m.vertex_count) {
                    pairs = blends_in_place(a, m, prev_proj, cur_proj);
                } else if (regroups < max_regroups && near_meshes(a, m, prev_proj, cur_proj)) {
                    if (previous_made_.empty() && !previous_made_.resize(caps_.frame_mesh_bytes))
                        break;
                    uint8_t* out =
                        previous_made_.data() + (static_cast<const uint8_t*>(m.vertices) - cur.mesh_data.data());
                    ++regroups;
                    const bool fill_seams = (cur.draws[place_draws_[c]].desc.flags & SL_DRAW_TEXT) == 0;
                    pairs = regroup(a, m, out, fill_seams, prev_proj, cur_proj) != 0;
                }
                if (pairs) {
                    mesh_match_[c] = prev_placed_[r].mesh;
                    from = r + 1;
                    break;
                }
            }
        }
        q = end;
    }
}

void Renderer::match(const Frame* prev, const Frame& cur) {
    matched_[0] = prev ? prev->serial : 0;
    matched_[1] = cur.serial;
    cameras_paired_ = false;
    wrap_candidate_count_ = 0;
    wrap_shift_count_ = 0;
    restart_count_ = 0;
    for (uint32_t i = 0; i < cur.xform_count; ++i) {
        xform_match_[i] = none;
        xform_cause_[i] = cur.snap_cause[i];
        xform_relative_[i] = 0;
        xform_hold_[i] = 0;
    }
    // A history gap, such as a load that drew nothing for a while, matches nothing. Frames recorded without a
    // running runtime have no time and never gap.
    const bool gap = prev && prev->sim_ns != UINT64_MAX && cur.sim_ns != UINT64_MAX && cur.sim_ns > prev->sim_ns &&
                     cur.sim_ns - prev->sim_ns > max_gap_ns;
    if (gap) {
        for (uint32_t i = 0; i < cur.xform_count; ++i)
            if (xform_cause_[i] == SL_SNAP_NONE)
                xform_cause_[i] = SL_SNAP_GAP;
        prev = nullptr;
    }
    // The steps this pair judges go beside the ones the previous frame's pair judged, when it was matched.
    steps_old_ = none;
    for (uint32_t k = 0; k < 2; ++k)
        if (prev && step_serials_[k] == prev->serial)
            steps_old_ = k;
    steps_new_ = steps_old_ == 0 ? 1 : 0;
    step_serials_[steps_new_] = cur.serial;
    if (cur.phase_count) {
        if (steps_[0].empty())
            (void)steps_[0].resize(caps_.xforms);
        if (steps_[1].empty())
            (void)steps_[1].resize(caps_.xforms);
        if (restarts_.empty())
            (void)restarts_.resize(caps_.xforms);
        if (restart_list_.empty())
            (void)restart_list_.resize(caps_.xforms);
        for (uint32_t i = 0; i < cur.xform_count && i < steps_[steps_new_].size(); ++i)
            steps_[steps_new_][i].valid = 0;
    } else {
        step_serials_[steps_new_] = 0;
    }
    if (prev) {
        // Merge-join of the two sorted id lists. An id repeated in the current frame already snaps (its cause);
        // one repeated in the previous frame matches nothing for certain, so it snaps too.
        uint32_t j = 0;
        for (uint32_t k = 0; k < cur.sorted_count; ++k) {
            const IdIndex& c = cur.sorted[k];
            while (j < prev->sorted_count && prev->sorted[j].id < c.id)
                ++j;
            if (xform_cause_[c.index] != SL_SNAP_NONE || j == prev->sorted_count || prev->sorted[j].id != c.id)
                continue;
            if (j + 1 < prev->sorted_count && prev->sorted[j + 1].id == c.id) {
                xform_cause_[c.index] = SL_SNAP_DUPLICATE;
                continue;
            }
            const uint32_t p = prev->sorted[j].index;
            // A joint in both frames, under a root with the same identity, is judged and blended relative to it.
            const XformRecord& xa = prev->xforms[p];
            const XformRecord& xb = cur.xforms[c.index];
            const bool relative = xa.root && xb.root && !(xb.flags & SL_XFORM_LERP) && cur.xforms[xb.root - 1].id &&
                                  cur.xforms[xb.root - 1].id == prev->xforms[xa.root - 1].id;
            const Trs& a = relative ? prev->local[p] : prev->trs[p];
            const Trs& b = relative ? cur.local[c.index] : cur.trs[c.index];
            // Stationary transforms have identical decomposed TRS: distance is 0 and rotation dot is 1.
            const bool same_trs = a.translation.x == b.translation.x && a.translation.y == b.translation.y &&
                                  a.translation.z == b.translation.z && a.rotation.x == b.rotation.x &&
                                  a.rotation.y == b.rotation.y && a.rotation.z == b.rotation.z &&
                                  a.rotation.w == b.rotation.w && a.scale.x == b.scale.x && a.scale.y == b.scale.y &&
                                  a.scale.z == b.scale.z;
            if (!same_trs) {
                // Relative translations are in the root's units: its scale turns them back into world distances.
                const float moved = length(b.translation - a.translation) *
                                    (relative ? largest_scale(cur.trs[xb.root - 1].scale) : 1.0f);
                // One scaled to nothing has no orientation, so it turns with the other, and one kept on a single axis
                // turns by that axis alone (blend_rotations).
                const BlendRotations turn = blend_rotations(a, b);
                if (std::fabs(dot(turn.a, turn.b)) < max_turn_dot) {
                    xform_cause_[c.index] = SL_SNAP_ROTATION;
                    continue;
                }
                if (snap_distance_ > 0.0f && cur.places[c.index] &&
                    moved > snap_distance_ * std::max(1.0f, largest_scale(cur.trs[c.index].scale))) {
                    xform_cause_[c.index] = SL_SNAP_DISTANCE;
                    continue;
                }
            }
            xform_match_[c.index] = p;
            xform_relative_[c.index] = relative ? 1 : 0;
            if (cur.phase_count && cur.phases[c.index].period > 0.0f && !(xb.flags & SL_XFORM_LERP))
                judge_phase(*prev, cur, c.index, p, a, b);
            // A texture matrix whose translation moved half a repeat or more may have wrapped.
            if ((xb.flags & SL_XFORM_LERP) && (std::fabs(xb.world.m[0][3] - xa.world.m[0][3]) >= 0.5f ||
                                               std::fabs(xb.world.m[1][3] - xa.world.m[1][3]) >= 0.5f))
                wrap_candidates_[wrap_candidate_count_++] = c.index;
        }
    }
    if (prev)
        detect_cuts(cur);
    if (prev && wrap_candidate_count_)
        wrap_scrolls(*prev, cur);
    std::fill(std::begin(snap_counts_), std::end(snap_counts_), 0u);
    for (uint32_t i = 0; i < cur.xform_count; ++i) {
        if (xform_cause_[i] == SL_SNAP_NONE && xform_match_[i] == none)
            xform_cause_[i] = SL_SNAP_UNMATCHED;
        ++snap_counts_[xform_cause_[i]];
    }
    if (prev &&
        snap_counts_[SL_SNAP_ROTATION] + snap_counts_[SL_SNAP_DISTANCE] + snap_counts_[SL_SNAP_DUPLICATE] +
            snap_counts_[SL_SNAP_AUTO_CUT] &&
        sl_log_is_enabled("render", SL_LOG_DEBUG))
        log_unexplained(cur);

    // Views match by id, or by their place among the frame's views when both have none and are alike. A scene load
    // cuts them all.
    for (uint32_t v = 0; v < cur.view_count; ++v) {
        view_match_[v] = none;
        if (!prev || cur.snap_all || cur.cut[v] || cut_detected(v))
            continue;
        const uint64_t id = cur.views[v].id;
        if (id == 0) {
            if (v < prev->view_count && prev->views[v].id == 0 && view_kind(prev->views[v]) == view_kind(cur.views[v]))
                view_match_[v] = v;
            continue;
        }
        for (uint32_t u = 0; u < prev->view_count && view_match_[v] == none; ++u)
            if (prev->views[u].id == id)
                view_match_[v] = u;
    }

    // Without smooth motion, marked 2D frame meshes render unblended at their current vertices. If a SL_VIEW_2D view
    // drawing only transformless marked 2D meshes changed projection (e.g. a perspective HUD whose scene FOV zoomed),
    // blending its projection against unblended current vertices would bounce the HUD every tick: snap the view too.
    if (prev && !smooth_motion_) {
        for (uint32_t v = 0; v < cur.view_count; ++v) {
            const uint32_t u = view_match_[v];
            if (u == none || !(cur.views[v].flags & SL_VIEW_2D) ||
                std::memcmp(&prev->views[u].camera.projection, &cur.views[v].camera.projection, sizeof(sl_mat44)) == 0)
                continue;
            bool has_smooth_2d = false;
            bool has_xform_draw = false;
            for (uint32_t d = 0; d < cur.draw_count; ++d) {
                if (cur.draws[d].view.id != v + 1)
                    continue;
                if (cur.draws[d].desc.xform_count != 0) {
                    has_xform_draw = true;
                    break;
                }
                if (cur.draws[d].desc.flags & SL_DRAW_SMOOTH_2D)
                    has_smooth_2d = true;
            }
            if (has_smooth_2d && !has_xform_draw)
                view_match_[v] = none;
        }
    }

    // Frame meshes match by id as transforms do, when their vertices line up, and snap with what their draws' views
    // cut. Those a kit marks SL_DRAW_SMOOTH_2D match only while smooth motion is on; off, each shows as recorded.
    for (uint32_t i = 0; i < cur.mesh_count; ++i) {
        mesh_match_[i] = none;
        mesh_cause_[i] = cur.mesh_snap_cause[i];
        if (gap && mesh_cause_[i] == SL_SNAP_NONE)
            mesh_cause_[i] = SL_SNAP_GAP;
    }
    if (prev) {
        if (smooth_motion_) {
            const auto first_draw_view = [](const Frame& f, Vector<uint32_t>& out) {
                std::fill_n(out.data(), f.mesh_count, none);
                for (uint32_t d = 0; d < f.draw_count; ++d) {
                    const uint32_t id = f.draws[d].desc.mesh.id;
                    if (is_frame_mesh(id) && id <= f.mesh_count && out[id - 1] == none)
                        out[id - 1] = f.draws[d].view.id - 1;
                }
            };
            first_draw_view(cur, place_draws_);
            first_draw_view(*prev, prev_place_draws_);
        }
        uint32_t j = 0;
        for (uint32_t k = 0; k < cur.mesh_sorted_count; ++k) {
            const IdIndex& c = cur.mesh_sorted[k];
            while (j < prev->mesh_sorted_count && prev->mesh_sorted[j].id < c.id)
                ++j;
            if (mesh_cause_[c.index] != SL_SNAP_NONE || j == prev->mesh_sorted_count ||
                prev->mesh_sorted[j].id != c.id || (cur.mesh_smooth[c.index] && !smooth_motion_))
                continue;
            if (j + 1 < prev->mesh_sorted_count && prev->mesh_sorted[j + 1].id == c.id) {
                mesh_cause_[c.index] = SL_SNAP_DUPLICATE;
            } else {
                const uint32_t p = prev->mesh_sorted[j].index;
                const sl_mat44* prev_proj = cur.mesh_smooth[c.index] && prev_place_draws_[p] != none
                                                ? &prev->views[prev_place_draws_[p]].camera.projection
                                                : nullptr;
                const sl_mat44* cur_proj = cur.mesh_smooth[c.index] && place_draws_[c.index] != none
                                               ? &cur.views[place_draws_[c.index]].camera.projection
                                               : nullptr;
                if (same_vertices(prev->mesh_descs[p], cur.mesh_descs[c.index]) &&
                    (!cur.mesh_smooth[c.index] ||
                     near_meshes(prev->mesh_descs[p], cur.mesh_descs[c.index], prev_proj, cur_proj)))
                    mesh_match_[c.index] = p;
            }
        }
        if (smooth_motion_)
            pair_by_place(*prev, cur);
        for (uint32_t d = 0; d < cur.draw_count; ++d) {
            const uint32_t id = cur.draws[d].desc.mesh.id;
            if (is_frame_mesh(id) && id <= cur.mesh_count && mesh_match_[id - 1] != none &&
                cut_detected(cur.draws[d].view.id - 1)) {
                mesh_match_[id - 1] = none;
                mesh_cause_[id - 1] = SL_SNAP_AUTO_CUT;
            }
        }
    }
    // A particle set's previous records, and a 2D mesh's previous vertices where its pair's count differs, are made:
    // each at the place its mesh's data has in the current frame's mesh_data. pair_by_place() made the latter.
    for (uint32_t i = 0; i < cur.mesh_count; ++i) {
        if (mesh_cause_[i] == SL_SNAP_NONE && mesh_match_[i] == none)
            mesh_cause_[i] = SL_SNAP_UNMATCHED;
        previous_meshes_[i] = mesh_match_[i] == none ? sl_mesh_desc{} : prev->mesh_descs[mesh_match_[i]];
        const sl_mesh_desc& m = cur.mesh_descs[i];
        if (mesh_match_[i] == none ||
            (raw(m.primitive) != SL_PRIMITIVE_PARTICLES && previous_meshes_[i].vertex_count == m.vertex_count))
            continue;
        if (previous_made_.empty() && !previous_made_.resize(caps_.frame_mesh_bytes))
            continue;
        uint8_t* out = previous_made_.data() + (static_cast<const uint8_t*>(m.vertices) - cur.mesh_data.data());
        if (raw(m.primitive) == SL_PRIMITIVE_PARTICLES)
            gather_particles(*prev, mesh_match_[i], cur, i, out);
        previous_meshes_[i] = m;
        previous_meshes_[i].vertices = out;
    }

    // A draw matches through its first transform, when that blends: the nth draw of a transform with the nth of
    // its match, if they draw the same range of the same mesh in the same material. Only draws whose color or
    // combiner parameters changed blend them; the rest show the current frame's.
    blended_count_ = 0;
    if (prev)
        for (uint32_t x = 0; x < cur.xform_count; ++x) {
            const uint32_t p = xform_match_[x];
            if (p == none || xform_cause_[x] != SL_SNAP_NONE)
                continue;
            for (uint32_t d = cur.xform_draw[x], e = prev->xform_draw[p]; d != none && e != none;
                 d = cur.next_draw[d], e = prev->next_draw[e]) {
                const sl_draw_desc& a = prev->draws[e].desc;
                const sl_draw_desc& b = cur.draws[d].desc;
                if (a.mesh.id != b.mesh.id || a.material.id != b.material.id || a.range.first != b.range.first ||
                    a.range.count != b.range.count || !params_changed(a, b))
                    continue;
                draw_match_[d] = e;
                blended_draws_[blended_count_++] = d;
            }
        }
    // An instance's draw with an id matches by merge-join on (instance id, model, section), on the same terms, and
    // when its first transform blends. An id given to more than one instance in either frame, or whose owner was
    // forgotten or snapped, matches nothing.
    const uint64_t* forgets = cur.forgets.data();
    const uint64_t* owner_snaps = cur.owner_snaps.data();
    for (uint32_t k = 0, j = 0; prev && k < cur.instance_sorted_count; ++k) {
        const InstanceKey& c = cur.instance_sorted[k];
        while (j < prev->instance_sorted_count && instance_before(prev->instance_sorted[j], c))
            ++j;
        if (j == prev->instance_sorted_count || instance_before(c, prev->instance_sorted[j]))
            continue;
        const InstanceKey& p = prev->instance_sorted[j];
        if (c.repeated || p.repeated || std::binary_search(forgets, forgets + cur.forget_count, owner_prefix(c.id)) ||
            std::binary_search(owner_snaps, owner_snaps + cur.owner_snap_count, owner_prefix(c.id)))
            continue;
        const sl_draw_desc& a = prev->draws[p.draw].desc;
        const sl_draw_desc& b = cur.draws[c.draw].desc;
        if (b.xform_count == 0 || xform_cause_[b.xforms[0].id - 1] != SL_SNAP_NONE || a.mesh.id != b.mesh.id ||
            a.material.id != b.material.id || a.range.first != b.range.first || a.range.count != b.range.count ||
            !params_changed(a, b))
            continue;
        draw_match_[c.draw] = p.draw;
        blended_draws_[blended_count_++] = c.draw;
    }
    if (blended_count_) {
        if (out_draws_.empty())
            (void)out_draws_.resize(caps_.draws);
        uint32_t param_count = 0;
        for (uint32_t k = 0; k < blended_count_; ++k) {
            const uint32_t d = blended_draws_[k];
            if (both_params(prev->draws[draw_match_[d]].desc, cur.draws[d].desc))
                ++param_count;
        }
        bool params_ok = true;
        if (param_count > out_params_.size()) {
            const uint32_t next_cap = std::min(caps_.draws, std::max<uint32_t>(param_count, 16u));
            params_ok = out_params_.resize(next_cap);
        }
        if (out_draws_.empty() || !params_ok) {
            blended_count_ = 0;
        } else {
            std::copy(cur.draws.data(), cur.draws.data() + cur.draw_count, out_draws_.data());
            std::fill(draw_blends_.data(), draw_blends_.data() + cur.draw_count, uint8_t{0});
            uint32_t pidx = 0;
            for (uint32_t k = 0; k < blended_count_; ++k) {
                const uint32_t d = blended_draws_[k];
                draw_blends_[d] = 1;
                if (both_params(prev->draws[draw_match_[d]].desc, cur.draws[d].desc))
                    out_draws_[d].desc.combiner_params = &out_params_[pidx++];
            }
        }
    }
}

// A transform with a motion phase that wrapped holds the current pose between the ticks when its step restarts
// against its step at the pair before (restarts): the console showed the loop's start at the tick, so blending to it
// would play the whole loop backward within one tick. A loop that closes blends forward across its wrap, as any pair.
// Judged only where the pair before was matched too, with a phase of the same period.
void Renderer::judge_phase(const Frame& prev, const Frame& cur, uint32_t i, uint32_t p, const Trs& a, const Trs& b) {
    if (steps_[steps_new_].empty())
        return;
    const XformPhase was = (prev.phase_count && !prev.phases.empty()) ? prev.phases[p] : XformPhase{0.0f, 0.0f};
    const XformPhase& is = cur.phases[i];
    MotionStep step = motion_step(a, b);
    if (was.period == is.period)
        step.frames = loop_place(is.at - was.at, is.period);
    steps_[steps_new_][i] = step;
    if (steps_old_ == none || was.period != is.period || !wrapped(was.at, is.at, is.period))
        return;
    const MotionStep& before = steps_[steps_old_][p];
    if (!before.valid)
        return;
    // Floors in the transform's units, below which a step is not a move: float rounding at its size.
    const float reach = 1.0f + std::max(largest_scale(a.translation), largest_scale(b.translation));
    const float size = 1.0f + std::max(largest_scale(a.scale), largest_scale(b.scale));
    const bool restart = restarts(before.translation, step.translation, 1e-5f * reach) ||
                         restarts(before.rotation, step.rotation, 1e-5f) ||
                         restarts(before.scale, step.scale, 1e-5f * size);
    if (!restart)
        return;
    xform_hold_[i] = smooth_motion_ && split_restart(i, a, b, before, was.at, is.at, is.period) ? 2 : 1;
}

// A restart played forward, its place in the loop moved back at the wrap, splits at the rate its step before went, in
// the motion's frames a tick: the first part goes on from a by that step up to the loop's last key, a frame before the
// period's end, which it reaches at s1; the last comes from b less that step, and reaches the loop's start at s2, as
// many of the step's frames before the tick as b's frame is past the start. Between them the first part's last pose
// holds. A loop the game wrapped short of its period, past its start at the tick, starts the last part where the first
// ends. Exact for a motion at a constant rate; one that speeds up or slows down is off by a part of one step, where the
// hold was off by a whole one.
bool Renderer::split_restart(uint32_t i, const Trs& a, const Trs& b, const MotionStep& before, float was, float is,
                             float period) {
    const float w = loop_place(was, period), c = loop_place(is, period), rate = before.frames;
    if (!(c < w) || !(rate > 0.0f) || !(rate <= 0.5f * period))
        return false;
    Restart& r = restarts_[i];
    r.s1 = std::clamp((period - 1.0f - w) / rate, 0.0f, 1.0f);
    r.s2 = std::max(r.s1, std::clamp(1.0f - c / rate, 0.0f, 1.0f));
    const Quat turn = step_turn(before.rotation);
    r.x1.translation = a.translation + before.translation;
    r.x1.rotation = normalize(turn * a.rotation);
    r.x1.scale = a.scale + before.scale;
    r.x2.translation = b.translation - before.translation;
    r.x2.rotation = normalize(conjugate(turn) * b.rotation);
    r.x2.scale = b.scale - before.scale;
    restart_list_[restart_count_++] = i;
    return true;
}

void Renderer::detect_cuts(const Frame& cur) {
    std::fill_n(view_candidates_.data(), cur.view_count, 0u);
    std::fill_n(view_jumps_.data(), cur.view_count, 0u);
    for (uint32_t d = 0; d < cur.draw_count; ++d) {
        const sl_resolved_draw& draw = cur.draws[d];
        const uint32_t v = draw.view.id - 1;
        for (uint32_t r = 0; r < draw.desc.xform_count; ++r) {
            const uint32_t i = draw.desc.xforms[r].id - 1;
            if (xform_match_[i] != none || jumped(xform_cause_[i])) {
                ++view_candidates_[v];
                view_jumps_[v] += jumped(xform_cause_[i]) ? 1u : 0u;
            }
        }
    }
    // Everything a cut view's draws use that would have blended, or jumped, snaps as the cut, texture matrices
    // included, though only the placing transforms count toward the detection.
    const auto snap = [this](sl_xform x) {
        if (x.id == 0)
            return;
        const uint32_t i = x.id - 1;
        if (xform_match_[i] != none || jumped(xform_cause_[i])) {
            xform_match_[i] = none;
            xform_cause_[i] = SL_SNAP_AUTO_CUT;
        }
    };
    for (uint32_t d = 0; d < cur.draw_count; ++d) {
        const sl_resolved_draw& draw = cur.draws[d];
        if (!cut_detected(draw.view.id - 1))
            continue;
        for (uint32_t r = 0; r < draw.desc.xform_count; ++r)
            snap(draw.desc.xforms[r]);
        for (uint32_t r = 0; r < draw.desc.texture_xform_count; ++r)
            snap(draw.desc.texture_xforms[r]);
        for (uint32_t r = 0; r < draw.desc.light_count; ++r)
            if (draw.desc.lights[r].id)
                snap(cur.lights[draw.desc.lights[r].id - 1].xform);
    }
}

bool Renderer::cut_detected(uint32_t view) const {
    return view_candidates_[view] >= min_cut_uses && view_jumps_[view] * 2 > view_candidates_[view];
}

void Renderer::wrap_scrolls(const Frame& prev, const Frame& cur) {
    for (uint32_t k = 0; k < wrap_candidate_count_; ++k)
        xform_wrap_[wrap_candidates_[k]] = wrap_candidate;
    // Each candidate's uses: as the last matrix of a generator's coordinates, the wraps of the textures they reach;
    // as any other matrix of a generator, a draw's transform or a light's, none.
    const auto use = [this](sl_xform x, uint8_t s, uint8_t t) {
        if (x.id == 0 || !(xform_wrap_[x.id - 1] & wrap_candidate))
            return;
        uint8_t& w = xform_wrap_[x.id - 1];
        w = static_cast<uint8_t>(wrap_candidate | join_wrap(w & 3u, s) | join_wrap(w >> 2 & 3u, t) << 2);
    };
    for (uint32_t d = 0; d < cur.draw_count; ++d) {
        const sl_draw_desc& desc = cur.draws[d].desc;
        for (uint32_t r = 0; r < desc.xform_count; ++r)
            use(desc.xforms[r], wrap_none, wrap_none);
        const uint32_t entries = desc.texture_xform_count;
        for (uint32_t e = 0; e < entries; ++e) {
            const sl_xform x = desc.texture_xforms[e];
            if (x.id == 0 || !(xform_wrap_[x.id - 1] & wrap_candidate))
                continue;
            const TexgenUse& gens = texgen_uses_[handle_index(desc.material.id)];
            const uint32_t n = e % SL_COMBINER_MAX_TEXGENS;
            if (n >= gens.count)
                continue; // no generator reads it
            const bool post = e >= SL_COMBINER_MAX_TEXGENS;
            const bool has_post = !post && n + SL_COMBINER_MAX_TEXGENS < entries &&
                                  desc.texture_xforms[n + SL_COMBINER_MAX_TEXGENS].id != 0;
            if (has_post || !((post ? gens.post_last : gens.matrix_last) >> n & 1u)) {
                use(x, wrap_none, wrap_none);
                continue;
            }
            for (uint32_t slot = 0; slot < desc.texture_count && slot < SL_DRAW_MAX_TEXTURES; ++slot)
                if ((gens.slots[n] >> slot & 1u) && desc.textures[slot].texture.id)
                    use(x, wrap_of(desc.textures[slot].sampler.wrap_u), wrap_of(desc.textures[slot].sampler.wrap_v));
        }
    }
    for (uint32_t l = 0; l < cur.light_count; ++l)
        use(cur.lights[l].xform, wrap_none, wrap_none);
    for (uint32_t k = 0; k < wrap_candidate_count_; ++k) {
        const uint32_t i = wrap_candidates_[k];
        const uint8_t w = xform_wrap_[i];
        xform_wrap_[i] = wrap_unseen;
        const uint32_t p = xform_match_[i];
        if (p == none)
            continue; // a cut snapped it
        const sl_mat34& a = prev.xforms[p].world;
        const sl_mat34& b = cur.xforms[i].world;
        const float s = whole_repeats(b.m[0][3] - a.m[0][3], w & 3u);
        const float t = whole_repeats(b.m[1][3] - a.m[1][3], w >> 2 & 3u);
        if (s != 0.0f || t != 0.0f)
            wrap_shifts_[wrap_shift_count_++] = {i, s, t};
    }
}

sl_mat34 Renderer::shifted(const sl_mat34& before, uint32_t xform) const {
    sl_mat34 m = before;
    for (uint32_t k = 0; k < wrap_shift_count_; ++k) {
        if (wrap_shifts_[k].xform == xform) {
            m.m[0][3] += wrap_shifts_[k].s;
            m.m[1][3] += wrap_shifts_[k].t;
        }
    }
    return m;
}

void Renderer::log_unexplained(const Frame& cur) const {
    for (uint32_t i = 0; i < cur.xform_count; ++i) {
        if (!unexplained(xform_cause_[i]))
            continue;
        // The view of the first draw that uses it.
        uint32_t view = 0;
        for (uint32_t d = 0; d < cur.draw_count && !view; ++d) {
            const sl_draw_desc& desc = cur.draws[d].desc;
            for (uint32_t r = 0; r < desc.xform_count && !view; ++r)
                view = desc.xforms[r].id == i + 1 ? cur.draws[d].view.id : 0;
            for (uint32_t r = 0; r < desc.texture_xform_count && !view; ++r)
                view = desc.texture_xforms[r].id == i + 1 ? cur.draws[d].view.id : 0;
        }
        static constexpr const char* causes[SL_SNAP_CAUSE_COUNT] = {"none",     "unmatched", "explicit",  "forget",
                                                                    "cut",      "all",       "duplicate", "rotation",
                                                                    "distance", "gap",       "auto-cut"};
        const uint8_t cause = xform_cause_[i];
        SL_DEBUG("render", "unexplained snap: frame %llu at %.3f ms, %s, transform %u id %016llx owner %llx, view %u",
                 static_cast<unsigned long long>(cur.serial),
                 cur.sim_ns == UINT64_MAX ? -1.0 : static_cast<double>(cur.sim_ns) / 1e6,
                 cause < SL_SNAP_CAUSE_COUNT ? causes[cause] : "?", i + 1,
                 static_cast<unsigned long long>(cur.xforms[i].id),
                 static_cast<unsigned long long>(cur.xforms[i].id >> 24), view);
    }
}

bool Renderer::track_motion(const Frame& cur, bool cpu) {
    // The last present's values are this one's history while the pair is the same, or across a new pair for what
    // the pair matched. A frame the display skipped is not judged: a snap inside it goes unseen.
    const bool same_pair = shown_serial_ == cur.serial;
    for (uint32_t i = 0; cpu && i < cur.xform_count; ++i) {
        previous_xforms_[i] = out_xforms_[i];
        xform_history_[i] = 0;
    }
    // Only ids the frame has once have history, and only they are remembered.
    const auto repeated = [&cur](uint32_t k) {
        return (k > 0 && cur.sorted[k - 1].id == cur.sorted[k].id) ||
               (k + 1 < cur.sorted_count && cur.sorted[k + 1].id == cur.sorted[k].id);
    };
    // The same history for a sink that blends (Pairing): the last present's index each continues, after a new pair,
    // and within the pair its own.
    if (!same_pair) {
        std::fill_n(xform_cross_.data(), cur.xform_count, none);
        std::fill_n(xform_same_.data(), cur.xform_count, none);
        for (uint32_t k = 0; k < cur.sorted_count; ++k)
            if (!repeated(k))
                xform_same_[cur.sorted[k].index] = cur.sorted[k].index;
    }
    if (cpu || !same_pair) {
        uint32_t j = 0;
        for (uint32_t k = 0; k < cur.sorted_count; ++k) {
            const IdIndex& c = cur.sorted[k];
            while (j < shown_xform_count_ && shown_xforms_[j].id < c.id)
                ++j;
            // A transform that holds its pose (judge_phase) jumped at the pair, as one that snaps; one shown in parts
            // goes on from where it was, and jumps within the pair.
            if (j == shown_xform_count_ || shown_xforms_[j].id != c.id || repeated(k) ||
                !(same_pair || (xform_match_[c.index] != none && xform_hold_[c.index] != 1)))
                continue;
            if (!same_pair)
                xform_cross_[c.index] = shown_xforms_[j].index;
            if (cpu && shown_worlds_) {
                previous_xforms_[c.index] = shown_xforms_[j].world;
                xform_history_[c.index] = 1;
            }
        }
        shown_xform_count_ = 0;
        for (uint32_t k = 0; k < cur.sorted_count; ++k)
            if (!repeated(k))
                shown_xforms_[shown_xform_count_++] = {cur.sorted[k].id, cur.sorted[k].index,
                                                       out_xforms_[cur.sorted[k].index]};
    }
    shown_worlds_ = cpu;

    // Views as match() pairs them: by id, or by place when neither has one and they are alike.
    for (uint32_t v = 0; v < cur.view_count; ++v) {
        const uint64_t id = cur.views[v].id;
        uint32_t u = none;
        if (id == 0) {
            if (v < shown_view_count_ && shown_views_[v].id == 0 && shown_views_[v].kind == view_kind(cur.views[v]))
                u = v;
        } else {
            for (uint32_t w = 0; w < shown_view_count_ && u == none; ++w)
                if (shown_views_[w].id == id)
                    u = w;
        }
        const bool history = u != none && (same_pair || view_match_[v] != none);
        previous_cameras_[v] = history ? shown_views_[u].camera : out_views_[v].camera;
        view_history_[v] = history ? 1 : 0;
    }
    for (uint32_t v = 0; v < cur.view_count; ++v)
        shown_views_[v] = {cur.views[v].id, view_kind(cur.views[v]), out_views_[v].camera};
    shown_view_count_ = cur.view_count;
    shown_serial_ = cur.serial;
    return same_pair;
}

bool Renderer::copies_pending(const Frame& frame) const {
    if (frame.serial <= copied_serial_.load(std::memory_order_acquire))
        return false;
    for (uint32_t c = 0; c < frame.copy_count; ++c)
        if (frame.copy_ok[c])
            return true;
    return false;
}

void Renderer::draw_unpresented(uint32_t slot) {
    wait_prepared(slot, present_waits_, present_wait_ns_);
    const Frame& f = frames_[slot];
    if (alone_xforms_.empty() && !alone_xforms_.resize(caps_.xforms))
        return;
    if (alone_cameras_.empty() && !alone_cameras_.resize(caps_.views))
        return;
    if (alone_previous_meshes_.empty() && !alone_previous_meshes_.resize(caps_.frame_meshes))
        return;
    if (f.normal_count && alone_normals_.empty() && !alone_normals_.resize(caps_.xforms))
        return;
    // As a present at alpha 1 with no previous frame would show it, from its own record.
    for (uint32_t i = 0; i < f.xform_count; ++i)
        alone_xforms_[i] = f.xforms[i].world;
    for (uint32_t i = 0; f.normal_count && i < f.xform_count; ++i)
        alone_normals_[i] = f.has_normal[i] ? f.normals[i] : alone_xforms_[i];
    for (uint32_t v = 0; v < f.view_count; ++v)
        alone_cameras_[v] = f.views[v].camera;
    sl_resolved_frame r{};
    r.serial = f.serial;
    r.alpha = 1.0f;
    r.view_count = f.view_count;
    r.views = f.views.data();
    r.draw_count = f.draw_count;
    r.draws = f.draws.data();
    r.copy_count = f.copy_count;
    r.copies = f.copies.data();
    r.frame_mesh_count = f.mesh_count;
    r.frame_meshes = f.mesh_descs.data();
    r.previous_frame_meshes = alone_previous_meshes_.data();
    r.frame_mesh_snaps = alone_zeros_.data();
    r.xform_count = f.xform_count;
    r.xforms = alone_xforms_.data();
    r.snaps = alone_zeros_.data();
    r.previous_xforms = alone_xforms_.data();
    r.xform_history = alone_zeros_.data();
    r.previous_cameras = alone_cameras_.data();
    r.view_history = alone_zeros_.data();
    r.light_count = f.light_count;
    r.lights = f.lights.data();
    r.normal_xforms = f.normal_count ? alone_normals_.data() : nullptr;
    sink_->draw_unpresented(r, f);
    copied_serial_.store(f.serial, std::memory_order_release);
    drawn_unpresented_.fetch_add(1, std::memory_order_relaxed);
}

sl_result Renderer::present(float alpha, sl_resolved_frame* out) {
    std::lock_guard presenting(present_mutex_);
    uint32_t prev_slot, cur_slot;
    sink_->release_shown(false); // before the frames it showed can go
    // A window that presents late (sl_window_alpha, sonar.video.present_delay) names the tick its alpha is in: the
    // pair whose newer frame is that tick's. Once the next frame is submitted that is the pair this present's
    // predecessor showed, which stays held; else the latest, as without one.
    const uint64_t shown_ns = shown_tick_ns_.exchange(UINT64_MAX, std::memory_order_acq_rel);
    {
        std::lock_guard lock(mutex_);
        const bool earlier = shown_ns != UINT64_MAX && latest_[1] != none && held_[1] != none &&
                             frames_[latest_[1]].sim_ns > shown_ns && frames_[held_[1]].sim_ns == shown_ns;
        if (!earlier) {
            held_[0] = latest_[0];
            held_[1] = latest_[1];
        }
        prev_slot = held_[0];
        cur_slot = held_[1];
    }
    if (cur_slot == none) {
        sink_->drain_uploads();
        return SL_ERROR_NOT_FOUND;
    }
    // Prepared on a worker since their submits, so almost always done.
    if (prev_slot != none)
        wait_prepared(prev_slot, present_waits_, present_wait_ns_);
    wait_prepared(cur_slot, present_waits_, present_wait_ns_);
    const Frame& cur = frames_[cur_slot];
    const Frame* prev = prev_slot == none ? nullptr : &frames_[prev_slot];
    // The effects, then the target this present draws into, before anything is drawn into it; and the texture packs
    // asked for, or a followed window's settings ask for, unless goldens hold them off.
    apply_effects();
    sink_->fit_target();
    bool packs = packs_asked_;
    bool smooth = smooth_motion_asked_;
    if (const WindowSystem* windows = window_system(); windows) {
        (void)windows->followed_texture_packs(&packs);
        (void)windows->followed_smooth_motion(&smooth);
    }
    packs_.set(packs && !packs_held_off_.load(std::memory_order_relaxed));
    apply_texture_detail();
    // The older frame, replaced once before any present showed it: this is the last present that can run its copies
    // before a later frame binds their targets. Drawn into the target the present fitted, as its own present would have
    // drawn it, and before the match, which leaves the presenter's state as it was.
    if (prev && copies_pending(*prev))
        draw_unpresented(prev_slot);
    if constexpr (slot_count <= 2) {
        for (uint32_t i = 0; i < cur.xform_count; ++i)
            out_xforms_[i] = cur.xforms[i].world;
        if (cur.normal_count && out_normals_.empty())
            (void)out_normals_.resize(caps_.xforms);
        for (uint32_t i = 0; cur.normal_count && !out_normals_.empty() && i < cur.xform_count; ++i)
            out_normals_[i] = cur.has_normal[i] ? cur.normals[i] : out_xforms_[i];
        for (uint32_t v = 0; v < cur.view_count; ++v)
            out_views_[v] = cur.views[v];
        window_frame_resolved(cur.serial);
        sl_resolved_frame r{};
        r.serial = cur.serial;
        r.previous_serial = 0;
        r.alpha = 1.0f;
        r.view_count = cur.view_count;
        r.views = out_views_.data();
        r.draw_count = cur.draw_count;
        r.draws = cur.draws.data();
        r.draw_blends = nullptr;
        r.copy_count = cur.copy_count;
        r.copies = cur.copies.data();
        r.frame_mesh_count = cur.mesh_count;
        r.frame_meshes = cur.mesh_descs.data();
        r.previous_frame_meshes = nullptr;
        r.frame_mesh_snaps = alone_zeros_.data();
        r.xform_count = cur.xform_count;
        r.xforms = out_xforms_.data();
        r.snaps = alone_zeros_.data();
        r.previous_xforms = out_xforms_.data();
        r.xform_history = alone_zeros_.data();
        r.previous_cameras = nullptr;
        r.view_history = alone_zeros_.data();
        r.light_count = cur.light_count;
        r.lights = cur.lights.data();
        r.normal_xforms = cur.normal_count && !out_normals_.empty() ? out_normals_.data() : nullptr;
        sink_->present(r, cur, nullptr, nullptr);
        presented_.fetch_add(1, std::memory_order_relaxed);
        last_presented_.serial = r.serial;
        last_presented_.previous_serial = 0;
        last_presented_.alpha = 1.0f;
        std::fill(std::begin(last_presented_.snap_counts), std::end(last_presented_.snap_counts), 0u);
        has_presented_ = true;
        if (cur.serial > copied_serial_.load(std::memory_order_relaxed))
            copied_serial_.store(cur.serial, std::memory_order_release);
        if (out) {
            *out = r;
        } else {
            // Direct-present consoles draw each submitted frame once; release the presented slot immediately so
            // collect() on the game thread can synchronously reclaim evicted meshes instead of piling them in pending_.
            std::lock_guard lock(mutex_);
            held_[0] = none;
            held_[1] = none;
            if (latest_[1] == cur_slot && !WindowSystem::overlay_visible())
                latest_[1] = none;
        }
        return SL_OK;
    }
    if (matched_[0] != (prev ? prev->serial : 0) || matched_[1] != cur.serial) {
        smooth_motion_ = smooth;
        smooth_shown_.store(smooth, std::memory_order_relaxed);
        match(prev, cur);
    }

    // A tick that has begun without submitting a frame (a load, a stall) leaves cur its latest: hold it, since
    // blending would replay the step into cur once per tick until the next frame arrives. Presented late, the tick is
    // the one named; a pair newer than it (its predecessor's pair let go) shows its older frame.
    const uint64_t tick_ns = shown_ns != UINT64_MAX ? shown_ns : tick_sim_ns_.load(std::memory_order_acquire);
    const bool held = cur.sim_ns != UINT64_MAX && tick_ns != UINT64_MAX && tick_ns > cur.sim_ns;
    const bool ahead = shown_ns != UINT64_MAX && cur.sim_ns != UINT64_MAX && cur.sim_ns > shown_ns;
    const float clamped = held || std::isnan(alpha) ? 1.0f : ahead ? 0.0f : std::clamp(alpha, 0.0f, 1.0f);
    if (held)
        presents_held_.fetch_add(1, std::memory_order_relaxed);
    // Below the smallest normal float the alpha is 0, as on a GPU that flushes it (math.hpp, slerp_at).
    const float t = clamped < std::numeric_limits<float>::min() ? 0.0f : clamped;
    // A sink that blends the transforms itself gets them unblended, its current world matrices once a frame, unless
    // out asks for them.
    const bool cpu = !sink_->blends() || out;
    if (cpu) {
        filled_serial_ = 0;
        for (uint32_t i = 0; i < cur.xform_count; ++i) {
            const uint32_t p = xform_match_[i];
            const XformRecord& b = cur.xforms[i];
            if (p == none || t >= 1.0f) {
                out_xforms_[i] = b.world;
            } else if (t <= 0.0f) {
                out_xforms_[i] = prev->xforms[p].world;
            } else if (b.flags & SL_XFORM_LERP) {
                out_xforms_[i] = wrap_shift_count_ ? lerp_elements(shifted(prev->xforms[p].world, i), b.world, t)
                                                   : lerp_elements(prev->xforms[p].world, b.world, t);
            } else if (xform_relative_[i]) {
                // The root is earlier, so its presented matrix is already out, blended or snapped. A motion that
                // restarted holds its current pose or shows its parts (judge_phase), under its root as it blends.
                const Mat34 root(out_xforms_[b.root - 1]);
                out_xforms_[i] =
                    xform_hold_[i] == 2
                        ? root * blend_restart(restarts_[i], prev->local[p], cur.local[i], t)
                        : root * blend_trs(xform_hold_[i] ? cur.local[i] : prev->local[p], cur.local[i], t);
            } else if (xform_hold_[i] == 2) {
                out_xforms_[i] = blend_restart(restarts_[i], prev->trs[p], cur.trs[i], t);
            } else {
                out_xforms_[i] = blend_trs(xform_hold_[i] ? cur.trs[i] : prev->trs[p], cur.trs[i], t);
            }
        }
        // A normal matrix blends element by element when its transform blends and both frames set one; otherwise it
        // is the current frame's, or the transform's own matrix when the current frame sets none for it.
        if (cur.normal_count && out_normals_.empty())
            (void)out_normals_.resize(caps_.xforms);
        for (uint32_t i = 0; cur.normal_count && !out_normals_.empty() && i < cur.xform_count; ++i) {
            const uint32_t p = xform_match_[i];
            if (!cur.has_normal[i])
                out_normals_[i] = out_xforms_[i];
            else if (p == none || t >= 1.0f || !prev->normal_count || !prev->has_normal[p] || xform_hold_[i])
                out_normals_[i] = cur.normals[i];
            else
                out_normals_[i] = lerp_elements(prev->normals[p], cur.normals[i], t);
        }
    } else if (filled_serial_ != cur.serial) {
        for (uint32_t i = 0; i < cur.xform_count; ++i)
            out_xforms_[i] = cur.xforms[i].world;
        if (cur.normal_count && out_normals_.empty())
            (void)out_normals_.resize(caps_.xforms);
        for (uint32_t i = 0; cur.normal_count && !out_normals_.empty() && i < cur.xform_count; ++i)
            out_normals_[i] = cur.has_normal[i] ? cur.normals[i] : out_xforms_[i];
        filled_serial_ = cur.serial;
    }
    // Cameras between 0 and 1 blend from their pairs, made at the pair's first such present.
    const bool between = t > 0.0f && t < 1.0f;
    for (uint32_t v = 0; between && !cameras_paired_ && v < cur.view_count; ++v)
        if (view_match_[v] != none)
            pair_cameras(prev->views[view_match_[v]].camera, cur.views[v].camera, camera_pairs_[v]);
    cameras_paired_ = cameras_paired_ || between;
    for (uint32_t v = 0; v < cur.view_count; ++v) {
        out_views_[v] = cur.views[v];
        const uint32_t u = view_match_[v];
        if (u == none || t >= 1.0f)
            continue;
        out_views_[v].camera = t <= 0.0f
                                   ? prev->views[u].camera
                                   : blend_camera(camera_pairs_[v], prev->views[u].camera, cur.views[v].camera, t);
    }
    // A view over the scene (SL_VIEW_OVER_SCENE) recorded with the camera of the scene view before it, its draws in
    // that view's world, shows through the camera that view shows, paired, cut or new as it is, so its draws stay
    // where the world shows them between the ticks; its projection too where the two are the same.
    for (uint32_t v = 0, scene = none; t < 1.0f && v < cur.view_count; ++v) {
        const sl_view_desc& d = cur.views[v];
        if (!(d.flags & (SL_VIEW_2D | SL_VIEW_OVER_SCENE | SL_VIEW_SHADOW_MAP)) && !orthographic(d.camera.projection)) {
            scene = v;
            continue;
        }
        if ((d.flags & (SL_VIEW_2D | SL_VIEW_OVER_SCENE)) != SL_VIEW_OVER_SCENE || scene == none)
            continue;
        const sl_view_desc& s = cur.views[scene];
        if (d.target != s.target || std::memcmp(&d.camera.view, &s.camera.view, sizeof d.camera.view) != 0)
            continue;
        out_views_[v].camera.view = out_views_[scene].camera.view;
        if (std::memcmp(&d.camera.projection, &s.camera.projection, sizeof d.camera.projection) == 0)
            out_views_[v].camera.projection = out_views_[scene].camera.projection;
    }
    // At 1 every draw is the current frame's as recorded.
    const bool blends = blended_count_ && t < 1.0f;
    for (uint32_t k = 0; blends && k < blended_count_; ++k) {
        const uint32_t d = blended_draws_[k];
        const sl_draw_desc& a = prev->draws[draw_match_[d]].desc;
        const sl_draw_desc& b = cur.draws[d].desc;
        sl_draw_desc& shown = out_draws_[d].desc;
        if (t <= 0.0f) {
            shown.color = a.color;
            if (shown.combiner_params)
                *const_cast<sl_combiner_params*>(shown.combiner_params) = *a.combiner_params;
            continue;
        }
        shown.color = {lerp(a.color.x, b.color.x, t), lerp(a.color.y, b.color.y, t), lerp(a.color.z, b.color.z, t),
                       lerp(a.color.w, b.color.w, t)};
        if (shown.combiner_params)
            blend_params(*a.combiner_params, *b.combiner_params, t,
                         *const_cast<sl_combiner_params*>(shown.combiner_params));
    }

    const bool same_pair = track_motion(cur, cpu);

    window_frame_resolved(cur.serial);
    sl_resolved_frame r{};
    r.serial = cur.serial;
    r.previous_serial = prev ? prev->serial : 0;
    r.alpha = t;
    r.view_count = cur.view_count;
    r.views = out_views_.data();
    r.draw_count = cur.draw_count;
    r.draws = blends ? out_draws_.data() : cur.draws.data();
    r.draw_blends = blends ? draw_blends_.data() : nullptr;
    r.copy_count = cur.copy_count;
    r.copies = cur.copies.data();
    r.frame_mesh_count = cur.mesh_count;
    r.frame_meshes = cur.mesh_descs.data();
    r.previous_frame_meshes = previous_meshes_.data();
    r.frame_mesh_snaps = mesh_cause_.data();
    r.xform_count = cur.xform_count;
    r.xforms = out_xforms_.data();
    r.snaps = xform_cause_.data();
    std::copy(std::begin(snap_counts_), std::end(snap_counts_), r.snap_counts);
    r.previous_xforms = cpu ? previous_xforms_.data() : out_xforms_.data();
    r.xform_history = cpu ? xform_history_.data() : alone_zeros_.data();
    r.previous_cameras = previous_cameras_.data();
    r.view_history = view_history_.data();
    r.light_count = cur.light_count;
    r.lights = cur.lights.data();
    r.normal_xforms = cur.normal_count && !out_normals_.empty() ? out_normals_.data() : nullptr;
    if (sink_->blends()) {
        const Pairing pairing{xform_match_.data(), xform_relative_.data(), xform_cross_.data(), xform_same_.data(),
                              same_pair,           wrap_shifts_.data(),    wrap_shift_count_,   xform_hold_.data(),
                              restarts_.data(),    restart_list_.data(),   restart_count_};
        sink_->present(r, cur, prev, &pairing);
    } else {
        sink_->present(r, cur, prev, nullptr);
    }
    presented_.fetch_add(1, std::memory_order_relaxed);
    last_presented_.serial = r.serial;
    last_presented_.previous_serial = r.previous_serial;
    last_presented_.alpha = r.alpha;
    std::copy(std::begin(snap_counts_), std::end(snap_counts_), last_presented_.snap_counts);
    has_presented_ = true;
    // Presented as current, its copies ran; none older is drawn unpresented from now on.
    if (cur.serial > copied_serial_.load(std::memory_order_relaxed))
        copied_serial_.store(cur.serial, std::memory_order_release);
    if (out)
        *out = r;
    return SL_OK;
}

sl_result Renderer::read_pixels(void* out, size_t capacity, uint32_t row_bytes) {
    return out ? sink_->read_pixels(out, capacity, row_bytes) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result Renderer::target_size(uint32_t* width, uint32_t* height) const {
    if (!width || !height)
        return SL_ERROR_INVALID_ARGUMENT;
    const std::shared_lock lock(sink_mutex_);
    return sink_->target_size(*width, *height) ? SL_OK : SL_ERROR_UNSUPPORTED;
}

sl_result Renderer::target_layout(sl_target_layout* out) const {
    if (!out)
        return SL_ERROR_INVALID_ARGUMENT;
    const std::shared_lock lock(sink_mutex_);
    return sink_->target_layout(*out) ? SL_OK : SL_ERROR_UNSUPPORTED;
}

sl_result Renderer::samples(uint32_t* samples) const {
    if (!samples)
        return SL_ERROR_INVALID_ARGUMENT;
    const std::shared_lock lock(sink_mutex_);
    const uint32_t made = sink_->samples();
    if (!made)
        return SL_ERROR_UNSUPPORTED;
    *samples = made;
    return SL_OK;
}

} // namespace sonar::render
