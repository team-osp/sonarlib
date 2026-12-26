// SPDX-License-Identifier: GPL-3.0-or-later
#include "render/classes.hpp"

#include "render/lights.hpp"
#include "render/place.hpp"
#include "render/reflections.hpp"
#include "render/user_files.hpp"

#include <sonar/base/hash.hpp>
#include <sonar/dev/render.h>
#include <sonar/log.h>
#include <sonar/base/memory.hpp>
#include <sonar/fs.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sonar::render {
namespace {

constexpr const char* class_names[class_count] = {"unknown", "world",  "character",   "sky",
                                                  "water",   "effect", "blob_shadow", "hud"};
constexpr const char* reason_names[static_cast<uint32_t>(ClassReason::count)] = {
    "none",       "refused", "view_2d",        "orthographic", "anchored",    "rule",   "kit",
    "scrolling",  "decal",   "mask",           "reads_alpha",  "moving_quad", "moving", "particles",
    "frame_mesh", "skinned", "follows_camera", "world",        "shadow_map",  "warped", "owned_ground"};

struct FlagName {
    const char* name;
    uint32_t flag;
};
constexpr FlagName flag_names[] = {{"static", SL_DRAW_STATIC},
                                   {"lit", SL_DRAW_LIT},
                                   {"casts_shadows", SL_DRAW_CASTS_SHADOWS},
                                   {"receives_shadows", SL_DRAW_RECEIVES_SHADOWS},
                                   {"reflective", SL_DRAW_REFLECTIVE},
                                   {"order_independent", SL_DRAW_ORDER_INDEPENDENT},
                                   {"gives_light", SL_DRAW_GIVES_LIGHT}};
// The flags a rule may add or take away: all but order-independence, which is the kit's.
constexpr uint32_t rule_flags = SL_DRAW_STATIC | SL_DRAW_LIT | SL_DRAW_CASTS_SHADOWS | SL_DRAW_RECEIVES_SHADOWS |
                                SL_DRAW_REFLECTIVE | SL_DRAW_GIVES_LIGHT;

// Thresholds.
constexpr float flat_ratio = 0.1f;           // smallest side under a tenth of the largest
constexpr float level_cosine = 0.9063f;      // the flat side's normal within 25 degrees of +Y
constexpr float layer_meters = 0.1f;         // a layer's most distance from the surface it lies on, in meters
constexpr float layer_share = 0.01f;         // or without world_meter, of that surface's largest side
constexpr float moved_distance = 1e-3f;      // a translation that changed by more moved
constexpr float matrix_change = 1e-5f;       // a texture matrix element that changed by more moved
constexpr float sky_tolerance = 0.01f;       // a sky's place from the camera holds within 1 %
constexpr uint16_t sky_ticks = 8;            // for this many ticks in which the camera moved
constexpr uint8_t moving_frames = 30;        // a transform that moved this many classed frames ago still moves
constexpr uint32_t shape_samples = 4096;     // elements a range's box is sampled over
constexpr uint32_t level_bins = 256;         // a flat range's thickness is counted in, for its level
constexpr uint32_t glow_samples = 4096;      // triangles a range's glow pieces are sampled over
constexpr uint32_t frame_glow_samples = 512; // the same for a frame mesh's, found again each frame
// The light a glow gives, as pso-rewritten's: a map's static glow (a fixed light, a lamp) at 0.6 of the color it shows,
// in linear light, out to 11 meters, less for a dim one (its peak's square root against 0.6's, down to 0.4 of it),
// and none below a peak of 0.01; one that moves (an effect's, a spark's) at its full color out to 5 meters, none from
// a glow wider than that, a flash across the screen, its texture's glow in linear light times its tint as it is (the
// color it shows over a white texture), as pso-rewritten's particle lights take it. Its coverage is its glow's area
// against a fifth of its reach squared, so many small sparks light as much as one glow of their area (merge_lights).
constexpr float fixed_reach_meters = 8.0f, moving_reach_meters = 6.5f;
constexpr float fixed_intensity = 0.52f, moving_intensity = 1.00f;
constexpr float fixed_least_peak = 0.01f, fixed_least_reach = 0.4f;
constexpr float coverage_side = 0.2f;
// An effect's glow near grey (spray, mist, rain, ripples) shows the light around it rather than giving its own: its
// light is weighed by how colored the glow shows, 1 less its least channel over its greatest, none below pale_chroma,
// all from colored_chroma, smoothly between. A fire's, a photon's or a saber's glow is colored.
constexpr float pale_chroma = 0.1f, colored_chroma = 0.25f;
// A draw's light comes and goes by steps a frame, never at once, as the game's culling or its draw distance adds or
// drops what gives it: one new to its view from a sixth of its light, a sixth more each frame, and one gone from it at
// its last place, an eighth less each frame (fade_lights). A light is the last frame's of its view and kind nearest it
// within half its reach. All of a view's come at once on its first frame, on the first after a cut and on the first
// that wants lights, as a run started with them shows them. An effect's light comes and goes with its effect, as the
// spell or the shot it lights does, so a shot leaves no trail; a kit's light of the scene is the frame's as the kit
// gives it.
constexpr float fade_in_step = 1.0f / 6.0f, fade_out_step = 1.0f / 8.0f;
// Without the world's units (sl_render_desc.world_meter 0), a light's reach in its glow's (or piece's) largest sides,
// a fixed one's as pso-rewritten's Forest gate lamp beside its size (110 by 5.65).
constexpr float light_reach_sides = 4.0f, fixture_reach_sides = 20.0f;
constexpr uint32_t max_glow_pieces = 32; // pieces of a range that gives light; past them a triangle joins the nearest
constexpr uint64_t sweep_every = 256;    // classed frames between sweeps of the across-ticks state
constexpr uint64_t sweep_age = 64;       // entries not seen for this many are dropped

// ---- Wanted, hidden, the generation and the snapshot ----------------------------------------------------------

constexpr uint32_t want_hidden = 4; // g_wanted's bit for a class hidden, beside classes_want_page and _goldens

std::atomic<uint32_t> g_wanted{0};
std::atomic<uint32_t> g_hidden{0};
std::atomic<uint32_t> g_reload{0};
std::atomic<uint32_t> g_generation{0};
std::atomic<uint32_t> g_generation_counter{0};

std::mutex g_snapshot_mutex;
ClassesSnapshot g_snapshot;
bool g_snapshot_valid = false;

uint32_t next_generation() {
    uint32_t g = g_generation_counter.fetch_add(1, std::memory_order_relaxed) + 1;
    if (g == 0)
        g = g_generation_counter.fetch_add(1, std::memory_order_relaxed) + 1;
    return g;
}

void copy_text(char (&out)[class_text_max], std::string_view text) {
    const size_t n = std::min(text.size(), sizeof out - 1);
    if (n) // an empty view's data may be null
        std::memcpy(out, text.data(), n);
    out[n] = '\0';
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r'))
        s.remove_suffix(1);
    return s;
}

// The next token of s, separated by spaces or tabs, taken off its front.
std::string_view token(std::string_view& s) {
    s = trim(s);
    size_t n = 0;
    while (n < s.size() && s[n] != ' ' && s[n] != '\t')
        ++n;
    const std::string_view t = s.substr(0, n);
    s.remove_prefix(n);
    return t;
}

// light=RRGGBB's digits, as light_color_set | 0xRRGGBB.
bool parse_light(std::string_view digits, uint32_t* out) {
    if (digits.size() != 6)
        return false;
    uint32_t v = 0;
    for (const char c : digits) {
        uint32_t d = 0;
        if (c >= '0' && c <= '9')
            d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f')
            d = static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F')
            d = static_cast<uint32_t>(c - 'A' + 10);
        else
            return false;
        v = v << 4 | d;
    }
    *out = light_color_set | v;
    return true;
}

// reach=N's number: finite and above 0.
bool parse_reach(std::string_view text, float* out) {
    if (text.empty() || text.size() > 31)
        return false;
    char buffer[32];
    std::memcpy(buffer, text.data(), text.size());
    buffer[text.size()] = '\0';
    char* end = nullptr;
    const float v = std::strtof(buffer, &end);
    if (end != buffer + text.size() || !std::isfinite(v) || !(v > 0.0f))
        return false;
    *out = v;
    return true;
}

bool flag_from_name(std::string_view name, uint32_t* flag) {
    for (const FlagName& f : flag_names)
        if (name == f.name && (f.flag & rule_flags)) {
            *flag = f.flag;
            return true;
        }
    return false;
}

// ---- Meshes ---------------------------------------------------------------------------------------------------

// A mesh's vertices and indices as a shape reads them, a pooled mesh's kept data or a frame mesh's.
struct MeshData {
    const sl_vertex_attribute* attributes = nullptr;
    uint32_t attribute_count = 0;
    uint32_t stride = 0;
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
    uint32_t index_format = SL_INDEX_NONE;
    const uint8_t* vertices = nullptr;
    const uint8_t* indices = nullptr;
    bool particles = false; // its vertices are sl_particle records

    uint32_t elements() const { return index_format == SL_INDEX_NONE ? vertex_count : index_count; }
};

MeshData mesh_data(const Mesh& m) {
    MeshData d;
    d.attributes = mesh_attributes(m);
    d.attribute_count = m.attribute_count;
    d.stride = m.vertex_stride;
    d.vertex_count = m.vertex_count;
    d.index_count = m.index_count;
    d.index_format = raw(m.index_format);
    d.vertices = m.data.data();
    if (d.index_format != SL_INDEX_NONE)
        d.indices = m.data.data() + size_t{m.vertex_count} * m.vertex_stride;
    return d;
}

MeshData mesh_data(const sl_mesh_desc& m) {
    MeshData d;
    d.attributes = m.attributes;
    d.attribute_count = m.attribute_count;
    d.stride = m.vertex_stride;
    d.vertex_count = m.vertex_count;
    d.index_count = m.index_count;
    d.index_format = raw(m.index_format);
    d.vertices = static_cast<const uint8_t*>(m.vertices);
    d.indices = static_cast<const uint8_t*>(m.indices);
    d.particles = raw(m.primitive) == SL_PRIMITIVE_PARTICLES;
    return d;
}

// Element e's vertex, or UINT32_MAX for one its index puts past the vertices.
uint32_t vertex_at(const MeshData& m, uint32_t e) {
    uint32_t v = e;
    if (m.index_format == SL_INDEX_U32) {
        std::memcpy(&v, m.indices + size_t{e} * 4, 4);
    } else if (m.index_format == SL_INDEX_U16) {
        uint16_t s;
        std::memcpy(&s, m.indices + size_t{e} * 2, 2);
        v = s;
    }
    return v < m.vertex_count ? v : UINT32_MAX;
}

} // namespace

bool shape_position(uint32_t format) {
    return format == SL_VERTEX_FLOAT2 || format == SL_VERTEX_FLOAT3 || format == SL_VERTEX_FLOAT4 ||
           format == SL_VERTEX_SNORM16X2 || format == SL_VERTEX_SNORM16X4;
}

bool read_position(const uint8_t* p, uint32_t format, float (&q)[3]) {
    q[0] = q[1] = q[2] = 0.0f;
    if (format == SL_VERTEX_FLOAT3 || format == SL_VERTEX_FLOAT4) {
        std::memcpy(q, p, 12);
    } else if (format == SL_VERTEX_FLOAT2) {
        std::memcpy(q, p, 8);
    } else {
        int16_t s[4] = {};
        std::memcpy(s, p, format == SL_VERTEX_SNORM16X4 ? 8 : 4);
        for (int c = 0; c < 3; ++c)
            q[c] = s[c] / 32767.0f;
    }
    return std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2]);
}

namespace {

// A mesh's position attribute in a format the shapes read, or null.
const sl_vertex_attribute* position_attribute(const MeshData& m) {
    for (uint32_t a = 0; a < m.attribute_count; ++a)
        if (raw(m.attributes[a].semantic) == SL_VERTEX_POSITION)
            return shape_position(raw(m.attributes[a].format)) ? &m.attributes[a] : nullptr;
    return nullptr;
}

// The box of a range's positions and the mean of its color 0, sampled over at most shape_samples of its elements,
// and a particle set's largest quad.
MeshShape compute_shape(const MeshData& m, uint32_t first, uint32_t count) {
    MeshShape shape{first, count, 0.0f, 0, 0, {}, 0.0f, 0.0f, {1.0f, 1.0f, 1.0f, 1.0f}, 0, 0.0f, {}, 0.0f};
    const uint32_t elements = m.elements();
    if (!m.vertices || first >= elements || (m.index_format != SL_INDEX_NONE && !m.indices))
        return shape;
    uint32_t n = count ? count : elements - first;
    if (n > elements - first)
        n = elements - first;
    const sl_vertex_attribute* position = position_attribute(m);
    const sl_vertex_attribute* color = nullptr;
    for (uint32_t a = 0; a < m.attribute_count && !color; ++a)
        if (raw(m.attributes[a].semantic) == SL_VERTEX_COLOR)
            color = &m.attributes[a];
    if (!position)
        return shape;
    const uint32_t format = raw(position->format);
    const uint32_t color_format = color ? raw(color->format) : 0;
    if (color && color_format != SL_VERTEX_UNORM8X4 && color_format != SL_VERTEX_FLOAT4)
        color = nullptr;
    const bool particles = m.particles && m.stride == sizeof(sl_particle);
    const uint32_t samples = n > shape_samples ? shape_samples : n;
    const uint32_t step = n > shape_samples ? n / shape_samples : 1;
    float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    double sum[4] = {0.0, 0.0, 0.0, 0.0};
    uint32_t colors = 0;
    float quad = 0.0f, quad_diagonal = 0.0f;
    bool any = false;
    for (uint32_t k = 0; k < samples; ++k) {
        const uint32_t v = vertex_at(m, first + k * step);
        if (v == UINT32_MAX)
            continue;
        const uint8_t* vertex = m.vertices + size_t{v} * m.stride;
        float q[3];
        if (!read_position(vertex + position->offset, format, q))
            continue;
        any = true;
        for (int c = 0; c < 3; ++c) {
            lo[c] = std::min(lo[c], q[c]);
            hi[c] = std::max(hi[c], q[c]);
        }
        if (particles) {
            float size[2];
            std::memcpy(size, vertex + offsetof(sl_particle, size), sizeof size);
            for (const float side : size)
                if (std::isfinite(side))
                    quad = std::max(quad, std::fabs(side));
            const float diagonal = std::sqrt(size[0] * size[0] + size[1] * size[1]);
            if (std::isfinite(diagonal))
                quad_diagonal = std::max(quad_diagonal, diagonal);
        }
        if (color) {
            float rgba[4];
            if (color_format == SL_VERTEX_FLOAT4) {
                std::memcpy(rgba, vertex + color->offset, sizeof rgba);
            } else {
                for (int c = 0; c < 4; ++c)
                    rgba[c] = vertex[color->offset + static_cast<uint32_t>(c)] / 255.0f;
            }
            if (std::isfinite(rgba[0]) && std::isfinite(rgba[1]) && std::isfinite(rgba[2]) && std::isfinite(rgba[3])) {
                const float alpha = std::clamp(rgba[3], 0.0f, 1.0f);
                for (int c = 0; c < 3; ++c)
                    sum[c] += std::clamp(rgba[c], 0.0f, 1.0f) * alpha;
                sum[3] += alpha;
                ++colors;
            }
        }
    }
    if (!any)
        return shape;
    float size[3];
    uint8_t axis = 0;
    for (uint8_t c = 0; c < 3; ++c) {
        size[c] = hi[c] - lo[c];
        if (size[c] < size[axis])
            axis = c;
    }
    const float largest = std::max(size[0], std::max(size[1], size[2]));
    shape.flat = largest > 0.0f ? size[axis] / largest : 0.0f;
    shape.axis = axis;
    shape.ok = 1;
    for (int c = 0; c < 3; ++c)
        shape.center[c] = 0.5f * (lo[c] + hi[c]);
    shape.level = shape.center[axis];
    if (shape.flat < flat_ratio && size[axis] > 0.0f) {
        // The level: the positions along the thin axis counted in level_bins across the box, and the mean of those in
        // the three neighboring bins that hold the most.
        uint32_t counts[level_bins] = {};
        double sums[level_bins] = {};
        const float scale = static_cast<float>(level_bins) / size[axis];
        for (uint32_t k = 0; k < samples; ++k) {
            const uint32_t v = vertex_at(m, first + k * step);
            float q[3];
            if (v == UINT32_MAX || !read_position(m.vertices + size_t{v} * m.stride + position->offset, format, q))
                continue;
            const float at = (q[axis] - lo[axis]) * scale;
            const uint32_t b = at >= static_cast<float>(level_bins - 1) ? level_bins - 1 : static_cast<uint32_t>(at);
            ++counts[b];
            sums[b] += q[axis];
        }
        uint32_t best = 0, most = 0;
        for (uint32_t b = 0; b < level_bins; ++b) {
            const uint32_t near = counts[b] + (b > 0 ? counts[b - 1] : 0u) + (b + 1 < level_bins ? counts[b + 1] : 0u);
            if (near > most)
                most = near, best = b;
        }
        if (most) {
            double total = sums[best];
            if (best > 0)
                total += sums[best - 1];
            if (best + 1 < level_bins)
                total += sums[best + 1];
            shape.level = static_cast<float>(total / most);
        }
    }
    shape.largest = largest;
    shape.quad = quad;
    for (int c = 0; c < 3; ++c)
        shape.half[c] = 0.5f * size[c];
    shape.quad_half_diagonal = 0.5f * quad_diagonal;
    if (colors) {
        for (int c = 0; c < 3; ++c)
            shape.color[c] = sum[3] > 0.0 ? static_cast<float>(sum[c] / sum[3]) : 0.0f;
        shape.color[3] = static_cast<float>(sum[3] / colors);
        shape.colored = 1;
    }
    return shape;
}

// A piece found by find_pieces: its box's center, largest side and diagonal, its triangles' area across the flat axis,
// and the mean of its corners' color 0 as compute_shape's, colored when any corner had one.
struct FoundPiece {
    float center[3];
    float largest;
    float diagonal;
    float area;
    float color[4];
    uint8_t colored;
};

// The pieces of a triangle range, into out: each triangle, at most max_samples of them sampled, joins the piece whose
// center, the mean of its triangles' centers, is nearest its own within twice the range's mean longest side of a
// triangle, or starts one; past max_glow_pieces it joins the nearest. A piece's center and side are its triangles'
// box's, its color the mean of its corners' color 0. With flat_axis 0 to 2, only the triangles that face along that
// axis (their area across it at least flat_share of their own) are read, and a piece's area is theirs across the axis,
// scaled from the sampled to all; with flat_axis 3, every triangle is read and a piece's area is its triangles' own, so
// scaled. None when no triangle could be read. corners is scratch.
constexpr float flat_share = 0.7f;

void find_pieces(const MeshData& m, uint32_t first, uint32_t count, uint8_t flat_axis, uint32_t max_samples,
                 Vector<float>& corners, Vector<FoundPiece>& out) {
    out.clear();
    corners.clear();
    const uint32_t elements = m.elements();
    const sl_vertex_attribute* position = position_attribute(m);
    if (!m.vertices || !position || first >= elements || (m.index_format != SL_INDEX_NONE && !m.indices))
        return;
    const sl_vertex_attribute* color = nullptr;
    for (uint32_t a = 0; a < m.attribute_count && !color; ++a)
        if (raw(m.attributes[a].semantic) == SL_VERTEX_COLOR)
            color = &m.attributes[a];
    const uint32_t color_format = color ? raw(color->format) : 0;
    if (color && color_format != SL_VERTEX_UNORM8X4 && color_format != SL_VERTEX_FLOAT4)
        color = nullptr;
    const uint32_t n = std::min(count ? count : elements - first, elements - first);
    const uint32_t triangles = n / 3;
    const uint32_t samples = std::min(triangles, max_samples);
    const uint32_t step = triangles > max_samples ? triangles / max_samples : 1;
    const uint32_t format = raw(position->format);
    // Each triangle read: its corners, then its corners' color 0 times their alpha and their alpha, summed, and how
    // many corners had one; and its area across the flat axis.
    constexpr size_t stride = 14;
    Vector<float> areas;
    if (!corners.reserve(size_t{samples} * stride) || !areas.reserve(samples))
        return;
    double sides = 0.0;
    uint32_t tried = 0;
    for (uint32_t k = 0; k < samples; ++k) {
        float c[3][3];
        float rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float colors = 0.0f;
        bool ok = true;
        for (uint32_t j = 0; j < 3 && ok; ++j) {
            const uint32_t v = vertex_at(m, first + (k * step) * 3 + j);
            ok = v != UINT32_MAX && read_position(m.vertices + size_t{v} * m.stride + position->offset, format, c[j]);
            if (!ok || !color)
                continue;
            const uint8_t* at = m.vertices + size_t{v} * m.stride + color->offset;
            float corner[4];
            if (color_format == SL_VERTEX_FLOAT4)
                std::memcpy(corner, at, sizeof corner);
            else
                for (uint32_t i = 0; i < 4; ++i)
                    corner[i] = at[i] / 255.0f;
            if (!std::isfinite(corner[0]) || !std::isfinite(corner[1]) || !std::isfinite(corner[2]) ||
                !std::isfinite(corner[3]))
                continue;
            const float alpha = std::clamp(corner[3], 0.0f, 1.0f);
            for (uint32_t i = 0; i < 3; ++i)
                rgba[i] += std::clamp(corner[i], 0.0f, 1.0f) * alpha;
            rgba[3] += alpha;
            colors += 1.0f;
        }
        if (!ok)
            continue;
        ++tried;
        {
            const float u[3] = {c[1][0] - c[0][0], c[1][1] - c[0][1], c[1][2] - c[0][2]};
            const float w[3] = {c[2][0] - c[0][0], c[2][1] - c[0][1], c[2][2] - c[0][2]};
            const float cross[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
            const float whole = std::sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]);
            if (flat_axis < 3) {
                const float across = std::fabs(cross[flat_axis]);
                if (!(whole > 0.0f) || !(across >= flat_share * whole))
                    continue;
                (void)areas.push_back(0.5f * across);
            } else {
                (void)areas.push_back(std::isfinite(whole) ? 0.5f * whole : 0.0f);
            }
        }
        float longest = 0.0f;
        for (uint32_t j = 0; j < 3; ++j) {
            const float* a = c[j];
            const float* b = c[(j + 1) % 3];
            const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
            longest = std::max(longest, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        sides += longest;
        for (uint32_t j = 0; j < 3; ++j)
            for (uint32_t i = 0; i < 3; ++i)
                (void)corners.push_back(c[j][i]);
        for (const float value : rgba)
            (void)corners.push_back(value);
        (void)corners.push_back(colors);
    }
    const size_t read = corners.size() / stride;
    if (read == 0)
        return;
    const float join = 2.0f * static_cast<float>(sides / static_cast<double>(read));
    struct Piece {
        double sum[3];
        uint32_t triangles;
        float lo[3], hi[3];
        double area;
        double rgba[4];
        double colors;
    };
    Piece pieces[max_glow_pieces];
    uint32_t piece_count = 0;
    for (size_t t = 0; t < read; ++t) {
        const float* c = corners.data() + t * stride;
        float at[3];
        for (int i = 0; i < 3; ++i)
            at[i] = (c[i] + c[3 + i] + c[6 + i]) / 3.0f;
        uint32_t nearest = UINT32_MAX;
        float best = INFINITY;
        for (uint32_t p = 0; p < piece_count; ++p) {
            float d2 = 0.0f;
            for (int i = 0; i < 3; ++i) {
                const float d = at[i] - static_cast<float>(pieces[p].sum[i] / pieces[p].triangles);
                d2 += d * d;
            }
            if (d2 < best)
                best = d2, nearest = p;
        }
        if (piece_count < max_glow_pieces && !(best <= join * join)) {
            nearest = piece_count++;
            pieces[nearest] = {
                {0.0, 0.0, 0.0},      0,  {INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}, 0.0,
                {0.0, 0.0, 0.0, 0.0}, 0.0};
        }
        Piece& piece = pieces[nearest];
        for (int i = 0; i < 3; ++i) {
            piece.sum[i] += at[i];
            for (int j = 0; j < 3; ++j) {
                piece.lo[i] = std::min(piece.lo[i], c[j * 3 + i]);
                piece.hi[i] = std::max(piece.hi[i], c[j * 3 + i]);
            }
        }
        piece.area += areas[t];
        for (int i = 0; i < 4; ++i)
            piece.rgba[i] += c[9 + i];
        piece.colors += c[13];
        ++piece.triangles;
    }
    if (!out.reserve(piece_count))
        return;
    // The sampled triangles stand for all: each one tried for triangles / tried of the range's.
    const double scale = static_cast<double>(triangles) / static_cast<double>(tried);
    for (uint32_t p = 0; p < piece_count; ++p) {
        FoundPiece g{};
        for (int i = 0; i < 3; ++i) {
            g.center[i] = 0.5f * (pieces[p].lo[i] + pieces[p].hi[i]);
            g.largest = std::max(g.largest, pieces[p].hi[i] - pieces[p].lo[i]);
            g.diagonal += (pieces[p].hi[i] - pieces[p].lo[i]) * (pieces[p].hi[i] - pieces[p].lo[i]);
        }
        g.diagonal = std::sqrt(g.diagonal);
        g.area = static_cast<float>(pieces[p].area * scale);
        g.color[0] = g.color[1] = g.color[2] = g.color[3] = 1.0f;
        if (pieces[p].colors > 0.0) {
            const double alpha = pieces[p].rgba[3];
            for (int i = 0; i < 3; ++i)
                g.color[i] = alpha > 0.0 ? static_cast<float>(pieces[p].rgba[i] / alpha) : 0.0f;
            g.color[3] = static_cast<float>(alpha / pieces[p].colors);
            g.colored = 1;
        }
        (void)out.push_back(g);
    }
}

// The pieces of a triangle range that gives light, into out, each with its color: a map may draw the glows of one
// material, its lamps' halos, scattered across a room in one range, and an effect all its sparks in one frame mesh,
// and each lights the place it is in. At most max_samples triangles are read; corners and found are scratch.
void find_glow_pieces(const MeshData& m, uint32_t first, uint32_t count, uint32_t max_samples, Vector<float>& corners,
                      Vector<FoundPiece>& found, Vector<GlowPiece>& out) {
    out.clear();
    find_pieces(m, first, count, 3, max_samples, corners, found);
    if (!out.reserve(found.size()))
        return;
    for (const FoundPiece& f : found)
        (void)out.push_back(GlowPiece{{f.center[0], f.center[1], f.center[2]},
                                      f.largest,
                                      {f.color[0], f.color[1], f.color[2], f.color[3]},
                                      f.colored,
                                      f.area,
                                      0.5f * f.diagonal});
}

// The pieces of a reflective range's flat part across its thin axis, into out.
void find_reflect_pieces(const MeshData& m, uint32_t first, uint32_t count, uint8_t axis, Vector<ReflectPiece>& out) {
    out.clear();
    Vector<float> corners;
    Vector<FoundPiece> found;
    find_pieces(m, first, count, axis, glow_samples, corners, found);
    if (!out.reserve(found.size()))
        return;
    for (const FoundPiece& f : found)
        (void)out.push_back(ReflectPiece{{f.center[0], f.center[1], f.center[2]}, f.largest, f.area});
}

bool shape_before(const MeshShape& a, const MeshShape& b) {
    return a.first != b.first ? a.first < b.first : a.count < b.count;
}

bool glow_range_before(const GlowRange& a, const GlowRange& b) {
    return a.first != b.first ? a.first < b.first : a.count < b.count;
}

// A range's pieces from a mesh's cache, its ranges by first then count and its pieces from each one's piece_first,
// found once by find on the range's first use; nullptr when none were found or memory ran out.
template <typename Piece, typename Find>
const Piece* cached_pieces(Vector<GlowRange>& ranges, Vector<Piece>& pieces, uint32_t first, uint32_t count,
                           uint32_t& piece_count, Find&& find) {
    const GlowRange probe{first, count, 0, 0};
    auto* at = std::lower_bound(ranges.begin(), ranges.end(), probe, glow_range_before);
    size_t index = static_cast<size_t>(at - ranges.begin());
    if (at == ranges.end() || at->first != probe.first || at->count != probe.count) {
        Vector<Piece> found;
        find(found);
        GlowRange range{first, count, static_cast<uint32_t>(pieces.size()), 0};
        for (const Piece& piece : found)
            if (pieces.push_back(piece))
                ++range.piece_count;
        if (ranges.push_back(range))
            std::rotate(ranges.begin() + index, ranges.end() - 1, ranges.end());
        else
            index = SIZE_MAX;
    }
    if (index == SIZE_MAX || ranges[index].piece_count == 0)
        return nullptr;
    piece_count = ranges[index].piece_count;
    return pieces.data() + ranges[index].piece_first;
}

// How near the flat side's normal is to +Y: the world's y of the axis over its length; without a transform the
// vertices are the world's.
float level_of(const XformRecord* xf, uint8_t axis) {
    if (!xf)
        return axis == 1 ? 1.0f : 0.0f;
    const auto& m = xf->world.m;
    const float x = m[0][axis], y = m[1][axis], z = m[2][axis];
    const float length = std::sqrt(x * x + y * y + z * z);
    return length > 0.0f ? std::fabs(y) / length : 0.0f;
}

// A transform's largest scale: the length of its longest column.
float largest_scale(const sl_mat34& world) {
    const auto& m = world.m;
    float largest = 0.0f;
    for (int c = 0; c < 3; ++c)
        largest = std::max(largest, m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]);
    return std::sqrt(largest);
}

void camera_position(const sl_mat34& view, float (&out)[3]) {
    const auto& m = view.m;
    for (int c = 0; c < 3; ++c)
        out[c] = -(m[0][c] * m[0][3] + m[1][c] * m[1][3] + m[2][c] * m[2][3]);
}

bool eye_to_world(const sl_mat34& view, const float (&eye)[3], float (&world)[3]) {
    const auto& m = view.m;
    const float a00 = m[0][0], a01 = m[0][1], a02 = m[0][2];
    const float a10 = m[1][0], a11 = m[1][1], a12 = m[1][2];
    const float a20 = m[2][0], a21 = m[2][1], a22 = m[2][2];
    const float det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
    if (std::fabs(det) < 1e-8f || !std::isfinite(det))
        return false;
    const float inv = 1.0f / det;
    const float bx = eye[0] - m[0][3], by = eye[1] - m[1][3], bz = eye[2] - m[2][3];
    world[0] = ((a11 * a22 - a12 * a21) * bx + (a02 * a21 - a01 * a22) * by + (a01 * a12 - a02 * a11) * bz) * inv;
    world[1] = ((a12 * a20 - a10 * a22) * bx + (a00 * a22 - a02 * a20) * by + (a02 * a10 - a00 * a12) * bz) * inv;
    world[2] = ((a10 * a21 - a11 * a20) * bx + (a01 * a20 - a00 * a21) * by + (a00 * a11 - a01 * a10) * bz) * inv;
    return std::isfinite(world[0]) && std::isfinite(world[1]) && std::isfinite(world[2]);
}

bool differs(const float* a, const float* b, uint32_t n, float by) {
    for (uint32_t i = 0; i < n; ++i)
        if (std::fabs(a[i] - b[i]) > by)
            return true;
    return false;
}

// Scale-aware translation threshold: float32 view*model followed by inverse(view)*modelview introduces roundoff
// proportional to the largest coordinate magnitude (e.g. ~1.2e-3 per ULP at |t| = 10000, exceeding moved_distance).
float move_tolerance(const float* a, const float* b, uint32_t n) {
    float peak = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
        peak = std::max(peak, std::max(std::fabs(a[i]), std::fabs(b[i])));
    return std::max(moved_distance, peak * 1e-6f);
}

// Whether b is within tolerance of a, relative to a's length, with a unit floor so camera-centered objects stay held.
bool holds(const float (&a)[3], const float (&b)[3]) {
    const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    const float length2 = std::max(a[0] * a[0] + a[1] * a[1] + a[2] * a[2], 1.0f);
    return dx * dx + dy * dy + dz * dz <= sky_tolerance * sky_tolerance * length2;
}

// A pooled mesh a frame of serial may draw, for its shapes; as Resources::mesh.
Mesh* live_mesh(Resources& r, uint32_t id, uint64_t serial) {
    Mesh* m = r.meshes.get(id);
    return m && (!m->released || serial <= m->last_serial) ? m : nullptr;
}

} // namespace

// ---- Names ----------------------------------------------------------------------------------------------------

const char* class_name(uint32_t cls) { return cls < class_count ? class_names[cls] : "?"; }

const char* class_reason_name(uint32_t reason) {
    return reason < static_cast<uint32_t>(ClassReason::count) ? reason_names[reason] : "?";
}

bool class_from_name(std::string_view name, uint32_t* cls) {
    for (uint32_t c = SL_DRAW_CLASS_WORLD; c < class_count; ++c)
        if (name == class_names[c]) {
            *cls = c;
            return true;
        }
    return false;
}

void class_flags_text(uint32_t flags, char (&out)[96]) {
    size_t at = 0;
    out[0] = '\0';
    for (const FlagName& f : flag_names) {
        if (!(flags & f.flag))
            continue;
        const int n = std::snprintf(out + at, sizeof out - at, "%s%s", at ? "|" : "", f.name);
        if (n < 0 || static_cast<size_t>(n) >= sizeof out - at)
            break;
        at += static_cast<size_t>(n);
    }
    if (at == 0)
        std::snprintf(out, sizeof out, "-");
}

// ---- Wanted, hidden and the snapshot --------------------------------------------------------------------------

void classes_want(uint32_t bit, bool on) {
    if (on)
        g_wanted.fetch_or(bit, std::memory_order_relaxed);
    else
        g_wanted.fetch_and(~bit, std::memory_order_relaxed);
}

bool classes_wanted() { return g_wanted.load(std::memory_order_relaxed) != 0; }

bool classes_wanted(uint32_t bit) { return (g_wanted.load(std::memory_order_relaxed) & bit) != 0; }

uint32_t classes_hidden() { return g_hidden.load(std::memory_order_relaxed); }

void classes_set_hidden(uint32_t mask) {
    mask &= ~((1u << SL_DRAW_CLASS_UNKNOWN) | ~((1u << class_count) - 1));
    g_hidden.store(mask, std::memory_order_relaxed);
    classes_want(want_hidden, mask != 0); // so that classes_wanted reads one atomic
}

uint32_t classes_parse_hidden(std::string_view names) {
    uint32_t mask = 0;
    while (!names.empty()) {
        const size_t comma = names.find(',');
        const std::string_view name = trim(names.substr(0, comma));
        names = comma == std::string_view::npos ? std::string_view() : names.substr(comma + 1);
        if (name.empty())
            continue;
        uint32_t cls = 0;
        if (class_from_name(name, &cls))
            mask |= 1u << cls;
        else
            SL_WARN("render",
                    "scene classes: '%.*s' is not a class to hide (world, character, sky, water, effect, "
                    "blob_shadow, hud)",
                    static_cast<int>(name.size()), name.data());
    }
    return mask;
}

void classes_reload() { g_reload.store(1, std::memory_order_relaxed); }

uint32_t classes_names_generation() { return g_generation.load(std::memory_order_acquire); }

bool classes_read(void (*fn)(void* user, const ClassesSnapshot& snapshot), void* user) {
    std::lock_guard lock(g_snapshot_mutex);
    if (!g_snapshot_valid)
        return false;
    fn(user, g_snapshot);
    return true;
}

sl_result classes_tsv(String& out) {
    std::lock_guard lock(g_snapshot_mutex);
    out.clear();
    if (!g_snapshot_valid)
        return SL_ERROR_NOT_FOUND;
    const ClassesSnapshot& s = g_snapshot;
    if (!out.reserve(64 + size_t{s.row_count} * 80) || !out.append("# draw\tview\tclass\treason\tflags\tname\n"))
        return SL_ERROR_OUT_OF_MEMORY;
    for (uint32_t i = 0; i < s.row_count; ++i) {
        const ClassesRow& row = s.rows[i];
        char flags[96];
        class_flags_text(row.flags, flags);
        // An unseen draw's (sl_frame_unseen) end in "unseen".
        if (row.unseen) {
            const size_t at = flags[0] == '-' ? 0 : std::strlen(flags);
            std::snprintf(flags + at, sizeof flags - at, "%sunseen", at ? "|" : "");
        }
        char line[160 + class_text_max];
        const int n =
            std::snprintf(line, sizeof line, "%u\t%u\t%s\t%s\t%s\t%s\n", row.draw, row.view, class_name(row.cls),
                          class_reason_name(row.reason), flags, row.name[0] ? row.name : "-");
        if (n < 0 || !out.append(std::string_view(line, std::min(static_cast<size_t>(n), sizeof line - 1))))
            return SL_ERROR_OUT_OF_MEMORY;
    }
    return SL_OK;
}

// ---- Rule files -----------------------------------------------------------------------------------------------

namespace {

bool append_text(Vector<char>& chars, std::string_view text, uint32_t* at) {
    const size_t start = chars.size();
    if (start + text.size() + 1 > UINT32_MAX || !chars.resize(start + text.size() + 1))
        return false;
    if (!text.empty()) // an empty view's data may be null
        std::memcpy(chars.data() + start, text.data(), text.size());
    chars[start + text.size()] = '\0';
    *at = static_cast<uint32_t>(start);
    return true;
}

} // namespace

bool RuleSet::parse(std::string_view path, std::string_view text) {
    uint32_t file_at = 0;
    if (!append_text(chars, path, &file_at) || !files.push_back(file_at))
        return false;
    const auto file = static_cast<uint32_t>(files.size() - 1);
    uint32_t line_number = 0;
    while (!text.empty()) {
        const size_t end = text.find('\n');
        std::string_view line = text.substr(0, end);
        text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
        ++line_number;
        if (const size_t hash = line.find('#'); hash != std::string_view::npos)
            line = line.substr(0, hash);
        line = trim(line);
        if (line.empty())
            continue;
        const std::string_view name = token(line), cls_name = token(line);
        uint32_t cls = 0;
        const char* why = nullptr;
        if (cls_name.empty())
            why = "it names no class";
        else if (!class_from_name(cls_name, &cls))
            why = "its class is not world, character, sky, water, effect, blob_shadow or hud";
        uint32_t add = 0, remove = 0, light = 0;
        float reach = 0.0f;
        for (std::string_view t = token(line); !why && !t.empty(); t = token(line)) {
            uint32_t flag = 0;
            if (t.substr(0, 6) == "light=" || t.substr(0, 6) == "reach=") {
                // A light's tokens: a bad one is logged and skipped, the line kept.
                const bool is_light = t[0] == 'l';
                if (is_light ? parse_light(t.substr(6), &light) : parse_reach(t.substr(6), &reach))
                    continue;
                SL_WARN("render", "scene classes: %.*s:%u: %.*s is skipped: %s", static_cast<int>(path.size()),
                        path.data(), line_number, static_cast<int>(t.size()), t.data(),
                        is_light ? "a light is six hex digits, RRGGBB" : "a reach is a number above 0");
            } else if ((t[0] != '+' && t[0] != '-') || !flag_from_name(t.substr(1), &flag))
                why = "a flag is not +/- static, lit, casts_shadows, receives_shadows, reflective or gives_light";
            else if (t[0] == '+')
                add |= flag, remove &= ~flag;
            else
                remove |= flag, add &= ~flag;
        }
        if (why) {
            ++bad_lines;
            SL_WARN("render", "scene classes: %.*s:%u is skipped: %s", static_cast<int>(path.size()), path.data(),
                    line_number, why);
            continue;
        }
        uint32_t name_at = 0;
        if (!append_text(chars, name, &name_at) ||
            !rules.push_back(
                ClassRule{static_cast<uint8_t>(cls), file, line_number, add, remove, name_at, light, reach}))
            return false;
    }
    return true;
}

bool RuleSet::finish() {
    names.clear();
    if (!names.reserve(rules.size()))
        return false;
    for (uint32_t i = 0; i < rules.size(); ++i) {
        const ClassRule& rule = rules[i];
        const std::string_view name = chars.data() + rule.name;
        const auto result = names.try_emplace(name, i);
        if (!result.value)
            return false;
        if (!result.inserted) {
            const ClassRule& first = rules[*result.value];
            SL_WARN("render", "scene classes: %s:%u names %.*s, ruled already at %s:%u, whose rule is kept",
                    chars.data() + files[rule.file], rule.line, static_cast<int>(name.size()), name.data(),
                    chars.data() + files[first.file], first.line);
        }
    }
    return true;
}

uint32_t RuleSet::find(std::string_view name) const {
    const uint32_t* i = names.find(name);
    return i ? *i : UINT32_MAX;
}

bool load_rules(const char* root, const char* game_id, RuleSet& out, const std::atomic<uint64_t>* serial,
                uint64_t wanted) {
    if (!game_id || game_id[0] == '\0') {
        SL_INFO("render", "scene classes: the game gave no ID, so no rule file is read");
        return out.finish();
    }
    const std::string_view game(game_id), game3 = game.substr(0, 3);
    char folder[SL_FS_PATH_SIZE];
    const auto exists = [&](std::string_view name) {
        std::snprintf(folder, sizeof folder, "%s/%.*s", root, static_cast<int>(name.size()), name.data());
        sl_file_info info{};
        return sl_fs_stat(folder, &info) == SL_OK;
    };
    std::string_view used = game;
    if (!exists(game)) {
        used = game3;
        if (!exists(game3)) {
            SL_INFO("render", "scene classes: no rule files in %s/%s or %s/%.*s", root, game_id, root,
                    static_cast<int>(game3.size()), game3.data());
            return out.finish();
        }
    }
    static constexpr std::string_view suffixes[] = {".txt"};
    UserWalk walk;
    walk.suffixes = suffixes;
    walk.suffix_count = 1;
    walk.serial = serial;
    walk.wanted = wanted;
    if (!walk.walk(folder)) {
        if (!walk.stopped())
            SL_WARN("render", "scene classes: memory ran out while listing %s", folder);
        return false;
    }
    walk.sort();
    Vector<uint8_t> text;
    for (uint32_t i = 0; i < walk.files.size(); ++i) {
        if (walk.stopped())
            return false;
        const std::string_view file = walk.file(i);
        char path[SL_FS_PATH_SIZE];
        const int size =
            std::snprintf(path, sizeof path, "%s/%.*s", folder, static_cast<int>(file.size()), file.data());
        if (size < 0 || static_cast<size_t>(size) >= sizeof path)
            continue;                                     // the walk keeps no path this long
        const char* shown = path + std::strlen(root) + 1; // the ID's folder and the file, as logged
        const char* why = nullptr;
        if (!read_user_file(path, text, &why)) {
            SL_WARN("render", "scene classes: %s is not read: %s", path, why);
            continue;
        }
        if (!out.parse(shown, std::string_view(reinterpret_cast<const char*>(text.data()), text.size()))) {
            SL_WARN("render", "scene classes: memory ran out while reading %s", path);
            return false;
        }
    }
    if (!out.finish())
        return false;
    SL_INFO("render", "scene classes: %u rule%s from %u file%s in %s/%.*s, %u bad line%s skipped",
            static_cast<unsigned>(out.names.size()), out.names.size() == 1 ? "" : "s",
            static_cast<unsigned>(out.files.size()), out.files.size() == 1 ? "" : "s", root,
            static_cast<int>(used.size()), used.data(), out.bad_lines, out.bad_lines == 1 ? "" : "s");
    return true;
}

// ---- The classifier -------------------------------------------------------------------------------------------

namespace {

// A transform's moves: by its id, or for one with no id by its draw's mesh, range, material and place.
struct Motion {
    float t[3];
    float rel[3];   // from its view's camera
    float start[3]; // initial world position when first seen (or after a cut)
    uint64_t seen;
    uint16_t still;     // ticks the camera moved while rel held
    uint8_t moved;      // since the previous classed frame
    uint8_t ever;       // since it was first seen
    uint8_t since;      // classed frames since it last moved, held at moving_frames
    uint8_t free_moved; // 1 once it moved independently of the camera (not camera-locked)
};

// A retained mesh's world translation and multiplicity on a frame (for named transforms), to distinguish a
// slot/ordinal reorder or culling shift of static instances from a transform genuinely moving.
struct MeshPlace {
    uint32_t mesh;
    uint32_t count;
    float t[3];
};

uint32_t mesh_place_count(const Vector<MeshPlace>& list, uint32_t mesh, const float (&t)[3]) {
    const float tol = move_tolerance(t, t, 3);
    const float min_x = t[0] - tol;
    const float max_x = t[0] + tol;
    const MeshPlace* at = std::lower_bound(list.begin(), list.end(), mesh, [min_x](const MeshPlace& p, uint32_t m) {
        return p.mesh != m ? p.mesh < m : p.t[0] < min_x;
    });
    uint32_t total = 0;
    for (; at != list.end() && at->mesh == mesh && at->t[0] <= max_x; ++at)
        if (!differs(t, at->t, 3, tol))
            total += at->count;
    return total;
}

struct TextureMotion {
    float m[12];
    uint64_t seen;
    uint8_t moved;
};

struct TextureCycle {
    uint32_t tex0;
    uint32_t swaps;
    uint64_t seen;
};

struct ViewMotion {
    float camera[3];
    uint64_t seen;
};

template <class V>
void sweep(HashMap<uint64_t, V>& map, Vector<uint64_t>& keys, uint64_t frame) {
    keys.clear();
    for (const auto entry : map)
        if (entry.value.seen + sweep_age < frame && !keys.push_back(entry.key))
            break;
    for (const uint64_t key : keys)
        map.erase(key);
}

} // namespace

// A casting character's draw's box in the world, by its owner (0: the draw's own); merged by owner into the frame's
// shadow casters.
struct CasterBox {
    uint64_t owner;
    uint32_t draw;
    float low[3], high[3];
};

// A compact non-static opaque world draw (such as an unskinned floating companion, mag, or held accessory) that may
// belong to a nearby casting character and should be promoted to SL_DRAW_CLASS_CHARACTER so both shadow maps and ray
// shadows keep its shadow continuous under overhangs and across motion pauses.
struct CompanionCandidate {
    uint32_t draw;
    float at[3];
    float half;
};

// A flat draw of the world that stops rays (DrawClass::occludes), for finding the layers laid on others
// (DrawClass::layer): its transform's matrix, null for none, its thin axis and level, its box's center and half sides
// across that axis, in its mesh's units, and whether its material tests alpha, a cut-out.
struct FlatOccluder {
    const sl_mat34* world;
    uint32_t draw;
    uint8_t axis;
    uint8_t cutout;
    float level;
    float center[2];
    float half[2];
};

// By matrix, then axis: draws placed alike together, whatever transforms place them, those with none first.
int flat_order(const FlatOccluder& a, const FlatOccluder& b) {
    const int order = !a.world || !b.world ? (b.world != nullptr) - (a.world != nullptr)
                                           : std::memcmp(a.world->m, b.world->m, sizeof a.world->m);
    return order != 0 ? order : static_cast<int>(a.axis) - static_cast<int>(b.axis);
}

uint64_t view_identity_key(const Frame& f, uint32_t v) {
    return v < f.view_count && f.views[v].id != 0 ? hash_combine(1, f.views[v].id) : hash_combine(2, v);
}

uint32_t find_view_by_identity(const Frame& f, uint64_t key) {
    for (uint32_t v = 0; v < f.view_count; ++v)
        if (view_identity_key(f, v) == key)
            return v;
    return UINT32_MAX;
}

// An added light as a frame left it, for the next frame's fades (fade_lights): its place in its view's world, its color
// before its fade, its reach, coverage and size, its fade, its view identity and its kind.
struct KeptLight {
    float at[3];
    float color[3];
    float reach, coverage, size, fade;
    uint64_t view_key;
    LightKind kind;
};

// A light's place in its view's world, by the frame's transforms.
Vec3 light_place(const Frame& f, const FrameLight& l) {
    const Vec3 at{l.center[0], l.center[1], l.center[2]};
    return l.xform != UINT32_MAX ? transform_point(Mat34(f.xforms[l.xform].world), at) : at;
}

// Whether a light of a view the frame has fades (fade_in_step): a draw's, but not an effect's, the console's or an
// owner's alone, which come and go with what gives them, nor a kit's light of the scene; and one gone, left fading at
// its last place (fade_lights), of no draw and below 1.
bool fades(const Frame& f, const FrameLight& l) {
    if (l.owner != 0 || l.kind == LightKind::console || l.view >= f.view_count || l.effect_cluster != 0)
        return false;
    return l.draw < f.draw_count ? f.classes[l.draw].cls != SL_DRAW_CLASS_EFFECT : l.fade < 1.0f;
}

// Each of the frame's lights' fade (FrameLight::fade, fade_in_step) by kept, the last frame's sorted along x, and those
// of kept it has not, at their places, an eighth further gone. fresh: per view, 1 on its first frame, the first after a
// cut or the first that wants lights, whose lights come at once and whose last lights are gone. matched: scratch.
void fade_lights(Frame& f, const Vector<KeptLight>& kept, Vector<uint8_t>& matched, const Vector<uint8_t>& fresh,
                 uint32_t& unshaped) {
    if (!matched.resize(kept.size()))
        return;
    std::fill(matched.begin(), matched.end(), uint8_t{0});
    const size_t given = f.given_lights.size();
    for (size_t n = 0; n < given; ++n) {
        FrameLight& l = f.given_lights[n];
        if (!fades(f, l) || fresh[l.view])
            continue;
        const Vec3 at = light_place(f, l);
        const float radius = 0.5f * l.reach;
        if (!std::isfinite(at.x) || !std::isfinite(at.y) || !std::isfinite(at.z) || !(radius >= 0.0f))
            continue;
        const uint64_t l_view_key = view_identity_key(f, l.view);
        // The nearest of kept of its view and kind within half its reach, by x first.
        const KeptLight* first = std::lower_bound(kept.begin(), kept.end(), at.x - radius,
                                                  [](const KeptLight& k, float x) { return k.at[0] < x; });
        size_t best = kept.size();
        float best_d2 = radius * radius;
        for (const KeptLight* k = first; k != kept.end() && k->at[0] <= at.x + radius; ++k) {
            const size_t j = static_cast<size_t>(k - kept.begin());
            if (matched[j] || k->view_key != l_view_key || k->kind != l.kind)
                continue;
            const float dx = k->at[0] - at.x, dy = k->at[1] - at.y, dz = k->at[2] - at.z;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= best_d2) {
                best = j;
                best_d2 = d2;
            }
        }
        if (best != kept.size()) {
            matched[best] = 1;
            l.fade = std::min(kept[best].fade + fade_in_step, 1.0f);
        } else {
            l.fade = fade_in_step;
        }
    }
    for (size_t j = 0; j < kept.size(); ++j) {
        const KeptLight& k = kept[j];
        const uint32_t kv = find_view_by_identity(f, k.view_key);
        if (matched[j] || kv >= f.view_count || fresh[kv] || !(k.fade > fade_out_step))
            continue;
        FrameLight light{UINT32_MAX,
                         UINT32_MAX,
                         {k.at[0], k.at[1], k.at[2]},
                         k.reach,
                         {k.color[0], k.color[1], k.color[2]},
                         k.coverage,
                         k.kind,
                         kv};
        light.size = k.size;
        light.fade = k.fade - fade_out_step;
        if (!f.given_lights.push_back(light))
            ++unshaped;
    }
}

// The frame's lights that fade, kept for the next frame's (fade_lights), sorted along x; and each light's color times
// its fade.
void keep_lights(Frame& f, Vector<KeptLight>& kept) {
    kept.clear();
    for (FrameLight& l : f.given_lights) {
        if (fades(f, l)) {
            const Vec3 at = light_place(f, l);
            if (std::isfinite(at.x) && std::isfinite(at.y) && std::isfinite(at.z))
                (void)kept.push_back(KeptLight{{at.x, at.y, at.z},
                                               {l.color[0], l.color[1], l.color[2]},
                                               l.reach,
                                               l.coverage,
                                               l.size,
                                               l.fade,
                                               view_identity_key(f, l.view),
                                               l.kind});
        }
        if (l.fade < 1.0f)
            for (float& c : l.color)
                c *= l.fade;
    }
    std::sort(kept.begin(), kept.end(), [](const KeptLight& a, const KeptLight& b) { return a.at[0] < b.at[0]; });
}

// Stage 3C: Suppress duplicate engine effect lights where the host already supplies a world-illuminating scene light,
// cluster overlapping emissive effect lights by spatial proximity and hue with summed emission (sublinear cap), and
// temporally smooth each cluster's position, emission, and reach across frames (with snappy ignition and smooth decay).
void smooth_effect_clusters(Frame& f, Vector<KeptLight>& kept, Vector<uint8_t>& matched, Vector<FrameLight>& raw_fx,
                            Vector<FrameLight>& clusters, const Vector<uint8_t>& fresh, float world_meter,
                            bool host_dedup, uint32_t& unshaped) {
    // 1) Gather world-illuminating (non-owner-only) host scene lights to suppress duplicate engine effect lights
    //    when SL_LIGHTING_ADDED (added_lights) is actively emitting host scene lights.
    struct HostLight {
        float at[3];
        float r2;
        uint32_t view;
    };
    HostLight hosts[max_given_lights];
    uint32_t host_count = 0;
    for (uint32_t n = 0; host_dedup && n < f.scene_light_count && host_count < max_given_lights; ++n) {
        const SceneLight& sl = f.scene_lights[n];
        if ((sl.flags & SL_SCENE_LIGHT_OWNER_ONLY) != 0 || !(sl.radius > 0.0f) || sl.view >= f.view_count)
            continue;
        Vec3 at{sl.position[0], sl.position[1], sl.position[2]};
        if (sl.xform != UINT32_MAX && sl.xform < f.xform_count)
            at = transform_point(Mat34(f.xforms[sl.xform].world), at);
        if (!std::isfinite(at.x) || !std::isfinite(at.y) || !std::isfinite(at.z))
            continue;
        const float r = 0.65f * sl.radius;
        hosts[host_count++] = HostLight{{at.x, at.y, at.z}, r * r, sl.view};
    }

    // 2) Partition f.given_lights into non-effect lights (kept in place) and SL_DRAW_CLASS_EFFECT moving lights.
    raw_fx.clear();
    size_t write = 0;
    for (size_t i = 0; i < f.given_lights.size(); ++i) {
        FrameLight& l = f.given_lights[i];
        const bool is_fx = l.draw < f.draw_count && f.classes[l.draw].cls == SL_DRAW_CLASS_EFFECT && l.owner == 0 &&
                           l.kind == LightKind::moving;
        if (!is_fx) {
            if (write != i)
                f.given_lights[write] = l;
            ++write;
            continue;
        }
        const Vec3 at = light_place(f, l);
        if (!std::isfinite(at.x) || !std::isfinite(at.y) || !std::isfinite(at.z) || !(l.reach > 0.0f))
            continue;
        bool covered_by_host = false;
        for (uint32_t h = 0; h < host_count; ++h) {
            if (hosts[h].view != l.view)
                continue;
            const float dx = at.x - hosts[h].at[0], dy = at.y - hosts[h].at[1], dz = at.z - hosts[h].at[2];
            if (dx * dx + dy * dy + dz * dz <= hosts[h].r2) {
                covered_by_host = true;
                break;
            }
        }
        if (covered_by_host)
            continue;
        // Bake world position so clusters operate cleanly in world space.
        l.xform = UINT32_MAX;
        l.center[0] = at.x;
        l.center[1] = at.y;
        l.center[2] = at.z;
        (void)raw_fx.push_back(l);
    }
    (void)f.given_lights.resize(write);

    // 3) Spatial + hue clustering of raw emissive effect lights with summed emission.
    std::sort(raw_fx.begin(), raw_fx.end(), [](const FrameLight& a, const FrameLight& b) {
        const float pa = std::max({a.color[0], a.color[1], a.color[2]}) * std::clamp(a.coverage, 0.0f, 1.0f);
        const float pb = std::max({b.color[0], b.color[1], b.color[2]}) * std::clamp(b.coverage, 0.0f, 1.0f);
        return pa != pb ? pa > pb : a.draw < b.draw;
    });
    struct ClusterAcc {
        float sum_pos[3];
        float sum_power;
        float sum_col[3];
        float sum_cov;
        float min_reach;
        float max_reach;
        float max_size;
        uint32_t view;
        uint32_t lead_draw;
        uint32_t member_count;
    };
    ClusterAcc acc[max_given_lights];
    uint32_t acc_count = 0;
    for (const FrameLight& l : raw_fx) {
        const float cov = std::clamp(l.coverage, 0.0f, 1.0f);
        const float pwr = std::max(0.0f, std::max({l.color[0], l.color[1], l.color[2]})) * cov;
        if (!(pwr > 0.0f))
            continue;
        const float l2 = l.color[0] * l.color[0] + l.color[1] * l.color[1] + l.color[2] * l.color[2];
        uint32_t joined = acc_count;
        for (uint32_t g = 0; g < acc_count; ++g) {
            if (acc[g].view != l.view)
                continue;
            // Preserve explicit multi-tap lights from the same elongated draw (e.g. long beam / blade).
            if (acc[g].lead_draw == l.draw && acc[g].member_count < 3u)
                continue;
            const float gx = acc[g].sum_pos[0] / acc[g].sum_power;
            const float gy = acc[g].sum_pos[1] / acc[g].sum_power;
            const float gz = acc[g].sum_pos[2] / acc[g].sum_power;
            const float dx = l.center[0] - gx, dy = l.center[1] - gy, dz = l.center[2] - gz;
            const float join = 0.45f * std::min(l.reach, acc[g].min_reach);
            if (dx * dx + dy * dy + dz * dz > join * join)
                continue;
            const float g2 = acc[g].sum_col[0] * acc[g].sum_col[0] + acc[g].sum_col[1] * acc[g].sum_col[1] +
                             acc[g].sum_col[2] * acc[g].sum_col[2];
            if (g2 > 0.0f && l2 > 0.0f) {
                const float dot =
                    acc[g].sum_col[0] * l.color[0] + acc[g].sum_col[1] * l.color[1] + acc[g].sum_col[2] * l.color[2];
                if (dot * dot < 0.50f * g2 * l2)
                    continue;
            }
            joined = g;
            break;
        }
        if (joined == acc_count) {
            if (acc_count == max_given_lights)
                continue;
            acc[acc_count++] = ClusterAcc{
                {0.0f, 0.0f, 0.0f}, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f, l.reach, l.reach, l.size, l.view, l.draw, 0u};
        }
        ClusterAcc& g = acc[joined];
        for (int k = 0; k < 3; ++k) {
            g.sum_pos[k] += l.center[k] * pwr;
            g.sum_col[k] += l.color[k] * cov;
        }
        g.sum_power += pwr;
        g.sum_cov += cov;
        g.min_reach = std::min(g.min_reach, l.reach);
        g.max_reach = std::max(g.max_reach, l.reach);
        g.max_size = std::max(g.max_size, l.size);
        ++g.member_count;
    }

    clusters.clear();
    const float max_cluster_stop = world_meter > 0.0f ? 0.65f * world_meter : 1e6f;
    for (uint32_t g = 0; g < acc_count; ++g) {
        const ClusterAcc& a = acc[g];
        const float cx = a.sum_pos[0] / a.sum_power;
        const float cy = a.sum_pos[1] / a.sum_power;
        const float cz = a.sum_pos[2] / a.sum_power;
        const float over = std::max(1.0f, a.sum_cov);
        // Smooth sublinear summed-emission scaling: 1 sprite -> 1.0x, 2 -> 1.38x, 4 -> 1.77x, 8+ -> 2.2x cap.
        const float boost = std::min(1.0f + 0.55f * std::log2(over), 2.2f);
        const float scale_c = boost / over;
        FrameLight fl{a.lead_draw,
                      UINT32_MAX,
                      {cx, cy, cz},
                      a.max_reach,
                      {a.sum_col[0] * scale_c, a.sum_col[1] * scale_c, a.sum_col[2] * scale_c},
                      1.0f,
                      LightKind::moving,
                      a.view};
        fl.size = std::min(a.max_size, max_cluster_stop);
        fl.fade = 1.0f;
        fl.effect_cluster = 1;
        (void)clusters.push_back(fl);
    }

    // 4) Temporal smoothing of emissive clusters (position, summed emission, reach) with smooth ignition & decay.
    if (!matched.resize(kept.size())) {
        kept.clear();
        for (const FrameLight& fl : clusters)
            if (!f.given_lights.push_back(fl))
                ++unshaped;
        return;
    }
    std::fill(matched.begin(), matched.end(), uint8_t{0});
    for (FrameLight& fl : clusters) {
        if (fl.view >= fresh.size() || fresh[fl.view])
            continue;
        const uint64_t fl_view_key = view_identity_key(f, fl.view);
        size_t best = kept.size();
        float best_d2 = 1e30f;
        const float fl2 = fl.color[0] * fl.color[0] + fl.color[1] * fl.color[1] + fl.color[2] * fl.color[2];
        for (size_t j = 0; j < kept.size(); ++j) {
            if (matched[j] || kept[j].view_key != fl_view_key)
                continue;
            const float dx = fl.center[0] - kept[j].at[0];
            const float dy = fl.center[1] - kept[j].at[1];
            const float dz = fl.center[2] - kept[j].at[2];
            const float lim = 0.65f * std::max(fl.reach, kept[j].reach);
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > lim * lim || d2 >= best_d2)
                continue;
            const float k2 = kept[j].color[0] * kept[j].color[0] + kept[j].color[1] * kept[j].color[1] +
                             kept[j].color[2] * kept[j].color[2];
            if (fl2 > 0.0f && k2 > 0.0f) {
                const float dot =
                    fl.color[0] * kept[j].color[0] + fl.color[1] * kept[j].color[1] + fl.color[2] * kept[j].color[2];
                if (dot * dot < 0.35f * fl2 * k2)
                    continue;
            }
            best = j;
            best_d2 = d2;
        }
        if (best != kept.size()) {
            matched[best] = 1;
            const KeptLight& prev = kept[best];
            constexpr float alpha_pos = 0.55f;
            constexpr float alpha_col = 0.45f;
            for (int k = 0; k < 3; ++k) {
                fl.center[k] = prev.at[k] + (fl.center[k] - prev.at[k]) * alpha_pos;
                fl.color[k] = prev.color[k] + (fl.color[k] - prev.color[k]) * alpha_col;
            }
            fl.reach = prev.reach + (fl.reach - prev.reach) * alpha_col;
            fl.fade = std::min(prev.fade + 0.35f, 1.0f);
        } else {
            // Smooth ignition for newly spawned bursts (snappy 2-frame rise without single-frame flash pops).
            fl.fade = 0.55f;
            for (int k = 0; k < 3; ++k)
                fl.color[k] *= fl.fade;
        }
    }

    // 5) Smooth decay trail for recently extinguished effect clusters.
    constexpr float decay_step = 0.62f;
    constexpr float decay_floor = 0.015f;
    for (size_t j = 0; j < kept.size(); ++j) {
        const uint32_t kv = find_view_by_identity(f, kept[j].view_key);
        if (matched[j] || kv >= f.view_count || kv >= fresh.size() || fresh[kv])
            continue;
        const KeptLight& prev = kept[j];
        bool covered_by_host = false;
        for (uint32_t h = 0; h < host_count; ++h) {
            if (hosts[h].view != kv)
                continue;
            const float dx = prev.at[0] - hosts[h].at[0], dy = prev.at[1] - hosts[h].at[1],
                        dz = prev.at[2] - hosts[h].at[2];
            if (dx * dx + dy * dy + dz * dz <= hosts[h].r2) {
                covered_by_host = true;
                break;
            }
        }
        if (covered_by_host)
            continue;
        const float cr = prev.color[0] * decay_step;
        const float cg = prev.color[1] * decay_step;
        const float cb = prev.color[2] * decay_step;
        if (std::max({cr, cg, cb}) < decay_floor)
            continue;
        FrameLight trail{
            UINT32_MAX,        UINT32_MAX, {prev.at[0], prev.at[1], prev.at[2]}, prev.reach, {cr, cg, cb}, 1.0f,
            LightKind::moving, kv};
        trail.size = prev.size;
        trail.fade = prev.fade * decay_step;
        trail.effect_cluster = 1;
        (void)clusters.push_back(trail);
    }

    // 6) Save smoothed clusters for next frame and emit into f.given_lights.
    kept.clear();
    for (FrameLight& fl : clusters) {
        (void)kept.push_back(KeptLight{{fl.center[0], fl.center[1], fl.center[2]},
                                       {fl.color[0], fl.color[1], fl.color[2]},
                                       fl.reach,
                                       1.0f,
                                       fl.size,
                                       fl.fade,
                                       view_identity_key(f, fl.view),
                                       LightKind::moving});
        fl.fade = 1.0f; // already baked into fl.color
        if (!f.given_lights.push_back(fl))
            ++unshaped;
    }
}

struct Classes::State {
    RuleSet rules;
    uint64_t frame = 0; // frames classed since classes were wanted, from 1
    HashMap<uint64_t, Motion> motions;
    HashMap<uint64_t, TextureMotion> texture_motions;
    HashMap<uint64_t, TextureCycle> texture_cycles;
    HashMap<uint64_t, ViewMotion> view_motions;
    HashMap<uint64_t, uint32_t> places; // the frame's draws counted by their mesh, range, material and transform
    Vector<uint64_t> owners;            // the frame's owners of draws with joints or transforms, sorted
    Vector<CasterBox> caster_boxes;     // the frame's, while shadows are wanted
    Vector<CompanionCandidate> companion_candidates; // compact non-static world draws near characters
    Vector<FlatOccluder> flats;                      // the frame's, while the scene of rays is kept
    Vector<uint32_t> ground_shades;        // the frame's dark ground effects (owned_ground), while shadows are wanted
    Vector<uint64_t> keys;                 // a sweep's
    Vector<uint32_t> unnamed;              // the frame's first textures without a name
    Vector<uint8_t> view_moved;            // per view
    Vector<uint8_t> view_cut;              // per view
    Vector<float> view_camera;             // per view, 3 floats
    Vector<uint32_t> shadow_copies;        // copy targets whose latest copy was of a shadow map (SL_VIEW_SHADOW_MAP)
    Vector<float> glow_corners;            // find_glow_pieces' scratch
    Vector<FoundPiece> glow_found;         // the same
    Vector<GlowPiece> frame_pieces;        // a draw's glow pieces, found this frame
    Vector<uint8_t> console_taken;         // per frame light: its positional light is given
    Vector<KeptLight> kept_lights;         // the last frame's lights that fade (fade_lights), while lights are wanted
    Vector<uint8_t> kept_matched;          // fade_lights' scratch
    Vector<KeptLight> kept_effect_lights;  // Stage 3C: temporally smoothed emissive effect clusters
    Vector<uint8_t> kept_effect_matched;   // smooth_effect_clusters' scratch
    Vector<FrameLight> effect_cluster_in;  // smooth_effect_clusters' scratch
    Vector<FrameLight> effect_cluster_out; // smooth_effect_clusters' scratch
    Vector<uint8_t> view_fresh;            // per view: first frame, cut, or first frame wanting added_lights
    Vector<uint8_t> effect_fresh;          // per view: first frame, cut, or first frame wanting improved_effects
    Vector<MeshPlace> mesh_places_prev;    // previous frame's (mesh, t) for named transforms, sorted by mesh
    Vector<MeshPlace> mesh_places_curr;    // current frame's (mesh, t) for named transforms, sorted by mesh
    uint64_t mesh_places_prev_frame = 0;   // frame whose mesh_places_prev is stored
    uint64_t added_lights_frame = 0;       // the last frame that wanted added_lights (SL_LIGHTING_ADDED)
    uint64_t improved_fx_frame = 0;        // the last frame that wanted improved_effects (SL_LIGHTING_IMPROVED_EFFECTS)
    uint32_t unshaped = 0;                 // the frame's
    // Textures' first names, NUL-terminated, each kept once: by its hash, its offset in name_chars.
    Vector<char> name_chars;
    HashMap<uint64_t, uint32_t> name_index;

    // The name's place in name_chars + 1, added if new; 0 when out of memory.
    uint32_t intern(std::string_view name) {
        const uint64_t hash = Hash<std::string_view>{}(name);
        if (const uint32_t* at = name_index.find(hash); at && std::string_view(name_chars.data() + *at) == name)
            return *at + 1;
        uint32_t at = 0;
        if (!append_text(name_chars, name, &at))
            return 0;
        (void)name_index.try_emplace(hash, at); // a name of the same hash stays the one found
        return at + 1;
    }
};

Classes::~Classes() {
    if (jobs_started_)
        jobs_.stop();
    mem_delete(state_);
    mem_delete(loaded_);
}

void Classes::set_root(const char* root) {
    std::lock_guard lock(mutex_);
    std::snprintf(root_, sizeof root_, "%s", root ? root : "user:classes");
}

void Classes::begin_load(bool now) {
    {
        std::lock_guard lock(mutex_);
        load_serial_.fetch_add(1, std::memory_order_relaxed);
        mem_delete(loaded_);
        loaded_ = nullptr;
        loading_ = true;
        user_files_game_id(game_id_);
    }
    if (now) {
        load_job(this);
        take_loaded();
        return;
    }
    if (!jobs_started_)
        jobs_started_ = jobs_.start(1, 4);
    jobs_.submit(group_, &load_job, this);
}

void Classes::load_job(void* self) {
    auto& c = *static_cast<Classes*>(self);
    char root[sizeof c.root_], id[sizeof c.game_id_];
    uint64_t serial = 0;
    {
        std::lock_guard lock(c.mutex_);
        serial = c.load_serial_.load(std::memory_order_relaxed);
        std::memcpy(root, c.root_, sizeof root);
        std::memcpy(id, c.game_id_, sizeof id);
    }
    RuleSet* set = mem_new<RuleSet>();
    const bool ok = set && load_rules(root, id, *set, &c.load_serial_, serial);
    {
        std::lock_guard lock(c.mutex_);
        if (c.load_serial_.load(std::memory_order_relaxed) == serial) {
            c.loading_ = false;
            if (ok) {
                mem_delete(c.loaded_);
                c.loaded_ = set;
                set = nullptr;
            }
        }
    }
    mem_delete(set);
}

void Classes::take_loaded() {
    RuleSet* set = nullptr;
    {
        std::lock_guard lock(mutex_);
        set = loaded_;
        loaded_ = nullptr;
    }
    if (!set)
        return;
    state_->rules = std::move(*set);
    mem_delete(set);
    rules_.store(static_cast<uint32_t>(state_->rules.names.size()), std::memory_order_relaxed);
    bad_lines_.store(state_->rules.bad_lines, std::memory_order_relaxed);
    float rule_reach = 0.0f;
    for (const ClassRule& rule : state_->rules.rules)
        rule_reach = std::max(rule_reach, rule.reach);
    rule_reach_.store(rule_reach, std::memory_order_relaxed);
    // Each texture is named again at its next find, and matched against these rules.
    g_generation.store(next_generation(), std::memory_order_release);
}

void Classes::start(Frame& f) {
    state_ = mem_new<State>();
    if (!state_) {
        SL_WARN("render", "scene classes: memory ran out, so draws are not classed");
        return;
    }
    {
        std::lock_guard lock(g_snapshot_mutex);
        g_snapshot.rows.reset();
        if (!g_snapshot.rows.resize(f.draws.size()))
            g_snapshot.rows.reset();
        g_snapshot_valid = false;
    }
    g_reload.store(0, std::memory_order_relaxed);
    g_generation.store(next_generation(), std::memory_order_release);
    begin_load((g_wanted.load(std::memory_order_relaxed) & classes_want_goldens) != 0);
}

void Classes::stop(Resources& r) {
    {
        std::lock_guard lock(mutex_);
        load_serial_.fetch_add(1, std::memory_order_relaxed);
        loading_ = false;
    }
    if (jobs_started_) {
        jobs_.stop(); // a load stops at its next file
        jobs_started_ = false;
    }
    {
        std::lock_guard lock(mutex_);
        mem_delete(loaded_);
        loaded_ = nullptr;
    }
    mem_delete(state_);
    state_ = nullptr;
    g_generation.store(0, std::memory_order_release);
    rules_.store(0, std::memory_order_relaxed);
    rule_reach_.store(0.0f, std::memory_order_relaxed);
    bad_lines_.store(0, std::memory_order_relaxed);
    r.meshes.for_each([&](uint32_t, Mesh& m) {
        m.shapes.reset();
        m.glow_ranges.reset();
        m.glow_pieces.reset();
        m.reflect_ranges.reset();
        m.reflect_pieces.reset();
    });
    r.textures.for_each([](uint32_t, Texture& t) {
        t.class_name = 0;
        t.rule = 0;
        t.names_generation = 0;
    });
    std::lock_guard lock(g_snapshot_mutex);
    g_snapshot.rows.reset();
    g_snapshot.row_count = 0;
    g_snapshot_valid = false;
}

void Classes::shutdown(Resources& r) {
    if (state_)
        stop(r);
    frames_.store(0, std::memory_order_relaxed);
    unshaped_.store(0, std::memory_order_relaxed);
    named_.store(0, std::memory_order_relaxed);
    lights_added_.store(0, std::memory_order_relaxed);
    lights_dropped_.store(0, std::memory_order_relaxed);
    lights_unshaped_.store(0, std::memory_order_relaxed);
    blobs_hidden_.store(0, std::memory_order_relaxed);
}

void Classes::set_names(Texture& t, const char* const* names, uint32_t count) {
    const uint32_t generation = g_generation.load(std::memory_order_relaxed);
    if (!state_ || generation == 0 || !names)
        return;
    t.class_name = 0;
    t.rule = 0;
    t.names_generation = generation;
    for (uint32_t i = 0; i < count; ++i) {
        if (!names[i] || !names[i][0])
            continue;
        if (t.class_name == 0)
            t.class_name = state_->intern(names[i]);
        if (t.rule == 0)
            if (const uint32_t rule = state_->rules.find(names[i]); rule != UINT32_MAX)
                t.rule = rule + 1;
    }
    named_.fetch_add(1, std::memory_order_relaxed);
}

std::string_view Classes::texture_name(const Texture& t) const {
    if (!state_ || t.class_name == 0 || t.class_name > state_->name_chars.size())
        return {};
    return state_->name_chars.data() + (t.class_name - 1);
}

float Classes::light_reach(bool fixed) const {
    return world_meter_ * (fixed ? fixed_reach_meters : moving_reach_meters);
}

float Classes::farthest_light(float radius) const {
    const float own = world_meter_ > 0.0f ? world_meter_ * fixed_reach_meters : fixture_reach_sides * 2.0f * radius;
    return std::max(rule_reach_.load(std::memory_order_relaxed), own);
}

void Classes::stats(sl_render_stats& out) const {
    out.lights_added = lights_added_.load(std::memory_order_relaxed);
    out.lights_dropped = lights_dropped_.load(std::memory_order_relaxed);
    out.lights_unshaped = lights_unshaped_.load(std::memory_order_relaxed);
    out.blob_shadows_hidden = blobs_hidden_.load(std::memory_order_relaxed);
    out.classes_frames = frames_.load(std::memory_order_relaxed);
    out.classes_unshaped = unshaped_.load(std::memory_order_relaxed);
    out.classes_textures_named = named_.load(std::memory_order_relaxed);
    out.classes_rules = rules_.load(std::memory_order_relaxed);
    out.classes_bad_lines = bad_lines_.load(std::memory_order_relaxed);
}

void Classes::submit(Frame& f, Resources& r) {
    if (!classes_wanted()) {
        if (state_)
            stop(r);
        if (!f.classes.empty())
            f.classes.reset(); // each frame slot's at its next submit
        if (f.given_lights.capacity())
            f.given_lights.reset();
        if (f.draw_light_owners.capacity())
            f.draw_light_owners.reset();
        f.light_owner_count = 0;
        if (f.reflectors.capacity())
            f.reflectors.reset();
        if (f.effect_reflectors.capacity())
            f.effect_reflectors.reset();
        if (f.shadow_casters.capacity())
            f.shadow_casters.reset();
        return;
    }
    if (!state_) {
        start(f);
        if (!state_)
            return;
    }
    if (g_reload.exchange(0, std::memory_order_relaxed))
        begin_load((g_wanted.load(std::memory_order_relaxed) & classes_want_goldens) != 0);
    take_loaded();
    if (f.classes.size() < f.draws.size() && !f.classes.resize(f.draws.size())) {
        f.classes.reset();
        return;
    }
    classify(f, r);
    publish(f, r);
    if (const uint32_t hidden = classes_hidden(); hidden != 0)
        for (uint32_t i = 0; i < f.draw_count; ++i)
            if (f.draw_ok[i] && (hidden >> f.classes[i].cls & 1u))
                f.draw_ok[i] = 0;
}

void Classes::classify(Frame& f, Resources& r) {
    State& s = *state_;
    const uint64_t frame = ++s.frame;
    const uint32_t generation = g_generation.load(std::memory_order_relaxed);
    frames_.fetch_add(1, std::memory_order_relaxed);
    s.unshaped = 0;
    const uint32_t wanted = g_wanted.load(std::memory_order_relaxed);
    const bool added_lights = (wanted & (classes_want_lights | classes_want_lights_chosen)) != 0;
    const bool improved_fx = (wanted & (classes_want_improved_effects | classes_want_improved_effects_chosen)) != 0;
    const bool lights = added_lights || improved_fx;
    const bool shadows = (wanted & (classes_want_shadows | classes_want_shadows_chosen)) != 0;
    const bool rays = (wanted & classes_want_rays) != 0;
    uint64_t blobs_hidden = 0;
    const bool reflections = (wanted & (classes_want_reflections | classes_want_reflections_chosen)) != 0;
    if (lights) {
        f.given_lights.clear();
    } else {
        if (f.given_lights.capacity())
            f.given_lights.reset();
    }
    if (!added_lights && s.kept_lights.capacity())
        s.kept_lights.reset();
    if (!improved_fx && s.kept_effect_lights.capacity())
        s.kept_effect_lights.reset();
    // Each lighting subsystem tracks its own freshness independently so toggling either live snaps cleanly.
    const bool added_new = added_lights && s.added_lights_frame + 1 != frame;
    const bool improved_new = improved_fx && s.improved_fx_frame + 1 != frame;
    if (added_lights)
        s.added_lights_frame = frame;
    if (improved_fx)
        s.improved_fx_frame = frame;
    f.light_owner_count = 0;
    if (reflections) {
        f.reflectors.clear();
        if (improved_fx)
            f.effect_reflectors.clear();
        else if (f.effect_reflectors.capacity())
            f.effect_reflectors.reset();
    } else {
        if (f.reflectors.capacity())
            f.reflectors.reset();
        if (f.effect_reflectors.capacity())
            f.effect_reflectors.reset();
    }
    if (shadows)
        f.shadow_casters.clear();
    else if (f.shadow_casters.capacity())
        f.shadow_casters.reset();
    s.caster_boxes.clear();
    s.companion_candidates.clear();
    s.flats.clear();
    s.ground_shades.clear();
    uint32_t unshaped_lights = 0;

    // Each view's camera, and whether it moved since the last frame. A scene load (sl_frame_snap_all) cuts every view.
    if (!s.view_moved.resize(f.view_count) || !s.view_cut.resize(f.view_count) || !s.view_fresh.resize(f.view_count) ||
        !s.effect_fresh.resize(f.view_count) || !s.view_camera.resize(size_t{f.view_count} * 3))
        return;
    for (uint32_t v = 0; v < f.view_count; ++v) {
        const sl_view_desc& view = f.views[v];
        float camera[3];
        camera_position(view.camera.view, camera);
        std::memcpy(&s.view_camera[size_t{v} * 3], camera, sizeof camera);
        s.view_cut[v] = f.cut[v] || f.snap_all;
        s.view_moved[v] = 0;
        s.view_fresh[v] = 1;
        s.effect_fresh[v] = 1;
        const uint64_t key = view_identity_key(f, v);
        const auto entry = s.view_motions.try_emplace(key, ViewMotion{});
        if (!entry.value)
            continue;
        ViewMotion& m = *entry.value;
        const bool cut_or_gap = entry.inserted || s.view_cut[v] || m.seen + 1 != frame;
        s.view_fresh[v] = cut_or_gap || added_new;
        s.effect_fresh[v] = cut_or_gap || improved_new;
        s.view_moved[v] = !entry.inserted && m.seen + 1 == frame &&
                          differs(camera, m.camera, 3, move_tolerance(camera, m.camera, 3));
        std::memcpy(m.camera, camera, sizeof camera);
        m.seen = frame;
    }
    // What each copy target holds: the game's own shadow map, or a picture of the scene, by the view its latest copy
    // read. A copy target never seen copied counts as a picture.
    for (uint32_t c = 0; c < f.copy_count; ++c) {
        const uint32_t v = f.copies[c].view.id, id = f.copies[c].texture.id;
        if (v < 1 || v > f.view_count)
            continue;
        const bool shadow = (f.views[v - 1].flags & SL_VIEW_SHADOW_MAP) != 0;
        uint32_t* const at = std::find(s.shadow_copies.begin(), s.shadow_copies.end(), id);
        if (shadow && at == s.shadow_copies.end() && s.shadow_copies.size() < 64)
            (void)s.shadow_copies.push_back(id);
        else if (!shadow && at != s.shadow_copies.end())
            s.shadow_copies.swap_remove(static_cast<size_t>(at - s.shadow_copies.begin()));
    }

    const auto first_xform = [&](const sl_draw_desc& d) -> const XformRecord* {
        if (d.xform_count == 0 || !d.xforms || d.xforms[0].id < 1 || d.xforms[0].id > f.xform_count)
            return nullptr;
        return &f.xforms[d.xforms[0].id - 1];
    };
    const auto frame_mesh = [&](const sl_draw_desc& d) -> const sl_mesh_desc* {
        return is_frame_mesh(d.mesh.id) && d.mesh.id <= f.mesh_count ? &f.mesh_descs[d.mesh.id - 1] : nullptr;
    };

    // The owners whose draws have joints or more than one transform: their every draw is a character's.
    // Also record each retained mesh's world translations for named transforms on this frame so slot/ordinal reorders
    // when static instances are sorted or culled are not mistaken for object motion.
    s.owners.clear();
    s.mesh_places_curr.clear();
    for (uint32_t i = 0; i < f.draw_count; ++i) {
        if (!f.draw_ok[i])
            continue;
        const sl_draw_desc& d = f.draws[i].desc;
        const XformRecord* xf = first_xform(d);
        if (xf && xf->id != 0 && !is_frame_mesh(d.mesh.id))
            (void)s.mesh_places_curr.push_back(
                MeshPlace{d.mesh.id, 1u, {xf->world.m[0][3], xf->world.m[1][3], xf->world.m[2][3]}});
        const uint64_t owner = xf ? owner_prefix(xf->id) : 0;
        if (owner == 0)
            continue;
        if (d.xform_count > 1) {
            if (!s.owners.push_back(owner))
                break;
        } else if (!is_frame_mesh(d.mesh.id)) {
            const Mesh* mesh = r.mesh(d.mesh.id, f.serial);
            if (mesh && mesh->highest_joint > 0 && !s.owners.push_back(owner))
                break;
        }
    }
    std::sort(s.owners.begin(), s.owners.end());
    (void)s.owners.resize(static_cast<size_t>(std::unique(s.owners.begin(), s.owners.end()) - s.owners.begin()));
    std::sort(s.mesh_places_curr.begin(), s.mesh_places_curr.end(), [](const MeshPlace& a, const MeshPlace& b) {
        if (a.mesh != b.mesh)
            return a.mesh < b.mesh;
        if (a.t[0] != b.t[0])
            return a.t[0] < b.t[0];
        if (a.t[1] != b.t[1])
            return a.t[1] < b.t[1];
        return a.t[2] < b.t[2];
    });
    if (!s.mesh_places_curr.empty()) {
        size_t out_n = 0;
        for (size_t k = 0; k < s.mesh_places_curr.size(); ++k) {
            const MeshPlace& p = s.mesh_places_curr[k];
            if (out_n > 0 && s.mesh_places_curr[out_n - 1].mesh == p.mesh &&
                s.mesh_places_curr[out_n - 1].t[0] == p.t[0] && s.mesh_places_curr[out_n - 1].t[1] == p.t[1] &&
                s.mesh_places_curr[out_n - 1].t[2] == p.t[2])
                s.mesh_places_curr[out_n - 1].count += p.count;
            else
                s.mesh_places_curr[out_n++] = p;
        }
        (void)s.mesh_places_curr.resize(out_n);
    }

    s.places.clear();
    for (uint32_t i = 0; i < f.draw_count; ++i) {
        DrawClass& out = f.classes[i];
        out = DrawClass{};
        if (!f.draw_ok[i]) {
            out.reason = static_cast<uint8_t>(ClassReason::refused);
            continue;
        }
        const sl_resolved_draw& rd = f.draws[i];
        const sl_draw_desc& d = rd.desc;
        const uint32_t v = rd.view.id - 1;
        if (rd.view.id < 1 || rd.view.id > f.view_count) {
            out.reason = static_cast<uint8_t>(ClassReason::refused);
            continue;
        }
        const sl_view_desc& view = f.views[v];
        const Material* material = r.material(d.material.id, f.serial);
        // Fast path for HUD/2D and game shadow-map views: skips all motion/texture/shape hash-table lookups.
        if (view.flags & (SL_VIEW_SHADOW_MAP | SL_VIEW_2D) || orthographic(view.camera.projection)) {
            const bool is_shadow = (view.flags & SL_VIEW_SHADOW_MAP) != 0;
            uint32_t flags = d.flags & (SL_DRAW_ORDER_INDEPENDENT | SL_DRAW_GIVES_LIGHT);
            if (material && material->has_combiner) {
                const sl_combiner_desc& comb = material_combiner(*material);
                for (uint32_t c = 0; c < comb.channel_count && c < 2; ++c)
                    if (comb.lighting[c].lit || comb.lighting[c + 2].lit)
                        flags |= SL_DRAW_LIT;
            }
            const XformRecord* xf = first_xform(d);
            const sl_mesh_desc* own = frame_mesh(d);
            if (!xf && !own)
                flags |= SL_DRAW_STATIC;
            if (is_shadow)
                flags &= SL_DRAW_ORDER_INDEPENDENT;
            out.cls = static_cast<uint8_t>(is_shadow ? SL_DRAW_CLASS_BLOB_SHADOW : SL_DRAW_CLASS_HUD);
            out.reason = static_cast<uint8_t>(is_shadow                   ? ClassReason::shadow_map
                                              : (view.flags & SL_VIEW_2D) ? ClassReason::view_2d
                                                                          : ClassReason::orthographic);
            out.flags = flags;
            if (shadows && is_shadow) {
                f.draw_ok[i] = 0;
                ++blobs_hidden;
            }
            continue;
        }
        const bool blended = material && material->blend != SL_BLEND_OPAQUE;
        const bool no_depth_write = material && (material->flags & SL_MATERIAL_NO_DEPTH_WRITE);
        const XformRecord* xf = first_xform(d);
        const sl_mesh_desc* own = frame_mesh(d);
        Mesh* mesh = own ? nullptr : live_mesh(r, d.mesh.id, f.serial);

        // The draw's key, its place among the frame's draws of the same transform, mesh, range and material.
        uint64_t key = hash_combine(xf ? xf->id : 0, own ? 0 : d.mesh.id);
        key = hash_combine(key, uint64_t{d.range.first} << 32 | d.range.count);
        key = hash_combine(key, d.material.id);
        if (const auto place = s.places.try_emplace(key, 0u); place.value)
            key = hash_combine(key, (*place.value)++);

        // The transform's moves.
        bool moved = false, ever = false, still = false, held = false;
        bool tracked = false;
        float travel_sq = 0.0f;
        if (xf) {
            const uint64_t motion_key = xf->id ? hash_combine(3, xf->id) : hash_combine(4, key);
            const auto entry = s.motions.try_emplace(motion_key, Motion{});
            if (entry.value) {
                tracked = true;
                Motion& m = *entry.value;
                const float t[3] = {xf->world.m[0][3], xf->world.m[1][3], xf->world.m[2][3]};
                const float* camera = &s.view_camera[size_t{v} * 3];
                const float rel[3] = {t[0] - camera[0], t[1] - camera[1], t[2] - camera[2]};
                if (m.seen != frame) {
                    if (entry.inserted || s.view_cut[v]) {
                        std::memcpy(m.start, t, sizeof m.start);
                        if (entry.inserted)
                            m.free_moved = 0;
                    }
                    // Its jump at a cut is no move: the camera's cut put it at its place anew, as a scene load
                    // puts the world. Likewise, if static instances of a retained mesh swap slots or shift ordinals
                    // when sorted or culled, either t was already occupied by that mesh last frame or none of the
                    // instances at m.t left it on this frame — neither indicates an object genuinely moving.
                    const bool previous = !entry.inserted && m.seen + 1 == frame;
                    const bool raw_moved =
                        previous && !s.view_cut[v] && differs(t, m.t, 3, move_tolerance(t, m.t, 3));
                    bool shifted = false;
                    if (raw_moved && xf->id != 0 && !own && s.mesh_places_prev_frame + 1 == frame) {
                        if (mesh_place_count(s.mesh_places_prev, d.mesh.id, t) > 0) {
                            shifted = true;
                        } else {
                            const uint32_t prev_at_mt = mesh_place_count(s.mesh_places_prev, d.mesh.id, m.t);
                            shifted =
                                prev_at_mt > 0 && mesh_place_count(s.mesh_places_curr, d.mesh.id, m.t) >= prev_at_mt;
                        }
                    }
                    m.moved = raw_moved && !shifted;
                    m.ever = !entry.inserted && (m.ever || m.moved);
                    m.since = m.moved ? 0 : m.since < moving_frames ? uint8_t(m.since + 1) : moving_frames;
                    // A sky follows the camera: its place from the camera holds from where the count began, not
                    // from the last tick, through ticks in which the camera and it both moved. A still draw holds
                    // from tick to tick under a slow camera, and never moves. Once a draw has moved independently of
                    // the camera (free_moved), a single coincidental frame of matching camera velocity does not drop
                    // its shadow casting.
                    const bool rel_held = holds(m.rel, rel);
                    if (m.moved && !rel_held)
                        m.free_moved = 1;
                    if (!previous || s.view_cut[v] || shifted || !rel_held) {
                        m.still = 0;
                        std::memcpy(m.rel, rel, sizeof m.rel);
                    } else if (s.view_moved[v] && m.moved && m.still < UINT16_MAX) {
                        ++m.still;
                    }
                    std::memcpy(m.t, t, sizeof m.t);
                    m.seen = frame;
                }
                // An animation holds its place for a tick where its loop turns, and a piece the game moves in steps
                // stands between them: either still moves, so what it is does not flip for that tick.
                moved = m.moved || (m.ever && m.since < moving_frames);
                ever = m.ever;
                still = m.still >= sky_ticks;
                held = (!m.free_moved && m.still != 0) || m.still >= sky_ticks || s.view_cut[v];
                const float dx = m.t[0] - m.start[0], dy = m.t[1] - m.start[1], dz = m.t[2] - m.start[2];
                travel_sq = dx * dx + dy * dy + dz * dz;
            }
        }

        // Its texture matrices' moves: bit n for generator n's coordinates, whose texture or post matrix moved.
        uint32_t scrolled_coords = 0;
        for (uint32_t k = 0; k < d.texture_xform_count && d.texture_xforms; ++k) {
            const uint32_t id = d.texture_xforms[k].id;
            if (id < 1 || id > f.xform_count)
                continue;
            const XformRecord& rec = f.xforms[id - 1];
            const uint64_t texture_key = rec.id ? hash_combine(5, rec.id) : hash_combine(hash_combine(6, key), k);
            const auto entry = s.texture_motions.try_emplace(texture_key, TextureMotion{});
            if (!entry.value)
                continue;
            TextureMotion& m = *entry.value;
            if (m.seen != frame) {
                const float* now = &rec.world.m[0][0];
                m.moved = !entry.inserted && !s.view_cut[v] && differs(now, m.m, 12, matrix_change);
                std::memcpy(m.m, now, sizeof m.m);
                m.seen = frame;
            }
            if (m.moved)
                scrolled_coords |= 1u << (k % SL_COMBINER_MAX_TEXGENS);
        }
        const bool scrolled = scrolled_coords != 0;

        // Flipbook texture cycling on stationary geometry (for example, animated water surfaces).
        bool cycled = false;
        const uint32_t bound_tex0 = d.textures && d.texture_count ? d.textures[0].texture.id : 0u;
        if (!own && bound_tex0 != 0 && !moved) {
            const auto entry = s.texture_cycles.try_emplace(key, TextureCycle{bound_tex0, 0u, frame});
            if (entry.value) {
                TextureCycle& tc = *entry.value;
                if (!entry.inserted && tc.seen != frame) {
                    if (tc.tex0 != bound_tex0 && tc.swaps < 16u)
                        ++tc.swaps;
                    tc.tex0 = bound_tex0;
                    tc.seen = frame;
                }
                cycled = tc.swaps >= 2u;
            }
        }

        uint32_t cls = SL_DRAW_CLASS_UNKNOWN;
        ClassReason reason = ClassReason::none;
        uint32_t rule_index = UINT32_MAX;
        const uint32_t column = anchor_column(raw(d.anchor));
        // 0. A draw of the game's own shadow map, which nothing overrides: the port marked its view.
        // 1. HUD by the hardware model, which nothing overrides.
        if (view.flags & SL_VIEW_SHADOW_MAP) {
            cls = SL_DRAW_CLASS_BLOB_SHADOW, reason = ClassReason::shadow_map;
        } else if (view.flags & SL_VIEW_2D) {
            cls = SL_DRAW_CLASS_HUD, reason = ClassReason::view_2d;
        } else if (orthographic(view.camera.projection)) {
            cls = SL_DRAW_CLASS_HUD, reason = ClassReason::orthographic;
        } else if (anchor_column(raw(view.anchor)) == SL_ANCHOR_STRETCH &&
                   (column == SL_ANCHOR_LEFT || column == SL_ANCHOR_RIGHT)) {
            cls = SL_DRAW_CLASS_HUD, reason = ClassReason::anchored;
        }
        // Cache per-draw texture lookups across rule, copy-target, paint-detail, and mean-color checks.
        const Texture* bound_tex[SL_DRAW_MAX_TEXTURES];
        uint8_t bound_tex_seen = 0;
        const auto get_texture = [&](uint32_t t) -> const Texture* {
            if (!d.textures || t >= d.texture_count || t >= SL_DRAW_MAX_TEXTURES)
                return nullptr;
            const uint8_t bit = static_cast<uint8_t>(1u << t);
            if (!(bound_tex_seen & bit)) {
                bound_tex[t] = r.texture(d.textures[t].texture.id, f.serial);
                bound_tex_seen |= bit;
            }
            return bound_tex[t];
        };
        // 2. A rule for one of its textures, by slot.
        if (!s.rules.rules.empty()) {
            for (uint32_t t = 0; cls == SL_DRAW_CLASS_UNKNOWN && t < d.texture_count && d.textures; ++t) {
                const Texture* texture = get_texture(t);
                if (texture && texture->rule && texture->names_generation == generation &&
                    texture->rule <= s.rules.rules.size()) {
                    rule_index = texture->rule - 1;
                    cls = s.rules.rules[rule_index].cls, reason = ClassReason::rule;
                }
            }
        }
        // 3. The kit's.
        const uint32_t kit = raw(d.cls);
        if (cls == SL_DRAW_CLASS_UNKNOWN && kit >= SL_DRAW_CLASS_WORLD && kit <= SL_DRAW_CLASS_HUD)
            cls = kit, reason = ClassReason::kit;

        // The range's shape, for the model and the flags.
        MeshShape shape{};
        if (cls != SL_DRAW_CLASS_HUD) {
            if (own) {
                shape = compute_shape(mesh_data(*own), d.range.first, d.range.count);
            } else if (mesh && !mesh->data.empty()) {
                const MeshShape probe{d.range.first, d.range.count, 0.0f, 0, 0, {}, 0.0f, 0.0f, {}, 0, 0.0f, {}, 0.0f};
                auto* at = std::lower_bound(mesh->shapes.begin(), mesh->shapes.end(), probe, shape_before);
                if (at != mesh->shapes.end() && at->first == probe.first && at->count == probe.count) {
                    shape = *at;
                } else {
                    shape = compute_shape(mesh_data(*mesh), d.range.first, d.range.count);
                    const size_t index = static_cast<size_t>(at - mesh->shapes.begin());
                    if (mesh->shapes.push_back(shape))
                        std::rotate(mesh->shapes.begin() + index, mesh->shapes.end() - 1, mesh->shapes.end());
                }
            } else {
                ++s.unshaped;
            }
        }
        const bool flat = shape.ok && shape.flat < flat_ratio;
        const bool level = shape.ok && level_of(xf, shape.axis) > level_cosine;
        // Laid on the ground as a shadow is: blended over it, flat and level, writing no depth.
        const bool ground = blended && no_depth_write && flat && level;
        const uint32_t primitive = own ? raw(own->primitive) : mesh ? raw(mesh->primitive) : 0;
        const bool additive = material && (material->blend == SL_BLEND_ADD ||
                                           (material->blend == SL_BLEND_CUSTOM &&
                                            material->blend_equation.color_dst == SL_BLEND_FACTOR_ONE &&
                                            material->blend_equation.color_op == SL_BLEND_OP_ADD));
        // The pictures of the scene its stages read, copies (SL_TEXTURE_COPY_TARGET) not of a shadow map: bit t for
        // texture t.
        uint32_t copied = 0;
        if (cls != SL_DRAW_CLASS_HUD && material && material->has_combiner && d.textures) {
            const sl_combiner_desc& c = material_combiner(*material);
            uint32_t read = 0;
            for (uint32_t k = 0; k < c.stage_count && k < SL_COMBINER_MAX_STAGES; ++k)
                if (c.stages[k].texture < d.texture_count && c.stages[k].texture < SL_DRAW_MAX_TEXTURES)
                    read |= 1u << c.stages[k].texture;
            for (uint32_t t = 0; read >> t; ++t) {
                const Texture* texture = read >> t & 1u ? get_texture(t) : nullptr;
                if (texture && (texture->flags & SL_TEXTURE_COPY_TARGET) &&
                    std::find(s.shadow_copies.begin(), s.shadow_copies.end(), d.textures[t].texture.id) ==
                        s.shadow_copies.end())
                    copied |= 1u << t;
            }
        }
        const bool alpha_add =
            material && (material->blend == SL_BLEND_ADD ||
                         (material->blend == SL_BLEND_CUSTOM && material->blend_equation.color_op == SL_BLEND_OP_ADD &&
                          material->blend_equation.color_src == SL_BLEND_FACTOR_SRC_ALPHA &&
                          material->blend_equation.color_dst == SL_BLEND_FACTOR_ONE));
        // Water by what its stages read, opaque or blended (water_material): a ripple's warp of a scrolled texture or
        // of the frame, standing still (including SRC_ALPHA+ONE additive liquid ripple layers, whose indirect warp
        // proves they are liquid surfaces rather than light glows).
        const bool warped =
            material && !moved && (!additive || alpha_add) && water_material(*material, scrolled_coords, copied);
        // A material whose kit states the game's indirect lookups (SL_MATERIAL_INDIRECT_STATED) is water by them
        // alone: a texture the game scrolls under it is a layer of the map, not water by itself. Without the
        // statement, a scroll is all a draw shows of its water.
        const bool scroll_water =
            !(material && material->has_combiner && (material->flags & SL_MATERIAL_INDIRECT_STATED));

        // 4. The hardware model and analysis across ticks.
        if (cls == SL_DRAW_CLASS_UNKNOWN) {
            const uint32_t vertices = own ? own->vertex_count : mesh ? mesh->vertex_count : 0;
            const uint8_t color_src = material ? material->blend_equation.color_src : 0;
            const uint8_t color_dst = material ? material->blend_equation.color_dst : 0;
            const bool reads_alpha =
                material && material->blend == SL_BLEND_CUSTOM &&
                (color_src == SL_BLEND_FACTOR_DST_ALPHA || color_src == SL_BLEND_FACTOR_INV_DST_ALPHA ||
                 color_dst == SL_BLEND_FACTOR_DST_ALPHA || color_dst == SL_BLEND_FACTOR_INV_DST_ALPHA);
            const uint64_t owner = xf ? owner_prefix(xf->id) : 0;
            if ((scroll_water && blended && !additive && scrolled && !moved) ||
                (cycled && !own && flat && level && !additive && !moved))
                cls = SL_DRAW_CLASS_WATER, reason = ClassReason::scrolling;
            else if (warped && !own)
                cls = SL_DRAW_CLASS_WATER, reason = ClassReason::warped;
            else if (ground && material->depth_offset != 0.0f)
                cls = SL_DRAW_CLASS_BLOB_SHADOW, reason = ClassReason::decal;
            else if (ground && (material->flags & SL_MATERIAL_NO_COLOR_WRITE))
                cls = SL_DRAW_CLASS_BLOB_SHADOW, reason = ClassReason::mask;
            else if (ground && reads_alpha)
                cls = SL_DRAW_CLASS_BLOB_SHADOW, reason = ClassReason::reads_alpha;
            else if (ground && moved && vertices == 4)
                cls = SL_DRAW_CLASS_BLOB_SHADOW, reason = ClassReason::moving_quad;
            else if (blended && moved)
                cls = SL_DRAW_CLASS_EFFECT, reason = ClassReason::moving;
            else if (primitive == SL_PRIMITIVE_PARTICLES)
                cls = SL_DRAW_CLASS_EFFECT, reason = ClassReason::particles;
            else if (blended && own)
                cls = SL_DRAW_CLASS_EFFECT, reason = ClassReason::frame_mesh;
            else if (owner && std::binary_search(s.owners.begin(), s.owners.end(), owner))
                cls = SL_DRAW_CLASS_CHARACTER, reason = ClassReason::skinned;
            else if (still && no_depth_write)
                cls = SL_DRAW_CLASS_SKY, reason = ClassReason::follows_camera;
            else
                cls = SL_DRAW_CLASS_WORLD, reason = ClassReason::world;
        }
        // A kit's world that the game scrolls under a blend that does not add, standing still, is water where its kit
        // states no indirect lookups (scroll_water), and so is one its stages warp as water (warped): a kit that draws
        // a map from its format knows the draw is the map's, not that its maker meant water, and what the game does
        // with it each tick says so. A scrolling glow, which adds, stays world.
        if (cls == SL_DRAW_CLASS_WORLD && reason == ClassReason::kit &&
            ((scroll_water && blended && !additive && scrolled && !moved) ||
             (cycled && !own && flat && level && !additive && !moved)))
            cls = SL_DRAW_CLASS_WATER, reason = ClassReason::scrolling;
        else if (cls == SL_DRAW_CLASS_WORLD && reason == ClassReason::kit && warped)
            cls = SL_DRAW_CLASS_WATER, reason = ClassReason::warped;

        // The flags.
        uint32_t flags = d.flags & (SL_DRAW_ORDER_INDEPENDENT | SL_DRAW_GIVES_LIGHT);
        if (material && material->has_combiner) {
            const sl_combiner_desc& comb = material_combiner(*material);
            for (uint32_t c = 0; c < comb.channel_count && c < 2; ++c)
                if (comb.lighting[c].lit || comb.lighting[c + 2].lit)
                    flags |= SL_DRAW_LIT;
        }
        // A giant unfogged or non-depth-writing shell enclosing the camera (such as a static starfield, distant sky
        // dome, or cloud canopy) is sky backdrop rather than world geometry, so promote it cleanly to
        // SL_DRAW_CLASS_SKY (preventing dynamic lights, procedural relief/bump, reflections, or shadows from leaking
        // onto painted sky domes).
        bool sky_shell = false;
        if (cls == SL_DRAW_CLASS_WORLD && shape.ok && material &&
            (rule_index == UINT32_MAX || s.rules.rules[rule_index].cls == SL_DRAW_CLASS_UNKNOWN)) {
            const bool unfogged_combiner = material->has_combiner && material_combiner(*material).fog == SL_FOG_NONE;
            if (unfogged_combiner || (no_depth_write && !flat)) {
                const float scale = xf ? largest_scale(xf->world) : 1.0f;
                const float radius = shape.largest * scale;
                const float min_sky_radius = world_meter_ > 0.0f ? std::min(1200.0f, 100.0f * world_meter_) : 1200.0f;
                if (radius >= min_sky_radius) {
                    float cx = shape.center[0], cy = shape.center[1], cz = shape.center[2];
                    if (xf) {
                        const float x = xf->world.m[0][0] * cx + xf->world.m[0][1] * cy + xf->world.m[0][2] * cz +
                                        xf->world.m[0][3];
                        const float y = xf->world.m[1][0] * cx + xf->world.m[1][1] * cy + xf->world.m[1][2] * cz +
                                        xf->world.m[1][3];
                        const float z = xf->world.m[2][0] * cx + xf->world.m[2][1] * cy + xf->world.m[2][2] * cz +
                                        xf->world.m[2][3];
                        cx = x, cy = y, cz = z;
                    }
                    const float dx = cx - s.view_camera[size_t{v} * 3 + 0];
                    const float dy = cy - s.view_camera[size_t{v} * 3 + 1];
                    const float dz = cz - s.view_camera[size_t{v} * 3 + 2];
                    sky_shell = dx * dx + dy * dy + dz * dz < radius * radius;
                }
            }
        }
        if (sky_shell)
            cls = SL_DRAW_CLASS_SKY;
        const bool solid = cls == SL_DRAW_CLASS_WORLD || cls == SL_DRAW_CLASS_CHARACTER;
        // A character casts, and of the world what the game lights or moves (excluding flat level static floor slabs
        // whose own coplanar quads would self-shadow adjacent floor tiles). A prelit part of the world, whose material
        // lights no channel, has its shade in its colors: it would cast on the world its maker shaded already. One the
        // game has moved through the world, a ship that flies or a door that slides, its maker could not shade into
        // the world under it: not one it holds before the camera, nor at a cut, where what holds is not known.
        const bool static_now = tracked ? !ever : !xf && !own;
        const bool static_lit_floor = cls == SL_DRAW_CLASS_WORLD && static_now && flat && level;
        if (solid && !sky_shell && !blended && !no_depth_write &&
            (cls == SL_DRAW_CLASS_CHARACTER || ((flags & SL_DRAW_LIT) && !static_lit_floor) || (ever && !held)))
            flags |= SL_DRAW_CASTS_SHADOWS;
        // A prelit part of the world stops the added lights all the same: its maker shaded none of them.
        bool occludes = solid && !sky_shell && !blended && !no_depth_write;
        // Receive shadows on solid world/characters, liquids, and flat level frame-mesh ground decals (blood/oil
        // corpse pools, footprints, scorch marks that are not additive glows or hidden blob shadows).
        const bool ground_decal = cls == SL_DRAW_CLASS_EFFECT && own != nullptr &&
                                  primitive != SL_PRIMITIVE_PARTICLES && !additive && flat && level;
        if ((solid && !sky_shell) || cls == SL_DRAW_CLASS_WATER || ground_decal)
            flags |= SL_DRAW_RECEIVES_SHADOWS;
        // Its textures' means (lights.hpp, TextureMean), the colors they show or, as a light, their glows': each
        // texture reads the color its bright texels add, at full alpha, so that a glow sprite lights with its core's
        // color and not one its clear edge dims. A texture with none is not known. The count bound.
        const auto means_of = [&](bool glow, TextureMean(&means)[SL_DRAW_MAX_TEXTURES]) {
            const uint32_t bound = d.textures ? std::min<uint32_t>(d.texture_count, SL_DRAW_MAX_TEXTURES) : 0;
            for (uint32_t t = 0; t < bound; ++t) {
                const Texture* texture = get_texture(t);
                const uint32_t color = texture ? (glow ? texture->glow_color : texture->mean_color) : 0;
                means[t].known = color != 0;
                if (means[t].known) {
                    for (int k = 0; k < 3; ++k)
                        means[t].rgb[k] = static_cast<float>(color >> (16 - 8 * k) & 255u);
                    means[t].alpha = glow ? 255.0f : texture->mean_alpha;
                }
            }
            return bound;
        };
        const float* const shape_ras = shape.colored ? shape.color : nullptr;

        // A floor: level, and seen from above, its plane under the eye. A flat level surface over the eye, a ceiling
        // or an overhang's underside, stands for what it reflects, as a wall does; one not flat, ground with hills,
        // stays a floor wherever the eye is.
        bool underfoot = level;
        if (level && flat) {
            float at[3] = {shape.center[0], shape.center[1], shape.center[2]};
            at[shape.axis] = shape.level;
            const float height = xf ? xf->world.m[1][0] * at[0] + xf->world.m[1][1] * at[1] +
                                          xf->world.m[1][2] * at[2] + xf->world.m[1][3]
                                    : at[1];
            underfoot = s.view_camera[size_t{v} * 3 + 1] >= height;
        }

        // What reflects (17k.2, reflections.hpp), each at the gloss its own data gives, the share of Fresnel's it
        // takes: flat, level water, sharp at all of it; and an opaque part of the world, at any angle, a floor, a
        // wall, a ceiling, a pillar or a machine's panel alike, by its maker's gloss where its maker gave it one, the
        // share of what it shows that its environment maps and specular channels give (maker_gloss), else by its
        // paint, polish rather than a mirror: a maker's gloss at the glossiest step, a paint at its own roughness
        // (roughness_step), never as glossy as a shine its maker gave. A floor by how smooth its paint is
        // (paint_gloss); one that stands, every surface pso-rewritten has not reviewed, at its paint's roughness
        // (paint_roughness), 0.6 where it cannot be measured. Not one that reads a copy of the frame, which shows the
        // game's own reflection or refraction there. Like water, only a mesh with a shape, which every retained mesh
        // has from its kept data (Mesh::data), whenever it was made.
        float maker = 0.0f, gloss = 0.0f, stood = 0.0f;
        uint8_t rough = 0;
        if (copied == 0 && cls == SL_DRAW_CLASS_WATER && shape.ok) {
            gloss = 1.0f;
        } else if (copied == 0 && (cls == SL_DRAW_CLASS_WORLD || cls == SL_DRAW_CLASS_CHARACTER) && shape.ok &&
                   material && !blended && !no_depth_write) {
            if (env_textures(*material) || specular_channels(*material)) {
                TextureMean means[SL_DRAW_MAX_TEXTURES];
                const uint32_t bound = means_of(false, means);
                maker = maker_gloss(*material, d, means, bound, shape_ras);
                rough = 1;
            } else if (const Texture* paint = get_texture(0)) {
                if (cls == SL_DRAW_CLASS_CHARACTER) {
                    if (paint->paint_detail != detail_unmeasured)
                        stood = paint_roughness(paint->paint_detail);
                } else if (underfoot) {
                    gloss = paint_gloss(paint->paint_detail);
                } else {
                    stood = paint_roughness(paint->paint_detail);
                }
                rough = gloss > 0.0f || stood > 0.0f ? roughness_step(paint->paint_detail) : uint8_t{0};
            }
        }
        if (gloss > 0.0f || maker > 0.0f || stood > 0.0f)
            flags |= SL_DRAW_REFLECTIVE;
        if (tracked ? !ever : !xf && !own)
            flags |= SL_DRAW_STATIC;
        // What glows: an additive draw whose material lights no channel. Of effects and characters (glowing weapons,
        // accessories, energy cores), every one; of the world, one that moves, scrolls its UVs on a real combiner
        // material (energy fences, teleporters, animated strips), or is fogged (map lamp halos and panels). A static
        // non-scrolling unfogged one is left out: a distant shaft that lights nothing near it.
        if (additive && !(flags & SL_DRAW_LIT) &&
            (cls == SL_DRAW_CLASS_EFFECT || cls == SL_DRAW_CLASS_CHARACTER ||
             (cls == SL_DRAW_CLASS_WORLD &&
              (!(flags & SL_DRAW_STATIC) ||
               (scrolled_coords != 0 && (material->has_combiner || reason != ClassReason::kit)) ||
               (material->has_combiner && material_combiner(*material).fog != SL_FOG_NONE)))))
            flags |= SL_DRAW_GIVES_LIGHT;
        if (rule_index != UINT32_MAX) {
            const ClassRule& rule = s.rules.rules[rule_index];
            flags = (flags | rule.add) & ~rule.remove;
            if (rule.remove & SL_DRAW_CASTS_SHADOWS)
                occludes = false;
        }
        if (reason == ClassReason::shadow_map) {
            flags &= SL_DRAW_ORDER_INDEPENDENT; // it neither casts, receives nor gives light
            occludes = false;
        }
        out.occludes = (occludes || (flags & SL_DRAW_CASTS_SHADOWS)) ? 1 : 0;
        // Elevated or long-travel moving world casters (aerial spaceships, birds, flying platforms) cast via
        // shadow_target just like characters so overhead station domes/ribs never discard their shadows in Pass 0/1
        // and sky-shadow scenes keep them casting consistently on every frame.
        bool aerial_world = false;
        if (cls == SL_DRAW_CLASS_WORLD && (flags & SL_DRAW_CASTS_SHADOWS) && ever && !held) {
            float world_y = xf ? xf->world.m[1][3] : 0.0f;
            if (shape.ok) {
                world_y = xf ? xf->world.m[1][0] * shape.center[0] + xf->world.m[1][1] * shape.center[1] +
                                   xf->world.m[1][2] * shape.center[2] + xf->world.m[1][3]
                             : shape.center[1];
            }
            const float elev_thresh = world_meter_ > 0.0f ? 0.5f * world_meter_ : 5.0f;
            const float travel_thresh = world_meter_ > 0.0f ? 3.0f * world_meter_ : 30.0f;
            aerial_world = (world_y > s.view_camera[size_t{v} * 3 + 1] + elev_thresh) ||
                           (travel_sq >= travel_thresh * travel_thresh);
        }
        out.sky_casts = (cls == SL_DRAW_CLASS_CHARACTER || aerial_world) ? 1 : 0;
        // A flat part of the world that stops rays or shadow blockers: a layer laid on another is found once the
        // frame's are known so flat floor/wall cutout layers never punch holes in shadows or rays.
        if ((rays || shadows) && out.occludes && cls == SL_DRAW_CLASS_WORLD && flat) {
            const uint8_t a = static_cast<uint8_t>((shape.axis + 1) % 3),
                          b = static_cast<uint8_t>((shape.axis + 2) % 3);
            const bool cutout = material && (material->alpha_cutoff > 0.0f ||
                                             (material->has_combiner && material_combiner(*material).alpha_test));
            (void)s.flats.push_back(FlatOccluder{xf ? &xf->world : nullptr,
                                                 i,
                                                 shape.axis,
                                                 static_cast<uint8_t>(cutout ? 1 : 0),
                                                 shape.level,
                                                 {shape.center[a], shape.center[b]},
                                                 {shape.half[a], shape.half[b]}});
        }
        out.cls = static_cast<uint8_t>(cls);
        out.reason = static_cast<uint8_t>(reason);
        out.rough = (flags & SL_DRAW_REFLECTIVE) ? rough : uint8_t{0};
        // A plane to mirror, for a reflective draw that is a flat floor, flat level water, or a flat sharp mirror
        // marked by a rule file at any angle. Sloped/vertical water (rivers, waterfalls), glossy walls, ceilings, and
        // pillars use screen-space/probe/ray reflections instead of taking over the mirror plane.
        out.plane = (flags & SL_DRAW_REFLECTIVE) && cls != SL_DRAW_CLASS_CHARACTER && flat &&
                            (underfoot || (out.rough == 0 && (cls != SL_DRAW_CLASS_WATER || level)))
                        ? 1
                        : 0;
        out.rule = rule_index == UINT32_MAX ? 0 : rule_index + 1;

        // The color it shows, from its textures' means (lights.hpp, shown_light): 0 without a material, or when a
        // texture it binds has none.
        const auto shown = [&](bool glow, const float* ras) -> uint32_t {
            if (!material)
                return 0u;
            TextureMean means[SL_DRAW_MAX_TEXTURES];
            const uint32_t bound = means_of(glow, means);
            return shown_light(*material, d, means, bound, ras);
        };
        // The color it shows over white textures, its tint.
        const auto tint = [&](const float* ras) {
            const TextureMean white[SL_DRAW_MAX_TEXTURES];
            const uint32_t bound = d.textures ? std::min<uint32_t>(d.texture_count, SL_DRAW_MAX_TEXTURES) : 0;
            return material ? shown_light(*material, d, white, bound, ras) : 0u;
        };
        // Its highlight (DrawClass::shine), the added lights' on it and the roughness it reflects at, while lights are
        // wanted or, of a reflective draw, reflections: an opaque draw's of the world or a character that writes depth,
        // from its own data as pso-rewritten's from its table: as rough as its paint is busy (paint_roughness), its
        // first texture that no environment map reads, and as much a metal as its maker's gloss says (maker_gloss),
        // the share of what it shows that its environment maps and specular channels give. A metal's is as sharp as
        // the reflections' glossiest step at all of it, and its Fresnel reflectance the color it shows in linear light
        // where that is known, f0 = lerp(0.04, albedo, metalness).
        if ((lights || (reflections && (flags & SL_DRAW_REFLECTIVE))) && material && !blended && !no_depth_write &&
            (cls == SL_DRAW_CLASS_WORLD || cls == SL_DRAW_CLASS_CHARACTER)) {
            const uint32_t env = env_textures(*material);
            const uint32_t bound = d.textures ? std::min<uint32_t>(d.texture_count, SL_DRAW_MAX_TEXTURES) : 0;
            float roughness = paint_roughness(detail_unmeasured);
            for (uint32_t t = 0; t < bound; ++t) {
                if (env >> t & 1u)
                    continue;
                if (const Texture* paint = get_texture(t))
                    roughness = paint_roughness(paint->paint_detail);
                break;
            }
            // The reflections weighed a shaped draw of the world's above.
            const bool weighed =
                copied == 0 && (cls == SL_DRAW_CLASS_WORLD || cls == SL_DRAW_CLASS_CHARACTER) && shape.ok;
            float metal = maker;
            if (!weighed && (env || specular_channels(*material))) {
                TextureMean means[SL_DRAW_MAX_TEXTURES];
                metal = maker_gloss(*material, d, means, means_of(false, means), shape_ras);
            }
            float f0[3] = {polished_f0, polished_f0, polished_f0};
            if (metal > 0.0f) {
                roughness += (reflect_roughness[1] - roughness) * metal;
                const uint32_t color = shown(false, shape_ras);
                for (int k = 0; color && k < 3; ++k) {
                    const float albedo = std::pow(static_cast<float>(color >> (16 - 8 * k) & 255u) / 255.0f, 2.2f);
                    f0[k] += (albedo - polished_f0) * metal;
                }
            }
            const auto byte = [](float x) {
                return static_cast<uint8_t>(std::lround(std::clamp(x, 1.0f / 255.0f, 1.0f) * 255.0f));
            };
            out.shine[0] = byte(roughness);
            for (int k = 0; k < 3; ++k)
                out.shine[1 + k] = byte(f0[k]);
        } else if ((lights || (reflections && (flags & SL_DRAW_REFLECTIVE))) && cls == SL_DRAW_CLASS_WATER) {
            // Liquids take crisp water specular (roughness 0.055, IOR 1.33 f0 0.02) so sun and combat lights sparkle
            // across animated ripples on lakes, rivers, and waterfalls alike.
            const auto byte = [](float x) {
                return static_cast<uint8_t>(std::lround(std::clamp(x, 1.0f / 255.0f, 1.0f) * 255.0f));
            };
            out.shine[0] = byte(0.055f);
            for (int k = 0; k < 3; ++k)
                out.shine[1 + k] = byte(reflect_f0);
        }
        // Its Fresnel reflectance, water's or a dielectric's, and its strength: a draw a rule file marks reflective
        // takes all of the share, as water does; a glossy floor its paint's gloss; one that stands the share that
        // makes what it reflects at a grazing angle, its most at its roughness (reflective_roughness, its highlight's,
        // which is its paint's), its paint's at its own roughness (grazing_at), all of it, and one its maker made
        // glossy the share that makes it its maker's gloss, each at most all of it. A polished floor gives its polish,
        // 1 less its roughness, of that, polish over paint rather than glass under the eye; one that stands, a wall, a
        // ceiling, a pillar or a machine, all of it, as pso-rewritten's walls take theirs. One whose most is under
        // what shows (visible_share) reflects nothing: it would cost the reflections' draws and show none; a standing
        // one whose paint is rougher than about 0.79. Its highlight is then kept only while lights are wanted.
        if (flags & SL_DRAW_REFLECTIVE) {
            const bool marked = rule_index != UINT32_MAX && (s.rules.rules[rule_index].add & SL_DRAW_REFLECTIVE);
            out.f0 = cls == SL_DRAW_CLASS_WATER ? reflect_f0 : polished_f0;
            const float polish = underfoot && out.rough != 0 ? 1.0f - reflect_roughness[out.rough] : 1.0f;
            const float most = grazing_at(out.f0, reflective_roughness(out.rough, out.plane, out.shine[0])) * polish;
            const float share = marked ? 1.0f
                                : gloss > 0.0f
                                    ? gloss
                                    : std::min(1.0f, (stood > 0.0f ? grazing_at(out.f0, stood) : maker) / most);
            out.strength = share * polish;
            if (!marked && share * most < visible_share) {
                flags &= ~uint32_t{SL_DRAW_REFLECTIVE};
                out.rough = out.plane = 0;
                out.strength = out.f0 = 0.0f;
                if (!lights)
                    std::fill(std::begin(out.shine), std::end(out.shine), uint8_t{0});
            }
        }
        out.flags = flags;
        // Upright or volumetric blended depth-tested, non-depth-writing effects (fireballs, explosions, smoke, spell
        // blasts) fade smoothly where they intersect opaque world geometry instead of clipping along hard lines;
        // floor-flat rings/runes/decals (flat && level) keep full crispness against the ground they lie on.
        if (cls == SL_DRAW_CLASS_EFFECT && blended && no_depth_write && material &&
            !(material->flags & SL_MATERIAL_NO_DEPTH_TEST) && !(flat && level) && lights_view(view))
            out.soft_particle = 1;
        // Its plane, while reflections are wanted: a reflective draw's that has one (DrawClass::plane) in a view of the
        // world and is not unseen (sl_frame_unseen), at its level along its thin axis, a piece at a time: a pooled
        // triangle mesh's range's flat pieces, found once (find_reflect_pieces), else its whole box.
        if (reflections && out.plane && cls != SL_DRAW_CLASS_HUD && shape.ok && !f.unseen[i]) {
            const float largest = shape.largest * (xf ? largest_scale(xf->world) : 1.0f);
            const ReflectPiece whole{
                {shape.center[0], shape.center[1], shape.center[2]}, shape.largest, shape.largest * shape.largest};
            const ReflectPiece* pieces = &whole;
            uint32_t piece_count = 1;
            if (!own && mesh && !mesh->data.empty() && primitive == SL_PRIMITIVE_TRIANGLES) {
                uint32_t found = 0;
                const ReflectPiece* cached = cached_pieces(mesh->reflect_ranges, mesh->reflect_pieces, d.range.first,
                                                           d.range.count, found, [&](Vector<ReflectPiece>& into) {
                                                               find_reflect_pieces(mesh_data(*mesh), d.range.first,
                                                                                   d.range.count, shape.axis, into);
                                                           });
                if (cached)
                    pieces = cached, piece_count = found;
            }
            const uint32_t xform = xf ? d.xforms[0].id - 1 : UINT32_MAX;
            for (uint32_t p = 0; p < piece_count && f.reflectors.size() < max_reflectors; ++p) {
                float at[3] = {pieces[p].center[0], pieces[p].center[1], pieces[p].center[2]};
                at[shape.axis] = shape.level;
                if (largest > 0.0f && std::isfinite(largest) && pieces[p].area > 0.0f)
                    (void)f.reflectors.push_back(FrameReflector{i,
                                                                xform,
                                                                {at[0], at[1], at[2]},
                                                                largest,
                                                                shape.axis,
                                                                out.f0,
                                                                pieces[p].area,
                                                                pieces[p].largest,
                                                                static_cast<uint8_t>(out.rough == 0 ? 1 : 0)});
            }
        }

        // A casting character's box in the world, while shadows are wanted: a cube of its range's largest side.
        if (shadows && cls == SL_DRAW_CLASS_CHARACTER && (flags & SL_DRAW_CASTS_SHADOWS) && shape.ok &&
            lights_view(view)) {
            float at[3] = {shape.center[0], shape.center[1], shape.center[2]};
            if (xf) {
                const auto& m = xf->world.m;
                for (int k = 0; k < 3; ++k)
                    at[k] = m[k][0] * shape.center[0] + m[k][1] * shape.center[1] + m[k][2] * shape.center[2] + m[k][3];
            }
            const float half = 0.5f * shape.largest * (xf ? largest_scale(xf->world) : 1.0f);
            if (half > 0.0f && std::isfinite(half) && std::isfinite(at[0]) && std::isfinite(at[1]) &&
                std::isfinite(at[2]))
                (void)s.caster_boxes.push_back(CasterBox{xf ? owner_prefix(xf->id) : 0,
                                                         i,
                                                         {at[0] - half, at[1] - half, at[2] - half},
                                                         {at[0] + half, at[1] + half, at[2] + half}});
        } else if (shadows && companion_shadow_reach_ > 0.0f && cls == SL_DRAW_CLASS_WORLD && !sky_shell && !blended &&
                   !no_depth_write && !flat && rule_index == UINT32_MAX && !(flags & SL_DRAW_STATIC) && shape.ok &&
                   lights_view(view)) {
            float at[3] = {shape.center[0], shape.center[1], shape.center[2]};
            if (xf) {
                const auto& m = xf->world.m;
                for (int k = 0; k < 3; ++k)
                    at[k] = m[k][0] * shape.center[0] + m[k][1] * shape.center[1] + m[k][2] * shape.center[2] + m[k][3];
            }
            const float half = 0.5f * shape.largest * (xf ? largest_scale(xf->world) : 1.0f);
            if (half > 0.0f && std::isfinite(half) && (world_meter_ <= 0.0f || half <= 0.75f * world_meter_) &&
                std::isfinite(at[0]) && std::isfinite(at[1]) && std::isfinite(at[2]))
                (void)s.companion_candidates.push_back(CompanionCandidate{i, {at[0], at[1], at[2]}, half});
        }

        // While the GPU sink draws shadows, a blob shadow is hidden, but for one that shows a bright color: a glow
        // the model takes for a shadow. A draw of the game's own shadow map always is: the scene has one set of
        // shadows.
        if (shadows && cls == SL_DRAW_CLASS_BLOB_SHADOW &&
            (reason == ClassReason::shadow_map || !(shown_luminance(shown(false, shape_ras)) > 0.5f))) {
            f.draw_ok[i] = 0;
            ++blobs_hidden;
            continue;
        }
        // While it does, an effect or a part of the world laid on the ground, in a blend that does not add and a dark
        // color, is a blob shadow where its owner draws a character (owned_ground, below): a kit that draws a game's
        // effects knows the draw is one, not that its game meant it for the shadow its character casts.
        if (shadows && ground && !additive && (cls == SL_DRAW_CLASS_EFFECT || cls == SL_DRAW_CLASS_WORLD) &&
            rule_index == UINT32_MAX && !(flags & SL_DRAW_GIVES_LIGHT) &&
            !(shown_luminance(shown(false, shape_ras)) > 0.5f))
            (void)s.ground_shades.push_back(i);

        // Unlit depth-non-writing alpha-blended glows whose color is bright and vividly saturated (energy bolts,
        // projectiles, teleporter rings, laser beams, fireballs, floating beacons, glowing neon signs and
        // holo-boards) also emit dynamic light; pale smoke, mist, dust, water spray, and giant sky layers stay unlit.
        const bool rule_no_light =
            rule_index != UINT32_MAX && (s.rules.rules[rule_index].remove & SL_DRAW_GIVES_LIGHT) != 0;
        if ((cls == SL_DRAW_CLASS_EFFECT || cls == SL_DRAW_CLASS_WORLD || cls == SL_DRAW_CLASS_CHARACTER) && blended &&
            !additive && no_depth_write && !sky_shell &&
            ((!(flags & SL_DRAW_LIT) &&
              (moved ||
               (scrolled_coords != 0 && ((material && material->has_combiner) || reason != ClassReason::kit)) ||
               (cls == SL_DRAW_CLASS_WORLD && material && material->has_combiner && d.texture_count > 0 &&
                world_meter_ > 0.0f && shape.ok &&
                shape.largest * (xf ? largest_scale(xf->world) : 1.0f) <= 22.0f * world_meter_))) ||
             (cls == SL_DRAW_CLASS_EFFECT && material && material->has_combiner && d.texture_count > 0 &&
              world_meter_ > 0.0f && shape.ok &&
              shape.largest * (xf ? largest_scale(xf->world) : 1.0f) <= 22.0f * world_meter_)) &&
            !(flags & SL_DRAW_GIVES_LIGHT) && !rule_no_light) {
            const uint32_t c_glow = shown(true, shape_ras);
            if (c_glow != 0) {
                const uint32_t r8 = c_glow >> 16 & 255u, g8 = c_glow >> 8 & 255u, b8 = c_glow & 255u;
                const uint32_t hi = std::max({r8, g8, b8});
                const uint32_t lo = std::min({r8, g8, b8});
                const uint32_t min_hi = (flags & SL_DRAW_LIT) != 0        ? 175u
                                        : (moved || scrolled_coords != 0) ? 140u
                                                                          : 175u;
                if (hi >= min_hi && (hi - lo) * 2u >= hi) {
                    flags |= SL_DRAW_GIVES_LIGHT;
                    out.flags = flags;
                }
            }
        }
        // Compact vivid additive glows drawn with scene fog disabled (static teleporter pads and emitters, warp rings,
        // laser beams) or with hardware lighting left enabled (floating beacons, lit additive panels).
        if ((cls == SL_DRAW_CLASS_EFFECT || cls == SL_DRAW_CLASS_WORLD || cls == SL_DRAW_CLASS_CHARACTER) && additive &&
            !sky_shell && material && material->has_combiner && d.texture_count > 0 && world_meter_ > 0.0f &&
            shape.ok && !(flags & SL_DRAW_GIVES_LIGHT) && !rule_no_light &&
            (cls != SL_DRAW_CLASS_WORLD ||
             shape.largest * (xf ? largest_scale(xf->world) : 1.0f) <= 22.0f * world_meter_)) {
            const uint32_t c_glow = shown(true, shape_ras);
            if (c_glow != 0) {
                const uint32_t r8 = c_glow >> 16 & 255u, g8 = c_glow >> 8 & 255u, b8 = c_glow & 255u;
                const uint32_t hi = std::max({r8, g8, b8});
                const uint32_t lo = std::min({r8, g8, b8});
                if (hi >= 150u && (hi - lo) * 2u >= hi) {
                    flags |= SL_DRAW_GIVES_LIGHT;
                    out.flags = flags;
                }
            }
        }
        // Opaque unlit compact map light fixtures (yellow walkway floor lamps, cyan teleporter ceiling emitters and
        // console strips, neon rail beams, glowing wall switches): require a bright, vividly saturated luminance-core
        // glow while filtering out large painted architectural walls per-piece below so rooms never flood or blow out.
        bool opaque_fixture = false;
        if (cls == SL_DRAW_CLASS_WORLD && !blended && !(flags & SL_DRAW_LIT) && !sky_shell && material &&
            material->has_combiner && d.texture_count > 0 && world_meter_ > 0.0f && shape.ok &&
            !(flags & SL_DRAW_GIVES_LIGHT) && !rule_no_light) {
            const uint32_t c_mean = shown(false, shape_ras);
            const uint32_t c_glow = shown(true, shape_ras);
            if (c_mean != 0 && c_glow != 0) {
                const uint32_t mr = c_mean >> 16 & 255u, mg = c_mean >> 8 & 255u, mb = c_mean & 255u;
                const uint32_t m_hi = std::max({mr, mg, mb}), m_lo = std::min({mr, mg, mb});
                const uint32_t gr = c_glow >> 16 & 255u, gg = c_glow >> 8 & 255u, gb = c_glow & 255u;
                const uint32_t g_hi = std::max({gr, gg, gb}), g_lo = std::min({gr, gg, gb});
                if (m_hi >= 125u && g_hi >= 225u && (m_hi - m_lo) * 5u >= m_hi * 2u &&
                    (g_hi - g_lo) * 20u >= g_hi * 11u) {
                    opaque_fixture = true;
                    flags |= SL_DRAW_GIVES_LIGHT;
                    out.flags = flags;
                }
            }
        }
        // Subtractive, reverse-subtract, or darkening multiplicative blends (dark magic, void clouds, inverse bursts)
        // never emit bright dynamic point lights or receive additive HDR bloom.
        const bool darkening_blend = material && material->blend == SL_BLEND_CUSTOM &&
                                     (material->blend_equation.color_op == SL_BLEND_OP_SUBTRACT ||
                                      (material->blend_equation.color_src == SL_BLEND_FACTOR_ZERO &&
                                       (material->blend_equation.color_dst == SL_BLEND_FACTOR_INV_SRC_COLOR ||
                                        material->blend_equation.color_dst == SL_BLEND_FACTOR_SRC_COLOR ||
                                        material->blend_equation.color_dst == SL_BLEND_FACTOR_INV_SRC_ALPHA)));
        // Improved effects: compact untextured vivid colored energy trails/lines/fans (sword swing arcs, lightning
        // bolts, energy beams) and lit blended glowing weapons/blades (energy sabers, cores) also emit dynamic
        // light; room-spanning weather volumes (> 4.5m), vertical falling rain needles, and darkening/subtractive
        // blends stay unlit.
        const bool vertical_rain_streak = d.texture_count == 0 && shape.ok && shape.half[1] > 0.0f &&
                                          shape.half[1] >= 2.8f * std::max(shape.half[0], shape.half[2]);
        const bool weather_volume =
            vertical_rain_streak || (d.texture_count == 0 && world_meter_ > 0.0f && shape.ok &&
                                     shape.largest * (xf ? largest_scale(xf->world) : 1.0f) > 4.5f * world_meter_);
        const uint32_t eff_hint = d.flags & SL_DRAW_EFFECT_HINT_MASK;
        const bool hint_emissive = eff_hint == SL_DRAW_EFFECT_EMISSIVE;
        const bool hint_scattering = eff_hint == SL_DRAW_EFFECT_SCATTERING;
        if (hint_scattering && cls == SL_DRAW_CLASS_EFFECT && rule_index == UINT32_MAX) {
            flags &= ~SL_DRAW_GIVES_LIGHT;
            out.flags = flags;
        }
        if (improved_fx && (cls == SL_DRAW_CLASS_EFFECT || cls == SL_DRAW_CLASS_CHARACTER) && blended &&
            no_depth_write && !sky_shell && !weather_volume && !darkening_blend && !hint_scattering &&
            !(flags & SL_DRAW_GIVES_LIGHT) && !rule_no_light) {
            const uint32_t c_glow = shown(true, shape_ras);
            if (c_glow != 0) {
                const uint32_t r8 = c_glow >> 16 & 255u, g8 = c_glow >> 8 & 255u, b8 = c_glow & 255u;
                const uint32_t hi = std::max({r8, g8, b8});
                const uint32_t lo = std::min({r8, g8, b8});
                const uint32_t min_hi = (flags & SL_DRAW_LIT) != 0 ? 165u : 140u;
                if (hint_emissive || (hi >= min_hi && (hi - lo) * 2u >= hi)) {
                    flags |= SL_DRAW_GIVES_LIGHT;
                    out.flags = flags;
                }
            }
        }
        // Improved effects shader archetype classification (SL_LIGHTING_IMPROVED_EFFECTS): purely derived from
        // generic draw class, blend mode, texture binding, and emission so spells, fire, explosions, smoke, dark
        // magic, rain, weapon trails, energy shields, and glowing blades each receive art-faithful shading.
        if (improved_fx && copied == 0 && blended && no_depth_write && material &&
            !(material->flags & SL_MATERIAL_NO_COLOR_WRITE) && lights_view(view) &&
            (cls == SL_DRAW_CLASS_EFFECT ||
             (cls == SL_DRAW_CLASS_CHARACTER && (additive || (flags & SL_DRAW_GIVES_LIGHT) != 0)))) {
            const bool has_tex = d.texture_count > 0 && d.textures != nullptr && d.textures[0].texture.id != 0;
            if (!has_tex) {
                out.effect_fx = effect_fx_streak;
                if (weather_volume && rule_index == UINT32_MAX) {
                    flags &= ~SL_DRAW_GIVES_LIGHT;
                    out.flags = flags;
                }
            } else if (darkening_blend) {
                out.effect_fx = effect_fx_volumetric;
                if (rule_index == UINT32_MAX) {
                    flags &= ~SL_DRAW_GIVES_LIGHT;
                    out.flags = flags;
                }
            } else if (additive || (flags & SL_DRAW_GIVES_LIGHT) != 0)
                out.effect_fx = effect_fx_emissive;
            else
                out.effect_fx = effect_fx_volumetric;
            if (!(material->flags & SL_MATERIAL_NO_DEPTH_TEST) && !(flat && level))
                out.soft_particle = 1;
            if (shape.ok && shape.largest > 0.0f) {
                const float xf_scale = xf ? largest_scale(xf->world) : 1.0f;
                out.effect_radius = 0.5f * shape.largest * xf_scale;
            }
        }
        // Its light, at its box's center, its color the rule's or the one it shows.
        if (!lights || !(flags & SL_DRAW_GIVES_LIGHT) || cls == SL_DRAW_CLASS_HUD || darkening_blend)
            continue;
        // When only improved_effects is enabled without SL_LIGHTING_ADDED, emit lights solely from emissive effects
        // and glowing character effect elements (e.g. energy blades), excluding all world/map fixtures.
        if (!added_lights &&
            (opaque_fixture || cls == SL_DRAW_CLASS_WORLD || (cls != SL_DRAW_CLASS_EFFECT && out.effect_fx == 0)))
            continue;
        const ClassRule* rule = rule_index != UINT32_MAX ? &s.rules.rules[rule_index] : nullptr;
        const uint32_t rule_color = rule ? rule->light : 0;
        const uint32_t color = rule_color ? rule_color : shown(true, shape_ras);
        if (!shape.ok || color == 0) {
            ++unshaped_lights;
            continue;
        }
        // A light at each of its pieces: a pooled triangle mesh's range's, found once (find_glow_pieces), a frame
        // mesh's, found each frame, else the whole range's. A piece of its own colors lights with the color it shows.
        GlowPiece whole{};
        std::memcpy(whole.center, shape.center, sizeof whole.center);
        whole.largest = shape.largest;
        whole.half_diagonal =
            std::sqrt(shape.half[0] * shape.half[0] + shape.half[1] * shape.half[1] + shape.half[2] * shape.half[2]);
        const GlowPiece* pieces = &whole;
        uint32_t piece_count = 1;
        if (own && primitive == SL_PRIMITIVE_TRIANGLES) {
            find_glow_pieces(mesh_data(*own), d.range.first, d.range.count, frame_glow_samples, s.glow_corners,
                             s.glow_found, s.frame_pieces);
            if (!s.frame_pieces.empty()) {
                pieces = s.frame_pieces.data();
                piece_count = static_cast<uint32_t>(s.frame_pieces.size());
            }
        } else if (!own && mesh && !mesh->data.empty() && primitive == SL_PRIMITIVE_TRIANGLES) {
            uint32_t found = 0;
            const GlowPiece* cached =
                cached_pieces(mesh->glow_ranges, mesh->glow_pieces, d.range.first, d.range.count, found,
                              [&](Vector<GlowPiece>& into) {
                                  find_glow_pieces(mesh_data(*mesh), d.range.first, d.range.count, glow_samples,
                                                   s.glow_corners, s.glow_found, into);
                              });
            if (cached)
                pieces = cached, piece_count = found;
        }
        const float scale = xf ? largest_scale(xf->world) : 1.0f;
        const bool fixed = cls == SL_DRAW_CLASS_WORLD && (flags & SL_DRAW_STATIC) != 0;
        const float moving_mult = (improved_fx && !fixed) ? 1.05f : 1.0f;
        const float intensity =
            fixed ? (opaque_fixture ? 0.75f * fixed_intensity : fixed_intensity) : moving_intensity * moving_mult;
        const bool rule_reach = rule && rule->reach > 0.0f;
        const float meter_reach = world_meter_ * (fixed ? fixed_reach_meters : moving_reach_meters);
        // When improved_effects is active and an over-scene particle/spell draw (SL_VIEW_OVER_SCENE, e.g. projected
        // fireballs, explosions, tech sparks) emits light, map its position into the preceding primary 3D scene view
        // so those effects actively illuminate the 3D terrain, walls, characters, and enemies around them.
        uint32_t light_view = v;
        bool remap_over_to_scene = false;
        if (improved_fx && !fixed && (view.flags & SL_VIEW_OVER_SCENE) != 0) {
            for (uint32_t pv = v; pv-- > 0;) {
                const sl_view_desc& cand = f.views[pv];
                if (cand.target == SL_TARGET_MAIN &&
                    !(cand.flags & (SL_VIEW_2D | SL_VIEW_OVER_SCENE | SL_VIEW_SHADOW_MAP)) &&
                    !orthographic(cand.camera.projection)) {
                    light_view = pv;
                    remap_over_to_scene = std::memcmp(&view.camera.view, &cand.camera.view, sizeof(sl_mat34)) != 0;
                    break;
                }
            }
        }
        for (uint32_t p = 0; p < piece_count; ++p) {
            const float side = std::max(pieces[p].largest * scale, shape.quad);
            const float piece_area = pieces == &whole ? side * side : pieces[p].area * scale * scale;
            // Skip oversized painted architectural wall/floor slabs and long counters from the opaque-fixture
            // heuristic; keep compact ceiling emitters, walkway floor lamps, and narrow neon bars.
            if (opaque_fixture && world_meter_ > 0.0f &&
                (side > 4.5f * world_meter_ || piece_area > 10.0f * world_meter_ * world_meter_))
                continue;
            float reach = rule_reach           ? rule->reach
                          : meter_reach > 0.0f ? meter_reach
                                               : (fixed ? fixture_reach_sides : light_reach_sides) * side;
            const bool own_color = !rule_color && pieces[p].colored && piece_count > 1;
            const uint32_t piece_color = own_color ? shown(true, pieces[p].color) : color;
            if (!(reach > 0.0f) || !std::isfinite(reach) || piece_color == 0) {
                ++unshaped_lights;
                continue;
            }
            // An effect's by how colored its glow shows (pale_chroma); with improved_effects on, bright textured
            // white-hot additive flashes (explosions, holy/lightning cores, muzzle flashes) still cast clean flash
            // light while untextured grey rain streaks and pale smoke remain unlit.
            float colored = 1.0f;
            if (cls == SL_DRAW_CLASS_EFFECT && !rule_color) {
                const uint32_t red = piece_color >> 16 & 255u, green = piece_color >> 8 & 255u,
                               blue = piece_color & 255u;
                const uint32_t most = std::max({red, green, blue});
                const float chroma =
                    most > 0 ? 1.0f - static_cast<float>(std::min({red, green, blue})) / static_cast<float>(most)
                             : 0.0f;
                const float t = std::clamp((chroma - pale_chroma) / (colored_chroma - pale_chroma), 0.0f, 1.0f);
                colored = t * t * (3.0f - 2.0f * t);
                if (improved_fx && additive && d.texture_count > 0 && most >= 232u) {
                    const float ft = std::clamp((static_cast<float>(most) - 224.0f) / 31.0f, 0.0f, 1.0f);
                    colored = std::max(colored, 0.50f * ft * ft * (3.0f - 2.0f * ft));
                }
                if (!(colored > 0.0f))
                    continue;
            }
            // Its light, linear, at its intensity; a moving one's tint taken as it is, with subtle core-scatter
            // moderation so saturated blades and spells integrate naturally with surrounding rock and metal.
            const uint32_t tinted = fixed || rule_color ? 0u : tint(own_color ? pieces[p].color : shape_ras);
            float light_color[3];
            float peak = 0.0f;
            for (int k = 0; k < 3; ++k) {
                const float shown01 = static_cast<float>(piece_color >> (16 - 8 * k) & 255u) / 255.0f;
                float linear = std::pow(shown01, 2.2f);
                if (tinted != 0) {
                    const float tint01 = static_cast<float>(tinted >> (16 - 8 * k) & 255u) / 255.0f;
                    linear = tint01 > 0.0f ? std::min(linear * tint01 / std::pow(tint01, 2.2f), 1.0f) : 0.0f;
                }
                light_color[k] = intensity * colored * linear;
                peak = std::max(peak, light_color[k]);
            }
            if (!fixed && improved_fx && peak > 0.0f) {
                const float luma = 0.2126f * light_color[0] + 0.7152f * light_color[1] + 0.0722f * light_color[2];
                for (int k = 0; k < 3; ++k)
                    light_color[k] = luma + (light_color[k] - luma) * 0.96f;
            }
            if (fixed && !rule_reach) {
                if (peak < fixed_least_peak)
                    continue;
                reach *= std::clamp(std::sqrt(peak / fixed_intensity), fixed_least_reach, 1.0f);
            } else if (!fixed && !rule_reach && meter_reach > 0.0f) {
                // Reject only massive screen/weather volumes (> 3.5x moving reach); scale compact moving emitters
                // (blades, sparks, small shots) down smoothly by physical size while wide spells/blasts reach 7-8.5m.
                if (side > 3.5f * reach)
                    continue;
                if (improved_fx && world_meter_ > 0.0f) {
                    const float meters = side / world_meter_;
                    const float size_t = std::clamp((meters - 0.4f) / 2.2f, 0.0f, 1.0f);
                    reach = world_meter_ * (3.8f + 2.4f * size_t);
                }
                if (side > 0.5f * reach)
                    reach = std::max(reach, 0.5f * side + 0.75f * meter_reach);
            }
            const float area = pieces == &whole ? side * side : pieces[p].area * scale * scale;
            const float cover = coverage_side * reach;
            const float area_cov = std::isfinite(area) ? std::min(area / (cover * cover), 1.0f) : 1.0f;
            // Scale compact light fixtures and moving glows gently by emitter size so small blades and spells still
            // cast vivid, unmistakable light pools in dark corridors without overpowering bright rooms.
            const float root_cov = std::sqrt(area_cov);
            const float min_moving_cov = improved_fx ? 0.48f : 0.35f;
            const float coverage =
                !fixed ? std::clamp(root_cov, min_moving_cov, 1.0f) : std::clamp(root_cov, 0.28f, 1.0f);
            // For elongated single-piece glows (such as laser fence beams, neon light bars, and with improved_effects
            // glowing blades and weapon trails), place three lights along the long axis so both ends and the middle
            // illuminate nearby walls, pillars, and ground evenly.
            int long_axis = -1;
            const float elong_min =
                (improved_fx && !fixed && (cls == SL_DRAW_CLASS_EFFECT || cls == SL_DRAW_CLASS_CHARACTER)) ? 0.25f
                                                                                                           : 0.35f;
            if (piece_count == 1 && side > elong_min * reach && world_meter_ > 0.0f) {
                const float h[3] = {shape.half[0], shape.half[1], shape.half[2]};
                int a0 = 0, a1 = 1, a2 = 2;
                if (h[a0] < h[a1])
                    std::swap(a0, a1);
                if (h[a0] < h[a2])
                    std::swap(a0, a2);
                if (h[a1] < h[a2])
                    std::swap(a1, a2);
                if (h[a0] > 0.0f && h[a0] >= 2.2f * std::max(h[a1], 1e-4f))
                    long_axis = a0;
            }
            const uint32_t taps = long_axis >= 0 ? 3u : 1u;
            const float tap_scale = taps > 1u ? (fixed ? 0.68f : 0.42f) : 1.0f;
            float tap_size =
                std::max(pieces[p].half_diagonal * scale / static_cast<float>(taps), shape.quad_half_diagonal);
            // Bound an emitter's ray-stop radius so wide strips, counters, or signs never skip solid intervening walls
            // when tracing local-light shadow rays.
            if (world_meter_ > 0.0f)
                tap_size = std::min(tap_size, 0.45f * world_meter_);
            for (uint32_t tap = 0; tap < taps; ++tap) {
                float at[3] = {pieces[p].center[0], pieces[p].center[1], pieces[p].center[2]};
                if (long_axis >= 0) {
                    const float frac = tap == 0 ? -0.36f : tap == 1 ? 0.0f : 0.36f;
                    at[long_axis] += frac * 2.0f * shape.half[long_axis];
                }
                // Lift flat horizontal opaque fixtures slightly above their top face so they illuminate above the
                // surface and are properly occluded by solid counter walls/floors beneath them.
                if (opaque_fixture && flat && level && world_meter_ > 0.0f && scale > 1e-4f)
                    at[shape.axis] += (0.20f * world_meter_) / scale;
                uint32_t light_xf = xf ? d.xforms[0].id - 1 : UINT32_MAX;
                if (remap_over_to_scene) {
                    float in_over[3] = {at[0], at[1], at[2]};
                    if (xf) {
                        const auto& wm = xf->world.m;
                        for (int k = 0; k < 3; ++k)
                            in_over[k] = wm[k][0] * at[0] + wm[k][1] * at[1] + wm[k][2] * at[2] + wm[k][3];
                    }
                    const auto& vm = view.camera.view.m;
                    float eye_p[3];
                    for (int k = 0; k < 3; ++k)
                        eye_p[k] = vm[k][0] * in_over[0] + vm[k][1] * in_over[1] + vm[k][2] * in_over[2] + vm[k][3];
                    if (!eye_to_world(f.views[light_view].camera.view, eye_p, at))
                        continue;
                    light_xf = UINT32_MAX;
                }
                FrameLight light{i,
                                 light_xf,
                                 {at[0], at[1], at[2]},
                                 reach,
                                 {light_color[0] * tap_scale, light_color[1] * tap_scale, light_color[2] * tap_scale},
                                 coverage,
                                 fixed ? LightKind::fixed : LightKind::moving,
                                 light_view};
                // A glow is an area light, the sphere around its piece: half its box's diagonal, or its quad's.
                light.size = tap_size;
                if (!f.given_lights.push_back(light))
                    ++unshaped_lights;
            }
            // Stage 3C: Emit reflection-only crossed-quad proxy for dynamic emissive effect pieces (all frame-mesh
            // particle/spell draws, plus flat retained billboards and glowing translucent weapons/blades).
            if (improved_fx && reflections && !fixed && !opaque_fixture && !darkening_blend && !hint_scattering &&
                (additive || hint_emissive || (flags & SL_DRAW_GIVES_LIGHT) != 0) &&
                (cls == SL_DRAW_CLASS_EFFECT || cls == SL_DRAW_CLASS_CHARACTER) && !weather_volume) {
                const float hx0 = shape.half[0] * scale, hy0 = shape.half[1] * scale, hz0 = shape.half[2] * scale;
                const float max_s = std::max({hx0, hy0, hz0});
                const float min_s = std::min({hx0, hy0, hz0});
                const bool flat_retained = !own && max_s > 0.0f && min_s < 0.08f * max_s;
                if (own || flat_retained) {
                    float wc[3] = {pieces[p].center[0], pieces[p].center[1], pieces[p].center[2]};
                    if (xf) {
                        const auto& wm = xf->world.m;
                        float tmp[3];
                        for (int k = 0; k < 3; ++k)
                            tmp[k] = wm[k][0] * wc[0] + wm[k][1] * wc[1] + wm[k][2] * wc[2] + wm[k][3];
                        std::memcpy(wc, tmp, sizeof wc);
                    }
                    bool ok_pos = std::isfinite(wc[0]) && std::isfinite(wc[1]) && std::isfinite(wc[2]);
                    if (ok_pos && remap_over_to_scene) {
                        const auto& vm = view.camera.view.m;
                        float eye_p[3];
                        for (int k = 0; k < 3; ++k)
                            eye_p[k] = vm[k][0] * wc[0] + vm[k][1] * wc[1] + vm[k][2] * wc[2] + vm[k][3];
                        ok_pos = eye_to_world(f.views[light_view].camera.view, eye_p, wc);
                    }
                    if (ok_pos) {
                        const float max_cap = world_meter_ > 0.0f ? 2.2f * world_meter_ : 50.0f;
                        const float min_floor = world_meter_ > 0.0f ? 0.12f * world_meter_ : 0.08f;
                        float ph[3];
                        if (pieces == &whole) {
                            ph[0] = hx0;
                            ph[1] = hy0;
                            ph[2] = hz0;
                        } else {
                            const float r_piece = 0.5f * std::max(pieces[p].largest * scale, shape.quad);
                            ph[0] = ph[1] = ph[2] = r_piece;
                        }
                        const float pmax = std::min(std::max({ph[0], ph[1], ph[2], min_floor}), max_cap);
                        const float pmin = std::max(0.45f * pmax, min_floor);
                        for (int k = 0; k < 3; ++k)
                            ph[k] = std::clamp(ph[k], pmin, max_cap);
                        const float refl_scale = std::sqrt(std::clamp(colored, 0.0f, 1.0f));
                        const uint32_t r8 = static_cast<uint32_t>(std::clamp(
                            std::lround(static_cast<float>((piece_color >> 16) & 255u) * refl_scale), 0l, 255l));
                        const uint32_t g8 = static_cast<uint32_t>(std::clamp(
                            std::lround(static_cast<float>((piece_color >> 8) & 255u) * refl_scale), 0l, 255l));
                        const uint32_t b8 = static_cast<uint32_t>(
                            std::clamp(std::lround(static_cast<float>(piece_color & 255u) * refl_scale), 0l, 255l));
                        const uint32_t rgba_lo = r8 | (g8 << 8) | (b8 << 16) | (255u << 24);
                        const uint32_t tint_src = tinted != 0 ? tinted : 0xFFFFFFu;
                        const uint32_t tr8 = static_cast<uint32_t>(std::clamp(
                            std::lround(static_cast<float>((tint_src >> 16) & 255u) * refl_scale), 0l, 255l));
                        const uint32_t tg8 = static_cast<uint32_t>(
                            std::clamp(std::lround(static_cast<float>((tint_src >> 8) & 255u) * refl_scale), 0l, 255l));
                        const uint32_t tb8 = static_cast<uint32_t>(
                            std::clamp(std::lround(static_cast<float>(tint_src & 255u) * refl_scale), 0l, 255l));
                        const uint32_t tint_lo = tr8 | (tg8 << 8) | (tb8 << 16) | (255u << 24);
                        const bool is_src_one = material->blend == SL_BLEND_CUSTOM &&
                                                material->blend_equation.color_src == SL_BLEND_FACTOR_ONE;
                        const bool has_t =
                            d.texture_count > 0 && d.textures != nullptr && d.textures[0].texture.id != 0;
                        const Vec3 ep =
                            transform_point(Mat34(f.views[light_view].camera.view), Vec3{wc[0], wc[1], wc[2]});
                        const float d2 = ep.x * ep.x + ep.y * ep.y + ep.z * ep.z;
                        const float sc_r = pmax * peak / (1.0f + d2 / std::max(reach * reach, 1.0f));
                        (void)f.effect_reflectors.push_back(
                            FrameEffectReflector{i,
                                                 light_view,
                                                 {wc[0], wc[1], wc[2]},
                                                 {ph[0], ph[1], ph[2]},
                                                 rgba_lo,
                                                 tint_lo,
                                                 static_cast<uint8_t>(is_src_one ? 1u : 0u),
                                                 static_cast<uint8_t>(has_t ? 1u : 0u),
                                                 std::isfinite(sc_r) ? sc_r : 0.0f});
                    }
                }
            }
        }
    }
    unshaped_.fetch_add(s.unshaped, std::memory_order_relaxed);
    // The layers: a flat cut-out of the world laid on a flat solid part of it, a floor's or a wall's paint over it,
    // under the same transform, along the same thin axis, its level within layer_meters of the other's and its box's
    // center within the other's box across that axis. Its own pieces would shadow the surface it lies on, which shows
    // through its holes, by their marks; that surface stops what would pass the layer, so the layer stops nothing.
    if (!s.flats.empty()) {
        std::sort(s.flats.begin(), s.flats.end(),
                  [](const FlatOccluder& a, const FlatOccluder& b) { return flat_order(a, b) < 0; });
        for (size_t lo = 0, hi = 0; lo < s.flats.size(); lo = hi) {
            hi = lo + 1;
            while (hi < s.flats.size() && flat_order(s.flats[hi], s.flats[lo]) == 0)
                ++hi;
            const float scale = s.flats[lo].world ? largest_scale(*s.flats[lo].world) : 1.0f;
            for (size_t k = lo; k < hi; ++k) {
                const FlatOccluder& layer = s.flats[k];
                const float layer_area = layer.half[0] * layer.half[1];
                for (size_t j = lo; j < hi; ++j) {
                    if (j == k)
                        continue;
                    const FlatOccluder& under = s.flats[j];
                    if (under.cutout)
                        continue;
                    // For a non-cutout flat overlay (floor trim, recessed grate border, panel plate laid flush on a
                    // larger slab), require it to be strictly smaller and contained inside the backing slab so the
                    // backing slab stays the sole occluder and coplanar overlays never self-block shadows.
                    if (!layer.cutout) {
                        const float under_area = under.half[0] * under.half[1];
                        if (!(layer_area < 0.98f * under_area) || layer.half[0] > under.half[0] ||
                            layer.half[1] > under.half[1])
                            continue;
                    }
                    // Within the gap in the world's units, or a share of the surface's size without them.
                    const float largest = 2.0f * std::max(under.half[0], under.half[1]);
                    const float gap = world_meter_ > 0.0f && scale > 0.0f ? layer_meters * world_meter_ / scale
                                                                          : layer_share * largest;
                    if (std::fabs(layer.level - under.level) <= gap &&
                        std::fabs(layer.center[0] - under.center[0]) <= under.half[0] &&
                        std::fabs(layer.center[1] - under.center[1]) <= under.half[1]) {
                        f.classes[layer.draw].layer = 1;
                        break;
                    }
                }
            }
        }
    }
    // The casting characters, an owner's draws together, by the sphere around their box.
    if (shadows && !s.caster_boxes.empty()) {
        std::sort(s.caster_boxes.begin(), s.caster_boxes.end(), [](const CasterBox& a, const CasterBox& b) {
            return a.owner != b.owner ? a.owner < b.owner : a.draw < b.draw;
        });
        for (size_t b = 0; b < s.caster_boxes.size() && f.shadow_casters.size() < max_shadow_casters;) {
            CasterBox box = s.caster_boxes[b];
            size_t e = b + 1;
            for (; box.owner != 0 && e < s.caster_boxes.size() && s.caster_boxes[e].owner == box.owner; ++e)
                for (int k = 0; k < 3; ++k) {
                    box.low[k] = std::min(box.low[k], s.caster_boxes[e].low[k]);
                    box.high[k] = std::max(box.high[k], s.caster_boxes[e].high[k]);
                }
            b = e;
            float side2 = 0.0f;
            for (int k = 0; k < 3; ++k)
                side2 += (box.high[k] - box.low[k]) * (box.high[k] - box.low[k]);
            (void)f.shadow_casters.push_back(
                FrameCaster{{0.5f * (box.low[0] + box.high[0]), 0.5f * (box.low[1] + box.high[1]),
                             0.5f * (box.low[2] + box.high[2])},
                            0.5f * std::sqrt(side2),
                            box.owner});
        }
    }
    // Optional opt-in promotion (sl_render_desc.companion_shadow_reach > 0): promote compact non-static opaque world
    // draws hovering near a casting character (such as unskinned floating companions or held accessories) to
    // SL_DRAW_CLASS_CHARACTER so shadow maps and ray shadows cast their shadow consistently.
    if (shadows && companion_shadow_reach_ > 0.0f && !f.shadow_casters.empty() && !s.companion_candidates.empty()) {
        const size_t base_casters = f.shadow_casters.size();
        for (const CompanionCandidate& cc : s.companion_candidates) {
            bool attached = false;
            for (size_t c = 0; c < base_casters; ++c) {
                const FrameCaster& caster = f.shadow_casters[c];
                if (world_meter_ <= 0.0f && cc.half > 0.6f * caster.radius)
                    continue;
                const float reach =
                    caster.radius + companion_shadow_reach_ * (world_meter_ > 0.0f ? world_meter_ : caster.radius);
                const float dx = cc.at[0] - caster.center[0];
                const float dy = cc.at[1] - caster.center[1];
                const float dz = cc.at[2] - caster.center[2];
                if (dx * dx + dy * dy + dz * dz <= reach * reach) {
                    attached = true;
                    break;
                }
            }
            if (!attached)
                continue;
            DrawClass& out = f.classes[cc.draw];
            out.cls = SL_DRAW_CLASS_CHARACTER;
            out.flags |= SL_DRAW_CASTS_SHADOWS;
            out.occludes = 1;
            if (g_hidden.load(std::memory_order_relaxed) >> SL_DRAW_CLASS_CHARACTER & 1u)
                f.draw_ok[cc.draw] = 0;
        }
    }
    // The dark ground effects whose owner draws a character are its blob shadows, hidden: the innermost owner each was
    // recorded in, the first run that holds it of those ending past it (OwnerSpan, kept in the order they end, an
    // inner one before the one around it), and a character's draw in any run of that owner's, as a game that draws an
    // object's model later than its shadow, apart, keeps it.
    if (!s.ground_shades.empty() && f.owner_span_count != 0) {
        const OwnerSpan* const spans = f.owner_spans.data();
        const OwnerSpan* const spans_end = spans + f.owner_span_count;
        for (const uint32_t i : s.ground_shades) {
            const OwnerSpan* at = std::upper_bound(
                spans, spans_end, i, [](uint32_t draw, const OwnerSpan& span) { return draw < span.end; });
            while (at != spans_end && at->first > i)
                ++at;
            if (at == spans_end || at->owner == 0)
                continue;
            bool character = false;
            for (const OwnerSpan* span = spans; span != spans_end && !character; ++span)
                for (uint32_t j = span->first; span->owner == at->owner && j < span->end && !character; ++j)
                    character = f.classes[j].cls == SL_DRAW_CLASS_CHARACTER;
            if (!character)
                continue;
            DrawClass& out = f.classes[i];
            out.cls = SL_DRAW_CLASS_BLOB_SHADOW;
            out.reason = static_cast<uint8_t>(ClassReason::owned_ground);
            out.flags &= ~uint32_t{SL_DRAW_RECEIVES_SHADOWS};
            f.draw_ok[i] = 0;
            ++blobs_hidden;
        }
    }
    if (blobs_hidden)
        blobs_hidden_.fetch_add(blobs_hidden, std::memory_order_relaxed);

    if (lights) {
        // Host scene lights (sl_frame_scene_light) and console positional lights belong strictly to SL_LIGHTING_ADDED.
        uint64_t tagged[max_light_owners];
        uint32_t untagged_lights = 0;
        if (added_lights) {
            for (uint32_t n = 0; n < f.scene_light_count; ++n) {
                const SceneLight& l = f.scene_lights[n];
                uint32_t owner = 0;
                if (l.flags & SL_SCENE_LIGHT_OWNER_ONLY) {
                    owner =
                        static_cast<uint32_t>(std::find(tagged, tagged + f.light_owner_count, l.owner) - tagged) + 1;
                    if (owner > f.light_owner_count && f.light_owner_count == max_light_owners) {
                        ++untagged_lights;
                        continue;
                    }
                    if (owner > f.light_owner_count)
                        tagged[f.light_owner_count++] = l.owner;
                }
                FrameLight light{UINT32_MAX,
                                 l.xform,
                                 {l.position[0], l.position[1], l.position[2]},
                                 l.radius,
                                 {l.color[0], l.color[1], l.color[2]},
                                 1.0f,
                                 (l.flags & SL_SCENE_LIGHT_FIXED) ? LightKind::fixed : LightKind::moving,
                                 l.view};
                light.owner = owner;
                if (!f.given_lights.push_back(light))
                    ++unshaped_lights;
            }
            // The console's positional lights the drawn draws bind, a light whose distance attenuation falls (k1 or k2
            // above 0) and that is no spot (a0 = 1, a1 = a2 = 0), at its color, once each, in the view of the first
            // draw that binds it: it reaches where its attenuation, k0 + k1 d + k2 d^2, is 32, a 32nd of its light.
            if (f.light_count && s.console_taken.resize(f.light_count)) {
                std::fill(s.console_taken.begin(), s.console_taken.end(), uint8_t{0});
                for (uint32_t i = 0; i < f.draw_count; ++i) {
                    const sl_resolved_draw& rd = f.draws[i];
                    if (!f.draw_ok[i] || rd.view.id < 1 || rd.view.id > f.view_count || !rd.desc.lights)
                        continue;
                    for (uint32_t n = 0; n < rd.desc.light_count; ++n) {
                        const uint32_t id = rd.desc.lights[n].id;
                        if (id < 1 || id > f.light_count || s.console_taken[id - 1])
                            continue;
                        s.console_taken[id - 1] = 1;
                        const sl_light_desc& l = f.lights[id - 1];
                        const float* k = l.distance_attenuation;
                        const float* a = l.angle_attenuation;
                        if (!(k[1] > 0.0f || k[2] > 0.0f) || a[0] != 1.0f || a[1] != 0.0f || a[2] != 0.0f ||
                            !(k[0] < 32.0f) || k[1] < 0.0f || k[2] < 0.0f)
                            continue;
                        const float reach =
                            k[2] > 0.0f ? (std::sqrt(k[1] * k[1] + 4.0f * k[2] * (32.0f - k[0])) - k[1]) / (2.0f * k[2])
                                        : (32.0f - k[0]) / k[1];
                        if (!(reach > 0.0f) || !std::isfinite(reach) || (l.color[0] | l.color[1] | l.color[2]) == 0)
                            continue;
                        FrameLight light{i,
                                         l.xform.id ? l.xform.id - 1 : UINT32_MAX,
                                         {0.0f, 0.0f, 0.0f},
                                         reach,
                                         {},
                                         1.0f,
                                         LightKind::console,
                                         rd.view.id - 1};
                        for (int c = 0; c < 3; ++c)
                            light.color[c] = std::pow(static_cast<float>(l.color[c]) / 255.0f, 2.2f);
                        if (!f.given_lights.push_back(light))
                            ++unshaped_lights;
                    }
                }
            }
        }
        // The lights brightest at the camera, each its brightest part times its coverage over 1 + (d/r)^2 by its
        // distance from its own view's camera, then by draw: a view's camera sees its world, and an effect a game draws
        // in eye space, by a camera that does not move, is as near as it is to the eye.
        const auto score = [&](const FrameLight& l) {
            Vec3 at{l.center[0], l.center[1], l.center[2]};
            if (l.xform != UINT32_MAX)
                at = transform_point(Mat34(f.xforms[l.xform].world), at);
            if (l.view < f.view_count)
                at = transform_point(Mat34(f.views[l.view].camera.view), at);
            const float d2 = at.x * at.x + at.y * at.y + at.z * at.z;
            const float bright = std::max({l.color[0], l.color[1], l.color[2]}) * l.coverage;
            const float s2 = bright / (1.0f + d2 / (l.reach * l.reach));
            return std::isnan(s2) ? 0.0f : s2;
        };
        if (improved_fx)
            smooth_effect_clusters(f, s.kept_effect_lights, s.kept_effect_matched, s.effect_cluster_in,
                                   s.effect_cluster_out, s.effect_fresh, world_meter_, added_lights, unshaped_lights);
        if (added_lights)
            fade_lights(f, s.kept_lights, s.kept_matched, s.view_fresh, unshaped_lights);
        // Deduplicate world-space lights observed across disjoint split-screen views before truncating to
        // max_given_lights so duplicate views of one room do not starve another player's room or multiply brightness.
        if (f.given_lights.size() > 1 && f.view_count > 1) {
            bool has_split_views = false;
            uint32_t first_world = UINT32_MAX;
            for (uint32_t v = 0; v < f.view_count; ++v) {
                if (!lights_view(f.views[v]) || (f.views[v].flags & SL_VIEW_OVER_SCENE))
                    continue;
                if (first_world == UINT32_MAX) {
                    first_world = v;
                } else if (!view_bounds_overlap(f.views[first_world], f.views[v])) {
                    has_split_views = true;
                    break;
                }
            }
            if (has_split_views) {
                Vector<Vec3> world_pos;
                if (world_pos.resize(f.given_lights.size())) {
                    size_t kept = 0;
                    for (size_t i = 0; i < f.given_lights.size(); ++i) {
                        const FrameLight& l = f.given_lights[i];
                        Vec3 wp{l.center[0], l.center[1], l.center[2]};
                        if (l.xform != UINT32_MAX && l.xform < f.xform_count)
                            wp = transform_point(Mat34(f.xforms[l.xform].world), wp);
                        bool merged = false;
                        if (l.view < f.view_count && lights_view(f.views[l.view])) {
                            for (size_t j = 0; j < kept; ++j) {
                                FrameLight& k = f.given_lights[j];
                                if (k.view == l.view || k.view >= f.view_count || !lights_view(f.views[k.view]))
                                    continue;
                                if (k.kind != l.kind || k.owner != l.owner ||
                                    view_bounds_overlap(f.views[k.view], f.views[l.view]))
                                    continue;
                                const float dx = wp.x - world_pos[j].x;
                                const float dy = wp.y - world_pos[j].y;
                                const float dz = wp.z - world_pos[j].z;
                                const float tol = 0.25f * std::min(l.reach, k.reach);
                                if (dx * dx + dy * dy + dz * dz > tol * tol)
                                    continue;
                                const float k2 =
                                    k.color[0] * k.color[0] + k.color[1] * k.color[1] + k.color[2] * k.color[2];
                                const float l2 =
                                    l.color[0] * l.color[0] + l.color[1] * l.color[1] + l.color[2] * l.color[2];
                                if (k2 > 0.0f && l2 > 0.0f) {
                                    const float dot =
                                        k.color[0] * l.color[0] + k.color[1] * l.color[1] + k.color[2] * l.color[2];
                                    if (dot * dot < 0.64f * k2 * l2)
                                        continue;
                                }
                                k.reach = std::max(k.reach, l.reach);
                                k.coverage = std::max(k.coverage, l.coverage);
                                k.fade = std::max(k.fade, l.fade);
                                k.size = std::max(k.size, l.size);
                                for (int c = 0; c < 3; ++c)
                                    k.color[c] = std::max(k.color[c], l.color[c]);
                                merged = true;
                                break;
                            }
                        }
                        if (!merged) {
                            world_pos[kept] = wp;
                            f.given_lights[kept++] = l;
                        }
                    }
                    (void)f.given_lights.resize(kept);
                }
            }
        }
        for (FrameLight& l : f.given_lights)
            l.score = score(l) * l.fade;
        std::sort(f.given_lights.begin(), f.given_lights.end(), [&](const FrameLight& a, const FrameLight& b) {
            return a.score != b.score ? a.score > b.score : a.draw < b.draw;
        });
        const size_t count = f.given_lights.size();
        if (count > max_given_lights)
            (void)f.given_lights.resize(max_given_lights); // shrinks, which cannot fail
        if (added_lights) {
            keep_lights(f, s.kept_lights);
        } else {
            for (FrameLight& l : f.given_lights)
                if (l.fade < 1.0f)
                    for (float& c : l.color)
                        c *= l.fade;
        }
        // Each draw's tag: the innermost tagged owner's it was recorded in. An inner owner's run of draws is kept
        // before the one around it (OwnerSpan), so the runs taken from the last are outer ones first.
        if (f.light_owner_count != 0 && f.draw_light_owners.resize(f.draw_count)) {
            std::fill(f.draw_light_owners.begin(), f.draw_light_owners.end(), uint8_t{0});
            for (uint32_t k = f.owner_span_count; k-- > 0;) {
                const OwnerSpan& span = f.owner_spans[k];
                const uint64_t* t = std::find(tagged, tagged + f.light_owner_count, span.owner);
                if (t != tagged + f.light_owner_count)
                    std::fill(f.draw_light_owners.begin() + span.first, f.draw_light_owners.begin() + span.end,
                              static_cast<uint8_t>(t - tagged + 1));
            }
        } else {
            // None, or no memory for the tags: an owner's lights light nothing (LightsWriter::write).
            f.draw_light_owners.clear();
            f.light_owner_count = 0;
        }
        lights_added_.fetch_add(f.given_lights.size(), std::memory_order_relaxed);
        lights_dropped_.fetch_add(count - f.given_lights.size() + untagged_lights, std::memory_order_relaxed);
        lights_unshaped_.fetch_add(unshaped_lights, std::memory_order_relaxed);
    }
    if (f.effect_reflectors.size() > max_effect_reflectors) {
        std::sort(f.effect_reflectors.begin(), f.effect_reflectors.end(),
                  [](const FrameEffectReflector& a, const FrameEffectReflector& b) {
                      return a.score != b.score ? a.score > b.score : a.draw < b.draw;
                  });
        (void)f.effect_reflectors.resize(max_effect_reflectors);
    }

    std::swap(s.mesh_places_prev, s.mesh_places_curr);
    s.mesh_places_prev_frame = frame;

    if (frame % sweep_every == 0) {
        sweep(s.motions, s.keys, frame);
        sweep(s.texture_motions, s.keys, frame);
        sweep(s.texture_cycles, s.keys, frame);
        sweep(s.view_motions, s.keys, frame);
    }
}

void Classes::publish(const Frame& f, const Resources& r) {
    State& s = *state_;
    std::unique_lock lock(g_snapshot_mutex, std::defer_lock);
    if (g_wanted.load(std::memory_order_relaxed) & classes_want_goldens)
        lock.lock();
    else if (!lock.try_lock())
        return; // the page is reading the last one
    ClassesSnapshot& out = g_snapshot;
    const uint32_t rows = std::min<uint32_t>(f.draw_count, static_cast<uint32_t>(out.rows.size()));
    std::memset(out.counts, 0, sizeof out.counts);
    s.unnamed.clear();
    for (uint32_t i = 0; i < f.draw_count; ++i) {
        const DrawClass& c = f.classes[i];
        ++out.counts[c.cls < class_count ? c.cls : 0];
        const sl_draw_desc& d = f.draws[i].desc;
        const Texture* texture =
            d.texture_count && d.textures ? r.texture(d.textures[0].texture.id, f.serial) : nullptr;
        if (texture && texture->class_name == 0 && !s.unnamed.push_back(d.textures[0].texture.id))
            s.unnamed.clear();
        if (i >= rows)
            continue;
        ClassesRow& row = out.rows[i];
        row.draw = i;
        row.view = f.draws[i].view.id;
        row.cls = c.cls;
        row.reason = c.reason;
        row.flags = c.flags;
        row.unseen = f.unseen[i];
        copy_text(row.name, texture ? texture_name(*texture) : std::string_view());
        row.rule[0] = '\0';
        if (c.rule && c.rule <= s.rules.rules.size()) {
            const ClassRule& rule = s.rules.rules[c.rule - 1];
            std::snprintf(row.rule, sizeof row.rule, "%s:%u", s.rules.file(rule.file).data(), rule.line);
        }
    }
    std::sort(s.unnamed.begin(), s.unnamed.end());
    out.unnamed = static_cast<uint32_t>(std::unique(s.unnamed.begin(), s.unnamed.end()) - s.unnamed.begin());
    out.row_count = rows;
    out.unshaped = s.unshaped;
    out.rules = rules_.load(std::memory_order_relaxed);
    out.bad_lines = bad_lines_.load(std::memory_order_relaxed);
    {
        std::lock_guard load_lock(mutex_);
        out.loading = loading_;
    }
    out.serial = f.serial;
    g_snapshot_valid = true;
}

} // namespace sonar::render
