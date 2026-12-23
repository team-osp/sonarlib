// SPDX-License-Identifier: GPL-3.0-or-later
// Dynamic shadows on the CPU (render/shadows.hpp): the key light's choice, and the cascades' splits, sizes and
// snapping, with the matrices the GPU sink pushes from them.
#include "render/shadows.hpp"

#include <sonar/render.h>

#include "sl_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>

namespace {

using sonar::render::Cascade;
using sonar::render::CascadeFit;
using sonar::render::FirstSplit;
using sonar::render::FrameCaster;
using sonar::render::KeyCandidate;
using sonar::render::KeyLight;
using sonar::render::KeyReach;
using sonar::render::ShadowShade;

ShadowShade prelit(float share) {
    ShadowShade s;
    s.prelit = share;
    return s;
}

// A perspective projection as sl_camera has it: looking down -z, y up, depth 0 at near and w at far.
sl_mat44 perspective(float fov_y, float aspect, float near, float far) {
    const float f = 1.0f / std::tan(fov_y * 0.5f);
    const float a = far / (near - far);
    sl_mat44 p{};
    p.m[0][0] = f / aspect;
    p.m[1][1] = f;
    p.m[2][2] = a;
    p.m[2][3] = a * near;
    p.m[3][2] = -1.0f;
    return p;
}

// The eye from the world of a camera at a place, turned by yaw about y and then pitched about x.
sl_mat34 camera(const double (&at)[3], double yaw, double pitch) {
    // The camera's axes in the world: right, up and back (it looks down its -z).
    const double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
    const double axes[3][3] = {{cy, 0.0, -sy}, {sy * sp, cp, cy * sp}, {sy * cp, -sp, cy * cp}};
    sl_mat34 v{};
    for (int r = 0; r < 3; ++r) {
        double t = 0.0;
        for (int c = 0; c < 3; ++c) {
            v.m[r][c] = static_cast<float>(axes[r][c]);
            t -= axes[r][c] * at[c];
        }
        v.m[r][3] = static_cast<float>(t);
    }
    return v;
}

sl_view_desc view_of(const sl_mat34& v, const sl_mat44& p) {
    sl_view_desc d{};
    d.target = SL_TARGET_MAIN;
    d.camera.view = v;
    d.camera.projection = p;
    return d;
}

KeyCandidate light(uint64_t identity, float x, float y, float z, float lum) {
    return {identity, {x, y, z}, {lum, lum, lum}};
}

double dot3(const double (&a)[3], const double (&b)[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// The point of a view at x and y from -1 to 1 and eye depth w, in the world.
void view_point(const sl_mat34& v, const sl_mat44& p, double x, double y, double w, double (&out)[3]) {
    // In eye space, for this projection: z = -w, x = x * w / p00, y = y * w / p11.
    const double e[3] = {x * w / p.m[0][0], y * w / p.m[1][1], -w};
    // The world from the eye: the transpose of the rotation, less its translation.
    for (int c = 0; c < 3; ++c) {
        double s = 0.0;
        for (int r = 0; r < 3; ++r)
            s += v.m[r][c] * (e[r] - v.m[r][3]);
        out[c] = s;
    }
}

} // namespace

TEST_CASE("the key light") {
    const sl_mat44 p = perspective(1.0f, 4.0f / 3.0f, 1.0f, 1000.0f);
    const double at[3] = {10.0, 2.0, -5.0};
    KeyReach reach{};
    REQUIRE(sonar::render::key_reach(view_of(camera(at, 0.3, -0.2), p), reach));
    CHECK_NEAR(reach.camera[0], 10.0, 1e-4);
    CHECK_NEAR(reach.camera[1], 2.0, 1e-4);
    CHECK_NEAR(reach.camera[2], -5.0, 1e-4);
    CHECK_NEAR(reach.far, 1000.0, 1e-2);
    CHECK_NEAR(reach.reach, 100000.0, 1.0);

    // A far light over a near one, however bright the near one is.
    {
        KeyLight key;
        const KeyCandidate lights[2] = {light(1, 10.0f, 500.0f, -5.0f, 255.0f), light(2, 10.0f, 2e6f, 0.0f, 10.0f)};
        CHECK_EQ(key.choose(lights, 2, reach), 1u);
    }
    // The brighter of two far lights; a black one is no candidate.
    {
        KeyLight key;
        const KeyCandidate lights[3] = {light(1, 0.0f, 2e6f, 0.0f, 100.0f), light(2, 2e6f, 2e6f, 0.0f, 200.0f),
                                        light(3, 0.0f, -2e6f, 0.0f, 0.0f)};
        CHECK_EQ(key.choose(lights, 3, reach), 1u);
        const KeyCandidate black[1] = {light(3, 0.0f, -2e6f, 0.0f, 0.0f)};
        CHECK_EQ(key.choose(black, 1, reach), UINT32_MAX);
    }
    // The key stays until another is 1.25 times brighter, by its identity wherever it stands among the lights.
    {
        KeyLight key;
        const KeyCandidate first[1] = {light(5, 0.0f, 2e6f, 0.0f, 100.0f)};
        CHECK_EQ(key.choose(first, 1, reach), 0u);
        const KeyCandidate within[2] = {light(6, 2e6f, 2e6f, 0.0f, 120.0f), light(5, 0.0f, 2e6f, 0.0f, 100.0f)};
        CHECK_EQ(key.choose(within, 2, reach), 1u);
        const KeyCandidate past[2] = {light(6, 2e6f, 2e6f, 0.0f, 130.0f), light(5, 0.0f, 2e6f, 0.0f, 100.0f)};
        CHECK_EQ(key.choose(past, 2, reach), 0u);
        // The new key stays in turn.
        const KeyCandidate back[2] = {light(6, 2e6f, 2e6f, 0.0f, 130.0f), light(5, 0.0f, 2e6f, 0.0f, 150.0f)};
        CHECK_EQ(key.choose(back, 2, reach), 0u);
        // A key no longer far gives way.
        const KeyCandidate near[2] = {light(6, 20.0f, 0.0f, 0.0f, 130.0f), light(5, 0.0f, 2e6f, 0.0f, 100.0f)};
        CHECK_EQ(key.choose(near, 2, reach), 1u);
    }
    // None where no light is far.
    {
        KeyLight key;
        const KeyCandidate lights[2] = {light(1, 0.0f, 900.0f, 0.0f, 255.0f), light(2, 0.0f, 99000.0f, 0.0f, 255.0f)};
        CHECK_EQ(key.choose(lights, 2, reach), UINT32_MAX);
        CHECK_EQ(key.choose(lights, 0, reach), UINT32_MAX);
        CHECK_EQ(key.level(), UINT32_MAX);
    }
    // A far light that rises less than 0.2 of its distance from the camera, about 12 degrees, is no candidate,
    // however bright: the brightest such is the level light, which the sky stands in for.
    {
        KeyLight key;
        // From the camera at y 2: one rises 0.199 of its distance, one 0.201, one sets.
        const double up = 0.199 / std::sqrt(1.0 - 0.199 * 0.199), over = 0.201 / std::sqrt(1.0 - 0.201 * 0.201);
        const KeyCandidate lights[3] = {light(1, 1e6f, static_cast<float>(2.0 + 1e6 * up), -5.0f, 255.0f),
                                        light(2, -1e6f, static_cast<float>(2.0 + 1e6 * over), -5.0f, 50.0f),
                                        light(3, 1e6f, -1e6f, 0.0f, 100.0f)};
        CHECK_EQ(key.choose(lights, 3, reach), 1u);
        CHECK_EQ(key.level(), 0u);
        CHECK_EQ(key.choose(lights, 1, reach), UINT32_MAX);
        CHECK_EQ(key.level(), 0u);
        const KeyCandidate below[2] = {light(3, 1e6f, -1e6f, 0.0f, 100.0f), light(4, 2e6f, 2.0f, 0.0f, 120.0f)};
        CHECK_EQ(key.choose(below, 2, reach), UINT32_MAX);
        CHECK_EQ(key.level(), 1u);
        // A near light is neither.
        const KeyCandidate near[1] = {light(5, 100.0f, 2.0f, 0.0f, 255.0f)};
        CHECK_EQ(key.choose(near, 1, reach), UINT32_MAX);
        CHECK_EQ(key.level(), UINT32_MAX);
        key.choose(below, 2, reach);
        key.reset();
        CHECK_EQ(key.level(), UINT32_MAX);
    }
    // The key given again: the same color and direction, whatever its identity; not another direction or color.
    {
        const KeyCandidate sun = light(1, 1e6f, 2e6f, 0.0f, 200.0f);
        CHECK(sonar::render::same_key(sun, sun, reach));
        CHECK(sonar::render::same_key(light(9, 1e6f, 2e6f, 1000.0f, 200.0f), sun, reach));
        CHECK(!sonar::render::same_key(light(9, 1e6f, 2e6f, 1e5f, 200.0f), sun, reach));
        CHECK(!sonar::render::same_key(light(9, 1e6f, 2e6f, 0.0f, 201.0f), sun, reach));
        CHECK(!sonar::render::same_key(light(9, 1e3f, 2e3f, 0.0f, 200.0f), sun, reach));
    }
    // A view that is not a perspective one has no reach.
    sl_mat44 ortho{};
    ortho.m[0][0] = ortho.m[1][1] = ortho.m[2][2] = ortho.m[3][3] = 1.0f;
    CHECK(!sonar::render::key_reach(view_of(camera(at, 0.0, 0.0), ortho), reach));
}

TEST_CASE("the cascades") {
    const float near = 1.0f, far = 1600.0f;
    const sl_mat44 p = perspective(0.9f, 16.0f / 9.0f, near, far);
    const double toward[3] = {0.0, std::sqrt(0.5), std::sqrt(0.5)}; // 45 degrees up, toward +z
    const double at[3] = {120.25, 30.0, -340.5};

    CHECK_EQ(sonar::render::shadow_cascades(0), 0u);
    CHECK_EQ(sonar::render::shadow_cascades(1), 2u);
    CHECK_EQ(sonar::render::shadow_cascades(2), 3u);
    CHECK_EQ(sonar::render::shadow_cascades(3), 4u);
    CHECK_EQ(sonar::render::shadow_cascades(4), 0u);
    CHECK_EQ(sonar::render::shadow_map_size(1), 1024u);
    CHECK_EQ(sonar::render::shadow_map_size(2), 2048u);
    CHECK_EQ(sonar::render::shadow_map_size(3), 4096u);

    // The splits at each level: the mean of the logarithmic and the uniform split, from near to far.
    for (uint32_t level = 1; level <= 3; ++level) {
        const uint32_t count = sonar::render::shadow_cascades(level), size = sonar::render::shadow_map_size(level);
        CascadeFit fit;
        REQUIRE(sonar::render::fit_cascades(camera(at, 0.4, -0.3), p, toward, count, size, true, 0.0, fit));
        REQUIRE_EQ(fit.count, count);
        CHECK_NEAR(fit.splits[0], near, 1e-3);
        CHECK_NEAR(fit.splits[count], far, 0.5);
        for (uint32_t i = 1; i < count; ++i) {
            const double f = static_cast<double>(i) / count;
            const double want = 0.5 * (near * std::pow(far / near, f) + near + (far - near) * f);
            CHECK_NEAR(fit.splits[i], want, want * 1e-3);
            CHECK(fit.splits[i] > fit.splits[i - 1]);
            // Each slice begins a tenth of the one before it early.
            CHECK_NEAR(fit.begins[i], fit.splits[i] - 0.1 * (fit.splits[i] - fit.splits[i - 1]), 1e-9);
        }
    }
    // Two cascades at low: 1 to 420.25 to 1600.
    {
        CascadeFit fit;
        REQUIRE(sonar::render::fit_cascades(camera(at, 0.0, 0.0), p, toward, 2, 1024, true, 0.0, fit));
        CHECK_NEAR(fit.splits[1], 0.5 * (40.0 + 1.0 + 1599.0 * 0.5), 0.05);
    }

    // Every corner of each slice lies in its cascade's square and depth, and the light's axes are unit ones at right
    // angles, forward away from the light, and a camera's: right across up is back, so a caster's winding stays.
    const sl_mat34 view = camera(at, 0.7, -0.25);
    CascadeFit fit;
    REQUIRE(sonar::render::fit_cascades(view, p, toward, 4, 4096, true, 0.0, fit));
    for (uint32_t i = 0; i < fit.count; ++i) {
        const Cascade& c = fit.cascades[i];
        CHECK_NEAR(dot3(c.axes[0], c.axes[0]), 1.0, 1e-12);
        CHECK_NEAR(dot3(c.axes[1], c.axes[1]), 1.0, 1e-12);
        CHECK_NEAR(dot3(c.axes[0], c.axes[1]), 0.0, 1e-12);
        CHECK_NEAR(dot3(c.axes[2], toward), -1.0, 1e-12);
        const double across[3] = {c.axes[0][1] * c.axes[1][2] - c.axes[0][2] * c.axes[1][1],
                                  c.axes[0][2] * c.axes[1][0] - c.axes[0][0] * c.axes[1][2],
                                  c.axes[0][0] * c.axes[1][1] - c.axes[0][1] * c.axes[1][0]};
        CHECK_NEAR(dot3(across, c.axes[2]), -1.0, 1e-12);
        CHECK_NEAR(c.texel, 2.0 * c.half / 4096.0, 1e-12);
        CHECK_NEAR(c.half, c.radius + c.texel, 1e-9);
        const double ws[2] = {fit.begins[i], fit.splits[i + 1]};
        for (double w : ws)
            for (int k = 0; k < 4; ++k) {
                double q[3];
                view_point(view, p, k & 1 ? 1.0 : -1.0, k & 2 ? 1.0 : -1.0, w, q);
                const double x = c.clip[0][0] * q[0] + c.clip[0][1] * q[1] + c.clip[0][2] * q[2] + c.clip[0][3];
                const double y = c.clip[1][0] * q[0] + c.clip[1][1] * q[1] + c.clip[1][2] * q[2] + c.clip[1][3];
                const double z = c.clip[2][0] * q[0] + c.clip[2][1] * q[1] + c.clip[2][2] * q[2] + c.clip[2][3];
                CHECK(std::fabs(x) <= 1.0 && std::fabs(y) <= 1.0);
                CHECK(z >= 0.0 && z <= 1.0);
            }
    }
    // The square's size holds as the camera turns about its place.
    for (double yaw : {0.0, 0.5, 1.9, -2.7})
        for (double pitch : {-0.6, 0.0, 0.35}) {
            CascadeFit turned;
            REQUIRE(sonar::render::fit_cascades(camera(at, yaw, pitch), p, toward, 4, 4096, true, 0.0, turned));
            for (uint32_t i = 0; i < 4; ++i) {
                CHECK_EQ(turned.cascades[i].radius, fit.cascades[i].radius);
                CHECK_EQ(turned.cascades[i].texel, fit.cascades[i].texel);
                CHECK_EQ(turned.cascades[i].depth[1] - turned.cascades[i].depth[0],
                         fit.cascades[i].depth[1] - fit.cascades[i].depth[0]);
            }
        }

    // A camera moved by less than a texel moves no square, and by a texel moves the first cascade's by one. The
    // camera starts a quarter of a texel into one along the light's right and up axes.
    {
        const Cascade& c = fit.cascades[0];
        double start[3] = {at[0], at[1], at[2]};
        for (int a = 0; a < 2; ++a) {
            const double x = dot3(c.sphere, c.axes[a]) / c.texel;
            const double shift = (0.25 - (x - std::floor(x))) * c.texel;
            for (int k = 0; k < 3; ++k)
                start[k] += c.axes[a][k] * shift;
        }
        const auto origin_at = [&](double right, double up, double (&out)[2]) {
            double place[3];
            for (int k = 0; k < 3; ++k)
                place[k] = start[k] + (c.axes[0][k] * right + c.axes[1][k] * up) * c.texel;
            CascadeFit moved;
            REQUIRE(sonar::render::fit_cascades(camera(place, 0.7, -0.25), p, toward, 4, 4096, true, 0.0, moved));
            CHECK_EQ(moved.cascades[0].texel, c.texel);
            out[0] = moved.cascades[0].origin[0];
            out[1] = moved.cascades[0].origin[1];
        };
        double o[2], m[2];
        origin_at(0.0, 0.0, o);
        for (double d : {0.5, -0.2, 0.7}) {
            origin_at(d, 0.0, m);
            CHECK_EQ(m[0], o[0]);
            CHECK_EQ(m[1], o[1]);
            origin_at(0.0, d, m);
            CHECK_EQ(m[0], o[0]);
            CHECK_EQ(m[1], o[1]);
        }
        origin_at(1.0, 0.0, m);
        CHECK_NEAR(m[0] - o[0], c.texel, c.texel * 1e-9);
        CHECK_EQ(m[1], o[1]);
        origin_at(0.0, -1.0, m);
        CHECK_EQ(m[0], o[0]);
        CHECK_NEAR(m[1] - o[1], -c.texel, c.texel * 1e-9);
    }

    // Without depth clamping, each cascade's depth extends toward the light by at most the last one's diameter, capped
    // per cascade to preserve near-cascade depth precision under far_plane.
    {
        CascadeFit unclamped;
        REQUIRE(sonar::render::fit_cascades(view, p, toward, 4, 4096, false, 0.0, unclamped));
        for (uint32_t i = 0; i < 4; ++i) {
            const double pull = std::min(2.0 * fit.cascades[3].radius, std::max(16.0 * fit.cascades[i].radius, 2500.0));
            CHECK_EQ(unclamped.cascades[i].depth[1], fit.cascades[i].depth[1]);
            CHECK_NEAR(unclamped.cascades[i].depth[0], fit.cascades[i].depth[0] - pull, 1e-9);
        }
    }

    // The caster's matrix takes a point's clip in the view to its clip in the cascade; the receiver's rows take its
    // eye position to the map's u, v and depth, and its clip x, y and w back to its eye position.
    {
        sl_mat44 clip{};
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k) {
                double s = 0.0;
                for (int j = 0; j < 3; ++j)
                    s += p.m[r][j] * view.m[j][k];
                if (k == 3)
                    s += p.m[r][3];
                clip.m[r][k] = static_cast<float>(s);
            }
        sonar::render::ShadowUniforms block;
        sonar::render::receiver_uniforms(fit, view, p, 4096, prelit(0.5f), block);
        CHECK_EQ(block.info[0], 4.0f);
        for (uint32_t i = 0; i < 4; ++i) {
            const Cascade& c = fit.cascades[i];
            float m[4][4];
            REQUIRE(sonar::render::caster_matrix(c, clip, m));
            double q[3];
            view_point(view, p, 0.3, -0.4, 0.5 * (fit.begins[i] + fit.splits[i + 1]), q);
            double v[4];
            for (int r = 0; r < 4; ++r)
                v[r] = clip.m[r][0] * q[0] + clip.m[r][1] * q[1] + clip.m[r][2] * q[2] + clip.m[r][3];
            for (int r = 0; r < 3; ++r) {
                const double want = c.clip[r][0] * q[0] + c.clip[r][1] * q[1] + c.clip[r][2] * q[2] + c.clip[r][3];
                const double got = m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
                CHECK_NEAR(got, want, 1e-3);
            }
            CHECK_NEAR(m[3][0] * v[0] + m[3][1] * v[1] + m[3][2] * v[2] + m[3][3] * v[3], 1.0, 1e-4);
            // The same point in eye space, and its u, v and depth.
            double e[3];
            for (int r = 0; r < 3; ++r)
                e[r] = view.m[r][0] * q[0] + view.m[r][1] * q[1] + view.m[r][2] * q[2] + view.m[r][3];
            double uvz[3];
            for (int r = 0; r < 3; ++r)
                uvz[r] = block.maps[i][r][0] * e[0] + block.maps[i][r][1] * e[1] + block.maps[i][r][2] * e[2] +
                         block.maps[i][r][3];
            const double x = c.clip[0][0] * q[0] + c.clip[0][1] * q[1] + c.clip[0][2] * q[2] + c.clip[0][3];
            const double y = c.clip[1][0] * q[0] + c.clip[1][1] * q[1] + c.clip[1][2] * q[2] + c.clip[1][3];
            const double z = c.clip[2][0] * q[0] + c.clip[2][1] * q[1] + c.clip[2][2] * q[2] + c.clip[2][3];
            CHECK_NEAR(uvz[0], 0.5 * x + 0.5, 1e-4);
            CHECK_NEAR(uvz[1], 0.5 - 0.5 * y, 1e-4);
            CHECK_NEAR(uvz[2], z, 1e-4);
            CHECK_NEAR(block.w_row[0] * e[0] + block.w_row[1] * e[1] + block.w_row[2] * e[2] + block.w_row[3],
                       0.5 * (fit.begins[i] + fit.splits[i + 1]), 1e-2);
            CHECK_EQ(block.ends[i], static_cast<float>(fit.splits[i + 1]));
            CHECK(block.blends[i] < block.ends[i]);
            if (i + 1 < 4)
                CHECK_NEAR(block.blends[i], fit.begins[i + 1], 1e-3);
            CHECK_NEAR(block.texels[i], 1.5 * c.texel, 1e-6);
            // With no filter radius given, 1.5 texels in the map's u and v.
            CHECK_NEAR(block.radii[i], 1.5 * c.texel / (2.0 * c.half), 1e-9);
            // A prelit receiver has no eye position in its record: its fragment makes it from its clip x, y and w.
            for (int r = 0; r < 3; ++r)
                CHECK_NEAR(block.eye[r][0] * v[0] + block.eye[r][1] * v[1] + block.eye[r][2] * v[3] + block.eye[r][3],
                           e[r], 1e-3 * (1.0 + std::fabs(e[r])));
        }
        // Toward the key in eye space, at unit length, then the prelit share, kept from 0 to 1.
        {
            double key[3];
            for (int r = 0; r < 3; ++r)
                key[r] = view.m[r][0] * toward[0] + view.m[r][1] * toward[1] + view.m[r][2] * toward[2];
            const double length = std::sqrt(dot3(key, key));
            for (int r = 0; r < 3; ++r)
                CHECK_NEAR(block.key[r], key[r] / length, 1e-6);
            CHECK_EQ(block.key[3], 0.5f);
            sonar::render::receiver_uniforms(fit, view, p, 4096, prelit(7.0f), block);
            CHECK_EQ(block.key[3], 1.0f);
            sonar::render::receiver_uniforms(fit, view, p, 4096, prelit(-1.0f), block);
            CHECK_EQ(block.key[3], 0.0f);
        }
        // A projection made narrower and moved aside, as an anchored view's draws have it, gives the same eye
        // position; one whose rows of x, y and w cannot be inverted gives no eye rows and no share, the rest as before.
        {
            sl_mat44 aside = p;
            for (int k = 0; k < 4; ++k)
                aside.m[0][k] = 0.75f * p.m[0][k] + 0.2f * p.m[3][k];
            sonar::render::receiver_uniforms(fit, view, aside, 4096, prelit(0.5f), block);
            const double e[3] = {12.5, -3.0, -200.0};
            double c[4];
            for (int r = 0; r < 4; ++r)
                c[r] = aside.m[r][0] * e[0] + aside.m[r][1] * e[1] + aside.m[r][2] * e[2] + aside.m[r][3];
            for (int r = 0; r < 3; ++r)
                CHECK_NEAR(block.eye[r][0] * c[0] + block.eye[r][1] * c[1] + block.eye[r][2] * c[3] + block.eye[r][3],
                           e[r], 1e-3);
            sl_mat44 flat = p;
            for (int k = 0; k < 4; ++k)
                flat.m[0][k] = 0.0f;
            sonar::render::receiver_uniforms(fit, view, flat, 4096, prelit(0.5f), block);
            CHECK_EQ(block.info[0], 4.0f);
            for (int r = 0; r < 3; ++r)
                for (int k = 0; k < 4; ++k)
                    CHECK_EQ(block.eye[r][k], 0.0f);
            for (int k = 0; k < 4; ++k)
                CHECK_EQ(block.key[k], 0.0f);
            sonar::render::receiver_uniforms(fit, view, p, 4096, prelit(0.5f), block);
        }
        CHECK_EQ(block.disc[0][0], sonar::render::shadow_disc[0][0]);
        CHECK_EQ(block.disc[7][3], sonar::render::shadow_disc[15][1]);
        CHECK_EQ(block.info[1], 0.0f);
        // A filter radius in the world: each cascade's in u and v where it is more than 1.5 texels, the 1.5 texels
        // where it is less; a point moves along its normal by the larger of it and a texel. The sky's share of the
        // ambient, kept from 0 to 1.
        {
            ShadowShade soft = prelit(0.5f);
            soft.penumbra = 2.0 * fit.cascades[1].texel;
            soft.ambient = 0.6f;
            sonar::render::receiver_uniforms(fit, view, p, 4096, soft, block);
            for (uint32_t i = 0; i < 4; ++i) {
                const Cascade& c = fit.cascades[i];
                const double penumbra = std::max(1.5 * c.texel, soft.penumbra);
                CHECK_NEAR(block.radii[i], penumbra / (2.0 * c.half), 1e-9);
                CHECK_NEAR(block.texels[i], penumbra, 1e-6);
            }
            CHECK(block.radii[0] > 1.5 * fit.cascades[0].texel / (2.0 * fit.cascades[0].half) * 1.01);
            CHECK_NEAR(block.radii[3], 1.5 * fit.cascades[3].texel / (2.0 * fit.cascades[3].half), 1e-9);
            CHECK_EQ(block.info[1], 0.6f);
            soft.ambient = 3.0f;
            sonar::render::receiver_uniforms(fit, view, p, 4096, soft, block);
            CHECK_EQ(block.info[1], 1.0f);
            sonar::render::receiver_uniforms(fit, view, p, 4096, prelit(0.5f), block);
        }
        // At low, the ends past its two cascades are the far, which the receivers' choice of cascade counts.
        CascadeFit low;
        REQUIRE(sonar::render::fit_cascades(view, p, toward, 2, 1024, true, 0.0, low));
        sonar::render::receiver_uniforms(low, view, p, 1024, prelit(0.5f), block);
        CHECK_EQ(block.info[0], 2.0f);
        CHECK_EQ(block.ends[1], static_cast<float>(low.splits[2]));
        CHECK_EQ(block.ends[2], block.ends[1]);
        CHECK_EQ(block.ends[3], block.ends[1]);
        CHECK_EQ(block.key[3], 0.5f);
        sonar::render::empty_receiver_uniforms(block);
        CHECK_EQ(block.info[0], 0.0f);
        CHECK_EQ(block.key[3], 0.0f);
    }

    // Refused: no cascades, too many, a direction not a unit one, and a view that is not a perspective one.
    {
        CascadeFit none;
        CHECK(!sonar::render::fit_cascades(view, p, toward, 0, 1024, true, 0.0, none));
        CHECK(!sonar::render::fit_cascades(view, p, toward, 5, 1024, true, 0.0, none));
        const double longer[3] = {0.0, 2.0, 0.0};
        CHECK(!sonar::render::fit_cascades(view, p, longer, 2, 1024, true, 0.0, none));
        sl_mat44 ortho{};
        ortho.m[0][0] = ortho.m[1][1] = ortho.m[2][2] = ortho.m[3][3] = 1.0f;
        CHECK(!sonar::render::fit_cascades(view, ortho, toward, 2, 1024, true, 0.0, none));
        CHECK_EQ(none.count, 0u);
    }
}

TEST_CASE("the first cascade") {
    const float near = 1.0f, far = 1600.0f;
    const sl_mat44 p = perspective(0.9f, 16.0f / 9.0f, near, far);
    const double at[3] = {0.0, 0.0, 0.0};
    const sl_mat34 view = camera(at, 0.0, 0.0); // looking down -z

    // The nearest caster in the view: twice its sphere's far side, 29, up to a quarter power of 2, 64. One behind
    // the camera, one nearer but outside the view's side, and one farther are not it.
    const FrameCaster casters[4] = {{{0.0f, 0.0f, 50.0f}, 9.0f, 1},
                                    {{500.0f, 0.0f, -10.0f}, 9.0f, 2},
                                    {{0.0f, 3.0f, -100.0f}, 20.0f, 3},
                                    {{0.0f, 0.0f, -20.0f}, 9.0f, 4}};
    const auto fit = [&](const FrameCaster* given, uint32_t count, const FirstSplit& previous) {
        return sonar::render::first_split(view, p, given, count, previous);
    };
    // Its radius at the nearest quarter power of 2: 9 at 2^3.25, 20 at 2^4.25, 13.5 at 2^3.75.
    const double r9 = std::exp2(3.25), r20 = std::exp2(4.25), r13 = std::exp2(3.75);
    FirstSplit first = fit(casters, 4, {});
    CHECK_NEAR(first.split, 64.0, 1e-9);
    CHECK_NEAR(first.radius, r9, 1e-12);
    CHECK_EQ(first.owner, uint64_t{4});
    // A pose a few hundredths larger or smaller, the same.
    for (float posed_radius : {8.8f, 9.3f}) {
        FrameCaster posed[4] = {casters[0], casters[1], casters[2], casters[3]};
        posed[3].radius = posed_radius;
        CHECK_EQ(fit(posed, 4, {}).radius, first.radius);
    }
    // The split before stays while within two quarter powers of 2 of it, and its radius with it, whichever caster it
    // was fitted to; then the caster is the nearest's.
    first = fit(casters, 4, {64.0 * std::exp2(0.5), 5.0, 4});
    CHECK_NEAR(first.split, 64.0 * std::exp2(0.5), 1e-9);
    CHECK_EQ(first.radius, 5.0);
    first = fit(casters, 4, {64.0 / std::exp2(0.5), 5.0, 2});
    CHECK_NEAR(first.split, 64.0 / std::exp2(0.5), 1e-9);
    CHECK_EQ(first.radius, 5.0);
    CHECK_EQ(first.owner, uint64_t{4});
    first = fit(casters, 4, {64.0 * std::exp2(0.75), 5.0, 4});
    CHECK_NEAR(first.split, 64.0, 1e-9);
    CHECK_NEAR(first.radius, r9, 1e-12);
    // The caster fitted to before, while its center is in the view and its own split within two quarters of the one
    // before, though another is nearer: twice its far side of 120, up to 256. Past that, the nearest again.
    first = fit(casters, 4, {256.0, r20, 3});
    CHECK_EQ(first.split, 256.0);
    CHECK_EQ(first.radius, r20);
    CHECK_EQ(first.owner, uint64_t{3});
    first = fit(casters, 4, {256.0 * std::exp2(0.75), 20.0, 3});
    CHECK_NEAR(first.split, 64.0, 1e-9);
    CHECK_NEAR(first.radius, r9, 1e-12);
    CHECK_EQ(first.owner, uint64_t{4});
    // A caster without an owner is not held.
    FrameCaster unowned[4] = {casters[0], casters[1], casters[2], casters[3]};
    unowned[2].owner = 0;
    first = fit(unowned, 4, {256.0, 20.0, 0});
    CHECK_NEAR(first.split, 64.0, 1e-9);
    CHECK_EQ(first.owner, uint64_t{4});
    // None in the view, and none at all, keep the fit before; without one, none. A view that is not a perspective
    // one gives none.
    first = fit(casters, 2, {64.0, 9.0, 4});
    CHECK_EQ(first.split, 64.0);
    CHECK_EQ(first.radius, 9.0);
    CHECK_EQ(first.owner, uint64_t{4});
    first = fit(casters, 2, {});
    CHECK_EQ(first.split, 0.0);
    CHECK_EQ(first.radius, 0.0);
    CHECK_EQ(fit(nullptr, 0, {64.0, 9.0, 4}).split, 64.0);
    CHECK_EQ(fit(nullptr, 0, {}).split, 0.0);
    sl_mat44 ortho{};
    ortho.m[0][0] = ortho.m[1][1] = ortho.m[2][2] = ortho.m[3][3] = 1.0f;
    CHECK_EQ(sonar::render::first_split(view, ortho, casters, 4, {64.0, 9.0, 4}).split, 0.0);
    // One the camera stands in and one beside it, whose spheres alone reach into the view, come after one whose
    // center is in it, however much nearer; without such, the nearest of them, the one around the camera: twice its
    // far side of 14, rounded up to 32.
    const FrameCaster around[3] = {
        {{0.0f, 0.0f, -0.5f}, 13.5f, 0}, {{12.0f, 0.0f, -8.0f}, 9.0f, 0}, {{0.0f, 0.0f, -20.0f}, 9.0f, 0}};
    first = fit(around, 3, {});
    CHECK_NEAR(first.split, 64.0, 1e-9);
    CHECK_NEAR(first.radius, r9, 1e-12);
    first = fit(around, 2, {});
    CHECK_NEAR(first.split, 32.0, 1e-9);
    CHECK_NEAR(first.radius, r13, 1e-12);

    // Given to the fit: the first split, the others one ratio apart to the far; each slice still begins a tenth of
    // the one before it early.
    const double toward[3] = {0.0, std::sqrt(0.5), std::sqrt(0.5)};
    CascadeFit given;
    REQUIRE(sonar::render::fit_cascades(view, p, toward, 4, 4096, true, 64.0, given));
    CHECK_NEAR(given.splits[0], near, 1e-3);
    CHECK_NEAR(given.splits[4], far, 0.5);
    for (uint32_t i = 1; i < 4; ++i)
        CHECK_NEAR(given.splits[i], 64.0 * std::pow(given.splits[4] / 64.0, (i - 1) / 3.0), 1e-6);
    for (uint32_t i = 1; i < 4; ++i)
        CHECK_NEAR(given.begins[i], given.splits[i] - 0.1 * (given.splits[i] - given.splits[i - 1]), 1e-9);
    CHECK(given.cascades[0].radius < 64.0);
    // A first split within twice the near distance, or past the mean split's first, leaves the mean split.
    for (double ignored : {1.5, 300.0}) {
        CascadeFit mean;
        REQUIRE(sonar::render::fit_cascades(view, p, toward, 4, 4096, true, ignored, mean));
        const double want = 0.5 * (near * std::pow(far / near, 0.25) + near + (far - near) * 0.25);
        CHECK_NEAR(mean.splits[1], want, want * 1e-3);
    }
}

TEST_CASE("the first cascade's radius taken over a few ticks") {
    using sonar::render::blend_radius;
    using sonar::render::first_radius_blend;
    sonar::render::RadiusBlend b;
    // The first radius at once, and held.
    CHECK_EQ(blend_radius(b, 16.0, 10.0, false), 16.0);
    CHECK_EQ(blend_radius(b, 16.0, 11.5, false), 16.0);
    // Another: the one shown at the change, then halfway in its logarithm at half the ticks, then the new.
    CHECK_EQ(blend_radius(b, 4.0, 12.0, false), 16.0);
    const double quarter = blend_radius(b, 4.0, 12.0 + first_radius_blend / 4.0, false);
    CHECK(quarter < 16.0);
    CHECK(quarter > 8.0);
    CHECK_NEAR(blend_radius(b, 4.0, 12.0 + first_radius_blend / 2.0, false), 8.0, 1e-9);
    CHECK_EQ(blend_radius(b, 4.0, 12.0 + first_radius_blend, false), 4.0);
    CHECK_EQ(blend_radius(b, 4.0, 40.0, false), 4.0);
    // A change during a blend starts from the radius shown then; none is lost on a present of the same clock.
    CHECK_EQ(blend_radius(b, 16.0, 50.0, false), 4.0);
    const double mid = blend_radius(b, 16.0, 50.0 + first_radius_blend / 2.0, false);
    CHECK_NEAR(mid, 8.0, 1e-9);
    CHECK_NEAR(blend_radius(b, 16.0, 50.0 + first_radius_blend / 2.0, false), mid, 1e-12);
    CHECK_NEAR(blend_radius(b, 2.0, 50.0 + first_radius_blend / 2.0, false), mid, 1e-12);
    CHECK_NEAR(blend_radius(b, 2.0, 50.0 + first_radius_blend, false), 4.0, 1e-9);
    CHECK_EQ(blend_radius(b, 2.0, 50.0 + 1.5 * first_radius_blend, false), 2.0);
    // A cut of the view, or the clock going back (a restart), takes the new radius at once.
    CHECK_EQ(blend_radius(b, 32.0, 70.0, true), 32.0);
    CHECK_EQ(blend_radius(b, 32.0, 70.5, false), 32.0);
    CHECK_EQ(blend_radius(b, 8.0, 3.0, false), 8.0);
    CHECK_EQ(blend_radius(b, 8.0, 3.5, false), 8.0);
}

TEST_CASE("a caster's filter at each level") {
    using sonar::render::key_penumbra;
    using sonar::render::shadow_map_size;
    using sonar::render::shadow_penumbra;
    using sonar::render::sky_penumbra;
    // Under a key light: constant physical world-space penumbra across all shadow-map sizes so higher resolutions
    // produce cleaner, contact-hardened soft shadows rather than shrinking into razor-hard stencils; under the sky the
    // same share at every level; none at rays.
    CHECK_NEAR(shadow_penumbra(1.04, false, shadow_map_size(1)), 1.04 * key_penumbra, 1e-12);
    CHECK_NEAR(shadow_penumbra(1.04, false, shadow_map_size(2)), 1.04 * key_penumbra, 1e-12);
    CHECK_NEAR(shadow_penumbra(1.04, false, shadow_map_size(3)), 1.04 * key_penumbra, 1e-12);
    for (uint32_t level = 1; level <= 3; ++level) {
        CHECK_NEAR(shadow_penumbra(1.04, true, shadow_map_size(level)), 1.04 * sky_penumbra, 1e-12);
        // In step with the radius, as the blend takes it.
        CHECK_NEAR(shadow_penumbra(8.0, false, shadow_map_size(level)),
                   8.0 / 1.04 * shadow_penumbra(1.04, false, shadow_map_size(level)), 1e-12);
    }
    CHECK_EQ(shadow_penumbra(1.04, false, 0), 0.0);
    CHECK_EQ(shadow_penumbra(1.04, true, 0), 0.0);
}

TEST_CASE("where a key light throws a caster's shadow") {
    using sonar::render::shadow_throw;
    KeyReach reach{};
    reach.camera[0] = 10.0, reach.camera[1] = 2.0, reach.camera[2] = -5.0;
    double way[3];
    const auto way_is = [&](double x, double y, double z) {
        CHECK_NEAR(way[0], x, 1e-3);
        CHECK_NEAR(way[1], y, 1e-3);
        CHECK_NEAR(way[2], z, 1e-3);
    };
    // Risen 45 degrees from the camera along +X: its light falls a diameter, two radii, over two radii along -X.
    CHECK_EQ(shadow_throw(light(1, 1e6f + 10.0f, 1e6f + 2.0f, -5.0f, 255.0f), reach, false, way), 0.0);
    way_is(-2.0, -2.0, 0.0);
    // Straight above, straight down a diameter; risen 30 degrees along +Z, a diameter over the tangent of 30 along -Z.
    CHECK_EQ(shadow_throw(light(1, 10.0f, 1e6f, -5.0f, 255.0f), reach, false, way), 0.0);
    way_is(0.0, -2.0, 0.0);
    CHECK_EQ(shadow_throw(light(1, 10.0f, 1e6f + 2.0f, -5.0f + static_cast<float>(1e6 * std::sqrt(3.0)), 255.0f), reach,
                          false, way),
             0.0);
    way_is(0.0, -2.0, -2.0 * std::sqrt(3.0));
    // Lower than the key light's least rise, its way as long as at it; under the sky a diameter down, and the filter's
    // share beside it.
    const double rise = sonar::render::min_key_rise;
    CHECK_EQ(shadow_throw(light(1, 1e6f, 2.0f, -5.0f, 255.0f), reach, false, way), 0.0);
    way_is(-2.0 / rise, 0.0, 0.0);
    CHECK_EQ(shadow_throw(light(1, 1e6f, 2.0f, -5.0f, 255.0f), reach, true, way), sonar::render::sky_penumbra);
    way_is(0.0, -2.0, 0.0);
}

TEST_CASE("the shadows' shares") {
    // A key light of 200 over a mean ambient of 20: raw 200 / 220 is capped at 0.80 so scenes with minimal console
    // ambient keep realistic bounce fill; moderate ambient stays exact, none of a lit one's ambient. A half where no
    // lit draw gives an ambient. A tuning above 0 overrides the automatic share and cap.
    ShadowShade s = sonar::render::shadow_shade(200.0, 60.0, 3, false, 0.0f);
    CHECK_NEAR(s.prelit, 0.80, 1e-6);
    CHECK_EQ(s.ambient, 0.0f);
    CHECK_NEAR(sonar::render::shadow_shade(200.0, 300.0, 3, false, 0.0f).prelit, 200.0 / 300.0, 1e-6);
    CHECK_EQ(sonar::render::shadow_shade(200.0, 0.0, 0, false, 0.0f).prelit, 0.5f);
    CHECK_EQ(sonar::render::shadow_shade(0.0, 0.0, 2, false, 0.0f).prelit, 0.5f);
    CHECK_EQ(sonar::render::shadow_shade(200.0, 60.0, 3, false, 0.25f).prelit, 0.25f);
    CHECK_EQ(sonar::render::shadow_shade(200.0, 0.0, 1, false, 0.95f).prelit, 0.95f);
    // Under the sky, standing in for a level light of 60 over an ambient of 140: the sky's 0.6 of the ambient's
    // share, and 0.6 of a lit receiver's ambient.
    s = sonar::render::shadow_shade(60.0, 140.0, 1, true, 0.0f);
    CHECK_NEAR(s.prelit, 0.6 * 0.7, 1e-6);
    CHECK_NEAR(s.ambient, 0.6, 1e-6);
    CHECK_NEAR(sonar::render::shadow_shade(60.0, 0.0, 0, true, 0.0f).prelit, 0.3, 1e-6);
}

TEST_CASE("the ray shadows' block") {
    // The eye to world rows, a unit direction toward the light and two square to it at the spread, the lift and
    // reach, the shares, the disc and eye rows as the maps' block has them, and the light's direction in the eye.
    const sl_mat44 p = perspective(1.0f, 4.0f / 3.0f, 1.0f, 1000.0f);
    const double at[3] = {10.0, 2.0, -5.0};
    const sl_mat34 view = camera(at, 0.3, -0.2);
    const double toward[3] = {0.0, 2.0, 2.0};
    ShadowShade shade = prelit(0.4f);
    shade.ambient = 0.25f;
    sonar::render::RayShadowUniforms block;
    sonar::render::ray_receiver_uniforms(view, p, toward, 0.02, 0.1, 500.0, shade, block);
    CHECK_EQ(block.info[0], 1.0f);
    CHECK_NEAR(block.info[1], 0.25f, 1e-6);
    CHECK_EQ(block.info[2], 1.0f);
    CHECK_NEAR(block.key[3], 0.4f, 1e-6);
    // The rows take the eye's origin to the camera.
    for (int r = 0; r < 3; ++r)
        CHECK_NEAR(block.world[r][3], at[r], 1e-4);
    const double h = std::sqrt(0.5);
    CHECK_NEAR(block.toward[0], 0.0, 1e-6);
    CHECK_NEAR(block.toward[1], h, 1e-6);
    CHECK_NEAR(block.toward[2], h, 1e-6);
    double dots[3] = {};
    for (int k = 0; k < 3; ++k) {
        dots[0] += static_cast<double>(block.across[k]) * block.toward[k];
        dots[1] += static_cast<double>(block.up[k]) * block.toward[k];
        dots[2] += static_cast<double>(block.across[k]) * block.up[k];
    }
    for (const double d : dots)
        CHECK_NEAR(d, 0.0, 1e-6);
    const auto length = [](const float (&v)[4]) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
    CHECK_NEAR(length(block.across), 0.02, 1e-6);
    CHECK_NEAR(length(block.up), 0.02, 1e-6);
    CHECK_NEAR(length(block.key), 1.0, 1e-6);
    CHECK_NEAR(block.lift[0], sonar::render::ray_lift_depth, 1e-9);
    CHECK_NEAR(block.lift[1], 0.1, 1e-6); // the camera's matrix does not scale
    CHECK_NEAR(block.lift[2], 500.0, 1e-3);
    // The same disc and eye rows as the maps' block.
    sonar::render::ShadowUniforms maps;
    sonar::render::CascadeFit fit;
    const double unit[3] = {0.0, h, h}; // the maps fit to a unit direction
    REQUIRE(sonar::render::fit_cascades(view, p, unit, 4, 4096, true, 0.0, fit));
    sonar::render::receiver_uniforms(fit, view, p, 4096, shade, maps);
    CHECK_EQ(std::memcmp(block.disc, maps.disc, sizeof block.disc), 0);
    CHECK_EQ(std::memcmp(block.eye, maps.eye, sizeof block.eye), 0);

    // No direction, a view with no key light, traces the added lights' rays alone: the world rows, the lift and reach
    // and info[2], the rest 0.
    const double none[3] = {0.0, 0.0, 0.0};
    sonar::render::RayShadowUniforms keyed = block;
    sonar::render::ray_receiver_uniforms(view, p, none, 0.02, 0.1, 500.0, shade, block);
    CHECK_EQ(block.info[0], 0.0f);
    CHECK_EQ(block.info[1], 0.0f);
    CHECK_EQ(block.info[2], 1.0f);
    CHECK_EQ(std::memcmp(block.world, keyed.world, sizeof block.world), 0);
    CHECK_EQ(std::memcmp(block.lift, keyed.lift, sizeof block.lift), 0);
    const float zeros[4] = {};
    CHECK_EQ(std::memcmp(block.toward, zeros, sizeof zeros), 0);
    CHECK_EQ(std::memcmp(block.key, zeros, sizeof zeros), 0);
    // A camera that cannot be inverted traces none: the block of a view with none.
    sonar::render::ray_receiver_uniforms(sl_mat34{}, p, toward, 0.02, 0.1, 500.0, shade, block);
    CHECK_EQ(block.info[0], 0.0f);
    CHECK_EQ(block.info[2], 0.0f);
}

TEST_CASE("shadows: key light direction hysteresis and shade blending stay stable") {
    const KeyReach reach{{0.0, 2.0, 0.0}, 1000.0, 100000.0};
    // When another object claims the same directional light (changing transform identity), direction matching keeps
    // hysteresis intact so a slightly brighter competing light does not flip the shadows.
    {
        KeyLight key;
        const KeyCandidate first[1] = {light(5, 0.0f, 2e6f, 0.0f, 100.0f)};
        CHECK_EQ(key.choose(first, 1, reach), 0u);
        const KeyCandidate reowned[2] = {light(6, 2e6f, 2e6f, 0.0f, 120.0f), light(99, 0.0f, 2e6f, 0.0f, 100.0f)};
        CHECK_EQ(key.choose(reowned, 2, reach), 1u);
        // Once held, a light dipping slightly below min_key_rise (above 0.75 * min_key_rise) stays held rather than
        // snapping to sky fallback.
        const double slight_dip = 0.17 / std::sqrt(1.0 - 0.17 * 0.17);
        const KeyCandidate high[1] = {light(10, 1e6f, static_cast<float>(2.0 + 1e6 * 0.25), 0.0f, 100.0f)};
        key.reset();
        CHECK_EQ(key.choose(high, 1, reach), 0u);
        const KeyCandidate dipped[1] = {light(10, 1e6f, static_cast<float>(2.0 + 1e6 * slight_dip), 0.0f, 100.0f)};
        CHECK_EQ(key.choose(dipped, 1, reach), 0u);
    }
    // Shade blending eases prelit darkness across frames and snaps on a camera cut.
    {
        sonar::render::ShadeBlend blend;
        CHECK_NEAR(sonar::render::blend_shade(blend, 0.4f, 1.0, false), 0.4f, 1e-6);
        CHECK_NEAR(sonar::render::blend_shade(blend, 0.8f, 1.0, false), 0.4f, 1e-6);
        const float mid = sonar::render::blend_shade(blend, 0.8f, 5.0, false);
        CHECK(mid > 0.55f && mid < 0.65f);
        CHECK_NEAR(sonar::render::blend_shade(blend, 0.8f, 10.0, false), 0.8f, 1e-6);
        CHECK_NEAR(sonar::render::blend_shade(blend, 0.2f, 11.0, true), 0.2f, 1e-6);
    }
}

TEST_CASE("shadows: far_plane keeps cascade 0 depth precision, 1.5-texel bias, and full-res blocker") {
    // Regression guard: under far_plane (far = 30000) without depth_clamp, extending Cascade 0 by 2 * last.radius
    // crushed its depth precision (~43k units) and caused curved character self-shadowing strobing at shadows=high.
    // Blocker must also stay 1:1 with the shadow map so roof edges cannot bleed overhead shadows indoors.
    CHECK_EQ(sonar::render::blocker_scale, 1u);
    const double at[3] = {0.0, 20.0, 80.0};
    const sl_mat34 view = camera(at, 0.0, -0.15);
    const sl_mat44 far_proj = perspective(1.0f, 16.0f / 9.0f, 1.0f, 30000.0f);
    const double toward[3] = {0.3, 0.9, 0.31622776601683794};
    CascadeFit fit;
    REQUIRE(sonar::render::fit_cascades(view, far_proj, toward, 4, 4096, false, 120.0, fit));
    const double c0_span = fit.cascades[0].depth[1] - fit.cascades[0].depth[0];
    CHECK(c0_span > 2500.0);
    CHECK(c0_span < 4000.0);
    CHECK(c0_span < 0.08 * (fit.cascades[3].depth[1] - fit.cascades[3].depth[0]));
    sonar::render::ShadowUniforms block;
    sonar::render::receiver_uniforms(fit, view, far_proj, 4096, prelit(0.5f), block);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(block.texels[i] >= static_cast<float>(1.5 * fit.cascades[i].texel * fit.eye_scale) - 1e-5f);
    }
}
