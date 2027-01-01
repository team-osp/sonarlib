// SPDX-License-Identifier: GPL-3.0-or-later
// GX textures made native on the GPU sink, headless: formats/gx's texture cache and the emu64 kit's tiles, drawn
// point sampled over a 64 x 64 main target and read back texel by texel. Each format's native texture samples as
// formats/gx's decoder decodes the texture to RGBA8 (its own tests check that against values worked out by hand),
// CMPR's endpoints included; each level of a mipmapped texture samples as that level decodes; and the kit's tiles
// read their palettes as GX does, loaded in the host's byte order; and a texture pack's BC1, BC7
// and PNG replacements, written by the test, sample in place of the textures they replace, an I8 texture's with the
// replacement's own channels, until packs go off. The textures' detail on a plane leaning away: a texture's levels
// made by the GPU, a CMPR texture's among them, and a pack's BC7 replacement's on its load, draw as the levels the
// test makes by the mean, nearest as without them; anisotropy changes the far part but for both filters nearest; a
// bias of a level draws as the game's; and with all three off, as before. Needs a GPU.
#include <sonar/dev/render.h>
#include <sonar/hash.h>
#include <sonar/base/math.hpp>
#include <sonar/fs.h>
#include <sonar/fmt/gx/texture_cache.h>
#include <sonar/render.h>
#include <sonar/sonar.h>

#include "fs_test_util.hpp"
#include "sl_test.hpp"
#include "texture.h"
#include "texture_pack_files.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t size = 64;

// The GPU sink's render module, with a game's ID and the file system's user directory when given.
class Library {
  public:
    explicit Library(const char* game_id = nullptr, const char* user_root = nullptr) {
        sl_init_desc init{};
        init.app_name = "gpu-gx-texture-test";
        init.log_level = SL_LOG_ERROR;
        init.flags = SL_INIT_NO_LOG_FILE;
        init.game_id = game_id;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        if (user_root) {
            sl_fs_desc fs{};
            fs.user_root = user_root;
            fs.io_threads = 1;
            REQUIRE_EQ(sl_fs_init(&fs), SL_OK);
        }
        sl_render_desc desc{};
        desc.sink = SL_RENDER_SINK_GPU;
        desc.width = desc.height = size;
        REQUIRE_EQ(sl_render_init(&desc), SL_OK);
    }
    ~Library() { sl_shutdown(); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
};

// Bytes from a fixed seed.
class Bytes {
  public:
    explicit Bytes(uint32_t seed) : state_(seed) {}
    uint8_t next() {
        state_ = state_ * 1664525u + 1013904223u;
        return static_cast<uint8_t>(state_ >> 24);
    }
    std::vector<uint8_t> take(size_t n) {
        std::vector<uint8_t> out(n);
        for (uint8_t& b : out)
            b = next();
        return out;
    }

  private:
    uint32_t state_;
};

// Draws a clip-space square, texture coordinates 0 to 1 from the top left, sampling binding, and reads it back.
class Target {
  public:
    Target() {
        const float vertices[] = {-1, -1, 0.5f, 0, 1, 1, -1, 0.5f, 1, 1, 1,  1, 0.5f, 1, 0,
                                  -1, -1, 0.5f, 0, 1, 1, 1,  0.5f, 1, 0, -1, 1, 0.5f, 0, 0};
        const sl_vertex_attribute attributes[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                                  {SL_VERTEX_TEXCOORD, SL_VERTEX_FLOAT2, 12}};
        sl_mesh_desc m{};
        m.vertex_count = 6;
        m.vertex_stride = 20;
        m.attributes = attributes;
        m.attribute_count = 2;
        m.vertices = vertices;
        mesh_ = sl_mesh_create(&m);
        REQUIRE(mesh_.id != 0);
        const sl_material_desc material{};
        material_ = sl_material_create(&material);
        REQUIRE(material_.id != 0);
    }
    ~Target() {
        sl_mesh_release(mesh_);
        sl_material_release(material_);
    }
    Target(const Target&) = delete;
    Target& operator=(const Target&) = delete;

    const std::vector<uint8_t>& draw(const sl_texture_binding& binding) {
        sl_frame* frame = sl_frame_begin();
        REQUIRE(frame != nullptr);
        sl_view_desc vd{};
        vd.camera.view = sonar::Mat34{};
        vd.camera.projection = sonar::Mat44{};
        vd.flags = SL_VIEW_CLEAR_COLOR | SL_VIEW_CLEAR_DEPTH;
        vd.clear_color = {0, 0, 0, 1};
        vd.clear_depth = 1;
        const sl_view view = sl_frame_view(frame, &vd);
        sl_draw_desc d{};
        d.mesh = mesh_;
        d.material = material_;
        d.color = {1, 1, 1, 1};
        d.textures = &binding;
        d.texture_count = 1;
        REQUIRE_EQ(sl_frame_draw(frame, view, &d), SL_OK);
        REQUIRE_EQ(sl_frame_submit(frame), SL_OK);
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
        pixels_.assign(size_t{size} * size * 4, 0);
        REQUIRE_EQ(sl_render_read_pixels(pixels_.data(), pixels_.size(), 0), SL_OK);
        return pixels_;
    }

  private:
    sl_mesh mesh_{};
    sl_material material_{};
    std::vector<uint8_t> pixels_;
};

// Texels of a width x height RGBA8 image that differ by more than 1 in a channel from the pixels at their centers,
// the first of them reported under what.
uint32_t mismatches(const char* what, const std::vector<uint8_t>& pixels, const std::vector<uint8_t>& expected,
                    uint32_t width, uint32_t height) {
    uint32_t wrong = 0;
    const uint32_t sx = size / width, sy = size / height;
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x) {
            const uint8_t* want = &expected[(size_t{y} * width + x) * 4];
            const uint8_t* got = &pixels[(size_t{y * sy + sy / 2} * size + x * sx + sx / 2) * 4];
            bool same = true;
            for (int c = 0; c < 4; ++c)
                same = same && std::abs(want[c] - got[c]) <= 1;
            if (!same && wrong++ == 0)
                std::fprintf(stderr, "  %s: texel (%u, %u) is %d %d %d %d, decoded %d %d %d %d\n", what, x, y, got[0],
                             got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
        }
    return wrong;
}

std::vector<uint8_t> decoded(const sl_gx_texture& t) {
    std::vector<uint8_t> out(sl_gx_texture_decoded_size(&t, SL_GX_TARGET_RGBA8));
    REQUIRE(!out.empty());
    REQUIRE_EQ(sl_gx_texture_decode(&t, SL_GX_TARGET_RGBA8, out.data(), out.size()), out.size());
    return out;
}

sl_texture_binding point_sampled(sl_texture texture, float lod = 0) {
    sl_gx_texmap sampling{};
    sampling.min_filter = SL_GX_NEAR_MIP_NEAR;
    sampling.mag_filter = SL_GX_NEAR;
    sampling.min_lod = sampling.max_lod = lod;
    sl_texture_binding b{};
    b.texture = texture;
    sl_gx_sampler(&sampling, &b.sampler);
    return b;
}

// A size x size replacement: its file's bytes, and the RGBA8 texels it samples as, rows top to bottom. Each 4 x 4
// block is one color, so BC1 and BC7 hold it exactly.
struct Replacement {
    std::string file;
    std::vector<uint8_t> texels;
};

uint8_t channel(uint32_t block, uint32_t c) { return static_cast<uint8_t>(block * 53 + c * 97 + 17); }

// BC1: each block's two endpoints the same RGB565 color, every index 0.
Replacement bc1() {
    Replacement r;
    r.texels.resize(size_t{size} * size * 4);
    std::string blocks;
    for (uint32_t b = 0; b < (size / 4) * (size / 4); ++b) {
        const uint32_t r5 = channel(b, 0) >> 3, g6 = channel(b, 1) >> 2, b5 = channel(b, 2) >> 3;
        const auto color = static_cast<uint16_t>(r5 << 11 | g6 << 5 | b5);
        const uint8_t rgba[4] = {static_cast<uint8_t>(r5 << 3 | r5 >> 2), static_cast<uint8_t>(g6 << 2 | g6 >> 4),
                                 static_cast<uint8_t>(b5 << 3 | b5 >> 2), 0xff};
        const char block[8] = {static_cast<char>(color),
                               static_cast<char>(color >> 8),
                               static_cast<char>(color),
                               static_cast<char>(color >> 8),
                               0,
                               0,
                               0,
                               0};
        blocks.append(block, 8);
        const uint32_t bx = b % (size / 4) * 4, by = b / (size / 4) * 4;
        for (uint32_t y = by; y < by + 4; ++y)
            for (uint32_t x = bx; x < bx + 4; ++x)
                std::copy(rgba, rgba + 4, &r.texels[(size_t{y} * size + x) * 4]);
    }
    sonar::test::DdsFile f;
    f.width = f.height = size;
    f.fourcc = sonar::test::dds_fourcc("DXT1");
    f.texels = blocks;
    r.file = f.bytes();
    return r;
}

// A BC7 block of one color of odd channels: mode 6, its two endpoints the color, both p-bits 1, every index 0.
void bc7_solid(const uint8_t rgba[4], std::string* blocks) {
    uint8_t block[16] = {};
    uint32_t at = 0;
    const auto put = [&](uint32_t value, uint32_t bits) {
        for (uint32_t i = 0; i < bits; ++i, ++at)
            block[at / 8] = static_cast<uint8_t>(block[at / 8] | ((value >> i) & 1u) << (at % 8));
    };
    put(1u << 6, 7); // mode 6
    for (int c = 0; c < 4; ++c) {
        put(rgba[c] >> 1u, 7);
        put(rgba[c] >> 1u, 7);
    }
    put(1, 1);
    put(1, 1);
    blocks->append(reinterpret_cast<const char*>(block), 16);
}

// BC7: each block one color of odd channels.
Replacement bc7() {
    Replacement r;
    r.texels.resize(size_t{size} * size * 4);
    std::string blocks;
    for (uint32_t b = 0; b < (size / 4) * (size / 4); ++b) {
        const uint8_t rgba[4] = {static_cast<uint8_t>(channel(b, 0) | 1), static_cast<uint8_t>(channel(b, 1) | 1),
                                 static_cast<uint8_t>(channel(b, 2) | 1), 0xff};
        bc7_solid(rgba, &blocks);
        const uint32_t bx = b % (size / 4) * 4, by = b / (size / 4) * 4;
        for (uint32_t y = by; y < by + 4; ++y)
            for (uint32_t x = bx; x < bx + 4; ++x)
                std::copy(rgba, rgba + 4, &r.texels[(size_t{y} * size + x) * 4]);
    }
    sonar::test::DdsFile f;
    f.width = f.height = size;
    f.fourcc = sonar::test::dds_fourcc("DX10");
    f.dxgi = 98;
    f.texels = blocks;
    r.file = f.bytes();
    return r;
}

// PNG: texels of any value.
Replacement png(uint32_t seed) {
    Replacement r;
    Bytes bytes(seed);
    r.texels = bytes.take(size_t{size} * size * 4);
    r.file = sonar::test::rgba_png(size, size, std::string(r.texels.begin(), r.texels.end()));
    return r;
}

// The texture's name in a pack, as Dolphin names a 16 x 16 texture of one level and no palette.
std::string pack_name(const sl_gx_texture& t) {
    char name[64];
    std::snprintf(name, sizeof name, "tex1_16x16_%016" PRIx64 "_%u", sl_hash_xxh64(t.data, t.size, 0),
                  static_cast<unsigned>(t.format));
    return name;
}

// The textures' detail on a plane leaning away from the camera, its far part
// minified to the last levels, with each texel coordinate repeating, a 64 x 64 texture 16 times its size across.
class Plane {
  public:
    Plane() {
        // In view space: from 1 below and 1 ahead of the camera, rising 20 degrees as it goes 60 away; texture
        // coordinates a repeat every 4 units.
        const float rise = 0.342f, ahead = 0.940f, far = 60, half = 40;
        const float y0 = -1, z0 = -1, y1 = y0 + far * rise, z1 = z0 - far * ahead;
        const float r = half / 4, t = far / 4;
        const float vertices[] = {-half, y0, z0, -r, 0, half, y0, z0, r, 0, half,  y1, z1, r,  t,
                                  -half, y0, z0, -r, 0, half, y1, z1, r, t, -half, y1, z1, -r, t};
        const sl_vertex_attribute attributes[] = {{SL_VERTEX_POSITION, SL_VERTEX_FLOAT3, 0},
                                                  {SL_VERTEX_TEXCOORD, SL_VERTEX_FLOAT2, 12}};
        sl_mesh_desc m{};
        m.vertex_count = 6;
        m.vertex_stride = 20;
        m.attributes = attributes;
        m.attribute_count = 2;
        m.vertices = vertices;
        mesh_ = sl_mesh_create(&m);
        REQUIRE(mesh_.id != 0);
        const sl_material_desc material{};
        material_ = sl_material_create(&material);
        REQUIRE(material_.id != 0);
    }
    ~Plane() {
        sl_mesh_release(mesh_);
        sl_material_release(material_);
    }
    Plane(const Plane&) = delete;
    Plane& operator=(const Plane&) = delete;

    // A frame with the plane, read back; or, without a present, submitted alone.
    std::vector<uint8_t> draw(const sl_texture_binding& binding, bool present = true) {
        sl_frame* frame = sl_frame_begin();
        REQUIRE(frame != nullptr);
        sl_view_desc vd{};
        vd.camera.view = sonar::Mat34{};
        // 90 degrees each way, depth 0 at 0.5 and 1 at 100, looking down -z.
        const float near_z = 0.5f, far_z = 100, depth = far_z / (near_z - far_z);
        vd.camera.projection = sonar::Mat44{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, depth, depth * near_z, 0, 0, -1, 0};
        vd.flags = SL_VIEW_CLEAR_COLOR | SL_VIEW_CLEAR_DEPTH;
        vd.clear_color = {0, 0, 0, 1};
        vd.clear_depth = 1;
        const sl_view view = sl_frame_view(frame, &vd);
        sl_draw_desc d{};
        d.mesh = mesh_;
        d.material = material_;
        d.color = {1, 1, 1, 1};
        d.textures = &binding;
        d.texture_count = 1;
        REQUIRE_EQ(sl_frame_draw(frame, view, &d), SL_OK);
        REQUIRE_EQ(sl_frame_submit(frame), SL_OK);
        if (!present)
            return {};
        REQUIRE_EQ(sl_render_present(1.0f), SL_OK);
        std::vector<uint8_t> pixels(size_t{size} * size * 4);
        REQUIRE_EQ(sl_render_read_pixels(pixels.data(), pixels.size(), 0), SL_OK);
        return pixels;
    }
    // The frame once a change of the settings has had its frames: applied at a present, the levels made at the next
    // submit and bound from the one after.
    std::vector<uint8_t> settled(const sl_texture_binding& binding) {
        for (int i = 0; i < 3; ++i)
            draw(binding);
        return draw(binding);
    }

  private:
    sl_mesh mesh_{};
    sl_material material_{};
};

// Pixels whose channels differ by more than tolerance, in rows first to last; the greatest difference in *most.
uint32_t differing(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int tolerance, uint32_t first = 0,
                   uint32_t last = size, int* most = nullptr) {
    uint32_t count = 0;
    int greatest = 0;
    for (size_t i = size_t{first} * size * 4; i < size_t{last} * size * 4; i += 4) {
        bool differs = false;
        for (size_t c = 0; c < 4; ++c) {
            const int d = std::abs(a[i + c] - b[i + c]);
            greatest = std::max(greatest, d);
            differs = differs || d > tolerance;
        }
        count += differs ? 1u : 0u;
    }
    if (most)
        *most = greatest;
    return count;
}

// The rows that sample the plane's far part, its last levels.
constexpr uint32_t far_first = 20, far_last = 32;

// A side x side RGBA8 image, opaque, each of red, green and blue a checkerboard of low and high in squares of its
// period's side, so the texels' color tells the level sampled. Each level's means are whole numbers where low + high
// is even.
std::vector<uint8_t> checkers(uint32_t side, uint8_t low, uint8_t high, const uint32_t (&periods)[3]) {
    std::vector<uint8_t> out(size_t{side} * side * 4);
    for (uint32_t y = 0; y < side; ++y)
        for (uint32_t x = 0; x < side; ++x) {
            uint8_t* t = &out[(size_t{y} * side + x) * 4];
            for (uint32_t c = 0; c < 3; ++c)
                t[c] = ((x / periods[c] + y / periods[c]) & 1) ? high : low;
            t[3] = 0xff;
        }
    return out;
}

// GX's RGBA8 of side x side texels: 4 x 4 tiles, each its alphas and reds, then its greens and blues.
std::vector<uint8_t> gx_rgba8(const std::vector<uint8_t>& texels, uint32_t side) {
    std::vector<uint8_t> out(texels.size());
    size_t at = 0;
    for (uint32_t ty = 0; ty < side; ty += 4)
        for (uint32_t tx = 0; tx < side; tx += 4, at += 64)
            for (uint32_t i = 0; i < 16; ++i) {
                const uint8_t* t = &texels[(size_t{ty + i / 4} * side + tx + i % 4) * 4];
                out[at + 2 * i] = t[3];
                out[at + 2 * i + 1] = t[0];
                out[at + 32 + 2 * i] = t[1];
                out[at + 32 + 2 * i + 1] = t[2];
            }
    return out;
}

// GX's CMPR of side x side texels, side a multiple of 8, each 4 x 4 block's texels its two endpoints by turns, so
// BC1 holds them exactly: red changing every texel, green every block and blue every 2 blocks, each from 0 to a
// value whose mean with 0 is whole.
std::vector<uint8_t> cmpr_checkers(uint32_t side) {
    std::vector<uint8_t> out;
    for (uint32_t ty = 0; ty < side; ty += 8)
        for (uint32_t tx = 0; tx < side; tx += 8)
            for (uint32_t sub = 0; sub < 4; ++sub) {
                const uint32_t bx = tx / 4 + sub % 2, by = ty / 4 + sub / 2;
                // 5 bits of 24 are 198 of 255, and 6 of 32 are 130.
                const uint32_t green = ((bx + by) & 1) ? 32u : 0u, blue = ((bx / 2 + by / 2) & 1) ? 24u : 0u;
                const uint32_t low = green << 5 | blue, high = 24u << 11 | low;
                // The greater endpoint first: a block of four colors, none of them clear.
                for (uint32_t endpoint : {high, low}) {
                    out.push_back(static_cast<uint8_t>(endpoint >> 8));
                    out.push_back(static_cast<uint8_t>(endpoint));
                }
                // A row's texels from its top bits: the two endpoints by turns, the smaller at the block's corner.
                for (uint32_t row = 0; row < 4; ++row)
                    out.push_back(row % 2 ? 0x11 : 0x44);
            }
    return out;
}

// Every level of a side x side RGBA8 image, each texel the rounded mean of the four above it.
std::vector<uint8_t> mean_chain(const std::vector<uint8_t>& texels, uint32_t side, uint32_t* levels) {
    std::vector<uint8_t> out = texels;
    *levels = 1;
    size_t from = 0;
    for (uint32_t s = side; s > 1; s /= 2, ++*levels) {
        const uint32_t half = s / 2;
        const size_t to = out.size();
        out.resize(to + size_t{half} * half * 4);
        for (uint32_t y = 0; y < half; ++y)
            for (uint32_t x = 0; x < half; ++x)
                for (size_t c = 0; c < 4; ++c) {
                    const auto at = [&](uint32_t xx, uint32_t yy) {
                        return uint32_t{out[from + (size_t{yy} * s + xx) * 4 + c]};
                    };
                    out[to + (size_t{y} * half + x) * 4 + c] =
                        static_cast<uint8_t>((at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) +
                                              at(2 * x + 1, 2 * y + 1) + 2) /
                                             4);
                }
        from = to;
    }
    return out;
}

// A texture made with every level of a side x side RGBA8 image by the mean.
sl_texture mean_texture(const std::vector<uint8_t>& texels, uint32_t side) {
    uint32_t levels = 0;
    const std::vector<uint8_t> chain = mean_chain(texels, side, &levels);
    sl_texture_desc desc{};
    desc.width = desc.height = side;
    desc.format = SL_TEXTURE_RGBA8;
    desc.mip_count = levels;
    desc.data = chain.data();
    const sl_texture texture = sl_texture_create(&desc);
    REQUIRE(texture.id != 0);
    return texture;
}

// A game's sampling of a texture of one level, repeating: GX's filters without levels, its LOD 0 to 0, and a bias.
sl_texture_binding game_sampled(sl_texture texture, uint8_t min_filter, uint8_t mag_filter, float bias = 0) {
    sl_gx_texmap sampling{};
    sampling.min_filter = min_filter;
    sampling.mag_filter = mag_filter;
    sampling.wrap_s = sampling.wrap_t = SL_GX_REPEAT;
    sampling.lod_bias = bias;
    sl_texture_binding b{};
    b.texture = texture;
    sl_gx_sampler(&sampling, &b.sampler);
    return b;
}

// Every level of a texture, repeating, filtered by filter in each and between them, with a bias.
sl_texture_binding every_level(sl_texture texture, sl_filter filter, float bias = 0) {
    sl_texture_binding b{};
    b.texture = texture;
    b.sampler.wrap_u = b.sampler.wrap_v = SL_WRAP_REPEAT;
    b.sampler.min_filter = b.sampler.mag_filter = b.sampler.mip_filter = filter;
    b.sampler.lod_bias = bias;
    return b;
}

std::vector<uint8_t> big_endian(const std::vector<uint16_t>& entries) {
    std::vector<uint8_t> out;
    for (uint16_t e : entries) {
        out.push_back(static_cast<uint8_t>(e >> 8));
        out.push_back(static_cast<uint8_t>(e));
    }
    return out;
}

} // namespace

TEST_CASE("gpu gx textures: a cached texture samples as formats/gx decodes it, in each format's native target") {
    Library library;
    Target target;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    struct Case {
        const char* name;
        sl_gx_texture_format format;
        sl_gx_tlut_format tlut_format;
        uint32_t tlut_count;
    };
    const Case cases[] = {{"I4", SL_GX_TF_I4, SL_GX_TL_IA8, 0},
                          {"I8", SL_GX_TF_I8, SL_GX_TL_IA8, 0},
                          {"IA4", SL_GX_TF_IA4, SL_GX_TL_IA8, 0},
                          {"IA8", SL_GX_TF_IA8, SL_GX_TL_IA8, 0},
                          {"RGB565", SL_GX_TF_RGB565, SL_GX_TL_IA8, 0},
                          {"RGB5A3", SL_GX_TF_RGB5A3, SL_GX_TL_IA8, 0},
                          {"RGBA8", SL_GX_TF_RGBA8, SL_GX_TL_IA8, 0},
                          {"CMPR", SL_GX_TF_CMPR, SL_GX_TL_IA8, 0},
                          {"CI4 through RGB565", SL_GX_TF_CI4, SL_GX_TL_RGB565, 16},
                          {"CI8 through RGB5A3", SL_GX_TF_CI8, SL_GX_TL_RGB5A3, 256},
                          {"CI14X2 through IA8", SL_GX_TF_CI14X2, SL_GX_TL_IA8, 4096}};
    // Wider than tall, and over several tiles each way, so a swapped side or a tile out of place shows.
    const uint32_t width = 32, height = 16;
    Bytes bytes(0x5eed);
    for (const Case& c : cases) {
        std::vector<uint8_t> texels = bytes.take(sl_gx_texture_size(c.format, width, height));
        // CMPR's endpoints only: BC1 blends its other two colors otherwise than the GameCube (texture.h).
        if (c.format == SL_GX_TF_CMPR)
            for (size_t block = 0; block < texels.size(); block += 8)
                for (size_t i = 4; i < 8; ++i)
                    texels[block + i] &= 0x55;
        const std::vector<uint8_t> palette = bytes.take(size_t{c.tlut_count} * 2);
        sl_gx_texture t{};
        t.format = c.format;
        t.width = width;
        t.height = height;
        t.data = texels.data();
        t.size = texels.size();
        if (c.tlut_count) {
            t.tlut = palette.data();
            t.tlut_format = c.tlut_format;
            t.tlut_count = c.tlut_count;
        }
        const sl_texture texture = sl_gx_texture_cache_get(cache, &t, 1);
        REQUIRE(texture.id != 0);
        CHECK_EQ(mismatches(c.name, target.draw(point_sampled(texture)), decoded(t), width, height), 0u);
    }
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gpu gx textures: each level of a cached texture samples as that level decodes") {
    Library library;
    Target target;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    // 32 x 16 down to 1 x 1, the levels one after another as GX stores them.
    sl_gx_texture levels[6] = {};
    size_t total = 0;
    for (uint32_t i = 0; i < 6; ++i)
        total += sl_gx_texture_size(SL_GX_TF_RGB5A3, 32u >> i, 16u >> i ? 16u >> i : 1u);
    Bytes bytes(0x1e7e1);
    const std::vector<uint8_t> texels = bytes.take(total);
    size_t offset = 0;
    for (uint32_t i = 0; i < 6; ++i) {
        sl_gx_texture& l = levels[i];
        l.format = SL_GX_TF_RGB5A3;
        l.width = 32u >> i;
        l.height = 16u >> i ? 16u >> i : 1u;
        l.data = texels.data() + offset;
        l.size = sl_gx_texture_size(l.format, l.width, l.height);
        offset += l.size;
    }
    const sl_texture texture = sl_gx_texture_cache_get(cache, levels, 6);
    REQUIRE(texture.id != 0);
    for (uint32_t i = 0; i < 6; ++i) {
        char name[16];
        std::snprintf(name, sizeof name, "level %u", i);
        // The LOD range held at the level samples only that level.
        const std::vector<uint8_t>& pixels = target.draw(point_sampled(texture, static_cast<float>(i)));
        CHECK_EQ(mismatches(name, pixels, decoded(levels[i]), levels[i].width, levels[i].height), 0u);
    }
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gpu gx textures: a pack's BC1, BC7 and PNG replacements sample in place of the textures, an I8 one's "
          "with the replacement's channels; a copy target's texels stay") {
    const sonar::test::TempDir dir("gpu_gx_texture_pack");
    const std::string root = dir.str();
    Library library("GAFE01", root.c_str());
    Target target;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);

    // Four 16 x 16 textures, three RGB5A3 and one I8, each replaced 4 times its size, 64 x 64: one texel a pixel.
    constexpr int count = 4;
    const char* kinds[count] = {"BC1", "BC7", "PNG", "PNG over I8"};
    const Replacement replacements[count] = {bc1(), bc7(), png(0x9a9), png(0x18a)};
    Bytes bytes(0xbacc);
    std::vector<uint8_t> texels[count];
    sl_gx_texture t[count] = {};
    for (int i = 0; i < count; ++i) {
        t[i].format = i == 3 ? SL_GX_TF_I8 : SL_GX_TF_RGB5A3;
        texels[i] = bytes.take(sl_gx_texture_size(t[i].format, 16, 16));
        t[i].width = t[i].height = 16;
        t[i].data = texels[i].data();
        t[i].size = texels[i].size();
        const std::string file = "textures/GAFE01/" + pack_name(t[i]) + (i >= 2 ? ".png" : ".dds");
        sonar::test::write_host_file(dir / file.c_str(), replacements[i].file);
    }

    // Packs off: each samples as it decodes.
    sl_texture handles[count] = {};
    for (int i = 0; i < count; ++i) {
        handles[i] = sl_gx_texture_cache_get(cache, &t[i], 1);
        REQUIRE(handles[i].id != 0);
        CHECK_EQ(mismatches(kinds[i], target.draw(point_sampled(handles[i])), decoded(t[i]), 16, 16), 0u);
    }

    // Packs on, waiting for the index.
    const auto packs_on = [&] {
        REQUIRE_EQ(sl_render_set_texture_packs(1), SL_OK);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (sl_texture_get_pack_generation() == 0 && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        REQUIRE(sl_texture_get_pack_generation() != 0);
    };
    // Draws each until `replaced` replacements are handed over, then checks each samples its replacement and kept
    // its handle.
    const auto replaced_by = [&](uint64_t replaced) {
        sl_gx_texture_cache_frame(cache);
        const auto loaded = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < loaded) {
            for (const sl_gx_texture& each : t)
                target.draw(point_sampled(sl_gx_texture_cache_get(cache, &each, 1)));
            if (sl_render_stats s{}; sl_render_get_stats(&s), s.pack_textures_replaced == replaced)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        sl_render_stats s{};
        sl_render_get_stats(&s);
        CHECK_EQ(s.pack_textures_made, replaced);
        CHECK_EQ(s.pack_textures_found, replaced);
        CHECK_EQ(s.pack_textures_replaced, replaced);
        CHECK_EQ(s.pack_loads_refused, 0u);
        for (int i = 0; i < count; ++i) {
            const sl_texture texture = sl_gx_texture_cache_get(cache, &t[i], 1);
            CHECK_EQ(texture.id, handles[i].id);
            CHECK_EQ(mismatches(kinds[i], target.draw(point_sampled(texture)), replacements[i].texels, size, size), 0u);
        }
    };
    // Packs off: each samples as it decodes from the first frame after, on its own handle.
    const auto decoded_again = [&] {
        REQUIRE_EQ(sl_render_set_texture_packs(0), SL_OK);
        sl_gx_texture_cache_frame(cache);
        for (int i = 0; i < count; ++i) {
            const sl_texture texture = sl_gx_texture_cache_get(cache, &t[i], 1);
            CHECK_EQ(texture.id, handles[i].id);
            CHECK_EQ(mismatches(kinds[i], target.draw(point_sampled(texture)), decoded(t[i]), 16, 16), 0u);
        }
    };

    // A copy target made with the first's entry: never replaced, it samples its own texels.
    packs_on();
    const std::vector<uint8_t> own = bytes.take(size_t{16} * 16 * 4);
    sl_texture_desc copy{};
    copy.width = copy.height = 16;
    copy.format = SL_TEXTURE_RGBA8;
    copy.flags = SL_TEXTURE_COPY_TARGET;
    copy.data = own.data();
    const std::string first = pack_name(t[0]);
    const char* names[1] = {first.c_str()};
    copy.pack = sl_texture_pack_find(names, 1);
    CHECK(copy.pack != 0);
    const sl_texture copy_target = sl_texture_create(&copy);
    REQUIRE(copy_target.id != 0);

    // Packs on: each, made before, is given its entry when the cache finds it again, keeping its handle, and once
    // its replacement is loaded samples it.
    replaced_by(count);
    CHECK_EQ(mismatches("copy target", target.draw(point_sampled(copy_target)), own, 16, 16), 0u);

    // Off, and on again: decoded, then replaced again.
    decoded_again();
    packs_on();
    replaced_by(2 * count);
    decoded_again();
    sl_texture_release(copy_target);
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gpu gx textures: emu64's tiles sample their texels, through palettes loaded in the host's byte order") {
    Library library;
    Target target;
    sl_emu64_textures* textures = sl_emu64_textures_create();
    REQUIRE(textures != nullptr);
    sl_texture_binding b;

    // emu64_init's black texture: I8 texels of 0x88, in every channel.
    REQUIRE_EQ(sl_emu64_bind_tile(textures, 4, &b), 1);
    const std::vector<uint8_t> gray(8 * 4 * 4, 0x88);
    CHECK_EQ(mismatches("black texture", target.draw(b), gray, 8, 4), 0u);

    Bytes bytes(0xe6464);
    std::vector<uint16_t> entries(256);
    for (uint16_t& e : entries)
        e = static_cast<uint16_t>(bytes.next() << 8 | bytes.next());
    REQUIRE_EQ(sl_emu64_load_palette(textures, 11, entries.data(), 256), 1);
    const std::vector<uint8_t> be = big_endian(entries);

    struct Case {
        const char* name;
        sl_gx_texture_format format;
        uint32_t palette_entries;
    };
    const Case cases[] = {
        {"CI4 tile", SL_GX_TF_CI4, 16}, {"CI8 tile", SL_GX_TF_CI8, 256}, {"RGB5A3 tile", SL_GX_TF_RGB5A3, 0}};
    for (const Case& c : cases) {
        const std::vector<uint8_t> texels = bytes.take(sl_gx_texture_size(c.format, 32, 16));
        const sl_emu64_tile tile{texels.data(), 32, 16, c.format, SL_GX_CLAMP, SL_GX_CLAMP, 11, 1};
        REQUIRE_EQ(sl_emu64_set_tile(textures, 2, &tile), 1);
        REQUIRE_EQ(sl_emu64_bind_tile(textures, 2, &b), 1);
        sl_gx_texture t{};
        t.format = c.format;
        t.width = 32;
        t.height = 16;
        t.data = texels.data();
        t.size = texels.size();
        if (c.palette_entries) {
            t.tlut = be.data();
            t.tlut_format = SL_GX_TL_RGB5A3;
            t.tlut_count = c.palette_entries;
        }
        CHECK_EQ(mismatches(c.name, target.draw(b), decoded(t), 32, 16), 0u);
    }
    sl_emu64_textures_destroy(textures);
}

TEST_CASE("gpu gx textures: generated levels, anisotropy and a LOD bias draw a leaning plane by their rules, and with "
          "all three off as before") {
    Library library;
    Plane plane;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    // 64 x 64, red changing every texel, green every 2 and blue every 4.
    const uint32_t side = 64;
    const std::vector<uint8_t> texels = checkers(side, 0, 252, {1, 2, 4});
    const std::vector<uint8_t> gx = gx_rgba8(texels, side);
    sl_gx_texture t{};
    t.format = SL_GX_TF_RGBA8;
    t.width = t.height = side;
    t.data = gx.data();
    t.size = gx.size();
    REQUIRE(decoded(t) == texels);
    const sl_texture game = sl_gx_texture_cache_get(cache, &t, 1);
    REQUIRE(game.id != 0);
    // The same texels with their levels made by the test.
    const sl_texture reference = mean_texture(texels, side);
    const sl_texture_binding linear = game_sampled(game, SL_GX_LINEAR, SL_GX_LINEAR);
    const sl_texture_binding nearest = game_sampled(game, SL_GX_NEAR, SL_GX_LINEAR);
    const sl_texture_binding both_nearest = game_sampled(game, SL_GX_NEAR, SL_GX_NEAR);
    const sl_texture_binding reference_linear = every_level(reference, SL_FILTER_LINEAR);
    const sl_texture_binding reference_nearest = every_level(reference, SL_FILTER_NEAREST);
    const auto mipmapped = [] {
        sl_render_stats s{};
        sl_render_get_stats(&s);
        return s.mipmapped;
    };

    // All three off.
    const std::vector<uint8_t> off_linear = plane.settled(linear);
    const std::vector<uint8_t> off_nearest = plane.settled(nearest);
    const std::vector<uint8_t> off_both_nearest = plane.settled(both_nearest);
    const std::vector<uint8_t> off_reference = plane.settled(reference_linear);
    const std::vector<uint8_t> off_reference_nearest = plane.settled(reference_nearest);
    CHECK_EQ(mipmapped(), 0u);

    // Levels: the texture's, made by the GPU's blit, sample as the test's by the mean; a draw that minifies by nearest
    // samples the texture itself.
    REQUIRE_EQ(sl_render_set_mipmaps(1), SL_OK);
    const std::vector<uint8_t> on_linear = plane.settled(linear);
    CHECK_EQ(mipmapped(), 1u);
    CHECK_EQ(differing(on_linear, off_reference, 1), 0u);
    CHECK(differing(on_linear, off_linear, 1, far_first, far_last) > 0);
    CHECK_EQ(differing(plane.settled(nearest), off_nearest, 0), 0u);
    // Off, and on again: the levels made again.
    REQUIRE_EQ(sl_render_set_mipmaps(0), SL_OK);
    CHECK_EQ(differing(plane.settled(linear), off_linear, 0), 0u);
    REQUIRE_EQ(sl_render_set_mipmaps(1), SL_OK);
    CHECK_EQ(differing(plane.settled(linear), on_linear, 0), 0u);
    CHECK_EQ(mipmapped(), 2u);
    REQUIRE_EQ(sl_render_set_mipmaps(0), SL_OK);

    // Anisotropy at 16x: the far part sharper, a sampler with both filters nearest as it was.
    REQUIRE_EQ(sl_render_set_anisotropy(16), SL_OK);
    CHECK(differing(plane.settled(reference_linear), off_reference, 1, far_first, far_last) > 0);
    CHECK(differing(plane.settled(linear), off_linear, 1, far_first, far_last) > 0);
    CHECK_EQ(differing(plane.settled(both_nearest), off_both_nearest, 0), 0u);
    CHECK_EQ(differing(plane.settled(reference_nearest), off_reference_nearest, 0), 0u);
    REQUIRE_EQ(sl_render_set_anisotropy(0), SL_OK);

    // A bias of a level, 100 hundredths: the picture of the game's own bias of 1.
    REQUIRE_EQ(sl_render_set_lod_bias(1), SL_OK);
    const std::vector<uint8_t> biased = plane.settled(reference_linear);
    REQUIRE_EQ(sl_render_set_lod_bias(0), SL_OK);
    CHECK_EQ(differing(biased, plane.settled(every_level(reference, SL_FILTER_LINEAR, 1)), 0), 0u);
    CHECK(differing(biased, off_reference, 1) > 0);

    // All three off again: as before.
    CHECK_EQ(differing(plane.settled(linear), off_linear, 0), 0u);
    CHECK_EQ(differing(plane.settled(nearest), off_nearest, 0), 0u);
    CHECK_EQ(differing(plane.settled(reference_linear), off_reference, 0), 0u);
    sl_texture_release(reference);
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gpu gx textures: a CMPR texture of one level is drawn with levels the GPU makes of its texels, and without "
          "them as before") {
    Library library;
    Plane plane;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    const uint32_t side = 64;
    const std::vector<uint8_t> blocks = cmpr_checkers(side);
    sl_gx_texture t{};
    t.format = SL_GX_TF_CMPR;
    t.width = t.height = side;
    t.data = blocks.data();
    t.size = blocks.size();
    const std::vector<uint8_t> texels = decoded(t);
    REQUIRE_EQ(texels.size(), size_t{side} * side * 4);
    // Its first texels: red by turns; and green and blue from 0 in the first block.
    CHECK_EQ(texels[0], 0u);
    CHECK_EQ(texels[4], 198u);
    CHECK_EQ(texels[4 * 4 + 1], 130u);
    CHECK_EQ(texels[8 * 4 + 2], 198u);
    const sl_texture game = sl_gx_texture_cache_get(cache, &t, 1);
    REQUIRE(game.id != 0);
    // The same texels, uncompressed, with their levels made by the test.
    const sl_texture reference = mean_texture(texels, side);
    const sl_texture_binding linear = game_sampled(game, SL_GX_LINEAR, SL_GX_LINEAR);
    const sl_texture_binding nearest = game_sampled(game, SL_GX_NEAR, SL_GX_LINEAR);
    const auto mipmapped = [] {
        sl_render_stats s{};
        sl_render_get_stats(&s);
        return s.mipmapped;
    };

    // Off: its one level.
    const std::vector<uint8_t> off_linear = plane.settled(linear);
    const std::vector<uint8_t> off_nearest = plane.settled(nearest);
    const std::vector<uint8_t> off_reference = plane.settled(every_level(reference, SL_FILTER_LINEAR));
    CHECK_EQ(mipmapped(), 0u);

    // On: its levels sample as the test's by the mean; a draw that minifies by nearest samples the texture itself.
    REQUIRE_EQ(sl_render_set_mipmaps(1), SL_OK);
    const std::vector<uint8_t> on_linear = plane.settled(linear);
    CHECK_EQ(mipmapped(), 1u);
    int most = 0;
    CHECK_EQ(differing(on_linear, off_reference, 1, 0, size, &most), 0u);
    std::fprintf(stderr, "  the CMPR texture's made levels drawn: %d at most from the mean's\n", most);
    CHECK(differing(on_linear, off_linear, 1, far_first, far_last) > 0);
    CHECK_EQ(differing(plane.settled(nearest), off_nearest, 0), 0u);

    // Off again: as before.
    REQUIRE_EQ(sl_render_set_mipmaps(0), SL_OK);
    CHECK_EQ(differing(plane.settled(linear), off_linear, 0), 0u);
    CHECK_EQ(differing(plane.settled(nearest), off_nearest, 0), 0u);
    sl_texture_release(reference);
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gpu gx textures: a pack's BC7 replacement of one level is drawn with the levels its load made, and by "
          "nearest as without them") {
    const sonar::test::TempDir dir("gpu_gx_texture_levels");
    const std::string root = dir.str();
    Library library("GAFE01", root.c_str());
    Plane plane;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);

    // A 16 x 16 texture replaced by 64 x 64 texels, a grey checkerboard of 4 x 4 squares, one color a BC7 block, so
    // each made level is a checkerboard of two colors, or one, as BC7 holds exactly.
    Bytes bytes(0x1e7e15);
    const std::vector<uint8_t> texels = bytes.take(sl_gx_texture_size(SL_GX_TF_RGBA8, 16, 16));
    sl_gx_texture t{};
    t.format = SL_GX_TF_RGBA8;
    t.width = t.height = 16;
    t.data = texels.data();
    t.size = texels.size();
    const std::vector<uint8_t> replacement = checkers(size, 1, 253, {4, 4, 4});
    std::string blocks;
    for (uint32_t by = 0; by < size; by += 4)
        for (uint32_t bx = 0; bx < size; bx += 4)
            bc7_solid(&replacement[(size_t{by} * size + bx) * 4], &blocks);
    sonar::test::DdsFile f;
    f.width = f.height = size;
    f.fourcc = sonar::test::dds_fourcc("DX10");
    f.dxgi = 98;
    f.texels = blocks;
    sonar::test::write_host_file(dir / ("textures/GAFE01/" + pack_name(t) + ".dds").c_str(), f.bytes());
    const sl_texture reference = mean_texture(replacement, size);

    const sl_texture game = sl_gx_texture_cache_get(cache, &t, 1);
    REQUIRE(game.id != 0);
    REQUIRE_EQ(sl_render_set_texture_packs(1), SL_OK);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (sl_texture_get_pack_generation() == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(sl_texture_get_pack_generation() != 0);
    // Draws the texture as the cache finds it again until its replacement is handed over `replaced` times, `made`
    // of them given levels and handed those after; with present false, submits its frames without a present.
    const auto loaded = [&](uint64_t replaced, uint64_t made, bool present = true) {
        sl_render_stats s{};
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < until) {
            sl_gx_texture_cache_frame(cache);
            const sl_texture found = sl_gx_texture_cache_get(cache, &t, 1);
            CHECK_EQ(found.id, game.id);
            plane.draw(game_sampled(found, SL_GX_LINEAR, SL_GX_LINEAR), present);
            sl_render_get_stats(&s);
            if (s.pack_textures_replaced == replaced && s.pack_mipmapped == made && s.pack_levels_replaced == made)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK_EQ(s.pack_textures_replaced, replaced);
        CHECK_EQ(s.pack_mipmapped, made);
        CHECK_EQ(s.pack_levels_replaced, made);
        CHECK_EQ(s.pack_loads_refused, 0u);
    };
    const sl_texture_binding linear = game_sampled(game, SL_GX_LINEAR, SL_GX_LINEAR);
    const sl_texture_binding nearest = game_sampled(game, SL_GX_NEAR, SL_GX_LINEAR);

    // Without levels.
    loaded(1, 0);
    const std::vector<uint8_t> one_level = plane.settled(linear);
    const std::vector<uint8_t> one_level_nearest = plane.settled(nearest);

    // With them, loaded again, at a present: its file's level and then its made levels handed over before the next
    // present, where the later takes the earlier's place. As the test's by the mean, past the encoder's error; by
    // nearest, the same first level.
    REQUIRE_EQ(sl_render_set_mipmaps(1), SL_OK);
    plane.draw(linear);
    loaded(2, 1, false);
    const std::vector<uint8_t> levels = plane.settled(linear);
    int most = 0;
    CHECK_EQ(differing(levels, plane.settled(every_level(reference, SL_FILTER_LINEAR)), 1, 0, size, &most), 0u);
    std::fprintf(stderr, "  the pack's made levels drawn: %d at most from the mean's\n", most);
    CHECK(differing(levels, one_level, 1, far_first, far_last) > 0);
    CHECK_EQ(differing(plane.settled(nearest), one_level_nearest, 0), 0u);

    // Off: loaded again without them.
    REQUIRE_EQ(sl_render_set_mipmaps(0), SL_OK);
    loaded(3, 1);
    CHECK_EQ(differing(plane.settled(linear), one_level, 0), 0u);
    sl_texture_release(reference);
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gpu gx texture cache: GPU sink retains intermittent CI textures past 30 frames without thrashing") {
    Library library;
    sl_render_texture_caps caps{};
    sl_render_get_texture_caps(&caps);
    CHECK(caps.cache_frames_kept >= 1800u);

    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    Bytes bytes(42);
    const std::vector<uint8_t> indices = bytes.take(sl_gx_texture_size(SL_GX_TF_CI8, 16, 16));
    const std::vector<uint8_t> tlut = bytes.take(256u * 2u);
    sl_gx_texture ci{};
    ci.format = SL_GX_TF_CI8;
    ci.width = 16;
    ci.height = 16;
    ci.data = indices.data();
    ci.size = indices.size();
    ci.tlut = tlut.data();
    ci.tlut_format = SL_GX_TL_RGB5A3;
    ci.tlut_count = 256;

    const sl_texture first = sl_gx_texture_cache_get(cache, &ci, 1);
    REQUIRE(first.id != 0);
    for (int i = 0; i < 120; ++i)
        sl_gx_texture_cache_frame(cache);
    const sl_texture again = sl_gx_texture_cache_get(cache, &ci, 1);
    CHECK_EQ(again.id, first.id);
    sl_gx_texture_cache_destroy(cache);
}
