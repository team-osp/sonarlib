// SPDX-License-Identifier: GPL-3.0-or-later
// emu64's textures: the black texture emu64_init leaves in every tile, tiles bound by content without mipmaps,
// linear or point sampled with emu64's wrap modes, palettes copied when they load, texels read again after a change
// and at each frame, textures released after 30 frames unbound, and what the kit refuses. Native textures are made
// through the null sink's render module, which shows only which content makes which texture: the texels a texture
// decodes to are checked on the GPU tier (tests/gpu/emu64_texture_test.cpp). Expected values come from emu64.c in
// the Animal Crossing decompilation.
#include <sonar/dev/alloc.h>
#include <sonar/dev/render.h>
#include <sonar/base/alloc.h>
#include <sonar/sonar.h>

#include "texture.h"

#include "sl_test.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" int sl_test_emu64_texture_c(void);

namespace {

// emu64_init's black texture: 8 x 4 I8 texels of 0x88.
const uint8_t black[32] = {0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                           0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                           0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88};

// sl_init and the null sink's render module for one test case; sl_shutdown at its end.
class Library {
  public:
    Library() {
        sl_init_desc init{};
        init.app_name = "kit-emu64-test";
        init.log_level = SL_LOG_ERROR;
        init.flags = SL_INIT_NO_LOG_FILE;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        REQUIRE_EQ(sl_render_init(nullptr), SL_OK);
    }
    ~Library() { sl_shutdown(); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
};

// Textures alive and not released.
uint32_t kept() {
    sl_render_stats s{};
    sl_render_get_stats(&s);
    return s.textures - s.pending_releases;
}

// Textures for one test case, destroyed at its end.
class Tiles {
  public:
    Tiles() : t(sl_emu64_textures_create()) { REQUIRE(t != nullptr); }
    ~Tiles() { sl_emu64_textures_destroy(t); }
    Tiles(const Tiles&) = delete;
    Tiles& operator=(const Tiles&) = delete;

    int set(uint32_t tile, const void* texels, uint32_t width, uint32_t height, uint32_t format, uint32_t palette = 0,
            int nearest = 0) {
        const sl_emu64_tile d{texels, width, height, format, SL_GX_CLAMP, SL_GX_CLAMP, palette, nearest};
        return sl_emu64_set_tile(t, tile, &d);
    }
    sl_texture_binding bind(uint32_t tile) {
        sl_texture_binding b;
        sl_emu64_bind_tile(t, tile, &b);
        return b;
    }
    uint32_t bound(uint32_t tile) { return bind(tile).texture.id; }

    sl_emu64_textures* t;
};

// An allocator that fails once its budget of allocations is spent.
std::atomic<int> budget{0};

void* budget_alloc(void*, size_t size, size_t align) {
    if (budget.fetch_sub(1) <= 0)
        return nullptr;
    const sl_allocator* system = sl_allocator_system();
    return system->alloc(system->user, size, align);
}

void budget_free(void*, void* ptr, size_t size, size_t align) {
    const sl_allocator* system = sl_allocator_system();
    system->free(system->user, ptr, size, align);
}

const sl_allocator budgeted{budget_alloc, budget_free, nullptr};

std::vector<uint16_t> palette(uint32_t count, uint16_t base) {
    std::vector<uint16_t> p(count);
    for (uint32_t i = 0; i < count; ++i)
        p[i] = static_cast<uint16_t>(base + i);
    return p;
}

} // namespace

TEST_CASE("kit emu64: every tile starts as emu64_init's black texture, clamped and linear") {
    Library library;
    Tiles tiles;
    const sl_texture_binding first = tiles.bind(0);
    CHECK(first.texture.id != 0);
    CHECK_EQ(first.sampler.wrap_u, SL_WRAP_CLAMP);
    CHECK_EQ(first.sampler.wrap_v, SL_WRAP_CLAMP);
    CHECK_EQ(first.sampler.min_filter, SL_FILTER_LINEAR);
    CHECK_EQ(first.sampler.mag_filter, SL_FILTER_LINEAR);
    CHECK_EQ(first.sampler.max_lod, 0.0f);
    for (uint32_t tile = 1; tile < SL_EMU64_TILES; ++tile)
        CHECK_EQ(tiles.bound(tile), first.texture.id);
    // The same content given as a tile is the same texture.
    uint8_t copy[32];
    std::memcpy(copy, black, 32);
    REQUIRE_EQ(tiles.set(3, copy, 8, 4, SL_GX_TF_I8), 1);
    CHECK_EQ(tiles.bound(3), first.texture.id);
    CHECK_EQ(kept(), 1u);
}

TEST_CASE("kit emu64: a tile is one level, even one whose sides halve") {
    Library library;
    Tiles tiles;
    // Room for a 32 x 32 I8 texture's levels: a mipmapped tile would read past its first 1024 bytes.
    std::vector<uint8_t> texels(1024 + 256 + 64 + 16, 0x40);
    const sl_emu64_tile d{texels.data(), 32, 32, SL_GX_TF_I8, SL_GX_REPEAT, SL_GX_MIRROR, 0, 0};
    REQUIRE_EQ(sl_emu64_set_tile(tiles.t, 0, &d), 1);
    const sl_texture_binding b = tiles.bind(0);
    CHECK(b.texture.id != 0);
    CHECK_EQ(b.sampler.wrap_u, SL_WRAP_REPEAT);
    CHECK_EQ(b.sampler.wrap_v, SL_WRAP_MIRROR);
    CHECK_EQ(b.sampler.min_filter, SL_FILTER_LINEAR);
    CHECK_EQ(b.sampler.mip_filter, SL_FILTER_NEAREST);
    CHECK_EQ(b.sampler.max_lod, 0.0f);
    texels[1024] = 0;
    sl_emu64_textures_frame(tiles.t);
    CHECK_EQ(tiles.bound(0), b.texture.id);
    texels[1023] = 0;
    sl_emu64_textures_frame(tiles.t);
    CHECK(tiles.bound(0) != b.texture.id);
}

TEST_CASE("kit emu64: point sampling is nearest both ways, and wrap mode 3 repeats") {
    Library library;
    Tiles tiles;
    const sl_emu64_tile d{black, 8, 4, SL_GX_TF_I8, SL_GX_MIRROR, 3, 0, 1};
    REQUIRE_EQ(sl_emu64_set_tile(tiles.t, 3, &d), 1);
    sl_texture_binding b = tiles.bind(3);
    CHECK_EQ(b.sampler.min_filter, SL_FILTER_NEAREST);
    CHECK_EQ(b.sampler.mag_filter, SL_FILTER_NEAREST);
    CHECK_EQ(b.sampler.wrap_u, SL_WRAP_MIRROR);
    CHECK_EQ(b.sampler.wrap_v, SL_WRAP_REPEAT);
    CHECK_EQ(b.texture.id, tiles.bound(0)); // sampling is not content
    // Any value but 0 point samples.
    REQUIRE_EQ(tiles.set(3, black, 8, 4, SL_GX_TF_I8, 0, 7), 1);
    CHECK_EQ(tiles.bind(3).sampler.mag_filter, SL_FILTER_NEAREST);
}

TEST_CASE("kit emu64: a palette is copied when it loads, and a CI tile reads the entries its format indexes") {
    Library library;
    Tiles tiles;
    std::vector<uint16_t> p = palette(256, 0xA000);
    REQUIRE_EQ(sl_emu64_load_palette(tiles.t, 5, p.data(), 256), 1);
    std::vector<uint8_t> indices(32);
    for (uint32_t i = 0; i < 32; ++i)
        indices[i] = static_cast<uint8_t>(i * 7);
    REQUIRE_EQ(tiles.set(2, indices.data(), 8, 4, SL_GX_TF_CI8, 5), 1);
    const uint32_t with_p = tiles.bound(2);
    CHECK(with_p != 0);
    // The same entries in another palette are the same texture; the source changed after the load is not.
    REQUIRE_EQ(sl_emu64_load_palette(tiles.t, 9, p.data(), 256), 1);
    p[217] = 0;
    sl_emu64_textures_frame(tiles.t);
    REQUIRE_EQ(tiles.set(4, indices.data(), 8, 4, SL_GX_TF_CI8, 9), 1);
    CHECK_EQ(tiles.bound(4), with_p);
    CHECK_EQ(tiles.bound(2), with_p);
    // A load into the tile's palette is found at once; a load into another palette leaves it.
    REQUIRE_EQ(sl_emu64_load_palette(tiles.t, 5, p.data(), 256), 1);
    const uint32_t changed = tiles.bound(2);
    CHECK(changed != with_p);
    CHECK_EQ(tiles.bound(4), with_p);
    // A shorter load keeps the entries past its count: palette 9 is p's first 16 over the entries it held.
    REQUIRE_EQ(sl_emu64_load_palette(tiles.t, 9, p.data(), 16), 1);
    CHECK_EQ(tiles.bound(4), with_p); // entry 217 is past 16
    // Past 256 entries, the rest are not kept.
    const std::vector<uint16_t> more = palette(512, 0xA000);
    REQUIRE_EQ(sl_emu64_load_palette(tiles.t, 5, more.data(), 512), 1);
    CHECK_EQ(tiles.bound(2), with_p);

    // CI4 reads 16 entries: those past them are not its content.
    const uint8_t nibbles[32] = {0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF};
    REQUIRE_EQ(tiles.set(6, nibbles, 8, 8, SL_GX_TF_CI4, 5), 1);
    const uint32_t ci4 = tiles.bound(6);
    CHECK(ci4 != 0);
    std::vector<uint16_t> other = palette(256, 0xA000);
    other[16] = 0;
    REQUIRE_EQ(sl_emu64_load_palette(tiles.t, 5, other.data(), 256), 1);
    CHECK_EQ(tiles.bound(6), ci4);
    other[15] = 0;
    REQUIRE_EQ(sl_emu64_load_palette(tiles.t, 5, other.data(), 256), 1);
    CHECK(tiles.bound(6) != ci4);
    // A palette never loaded is zeros.
    const std::vector<uint16_t> zeros(16);
    REQUIRE_EQ(tiles.set(7, nibbles, 8, 8, SL_GX_TF_CI4, 12), 1);
    REQUIRE_EQ(tiles.set(1, nibbles, 8, 8, SL_GX_TF_CI4, 13), 1);
    REQUIRE_EQ(sl_emu64_load_palette(tiles.t, 13, zeros.data(), 16), 1);
    CHECK_EQ(tiles.bound(7), tiles.bound(1));
    CHECK_EQ(sl_emu64_load_palette(tiles.t, 13, nullptr, 0), 1);
}

TEST_CASE("kit emu64: a tile's texels are read again when it changes and at each frame, not before") {
    Library library;
    Tiles tiles;
    uint8_t a[32];
    std::memcpy(a, black, 32);
    REQUIRE_EQ(tiles.set(0, a, 8, 4, SL_GX_TF_I8), 1);
    const uint32_t first = tiles.bound(0);
    CHECK_EQ(first, tiles.bound(1));
    a[0] = 0;
    CHECK_EQ(tiles.bound(0), first);
    sl_emu64_textures_frame(tiles.t);
    const uint32_t changed = tiles.bound(0);
    CHECK(changed != first);
    a[0] = 0x88;
    CHECK_EQ(tiles.bound(0), changed);
    REQUIRE_EQ(tiles.set(0, a, 8, 4, SL_GX_TF_I8), 1); // set again, as emu64 does at each dirty tile
    CHECK_EQ(tiles.bound(0), first);
    // The same texels as another format or size are another texture.
    REQUIRE_EQ(tiles.set(0, a, 8, 4, SL_GX_TF_IA4), 1);
    const uint32_t ia4 = tiles.bound(0);
    REQUIRE_EQ(tiles.set(0, a, 4, 4, SL_GX_TF_I8), 1);
    const uint32_t small = tiles.bound(0);
    CHECK(ia4 != first);
    CHECK(small != first);
    CHECK(small != ia4);
    CHECK_EQ(kept(), 4u);
    CHECK_EQ(tiles.bound(1), first);
}

TEST_CASE("kit emu64: a texture no tile binds for cache_frames_kept frames is released") {
    Library library;
    sl_render_texture_caps caps{};
    sl_render_get_texture_caps(&caps);
    REQUIRE(caps.cache_frames_kept > 0u);
    const uint32_t keep = caps.cache_frames_kept;
    Tiles tiles;
    const uint32_t first = tiles.bound(0);
    for (uint32_t i = 0; i < keep; ++i)
        sl_emu64_textures_frame(tiles.t);
    CHECK_EQ(kept(), 1u);
    CHECK_EQ(tiles.bound(0), first);
    for (uint32_t i = 0; i < keep + 1u; ++i)
        sl_emu64_textures_frame(tiles.t);
    CHECK_EQ(kept(), 0u);
    const uint32_t again = tiles.bound(0);
    CHECK(again != 0);
    CHECK(again != first);
    for (uint32_t i = 0; i < keep + 1u; ++i) {
        sl_emu64_textures_frame(tiles.t);
        CHECK_EQ(tiles.bound(5), again);
    }
    CHECK_EQ(kept(), 1u);
    sl_emu64_textures_frame(nullptr);
}

TEST_CASE("kit emu64: a tile without texels or past 7 binds no texture, and its sampler") {
    Library library;
    Tiles tiles;
    REQUIRE_EQ(tiles.set(0, nullptr, 8, 4, SL_GX_TF_I8, 0, 1), 1);
    sl_texture_binding b;
    b.texture.id = 9;
    CHECK_EQ(sl_emu64_bind_tile(tiles.t, 0, &b), 0);
    CHECK_EQ(b.texture.id, 0u);
    CHECK_EQ(b.sampler.mag_filter, SL_FILTER_NEAREST);
    b.texture.id = 9;
    b.sampler.wrap_u = SL_WRAP_CLAMP;
    CHECK_EQ(sl_emu64_bind_tile(tiles.t, SL_EMU64_TILES, &b), 0);
    CHECK_EQ(b.texture.id, 0u);
    CHECK_EQ(b.sampler.wrap_u, SL_WRAP_REPEAT);
    CHECK_EQ(sl_emu64_bind_tile(nullptr, 0, &b), 0);
    CHECK_EQ(sl_emu64_bind_tile(nullptr, 0, nullptr), 0);
    CHECK_EQ(sl_emu64_bind_tile(tiles.t, 1, nullptr), 1);
}

TEST_CASE("kit emu64: with the render module stopped, a tile binds no texture") {
    Library library;
    sl_render_shutdown();
    Tiles tiles;
    sl_texture_binding b;
    CHECK_EQ(sl_emu64_bind_tile(tiles.t, 2, &b), 0);
    CHECK_EQ(b.texture.id, 0u);
    CHECK_EQ(b.sampler.min_filter, SL_FILTER_LINEAR);
    sl_emu64_textures_frame(tiles.t);
    CHECK_EQ(sl_emu64_bind_tile(tiles.t, 2, &b), 0);
}

TEST_CASE("kit emu64: textures that cannot get their memory are not made, and keep none") {
    const uint64_t before = sl_mem_stats().allocations;
    sl_emu64_textures* made = sl_emu64_textures_create();
    REQUIRE(made != nullptr);
    const auto needed = static_cast<int>(sl_mem_stats().allocations - before);
    sl_emu64_textures_destroy(made);
    const uint64_t live = sl_mem_stats().bytes_live;
    sl_mem_set_allocator(&budgeted);
    for (int n = 0; n <= needed; ++n) {
        budget = n;
        sl_emu64_textures* t = sl_emu64_textures_create();
        CHECK_EQ(t != nullptr, n == needed);
        sl_emu64_textures_destroy(t);
        CHECK_EQ(sl_mem_stats().bytes_live, live);
    }
    sl_mem_set_allocator(nullptr);
}

TEST_CASE("kit emu64: tiles and palettes the kit refuses change nothing") {
    Library library;
    Tiles tiles;
    const std::vector<uint8_t> texels(64, 0x11);
    const sl_texture_binding before = tiles.bind(0);
    const uint32_t black_texture = before.texture.id;
    const auto refused = [&](sl_emu64_tile d) { CHECK_EQ(sl_emu64_set_tile(tiles.t, 0, &d), 0); };
    const sl_emu64_tile good{texels.data(), 8, 8, SL_GX_TF_I4, SL_GX_REPEAT, SL_GX_REPEAT, 0, 1};
    sl_emu64_tile d = good;
    d.width = 0;
    refused(d);
    d = good;
    d.height = 1025;
    refused(d);
    for (uint32_t format : {7u, 0xBu, 0xCu, 0xDu, 0xFu, 0x20u}) {
        d = good;
        d.format = format;
        refused(d);
    }
    d = good;
    d.wrap_s = 4;
    refused(d);
    d = good;
    d.wrap_t = 4;
    refused(d);
    d = good;
    d.format = SL_GX_TF_CI4;
    d.palette = SL_EMU64_PALETTES;
    refused(d);
    CHECK_EQ(sl_emu64_set_tile(tiles.t, SL_EMU64_TILES, &good), 0);
    CHECK_EQ(sl_emu64_set_tile(tiles.t, 0, nullptr), 0);
    CHECK_EQ(sl_emu64_set_tile(nullptr, 0, &good), 0);
    const std::vector<uint16_t> p(16, 0x4000);
    CHECK_EQ(sl_emu64_load_palette(tiles.t, SL_EMU64_PALETTES, p.data(), 16), 0);
    CHECK_EQ(sl_emu64_load_palette(tiles.t, 6, nullptr, 16), 0);
    CHECK_EQ(sl_emu64_load_palette(nullptr, 6, p.data(), 16), 0);
    const sl_texture_binding after = tiles.bind(0);
    CHECK_EQ(after.texture.id, black_texture);
    CHECK_EQ(after.sampler.wrap_u, SL_WRAP_CLAMP);
    CHECK_EQ(after.sampler.min_filter, SL_FILTER_LINEAR);
    // The edges are tiles the kit takes: tile 7, 1024 a side, palette 15, wrap 3, and a non-CI format's palette.
    const std::vector<uint8_t> big(1024 * 1024 / 2);
    const sl_emu64_tile edges{big.data(), 1024, 1024, SL_GX_TF_CI4, 3, 3, SL_EMU64_PALETTES - 1, 0};
    CHECK_EQ(sl_emu64_set_tile(tiles.t, SL_EMU64_TILES - 1, &edges), 1);
    d = good;
    d.palette = 99;
    CHECK_EQ(sl_emu64_set_tile(tiles.t, 0, &d), 1);
    CHECK_EQ(sl_emu64_load_palette(tiles.t, SL_EMU64_PALETTES - 1, p.data(), 16), 1);
}

TEST_CASE("kit emu64: the textures header compiles as C") { CHECK_EQ(sl_test_emu64_texture_c(), 0); }
