// SPDX-License-Identifier: GPL-3.0-or-later
// GX textures as native textures: the samplers GX's sampling maps to, one native texture per content of a texture's
// levels and palette, the levels a texture takes, the hashed call's texture the plain call's, and textures released
// after 30 frames unfound, found again by either call after others are released, and textures made ahead held until
// their texels change; and Dolphin's texture pack names, and
// textures given a pack's entries, at their make or when found again; and textures given their names while the scene's
// classes are wanted, at their make or when found again. Native textures are made through the null sink's render
// module.
#include "pack_name.hpp"

#include <sonar/dev/render.h>
#include <sonar/hash.h>
#include <sonar/fs.h>
#include <sonar/fmt/gx/texture_cache.h>
#include <sonar/sonar.h>

#include "fs_test_util.hpp"
#include "sl_test.hpp"
#include "texture_pack_files.hpp"

#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

extern "C" int sl_test_gx_texture_cache_c(void);

namespace {

// An 8 x 4 I8 texture, every texel 0x88.
const uint8_t black[32] = {0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                           0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                           0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88};

// sl_init and the null sink's render module for one test case, with a game's ID and the file system's user
// directory when given; sl_shutdown at its end.
class Library {
  public:
    explicit Library(const char* game_id = nullptr, const char* user_root = nullptr) {
        sl_init_desc init{};
        init.app_name = "fmt-gx-texture-cache-test";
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
        REQUIRE_EQ(sl_render_init(nullptr), SL_OK);
    }
    ~Library() { sl_shutdown(); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
};

sl_render_stats stats() {
    sl_render_stats s{};
    sl_render_get_stats(&s);
    return s;
}

// Textures alive and not released.
uint32_t kept() {
    const sl_render_stats s = stats();
    return s.textures - s.pending_releases;
}

sl_gx_texture i8(const void* data, uint32_t width, uint32_t height) {
    sl_gx_texture t{};
    t.format = SL_GX_TF_I8;
    t.width = width;
    t.height = height;
    t.data = data;
    t.size = sl_gx_texture_size(SL_GX_TF_I8, width, height);
    return t;
}

// n bytes, byte i being i * 37 + 11.
std::vector<uint8_t> pattern(size_t n) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = static_cast<uint8_t>(i * 37 + 11);
    return v;
}

// A palette of n entries, byte j being j * 13 + 5.
std::vector<uint8_t> palette(uint32_t n) {
    std::vector<uint8_t> v(size_t{2} * n);
    for (size_t j = 0; j < v.size(); ++j)
        v[j] = static_cast<uint8_t>(j * 13 + 5);
    return v;
}

// XXH64 of the bytes as Dolphin's names write it.
std::string hex(const void* data, size_t size) {
    char s[17];
    std::snprintf(s, sizeof s, "%016" PRIx64, sl_hash_xxh64(data, size, 0));
    return s;
}

sonar::gx::PackNames names_of(const sl_gx_texture& t, bool levels = false) {
    sonar::gx::PackNames names{};
    CHECK(sonar::gx::pack_names(t, levels, &names));
    for (uint32_t i = 0; i < sonar::gx::PackNames::count; ++i)
        CHECK(names.list[i] == names.names[i]);
    return names;
}

void submit() {
    sl_frame* f = sl_frame_begin();
    REQUIRE(f);
    REQUIRE_EQ(sl_frame_submit(f), SL_OK);
}

// Turns the texture packs on and waits for their index.
void packs_on() {
    REQUIRE_EQ(sl_render_set_texture_packs(1), SL_OK);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (sl_texture_get_pack_generation() == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(sl_texture_get_pack_generation() != 0);
}

// Shows every class at a case's end, however it ends: the hidden classes, and with them the classes wanted, are the
// process's.
class ShowAll {
  public:
    ShowAll() = default;
    ~ShowAll() { sl_render_set_hidden_classes(0); }
    ShowAll(const ShowAll&) = delete;
    ShowAll& operator=(const ShowAll&) = delete;
};

// Hides the HUD, so the scene's classes are wanted, and submits frames until the rule files' rules are loaded: the
// names generation then, not 0.
uint32_t classes_on(uint32_t rules) {
    sl_render_set_hidden_classes(1u << SL_DRAW_CLASS_HUD);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (stats().classes_rules != rules && std::chrono::steady_clock::now() < deadline) {
        submit();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE_EQ(stats().classes_rules, rules);
    const uint32_t generation = sl_texture_get_names_generation();
    REQUIRE(generation != 0);
    return generation;
}

// Shows every class: from the next frame submitted, classes are not wanted.
void classes_off() {
    sl_render_set_hidden_classes(0);
    submit();
    REQUIRE_EQ(sl_texture_get_names_generation(), 0u);
}

// The textures given names (sl_texture_set_names) since sl_init.
uint64_t named() { return stats().classes_textures_named; }

} // namespace

TEST_CASE("gx texture cache: GX's sampling maps to a native sampler as the GX front end maps it") {
    sl_gx_texmap m{};
    m.min_lod = 0.5f;
    m.max_lod = 7.25f;
    m.lod_bias = -1.5f;
    const struct {
        uint8_t min;
        sl_filter min_filter, mip_filter;
    } filters[6] = {{SL_GX_NEAR, SL_FILTER_NEAREST, SL_FILTER_NEAREST},
                    {SL_GX_LINEAR, SL_FILTER_LINEAR, SL_FILTER_NEAREST},
                    {SL_GX_NEAR_MIP_NEAR, SL_FILTER_NEAREST, SL_FILTER_NEAREST},
                    {SL_GX_LIN_MIP_NEAR, SL_FILTER_LINEAR, SL_FILTER_NEAREST},
                    {SL_GX_NEAR_MIP_LIN, SL_FILTER_NEAREST, SL_FILTER_LINEAR},
                    {SL_GX_LIN_MIP_LIN, SL_FILTER_LINEAR, SL_FILTER_LINEAR}};
    sl_sampler_desc s;
    for (const auto& f : filters) {
        m.min_filter = f.min;
        sl_gx_sampler(&m, &s);
        CHECK_EQ(s.min_filter, f.min_filter);
        CHECK_EQ(s.mip_filter, f.mip_filter);
        CHECK_EQ(s.mag_filter, SL_FILTER_NEAREST);
        CHECK_EQ(s.min_lod, 0.5f);
        CHECK_EQ(s.max_lod, 7.25f);
        CHECK_EQ(s.lod_bias, -1.5f);
    }
    m.mag_filter = SL_GX_LINEAR;
    sl_gx_sampler(&m, &s);
    CHECK_EQ(s.mag_filter, SL_FILTER_LINEAR);
    const sl_wrap wraps[4] = {SL_WRAP_CLAMP, SL_WRAP_REPEAT, SL_WRAP_MIRROR, SL_WRAP_REPEAT};
    for (uint8_t w = 0; w < 4; ++w) {
        m.wrap_s = w;
        m.wrap_t = static_cast<uint8_t>(3 - w);
        sl_gx_sampler(&m, &s);
        CHECK_EQ(s.wrap_u, wraps[w]);
        CHECK_EQ(s.wrap_v, wraps[3 - w]);
    }
    s.wrap_u = SL_WRAP_MIRROR;
    s.min_filter = SL_FILTER_NEAREST;
    s.max_lod = 3.0f;
    sl_gx_sampler(nullptr, &s);
    CHECK_EQ(s.wrap_u, SL_WRAP_REPEAT);
    CHECK_EQ(s.min_filter, SL_FILTER_LINEAR);
    CHECK_EQ(s.max_lod, 0.0f);
    sl_gx_sampler(&m, nullptr);
}

TEST_CASE("gx texture cache: one native texture for each content of the levels and palette") {
    Library library;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    uint8_t a[32], b[32];
    std::memcpy(a, black, 32);
    std::memcpy(b, black, 32);
    sl_gx_texture t = i8(a, 8, 4);
    const sl_texture first = sl_gx_texture_cache_get(cache, &t, 1);
    CHECK(first.id != 0);
    t.data = b; // the same texels elsewhere
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, first.id);
    CHECK_EQ(kept(), 1u);
    b[31] = 0;
    const sl_texture other = sl_gx_texture_cache_get(cache, &t, 1);
    CHECK(other.id != 0);
    CHECK(other.id != first.id);
    // The same texels as another format or size.
    t.data = a;
    t.format = SL_GX_TF_IA4;
    const sl_texture ia4 = sl_gx_texture_cache_get(cache, &t, 1);
    t = i8(a, 4, 4);
    const sl_texture small = sl_gx_texture_cache_get(cache, &t, 1);
    CHECK(ia4.id != 0);
    CHECK(small.id != 0);
    CHECK(ia4.id != first.id);
    CHECK(small.id != first.id);
    CHECK(small.id != ia4.id);
    CHECK_EQ(kept(), 4u);

    // A CI texture's palette is its content too: its entries and their format, wherever they are.
    const std::vector<uint8_t> indices(32, 1);
    std::vector<uint8_t> p(512), q(512);
    p[2] = 0x80;
    q[2] = 0x80;
    sl_gx_texture ci{};
    ci.format = SL_GX_TF_CI8;
    ci.width = 8;
    ci.height = 4;
    ci.data = indices.data();
    ci.size = 32;
    ci.tlut = p.data();
    ci.tlut_format = SL_GX_TL_RGB5A3;
    ci.tlut_count = 256;
    const sl_texture with_p = sl_gx_texture_cache_get(cache, &ci, 1);
    CHECK(with_p.id != 0);
    ci.tlut = q.data();
    CHECK_EQ(sl_gx_texture_cache_get(cache, &ci, 1).id, with_p.id);
    q[511] = 1; // an entry no index reads
    CHECK(sl_gx_texture_cache_get(cache, &ci, 1).id != with_p.id);
    ci.tlut = p.data();
    ci.tlut_format = SL_GX_TL_IA8;
    CHECK(sl_gx_texture_cache_get(cache, &ci, 1).id != with_p.id);
    // Without a palette, a CI texture does not decode.
    ci.tlut = nullptr;
    CHECK_EQ(sl_gx_texture_cache_get(cache, &ci, 1).id, 0u);
    CHECK_EQ(kept(), 7u);
    CHECK_EQ(stats().problems, 0u);
    sl_gx_texture_cache_destroy(cache);
    CHECK_EQ(kept(), 0u);
}

TEST_CASE("gx texture cache: a texture takes the levels that halve down to 1 x 1, of the first's format and palette") {
    Library library;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    std::vector<uint8_t> x(256, 0x10), y(256, 0x20);
    // Two levels: the second is part of the content.
    sl_gx_texture levels[2] = {i8(x.data(), 16, 8), i8(x.data() + 128, 8, 4)};
    const sl_texture one = sl_gx_texture_cache_get(cache, levels, 1);
    const sl_texture two = sl_gx_texture_cache_get(cache, levels, 2);
    levels[1].data = y.data();
    const sl_texture two_y = sl_gx_texture_cache_get(cache, levels, 2);
    CHECK(one.id != 0);
    CHECK(two.id != 0);
    CHECK(two.id != one.id);
    CHECK(two_y.id != two.id);
    CHECK(two_y.id != one.id);
    // A second level of another size, format or palette, or too short to decode, ends the texture at the first.
    levels[1] = i8(y.data(), 8, 8);
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, one.id);
    levels[1] = i8(y.data(), 4, 4);
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, one.id);
    levels[1] = i8(y.data(), 8, 4);
    levels[1].format = SL_GX_TF_I4;
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, one.id);
    levels[1] = i8(y.data(), 8, 4);
    levels[1].size = 31;
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, one.id);
    levels[1] = i8(y.data(), 8, 4);
    levels[1].tlut = y.data();
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, one.id);
    levels[1] = i8(nullptr, 8, 4);
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, one.id);
    CHECK_EQ(kept(), 3u);
    // The same palette is the same pointer, format and count: a second level that differs in one alone ends it.
    levels[0].tlut = y.data();
    levels[0].tlut_format = SL_GX_TL_IA8;
    levels[0].tlut_count = 16;
    const sl_texture paletted = sl_gx_texture_cache_get(cache, levels, 1);
    CHECK(paletted.id != 0);
    levels[1] = i8(x.data() + 128, 8, 4);
    levels[1].tlut = levels[0].tlut;
    levels[1].tlut_format = levels[0].tlut_format;
    levels[1].tlut_count = levels[0].tlut_count;
    CHECK(sl_gx_texture_cache_get(cache, levels, 2).id != paletted.id);
    levels[1].tlut_format = SL_GX_TL_RGB565;
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, paletted.id);
    levels[1].tlut_format = SL_GX_TL_IA8;
    levels[1].tlut_count = 256;
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, paletted.id);
    levels[0] = i8(x.data(), 16, 8);
    CHECK_EQ(kept(), 5u);

    // Levels go no further than 1 x 1, and no more than 11 are taken: a 1024 x 1 texture's 11 levels, given 12.
    std::vector<uint8_t> row(16384, 0x30);
    sl_gx_texture chain[12];
    size_t offset = 0;
    for (uint32_t n = 0; n < 12; ++n) {
        chain[n] = i8(row.data() + offset, n < 11 ? 1024u >> n : 1u, 1);
        offset += chain[n].size;
    }
    const sl_texture eleven = sl_gx_texture_cache_get(cache, chain, 11);
    CHECK(eleven.id != 0);
    CHECK_EQ(sl_gx_texture_cache_get(cache, chain, 12).id, eleven.id);
    CHECK(sl_gx_texture_cache_get(cache, chain, 10).id != eleven.id);
    // A tall texture's width reaches 1 first, and its levels go on until its height does too: 1 x 8 has 4.
    sl_gx_texture tall[5] = {i8(x.data(), 1, 8), i8(x.data(), 1, 4), i8(x.data(), 1, 2), i8(x.data(), 1, 1),
                             i8(x.data(), 1, 1)};
    const sl_texture four = sl_gx_texture_cache_get(cache, tall, 4);
    CHECK(four.id != 0);
    CHECK(sl_gx_texture_cache_get(cache, tall, 3).id != four.id);
    CHECK_EQ(sl_gx_texture_cache_get(cache, tall, 5).id, four.id);
    sl_gx_texture square[2] = {i8(x.data(), 1, 1), i8(y.data(), 1, 1)};
    const sl_texture texel = sl_gx_texture_cache_get(cache, square, 1);
    CHECK(texel.id != 0);
    CHECK_EQ(sl_gx_texture_cache_get(cache, square, 2).id, texel.id);
    CHECK_EQ(stats().problems, 0u);

    // A first level that does not decode, or nothing to take, is no texture.
    levels[0] = i8(x.data(), 16, 8);
    levels[0].format = static_cast<sl_gx_texture_format>(7);
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 2).id, 0u);
    levels[0] = i8(x.data(), 16, 8);
    CHECK_EQ(sl_gx_texture_cache_get(cache, levels, 0).id, 0u);
    CHECK_EQ(sl_gx_texture_cache_get(cache, nullptr, 1).id, 0u);
    CHECK_EQ(sl_gx_texture_cache_get(nullptr, levels, 1).id, 0u);
    sl_gx_texture_cache_destroy(cache);
    sl_gx_texture_cache_destroy(nullptr);
}

TEST_CASE("gx texture cache: a level asked for with its texels' hash is the texture asked for without it") {
    Library library;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    uint8_t a[32];
    std::memcpy(a, black, 32);
    const sl_gx_texture t = i8(a, 8, 4);
    const uint64_t hash = sl_hash_xxh3(a, 32, 0);
    // Plain first, then hashed; and hashed first, then plain, for other texels.
    const sl_texture plain = sl_gx_texture_cache_get(cache, &t, 1);
    REQUIRE(plain.id != 0);
    CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, &t, hash).id, plain.id);
    a[0] = 0x11;
    const uint64_t changed = sl_hash_xxh3(a, 32, 0);
    const sl_texture hashed = sl_gx_texture_cache_get_hashed(cache, &t, changed);
    CHECK(hashed.id != 0);
    CHECK(hashed.id != plain.id);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, hashed.id);
    CHECK_EQ(kept(), 2u);
    // The hash is trusted: the old hash finds the old texture whatever the texels are now, and a hash no texels have
    // makes another texture.
    CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, &t, hash).id, plain.id);
    const sl_texture other = sl_gx_texture_cache_get_hashed(cache, &t, hash + 1);
    CHECK(other.id != 0);
    CHECK(other.id != plain.id);
    CHECK(other.id != hashed.id);
    CHECK_EQ(kept(), 3u);
    // A CI level's palette is its content still: the same texels' hash with another palette is another texture.
    const std::vector<uint8_t> indices(32, 1);
    std::vector<uint8_t> p(512), q(512);
    q[2] = 0x80;
    sl_gx_texture ci{};
    ci.format = SL_GX_TF_CI8;
    ci.width = 8;
    ci.height = 4;
    ci.data = indices.data();
    ci.size = 32;
    ci.tlut = p.data();
    ci.tlut_format = SL_GX_TL_RGB5A3;
    ci.tlut_count = 256;
    const uint64_t index_hash = sl_hash_xxh3(indices.data(), 32, 0);
    const sl_texture with_p = sl_gx_texture_cache_get_hashed(cache, &ci, index_hash);
    CHECK(with_p.id != 0);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &ci, 1).id, with_p.id);
    ci.tlut = q.data();
    const sl_texture with_q = sl_gx_texture_cache_get_hashed(cache, &ci, index_hash);
    CHECK(with_q.id != 0);
    CHECK(with_q.id != with_p.id);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &ci, 1).id, with_q.id);
    // Nothing to take, or a CI level without a palette, is no texture.
    ci.tlut = nullptr;
    CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, &ci, index_hash).id, 0u);
    CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, nullptr, hash).id, 0u);
    CHECK_EQ(sl_gx_texture_cache_get_hashed(nullptr, &t, hash).id, 0u);
    CHECK_EQ(kept(), 5u);
    CHECK_EQ(stats().problems, 0u);
    sl_gx_texture_cache_destroy(cache);
    CHECK_EQ(kept(), 0u);
}

TEST_CASE("gx texture cache: a texture the render module refuses is not kept") {
    Library library;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    const sl_gx_texture t = i8(black, 8, 4);
    sl_render_shutdown();
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, 0u);
    REQUIRE_EQ(sl_render_init(nullptr), SL_OK);
    const sl_texture made = sl_gx_texture_cache_get(cache, &t, 1); // made now, not found as refused
    CHECK(made.id != 0);
    CHECK_EQ(kept(), 1u);
    sl_gx_texture_cache_destroy(cache);
    CHECK_EQ(kept(), 0u);
}

TEST_CASE("gx texture cache: a texture nothing finds for cache_frames_kept frames is released") {
    Library library;
    sl_render_texture_caps caps{};
    sl_render_get_texture_caps(&caps);
    REQUIRE(caps.cache_frames_kept > 0u);
    const uint32_t keep = caps.cache_frames_kept;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    const sl_gx_texture t = i8(black, 8, 4);
    const sl_texture first = sl_gx_texture_cache_get(cache, &t, 1);
    REQUIRE(first.id != 0);
    for (uint32_t i = 0; i < keep; ++i)
        sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 1u);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, first.id); // found again, at frame `keep`
    for (uint32_t i = 0; i < keep; ++i)
        sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 1u);
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 0u);
    const sl_texture again = sl_gx_texture_cache_get(cache, &t, 1);
    CHECK(again.id != 0);
    CHECK(again.id != first.id);
    // Found every frame, it is kept.
    for (uint32_t i = 0; i < keep + 1u; ++i) {
        sl_gx_texture_cache_frame(cache);
        CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, again.id);
    }
    CHECK_EQ(kept(), 1u);
    sl_gx_texture_cache_frame(nullptr);
    sl_gx_texture_cache_destroy(cache);
    CHECK_EQ(kept(), 0u);
}

TEST_CASE("gx texture cache: textures kept while others are released are found by either call") {
    Library library;
    sl_render_texture_caps caps{};
    sl_render_get_texture_caps(&caps);
    const uint32_t keep = caps.cache_frames_kept;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    // 12 textures, texel i in all 32 bytes of texture i; the odd ones are asked for every frame, the even ones once.
    constexpr uint32_t count = 12;
    std::vector<uint8_t> texels(32 * count);
    sl_gx_texture t[count];
    uint64_t hashes[count];
    sl_texture made[count];
    for (uint32_t i = 0; i < count; ++i) {
        std::memset(texels.data() + 32 * i, static_cast<int>(i), 32);
        t[i] = i8(texels.data() + 32 * i, 8, 4);
        hashes[i] = sl_hash_xxh3(t[i].data, 32, 0);
        made[i] = i % 3 == 0 ? sl_gx_texture_cache_get_hashed(cache, &t[i], hashes[i])
                             : sl_gx_texture_cache_get(cache, &t[i], 1);
        REQUIRE(made[i].id != 0);
    }
    CHECK_EQ(kept(), count);
    for (uint32_t frame = 0; frame < keep + 1u; ++frame) {
        sl_gx_texture_cache_frame(cache);
        for (uint32_t i = 1; i < count; i += 2) {
            CHECK_EQ(sl_gx_texture_cache_get(cache, &t[i], 1).id, made[i].id);
            CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, &t[i], hashes[i]).id, made[i].id);
        }
    }
    // The even ones went at frame keep + 1, from among the kept ones; the odd ones are still found by either call, and
    // an even one is made again under a new id.
    CHECK_EQ(kept(), count / 2);
    for (uint32_t i = 1; i < count; i += 2) {
        CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, &t[i], hashes[i]).id, made[i].id);
        CHECK_EQ(sl_gx_texture_cache_get(cache, &t[i], 1).id, made[i].id);
    }
    for (uint32_t i = 0; i < count; i += 2) {
        const sl_texture again = i % 4 == 0 ? sl_gx_texture_cache_get_hashed(cache, &t[i], hashes[i])
                                            : sl_gx_texture_cache_get(cache, &t[i], 1);
        CHECK(again.id != 0);
        for (uint32_t j = 0; j < count; ++j)
            CHECK(again.id != made[j].id);
        CHECK_EQ(sl_gx_texture_cache_get(cache, &t[i], 1).id, again.id);
        CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, &t[i], hashes[i]).id, again.id);
    }
    CHECK_EQ(kept(), count);
    CHECK_EQ(stats().problems, 0u);
    sl_gx_texture_cache_destroy(cache);
    CHECK_EQ(kept(), 0u);
}

TEST_CASE("gx texture cache: a texture made ahead is held until its texels change, and released after keep frames") {
    Library library;
    sl_render_texture_caps caps{};
    sl_render_get_texture_caps(&caps);
    const uint32_t keep = caps.cache_frames_kept;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    // A chain of two levels, 8 x 4 and 4 x 2, each a 32-byte tile, then one 8 x 4 level.
    std::vector<uint8_t> texels = pattern(96);
    const sl_gx_texture chain[2] = {i8(texels.data(), 8, 4), i8(texels.data() + 32, 4, 2)};
    const sl_gx_texture other = i8(texels.data() + 64, 8, 4);
    const uint64_t other_hash = sl_hash_xxh3(other.data, other.size, 0);
    const sl_texture held = sl_gx_texture_cache_prepare(cache, chain, 2);
    REQUIRE(held.id != 0);
    // A texture made before is held as one made ahead.
    const sl_texture held_other = sl_gx_texture_cache_get(cache, &other, 1);
    REQUIRE(held_other.id != 0);
    CHECK_EQ(sl_gx_texture_cache_prepare_hashed(cache, &other, other_hash).id, held_other.id);
    CHECK_EQ(kept(), 2u);
    // Made ahead again from the same bytes, a texture is held once. Drawn, each is the texture made ahead.
    CHECK_EQ(sl_gx_texture_cache_prepare(cache, chain, 2).id, held.id);
    CHECK_EQ(kept(), 2u);
    for (uint32_t i = 0; i < keep + 100u; ++i)
        sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 2u);
    CHECK_EQ(sl_gx_texture_cache_get(cache, chain, 2).id, held.id);
    CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, &other, other_hash).id, held_other.id);
    // Changes past their bytes, or of nothing, end no hold.
    sl_gx_texture_cache_texels_changed(cache, texels.data() + texels.size(), 16);
    sl_gx_texture_cache_texels_changed(cache, texels.data(), 0);
    sl_gx_texture_cache_texels_changed(cache, nullptr, 16);
    sl_gx_texture_cache_texels_changed(nullptr, texels.data(), 16);
    // A change to the second level's last byte ends the chain's hold, not the other's: the chain is released once
    // nothing has found it for keep frames, and made again when next asked for.
    sl_gx_texture_cache_texels_changed(cache, texels.data() + 63, 1);
    for (uint32_t i = 0; i < keep; ++i)
        sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 2u);
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 1u);
    CHECK_EQ(sl_gx_texture_cache_get_hashed(cache, &other, other_hash).id, held_other.id);
    const sl_texture again = sl_gx_texture_cache_get(cache, chain, 2);
    CHECK(again.id != 0);
    CHECK(again.id != held.id);
    // The other's bytes written over without a word to the cache and made ahead again: the new texture holds them,
    // and the old one, no longer held, is released with the chain made again, which nothing found since.
    std::memset(texels.data() + 64, 0x55, 32);
    const sl_texture replaced = sl_gx_texture_cache_prepare_hashed(cache, &other, sl_hash_xxh3(other.data, 32, 0));
    REQUIRE(replaced.id != 0);
    CHECK(replaced.id != held_other.id);
    for (uint32_t i = 0; i < keep + 1u; ++i)
        sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 1u);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &other, 1).id, replaced.id);
    CHECK_EQ(stats().problems, 0u);
    sl_gx_texture_cache_destroy(cache);
    CHECK_EQ(kept(), 0u);
}

TEST_CASE("gx texture pack names: Dolphin's three names, the texels' hash over the level's bytes, padding included") {
    const std::vector<uint8_t> bytes = pattern(128);
    // 5 x 3 takes one 8 x 4 I8 tile, 32 bytes, and two 4 x 4 RGB565 tiles, 64; the hashes are xxhsum -H1's of the
    // pattern's first 32 and 64 bytes.
    sl_gx_texture t = i8(bytes.data(), 5, 3);
    sonar::gx::PackNames names = names_of(t);
    CHECK_EQ(names.names[0], "tex1_5x3_cc6b8aaada790b2d_1");
    CHECK_EQ(names.names[1], "tex1_5x3_cc6b8aaada790b2d_$_1");
    CHECK_EQ(names.names[2], "tex1_5x3_$_1");
    names = names_of(t, true);
    CHECK_EQ(names.names[0], "tex1_5x3_m_cc6b8aaada790b2d_1");
    CHECK_EQ(names.names[1], "tex1_5x3_m_cc6b8aaada790b2d_$_1");
    CHECK_EQ(names.names[2], "tex1_5x3_m_$_1");
    t.format = SL_GX_TF_RGB565;
    t.size = 64;
    CHECK_EQ(names_of(t).names[0], "tex1_5x3_155ccce4bf32befc_4");

    // Every format but the CI ones: the hash of sl_gx_texture_size() bytes, however many more there are; fewer, and
    // the texture has no names.
    const sl_gx_texture_format formats[] = {SL_GX_TF_I4,     SL_GX_TF_I8,     SL_GX_TF_IA4,   SL_GX_TF_IA8,
                                            SL_GX_TF_RGB565, SL_GX_TF_RGB5A3, SL_GX_TF_RGBA8, SL_GX_TF_CMPR};
    for (const sl_gx_texture_format format : formats) {
        t.format = format;
        const size_t size = sl_gx_texture_size(format, 5, 3);
        REQUIRE(size != 0 && size <= bytes.size());
        t.size = bytes.size();
        const std::string expected = "tex1_5x3_" + hex(bytes.data(), size) + "_" + std::to_string(format);
        CHECK_EQ(std::string(names_of(t).names[0]), expected);
        t.size = size;
        CHECK_EQ(std::string(names_of(t).names[0]), expected);
        t.size = size - 1;
        sonar::gx::PackNames none{};
        CHECK(!sonar::gx::pack_names(t, false, &none));
    }
    t = i8(nullptr, 5, 3);
    sonar::gx::PackNames none{};
    CHECK(!sonar::gx::pack_names(t, false, &none));
}

TEST_CASE(
    "gx texture pack names: a CI format's palette hashed from the smallest index its texels hold to the largest") {
    // CI8, 5 x 3 in one 8 x 4 tile: indices 0x10 to 0x20, the largest in a padding texel; the hashes xxhsum -H1's of
    // the texels and of entries 0x10 to 0x20.
    std::vector<uint8_t> ci8(32, 0x10);
    ci8[5] = 0x14;
    ci8[31] = 0x20;
    const std::vector<uint8_t> tlut = palette(0x201);
    sl_gx_texture t{};
    t.format = SL_GX_TF_CI8;
    t.width = 5;
    t.height = 3;
    t.data = ci8.data();
    t.size = ci8.size();
    t.tlut = tlut.data();
    t.tlut_format = SL_GX_TL_RGB5A3;
    t.tlut_count = 0x21;
    sonar::gx::PackNames names = names_of(t);
    CHECK_EQ(names.names[0], "tex1_5x3_5b5aab90d8e951f0_f47f278f7735d2a9_9");
    CHECK_EQ(names.names[1], "tex1_5x3_5b5aab90d8e951f0_$_9");
    CHECK_EQ(names.names[2], "tex1_5x3_$_f47f278f7735d2a9_9");
    // An index past the palette, or no palette: no names.
    sonar::gx::PackNames none{};
    t.tlut_count = 0x20;
    CHECK(!sonar::gx::pack_names(t, false, &none));
    t.tlut_count = 0x21;
    t.tlut = nullptr;
    CHECK(!sonar::gx::pack_names(t, false, &none));
    t.tlut = tlut.data();

    // CI4, 8 x 8: both of a byte's indices, 3 to 9.
    std::vector<uint8_t> ci4(32, 0x55);
    ci4[0] = 0x39;
    ci4[17] = 0x93;
    t.format = SL_GX_TF_CI4;
    t.width = 8;
    t.height = 8;
    t.data = ci4.data();
    t.size = ci4.size();
    t.tlut_count = 16;
    CHECK_EQ(std::string(names_of(t).names[0]),
             "tex1_8x8_" + hex(ci4.data(), 32) + "_" + hex(tlut.data() + 2 * 3, 2 * 7) + "_8");
    t.tlut_count = 9;
    CHECK(!sonar::gx::pack_names(t, false, &none));

    // CI14X2, 4 x 4: Dolphin reads each index as its even byte alone, shifted up 8 bits, so the range is 0x100 to
    // 0x200 where the indices hold 0x110 to 0x200; the hashes xxhsum -H1's.
    std::vector<uint8_t> ci14;
    for (int i = 0; i < 16; ++i)
        ci14.insert(ci14.end(), {0x01, 0x40});
    ci14[6] = 0x02;
    ci14[7] = 0x00;
    ci14[18] = 0x41;
    ci14[19] = 0x10;
    t.format = SL_GX_TF_CI14X2;
    t.width = 4;
    t.height = 4;
    t.data = ci14.data();
    t.size = ci14.size();
    t.tlut_count = 0x201;
    names = names_of(t);
    CHECK_EQ(names.names[0], "tex1_4x4_43715c1e71831af3_734e09c08844096f_10");
    CHECK_EQ(names.names[2], "tex1_4x4_$_734e09c08844096f_10");
    t.tlut_count = 0x200;
    CHECK(!sonar::gx::pack_names(t, false, &none));
}

TEST_CASE("gx texture cache: while a pack is in use, a texture is made with its entry, and one made before is given "
          "it when found again after the packs change, keeping its handle") {
    const sonar::test::TempDir dir("gx_texture_pack");
    const std::string root = dir.str();
    Library library("GAFE01", root.c_str());
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    const std::vector<uint8_t> bytes = pattern(32), other = pattern(33), third = pattern(34);
    const sl_gx_texture t = i8(bytes.data(), 5, 3), u = i8(other.data() + 1, 5, 3), w = i8(third.data() + 2, 5, 3);
    for (const sl_gx_texture* each : {&t, &w}) {
        const std::string file = dir / ("textures/GAFE01/" + std::string(names_of(*each).names[0]) + ".dds").c_str();
        sonar::test::write_host_file(file, sonar::test::rgba_dds(20, 12));
    }
    const auto replaced = [](uint64_t count) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (stats().pack_textures_replaced < count && std::chrono::steady_clock::now() < deadline) {
            submit();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return stats().pack_textures_replaced;
    };

    // Packs off: the cache asks for nothing.
    const sl_texture before = sl_gx_texture_cache_get(cache, &t, 1);
    REQUIRE(before.id != 0);
    CHECK_EQ(stats().pack_textures_made, 0u);

    packs_on();
    CHECK_EQ(stats().pack_files, 2u);
    // The texture made before is found as it is until the frame; then, found again, it is looked up and given its
    // entry, an I8 texture's R8 as it is, its handle kept. One made now is made with its entry or without.
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, before.id);
    CHECK_EQ(stats().pack_textures_made, 0u);
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 1u);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, before.id);
    CHECK_EQ(stats().pack_textures_made, 1u);
    CHECK_EQ(stats().pack_textures_found, 1u);
    CHECK(sl_gx_texture_cache_get(cache, &u, 1).id != 0);
    const sl_texture made = sl_gx_texture_cache_get(cache, &w, 1);
    CHECK(made.id != 0);
    CHECK_EQ(stats().pack_textures_made, 3u);
    CHECK_EQ(stats().pack_textures_found, 2u);
    CHECK_EQ(replaced(2), 2u);
    CHECK_EQ(stats().pack_loads_refused, 0u);
    // Found again in later frames, nothing is looked up again.
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, before.id);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &w, 1).id, made.id);
    CHECK_EQ(stats().pack_textures_made, 3u);

    // Packs off: every texture is kept as it is, and nothing is looked up.
    REQUIRE_EQ(sl_render_set_texture_packs(0), SL_OK);
    CHECK_EQ(sl_texture_get_pack_generation(), 0u);
    submit();
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(kept(), 3u);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, before.id);
    CHECK_EQ(stats().pack_textures_made, 3u);

    // On again, under a new index: the textures found again are given their entries again, with their handles.
    packs_on();
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &t, 1).id, before.id);
    CHECK_EQ(sl_gx_texture_cache_get(cache, &w, 1).id, made.id);
    CHECK_EQ(stats().pack_textures_made, 5u);
    CHECK_EQ(stats().pack_textures_found, 4u);
    CHECK_EQ(replaced(4), 4u);
    CHECK_EQ(stats().problems, 0u);
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gx texture cache: a texture is named at its make only while the names generation is not 0, and every "
          "texture again at its next find after the generation changes, keeping its handle") {
    const sonar::test::TempDir dir("gx_texture_names");
    const std::string root = dir.str();
    const std::vector<uint8_t> a = pattern(32), b = pattern(33), c = pattern(34), d = pattern(35);
    const sl_gx_texture t = i8(a.data(), 5, 3), u = i8(b.data() + 1, 5, 3), w = i8(c.data() + 2, 5, 3),
                        x = i8(d.data() + 3, 5, 3);
    // Two rules: t's first name and w's.
    sonar::test::write_host_file(dir / "classes/GAFE01/town.txt", std::string(names_of(t).names[0]) + " hud\n" +
                                                                      names_of(w).names[0] + " world +static\n");
    // A CI8 texture whose indices pass its palette: it has no names.
    const std::vector<uint8_t> indices(32, 0x18), entries = palette(0x10);
    sl_gx_texture ci{};
    ci.format = SL_GX_TF_CI8;
    ci.width = 8;
    ci.height = 4;
    ci.data = indices.data();
    ci.size = indices.size();
    ci.tlut = entries.data();
    ci.tlut_format = SL_GX_TL_RGB5A3;
    ci.tlut_count = 0x10;
    sonar::gx::PackNames none{};
    REQUIRE(!sonar::gx::pack_names(ci, false, &none));

    Library library("GAFE01", root.c_str());
    const ShowAll show_all;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    const auto get = [&](const sl_gx_texture& each) { return sl_gx_texture_cache_get(cache, &each, 1); };

    // Classes not wanted, then wanted but not started by a frame: the generation is 0, and nothing is named.
    const sl_texture first = get(t);
    REQUIRE(first.id != 0);
    sl_render_set_hidden_classes(1u << SL_DRAW_CLASS_HUD);
    CHECK_EQ(sl_texture_get_names_generation(), 0u);
    const sl_texture second = get(u);
    REQUIRE(second.id != 0);
    CHECK_EQ(named(), 0u);

    // Started, the rules loaded: a texture made before is found as it is until the cache's frame; one made now is
    // named at its make, unless it has no names.
    const uint32_t generation = classes_on(2);
    CHECK_EQ(get(t).id, first.id);
    CHECK_EQ(named(), 0u);
    const sl_texture third = get(w);
    REQUIRE(third.id != 0);
    CHECK_EQ(named(), 1u);
    const sl_texture unnamed = get(ci);
    REQUIRE(unnamed.id != 0);
    CHECK_EQ(named(), 1u);

    // After the cache's frame each texture made before is named at its next find, once, keeping its handle; the one
    // named in this generation is not named again.
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(get(t).id, first.id);
    CHECK_EQ(named(), 2u);
    CHECK_EQ(get(u).id, second.id);
    CHECK_EQ(named(), 3u);
    CHECK_EQ(get(w).id, third.id);
    CHECK_EQ(get(ci).id, unnamed.id);
    CHECK_EQ(get(t).id, first.id);
    CHECK_EQ(named(), 3u);
    // Later frames name nothing.
    for (int i = 0; i < 2; ++i) {
        submit();
        sl_gx_texture_cache_frame(cache);
        for (const sl_gx_texture* each : std::initializer_list<const sl_gx_texture*>{&t, &u, &w, &ci})
            CHECK(get(*each).id != 0);
    }
    CHECK_EQ(named(), 3u);
    CHECK_EQ(sl_texture_get_names_generation(), generation);

    // Not wanted: a texture made now is not named, nor any found again after the cache's frame.
    classes_off();
    const sl_texture fourth = get(x);
    REQUIRE(fourth.id != 0);
    sl_gx_texture_cache_frame(cache);
    for (const sl_gx_texture* each : std::initializer_list<const sl_gx_texture*>{&t, &u, &w, &x, &ci})
        CHECK(get(*each).id != 0);
    CHECK_EQ(named(), 3u);

    // Wanted again, under a new generation: every texture with names is named again at its next find, with its
    // handle.
    const uint32_t again = classes_on(2);
    CHECK(again != generation);
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(get(t).id, first.id);
    CHECK_EQ(get(u).id, second.id);
    CHECK_EQ(get(w).id, third.id);
    CHECK_EQ(get(x).id, fourth.id);
    CHECK_EQ(get(ci).id, unnamed.id);
    CHECK_EQ(named(), 7u);
    CHECK_EQ(kept(), 5u);
    CHECK_EQ(stats().problems, 0u);
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gx texture cache: a texture found again is looked up in the packs only when their generation changed, and "
          "named only when the names generation did") {
    const sonar::test::TempDir dir("gx_texture_packs_names");
    const std::string root = dir.str();
    const std::vector<uint8_t> a = pattern(32), c = pattern(34);
    const sl_gx_texture t = i8(a.data(), 5, 3), w = i8(c.data() + 2, 5, 3);
    const std::string name = names_of(t).names[0];
    sonar::test::write_host_file(dir / ("textures/GAFE01/" + name + ".dds").c_str(), sonar::test::rgba_dds(20, 12));
    sonar::test::write_host_file(dir / "classes/GAFE01/town.txt", name + " hud\n");
    Library library("GAFE01", root.c_str());
    const ShowAll show_all;
    sl_gx_texture_cache* cache = sl_gx_texture_cache_create();
    REQUIRE(cache != nullptr);
    const auto get = [&](const sl_gx_texture& each) { return sl_gx_texture_cache_get(cache, &each, 1); };
    const auto looked_up = [] { return stats().pack_textures_made; };

    // Packs in use, classes not wanted: looked up at its make, and not named.
    packs_on();
    sl_gx_texture_cache_frame(cache);
    const sl_texture made = get(t);
    REQUIRE(made.id != 0);
    CHECK_EQ(looked_up(), 1u);
    CHECK_EQ(stats().pack_textures_found, 1u);
    CHECK_EQ(named(), 0u);

    // The names generation alone changes: found again after the cache's frame, it is named, and not looked up.
    classes_on(1);
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(get(t).id, made.id);
    CHECK_EQ(named(), 1u);
    CHECK_EQ(looked_up(), 1u);

    // The packs alone change, off and on again before the cache's frame: found again, it is looked up, and not named.
    REQUIRE_EQ(sl_render_set_texture_packs(0), SL_OK);
    packs_on();
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(get(t).id, made.id);
    CHECK_EQ(looked_up(), 2u);
    CHECK_EQ(stats().pack_textures_found, 2u);
    CHECK_EQ(named(), 1u);

    // Both change before the cache's frame: a texture made then is looked up and named at its make, and found again
    // after the frame neither again; the one made before is, once each.
    REQUIRE_EQ(sl_render_set_texture_packs(0), SL_OK);
    packs_on();
    classes_off();
    classes_on(1);
    CHECK_EQ(get(t).id, made.id); // as it is until the cache's frame
    CHECK_EQ(looked_up(), 2u);
    CHECK_EQ(named(), 1u);
    const sl_texture other = get(w);
    REQUIRE(other.id != 0);
    CHECK_EQ(looked_up(), 3u);
    CHECK_EQ(named(), 2u);
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(get(w).id, other.id);
    CHECK_EQ(looked_up(), 3u);
    CHECK_EQ(named(), 2u);
    CHECK_EQ(get(t).id, made.id);
    CHECK_EQ(looked_up(), 4u);
    CHECK_EQ(stats().pack_textures_found, 3u);
    CHECK_EQ(named(), 3u);
    // Later frames: neither again.
    submit();
    sl_gx_texture_cache_frame(cache);
    CHECK_EQ(get(t).id, made.id);
    CHECK_EQ(get(w).id, other.id);
    CHECK_EQ(looked_up(), 4u);
    CHECK_EQ(named(), 3u);
    CHECK_EQ(stats().problems, 0u);
    sl_gx_texture_cache_destroy(cache);
}

TEST_CASE("gx texture cache: null sink texture caps default to full desktop fidelity") {
    sl_render_texture_caps stopped{};
    sl_render_get_texture_caps(&stopped);
    CHECK_EQ(stopped.max_texture_texels, 0u);
    CHECK_EQ(stopped.cache_frames_kept, 1800u);
    CHECK_EQ(stopped.prefer_16bit, 0u);
    CHECK_EQ(stopped.supports_bc1, 1u);
    CHECK_EQ(stopped.supports_mipmaps, 1u);
    CHECK_EQ(stopped.compact_scratch, 0u);

    Library library;
    sl_render_texture_caps caps{};
    sl_render_get_texture_caps(&caps);
    CHECK_EQ(caps.max_texture_texels, 0u);
    CHECK_EQ(caps.cache_frames_kept, 1800u);
    CHECK_EQ(caps.prefer_16bit, 0u);
    CHECK_EQ(caps.supports_bc1, 1u);
    CHECK_EQ(caps.supports_mipmaps, 1u);
    CHECK_EQ(caps.compact_scratch, 0u);
}

TEST_CASE("gx texture cache: the header compiles as C") { CHECK_EQ(sl_test_gx_texture_cache_c(), 0); }
