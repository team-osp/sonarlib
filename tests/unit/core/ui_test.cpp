// SPDX-License-Identifier: GPL-3.0-or-later
// The overlay through its C API (ui.h) and its internal hooks (ui/ui.hpp), headless: RmlUi with no GPU, its draw
// data taken by a recording renderer, driven by synthetic input events. Elements are found by their ids through
// ui_find_element, which gives their boxes in viewport units and their text, and clicked at their boxes.
#include "fs/file_system.hpp"
#include "runtime/settings.hpp"
#include "runtime/window.hpp"
#include "ui/layout.hpp"
#include "ui/rml_render.hpp"
#include "ui/rml_system.hpp"
#include "ui/embedded.hpp"
#include "ui/ui.hpp"

#include <sonar/dev/render.h>
#include <sonar/dev/window.h>
#include <sonar/fs.h>
#include <sonar/mods.h>
#include <sonar/render.h>
#include <sonar/save.h>
#include <sonar/input.h>
#include <sonar/log.h>
#include <sonar/settings.h>
#include <sonar/ui.h>

#include "fs_test_util.hpp"
#include "sl_test.hpp"

#include <RmlUi/Core/DecorationTypes.h>
#include <RmlUi/Core/Matrix4.h>
#include <RmlUi/Core/Variant.h>
#include <RmlUi/Core/Vertex.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

extern "C" int sl_test_ui_c(void);

// ---- operator new, counted while a case asks ----

namespace {
std::atomic<bool> counting_new{false};
std::atomic<uint64_t> news{0};
} // namespace

void* operator new(size_t size) {
    if (counting_new.load(std::memory_order_relaxed))
        news.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size ? size : 1))
        return p;
    throw std::bad_alloc();
}
void* operator new[](size_t size) { return operator new(size); }
void* operator new(size_t size, const std::nothrow_t&) noexcept {
    if (counting_new.load(std::memory_order_relaxed))
        news.fetch_add(1, std::memory_order_relaxed);
    return std::malloc(size ? size : 1);
}
void* operator new[](size_t size, const std::nothrow_t& tag) noexcept { return operator new(size, tag); }
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline))
#endif
static void release_block(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p) noexcept { release_block(p); }
void operator delete[](void* p) noexcept { release_block(p); }
void operator delete(void* p, size_t) noexcept { release_block(p); }
void operator delete[](void* p, size_t) noexcept { release_block(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { release_block(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { release_block(p); }

namespace {

constexpr uint32_t key_f1 = 58, key_f2 = 59, key_a = 4, key_e = 8, key_q = 20, key_space = 44, key_return = 40,
                   key_tab = 43, key_down = 81, key_up = 82, key_right = 79, key_left = 80, key_escape = 41,
                   key_ctrl = 224, key_shift = 225;
constexpr uint32_t width = 1280, height = 720;

// Counts every library allocation, so a test can show a frame allocates nothing.
std::atomic<uint64_t> allocations{0};

void* counting_alloc(void*, size_t size, size_t align) {
    allocations.fetch_add(1);
    const sl_allocator* system = sl_allocator_system();
    return system->alloc(system->user, size, align);
}

void counting_free(void*, void* ptr, size_t size, size_t align) {
    const sl_allocator* system = sl_allocator_system();
    system->free(system->user, ptr, size, align);
}

const sl_allocator counting{counting_alloc, counting_free, nullptr};

using View = sonar::ui::ElementView;

// Text as RmlUi gives it back: its entities as UTF-8.
const std::string dash = "\xE2\x80\x93";

// sl_init with the counting allocator and sl_ui_init for one test case, the sheet's elements by id, and input
// helpers; sl_shutdown at its end.
class Library {
  public:
    explicit Library(const sl_ui_desc* desc = nullptr) {
        sl_init_desc init{};
        init.app_name = "ui-test";
        init.log_level = SL_LOG_WARN;
        init.flags = SL_INIT_NO_LOG_FILE;
        init.allocator = &counting;
        REQUIRE_EQ(sl_init(&init), SL_OK);
        REQUIRE_EQ(sl_ui_init(desc), SL_OK);
    }
    ~Library() { sl_shutdown(); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    void frame(int count = 1, float delta_seconds = 0) {
        for (int i = 0; i < count; ++i) {
            sl_ui_frame_desc desc{};
            desc.width = frame_width;
            desc.height = frame_height;
            desc.window = frame_window;
            desc.framebuffer_scale = frame_scale;
            desc.delta_seconds = delta_seconds;
            REQUIRE_EQ(sl_ui_frame(&desc), SL_OK);
        }
    }
    // Three frames of a second each, so the sheet's motion is over: a change the overlay makes in the first, its
    // transitions started in the second and ended in the third. An element is then where its box is, in its rules'
    // colors.
    void settle() { frame(3, 1.0f); }

    // An element of the sheet as of the last frame, or a zero view when there is none.
    static View find(const char* id) {
        View view;
        (void)sonar::ui_find_element(id, view);
        return view;
    }
    static bool has(const char* id) {
        View view;
        return sonar::ui_find_element(id, view);
    }
    static std::string text(const char* id) { return find(id).text; }
    static bool has_class(const char* id, const char* cls) {
        const std::string all = std::string(" ") + find(id).cls + " ";
        return all.find(std::string(" ") + cls + " ") != std::string::npos;
    }
    // A row's id by its setting.
    static std::string row(sl_setting setting) { return "s" + std::to_string(setting.id); }

    int event(sl_ui_event_type type, uint32_t code, bool down, float x = 0, float y = 0) {
        sl_ui_event e{};
        e.type = type;
        e.code = code;
        e.down = down ? 1 : 0;
        e.x = x;
        e.y = y;
        return sl_ui_handle_event(&e);
    }
    int move(float x, float y) { return event(SL_UI_EVENT_MOUSE_MOVE, 0, false, x, y); }

    // Scrolls the page by the wheel, as a player would, until the element's middle shows in it. The rail's, the
    // footer's and the select list's elements are always shown.
    void reveal(const std::string& id) {
        if (id.rfind("nav-", 0) == 0 || id.rfind("pick-", 0) == 0 || id == "undo" || id == "reset")
            return;
        for (int i = 0; i < 400; ++i) {
            const View page = find("page"), view = find(id.c_str());
            const float middle = view.y + view.height * 0.5f;
            if (view.height <= 0 || (middle > page.y && middle < page.y + page.height))
                return;
            move(page.x + page.width * 0.5f, page.y + page.height * 0.5f);
            event(SL_UI_EVENT_MOUSE_WHEEL, 0, false, 0, middle < page.y ? 1.0f : -1.0f);
            frame();
        }
    }

    // Clicks an element at a fraction of its width, scrolled into the page and the motion settled first, then draws a
    // frame.
    void click(const std::string& id, float across = 0.5f) {
        settle();
        reveal(id);
        View view;
        if (!sonar::ui_find_element(id.c_str(), view) || view.width <= 0)
            std::fprintf(stderr, "no element to click: %s\n", id.c_str());
        REQUIRE(view.width > 0);
        const float x = view.x + view.width * across, y = view.y + view.height * 0.5f;
        move(x, y);
        event(SL_UI_EVENT_MOUSE_BUTTON, 0, true);
        event(SL_UI_EVENT_MOUSE_BUTTON, 0, false);
        frame();
    }

    // Presses and releases a key, then draws a frame.
    void key(uint32_t code) {
        event(SL_UI_EVENT_KEY, code, true);
        event(SL_UI_EVENT_KEY, code, false);
        frame();
    }
    // Presses a gamepad button, then draws a frame.
    void pad(uint32_t code) {
        event(SL_UI_EVENT_GAMEPAD_BUTTON, code, true);
        event(SL_UI_EVENT_GAMEPAD_BUTTON, code, false);
        frame();
    }
    int type(const char* text) {
        sl_ui_event e{};
        e.type = SL_UI_EVENT_TEXT;
        e.text = text;
        return sl_ui_handle_event(&e);
    }
    // Into the text field with the focus: all its text replaced by `text`, and Return.
    void replace_text(const char* text) {
        event(SL_UI_EVENT_KEY, key_ctrl, true);
        event(SL_UI_EVENT_KEY, key_a, true);
        event(SL_UI_EVENT_KEY, key_a, false);
        event(SL_UI_EVENT_KEY, key_ctrl, false);
        type(text);
        key(key_return);
    }

    uint32_t frame_width = width, frame_height = height;
    sl_window frame_window{0}; // the window whose records the statistics page and the HUD read
    float frame_scale = 1;
};

sl_setting add_setting(const sl_setting_desc& desc) {
    sl_setting setting{0};
    REQUIRE_EQ(sl_settings_register(&desc, &setting), SL_OK);
    return setting;
}

sl_setting add_bool(const char* key, const char* label, uint32_t flags = 0) {
    sl_setting_desc desc{};
    desc.key = key;
    desc.type = SL_SETTING_BOOL;
    desc.label = label;
    desc.flags = flags;
    return add_setting(desc);
}

sl_setting add_int(const char* key, const char* label, int64_t value, int64_t min, int64_t max,
                   sl_setting_apply apply = SL_SETTING_APPLY_NOW) {
    sl_setting_desc desc{};
    desc.key = key;
    desc.type = SL_SETTING_INT;
    desc.label = label;
    desc.apply = apply;
    desc.default_int = value;
    desc.min_int = min;
    desc.max_int = max;
    return add_setting(desc);
}

const char* const modes[] = {"low", "mid", "high"};
const char* const shapes[] = {"square", "circle", "triangle", "hexagon", "star"};

sl_setting add_choice(const char* key, const char* label, const char* const* choices = modes, uint32_t count = 3) {
    sl_setting_desc desc{};
    desc.key = key;
    desc.type = SL_SETTING_CHOICE;
    desc.label = label;
    desc.choices = choices;
    desc.choice_count = count;
    return add_setting(desc);
}

sl_setting add_string(const char* key, const char* label, const char* value) {
    sl_setting_desc desc{};
    desc.key = key;
    desc.type = SL_SETTING_STRING;
    desc.label = label;
    desc.default_string = value;
    return add_setting(desc);
}

std::string string_of(sl_setting setting) {
    char text[256] = {};
    REQUIRE_EQ(sl_settings_get_string(setting, text, sizeof text, nullptr), SL_OK);
    return text;
}

// A port page of settings and lines, added and selected.
sl_ui_page add_items_page(const char* title, const sl_ui_item* items, uint32_t count) {
    sl_ui_page_desc desc{};
    desc.title = title;
    desc.items = items;
    desc.item_count = count;
    sl_ui_page page{0};
    REQUIRE_EQ(sl_ui_add_page(&desc, &page), SL_OK);
    return page;
}

std::string nav(sl_ui_page page) { return "nav-" + std::to_string(page.id); }

// A statistics source with fixed data, counting its calls.
class StubStats final : public sonar::ui::StatsSource {
  public:
    uint64_t gpu_ns = 0;     // each record's
    uint64_t present_ns = 0; // each record's: the presents' clock
    uint64_t submitted = 42; // the frames the game submitted
    uint32_t frame_records(sl_window, sl_window_frame_record* out, uint32_t capacity) override {
        ++frame_calls;
        const uint32_t count = capacity < 3 ? capacity : 3;
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = sl_window_frame_record{};
            out[i].index = 10 + i;
            out[i].cpu_ns = 4'000'000;
            out[i].interval_ns = i ? 16'666'667 : 0;
            out[i].wait_ns = 1'000'000;
            out[i].alpha = 0.5f;
            out[i].gpu_ns = gpu_ns;
            out[i].present_ns = present_ns;
        }
        return count;
    }
    void render_stats(sl_render_stats& out) override {
        ++render_calls;
        out = sl_render_stats{};
        out.frames_submitted = submitted;
        out.meshes = 7;
        out.resolution_target_ns = 16'666'666;
        out.gpu_present_ns = 12'000'000;
        out.presents_timed = 9;
        out.presents_over = 2;
    }
    bool target_layout(sl_target_layout& out) override {
        ++layout_calls;
        out = sl_target_layout{};
        out.width = 640;
        out.height = 480;
        out.scale = 2;
        out.draw_scale = 24;
        out.target_width = 1280;
        out.target_height = 960;
        return true;
    }
    uint32_t heaps(sonar::ui::HeapRow* out, uint32_t capacity, bool& more) override {
        ++heap_calls;
        const uint32_t count = capacity < 2 ? capacity : 2;
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = sonar::ui::HeapRow{};
            std::strcpy(out[i].arena, "main");
            std::strcpy(out[i].name, i ? "audio" : "game");
            out[i].size = uint64_t{8} << 20;
            out[i].used = uint64_t{3} << 20;
            out[i].high_water = uint64_t{5} << 20;
        }
        more = true;
        return count;
    }
    bool snap_counts(uint32_t (&out)[SL_SNAP_CAUSE_COUNT]) override {
        for (uint32_t& count : out)
            count = 0;
        out[SL_SNAP_NONE] = 12;
        out[SL_SNAP_CUT] = 3;
        return true;
    }

    int frame_calls = 0, render_calls = 0, heap_calls = 0, layout_calls = 0;
};

// A Classes page source of row_count made-up rows, counting its calls and the rows each frame asks for. Draw i: view
// i % 2, class i % 8; odd, its reason a rule and its flags static and lit, else world and none; a texture named
// tex1_8x8_<i, 16 hex digits>_1 unless i % 4 is 0; the rule GAFE01/town.txt:<i + 1> when i % 3 is 0. Allocates
// nothing.
class StubClasses final : public sonar::ui::ClassesSource {
  public:
    void want(bool on) override {
        wanted = on;
        ++(on ? wants : unwants);
    }
    bool summary(sonar::ui::ClassesSummary& out) override {
        ++summaries;
        frame_rows = 0; // the page asks for the summary first
        frame_end = 0;
        frame_first = UINT32_MAX;
        if (!ready)
            return false;
        out = sonar::ui::ClassesSummary{};
        for (uint32_t cls = 0; cls < sonar::render::class_count; ++cls)
            out.counts[cls] = 100 + cls;
        out.row_count = row_count;
        out.unshaped = 3;
        out.unnamed = 2;
        out.rules = 5;
        out.bad_lines = 1;
        out.loading = true;
        out.serial = 42;
        return true;
    }
    uint32_t rows(uint32_t first, uint32_t count, sonar::render::ClassesRow* out) override {
        frame_rows += count;
        frame_end = std::max(frame_end, first + count);
        frame_first = std::min(frame_first, first);
        const uint32_t n = first < row_count ? std::min(count, row_count - first) : 0u;
        for (uint32_t i = 0; i < n; ++i) {
            sonar::render::ClassesRow& row = out[i];
            const uint32_t draw = first + i;
            row = sonar::render::ClassesRow{};
            row.draw = draw;
            row.view = draw % 2;
            row.cls = static_cast<uint8_t>(draw % sonar::render::class_count);
            row.reason =
                static_cast<uint8_t>(draw % 2 ? sonar::render::ClassReason::rule : sonar::render::ClassReason::world);
            row.flags = draw % 2 ? SL_DRAW_STATIC | SL_DRAW_LIT : 0u;
            if (draw % 4 != 0)
                name(draw, row.name);
            if (draw % 3 == 0)
                std::snprintf(row.rule, sizeof row.rule, "GAFE01/town.txt:%u", draw + 1);
        }
        return n;
    }
    uint32_t hidden() override { return mask; }
    void set_hidden(uint32_t value) override {
        mask = value;
        ++sets;
    }
    void reload() override { ++reloads; }

    // Draw i's texture name.
    static void name(uint32_t draw, char (&out)[sonar::render::class_text_max]) {
        std::snprintf(out, sizeof out, "tex1_8x8_%016x_1", draw);
    }

    bool ready = true; // summary() has a frame
    uint32_t row_count = 6;
    bool wanted = false;
    int wants = 0, unwants = 0, summaries = 0, sets = 0, reloads = 0;
    uint32_t mask = 0;
    // Since the last summary(): the rows asked for, the first one's start and the furthest one's end.
    uint32_t frame_rows = 0, frame_first = UINT32_MAX, frame_end = 0;
};

// Records what the overlay hands a renderer.
class RecordingRenderer final : public sonar::ui::Renderer {
  public:
    void texture_update(const sonar::ui::UiTexture& texture) override {
        ++updates;
        last_update = texture;
        if (texture.id && texture.rgba8 && texture.width && texture.height && texture.update_w && texture.update_h) {
            live.insert(texture.id);
            sizes[texture.id] = {texture.width, texture.height};
        }
    }
    // A live texture of this size.
    bool has_size(uint32_t w, uint32_t h) const {
        for (uint64_t id : live)
            if (auto it = sizes.find(id); it != sizes.end() && it->second == std::make_pair(w, h))
                return true;
        return false;
    }
    void texture_destroy(uint64_t id) override {
        ++destroys;
        live.erase(id);
        baked.erase(id);
    }
    void draw(const sonar::ui::UiDrawData& data) override {
        ++draws;
        last_commands = data.command_count;
        last_bakes = data.bake_count;
        for (uint32_t i = 0; i < data.bake_count; ++i)
            baked.insert(data.bakes[i].texture);
        textures_known = known(data);
        for (uint32_t i = 0; i < data.bake_count; ++i)
            textures_known = textures_known && known(data.bakes[i].stream);
    }
    // Each draw's texture is live or baked, or it has a gradient, and every draw's and mask's indices are in range.
    bool known(const sonar::ui::UiStream& stream) const {
        for (uint32_t i = 0; i < stream.command_count; ++i) {
            const sonar::ui::UiCommand& c = stream.commands[i];
            if (c.op != sonar::ui::UiOp::draw && c.op != sonar::ui::UiOp::clip_mask)
                continue;
            if (c.op == sonar::ui::UiOp::draw &&
                (c.gradient ? c.gradient > stream.gradient_count : !live.count(c.texture) && !baked.count(c.texture)))
                return false;
            if (c.transform > stream.transform_count || c.first_index + c.index_count > stream.index_count)
                return false;
            for (uint32_t j = 0; j < c.index_count; ++j)
                if (c.vertex_offset + stream.indices[c.first_index + j] >= stream.vertex_count)
                    return false;
        }
        return true;
    }

    std::set<uint64_t> live, baked;                          // textures with pixels, and those drawn from a bake
    std::map<uint64_t, std::pair<uint32_t, uint32_t>> sizes; // each texture's last size
    int updates = 0, destroys = 0, draws = 0;
    sonar::ui::UiTexture last_update{};
    uint32_t last_commands = 0, last_bakes = 0;
    bool textures_known = false;
};

} // namespace

TEST_CASE("the overlay reports its lifecycle errors") {
    sl_ui_frame_desc frame{};
    frame.width = width;
    frame.height = height;
    sl_ui_event event{};
    event.type = SL_UI_EVENT_KEY;
    event.code = key_f1;
    event.down = 1;
    sl_ui_page_desc page{};
    page.title = "Page";
    CHECK_EQ(sl_ui_init(nullptr), SL_ERROR_NOT_INITIALIZED); // before sl_init
    CHECK_EQ(sl_ui_is_initialized(), 0);
    CHECK_EQ(sl_ui_show(), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_ui_hide(), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_ui_toggle(), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_ui_frame(&frame), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_ui_handle_event(&event), 0);
    CHECK_EQ(sl_ui_wants_input(), 0u);
    CHECK_EQ(sl_ui_is_visible(), 0);
    CHECK_EQ(sl_ui_add_page(&page, nullptr), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_ui_find_page("Picture").id, 0u);
    CHECK_EQ(sonar::ui_set_renderer(nullptr), false);
    CHECK_EQ(sonar::ui_draw_data().vertex_count, 0u);

    {
        Library library;
        CHECK_EQ(sl_ui_is_initialized(), 1);
        CHECK_EQ(sl_ui_init(nullptr), SL_ERROR_ALREADY_INITIALIZED);
        CHECK_EQ(sl_ui_frame(nullptr), SL_ERROR_INVALID_ARGUMENT);
        sl_ui_frame_desc empty{};
        CHECK_EQ(sl_ui_frame(&empty), SL_ERROR_INVALID_ARGUMENT);
        CHECK_EQ(sl_ui_handle_event(nullptr), 0);

        // sonarlib's pages, which stay.
        const sl_ui_page picture = sl_ui_find_page("Picture");
        CHECK(picture.id != 0);
        CHECK(sl_ui_find_page("Display").id != 0);
        CHECK(sl_ui_find_page("Audio and input").id != 0);
        CHECK(sl_ui_find_page("Console").id != 0);
        CHECK(sl_ui_find_page("Other").id != 0);
        CHECK(sl_ui_find_page("Statistics").id != 0);
        CHECK(sl_ui_find_page("Classes").id != 0);
        CHECK(sl_ui_find_page("Saves").id != 0);
        CHECK(sl_ui_find_page("Texture Packs").id != 0);
        CHECK(sl_ui_find_page("Mods").id != 0);
        CHECK_EQ(sl_ui_find_page("Nope").id, 0u);
        CHECK_EQ(sl_ui_find_page(nullptr).id, 0u);
        CHECK_EQ(sl_ui_remove_page(picture), SL_ERROR_INVALID_ARGUMENT);
        CHECK_EQ(sl_ui_remove_page(sl_ui_page{0}), SL_ERROR_INVALID_ARGUMENT);
        CHECK_EQ(sl_ui_select_page(sl_ui_page{999}), SL_ERROR_INVALID_ARGUMENT);

        // Descriptors.
        CHECK_EQ(sl_ui_add_page(nullptr, nullptr), SL_ERROR_INVALID_ARGUMENT);
        sl_ui_page_desc untitled{};
        CHECK_EQ(sl_ui_add_page(&untitled, nullptr), SL_ERROR_INVALID_ARGUMENT);
        std::string long_title(SL_UI_TITLE_SIZE, 'x');
        sl_ui_page_desc too_long{};
        too_long.title = long_title.c_str();
        CHECK_EQ(sl_ui_add_page(&too_long, nullptr), SL_ERROR_INVALID_ARGUMENT);
        const sl_ui_item no_text{SL_UI_ITEM_TEXT, nullptr};
        sl_ui_page_desc bad_item{};
        bad_item.title = "Bad";
        bad_item.items = &no_text;
        bad_item.item_count = 1;
        CHECK_EQ(sl_ui_add_page(&bad_item, nullptr), SL_ERROR_INVALID_ARGUMENT);
        bad_item.items = nullptr;
        CHECK_EQ(sl_ui_add_page(&bad_item, nullptr), SL_ERROR_INVALID_ARGUMENT);

        // Page slots: sonarlib's eleven and the port's.
        sl_ui_page added{0};
        for (int i = 11; i < SL_UI_MAX_PAGES; ++i)
            REQUIRE_EQ(sl_ui_add_page(&page, &added), SL_OK);
        CHECK_EQ(sl_ui_add_page(&page, nullptr), SL_ERROR_BUSY);
        CHECK_EQ(sl_ui_find_page("Page").id + SL_UI_MAX_PAGES - 12, added.id);
        CHECK_EQ(sl_ui_remove_page(added), SL_OK);
        CHECK_EQ(sl_ui_remove_page(added), SL_ERROR_INVALID_ARGUMENT);
        CHECK_EQ(sl_ui_add_page(&page, nullptr), SL_OK);
        CHECK_EQ(sl_ui_set_save_store(sl_save_store{0}), SL_OK);
    }
    // sl_shutdown stopped the overlay.
    CHECK_EQ(sl_ui_is_initialized(), 0);

    sl_init_desc init{};
    init.app_name = "ui-test";
    init.log_level = SL_LOG_WARN;
    init.flags = SL_INIT_NO_LOG_FILE;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    sl_ui_desc unknown_flag{};
    unknown_flag.flags = 0x80;
    CHECK_EQ(sl_ui_init(&unknown_flag), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_is_initialized(), 0);
    CHECK_EQ(sl_ui_init(nullptr), SL_OK);
    sl_ui_shutdown();
    CHECK_EQ(sl_ui_is_initialized(), 0);
    sl_ui_shutdown();
    sl_shutdown();
}

TEST_CASE("the toggle key shows and hides the overlay, which then takes input") {
    Library library;
    CHECK_EQ(sl_ui_is_visible(), 0);
    CHECK_EQ(sl_ui_wants_input(), 0u);
    // Hidden: only the toggle key is taken.
    CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_a, true), 0);
    CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_a, false), 0);
    CHECK_EQ(library.event(SL_UI_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, true), 0);
    CHECK_EQ(library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, true), 0);
    CHECK_EQ(library.event(SL_UI_EVENT_TEXT, 0, false), 0);
    CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_f1, true), 1);
    CHECK_EQ(sl_ui_is_visible(), 1);
    CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_f1, false), 0); // releases pass to the game

    // Shown: keys and gamepad buttons are taken, their releases are not.
    library.move(width - 2.0f, height - 2.0f); // away from the sheet
    library.frame(2);
    const View sheet = Library::find("sheet");
    REQUIRE(sheet.width > 0);
    REQUIRE(sheet.x + sheet.width < width - 2.0f);
    CHECK_EQ(sl_ui_wants_input(), SL_UI_WANTS_KEYBOARD | SL_UI_WANTS_GAMEPAD);
    CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_a, true), 1);
    CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_a, false), 0);
    CHECK_EQ(library.event(SL_UI_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, true), 1);
    CHECK_EQ(library.event(SL_UI_EVENT_GAMEPAD_BUTTON, SL_INPUT_GAMEPAD_SOUTH, false), 0);
    CHECK_EQ(library.event(SL_UI_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_LEFT_X, false, 0.5f), 1);
    CHECK_EQ(library.event(SL_UI_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_LEFT_X, false, 0.0f), 1);
    CHECK_EQ(library.type("a"), 1);
    CHECK_EQ(library.event(SL_UI_EVENT_FOCUS, 0, true), 0);
    // The mouse away from the sheet goes to the game; over it, to the overlay.
    CHECK_EQ(library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, true), 0);
    CHECK_EQ(library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, false), 0);
    library.frame();
    CHECK_EQ(library.move(sheet.x + 10, sheet.y + 10), 1);
    library.frame();
    CHECK_EQ(sl_ui_wants_input(), SL_UI_WANTS_KEYBOARD | SL_UI_WANTS_GAMEPAD | SL_UI_WANTS_MOUSE);
    CHECK_EQ(library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, true), 1);
    CHECK_EQ(library.event(SL_UI_EVENT_MOUSE_WHEEL, 0, false, 0, -1), 1);
    CHECK_EQ(library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, false), 0);
    library.frame();

    // The toggle key hides it again, and hidden it wants nothing.
    CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_f1, true), 1);
    CHECK_EQ(sl_ui_is_visible(), 0);
    CHECK_EQ(sl_ui_wants_input(), 0u);
    CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_f1, false), 0);

    // The C calls.
    CHECK_EQ(sl_ui_toggle(), SL_OK);
    CHECK_EQ(sl_ui_is_visible(), 1);
    CHECK_EQ(sl_ui_hide(), SL_OK);
    CHECK_EQ(sl_ui_is_visible(), 0);
    CHECK_EQ(sl_ui_show(), SL_OK);
    CHECK_EQ(sl_ui_show(), SL_OK);
    CHECK_EQ(sl_ui_is_visible(), 1);

    // Escape closes it, and the hints name the toggle key.
    library.frame();
    CHECK(Library::text("hints").find("F1 Close") != std::string::npos);
    library.key(key_escape);
    CHECK_EQ(sl_ui_is_visible(), 0);
}

TEST_CASE("the toggle key can be another key or none") {
    sl_ui_desc desc{};
    desc.toggle_key = key_f2;
    {
        Library library(&desc);
        CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_f1, true), 0);
        CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_f2, true), 1);
        CHECK_EQ(sl_ui_is_visible(), 1);
        library.frame();
        CHECK(Library::text("hints").find("F2 Close") != std::string::npos);
    }
    desc.flags = SL_UI_NO_TOGGLE_KEY;
    {
        Library library(&desc);
        CHECK_EQ(library.event(SL_UI_EVENT_KEY, key_f2, true), 0);
        CHECK_EQ(library.event(SL_UI_EVENT_KEY, SL_UI_DEFAULT_TOGGLE_KEY, true), 0);
        CHECK_EQ(sl_ui_is_visible(), 0);
        REQUIRE_EQ(sl_ui_show(), SL_OK);
        library.frame();
        CHECK(Library::text("hints").find("Esc Close") != std::string::npos);
    }
}

TEST_CASE("a declarative page changes settings by clicks and keys") {
    Library library;
    const sl_setting flag = add_bool("port.flag", "Flag");
    const sl_setting count = add_int("port.count", "Count", 3, 0, 10);
    const sl_setting mode = add_choice("port.mode", "Mode");
    const sl_setting shape = add_choice("port.shape", "Shape", shapes, 5);
    const sl_setting seed = add_int("port.seed", "Seed", 500, 0, 1'000'000);
    const sl_setting name = add_string("port.name", "Name", "link");
    const sl_ui_item items[] = {
        {SL_UI_ITEM_SECTION, "General"},   {SL_UI_ITEM_SETTING, "port.flag"},   {SL_UI_ITEM_SETTING, "port.count"},
        {SL_UI_ITEM_SETTING, "port.mode"}, {SL_UI_ITEM_SETTING, "port.shape"},  {SL_UI_ITEM_SETTING, "port.seed"},
        {SL_UI_ITEM_SETTING, "port.name"}, {SL_UI_ITEM_TEXT, "Some help text"}, {SL_UI_ITEM_SETTING, "port.later"},
    };
    const sl_ui_page page = add_items_page("Game", items, 9);
    CHECK_EQ(sl_ui_find_page("Game").id, page.id);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();

    // The rail's pages are clicked like any element.
    REQUIRE(Library::has(nav(page).c_str()));
    CHECK(Library::text(nav(page).c_str()).find("Game") != std::string::npos);
    library.click(nav(page));
    CHECK(Library::has_class(nav(page).c_str(), "current"));
    CHECK_EQ(Library::text("page-title"), "Game");
    const std::string flag_row = Library::row(flag), count_row = Library::row(count), mode_row = Library::row(mode),
                      shape_row = Library::row(shape), seed_row = Library::row(seed), name_row = Library::row(name);
    REQUIRE(Library::has(flag_row.c_str()));
    CHECK(Library::text(flag_row.c_str()).find("Flag") != std::string::npos);
    CHECK(Library::text(flag_row.c_str()).find("SIM") == std::string::npos);
    CHECK(Library::has(("p0")));

    // Bool: a click on its switch, then Return and ← on its row.
    library.click("sw-" + flag_row);
    CHECK_EQ(sl_settings_get_bool(flag), 1);
    CHECK(Library::has_class(("sw-" + flag_row).c_str(), "on"));
    CHECK(Library::has_class(flag_row.c_str(), "focus"));
    library.key(key_return);
    CHECK_EQ(sl_settings_get_bool(flag), 0);
    library.key(key_left);
    CHECK_EQ(sl_settings_get_bool(flag), 1);

    // Int: the slider's track at its ends, a drag along it, then the arrow keys on its row.
    const std::string track = "tr-" + count_row;
    library.click(track, 0.0f);
    CHECK_EQ(sl_settings_get_int(count), int64_t{0});
    library.click(track, 1.0f);
    CHECK_EQ(sl_settings_get_int(count), int64_t{10});
    const View bar = Library::find(track.c_str());
    library.move(bar.x + 1, bar.y + bar.height * 0.5f);
    library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, true);
    CHECK_EQ(sl_settings_get_int(count), int64_t{0});
    library.move(bar.x + bar.width * 0.5f, bar.y + bar.height * 0.5f);
    CHECK_EQ(sl_settings_get_int(count), int64_t{5});
    library.move(bar.x + bar.width * 0.7f, bar.y - 40); // the drag follows across, off the track
    library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, false);
    CHECK_EQ(sl_settings_get_int(count), int64_t{7});
    library.move(bar.x + 1, bar.y + bar.height * 0.5f); // released: no longer dragged
    CHECK_EQ(sl_settings_get_int(count), int64_t{7});
    library.frame();
    CHECK(Library::has_class(count_row.c_str(), "focus"));
    CHECK_EQ(Library::text(count_row.c_str()).find("7") != std::string::npos, true);
    library.key(key_right);
    library.key(key_right);
    CHECK_EQ(sl_settings_get_int(count), int64_t{9});
    library.key(key_left);
    CHECK_EQ(sl_settings_get_int(count), int64_t{8});

    // A choice of few: segments, clicked, then stepped by keys and Return.
    REQUIRE(Library::has(("seg-" + mode_row + "-2").c_str()));
    CHECK(!Library::has(("sel-" + mode_row).c_str()));
    CHECK_EQ(Library::text(("seg-" + mode_row + "-2").c_str()), "High");
    library.click("seg-" + mode_row + "-2");
    CHECK_EQ(sl_settings_get_choice(mode), 2u);
    CHECK(Library::has_class(("seg-" + mode_row + "-2").c_str(), "on"));
    library.key(key_left);
    CHECK_EQ(sl_settings_get_choice(mode), 1u);
    library.key(key_return);
    CHECK_EQ(sl_settings_get_choice(mode), 2u);

    // A choice of many: a select, its list opened by a click and picked from; opened again and closed by Escape;
    // then opened by Return and picked by keys.
    const std::string select = "sel-" + shape_row;
    REQUIRE(Library::has(select.c_str()));
    CHECK(Library::text(select.c_str()).find("Square") != std::string::npos);
    library.click(select);
    REQUIRE(Library::has("pick-3"));
    CHECK(!Library::has_class("popup", "hidden"));
    CHECK_EQ(Library::text("pick-3"), "Hexagon");
    library.click("pick-3");
    CHECK_EQ(sl_settings_get_choice(shape), 3u);
    CHECK(Library::has_class("popup", "hidden"));
    library.click(select);
    CHECK(!Library::has_class("popup", "hidden"));
    library.key(key_escape);
    CHECK(Library::has_class("popup", "hidden"));
    CHECK_EQ(sl_ui_is_visible(), 1);
    library.key(key_return);
    CHECK(!Library::has_class("popup", "hidden"));
    library.key(key_down);
    library.key(key_return);
    CHECK_EQ(sl_settings_get_choice(shape), 4u);
    CHECK(Library::has_class("popup", "hidden"));
    CHECK(Library::text(select.c_str()).find("Star") != std::string::npos);

    // A number field: a click into it and typed; Return on its row and typed; text that is no number restores it;
    // a value out of range clamped.
    const std::string seed_in = "in-" + seed_row;
    REQUIRE(Library::has(seed_in.c_str()));
    CHECK_EQ(Library::text(seed_in.c_str()), "500");
    library.click(seed_in);
    library.replace_text("1234");
    CHECK_EQ(sl_settings_get_int(seed), int64_t{1234});
    library.key(key_return); // the row, its field no longer focused: into it again
    library.replace_text("oops");
    CHECK_EQ(sl_settings_get_int(seed), int64_t{1234});
    CHECK_EQ(Library::text(seed_in.c_str()), "1234");
    library.key(key_return);
    library.replace_text("5000000");
    CHECK_EQ(sl_settings_get_int(seed), int64_t{1'000'000});
    // Escape leaves the field as it was.
    library.key(key_return);
    library.type("77");
    library.key(key_escape);
    CHECK_EQ(sl_settings_get_int(seed), int64_t{1'000'000});
    CHECK_EQ(sl_ui_is_visible(), 1);
    library.frame();
    CHECK_EQ(Library::text(seed_in.c_str()), "1000000");

    // A text field: clicked and typed, then Tab commits and moves on.
    const std::string name_in = "in-" + name_row;
    REQUIRE(Library::has(name_in.c_str()));
    CHECK_EQ(Library::text(name_in.c_str()), "link");
    library.click(name_in);
    library.event(SL_UI_EVENT_KEY, key_ctrl, true);
    library.event(SL_UI_EVENT_KEY, key_a, true);
    library.event(SL_UI_EVENT_KEY, key_a, false);
    library.event(SL_UI_EVENT_KEY, key_ctrl, false);
    library.type("zelda");
    library.key(key_tab);
    CHECK_EQ(string_of(name), "zelda");

    // A line of text, and a key not registered yet shows once it is.
    CHECK(!Library::has("s7"));
    const sl_setting later = add_bool("port.later", "Later");
    library.frame();
    const std::string later_row = Library::row(later);
    REQUIRE(Library::has(later_row.c_str()));
    library.click("sw-" + later_row);
    CHECK_EQ(sl_settings_get_bool(later), 1);

    // Removing the page shows another.
    REQUIRE_EQ(sl_ui_remove_page(page), SL_OK);
    library.frame(2);
    CHECK(!Library::has(nav(page).c_str()));
    CHECK(!Library::has(flag_row.c_str()));
}

TEST_CASE("settings that change the simulation are marked, and their changes wait for a tick") {
    Library library;
    const sl_setting speed = add_int("sonar.test.speed", "Speed", 5, 0, 10, SL_SETTING_APPLY_TICK);
    const sl_setting secret = add_bool("sonar.test.secret", "Secret", SL_SETTING_HIDDEN);
    const sl_setting plain = add_bool("sonar.other.plain", "Plain");
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Other")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    // Other shows sonar.* settings off sonarlib's pages and leaves out hidden ones.
    const std::string speed_row = Library::row(speed);
    REQUIRE(Library::has(speed_row.c_str()));
    CHECK(Library::text(speed_row.c_str()).find("SIM") != std::string::npos);
    CHECK(Library::has(Library::row(plain).c_str()));
    CHECK(!Library::has(Library::row(secret).c_str()));

    library.click("tr-" + speed_row, 1.0f);
    sl_setting_info info{};
    REQUIRE_EQ(sl_settings_get_info(speed, &info), SL_OK);
    CHECK_EQ(info.target_int, int64_t{10});
    CHECK_EQ(info.pending, 1);
    CHECK_EQ(sl_settings_get_int(speed), int64_t{5}); // until the next tick boundary
    library.frame();
    CHECK(Library::text(speed_row.c_str()).find("10 pending") != std::string::npos);
}

TEST_CASE("the statistics page reads its source") {
    StubStats stats;
    Library library;
    REQUIRE(sonar::ui_set_stats_source(&stats));
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Statistics")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(4);
    CHECK(stats.frame_calls >= 4); // the graph, every frame
    CHECK(stats.render_calls >= 1);
    CHECK(stats.heap_calls >= 1);
    CHECK(stats.layout_calls >= 1); // the dynamic resolution line, its target set
    CHECK(sonar::ui_draw_data().vertex_count > 0);
    CHECK(Library::text("st-tiles").find("60.0fps") != std::string::npos);
    CHECK(Library::text("st-render-tiles").find("42") != std::string::npos);
    CHECK(Library::text("st-render-lines").find("Dynamic resolution: 150% of 200%") != std::string::npos);
    CHECK(Library::text("st-snaps-box").find("Camera cut3") != std::string::npos);
    CHECK(Library::text("st-heaps-box").find("gameaudio") == std::string::npos);
    CHECK(Library::text("st-heaps-box").find("8.0 MiB") != std::string::npos);
    CHECK(Library::has("st-graph"));

    // The numbers are a sample, held between samples: a quarter of a second of the overlay's clock.
    const int sampled = stats.render_calls, records = stats.frame_calls;
    library.frame(5);
    CHECK_EQ(stats.render_calls, sampled);
    CHECK_EQ(stats.frame_calls, records + 5);
    library.frame(15);
    CHECK(stats.render_calls > sampled);

    // The game's rate, from the frames submitted between two samples: 15 in half a second of the presents' clock,
    // whatever the present rate.
    CHECK(Library::text("st-tiles").find("Game rate") == std::string::npos); // its clock has not moved
    stats.present_ns = 500'000'000;
    stats.submitted = 57;
    library.frame(16);
    CHECK(Library::text("st-tiles").find("60.0fpsPresent rate30.0fpsGame rate") != std::string::npos);
    // A game that stopped submitting shows 0, not its last rate.
    stats.present_ns = 3'500'000'000;
    library.frame(16);
    CHECK(Library::text("st-tiles").find("0.0fpsGame rate") != std::string::npos);

    // The live source, with no window, renderer or heaps, draws too.
    REQUIRE(sonar::ui_set_stats_source(nullptr));
    library.frame(2);
    const int calls = stats.frame_calls;
    library.frame();
    CHECK_EQ(stats.frame_calls, calls);
    CHECK(Library::text("st-frames").find("No window.") != std::string::npos);
}

namespace {
constexpr uint32_t class_count = sonar::render::class_count;
} // namespace

TEST_CASE("the Classes page lists a frame's draws and counts, its Hide switch sets the mask, and Reload loads the "
          "rules") {
    StubClasses classes; // outlives the overlay, which stops wanting classes from it
    classes.ready = false;
    Library library;
    REQUIRE(sonar::ui_set_classes_source(&classes));
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Classes")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    // No frame classed yet: no counts, no table.
    CHECK(Library::text("cl-wait").find("Classing the next frame.") != std::string::npos);
    CHECK(!Library::has("cl-reload"));
    CHECK_EQ(classes.frame_rows, 0u);

    classes.ready = true;
    library.frame();
    CHECK(Library::text("cl-classes").find("Frame 42: 6 draws") != std::string::npos);
    for (uint32_t cls = 0; cls < class_count; ++cls) {
        const std::string id = "cl-c" + std::to_string(cls);
        CHECK_EQ(Library::text(id.c_str()), sonar::render::class_name(cls) + std::to_string(100 + cls));
        CHECK_EQ(Library::has(("cl-sw" + std::to_string(cls)).c_str()), cls != SL_DRAW_CLASS_UNKNOWN);
    }
    CHECK(Library::text("cl-counts-lines").find("Classed without a shape: 3; textures with no name: 2") !=
          std::string::npos);
    CHECK(Library::text("cl-counts-lines").find("Rules: 5 loaded, 1 bad lines, loading") != std::string::npos);
    // Every draw, each its index, view, class, reason, flags, first texture's name with a Copy button, and rule.
    CHECK_EQ(classes.frame_end, 6u);
    const char* const rows[] = {
        "00unknownworld--GAFE01/town.txt:1",
        "11worldrulestatic|littex1_8x8_0000000000000001_1 Copy-",
        "20characterworld-tex1_8x8_0000000000000002_1 Copy-",
        "31skyrulestatic|littex1_8x8_0000000000000003_1 CopyGAFE01/town.txt:4",
        "40waterworld---",
        "51effectrulestatic|littex1_8x8_0000000000000005_1 Copy-",
    };
    for (uint32_t i = 0; i < 6; ++i)
        CHECK_EQ(Library::text(("cl-d" + std::to_string(i)).c_str()), rows[i]);
    for (uint32_t i = 0; i < 6; ++i)
        CHECK_EQ(Library::has(("cl-copy" + std::to_string(i)).c_str()), i % 4 != 0);
    CHECK(Library::has("cl-reload"));
    CHECK_EQ(Library::text("cl-range"), "rows 1" + dash + "6 of 6");

    // A Hide switch for each class but unknown, each setting its class's bit and keeping the others.
    const std::string hud = "cl-c" + std::to_string(SL_DRAW_CLASS_HUD),
                      water = "cl-c" + std::to_string(SL_DRAW_CLASS_WATER);
    library.click("cl-sw" + std::to_string(SL_DRAW_CLASS_HUD));
    CHECK_EQ(classes.mask, 1u << SL_DRAW_CLASS_HUD);
    library.click(water);
    CHECK_EQ(classes.mask, 1u << SL_DRAW_CLASS_HUD | 1u << SL_DRAW_CLASS_WATER);
    CHECK(Library::has_class(("cl-sw" + std::to_string(SL_DRAW_CLASS_WATER)).c_str(), "on"));
    CHECK(Library::has_class(("cl-sw" + std::to_string(SL_DRAW_CLASS_HUD)).c_str(), "on"));
    CHECK(!Library::has_class(("cl-sw" + std::to_string(SL_DRAW_CLASS_SKY)).c_str(), "on"));
    library.click(hud);
    CHECK_EQ(classes.mask, 1u << SL_DRAW_CLASS_WATER);
    CHECK_EQ(classes.sets, 3);
    // And by keys: its row focused by the click, Return and → toggle it.
    library.key(key_return);
    CHECK_EQ(classes.mask, 1u << SL_DRAW_CLASS_WATER | 1u << SL_DRAW_CLASS_HUD);
    library.key(key_right);
    CHECK_EQ(classes.mask, 1u << SL_DRAW_CLASS_WATER);
    CHECK_EQ(classes.reloads, 0);

    library.click("cl-reload");
    CHECK_EQ(classes.reloads, 1);
    CHECK_EQ(classes.sets, 5);
}

TEST_CASE("the Classes page wants classes only while it shows") {
    StubClasses classes, other; // outlive the overlay
    {
        Library library;
        REQUIRE(sonar::ui_set_classes_source(&classes));
        REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Classes")), SL_OK);
        // Hidden, the page does not show.
        library.frame(2);
        CHECK(!classes.wanted);
        CHECK_EQ(classes.summaries, 0);
        REQUIRE_EQ(sl_ui_show(), SL_OK);
        library.frame(2);
        CHECK(classes.wanted);
        library.frame(3);
        CHECK_EQ(classes.wants, 1);
        CHECK_EQ(classes.unwants, 0);

        // Another page selected: no longer wanted from its first frame.
        REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Statistics")), SL_OK);
        library.frame();
        CHECK(!classes.wanted);
        CHECK_EQ(classes.unwants, 1);
        const int summaries = classes.summaries;
        library.frame(2);
        CHECK_EQ(classes.summaries, summaries);
        REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Classes")), SL_OK);
        library.frame();
        CHECK(classes.wanted);
        CHECK_EQ(classes.wants, 2);

        // The overlay hidden: no longer wanted at once, nor while hidden; shown, wanted again.
        REQUIRE_EQ(sl_ui_hide(), SL_OK);
        CHECK(!classes.wanted);
        CHECK_EQ(classes.unwants, 2);
        library.frame(2);
        CHECK(!classes.wanted);
        CHECK_EQ(classes.wants, 2);
        REQUIRE_EQ(sl_ui_show(), SL_OK);
        library.frame();
        CHECK(classes.wanted);
        CHECK_EQ(classes.wants, 3);

        // Another source: the old one no longer wanted at once, the new one from the next frame.
        REQUIRE(sonar::ui_set_classes_source(&other));
        CHECK(!classes.wanted);
        CHECK_EQ(classes.unwants, 3);
        CHECK(!other.wanted);
        library.frame();
        CHECK(other.wanted);
        CHECK(!classes.wanted);
        CHECK_EQ(classes.wants, 3);

        // The live source wants them of the render module while the page shows.
        CHECK(!sonar::render::classes_wanted());
        REQUIRE(sonar::ui_set_classes_source(nullptr));
        CHECK(!other.wanted);
        CHECK_EQ(other.unwants, 1);
        library.frame();
        CHECK(sonar::render::classes_wanted());
        REQUIRE_EQ(sl_ui_hide(), SL_OK);
        CHECK(!sonar::render::classes_wanted());

        // Stopping the overlay stops wanting them.
        REQUIRE(sonar::ui_set_classes_source(&classes));
        REQUIRE_EQ(sl_ui_show(), SL_OK);
        library.frame();
        CHECK(classes.wanted);
    }
    CHECK(!classes.wanted);
    CHECK_EQ(classes.wants, classes.unwants);
    CHECK_EQ(other.wants, other.unwants);
    CHECK(!sonar::render::classes_wanted());
}

TEST_CASE("the Classes page's table asks its source only for the 64 rows shown") {
    StubClasses classes;
    classes.row_count = 5000;
    Library library;
    REQUIRE(sonar::ui_set_classes_source(&classes));
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Classes")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    // Of 5000 rows, the first 64.
    CHECK_EQ(classes.frame_first, 0u);
    CHECK_EQ(classes.frame_end, 64u);
    CHECK_EQ(classes.frame_rows, 64u);
    CHECK(Library::has("cl-d63"));
    CHECK(!Library::has("cl-d64"));
    CHECK_EQ(Library::text("cl-range"), "rows 1" + dash + "64 of 5000");
    CHECK(Library::has_class("cl-prev", "off"));
    CHECK(!Library::has_class("cl-next", "off"));

    // Next: the 64 after them, as few.
    library.click("cl-next");
    library.frame();
    CHECK_EQ(classes.frame_first, 64u);
    CHECK_EQ(classes.frame_end, 128u);
    CHECK_EQ(classes.frame_rows, 64u);
    CHECK_EQ(Library::text("cl-range"), "rows 65" + dash + "128 of 5000");
    CHECK(Library::text("cl-d0").rfind("640", 0) == 0);
    CHECK(!Library::has_class("cl-prev", "off"));
    library.click("cl-prev");
    library.frame();
    CHECK_EQ(classes.frame_first, 0u);
}

TEST_CASE("the Classes page's Copy button puts a draw's texture name on the overlay's clipboard") {
    StubClasses classes;
    Library library;
    REQUIRE(sonar::ui_set_classes_source(&classes));
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Classes")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    library.click("cl-copy3");

    // No platform clipboard without video: the overlay's own holds it.
    char name[sonar::render::class_text_max];
    StubClasses::name(3, name);
    CHECK_EQ(std::string(sonar::ui_clipboard()), std::string(name));
    // Return on a row with a name copies it too.
    library.click("cl-d5", 0.05f);
    StubClasses::name(5, name);
    CHECK_EQ(std::string(sonar::ui_clipboard()), std::string(name));
}

TEST_CASE("the save manager lists and removes saves in a memory store") {
    sonar::test::TempDir tmp("ui_saves");
    Library library;
    sl_fs_desc fs{};
    fs.flags = SL_FS_INIT_NO_USER_MOUNT;
    REQUIRE_EQ(sl_fs_init(&fs), SL_OK);
    const std::string host = tmp.str();
    const sl_mount_desc mount{.name = "test",
                              .host_path = host.c_str(),
                              .flags = SL_MOUNT_WRITABLE,
                              .importer = nullptr,
                              .importer_version = 0};
    sl_mount mounted{};
    REQUIRE_EQ(sl_fs_mount(&mount, &mounted), SL_OK);
    sl_save_store_desc store_desc{};
    store_desc.flags = SL_SAVE_STORE_MEMORY;
    sl_save_store store{0};
    REQUIRE_EQ(sl_save_store_open(&store_desc, &store), SL_OK);
    const char game[] = "progress";
    for (const char* name : {"slot_a", "slot_b"}) {
        sl_save_section section{"game", 1, game, sizeof game};
        sl_save_metadata metadata{};
        metadata.port_id = "test";
        metadata.play_time_ms = 3'723'000;
        metadata.saved_at_unix_ms = 1'700'000'000'000;
        sl_save_write_desc write{};
        write.name = name;
        write.metadata = &metadata;
        write.sections = &section;
        write.section_count = 1;
        REQUIRE_EQ(sl_save_write(store, &write), SL_OK);
    }
    REQUIRE_EQ(sl_ui_set_save_store(store), SL_OK);
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Saves")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    REQUIRE_EQ(Library::text("sv-n0").rfind("slot_a", 0), 0u);
    REQUIRE_EQ(Library::text("sv-n1").rfind("slot_b", 0), 0u);
    CHECK(Library::text("sv-r0").find("1:02:03") != std::string::npos);
    CHECK(!Library::has("sv-remove-btn"));

    // Cancelled: the save stays.
    library.click("sv-r1");
    CHECK(Library::has_class("sv-r1", "sel"));
    CHECK(Library::text("sv-selected").find("Selected save: slot_b") != std::string::npos);
    library.click("sv-remove-btn");
    REQUIRE(Library::has("sv-confirm"));
    CHECK(Library::text("sv-ask").find("Remove save \"slot_b\"") != std::string::npos);
    CHECK(Library::has_class("sv-yes", "focus"));
    library.click("sv-no");
    CHECK(!Library::has("sv-confirm"));
    CHECK(Library::has("sv-r1"));
    // And by Escape, which closes the confirmation before the overlay.
    library.click("sv-remove-btn");
    REQUIRE(Library::has("sv-confirm"));
    library.key(key_escape);
    CHECK(!Library::has("sv-confirm"));
    CHECK_EQ(sl_ui_is_visible(), 1);

    // Exported to a file, then imported from it under another name.
    CHECK_EQ(Library::text("sv-export-in"), "user:slot_b.slsave");
    library.click("sv-export-in");
    library.replace_text("test:out.sav");
    library.click("sv-export-btn");
    REQUIRE(Library::has("sv-confirm"));
    CHECK(!Library::has("sv-warn"));
    library.key(key_return); // the focus is on the confirmation's Export
    CHECK(!Library::has("sv-confirm"));
    CHECK(Library::text("sv-status").find("Exported") != std::string::npos);
    CHECK_EQ(Library::text("toast-text"), "Exported slot_b"); // and its toast
    CHECK(!Library::has_class("toast", "warn"));
    sl_file_info info{};
    REQUIRE_EQ(sl_fs_stat("test:out.sav", &info), SL_OK);
    CHECK(info.size > 0);

    library.click("sv-import-btn");
    CHECK(!Library::has("sv-confirm")); // nothing named yet
    CHECK(Library::text("sv-status").find("Name the save") != std::string::npos);
    library.click("sv-import-name-in");
    library.replace_text("slot_c");
    library.click("sv-import-path-in");
    library.replace_text("test:out.sav");
    library.click("sv-import-btn");
    REQUIRE(Library::has("sv-confirm"));
    CHECK(!Library::has("sv-warn"));
    library.click("sv-yes");
    CHECK(Library::text("sv-status").find("Imported") != std::string::npos);
    CHECK_EQ(Library::text("sv-n2").rfind("slot_c", 0), 0u);
    sl_save save{0};
    REQUIRE_EQ(sl_save_load(store, "slot_c", &save, nullptr), SL_OK);
    sl_save_release(save);

    // Confirmed: the save goes, the others stay.
    library.click("sv-r0");
    library.click("sv-remove-btn");
    REQUIRE(Library::has("sv-confirm"));
    library.click("sv-yes");
    CHECK(Library::text("sv-status").find("Removed") != std::string::npos);
    CHECK_EQ(Library::text("sv-n0").rfind("slot_b", 0), 0u);
    CHECK_EQ(sl_save_load(store, "slot_a", &save, nullptr), SL_ERROR_NOT_FOUND);
    REQUIRE_EQ(sl_save_load(store, "slot_b", &save, nullptr), SL_OK);
    sl_save_release(save);

    // Refresh picks up a save written meanwhile.
    sl_save_section section{"game", 1, game, sizeof game};
    sl_save_write_desc write{};
    write.name = "slot_d";
    write.sections = &section;
    write.section_count = 1;
    REQUIRE_EQ(sl_save_write(store, &write), SL_OK);
    library.frame();
    CHECK(!Library::has("sv-r2"));
    library.click("sv-refresh");
    CHECK_EQ(Library::text("sv-n2").rfind("slot_d", 0), 0u);

    REQUIRE_EQ(sl_ui_set_save_store(sl_save_store{0}), SL_OK);
    sl_save_store_close(store);
    library.frame();
    CHECK(!Library::has("sv-r0"));
    CHECK(Library::has("sv-none"));
}

TEST_CASE("the Players page shows each player's devices, swaps players and moves a device in and out") {
    Library library;
    const sl_ui_page players = sl_ui_find_page("Players");
    REQUIRE(players.id != 0);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    CHECK(!Library::has(nav(players).c_str())); // off the rail while input is stopped

    sl_input_desc desc{};
    desc.port_count = 4;
    REQUIRE_EQ(sl_input_init(&desc), SL_OK);
    const auto add = [](sl_input_device_kind kind, uint64_t id, const char* name) {
        sl_input_device_desc device{};
        device.kind = kind;
        device.backend_id = id;
        device.persistent_id = id;
        device.name = name;
        return sl_input_device_add(&device, 0);
    };
    const sl_input_device one = add(SL_INPUT_DEVICE_GAMEPAD, 1, "Pad One");
    const sl_input_device two = add(SL_INPUT_DEVICE_GAMEPAD, 2, "Pad Two");
    const sl_input_device keys = add(SL_INPUT_DEVICE_KEYBOARD, 3, nullptr);
    REQUIRE_EQ(sl_input_device_get_port(one), 0u);
    REQUIRE_EQ(sl_input_device_get_port(two), 1u);
    REQUIRE_EQ(sl_input_device_get_port(keys), 0u);
    REQUIRE_EQ(sl_ui_select_page(players), SL_OK);
    library.frame(2);
    REQUIRE(Library::has(nav(players).c_str()));
    CHECK(Library::text("pl-how").find("plugged in") != std::string::npos);
    CHECK(Library::text("pl-p0").find("Pad One, Keyboard") != std::string::npos); // a nameless device by its kind
    CHECK(Library::text("pl-p1").find("Pad Two") != std::string::npos);
    CHECK(Library::text("pl-p2").find("None") != std::string::npos);
    CHECK(Library::has("pl-swap2"));
    CHECK(!Library::has("pl-swap3")); // the last player has none after it
    CHECK(Library::text("pl-d1").find("Pad Two") != std::string::npos);
    CHECK(Library::text("pl-d1").find("P2") != std::string::npos);
    CHECK(Library::text("pl-d1").find("Off") != std::string::npos);

    // Players 1 and 2 swap: their devices change places.
    library.click("pl-swap0");
    CHECK_EQ(sl_input_device_get_port(one), 1u);
    CHECK_EQ(sl_input_device_get_port(two), 0u);
    CHECK_EQ(sl_input_device_get_port(keys), 1u);
    library.frame();
    CHECK(Library::text("pl-p0").find("Pad Two") != std::string::npos);
    CHECK(Library::text("pl-p1").find("Pad One, Keyboard") != std::string::npos);

    // A device leaves its player, and joins the first player with no device.
    library.click("pl-d0", 0.05f);
    CHECK_EQ(sl_input_device_get_port(one), SL_INPUT_PORT_NONE);
    library.frame();
    CHECK(Library::text("pl-d0").find("Off") != std::string::npos);
    CHECK(Library::text("pl-p1").find("Pad One") == std::string::npos);
    library.click("pl-d0", 0.05f);
    CHECK_EQ(sl_input_device_get_port(one), 2u);
    library.click("pl-d2", 0.05f);
    CHECK_EQ(sl_input_device_get_port(keys), SL_INPUT_PORT_NONE);
    library.click("pl-d2", 0.05f);
    CHECK_EQ(sl_input_device_get_port(keys), 1u);

    // By press, the page says how to join; with input stopped it leaves the rail.
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_PRESS, 0), SL_OK);
    library.frame();
    CHECK(Library::text("pl-how").find("Start") != std::string::npos);
    sl_input_shutdown();
    library.frame(2);
    CHECK(!Library::has(nav(players).c_str()));
    CHECK(!Library::has("pl-how"));
}

TEST_CASE("the Saves page shows its saves as cards with their pictures, released as it closes") {
    RecordingRenderer renderer; // outlives the overlay, which destroys its textures in it
    Library library;
    REQUIRE(sonar::ui_set_renderer(&renderer));
    sl_save_store_desc store_desc{};
    store_desc.flags = SL_SAVE_STORE_MEMORY;
    sl_save_store store{0};
    REQUIRE_EQ(sl_save_store_open(&store_desc, &store), SL_OK);
    const char game[] = "progress";
    uint8_t picture[7 * 5 * 4];
    for (size_t i = 0; i < sizeof picture; ++i)
        picture[i] = static_cast<uint8_t>(i * 13);
    for (const char* name : {"pictured", "plain"}) {
        sl_save_section section{"game", 1, game, sizeof game};
        sl_save_metadata metadata{};
        metadata.port_id = "test";
        if (std::strcmp(name, "pictured") == 0) {
            metadata.image_rgba8 = picture;
            metadata.image_width = 7;
            metadata.image_height = 5;
        }
        sl_save_write_desc write{};
        write.name = name;
        write.metadata = &metadata;
        write.sections = &section;
        write.section_count = 1;
        REQUIRE_EQ(sl_save_write(store, &write), SL_OK);
    }
    REQUIRE_EQ(sl_ui_set_save_store(store), SL_OK);
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Saves")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    // The card with the picture has its <img>, a texture of the picture's size; the other the plain frame.
    REQUIRE_EQ(Library::text("sv-n0"), "pictured");
    CHECK(Library::has("sv-p0"));
    CHECK(!Library::has("sv-p1"));
    CHECK(Library::text("sv-r1").find("test") != std::string::npos);
    CHECK(renderer.has_size(7, 5));
    CHECK(renderer.textures_known);
    CHECK(renderer.last_update.width != 7 || std::memcmp(renderer.last_update.rgba8, picture, sizeof picture) == 0);
    // Another page: the picture's texture goes. Back: it comes again, from the list read anew.
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Statistics")), SL_OK);
    library.frame(2);
    CHECK(!renderer.has_size(7, 5));
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Saves")), SL_OK);
    library.frame(2);
    CHECK(renderer.has_size(7, 5));
    // Closing the overlay lets it go too.
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame(2);
    CHECK(!renderer.has_size(7, 5));
    REQUIRE_EQ(sl_ui_set_save_store(sl_save_store{0}), SL_OK);
    sl_save_store_close(store);
}

#if SONAR_TEST_SDL3
TEST_CASE("a frame's zero size and scale are its window's") {
    Library library;
    sl_window_init_desc windows{};
    windows.video_driver = "dummy";
    REQUIRE_EQ(sl_window_init(&windows), SL_OK);
    sl_window_desc wd{};
    wd.width = 320;
    const sl_window window = sl_window_create(&wd);
    REQUIRE(window.id != 0);
    sl_window_info info{};
    REQUIRE_EQ(sl_window_get_info(window, &info), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);

    sl_ui_frame_desc desc{};
    desc.window = window;
    REQUIRE_EQ(sl_ui_frame(&desc), SL_OK);
    sonar::ui::UiDrawData data = sonar::ui_draw_data();
    CHECK_EQ(data.display_size[0], static_cast<float>(info.width));
    CHECK_EQ(data.display_size[1], static_cast<float>(info.height));
    CHECK_EQ(data.framebuffer_scale[0], info.pixel_density > 0 ? info.pixel_density : 1.0f);

    // A size given stays; without a window a zero size is an error and the scale is 1.
    desc.width = 200;
    REQUIRE_EQ(sl_ui_frame(&desc), SL_OK);
    data = sonar::ui_draw_data();
    CHECK_EQ(data.display_size[0], 200.0f);
    CHECK_EQ(data.display_size[1], static_cast<float>(info.height));
    desc.window = sl_window{0};
    CHECK_EQ(sl_ui_frame(&desc), SL_ERROR_INVALID_ARGUMENT);
    desc.height = 100;
    REQUIRE_EQ(sl_ui_frame(&desc), SL_OK);
    CHECK_EQ(sonar::ui_draw_data().framebuffer_scale[0], 1.0f);
    sl_window_destroy(window);
}
#endif

TEST_CASE("the overlay hands its renderer draw data while shown and nothing while hidden") {
    RecordingRenderer renderer, second; // outlive the overlay, which destroys its textures in them
    Library library;
    REQUIRE(sonar::ui_set_renderer(&renderer));
    // Attached, it has the white texture; a hidden frame hands it nothing.
    CHECK_EQ(renderer.live.size(), size_t{1});
    const int updates = renderer.updates;
    library.frame();
    CHECK_EQ(renderer.draws, 1);
    CHECK_EQ(renderer.last_commands, 0u);
    CHECK_EQ(sonar::ui_draw_data().vertex_count, 0u);
    CHECK_EQ(renderer.updates, updates);

    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    const sonar::ui::UiDrawData data = sonar::ui_draw_data();
    CHECK(data.vertex_count > 0);
    CHECK(data.index_count > 0);
    CHECK(data.command_count > 0);
    CHECK_EQ(data.display_size[0], static_cast<float>(width));
    CHECK_EQ(renderer.draws, 3);
    CHECK(renderer.last_commands > 0);
    CHECK(renderer.live.size() > 1); // the glyphs' and the white texture
    CHECK(renderer.textures_known);

    // A renderer attached later receives the live textures; the one detached loses them.
    const std::set<uint64_t> textures = renderer.live;
    REQUIRE(sonar::ui_set_renderer(&second));
    CHECK(renderer.live.empty());
    CHECK(second.live == textures);
    library.frame();
    CHECK(second.textures_known);

    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame();
    CHECK_EQ(second.last_commands, 0u);
    CHECK_EQ(sonar::ui_draw_data().vertex_count, 0u);
    CHECK_EQ(sonar::ui_draw_data().command_count, 0u);

    // Stopping the overlay destroys its textures in the renderer.
    sl_ui_shutdown();
    CHECK(second.live.empty());
}

TEST_CASE("the default renderer attaches to each overlay that starts, unless the port attached its own") {
    RecordingRenderer sink, next, own;
    sonar::ui_set_default_renderer(&sink);
    {
        Library library;
        CHECK_EQ(sonar::ui_renderer(), &sink);
        REQUIRE_EQ(sl_ui_show(), SL_OK);
        library.frame();
        CHECK_EQ(sink.draws, 1);
        CHECK(!sink.live.empty());

        // A new default takes over from the old one, textures and all.
        const std::set<uint64_t> textures = sink.live;
        sonar::ui_set_default_renderer(&next);
        CHECK_EQ(sonar::ui_renderer(), &next);
        CHECK(sink.live.empty());
        CHECK(next.live == textures);

        // One the port attached stays when the default changes.
        REQUIRE(sonar::ui_set_renderer(&own));
        sonar::ui_set_default_renderer(nullptr);
        CHECK_EQ(sonar::ui_renderer(), &own);
    }
    CHECK_EQ(sonar::ui_renderer(), nullptr);
    CHECK(own.live.empty());

    // An overlay that started without one takes the next default.
    Library library;
    CHECK_EQ(sonar::ui_renderer(), nullptr);
    sonar::ui_set_default_renderer(&sink);
    CHECK_EQ(sonar::ui_renderer(), &sink);
    sonar::ui_set_default_renderer(nullptr);
    CHECK_EQ(sonar::ui_renderer(), nullptr);
}

TEST_CASE("sonarlib's settings pages follow the layout") {
    Library library;
    // Picture's keys out of the layout's order, one of Display's, an unknown sonar.* key and a hidden one.
    const sl_setting sharpen = add_bool("sonar.video.sharpen", "Sharpen");
    const sl_setting bloom = add_bool("sonar.video.bloom", "Bloom");
    const sl_setting scale = add_int("sonar.video.render_scale", "Render scale", 1, 1, 8);
    const sl_setting msaa = add_choice("sonar.video.msaa", "MSAA");
    const sl_setting pacing = add_bool("sonar.video.pacing", "Pacing");
    const sl_setting bar = add_bool("sonar.foo.bar", "Bar");
    const sl_setting hidden = add_bool("sonar.video.anisotropy", "Anisotropy", SL_SETTING_HIDDEN);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();

    // The rail: Picture, Display and Other in the Game group, Audio and input and Console absent.
    const sl_ui_page picture = sl_ui_find_page("Picture"), display = sl_ui_find_page("Display"),
                     other = sl_ui_find_page("Other");
    CHECK(Library::has(nav(picture).c_str()));
    CHECK(Library::has(nav(display).c_str()));
    CHECK(Library::has(nav(other).c_str()));
    CHECK(!Library::has(nav(sl_ui_find_page("Audio and input")).c_str()));
    CHECK(!Library::has(nav(sl_ui_find_page("Console")).c_str()));
    CHECK(Library::find(nav(picture).c_str()).y < Library::find(nav(display).c_str()).y);
    CHECK(Library::find(nav(display).c_str()).y < Library::find(nav(other).c_str()).y);
    CHECK(Library::find(nav(other).c_str()).y < Library::find(nav(sl_ui_find_page("Saves")).c_str()).y);

    // Picture opens first: its sections in the layout's order, its rows in their sections in that order.
    CHECK_EQ(Library::text("page-title"), "Picture");
    const View quality = Library::find("l0-0"), edges = Library::find("l0-1"), light = Library::find("l0-2");
    REQUIRE(quality.height > 0);
    CHECK(Library::text("l0-0").find("Quality") != std::string::npos);
    CHECK(Library::text("l0-1").find("Anti-aliasing") != std::string::npos);
    CHECK(Library::text("l0-2").find("Lighting") != std::string::npos);
    CHECK(!Library::has("l0-4")); // Textures & distance: its one key hidden
    CHECK(quality.y < edges.y);
    CHECK(edges.y < light.y);
    const View scale_row = Library::find(Library::row(scale).c_str()),
               msaa_row = Library::find(Library::row(msaa).c_str()),
               sharpen_row = Library::find(Library::row(sharpen).c_str()),
               bloom_row = Library::find(Library::row(bloom).c_str());
    CHECK(scale_row.y < msaa_row.y);
    CHECK(msaa_row.y < sharpen_row.y);
    CHECK(sharpen_row.y < bloom_row.y);
    CHECK(Library::has_class(Library::row(msaa).c_str(), "first"));
    CHECK(!Library::has_class(Library::row(sharpen).c_str(), "first"));
    CHECK(!Library::has(Library::row(hidden).c_str()));
    CHECK(!Library::has(Library::row(pacing).c_str()));

    // A setting focused shows its details.
    library.click(Library::row(bloom), 0.05f);
    CHECK(Library::text("details").find("sonar.video.bloom") != std::string::npos);

    // Display holds Pacing under Timing.
    library.click(nav(display));
    CHECK(Library::has(Library::row(pacing).c_str()));
    CHECK(Library::text("l1-1").find("Timing") != std::string::npos);
    CHECK(!Library::has("l1-0"));

    // Other: the unknown key under its second part's name.
    library.click(nav(other));
    CHECK(Library::has(Library::row(bar).c_str()));
    CHECK(Library::text("o0").find("Foo") != std::string::npos);
    CHECK(!Library::has(Library::row(bloom).c_str()));
}

TEST_CASE("a setting's labels, unit, zero's label and GPU cost show in its row and its details") {
    Library library;
    const char* const levels[] = {"off", "smaa", "smaa_ultra"};
    const char* const level_labels[] = {"Off", "SMAA", "SMAA ultra"};
    const sl_setting_cost level_costs[] = {SL_SETTING_COST_FREE, SL_SETTING_COST_MODERATE, SL_SETTING_COST_HEAVY};
    sl_setting_desc desc{};
    desc.key = "port.aa";
    desc.type = SL_SETTING_CHOICE;
    desc.label = "Anti-aliasing";
    desc.choices = levels;
    desc.choice_count = 3;
    desc.choice_labels = level_labels;
    desc.choice_costs = level_costs;
    const sl_setting aa = add_setting(desc);
    const char* const filter_labels[] = {"Sq", "Ci", "Tri", "Hex", "Star"};
    desc = {};
    desc.key = "port.filter";
    desc.type = SL_SETTING_CHOICE;
    desc.label = "Filter";
    desc.choices = shapes;
    desc.choice_count = 5;
    desc.choice_labels = filter_labels;
    desc.default_int = 1;
    desc.gpu_cost = SL_SETTING_COST_LIGHT;
    const sl_setting filter = add_setting(desc);
    desc = {};
    desc.key = "port.limit";
    desc.type = SL_SETTING_INT;
    desc.label = "Limit";
    desc.max_int = 500;
    desc.default_int = 60;
    desc.unit = " Hz";
    desc.zero_label = "Display";
    desc.gpu_cost = SL_SETTING_COST_HEAVY;
    const sl_setting limit = add_setting(desc);
    desc = {};
    desc.key = "port.fast";
    desc.type = SL_SETTING_BOOL;
    desc.label = "Fast";
    desc.gpu_cost = SL_SETTING_COST_SAVES;
    const sl_setting fast = add_setting(desc);
    const sl_setting flag = add_bool("port.flag", "Flag");
    const sl_ui_item items[] = {{SL_UI_ITEM_SETTING, "port.aa"},
                                {SL_UI_ITEM_SETTING, "port.filter"},
                                {SL_UI_ITEM_SETTING, "port.limit"},
                                {SL_UI_ITEM_SETTING, "port.fast"},
                                {SL_UI_ITEM_SETTING, "port.flag"}};
    const sl_ui_page page = add_items_page("Look", items, 5);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    library.click(nav(page));

    // Labels in a segmented control; the current choice's cost in the details.
    const std::string aa_row = Library::row(aa);
    CHECK_EQ(Library::text(("seg-" + aa_row + "-1").c_str()), "SMAA");
    CHECK_EQ(Library::text(("seg-" + aa_row + "-2").c_str()), "SMAA ultra");
    library.click(aa_row, 0.05f);
    CHECK(Library::text("details").find("Free") != std::string::npos);
    CHECK(Library::has_class("detail-cost-dot", "cost-free"));
    library.click("seg-" + aa_row + "-2");
    library.frame();
    CHECK(Library::has_class("detail-cost-dot", "cost-heavy"));
    CHECK(Library::text("detail-cost").find("Heavy") != std::string::npos);
    CHECK(Library::text("details").find("Default") != std::string::npos);

    // Labels in a select and its list, each choice's dot after it.
    const std::string filter_row = Library::row(filter);
    CHECK(Library::text(("sel-" + filter_row).c_str()).find("Ci") != std::string::npos);
    library.click("sel-" + filter_row);
    REQUIRE(Library::has("pick-3"));
    CHECK_EQ(Library::text("pick-3"), "Hex");
    CHECK(Library::has_class("pick-3-cost", "cost-light"));
    library.click("pick-3");
    CHECK_EQ(sl_settings_get_choice(filter), 3u);

    // A number: its unit, its zero's label, "Up to" and the default with its unit.
    const std::string limit_row = Library::row(limit);
    CHECK(Library::text(limit_row.c_str()).find("60 Hz") != std::string::npos);
    library.click(limit_row, 0.05f);
    CHECK(Library::text("detail-cost").find("Up to heavy") != std::string::npos);
    CHECK(Library::text("details").find("60 Hz") != std::string::npos);
    REQUIRE_EQ(sl_settings_set_int(limit, 0), SL_OK);
    library.frame();
    CHECK(Library::text(limit_row.c_str()).find("Display") != std::string::npos);

    // A switch's cost is its cost when on; a setting without one shows none.
    library.click(Library::row(fast), 0.05f);
    CHECK(Library::text("detail-cost").find("Saves GPU time when on") != std::string::npos);
    CHECK(Library::has_class("detail-cost-dot", "cost-saves"));
    library.click(Library::row(flag), 0.05f);
    CHECK(Library::text("details").find("Flag") != std::string::npos);
    CHECK(!Library::has("detail-cost"));
}

TEST_CASE("Undo sets every changed setting back, and Reset page sets the page's to their defaults") {
    Library library;
    const sl_setting bloom = add_bool("sonar.video.bloom", "Bloom");
    const sl_setting scale = add_int("sonar.video.render_scale", "Render scale", 2, 1, 8);
    const sl_setting speed = add_int("sonar.test.speed", "Speed", 5, 0, 10, SL_SETTING_APPLY_TICK);
    REQUIRE_EQ(sl_settings_set_int(scale, 3), SL_OK); // not the default when the overlay opens
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    const sl_ui_page picture = sl_ui_find_page("Picture"), other = sl_ui_find_page("Other");
    CHECK_EQ(Library::text("status"), "No changes");
    CHECK(Library::has_class("undo", "off"));

    // Two on Picture, one on Other.
    library.click("sw-" + Library::row(bloom));
    library.click(Library::row(scale), 0.05f);
    library.key(key_right);
    CHECK_EQ(sl_settings_get_int(scale), int64_t{4});
    library.click(nav(other));
    library.click("tr-" + Library::row(speed), 1.0f);
    library.frame();
    CHECK_EQ(Library::text("status"), "3 settings changed since the overlay opened");
    CHECK(Library::text(nav(picture).c_str()).find("2") != std::string::npos);
    CHECK(Library::text(nav(other).c_str()).find("1") != std::string::npos);
    CHECK(Library::has_class(Library::row(speed).c_str(), "dirty"));
    CHECK(!Library::has_class("undo", "off"));

    // Undo: each as when the overlay opened, the tick setting's change pending back.
    library.click("undo");
    CHECK_EQ(sl_settings_get_bool(bloom), 0);
    CHECK_EQ(sl_settings_get_int(scale), int64_t{3});
    sl_setting_info info{};
    REQUIRE_EQ(sl_settings_get_info(speed, &info), SL_OK);
    CHECK_EQ(info.target_int, int64_t{5});
    library.frame();
    CHECK_EQ(Library::text("status"), "No changes");
    CHECK(!Library::has_class(Library::row(speed).c_str(), "dirty"));

    // Changed again, then Reset page on Picture: its settings to their defaults, Other's left.
    library.click("tr-" + Library::row(speed), 1.0f);
    library.click(nav(picture));
    library.click("sw-" + Library::row(bloom));
    CHECK_EQ(sl_settings_get_bool(bloom), 1);
    library.click("reset");
    CHECK_EQ(sl_settings_get_bool(bloom), 0);
    CHECK_EQ(sl_settings_get_int(scale), int64_t{2});
    REQUIRE_EQ(sl_settings_get_info(speed, &info), SL_OK);
    CHECK_EQ(info.target_int, int64_t{10});
    // Reset is off on a page with no settings.
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Statistics")), SL_OK);
    library.frame(2);
    CHECK(Library::has_class("reset", "off"));
}

TEST_CASE("the overlay is driven by keyboard and gamepad") {
    Library library;
    const sl_setting flag = add_bool("port.flag", "Flag");
    const sl_setting count = add_int("port.count", "Count", 3, 0, 10);
    const sl_setting shape = add_choice("port.shape", "Shape", shapes, 5);
    const sl_ui_item items[] = {
        {SL_UI_ITEM_SETTING, "port.flag"}, {SL_UI_ITEM_SETTING, "port.count"}, {SL_UI_ITEM_SETTING, "port.shape"}};
    const sl_ui_page page = add_items_page("Game", items, 3);
    REQUIRE_EQ(sl_ui_select_page(page), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    const std::string flag_row = Library::row(flag), count_row = Library::row(count), shape_row = Library::row(shape);

    // Keyboard: the first row focused; ↓, Tab and Shift+Tab move in the page's order; ← → change.
    CHECK(Library::has_class(flag_row.c_str(), "focus"));
    CHECK(Library::text("hints").find("Change") != std::string::npos);
    library.key(key_space);
    CHECK_EQ(sl_settings_get_bool(flag), 1);
    library.key(key_down);
    CHECK(Library::has_class(count_row.c_str(), "focus"));
    CHECK(!Library::has_class(flag_row.c_str(), "focus"));
    library.key(key_right);
    CHECK_EQ(sl_settings_get_int(count), int64_t{4});
    library.key(key_tab);
    CHECK(Library::has_class(shape_row.c_str(), "focus"));
    library.event(SL_UI_EVENT_KEY, key_shift, true);
    library.key(key_tab);
    library.event(SL_UI_EVENT_KEY, key_shift, false);
    CHECK(Library::has_class(count_row.c_str(), "focus"));
    library.key(key_down);
    library.key(key_right);
    CHECK_EQ(sl_settings_get_choice(shape), 1u);
    // The footer's buttons come after the page's rows.
    library.key(key_down);
    CHECK(Library::has_class("undo", "focus"));
    library.key(key_down);
    CHECK(Library::has_class("reset", "focus"));
    library.key(key_up);
    library.key(key_up);
    library.key(key_up);
    CHECK(Library::has_class(count_row.c_str(), "focus"));

    // Q and E change pages along the rail.
    library.key(key_e);
    CHECK_EQ(Library::text("page-title"), "Saves");
    library.key(key_q);
    CHECK_EQ(Library::text("page-title"), "Game");
    library.key(key_q); // Display, which always has the overlay's own setting
    CHECK_EQ(Library::text("page-title"), "Display");
    library.key(key_q); // the first page: stays
    CHECK_EQ(Library::text("page-title"), "Display");
    library.key(key_e);
    CHECK_EQ(Library::text("page-title"), "Game");

    // Escape closes a select's list, then the overlay.
    library.key(key_down);
    library.key(key_down);
    REQUIRE(Library::has_class(shape_row.c_str(), "focus"));
    library.key(key_return);
    CHECK(!Library::has_class("popup", "hidden"));
    library.key(key_escape);
    CHECK(Library::has_class("popup", "hidden"));
    CHECK_EQ(sl_ui_is_visible(), 1);
    library.key(key_escape);
    CHECK_EQ(sl_ui_is_visible(), 0);

    // The gamepad likewise, and the hints follow it.
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    const bool flag_before = sl_settings_get_bool(flag) != 0;
    library.pad(SL_INPUT_GAMEPAD_DPAD_UP);
    library.pad(SL_INPUT_GAMEPAD_DPAD_UP);
    library.pad(SL_INPUT_GAMEPAD_DPAD_UP);
    CHECK(Library::has_class(flag_row.c_str(), "focus"));
    CHECK(Library::text("hints").find("D-pad Move") != std::string::npos);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    CHECK_EQ(sl_settings_get_bool(flag) != 0, !flag_before);
    library.pad(SL_INPUT_GAMEPAD_DPAD_DOWN);
    library.pad(SL_INPUT_GAMEPAD_DPAD_RIGHT);
    CHECK_EQ(sl_settings_get_int(count), int64_t{5});
    library.pad(SL_INPUT_GAMEPAD_DPAD_LEFT);
    library.pad(SL_INPUT_GAMEPAD_DPAD_LEFT);
    CHECK_EQ(sl_settings_get_int(count), int64_t{3});
    // The left stick steps once per push.
    library.event(SL_UI_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_LEFT_X, false, 0.9f);
    library.event(SL_UI_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_LEFT_X, false, 0.95f);
    library.frame();
    CHECK_EQ(sl_settings_get_int(count), int64_t{4});
    library.event(SL_UI_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_LEFT_X, false, 0.1f);
    library.event(SL_UI_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_LEFT_X, false, 0.9f);
    library.frame();
    CHECK_EQ(sl_settings_get_int(count), int64_t{5});
    library.event(SL_UI_EVENT_GAMEPAD_AXIS, SL_INPUT_GAMEPAD_LEFT_X, false, 0.0f);
    // North undoes this opening's changes.
    library.pad(SL_INPUT_GAMEPAD_NORTH);
    CHECK_EQ(sl_settings_get_bool(flag) != 0, flag_before);
    CHECK_EQ(sl_settings_get_int(count), int64_t{4});
    // The shoulders change pages; South opens a select and picks; East closes, then hides.
    library.pad(SL_INPUT_GAMEPAD_RIGHT_SHOULDER);
    CHECK_EQ(Library::text("page-title"), "Saves");
    library.pad(SL_INPUT_GAMEPAD_LEFT_SHOULDER);
    CHECK_EQ(Library::text("page-title"), "Game");
    library.pad(SL_INPUT_GAMEPAD_DPAD_DOWN);
    library.pad(SL_INPUT_GAMEPAD_DPAD_DOWN);
    REQUIRE(Library::has_class(shape_row.c_str(), "focus"));
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    CHECK(!Library::has_class("popup", "hidden"));
    library.pad(SL_INPUT_GAMEPAD_DPAD_DOWN);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    CHECK_EQ(sl_settings_get_choice(shape), 2u);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    library.pad(SL_INPUT_GAMEPAD_EAST);
    CHECK(Library::has_class("popup", "hidden"));
    CHECK_EQ(sl_ui_is_visible(), 1);
    library.pad(SL_INPUT_GAMEPAD_EAST);
    CHECK_EQ(sl_ui_is_visible(), 0);

    // Shown again, the hints are still the gamepad's, the last device; a key brings the keyboard's back.
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    CHECK(Library::text("hints").find("D-pad Move") != std::string::npos);
    library.key(key_down);
    CHECK(Library::text("hints").find("Change") != std::string::npos);
    CHECK(Library::text("hints").find("D-pad") == std::string::npos);
}

TEST_CASE("the render interface flattens RmlUi's draws") {
    RecordingRenderer renderer;
    Library library; // the library's allocator and log
    sonar::ui::RmlRender render;
    REQUIRE(render.init());
    render.set_renderer(&renderer);

    // A quad, its colors as RmlUi gives them: premultiplied.
    const Rml::Vertex quad[] = {
        {{0, 0}, Rml::ColourbPremultiplied(128, 0, 0, 128), {0, 0}},
        {{10, 0}, Rml::ColourbPremultiplied(128, 0, 0, 128), {1, 0}},
        {{10, 10}, Rml::ColourbPremultiplied(128, 0, 0, 128), {1, 1}},
        {{0, 10}, Rml::ColourbPremultiplied(128, 0, 0, 128), {0, 1}},
    };
    const int indices[] = {0, 1, 2, 0, 2, 3};
    const Rml::CompiledGeometryHandle mesh = render.CompileGeometry({quad, 4}, {indices, 6});
    REQUIRE(mesh != 0);

    render.begin_frame(200, 100, 2);
    render.RenderGeometry(mesh, Rml::Vector2f(4, 6), 0);
    render.EnableScissorRegion(true);
    render.SetScissorRegion(Rml::Rectanglei::FromPositionSize({20, 30}, {40, 50}));
    render.RenderGeometry(mesh, Rml::Vector2f(100, 50), 0);
    render.EnableScissorRegion(false);
    sonar::ui::UiDrawData data{};
    render.end_frame(data);

    // Two commands, over one copy each of the vertices, moved by the translation and in viewport units.
    REQUIRE_EQ(data.command_count, 2u);
    REQUIRE_EQ(data.vertex_count, 8u);
    REQUIRE_EQ(data.index_count, 12u);
    const sonar::ui::UiCommand& a = data.commands[0];
    const sonar::ui::UiCommand& b = data.commands[1];
    CHECK_EQ(a.index_count, 6u);
    CHECK_EQ(b.index_count, 6u);
    CHECK_EQ(b.vertex_offset, 4u);
    CHECK_NEAR(data.vertices[a.vertex_offset + 2].x, (10 + 4) / 2.0, 1e-4);
    CHECK_NEAR(data.vertices[a.vertex_offset + 2].y, (10 + 6) / 2.0, 1e-4);
    CHECK_NEAR(data.vertices[b.vertex_offset + 0].x, 100 / 2.0, 1e-4);
    CHECK_NEAR(data.vertices[b.vertex_offset + 0].y, 50 / 2.0, 1e-4);
    CHECK_EQ(data.vertices[0].color, 0x80000080u);
    CHECK_NEAR(data.vertices[0].u, 0, 1e-4);
    CHECK_NEAR(data.vertices[2].v, 1, 1e-4);
    // The scissor off: the whole viewport; on: its rectangle, in viewport units.
    CHECK_NEAR(a.clip[0], 0, 1e-4);
    CHECK_NEAR(a.clip[1], 0, 1e-4);
    CHECK_NEAR(a.clip[2], 200, 1e-4);
    CHECK_NEAR(a.clip[3], 100, 1e-4);
    CHECK_NEAR(b.clip[0], 10, 1e-4);
    CHECK_NEAR(b.clip[1], 15, 1e-4);
    CHECK_NEAR(b.clip[2], 30, 1e-4);
    CHECK_NEAR(b.clip[3], 40, 1e-4);
    // Untextured: the white texture.
    CHECK_EQ(a.texture, b.texture);
    CHECK(renderer.live.count(a.texture));

    // A texture generated, then generated again at its size after its release, then released: an update with
    // generation 1, the same id with generation 2, then a destroy.
    std::vector<Rml::byte> pixels(4 * 4 * 4, 255);
    const int updates = renderer.updates;
    render.begin_frame(200, 100, 2);
    const Rml::TextureHandle first = render.GenerateTexture({pixels.data(), pixels.size()}, {4, 4});
    REQUIRE(first != 0);
    render.end_frame(data);
    CHECK_EQ(renderer.updates, updates + 1);
    const uint64_t id = renderer.last_update.id;
    CHECK_EQ(renderer.last_update.generation, 1u);
    CHECK_EQ(renderer.last_update.width, 4u);
    render.begin_frame(200, 100, 2);
    render.ReleaseTexture(first);
    const Rml::TextureHandle second = render.GenerateTexture({pixels.data(), pixels.size()}, {4, 4});
    REQUIRE(second != 0);
    render.end_frame(data);
    CHECK_EQ(renderer.updates, updates + 2);
    CHECK_EQ(renderer.last_update.id, id);
    CHECK_EQ(renderer.last_update.generation, 2u);
    const int destroys = renderer.destroys;
    render.begin_frame(200, 100, 2);
    render.ReleaseTexture(second);
    render.end_frame(data);
    CHECK_EQ(renderer.destroys, destroys + 1);
    CHECK(!renderer.live.count(id));

    // A mesh too large to index in 16 bits is not drawn, and each draw of it counted.
    std::vector<Rml::Vertex> big(65'537, quad[0]);
    const int big_indices[] = {0, 1, 65'536};
    const Rml::CompiledGeometryHandle huge = render.CompileGeometry({big.data(), big.size()}, {big_indices, 3});
    render.begin_frame(200, 100, 2);
    render.RenderGeometry(huge, Rml::Vector2f(0, 0), 0);
    render.RenderGeometry(huge, Rml::Vector2f(0, 0), 0);
    render.end_frame(data);
    CHECK_EQ(data.command_count, 0u);
    CHECK_EQ(render.oversized_meshes(), 2u);

    render.ReleaseGeometry(huge);
    render.ReleaseGeometry(mesh);
    render.set_renderer(nullptr);
}

TEST_CASE("the overlay reads no files") {
    sl_init_desc init{};
    init.app_name = "ui-test";
    init.log_level = SL_LOG_WARN;
    init.flags = SL_INIT_NO_LOG_FILE;
    REQUIRE_EQ(sl_init(&init), SL_OK);
    RecordingRenderer renderer;
    const uint64_t opens = sonar::fs::open_count();
    REQUIRE_EQ(sl_ui_init(nullptr), SL_OK);
    REQUIRE(sonar::ui_set_renderer(&renderer));
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    add_bool("sonar.video.bloom", "Bloom");
    add_bool("sonar.foo.bar", "Bar");
    sl_ui_frame_desc frame{};
    frame.width = width;
    frame.height = height;
    for (const char* title : {"Picture", "Other", "Saves", "Statistics", "Classes"}) {
        REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page(title)), SL_OK);
        REQUIRE_EQ(sl_ui_frame(&frame), SL_OK);
        REQUIRE_EQ(sl_ui_frame(&frame), SL_OK);
        CHECK_EQ(Library::text("page-title"), title);
    }
    // The fonts loaded from the library: text drawn, its glyphs in textures.
    CHECK(sonar::ui_draw_data().vertex_count > 1000);
    CHECK(renderer.live.size() > 1);
    CHECK_EQ(sonar::ui_file_opens(), 0u);
    sl_ui_shutdown();
    CHECK_EQ(sonar::fs::open_count(), opens);
    sl_shutdown();
}

TEST_CASE("the layout's scale follows the window's height") {
    CHECK_NEAR(sonar::ui::dp_ratio(720, 1), 0.75, 1e-4);
    CHECK_NEAR(sonar::ui::dp_ratio(1080, 1), 1.0, 1e-4);
    CHECK_NEAR(sonar::ui::dp_ratio(1369, 1), 1.25, 1e-4);
    CHECK_NEAR(sonar::ui::dp_ratio(2160, 1), 2.0, 1e-4);
    CHECK_NEAR(sonar::ui::dp_ratio(720, 2), 1.5, 1e-4);
    CHECK_NEAR(sonar::ui::dp_ratio(1080, 2), 2.0, 1e-4);
    CHECK_NEAR(sonar::ui::dp_ratio(1369, 2), 2.5, 1e-4);
    CHECK_NEAR(sonar::ui::dp_ratio(2160, 2), 4.0, 1e-4);

    // The sheet as the window grows: its share of the height the same; at a framebuffer scale of 2, its size in
    // viewport units the same.
    Library library;
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    const View small = Library::find("sheet");
    REQUIRE(small.height > 0);
    library.frame_width = 2560;
    library.frame_height = 1440;
    library.frame(2);
    const View large = Library::find("sheet");
    CHECK_NEAR(large.height / 1440.0f, small.height / 720.0f, 0.02 * (small.height / 720.0f));
    library.frame_width = 1280;
    library.frame_height = 720;
    library.frame_scale = 2;
    library.frame(2);
    const View doubled = Library::find("sheet");
    CHECK_NEAR(doubled.width, small.width, 0.02 * (small.width));
    CHECK_NEAR(doubled.height, small.height, 0.02 * (small.height));
}

TEST_CASE("a hidden frame does nothing") {
    RecordingRenderer renderer;
    Library library;
    add_bool("sonar.video.bloom", "Bloom");
    REQUIRE(sonar::ui_set_renderer(&renderer));
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(3);
    CHECK(!sonar::ui_draw_data().reads_base); // no background gameplay blur
    CHECK(sonar::ui_draw_data().command_count > 0);
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame();
    const uint64_t updates = sonar::ui_update_count();

    allocations.store(0);
    news.store(0);
    counting_new.store(true);
    for (int i = 0; i < 1000; ++i) {
        sl_ui_frame_desc desc{};
        desc.width = width;
        desc.height = height;
        if (sl_ui_frame(&desc) != SL_OK)
            break;
    }
    counting_new.store(false);
    CHECK_EQ(allocations.load(), uint64_t{0});
    CHECK_EQ(news.load(), uint64_t{0});
    CHECK_EQ(sonar::ui_update_count(), updates);
    CHECK_EQ(renderer.last_commands, 0u);
}

// ---- A port's overlay ----

// An element's computed property as RmlUi writes it; "" when there is none.
std::string property(const char* id, const char* name) {
    char out[128] = {};
    return sonar::ui_element_property(id, name, out, sizeof out) ? out : "";
}

sl_result rule(const char* key, uint32_t flags, const char* note = nullptr) {
    sl_ui_setting_rule r{};
    r.key = key;
    r.flags = flags;
    r.note = note;
    return sl_ui_set_setting_rule(&r);
}

// The overlay's warnings, as the log gives them.
struct Warnings {
    std::vector<std::string> lines;

    static void sink(void* user, const sl_log_record* record) {
        if (record->level >= SL_LOG_WARN && std::strcmp(record->module, "ui") == 0)
            static_cast<Warnings*>(user)->lines.emplace_back(record->message);
    }
    int count(const char* text) const {
        int n = 0;
        for (const std::string& line : lines)
            n += line.find(text) != std::string::npos;
        return n;
    }
};

class Sink {
  public:
    explicit Sink(Warnings& warnings) { REQUIRE_EQ(sl_log_add_sink(&Warnings::sink, &warnings, &id_), SL_OK); }
    ~Sink() { sl_log_remove_sink(id_); }
    Sink(const Sink&) = delete;
    Sink& operator=(const Sink&) = delete;

  private:
    sl_log_sink id_{};
};

// A markup page of the port's: what it writes, and what its callbacks were given.
struct PortPage {
    enum class Fault { none, tag, id, repeat, close, deep, text, open, long_value };
    int writes = 0;
    Fault fault = Fault::none;
    bool on = false;
    std::string text = "Link";
    std::string lede_text = "a <b> & c";
    bool try_pages = false;
    bool refuse = false; // field keeps its text
    sl_result added = SL_OK, removed = SL_OK, act_added = SL_OK, field_removed = SL_OK;
    sl_ui_page self{0};
    std::vector<std::string> acts, fields;

    static void write(void* user, sl_ui_writer* w) {
        auto& p = *static_cast<PortPage*>(user);
        ++p.writes;
        switch (p.fault) {
        case Fault::none: break;
        case Fault::tag: sl_ui_write_open(w, "script", nullptr, nullptr); break;
        case Fault::id: sl_ui_write_leaf(w, "p", "a b", nullptr); break;
        case Fault::repeat:
            sl_ui_write_leaf(w, "p", "twice", nullptr);
            sl_ui_write_leaf(w, "p", "twice", nullptr);
            break;
        case Fault::close: sl_ui_write_close(w); break;
        case Fault::deep:
            for (int i = 0; i < 17; ++i)
                sl_ui_write_open(w, "div", nullptr, nullptr);
            for (int i = 0; i < 17; ++i)
                sl_ui_write_close(w);
            break;
        case Fault::text: sl_ui_write_text(w, "loose"); break;
        case Fault::open: sl_ui_write_open(w, "div", nullptr, nullptr); return;
        case Fault::long_value: sl_ui_write_button(w, "b", "B", std::string(64, 'v').c_str()); break;
        }
        sl_ui_write_section(w, "Tools");
        sl_ui_write_button(w, "warp", "Warp", "town");
        sl_ui_write_toggle(w, "fly", "Fly", p.on);
        sl_ui_write_field(w, "name", "Name", p.text.c_str());
        sl_ui_write_setting(w, "port.flag");
        sl_ui_write_setting(w, "port.unknown"); // nothing while it isn't registered
        sl_ui_write_section_close(w);
        sl_ui_write_open(w, "div", "notes", "note");
        sl_ui_write_leaf(w, "p", "line", "lede");
        sl_ui_write_text(w, p.lede_text.c_str());
        sl_ui_write_leaf(w, "span", "rich", nullptr);
        sl_ui_write_markup(w, "<b>bold</b> text");
        sl_ui_write_close(w);
        if (p.try_pages) {
            sl_ui_page_desc desc{};
            desc.title = "Inside";
            p.added = sl_ui_add_page(&desc, nullptr);
            p.removed = sl_ui_remove_page(p.self);
        }
    }
    static void act(void* user, const char* id, const char* value) {
        auto& p = *static_cast<PortPage*>(user);
        p.acts.push_back(std::string(id) + "=" + value);
        if (std::strcmp(id, "fly") == 0)
            p.on = value[0] == '1';
        sl_ui_page_desc desc{};
        desc.title = "Inside";
        p.act_added = sl_ui_add_page(&desc, nullptr);
    }
    static void field(void* user, const char* id, const char* text) {
        auto& p = *static_cast<PortPage*>(user);
        p.fields.push_back(std::string(id) + "=" + text);
        if (!p.refuse)
            p.text = text;
        p.field_removed = sl_ui_remove_page(p.self);
    }

    sl_ui_page add(const char* title = "Tools", const char* lede = nullptr) {
        sl_ui_markup_page_desc desc{};
        desc.title = title;
        desc.lede = lede;
        desc.write = &PortPage::write;
        desc.act = &PortPage::act;
        desc.field = &PortPage::field;
        desc.user = this;
        REQUIRE_EQ(sl_ui_add_markup_page(&desc, &self), SL_OK);
        return self;
    }
};

// RmlUi says some messages again on every layout at one size (a box-shadow larger than the window): once is enough.
TEST_CASE("RmlUi's message said again goes to debug, a new one at its own level") {
    struct Said {
        std::vector<std::pair<sl_log_level, std::string>> lines;
        static void sink(void* user, const sl_log_record* record) {
            if (std::strcmp(record->module, "ui") == 0)
                static_cast<Said*>(user)->lines.emplace_back(record->level, record->message);
        }
    };
    Said said;
    sl_log_sink id{};
    REQUIRE_EQ(sl_log_add_sink(&Said::sink, &said, &id), SL_OK);
    sl_log_set_level("ui", SL_LOG_DEBUG);
    sonar::ui::RmlSystem system;
    const Rml::String big = "The desired box-shadow texture dimensions (1777, 1464) are larger than the current window "
                            "region (1777, 1350). Results may be clipped.";
    for (int i = 0; i < 3; ++i)
        CHECK(system.LogMessage(Rml::Log::LT_INFO, big));
    CHECK(system.LogMessage(Rml::Log::LT_INFO, "The desired box-shadow texture dimensions (1335, 790) are larger "
                                               "than the current window region (1335, 688). Results may be clipped."));
    CHECK(system.LogMessage(Rml::Log::LT_WARNING, "a warning"));
    CHECK(system.LogMessage(Rml::Log::LT_WARNING, "a warning"));
    sl_log_set_level("ui", SL_LOG_DEFAULT);
    sl_log_remove_sink(id);

    REQUIRE_EQ(said.lines.size(), 6u);
    const sl_log_level levels[] = {SL_LOG_INFO, SL_LOG_DEBUG, SL_LOG_DEBUG, SL_LOG_INFO, SL_LOG_WARN, SL_LOG_DEBUG};
    for (size_t i = 0; i < said.lines.size(); ++i) {
        CHECK_EQ(said.lines[i].first, levels[i]);
        CHECK(said.lines[i].second.find("RmlUi: ") == 0);
    }
    // Each warning still counts, said again or not: a stylesheet that adds one is refused.
    CHECK_EQ(system.faults(), 2u);
}

TEST_CASE("the port's calls are refused before sl_ui_init and after sl_ui_shutdown") {
    const auto refused = [] {
        sl_ui_setting_rule r{};
        r.key = "sonar.video.bloom";
        r.flags = SL_UI_SETTING_HIDDEN;
        sl_ui_markup_page_desc page{};
        page.title = "Port";
        page.write = &PortPage::write;
        sl_ui_open_desc open{};
        CHECK_EQ(sl_ui_set_page_hidden(sl_ui_page{1}, 1), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_ui_set_setting_rule(&r), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_ui_set_theme_token("accent", "#ff0000"), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_ui_set_stylesheet("#sheet { width: 50%; }"), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_ui_open(nullptr), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_ui_open(&open), SL_ERROR_NOT_INITIALIZED);
        CHECK_EQ(sl_ui_add_markup_page(&page, nullptr), SL_ERROR_NOT_INITIALIZED);
        // The writer's calls do nothing without a write.
        sl_ui_write_open(nullptr, "div", nullptr, nullptr);
        sl_ui_write_text(nullptr, "text");
        sl_ui_write_close(nullptr);
    };
    refused();
    {
        Library library;
        CHECK_EQ(rule("sonar.video.bloom", SL_UI_SETTING_HIDDEN), SL_OK);
    }
    refused();
}

TEST_CASE("a hidden page leaves the rail, is refused, and comes back in its place") {
    Library library;
    add_bool("sonar.video.bloom", "Bloom");
    add_bool("sonar.video.pacing", "Pacing");
    const sl_ui_item items[] = {{SL_UI_ITEM_TEXT, "A line"}};
    const sl_ui_page game = add_items_page("Game", items, 1);
    const sl_ui_page picture = sl_ui_find_page("Picture"), display = sl_ui_find_page("Display");
    CHECK_EQ(sl_ui_set_page_hidden(sl_ui_page{0}, 1), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_set_page_hidden(sl_ui_page{999}, 1), SL_ERROR_INVALID_ARGUMENT);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    REQUIRE_EQ(Library::text("page-title"), "Picture");

    // Picture, shown, hidden: the next page on the rail shows.
    REQUIRE_EQ(sl_ui_set_page_hidden(picture, 1), SL_OK);
    library.frame(2);
    CHECK(!Library::has(nav(picture).c_str()));
    CHECK_EQ(Library::text("page-title"), "Display");
    CHECK_EQ(sl_ui_select_page(picture), SL_ERROR_INVALID_ARGUMENT);
    sl_ui_open_desc open{};
    open.page = picture;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT);
    open.flags = SL_UI_OPEN_COMPACT;
    open.page = sl_ui_page{0};
    open.pages = &picture;
    open.page_count = 1;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT);
    // A port's page likewise.
    REQUIRE_EQ(sl_ui_set_page_hidden(game, 1), SL_OK);
    library.frame();
    CHECK(!Library::has(nav(game).c_str()));
    CHECK_EQ(sl_ui_select_page(game), SL_ERROR_INVALID_ARGUMENT);
    open.pages = nullptr;
    open.page_count = 0;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT); // the port has no page to show

    // Shown again: back in its place, before Display.
    REQUIRE_EQ(sl_ui_set_page_hidden(picture, 0), SL_OK);
    REQUIRE_EQ(sl_ui_set_page_hidden(game, 0), SL_OK);
    library.frame();
    REQUIRE(Library::has(nav(picture).c_str()));
    CHECK(Library::find(nav(picture).c_str()).y < Library::find(nav(display).c_str()).y);
    CHECK(Library::has(nav(game).c_str()));
    CHECK_EQ(sl_ui_select_page(picture), SL_OK);
    library.frame();
    CHECK_EQ(Library::text("page-title"), "Picture");
}

TEST_CASE("a hidden rule removes a setting's row everywhere, until the rule goes") {
    Library library;
    CHECK_EQ(rule("sonar.video.bloom", SL_UI_SETTING_HIDDEN), SL_OK); // before it is registered
    const sl_setting bloom = add_bool("sonar.video.bloom", "Bloom");
    const sl_setting sharpen = add_bool("sonar.video.sharpen", "Sharpen");
    const sl_setting pacing = add_bool("sonar.video.pacing", "Pacing");
    const sl_setting bar = add_bool("sonar.foo.bar", "Bar");
    const sl_setting flag = add_bool("port.flag", "Flag");
    const sl_setting count = add_int("port.count", "Count", 3, 0, 10);
    const sl_ui_item items[] = {{SL_UI_ITEM_SETTING, "port.flag"}, {SL_UI_ITEM_SETTING, "port.count"}};
    const sl_ui_page game = add_items_page("Game", items, 2);
    const sl_ui_page picture = sl_ui_find_page("Picture"), display = sl_ui_find_page("Display"),
                     other = sl_ui_find_page("Other");
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    CHECK(!Library::has(Library::row(bloom).c_str()));
    CHECK(Library::has(Library::row(sharpen).c_str()));

    // After they are registered, and while shown.
    CHECK_EQ(rule("sonar.foo.bar", SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("port.flag", SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("sonar.video.pacing", SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("sonar.ui.effects", SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("sonar.ui.opacity", SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("sonar.ui.hud", SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("sonar.ui.toasts", SL_UI_SETTING_HIDDEN), SL_OK);
    library.frame();
    CHECK(!Library::has(nav(display).c_str())); // its settings hidden
    CHECK(!Library::has(nav(other).c_str()));
    library.click(nav(game));
    CHECK(!Library::has(Library::row(flag).c_str()));
    CHECK(Library::has_class(Library::row(count).c_str(), "first"));

    // The rules removed: every row back.
    CHECK_EQ(rule("sonar.video.bloom", 0), SL_OK);
    CHECK_EQ(rule("sonar.foo.bar", 0), SL_OK);
    CHECK_EQ(rule("port.flag", 0), SL_OK);
    CHECK_EQ(rule("sonar.video.pacing", 0), SL_OK);
    library.frame();
    CHECK(Library::has(Library::row(flag).c_str()));
    CHECK(Library::has(nav(display).c_str()));
    CHECK(Library::has(nav(other).c_str()));
    library.click(nav(picture));
    CHECK(Library::has(Library::row(bloom).c_str()));
    library.click(nav(other));
    CHECK(Library::has(Library::row(bar).c_str()));
    library.click(nav(display));
    CHECK(Library::has(Library::row(pacing).c_str()));
}

TEST_CASE("a locked setting's row is marked and changes nothing in the overlay") {
    Library library;
    const sl_setting flag = add_bool("port.flag", "Flag");
    const sl_setting count = add_int("port.count", "Count", 3, 0, 10);
    const sl_setting shape = add_choice("port.shape", "Shape", shapes, 5);
    const sl_setting name = add_string("port.name", "Name", "link");
    const sl_setting free = add_bool("port.free", "Free");
    const sl_ui_item items[] = {{SL_UI_ITEM_SETTING, "port.flag"},
                                {SL_UI_ITEM_SETTING, "port.count"},
                                {SL_UI_ITEM_SETTING, "port.shape"},
                                {SL_UI_ITEM_SETTING, "port.name"},
                                {SL_UI_ITEM_SETTING, "port.free"}};
    const sl_ui_page game = add_items_page("Game", items, 5);
    CHECK_EQ(rule("port.flag", SL_UI_SETTING_LOCKED, "Kept on for the boat race"), SL_OK);
    CHECK_EQ(rule("port.count", SL_UI_SETTING_LOCKED), SL_OK);
    CHECK_EQ(rule("port.shape", SL_UI_SETTING_LOCKED), SL_OK);
    CHECK_EQ(rule("port.name", SL_UI_SETTING_LOCKED), SL_OK);
    REQUIRE_EQ(sl_ui_select_page(game), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    const std::string flag_row = Library::row(flag), count_row = Library::row(count), shape_row = Library::row(shape),
                      name_row = Library::row(name);

    // Marked, focused like any row, its note in its details.
    CHECK(Library::has_class(flag_row.c_str(), "locked"));
    CHECK(!Library::has_class(Library::row(free).c_str(), "locked"));
    CHECK(Library::text(flag_row.c_str()).find("SET BY PORT") != std::string::npos);
    CHECK(Library::has_class(flag_row.c_str(), "focus"));
    CHECK(Library::text("detail-port").find("Kept on for the boat race") != std::string::npos);
    library.click(count_row, 0.05f);
    CHECK(Library::has_class(count_row.c_str(), "focus"));
    CHECK(Library::text("detail-port").find("Set by this port") != std::string::npos);

    // The mouse, keys and the gamepad change nothing.
    library.click("sw-" + flag_row);
    library.key(key_return);
    library.key(key_left);
    library.key(key_right);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    CHECK_EQ(sl_settings_get_bool(flag), 0);
    library.click("tr-" + count_row, 1.0f);
    library.key(key_right);
    library.pad(SL_INPUT_GAMEPAD_DPAD_RIGHT);
    const View bar = Library::find(("tr-" + count_row).c_str());
    library.move(bar.x + 1, bar.y + bar.height * 0.5f);
    library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, true);
    library.move(bar.x + bar.width * 0.8f, bar.y + bar.height * 0.5f);
    library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, false);
    library.frame();
    CHECK_EQ(sl_settings_get_int(count), int64_t{3});
    library.click("sel-" + shape_row);
    CHECK(Library::has_class("popup", "hidden"));
    library.key(key_return);
    CHECK(Library::has_class("popup", "hidden"));
    library.key(key_right);
    CHECK_EQ(sl_settings_get_choice(shape), 0u);
    library.click("in-" + name_row);
    library.replace_text("zelda");
    CHECK_EQ(string_of(name), "link");
    library.frame();
    CHECK_EQ(Library::text(("in-" + name_row).c_str()), "link");

    // The settings API still changes it; Undo and Reset page leave it.
    REQUIRE_EQ(sl_settings_set_bool(flag, 1), SL_OK);
    library.click("sw-" + Library::row(free));
    CHECK_EQ(sl_settings_get_bool(free), 1);
    library.click("undo");
    CHECK_EQ(sl_settings_get_bool(free), 0);
    CHECK_EQ(sl_settings_get_bool(flag), 1);
    REQUIRE_EQ(sl_settings_set_int(count, 7), SL_OK);
    library.click("reset");
    CHECK_EQ(sl_settings_get_int(count), int64_t{7});
    CHECK_EQ(sl_settings_get_bool(flag), 1);

    // Unlocked: it changes again.
    CHECK_EQ(rule("port.flag", 0), SL_OK);
    library.frame();
    CHECK(!Library::has_class(flag_row.c_str(), "locked"));
    library.click("sw-" + flag_row);
    CHECK_EQ(sl_settings_get_bool(flag), 0);
}

TEST_CASE("an unavailable setting's row is marked, says why and changes nothing in the overlay") {
    Library library;
    const sl_setting flag = add_bool("port.flag", "Flag");
    const sl_setting count = add_int("port.count", "Count", 3, 0, 10);
    const sl_setting free = add_bool("port.free", "Free");
    const sl_ui_item items[] = {
        {SL_UI_ITEM_SETTING, "port.flag"}, {SL_UI_ITEM_SETTING, "port.count"}, {SL_UI_ITEM_SETTING, "port.free"}};
    const sl_ui_page game = add_items_page("Game", items, 3);
    REQUIRE_EQ(sl_settings_set_available(flag, 0, "Needs a GPU with compute shaders"), SL_OK);
    REQUIRE_EQ(sl_settings_set_available(count, 0, nullptr), SL_OK);
    REQUIRE_EQ(sl_ui_select_page(game), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    const std::string flag_row = Library::row(flag), count_row = Library::row(count), free_row = Library::row(free);

    CHECK(Library::has_class(flag_row.c_str(), "locked"));
    CHECK(!Library::has_class(free_row.c_str(), "locked"));
    CHECK(Library::text(flag_row.c_str()).find("NOT AVAILABLE") != std::string::npos);
    CHECK(Library::text(flag_row.c_str()).find("SET BY PORT") == std::string::npos);
    CHECK(Library::text("detail-unavailable").find("Needs a GPU with compute shaders") != std::string::npos);
    CHECK(!Library::has("detail-port"));
    library.click(count_row, 0.05f);
    CHECK(Library::text("detail-unavailable").find("Not available on this system") != std::string::npos);

    // The mouse and keys change nothing; Undo and Reset page leave it.
    library.click("sw-" + flag_row);
    library.key(key_return);
    CHECK_EQ(sl_settings_get_bool(flag), 0);
    library.click("tr-" + count_row, 1.0f);
    library.key(key_right);
    CHECK_EQ(sl_settings_get_int(count), int64_t{3});
    REQUIRE_EQ(sl_settings_set_bool(flag, 1), SL_OK);
    library.click("sw-" + free_row);
    library.click("undo");
    CHECK_EQ(sl_settings_get_bool(free), 0);
    CHECK_EQ(sl_settings_get_bool(flag), 1);
    library.click("reset");
    CHECK_EQ(sl_settings_get_bool(flag), 1);

    // An experimental WIP unavailable note renders the EXPERIMENTAL WIP tag and keeps the switch off visually.
    REQUIRE_EQ(sl_settings_set_bool(flag, 1), SL_OK);
    REQUIRE_EQ(sl_settings_set_available(flag, 0, "Experimental WIP: temporarily disabled"), SL_OK);
    library.frame();
    CHECK(Library::has_class(flag_row.c_str(), "locked"));
    CHECK(!Library::has_class(("sw-" + flag_row).c_str(), "on"));
    CHECK(Library::text(flag_row.c_str()).find("EXPERIMENTAL WIP") != std::string::npos);

    // Available again: the row is plain and changes.
    REQUIRE_EQ(sl_settings_set_available(flag, 1, nullptr), SL_OK);
    library.frame();
    CHECK(!Library::has_class(flag_row.c_str(), "locked"));
    CHECK(Library::text(flag_row.c_str()).find("NOT AVAILABLE") == std::string::npos);
    CHECK(Library::text(flag_row.c_str()).find("EXPERIMENTAL WIP") == std::string::npos);
    library.click("sw-" + flag_row);
    CHECK_EQ(sl_settings_get_bool(flag), 0);
}

TEST_CASE("an unavailable choice is grayed out, says why and cannot be selected in the overlay") {
    Library library;
    const sl_setting mode = add_choice("port.mode", "Mode");
    const sl_setting shape = add_choice("port.shape", "Shape", shapes, 5);
    const sl_ui_item items[] = {{SL_UI_ITEM_SETTING, "port.mode"}, {SL_UI_ITEM_SETTING, "port.shape"}};
    const sl_ui_page game = add_items_page("Game", items, 2);
    REQUIRE_EQ(sl_settings_set_choice_available(mode, 2, 0, "Needs ray queries: mid is drawn instead"), SL_OK);
    REQUIRE_EQ(sl_settings_set_choice_available(shape, 4, 0, nullptr), SL_OK);
    REQUIRE_EQ(sl_ui_select_page(game), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    const std::string mode_row = Library::row(mode), shape_row = Library::row(shape);

    // The row stays open; its unavailable segment is dimmed and the details say why.
    CHECK(!Library::has_class(mode_row.c_str(), "locked"));
    CHECK(Library::has_class(("seg-" + mode_row + "-2").c_str(), "unavailable"));
    CHECK(!Library::has_class(("seg-" + mode_row + "-1").c_str(), "unavailable"));
    CHECK(Library::text(mode_row.c_str()).find("NOT AVAILABLE") == std::string::npos);
    CHECK(Library::text("detail-unavailable-2").find("High: Needs ray queries: mid is drawn instead") !=
          std::string::npos);
    CHECK(!Library::has("detail-unavailable-1"));
    CHECK(!Library::has("detail-unavailable"));

    // Clicking or stepping onto the unavailable segment does not select it.
    library.click("seg-" + mode_row + "-2");
    CHECK_EQ(sl_settings_get_choice(mode), 0u);
    library.key(key_right);
    CHECK_EQ(sl_settings_get_choice(mode), 1u);
    library.key(key_right);
    CHECK_EQ(sl_settings_get_choice(mode), 1u); // skips unavailable choice 2

    // If set programmatically (e.g. saved before switching backend), the row shows NOT AVAILABLE.
    REQUIRE_EQ(sl_settings_set_choice(mode, 2), SL_OK);
    library.frame();
    CHECK(Library::text(mode_row.c_str()).find("NOT AVAILABLE") != std::string::npos);

    // A select's list marks unavailable entries too and ignores clicks on them.
    library.click("sel-" + shape_row);
    REQUIRE(Library::has("pick-4"));
    CHECK(Library::has_class("pick-4", "unavailable"));
    CHECK(!Library::has_class("pick-3", "unavailable"));
    CHECK(Library::text("pick-4").find("NOT AVAILABLE") != std::string::npos);
    library.click("pick-4");
    CHECK_EQ(sl_settings_get_choice(shape), 0u);
    library.click("pick-3");
    CHECK_EQ(sl_settings_get_choice(shape), 3u);
    CHECK(Library::text("detail-unavailable-4").find("Star: Not available on this system") != std::string::npos);

    // Available again: plain and selectable.
    REQUIRE_EQ(sl_settings_set_choice_available(mode, 2, 1, nullptr), SL_OK);
    library.click(mode_row);
    library.frame();
    CHECK(!Library::has_class(("seg-" + mode_row + "-2").c_str(), "unavailable"));
    CHECK(Library::text(mode_row.c_str()).find("NOT AVAILABLE") == std::string::npos);
    CHECK(!Library::has("detail-unavailable-2"));
    library.click("seg-" + mode_row + "-1");
    CHECK_EQ(sl_settings_get_choice(mode), 1u);
    library.click("seg-" + mode_row + "-2");
    CHECK_EQ(sl_settings_get_choice(mode), 2u);
}

TEST_CASE("a setting rule is refused when it is not one") {
    Library library;
    CHECK_EQ(sl_ui_set_setting_rule(nullptr), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rule(nullptr, SL_UI_SETTING_HIDDEN), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rule("", SL_UI_SETTING_HIDDEN), SL_ERROR_INVALID_ARGUMENT);
    const std::string long_key(SL_SETTINGS_KEY_SIZE, 'k'), key(SL_SETTINGS_KEY_SIZE - 1, 'k');
    CHECK_EQ(rule(long_key.c_str(), SL_UI_SETTING_HIDDEN), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rule(key.c_str(), SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("port.x", 0x4), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rule("port.x", SL_UI_SETTING_HIDDEN | SL_UI_SETTING_LOCKED), SL_ERROR_INVALID_ARGUMENT);
    const std::string long_note(SL_UI_NOTE_SIZE, 'n'), note(SL_UI_NOTE_SIZE - 1, 'n');
    CHECK_EQ(rule("port.x", SL_UI_SETTING_LOCKED, long_note.c_str()), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rule("port.x", SL_UI_SETTING_LOCKED, ""), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(rule("port.x", SL_UI_SETTING_LOCKED, note.c_str()), SL_OK);
    // 256 keys, then no more; a key's rule changed or removed still is.
    for (int i = 2; i < SL_UI_MAX_SETTING_RULES; ++i)
        REQUIRE_EQ(rule(("port.k" + std::to_string(i)).c_str(), SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("port.one_more", SL_UI_SETTING_HIDDEN), SL_ERROR_BUSY);
    CHECK_EQ(rule("port.x", SL_UI_SETTING_HIDDEN), SL_OK);
    CHECK_EQ(rule("port.x", 0), SL_OK);
    CHECK_EQ(rule("port.one_more", SL_UI_SETTING_HIDDEN), SL_OK);
}

TEST_CASE("the theme's tokens color the sheet, and the derived ones follow theirs") {
    Library library;
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    const sl_ui_page saves = sl_ui_find_page("Saves");
    const std::string current = nav(saves);
    REQUIRE_EQ(sl_ui_select_page(saves), SL_OK);
    library.settle(); // the rail's colors are past their transitions
    REQUIRE(Library::has_class(current.c_str(), "current"));
    const std::string accent = property("brand-mark", "background-color"),
                      soft = property(current.c_str(), "background-color"),
                      mark_radius = property("brand-mark", "border-top-left-radius");
    REQUIRE(!accent.empty());
    REQUIRE(!soft.empty());
    REQUIRE(!mark_radius.empty());

    // The accent, and accent-soft after it at sonarlib's alpha until it is set itself.
    REQUIRE_EQ(sl_ui_set_theme_token("accent", "#ff0000"), SL_OK);
    REQUIRE_EQ(sl_ui_set_theme_token("radius", "20dp"), SL_OK);
    library.settle();
    const std::string red = property("brand-mark", "background-color"),
                      red_soft = property(current.c_str(), "background-color");
    CHECK(red != accent);
    CHECK(red_soft != soft);
    CHECK(red_soft != red);
    CHECK_EQ(property("sheet", "--accent"), "#ff0000");
    CHECK_EQ(property("sheet", "--accent-soft"), "#ff000029");
    CHECK_EQ(property("sheet", "--radius-mark"), "9dp");
    CHECK(property("brand-mark", "border-top-left-radius") != mark_radius);
    REQUIRE_EQ(sl_ui_set_theme_token("accent", "#f00"), SL_OK);
    library.settle();
    CHECK_EQ(property("brand-mark", "background-color"), red);
    CHECK_EQ(property(current.c_str(), "background-color"), red_soft);
    REQUIRE_EQ(sl_ui_set_theme_token("accent-soft", "#00ff0080"), SL_OK);
    REQUIRE_EQ(sl_ui_set_theme_token("radius-mark", "2dp"), SL_OK);
    library.settle();
    CHECK(property(current.c_str(), "background-color") != red_soft);
    CHECK_EQ(property("sheet", "--accent-soft"), "#00ff0080");
    CHECK_EQ(property("sheet", "--radius-mark"), "2dp");

    // NULL gives sonarlib's back.
    for (const char* name : {"accent", "accent-soft", "radius", "radius-mark"})
        REQUIRE_EQ(sl_ui_set_theme_token(name, nullptr), SL_OK);
    library.settle();
    CHECK_EQ(property(current.c_str(), "background-color"), soft);
    CHECK_EQ(property(current.c_str(), "background-color"), soft);
    CHECK_EQ(property("brand-mark", "border-top-left-radius"), mark_radius);

    // Refused: a name not a token's, and a value not of its kind.
    CHECK_EQ(sl_ui_set_theme_token(nullptr, "#fff"), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_set_theme_token("nope", "#fff"), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_set_theme_token("--accent", "#fff"), SL_ERROR_INVALID_ARGUMENT);
    for (const char* bad : {"red", "#12", "#12345", "#1234567", "#12345g", "#fff;", "", "4dp"})
        CHECK_EQ(sl_ui_set_theme_token("accent", bad), SL_ERROR_INVALID_ARGUMENT);
    for (const char* bad : {"4", "4px", "#fff", "4dp;", "1.2.3dp", "-4dp", "", "12345678901234dp"})
        CHECK_EQ(sl_ui_set_theme_token("radius", bad), SL_ERROR_INVALID_ARGUMENT);
    for (const char* good : {"#abc", "#AABBCC", "#aabbcc80"})
        CHECK_EQ(sl_ui_set_theme_token("sheet", good), SL_OK);
    for (const char* good : {"4dp", "0dp", "2.5dp"})
        CHECK_EQ(sl_ui_set_theme_token("radius-box", good), SL_OK);
}

TEST_CASE("a port's stylesheet wins over sonarlib's, and one RmlUi can't read is refused") {
    Library library;
    Warnings warnings;
    Sink sink(warnings);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    const std::string size = property("page-title", "font-size"), color = property("page-title", "color");
    REQUIRE(!size.empty());

    // A rule of the port's wins a tie with sonarlib's, and reads the tokens.
    REQUIRE_EQ(sl_ui_set_stylesheet("#page-title { font-size: 40dp; color: var(--warn); }"), SL_OK);
    library.frame();
    const std::string port_size = property("page-title", "font-size");
    CHECK(port_size != size);
    CHECK(property("page-title", "color") != color);

    // Refused, the sheet before kept, and RmlUi's message in the log.
    const size_t before = warnings.lines.size();
    CHECK_EQ(sl_ui_set_stylesheet("#page-title { font-size: 40dp; color: var(--warn) }} {{ x"),
             SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_set_stylesheet("#page-title { font-size: purple; }"), SL_ERROR_INVALID_ARGUMENT);
    CHECK(warnings.lines.size() > before);
    library.frame();
    CHECK_EQ(property("page-title", "font-size"), port_size);
    // @import reads no file.
    const uint64_t opens = sonar::fs::open_count();
    CHECK_EQ(sl_ui_set_stylesheet("@import \"other.rcss\";\n#page-title { font-size: 12dp; }"),
             SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sonar::fs::open_count(), opens);
    CHECK_EQ(sonar::ui_file_opens(), 0u);
    const std::string huge(SL_UI_STYLESHEET_MAX_LEN + 1, ' ');
    CHECK_EQ(sl_ui_set_stylesheet(huge.c_str()), SL_ERROR_INVALID_ARGUMENT);
    library.frame();
    CHECK_EQ(property("page-title", "font-size"), port_size);

    // Cleared: sonarlib's alone.
    REQUIRE_EQ(sl_ui_set_stylesheet(nullptr), SL_OK);
    library.frame();
    CHECK_EQ(property("page-title", "font-size"), size);
    CHECK_EQ(property("page-title", "color"), color);
    REQUIRE_EQ(sl_ui_set_stylesheet(""), SL_OK);
}

// A page of three boxes as wide as their text: in the port's family, in a family never added, and Cyrillic in the
// sheet's own font, which has Latin script alone. Its write tries to add a font too.
struct FontProbes {
    const sl_ui_font_desc* font = nullptr;
    sl_result added_in_write = SL_OK;

    static void write(void* user, sl_ui_writer* writer) {
        auto& p = *static_cast<FontProbes*>(user);
        p.added_in_write = sl_ui_add_font(p.font);
        sl_ui_write_leaf(writer, "div", "named", "probe named");
        sl_ui_write_text(writer, "Port");
        sl_ui_write_leaf(writer, "div", "missing", "probe missing");
        sl_ui_write_text(writer, "Port");
        sl_ui_write_leaf(writer, "div", "cyrillic", "probe");
        sl_ui_write_text(writer, "\xD0\x96\xD0\x96\xD0\x96\xD0\x96");
    }

    // The three widths, shown with the font given before the page was added, or none.
    std::vector<float> widths(Library& library) {
        REQUIRE_EQ(sl_ui_set_stylesheet(".probe { display: inline-block; } .named { font-family: \"Port Mono\"; } "
                                        ".missing { font-family: \"Never Added\"; }"),
                   SL_OK);
        sl_ui_markup_page_desc desc{};
        desc.title = "Fonts";
        desc.write = &FontProbes::write;
        desc.user = this;
        sl_ui_open_desc open{};
        REQUIRE_EQ(sl_ui_add_markup_page(&desc, &open.page), SL_OK);
        REQUIRE_EQ(sl_ui_open(&open), SL_OK);
        library.settle();
        return {Library::find("port-named").width, Library::find("port-missing").width,
                Library::find("port-cyrillic").width};
    }
};

#if !SONAR_TEST_COMPACT_FONTS
TEST_CASE("a port's font is drawn by its family, and as a fallback for the characters the sheet's font lacks") {
    const sonar::ui::EmbeddedFile* mono = sonar::ui::find_embedded("JetBrainsMono-Regular.ttf");
    REQUIRE(mono != nullptr);
    sl_ui_font_desc font{};
    font.data = mono->data;
    font.size = mono->size;
    font.family = "Port Mono";
    font.flags = SL_UI_FONT_FALLBACK;
    CHECK_EQ(sl_ui_add_font(&font), SL_ERROR_NOT_INITIALIZED);

    std::vector<float> without, with;
    {
        Library library;
        Warnings warnings;
        Sink sink(warnings);
        FontProbes probes;
        without = probes.widths(library);
    }
    {
        Library library;
        Warnings warnings;
        Sink sink(warnings);
        REQUIRE_EQ(sl_ui_add_font(&font), SL_OK);
        FontProbes probes;
        probes.font = &font;
        with = probes.widths(library);
        CHECK_EQ(probes.added_in_write, SL_ERROR_BUSY);

        // Refused: no font, no bytes, too heavy, a flag it doesn't know, and bytes that are not a font.
        CHECK_EQ(sl_ui_add_font(nullptr), SL_ERROR_INVALID_ARGUMENT);
        sl_ui_font_desc bad = font;
        bad.data = nullptr;
        CHECK_EQ(sl_ui_add_font(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad = font;
        bad.size = 0;
        CHECK_EQ(sl_ui_add_font(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad = font;
        bad.weight = 1001;
        CHECK_EQ(sl_ui_add_font(&bad), SL_ERROR_INVALID_ARGUMENT);
        bad = font;
        bad.flags = 0x2;
        CHECK_EQ(sl_ui_add_font(&bad), SL_ERROR_INVALID_ARGUMENT);
        const std::vector<uint8_t> junk(256, 0x5a);
        bad = font;
        bad.data = junk.data();
        bad.size = junk.size();
        CHECK_EQ(sl_ui_add_font(&bad), SL_ERROR_INVALID_ARGUMENT);
        // The same file under the name it gives itself, at its own weight.
        bad = font;
        bad.family = nullptr;
        bad.flags = 0;
        CHECK_EQ(sl_ui_add_font(&bad), SL_OK);
    }
    // Without the fallback, the sheet's font draws its box for a character it lacks.
    CHECK(with[0] > without[0]);   // the family the port named
    CHECK_EQ(with[1], without[1]); // a family nobody added
    CHECK(with[2] > without[2]);   // the fallback's Cyrillic
}
#endif

TEST_CASE("the compact sheet shows the pages it lists, without the rail") {
    Library library;
    add_bool("sonar.video.bloom", "Bloom");
    const sl_ui_item items[] = {{SL_UI_ITEM_TEXT, "A line"}};
    sl_ui_open_desc open{};
    open.flags = SL_UI_OPEN_COMPACT;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT); // the port has no page
    const sl_ui_page map = add_items_page("Map", items, 1), items_page = add_items_page("Items", items, 1);
    const sl_ui_page saves = sl_ui_find_page("Saves"), picture = sl_ui_find_page("Picture");

    // Refusals.
    open.flags = 0x2;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT);
    const sl_ui_page listed[] = {items_page, saves};
    open.flags = 0;
    open.pages = listed;
    open.page_count = 2;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT); // pages without COMPACT
    open.flags = SL_UI_OPEN_COMPACT;
    open.page = map;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT); // the first page not listed
    open.page = sl_ui_page{0};
    const sl_ui_page bad[] = {items_page, sl_ui_page{999}};
    open.pages = bad;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT);
    const sl_ui_page twice[] = {items_page, items_page};
    open.pages = twice;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT);
    open.pages = nullptr;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT); // a count without pages
    open.page_count = SL_UI_MAX_PAGES + 1;
    open.pages = listed;
    CHECK_EQ(sl_ui_open(&open), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_is_visible(), 0);

    // Listed: Items and Saves, Items first; Q and E between them alone, the hints' Pages with two.
    open.pages = listed;
    open.page_count = 2;
    REQUIRE_EQ(sl_ui_open(&open), SL_OK);
    CHECK_EQ(sl_ui_is_visible(), 1);
    library.frame();
    CHECK(Library::has_class("sheet", "compact"));
    CHECK_EQ(property("rail", "display"), "none"); // RmlUi lays it out no more: its box is as it was
    CHECK_EQ(Library::text("page-title"), "Items");
    CHECK(Library::text("hints").find("Pages") != std::string::npos);
    library.key(key_e);
    CHECK_EQ(Library::text("page-title"), "Saves");
    library.key(key_e);
    CHECK_EQ(Library::text("page-title"), "Saves");
    library.key(key_q);
    library.key(key_q);
    CHECK_EQ(Library::text("page-title"), "Items");
    library.pad(SL_INPUT_GAMEPAD_RIGHT_SHOULDER);
    CHECK_EQ(Library::text("page-title"), "Saves");
    CHECK_EQ(sl_ui_select_page(picture), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_select_page(map), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_select_page(items_page), SL_OK);
    library.frame();
    CHECK_EQ(Library::text("page-title"), "Items");
    const View sheet = Library::find("sheet");

    // One page: no Pages in the hints. The first page by `page`.
    open.pages = listed + 1;
    open.page_count = 1;
    REQUIRE_EQ(sl_ui_open(&open), SL_OK);
    library.frame();
    CHECK_EQ(Library::text("page-title"), "Saves");
    CHECK(Library::text("hints").find("Pages") == std::string::npos);
    open.pages = listed;
    open.page_count = 2;
    open.page = saves;
    REQUIRE_EQ(sl_ui_open(&open), SL_OK);
    library.frame();
    CHECK_EQ(Library::text("page-title"), "Saves");

    // NULL: the port's own, in the rail's order.
    open.page = sl_ui_page{0};
    open.pages = nullptr;
    open.page_count = 0;
    REQUIRE_EQ(sl_ui_open(&open), SL_OK);
    library.frame();
    CHECK_EQ(Library::text("page-title"), "Map");
    library.key(key_e);
    CHECK_EQ(Library::text("page-title"), "Items");
    library.key(key_e);
    CHECK_EQ(Library::text("page-title"), "Items");
    CHECK_EQ(sl_ui_select_page(saves), SL_ERROR_INVALID_ARGUMENT);

    // Hidden and shown again: the whole sheet, wider, with its rail.
    library.key(key_escape);
    CHECK_EQ(sl_ui_is_visible(), 0);
    library.key(key_f1);
    CHECK_EQ(sl_ui_is_visible(), 1);
    library.frame();
    CHECK(!Library::has_class("sheet", "compact"));
    CHECK_EQ(property("rail", "display"), "flex");
    CHECK(Library::find("sheet").width > sheet.width);
    CHECK(Library::has(nav(picture).c_str()));
    CHECK_EQ(sl_ui_select_page(saves), SL_OK);
    // NULL opens it as sl_ui_show does.
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    REQUIRE_EQ(sl_ui_open(nullptr), SL_OK);
    library.frame();
    CHECK(!Library::has_class("sheet", "compact"));
}

TEST_CASE("a markup page writes the port's elements and calls it back") {
    Library library;
    Warnings warnings;
    Sink sink(warnings);
    add_bool("sonar.video.bloom", "Bloom"); // Picture opens first
    const sl_setting flag = add_bool("port.flag", "Flag");
    PortPage port;
    const sl_ui_page tools = port.add("Tools", "Tools of this port");
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    CHECK_EQ(port.writes, 0); // another page shows
    REQUIRE(Library::has(nav(tools).c_str()));
    library.click(nav(tools));
    const int writes = port.writes;
    CHECK(writes > 0);
    library.frame(3);
    CHECK_EQ(port.writes, writes + 3); // once a frame

    // What it wrote, its ids as port-<id>.
    CHECK_EQ(Library::text("page-title"), "Tools");
    CHECK_EQ(Library::text("page-lede"), "Tools of this port");
    CHECK(Library::text("page-body").find("Tools") != std::string::npos); // the section's header
    REQUIRE(Library::has("port-warp"));
    CHECK(Library::text("port-warp").find("Warp") != std::string::npos);
    CHECK(Library::has_class("port-warp", "first"));
    CHECK(Library::has("port-fly"));
    CHECK(!Library::has_class("port-fly", "first"));
    CHECK(Library::has("pf-name"));
    CHECK_EQ(Library::text("pf-name"), "Link");
    CHECK(Library::has(Library::row(flag).c_str()));
    CHECK(Library::has_class("port-notes", "note"));
    CHECK_EQ(Library::text("port-line"), "a <b> & c");
    CHECK(Library::has_class("port-line", "lede"));
    CHECK_EQ(Library::text("port-rich"), "bold text");
    CHECK(!Library::has("warp"));

    // The button by the mouse, Return and South; adding a page inside the callback is refused.
    library.click("port-warp");
    REQUIRE_EQ(port.acts.size(), size_t{1});
    CHECK_EQ(port.acts[0], "warp=town");
    CHECK_EQ(port.act_added, SL_ERROR_BUSY);
    CHECK(Library::has_class("port-warp", "focus"));
    library.key(key_return);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    CHECK_EQ(port.acts.size(), size_t{3});
    // The toggle asks for the value it doesn't show, and shows what the next write says.
    CHECK(!Library::has_class("port-fly", "on"));
    library.click("port-fly");
    CHECK_EQ(port.acts.back(), "fly=1");
    library.frame();
    library.key(key_return);
    CHECK_EQ(port.acts.back(), "fly=0");
    library.key(key_up);
    CHECK(Library::has_class("port-warp", "focus"));
    library.key(key_down);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    CHECK_EQ(port.acts.back(), "fly=1");

    // The field: clicked and typed, its text kept from frame to frame while the page writes the same, then given;
    // removing a page inside the callback is refused.
    library.click("pf-name");
    library.event(SL_UI_EVENT_KEY, key_ctrl, true);
    library.event(SL_UI_EVENT_KEY, key_a, true);
    library.event(SL_UI_EVENT_KEY, key_a, false);
    library.event(SL_UI_EVENT_KEY, key_ctrl, false);
    library.type("Zelda");
    library.frame(3);
    CHECK_EQ(Library::text("pf-name"), "Zelda");
    library.key(key_return);
    REQUIRE_EQ(port.fields.size(), size_t{1});
    CHECK_EQ(port.fields[0], "name=Zelda");
    CHECK_EQ(port.field_removed, SL_ERROR_BUSY);
    library.frame();
    CHECK_EQ(Library::text("pf-name"), "Zelda");
    // By the keys: Return on its row into it, typed, Return gives it.
    REQUIRE(Library::has_class("port-name", "focus"));
    library.key(key_return);
    library.replace_text("Ganon");
    CHECK_EQ(port.fields.back(), "name=Ganon");
    // By the gamepad: South into it.
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    library.replace_text("Navi");
    CHECK_EQ(port.fields.back(), "name=Navi");
    // Text the port refuses: the field shows what it keeps.
    port.refuse = true;
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    library.replace_text("Bad");
    CHECK_EQ(port.fields.back(), "name=Bad");
    CHECK_EQ(Library::text("pf-name"), "Navi");
    port.refuse = false;
    // The setting's row, as on any page.
    library.click("sw-" + Library::row(flag));
    CHECK_EQ(sl_settings_get_bool(flag), 1);
    // The details show for a markup page that wrote a setting.
    CHECK(Library::text("details").find("port.flag") != std::string::npos);

    // Inside write, adding and removing pages is refused.
    port.try_pages = true;
    library.frame();
    port.try_pages = false;
    CHECK_EQ(port.added, SL_ERROR_BUSY);
    CHECK_EQ(port.removed, SL_ERROR_BUSY);

    // Each fault: the one line, and the log once until it writes without one.
    for (const PortPage::Fault fault :
         {PortPage::Fault::tag, PortPage::Fault::id, PortPage::Fault::repeat, PortPage::Fault::close,
          PortPage::Fault::deep, PortPage::Fault::text, PortPage::Fault::open, PortPage::Fault::long_value}) {
        const int logged = warnings.count("could not be drawn");
        port.fault = fault;
        library.frame(3);
        CHECK_EQ(Library::text("pm-fault-text"), "This page could not be drawn");
        CHECK(!Library::has("port-warp"));
        CHECK_EQ(warnings.count("could not be drawn"), logged + 1);
        CHECK_EQ(warnings.count("\"Tools\""), logged + 1);
        port.fault = PortPage::Fault::none;
        library.frame();
        CHECK(Library::has("port-warp"));
        CHECK(!Library::has("pm-fault-text"));
    }
    CHECK(warnings.count("is not one the sheet shows") > 0);
    CHECK(warnings.count("written twice") > 0);
    CHECK(warnings.count("text outside a leaf") > 0);
    CHECK(warnings.count("left open") > 0);

    // Not written while another page shows, nor while hidden.
    library.key(key_q);
    REQUIRE(Library::text("page-title") != "Tools");
    int now = port.writes;
    library.frame(3);
    CHECK_EQ(port.writes, now);
    REQUIRE_EQ(sl_ui_select_page(tools), SL_OK);
    library.frame();
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    now = port.writes;
    library.frame(3);
    CHECK_EQ(port.writes, now);

    // Removed.
    REQUIRE_EQ(sl_ui_remove_page(tools), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    CHECK(!Library::has(nav(tools).c_str()));
}

TEST_CASE("a markup page is refused when it is not one") {
    Library library;
    sl_ui_markup_page_desc desc{};
    CHECK_EQ(sl_ui_add_markup_page(nullptr, nullptr), SL_ERROR_INVALID_ARGUMENT);
    desc.write = &PortPage::write;
    CHECK_EQ(sl_ui_add_markup_page(&desc, nullptr), SL_ERROR_INVALID_ARGUMENT); // no title
    const std::string long_title(SL_UI_TITLE_SIZE, 't');
    desc.title = long_title.c_str();
    CHECK_EQ(sl_ui_add_markup_page(&desc, nullptr), SL_ERROR_INVALID_ARGUMENT);
    desc.title = "Port";
    desc.write = nullptr;
    CHECK_EQ(sl_ui_add_markup_page(&desc, nullptr), SL_ERROR_INVALID_ARGUMENT);
    PortPage port;
    desc.write = &PortPage::write;
    desc.user = &port;
    sl_ui_page page{0};
    for (int i = 11; i < SL_UI_MAX_PAGES; ++i)
        REQUIRE_EQ(sl_ui_add_markup_page(&desc, &page), SL_OK);
    CHECK_EQ(sl_ui_add_markup_page(&desc, nullptr), SL_ERROR_BUSY);
    CHECK_EQ(sl_ui_remove_page(page), SL_OK);
    CHECK_EQ(sl_ui_add_markup_page(&desc, nullptr), SL_OK);
}

TEST_CASE("a hidden frame does nothing with the port's rules, theme, sheet and markup page set") {
    RecordingRenderer renderer;
    Library library;
    add_bool("sonar.video.bloom", "Bloom");
    add_bool("port.flag", "Flag");
    REQUIRE(sonar::ui_set_renderer(&renderer));
    PortPage port;
    const sl_ui_page tools = port.add();
    REQUIRE_EQ(rule("sonar.video.bloom", SL_UI_SETTING_LOCKED, "Kept"), SL_OK);
    REQUIRE_EQ(rule("sonar.video.sharpen", SL_UI_SETTING_HIDDEN), SL_OK);
    REQUIRE_EQ(sl_ui_set_theme_token("accent", "#ff8800"), SL_OK);
    REQUIRE_EQ(sl_ui_set_theme_token("radius", "6dp"), SL_OK);
    REQUIRE_EQ(sl_ui_set_stylesheet("#port-warp { margin-top: 4dp; }"), SL_OK);
    REQUIRE_EQ(sl_ui_set_page_hidden(sl_ui_find_page("Classes"), 1), SL_OK);
    sl_ui_open_desc open{};
    open.flags = SL_UI_OPEN_COMPACT;
    REQUIRE_EQ(sl_ui_open(&open), SL_OK);
    REQUIRE_EQ(sl_ui_select_page(tools), SL_OK);
    library.frame(3);
    REQUIRE(Library::has("port-warp"));
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame();
    const uint64_t updates = sonar::ui_update_count();
    const int writes = port.writes;

    allocations.store(0);
    news.store(0);
    counting_new.store(true);
    for (int i = 0; i < 1000; ++i) {
        sl_ui_frame_desc desc{};
        desc.width = width;
        desc.height = height;
        if (sl_ui_frame(&desc) != SL_OK)
            break;
    }
    counting_new.store(false);
    CHECK_EQ(allocations.load(), uint64_t{0});
    CHECK_EQ(news.load(), uint64_t{0});
    CHECK_EQ(sonar::ui_update_count(), updates);
    CHECK_EQ(renderer.last_commands, 0u);
    CHECK_EQ(port.writes, writes);
}

// ---- Effects ----

namespace {

// What a stream holds.
struct Ops {
    uint32_t draws = 0, masks = 0, pushes = 0, pops = 0, composites = 0, from_base = 0, transformed = 0, gradients = 0,
             masked = 0;
    bool blur = false, saturate = false; // a composite from the base has them
    bool baked_drawn = false;            // a draw of a baked texture
};

Ops ops_of(const sonar::ui::UiStream& stream, const std::set<uint64_t>& baked = {}) {
    using sonar::ui::UiOp;
    Ops o;
    for (uint32_t i = 0; i < stream.command_count; ++i) {
        const sonar::ui::UiCommand& c = stream.commands[i];
        o.draws += c.op == UiOp::draw;
        o.masks += c.op == UiOp::clip_mask;
        o.pushes += c.op == UiOp::push_layer;
        o.pops += c.op == UiOp::pop_layer;
        o.composites += c.op == UiOp::composite;
        o.transformed += c.transform != 0;
        o.gradients += c.op == UiOp::draw && c.gradient != 0;
        o.masked += c.masked;
        o.baked_drawn = o.baked_drawn || (c.op == UiOp::draw && baked.count(c.texture));
        if (c.op == UiOp::composite && c.source == 0) {
            ++o.from_base;
            for (uint32_t f = c.first_filter; f < c.first_filter + c.filter_count; ++f) {
                o.blur = o.blur || stream.filters[f].kind == sonar::ui::UiFilterKind::blur;
                o.saturate = o.saturate || stream.filters[f].kind == sonar::ui::UiFilterKind::color_matrix;
            }
        }
    }
    return o;
}

// A stream of draws alone, as the overlay's with its effects off.
bool draws_alone(const sonar::ui::UiDrawData& data) {
    const Ops o = ops_of(data);
    return o.draws == data.command_count && o.transformed == 0 && o.gradients == 0 && o.masked == 0 &&
           !data.reads_base && data.bake_count == 0 && data.transform_count == 0 && data.filter_count == 0 &&
           data.gradient_count == 0;
}

void set_effects(bool on) {
    REQUIRE_EQ(sl_settings_set_bool(sl_settings_find("sonar.ui.effects"), on ? 1 : 0), SL_OK);
    sonar::settings_apply(SL_SETTING_APPLY_FRAME); // as the next presented frame does
}

} // namespace

TEST_CASE("the sheet shown with its effects skips blur, bakes its shadow, rounds its boxes and opens in motion") {
    RecordingRenderer renderer;
    Library library;
    add_int("sonar.video.render_scale", "Render scale", 100, 50, 200); // a slider: its filled track's gradient
    REQUIRE(sonar::ui_set_renderer(&renderer));
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Picture")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);

    // Opening: the sheet scaled up from 0.985.
    library.frame(); // its first frame is the first keyframe's, not the end's
    CHECK(ops_of(sonar::ui_draw_data()).transformed > 0);
    CHECK(renderer.textures_known);

    // Open: no transform, no background blur, and shadows/masks/gradients intact.
    library.settle();
    const sonar::ui::UiDrawData data = sonar::ui_draw_data();
    const Ops open = ops_of(data, renderer.baked);
    CHECK_EQ(open.transformed, 0u);
    CHECK(!data.reads_base);
    CHECK_EQ(open.from_base, 0u); // no backdrop-filter blur over live gameplay
    CHECK(!open.blur);
    CHECK_EQ(open.pushes, open.pops);
    CHECK(open.masks > 0); // the sheet's and the rows' rounded corners clip what is in them
    CHECK(open.masked > 0);
    CHECK(open.gradients >= 2);     // the brand's mark and the slider's track
    CHECK(!renderer.baked.empty()); // the sheet's shadow, baked once
    CHECK(open.baked_drawn);        // and drawn as its texture
    CHECK(renderer.textures_known);
    // Later frames bake nothing more.
    const size_t baked = renderer.baked.size();
    library.frame(3);
    CHECK_EQ(renderer.last_bakes, 0u);
    CHECK_EQ(renderer.baked.size(), baked);

    // Shown again, it opens again.
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame();
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    CHECK(ops_of(sonar::ui_draw_data()).transformed > 0);
    library.settle();
    CHECK_EQ(ops_of(sonar::ui_draw_data()).transformed, 0u);
    // A new page fades in, from its first keyframe, drawn by its vertices' alpha.
    library.click(nav(sl_ui_find_page("Display")));
    const std::string fading = property("page", "opacity");
    CHECK(!fading.empty());
    CHECK(std::stof(fading) < 0.5f);
    library.settle();
    CHECK_EQ(property("page", "opacity"), "1");
    sl_ui_shutdown();
    CHECK(renderer.baked.empty()); // RmlUi released the shadow's texture
}

TEST_CASE("with the overlay's effects off its stream holds draws alone") {
    RecordingRenderer renderer;
    Library library;
    add_int("sonar.video.render_scale", "Render scale", 100, 50, 200);
    REQUIRE(sonar::ui_set_renderer(&renderer));
    set_effects(false);
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Picture")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    CHECK(draws_alone(sonar::ui_draw_data()));
    library.settle();
    CHECK(draws_alone(sonar::ui_draw_data()));
    CHECK(sonar::ui_draw_data().command_count > 0);
    CHECK(renderer.baked.empty());
    CHECK(renderer.textures_known);
    // Default 80% opacity on sonarlib's deep navy sheet, with effects off or on.
    CHECK_EQ(property("sheet", "background-color"), "#071326cc");
    // A page clicked opens flat too.
    library.click(nav(sl_ui_find_page("Display")));
    CHECK(draws_alone(sonar::ui_draw_data()));

    // On at the next frame, and off again.
    set_effects(true);
    library.settle();
    CHECK(!sonar::ui_draw_data().reads_base);
    CHECK_EQ(property("sheet", "background-color"), "#071326cc");
    set_effects(false);
    library.settle();
    CHECK(draws_alone(sonar::ui_draw_data()));
    // A port's --sheet keeps its RGB while honoring sonar.ui.opacity.
    REQUIRE_EQ(sl_ui_set_theme_token("sheet", "#203040e0"), SL_OK);
    library.settle();
    CHECK_EQ(property("sheet", "background-color"), "#203040cc");
}

TEST_CASE("the overlay's effects are a setting on the Display page, with its label and cost") {
    Library library;
    const sl_setting effects = sl_settings_find("sonar.ui.effects");
    REQUIRE(effects.id != 0);
    sl_setting_info info{};
    REQUIRE_EQ(sl_settings_get_info(effects, &info), SL_OK);
    CHECK_EQ(std::string(info.label), "Overlay effects");
    CHECK(std::string(info.help).find("Off draws it flat") != std::string::npos);
    CHECK_EQ(info.type, SL_SETTING_BOOL);
    CHECK_EQ(info.apply, SL_SETTING_APPLY_FRAME);
    CHECK_EQ(sl_settings_get_bool(effects), 1);
    CHECK_EQ(sl_settings_get_cost(effects, 0), SL_SETTING_COST_HEAVY);
    CHECK(sonar::ui::layout_has_key("sonar.ui.effects"));

    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Display")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.settle();
    const std::string row = Library::row(effects);
    REQUIRE(Library::has(row.c_str()));
    CHECK(Library::text(row.c_str()).find("Overlay effects") != std::string::npos);
    CHECK(Library::text("page").find("Overlay") != std::string::npos);
    // Its switch turns them off at the next frame.
    library.click("sw-" + row);
    CHECK_EQ(sl_settings_get_bool(effects), 1); // until a frame is presented
    sonar::settings_apply(SL_SETTING_APPLY_FRAME);
    library.frame();
    CHECK_EQ(sl_settings_get_bool(effects), 0);
    CHECK(draws_alone(sonar::ui_draw_data()));

    // The overlay started again finds its setting and keeps its value.
    sl_ui_shutdown();
    REQUIRE_EQ(sl_ui_init(nullptr), SL_OK);
    CHECK_EQ(sl_settings_find("sonar.ui.effects").id, effects.id);
    CHECK_EQ(sl_settings_get_bool(effects), 0);
}

TEST_CASE("the render interface records RmlUi's transforms, clip masks, layers, filters, gradients and bakes") {
    RecordingRenderer renderer;
    Library library;
    sonar::ui::RmlRender render;
    REQUIRE(render.init());
    render.set_renderer(&renderer);
    using sonar::ui::UiOp;

    const Rml::Vertex quad[] = {
        {{0, 0}, Rml::ColourbPremultiplied(255, 255, 255, 255), {0, 0}},
        {{10, 0}, Rml::ColourbPremultiplied(255, 255, 255, 255), {1, 0}},
        {{10, 10}, Rml::ColourbPremultiplied(255, 255, 255, 255), {1, 1}},
        {{0, 10}, Rml::ColourbPremultiplied(255, 255, 255, 255), {0, 1}},
    };
    const int indices[] = {0, 1, 2, 0, 2, 3};
    const Rml::CompiledGeometryHandle mesh = render.CompileGeometry({quad, 4}, {indices, 6});
    REQUIRE(mesh != 0);

    // Filters and shaders are compiled at the frame's scale, 2 pixels a viewport unit.
    render.begin_frame(200, 100, 2);
    Rml::Dictionary blur_parameters;
    blur_parameters["sigma"] = Rml::Variant(8.0f);
    const Rml::CompiledFilterHandle blur = render.CompileFilter("blur", blur_parameters);
    Rml::Dictionary saturate_parameters;
    saturate_parameters["value"] = Rml::Variant(1.3f);
    const Rml::CompiledFilterHandle saturate = render.CompileFilter("saturate", saturate_parameters);
    REQUIRE(blur != 0);
    REQUIRE(saturate != 0);
    CHECK_EQ(render.CompileFilter("nope", {}), Rml::CompiledFilterHandle{0});
    CHECK_EQ(render.CompileShader("nope", {}), Rml::CompiledShaderHandle{0});
    Rml::Dictionary gradient_parameters;
    gradient_parameters["p0"] = Rml::Variant(Rml::Vector2f(0, 0));
    gradient_parameters["p1"] = Rml::Variant(Rml::Vector2f(10, 0));
    Rml::ColorStopList stops;
    stops.push_back(Rml::ColorStop{Rml::ColourbPremultiplied(255, 0, 0, 255), Rml::NumericValue(0, Rml::Unit::NUMBER)});
    stops.push_back(Rml::ColorStop{Rml::ColourbPremultiplied(0, 0, 255, 255), Rml::NumericValue(1, Rml::Unit::NUMBER)});
    gradient_parameters["color_stop_list"] = Rml::Variant(std::move(stops));
    const Rml::CompiledShaderHandle gradient = render.CompileShader("linear-gradient", gradient_parameters);
    REQUIRE(gradient != 0);

    // A move by (20, 10) of RmlUi's pixels, and the mesh drawn under it at (4, 6).
    const Rml::Matrix4f move = Rml::Matrix4f::Translate(20, 10, 0);
    render.SetTransform(&move);
    render.RenderGeometry(mesh, Rml::Vector2f(4, 6), 0);
    render.SetTransform(nullptr);
    // The clip mask set, and a draw tested against it.
    render.EnableClipMask(true);
    render.RenderToClipMask(Rml::ClipMaskOperation::SetInverse, mesh, Rml::Vector2f(0, 0));
    render.RenderToClipMask(Rml::ClipMaskOperation::Intersect, mesh, Rml::Vector2f(2, 2));
    render.RenderGeometry(mesh, Rml::Vector2f(0, 0), 0);
    render.EnableClipMask(false);
    // backdrop-filter: the base into a layer through the filters, and the layer back over it.
    const Rml::LayerHandle layer = render.PushLayer();
    CHECK_EQ(layer, Rml::LayerHandle{1});
    const Rml::CompiledFilterHandle filters[] = {blur, saturate};
    render.CompositeLayers(0, layer, Rml::BlendMode::Replace, {filters, 2});
    render.PopLayer();
    render.CompositeLayers(layer, 0, Rml::BlendMode::Blend, {});
    // A gradient.
    render.RenderShader(gradient, mesh, Rml::Vector2f(0, 0), 0);
    sonar::ui::UiDrawData data{};
    REQUIRE(render.end_frame(data));

    REQUIRE_EQ(data.command_count, 9u);
    const sonar::ui::UiCommand* c = data.commands;
    // The transform is S^-1 M S: the move in viewport units; the mesh's vertices stay in them.
    CHECK_EQ(c[0].op, UiOp::draw);
    REQUIRE_EQ(c[0].transform, 1u);
    REQUIRE_EQ(data.transform_count, 1u);
    CHECK_NEAR(data.transforms[0].m[12], 10, 1e-4);
    CHECK_NEAR(data.transforms[0].m[13], 5, 1e-4);
    CHECK_NEAR(data.transforms[0].m[0], 1, 1e-4);
    CHECK_NEAR(data.vertices[c[0].vertex_offset + 2].x, (10 + 4) / 2.0, 1e-4);
    CHECK_NEAR(data.vertices[c[0].vertex_offset + 2].y, (10 + 6) / 2.0, 1e-4);
    CHECK_EQ(c[1].op, UiOp::clip_mask);
    CHECK_EQ(c[1].mask_op, sonar::ui::UiMaskOp::set_inverse);
    CHECK_EQ(c[1].transform, 0u);
    CHECK_EQ(c[1].index_count, 6u);
    CHECK_EQ(c[2].mask_op, sonar::ui::UiMaskOp::intersect);
    CHECK_NEAR(data.vertices[c[2].vertex_offset].x, 1, 1e-4);
    CHECK_EQ(c[3].op, UiOp::draw);
    CHECK(c[3].masked);
    CHECK(!c[0].masked);
    CHECK_EQ(c[4].op, UiOp::push_layer);
    CHECK_EQ(c[5].op, UiOp::composite);
    CHECK_EQ(c[5].source, 0u);
    CHECK_EQ(c[5].destination, 1u);
    CHECK_EQ(c[5].blend, sonar::ui::UiBlend::replace);
    REQUIRE_EQ(c[5].filter_count, 2u);
    const sonar::ui::UiFilter& f0 = data.filters[c[5].first_filter];
    CHECK_EQ(f0.kind, sonar::ui::UiFilterKind::blur);
    CHECK_NEAR(f0.sigma, 4, 1e-4); // in viewport units
    const sonar::ui::UiFilter& f1 = data.filters[c[5].first_filter + 1];
    CHECK_EQ(f1.kind, sonar::ui::UiFilterKind::color_matrix);
    CHECK_NEAR(f1.matrix[0], 0.213f + 0.787f * 1.3f, 1e-4);
    CHECK_EQ(c[6].op, UiOp::pop_layer);
    CHECK_EQ(c[7].op, UiOp::composite);
    CHECK_EQ(c[7].source, 1u);
    CHECK_EQ(c[7].filter_count, 0u);
    CHECK_EQ(c[8].op, UiOp::draw);
    REQUIRE_EQ(c[8].gradient, 1u);
    CHECK_EQ(c[8].texture, uint64_t{0});
    REQUIRE_EQ(data.gradient_count, 1u);
    CHECK_EQ(data.gradients[0].kind, sonar::ui::UiGradientKind::linear);
    CHECK_EQ(data.gradients[0].stop_count, 2u);
    CHECK_NEAR(data.gradients[0].v[0], 10, 1e-4);
    CHECK_NEAR(data.gradients[0].colors[1][2], 1, 1e-4);
    CHECK(data.reads_base);
    CHECK_EQ(data.bake_count, 0u);
    CHECK(renderer.known(data));

    // A box's shadow: a span of its own, saved as a texture and then drawn as it. The span goes to its bake; the
    // frame keeps the draw of the texture alone.
    render.begin_frame(200, 100, 2);
    render.RenderGeometry(mesh, Rml::Vector2f(0, 0), 0);
    render.PushLayer();
    render.EnableScissorRegion(true);
    render.SetScissorRegion(Rml::Rectanglei::FromPositionSize({20, 30}, {40, 50}));
    render.RenderGeometry(mesh, Rml::Vector2f(30, 40), 0);
    const Rml::TextureHandle shadow = render.SaveLayerAsTexture();
    REQUIRE(shadow != 0);
    render.PopLayer();
    render.EnableScissorRegion(false);
    render.RenderGeometry(mesh, Rml::Vector2f(20, 30), shadow);
    REQUIRE(render.end_frame(data));
    renderer.draw(data); // as the overlay hands it over
    CHECK(renderer.textures_known);
    CHECK_EQ(render.bake_count(), 1u);
    REQUIRE_EQ(data.bake_count, 1u);
    const sonar::ui::UiBake& bake = data.bakes[0];
    CHECK_EQ(bake.width, 40u);
    CHECK_EQ(bake.height, 50u);
    CHECK_NEAR(bake.origin[0], 10, 1e-4);
    CHECK_NEAR(bake.origin[1], 15, 1e-4);
    CHECK_NEAR(bake.scale, 2, 1e-4);
    REQUIRE_EQ(bake.stream.command_count, 2u);
    CHECK_EQ(bake.stream.commands[0].op, UiOp::push_layer);
    CHECK_EQ(bake.stream.commands[1].op, UiOp::draw);
    CHECK_EQ(bake.stream.commands[1].vertex_offset, 0u);
    CHECK_EQ(bake.stream.commands[1].first_index, 0u);
    CHECK_NEAR(bake.stream.vertices[0].x, 15, 1e-4);
    REQUIRE_EQ(data.command_count, 2u); // the mesh, and the texture: no layer, no pop
    CHECK_EQ(data.commands[1].texture, bake.texture);
    CHECK_EQ(data.vertex_count, 8u);
    // The next frame draws the texture without its bake; a new renderer gets the bake again.
    render.begin_frame(200, 100, 2);
    render.RenderGeometry(mesh, Rml::Vector2f(20, 30), shadow);
    REQUIRE(render.end_frame(data));
    CHECK_EQ(data.bake_count, 0u);
    RecordingRenderer second;
    render.set_renderer(&second);
    render.begin_frame(200, 100, 2);
    REQUIRE(render.end_frame(data));
    CHECK_EQ(data.bake_count, 1u);
    // Released, it is destroyed in the renderer at the frame's end.
    const int destroys = second.destroys;
    render.begin_frame(200, 100, 2);
    render.ReleaseTexture(shadow);
    REQUIRE(render.end_frame(data));
    CHECK_EQ(second.destroys, destroys + 1);
    CHECK_EQ(render.bake_count(), 0u);

    // A shadow larger than the window: RmlUi clamps its scissor to the window, and the bake grows to the quad
    // that shows it, with the clips its span took from that scissor, so the texture is not stretched over it.
    // Past the largest bake it stays as RmlUi made it.
    const auto big = [&](float w, float h) {
        const Rml::Vertex v[] = {
            {{0, 0}, Rml::ColourbPremultiplied(255, 255, 255, 255), {0, 0}},
            {{w, 0}, Rml::ColourbPremultiplied(255, 255, 255, 255), {1, 0}},
            {{w, h}, Rml::ColourbPremultiplied(255, 255, 255, 255), {1, 1}},
            {{0, h}, Rml::ColourbPremultiplied(255, 255, 255, 255), {0, 1}},
        };
        return render.CompileGeometry({v, 4}, {indices, 6});
    };
    for (const float side : {160.0f, 5000.0f}) {
        const Rml::CompiledGeometryHandle shown = big(150, side);
        REQUIRE(shown != 0);
        render.begin_frame(200, 100, 2);
        render.PushLayer();
        render.EnableScissorRegion(true);
        render.SetScissorRegion(Rml::Rectanglei::FromSize({200, 100})); // clamped from 150 x side
        render.RenderGeometry(mesh, Rml::Vector2f(30, 40), 0);
        const Rml::TextureHandle tall = render.SaveLayerAsTexture();
        REQUIRE(tall != 0);
        render.PopLayer();
        render.EnableScissorRegion(false);
        render.RenderGeometry(shown, Rml::Vector2f(-10, -20), tall);
        REQUIRE(render.end_frame(data));
        REQUIRE_EQ(data.bake_count, 1u);
        const sonar::ui::UiBake& grown = data.bakes[0];
        const sonar::ui::UiCommand& drawn = grown.stream.commands[grown.stream.command_count - 1];
        if (side < 4096) {
            CHECK_EQ(grown.width, 200u); // the wider of the two
            CHECK_EQ(grown.height, 160u);
            CHECK_NEAR(drawn.clip[2], 100, 1e-4);
            CHECK_NEAR(drawn.clip[3], 80, 1e-4);
        } else {
            CHECK_EQ(grown.width, 200u);
            CHECK_EQ(grown.height, 100u);
            CHECK_NEAR(drawn.clip[3], 50, 1e-4);
        }
        render.begin_frame(200, 100, 2);
        render.ReleaseTexture(tall);
        render.ReleaseGeometry(shown);
        REQUIRE(render.end_frame(data));
    }

    render.ReleaseFilter(blur);
    render.ReleaseFilter(saturate);
    render.ReleaseShader(gradient);
    render.ReleaseGeometry(mesh);
    render.set_renderer(nullptr);
}

// ---- The HUD, toasts and the pad's glyphs ----

namespace {

void set_now(const char* key, bool on) {
    REQUIRE_EQ(sl_settings_set_bool(sl_settings_find(key), on ? 1 : 0), SL_OK);
    sonar::settings_apply(SL_SETTING_APPLY_FRAME);
}

} // namespace

TEST_CASE("the HUD and toasts are settings on the Display page, with their labels and costs") {
    Library library;
    const sl_setting hud = sl_settings_find("sonar.ui.hud"), toasts = sl_settings_find("sonar.ui.toasts");
    REQUIRE(hud.id != 0);
    REQUIRE(toasts.id != 0);
    sl_setting_info info{};
    REQUIRE_EQ(sl_settings_get_info(hud, &info), SL_OK);
    CHECK_EQ(std::string(info.label), "Performance HUD");
    CHECK_EQ(info.type, SL_SETTING_BOOL);
    CHECK_EQ(info.apply, SL_SETTING_APPLY_FRAME);
    CHECK_EQ(sl_settings_get_bool(hud), 0);
    CHECK_EQ(sl_settings_get_cost(hud, 0), SL_SETTING_COST_MODERATE);
    REQUIRE_EQ(sl_settings_get_info(toasts, &info), SL_OK);
    CHECK_EQ(std::string(info.label), "Notices");
    CHECK_EQ(sl_settings_get_bool(toasts), 1);
    CHECK_EQ(sl_settings_get_cost(toasts, 0), SL_SETTING_COST_FREE);
    CHECK(sonar::ui::layout_has_key("sonar.ui.hud"));
    CHECK(sonar::ui::layout_has_key("sonar.ui.toasts"));
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Display")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.settle();
    CHECK(Library::text(Library::row(hud).c_str()).find("Performance HUD") != std::string::npos);
    CHECK(Library::text(Library::row(toasts).c_str()).find("Notices") != std::string::npos);
}

TEST_CASE("the HUD shows the records' averages while the sheet is closed, drawn again between its changes") {
    StubStats stats;
    RecordingRenderer renderer;
    Library library;
    library.frame_window = sl_window{1};
    REQUIRE(sonar::ui_set_stats_source(&stats));
    REQUIRE(sonar::ui_set_renderer(&renderer));
    set_now("sonar.ui.hud", true);
    library.frame(1, 0.1f);
    // Hidden, it draws the HUD and nothing of the sheet: 60 fps from the records' 16.67 ms, the layout's line.
    CHECK(renderer.last_commands > 0);
    CHECK(Library::find("hud").width > 0);
    CHECK_EQ(property("sheet", "display"), "none");
    const std::string text = Library::text("hud");
    CHECK(text.find("60 fps · 16.67 ms") != std::string::npos);
    CHECK(text.find("GPU –") != std::string::npos); // the records' gpu_ns is 0
    CHECK(text.find("1280×960 · 1.50× · No AA") != std::string::npos);
    CHECK(!sonar::ui_draw_data().reads_base); // no background blur

    // Between changes, the same stream again, and RmlUi not called.
    const uint64_t updates = sonar::ui_update_count();
    const sonar::ui::UiDrawData kept = sonar::ui_draw_data();
    const int records = stats.frame_calls;
    library.frame(3, 0.1f);
    CHECK_EQ(sonar::ui_update_count(), updates);
    CHECK_EQ(stats.frame_calls, records);
    CHECK_EQ(sonar::ui_draw_data().vertices, kept.vertices);
    CHECK_EQ(sonar::ui_draw_data().command_count, kept.command_count);
    CHECK_EQ(sonar::ui_draw_data().bake_count, 0u); // drawn already
    CHECK(!kept.same);
    CHECK(sonar::ui_draw_data().same); // its geometry not sent again
    CHECK(renderer.textures_known);
    // Its half second past, the text is read again; unchanged, RmlUi is still not called.
    library.frame(2, 0.1f);
    CHECK(stats.frame_calls > records);
    CHECK_EQ(sonar::ui_update_count(), updates);
    // The GPU's time and its share of the frame, under 0.1 ms in microseconds.
    stats.gpu_ns = 40'000;
    library.frame(6, 0.1f);
    CHECK(Library::text("hud").find("GPU 40 µs · 0.2%") != std::string::npos);
    stats.gpu_ns = 810'000;
    library.frame(6, 0.1f);
    CHECK(Library::text("hud").find("GPU 0.81 ms · 4.9%") != std::string::npos);
    // The game's own rate, from the frames submitted between two writes: 15 in half a second of the presents' clock,
    // at 60 presents a second.
    CHECK(Library::text("hud").find("Game") == std::string::npos); // its clock has not moved
    stats.present_ns = 500'000'000;
    stats.submitted = 57;
    library.frame(6, 0.1f);
    CHECK(Library::text("hud").find("60 fps · 16.67 ms") != std::string::npos);
    CHECK(Library::text("hud").find("Game 30 fps") != std::string::npos);

    // The effects off: no blur.
    set_now("sonar.ui.effects", false);
    library.frame(1, 0.1f);
    CHECK(!sonar::ui_draw_data().reads_base);
    CHECK(draws_alone(sonar::ui_draw_data()));
    set_now("sonar.ui.effects", true);

    // Opening the sheet hides it; closing shows it again.
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2, 0.1f);
    CHECK(Library::has_class("hud", "hidden"));
    CHECK_EQ(property("sheet", "display"), "flex");
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame(1, 0.1f);
    CHECK(!Library::has_class("hud", "hidden"));
    CHECK(Library::find("hud").width > 0);

    // Off: the hidden overlay draws nothing.
    set_now("sonar.ui.hud", false);
    library.frame(1, 0.1f);
    CHECK_EQ(renderer.last_commands, 0u);
    library.frame_window = sl_window{0};
}

TEST_CASE("the overlay's actions give toasts, which end after their time, shown or hidden") {
    RecordingRenderer renderer;
    Library library;
    REQUIRE(sonar::ui_set_renderer(&renderer));
    const sl_setting bloom = add_bool("sonar.video.bloom", "Bloom");
    const sl_setting speed = add_int("sonar.test.speed", "Speed", 5, 0, 10, SL_SETTING_APPLY_TICK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    CHECK(Library::has_class("toast-row", "hidden"));

    // A setting applied: its label and value, good.
    library.click("sw-" + Library::row(bloom));
    CHECK(!Library::has_class("toast-row", "hidden"));
    CHECK_EQ(Library::text("toast-text"), "Bloom on");
    library.frame();
    CHECK(Library::find("toast").width >
          Library::find("toast-text").width + Library::find("toast-dot").width); // its box holds its text
    CHECK(!Library::has_class("toast", "warn"));
    const bool a = Library::has_class("toast", "a");
    // One that waits for the tick says so, and replaces the one showing, its animation started anew.
    library.click(nav(sl_ui_find_page("Other")));
    library.click("tr-" + Library::row(speed), 1.0f);
    CHECK_EQ(Library::text("toast-text"), "Speed: 10, at the next tick");
    CHECK_EQ(Library::has_class("toast", "a"), !a);
    // Undo, and a page reset.
    library.click("undo");
    CHECK_EQ(Library::text("toast-text"), "Changes undone");
    library.click(nav(sl_ui_find_page("Picture")));
    library.click("sw-" + Library::row(bloom));
    library.click("reset");
    CHECK_EQ(Library::text("toast-text"), "Page reset to defaults");

    // Closed, a toast showing still draws, until its time is over; then nothing does.
    library.frame(1, 0.1f);
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame(1, 0.1f);
    CHECK(renderer.last_commands > 0);
    CHECK(!Library::has_class("toast-row", "hidden"));
    const uint64_t updates = sonar::ui_update_count();
    library.frame(1, 0.1f);
    CHECK(sonar::ui_update_count() > updates); // it moves
    library.frame(3, 1.0f);
    CHECK(Library::has_class("toast-row", "hidden"));
    CHECK_EQ(renderer.last_commands, 0u);

    // Off, there are none.
    set_now("sonar.ui.toasts", false);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.click("sw-" + Library::row(bloom));
    CHECK(Library::has_class("toast-row", "hidden"));
    set_now("sonar.ui.toasts", true);
}

TEST_CASE("the HUD's switch on the Statistics page turns it on and off, with a toast") {
    Library library;
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Statistics")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.settle();
    CHECK_EQ(Library::text("st-hud-btn"), "Show the HUD");
    library.click("st-hud-btn");
    sonar::settings_apply(SL_SETTING_APPLY_FRAME);
    library.frame();
    CHECK_EQ(sl_settings_get_bool(sl_settings_find("sonar.ui.hud")), 1);
    CHECK_EQ(Library::text("toast-text"), "Performance HUD on");
    CHECK_EQ(Library::text("st-hud-btn"), "Hide the HUD");
    set_now("sonar.ui.hud", false);
}

TEST_CASE("the hints show each pad family's own glyphs") {
    Library library;
    const sonar::EventRoute* route = sonar::installed_event_route();
    REQUIRE(route != nullptr);
    REQUIRE(route->gamepad != nullptr);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    auto hints = [&](uint8_t family, const char* face) {
        route->gamepad(family, face);
        library.pad(SL_INPUT_GAMEPAD_DPAD_DOWN);
        library.frame();
        return Library::text("hints");
    };
    std::string h = hints(0, "");
    CHECK(h.find("Bottom Choose") != std::string::npos);
    CHECK(h.find("Right Back") != std::string::npos);
    CHECK(h.find("Top Undo") != std::string::npos);
    h = hints(1, "ABY");
    CHECK(h.find("A Choose") != std::string::npos);
    CHECK(h.find("B Back") != std::string::npos);
    CHECK(h.find("Y Undo") != std::string::npos);
    CHECK(h.find("LB") != std::string::npos);
    CHECK(h.find("RB") != std::string::npos);
    h = hints(2, "");
    CHECK(h.find("\xee\x86\xb2 Choose") != std::string::npos); // the icon font's cross, circle and triangle
    CHECK(h.find("\xee\x81\xb6 Back") != std::string::npos);
    CHECK(h.find("\xee\x86\x92 Undo") != std::string::npos);
    CHECK(h.find("L1") != std::string::npos);
    h = hints(3, "BAX");
    CHECK(h.find("B Choose") != std::string::npos);
    CHECK(h.find("A Back") != std::string::npos);
    CHECK(h.find("X Undo") != std::string::npos);
    CHECK(h.find("LB") == std::string::npos);
    // The keyboard's own again after a key.
    library.key(key_down);
    library.frame();
    CHECK(Library::text("hints").find("Change") != std::string::npos);
}

TEST_CASE("a hidden frame does nothing after one that showed the HUD and a toast") {
    StubStats stats;
    RecordingRenderer renderer;
    Library library;
    library.frame_window = sl_window{1};
    REQUIRE(sonar::ui_set_stats_source(&stats));
    REQUIRE(sonar::ui_set_renderer(&renderer));
    const sl_setting bloom = add_bool("sonar.video.bloom", "Bloom");
    set_now("sonar.ui.hud", true);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    library.click("sw-" + Library::row(bloom));
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame(2, 0.1f);
    CHECK(renderer.last_commands > 0);
    CHECK(!Library::has_class("toast-row", "hidden"));
    set_now("sonar.ui.hud", false);
    library.frame(3, 1.0f);
    CHECK_EQ(renderer.last_commands, 0u);
    const uint64_t updates = sonar::ui_update_count();

    allocations.store(0);
    news.store(0);
    counting_new.store(true);
    for (int i = 0; i < 1000; ++i) {
        sl_ui_frame_desc desc{};
        desc.width = width;
        desc.height = height;
        desc.window = sl_window{1};
        if (sl_ui_frame(&desc) != SL_OK)
            break;
    }
    counting_new.store(false);
    CHECK_EQ(allocations.load(), uint64_t{0});
    CHECK_EQ(news.load(), uint64_t{0});
    CHECK_EQ(sonar::ui_update_count(), updates);
    CHECK_EQ(renderer.last_commands, 0u);
    library.frame_window = sl_window{0};
}

// ---- Each sonar.ui setting changed live ----

namespace {

// A stream as text: its numbers exactly, its textures by the order they first show in the frame, so two libraries'
// frames compare.
void stream_text(const sonar::ui::UiStream& s, std::map<uint64_t, size_t>& textures, std::ostringstream& o) {
    for (uint32_t i = 0; i < s.vertex_count; ++i) {
        const sonar::ui::UiVertex& v = s.vertices[i];
        o << "v " << v.x << ' ' << v.y << ' ' << v.u << ' ' << v.v << ' ' << v.color << '\n';
    }
    for (uint32_t i = 0; i < s.index_count; ++i)
        o << s.indices[i] << (i + 1 < s.index_count ? ' ' : '\n');
    for (uint32_t i = 0; i < s.command_count; ++i) {
        const sonar::ui::UiCommand& c = s.commands[i];
        const size_t texture = c.texture ? textures.emplace(c.texture, textures.size() + 1).first->second : 0;
        o << "c " << c.clip[0] << ' ' << c.clip[1] << ' ' << c.clip[2] << ' ' << c.clip[3] << ' ' << texture << ' '
          << c.first_index << ' ' << c.index_count << ' ' << c.vertex_offset << ' ' << c.vertex_count << ' '
          << unsigned(c.op) << ' ' << unsigned(c.mask_op) << ' ' << unsigned(c.blend) << ' ' << c.masked << ' '
          << c.transform << ' ' << c.gradient << ' ' << c.source << ' ' << c.destination << ' ' << c.first_filter << ' '
          << c.filter_count << '\n';
    }
    for (uint32_t i = 0; i < s.transform_count; ++i) {
        o << 't';
        for (const float m : s.transforms[i].m)
            o << ' ' << m;
        o << '\n';
    }
    for (uint32_t i = 0; i < s.filter_count; ++i) {
        const sonar::ui::UiFilter& f = s.filters[i];
        o << "f " << unsigned(f.kind) << ' ' << f.value << ' ' << f.sigma << ' ' << f.offset[0] << ' ' << f.offset[1];
        for (const float c : f.color)
            o << ' ' << c;
        for (const float m : f.matrix)
            o << ' ' << m;
        o << '\n';
    }
    for (uint32_t i = 0; i < s.gradient_count; ++i) {
        const sonar::ui::UiGradient& g = s.gradients[i];
        o << "g " << unsigned(g.kind) << ' ' << g.p[0] << ' ' << g.p[1] << ' ' << g.v[0] << ' ' << g.v[1];
        for (uint32_t j = 0; j < g.stop_count && j < sonar::ui::max_gradient_stops; ++j)
            o << ' ' << g.positions[j] << ' ' << g.colors[j][0] << ' ' << g.colors[j][1] << ' ' << g.colors[j][2] << ' '
              << g.colors[j][3];
        o << '\n';
    }
}

// The overlay's last frame as text: its bakes and its stream, and where it is drawn.
std::string frame_text() {
    const sonar::ui::UiDrawData& d = sonar::ui_draw_data();
    std::map<uint64_t, size_t> textures;
    std::ostringstream o;
    o << std::hexfloat;
    for (uint32_t i = 0; i < d.bake_count; ++i) {
        const sonar::ui::UiBake& b = d.bakes[i];
        o << "bake " << textures.emplace(b.texture, textures.size() + 1).first->second << ' ' << b.width << ' '
          << b.height << ' ' << b.origin[0] << ' ' << b.origin[1] << ' ' << b.scale << '\n';
        stream_text(b.stream, textures, o);
    }
    o << "frame " << d.reads_base << ' ' << d.display_pos[0] << ' ' << d.display_pos[1] << ' ' << d.display_size[0]
      << ' ' << d.display_size[1] << ' ' << d.framebuffer_scale[0] << ' ' << d.framebuffer_scale[1] << '\n';
    stream_text(d, textures, o);
    return o.str();
}

// When a run's setting has its other value: never; from the start, set before the sheet first opens, as a --set
// is; live, once the sheet has settled; from the start and set back live; live and set back live.
enum class Change { never, start, live, start_back, live_back };

// A value of the setting other than its default: a switch's other side, the next choice, or the far end of a range.
void set_other(sl_setting setting) {
    sl_setting_info info{};
    REQUIRE_EQ(sl_settings_get_info(setting, &info), SL_OK);
    switch (info.type) {
    case SL_SETTING_BOOL: REQUIRE_EQ(sl_settings_set_bool(setting, info.target_int ? 0 : 1), SL_OK); break;
    case SL_SETTING_CHOICE:
        REQUIRE_EQ(sl_settings_set_choice(setting, uint32_t((info.target_int + 1) % info.choice_count)), SL_OK);
        break;
    case SL_SETTING_INT:
        REQUIRE_EQ(sl_settings_set_int(setting, info.target_int == info.max_int ? info.min_int : info.max_int), SL_OK);
        break;
    default: std::fprintf(stderr, "a setting of a type this test does not change: %s\n", info.key); REQUIRE(false);
    }
    sonar::settings_apply(SL_SETTING_APPLY_FRAME); // as the next presented frame does
}

// A player's overlay with the setting changed as `change` says: the sheet opened and closed, the changes made while
// it is closed, as a script or the game makes them (one made in the sheet is the sheet's to undo), each frame
// settled; then the sheet opened again, a switch on its first page turned on, with its notice, and the sheet closed
// over the game, the HUD's window's records shown. The two last frames' text.
std::vector<std::string> overlay_frames(const char* key, Change change) {
    StubStats stats;
    RecordingRenderer renderer;
    Library library;
    library.frame_window = sl_window{1};
    REQUIRE(sonar::ui_set_stats_source(&stats));
    REQUIRE(sonar::ui_set_renderer(&renderer));
    const sl_setting bloom = add_bool("sonar.video.bloom", "Bloom");
    const sl_setting setting = sl_settings_find(key);
    REQUIRE(setting.id != 0);
    if (change == Change::start || change == Change::start_back)
        set_other(setting);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.settle();
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.settle();
    if (change == Change::live || change == Change::live_back)
        set_other(setting);
    library.settle();
    if (change == Change::start_back || change == Change::live_back) {
        REQUIRE_EQ(sl_settings_reset(setting), SL_OK);
        sonar::settings_apply(SL_SETTING_APPLY_FRAME);
    }
    library.settle();
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.settle();
    std::vector<std::string> frames;
    library.click("sw-" + Library::row(bloom));
    frames.push_back(frame_text());
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame(1, 0.1f);
    frames.push_back(frame_text());
    REQUIRE_EQ(sl_settings_reset(setting), SL_OK);
    sonar::settings_apply(SL_SETTING_APPLY_FRAME);
    return frames;
}

} // namespace

TEST_CASE("each sonar.ui setting changed live draws the frames a start with it draws, and set back, a start without") {
    std::vector<std::string> keys;
    {
        Library library;
        for (uint32_t i = 0; i < sl_settings_count(); ++i) {
            sl_setting_info info{};
            REQUIRE_EQ(sl_settings_get_info(sl_settings_at(i), &info), SL_OK);
            if (std::strncmp(info.key, "sonar.ui.", 9) == 0)
                keys.emplace_back(info.key);
        }
    }
    CHECK(keys.size() >= 3); // the effects, the HUD, the notices
    for (const std::string& key : keys) {
        const std::vector<std::string> never = overlay_frames(key.c_str(), Change::never);
        const std::vector<std::string> start = overlay_frames(key.c_str(), Change::start);
        const bool changes = start != never, live = overlay_frames(key.c_str(), Change::live) == start,
                   start_back = overlay_frames(key.c_str(), Change::start_back) == never,
                   live_back = overlay_frames(key.c_str(), Change::live_back) == never;
        if (!changes || !live || !start_back || !live_back)
            std::fprintf(stderr, "%s: changes the frames %d, live %d, start set back %d, live set back %d\n",
                         key.c_str(), changes, live, start_back, live_back);
        CHECK(changes);
        CHECK(live);
        CHECK(start_back);
        CHECK(live_back);
    }
}

TEST_CASE("sl_ui_set_hud shows port HUD while closed and allocates nothing when cleared") {
    RecordingRenderer renderer;
    Library library;
    REQUIRE(sonar::ui_set_renderer(&renderer));
    CHECK_EQ(sl_ui_set_hud("<div id=\"chat-probe\">Hello</div>"), SL_OK);
    library.frame();
    CHECK(Library::has("chat-probe"));
    CHECK_EQ(Library::text("chat-probe"), "Hello");
    CHECK(renderer.last_commands > 0u);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame();
    CHECK(Library::has_class("port-hud", "hidden"));
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    REQUIRE_EQ(sl_ui_set_hud(""), SL_OK);
    library.frame();
    CHECK_EQ(renderer.last_commands, 0u);
    const std::string huge(SL_UI_HUD_MAX_LEN + 1, 'x');
    CHECK_EQ(sl_ui_set_hud(huge.c_str()), SL_ERROR_INVALID_ARGUMENT);
}

TEST_CASE("overlay clipboard API, focused-row copy/paste, and controller on-screen keyboard") {
    struct Form {
        std::string value = "pso.example";
        static void write(void* user, sl_ui_writer* w) {
            auto& f = *static_cast<Form*>(user);
            sl_ui_write_section(w, "Server");
            sl_ui_write_field(w, "host", "Host", f.value.c_str());
            sl_ui_write_section_close(w);
        }
        static void field(void* user, const char* id, const char* text) {
            if (std::strcmp(id, "host") == 0)
                static_cast<Form*>(user)->value = text;
        }
    };

    char clip[64] = "";
    CHECK_EQ(sl_ui_set_clipboard("nope"), SL_ERROR_NOT_INITIALIZED);
    CHECK_EQ(sl_ui_get_clipboard(clip, sizeof clip), SL_ERROR_NOT_INITIALIZED);

    Library library;
    CHECK_EQ(sl_ui_get_clipboard(nullptr, 16), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_ui_get_clipboard(clip, 0), SL_ERROR_INVALID_ARGUMENT);
    REQUIRE_EQ(sl_ui_set_clipboard("sylverant.net:9103"), SL_OK);
    REQUIRE_EQ(sl_ui_get_clipboard(clip, sizeof clip), SL_OK);
    CHECK_EQ(std::string(clip), "sylverant.net:9103");

    Form form;
    sl_ui_markup_page_desc desc{};
    desc.title = "Net";
    desc.write = &Form::write;
    desc.field = &Form::field;
    desc.user = &form;
    sl_ui_page page{};
    REQUIRE_EQ(sl_ui_add_markup_page(&desc, &page), SL_OK);
    sl_ui_open_desc open{};
    open.page = page;
    open.flags = SL_UI_OPEN_COMPACT;
    open.pages = &page;
    open.page_count = 1;
    REQUIRE_EQ(sl_ui_open(&open), SL_OK);
    library.frame();
    REQUIRE(Library::has_class("port-host", "focus"));

    // Focused-row Ctrl+C copies field text; Ctrl+V pastes clipboard text straight into the field.
    constexpr uint32_t key_c = 6, key_v = 25;
    library.event(SL_UI_EVENT_KEY, key_ctrl, true);
    library.event(SL_UI_EVENT_KEY, key_c, true);
    library.event(SL_UI_EVENT_KEY, key_c, false);
    library.event(SL_UI_EVENT_KEY, key_ctrl, false);
    REQUIRE_EQ(sl_ui_get_clipboard(clip, sizeof clip), SL_OK);
    CHECK_EQ(std::string(clip), "pso.example");

    REQUIRE_EQ(sl_ui_set_clipboard("schthack.com\n"), SL_OK);
    library.event(SL_UI_EVENT_KEY, key_ctrl, true);
    library.event(SL_UI_EVENT_KEY, key_v, true);
    library.event(SL_UI_EVENT_KEY, key_v, false);
    library.event(SL_UI_EVENT_KEY, key_ctrl, false);
    CHECK_EQ(form.value, "schthack.com");
    library.frame();
    CHECK_EQ(Library::text("pf-host"), "schthack.com");

    // Gamepad South on a field opens #osk; West backspaces, D-pad+South types, North toggles uppercase, Start commits.
    CHECK(Library::has_class("osk", "hidden"));
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    CHECK(!Library::has_class("osk", "hidden"));
    // Caret starts at end: backspace "com" -> "schthack."
    library.pad(SL_INPUT_GAMEPAD_WEST);
    library.pad(SL_INPUT_GAMEPAD_WEST);
    library.pad(SL_INPUT_GAMEPAD_WEST);
    // Focus starts at row 1 col 0 ('q'): toggle uppercase ('Q') with North and press South -> "schthack.Q".
    library.pad(SL_INPUT_GAMEPAD_NORTH);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    // Move right once ('W') and press South -> "schthack.QW".
    library.pad(SL_INPUT_GAMEPAD_DPAD_RIGHT);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    library.pad(SL_INPUT_GAMEPAD_START);
    CHECK(Library::has_class("osk", "hidden"));
    CHECK_EQ(form.value, "schthack.QW");

    // Re-open with gamepad, paste via OSK action row, and cancel with East to verify rollback.
    REQUIRE_EQ(sl_ui_set_clipboard(":9103"), SL_OK);
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    CHECK(!Library::has_class("osk", "hidden"));
    // Row 1 -> Row 4 (action row), move to Paste (col 3), press South, then East to cancel.
    library.pad(SL_INPUT_GAMEPAD_DPAD_UP); // row 0
    library.pad(SL_INPUT_GAMEPAD_DPAD_UP); // wraps to row 4 (actions), col 0 (Shift)
    library.pad(SL_INPUT_GAMEPAD_DPAD_RIGHT);
    library.pad(SL_INPUT_GAMEPAD_DPAD_RIGHT);
    library.pad(SL_INPUT_GAMEPAD_DPAD_RIGHT); // col 3 (Paste)
    library.pad(SL_INPUT_GAMEPAD_SOUTH);
    library.frame();
    CHECK_EQ(Library::text("pf-host"), "schthack.QW:9103");
    library.pad(SL_INPUT_GAMEPAD_EAST);
    CHECK(Library::has_class("osk", "hidden"));
    CHECK_EQ(form.value, "schthack.QW");
}

TEST_CASE("the overlay sheet drags by its top bar, remembers its position across close/reopen, and centers") {
    Library library;
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.settle();
    const View initial = Library::find("sheet");
    const View bar = Library::find("topbar-drag");
    REQUIRE(initial.width > 0);
    REQUIRE(bar.width > 0);

    // Drag the top bar left by 120px and up by 40px.
    const float sx = bar.x + 20.0f, sy = bar.y + bar.height * 0.5f;
    library.move(sx, sy);
    library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, true);
    library.move(sx - 120.0f, sy - 40.0f);
    library.frame();
    library.event(SL_UI_EVENT_MOUSE_BUTTON, 0, false);
    library.frame();
    const View dragged = Library::find("sheet");
    CHECK(dragged.x < initial.x - 80.0f);
    CHECK(dragged.y < initial.y - 20.0f);

    // Hide and show again: position is remembered.
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame();
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.settle();
    const View reopened = Library::find("sheet");
    CHECK_NEAR(reopened.x, dragged.x, 2.0f);
    CHECK_NEAR(reopened.y, dragged.y, 2.0f);

    // Click Center: sheet returns to centered position.
    library.click("sheet-center");
    library.settle();
    const View centered = Library::find("sheet");
    CHECK_NEAR(centered.x, initial.x, 2.0f);
    CHECK_NEAR(centered.y, initial.y, 2.0f);

    // Click Close (x): hides the overlay.
    library.click("sheet-close");
    CHECK_EQ(sl_ui_is_visible(), 0);
}

TEST_CASE("the Players page supports inline presets, identify buzz, split co-op, and collapsible rebind capture") {
    Library library;
    struct PulseLog {
        int count = 0;
        float last = 0.0f;
        static void fn(void* user, sl_input_device, uint64_t, float intensity, int) {
            auto* log = static_cast<PulseLog*>(user);
            if (intensity > 0.0f) {
                ++log->count;
                log->last = intensity;
            }
        }
    } pulse;
    sl_input_backend backend{};
    backend.rumble = PulseLog::fn;
    backend.user = &pulse;
    sl_input_desc idesc{};
    idesc.port_count = 4;
    idesc.backend = &backend;
    REQUIRE_EQ(sl_input_init(&idesc), SL_OK);
    REQUIRE_EQ(sl_input_set_seating(SL_INPUT_SEATING_SHARED, 0), SL_OK);
    sl_input_device_desc pad_desc{};
    pad_desc.kind = SL_INPUT_DEVICE_GAMEPAD;
    pad_desc.caps = SL_INPUT_DEVICE_CAN_RUMBLE;
    pad_desc.backend_id = 1;
    pad_desc.persistent_id = 1;
    pad_desc.name = "Xbox Wireless Controller";
    const sl_input_device pad = sl_input_device_add(&pad_desc, 0);
    REQUIRE(pad.id != 0);
    sl_input_device_desc kb_desc{};
    kb_desc.kind = SL_INPUT_DEVICE_KEYBOARD;
    kb_desc.backend_id = 2;
    const sl_input_device kb = sl_input_device_add(&kb_desc, 0);
    REQUIRE(kb.id != 0);
    REQUIRE_EQ(sl_input_device_get_port(pad), 0u);
    REQUIRE_EQ(sl_input_device_get_port(kb), 0u);

    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Players")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    CHECK(Library::text("page-body").find("Xbox") != std::string::npos);
    // Active preset is detected inline, and full button remapping is tucked away by default.
    CHECK(Library::text("pl-d0").find("GameCube Positional") != std::string::npos);
    CHECK(Library::has("pl-dp0"));
    CHECK(Library::has("pl-split-kb"));
    CHECK(!Library::has("pl-b0"));

    // 1-click Split Kb + Pad puts Keyboard on P1 and Gamepad on P2 (and pulses rumble).
    library.click("pl-split-kb");
    CHECK_EQ(sl_input_device_get_port(kb), 0u);
    CHECK_EQ(sl_input_device_get_port(pad), 1u);
    CHECK(pulse.count >= 1);

    // 1-click Identify buzzes the controller.
    const int before_buzz = pulse.count;
    library.click("pl-id0");
    CHECK(pulse.count > before_buzz);

    // 1-click inline preset cycling on the controller switches away from GameCube Positional.
    library.click("pl-dp0", 0.05f);
    library.frame();
    CHECK(Library::text("pl-d0").find("GameCube Positional") == std::string::npos);

    // Expand the collapsible button remapper, click Bind on A, then press GAMEPAD_NORTH to bind it.
    library.click("pl-toggle-binds");
    library.frame();
    REQUIRE(Library::has("pl-b0"));
    library.click("pl-b0");
    CHECK(Library::has("pl-listening"));
    library.pad(SL_INPUT_GAMEPAD_NORTH);
    CHECK(!Library::has("pl-listening"));
    sl_input_binding bindings[SL_INPUT_MAX_BINDINGS];
    sl_input_profile prof = SL_INPUT_PROFILE_NONE;
    const uint32_t n = sl_input_device_get_bindings(pad, &prof, bindings, SL_INPUT_MAX_BINDINGS);
    CHECK_EQ(prof, SL_INPUT_PROFILE_GAMECUBE);
    bool found_a_north = false;
    for (uint32_t i = 0; i < n; ++i)
        if (bindings[i].control == SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A) &&
            bindings[i].sources[0].kind == SL_INPUT_SOURCE_GAMEPAD_BUTTON &&
            bindings[i].sources[0].code == SL_INPUT_GAMEPAD_NORTH)
            found_a_north = true;
    CHECK(found_a_north);
    library.frame();
    CHECK(Library::text("pl-d0").find("Custom") != std::string::npos);
    sl_input_shutdown();
}

TEST_CASE(
    "the Players page binds Escape on keyboard, appends multi-key bindings, clears bindings, and shows custom labels") {
    Library library;
    REQUIRE_EQ(sl_input_init(nullptr), SL_OK);
    const sl_input_binding pso_kb[] = {
        {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A), 0, {{SL_INPUT_SOURCE_KEY, 0, SL_INPUT_KEY_DOWN}}},
        {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_START), 0, {{SL_INPUT_SOURCE_KEY, 0, SL_INPUT_KEY_ESCAPE}}},
    };
    REQUIRE_EQ(sl_input_register_preset("PSO PC", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_KEYBOARD, pso_kb, 2, 1),
               SL_OK);
    REQUIRE_EQ(sl_input_set_control_label(SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_START),
                                          "Start (Main Menu)"),
               SL_OK);

    sl_input_device_desc kb_desc{};
    kb_desc.kind = SL_INPUT_DEVICE_KEYBOARD;
    kb_desc.backend_id = 1;
    const sl_input_device kb = sl_input_device_add(&kb_desc, 0);
    REQUIRE(kb.id != 0);
    REQUIRE_EQ(sl_input_device_apply_preset(kb, "PSO PC", 0), SL_OK);

    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Players")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    CHECK(Library::text("pl-d0").find("PSO PC") != std::string::npos);

    library.click("pl-toggle-binds");
    library.frame();
    CHECK(Library::text("pl-binds").find("Start (Main Menu)") != std::string::npos);

    // Click Bind on A (row 0) and press Escape: on a keyboard device Escape binds instead of cancelling capture.
    library.click("pl-b0");
    CHECK(Library::has("pl-listening"));
    library.key(SL_INPUT_KEY_ESCAPE);
    CHECK(!Library::has("pl-listening"));

    // Click + on A (row 0) and press Return to append a second key to A.
    REQUIRE(Library::has("pl-add0"));
    library.click("pl-add0");
    CHECK(Library::has("pl-listening"));
    library.key(SL_INPUT_KEY_RETURN);
    CHECK(!Library::has("pl-listening"));

    sl_input_binding bindings[SL_INPUT_MAX_BINDINGS]{};
    sl_input_profile prof = SL_INPUT_PROFILE_NONE;
    uint32_t n = sl_input_device_get_bindings(kb, &prof, bindings, SL_INPUT_MAX_BINDINGS);
    bool has_esc_a = false, has_ret_a = false;
    for (uint32_t i = 0; i < n; ++i) {
        if (bindings[i].control == SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A) &&
            bindings[i].sources[0].kind == SL_INPUT_SOURCE_KEY) {
            if (bindings[i].sources[0].code == SL_INPUT_KEY_ESCAPE)
                has_esc_a = true;
            if (bindings[i].sources[0].code == SL_INPUT_KEY_RETURN)
                has_ret_a = true;
        }
    }
    CHECK(has_esc_a);
    CHECK(has_ret_a);

    // Click Clear on A (row 0) to remove all bindings for A.
    REQUIRE(Library::has("pl-clr0"));
    library.click("pl-clr0");
    n = sl_input_device_get_bindings(kb, &prof, bindings, SL_INPUT_MAX_BINDINGS);
    for (uint32_t i = 0; i < n; ++i)
        CHECK(bindings[i].control != SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A));

    sl_input_shutdown();
}

TEST_CASE("page sections attach isolated markup, stops, inline buttons, fields and fault isolation to built-in pages") {
    struct SectionState {
        int opened_frames = 0;
        int stop_clicks = 0;
        int inline_clicks = 0;
        std::string last_value;
        std::string field_text = "alpha";
        bool cause_fault = false;

        static void write(void* user, sl_ui_writer* w, int opened) {
            auto& s = *static_cast<SectionState*>(user);
            if (opened)
                ++s.opened_frames;
            if (s.cause_fault) {
                sl_ui_write_open(w, "div", "dangling", nullptr);
                return;
            }
            sl_ui_write_section(w, "External storage");
            sl_ui_write_field(w, "src", "Source", s.field_text.c_str());
            sl_ui_write_stop(w, "div", "scan", "btn primary", "scan-val");
            sl_ui_write_text(w, "Scan");
            sl_ui_write_leaf(w, "div", "row0", "row");
            sl_ui_write_text(w, "Slot 1 ");
            sl_ui_write_inline_button(w, "imp0", "Import", "0:2", "accent");
            sl_ui_write_section_close(w);
        }
        static void act(void* user, const char* id, const char* value) {
            auto& s = *static_cast<SectionState*>(user);
            if (std::strcmp(id, "scan") == 0) {
                ++s.stop_clicks;
                s.last_value = value ? value : "";
            } else if (std::strcmp(id, "imp0") == 0) {
                ++s.inline_clicks;
                s.last_value = value ? value : "";
                (void)sl_ui_notify("Imported slot", 0);
            }
        }
        static void field(void* user, const char* id, const char* text) {
            auto& s = *static_cast<SectionState*>(user);
            if (std::strcmp(id, "src") == 0 && text)
                s.field_text = text;
        }
    } first, second;

    Library library;
    const sl_ui_page saves = sl_ui_find_page("Saves");
    REQUIRE(saves.id != 0);

    sl_ui_section_desc bad{};
    CHECK_EQ(sl_ui_add_page_section(saves, &bad, nullptr), SL_ERROR_INVALID_ARGUMENT);
    bad.write = &SectionState::write;
    bad.flags = 0x100u;
    CHECK_EQ(sl_ui_add_page_section(saves, &bad, nullptr), SL_ERROR_INVALID_ARGUMENT);
    bad.flags = 0;
    CHECK_EQ(sl_ui_add_page_section(sl_ui_page{99999}, &bad, nullptr), SL_ERROR_INVALID_ARGUMENT);

    // Register higher order first, then lower order: order=10 must render above order=20, both sharing id "row0".
    sl_ui_section sec_b{}, sec_a{};
    sl_ui_section_desc desc_b{};
    desc_b.flags = SL_UI_SECTION_BEFORE;
    desc_b.order = 20;
    desc_b.write = &SectionState::write;
    desc_b.act = &SectionState::act;
    desc_b.field = &SectionState::field;
    desc_b.user = &second;
    REQUIRE_EQ(sl_ui_add_page_section(saves, &desc_b, &sec_b), SL_OK);

    sl_ui_section_desc desc_a = desc_b;
    desc_a.order = 10;
    desc_a.user = &first;
    REQUIRE_EQ(sl_ui_add_page_section(saves, &desc_a, &sec_a), SL_OK);

    REQUIRE_EQ(sl_ui_select_page(saves), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(3);
    CHECK_EQ(first.opened_frames, 1);
    CHECK_EQ(second.opened_frames, 1);

    const std::string a_row = "sec" + std::to_string(sec_a.id) + "-row0";
    const std::string b_row = "sec" + std::to_string(sec_b.id) + "-row0";
    const std::string a_scan = "sec" + std::to_string(sec_a.id) + "-scan";
    const std::string a_imp = "sec" + std::to_string(sec_a.id) + "-imp0";
    const std::string b_imp = "sec" + std::to_string(sec_b.id) + "-imp0";

    sonar::ui::ElementView va{}, vb{};
    REQUIRE(sonar::ui_find_element(a_row.c_str(), va));
    REQUIRE(sonar::ui_find_element(b_row.c_str(), vb));
    CHECK(va.y < vb.y); // order=10 above order=20
    CHECK(Library::text(a_row.c_str()).find("Slot 1") != std::string::npos);

    library.click(a_scan.c_str());
    CHECK_EQ(first.stop_clicks, 1);
    CHECK_EQ(first.last_value, "scan-val");
    CHECK_EQ(second.stop_clicks, 0);

    library.click(a_imp.c_str());
    CHECK_EQ(first.inline_clicks, 1);
    CHECK_EQ(first.last_value, "0:2");
    CHECK_EQ(second.inline_clicks, 0);

    library.click(b_imp.c_str());
    CHECK_EQ(second.inline_clicks, 1);
    CHECK_EQ(first.inline_clicks, 1);

    // A fault in section A rolls back only section A and leaves section B intact.
    first.cause_fault = true;
    library.frame(1);
    const std::string a_fault = "sec" + std::to_string(sec_a.id) + "-fault-text";
    CHECK_EQ(Library::text(a_fault.c_str()), "This section could not be drawn");
    CHECK(Library::text(b_row.c_str()).find("Slot 1") != std::string::npos);

    REQUIRE_EQ(sl_ui_remove_page_section(sec_a), SL_OK);
    REQUIRE_EQ(sl_ui_remove_page_section(sec_a), SL_ERROR_INVALID_ARGUMENT);
    REQUIRE_EQ(sl_ui_remove_page_section(sec_b), SL_OK);
}

TEST_CASE("native file dialogs work for saves, texture packs and mods") {
    struct HookState {
        int calls = 0;
        sl_file_dialog_kind last_kind = SL_FILE_DIALOG_OPEN_FILE;
        std::string last_title;
        std::string last_location;
        uint32_t last_filter_count = 0;
        std::string next_path;
        sl_file_dialog_status next_status = SL_FILE_DIALOG_OK;
    } hook;

    sl_window_set_file_dialog_hook(
        [](void* user, const sl_file_dialog_desc* desc) -> sl_result {
            auto* h = static_cast<HookState*>(user);
            ++h->calls;
            h->last_kind = desc->kind;
            h->last_title = desc->title ? desc->title : "";
            h->last_location = desc->default_location ? desc->default_location : "";
            h->last_filter_count = desc->filter_count;
            sl_window_complete_file_dialog(h->next_status, h->next_path.c_str());
            return SL_OK;
        },
        &hook);

    sonar::test::TempDir temp("ui_file_dialogs");
    const std::string temp_root = temp.str();
    Library library;
    sl_fs_desc fsd{};
    fsd.user_root = temp_root.c_str();
    REQUIRE_EQ(sl_fs_init(&fsd), SL_OK);
    sl_render_desc rdesc{};
    rdesc.sink = SL_RENDER_SINK_NULL;
    REQUIRE_EQ(sl_render_init(&rdesc), SL_OK);

    // 1. Saves: native Save/Open file dialogs + host OS path export/import.
    sl_save_store store{0};
    REQUIRE_EQ(sl_save_store_open(nullptr, &store), SL_OK);
    const char payload[] = "dedicated-pc-save-payload";
    sl_save_section sec{"data", 1, payload, sizeof payload};
    sl_save_write_desc wdesc{};
    wdesc.name = "pc_main";
    wdesc.sections = &sec;
    wdesc.section_count = 1;
    REQUIRE_EQ(sl_save_write(store, &wdesc), SL_OK);
    REQUIRE_EQ(sl_ui_set_save_store(store), SL_OK);

    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Saves")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);

    const std::filesystem::path host_export = temp.path() / "exported_backup";
    hook.next_status = SL_FILE_DIALOG_OK;
    hook.next_path = host_export.string();

    library.click("sv-r0");
    REQUIRE(Library::has("sv-export-browse"));
    library.click("sv-export-browse");
    library.frame(1); // dispatches dialog callback on main thread
    CHECK_EQ(hook.calls, 1);
    CHECK_EQ(hook.last_kind, SL_FILE_DIALOG_SAVE_FILE);
    CHECK_EQ(hook.last_filter_count, 2u);
    CHECK_EQ(Library::text("sv-export-in"), host_export.string() + ".slsave");

    library.click("sv-export-btn");
    REQUIRE(Library::has("sv-confirm"));
    library.click("sv-yes");
    CHECK(std::filesystem::exists(host_export.string() + ".slsave"));

    // Import that host OS .slsave file via Browse; auto-fills a non-colliding Save name.
    hook.next_path = host_export.string() + ".slsave";
    library.click("sv-import-browse");
    library.frame(1);
    CHECK_EQ(hook.calls, 2);
    CHECK_EQ(hook.last_kind, SL_FILE_DIALOG_OPEN_FILE);
    CHECK_EQ(Library::text("sv-import-path-in"), host_export.string() + ".slsave");
    CHECK_EQ(Library::text("sv-import-name-in"), "exported_backup");

    library.click("sv-import-btn");
    REQUIRE(Library::has("sv-confirm"));
    library.click("sv-yes");
    CHECK(Library::text("sv-status").find("Imported") != std::string::npos);

    // 2. Texture Packs: native folder picker loads an external Dolphin texture pack folder.
    const std::filesystem::path pack_dir = temp.path() / "MyHDPack";
    std::filesystem::create_directories(pack_dir);
    {
        std::FILE* f = std::fopen((pack_dir / "tex1_32x32_0123456789abcdef_6.png").string().c_str(), "wb");
        REQUIRE(f != nullptr);
        std::fclose(f);
    }
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Texture Packs")), SL_OK);
    library.frame(2);
    REQUIRE(Library::has("tp-browse-btn"));
    CHECK(Library::text("tp-path-hint").find("tex1_*.png") != std::string::npos);
    hook.next_path = pack_dir.string();
    library.click("tp-browse-btn");
    library.frame(1);
    CHECK_EQ(hook.last_kind, SL_FILE_DIALOG_OPEN_FOLDER);
    sl_texture_pack_info packs[8]{};
    const uint32_t pack_count = sl_texture_pack_list(packs, 8);
    REQUIRE(pack_count >= 1u);
    CHECK_EQ(std::string(packs[0].name), "MyHDPack");

    // 3. Mods: native folder picker loads an external mod folder.
    const std::filesystem::path mod_dir = temp.path() / "MyCoolMod";
    std::filesystem::create_directories(mod_dir / "files");
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Mods")), SL_OK);
    library.frame(2);
    REQUIRE(Library::has("md-browse-btn"));
    CHECK(Library::text("md-path-hint").find("mod.toml") != std::string::npos);
    hook.next_path = mod_dir.string();
    library.click("md-browse-btn");
    library.frame(1);
    CHECK_EQ(hook.last_kind, SL_FILE_DIALOG_OPEN_FOLDER);
    sl_mod_info mods[8]{};
    const uint32_t mod_count = sl_mods_list(mods, 8);
    REQUIRE(mod_count >= 1u);
    CHECK_EQ(std::string(mods[0].id), "MyCoolMod");

    // 4. Drag-and-drop: asks the player what to do without silently altering packs, mods, or saves.
    REQUIRE_EQ(sl_ui_hide(), SL_OK);
    library.frame(1);
    const std::filesystem::path drop_tex = temp.path() / "DroppedTexPack";
    std::filesystem::create_directories(drop_tex);
    {
        std::FILE* f = std::fopen((drop_tex / "tex1_16x16_abcdef0123456789_6.dds").string().c_str(), "wb");
        REQUIRE(f != nullptr);
        std::fclose(f);
    }
    sl_ui_event drop{};
    drop.type = SL_UI_EVENT_DROP_FILE;
    const std::string drop_tex_str = drop_tex.string();
    drop.text = drop_tex_str.c_str();
    CHECK_EQ(sl_ui_handle_event(&drop), 1);
    CHECK_EQ(sl_ui_is_visible(), 1);
    library.frame(2);
    REQUIRE(Library::has("drop-confirm"));
    CHECK_EQ(Library::text("drop-opt-0"), "Add as Texture Pack");
    CHECK_EQ(Library::text("drop-opt-1"), "Add as Mod");
    // Cancel leaves the pack list unchanged.
    const uint32_t packs_before = sl_texture_pack_list(packs, 8);
    library.click("drop-cancel");
    CHECK(!Library::has("drop-confirm"));
    CHECK_EQ(sl_texture_pack_list(packs, 8), packs_before);

    // Drop again and confirm "Add as Texture Pack".
    CHECK_EQ(sl_ui_handle_event(&drop), 1);
    library.frame(1);
    library.click("drop-opt-0");
    CHECK(!Library::has("drop-confirm"));
    CHECK_EQ(sl_texture_pack_list(packs, 8), packs_before + 1u);

    // Drop a .slsave file with the same stem as an existing PC save ("pc_main.slsave"): must ask and pick a fresh
    // non-colliding name ("pc_main-2") so the existing PC save is never overwritten automatically.
    const std::filesystem::path drop_save = temp.path() / "pc_main.slsave";
    std::filesystem::copy_file(host_export.string() + ".slsave", drop_save);
    const std::string drop_save_str = drop_save.string();
    drop.text = drop_save_str.c_str();
    CHECK_EQ(sl_ui_handle_event(&drop), 1);
    library.frame(1);
    REQUIRE(Library::has("drop-confirm"));
    CHECK_EQ(Library::text("drop-opt-0"), "Open in Saves Importer");
    library.click("drop-opt-0");
    library.frame(1);
    CHECK_EQ(Library::text("sv-import-path-in"), drop_save_str);
    CHECK_EQ(Library::text("sv-import-name-in"), "pc_main-2");

    // Cleanup.
    sl_window_set_file_dialog_hook(nullptr, nullptr);
    (void)sl_ui_set_save_store(sl_save_store{0});
    sl_save_store_close(store);
    sl_mods_shutdown();
    sl_render_shutdown();
    sl_fs_shutdown();
}

TEST_CASE("SavesPage lists recent backups, restores them, and fires the save change callback") {
    Library library;
    sl_save_store_desc sdesc{};
    sdesc.flags = SL_SAVE_STORE_MEMORY;
    sdesc.backups = 4;
    sl_save_store store{};
    REQUIRE_EQ(sl_save_store_open(&sdesc, &store), SL_OK);

    const auto write_val = [&](uint32_t val, int64_t ts) {
        sl_save_metadata meta{};
        meta.saved_at_unix_ms = ts;
        const sl_save_section sec{"game", 1, &val, sizeof val};
        sl_save_write_desc desc{};
        desc.name = "hero";
        desc.metadata = &meta;
        desc.sections = &sec;
        desc.section_count = 1;
        REQUIRE_EQ(sl_save_write(store, &desc), SL_OK);
    };
    write_val(101, 1700000000000LL);
    write_val(202, 1700000060000LL);

    std::string changed_name;
    REQUIRE_EQ(
        sl_ui_set_save_change_callback(
            [](void* user, sl_save_store, const char* name) { *static_cast<std::string*>(user) = name ? name : ""; },
            &changed_name),
        SL_OK);
    REQUIRE_EQ(sl_ui_set_save_store(store), SL_OK);
    REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Saves")), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);

    CHECK(Library::text("sv-r0").find("1 backup") != std::string::npos);
    library.click("sv-r0");
    REQUIRE(Library::has("sv-rst-1"));
    library.click("sv-rst-1");
    REQUIRE(Library::has("sv-confirm"));
    CHECK(Library::text("sv-ask").find("Restore backup #1") != std::string::npos);
    library.click("sv-yes");
    CHECK_EQ(changed_name, "hero");

    sl_save save{};
    REQUIRE_EQ(sl_save_load(store, "hero", &save, nullptr), SL_OK);
    sl_save_section sec{};
    REQUIRE_EQ(sl_save_find_section(save, "game", &sec), SL_OK);
    uint32_t restored = 0;
    std::memcpy(&restored, sec.data, sizeof restored);
    CHECK_EQ(restored, 101u);
    sl_save_release(save);

    REQUIRE_EQ(sl_ui_set_save_change_callback(nullptr, nullptr), SL_OK);
    REQUIRE_EQ(sl_ui_set_save_store(sl_save_store{0}), SL_OK);
    sl_save_store_close(store);
}

TEST_CASE("SL_UI_SECTION_REPLACE hides built-in Saves page body while attached") {
    Library library;
    sl_save_store_desc sdesc{};
    sdesc.flags = SL_SAVE_STORE_MEMORY;
    sl_save_store store{};
    REQUIRE_EQ(sl_save_store_open(&sdesc, &store), SL_OK);
    REQUIRE_EQ(sl_ui_set_save_store(store), SL_OK);
    const sl_ui_page saves = sl_ui_find_page("Saves");
    REQUIRE_EQ(sl_ui_select_page(saves), SL_OK);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    library.frame(2);
    CHECK(Library::has("sv-list"));

    sl_ui_section_desc desc{};
    desc.flags = SL_UI_SECTION_BEFORE | SL_UI_SECTION_REPLACE;
    desc.write = [](void*, sl_ui_writer* w, int) {
        sl_ui_write_section(w, "Custom saves");
        sl_ui_write_leaf(w, "div", "custom-body", "row first");
        sl_ui_write_text(w, "Owned by kit");
        sl_ui_write_section_close(w);
    };
    sl_ui_section sec{};
    REQUIRE_EQ(sl_ui_add_page_section(saves, &desc, &sec), SL_OK);
    library.frame(2);
    CHECK(!Library::has("sv-list"));
    char sec_id[32];
    std::snprintf(sec_id, sizeof sec_id, "sec%u-custom-body", sec.id);
    CHECK(Library::has(sec_id));

    REQUIRE_EQ(sl_ui_remove_page_section(sec), SL_OK);
    library.frame(2);
    CHECK(Library::has("sv-list"));

    REQUIRE_EQ(sl_ui_set_save_store(sl_save_store{0}), SL_OK);
    sl_save_store_close(store);
}

namespace {

uint32_t test_zip_crc32(const uint8_t* data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
    }
    return crc ^ 0xFFFFFFFFu;
}

void write_stored_zip(const std::filesystem::path& zip_path, const char* member_name, const uint8_t* content,
                      size_t content_size) {
    auto push16 = [](std::vector<uint8_t>& v, uint16_t x) {
        v.push_back(static_cast<uint8_t>(x & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
    };
    auto push32 = [](std::vector<uint8_t>& v, uint32_t x) {
        v.push_back(static_cast<uint8_t>(x & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
    };
    const uint16_t name_len = static_cast<uint16_t>(std::strlen(member_name));
    const uint32_t crc = test_zip_crc32(content, content_size);
    const uint32_t sz = static_cast<uint32_t>(content_size);

    std::vector<uint8_t> out;
    // Local file header.
    push32(out, 0x04034B50u);
    push16(out, 20);
    push16(out, 0);
    push16(out, 0); // store (uncompressed)
    push16(out, 0);
    push16(out, 0);
    push32(out, crc);
    push32(out, sz);
    push32(out, sz);
    push16(out, name_len);
    push16(out, 0);
    out.insert(out.end(), member_name, member_name + name_len);
    out.insert(out.end(), content, content + content_size);

    const uint32_t cd_offset = static_cast<uint32_t>(out.size());
    // Central directory header.
    push32(out, 0x02014B50u);
    push16(out, 20);
    push16(out, 20);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push32(out, crc);
    push32(out, sz);
    push32(out, sz);
    push16(out, name_len);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push32(out, 0);
    push32(out, 0);
    out.insert(out.end(), member_name, member_name + name_len);

    const uint32_t cd_size = static_cast<uint32_t>(out.size()) - cd_offset;
    // End of central directory record.
    push32(out, 0x06054B50u);
    push16(out, 0);
    push16(out, 0);
    push16(out, 1);
    push16(out, 1);
    push32(out, cd_size);
    push32(out, cd_offset);
    push16(out, 0);

    std::FILE* fp = std::fopen(zip_path.string().c_str(), "wb");
    REQUIRE(fp != nullptr);
    REQUIRE_EQ(std::fwrite(out.data(), 1, out.size(), fp), out.size());
    std::fclose(fp);
}

} // namespace

TEST_CASE("texture pack archives extract via drag-and-drop and reject path traversal") {
    sonar::test::TempDir temp("ui-archive");
    sl_fs_desc fdesc{};
    fdesc.org_name = "sonarlib-test";
    fdesc.app_name = "ui-archive";
    const std::string root_str = temp.path().string();
    fdesc.user_root = root_str.c_str();
    REQUIRE_EQ(sl_init(nullptr), SL_OK);
    REQUIRE_EQ(sl_fs_init(&fdesc), SL_OK);
    sl_render_desc rdesc{};
    REQUIRE_EQ(sl_render_init(&rdesc), SL_OK);
    sl_ui_desc udesc{};
    REQUIRE_EQ(sl_ui_init(&udesc), SL_OK);

    const std::filesystem::path zip_path = temp.path() / "MyZipPack.zip";
    const uint8_t fake_png[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    write_stored_zip(zip_path, "Wrapper/tex1_16x16_0123456789abcdef_6.png", fake_png, sizeof fake_png);

    // Drop the .zip archive onto the window and accept the primary option ("Extract & Install as Texture Pack").
    sl_ui_event drop{};
    drop.type = SL_UI_EVENT_DROP_FILE;
    const std::string zip_str = zip_path.string();
    drop.text = zip_str.c_str();
    CHECK_EQ(sl_ui_handle_event(&drop), 1);

    sl_ui_frame_desc fr{};
    fr.width = 1280;
    fr.height = 720;
    fr.delta_seconds = 1.0f / 60.0f;
    REQUIRE_EQ(sl_ui_frame(&fr), SL_OK);
    REQUIRE(Library::has("drop-confirm"));
    REQUIRE(Library::has("drop-opt-0"));

    sl_ui_event enter{};
    enter.type = SL_UI_EVENT_KEY;
    enter.code = SL_INPUT_KEY_RETURN;
    enter.down = 1;
    CHECK_EQ(sl_ui_handle_event(&enter), 1);

    // Poll frames while the background extraction finishes.
    bool loaded = false;
    for (int i = 0; i < 200; ++i) {
        REQUIRE_EQ(sl_ui_frame(&fr), SL_OK);
        sl_texture_pack_info packs[8]{};
        const uint32_t n = sl_texture_pack_list(packs, 8);
        for (uint32_t p = 0; p < n; ++p)
            if (std::strcmp(packs[p].name, "MyZipPack") == 0)
                loaded = true;
        if (loaded)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(loaded);
    CHECK(std::filesystem::exists(temp.path() / "textures" / "MyZipPack" / "tex1_16x16_0123456789abcdef_6.png"));

    // Verify path traversal archives (../escaped.txt) are rejected safely.
    const std::filesystem::path bad_zip = temp.path() / "EvilPack.zip";
    write_stored_zip(bad_zip, "../escaped.txt", fake_png, sizeof fake_png);
    const std::string bad_str = bad_zip.string();
    drop.text = bad_str.c_str();
    CHECK_EQ(sl_ui_handle_event(&drop), 1);
    REQUIRE_EQ(sl_ui_frame(&fr), SL_OK);
    CHECK_EQ(sl_ui_handle_event(&enter), 1);
    for (int i = 0; i < 40; ++i) {
        REQUIRE_EQ(sl_ui_frame(&fr), SL_OK);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(!std::filesystem::exists(temp.path() / "textures" / "escaped.txt"));
    CHECK(!std::filesystem::exists(temp.path() / "escaped.txt"));

    sl_ui_shutdown();
    sl_render_shutdown();
    sl_fs_shutdown();
    sl_shutdown();
}

TEST_CASE("the overlay opacity slider controls sheet transparency and persists across restarts") {
    char saved[4096] = {};
    {
        Library library;
        const sl_setting opacity = sl_settings_find("sonar.ui.opacity");
        REQUIRE(opacity.id != 0);
        sl_setting_info info{};
        REQUIRE_EQ(sl_settings_get_info(opacity, &info), SL_OK);
        CHECK_EQ(std::string(info.label), "Overlay opacity");
        CHECK_EQ(info.type, SL_SETTING_INT);
        CHECK_EQ(info.apply, SL_SETTING_APPLY_NOW);
        CHECK_EQ(info.min_int, 25);
        CHECK_EQ(info.max_int, 100);
        CHECK_EQ(sl_settings_get_int(opacity), 80);
        CHECK_EQ(std::string(sl_settings_get_unit(opacity)), "%");
        CHECK_EQ(sl_settings_get_cost(opacity, 0), SL_SETTING_COST_FREE);
        CHECK(sonar::ui::layout_has_key("sonar.ui.opacity"));

        REQUIRE_EQ(sl_ui_select_page(sl_ui_find_page("Display")), SL_OK);
        REQUIRE_EQ(sl_ui_show(), SL_OK);
        library.settle();

        const std::string row = Library::row(opacity);
        REQUIRE(Library::has(row.c_str()));
        CHECK(Library::text(row.c_str()).find("Overlay opacity") != std::string::npos);
        CHECK(Library::text(row.c_str()).find("80%") != std::string::npos);
        CHECK_EQ(property("sheet", "background-color"), "#071326cc");

        // Click slider at right end: 100% full opaqueness (RmlUi omits "ff" for opaque colors).
        const std::string track = "tr-" + row;
        library.click(track, 1.0f);
        library.frame();
        CHECK_EQ(sl_settings_get_int(opacity), 100);
        CHECK_EQ(property("sheet", "--sheet"), "#071326ff");
        CHECK_EQ(property("sheet", "background-color"), "#071326");
        CHECK_EQ(property("topbar", "background-color"), "#040d1c55");

        // Click slider at left end: 25% quite transparent (not invisible).
        library.click(track, 0.0f);
        library.frame();
        CHECK_EQ(sl_settings_get_int(opacity), 25);
        CHECK_EQ(property("sheet", "--sheet"), "#07132640");
        CHECK_EQ(property("sheet", "background-color"), "#07132640");
        CHECK_EQ(property("topbar", "background-color"), "#040d1c15");

        // Port theme sheet token keeps its RGB while following sonar.ui.opacity.
        REQUIRE_EQ(sl_ui_set_theme_token("sheet", "#061224a4"), SL_OK);
        library.frame();
        CHECK_EQ(property("sheet", "background-color"), "#06122440");
        REQUIRE_EQ(sl_settings_set_int(opacity, 100), SL_OK);
        library.frame();
        CHECK_EQ(property("sheet", "--sheet"), "#061224ff");
        CHECK_EQ(property("sheet", "background-color"), "#061224");
        REQUIRE_EQ(sl_ui_set_theme_token("sheet", nullptr), SL_OK);
        library.frame();
        CHECK_EQ(property("sheet", "--sheet"), "#071326ff");
        CHECK_EQ(property("sheet", "background-color"), "#071326");

        // Close and reopen overlay: keeps chosen opacity.
        REQUIRE_EQ(sl_settings_set_int(opacity, 45), SL_OK);
        library.frame();
        REQUIRE_EQ(sl_ui_hide(), SL_OK);
        library.frame();
        REQUIRE_EQ(sl_ui_show(), SL_OK);
        library.frame();
        CHECK_EQ(sl_settings_get_int(opacity), 45);
        CHECK_EQ(property("sheet", "background-color"), "#07132673");

        // Save settings to TOML before shutting down.
        size_t len = 0;
        REQUIRE_EQ(sl_settings_save_text(saved, sizeof saved, &len), SL_OK);
        CHECK(std::string(saved, len).find("opacity = 45") != std::string::npos);
    }

    // Fresh library session: load saved TOML before sl_ui_init and verify opacity persists.
    sl_init_desc init{};
    init.app_name = "test";
    REQUIRE_EQ(sl_init(&init), SL_OK);
    sl_settings_error err{};
    REQUIRE_EQ(sl_settings_load_text(saved, std::strlen(saved), &err), SL_OK);
    REQUIRE_EQ(sl_ui_init(nullptr), SL_OK);
    const sl_setting opacity = sl_settings_find("sonar.ui.opacity");
    REQUIRE(opacity.id != 0);
    CHECK_EQ(sl_settings_get_int(opacity), 45);
    REQUIRE_EQ(sl_ui_show(), SL_OK);
    sl_ui_frame_desc fr{};
    fr.width = 1280;
    fr.height = 720;
    fr.delta_seconds = 1.0f / 60.0f;
    REQUIRE_EQ(sl_ui_frame(&fr), SL_OK);
    CHECK_EQ(property("sheet", "background-color"), "#07132673");
    sl_ui_shutdown();
    sl_shutdown();
}

TEST_CASE("ui.h is valid C") { CHECK_EQ(sl_test_ui_c(), 0); }
