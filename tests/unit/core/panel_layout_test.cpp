// SPDX-License-Identifier: GPL-3.0-or-later
// A game's windows laid out on a display (frame.h, sl_panel_layout): on 4:3, 16:9 and 21:9 displays at the UI scales
// 69, 100 and 150, the HUD where the display's rule puts it and still when a menu opens, the menus never under the
// game's size nor over the setting, nothing shown overlapping and everything on the display, the console's layout at
// 100, the HUD windows that hold no place, the windows of no size, the blocks a press's flash is placed by, the runs
// kept, and the arguments refused. Needs no render module and no game.
#include "render/place.hpp"

#include <sonar/render.h>

#include "sl_test.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr uint32_t frame_width = 640, frame_height = 480;

// The displays' logical columns: 4:3, 16:9 and 21:9 at 480 rows.
constexpr uint32_t displays[] = {640, 854, 1120};

// Frees the layout at the end of a case.
struct Layout {
    Layout() : layout(sl_panel_layout_create()) { REQUIRE(layout != nullptr); }
    ~Layout() { sl_panel_layout_destroy(layout); }
    Layout(const Layout&) = delete;
    Layout& operator=(const Layout&) = delete;
    sl_panel_layout* layout;
};

sl_panel window(float x, float y, float width, float height, uint32_t flags) { return {x, y, width, height, flags}; }

// A field menu as a game opens it over its HUD, from PSO's at its main menu: the HUD's status, a message window and a
// soft keyboard open with nothing drawn, a break-in notice, its action palette under the menu's status; the menu's
// command list, its help and its status.
std::vector<sl_panel> field_menu() {
    return {
        window(28, 37, 228, 76, SL_PANEL_SHOWN),    // the HUD's status, top left
        window(373, 123, 255, 120, 0),              // open, drawn nothing
        window(26, 359, 208, 60, 0),                // open, drawn nothing
        window(254, 37, 112, 30, SL_PANEL_SHOWN),   // a notice, top middle
        window(471, 337, 150, 107, SL_PANEL_SHOWN), // the action palette, under the menu's status
        window(28, 85, 116, 177, SL_PANEL_MENU),    // the command list, left
        window(17, 312, 206, 140, SL_PANEL_MENU),   // its help, bottom left
        window(299, 256, 312, 160, SL_PANEL_MENU),  // its status, bottom right
        window(0, 0, 0, 0, 0),                      // a clock a callback draws
    };
}

// The same HUD with the menu closed.
std::vector<sl_panel> field() {
    std::vector<sl_panel> windows = field_menu();
    windows.erase(windows.begin() + 5, windows.begin() + 8);
    return windows;
}

// Another game's: a gauge bottom left and a map top right on screen, and a dialog in the middle and a shop's list on
// the right opened over them.
std::vector<sl_panel> shop() {
    return {
        window(16, 400, 180, 64, SL_PANEL_SHOWN),
        window(500, 16, 124, 124, SL_PANEL_SHOWN),
        window(200, 300, 240, 120, SL_PANEL_MENU),
        window(420, 150, 200, 220, SL_PANEL_MENU),
    };
}

sonar::render::Display display(uint32_t columns, uint32_t ui) { return {frame_width, frame_height, columns, ui}; }

sl_panel_layout_desc desc(uint32_t columns, uint32_t ui, const std::vector<sl_panel>& windows) {
    sl_panel_layout_desc d{};
    d.frame_width = frame_width;
    d.frame_height = frame_height;
    d.columns = columns;
    d.ui_scale = ui;
    d.panels = windows.data();
    d.panel_count = static_cast<uint32_t>(windows.size());
    return d;
}

std::vector<sl_panel_place> run(sl_panel_layout* layout, uint32_t columns, uint32_t ui,
                                const std::vector<sl_panel>& windows) {
    std::vector<sl_panel_place> places(windows.size());
    const sl_panel_layout_desc d = desc(columns, ui, windows);
    REQUIRE_EQ(sl_panel_layout_run(layout, &d, places.data()), SL_OK);
    return places;
}

struct Box {
    double x0, y0, x1, y1;
};

// Where a window is drawn on the display by its place, as the sinks place the views tied to it.
Box shown(const sl_panel& w, const sl_panel_place& at, const sonar::render::Display& on) {
    const sonar::render::Place p =
        sonar::render::place(on, at.anchor, true, sonar::render::ViewScale{at.ui_scale, at.offset_x, at.offset_y});
    return {p.column(w.x), p.row(w.y), p.column(w.x + w.width), p.row(w.y + w.height)};
}

bool overlap(const Box& a, const Box& b) { return a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1; }

bool same(const sl_panel_place& a, const sl_panel_place& b) {
    return a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height && a.anchor == b.anchor &&
           a.ui_scale == b.ui_scale && a.offset_x == b.offset_x && a.offset_y == b.offset_y;
}

bool sized(const sl_panel& w) { return w.width > 0.0f && w.height > 0.0f && !(w.flags & SL_PANEL_ALONE); }

// Whether a HUD window holds a place: shown, and with no menu window's rest over its middle. A test of the rule
// apart from the blocks: a menu's block holds each of its windows.
bool holds_place(const std::vector<sl_panel>& windows, size_t i) {
    const sl_panel& w = windows[i];
    if (!sized(w) || (w.flags & SL_PANEL_MENU) || !(w.flags & SL_PANEL_SHOWN))
        return false;
    const float x = w.x + 0.5f * w.width, y = w.y + 0.5f * w.height;
    for (const sl_panel& m : windows)
        if ((m.flags & SL_PANEL_MENU) && sized(m) && x >= m.x && x <= m.x + m.width && y >= m.y && y <= m.y + m.height)
            return false;
    return true;
}

// Checks a run's places against the rule at a UI scale other than 100, naming the display and scale it fails at.
void check_rule(uint32_t columns, uint32_t ui, const std::vector<sl_panel>& windows,
                const std::vector<sl_panel_place>& places, uint32_t menu_scale) {
    const sonar::render::Display on = display(columns, ui);
    bool fine = true;
    auto expect = [&](bool ok, const char* what, size_t i, size_t j) {
        if (!ok) {
            std::fprintf(stderr, "  %u columns, ui %u: %s (windows %zu, %zu)\n", columns, ui, what, i, j);
            fine = false;
        }
    };
    const uint32_t most = std::min(std::max(ui, sonar::render::game_ui_scale), sonar::render::max_ui_scale);
    expect(menu_scale >= sonar::render::game_ui_scale && menu_scale <= most, "the menus' scale out of range", 0, 0);
    for (size_t i = 0; i < windows.size(); ++i) {
        const sl_panel& w = windows[i];
        const sl_panel_place& at = places[i];
        if (!sized(w)) {
            expect(at.width == 0.0f && at.height == 0.0f, "a window of no size given a block", i, i);
            continue;
        }
        if (w.flags & SL_PANEL_MENU) {
            expect(at.ui_scale == menu_scale, "a menu not at the menus' scale", i, i);
        } else {
            // The HUD at the display's rule, never moved.
            expect(at.ui_scale == 0 && at.offset_x == 0 && at.offset_y == 0, "the HUD moved or scaled apart", i, i);
        }
        const Box b = shown(w, at, on);
        constexpr double slack = 1e-6;
        expect(b.x0 >= -slack && b.y0 >= -slack && b.x1 <= columns + slack && b.y1 <= frame_height + slack,
               "a window off the display", i, i);
        // Nothing shown overlaps: a menu's window and a HUD window that holds a place, or two menus' blocks.
        for (size_t j = 0; j < windows.size(); ++j) {
            const sl_panel& o = windows[j];
            if (j == i || !sized(o) || !(w.flags & SL_PANEL_MENU))
                continue;
            const bool other_block = !same(at, places[j]);
            if ((o.flags & SL_PANEL_MENU) ? other_block : holds_place(windows, j))
                expect(!overlap(b, shown(o, places[j], on)), "a menu overlaps", i, j);
        }
    }
    CHECK(fine);
}

} // namespace

TEST_CASE("panel layout: the HUD follows the display's rule and stays still when a menu opens") {
    const Layout layout;
    for (const uint32_t columns : displays)
        for (const uint32_t ui : {69u, 150u}) {
            const std::vector<sl_panel> hud = field(), open = field_menu();
            const std::vector<sl_panel_place> closed = run(layout.layout, columns, ui, hud);
            const std::vector<sl_panel_place> opened = run(layout.layout, columns, ui, open);
            // The windows before the menu's are the HUD's, as they were; the clock is the last of each.
            for (size_t i = 0; i < 5; ++i) {
                CHECK(same(closed[i], opened[i]));
                CHECK_EQ(opened[i].ui_scale, 0u);
                CHECK_EQ(opened[i].offset_x, 0);
                CHECK_EQ(opened[i].offset_y, 0);
            }
            // The status rests at the top left corner, where the setting scales it.
            CHECK_EQ(opened[0].anchor, static_cast<uint32_t>(SL_ANCHOR_LEFT | SL_ANCHOR_TOP));
        }
}

TEST_CASE("panel layout: menus at the game's size or larger, clear of the HUD and on the display") {
    const Layout layout;
    for (const uint32_t columns : displays)
        for (const uint32_t ui : {69u, 120u, 150u})
            for (const std::vector<sl_panel>& windows : {field_menu(), shop()}) {
                const std::vector<sl_panel_place> places = run(layout.layout, columns, ui, windows);
                check_rule(columns, ui, windows, places, sl_panel_layout_menu_scale(layout.layout));
            }
    // Below 100 the menus are at the game's size, as large as the console drew them beside a HUD made smaller.
    run(layout.layout, 640, 69, field_menu());
    CHECK_EQ(sl_panel_layout_menu_scale(layout.layout), 100u);
    // At 150 on the widest display the menus grow with the setting.
    run(layout.layout, 1120, 150, shop());
    CHECK(sl_panel_layout_menu_scale(layout.layout) > 100u);
}

TEST_CASE("panel layout: at the UI scale 100 every window is at the console's place") {
    const Layout layout;
    CHECK_EQ(sl_panel_layout_one_scale(100), 1);
    CHECK_EQ(sl_panel_layout_one_scale(69), 0);
    CHECK_EQ(sl_panel_layout_one_scale(150), 0);
    for (const uint32_t columns : displays) {
        const std::vector<sl_panel> windows = field_menu();
        const std::vector<sl_panel_place> places = run(layout.layout, columns, 100, windows);
        for (const sl_panel_place& at : places) {
            CHECK_EQ(at.ui_scale, 0u);
            CHECK_EQ(at.offset_x, 0);
            CHECK_EQ(at.offset_y, 0);
        }
        // The command list touches the status: one block of both, as the console draws them.
        CHECK(same(places[0], places[5]));
        CHECK_EQ(sl_panel_layout_menu_scale(layout.layout), 100u);
    }
}

TEST_CASE("panel layout: a HUD window open with nothing drawn, or under a menu, holds no place") {
    const Layout layout;
    // A menu on the right at 150 on a 4:3 display, and a HUD window where it would grow to.
    std::vector<sl_panel> windows = {
        window(400, 200, 200, 200, SL_PANEL_MENU),
        window(300, 200, 60, 60, 0),
    };
    std::vector<sl_panel_place> places = run(layout.layout, 640, 150, windows);
    CHECK_EQ(places[0].ui_scale, 150u);
    CHECK_EQ(places[0].offset_x, 0);
    CHECK_EQ(places[0].offset_y, 0);
    // Shown, it holds its place: the menu moves or draws smaller.
    windows[1].flags = SL_PANEL_SHOWN;
    places = run(layout.layout, 640, 150, windows);
    check_rule(640, 150, windows, places, sl_panel_layout_menu_scale(layout.layout));
    CHECK(places[0].ui_scale < 150u || places[0].offset_x != 0 || places[0].offset_y != 0);
    // Shown under the menu's middle, as a palette the menu's status opens over, it holds none.
    windows[1] = window(450, 250, 60, 60, SL_PANEL_SHOWN);
    places = run(layout.layout, 640, 150, windows);
    CHECK_EQ(places[0].ui_scale, 150u);
    CHECK_EQ(places[0].offset_x, 0);
    CHECK_EQ(places[0].offset_y, 0);
}

TEST_CASE("panel layout: a window of no size takes the menus' scale while a menu is open") {
    const Layout layout;
    std::vector<sl_panel> windows = field_menu();
    windows.push_back(window(100, 100, 40, 40, SL_PANEL_ALONE));
    std::vector<sl_panel_place> places = run(layout.layout, 854, 69, windows);
    const sl_panel_place& clock = places[8];
    CHECK_EQ(clock.ui_scale, 100u);
    CHECK_EQ(clock.width, 0.0f);
    // A balloon keeps the display's rule and the middle.
    CHECK_EQ(places[9].ui_scale, 0u);
    CHECK_EQ(places[9].anchor, static_cast<uint32_t>(SL_ANCHOR_CENTER));
    // With the menu closed the clock follows the display's rule.
    places = run(layout.layout, 854, 69, field());
    CHECK_EQ(places.back().ui_scale, 0u);
    // At 100 too.
    places = run(layout.layout, 854, 100, field_menu());
    CHECK_EQ(places[8].ui_scale, 0u);
}

TEST_CASE("panel layout: a press's flash takes the place of the block it falls in, since the frame's begin") {
    const Layout layout;
    sl_panel_place out{};
    CHECK_EQ(sl_panel_layout_place_rect(layout.layout, 30, 90, 10, 10, &out), 0);
    sl_panel_layout_begin(layout.layout);
    const std::vector<sl_panel_place> places = run(layout.layout, 1120, 150, field_menu());
    // In the command list, below the status it opens against.
    REQUIRE_EQ(sl_panel_layout_place_rect(layout.layout, 30, 200, 10, 10, &out), 1);
    CHECK(same(out, places[5]));
    // In the status.
    REQUIRE_EQ(sl_panel_layout_place_rect(layout.layout, 40, 40, 4, 4, &out), 1);
    CHECK(same(out, places[0]));
    // Nowhere.
    out.ui_scale = 77;
    CHECK_EQ(sl_panel_layout_place_rect(layout.layout, 630, 10, 4, 4, &out), 0);
    CHECK_EQ(out.ui_scale, 77u);
    // A new frame forgets them.
    sl_panel_layout_begin(layout.layout);
    CHECK_EQ(sl_panel_layout_place_rect(layout.layout, 30, 200, 10, 10, &out), 0);
}

TEST_CASE("panel layout: a run as one kept gives the same places, and one changed is laid out again") {
    const Layout layout;
    const std::vector<sl_panel> windows = field_menu();
    const std::vector<sl_panel_place> first = run(layout.layout, 854, 150, windows);
    for (uint32_t ui : {69u, 100u, 120u, 130u, 140u}) // past the four kept
        run(layout.layout, 854, ui, windows);
    const std::vector<sl_panel_place> again = run(layout.layout, 854, 150, windows);
    const std::vector<sl_panel_place> kept = run(layout.layout, 854, 150, windows);
    for (size_t i = 0; i < windows.size(); ++i) {
        CHECK(same(first[i], again[i]));
        CHECK(same(first[i], kept[i]));
    }
    // The setting out of range is held to it.
    const std::vector<sl_panel_place> over = run(layout.layout, 854, 400, windows);
    for (size_t i = 0; i < windows.size(); ++i)
        CHECK(same(first[i], over[i]));
}

TEST_CASE("panel layout: windows past 64 are blocks of their own at the display's rule") {
    const Layout layout;
    std::vector<sl_panel> windows;
    for (int i = 0; i < 70; ++i)
        windows.push_back(window(static_cast<float>(i % 10) * 60.0f, static_cast<float>(i / 10) * 60.0f, 50, 50,
                                 i % 2 ? SL_PANEL_MENU : SL_PANEL_SHOWN));
    const std::vector<sl_panel_place> places = run(layout.layout, 854, 150, windows);
    for (size_t i = 64; i < windows.size(); ++i) {
        CHECK_EQ(places[i].ui_scale, 0u);
        CHECK_EQ(places[i].x, windows[i].x);
        CHECK_EQ(places[i].width, windows[i].width);
    }
}

TEST_CASE("panel layout: arguments refused") {
    const Layout layout;
    const std::vector<sl_panel> windows = shop();
    std::vector<sl_panel_place> places(windows.size());
    sl_panel_layout_desc d = desc(854, 100, windows);
    CHECK_EQ(sl_panel_layout_run(nullptr, &d, places.data()), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_panel_layout_run(layout.layout, nullptr, places.data()), SL_ERROR_INVALID_ARGUMENT);
    CHECK_EQ(sl_panel_layout_run(layout.layout, &d, nullptr), SL_ERROR_INVALID_ARGUMENT);
    d.struct_size = 0;
    CHECK_EQ(sl_panel_layout_run(layout.layout, &d, places.data()), SL_ERROR_INVALID_ARGUMENT);
    d = desc(854, 100, windows);
    d.frame_height = 0;
    CHECK_EQ(sl_panel_layout_run(layout.layout, &d, places.data()), SL_ERROR_INVALID_ARGUMENT);
    d = desc(854, 100, windows);
    d.panels = nullptr;
    CHECK_EQ(sl_panel_layout_run(layout.layout, &d, places.data()), SL_ERROR_INVALID_ARGUMENT);
    // No windows is a run.
    d.panel_count = 0;
    CHECK_EQ(sl_panel_layout_run(layout.layout, &d, nullptr), SL_OK);
    // Negative or non-finite group_gap / avoid_margin are refused.
    d = desc(854, 100, windows);
    d.group_gap = -1.0f;
    CHECK_EQ(sl_panel_layout_run(layout.layout, &d, places.data()), SL_ERROR_INVALID_ARGUMENT);
    d = desc(854, 100, windows);
    d.avoid_margin = -0.5f;
    CHECK_EQ(sl_panel_layout_run(layout.layout, &d, places.data()), SL_ERROR_INVALID_ARGUMENT);
    sl_panel_place out{};
    CHECK_EQ(sl_panel_layout_place_rect(nullptr, 0, 0, 1, 1, &out), 0);
    CHECK_EQ(sl_panel_layout_place_rect(layout.layout, 0, 0, 1, 1, nullptr), 0);
    CHECK_EQ(sl_panel_layout_menu_scale(nullptr), 100u);
    sl_panel_layout_begin(nullptr);
    sl_panel_layout_destroy(nullptr);
}

TEST_CASE("panel layout: custom group_gap and avoid_margin override defaults") {
    const Layout layout;
    // Two menu panels separated by 8 logical pixels: merged at default gap (10), separate at group_gap = 4.
    const std::vector<sl_panel> pair = {window(100, 100, 80, 60, SL_PANEL_MENU),
                                        window(188, 100, 80, 60, SL_PANEL_MENU)};
    std::vector<sl_panel_place> def_places(pair.size()), tight_places(pair.size());
    sl_panel_layout_desc d = desc(854, 100, pair);
    REQUIRE_EQ(sl_panel_layout_run(layout.layout, &d, def_places.data()), SL_OK);
    CHECK_EQ(def_places[0].width, 168.0f);
    CHECK_EQ(def_places[1].width, 168.0f);
    d.group_gap = 4.0f;
    REQUIRE_EQ(sl_panel_layout_run(layout.layout, &d, tight_places.data()), SL_OK);
    CHECK_EQ(tight_places[0].width, 80.0f);
    CHECK_EQ(tight_places[1].width, 80.0f);
}

TEST_CASE("panel layout: at UI scale 100 a non-overlapping dialog does not merge across HUD blocks") {
    const Layout layout;
    // PSO Rico / NPC quest message (88, 120, 384x80) sits 7 px below TWindowStatus (28, 37, 228x76) and 3 px above
    // TWindowMessageInfomation (373, 203, 255x120), without overlapping either. Neither HUD window nor the centered
    // dialog should merge across the HUD/menu boundary, while an overlapping main menu still joins TWindowStatus.
    const std::vector<sl_panel> dialog = {
        window(28, 37, 228, 76, SL_PANEL_SHOWN),    // status HUD, top-left
        window(88, 120, 384, 80, SL_PANEL_MENU),    // quest message dialog, center
        window(373, 203, 255, 120, SL_PANEL_SHOWN), // info HUD, right
    };
    for (const uint32_t columns : displays) {
        const std::vector<sl_panel_place> places = run(layout.layout, columns, 100, dialog);
        CHECK_EQ(places[0].anchor, static_cast<uint32_t>(SL_ANCHOR_LEFT | SL_ANCHOR_TOP));
        CHECK_EQ(places[1].anchor, static_cast<uint32_t>(SL_ANCHOR_CENTER));
        CHECK_EQ(places[2].anchor, static_cast<uint32_t>(SL_ANCHOR_RIGHT));
        CHECK(!same(places[0], places[1]));
        CHECK(!same(places[1], places[2]));
    }
}
