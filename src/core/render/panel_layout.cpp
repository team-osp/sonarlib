// SPDX-License-Identifier: GPL-3.0-or-later
// A game's windows laid out on a display (frame.h, sl_panel_layout): the HUD's by the display's rule, the menus' at a
// scale of their own, moved clear of the HUD where the game's places would overlap, placed as the sinks place a view
// of the game's 2D (place.hpp).
#include "render/place.hpp"

#include <sonar/render.h>

#include <sonar/base/memory.hpp>
#include <sonar/base/sized.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

using sonar::render::Display;
using sonar::render::game_ui_scale;
using sonar::render::max_ui_scale;
using sonar::render::min_ui_scale;
using sonar::render::Place;
using sonar::render::ViewScale;

// The windows of a run that join blocks, the runs kept, and the blocks kept since a begin.
constexpr uint32_t max_windows = 64;
constexpr uint32_t max_kept = 4;
constexpr uint32_t max_blocks = 64;

// Default proximity within which two sibling windows merge into one layout block, and default separation kept between
// non-overlapping menu blocks and held HUD panels (overridable via sl_panel_layout_desc::group_gap / avoid_margin).
constexpr float default_gap = 10.0f;
constexpr float default_margin = 4.0f;

struct Box {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
};

bool touch(const Box& a, const Box& b, float gap) {
    return a.x0 <= b.x1 + gap && b.x0 <= a.x1 + gap && a.y0 <= b.y1 + gap && b.y0 <= a.y1 + gap;
}

bool holds(const Box& b, float x, float y) { return x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1; }

float whole_up(float v) {
    const float whole = static_cast<float>(static_cast<int32_t>(v));
    return whole < v ? whole + 1.0f : whole;
}

float whole_down(float v) {
    const float whole = static_cast<float>(static_cast<int32_t>(v));
    return whole > v ? whole - 1.0f : whole;
}

float magnitude(float v) { return v < 0.0f ? -v : v; }

uint32_t find(uint32_t* group, uint32_t i) {
    while (group[i] != i)
        i = group[i] = group[group[i]];
    return i;
}

// Where a box of the frame is drawn on the display, in its logical pixels: by its anchor at the display's rule, or at
// percent, as the sinks place a view of the game's 2D.
Box shown(const Box& b, uint32_t anchor, uint32_t percent, const Display& on) {
    const Place p = sonar::render::place(on, anchor, true, ViewScale{percent, 0, 0});
    return {static_cast<float>(p.column(b.x0)), static_cast<float>(p.row(b.y0)), static_cast<float>(p.column(b.x1)),
            static_cast<float>(p.row(b.y1))};
}

// Whether a box stays on the display and keeps the margin from each box laid before it.
bool clear(const Box& b, const Box* laid, uint32_t count, const Display& on, float margin) {
    constexpr float slack = 0.01f;
    if (b.x0 < -slack || b.y0 < -slack || b.x1 > static_cast<float>(on.columns) + slack ||
        b.y1 > static_cast<float>(on.height) + slack)
        return false;
    for (uint32_t i = 0; i < count; ++i) {
        const Box& o = laid[i];
        if (b.x0 < o.x1 + margin - slack && o.x0 < b.x1 + margin - slack && b.y0 < o.y1 + margin - slack &&
            o.y0 < b.y1 + margin - slack)
            return false;
    }
    return true;
}

// A block of a run: where it rests on the frame, its anchor, whether it holds a menu's windows, and where it is laid:
// its scale, 0 for the display's rule, and offset.
struct Block {
    Box rest;
    uint32_t anchor = SL_ANCHOR_CENTER;
    bool menu = false;
    uint32_t scale = 0;
    int32_t dx = 0, dy = 0;
};

// A HUD window that holds a place: where it rests and its block's anchor.
struct Held {
    Box rest;
    uint32_t anchor = SL_ANCHOR_CENTER;
};

// Lays the menus' blocks out at percent clear of the held HUD windows and of each other, in order: each where its
// anchor puts it or moved by the fewest whole pixels that clear it. True when every one found a place; one that
// finds none stays where its anchor puts it.
bool lay(const Display& on, Block* blocks, uint32_t count, const Held* held, uint32_t held_count, uint32_t percent,
         float margin) {
    Box at[2 * max_windows];
    uint32_t placed = 0;
    for (uint32_t i = 0; i < held_count; ++i)
        at[placed++] = shown(held[i].rest, held[i].anchor, 0, on);
    bool all = true;
    for (uint32_t i = 0; i < count; ++i) {
        Block& block = blocks[i];
        if (!block.menu)
            continue;
        const Box b = shown(block.rest, block.anchor, percent, on);
        float dx = 0.0f, dy = 0.0f;
        if (!clear(b, at, placed, on, margin)) {
            // The moves along each axis: none, past either edge of each box laid, and back onto the display.
            float xs[2 * 2 * max_windows + 3], ys[2 * 2 * max_windows + 3];
            uint32_t nx = 0, ny = 0;
            xs[nx++] = 0.0f;
            ys[ny++] = 0.0f;
            for (uint32_t k = 0; k < placed; ++k) {
                xs[nx++] = whole_up(at[k].x1 + margin - b.x0);
                xs[nx++] = whole_down(at[k].x0 - margin - b.x1);
                ys[ny++] = whole_up(at[k].y1 + margin - b.y0);
                ys[ny++] = whole_down(at[k].y0 - margin - b.y1);
            }
            xs[nx++] = whole_up(-b.x0);
            xs[nx++] = whole_down(static_cast<float>(on.columns) - b.x1);
            ys[ny++] = whole_up(-b.y0);
            ys[ny++] = whole_down(static_cast<float>(on.height) - b.y1);
            float best = -1.0f;
            for (uint32_t x = 0; x < nx; ++x)
                for (uint32_t y = 0; y < ny; ++y) {
                    const float cost = magnitude(xs[x]) + magnitude(ys[y]);
                    if ((best < 0.0f || cost < best) &&
                        clear(Box{b.x0 + xs[x], b.y0 + ys[y], b.x1 + xs[x], b.y1 + ys[y]}, at, placed, on, margin)) {
                        best = cost;
                        dx = xs[x];
                        dy = ys[y];
                    }
                }
            if (best < 0.0f) {
                all = false;
                dx = dy = 0.0f;
            }
        }
        block.scale = percent;
        block.dx = static_cast<int32_t>(dx);
        block.dy = static_cast<int32_t>(dy);
        at[placed++] = Box{b.x0 + dx, b.y0 + dy, b.x1 + dx, b.y1 + dy};
    }
    return all;
}

// A place a menu's block may move to, and the whole logical pixels it moves.
struct Move {
    float dx = 0.0f, dy = 0.0f, cost = 0.0f;
};

// The search of places for the menus' blocks where laying them one by one leaves one with none (search): the boxes
// laid so far, the moves of the blocks on the way and of the best way found, and the tries left.
struct Search {
    const Display* on = nullptr;
    Block* blocks = nullptr;
    uint32_t count = 0, percent = 0;
    float margin = default_margin;
    Box at[2 * max_windows];
    uint32_t placed = 0;
    Move way[max_windows], best_way[max_windows];
    float best = -1.0f;
    uint32_t tries = 0;
};

// The tries a search makes, and the cheapest places of a block it tries each from: enough for the few menus a game
// opens at once, and bounded for a frame whose windows change.
constexpr uint32_t search_tries = 2048;
constexpr uint32_t search_moves = 8;

// The cheapest moves, at most search_moves, that clear a box shown at b of the boxes laid: none, past either edge of
// each box laid, and back onto the display, along each axis and both at once. Their count.
uint32_t moves(const Box& b, const Box* at, uint32_t placed, const Display& on, float margin, Move* out) {
    float xs[2 * 2 * max_windows + 3], ys[2 * 2 * max_windows + 3];
    uint32_t nx = 0, ny = 0;
    xs[nx++] = 0.0f;
    ys[ny++] = 0.0f;
    for (uint32_t k = 0; k < placed; ++k) {
        xs[nx++] = whole_up(at[k].x1 + margin - b.x0);
        xs[nx++] = whole_down(at[k].x0 - margin - b.x1);
        ys[ny++] = whole_up(at[k].y1 + margin - b.y0);
        ys[ny++] = whole_down(at[k].y0 - margin - b.y1);
    }
    xs[nx++] = whole_up(-b.x0);
    xs[nx++] = whole_down(static_cast<float>(on.columns) - b.x1);
    ys[ny++] = whole_up(-b.y0);
    ys[ny++] = whole_down(static_cast<float>(on.height) - b.y1);
    uint32_t count = 0;
    for (uint32_t x = 0; x < nx; ++x)
        for (uint32_t y = 0; y < ny; ++y) {
            const Move m{xs[x], ys[y], magnitude(xs[x]) + magnitude(ys[y])};
            if (count == search_moves && m.cost >= out[count - 1].cost)
                continue;
            bool seen = false;
            for (uint32_t k = 0; k < count && !seen; ++k)
                seen = out[k].dx == m.dx && out[k].dy == m.dy;
            if (seen || !clear(Box{b.x0 + m.dx, b.y0 + m.dy, b.x1 + m.dx, b.y1 + m.dy}, at, placed, on, margin))
                continue;
            // Kept by cost, the first found first among equals.
            uint32_t k = count < search_moves ? count++ : count - 1;
            while (k > 0 && out[k - 1].cost > m.cost) {
                out[k] = out[k - 1];
                k--;
            }
            out[k] = m;
        }
    return count;
}

// Places the menus' blocks from block i on, each at one of its cheapest moves, keeping the way of the fewest pixels
// moved in all that places every one.
void search_from(Search& s, uint32_t i, float cost) {
    while (i < s.count && !s.blocks[i].menu)
        i++;
    if (i == s.count) {
        if (s.best < 0.0f || cost < s.best) {
            s.best = cost;
            std::copy(s.way, s.way + s.count, s.best_way);
        }
        return;
    }
    if (s.tries == 0)
        return;
    s.tries--;
    const Box b = shown(s.blocks[i].rest, s.blocks[i].anchor, s.percent, *s.on);
    Move options[search_moves];
    const uint32_t n = moves(b, s.at, s.placed, *s.on, s.margin, options);
    for (uint32_t k = 0; k < n; ++k) {
        if (s.best >= 0.0f && cost + options[k].cost >= s.best)
            break;
        s.way[i] = options[k];
        s.at[s.placed++] = Box{b.x0 + options[k].dx, b.y0 + options[k].dy, b.x1 + options[k].dx, b.y1 + options[k].dy};
        search_from(s, i + 1, cost + options[k].cost);
        s.placed--;
    }
}

// Lays the menus' blocks out at percent as lay does, where laying them one by one in order leaves one with none: each
// at one of its cheapest places such that every later one finds one too, the fewest pixels moved in all, within
// search_tries. True when it found such places; the blocks are left as they were when it found none.
bool search(const Display& on, Block* blocks, uint32_t count, const Held* held, uint32_t held_count, uint32_t percent,
            float margin) {
    Search s;
    s.on = &on;
    s.blocks = blocks;
    s.count = count;
    s.percent = percent;
    s.margin = margin;
    s.tries = search_tries;
    for (uint32_t i = 0; i < held_count; ++i)
        s.at[s.placed++] = shown(held[i].rest, held[i].anchor, 0, on);
    search_from(s, 0, 0.0f);
    const bool found = s.best >= 0.0f;
    for (uint32_t i = 0; found && i < count; ++i)
        if (blocks[i].menu) {
            blocks[i].scale = percent;
            blocks[i].dx = static_cast<int32_t>(s.best_way[i].dx);
            blocks[i].dy = static_cast<int32_t>(s.best_way[i].dy);
        }
    return found;
}

// A run kept: its display and windows, the places it gave, its blocks and the menus' scale it chose, 0 with no
// menu's block.
struct Run {
    bool used = false;
    uint32_t frame_width = 0, frame_height = 0, columns = 0, ui = 0, count = 0;
    float gap = default_gap, margin = default_margin;
    sl_panel windows[max_windows]{};
    sl_panel_place places[max_windows]{};
    sl_panel_place blocks[max_windows]{};
    uint32_t block_count = 0;
    uint32_t menu_scale = 0;
};

sl_panel_place place_of(const Block& b) {
    return {b.rest.x0, b.rest.y0, b.rest.x1 - b.rest.x0, b.rest.y1 - b.rest.y0, b.anchor, b.scale, b.dx, b.dy};
}

// The place of a window that joins no block: the frame's middle, at the display's rule for one alone or at the given
// scale.
sl_panel_place place_of_unsized(const sl_panel& w, uint32_t ui_scale) {
    sl_panel_place p{};
    p.anchor = SL_ANCHOR_CENTER;
    p.ui_scale = (w.flags & SL_PANEL_ALONE) ? 0u : ui_scale;
    return p;
}

// Lays out a run's windows, count at most max_windows, into run.
void lay_out(const Display& on, const sl_panel* windows, uint32_t count, float gap, float margin, Run& run) {
    const bool one_scale = on.ui_scale == game_ui_scale;
    const float width = static_cast<float>(on.width), height = static_cast<float>(on.height);
    Box own[max_windows];
    bool sized[max_windows], menu[max_windows];
    uint32_t group[max_windows];
    for (uint32_t i = 0; i < count; ++i) {
        const sl_panel& w = windows[i];
        sized[i] = !(w.flags & SL_PANEL_ALONE) && w.width > 0.0f && w.height > 0.0f;
        menu[i] = (w.flags & SL_PANEL_MENU) != 0;
        own[i] = Box{std::clamp(w.x, 0.0f, width), std::clamp(w.y, 0.0f, height),
                     std::clamp(w.x + w.width, 0.0f, width), std::clamp(w.y + w.height, 0.0f, height)};
        group[i] = i;
        for (uint32_t other = 0; sized[i] && other < i; ++other)
            if (sized[other] && ((menu[other] == menu[i] && touch(own[i], own[other], gap)) ||
                                 (one_scale && menu[other] != menu[i] && touch(own[i], own[other], 0.0f))))
                group[find(group, other)] = find(group, i);
    }
    // The blocks in the order of their first windows: each one's union, its first window's anchor, and whether it
    // holds a menu's window.
    Block blocks[max_windows];
    uint32_t slot[max_windows];
    uint32_t block_count = 0;
    for (uint32_t i = 0; i < count; ++i)
        slot[i] = max_windows;
    for (uint32_t i = 0; i < count; ++i) {
        if (!sized[i])
            continue;
        const uint32_t root = find(group, i);
        if (slot[root] == max_windows) {
            Block& b = blocks[block_count];
            b = Block{};
            b.rest = own[i];
            b.anchor = static_cast<uint32_t>(sl_anchor_of_rect(own[i].x0, own[i].y0, own[i].x1 - own[i].x0,
                                                               own[i].y1 - own[i].y0, on.width, on.height));
            slot[root] = block_count++;
        }
        Block& b = blocks[slot[root]];
        b.rest = Box{std::min(b.rest.x0, own[i].x0), std::min(b.rest.y0, own[i].y0), std::max(b.rest.x1, own[i].x1),
                     std::max(b.rest.y1, own[i].y1)};
        b.menu = b.menu || (menu[i] && !one_scale);
    }
    bool any_menu = false, menu_open = false;
    for (uint32_t i = 0; i < block_count; ++i)
        any_menu = any_menu || blocks[i].menu;
    for (uint32_t i = 0; i < count; ++i)
        menu_open = menu_open || (sized[i] && menu[i]);
    // The HUD windows that hold a place: shown, and with no menu's block over their middle.
    Held held[max_windows];
    uint32_t held_count = 0;
    for (uint32_t i = 0; any_menu && i < count; ++i) {
        if (!sized[i] || menu[i] || !(windows[i].flags & SL_PANEL_SHOWN))
            continue;
        const float x = 0.5f * (own[i].x0 + own[i].x1), y = 0.5f * (own[i].y0 + own[i].y1);
        bool under = false;
        for (uint32_t b = 0; b < block_count && !under; ++b)
            under = blocks[b].menu && holds(blocks[b].rest, x, y);
        if (!under)
            held[held_count++] = Held{own[i], blocks[slot[find(group, i)]].anchor};
    }
    // The menus' scale: the greatest from the setting, held to 100 and 150, down to 101 at which every menu's block
    // finds a place laid one by one; else 100, where the blocks are searched for places that clear them all when one
    // by one leaves one with none, and one that finds none still stays at its anchor's. At the UI scale 100, 100.
    run.menu_scale = one_scale || menu_open ? game_ui_scale : 0;
    if (any_menu) {
        uint32_t percent = std::clamp(on.ui_scale, game_ui_scale, max_ui_scale);
        while (percent > game_ui_scale && !lay(on, blocks, block_count, held, held_count, percent, margin))
            percent--;
        if (percent == game_ui_scale && !lay(on, blocks, block_count, held, held_count, percent, margin))
            search(on, blocks, block_count, held, held_count, percent, margin);
        run.menu_scale = percent;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (sized[i])
            run.places[i] = place_of(blocks[slot[find(group, i)]]);
        else
            run.places[i] = place_of_unsized(windows[i], one_scale ? 0u : run.menu_scale);
    }
    run.block_count = block_count;
    for (uint32_t i = 0; i < block_count; ++i)
        run.blocks[i] = place_of(blocks[i]);
}

} // namespace

struct sl_panel_layout {
    Run kept[max_kept];
    uint32_t next_kept = 0;
    sl_panel_place blocks[max_blocks]{};
    uint32_t block_count = 0;
    uint32_t menu_scale = game_ui_scale;

    void add_block(const sl_panel_place& place) {
        if (block_count < max_blocks)
            blocks[block_count++] = place;
    }
};

sl_panel_layout* sl_panel_layout_create(void) { return sonar::mem_new<sl_panel_layout>(); }

void sl_panel_layout_destroy(sl_panel_layout* layout) {
    if (layout)
        sonar::mem_delete(layout);
}

void sl_panel_layout_begin(sl_panel_layout* layout) {
    if (layout)
        layout->block_count = 0;
}

sl_result sl_panel_layout_run(sl_panel_layout* layout, const sl_panel_layout_desc* desc, sl_panel_place* places) {
    sl_panel_layout_desc scratch;
    if (!layout || !desc || !(desc = SL_SIZED_READ(sl_panel_layout_desc, desc, &scratch)) || !desc->frame_width ||
        !desc->frame_height || (desc->panel_count && (!desc->panels || !places)) || !(desc->group_gap >= 0.0f) ||
        !std::isfinite(desc->group_gap) || !(desc->avoid_margin >= 0.0f) || !std::isfinite(desc->avoid_margin))
        return SL_ERROR_INVALID_ARGUMENT;
    const float gap = desc->group_gap > 0.0f ? desc->group_gap : default_gap;
    const float margin = desc->avoid_margin > 0.0f ? desc->avoid_margin : default_margin;
    const Display on{desc->frame_width, desc->frame_height, std::max(desc->columns, desc->frame_width),
                     std::clamp(desc->ui_scale, min_ui_scale, max_ui_scale)};
    const uint32_t count = std::min(desc->panel_count, max_windows);
    // A run as one kept gives its places again.
    Run* run = nullptr;
    for (Run& k : layout->kept)
        if (k.used && k.frame_width == on.width && k.frame_height == on.height && k.columns == on.columns &&
            k.ui == on.ui_scale && k.gap == gap && k.margin == margin && k.count == count &&
            (count == 0 || std::memcmp(k.windows, desc->panels, sizeof *desc->panels * count) == 0)) {
            run = &k;
            break;
        }
    if (!run) {
        run = &layout->kept[layout->next_kept];
        layout->next_kept = (layout->next_kept + 1) % max_kept;
        run->used = true;
        run->frame_width = on.width;
        run->frame_height = on.height;
        run->columns = on.columns;
        run->ui = on.ui_scale;
        run->gap = gap;
        run->margin = margin;
        run->count = count;
        if (count)
            std::memcpy(run->windows, desc->panels, sizeof *desc->panels * count);
        lay_out(on, desc->panels, count, gap, margin, *run);
    }
    if (count)
        std::memcpy(places, run->places, sizeof *places * count);
    for (uint32_t i = 0; i < run->block_count; ++i)
        layout->add_block(run->blocks[i]);
    if (run->menu_scale)
        layout->menu_scale = run->menu_scale;
    // Each window past the blocks' is a block of its own, at the display's rule.
    for (uint32_t i = count; i < desc->panel_count; ++i) {
        const sl_panel& w = desc->panels[i];
        const bool sized = !(w.flags & SL_PANEL_ALONE) && w.width > 0.0f && w.height > 0.0f;
        if (!sized) {
            places[i] = place_of_unsized(w, on.ui_scale == game_ui_scale ? 0u : run->menu_scale);
            continue;
        }
        const auto anchor = static_cast<uint32_t>(sl_anchor_of_rect(w.x, w.y, w.width, w.height, on.width, on.height));
        places[i] = sl_panel_place{w.x, w.y, w.width, w.height, anchor, 0, 0, 0};
        layout->add_block(places[i]);
    }
    return SL_OK;
}

int sl_panel_layout_place_rect(const sl_panel_layout* layout, float x, float y, float width, float height,
                               sl_panel_place* out) {
    if (!layout || !out)
        return 0;
    const float mx = x + 0.5f * width, my = y + 0.5f * height;
    for (uint32_t i = 0; i < layout->block_count; ++i) {
        const sl_panel_place& b = layout->blocks[i];
        if (holds(Box{b.x, b.y, b.x + b.width, b.y + b.height}, mx, my)) {
            *out = b;
            return 1;
        }
    }
    return 0;
}

uint32_t sl_panel_layout_menu_scale(const sl_panel_layout* layout) {
    return layout ? layout->menu_scale : game_ui_scale;
}

int sl_panel_layout_one_scale(uint32_t ui_scale) { return ui_scale == game_ui_scale; }

uint32_t sl_anchor_ui_scale(uint32_t anchor, uint32_t ui_scale) {
    if (!sonar::render::anchor_valid(anchor))
        return game_ui_scale;
    Display on;
    on.ui_scale = std::clamp(ui_scale, min_ui_scale, max_ui_scale);
    return sonar::render::anchor_ui_scale(on, anchor);
}
