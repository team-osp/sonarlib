// SPDX-License-Identifier: GPL-3.0-or-later
// The C API of ui.h over the library's one Overlay.
//
// Every call holds the instance for its length: it counts itself in `users` before it loads the pointer, and a
// shutdown clears the pointer before it waits for `users` to reach zero, so a call either sees no instance or
// finishes with it before it is freed.
#include "runtime/window.hpp"
#include "ui/overlay.hpp"
#include "ui/ui.hpp"

#include <sonar/base/memory.hpp>
#include <sonar/base/sized.h>

#include <atomic>
#include <mutex>
#include <thread>

namespace sonar {
namespace {

using ui::Overlay;

struct State {
    std::mutex lifetime; // init and shutdown, one at a time
    std::atomic<Overlay*> instance{nullptr};
    std::atomic<uint32_t> users{0};
    ui::Renderer* default_renderer = nullptr; // under lifetime
};

State& state() {
    static State instance;
    return instance;
}

// The instance for one call, or null before init and after shutdown.
class Use {
  public:
    Use() {
        state().users.fetch_add(1);
        overlay_ = state().instance.load();
    }
    ~Use() { state().users.fetch_sub(1); }
    Use(const Use&) = delete;
    Use& operator=(const Use&) = delete;

    explicit operator bool() const { return overlay_ != nullptr; }
    Overlay* operator->() const { return overlay_; }

  private:
    Overlay* overlay_ = nullptr;
};

// The window system's way to the overlay (runtime/window.hpp), installed while the overlay runs.
int route_event(const sl_ui_event& event) {
    Use u;
    return u ? u->handle_event(event) : 0;
}

uint32_t route_wants() {
    Use u;
    return u ? u->wants_input() : 0;
}

int route_visible() {
    Use u;
    return u && u->visible() ? 1 : 0;
}

void route_gamepad(uint8_t family, const char* face) {
    Use u;
    if (u)
        u->set_pad(family, face);
}

void route_notice(const char* text, int warn) {
    Use u;
    if (u)
        u->notice(text, warn != 0);
}

constexpr EventRoute event_route{route_event, route_wants, route_visible, route_gamepad, route_notice};

} // namespace

void ui_shutdown() {
    State& s = state();
    std::lock_guard lock(s.lifetime);
    set_event_route(nullptr);
    Overlay* overlay = s.instance.exchange(nullptr);
    if (!overlay)
        return;
    while (s.users.load() != 0)
        std::this_thread::yield();
    mem_delete(overlay); // destroys its textures in the renderer, which it then forgets
}

bool ui_set_renderer(ui::Renderer* renderer) {
    Use u;
    if (!u)
        return false;
    u->set_renderer(renderer);
    return true;
}

void ui_set_default_renderer(ui::Renderer* renderer) {
    State& s = state();
    std::lock_guard lock(s.lifetime);
    ui::Renderer* old = s.default_renderer;
    s.default_renderer = renderer;
    if (Overlay* overlay = s.instance.load(); overlay && (!overlay->renderer() || overlay->renderer() == old))
        overlay->set_renderer(renderer);
}

ui::Renderer* ui_renderer() {
    Use u;
    return u ? u->renderer() : nullptr;
}

bool ui_set_stats_source(ui::StatsSource* source) {
    Use u;
    if (!u)
        return false;
    u->set_stats_source(source);
    return true;
}

bool ui_set_classes_source(ui::ClassesSource* source) {
    Use u;
    if (!u)
        return false;
    u->set_classes_source(source);
    return true;
}

ui::UiDrawData ui_draw_data() {
    Use u;
    return u ? u->draw_data() : ui::UiDrawData{};
}

bool ui_find_element(const char* id, ui::ElementView& out) {
    Use u;
    out = ui::ElementView{};
    return u && u->find_element(id, out);
}

uint64_t ui_update_count() {
    Use u;
    return u ? u->updates() : 0;
}

const char* ui_clipboard() {
    Use u;
    return u ? u->clipboard() : "";
}

uint32_t ui_file_opens() {
    Use u;
    return u ? u->file_opens() : 0;
}

bool ui_element_property(const char* id, const char* name, char* out, size_t size) {
    Use u;
    return u && u->element_property(id, name, out, size);
}

} // namespace sonar

using namespace sonar;

extern "C" {

sl_result sl_ui_init(const sl_ui_desc* desc) {
    if (!sl_is_initialized())
        return SL_ERROR_NOT_INITIALIZED;
    const sl_ui_desc defaults{};
    sl_ui_desc scratch;
    desc = desc ? SL_SIZED_READ(sl_ui_desc, desc, &scratch) : &defaults;
    if (!desc)
        return SL_ERROR_INVALID_ARGUMENT;
    State& s = state();
    std::lock_guard lock(s.lifetime);
    if (s.instance.load())
        return SL_ERROR_ALREADY_INITIALIZED;
    Overlay* overlay = mem_new<Overlay>();
    if (!overlay)
        return SL_ERROR_OUT_OF_MEMORY;
    const sl_result result = overlay->init(*desc);
    if (result != SL_OK) {
        mem_delete(overlay);
        return result;
    }
    overlay->set_renderer(s.default_renderer);
    s.instance.store(overlay);
    set_event_route(&event_route);
    return SL_OK;
}

void sl_ui_shutdown(void) { ui_shutdown(); }

int sl_ui_is_initialized(void) { return state().instance.load() ? 1 : 0; }

sl_result sl_ui_show(void) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    u->set_visible(true);
    return SL_OK;
}

sl_result sl_ui_hide(void) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    u->set_visible(false);
    return SL_OK;
}

sl_result sl_ui_toggle(void) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    u->set_visible(!u->visible());
    return SL_OK;
}

int sl_ui_is_visible(void) {
    Use u;
    return u && u->visible() ? 1 : 0;
}

sl_result sl_ui_frame(const sl_ui_frame_desc* desc) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    sl_ui_frame_desc scratch;
    desc = desc ? SL_SIZED_READ(sl_ui_frame_desc, desc, &scratch) : nullptr;
    if (!desc)
        return SL_ERROR_INVALID_ARGUMENT;
    sl_ui_frame_desc d = *desc;
    // Zero fields take the window's size and density.
    sl_window_info info{};
    const bool sized = d.width != 0 && d.height != 0;
    const bool window =
        d.window.id != 0 && (!sized || d.framebuffer_scale <= 0) && sl_window_get_info(d.window, &info) == SL_OK;
    if (d.width == 0 && window)
        d.width = info.width;
    if (d.height == 0 && window)
        d.height = info.height;
    if (d.framebuffer_scale <= 0)
        d.framebuffer_scale = window && info.pixel_density > 0 ? info.pixel_density : 1.0f;
    return u->frame(d);
}

int sl_ui_handle_event(const sl_ui_event* event) {
    Use u;
    return u && event ? u->handle_event(*event) : 0;
}

uint32_t sl_ui_wants_input(void) {
    Use u;
    return u ? u->wants_input() : 0;
}

sl_result sl_ui_add_page(const sl_ui_page_desc* desc, sl_ui_page* out) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    sl_ui_page_desc scratch;
    desc = desc ? SL_SIZED_READ(sl_ui_page_desc, desc, &scratch) : nullptr;
    return desc ? u->add_page(*desc, out) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result sl_ui_remove_page(sl_ui_page page) {
    Use u;
    return u ? u->remove_page(page) : SL_ERROR_NOT_INITIALIZED;
}

sl_ui_page sl_ui_find_page(const char* title) {
    Use u;
    return u ? u->find_page(title) : sl_ui_page{0};
}

sl_result sl_ui_select_page(sl_ui_page page) {
    Use u;
    return u ? u->select_page(page) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_ui_set_save_store(sl_save_store store) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    u->set_save_store(store);
    return SL_OK;
}

sl_result sl_ui_set_save_change_callback(sl_ui_save_change_fn fn, void* user) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    u->set_save_change_callback(fn, user);
    return SL_OK;
}

sl_result sl_ui_notify(const char* text, int warn) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    if (text && text[0])
        u->notice(text, warn != 0);
    return SL_OK;
}

sl_result sl_ui_set_page_hidden(sl_ui_page page, int hidden) {
    Use u;
    return u ? u->set_page_hidden(page, hidden != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_ui_set_setting_rule(const sl_ui_setting_rule* rule) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    return rule ? u->set_setting_rule(*rule) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result sl_ui_set_theme_token(const char* name, const char* value) {
    Use u;
    return u ? u->set_theme_token(name, value) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_ui_set_stylesheet(const char* rcss) {
    Use u;
    return u ? u->set_stylesheet(rcss) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_ui_set_hud(const char* rml) {
    Use u;
    return u ? u->set_hud(rml) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_ui_set_clipboard(const char* text) {
    Use u;
    return u ? u->set_clipboard(text) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_ui_get_clipboard(char* out, size_t capacity) {
    Use u;
    return u ? u->get_clipboard(out, capacity) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_ui_add_font(const sl_ui_font_desc* desc) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    sl_ui_font_desc scratch;
    desc = desc ? SL_SIZED_READ(sl_ui_font_desc, desc, &scratch) : nullptr;
    return desc ? u->add_font(*desc) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result sl_ui_open(const sl_ui_open_desc* desc) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    sl_ui_open_desc scratch;
    if (desc && !(desc = SL_SIZED_READ(sl_ui_open_desc, desc, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    return u->open(desc);
}

sl_result sl_ui_add_markup_page(const sl_ui_markup_page_desc* desc, sl_ui_page* out) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    sl_ui_markup_page_desc scratch;
    desc = desc ? SL_SIZED_READ(sl_ui_markup_page_desc, desc, &scratch) : nullptr;
    return desc ? u->add_markup_page(*desc, out) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result sl_ui_add_page_section(sl_ui_page page, const sl_ui_section_desc* desc, sl_ui_section* out) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    sl_ui_section_desc scratch;
    desc = desc ? SL_SIZED_READ(sl_ui_section_desc, desc, &scratch) : nullptr;
    return desc ? u->add_page_section(page, *desc, out) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result sl_ui_remove_page_section(sl_ui_section section) {
    Use u;
    return u ? u->remove_page_section(section) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_ui_add_drop_handler(const sl_ui_drop_handler_desc* desc, sl_ui_drop_handler* out) {
    Use u;
    if (!u)
        return SL_ERROR_NOT_INITIALIZED;
    sl_ui_drop_handler_desc scratch;
    desc = desc ? SL_SIZED_READ(sl_ui_drop_handler_desc, desc, &scratch) : nullptr;
    return desc ? u->add_drop_handler(*desc, out) : SL_ERROR_INVALID_ARGUMENT;
}

sl_result sl_ui_remove_drop_handler(sl_ui_drop_handler handler) {
    Use u;
    return u ? u->remove_drop_handler(handler) : SL_ERROR_NOT_INITIALIZED;
}

} // extern "C"
