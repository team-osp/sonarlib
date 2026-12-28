// SPDX-License-Identifier: GPL-3.0-or-later
// The C API of window.h over the library's one WindowSystem. Every function is for the main thread, so a plain
// pointer holds the instance.
#include "runtime/window.hpp"

#include <sonar/base/sized.h>
#include <sonar/dev/window.h>
#include <sonar/base/memory.hpp>

namespace sonar {
namespace {

WindowSystem* g_windows = nullptr;

void rumble(void*, sl_input_device device, uint64_t backend_id, float intensity, int hard_stop) {
    if (g_windows)
        g_windows->rumble(device, backend_id, intensity, hard_stop != 0);
}

} // namespace

WindowSystem* window_system() { return g_windows; }

bool window_interpolates(sl_window window) { return !g_windows || g_windows->interpolates(window); }

bool window_presents_each_frame(sl_window window) {
    return !window_interpolates(window) && !WindowSystem::overlay_visible();
}

void window_shutdown() {
    WindowSystem* windows = g_windows;
    g_windows = nullptr;
    mem_delete(windows);
}

sl_input_backend window_input_backend() { return {.rumble = rumble, .user = nullptr}; }

} // namespace sonar

using namespace sonar;

extern "C" {

// ---- Lifetime -------------------------------------------------------------------------------------------------------

sl_result sl_window_init(const sl_window_init_desc* desc) {
    if (!sl_is_initialized())
        return SL_ERROR_NOT_INITIALIZED;
    if (g_windows)
        return SL_ERROR_ALREADY_INITIALIZED;
    sl_window_init_desc scratch;
    const sl_window_init_desc defaults{};
    desc = desc ? SL_SIZED_READ(sl_window_init_desc, desc, &scratch) : &defaults;
    if (!desc)
        return SL_ERROR_INVALID_ARGUMENT;
    WindowSystem* windows = mem_new<WindowSystem>();
    if (!windows)
        return SL_ERROR_OUT_OF_MEMORY;
    const sl_result result = windows->init(*desc);
    if (result != SL_OK) {
        mem_delete(windows);
        return result;
    }
    g_windows = windows;
    return SL_OK;
}

void sl_window_shutdown(void) { window_shutdown(); }

int sl_window_is_initialized(void) { return g_windows ? 1 : 0; }

// ---- Displays -------------------------------------------------------------------------------------------------------

uint32_t sl_display_list(sl_display* out, uint32_t capacity) {
    return g_windows ? g_windows->display_list(out, capacity) : 0;
}

sl_result sl_display_get_info(sl_display display, sl_display_info* out) {
    return g_windows ? g_windows->display_info(display, out) : SL_ERROR_NOT_INITIALIZED;
}

// ---- Windows --------------------------------------------------------------------------------------------------------

sl_window sl_window_create(const sl_window_desc* desc) {
    if (!g_windows)
        return sl_window{0};
    sl_window_desc scratch;
    const sl_window_desc defaults{};
    desc = desc ? SL_SIZED_READ(sl_window_desc, desc, &scratch) : &defaults;
    return desc ? g_windows->create(*desc) : sl_window{0};
}

void sl_window_destroy(sl_window window) {
    if (g_windows)
        g_windows->destroy(window);
}

sl_result sl_window_set_mode(sl_window window, sl_window_mode mode, sl_display display) {
    return g_windows ? g_windows->set_mode(window, mode, display) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_window_set_size(sl_window window, uint32_t width, uint32_t height) {
    return g_windows ? g_windows->set_size(window, width, height) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_window_set_position(sl_window window, int32_t x, int32_t y) {
    return g_windows ? g_windows->set_position(window, x, y) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_window_set_icon(sl_window window, uint32_t width, uint32_t height, const void* pixels, size_t stride) {
    return g_windows ? g_windows->set_icon(window, width, height, pixels, stride) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_window_get_info(sl_window window, sl_window_info* out) {
    return g_windows ? g_windows->info(window, out) : SL_ERROR_NOT_INITIALIZED;
}

int sl_window_quit_requested(void) { return g_windows && g_windows->quit_requested() ? 1 : 0; }

sl_result sl_window_pump(void) { return g_windows ? g_windows->pump() : SL_ERROR_NOT_INITIALIZED; }

sl_result sl_window_set_input_hook(sl_window_input_fn fn, void* user) {
    if (!g_windows)
        return SL_ERROR_NOT_INITIALIZED;
    g_windows->set_input_hook(fn, user);
    return SL_OK;
}

sl_result sl_window_set_pointer_hook(sl_window_pointer_fn fn, void* user) {
    if (!g_windows)
        return SL_ERROR_NOT_INITIALIZED;
    g_windows->set_pointer_hook(fn, user);
    return SL_OK;
}

sl_result sl_window_set_wheel_hook(sl_window_wheel_fn fn, void* user) {
    if (!g_windows)
        return SL_ERROR_NOT_INITIALIZED;
    g_windows->set_wheel_hook(fn, user);
    return SL_OK;
}

sl_result sl_window_set_relative_mouse(sl_window window, int enabled) {
    return g_windows ? g_windows->set_relative_mouse(window, enabled != 0) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_window_toggle_fullscreen(void) {
    return g_windows ? g_windows->toggle_fullscreen_bound() : SL_ERROR_NOT_INITIALIZED;
}

int sl_window_has_file_dialog(void) { return window_has_file_dialog(); }

sl_result sl_window_open_file_dialog(sl_window window, const sl_file_dialog_desc* desc, sl_file_dialog_fn fn,
                                     void* user) {
    sl_file_dialog_desc scratch;
    desc = desc ? SL_SIZED_READ(sl_file_dialog_desc, desc, &scratch) : nullptr;
    if (!desc)
        return SL_ERROR_INVALID_ARGUMENT;
    return window_open_file_dialog(window, *desc, fn, user);
}

sl_result sl_window_settings_bind(sl_window window) {
    return g_windows ? g_windows->settings_bind(window) : SL_ERROR_NOT_INITIALIZED;
}

// ---- Presentation ---------------------------------------------------------------------------------------------------

sl_result sl_window_set_pacing(sl_window window, sl_window_pacing pacing, sl_rate frame_limit) {
    return g_windows ? g_windows->set_pacing(window, pacing, frame_limit) : SL_ERROR_NOT_INITIALIZED;
}

uint64_t sl_window_frame_begin(sl_window window) { return g_windows ? g_windows->frame_begin(window) : 0; }

float sl_window_alpha(sl_window window, uint64_t present_ns) {
    return g_windows ? g_windows->alpha(window, present_ns) : 1.0f;
}

sl_result sl_window_present(sl_window window, float alpha) {
    return g_windows ? g_windows->present(window, alpha) : SL_ERROR_NOT_INITIALIZED;
}

sl_result sl_window_read_pixels(sl_window window, void* out, size_t capacity, uint32_t row_bytes) {
    return g_windows ? g_windows->read_pixels(window, out, capacity, row_bytes) : SL_ERROR_NOT_INITIALIZED;
}

uint32_t sl_window_frame_records(sl_window window, sl_window_frame_record* out, uint32_t capacity) {
    return g_windows ? g_windows->frame_records(window, out, capacity) : 0;
}

} // extern "C"
