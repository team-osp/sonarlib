// SPDX-License-Identifier: GPL-3.0-or-later
// The platform backend of a build without SDL3 (SONAR_WITH_SDL3=OFF): no windows, displays or devices. init and
// audio_open fail, so the window system and the device sink never start and nothing else here is reached. It
// decodes no images.
#include "platform/platform.hpp"

namespace sonar::platform {

sl_result init(const char*) { return SL_ERROR_UNSUPPORTED; }
void shutdown() {}
void set_app_metadata(const char*, const char*, const char*) {}

uint32_t displays(uint32_t*, uint32_t) { return 0; }
uint32_t primary_display() { return 0; }
bool display_info(uint32_t, DisplayInfo*) { return false; }

uint32_t create_window(const WindowDesc&) { return 0; }
void destroy_window(uint32_t) {}
sl_result set_window_mode(uint32_t, WindowMode, uint32_t) { return SL_ERROR_UNSUPPORTED; }
sl_result set_window_size(uint32_t, uint32_t, uint32_t) { return SL_ERROR_UNSUPPORTED; }
sl_result set_window_position(uint32_t, int32_t, int32_t) { return SL_ERROR_UNSUPPORTED; }
sl_result set_window_icon(uint32_t, uint32_t, uint32_t, const void*, size_t) { return SL_ERROR_UNSUPPORTED; }
bool window_state(uint32_t, WindowState*) { return false; }
void* native_window(uint32_t) { return nullptr; }

uint32_t poll(Event*, uint32_t) { return 0; }
uint32_t device_snapshot(uint64_t, uint64_t, sl_input_event*, uint32_t) { return 0; }
void rumble(uint64_t, float, bool) {}
uint32_t add_gamepad_mappings(const char*, size_t) { return 0; }
void text_input(uint32_t, bool) {}
void show_pointer(bool) {}
void set_relative_mouse(uint32_t, bool) {}
bool set_clipboard_text(const char*) { return false; }
bool clipboard_text(char*, size_t) { return false; }
bool file_dialog_available() { return false; }
sl_result show_file_dialog(const FileDialogDesc&, FileDialogFn, void*) { return SL_ERROR_UNSUPPORTED; }
bool poll_dropped_file(uint32_t*, char*, size_t) { return false; }

uint32_t surface_swap_modes(uint32_t) { return 0; }
bool surface_set_swap(uint32_t, uint32_t) { return false; }
bool surface_present(uint32_t) { return false; }
bool surface_release(uint32_t) { return false; }

sl_result audio_open(const char*, const char*, uint32_t, uint32_t, AudioDevice*) { return SL_ERROR_UNSUPPORTED; }
sl_result audio_device_name(uint32_t, char*, size_t, size_t*) { return SL_ERROR_UNSUPPORTED; }
void audio_close() {}
bool audio_put(const float*, uint32_t) { return false; }
uint64_t audio_queued() { return 0; }
void audio_set_gain(float) {}
float audio_gain() { return 0.0f; }

bool decode_png(const void*, size_t, uint32_t*, uint32_t*, Vector<uint8_t>*) { return false; }

uint32_t aux_ram_alloc(uint32_t, uint32_t, uint32_t* out_size) {
    if (out_size)
        *out_size = 0;
    return 0;
}
void aux_ram_free(uint32_t) {}
void aux_ram_read(uint32_t, uint32_t, void*, uint32_t) {}
void aux_ram_write(uint32_t, uint32_t, const void*, uint32_t) {}
void aux_ram_zero(uint32_t, uint32_t, uint32_t) {}

} // namespace sonar::platform
