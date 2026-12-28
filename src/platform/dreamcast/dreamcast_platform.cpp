// SPDX-License-Identifier: GPL-3.0-or-later
// Dreamcast (KallistiOS) platform backend (platform/platform.hpp):
//   - Display: 640x480 @ 60 Hz (VGA / NTSC) or 50 Hz (PAL).
//   - Input: 4 Maple controllers (hot-plug, buttons, analog stick, L/R triggers, Puru Puru Jump Pack rumble) plus
//     Maple keyboard (for RmlUi online login / server menus).
//   - Audio: AICA ARM7 hardware stereo PCM stream via KOS snd_stream, with a lock-free float32->int16 ring buffer.
#include "platform/platform.hpp"

#include <sonar/log.h>
#include <sonar/time.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
#include <arch/irq.h>
#include <dc/maple.h>
#include <dc/maple/controller.h>
#include <dc/maple/keyboard.h>
#include <dc/maple/purupuru.h>
#include <dc/sound/sound.h>
#include <dc/sound/stream.h>
#include <dc/spu.h>
#include <dc/video.h>
#include <kos.h>
#endif

namespace sonar::platform {
namespace {

constexpr uint32_t dc_display_id = 1;
constexpr uint32_t dc_window_id = 1;
constexpr uint32_t dc_max_pads = 4;

struct PadState {
    bool connected = false;
    uint32_t buttons = 0;
    int32_t axes[6] = {};
};

bool g_initialized = false;
bool g_window_open = false;
PadState g_pads[dc_max_pads] = {};
char g_clipboard[256] = {};

#if defined(_arch_dreamcast) || defined(__DREAMCAST__)

// Stereo int16 ring buffer feeding KOS snd_stream callback.
// Use an 8 KiB stereo AICA hardware buffer (2048 frames = 64 ms total, 32 ms per half-buffer) backed by a 128 ms
// ring buffer serviced by a dedicated lightweight KOS thread so AICA never loops stale PCM during disc I/O.
constexpr uint32_t audio_ring_frames = 4096;
constexpr uint32_t audio_stream_frames = 2048;
constexpr uint32_t audio_chunk_frames = 1024;
int16_t g_audio_ring[audio_ring_frames * 2] = {};
int16_t g_audio_out[audio_chunk_frames * 2] = {};
std::atomic<uint32_t> g_audio_read{0};
std::atomic<uint32_t> g_audio_write{0};
uint32_t g_aux_ram_pool_base = 0;
uint32_t g_aux_ram_allocated = 0;
struct AuxRamTrack {
    uint32_t base = 0;
    uint32_t size = 0;
};
AuxRamTrack g_aux_ram_tracks[4] = {};
std::atomic<float> g_audio_gain{1.0f};
std::atomic<bool> g_audio_stop{false};
std::mutex g_audio_poll_mutex;
kthread_t* g_audio_thread = nullptr;
bool g_audio_nonzero_logged = false;
snd_stream_hnd_t g_stream = SND_STREAM_INVALID;
uint32_t g_audio_rate = 44100;
uint32_t g_audio_channels = 2;

void* dc_audio_pump(void*) {
    while (!g_audio_stop.load(std::memory_order_acquire)) {
        {
            std::lock_guard lock(g_audio_poll_mutex);
            if (g_stream != SND_STREAM_INVALID)
                snd_stream_poll(g_stream);
        }
        thd_sleep(16);
    }
    return nullptr;
}

void* dc_audio_callback(snd_stream_hnd_t, int req, int* actual) {
    const uint32_t want_frames =
        std::min<uint32_t>(static_cast<uint32_t>(req) / (2u * g_audio_channels), audio_chunk_frames);
    uint32_t r = g_audio_read.load(std::memory_order_acquire);
    const uint32_t w = g_audio_write.load(std::memory_order_acquire);
    const uint32_t avail = w - r;
    const uint32_t copy_frames = std::min(want_frames, avail);
    const uint32_t ch = g_audio_channels;
    uint32_t out_samples = 0;
    for (uint32_t f = 0; f < copy_frames; ++f) {
        const uint32_t idx = (r % audio_ring_frames) * 2u;
        for (uint32_t c = 0; c < ch; ++c)
            g_audio_out[out_samples++] = g_audio_ring[idx + c];
        ++r;
    }
    if (copy_frames < want_frames) {
        const uint32_t zero_samples = (want_frames - copy_frames) * ch;
        std::memset(g_audio_out + out_samples, 0, zero_samples * sizeof(int16_t));
        out_samples += zero_samples;
    }
    g_audio_read.store(r, std::memory_order_release);
    *actual = static_cast<int>(out_samples * sizeof(int16_t));
    return g_audio_out;
}

// Maps Dreamcast Maple controller buttons to sonarlib's canonical gamepad buttons.
// core/input's GameCube profile binds SOUTH->A, WEST->B, EAST->X, NORTH->Y, and RIGHT_SHOULDER->Z, so Dreamcast's
// physical B (cancel) maps to WEST and X maps to EAST to match button labels directly (A=A, B=B, X=X, Y=Y).
uint32_t map_dc_buttons(uint32_t dc) {
    uint32_t bits = 0;
    if (dc & CONT_A)
        bits |= 1u << SL_INPUT_GAMEPAD_SOUTH;
    if (dc & CONT_B)
        bits |= 1u << SL_INPUT_GAMEPAD_WEST;
    if (dc & CONT_X)
        bits |= 1u << SL_INPUT_GAMEPAD_EAST;
    if (dc & CONT_Y)
        bits |= 1u << SL_INPUT_GAMEPAD_NORTH;
    if (dc & CONT_C)
        bits |= 1u << SL_INPUT_GAMEPAD_LEFT_SHOULDER;
    if (dc & CONT_Z)
        bits |= 1u << SL_INPUT_GAMEPAD_RIGHT_SHOULDER;
    if (dc & CONT_START)
        bits |= 1u << SL_INPUT_GAMEPAD_START;
    if (dc & CONT_DPAD_UP)
        bits |= 1u << SL_INPUT_GAMEPAD_DPAD_UP;
    if (dc & CONT_DPAD_DOWN)
        bits |= 1u << SL_INPUT_GAMEPAD_DPAD_DOWN;
    if (dc & CONT_DPAD_LEFT)
        bits |= 1u << SL_INPUT_GAMEPAD_DPAD_LEFT;
    if (dc & CONT_DPAD_RIGHT)
        bits |= 1u << SL_INPUT_GAMEPAD_DPAD_RIGHT;
    return bits;
}

#endif // _arch_dreamcast

} // namespace

sl_result init(const char*) {
    if (g_initialized)
        return SL_OK;
    for (PadState& p : g_pads)
        p = PadState{};
    g_initialized = true;
    return SL_OK;
}

void shutdown() {
    g_window_open = false;
    g_initialized = false;
}

void set_app_metadata(const char*, const char*, const char*) {}

uint32_t displays(uint32_t* out, uint32_t cap) {
    if (!g_initialized)
        return 0;
    if (out && cap > 0)
        out[0] = dc_display_id;
    return 1;
}

uint32_t primary_display() { return g_initialized ? dc_display_id : 0; }

bool display_info(uint32_t display, DisplayInfo* out) {
    if (!g_initialized || display != dc_display_id || !out)
        return false;
    *out = DisplayInfo{};
    std::snprintf(out->name, sizeof out->name, "Dreamcast Video");
    out->width = 640;
    out->height = 480;
    out->pixel_width = 640;
    out->pixel_height = 480;
    out->refresh = {60, 1};
    out->content_scale = 1.0f;
    out->vrr = 0;
    return true;
}

uint32_t create_window(const WindowDesc&) {
    if (!g_initialized || g_window_open)
        return 0;
    g_window_open = true;
    return dc_window_id;
}

void destroy_window(uint32_t window) {
    if (window == dc_window_id)
        g_window_open = false;
}

sl_result set_window_mode(uint32_t, WindowMode, uint32_t) { return SL_OK; }
sl_result set_window_size(uint32_t, uint32_t, uint32_t) { return SL_ERROR_UNSUPPORTED; }
sl_result set_window_position(uint32_t, int32_t, int32_t) { return SL_ERROR_UNSUPPORTED; }
sl_result set_window_icon(uint32_t, uint32_t, uint32_t, const void*, size_t) { return SL_ERROR_UNSUPPORTED; }

bool window_state(uint32_t window, WindowState* out) {
    if (!g_window_open || window != dc_window_id || !out)
        return false;
    *out = WindowState{};
    out->width = 640;
    out->height = 480;
    out->pixel_width = 640;
    out->pixel_height = 480;
    out->pixel_density = 1.0f;
    out->mode = WindowMode::exclusive;
    out->display = dc_display_id;
    out->focused = true;
    return true;
}

void* native_window(uint32_t) { return nullptr; }

uint32_t poll(Event* out, uint32_t cap) {
    if (!g_initialized || !out || !cap)
        return 0;
    uint32_t n = 0;
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    const uint64_t now = sl_time_now_ns();

    for (uint32_t i = 0; i < dc_max_pads && n < cap; ++i) {
        maple_device_t* dev = maple_enum_type(static_cast<int>(i), MAPLE_FUNC_CONTROLLER);
        PadState& ps = g_pads[i];
        const uint64_t dev_id = uint64_t{i} + 1u;

        if (!dev) {
            if (ps.connected) {
                ps = PadState{};
                Event e{};
                e.kind = EventKind::device_removed;
                e.device = dev_id;
                out[n++] = e;
            }
            continue;
        }
        if (!ps.connected) {
            ps.connected = true;
            Event e{};
            e.kind = EventKind::device_added;
            e.device = dev_id;
            e.device_kind = SL_INPUT_DEVICE_GAMEPAD;
            e.caps = SL_INPUT_DEVICE_CAN_RUMBLE;
            e.persistent_id = dev_id;
            e.pad.family = PadFamily::xbox; // Dreamcast A/B/X/Y matches south=A, east=B, north=Y
            e.pad.face[0] = 'A';
            e.pad.face[1] = 'B';
            e.pad.face[2] = 'Y';
            std::snprintf(e.name, sizeof e.name, "Dreamcast Controller %u", static_cast<unsigned>(i + 1u));
            std::snprintf(e.product, sizeof e.product, "dreamcast-maple-pad");
            out[n++] = e;
            if (n >= cap)
                break;
        }

        const auto* st = static_cast<const cont_state_t*>(maple_dev_status(dev));
        if (!st)
            continue;

        const uint32_t cur_buttons = map_dc_buttons(st->buttons);
        const uint32_t diff = cur_buttons ^ ps.buttons;
        for (uint32_t b = 0; b < 16 && n < cap; ++b) {
            if (!(diff & (1u << b)))
                continue;
            Event e{};
            e.kind = EventKind::input;
            e.device = dev_id;
            e.input.type = static_cast<uint16_t>(SL_INPUT_EVENT_GAMEPAD_BUTTON);
            e.input.code = static_cast<uint16_t>(b);
            e.input.value = (cur_buttons & (1u << b)) ? 1 : 0;
            e.input.time_ns = now;
            out[n++] = e;
        }
        ps.buttons = cur_buttons;

        const int32_t cur_axes[6] = {
            std::clamp<int32_t>(static_cast<int32_t>(st->joyx) * 256, -32768, 32767),
            std::clamp<int32_t>(static_cast<int32_t>(st->joyy) * 256, -32768, 32767),
            0,
            0,
            std::clamp<int32_t>(static_cast<int32_t>(st->ltrig) * 128, 0, 32767),
            std::clamp<int32_t>(static_cast<int32_t>(st->rtrig) * 128, 0, 32767),
        };
        for (uint32_t a = 0; a < 6 && n < cap; ++a) {
            if (cur_axes[a] == ps.axes[a])
                continue;
            ps.axes[a] = cur_axes[a];
            Event e{};
            e.kind = EventKind::input;
            e.device = dev_id;
            e.input.type = static_cast<uint16_t>(SL_INPUT_EVENT_GAMEPAD_AXIS);
            e.input.code = static_cast<uint16_t>(a);
            e.input.value = cur_axes[a];
            e.input.time_ns = now;
            out[n++] = e;
        }
    }

    // Optional Maple keyboard text input for RmlUi online login / server menus.
    if (n < cap) {
        if (maple_device_t* kbd = maple_enum_type(0, MAPLE_FUNC_KEYBOARD)) {
            const int ch = kbd_queue_pop(kbd, 1);
            if (ch >= 0x20 && ch < 0x7F) {
                Event e{};
                e.kind = EventKind::text;
                e.window = dc_window_id;
                e.text[0] = static_cast<char>(ch);
                e.text[1] = '\0';
                out[n++] = e;
            }
        }
    }
#endif
    return n;
}

uint32_t device_snapshot(uint64_t device, uint64_t time_ns, sl_input_event* out, uint32_t cap) {
    if (!device || device > dc_max_pads || !out || !cap)
        return 0;
    const PadState& ps = g_pads[device - 1];
    if (!ps.connected)
        return 0;
    uint32_t n = 0;
    for (uint32_t b = 0; b < 16 && n < cap; ++b) {
        if (ps.buttons & (1u << b)) {
            sl_input_event e{};
            e.type = static_cast<uint16_t>(SL_INPUT_EVENT_GAMEPAD_BUTTON);
            e.code = static_cast<uint16_t>(b);
            e.value = 1;
            e.time_ns = time_ns;
            out[n++] = e;
        }
    }
    return n;
}

void rumble(uint64_t device, float intensity, bool) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    if (!device || device > dc_max_pads)
        return;
    maple_device_t* jump = maple_enum_type(static_cast<int>(device - 1), MAPLE_FUNC_PURUPURU);
    if (!jump)
        return;
    purupuru_effect_t eff{};
    eff.duration = intensity > 0.01f ? 0x10 : 0x00;
    eff.effect2 = static_cast<uint8_t>(std::clamp(intensity, 0.0f, 1.0f) * 7.0f);
    eff.effect1 = eff.effect2 ? PURUPURU_EFFECT1_INTENSITY(eff.effect2) : 0;
    eff.special = PURUPURU_SPECIAL_MOTOR1;
    purupuru_rumble(jump, &eff);
#else
    (void)device;
    (void)intensity;
#endif
}

uint32_t add_gamepad_mappings(const char*, size_t) { return 0; }
void text_input(uint32_t, bool) {}
void show_pointer(bool) {}
void set_relative_mouse(uint32_t, bool) {}

bool set_clipboard_text(const char* text) {
    if (!text)
        return false;
    std::snprintf(g_clipboard, sizeof g_clipboard, "%s", text);
    return true;
}

bool clipboard_text(char* out, size_t cap) {
    if (!out || !cap || !g_clipboard[0])
        return false;
    std::snprintf(out, cap, "%s", g_clipboard);
    return true;
}

bool file_dialog_available() { return false; }
sl_result show_file_dialog(const FileDialogDesc&, FileDialogFn, void*) { return SL_ERROR_UNSUPPORTED; }
bool poll_dropped_file(uint32_t*, char*, size_t) { return false; }

uint32_t surface_swap_modes(uint32_t) { return swap_fifo | swap_immediate; }
bool surface_set_swap(uint32_t, uint32_t) { return true; }
bool surface_present(uint32_t) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    vid_waitvbl();
#endif
    return true;
}
bool surface_release(uint32_t) { return true; }

sl_result audio_open(const char*, const char*, uint32_t channels, uint32_t rate, AudioDevice* out) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    if (!out)
        return SL_ERROR_INVALID_ARGUMENT;
    if (g_stream != SND_STREAM_INVALID)
        audio_close();
    if (snd_stream_init() != 0)
        return SL_ERROR_IO;
    g_audio_channels = channels >= 2 ? 2u : 1u;
    g_audio_rate = rate ? rate : 44100u;
    g_audio_read.store(0, std::memory_order_relaxed);
    g_audio_write.store(0, std::memory_order_relaxed);
    g_audio_gain.store(1.0f, std::memory_order_relaxed);
    g_audio_stop.store(false, std::memory_order_relaxed);
    g_audio_nonzero_logged = false;
    g_stream = snd_stream_alloc(dc_audio_callback, static_cast<int>(audio_stream_frames * 2u * g_audio_channels));
    if (g_stream == SND_STREAM_INVALID)
        return SL_ERROR_IO;
    snd_stream_start(g_stream, static_cast<int>(g_audio_rate), g_audio_channels == 2 ? 1 : 0);
    snd_stream_volume(g_stream, 255);
    kthread_attr_t attr = {};
    attr.create_detached = 0;
    attr.stack_size = 8192;
    attr.prio = PRIO_DEFAULT - 1;
    attr.label = "sl-dc-audio";
    g_audio_thread = thd_create_ex(&attr, dc_audio_pump, nullptr);
    out->rate = g_audio_rate;
    out->buffer_frames = audio_chunk_frames;
    return SL_OK;
#else
    (void)channels;
    (void)rate;
    (void)out;
    return SL_ERROR_UNSUPPORTED;
#endif
}

sl_result audio_device_name(uint32_t index, char* buffer, size_t capacity, size_t* length) {
    if (index != 0)
        return SL_ERROR_NOT_FOUND;
    constexpr const char name[] = "Dreamcast AICA";
    if (length)
        *length = sizeof(name) - 1;
    if (buffer && capacity)
        std::snprintf(buffer, capacity, "%s", name);
    return SL_OK;
}

void audio_close() {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    if (g_audio_thread) {
        g_audio_stop.store(true, std::memory_order_release);
        thd_join(g_audio_thread, nullptr);
        g_audio_thread = nullptr;
    }
    std::lock_guard lock(g_audio_poll_mutex);
    if (g_stream != SND_STREAM_INVALID) {
        snd_stream_stop(g_stream);
        snd_stream_destroy(g_stream);
        g_stream = SND_STREAM_INVALID;
    }
#endif
}

bool audio_put(const float* samples, uint32_t frames) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    if (g_stream == SND_STREAM_INVALID || !samples)
        return false;
    uint32_t w = g_audio_write.load(std::memory_order_relaxed);
    const uint32_t r = g_audio_read.load(std::memory_order_acquire);
    const uint32_t free_frames = audio_ring_frames - (w - r);
    const uint32_t n = std::min(frames, free_frames);
    const float scale = g_audio_gain.load(std::memory_order_relaxed) * 32767.0f;
    constexpr uint32_t ring_mask = audio_ring_frames - 1u;
    bool nonzero = g_audio_nonzero_logged;
    if (g_audio_channels == 2u) {
        const float* sp = samples;
        uint32_t rem = n;
        while (rem > 0u) {
            const uint32_t pos = w & ring_mask;
            const uint32_t run = std::min(rem, audio_ring_frames - pos);
            int16_t* dst = g_audio_ring + pos * 2u;
            if (nonzero) {
                for (uint32_t f = 0; f < run; ++f) {
                    const float fl = sp[0] * scale;
                    const float fr = sp[1] * scale;
                    sp += 2;
                    dst[0] = fl >= 32767.0f ? INT16_MAX : (fl <= -32768.0f ? INT16_MIN : static_cast<int16_t>(fl));
                    dst[1] = fr >= 32767.0f ? INT16_MAX : (fr <= -32768.0f ? INT16_MIN : static_cast<int16_t>(fr));
                    dst += 2;
                }
            } else {
                int16_t acc = 0;
                for (uint32_t f = 0; f < run; ++f) {
                    const float fl = sp[0] * scale;
                    const float fr = sp[1] * scale;
                    sp += 2;
                    const int16_t pl =
                        fl >= 32767.0f ? INT16_MAX : (fl <= -32768.0f ? INT16_MIN : static_cast<int16_t>(fl));
                    const int16_t pr =
                        fr >= 32767.0f ? INT16_MAX : (fr <= -32768.0f ? INT16_MIN : static_cast<int16_t>(fr));
                    dst[0] = pl;
                    dst[1] = pr;
                    acc |= pl | pr;
                    dst += 2;
                }
                if (acc != 0)
                    nonzero = true;
            }
            w += run;
            rem -= run;
        }
    } else {
        for (uint32_t f = 0; f < n; ++f) {
            const uint32_t idx = (w & ring_mask) * 2u;
            const float fm = samples[f] * scale;
            const int16_t pm = fm >= 32767.0f ? INT16_MAX : (fm <= -32768.0f ? INT16_MIN : static_cast<int16_t>(fm));
            g_audio_ring[idx] = pm;
            if (pm != 0)
                nonzero = true;
            ++w;
        }
    }
    if (nonzero && !g_audio_nonzero_logged) {
        g_audio_nonzero_logged = true;
        SL_INFO("dreamcast", "AICA audio active (%u Hz, %u ch, first audible PCM frame)",
                static_cast<unsigned>(g_audio_rate), static_cast<unsigned>(g_audio_channels));
    }
    g_audio_write.store(w, std::memory_order_release);
    if (!g_audio_thread) {
        std::lock_guard lock(g_audio_poll_mutex);
        if (g_stream != SND_STREAM_INVALID)
            snd_stream_poll(g_stream);
    }
    return true;
#else
    (void)samples;
    (void)frames;
    return false;
#endif
}

uint64_t audio_queued() {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    const uint32_t w = g_audio_write.load(std::memory_order_acquire);
    const uint32_t r = g_audio_read.load(std::memory_order_acquire);
    return w - r;
#else
    return 0;
#endif
}

void audio_set_gain(float gain) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    g_audio_gain.store(std::clamp(gain, 0.0f, 2.0f), std::memory_order_relaxed);
#else
    (void)gain;
#endif
}

float audio_gain() {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    return g_audio_gain.load(std::memory_order_relaxed);
#else
    return 0.0f;
#endif
}

bool decode_png(const void*, size_t, uint32_t*, uint32_t*, Vector<uint8_t>*) { return false; }

uint32_t aux_ram_alloc(uint32_t max_bytes, uint32_t reserve_bytes, uint32_t* out_size) {
    if (out_size)
        *out_size = 0;
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    // KOS snd_mem_available() scans all pool blocks without filtering in_use blocks, so after a large allocation it
    // continues reporting that allocated block's size. Track our active aux allocations against the initial free pool
    // so subsequent callers (e.g. tiered ARAM after NewSyX) never trigger spurious snd_mem_malloc failures.
    const uint32_t reported = snd_mem_available();
    if (g_aux_ram_allocated == 0 && reported > g_aux_ram_pool_base)
        g_aux_ram_pool_base = reported;
    const uint32_t tracked_avail =
        g_aux_ram_pool_base > g_aux_ram_allocated ? (g_aux_ram_pool_base - g_aux_ram_allocated) : 0u;
    const uint32_t avail = std::min(reported, tracked_avail);
    uint32_t want = avail > reserve_bytes ? ((avail - reserve_bytes) & ~4095u) : 0u;
    if (want > max_bytes)
        want = max_bytes & ~4095u;
    if (want < 65536u)
        return 0;
    const uint32_t base = snd_mem_malloc(want);
    if (base == 0)
        return 0;
    spu_memset(base, 0u, want);
    g_aux_ram_allocated += want;
    for (auto& t : g_aux_ram_tracks) {
        if (t.base == 0) {
            t.base = base;
            t.size = want;
            break;
        }
    }
    if (out_size)
        *out_size = want;
    return base;
#else
    (void)max_bytes;
    (void)reserve_bytes;
    return 0;
#endif
}

void aux_ram_free(uint32_t region) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    if (region != 0) {
        snd_mem_free(region);
        for (auto& t : g_aux_ram_tracks) {
            if (t.base == region) {
                g_aux_ram_allocated = g_aux_ram_allocated > t.size ? (g_aux_ram_allocated - t.size) : 0u;
                t.base = 0;
                t.size = 0;
                break;
            }
        }
    }
#else
    (void)region;
#endif
}

void aux_ram_read(uint32_t region, uint32_t offset, void* dst, uint32_t size) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    if (region == 0 || !dst || size == 0)
        return;
    auto* out = static_cast<uint8_t*>(dst);
    while (size > 0) {
        const uint32_t aligned_off = offset & ~3u;
        const uint32_t lead = offset & 3u;
        if (lead == 0 && size >= 4u && (reinterpret_cast<uintptr_t>(out) & 3u) == 0) {
            const uint32_t bulk = size & ~3u;
            spu_memread(out, region + aligned_off, bulk);
            out += bulk;
            offset += bulk;
            size -= bulk;
        } else {
            uint32_t tmp[16];
            const uint32_t max_chunk = static_cast<uint32_t>(sizeof tmp) - lead;
            const uint32_t take = size < max_chunk ? size : max_chunk;
            const uint32_t read_len = (lead + take + 3u) & ~3u;
            spu_memread(tmp, region + aligned_off, read_len);
            std::memcpy(out, reinterpret_cast<const uint8_t*>(tmp) + lead, take);
            out += take;
            offset += take;
            size -= take;
        }
    }
#else
    (void)region;
    (void)offset;
    (void)dst;
    (void)size;
#endif
}

void aux_ram_write(uint32_t region, uint32_t offset, const void* src, uint32_t size) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    if (region == 0 || !src || size == 0)
        return;
    const auto* in = static_cast<const uint8_t*>(src);
    while (size > 0) {
        const uint32_t aligned_off = offset & ~3u;
        const uint32_t lead = offset & 3u;
        if (lead == 0 && size >= 4u && (reinterpret_cast<uintptr_t>(in) & 3u) == 0) {
            const uint32_t bulk = size & ~3u;
            spu_memload(region + aligned_off, const_cast<uint8_t*>(in), bulk);
            in += bulk;
            offset += bulk;
            size -= bulk;
        } else {
            uint32_t tmp[16];
            const uint32_t max_chunk = static_cast<uint32_t>(sizeof tmp) - lead;
            const uint32_t take = size < max_chunk ? size : max_chunk;
            const uint32_t rw_len = (lead + take + 3u) & ~3u;
            if (lead != 0 || ((lead + take) & 3u) != 0)
                spu_memread(tmp, region + aligned_off, rw_len);
            std::memcpy(reinterpret_cast<uint8_t*>(tmp) + lead, in, take);
            spu_memload(region + aligned_off, tmp, rw_len);
            in += take;
            offset += take;
            size -= take;
        }
    }
#else
    (void)region;
    (void)offset;
    (void)src;
    (void)size;
#endif
}

void aux_ram_zero(uint32_t region, uint32_t offset, uint32_t size) {
#if defined(_arch_dreamcast) || defined(__DREAMCAST__)
    if (region == 0 || size == 0)
        return;
    static constexpr uint32_t zeros[16] = {};
    while (size > 0) {
        if ((offset & 3u) == 0 && size >= 4u) {
            const uint32_t bulk = size & ~3u;
            spu_memset(region + offset, 0u, bulk);
            offset += bulk;
            size -= bulk;
        } else {
            const uint32_t take = size < 64u ? size : 64u;
            aux_ram_write(region, offset, zeros, take);
            offset += take;
            size -= take;
        }
    }
#else
    (void)region;
    (void)offset;
    (void)size;
#endif
}

} // namespace sonar::platform
