// SPDX-License-Identifier: GPL-3.0-or-later
// The platform backend: windows, displays, the platform's event queue, gamepads and the audio device, behind neutral
// types so that nothing above it names SDL. The runtime's window system (src/core/runtime/window.cpp) turns its events
// into window state and input.h calls, and the audio module (src/core/audio) plays through its audio device, so the
// backend never links core.
//
// Two builds: SDL3 (sdl3/sdl3_platform.cpp), and none (null_platform.cpp), where init fails with
// SL_ERROR_UNSUPPORTED and the rest of the library runs headless.
//
// Times are on the host clock (sl_time_now_ns). Ids: a window is SDL's window id and a display SDL's display id,
// both nonzero; a device is its backend id as input.h's sl_input_device_desc carries it.
//
// Threads: the main thread only, between init and shutdown, except where Audio and Images say otherwise. Never
// throws; nothing allocates per event.
#pragma once

#include <sonar/rate.h>
#include <sonar/result.h>
#include <sonar/base/vector.hpp>
#include <sonar/input.h>

#include <cstddef>
#include <cstdint>

namespace sonar::platform {

// ---- Lifetime -----------------------------------------------------------------------------------------------------

// Starts video and, when it can, gamepads. video_driver forces a driver by name; null leaves the choice to the
// environment. SL_ERROR_UNSUPPORTED when no video driver starts or the build has no platform.
sl_result init(const char* video_driver);
// Closes every gamepad and window still open and stops the platform.
void shutdown();
// Names the program to the desktop and its services, best before init: name for audio streams and the like,
// version, and id, the desktop's reverse-domain ID (Wayland's app ID, the X11 window class); null leaves one unset.
// A refusal is logged.
void set_app_metadata(const char* name, const char* version, const char* id);

// ---- Displays -----------------------------------------------------------------------------------------------------

struct DisplayInfo {
    char name[64];
    int32_t x, y;
    uint32_t width, height;
    uint32_t pixel_width, pixel_height;
    sl_rate refresh; // {0, 0}: unknown
    float content_scale;
    uint8_t vrr; // sl_display_vrr
};

// Writes up to cap displays, the primary first, and returns how many are connected. Allocates inside SDL: not for
// every frame.
uint32_t displays(uint32_t* out, uint32_t cap);
uint32_t primary_display();
bool display_info(uint32_t display, DisplayInfo* out);

// ---- Windows ------------------------------------------------------------------------------------------------------

enum class WindowMode : uint8_t { windowed, borderless, exclusive };

struct WindowDesc {
    const char* title;
    uint32_t width, height;         // screen coordinates
    uint32_t min_width, min_height; // the smallest size the player or set_window_size may give it; 0: none
    WindowMode mode;
    uint32_t display; // nonzero
    bool high_dpi;
    bool resizable;
    bool positioned; // the top-left corner at x, y in desktop coordinates, not centered on display
    int32_t x, y;
    bool maximized; // opens maximized where the desktop allows it
    bool opengl;    // create with OpenGL capability (required for the backup GL backend, never for Vulkan)
};

struct WindowState {
    uint32_t width, height;
    uint32_t pixel_width, pixel_height;
    float pixel_density;
    WindowMode mode;
    uint32_t display; // 0 when the platform cannot tell
    bool focused;
    bool minimized;
    int32_t x, y; // the top-left corner in desktop coordinates; 0, 0 where the platform does not tell
    bool maximized;
    bool placed; // x, y are the platform's report: false where it does not tell, as on Wayland
};

// Opens and shows a window; 0 on failure, logged.
uint32_t create_window(const WindowDesc& desc);
void destroy_window(uint32_t window);
// Fullscreen on another display moves the window there first. SL_ERROR_UNSUPPORTED when the platform refuses,
// logged here with its reason, so callers do not log it again.
sl_result set_window_mode(uint32_t window, WindowMode mode, uint32_t display);
// Asks for a size in screen coordinates. A request: the platform may apply it later, change it or, for a fullscreen
// or maximized window, ignore it, and window_state shows what the window has. SL_ERROR_UNSUPPORTED when the
// platform refuses, logged here with its reason.
sl_result set_window_size(uint32_t window, uint32_t width, uint32_t height);
// Asks for the top-left corner at x, y in desktop coordinates. A request, as set_window_size is. SL_ERROR_UNSUPPORTED
// when the platform refuses, logged here with its reason.
sl_result set_window_position(uint32_t window, int32_t x, int32_t y);
// Gives the window an icon of width x height RGBA8 pixels, rows stride bytes apart, top row first, straight alpha;
// the platform copies them. SL_ERROR_UNSUPPORTED when the platform refuses, logged here with its reason.
sl_result set_window_icon(uint32_t window, uint32_t width, uint32_t height, const void* pixels, size_t stride);
bool window_state(uint32_t window, WindowState* out);
// The window's native handle for the GPU layer (src/gpu), opaque above the platform; null for no such window.
void* native_window(uint32_t window);

// ---- Events -------------------------------------------------------------------------------------------------------

enum class EventKind : uint8_t {
    device_added,     // device, device_kind, caps, persistent_id, pad, name, product
    device_removed,   // device
    input,            // device, input
    window_close,     // window: the player asked to close it
    window_display,   // window: it moved to another display, or its display's scale changed
    displays_changed, // a display was added, removed, or changed its mode
    quit,             // the application was asked to quit
    // For the overlay alone: input.h takes none of these.
    pointer,      // window, x and y: the mouse moved, to a position in the window's screen coordinates
    wheel,        // window, x and y: steps, positive right and up as SDL gives them
    text,         // window, text: UTF-8 the player typed
    window_focus, // window, focused: it gained or lost the keyboard focus
    // A joystick with no gamepad mapping: listed so the player can map it (add_gamepad_mappings), driving nothing
    // until then. A mapping made for it brings a device_added for the same device, which ends the joystick.
    joystick_added,   // device, name, product, joystick
    joystick_removed, // device
    joystick_input    // device, raw: one of its buttons, axes or hats
};

// A gamepad's buttons as the overlay's hints name them: its family, and the letters on its south, east and north
// buttons, '\0' for a shape or none.
enum class PadFamily : uint8_t { generic, xbox, playstation, nintendo };
struct PadGlyphs {
    PadFamily family = PadFamily::generic;
    char face[3] = {};
};

// The glyphs of a pad of SDL's gamepad type with SDL's labels on its south, east and north buttons, as their SDL
// values: PlayStation's by type or by its shapes, Nintendo's by type, Xbox's by type or by the letters A, B and Y
// where SDL puts them, and the rest generic. The SDL backend's.
PadGlyphs pad_glyphs(int sdl_type, int south, int east, int north);

// What an unmapped joystick has.
struct JoystickInfo {
    uint8_t buttons, axes, hats;
};

// One raw input of an unmapped joystick: a button (value 1 held, 0 not), an axis (-32768 to 32767) or a hat
// (value: SDL_HAT_* bits, 1 up, 2 right, 4 down, 8 left).
enum class RawKind : uint8_t { button, axis, hat };
struct RawInput {
    RawKind kind;
    uint8_t index;
    int32_t value;
};

struct Event {
    EventKind kind;
    uint32_t window;
    uint64_t device;
    sl_input_device_kind device_kind;
    uint32_t caps;
    uint64_t persistent_id;
    PadGlyphs pad;                            // device_added, for a gamepad
    sl_input_controller_type controller_type; // device_added, for a gamepad
    sl_input_event input;                     // time_ns on the host clock
    float x, y;                               // pointer, wheel
    float dx, dy;                             // pointer relative delta
    char text[64];                            // text: at most 63 bytes, cut at the last whole character, and terminated
    bool focused;                             // window_focus
    char name[64];         // device_added and joystick_added: the device's name as the platform gives it, cut
    char product[33];      // and its model's id, the same for every device of the model: SDL's GUID as hex
    JoystickInfo joystick; // joystick_added
    RawInput raw;          // joystick_input
};

// Gathers the platform's pending events and writes up to cap of them, in order; call again while it returns cap.
// Input times are converted from SDL's clock to the host's with an offset sampled once per call: each event keeps
// its age as of the call. The keyboard and the mouse are each one device, added at the first poll.
uint32_t poll(Event* out, uint32_t cap);

// Writes what the device holds now, as input events at time_ns, up to cap, and returns how many it wrote: for a
// device joining input after it was added. Keys and buttons held, and gamepad axes away from rest.
uint32_t device_snapshot(uint64_t device, uint64_t time_ns, sl_input_event* out, uint32_t cap);
// Runs both of a gamepad's motors at intensity, 0 to 1; 0 stops them: with hard_stop a GameCube controller's motor
// brakes, else it coasts, as PAD_MOTOR_STOP_HARD and PAD_MOTOR_STOP do; every other pad just stops. Keeps them running
// until changed: SDL's longest rumble is about a minute, so poll renews it.
void rumble(uint64_t device, float intensity, bool hard_stop);
// Adds gamepad mappings, one a line in SDL's gamecontrollerdb.txt format ("GUID,name,a:b0,..."), replacing a model's
// mapping before; empty lines, comments ('#') and a line whose "platform:" names another platform are skipped, and a
// line without one applies here. A joystick a new mapping covers comes again as a gamepad. Returns how many models it
// added a mapping for, a replaced one counting none; 0 without gamepads or the build's platform. Main thread, after
// init.
uint32_t add_gamepad_mappings(const char* text, size_t size);
// Starts or stops text input on a window, so the platform sends text events for it. A window no longer open is
// ignored.
void text_input(uint32_t window, bool on);
// Shows or hides the mouse pointer, over every window.
void show_pointer(bool on);
// Enables or disables relative mouse mode (cursor grab + unbounded relative motion deltas) on a window.
void set_relative_mouse(uint32_t window, bool on);
// Puts UTF-8 text on the system's clipboard. False without video or when the platform refused.
bool set_clipboard_text(const char* text);
// Writes the clipboard's UTF-8 text into out, NUL-terminated and cut to cap - 1 bytes; false, leaving out alone,
// without video or text. Allocates inside SDL: for a paste, not every frame.
bool clipboard_text(char* out, size_t cap);

// ---- Native file dialogs ------------------------------------------------------------------------------------------

enum class FileDialogKind : uint8_t { open_file, save_file, open_folder };
enum class FileDialogStatus : uint8_t { ok, cancelled, error };

struct FileDialogFilter {
    const char* name;    // user-visible label, e.g. "GameCube Saves"
    const char* pattern; // semicolon-separated extensions without dots ("raw;gcp;gci"), or "*"
};

struct FileDialogDesc {
    FileDialogKind kind = FileDialogKind::open_file;
    uint32_t window = 0;                    // parent platform window id, or 0 for none
    const char* title = nullptr;            // dialog title; null for platform default
    const char* default_location = nullptr; // starting host folder (ending with separator) or file path; null: default
    const char* accept_label = nullptr;     // optional accept button label; null: default
    const FileDialogFilter* filters = nullptr;
    uint32_t filter_count = 0;
};

using FileDialogFn = void (*)(void* user, FileDialogStatus status, const char* path, const char* error);

// True when the running platform and video driver can open native desktop file/folder pickers (Linux, Windows, macOS
// with a desktop video driver; false without SDL3, on consoles, or on dummy/offscreen drivers). Main thread.
bool file_dialog_available();
// Launches a native file or folder picker asynchronously. Copies desc's strings and filters before returning and calls
// `callback` once when the user accepts, cancels, or an error occurs (possibly on another thread). Returns SL_OK if
// launched, SL_ERROR_UNSUPPORTED when unavailable, SL_ERROR_INVALID_ARGUMENT for bad desc/callback, or
// SL_ERROR_OUT_OF_MEMORY. Main thread.
sl_result show_file_dialog(const FileDialogDesc& desc, FileDialogFn callback, void* user);

// Pops one file or folder path dropped onto a platform window during poll(), writing the UTF-8 host path into `out`
// (NUL-terminated) and the target platform window id into *window (when non-null). Returns false when the queue is
// empty. Main thread.
bool poll_dropped_file(uint32_t* window, char* out, size_t cap);

// ---- The window surface -------------------------------------------------------------------------------------------

// A window's software surface, presented black: what presentation runs on while the window has no swapchain. Bits of
// swap modes, as the presenter numbers them.
inline constexpr uint32_t swap_fifo = 1;
inline constexpr uint32_t swap_mailbox = 2;
inline constexpr uint32_t swap_immediate = 4;

// The swap modes the window's surface supports: immediate always, FIFO where SDL can set the surface's vsync.
uint32_t surface_swap_modes(uint32_t window);
// One of surface_swap_modes. False when the platform refused.
bool surface_set_swap(uint32_t window, uint32_t swap);
// Presents the surface, black. False when the platform failed.
bool surface_present(uint32_t window);
// Drops the window's surface, so a GPU swapchain can take the window; surface_swap_modes makes a new one. False
// when no swapchain may take the window after its surface, which then must not be tried.
bool surface_release(uint32_t window);

// ---- Audio --------------------------------------------------------------------------------------------------------

// The audio device stands apart from init and shutdown, so audio plays without video. One at a time.

struct AudioDevice {
    uint32_t rate;          // the rate audio_put takes; the device's own when audio_open was given 0
    uint32_t buffer_frames; // what the device takes from the queue at a time, at `rate`: keep at least this queued
};

// Opens the playback device named `device`, the default for NULL, "" or a name no device has (logged), for
// interleaved float32 at `channels` and `rate` (0: the device's own), and
// starts it playing from an empty queue; the platform converts a rate the device does not run at. `driver` forces
// an audio driver by name, overriding the environment ("dummy" plays nothing, in real time). SL_ERROR_UNSUPPORTED
// when no driver or device starts, or the build has no platform. Main thread.
sl_result audio_open(const char* driver, const char* device, uint32_t channels, uint32_t rate, AudioDevice* out);
// The name of the open driver's playback device at `index`, as audio.h's sl_audio_get_device_name gives it.
// SL_ERROR_UNSUPPORTED with no device open. Any thread, while no audio_open or audio_close runs.
sl_result audio_device_name(uint32_t index, char* buffer, size_t capacity, size_t* length);
// Stops and closes the device, dropping what is queued. Main thread, while no audio_put or audio_queued runs.
void audio_close();
// Appends frames to the queue the device plays from. False when the platform failed. One thread at a time.
bool audio_put(const float* samples, uint32_t frames);
// Frames queued and not yet taken by the device. Any thread.
uint64_t audio_queued();
// The device's gain, applied as the device takes frames from the queue: after audio_put, so what was put stays as
// it was. 1 at each audio_open; ignored with no device open. Any thread, while no audio_open or audio_close runs.
void audio_set_gain(float gain);
// The device's gain as the platform reads it back; 0 with no device open. For tests.
float audio_gain();

// ---- Images -------------------------------------------------------------------------------------------------------

// Decodes a PNG file's bytes into RGBA8 texels, rows top to bottom with no padding, into *rgba, resized to fit.
// False when the bytes are not a PNG the platform reads, memory runs out, or the build has no platform. Needs no
// init. Any thread.
bool decode_png(const void* data, size_t size, uint32_t* width, uint32_t* height, Vector<uint8_t>* rgba);

// ---- Auxiliary RAM ------------------------------------------------------------------------------------------------

// Allocates up to `max_bytes` of dedicated hardware auxiliary/sound RAM (leaving `reserve_bytes` free for the
// platform's audio streaming) and zeroes it. Returns a nonzero opaque handle and writes the allocated size in bytes to
// *out_size, or returns 0 (with *out_size = 0) on hosts without dedicated auxiliary RAM. Any thread.
uint32_t aux_ram_alloc(uint32_t max_bytes, uint32_t reserve_bytes, uint32_t* out_size);
// Frees a region allocated by aux_ram_alloc; 0 is ignored. Any thread.
void aux_ram_free(uint32_t region);
// Reads `size` bytes starting at `offset` inside `region` into `dst` (handles unaligned offsets and sizes). Any thread.
void aux_ram_read(uint32_t region, uint32_t offset, void* dst, uint32_t size);
// Writes `size` bytes from `src` to `offset` inside `region` (handles unaligned offsets and sizes). Any thread.
void aux_ram_write(uint32_t region, uint32_t offset, const void* src, uint32_t size);
// Zeroes `size` bytes starting at `offset` inside `region`. Any thread.
void aux_ram_zero(uint32_t region, uint32_t offset, uint32_t size);

} // namespace sonar::platform
