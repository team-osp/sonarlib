// SPDX-License-Identifier: GPL-3.0-or-later
// The window system (include/sonar/window.h): windows, displays, the platform's events and each window's
// presenter, over the platform backend (src/platform).
//
// Devices. The platform reports devices and their raw events; the window system keeps a table of them and is the
// input module's backend: it adds each device to input with what it holds, reports its events with their times
// moved onto the runtime's clock, and turns input's rumble requests back into platform calls. When input starts
// after the devices appeared, or starts again, the next pump adds every device anew (input_generation()).
//
// Routing. Each keyboard, mouse button and gamepad event meets the port's input hook first (set_input_hook), then
// the fullscreen keys, while a window is bound to the video settings (settings_bind) and the port left them on, then
// the overlay through the event route (set_event_route), then input; a release always reaches input. For each keyboard
// and gamepad the system keeps what it holds, as its events said, and what input was told. The two differ only while
// the route takes that device's input: when the route's wants turn to a device, input is told it lets go, and when they
// turn away, input is told the difference. A press the route took counts as held only if the route still takes the
// device's input after it, so the difference never carries one, such as the toggle key's press that hides the overlay.
// The pointer, the wheel, text and focus go to the route alone.
//
// Presentation. Each window has a Pacer and a PresentTarget: the window's software surface by default, or a GPU
// swapchain when the window has a GPU device (set_default_gpu_device, set_gpu_device). Its plan is rebuilt whenever
// the pacing, the target, the window's display or that display's refresh rate changes.
//
// Virtual windows (SL_WINDOW_VIRTUAL) have no platform window: their platform id is 0, which no platform event
// names, and their display is fixed at creation. Their surface presents nothing and their swapchain is an
// offscreen image (SwapchainTarget::attach_offscreen), made again when set_size changes their size.
//
// Following. The window bound to the video settings is the one the GPU sink's main target follows: each of its
// frame_begins records its size in pixels, the resolution settings and the picture settings (followed()), and the
// sink's next present makes the target for them and takes their post chain. No event carries a resize: the size is
// read each frame.
//
// The methods are the C API's functions without the sl_ prefix, with its arguments, results and thread rules: the
// main thread only. Nothing allocates after init() and the first create().
#pragma once

#include "runtime/pacer.hpp"
#include "runtime/swapchain_target.hpp"

#include <sonar/base/handle_pool.hpp>
#include <sonar/base/string.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/dev/render.h>
#include <sonar/input.h>
#include <sonar/render.h>
#include <sonar/settings.h>
#include <sonar/ui.h>
#include <sonar/window.h>

#include <algorithm>
#include <cstdint>

namespace sonar {

namespace platform {
struct Event;
}

// How the pump hands input to the overlay, which the runtime does not link: sl_ui_init installs one and
// sl_ui_shutdown clears it.
struct EventRoute {
    int (*handle)(const sl_ui_event& event); // nonzero when the overlay took the event
    uint32_t (*wants)();                     // SL_UI_WANTS_* bits: the devices whose input the overlay takes
    int (*visible)();                        // nonzero while the overlay is shown
    // Before a gamepad's event: that pad's family (platform::PadFamily's value) and the letters on its south, east
    // and north buttons, for the hints. May be null.
    void (*gamepad)(uint8_t family, const char* face);
    // A line for the player, such as a controller coming or going, shown a few seconds; warn for one that asks
    // something of them. May be null.
    void (*notice)(const char* text, int warn);
};

// Installs the route every pump uses, or clears it with null. It outlives a stopped window system and a restarted
// one. Main thread.
void set_event_route(const EventRoute* route);
// The route installed, or null: what tests call as the window would.
const EventRoute* installed_event_route();

// When a pump drains the platform's events. A game-thread port pumps at each present, many times a tick at a high frame
// rate, and a drain costs system calls; an event drained any time before the next partition begins reaches that
// partition all the same. So a pump drains when it is asked to, when no partition is due, when it is its clock's first
// or the clock went back (a runtime started), or when the next partition's deadline is within two of its intervals of
// now. The interval is the time since the last pump: it takes a longer one at once and falls by an eighth a pump toward
// a shorter one, so the last pump before a deadline drains unless the next is more than twice as late as the pumps were
// apart.
class PumpRule {
  public:
    // A pump at now, on the runtime's clock, with the next partition's deadline, UINT64_MAX when none is due, and
    // asked when something needs the drain whatever the time. True when it drains.
    bool drains(uint64_t now, uint64_t deadline, bool asked) {
        const bool first = !started_ || now < last_;
        interval_ = first ? 0 : std::max(now - last_, interval_ - interval_ / 8);
        started_ = true;
        last_ = now;
        return asked || first || deadline == UINT64_MAX || deadline <= now || deadline - now <= 2 * interval_;
    }
    // The next pump is its clock's first: for a stopped window system.
    void reset() { started_ = false; }

  private:
    uint64_t last_ = 0, interval_ = 0;
    bool started_ = false;
};

// The render module's frames, for a window that presents each frame once (sonar.video.interpolation off): its
// start and stop, each submitted frame's serial, each serial sl_render_present resolves, and each tick that ended
// without a frame. Outside the WindowSystem, so they outlive a stopped one. Any thread.
void window_frames_start();
void window_frames_stop();
void window_frame_submitted(uint64_t serial);
void window_frame_resolved(uint64_t serial);
void window_tick_without_frame();

// SL_WINDOW_REMEMBER (window.h): where a window was left, as its hidden settings hold it.
struct RememberedPlace {
    uint32_t width = 0, height = 0; // screen coordinates; 0 for none
    int32_t x = 0, y = 0;
    bool placed = false; // x, y are the platform's report
    bool maximized = false;
    const char* display = ""; // its display's name; "" for none
};
// A display now connected, as remembered_place reads it: its id, its name and its bounds in desktop coordinates.
struct DisplayArea {
    uint32_t id = 0;
    const char* name = "";
    int32_t x = 0, y = 0;
    uint32_t width = 0, height = 0;
};
// Where a window opens: its display, its size in screen coordinates, its corner when positioned, and maximized.
struct WindowPlace {
    uint32_t display = 0;
    uint32_t width = 0, height = 0;
    bool positioned = false;
    int32_t x = 0, y = 0;
    bool maximized = false;
};
// Where a remembering window opens, from what was remembered, the displays now connected and the place its desc asked
// for, which nothing remembered leaves as it is. The display: the one the middle of the remembered place is on, else
// the one of the remembered name, else the asked one. The size: the remembered one when it fits that display, else the
// asked one, made smaller, to nine tenths of the display and keeping its shape, when it does not fit either. The
// corner: the remembered one when the place's middle is on a display, moved as little as keeps the window whole on it;
// else the asked one on the asked display, else none, so centered. Maximized as remembered. *why, when why is not null:
// why what was remembered was not taken whole, static text, or null. Pure, for the tests.
WindowPlace remembered_place(const RememberedPlace& saved, const DisplayArea* displays, uint32_t display_count,
                             const WindowPlace& asked, const char** why);

class WindowSystem {
  public:
    WindowSystem() = default;
    WindowSystem(const WindowSystem&) = delete;
    WindowSystem& operator=(const WindowSystem&) = delete;
    ~WindowSystem() { shutdown(); }

    sl_result init(const sl_window_init_desc& desc);
    // Removes the devices from input, closes every window and stops the platform.
    void shutdown();

    uint32_t display_list(sl_display* out, uint32_t capacity) const;
    sl_result display_info(sl_display display, sl_display_info* out) const;

    sl_window create(const sl_window_desc& desc);
    void destroy(sl_window window);
    sl_result set_mode(sl_window window, sl_window_mode mode, sl_display display);
    sl_result set_size(sl_window window, uint32_t width, uint32_t height);
    sl_result set_position(sl_window window, int32_t x, int32_t y);
    sl_result set_icon(sl_window window, uint32_t width, uint32_t height, const void* pixels, size_t stride);
    // *placed, when placed is not null: whether x and y are the platform's report (platform::WindowState).
    sl_result info(sl_window window, sl_window_info* out, bool* placed = nullptr);
    bool quit_requested() const { return quit_; }

    sl_result pump();

    // sl_window_set_input_hook and sl_window_toggle_fullscreen.
    void set_input_hook(sl_window_input_fn fn, void* user);
    void set_pointer_hook(sl_window_pointer_fn fn, void* user);
    void set_wheel_hook(sl_window_wheel_fn fn, void* user);
    sl_result set_relative_mouse(sl_window window, bool enabled);
    sl_result toggle_fullscreen_bound();
    bool has_file_dialog() const;
    sl_result open_file_dialog(sl_window window, const sl_file_dialog_desc& desc, sl_file_dialog_fn fn, void* user);
    // sl_window_settings_bind.
    sl_result settings_bind(sl_window window);
    // A video setting changed in effect: applies it to the bound window. The settings watch's, on the main thread.
    void video_changed(sl_setting setting);
    // The platform took `mode` for the bound window: the fullscreen keys go back to it, if a fullscreen mode, from
    // windowed until the window system shuts down. Tests call it for a platform that takes exclusive, which SDL's
    // dummy driver never does.
    void fullscreen_taken(sl_window_mode mode);

    sl_result set_pacing(sl_window window, sl_window_pacing pacing, sl_rate frame_limit);
    // sl_window_frame_begin.
    uint64_t frame_begin(sl_window window);
    // What the GPU sink's main target, its samples, its place for the game's 2D and its post chain follow: the bound
    // window's size, the resolution settings and the picture settings, as the window's last frame_begin read them.
    struct Followed {
        uint32_t width, height; // in pixels: the last the window had while it has none, as when minimized; 0 if never
        bool widescreen;        // sonar.video.widescreen
        uint32_t render_scale;  // sonar.video.render_scale, 0 to 16: 0 follows the window's size
        uint32_t ui_scale;      // sonar.video.ui_scale, in percent, 50 to 150
        // sonar.video.antialiasing, sonar.video.upscale and sonar.video.sharpen, each read by its chosen name, and
        // sonar.video.sharpness over 100.
        sl_post_desc post;
        uint32_t supersampling;   // sonar.video.supersampling, 1 to 4: 1 is off
        uint32_t samples;         // sonar.video.msaa, read by its chosen name: 1, 2, 4 or 8 samples a pixel
        bool specialized_shaders; // sonar.video.specialized_shaders
        bool exact_materials;     // sonar.video.exact_materials
        bool smooth_text;         // sonar.video.smooth_text
        bool smooth_cutouts;      // sonar.video.smooth_cutouts
        bool texture_packs;       // sonar.video.texture_packs
        bool smooth_motion;       // sonar.video.smooth_motion
        bool mipmaps;             // sonar.video.mipmaps
        uint32_t anisotropy;      // sonar.video.anisotropy, read by its chosen name: 0 off, or 2, 4, 8 or 16 samples
        int32_t lod_bias;         // sonar.video.lod_bias, in hundredths of a level, -200 to 200
        sl_bloom bloom;           // sonar.video.bloom, read by its chosen name
        bool occlusion;           // sonar.video.ambient_occlusion
        bool bounce;              // sonar.video.bounce_lighting
        bool vibrancy;            // sonar.video.vibrancy
        float effect_scatter_bias;
        float effect_emission_exposure;
        float effect_ambient_floor;
        uint32_t effect_debug_view;
        bool effect_no_dither;
        // SL_LIGHTING_* flags: SL_LIGHTING_PER_PIXEL from sonar.video.pixel_lighting, SL_LIGHTING_ADDED from
        // sonar.video.added_lights, SL_LIGHTING_MADE_NORMALS from sonar.video.made_normals, and
        // SL_LIGHTING_IMPROVED_EFFECTS from sonar.video.improved_effects.
        uint32_t lighting;
        sl_shadows shadows;         // sonar.video.shadows, read by its chosen name
        sl_reflections reflections; // sonar.video.reflections, read by its chosen name
        // While sonar.video.dynamic_resolution is on, its target: the window's frame period under its pacing,
        // Pacer::frame_ns. 0 while it is off.
        uint64_t dynamic_resolution_ns;
        // The format of the window's images, its swapchain's or a virtual window's own; invalid with no GPU device.
        gpu::Format format;
    };
    // True from the bound window's first frame_begin until it is destroyed or another window is bound, with what
    // its last frame_begin read in *out when not null.
    bool followed(Followed* out) const;
    // followed() for sonar.video.texture_packs alone, which the renderer reads at each present without a copy.
    bool followed_texture_packs(bool* on) const {
        if (following_)
            *on = followed_.texture_packs;
        return following_;
    }
    // followed() for sonar.video.smooth_motion alone, read the same way.
    bool followed_smooth_motion(bool* on) const {
        if (following_)
            *on = followed_.smooth_motion;
        return following_;
    }
    // followed() for sonar.video.mipmaps, anisotropy and lod_bias alone, read the same way.
    bool followed_texture_detail(bool* mipmaps, uint32_t* anisotropy, int32_t* lod_bias) const {
        if (following_) {
            *mipmaps = followed_.mipmaps;
            *anisotropy = followed_.anisotropy;
            *lod_bias = followed_.lod_bias;
        }
        return following_;
    }
    // The bound window's sonar.video.mipmaps, anisotropy and lod_bias as its bind read them, before its first
    // frame_begin too; false with no window bound.
    bool bound_texture_detail(bool* mipmaps, uint32_t* anisotropy, int32_t* lod_bias) const {
        if (bound_.id) {
            *mipmaps = mipmaps_;
            *anisotropy = anisotropy_;
            *lod_bias = lod_bias_;
        }
        return bound_.id != 0;
    }
    // followed() for sonar.video.bloom, ambient_occlusion, bounce_lighting and vibrancy alone, read the same way.
    bool followed_effects(sl_bloom* bloom, bool* occlusion, bool* bounce = nullptr, bool* vibrancy = nullptr) const {
        if (following_) {
            *bloom = followed_.bloom;
            *occlusion = followed_.occlusion;
            if (bounce)
                *bounce = followed_.bounce;
            if (vibrancy)
                *vibrancy = followed_.vibrancy;
        }
        return following_;
    }
    // The bound window's sonar.video.bloom, ambient_occlusion, bounce_lighting and vibrancy as its bind read them.
    bool bound_effects(sl_bloom* bloom, bool* occlusion, bool* bounce = nullptr, bool* vibrancy = nullptr) const {
        if (bound_.id) {
            *bloom = bloom_;
            *occlusion = occlusion_;
            if (bounce)
                *bounce = bounce_;
            if (vibrancy)
                *vibrancy = vibrancy_;
        }
        return bound_.id != 0;
    }
    bool followed_effect_params(float* scatter_bias, float* emission_exposure, float* ambient_floor,
                                uint32_t* debug_view, bool* no_dither) const {
        if (following_) {
            *scatter_bias = followed_.effect_scatter_bias;
            *emission_exposure = followed_.effect_emission_exposure;
            *ambient_floor = followed_.effect_ambient_floor;
            *debug_view = followed_.effect_debug_view;
            *no_dither = followed_.effect_no_dither;
        }
        return following_;
    }
    bool bound_effect_params(float* scatter_bias, float* emission_exposure, float* ambient_floor, uint32_t* debug_view,
                             bool* no_dither) const {
        if (bound_.id) {
            *scatter_bias = effect_scatter_bias_;
            *emission_exposure = effect_emission_exposure_;
            *ambient_floor = effect_ambient_floor_;
            *debug_view = effect_debug_view_;
            *no_dither = effect_no_dither_;
        }
        return bound_.id != 0;
    }
    // sl_window_alpha.
    float alpha(sl_window window, uint64_t present_ns) const;
    // False while the window is bound with sonar.video.interpolation off, from the frame_begin that applied it.
    bool interpolates(sl_window window) const {
        return window.id != bound_.id ? default_video_interpolation : interpolate_;
    }
    // False while the window is bound with sonar.video.present_delay off, from the frame_begin that applied it.
    bool delays(sl_window window) const {
        return window.id != bound_.id ? default_video_interpolation : present_delay_;
    }
    // Nonzero while the overlay is shown, through the event route.
    static bool overlay_visible();
    sl_result present(sl_window window, float alpha);
    uint32_t frame_records(sl_window window, sl_window_frame_record* out, uint32_t capacity) const;
    sl_result read_pixels(sl_window window, void* out, size_t capacity, uint32_t row_bytes);

    // GPU presentation. A window presents through a swapchain on a device once it has one, else through its
    // software surface. The device must outlive the windows that use it, or be replaced in them first.
    //
    // Windows created from now on get a swapchain on the device from the start, never making a surface; null
    // stops that. Prefer this to set_gpu_device: on Wayland a window that made a surface cannot take a swapchain.
    void set_default_gpu_device(gpu::Device* device) { default_gpu_ = device; }
    // Moves the window to a swapchain on the device, or, with null, back to its software surface, and replans its
    // pacing for the new target's swap modes. When the device cannot present to the window, it keeps its surface
    // and the device's error is returned.
    sl_result set_gpu_device(sl_window window, gpu::Device* device);
    // The device the window presents through; null while it presents through its surface or is stale.
    gpu::Device* gpu_device(sl_window window) const;
    // The image every window presenting through the device shows, and the overlay drawn over it
    // (SwapchainTarget::set_image), now and once it moves to the device; a null image is black, a null overlay none.
    // One device's image at a time: setting another's replaces it.
    void set_gpu_image(gpu::Device* device, gpu::Texture* image, SwapchainOverlay* overlay = nullptr);
    // Makes the device the default and moves every window to it. Returns false only when at least one window was
    // open and none of them could attach a swapchain on the device (used to trigger automatic OpenGL fallback).
    bool attach_gpu_device(gpu::Device* device);
    // Before the device is destroyed: moves every window presenting through it back to its surface, and forgets
    // it as the default device and as the image's, with the overlay.
    void drop_gpu_device(gpu::Device* device);
    // Live backend switch: detaches swapchains from every window without creating temporary software surfaces,
    // right before the old GPU device is destroyed and replaced.
    void detach_gpu_for_switch();
    // Direct-to-backbuffer presentation hook for FixedSink (legacy consoles / GL 1.2 without FBOs or SwapchainTarget).
    void set_custom_present_target(PresentTarget* target);
    // Native platform handle of the first open non-virtual window, or nullptr.
    void* primary_native_window() const;

    // Input's rumble request for one of the devices: ignored unless the handle and backend id are a device this
    // system added, so a stale or foreign handle never reaches a pad. hard_stop as the backend's (input.h).
    void rumble(sl_input_device device, uint64_t backend_id, float intensity, bool hard_stop);

  private:
    class SurfaceTarget final : public PresentTarget {
      public:
        // Makes no surface until reset(). Window 0, a virtual window's, has none: it presents immediately, showing
        // nothing.
        explicit SurfaceTarget(uint32_t window) : window_(window) {}
        void set_window(uint32_t window) {
            window_ = window;
            modes_ = 0;
        }
        // Makes the surface, if the window has none, and reads its swap modes.
        void reset();
        uint32_t swap_modes() const override { return modes_; }
        bool set_swap(uint32_t swap) override;
        bool present() override;

      private:
        uint32_t window_;
        uint32_t modes_ = 0;
    };

    struct Window {
        explicit Window(uint32_t platform_window) : id(platform_window), surface(platform_window) {}
        PresentTarget& target() {
            return swapchain.attached() ? static_cast<PresentTarget&>(swapchain) : static_cast<PresentTarget&>(surface);
        }
        uint32_t id; // the platform's; 0 for a virtual window
        bool is_virtual = false;
        uint32_t width = 0, height = 0; // a virtual window's, in pixels
        // Creation metadata kept so a live backend switch can recreate the underlying platform window cleanly when
        // moving between graphics APIs (e.g. OpenGL <-> Vulkan / Metal / D3D12) while keeping the same sl_window.
        String title;
        uint32_t min_width = 0, min_height = 0;
        bool high_dpi = true;
        bool resizable = true;
        bool opengl = false;
        char last_driver[16] = {};
        uint32_t icon_width = 0, icon_height = 0;
        Vector<uint8_t> icon_pixels;
        SurfaceTarget surface;     // the target while no swapchain is attached
        SwapchainTarget swapchain; // set_gpu_device's
        Pacer pacer;
        uint32_t swap = 0; // set on the target; 0 before the first plan
        sl_window_pacing pacing = SL_WINDOW_PACING_VSYNC;
        sl_rate frame_limit = {0, 0}; // as asked
        uint32_t display = 0;
        sl_rate refresh = {0, 0};
        sl_display_vrr vrr = SL_DISPLAY_VRR_UNKNOWN;
        bool close_requested = false;
        // The presentation delay, in ticks (PresentDelay), and the image's time it was eased at; 0 while none.
        double delay = 0.0;
        uint64_t delay_at = 0;
    };

    // What a keyboard or a gamepad holds: keys and buttons down, and the first six axes' values.
    struct Held {
        static constexpr uint32_t axis_count = 6;
        uint64_t keys[SL_INPUT_KEY_COUNT / 64] = {};
        uint32_t buttons = 0;
        int32_t axes[axis_count] = {};

        // Takes in a key, gamepad button or axis event; false for one it keeps no state of.
        bool record(const sl_input_event& event);
    };
    static_assert(SL_INPUT_GAMEPAD_BUTTON_COUNT <= 32, "Held::buttons holds every button");

    struct Device {
        uint64_t backend_id = 0; // 0: a free entry
        sl_input_device_kind kind = SL_INPUT_DEVICE_GAMEPAD;
        uint32_t caps = 0;
        uint64_t persistent_id = 0;
        uint8_t pad_family = 0; // a gamepad's platform::PadFamily
        char pad_face[3] = {};  // and its face buttons' letters
        sl_input_controller_type controller_type = SL_INPUT_CONTROLLER_UNKNOWN;
        sl_input_device input = {0}; // 0 while input is not running
        Held held = {};              // as its events said; kept for keyboards and gamepads
        Held told = {};              // as input was told
        char name[64] = {};          // as the platform names it
        char product[33] = {};       // its model's id (platform::Event::product)
    };

    // A joystick the platform has no gamepad mapping for: it drives nothing until the player maps it.
    struct Joystick {
        uint64_t backend_id = 0; // 0: a free entry
        char name[64] = {};
        char product[33] = {};
        uint8_t buttons = 0, axes = 0, hats = 0;
    };

    static constexpr uint32_t max_devices = 64;
    static constexpr uint32_t max_joysticks = 16;
    static constexpr uint32_t max_snapshot = 64;

    Window* find_platform_window(uint32_t id);
    Device* find_device(uint64_t backend_id);
    // Re-reads the window's display and its refresh rate, and replans when they changed or force is set.
    void refresh_display(Window& w, bool force);
    void replan(Window& w);
    // Adds the device to input with what it holds now, at time_ns on the runtime's clock.
    void attach(Device& d, uint64_t time_ns);
    // One input event, its time on the runtime's clock: through the hook, the fullscreen keys, the route and input.
    void route_input(Device& d, const sl_input_event& event, uint64_t pump_ns);
    // Hands the route an event of its own; true when it took it.
    bool route(const sl_ui_event& event);
    // Hands the route a line for the player (EventRoute::notice). None while a device script runs, whose devices are
    // the only ones, so a host's pad coming or going never shows in its pictures.
    void notice(bool warn, const char* format, ...);
    // A device's name for the player: the platform's, or its kind's.
    static const char* device_name(const Device& d);
    // A device or joystick the platform added or removed: the device table, input and the player's notice.
    void device_added(const platform::Event& e, uint64_t time_ns);
    void device_removed(uint64_t backend_id, uint64_t time_ns);
    void joystick_added(const platform::Event& e);
    void joystick_removed(uint64_t backend_id);
    // Adds the player's gamepad mappings, config:gamecontrollerdb.txt, when the file system is running and it exists.
    void load_mappings();
    // Reads the route's wants, and at a change starts or stops text input and lets input let go or catch up.
    void follow_wants(uint64_t time_ns);
    // Tells input the difference between what it was told the device holds and `target`.
    void tell(Device& d, const Held& target, uint64_t time_ns);
    // The fullscreen keys' action: sonar.video.mode to windowed or back to the last fullscreen mode the platform
    // took, applied at once when the setting already holds it.
    sl_result toggle_fullscreen();
    // Applies sonar.video.mode, or sonar.video.pacing with sonar.video.frame_limit, to the bound window.
    void apply_video_mode();
    void apply_video_pacing();
    void apply_video_interpolation();
    // Reads sonar.video.widescreen and sonar.video.render_scale, for the bound window's next frame_begin.
    void apply_video_resolution();
    // Reads the picture settings, sonar.video.antialiasing, upscale, sharpen, sharpness, supersampling and msaa, the
    // shaders', the textures' and the effects', for the bound window's next frame_begin.
    void apply_video_picture();
    // Switches the active GPU backend live when sonar.video.backend changes.
    void apply_video_backend();
    // sonar.video.preset (window.h): sets its settings to the level chosen, stored, or for the session while the
    // preset is overridden on the command line; custom, or a name not known, changes nothing.
    void choose_preset();
    // Sets sonar.video.preset to the first level in its list its settings' targets match, else custom.
    void follow_preset();
    // Interpolation off (wait): waits for a frame newer than the last one resolved, or a tick's end without one.
    // Either way, spends the ticks without a frame so far.
    void wait_for_frame(bool wait);
    // Eases the window's presentation delay toward the latest frames' times, for the image at present_ns.
    void ease_delay(Window& w, sl_window window, uint64_t present_ns);
    // Hides the pointer over the fullscreen bound window while the route wants nothing; shows it otherwise.
    void update_pointer();
    // SL_WINDOW_REMEMBER: registers the sonar.window settings, those not registered yet, and moves `place` to where
    // the window opens by them and `mode` to the one sonar.video.mode chose. False, leaving both as they were, when
    // the settings cannot be registered: the window is then not remembered.
    bool remembered(WindowPlace& place, sl_window_mode& mode);
    // Records the remembering window's place, as its frame_begin read it, in each sonar.window setting it changed.
    void remember_place(const sl_window_info& now, bool placed);
    // A device script's requests (sonar/dev/input_script.h), made at their tick boundaries, for the pump: its close,
    // the platform's quit, and its size, for the bound window.
    void take_script_requests();

    bool initialized_ = false;
    bool quit_ = false;
    uint64_t input_generation_ = 0;
    PumpRule pump_rule_;
    uint32_t wants_ = 0;                // the route's wants as last read
    uint32_t mods_ = 0;                 // the modifier keys held: bit n is HID usage 224 + n
    bool fullscreen_keys_ = true;       // no SL_WINDOW_INIT_NO_FULLSCREEN_KEYS
    sl_window_input_fn hook_ = nullptr; // sl_window_set_input_hook's
    void* hook_user_ = nullptr;
    sl_window_pointer_fn pointer_hook_ = nullptr;
    void* pointer_hook_user_ = nullptr;
    sl_window_wheel_fn wheel_hook_ = nullptr;
    void* wheel_hook_user_ = nullptr;
    bool relative_mouse_ = false;
    bool relative_mouse_applied_ = false;
    sl_window bound_ = {0};    // settings_bind's window
    sl_window remember_ = {0}; // the last window created with SL_WINDOW_REMEMBER
    // What the sonar.window settings hold, as create read them and remember_place last set them, and the display
    // remember_place last named, 0 before it named one.
    struct Remembered {
        uint32_t width = 0, height = 0;
        int32_t x = 0, y = 0;
        bool placed = false, maximized = false;
        char name[64] = {}; // .display
        uint32_t display = 0;
    } remembered_ = {};
    sl_window_mode last_fullscreen_ = SL_WINDOW_BORDERLESS; // the last the platform took for the bound window
    bool pointer_hidden_ = false;

#if defined(SL_PLATFORM_CONSOLE)
    static constexpr bool default_video_interpolation = false;
#else
    static constexpr bool default_video_interpolation = true;
#endif
    bool interpolate_ = default_video_interpolation;   // sonar.video.interpolation, for the bound window
    bool present_delay_ = default_video_interpolation; // sonar.video.present_delay, for the bound window
    bool smooth_motion_ = default_video_interpolation; // sonar.video.smooth_motion, for the bound window
    bool widescreen_ = true;                           // sonar.video.widescreen
    uint32_t render_scale_ = 0;                        // sonar.video.render_scale
    bool dynamic_resolution_ = false;                  // sonar.video.dynamic_resolution
    uint32_t ui_scale_ = 100;                          // sonar.video.ui_scale
    sl_post_desc post_ = {};                           // the picture settings' chain, as Followed has it
    uint32_t supersampling_ = 1;                       // sonar.video.supersampling
    uint32_t samples_ = 1;                             // sonar.video.msaa, as Followed has it
    bool specialized_shaders_ = true;                  // sonar.video.specialized_shaders
    bool exact_materials_ = false;                     // sonar.video.exact_materials
    bool smooth_text_ = false;                         // sonar.video.smooth_text
    bool smooth_cutouts_ = true;                       // sonar.video.smooth_cutouts
    bool texture_packs_ = false;                       // sonar.video.texture_packs
    bool mipmaps_ = false;                             // sonar.video.mipmaps
    uint32_t anisotropy_ = 0;                          // sonar.video.anisotropy, as Followed has it
    int32_t lod_bias_ = 0;                             // sonar.video.lod_bias
    sl_bloom bloom_ = SL_BLOOM_OFF;                    // sonar.video.bloom
    bool occlusion_ = false;                           // sonar.video.ambient_occlusion
    bool bounce_ = false;                              // sonar.video.bounce_lighting
    bool vibrancy_ = false;                            // sonar.video.vibrancy
    float effect_scatter_bias_ = 0.0f;                 // sonar.video.effect_scatter_bias
    float effect_emission_exposure_ = 0.15f;           // sonar.video.effect_emission_exposure
    float effect_ambient_floor_ = 0.0f;                // sonar.video.effect_ambient_floor
    uint32_t effect_debug_view_ = 0;                   // sonar.video.effect_debug_view
    bool effect_no_dither_ = false;                    // sonar.video.effect_no_dither
    bool hdr_ = false;                                 // sonar.video.hdr
    uint32_t hdr_paper_white_ = 220;                   // sonar.video.hdr_paper_white
    uint32_t hdr_peak_brightness_ = 800;               // sonar.video.hdr_peak_brightness
    uint32_t hdr_contrast_ = 35;                       // sonar.video.hdr_contrast
    uint32_t hdr_vibrancy_ = 25;                       // sonar.video.hdr_vibrancy
    uint32_t lighting_ = 0;                            // the lighting settings, as Followed has them
    sl_shadows shadows_ = SL_SHADOWS_OFF;              // sonar.video.shadows
    sl_reflections reflections_ = SL_REFLECTIONS_OFF;  // sonar.video.reflections
    float draw_distance_ = 1.0f;                       // sonar.video.draw_distance, as window_draw_distance has it
    bool preset_writing_ = false;                      // choose_preset or follow_preset is setting settings
    uint32_t preset_overrode_ = 0;                     // bits of the preset's settings it overrode for the session
    uint32_t backend_last_choice_ = 0;                 // last working sonar.video.backend choice index
    bool backend_reverting_ = false;                   // reverting sonar.video.backend after a failed live switch
    bool following_ = false;                           // the bound window had a frame_begin
    Followed followed_ = {};                           // as that window's last frame_begin read them
    uint64_t ticks_without_frame_ = 0;                 // as the last frame_begin saw them
    HandlePool<Window, SL_WINDOW_MAX> windows_{SL_WINDOW_MAX};
    Device devices_[max_devices];
    Joystick joysticks_[max_joysticks];
    // Moves the window to a swapchain on the device, or to its surface with null, as set_gpu_device.
    sl_result move_to(Window& w, gpu::Device* device);
    // Attaches the window's swapchain to the device: claims its platform window, or makes a virtual window's image.
    sl_result attach_swapchain(Window& w, gpu::Device& device);
    // Applies sonar.video.hdr to the bound window's swapchain and updates setting availability.
    void apply_video_hdr();
    void refresh_hdr_availability();
    // Recreates a non-virtual window's underlying platform window preserving position, size, mode, title, and icon.
    bool recreate_platform_window(Window& w, bool opengl);

    gpu::Device* default_gpu_ = nullptr;
    gpu::Device* image_device_ = nullptr; // set_gpu_image's
    gpu::Texture* image_ = nullptr;
    SwapchainOverlay* overlay_ = nullptr;
    PresentTarget* custom_present_ = nullptr;
};

// The library's window system; null while sl_window_init has not run. For core's internals and tests.
WindowSystem* window_system();
// The bound window's display, for what records a frame on another thread than the window's (sl_render_get_widening):
// its size in pixels and sonar.video.widescreen, as sl_window_settings_bind read them and then each
// sl_window_frame_begin of that window, a window with no size keeping the last. So it changes only at those calls,
// never at a present.
struct WindowDisplay {
    uint32_t width, height;
    bool widescreen;
};
// False with no bound window that has had a size, and once the bound window is destroyed. Any thread.
bool window_display(WindowDisplay* out);
// The bound window's sonar.video.draw_distance, as sl_render_get_draw_distance gives it: 1 for the game's distances,
// INFINITY for the far plane. As sl_window_settings_bind read it and then each sl_window_frame_begin of that window, so
// it changes only at those calls. 1 with no bound window and once the bound window is destroyed. Any thread.
float window_draw_distance();
// Whether the player chose "rays" for sonar.video.shadows, by the settings file or the command line, registered or
// not yet: render init asks it before a window registers the setting, to know whether to make the scene of rays.
// Any thread.
bool window_shadows_rays_chosen();
// Whether the player chose "rays" for sonar.video.reflections, the same way: render init asks it to make the scene of
// rays and the textures' small copies its hits read from the start. Any thread.
bool window_reflections_rays_chosen();
// The reflections the player chose (sl_reflections), sonar.video.reflections, by the settings file, the command line or
// a change the next frame_begin applies: the GPU sink lists the planes of the frames the game records before that
// present (classes_want_reflections_chosen) and claims the pipelines that present draws them by. Any thread.
uint32_t window_reflections_chosen();
// The shadows level (sl_shadows) and lighting flags (SL_LIGHTING_*) chosen for the next frame_begin, as
// window_reflections_chosen: lets the game thread classify casters, hidden blob shadows, and dynamic lights and claim
// their pipelines on the frame that turns a preset or setting on live. Any thread.
uint32_t window_shadows_chosen();
uint32_t window_lighting_chosen();
bool window_mipmaps_chosen();
uint32_t window_anisotropy_chosen();
uint32_t window_msaa_chosen();
bool window_smooth_cutouts_chosen();
bool window_bounce_chosen();
// False while window is bound with sonar.video.interpolation off; true with no window system. Main thread.
bool window_interpolates(sl_window window);
// True while window presents each frame once: it does not interpolate and the overlay is hidden. Main thread.
bool window_presents_each_frame(sl_window window);
// The library's window system, for sl_shutdown: shuts it down after input, so input's last rumble stop still
// reaches the pads.
void window_shutdown();
// Delivers any completed native file dialog callback on the main thread (called from sl_window_pump and sl_ui_frame).
void window_dispatch_file_dialogs();
// Cancels an active native file dialog if its callback user pointer matches `user` (for safe page/overlay teardown).
void window_cancel_file_dialog(void* user);
// Hook-aware native file dialog entry points used by window_api.cpp.
int window_has_file_dialog();
sl_result window_open_file_dialog(sl_window window, const sl_file_dialog_desc& desc, sl_file_dialog_fn fn, void* user);
// What sl_input_init installs when its descriptor names no rumble backend: rumble on the window system's gamepads,
// and nothing while the window system is stopped.
sl_input_backend window_input_backend();

} // namespace sonar
