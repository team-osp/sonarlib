// SPDX-License-Identifier: GPL-3.0-or-later
/** @file
   Windows and displays and presentation pacing. Part of the runtime module; the header is its own because it is the
   platform-facing half: windows, displays and the platform's event queue, and the presenter each window has.

   The window system runs on SDL3, which no header of the library names. sl_window_init starts it after sl_init;
   sl_window_shutdown or sl_shutdown stops it. While it is stopped, calls fail with SL_ERROR_NOT_INITIALIZED or
   return zero. A build without SDL3 (SONAR_WITH_SDL3=OFF) has no window system: sl_window_init returns
   SL_ERROR_UNSUPPORTED, and the rest of the library works headless.

   Events. sl_window_pump drains the platform's event queue when the next input partition is near, and is called
   once per main loop iteration (sl_window_pump, below). Window and display changes update what the queries below
   return. Keyboard, mouse and gamepad events go to the input module (input.h) as one of its backends: every keyboard is
   one keyboard device and every mouse one mouse device, and each gamepad is a device of its own. Devices join input
   when they appear, or at the first pump after sl_input_init for those already present, with what they hold at that
   moment. Event times are converted from the platform's clock to the runtime's (sl_runtime_time_ns, or the host clock
   while the runtime is stopped): an event keeps its age, measured at the pump, so the time the platform stamped it with
   survives the conversion.

   Each keyboard, mouse button and gamepad event goes first to the port's input hook (sl_window_set_input_hook),
   then to the fullscreen keys, while a window is bound to the video settings (sl_window_settings_bind), then to the
   overlay (ui.h) while it runs, then to input. A press the hook or the overlay takes, and a gamepad axis the overlay
   takes, go no further; a release always reaches input. While the overlay
   takes a keyboard's or the gamepads' input (sl_ui_wants_input), input sees them let go: as it starts taking
   them, input gets a release for each key and button it was told is held and each axis at rest, and as it stops,
   what each device holds then, without the press that made it stop. The pointer, the wheel, typed text and
   window focus go to the overlay alone, and text input is on while the overlay wants the keyboard. Without the
   overlay, or while it is hidden, every keyboard, mouse and gamepad event reaches input, except the presses the hook
   takes and those of the fullscreen keys and of the overlay's toggle key.

   Presentation. Each window has a presenter: sl_window_frame_begin waits as the window's pacing requires and picks the
   frame's presentation time, and sl_window_present presents and records the frame. A window with no GPU swapchain
   presents its black software surface, paced the same way. Presenter times are on the host clock (sl_time_now_ns), the
   runtime's clock outside deterministic mode. Callback mode can drive both calls itself (sl_loop_desc.window in
   runtime.h).

   Threads. Every function here is for the main thread: SDL requires windows and events there on macOS. */
#ifndef SONAR_WINDOW_H
#define SONAR_WINDOW_H

#include <sonar/input.h>
#include <sonar/rate.h>
#include <sonar/sonar.h>

SL_EXTERN_C_BEGIN

/** Most windows open at once. */
#define SL_WINDOW_MAX 8
/** Presented frames each window keeps records of. */
#define SL_WINDOW_FRAME_RECORDS 256
/** Longest display name kept, including the terminating NUL. */
#define SL_DISPLAY_NAME_SIZE 64

/** A window: sl_window_create opens one, and sl_window_destroy closes it, as stopping the window system closes
    them all. A zero handle is invalid. */
typedef struct sl_window {
    uint32_t id; /**< the window's number; 0 for none */
} sl_window;

/** A display, for as long as it stays connected: sl_display_list gives them, and sl_window_info names the one a
    window is on. A zero handle is invalid; in descriptors it means the primary display. */
typedef struct sl_display {
    uint32_t id; /**< the display's number; 0 for none */
} sl_display;

/* ---- Lifetime ---------------------------------------------------------------------------------------------- */

/** sl_window_init_desc.flags. NO_FULLSCREEN_KEYS: F11 and Alt+Return are keys like any other, and the port calls
    sl_window_toggle_fullscreen. */
#define SL_WINDOW_INIT_NO_FULLSCREEN_KEYS 0x1u

/** How sl_window_init starts the window system. A zeroed field means its documented default. */
typedef struct sl_window_init_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_window_init_desc); /**< in C: SL_SIZE(sl_window_init_desc) */
    /** The platform's video driver by name, such as "x11", "wayland", "windows" or "cocoa", or "dummy" and
        "offscreen" for no output at all (tests); it overrides the SDL_VIDEO_DRIVER environment variable. NULL: the
        environment's choice, else the platform's default. */
    const char* video_driver;
    uint32_t flags; /**< SL_WINDOW_INIT_* */
} sl_window_init_desc;

/** Starts the window system; NULL desc means every default. SL_ERROR_NOT_INITIALIZED before sl_init,
    SL_ERROR_ALREADY_INITIALIZED while started, SL_ERROR_INVALID_ARGUMENT for a desc of an unknown struct_size or with
    unknown flags, SL_ERROR_UNSUPPORTED in a build without SDL3 or when no video driver starts,
    SL_ERROR_OUT_OF_MEMORY when memory runs out. Gamepads are optional: when they cannot start, windows still work.
    Main thread. */
SL_API sl_result sl_window_init(const sl_window_init_desc* desc);
/** Destroys every window, removes the window system's devices from input, and stops it. sl_shutdown does this too.
    Main thread. */
SL_API void sl_window_shutdown(void);
/** Nonzero while started. Main thread. */
SL_API int sl_window_is_initialized(void);

/* ---- Displays ---------------------------------------------------------------------------------------------- */

/** Whether the display varies its refresh rate to follow presents. */
typedef enum sl_display_vrr {
    SL_DISPLAY_VRR_UNKNOWN = 0, /**< the platform does not say; SDL 3.4 reports it nowhere */
    SL_DISPLAY_VRR_OFF = 1,     /**< a fixed refresh rate */
    SL_DISPLAY_VRR_ON = 2       /**< the refresh rate follows presents */
} sl_display_vrr;

/** A display's information, from sl_display_get_info. */
typedef struct sl_display_info {
    uint32_t struct_size SL_SIZE_INIT(sl_display_info); /**< in C: SL_SIZE(sl_display_info) */
    char name[SL_DISPLAY_NAME_SIZE];                    /**< UTF-8, cut to fit */
    /** The left edge of the display's desktop area, in screen coordinates. */
    int32_t x, y; /**< the top edge of the display's desktop area, in screen coordinates */
    /** The width of the display's desktop area, in screen coordinates. */
    uint32_t width, height; /**< the height of the display's desktop area, in screen coordinates */
    /** The current mode's width, in pixels. */
    uint32_t pixel_width, pixel_height; /**< the current mode's height, in pixels */
    sl_rate refresh_rate;               /**< the current mode's, exact where the platform gives it; {0, 0} unknown */
    float content_scale;                /**< the desktop's UI scale: 1 at 96 DPI on Windows, 2 on a Retina display */
    sl_display_vrr vrr;                 /**< whether the display varies its refresh rate to follow presents */
} sl_display_info;

/** Writes up to `capacity` connected displays, the primary first, and returns how many are connected; `out` may be
    NULL to count them. Main thread. */
SL_API uint32_t sl_display_list(sl_display* out, uint32_t capacity);
/** Writes the display's current information, read from the platform now, to *out. SL_ERROR_NOT_FOUND for a
    display no longer connected, SL_ERROR_INVALID_ARGUMENT for a NULL out. Main thread. */
SL_API sl_result sl_display_get_info(sl_display display, sl_display_info* out);

/* ---- Windows ----------------------------------------------------------------------------------------------- */

/** How a window fills the screen. */
typedef enum sl_window_mode {
    SL_WINDOW_WINDOWED = 0,   /**< a window on the desktop */
    SL_WINDOW_BORDERLESS = 1, /**< fullscreen at the desktop's own mode: no mode switch */
    SL_WINDOW_EXCLUSIVE = 2   /**< fullscreen, owning the display, in the display's desktop resolution and rate */
} sl_window_mode;

/** @name sl_window_desc.flags */
/** @{ */
#define SL_WINDOW_NO_HIGH_DPI 0x1u /**< render at the logical size on high-DPI displays, scaled up by the platform */
#define SL_WINDOW_FIXED_SIZE 0x2u  /**< the player cannot resize the window */
/** A virtual display: no platform window, only an image of width x height pixels that each present draws and
    sl_window_read_pixels (sonar/dev/window.h) reads back, for tests and goldens. It opens nothing on the desktop,
    whatever the video driver. Its sides are at most 16384 pixels. Mode, display and the other flags are ignored; the
    display's refresh rate is refresh_rate. It presents immediately, so VSync and Mailbox pace with the limiter at that
    rate. */
#define SL_WINDOW_VIRTUAL 0x4u
/** Opens the window with its top-left corner at x, y in desktop coordinates, the space sl_display_info's x and y are
    in, instead of centered on display; a fullscreen mode fills the display that corner is on. A request, as
    sl_window_set_position is: a Wayland desktop places windows itself. */
#define SL_WINDOW_AT_POSITION 0x8u
/** Opens the window maximized, where the desktop allows it; width and height are then its size when restored. */
#define SL_WINDOW_MAXIMIZED 0x10u
/** Remembers where the player leaves the window and opens it there the next time: its windowed size and place, whether
    it is maximized, and the display it is on, which each presented frame records (sl_window_frame_begin) in hidden
    settings that the settings file saves with the rest (sonar/settings.h): sonar.window.width and .height (screen
    coordinates, 0 for none yet), .x and .y with .placed (whether the platform told the place: a Wayland desktop never
    does), .maximized, and .display (the display's name, as sl_display_info gives it). It opens in the mode
    sonar.video.mode chose (sl_window_settings_bind), at once. What is remembered takes the place of width, height,
    display, x and y, and SL_WINDOW_MAXIMIZED, which is then only the first run's. A window left partly off its display
    opens moved as little as keeps it whole there, with safe fallbacks: a place whose middle is off every display now
    connected opens centered on the remembered display, or on display as asked when that one is not connected; a size
    bigger than its display opens at width x height; and a size that still does not fit is made smaller, to nine tenths
    of the display, keeping its shape. The settings are registered at create, so the file is loaded before it. One
    window remembers, the last created with the flag; a virtual window ignores it. A port that sizes its window from the
    command line leaves the flag off for that run. */
#define SL_WINDOW_REMEMBER 0x20u
/** @} */

/** How each presented frame is paced. */
typedef enum sl_window_pacing {
    SL_WINDOW_PACING_VSYNC = 0,     /**< FIFO present: one frame per refresh */
    SL_WINDOW_PACING_MAILBOX = 1,   /**< low-latency vsync; FIFO plus the limiter at the refresh rate where it is
                                         missing */
    SL_WINDOW_PACING_IMMEDIATE = 2, /**< present without waiting, tearing allowed */
    SL_WINDOW_PACING_LIMITER = 3    /**< sleep, then spin, to a target rate, presenting without waiting: for variable
                                         refresh rate displays and frame caps */
} sl_window_pacing;

/** How sl_window_create opens a window. A zeroed field means its documented default. */
typedef struct sl_window_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_window_desc); /**< in C: SL_SIZE(sl_window_desc) */
    const char* title;                                 /**< UTF-8; NULL: "sonarlib" */
    uint32_t width;                                    /**< the windowed size, in screen coordinates; 0: 1280 by 960 */
    uint32_t height;                                   /**< 0: 960 when width is 0, else width * 3 / 4 */
    sl_window_mode mode;                               /**< default windowed */
    sl_display display;                                /**< where it opens; 0: the primary display */
    uint32_t flags;                                    /**< SL_WINDOW_* */
    sl_window_pacing pacing;                           /**< default VSync */
    sl_rate frame_limit;  /**< the limiter's target rate; {0, 0}: the display's refresh rate */
    sl_rate refresh_rate; /**< SL_WINDOW_VIRTUAL: the virtual display's; {0, 0}: 60 Hz. Else ignored */
    /** SL_WINDOW_AT_POSITION: the left edge, at most 16777216 from 0 either way. Else ignored. */
    int32_t x, y; /**< SL_WINDOW_AT_POSITION: the top edge, at most 16777216 from 0 either way. Else ignored */
} sl_window_desc;

/** Opens a window and shows it; NULL desc means every default. No resize, the player's or sl_window_set_size's,
    makes a platform window smaller than 320 x 240 screen coordinates, or than its desc's size where that is smaller.
    The zero handle when the window system is stopped, SL_WINDOW_MAX windows are open, desc is invalid (an unknown
    mode, pacing or flag, an invalid rate, a coordinate out of range, a virtual side of 0 or above 16384, or a display
    no longer connected) or the platform refuses. Main thread. */
SL_API sl_window sl_window_create(const sl_window_desc* desc);
/** Closes the window; a stale window does nothing. Main thread. */
SL_API void sl_window_destroy(sl_window window);

/** Switches between windowed, borderless and exclusive, on `display` (0: the display the window is on).
    Fullscreen on another display moves the window there first. SL_ERROR_INVALID_ARGUMENT for a stale window or an
    unknown mode, SL_ERROR_NOT_FOUND for a display no longer connected, SL_ERROR_UNSUPPORTED when the platform
    refuses the mode, and for a virtual window. Main thread. */
SL_API sl_result sl_window_set_mode(sl_window window, sl_window_mode mode, sl_display display);

/** Resizes the window. A platform window takes width x height in screen coordinates, as sl_window_desc does. It is
    a request: the window reaches the size, or the one the platform allows, when the platform applies it, and
    sl_window_get_info shows it from then; a fullscreen or maximized window ignores it. A virtual window takes it in
    pixels at once: its image is made again at the size, black until its next present, and sl_window_get_info and
    sl_window_read_pixels give the new size. SL_ERROR_INVALID_ARGUMENT for a stale window, a side of 0, or a virtual
    window's side above 16384; SL_ERROR_UNSUPPORTED when the platform refuses; SL_ERROR_OUT_OF_MEMORY, the virtual
    window keeping its size and image, when its GPU device cannot make the image. Main thread. */
SL_API sl_result sl_window_set_size(sl_window window, uint32_t width, uint32_t height);

/** Moves the window's top-left corner to x, y in desktop coordinates, the space sl_display_info's x and y are in. It
    is a request, as sl_window_set_size is: the window gets there, or where the platform allows, when the platform
    applies it, and sl_window_get_info shows it from then; a fullscreen or maximized window ignores it.
    SL_ERROR_INVALID_ARGUMENT for a stale window or a coordinate more than 16777216 from 0; SL_ERROR_UNSUPPORTED for a
    virtual window and when the platform refuses: a Wayland desktop places windows itself. Main thread. */
SL_API sl_result sl_window_set_position(sl_window window, int32_t x, int32_t y);

/** Gives the window an icon: width x height pixels of RGBA8, R first in memory, straight alpha, top row first, rows
    stride bytes apart (0: width * 4). The pixels are copied. Whether and where the desktop shows it is the desktop's:
    a Wayland desktop may take the icon from the desktop entry that sl_init_desc.app_id names instead.
    SL_ERROR_INVALID_ARGUMENT for a stale window, NULL pixels, a side of 0 or above 16384, or a stride below
    width * 4; SL_ERROR_UNSUPPORTED for a virtual window and when the platform refuses. Main thread. */
SL_API sl_result sl_window_set_icon(sl_window window, uint32_t width, uint32_t height, const void* pixels,
                                    size_t stride);

/** A window's state, from sl_window_get_info. A virtual window's info is its desc's: its size in pixels at a pixel
    density of 1, windowed, display 0, its refresh rate, VRR off, focused, never minimized, at 0, 0. */
typedef struct sl_window_info {
    uint32_t struct_size SL_SIZE_INIT(sl_window_info); /**< in C: SL_SIZE(sl_window_info) */
    /** The window's width in screen coordinates. */
    uint32_t width, height; /**< the window's height in screen coordinates */
    /** The drawable width in pixels: what rendering uses. */
    uint32_t pixel_width, pixel_height; /**< the drawable height in pixels */
    float pixel_density;                /**< pixels per screen coordinate */
    sl_window_mode mode;                /**< as the platform reports it now */
    sl_display display;                 /**< the display the window is on */
    sl_rate refresh_rate;               /**< that display's, re-read whenever the window moves to another display or the
                                             display's mode changes; {0, 0} unknown */
    sl_display_vrr vrr;                 /**< that display's */
    sl_window_pacing pacing;            /**< the mode asked for */
    sl_rate frame_limit;                /**< the limiter's rate in effect, after fallbacks; {0, 0}: none */
    int32_t focused;                    /**< nonzero while it has keyboard focus */
    int32_t minimized;                  /**< nonzero while minimized, as the platform reports it */
    int32_t close_requested;            /**< the player asked to close it; the port decides what that means */
    int32_t present_wait;               /**< nonzero when presents wait for the display: FIFO */
    /** The left edge in desktop coordinates, as the platform reports it: 0 where it does not, as on Wayland. */
    int32_t x, y;      /**< the top edge in desktop coordinates, as the platform reports it: 0 where it does not */
    int32_t maximized; /**< nonzero while maximized, as the platform reports it */
} sl_window_info;

/** Writes the window's state to *out. SL_ERROR_INVALID_ARGUMENT for a stale window or a NULL out. Main thread. */
SL_API sl_result sl_window_get_info(sl_window window, sl_window_info* out);

/** Nonzero once the platform asked the application to quit: the last window closed, a signal, the OS's quit
    command, or a device script's close step (sonar/dev/input_script.h), from the first pump after its tick's boundary.
    Main thread. */
SL_API int sl_window_quit_requested(void);

/** Drains the platform's events: updates windows and displays, reports devices to input, hands their events to
    the port's input hook, the fullscreen keys, the overlay and input (Events, above), shows or hides the pointer,
    then calls sl_input_update. Once per main loop iteration, before the runtime waits for the next tick.
    A pump drains when the next input partition's deadline, the earlier of the next tick's and the next retrace's,
    is within two of its intervals of now on the runtime's clock (sl_runtime_time_ns), and otherwise returns after
    taking a device script's close and calling sl_input_update. Its interval is the time since the last pump: it
    takes a longer one at once and falls by an eighth a pump toward a shorter one. A pump also drains when no
    partition is due (the runtime stopped or its clock paused), while the overlay is shown, when input started
    since the last pump, and at its clock's first pump or when that clock went back. So the last pump before a
    deadline drains, and every event the platform delivered by then reaches its partition (input.h, Delivery);
    window changes are seen at most one partition later. A game-thread port that pumps at each present at
    1000 fps drains about once a tick. Never allocates. Returns SL_OK, or SL_ERROR_NOT_INITIALIZED while the window
    system is stopped. Main thread. */
SL_API sl_result sl_window_pump(void);

/** @name sl_window_input_record.modifiers: the modifier keys held, either side's */
/** @{ */
#define SL_WINDOW_MOD_CTRL 0x1u  /**< Ctrl */
#define SL_WINDOW_MOD_SHIFT 0x2u /**< Shift */
#define SL_WINDOW_MOD_ALT 0x4u   /**< Alt */
#define SL_WINDOW_MOD_GUI 0x8u   /**< the Windows, Command or Super key */
/** @} */

/** A keyboard, mouse button or gamepad event as the pump hands it to the port's input hook. The library owns it and
    gives it by const pointer: it may gain fields at its end. */
typedef struct sl_window_input_record {
    sl_input_event event;      /**< its time on the runtime's clock, as input gets it */
    sl_input_device device;    /**< the input device it is for; zero while input is stopped */
    sl_input_device_kind kind; /**< SL_INPUT_DEVICE_KEYBOARD, _MOUSE or _GAMEPAD */
    uint32_t modifiers;        /**< SL_WINDOW_MOD_*: the modifier keys held, this event's change included */
} sl_window_input_record;

/** Returns nonzero to take a press: it goes no further, and the window system does not count it as held. The return
    is ignored for a release and a gamepad axis, which go on whatever the hook says. */
typedef int (*sl_window_input_fn)(void* user, const sl_window_input_record* record);

/** Installs the port's input hook, replacing the one before; NULL fn removes it. The pump calls it with each
    keyboard, mouse button and gamepad event before anything else sees it (Events, above), for a port's own keys:
    a screenshot key, a chord of gamepad buttons, its own fullscreen key. It runs inside sl_window_pump, so it may
    set settings, toggle the overlay (sl_ui_toggle) or fullscreen (sl_window_toggle_fullscreen) and install another
    hook, and must not pump, destroy a window or stop the window system, input or the library. The window system
    forgets the hook when it stops. SL_ERROR_NOT_INITIALIZED while the window system is stopped. Main thread. */
SL_API sl_result sl_window_set_input_hook(sl_window_input_fn fn, void* user);

/** Pointer motion callback: window-space position (x, y) and relative delta (dx, dy). */
typedef void (*sl_window_pointer_fn)(void* user, float x, float y, float dx, float dy);

/** Mouse wheel callback: horizontal (x) and vertical (y) scroll deltas. */
typedef void (*sl_window_wheel_fn)(void* user, float x, float y);

/** Installs a pointer motion hook called when the overlay does not want the mouse. NULL removes it. Main thread. */
SL_API sl_result sl_window_set_pointer_hook(sl_window_pointer_fn fn, void* user);

/** Installs a mouse wheel hook called when the overlay does not want the mouse. NULL removes it. Main thread. */
SL_API sl_result sl_window_set_wheel_hook(sl_window_wheel_fn fn, void* user);

/** Enables or disables relative mouse mode (cursor grab + unbounded deltas) on `window`. Automatically releases
    while the overlay wants the mouse. Main thread. */
SL_API sl_result sl_window_set_relative_mouse(sl_window window, int enabled);

/* ---- Presentation ------------------------------------------------------------------------------------------ */

/** Sets the window's pacing and the limiter's rate ({0, 0}: the display's refresh rate). Where the window cannot
    present as the mode asks, the nearest it can is used: VSync without FIFO, and Mailbox without mailbox, present by
    the other of the two, or else immediately, with the limiter at the refresh rate; Immediate and the limiter present
    immediately where they can, else by mailbox, else by FIFO. The limiter's schedule restarts.
    SL_ERROR_INVALID_ARGUMENT for an unknown mode, an invalid rate or a stale window. Main thread. */
SL_API sl_result sl_window_set_pacing(sl_window window, sl_window_pacing pacing, sl_rate frame_limit);

/** Begins a presented frame: applies pending SL_SETTING_APPLY_FRAME settings, waits as the pacing's limiter
    requires, and returns the frame's presentation time on the runtime's clock (runtime.h), the time to compute
    alpha for: the host's in real time or with no runtime running, the virtual time the host's falls at in a paced
    run, and the runtime's time in an unpaced deterministic one. At least 1; 0 for a stale window. Main thread.

    For the bound window with sonar.video.interpolation off (sl_window_settings_bind), it first waits, before the
    limiter, until the render module has submitted a frame newer than the last one sl_render_present resolved, so
    each frame is presented once. The wait ends sooner when a tick ends with no frame submitted in it, as in a load,
    so the held frame is presented again, once for each such tick, and after at most 100 ms on the host clock. It
    does not wait while the runtime is paused, stopped or not running, on the runtime's tick thread, while the
    overlay is shown, or with no render module running.

    For the bound window, it also records the window's size in pixels and the settings sonar.video.widescreen,
    sonar.video.render_scale, sonar.video.dynamic_resolution, sonar.video.supersampling, sonar.video.msaa,
    sonar.video.specialized_shaders, sonar.video.exact_materials, sonar.video.smooth_text, sonar.video.smooth_cutouts,
    sonar.video.texture_packs, sonar.video.smooth_motion, sonar.video.mipmaps, sonar.video.anisotropy,
    sonar.video.lod_bias, sonar.video.bloom,
    sonar.video.ambient_occlusion, sonar.video.pixel_lighting, sonar.video.made_normals, sonar.video.added_lights,
    sonar.video.improved_effects,
    sonar.video.shadows, sonar.video.reflections, sonar.video.ui_scale and the post
   chain's four, sonar.video.antialiasing, sonar.video.upscale, sonar.video.sharpen and sonar.video.sharpness, after
   they apply, for the GPU sink to follow: the next sl_render_present makes the main target again when the size,
   widescreen, the render scale, supersampling or the samples ask for another, times the GPU against the window's frame
   or stops, draws with specialized shaders or without, in GX's steps or floats, with text smoothed or not
    (sl_render_set_smooth_text, sonar/dev/render.h) and with cutouts smoothed over the samples or not
    (sl_render_set_smooth_cutouts), turns texture packs on or off, smooths motion the console stepped or not from its
    next pair (sl_render_set_smooth_motion), samples textures by the three settings of their
    detail, draws the effects, lights at each pixel or each vertex, adds lights or not, draws shadows and reflections
    or not, places the game's 2D by the UI scale, and takes the post chain for the windows' presents after it
    (sl_window_settings_bind). A window with no size, as when minimized, keeps the last it had. It records
    sonar.video.draw_distance too, for the port's culling hooks (sl_render_get_draw_distance,
    sonar/render/present.h). */
SL_API uint64_t sl_window_frame_begin(sl_window window);
/** The alpha to present the window's frame at, for present_ns from sl_window_frame_begin: sl_clock_alpha's
    (runtime.h) while the window interpolates, and 1 while it is bound with sonar.video.interpolation off, from the
    sl_window_frame_begin that applied the change. With sonar.video.present_delay on (the default), a presenter that
    is not the tick thread shows the game a little late: the alpha of present_ns less the delay, up to a quarter of a
    tick, which follows how far into their ticks the latest frames were submitted and which sl_window_frame_begin
    eases. When that falls in the tick before the current one, the alpha is in that tick and the next sl_render_present
    blends its pair. With no delay, as on the tick thread, in an unpaced virtual run or with the setting off, it is
    sl_clock_alpha's. 1 for a stale window and while the window system is stopped. Main thread. */
SL_API float sl_window_alpha(sl_window window, uint64_t present_ns);
/** Presents the frame and records it with its alpha. The bound window, presenting first after sl_render_present,
    also draws that present (Following, The present's passes). SL_ERROR_INVALID_ARGUMENT for a stale window,
    SL_ERROR_IO when the platform failed to present. Main thread. */
SL_API sl_result sl_window_present(sl_window window, float alpha);

/** One presented frame. */
typedef struct sl_window_frame_record {
    uint64_t index;       /**< the window's presented frames, counting from 0 */
    uint64_t start_ns;    /**< when the frame began, after the limiter's wait: its presentation time */
    uint64_t present_ns;  /**< when the present returned */
    uint64_t cpu_ns;      /**< from start_ns to the present call: the frame's CPU time */
    uint64_t gpu_ns;      /**< the GPU's latest timed frame as this one presented; 0 while it is not timed */
    uint64_t interval_ns; /**< present_ns minus the previous frame's; 0 for the first */
    uint64_t wait_ns;     /**< how long the limiter waited before the frame began */
    float alpha;          /**< as given to sl_window_present */
    uint32_t reserved;    /**< 0 */
} sl_window_frame_record;

/** Returns how many records the window holds, at most SL_WINDOW_FRAME_RECORDS, and writes the latest of them, up to
    `capacity`, oldest first; with a NULL `out` it writes none. 0 for a window that does not exist. Main thread. */
SL_API uint32_t sl_window_frame_records(sl_window window, sl_window_frame_record* out, uint32_t capacity);

/* ---- Video settings ---------------------------------------------------------------------------------------- */

/** Binds a window to the library's video settings, the sonar.video.* settings (settings.h): the window's mode, pacing,
    frame limit and interpolation, and the picture's size, quality and enhancements. The Video settings guide
    (docs/video-settings.md) lists each setting with its values, default and cost, the preset, and how the picture
    follows the window.

    The first call registers the settings a port has not registered itself; one the port registered first is kept as
    it registered it, read by its choices' names and held to the library's ranges. Their defaults come from the
    window, and values the settings file or the command line hold are adopted. They apply at the start of the next
    presented frame (SL_SETTING_APPLY_FRAME), but for sonar.video.preset, which applies at once and is never saved. None
    of them changes what is simulated: a recording holds none of them.

    Every call binds the window, unbinding any window bound before, and applies the mode, the pacing, the frame limit
    and interpolation to it at once. A mode the window cannot take is logged once and the window keeps its own, while
    the setting keeps the choice. A window destroyed while bound is unbound, and so is any window when the window
    system stops; the settings stay registered until sl_shutdown. A window that is not bound interpolates.

    From the bound window's first sl_window_frame_begin, the GPU sink's main target (render.h) follows it: each
    sl_render_present takes the window's size and the settings as the window's frame recorded them. Meanwhile the
    render module's development controls that the settings drive (sonar/dev/render.h) return SL_ERROR_BUSY; once the
    window is unbound, the sink keeps what it followed last and the controls work again.

    While a window is bound, and unless the window system started with SL_WINDOW_INIT_NO_FULLSCREEN_KEYS, F11, and
    Return or keypad Enter with either Alt key held, do what sl_window_toggle_fullscreen does; the press reaches neither
    the overlay nor input. The pointer is hidden while the bound window is fullscreen and the overlay takes no input.

    SL_ERROR_NOT_INITIALIZED while the window system is stopped, SL_ERROR_INVALID_ARGUMENT for a stale window, and
    a registration's error (sl_settings_register) or the watch's (sl_settings_add_watch) as it comes. A call after
    one that failed keeps the settings that one registered, registers the rest and installs the watch, which is
    never installed twice. Main thread. */
SL_API sl_result sl_window_settings_bind(sl_window window);

/** What the fullscreen keys do (sl_window_settings_bind): sonar.video.mode to windowed when the platform reports the
    bound window fullscreen, otherwise to the last fullscreen mode the platform took for it. For a port's own key, a
    menu's item or its input hook. SL_ERROR_NOT_INITIALIZED while the window system is stopped, SL_ERROR_NOT_FOUND
    while no window is bound, and the setting's error (sl_settings_set_choice) as it comes. Main thread. */
SL_API sl_result sl_window_toggle_fullscreen(void);

/* ---- Native file dialogs ----------------------------------------------------------------------------------- */

/** Kind of native file dialog opened by sl_window_open_file_dialog. */
typedef enum sl_file_dialog_kind {
    SL_FILE_DIALOG_OPEN_FILE = 0,  /**< pick an existing file */
    SL_FILE_DIALOG_SAVE_FILE = 1,  /**< pick a destination file to save to */
    SL_FILE_DIALOG_OPEN_FOLDER = 2 /**< pick an existing directory */
} sl_file_dialog_kind;

/** Outcome reported to an sl_file_dialog_fn callback. */
typedef enum sl_file_dialog_status {
    SL_FILE_DIALOG_OK = 0,        /**< the player chose a path (`path` is non-empty UTF-8) */
    SL_FILE_DIALOG_CANCELLED = 1, /**< the player dismissed or cancelled the dialog */
    SL_FILE_DIALOG_ERROR = 2      /**< the platform failed to show or complete the dialog */
} sl_file_dialog_status;

/** One file-type filter for sl_file_dialog_desc. */
typedef struct sl_file_dialog_filter {
    const char* name;    /**< user-visible label, e.g. "GameCube Saves" */
    const char* pattern; /**< semicolon-separated extensions without dots ("raw;gcp;gci"), or "*" */
} sl_file_dialog_filter;

/** Called once on the main thread from sl_window_pump (or sl_ui_frame) after the player closes the dialog.
    `path` is a NUL-terminated UTF-8 host path when `status` is SL_FILE_DIALOG_OK, otherwise an empty string; valid
    for the duration of the callback only. */
typedef void (*sl_file_dialog_fn)(void* user, sl_file_dialog_status status, const char* path);

/** Describes a native file or folder picker for sl_window_open_file_dialog. A zeroed field means its default. */
typedef struct sl_file_dialog_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_file_dialog_desc); /**< in C: SL_SIZE(sl_file_dialog_desc) */
    sl_file_dialog_kind kind;                               /**< open file, save file, or open folder */
    const char* title;                                      /**< dialog title; NULL: platform default */
    /** Starting host directory (ending in '/' or '\\') or file path, or a `user:` / `config:` virtual path which is
        resolved to its host location automatically; NULL: platform default. */
    const char* default_location;
    const char* accept_label;             /**< accept button label; NULL: platform default */
    const sl_file_dialog_filter* filters; /**< filter_count filters (ignored for OPEN_FOLDER); NULL: any file */
    uint32_t filter_count;                /**< number of entries in filters */
} sl_file_dialog_desc;

/** Nonzero when the running build and desktop video driver can show native OS file and folder pickers (Linux via XDG
    Desktop Portal / Zenity, Windows via Common Item Dialog, macOS via AppKit panels). Returns 0 while the window
    system is stopped, on consoles, or on headless dummy/offscreen video drivers. Main thread. */
SL_API int sl_window_has_file_dialog(void);

/** Opens a native file or folder picker asynchronously, modal to `window` (or to the active platform window when
    `window` is the zero handle). Returns immediately; `fn` is called once on the main thread on a later
    sl_window_pump or sl_ui_frame. Only one dialog may be open at a time.
    SL_ERROR_NOT_INITIALIZED while the window system is stopped; SL_ERROR_UNSUPPORTED when native dialogs are
    unavailable; SL_ERROR_INVALID_ARGUMENT for a NULL desc or fn, an unknown kind, a filter with NULL/empty name or
    pattern, filter_count > 0 with NULL filters, or a stale window handle; SL_ERROR_BUSY while another dialog is
    open; SL_ERROR_OUT_OF_MEMORY when memory runs out. Main thread. */
SL_API sl_result sl_window_open_file_dialog(sl_window window, const sl_file_dialog_desc* desc, sl_file_dialog_fn fn,
                                            void* user);

SL_EXTERN_C_END

#endif
