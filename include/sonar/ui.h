// SPDX-License-Identifier: GPL-3.0-or-later
/** @file
   The overlay: sonarlib's in-game UI for settings, statistics and saves, a sheet laid out by RmlUi, which no header
   names. A build without it (SONAR_WITH_UI=OFF) has no ui module and no sl_ui_* symbols.

   Frames. The port calls sl_ui_frame once per presented frame on the main thread, after sl_render_present and
   before sl_window_present. It builds the overlay's UI and hands the result to the overlay's renderer, a
   presentation layer of its own beside the render module. With the GPU sink, each window's present then draws
   the overlay over the game's letterboxed frame, at the window's own resolution; a window presenting through its
   software surface shows no overlay. While the overlay is hidden a frame builds nothing and allocates nothing.

   Pages. The overlay shows one page at a time, chosen from the rail at its left. sonarlib adds nine: "Picture",
   "Display", "Audio and input" and "Console" (sonarlib's settings in its own layout of sections and order, each page
   left off the rail while none of its settings is registered), "Players" (input's ports as the game's players, with
   their devices: a device joins or leaves, and players swap; on the rail while input runs), "Other" (every other
   visible sonar.* setting, by its key's second part), "Saves" (the save store the port names), "Statistics"
   (presented frames, renderer counters, snaps, heaps) and "Classes" (the scene's draws by class). Ports add their
   own: a declarative page lists setting keys, with section headers and lines of text, and gets a control per setting
   by its type. Settings marked SL_SETTING_HIDDEN are never shown, and a setting the system cannot carry (settings.h,
   sl_settings_set_available) shows as a locked one does, with its note. Settings that change the simulation
   (SL_SETTING_APPLY_TICK) are marked, and a pending change shows its target value until it applies. Every change
   goes through the settings API, so it applies when the setting's apply mode says, and applies as it is made: Undo
   sets every setting changed since the overlay opened back, and Reset page sets the page's to their defaults.

   Input. While the overlay is shown it takes every keyboard and gamepad event and the mouse events over its
   sheet; hidden, it takes only its toggle key. Keys and the gamepad move between the page's rows and change them
   (arrows or D-pad, Return or South, Q and E or the shoulders for pages, Escape or East back), the mouse clicks
   and drags them, and a field takes text. An event the overlay takes must not reach the game: not sl_input,
   its recording or a replay. Releases are the exception: every release reaches the game too, so a key held when
   the overlay opened is let go; and when the overlay starts taking gamepad input, the game gets centered axes.
   On the window system (window.h) this is done for the port: sl_ui_init installs the overlay in sl_window_pump,
   which hands it keys, text, the pointer, the wheel, mouse buttons, gamepads and focus before input, by these
   rules (window.h, Events), and sl_ui_shutdown takes it out. A port with a platform layer of its own routes its
   events through sl_ui_handle_event before the game sees them, by the same rules.

   Errors. While the overlay is stopped, every call that returns sl_result except sl_ui_init returns
   SL_ERROR_NOT_INITIALIZED, and the queries return 0 or the zero handle.

   Threads. Every function here is for the main thread. */
#ifndef SONAR_UI_H
#define SONAR_UI_H

#include <sonar/save.h>
#include <sonar/input.h>
#include <sonar/sonar.h>
#include <sonar/window.h>

SL_EXTERN_C_BEGIN

/** Most pages at once, sonarlib's nine included. */
#define SL_UI_MAX_PAGES 32
/** Most items a declarative page lists. */
#define SL_UI_MAX_PAGE_ITEMS 256
/** Most extension sections attached across all pages at once. */
#define SL_UI_MAX_PAGE_SECTIONS 32
/** Longest page title, including the terminating NUL. */
#define SL_UI_TITLE_SIZE 64
/** The toggle key unless the port names another: F1 (input.h). */
#define SL_UI_DEFAULT_TOGGLE_KEY ((uint32_t)SL_INPUT_KEY_F1)

/** A page on the overlay's rail: sl_ui_add_page and sl_ui_add_markup_page make one, sl_ui_find_page finds any,
    and sl_ui_remove_page or sl_ui_shutdown frees one the port added. A zero id names none. */
typedef struct sl_ui_page {
    uint32_t id; /**< the page's number; 0 for none */
} sl_ui_page;

/** An extension section attached to an overlay page by sl_ui_add_page_section, removed by sl_ui_remove_page_section
    or sl_ui_shutdown. A zero id names none. */
typedef struct sl_ui_section {
    uint32_t id; /**< the section's number; 0 for none */
} sl_ui_section;

/** @name sl_ui_desc.flags */
/** @{ */
#define SL_UI_NO_TOGGLE_KEY 0x1u /**< no key toggles the overlay; the port calls sl_ui_toggle */
/** @} */

/** How sl_ui_init starts the overlay. A zeroed field means its documented default. */
typedef struct sl_ui_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_desc); /**< in C: SL_SIZE(sl_ui_desc) */
    uint32_t toggle_key; /**< USB HID usage, below SL_INPUT_KEY_COUNT; 0 means SL_UI_DEFAULT_TOGGLE_KEY */
    uint32_t flags;      /**< SL_UI_NO_TOGGLE_KEY or 0 */
} sl_ui_desc;

/** Starts the overlay, hidden, with sonarlib's pages. NULL means every default. SL_ERROR_NOT_INITIALIZED before
    sl_init; SL_ERROR_ALREADY_INITIALIZED while started; SL_ERROR_INVALID_ARGUMENT for an unknown flag or a
    toggle_key at or above SL_INPUT_KEY_COUNT; SL_ERROR_OUT_OF_MEMORY when memory runs out. Main thread. */
SL_API sl_result sl_ui_init(const sl_ui_desc* desc);
/** Stops the overlay and forgets its pages; does nothing while stopped. sl_shutdown does this too, before it stops
    the renderer. Main thread. */
SL_API void sl_ui_shutdown(void);
/** Nonzero between sl_ui_init and sl_ui_shutdown. Main thread. */
SL_API int sl_ui_is_initialized(void);

/** @name Showing the overlay */
/** @{ */
/** Shows the overlay, hides it, or toggles it between the two. Hiding it drops a field's unfinished edit, closes
    an open list and ends a drag. SL_ERROR_NOT_INITIALIZED while stopped. Main thread. */
SL_API sl_result sl_ui_show(void);
SL_API sl_result sl_ui_hide(void);
SL_API sl_result sl_ui_toggle(void);
/** @} */
/** Nonzero while shown; 0 while stopped. Main thread. */
SL_API int sl_ui_is_visible(void);

/* ---- Frames ---- */

/** What sl_ui_frame builds a frame for. A zeroed field means its documented default. */
typedef struct sl_ui_frame_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_frame_desc); /**< in C: SL_SIZE(sl_ui_frame_desc) */
    float delta_seconds;                                 /**< since the last sl_ui_frame; 0 or less means 1/60 */
    /** The viewport's width, in the units mouse positions use: the window's screen coordinates. 0 means the
        window's width (sl_window_info.width), and is an error without a window. */
    uint32_t width;
    uint32_t height; /**< the viewport's height, as width; 0 means the window's height (sl_window_info.height) */
    /** Pixels per viewport unit; 0 or less means the window's pixel density, or 1 without a window. */
    float framebuffer_scale;
    /** The window the overlay is drawn over, whose presented frames the statistics page shows; the zero handle
        names none. */
    sl_window window;
} sl_ui_frame_desc;

/** Builds this presented frame's overlay from the events handled since the last frame and hands it to the
    overlay's renderer. SL_ERROR_INVALID_ARGUMENT for a NULL desc or a zero size with no window that exists to take
    it from, SL_ERROR_NOT_INITIALIZED while stopped, SL_ERROR_OUT_OF_MEMORY when building or drawing the overlay
    runs out of memory. Allocates nothing while the overlay is hidden; shown, RmlUi allocates as the page's elements
    change. Main thread. */
SL_API sl_result sl_ui_frame(const sl_ui_frame_desc* desc);

/* ---- Input ---- */

/** What an sl_ui_event reports, and which of its fields count. */
typedef enum sl_ui_event_type {
    SL_UI_EVENT_KEY = 1,            /**< code: USB HID usage (input.h); down */
    SL_UI_EVENT_TEXT = 2,           /**< text: UTF-8 the keyboard typed */
    SL_UI_EVENT_MOUSE_MOVE = 3,     /**< x, y: the pointer in viewport units, from the top left */
    SL_UI_EVENT_MOUSE_BUTTON = 4,   /**< code: 0 left, 1 right, 2 middle; down */
    SL_UI_EVENT_MOUSE_WHEEL = 5,    /**< x, y: steps, positive left and up */
    SL_UI_EVENT_GAMEPAD_BUTTON = 6, /**< code: sl_input_gamepad_button (input.h); down */
    SL_UI_EVENT_GAMEPAD_AXIS = 7,   /**< code: sl_input_gamepad_axis (input.h); x: -1 to 1, triggers 0 to 1 */
    SL_UI_EVENT_FOCUS = 8,          /**< down: nonzero when the window gained focus, zero when it lost it */
    SL_UI_EVENT_DROP_FILE = 9       /**< text: UTF-8 host path of a file or folder dropped onto the window */
} sl_ui_event_type;

/** One input event for sl_ui_handle_event; its type says which fields count. */
typedef struct sl_ui_event {
    sl_ui_event_type type; /**< what happened */
    uint32_t code;         /**< KEY, MOUSE_BUTTON, GAMEPAD_BUTTON, GAMEPAD_AXIS: which key, button or axis */
    int32_t down;          /**< KEY and the buttons: nonzero pressed, zero released; FOCUS: nonzero gained */
    float x;               /**< MOUSE_MOVE: the pointer's x; MOUSE_WHEEL: steps left; GAMEPAD_AXIS: the value */
    float y;               /**< MOUSE_MOVE: the pointer's y; MOUSE_WHEEL: steps up */
    const char* text;      /**< TEXT: NUL-terminated, read during the call only */
} sl_ui_event;

/** Hands one input event to the overlay. Returns nonzero when the overlay took it: the port must not pass it to
    the game (see Input above). Returns zero for a NULL event and while stopped. Main thread. */
SL_API int sl_ui_handle_event(const sl_ui_event* event);

/** @name sl_ui_wants_input result bits */
/** @{ */
#define SL_UI_WANTS_KEYBOARD 0x1u /**< keys and text */
#define SL_UI_WANTS_MOUSE 0x2u    /**< the mouse: while the pointer is over the sheet, or a list or drag is open */
#define SL_UI_WANTS_GAMEPAD 0x4u  /**< gamepad buttons and axes */
/** @} */

/** What the overlay takes as of the last frame, for routers that decide by device rather than by event. 0 while
    hidden or stopped. Main thread. */
SL_API uint32_t sl_ui_wants_input(void);

/* ---- Pages ---- */

/** What a declarative page's item shows. */
typedef enum sl_ui_item_type {
    SL_UI_ITEM_SETTING = 0, /**< text: a setting's key; a control by its type, or nothing while it is not registered */
    SL_UI_ITEM_SECTION = 1, /**< text: a section header */
    SL_UI_ITEM_TEXT = 2     /**< text: a line of text */
} sl_ui_item_type;

/** One item of a declarative page. */
typedef struct sl_ui_item {
    sl_ui_item_type type; /**< what it shows */
    const char* text;     /**< required */
} sl_ui_item;

/** A declarative page for sl_ui_add_page: a list of settings' rows, section headers and lines of text. */
typedef struct sl_ui_page_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_page_desc); /**< in C: SL_SIZE(sl_ui_page_desc) */
    const char* title;       /**< required: the page's name on the rail, at most SL_UI_TITLE_SIZE - 1 bytes */
    const sl_ui_item* items; /**< item_count items, in order; may be NULL when item_count is 0 */
    uint32_t item_count;     /**< at most SL_UI_MAX_PAGE_ITEMS */
    const char* lede;        /**< the line under its title; NULL: none */
} sl_ui_page_desc;

/** Adds a declarative page after the existing ones, and puts its handle in *out when out is not NULL. The title,
    items and lede are copied; a setting may be registered after its page is added. SL_ERROR_INVALID_ARGUMENT for
    a NULL desc, a missing, empty or too long title, more than SL_UI_MAX_PAGE_ITEMS items, NULL items with a nonzero
    item_count, or an item with NULL text or an unknown type; SL_ERROR_BUSY when SL_UI_MAX_PAGES exist or inside a
    markup page's callbacks; SL_ERROR_OUT_OF_MEMORY when memory runs out. Main thread. */
SL_API sl_result sl_ui_add_page(const sl_ui_page_desc* desc, sl_ui_page* out);
/** Removes a page the port added; the rail drops it at the next frame. SL_ERROR_INVALID_ARGUMENT for sonarlib's
    pages and invalid handles; SL_ERROR_BUSY inside a markup page's callbacks. Main thread. */
SL_API sl_result sl_ui_remove_page(sl_ui_page page);
/** The first page with this title, or the zero handle, also for a NULL title. sonarlib's are "Picture", "Display",
    "Audio and input", "Console", "Other", "Saves", "Statistics" and "Classes". Main thread. */
SL_API sl_ui_page sl_ui_find_page(const char* title);
/** Makes the page the one shown, from the next frame. SL_ERROR_INVALID_ARGUMENT for an invalid or hidden page, and
    for a page the compact sheet does not list while it shows. Main thread. */
SL_API sl_result sl_ui_select_page(sl_ui_page page);

/** The store the save manager lists, exports from and imports to; the zero handle clears it. The port keeps the
    store open until it clears it or stops the overlay. Exports and imports go through the file system (fs.h), to a
    virtual path the player types: "user:<save>.slsave" unless changed. SL_ERROR_NOT_INITIALIZED while stopped.
    Main thread. */
SL_API sl_result sl_ui_set_save_store(sl_save_store store);

/** Called on the main thread when the overlay's Saves page modifies a save in `store` (import, backup restore, or
    remove), so kits such as kits/card can reload any live memory card backed by that save. */
typedef void (*sl_ui_save_change_fn)(void* user, sl_save_store store, const char* name);

/** Registers or clears (`fn == NULL`) the callback notified when the overlay's Saves page imports, restores a backup
    of, or removes a save. SL_ERROR_NOT_INITIALIZED while stopped. Main thread. */
SL_API sl_result sl_ui_set_save_change_callback(sl_ui_save_change_fn fn, void* user);

/** Shows a short toast notice at the bottom of the screen when Notices (`sonar.ui.toasts`) are enabled, whether the
    overlay sheet is open or closed. Does nothing for a NULL or empty string. SL_ERROR_NOT_INITIALIZED while stopped.
    Main thread. */
SL_API sl_result sl_ui_notify(const char* text, int warn);

/* ---- A port's control of the overlay ----

   Each call below needs sl_ui_init (SL_ERROR_NOT_INITIALIZED otherwise), copies what it is given and is forgotten
   at sl_ui_shutdown. A call allocates when it is made; hidden, the overlay still allocates nothing. Main thread. */

/** Takes any page off the rail, sonarlib's or the port's (nonzero), or puts it back (zero). A hidden page shows
    nowhere; when the page shown is hidden, the next page on the rail shows. SL_ERROR_INVALID_ARGUMENT for an invalid
    handle. Main thread. */
SL_API sl_result sl_ui_set_page_hidden(sl_ui_page page, int hidden);

/** Longest note of a setting's rule, including the terminating NUL. */
#define SL_UI_NOTE_SIZE 256
/** Most keys with a rule at once. */
#define SL_UI_MAX_SETTING_RULES 256

/** @name sl_ui_setting_rule.flags */
/** @{ */
#define SL_UI_SETTING_HIDDEN 0x1u /**< the overlay shows no row for it */
#define SL_UI_SETTING_LOCKED 0x2u /**< a row, marked, whose control changes nothing */
/** @} */

/** The overlay's rule for one setting's key, for sl_ui_set_setting_rule: no row, or a locked one. */
typedef struct sl_ui_setting_rule {
    const char* key;  /**< required: a setting's key, registered or not yet */
    uint32_t flags;   /**< SL_UI_SETTING_*; 0 removes the key's rule */
    const char* note; /**< LOCKED: why, shown in its details; NULL: "Set by this port" */
} sl_ui_setting_rule;

/** Sets the overlay's rule for one setting's key. A rule is the overlay's alone: the settings API, settings.toml, the
    command line and replays still change the setting, and a setting another one changes (a preset's) still changes.
    SL_ERROR_INVALID_ARGUMENT for a NULL rule, an empty or too long key or note, an unknown flag, and HIDDEN with
    LOCKED; SL_ERROR_BUSY past SL_UI_MAX_SETTING_RULES keys; SL_ERROR_OUT_OF_MEMORY when memory runs out. Main
    thread. */
SL_API sl_result sl_ui_set_setting_rule(const sl_ui_setting_rule* rule);

/** Sets one of the theme's tokens, by its name without the dashes; a NULL value gives sonarlib's back. Colors, as
    `#rgb`, `#rrggbb` or `#rrggbbaa`: accent, accent-ink, accent-soft, sheet, raise, raise-2, line, fg, fg-2, fg-3,
    warn, warn-soft, good, bad, well. Lengths, a number and "dp": radius, radius-box, radius-nav, radius-mark.
    accent-soft and warn-soft follow accent and warn, and the smaller radii follow radius, until set themselves.
    SL_ERROR_INVALID_ARGUMENT for a NULL or unknown name or a value not of its kind; SL_ERROR_OUT_OF_MEMORY when
    memory runs out. Main thread. */
SL_API sl_result sl_ui_set_theme_token(const char* name, const char* value);

/** Longest port stylesheet, in bytes. */
#define SL_UI_STYLESHEET_MAX_LEN 65536

/** Sets the port's RCSS, after sonarlib's stylesheet and the tokens, so a rule of the port's wins a tie; NULL or ""
    clears it. Parsed in the call: SL_ERROR_INVALID_ARGUMENT, the sheet before kept, for one RmlUi reports a fault
    in, one that would read a file, or one longer than SL_UI_STYLESHEET_MAX_LEN bytes; SL_ERROR_OUT_OF_MEMORY when
    memory runs out. A port's sheet may name the ids sheet, rail, brand, brand-mark, brand-name, page, page-title,
    page-lede, page-body, details, foot, osk and port-hud; the classes compact (on `#sheet`), plain (on body, with the
    effects off), nav, current, navlabel, section, rows, row, focus, locked, tag, btn, toggle, seg, sel, slider, field
    and cost-*; and what its markup pages write. Anything else is sonarlib's to change. Main thread. */
SL_API sl_result sl_ui_set_stylesheet(const char* rcss);

/** Longest port HUD markup string, in bytes. */
#define SL_UI_HUD_MAX_LEN 32768

/** Sets the port's HUD markup shown in `#port-hud` while the overlay sheet is closed; NULL or "" hides it. Styled by
    the port's stylesheet (sl_ui_set_stylesheet), rendered at the window's native resolution without taking input.
    Allocates nothing in sl_ui_frame while empty. SL_ERROR_NOT_INITIALIZED while stopped; SL_ERROR_INVALID_ARGUMENT
    when longer than SL_UI_HUD_MAX_LEN bytes; SL_ERROR_OUT_OF_MEMORY when memory runs out. Main thread. */
SL_API sl_result sl_ui_set_hud(const char* rml);

/** Copies UTF-8 text to the system clipboard and the overlay's own clipboard; NULL writes an empty string.
    SL_ERROR_NOT_INITIALIZED while stopped. Main thread. */
SL_API sl_result sl_ui_set_clipboard(const char* text);

/** Reads UTF-8 text from the system clipboard (or the overlay's own when none is available) into `out`,
    NUL-terminated and truncated to `capacity - 1` bytes. SL_ERROR_NOT_INITIALIZED while stopped;
    SL_ERROR_INVALID_ARGUMENT for NULL `out` or zero `capacity`. Main thread. */
SL_API sl_result sl_ui_get_clipboard(char* out, size_t capacity);

/** @name sl_ui_font_desc.flags */
/** @{ */
#define SL_UI_FONT_FALLBACK 0x1u /**< drawn for the characters the overlay's other fonts lack */
/** @} */

/** A font face for sl_ui_add_font. A zeroed field means its documented default. */
typedef struct sl_ui_font_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_font_desc); /**< in C: SL_SIZE(sl_ui_font_desc) */
    const void* data;                                   /**< required: a TrueType or OpenType file's bytes, copied */
    size_t size;                                        /**< their count, nonzero */
    const char* family;                                 /**< the name a stylesheet gives it; NULL or "": the file's
                                                             own */
    uint32_t weight;                                    /**< 1 to 1000; 0: the file's own (a variable font's: each) */
    uint32_t flags;                                     /**< SL_UI_FONT_* */
} sl_ui_font_desc;

/** Adds a font face, for the port's stylesheet and markup pages to name by its family, or with SL_UI_FONT_FALLBACK
    for every character the overlay's own fonts lack. Its text font has Latin script alone, so a game whose text is
    in another (its save names, a port's pages) adds a fallback font that has it. A face stays until sl_ui_shutdown.
    SL_ERROR_INVALID_ARGUMENT for a NULL desc or data, a zero size, a weight above 1000, an unknown flag and bytes
    RmlUi does not read as a font; SL_ERROR_BUSY inside a markup page's callbacks; SL_ERROR_OUT_OF_MEMORY when
    memory runs out. Main thread. */
SL_API sl_result sl_ui_add_font(const sl_ui_font_desc* desc);

/** @name sl_ui_open_desc.flags */
/** @{ */
#define SL_UI_OPEN_COMPACT 0x1u /**< the compact sheet: the pages listed, without the rail */
/** @} */

/** How sl_ui_open shows the overlay. A zeroed field means its documented default. */
typedef struct sl_ui_open_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_open_desc); /**< in C: SL_SIZE(sl_ui_open_desc) */
    sl_ui_page page;         /**< the page shown first; zero: the first listed, or the page shown last */
    uint32_t flags;          /**< SL_UI_OPEN_* */
    const sl_ui_page* pages; /**< COMPACT: the pages, in this order; NULL: the port's own, in the rail's order */
    uint32_t page_count;     /**< at most SL_UI_MAX_PAGES */
} sl_ui_open_desc;

/** Shows the overlay from a game's own menu; NULL does what sl_ui_show does. The compact sheet lasts until the
    overlay is hidden. Open while shown, it changes what shows and keeps what Undo sets back.
    SL_ERROR_INVALID_ARGUMENT for an unknown flag, a list with an invalid, hidden or repeated page, pages without
    COMPACT, pages NULL with a nonzero page_count or the reverse, a page_count above SL_UI_MAX_PAGES, an invalid,
    hidden or unlisted first page, and a compact sheet with no page to show. Main thread. */
SL_API sl_result sl_ui_open(const sl_ui_open_desc* desc);

/* ---- Markup pages ---- */

/** The frame's page being written, which the sl_ui_write_* calls write to; valid during its write callback alone.
    Ids are the port's, letters, digits, '-' and '_', at most SL_UI_WRITER_ID_MAX_LEN bytes, unique in the page, or
    NULL for none; each is written as "port-<id>". A page written wrong shows "This page could not be drawn", and
    its first fault goes to the log once. After a fault, and outside the write callback, the calls do nothing. */
typedef struct sl_ui_writer sl_ui_writer;

/** A page the port writes itself, for sl_ui_add_markup_page. */
typedef struct sl_ui_markup_page_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_markup_page_desc);   /**< in C: SL_SIZE(sl_ui_markup_page_desc) */
    const char* title;                                           /**< required, at most SL_UI_TITLE_SIZE - 1 bytes */
    const char* lede;                                            /**< the line under the title; NULL: none */
    void (*write)(void* user, sl_ui_writer* writer);             /**< required */
    void (*act)(void* user, const char* id, const char* value);  /**< a button or toggle the page wrote */
    void (*field)(void* user, const char* id, const char* text); /**< a field's text, given */
    /** Passed to write, act and field as their first argument. */
    void* user;
} sl_ui_markup_page_desc;

/** Adds a page the port writes itself each frame it shows, in the rail's port group after the pages added before
    it. write is called only while the overlay shows and the page is the one shown, once a frame. The callbacks are
    called from sl_ui_frame and sl_ui_handle_event; inside them the calls that add or remove pages return
    SL_ERROR_BUSY. Puts its handle in *out when out is not NULL; the title and lede are copied.
    SL_ERROR_INVALID_ARGUMENT for a NULL desc or write and a missing, empty or too long title; SL_ERROR_BUSY when
    SL_UI_MAX_PAGES exist; SL_ERROR_OUT_OF_MEMORY when memory runs out. sl_ui_remove_page removes it. Main
    thread. */
SL_API sl_result sl_ui_add_markup_page(const sl_ui_markup_page_desc* desc, sl_ui_page* out);

/** @name sl_ui_section_desc.flags */
/** @{ */
#define SL_UI_SECTION_BEFORE 0x1u  /**< place before the page's own sections (default: after) */
#define SL_UI_SECTION_REPLACE 0x2u /**< hide the page's built-in body while this section is attached */
/** @} */

/** A markup section attached to an existing page, for sl_ui_add_page_section. */
typedef struct sl_ui_section_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_section_desc); /**< in C: SL_SIZE(sl_ui_section_desc) */
    uint32_t flags;                                        /**< SL_UI_SECTION_* */
    int32_t order; /**< ascending sort key among sibling sections on the same side; ties keep registration order */
    /** Required. Writes the section's markup each frame the target page shows; `opened` is nonzero on the first frame
        the page shows after being closed or switched to. */
    void (*write)(void* user, sl_ui_writer* writer, int opened);
    void (*act)(void* user, const char* id, const char* value);  /**< a button, stop or toggle the section wrote */
    void (*field)(void* user, const char* id, const char* text); /**< a field's text, committed */
    /** Passed to write, act and field as their first argument. */
    void* user;
} sl_ui_section_desc;

/** Attaches a markup section to an existing overlay page (built-in or port-added), putting its handle in *out when
    out is not NULL. Sections attached with SL_UI_SECTION_BEFORE draw before the page's own body and sections without
    it draw after, sorted by ascending `order` and then registration order. Each section has its own id namespace, so
    multiple kits and ports can extend the same page (such as "Saves") without colliding. The callbacks are called
    from sl_ui_frame and sl_ui_handle_event; inside them calls that add or remove pages or sections return
    SL_ERROR_BUSY. SL_ERROR_INVALID_ARGUMENT for an invalid page, NULL desc or write, or unknown flags; SL_ERROR_BUSY
    when SL_UI_MAX_PAGE_SECTIONS exist or inside a callback; SL_ERROR_OUT_OF_MEMORY when memory runs out. Main
    thread. */
SL_API sl_result sl_ui_add_page_section(sl_ui_page page, const sl_ui_section_desc* desc, sl_ui_section* out);
/** Removes an attached page section; does not affect the page itself. SL_ERROR_INVALID_ARGUMENT for an invalid
    handle; SL_ERROR_BUSY inside a markup page or section callback. Main thread. */
SL_API sl_result sl_ui_remove_page_section(sl_ui_section section);

/** Longest id a markup page gives an element or control, in bytes. */
#define SL_UI_WRITER_ID_MAX_LEN 40
/** Longest value a markup page gives a button (sl_ui_write_button), in bytes. */
#define SL_UI_WRITER_VALUE_MAX_LEN 63
/** Longest text a markup page writes into a field (sl_ui_write_field), in bytes. */
#define SL_UI_WRITER_TEXT_MAX_LEN 1023

/** Opens a container element, which holds what is written until its sl_ui_write_close. `tag` is one of div, p,
    h1, h2, h3, span, em, b, table, tr, td, th, thead and tbody, and any other is a fault; `id` is the element's id
    and `cls` its classes, each NULL for none. Main thread, inside the page's write callback. */
SL_API void sl_ui_write_open(sl_ui_writer* writer, const char* tag, const char* id, const char* cls);
/** Closes the container the last sl_ui_write_open opened. A close with nothing open, or where a section's end
    belongs, is a fault. Main thread, inside the page's write callback. */
SL_API void sl_ui_write_close(sl_ui_writer* writer);
/** Writes a leaf element, whose content is the text and markup written up to the next element; `tag`, `id` and
    `cls` as sl_ui_write_open takes them. Main thread, inside the page's write callback. */
SL_API void sl_ui_write_leaf(sl_ui_writer* writer, const char* tag, const char* id, const char* cls);
/** Writes text, escaped, into the current leaf; outside a leaf it is a fault, and NULL writes nothing. Main
    thread, inside the page's write callback. */
SL_API void sl_ui_write_text(sl_ui_writer* writer, const char* text);
/** Writes RML as it is into the current leaf; outside a leaf it is a fault, and NULL writes nothing. Main thread,
    inside the page's write callback. */
SL_API void sl_ui_write_markup(sl_ui_writer* writer, const char* rml);
/** Opens a section in the sheet's look, its header `title` (NULL or "": none) and its box of rows, until its
    sl_ui_write_section_close. Main thread, inside the page's write callback. */
SL_API void sl_ui_write_section(sl_ui_writer* writer, const char* title);
/** Ends the section the last sl_ui_write_section opened. An end with no section open, or where a close belongs,
    is a fault. Main thread, inside the page's write callback. */
SL_API void sl_ui_write_section_close(sl_ui_writer* writer);
/** Writes the setting's row, as on a declarative page, with its rules; nothing for a NULL key or while the setting
    is not registered. Main thread, inside the page's write callback. */
SL_API void sl_ui_write_setting(sl_ui_writer* writer, const char* key);
/** Writes a button row of the page's own, a stop the keys and gamepad move to, named `label` (NULL: no name).
    Pressed, it calls the page's act with `id` and `value` (NULL: ""), which is at most SL_UI_WRITER_VALUE_MAX_LEN
    bytes. A control without an id is a fault. Main thread, inside the page's write callback. */
SL_API void sl_ui_write_button(sl_ui_writer* writer, const char* id, const char* label, const char* value);
/** Writes a toggle row of the page's own, a stop the keys and gamepad move to, named `label` (NULL: no name) and
    shown on while `on` is nonzero. Changed, it calls the page's act with `id` and "1" or "0", the value asked for.
    A control without an id is a fault. Main thread, inside the page's write callback. */
SL_API void sl_ui_write_toggle(sl_ui_writer* writer, const char* id, const char* label, int on);
/** Writes a text field row of the page's own, a stop the keys and gamepad move to, named `label` (NULL: no name)
    and holding `text` (NULL: ""), at most SL_UI_WRITER_TEXT_MAX_LEN bytes. When it loses the focus or Return is
    pressed, it calls the page's field with `id` and the text. A control without an id is a fault. Main thread,
    inside the page's write callback. */
SL_API void sl_ui_write_field(sl_ui_writer* writer, const char* id, const char* label, const char* text);
/** Writes a focusable, clickable leaf stop of tag `tag` (same allowed tags as sl_ui_write_open), id `id` (required),
    classes `cls` (NULL for none), and action payload `value` (NULL: "", at most SL_UI_WRITER_VALUE_MAX_LEN bytes).
    Like sl_ui_write_leaf, content written immediately after via sl_ui_write_text, sl_ui_write_markup, or
    sl_ui_write_inline_button goes inside this stop; pressing Return or clicking calls `act(user, id, value)`. Main
    thread, inside a write callback. */
SL_API void sl_ui_write_stop(sl_ui_writer* writer, const char* tag, const char* id, const char* cls, const char* value);
/** Writes a small inline action button (`<span class="btn small ...">`) inside the current leaf or stop, with unique
    control `id` (required), visible text `label` (NULL: ""), action payload `value` (NULL: "", at most
    SL_UI_WRITER_VALUE_MAX_LEN bytes), and optional extra CSS classes `cls` (NULL: none). Clicking calls
    `act(user, id, value)`. Outside a leaf or without an id it is a fault. Main thread, inside a write callback. */
SL_API void sl_ui_write_inline_button(sl_ui_writer* writer, const char* id, const char* label, const char* value,
                                      const char* cls);

/* ---- Drag-and-drop handlers ---- */

/** A handle to a drag-and-drop handler registered by sl_ui_add_drop_handler. A zero id names none. */
typedef struct sl_ui_drop_handler {
    uint32_t id; /**< the handler's number; 0 for none */
} sl_ui_drop_handler;

/** Most choices a single drop handler may offer for one dropped path. */
#define SL_UI_DROP_MAX_OPTIONS 4
/** Most drag-and-drop handlers registered at once. */
#define SL_UI_MAX_DROP_HANDLERS 16

/** One action choice offered to the player in the overlay's dropped-item prompt. */
typedef struct sl_ui_drop_option {
    const char* id;    /**< action id passed back to invoke (at most 31 bytes) */
    const char* label; /**< button label shown to the player (at most 63 bytes) */
    int32_t primary;   /**< nonzero to style as the primary suggested action */
} sl_ui_drop_option;

/** Offer filled by a drop handler's inspect callback for one dropped file or folder. */
typedef struct sl_ui_drop_offer {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_drop_offer); /**< in C: SL_SIZE(sl_ui_drop_offer) */
    const char* summary;                                 /**< optional short description of the detected format */
    sl_ui_drop_option options[SL_UI_DROP_MAX_OPTIONS];   /**< choices offered to the player */
    uint32_t option_count; /**< number of valid entries in options (0: this handler does not apply) */
} sl_ui_drop_offer;

/** Describes a drag-and-drop handler for sl_ui_add_drop_handler. */
typedef struct sl_ui_drop_handler_desc {
    uint32_t struct_size SL_SIZE_INIT(sl_ui_drop_handler_desc); /**< in C: SL_SIZE(sl_ui_drop_handler_desc) */
    int32_t order; /**< ascending priority order; ties keep registration order */
    /** Required. Inspects a dropped host `path` (`is_directory` nonzero for a folder) without modifying any files,
        and fills `offer` with any actions the player may choose. */
    void (*inspect)(void* user, const char* path, int is_directory, sl_ui_drop_offer* offer);
    /** Required. Runs the action `option_id` the player explicitly chose for `path`. */
    void (*invoke)(void* user, const char* path, const char* option_id);
    void* user; /**< passed to inspect and invoke as their first argument */
} sl_ui_drop_handler_desc;

/** Registers a drag-and-drop handler for files or folders dropped onto the window. When the player drops an item,
    the overlay inspects it without modifying anything and asks the player which offered action to perform.
    SL_ERROR_NOT_INITIALIZED while stopped; SL_ERROR_INVALID_ARGUMENT for NULL desc, inspect or invoke; SL_ERROR_BUSY
    when SL_UI_MAX_DROP_HANDLERS exist or inside a callback; SL_ERROR_OUT_OF_MEMORY when memory runs out.
    Main thread. */
SL_API sl_result sl_ui_add_drop_handler(const sl_ui_drop_handler_desc* desc, sl_ui_drop_handler* out);
/** Removes a registered drag-and-drop handler. SL_ERROR_NOT_INITIALIZED while stopped; SL_ERROR_INVALID_ARGUMENT for
    an invalid handle; SL_ERROR_BUSY inside a callback. Main thread. */
SL_API sl_result sl_ui_remove_drop_handler(sl_ui_drop_handler handler);

SL_EXTERN_C_END

#endif
