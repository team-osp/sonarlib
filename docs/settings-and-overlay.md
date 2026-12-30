# Settings and the overlay

Settings are typed values under dotted keys, declared in `sonar/settings.h`. The library's modules, the kits and the
port register theirs in one store, which a TOML file keeps between runs. The overlay in `sonar/ui.h` is the in-game
sheet that shows them, with pages for saves and statistics and pages the port adds. The headers give each call's
contract.

## Keys

A key is two or more segments of ASCII letters, digits, `_` and `-`, joined by dots. Its first segment is its
namespace: `sonar.` for the library, `port.` for the game's own settings, `kit.` for the kits' options, and `mod.`,
kept for mods. A key is a leaf: once `port.camera.speed` exists, neither `port.camera` nor `port.camera.speed.x` may.

## Registering a setting

```c
static const char* const difficulty_names[] = {"easy", "normal", "hard"};

sl_setting_desc desc = {SL_SIZE(sl_setting_desc)};
desc.key = "port.difficulty";
desc.type = SL_SETTING_CHOICE;
desc.apply = SL_SETTING_APPLY_TICK;
desc.label = "Difficulty";
desc.help = "How hard the enemies hit.";
desc.default_int = 1; /* normal */
desc.choices = difficulty_names;
desc.choice_count = 3;

sl_setting difficulty;
if (sl_settings_register(&desc, &difficulty) != SL_OK)
    return 1;
```

`sl_settings_register` copies the descriptor and returns a handle that stays valid until `sl_shutdown`; settings are
never unregistered. It adopts a value the settings file or a command-line override already holds for the key, so a
port may load the file before it registers. A value that does not fit the setting is logged, and the default stays.
The types are bool, int, float, string and choice; a choice is stored by its name and read as its index. The rest of
the descriptor is for the overlay: labels, help, units and the setting's GPU cost.

### When a change takes effect

Each setting has an apply mode, and until a change applies the getters return the value in effect.

| Apply mode | A change takes effect | For |
|---|---|---|
| `SL_SETTING_APPLY_NOW` | at once | volume, rumble, anything the game does not simulate |
| `SL_SETTING_APPLY_TICK` | at the next tick boundary | anything that changes the simulation, so a replay gives the same ticks |
| `SL_SETTING_APPLY_FRAME` | at the next `sl_window_frame_begin`, with every other frame setting at once | changes that rebuild GPU resources, such as the render scale |

Recordings hold each change to a tick setting at the boundary where it took effect, which is why a setting the
simulation reads must be a tick setting.

## Reading and changing values

```c
const uint32_t level = sl_settings_get_choice(difficulty);
sl_settings_set_choice(difficulty, 2); /* hard, from the next tick */
```

There is a getter and a setter for each type, `sl_settings_set_text` parses text as the setting's type, and
`sl_settings_reset` goes back to the default. A setting's target is its override if it has one, else its stored
value, else its default. Getters and setters may be called from any thread; registering, loading and saving are for
the main thread.

`sl_settings_add_watch` adds a function that runs after each change to any setting's value in effect. It runs on the
thread that applied the change, outside the settings lock, so it may call the getters and setters.

### Hidden, transient and unavailable settings

`SL_SETTING_HIDDEN` keeps a setting out of the overlay, and `SL_SETTING_TRANSIENT` keeps it out of the settings file,
for a value that should last only a session.

A module that cannot honor a setting on this system, such as the renderer on a GPU without a feature an effect needs,
calls `sl_settings_set_available` with 0 and a one-line note. The value stays stored and saved, so a settings file
copied to another computer loses nothing, and the overlay shows the row disabled with the note.
`sl_settings_set_choice_available` does the same for one choice of a choice setting, which stays selectable and is
stored like any other; the renderer marks `sonar.video.shadows`'s and
`sonar.video.reflections`'s `rays` so while there is no scene of rays
([Settings the GPU cannot honor](video-settings.md#settings-the-gpu-cannot-honor)).

### Replays

While input replays a recording, a replay layer sits over the tick settings: each takes the value the recording gives,
or its default where the recording names none. The player's own changes wait, shown pending, and apply at the next
boundary after the replay ends ([Recording and replay](windows-and-input.md#recording-and-replay)).

## The settings file

The settings file is TOML. The library never reads or writes it on its own, and the overlay does not save it: the port
loads it at startup and saves it when it chooses, such as when the program ends, or asks the library to save it as the
values change (below).

```c
sl_settings_error error;
const sl_result loaded = sl_settings_load_file(NULL, &error);
if (loaded == SL_ERROR_INVALID_ARGUMENT && error.line)
    SL_WARN("port", "settings.toml:%u:%u: %s", error.line, error.column, error.message);
/* SL_ERROR_NOT_FOUND is a first run: every setting keeps its default. */

/* ... register settings, bind the library's, run the game ... */

sl_settings_save_file(NULL);
```

`NULL` is `config:settings.toml`, so the file system must be running ([Files and saves](files-and-saves.md)). Loading
replaces every stored value with the file's, and they take effect at once whatever their apply modes, since loading is
for startup. A file that is not valid TOML changes nothing, and `sl_settings_error` gives the line and the reason.
Saving replaces the file atomically.

A port that saves only at its end loses the player's changes to a crash or a kill. `sl_settings_autosave` saves them
as they are made instead, on a thread of the library's own, so no frame waits for the disk: once a change has held the
settle time the port gives with no other, the document is built as `sl_settings_save_file` builds it and
written as it writes it, atomically, and only when it differs from the file's. A slider's drag or a window's resize is
one write when it stops, a change undone before it settles is none, and a run that changes nothing leaves the player's
file as it is. `sl_settings_autosave_stop` writes what is still settling and ends the thread; `sl_shutdown` does the
same before the file system stops. A program that ends without `sl_shutdown` calls `sl_settings_autosave_flush` first,
from any thread, which writes what is still settling and waits for it; a reset (`sl_os_reset`) does so itself before it
launches the program again or ends it.

Only values the player set are written, each table once with its keys in order, so a new default in a later release
reaches every player who never changed that setting:

```ini
[port]
difficulty = "hard"

[sonar.video]
frame_limit = 144
mode = "borderless"
```

Keys the file holds that no code has registered, such as one a later version reads, are kept and written back. The
reader takes a TOML subset: comments, tables, and `key = value` lines of booleans, integers, floats and single-line
strings. Arrays, inline tables, multi-line strings and dates are reported as unsupported with their line.

## Command-line overrides

An override sets a setting for this session only: it is never saved, and a player's change replaces it. The library
does not read the command line; the port passes each assignment it finds:

```c
for (int i = 1; i + 1 < argc; ++i)
    if (strcmp(argv[i], "--set") == 0)
        sl_settings_override(argv[++i]); /* "sonar.video.vsync=false" */
```

An override for a key no code has registered yet is kept and checked when the key is registered.

## The library's settings

The library's modules register their settings when the port binds them, on the main thread after `sl_init`, best after
the settings file is loaded:

| Function | Registers |
|---|---|
| `sl_window_settings_bind` | `sonar.video.*`; see [Video settings](video-settings.md) |
| `sl_audio_settings_bind` | `sonar.audio.volume`, 0 to 100 |
| `sl_input_settings_bind` | `sonar.input.rumble`, 0 to 100 |
| `sl_os_settings_bind` | `sonar.system.*`, the console's language, sound mode, progressive scan, component cable and PAL60 |
| `sl_net_settings_bind` | `sonar.net.hosts`; see [Networking](networking.md#sending-a-games-names-elsewhere) |
| `sl_ui_init` | `sonar.ui.*`; see [the overlay's own settings](#the-overlays-own-settings) |

The console's system settings are tick settings, since games read them as part of the simulation, so
`sl_os_settings_bind` must come before the game boots.

## The overlay

The overlay is a sheet over the game for settings, saves and statistics, laid out by RmlUi. A build with
`SONAR_WITH_UI=OFF` has no overlay and no `sl_ui_*` functions. Every overlay function is for the main thread.

```c
sl_ui_desc ui_desc = {SL_SIZE(sl_ui_desc)};
if (sl_ui_init(&ui_desc) != SL_OK)
    return 1;
```

The overlay starts hidden, and F1 toggles it unless `toggle_key` names another key. With `SL_UI_NO_TOGGLE_KEY` the port
shows it itself with `sl_ui_show`, `sl_ui_hide` or `sl_ui_toggle`. The overlay does not pause the game: a port that
wants a pause calls `sl_clock_pause` and `sl_clock_resume`.

The port calls `sl_ui_frame` once per presented frame, after `sl_render_present` and before `sl_window_present`
([the main loop](windows-and-input.md#the-main-loop)). The GPU sink draws it at the window's own resolution; a window
that presents through its software surface shows none. While the overlay is hidden, a frame builds and allocates
nothing.

On the window system the overlay gets its input from `sl_window_pump`
([How events are routed](windows-and-input.md#how-events-are-routed)). While it is shown it takes every keyboard and
gamepad event and the mouse over its sheet, and neither the game nor recordings see them. A port with a platform layer
of its own passes each event to `sl_ui_handle_event` first and gives the game only those it returns zero for, except
releases, which always reach the game.

### sonarlib's pages

sonarlib adds nine pages to the rail: Picture, Display, Audio and input, Console, Players, Other (every other visible
`sonar.` setting), Saves, Statistics and Classes (the frame's draws by class). The first four stay off the rail while
none of their settings is registered. Players shows input's ports as the game's players, each with its devices, and
every device with its player: Join and Leave move a device, and Swap trades two players' devices (see
[Windows and input](windows-and-input.md)). It is on the rail while input runs. Every change goes through the settings API, so it takes effect by the setting's apply
mode. Undo sets back every setting changed since the overlay opened.

### Port pages

A declarative page lists setting keys, section headers and lines of text, and gets a control for each setting by its
type. A setting may be registered after its page is added; until then its row is empty.

```c
static const sl_ui_item game_items[] = {
    {SL_UI_ITEM_SECTION, "Play"},
    {SL_UI_ITEM_SETTING, "port.difficulty"},
};

sl_ui_page_desc page = {SL_SIZE(sl_ui_page_desc)};
page.title = "Game";
page.items = game_items;
page.item_count = 2;
sl_ui_page game_page;
sl_ui_add_page(&page, &game_page);
```

`sl_ui_set_page_hidden` takes any page off the rail, sonarlib's too. A setting rule changes how the overlay shows one
setting, without changing the setting itself: `SL_UI_SETTING_HIDDEN` shows no row, and `SL_UI_SETTING_LOCKED` shows a
row whose control does nothing, with a note.

```c
const sl_ui_setting_rule rule = {"sonar.video.widescreen", SL_UI_SETTING_LOCKED, "This game draws 4:3 only."};
sl_ui_set_setting_rule(&rule);
```

`sl_ui_open` shows the overlay on a chosen page, for a game menu's "Options" entry. With `SL_UI_OPEN_COMPACT` it shows
only the pages listed, in that order, without the rail:

```c
const sl_ui_page pages[] = {sl_ui_find_page("Picture"), sl_ui_find_page("Audio and input"), game_page};
sl_ui_open_desc open = {SL_SIZE(sl_ui_open_desc)};
open.flags = SL_UI_OPEN_COMPACT;
open.pages = pages;
open.page_count = 3;
sl_ui_open(&open);
```

### Markup pages

A markup page is written by the port each frame it shows, for content a list of settings cannot hold: tables, its own
buttons, toggles and text fields. `sl_ui_add_markup_page` takes a `write` function, which runs once a frame while the
page is shown and calls the `sl_ui_write_*` functions, and an `act` function, which runs when a control is used:

```c
static void write_tools(void* user, sl_ui_writer* w) {
    const port_state* state = user;
    sl_ui_write_section(w, "Tools");
    sl_ui_write_toggle(w, "free-camera", "Free camera", state->free_camera);
    sl_ui_write_button(w, "reload", "Reload textures", NULL);
    sl_ui_write_section_close(w);
}

static void act_tools(void* user, const char* id, const char* value) {
    port_state* state = user;
    if (strcmp(id, "free-camera") == 0)
        state->free_camera = value[0] == '1';
    else if (strcmp(id, "reload") == 0)
        state->reload_requested = 1;
}
```

Both run on the main thread, inside `sl_ui_frame` or `sl_ui_handle_event`, so the port hands what they change to game
code as it hands over any main-thread input. A page written wrong shows "This page could not be drawn" and logs its
first fault once.

### Theme, stylesheet and fonts

`sl_ui_set_theme_token` sets one of the overlay's colors or radii by name, such as `accent` or `radius`.
`sl_ui_set_stylesheet` adds the port's RCSS after sonarlib's, so the port's rule wins a tie; the ids and classes it may
name are listed in `sonar/ui.h`, and anything else may change between versions. The built-in font has Latin script
only, so a game whose save names or pages use another script adds one with `sl_ui_add_font` and
`SL_UI_FONT_FALLBACK`.

### The saves page

`sl_ui_set_save_store` names the save store the Saves page lists. The player exports and imports saves through the
file system, to a path the player types, `user:` and the save's name with `.slsave` unless changed. The port keeps the
store open until it clears it with the zero handle or stops the overlay.

#### Page sections

Kits and ports can attach interactive sections to any built-in page — such as `sl_ui_find_page("Saves")` — with
`sl_ui_add_page_section` (`sl_ui_remove_page_section` to detach). Each section receives a `write` callback using the
same `sl_ui_write_*` primitives as markup pages, an `act` callback for its own isolated control IDs, and
`SL_UI_SECTION_BEFORE` / `order` placement. For example, the GameCube memory card kit (`sonar::kit_card`) registers its
memory card manager as a Saves section (`sl_memcard_ui_register`), and ports can attach game-specific save or transfer
tools beside it without adding game-specific APIs to core UI.

### The overlay's own settings

`sl_ui_init` registers four settings, which the Display page shows.

| Key | Default | Effect |
|---|---|---|
| `sonar.ui.opacity` | `80%` | how opaque the overlay panel's background is (`25%` to `100%`), taking effect immediately |
| `sonar.ui.effects` | on | shadows, gradients, rounded clipping and motion in the sheet; off draws it flat, which costs the GPU less |
| `sonar.ui.hud` | off | frame rates, frame and GPU times and the picture's size in a corner while the overlay is closed |
| `sonar.ui.toasts` | on | a brief note at the bottom of the screen saying what a change did |
