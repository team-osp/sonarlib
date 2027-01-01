// SPDX-License-Identifier: GPL-3.0-or-later
// The platform backend on SDL3.
#include "platform/platform.hpp"

#include <sonar/base/memory.hpp>
#include <sonar/base/string.hpp>
#include <sonar/hash.h>
#include <sonar/log.h>
#include <sonar/time.h>

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstring>

namespace sonar::platform {
namespace {

constexpr const char* log_module = "platform";

// The keyboard and the mouse as devices: above every SDL joystick id, which is 32-bit.
constexpr uint64_t keyboard_device = (uint64_t{1} << 32) | 1;
constexpr uint64_t mouse_device = (uint64_t{1} << 32) | 2;

// The window property holding the surface last cleared.
constexpr const char* surface_property = "sonar.cleared_surface";

constexpr uint32_t max_gamepads = 16;
// SDL_RumbleGamepad lasts at most 0xFFFF ms; a running motor is renewed well before that.
constexpr uint32_t rumble_duration_ms = 0xFFFF;
constexpr uint64_t rumble_renew_ns = 30'000'000'000;

struct Gamepad {
    SDL_JoystickID id = 0;
    SDL_Gamepad* pad = nullptr;
    uint16_t motor = 0;         // the strength both motors run at; 0 stopped
    uint64_t rumble_sdl_ns = 0; // when the running rumble was issued, on SDL's clock
    bool gamecube = false;      // SDL's GameCube type: its motor coasts or brakes (rumble)
    bool coasting = false;      // stopped by a soft stop
};

// A joystick SDL has no gamepad mapping for, open so its inputs come through for the player to map it.
struct Joystick {
    SDL_JoystickID id = 0;
    SDL_Joystick* joystick = nullptr;
};

struct DropEntry {
    uint32_t window = 0;
    char path[1024] = {};
};

constexpr uint32_t max_drops = 16;

struct State {
    bool video = false;
    bool gamepads = false;
    bool announced = false; // the keyboard and the mouse were added
    bool placed = false;    // the video driver reports where windows are: not Wayland's, whose desktop never says
    Gamepad pads[max_gamepads];
    Joystick sticks[max_gamepads];
    DropEntry drops[max_drops];
    uint32_t drop_head = 0;
    uint32_t drop_count = 0;
};

State g_state;

Gamepad* find_pad(uint64_t device) {
    if (device == 0 || device > UINT32_MAX)
        return nullptr;
    for (Gamepad& pad : g_state.pads)
        if (pad.pad && pad.id == static_cast<SDL_JoystickID>(device))
            return &pad;
    return nullptr;
}

Joystick* find_stick(uint64_t device) {
    if (device == 0 || device > UINT32_MAX)
        return nullptr;
    for (Joystick& stick : g_state.sticks)
        if (stick.joystick && stick.id == static_cast<SDL_JoystickID>(device))
            return &stick;
    return nullptr;
}

SDL_Window* window_of(uint32_t window) { return window ? SDL_GetWindowFromID(window) : nullptr; }

// Copies UTF-8 text, cut before a character it cannot hold whole, and terminated.
template <size_t N>
void copy_utf8(char (&to)[N], const char* from) {
    if (!from)
        from = "";
    size_t cut = std::min(std::strlen(from), N - 1);
    if (from[cut] != '\0')
        while (cut > 0 && (static_cast<unsigned char>(from[cut]) & 0xC0) == 0x80)
            --cut;
    std::memcpy(to, from, cut);
    to[cut] = '\0';
}

// Whether vendor/product is in a list of "0xVVVV/0xPPPP" pairs, as SDL's device hints hold them; "@path" names a
// file that holds the list.
bool listed(const char* list, uint16_t vendor, uint16_t product) {
    if (!list || !*list)
        return false;
    void* loaded = nullptr;
    if (*list == '@') {
        size_t size = 0;
        loaded = SDL_LoadFile(list + 1, &size);
        if (!loaded)
            return false;
        list = static_cast<const char*>(loaded);
    }
    bool found = false;
    for (const char* at = SDL_strstr(list, "0x"); at && !found; at = SDL_strstr(at, "0x")) {
        char* end = nullptr;
        const unsigned long v = SDL_strtoul(at, &end, 0);
        if (end && *end == '/') {
            const unsigned long p = SDL_strtoul(end + 1, &end, 0);
            found = v == vendor && p == product;
        }
        at = end && end > at ? end : at + 2;
    }
    SDL_free(loaded);
    return found;
}

// A joystick SDL's gamepad layer is told to leave out, as SDL decides it for gamepads: not in
// SDL_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT when that is set, else in SDL_GAMECONTROLLER_IGNORE_DEVICES. Steam sets
// them for the pads it stands in for, and tests to see only their virtual pads.
bool ignored(SDL_JoystickID id) {
    const uint16_t vendor = SDL_GetJoystickVendorForID(id);
    const uint16_t product = SDL_GetJoystickProductForID(id);
    const char* except = SDL_GetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT);
    if (except && *except)
        return !listed(except, vendor, product);
    return listed(SDL_GetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES), vendor, product);
}

uint32_t to_u32(int value) { return value > 0 ? static_cast<uint32_t>(value) : 0; }

// A physical gamepad's identity across reconnects: its GUID with its serial, or with its device path when it has
// no serial. A pad with neither gets no identity, so a reconnect is a new device.
uint64_t persistent_id(SDL_Gamepad* pad, SDL_JoystickID id) {
    const SDL_GUID guid = SDL_GetGamepadGUIDForID(id);
    const char* tail = SDL_GetGamepadSerial(pad);
    if (!tail || !*tail)
        tail = SDL_GetGamepadPath(pad);
    if (!tail || !*tail)
        return 0;
    const uint64_t seed = sl_hash_xxh3(guid.data, sizeof(guid.data), 0);
    const uint64_t hash = sl_hash_xxh3(tail, std::strlen(tail), seed);
    return hash ? hash : 1;
}

char letter(int label) {
    switch (label) {
    case SDL_GAMEPAD_BUTTON_LABEL_A: return 'A';
    case SDL_GAMEPAD_BUTTON_LABEL_B: return 'B';
    case SDL_GAMEPAD_BUTTON_LABEL_X: return 'X';
    case SDL_GAMEPAD_BUTTON_LABEL_Y: return 'Y';
    default: return '\0';
    }
}

} // namespace

PadGlyphs pad_glyphs(int sdl_type, int south, int east, int north) {
    PadGlyphs glyphs;
    switch (sdl_type) {
    case SDL_GAMEPAD_TYPE_PS3:
    case SDL_GAMEPAD_TYPE_PS4:
    case SDL_GAMEPAD_TYPE_PS5: glyphs.family = PadFamily::playstation; break;
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR:
    case SDL_GAMEPAD_TYPE_GAMECUBE: glyphs.family = PadFamily::nintendo; break;
    case SDL_GAMEPAD_TYPE_XBOX360:
    case SDL_GAMEPAD_TYPE_XBOXONE: glyphs.family = PadFamily::xbox; break;
    default:
        // A pad SDL has no type for: its labels say which, when they are a family's.
        if (south == SDL_GAMEPAD_BUTTON_LABEL_CROSS)
            glyphs.family = PadFamily::playstation;
        else if (south == SDL_GAMEPAD_BUTTON_LABEL_A && east == SDL_GAMEPAD_BUTTON_LABEL_B &&
                 north == SDL_GAMEPAD_BUTTON_LABEL_Y)
            glyphs.family = PadFamily::xbox;
        break;
    }
    if (glyphs.family == PadFamily::xbox || glyphs.family == PadFamily::nintendo) {
        glyphs.face[0] = letter(south);
        glyphs.face[1] = letter(east);
        glyphs.face[2] = letter(north);
        // A pad of the family whose labels SDL does not know: the family's own.
        if (!glyphs.face[0] || !glyphs.face[1] || !glyphs.face[2]) {
            const char* own = glyphs.family == PadFamily::xbox ? "ABY" : "BAX";
            std::memcpy(glyphs.face, own, 3);
        }
    }
    return glyphs;
}

namespace {

bool close_stick(SDL_JoystickID id) {
    Joystick* stick = find_stick(id);
    if (!stick)
        return false;
    SDL_CloseJoystick(stick->joystick);
    *stick = Joystick{};
    return true;
}

bool has_word_ci(const char* haystack, const char* needle) {
    if (!haystack || !needle || !*needle)
        return false;
    const size_t nlen = std::strlen(needle);
    for (const char* p = haystack; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i]) {
            char a = p[i];
            char b = needle[i];
            if (a >= 'A' && a <= 'Z')
                a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z')
                b = static_cast<char>(b - 'A' + 'a');
            if (a != b)
                break;
            ++i;
        }
        if (i == nlen)
            return true;
    }
    return false;
}

sl_input_controller_type detect_controller_type(SDL_Gamepad* pad, const PadGlyphs& glyphs) {
    const SDL_GamepadType type = SDL_GetGamepadType(pad);
    switch (type) {
    case SDL_GAMEPAD_TYPE_GAMECUBE: return SL_INPUT_CONTROLLER_GAMECUBE;
    case SDL_GAMEPAD_TYPE_PS3:
    case SDL_GAMEPAD_TYPE_PS4:
    case SDL_GAMEPAD_TYPE_PS5: return SL_INPUT_CONTROLLER_PLAYSTATION;
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR: return SL_INPUT_CONTROLLER_NINTENDO_SWITCH;
    case SDL_GAMEPAD_TYPE_XBOX360:
    case SDL_GAMEPAD_TYPE_XBOXONE: return SL_INPUT_CONTROLLER_XBOX;
    default: break;
    }
    const uint16_t vendor = SDL_GetGamepadVendor(pad);
    const uint16_t product = SDL_GetGamepadProduct(pad);
    // Nintendo Official GameCube USB Adapter (WUP-028) & common GameCube adapters.
    if (vendor == 0x057Eu && product == 0x0337u)
        return SL_INPUT_CONTROLLER_GAMECUBE;
    const char* name = SDL_GetGamepadName(pad);
    if (has_word_ci(name, "gamecube") || has_word_ci(name, "wup-028") || has_word_ci(name, "mayflash gc"))
        return SL_INPUT_CONTROLLER_GAMECUBE;
    if (vendor == 0x054Cu || has_word_ci(name, "dualsense") || has_word_ci(name, "dualshock") ||
        has_word_ci(name, "playstation") || has_word_ci(name, "ps4") || has_word_ci(name, "ps5"))
        return SL_INPUT_CONTROLLER_PLAYSTATION;
    if (vendor == 0x057Eu || has_word_ci(name, "switch") || has_word_ci(name, "joy-con") ||
        has_word_ci(name, "pro controller"))
        return SL_INPUT_CONTROLLER_NINTENDO_SWITCH;
    if (vendor == 0x045Eu || has_word_ci(name, "xbox") || has_word_ci(name, "xinput") || has_word_ci(name, "x-box"))
        return SL_INPUT_CONTROLLER_XBOX;
    switch (glyphs.family) {
    case PadFamily::playstation: return SL_INPUT_CONTROLLER_PLAYSTATION;
    case PadFamily::nintendo: return SL_INPUT_CONTROLLER_NINTENDO_SWITCH;
    case PadFamily::xbox: return SL_INPUT_CONTROLLER_XBOX;
    default: return SL_INPUT_CONTROLLER_GENERIC;
    }
}

void open_pad(SDL_JoystickID id, Event& out, bool& emitted) {
    emitted = false;
    if (find_pad(id))
        return;
    // A joystick a mapping made a gamepad: the gamepad takes its place.
    (void)close_stick(id);
    Gamepad* slot = nullptr;
    for (Gamepad& pad : g_state.pads)
        if (!pad.pad) {
            slot = &pad;
            break;
        }
    if (!slot) {
        SL_WARN(log_module, "more than %u gamepads; ignoring %s", max_gamepads, SDL_GetGamepadNameForID(id));
        return;
    }
    SDL_Gamepad* pad = SDL_OpenGamepad(id);
    if (!pad) {
        SL_WARN(log_module, "cannot open gamepad %u: %s", static_cast<unsigned>(id), SDL_GetError());
        return;
    }
    *slot = Gamepad{id, pad, 0, 0, SDL_GetGamepadType(pad) == SDL_GAMEPAD_TYPE_GAMECUBE, false};
    const SDL_PropertiesID props = SDL_GetGamepadProperties(pad);
    out = Event{};
    out.kind = EventKind::device_added;
    out.device = id;
    out.device_kind = SL_INPUT_DEVICE_GAMEPAD;
    out.caps =
        SDL_GetBooleanProperty(props, SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, false) ? SL_INPUT_DEVICE_CAN_RUMBLE : 0u;
    out.persistent_id = persistent_id(pad, id);
    out.pad = pad_glyphs(SDL_GetGamepadType(pad), SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_SOUTH),
                         SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_EAST),
                         SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_NORTH));
    out.controller_type = detect_controller_type(pad, out.pad);
    copy_utf8(out.name, SDL_GetGamepadName(pad));
    SDL_GUIDToString(SDL_GetGamepadGUIDForID(id), out.product, sizeof out.product);
    emitted = true;
    SL_INFO(log_module, "gamepad %u: %s (%s, type=%d)", static_cast<unsigned>(id), out.name, out.product,
            static_cast<int>(out.controller_type));
}

// A joystick that is no gamepad, and none SDL is told to leave out: opened and listed, unmapped.
void open_stick(SDL_JoystickID id, Event& out, bool& emitted) {
    emitted = false;
    if (SDL_IsGamepad(id) || find_stick(id) || find_pad(id) || ignored(id))
        return;
    Joystick* slot = nullptr;
    for (Joystick& stick : g_state.sticks)
        if (!stick.joystick) {
            slot = &stick;
            break;
        }
    if (!slot) {
        SL_WARN(log_module, "more than %u joysticks; ignoring %s", max_gamepads, SDL_GetJoystickNameForID(id));
        return;
    }
    SDL_Joystick* joystick = SDL_OpenJoystick(id);
    if (!joystick) {
        SL_WARN(log_module, "cannot open joystick %u: %s", static_cast<unsigned>(id), SDL_GetError());
        return;
    }
    *slot = Joystick{id, joystick};
    out = Event{};
    out.kind = EventKind::joystick_added;
    out.device = id;
    copy_utf8(out.name, SDL_GetJoystickName(joystick));
    SDL_GUIDToString(SDL_GetJoystickGUID(joystick), out.product, sizeof out.product);
    const auto count = [](int n) { return static_cast<uint8_t>(std::clamp(n, 0, 255)); };
    out.joystick = {count(SDL_GetNumJoystickButtons(joystick)), count(SDL_GetNumJoystickAxes(joystick)),
                    count(SDL_GetNumJoystickHats(joystick))};
    emitted = true;
    SL_INFO(log_module, "joystick %u without a gamepad mapping: %s (%s), %u buttons, %u axes, %u hats",
            static_cast<unsigned>(id), out.name, out.product, out.joystick.buttons, out.joystick.axes,
            out.joystick.hats);
}

bool close_pad(SDL_JoystickID id) {
    Gamepad* pad = find_pad(id);
    if (!pad)
        return false;
    SDL_CloseGamepad(pad->pad);
    *pad = Gamepad{};
    return true;
}

sl_input_event input_event(uint64_t time_ns, sl_input_event_type type, uint32_t code, int32_t value) {
    return {time_ns, static_cast<uint16_t>(type), static_cast<uint16_t>(code), value};
}

// One SDL event as at most one platform event. False when it is none of ours.
bool translate(const SDL_Event& e, uint64_t host_now, uint64_t sdl_now, Event& out) {
    // The event's age at this poll, on the host clock.
    const uint64_t stamp = std::min<uint64_t>(e.common.timestamp, sdl_now);
    const uint64_t age = sdl_now - stamp;
    const uint64_t time = host_now > age ? host_now - age : 0;

    out = Event{};
    switch (e.type) {
    case SDL_EVENT_QUIT: out.kind = EventKind::quit; return true;
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        out.kind = EventKind::window_close;
        out.window = e.window.windowID;
        return true;
    case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
        out.kind = EventKind::window_display;
        out.window = e.window.windowID;
        return true;
    case SDL_EVENT_DISPLAY_ADDED:
    case SDL_EVENT_DISPLAY_REMOVED:
    case SDL_EVENT_DISPLAY_MOVED:
    case SDL_EVENT_DISPLAY_DESKTOP_MODE_CHANGED:
    case SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED:
    case SDL_EVENT_DISPLAY_CONTENT_SCALE_CHANGED: out.kind = EventKind::displays_changed; return true;
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP:
        // Repeats are the OS's typing aid, not the key's state.
        if (e.key.repeat || static_cast<uint32_t>(e.key.scancode) >= SL_INPUT_KEY_COUNT)
            return false;
        out.kind = EventKind::input;
        out.device = keyboard_device;
        out.input = input_event(time, SL_INPUT_EVENT_KEY, e.key.scancode, e.key.down ? 1 : 0);
        return true;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
        // Touches arrive as touch events too; the mouse is the mouse.
        if (e.button.which == SDL_TOUCH_MOUSEID)
            return false;
        out.kind = EventKind::input;
        out.device = mouse_device;
        out.input = input_event(time, SL_INPUT_EVENT_MOUSE_BUTTON, e.button.button, e.button.down ? 1 : 0);
        return true;
    case SDL_EVENT_MOUSE_MOTION:
        if (e.motion.which == SDL_TOUCH_MOUSEID)
            return false;
        out.kind = EventKind::pointer;
        out.window = e.motion.windowID;
        out.x = e.motion.x;
        out.y = e.motion.y;
        out.dx = e.motion.xrel;
        out.dy = e.motion.yrel;
        return true;
    case SDL_EVENT_MOUSE_WHEEL:
        out.kind = EventKind::wheel;
        out.window = e.wheel.windowID;
        out.x = e.wheel.x;
        out.y = e.wheel.y;
        return true;
    case SDL_EVENT_TEXT_INPUT: {
        // SDL frees the text at a later poll: the event keeps a copy, cut before a character it cannot hold whole.
        const char* text = e.text.text ? e.text.text : "";
        size_t cut = std::min(std::strlen(text), sizeof(out.text) - 1);
        if (text[cut] != '\0')
            while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80)
                --cut;
        if (cut == 0)
            return false;
        out.kind = EventKind::text;
        out.window = e.text.windowID;
        std::memcpy(out.text, text, cut);
        out.text[cut] = '\0';
        return true;
    }
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        out.kind = EventKind::window_focus;
        out.window = e.window.windowID;
        out.focused = e.type == SDL_EVENT_WINDOW_FOCUS_GAINED;
        return true;
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
    case SDL_EVENT_GAMEPAD_BUTTON_UP:
        if (!find_pad(e.gbutton.which) || e.gbutton.button >= SL_INPUT_GAMEPAD_BUTTON_COUNT)
            return false;
        out.kind = EventKind::input;
        out.device = e.gbutton.which;
        out.input = input_event(time, SL_INPUT_EVENT_GAMEPAD_BUTTON, e.gbutton.button, e.gbutton.down ? 1 : 0);
        return true;
    case SDL_EVENT_GAMEPAD_AXIS_MOTION:
        if (!find_pad(e.gaxis.which) || e.gaxis.axis >= SL_INPUT_GAMEPAD_AXIS_COUNT)
            return false;
        out.kind = EventKind::input;
        out.device = e.gaxis.which;
        out.input = input_event(time, SL_INPUT_EVENT_GAMEPAD_AXIS, e.gaxis.axis, e.gaxis.value);
        return true;
    case SDL_EVENT_GAMEPAD_ADDED: {
        bool emitted = false;
        open_pad(e.gdevice.which, out, emitted);
        return emitted;
    }
    case SDL_EVENT_GAMEPAD_REMOVED:
        if (!close_pad(e.gdevice.which))
            return false;
        out.kind = EventKind::device_removed;
        out.device = e.gdevice.which;
        return true;
    case SDL_EVENT_JOYSTICK_ADDED: {
        bool emitted = false;
        open_stick(e.jdevice.which, out, emitted);
        return emitted;
    }
    case SDL_EVENT_JOYSTICK_REMOVED:
        if (!close_stick(e.jdevice.which))
            return false;
        out.kind = EventKind::joystick_removed;
        out.device = e.jdevice.which;
        return true;
    case SDL_EVENT_JOYSTICK_BUTTON_DOWN:
    case SDL_EVENT_JOYSTICK_BUTTON_UP:
        if (!find_stick(e.jbutton.which))
            return false;
        out.kind = EventKind::joystick_input;
        out.device = e.jbutton.which;
        out.raw = {RawKind::button, e.jbutton.button, e.jbutton.down ? 1 : 0};
        out.input.time_ns = time;
        return true;
    case SDL_EVENT_JOYSTICK_AXIS_MOTION:
        if (!find_stick(e.jaxis.which))
            return false;
        out.kind = EventKind::joystick_input;
        out.device = e.jaxis.which;
        out.raw = {RawKind::axis, e.jaxis.axis, e.jaxis.value};
        out.input.time_ns = time;
        return true;
    case SDL_EVENT_JOYSTICK_HAT_MOTION:
        if (!find_stick(e.jhat.which))
            return false;
        out.kind = EventKind::joystick_input;
        out.device = e.jhat.which;
        out.raw = {RawKind::hat, e.jhat.hat, e.jhat.value};
        out.input.time_ns = time;
        return true;
    case SDL_EVENT_DROP_FILE:
        if (e.drop.data && e.drop.data[0] && g_state.drop_count < max_drops) {
            const uint32_t slot = (g_state.drop_head + g_state.drop_count) % max_drops;
            g_state.drops[slot].window = e.drop.windowID;
            copy_utf8(g_state.drops[slot].path, e.drop.data);
            ++g_state.drop_count;
        }
        return false;
    default: return false;
    }
}

void renew_rumble() {
    const uint64_t now = SDL_GetTicksNS();
    for (Gamepad& pad : g_state.pads)
        if (pad.pad && pad.motor && now - pad.rumble_sdl_ns >= rumble_renew_ns) {
            SDL_RumbleGamepad(pad.pad, pad.motor, pad.motor, rumble_duration_ms);
            pad.rumble_sdl_ns = now;
        }
}

} // namespace

// ---- Lifetime -------------------------------------------------------------------------------------------------------

void set_app_metadata(const char* name, const char* version, const char* id) {
    if (!SDL_SetAppMetadata(name, version, id))
        SL_WARN(log_module, "cannot name the program to the platform: %s", SDL_GetError());
}

sl_result init(const char* video_driver) {
    if (video_driver && *video_driver)
        SDL_SetHintWithPriority(SDL_HINT_VIDEO_DRIVER, video_driver, SDL_HINT_OVERRIDE);
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        SL_ERROR(log_module, "cannot start video: %s", SDL_GetError());
        if (video_driver && *video_driver)
            SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
        return SL_ERROR_UNSUPPORTED;
    }
    g_state = State{};
    g_state.video = true;
    const char* driver = SDL_GetCurrentVideoDriver();
    g_state.placed = !driver || SDL_strcmp(driver, "wayland") != 0;
    // Every pad SDL has a HIDAPI driver for goes through it (SDL's default, which the environment may still turn
    // off), and a GameCube controller's motor coasts on a stop and brakes on a hard one, as the console's did.
    // SDL reads SDL_GAMECONTROLLERCONFIG and SDL_GAMECONTROLLERCONFIG_FILE itself; add_gamepad_mappings adds more.
    SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI_GAMECUBE_RUMBLE_BRAKE, "1");
    // Gamepads are optional: a system without joystick support still gets windows.
    g_state.gamepads = SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    if (!g_state.gamepads)
        SL_WARN(log_module, "no gamepads: %s", SDL_GetError());
    SL_INFO(log_module, "SDL %d.%d.%d, video driver %s", SDL_VERSIONNUM_MAJOR(SDL_GetVersion()),
            SDL_VERSIONNUM_MINOR(SDL_GetVersion()), SDL_VERSIONNUM_MICRO(SDL_GetVersion()),
            SDL_GetCurrentVideoDriver());
    return SL_OK;
}

void shutdown() {
    if (!g_state.video)
        return;
    for (Gamepad& pad : g_state.pads)
        if (pad.pad) {
            if (pad.motor || pad.coasting)
                SDL_RumbleGamepad(pad.pad, 0, 0, 0);
            SDL_CloseGamepad(pad.pad);
        }
    for (Joystick& stick : g_state.sticks)
        if (stick.joystick)
            SDL_CloseJoystick(stick.joystick);
    if (g_state.gamepads)
        SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    // SDL's own state goes once nothing else in the process uses it.
    if (SDL_WasInit(0) == 0)
        SDL_Quit();
    SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
    g_state = State{};
}

// ---- Displays -------------------------------------------------------------------------------------------------------

uint32_t displays(uint32_t* out, uint32_t cap) {
    int count = 0;
    SDL_DisplayID* list = SDL_GetDisplays(&count);
    if (!list)
        return 0;
    // The primary first, the rest in SDL's order.
    const SDL_DisplayID primary = SDL_GetPrimaryDisplay();
    uint32_t written = 0;
    if (primary && out && written < cap)
        out[written++] = primary;
    for (int i = 0; i < count && out && written < cap; ++i)
        if (list[i] != primary)
            out[written++] = list[i];
    SDL_free(list);
    return to_u32(count);
}

uint32_t primary_display() { return SDL_GetPrimaryDisplay(); }

bool display_info(uint32_t display, DisplayInfo* out) {
    SDL_Rect bounds;
    if (!display || !SDL_GetDisplayBounds(display, &bounds))
        return false;
    *out = DisplayInfo{};
    if (const char* name = SDL_GetDisplayName(display))
        SDL_strlcpy(out->name, name, sizeof(out->name));
    out->x = bounds.x;
    out->y = bounds.y;
    out->width = to_u32(bounds.w);
    out->height = to_u32(bounds.h);
    if (const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(display)) {
        // A mode's size is in screen coordinates; its density turns it into pixels.
        out->pixel_width = static_cast<uint32_t>(static_cast<float>(to_u32(mode->w)) * mode->pixel_density + 0.5f);
        out->pixel_height = static_cast<uint32_t>(static_cast<float>(to_u32(mode->h)) * mode->pixel_density + 0.5f);
        // The exact rational rate where the driver gives one; dummy drivers report 0, unknown.
        if (mode->refresh_rate_numerator > 0 && mode->refresh_rate_denominator > 0)
            out->refresh = sl_rate_reduce({static_cast<uint32_t>(mode->refresh_rate_numerator),
                                           static_cast<uint32_t>(mode->refresh_rate_denominator)});
    }
    out->content_scale = SDL_GetDisplayContentScale(display);
    // SDL 3.4 reports no variable refresh rate anywhere.
    out->vrr = 0;
    return true;
}

// ---- Windows --------------------------------------------------------------------------------------------------------

uint32_t create_window(const WindowDesc& desc) {
    const SDL_PropertiesID props = SDL_CreateProperties();
    if (!props)
        return 0;
    const int64_t centered = static_cast<int64_t>(SDL_WINDOWPOS_CENTERED_DISPLAY(desc.display));
    SDL_SetStringProperty(props, SDL_PROP_WINDOW_CREATE_TITLE_STRING, desc.title);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_X_NUMBER, desc.positioned ? desc.x : centered);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_Y_NUMBER, desc.positioned ? desc.y : centered);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, desc.width);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, desc.height);
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_HIGH_PIXEL_DENSITY_BOOLEAN, desc.high_dpi);
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_RESIZABLE_BOOLEAN, desc.resizable);
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_MAXIMIZED_BOOLEAN, desc.maximized);
    if (desc.opengl)
        SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_OPENGL_BOOLEAN, true);
    // Hidden until its mode is set, so it never flashes up windowed first.
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_HIDDEN_BOOLEAN, true);
    SDL_Window* window = SDL_CreateWindowWithProperties(props);
    SDL_DestroyProperties(props);
    if (!window) {
        SL_ERROR(log_module, "cannot create a window: %s", SDL_GetError());
        return 0;
    }
    if ((desc.min_width || desc.min_height) &&
        !SDL_SetWindowMinimumSize(window, static_cast<int>(desc.min_width), static_cast<int>(desc.min_height)))
        SL_WARN(log_module, "cannot set a window's minimum size: %s", SDL_GetError());
    const uint32_t id = SDL_GetWindowID(window);
    // A placed window goes fullscreen on the display its corner is on. A refusal is logged there, and the window
    // stays windowed.
    if (desc.mode != WindowMode::windowed)
        (void)set_window_mode(id, desc.mode, desc.positioned ? 0 : desc.display);
    SDL_ShowWindow(window);
    return id;
}

void destroy_window(uint32_t window) {
    if (SDL_Window* w = window_of(window))
        SDL_DestroyWindow(w);
}

void* native_window(uint32_t window) { return window_of(window); }

sl_result set_window_mode(uint32_t window, WindowMode mode, uint32_t display) {
    SDL_Window* w = window_of(window);
    if (!w)
        return SL_ERROR_INVALID_ARGUMENT;
    if (mode == WindowMode::windowed) {
        if (SDL_SetWindowFullscreen(w, false))
            return SL_OK;
        SL_WARN(log_module, "window %u: cannot leave fullscreen: %s", window, SDL_GetError());
        return SL_ERROR_UNSUPPORTED;
    }
    if (!display)
        display = SDL_GetDisplayForWindow(w);
    // A fullscreen window fills the display it is on.
    if (display && display != SDL_GetDisplayForWindow(w)) {
        const int centered = static_cast<int>(SDL_WINDOWPOS_CENTERED_DISPLAY(display));
        SDL_SetWindowPosition(w, centered, centered);
    }
    bool ok;
    if (mode == WindowMode::exclusive) {
        // The display's desktop resolution and rate, as the closest mode the display lists.
        const SDL_DisplayMode* desktop = display ? SDL_GetDesktopDisplayMode(display) : nullptr;
        SDL_DisplayMode closest;
        ok = desktop &&
             SDL_GetClosestFullscreenDisplayMode(display, desktop->w, desktop->h, desktop->refresh_rate, true,
                                                 &closest) &&
             SDL_SetWindowFullscreenMode(w, &closest);
    } else {
        ok = SDL_SetWindowFullscreenMode(w, nullptr);
    }
    ok = ok && SDL_SetWindowFullscreen(w, true);
    if (!ok) {
        SL_WARN(log_module, "window %u: cannot go fullscreen: %s", window, SDL_GetError());
        return SL_ERROR_UNSUPPORTED;
    }
    return SL_OK;
}

sl_result set_window_size(uint32_t window, uint32_t width, uint32_t height) {
    SDL_Window* w = window_of(window);
    if (!w)
        return SL_ERROR_INVALID_ARGUMENT;
    constexpr uint32_t most = 0x7fffffff; // SDL's sizes are ints
    if (width > most || height > most) {
        SL_WARN(log_module, "window %u: cannot be %u x %u: too large", window, width, height);
        return SL_ERROR_UNSUPPORTED;
    }
    if (!SDL_SetWindowSize(w, static_cast<int>(width), static_cast<int>(height))) {
        SL_WARN(log_module, "window %u: cannot be %u x %u: %s", window, width, height, SDL_GetError());
        return SL_ERROR_UNSUPPORTED;
    }
    return SL_OK;
}

sl_result set_window_position(uint32_t window, int32_t x, int32_t y) {
    SDL_Window* w = window_of(window);
    if (!w)
        return SL_ERROR_INVALID_ARGUMENT;
    if (!SDL_SetWindowPosition(w, x, y)) {
        SL_WARN(log_module, "window %u: cannot move to %d, %d: %s", window, x, y, SDL_GetError());
        return SL_ERROR_UNSUPPORTED;
    }
    return SL_OK;
}

sl_result set_window_icon(uint32_t window, uint32_t width, uint32_t height, const void* pixels, size_t stride) {
    SDL_Window* w = window_of(window);
    if (!w)
        return SL_ERROR_INVALID_ARGUMENT;
    constexpr uint32_t most = 0x7fffffff; // SDL's sizes and pitches are ints
    if (width > most || height > most || stride > most) {
        SL_WARN(log_module, "window %u: an icon of %u x %u is too large", window, width, height);
        return SL_ERROR_UNSUPPORTED;
    }
    // SDL reads the pixels through the surface and copies them for the window: they stay the caller's.
    SDL_Surface* icon = SDL_CreateSurfaceFrom(static_cast<int>(width), static_cast<int>(height), SDL_PIXELFORMAT_RGBA32,
                                              const_cast<void*>(pixels), static_cast<int>(stride));
    const bool ok = icon && SDL_SetWindowIcon(w, icon);
    if (!ok)
        SL_WARN(log_module, "window %u: cannot take an icon: %s", window, SDL_GetError());
    SDL_DestroySurface(icon);
    return ok ? SL_OK : SL_ERROR_UNSUPPORTED;
}

bool window_state(uint32_t window, WindowState* out) {
    SDL_Window* w = window_of(window);
    if (!w)
        return false;
    *out = WindowState{};
    int width = 0, height = 0, pw = 0, ph = 0;
    SDL_GetWindowSize(w, &width, &height);
    SDL_GetWindowSizeInPixels(w, &pw, &ph);
    out->width = to_u32(width);
    out->height = to_u32(height);
    out->pixel_width = to_u32(pw);
    out->pixel_height = to_u32(ph);
    out->pixel_density = SDL_GetWindowPixelDensity(w);
    const SDL_WindowFlags flags = SDL_GetWindowFlags(w);
    if (flags & SDL_WINDOW_FULLSCREEN)
        out->mode = SDL_GetWindowFullscreenMode(w) ? WindowMode::exclusive : WindowMode::borderless;
    out->display = SDL_GetDisplayForWindow(w);
    out->focused = (flags & SDL_WINDOW_INPUT_FOCUS) != 0;
    out->minimized = (flags & SDL_WINDOW_MINIMIZED) != 0;
    out->maximized = (flags & SDL_WINDOW_MAXIMIZED) != 0;
    int x = 0, y = 0;
    if (g_state.placed && SDL_GetWindowPosition(w, &x, &y)) {
        out->x = x;
        out->y = y;
        out->placed = true;
    }
    return true;
}

// ---- Events ---------------------------------------------------------------------------------------------------------

uint32_t poll(Event* out, uint32_t cap) {
    if (!g_state.video || !out || cap == 0)
        return 0;
    uint32_t written = 0;
    if (!g_state.announced) {
        g_state.announced = true;
        for (const uint64_t device : {keyboard_device, mouse_device}) {
            if (written == cap)
                break;
            Event& e = out[written++];
            e = Event{};
            e.kind = EventKind::device_added;
            e.device = device;
            e.device_kind = device == keyboard_device ? SL_INPUT_DEVICE_KEYBOARD : SL_INPUT_DEVICE_MOUSE;
            copy_utf8(e.name, device == keyboard_device ? "Keyboard" : "Mouse");
        }
    }
    SDL_PumpEvents();
    renew_rumble();
    // One offset between the clocks for the whole call.
    const uint64_t sdl_now = SDL_GetTicksNS();
    const uint64_t host_now = sl_time_now_ns();
    SDL_Event batch[64];
    while (written < cap) {
        const int want = static_cast<int>(std::min<uint32_t>(cap - written, 64));
        const int got = SDL_PeepEvents(batch, want, SDL_GETEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST);
        if (got <= 0)
            break;
        for (int i = 0; i < got; ++i)
            if (translate(batch[i], host_now, sdl_now, out[written]))
                ++written;
        if (got < want)
            break;
    }
    return written;
}

uint32_t device_snapshot(uint64_t device, uint64_t time_ns, sl_input_event* out, uint32_t cap) {
    uint32_t written = 0;
    const auto put = [&](sl_input_event_type type, uint32_t code, int32_t value) {
        if (written < cap)
            out[written++] = input_event(time_ns, type, code, value);
    };
    if (device == keyboard_device) {
        int count = 0;
        const bool* keys = SDL_GetKeyboardState(&count);
        for (int key = 0; keys && key < count && key < SL_INPUT_KEY_COUNT; ++key)
            if (keys[key])
                put(SL_INPUT_EVENT_KEY, static_cast<uint32_t>(key), 1);
    } else if (device == mouse_device) {
        const SDL_MouseButtonFlags buttons = SDL_GetMouseState(nullptr, nullptr);
        for (uint32_t button = 1; button <= 5; ++button)
            if (buttons & SDL_BUTTON_MASK(button))
                put(SL_INPUT_EVENT_MOUSE_BUTTON, button, 1);
    } else if (Gamepad* pad = find_pad(device)) {
        for (int button = 0; button < SDL_GAMEPAD_BUTTON_COUNT && button < SL_INPUT_GAMEPAD_BUTTON_COUNT; ++button)
            if (SDL_GetGamepadButton(pad->pad, static_cast<SDL_GamepadButton>(button)))
                put(SL_INPUT_EVENT_GAMEPAD_BUTTON, static_cast<uint32_t>(button), 1);
        for (int axis = 0; axis < SDL_GAMEPAD_AXIS_COUNT && axis < SL_INPUT_GAMEPAD_AXIS_COUNT; ++axis)
            if (const int16_t value = SDL_GetGamepadAxis(pad->pad, static_cast<SDL_GamepadAxis>(axis)))
                put(SL_INPUT_EVENT_GAMEPAD_AXIS, static_cast<uint32_t>(axis), value);
    }
    return written;
}

void rumble(uint64_t device, float intensity, bool hard_stop) {
    Gamepad* pad = find_pad(device);
    if (!pad)
        return;
    const float clamped = std::clamp(intensity, 0.0f, 1.0f);
    const uint16_t motor = static_cast<uint16_t>(clamped * 65535.0f + 0.5f);
    const bool coasting = motor == 0 && pad->gamecube && !hard_stop;
    if (motor == pad->motor && coasting == pad->coasting)
        return;
    pad->motor = motor;
    pad->coasting = coasting;
    pad->rumble_sdl_ns = SDL_GetTicksNS();
    // With the brake hint (init), SDL's GameCube driver takes a stopped low motor beside a running high one as the
    // soft stop, and both stopped as the hard one.
    SDL_RumbleGamepad(pad->pad, motor, coasting ? 1 : motor, motor ? rumble_duration_ms : 0);
}

uint32_t add_gamepad_mappings(const char* text, size_t size) {
    if (!g_state.gamepads || !text)
        return 0;
    // Line by line, as SDL_AddGamepadMappingsFromIO skips a line without a platform field, which a mapping typed by
    // hand often lacks; a line for another platform is still skipped.
    const char* const platform = SDL_GetPlatform();
    const size_t platform_size = std::strlen(platform);
    constexpr char field[] = "platform:";
    uint32_t added = 0;
    char line[1024];
    for (size_t at = 0; at < size;) {
        size_t end = at;
        while (end < size && text[end] != '\n' && text[end] != '\r')
            ++end;
        const size_t length = end - at;
        const char* const start = text + at;
        at = end + 1;
        if (length == 0 || *start == '#')
            continue;
        if (length >= sizeof line) {
            SL_WARN(log_module, "gamepad mapping longer than %zu bytes; skipped", sizeof line - 1);
            continue;
        }
        std::memcpy(line, start, length);
        line[length] = '\0';
        if (const char* named = SDL_strstr(line, field)) {
            named += sizeof field - 1;
            if (SDL_strncasecmp(named, platform, platform_size) != 0 ||
                (named[platform_size] != ',' && named[platform_size] != '\0'))
                continue;
        }
        const int result = SDL_AddGamepadMapping(line);
        if (result < 0)
            SL_WARN(log_module, "cannot add gamepad mapping \"%.40s...\": %s", line, SDL_GetError());
        else if (result == 1)
            ++added;
    }
    return added;
}

void text_input(uint32_t window, bool on) {
    if (SDL_Window* w = window_of(window)) {
        if (on)
            SDL_StartTextInput(w);
        else
            SDL_StopTextInput(w);
    }
}

void show_pointer(bool on) {
    if (!g_state.video)
        return;
    if (on)
        SDL_ShowCursor();
    else
        SDL_HideCursor();
}

void set_relative_mouse(uint32_t window, bool on) {
    if (!g_state.video)
        return;
    if (SDL_Window* w = window_of(window))
        SDL_SetWindowRelativeMouseMode(w, on);
}

bool set_clipboard_text(const char* text) { return g_state.video && text && SDL_SetClipboardText(text); }

bool clipboard_text(char* out, size_t cap) {
    if (!g_state.video || !out || cap == 0 || !SDL_HasClipboardText())
        return false;
    char* text = SDL_GetClipboardText();
    if (!text)
        return false;
    const size_t length = std::min(std::strlen(text), cap - 1);
    std::memcpy(out, text, length);
    out[length] = '\0';
    SDL_free(text);
    return true;
}

// ---- Native file dialogs --------------------------------------------------------------------------------------------

namespace {

struct DialogRequest {
    FileDialogFn callback = nullptr;
    void* user = nullptr;
    Vector<String> names;
    Vector<String> patterns;
    Vector<SDL_DialogFileFilter> filters;
};

void SDLCALL on_sdl_dialog(void* userdata, const char* const* filelist, int /*filter*/) {
    auto* req = static_cast<DialogRequest*>(userdata);
    if (!req)
        return;
    FileDialogStatus status = FileDialogStatus::cancelled;
    const char* path = "";
    const char* error = "";
    if (!filelist) {
        status = FileDialogStatus::error;
        error = SDL_GetError();
        if (!error)
            error = "";
    } else if (filelist[0] && filelist[0][0]) {
        status = FileDialogStatus::ok;
        path = filelist[0];
    }
    const FileDialogFn cb = req->callback;
    void* user = req->user;
    if (cb)
        cb(user, status, path, error);
    mem_delete(req);
}

} // namespace

bool file_dialog_available() {
    if (!g_state.video)
        return false;
    const char* driver = SDL_GetCurrentVideoDriver();
    if (!driver || !driver[0])
        return false;
    return std::strcmp(driver, "dummy") != 0 && std::strcmp(driver, "offscreen") != 0;
}

sl_result show_file_dialog(const FileDialogDesc& desc, FileDialogFn callback, void* user) {
    if (!callback || (desc.filter_count > 0 && !desc.filters))
        return SL_ERROR_INVALID_ARGUMENT;
    if (!file_dialog_available())
        return SL_ERROR_UNSUPPORTED;
    SDL_FileDialogType sdl_type = SDL_FILEDIALOG_OPENFILE;
    switch (desc.kind) {
    case FileDialogKind::open_file: sdl_type = SDL_FILEDIALOG_OPENFILE; break;
    case FileDialogKind::save_file: sdl_type = SDL_FILEDIALOG_SAVEFILE; break;
    case FileDialogKind::open_folder: sdl_type = SDL_FILEDIALOG_OPENFOLDER; break;
    default: return SL_ERROR_INVALID_ARGUMENT;
    }

    DialogRequest* req = mem_new<DialogRequest>();
    if (!req)
        return SL_ERROR_OUT_OF_MEMORY;
    req->callback = callback;
    req->user = user;

    if (desc.kind != FileDialogKind::open_folder && desc.filter_count > 0) {
        if (!req->names.reserve(desc.filter_count) || !req->patterns.reserve(desc.filter_count) ||
            !req->filters.reserve(desc.filter_count)) {
            mem_delete(req);
            return SL_ERROR_OUT_OF_MEMORY;
        }
        for (uint32_t i = 0; i < desc.filter_count; ++i) {
            const char* n = desc.filters[i].name;
            const char* p = desc.filters[i].pattern;
            if (!n || !n[0] || !p || !p[0]) {
                mem_delete(req);
                return SL_ERROR_INVALID_ARGUMENT;
            }
            String ns, ps;
            if (!ns.assign(n) || !ps.assign(p) || !req->names.push_back(std::move(ns)) ||
                !req->patterns.push_back(std::move(ps))) {
                mem_delete(req);
                return SL_ERROR_OUT_OF_MEMORY;
            }
        }
        for (uint32_t i = 0; i < desc.filter_count; ++i) {
            SDL_DialogFileFilter f{};
            f.name = req->names[i].c_str();
            f.pattern = req->patterns[i].c_str();
            if (!req->filters.push_back(f)) {
                mem_delete(req);
                return SL_ERROR_OUT_OF_MEMORY;
            }
        }
    }

    const SDL_PropertiesID props = SDL_CreateProperties();
    if (!props) {
        mem_delete(req);
        return SL_ERROR_OUT_OF_MEMORY;
    }
    if (SDL_Window* parent = window_of(desc.window))
        SDL_SetPointerProperty(props, SDL_PROP_FILE_DIALOG_WINDOW_POINTER, parent);
    if (desc.title && desc.title[0])
        SDL_SetStringProperty(props, SDL_PROP_FILE_DIALOG_TITLE_STRING, desc.title);
    if (desc.default_location && desc.default_location[0])
        SDL_SetStringProperty(props, SDL_PROP_FILE_DIALOG_LOCATION_STRING, desc.default_location);
    if (desc.accept_label && desc.accept_label[0])
        SDL_SetStringProperty(props, SDL_PROP_FILE_DIALOG_ACCEPT_STRING, desc.accept_label);
    SDL_SetBooleanProperty(props, SDL_PROP_FILE_DIALOG_MANY_BOOLEAN, false);
    if (!req->filters.empty()) {
        SDL_SetPointerProperty(props, SDL_PROP_FILE_DIALOG_FILTERS_POINTER, req->filters.data());
        SDL_SetNumberProperty(props, SDL_PROP_FILE_DIALOG_NFILTERS_NUMBER, static_cast<Sint64>(req->filters.size()));
    }

    SDL_ShowFileDialogWithProperties(sdl_type, on_sdl_dialog, req, props);
    SDL_DestroyProperties(props);
    return SL_OK;
}

bool poll_dropped_file(uint32_t* window, char* out, size_t cap) {
    if (!g_state.video || g_state.drop_count == 0 || !out || cap == 0)
        return false;
    const DropEntry& entry = g_state.drops[g_state.drop_head];
    if (window)
        *window = entry.window;
    const size_t len = std::min(std::strlen(entry.path), cap - 1);
    std::memcpy(out, entry.path, len);
    out[len] = '\0';
    g_state.drop_head = (g_state.drop_head + 1) % max_drops;
    --g_state.drop_count;
    return true;
}

// ---- The window surface ---------------------------------------------------------------------------------------------

uint32_t surface_swap_modes(uint32_t window) {
    SDL_Window* w = window_of(window);
    if (!w || !SDL_GetWindowSurface(w))
        return 0;
    // Vsync works only where SDL backs the surface with a texture; a native framebuffer presents at once.
    uint32_t modes = swap_immediate;
    if (SDL_SetWindowSurfaceVSync(w, 1))
        modes |= swap_fifo;
    SDL_SetWindowSurfaceVSync(w, SDL_WINDOW_SURFACE_VSYNC_DISABLED);
    return modes;
}

bool surface_set_swap(uint32_t window, uint32_t swap) {
    SDL_Window* w = window_of(window);
    if (!w || !SDL_GetWindowSurface(w))
        return false;
    if (swap == swap_fifo)
        return SDL_SetWindowSurfaceVSync(w, 1);
    if (swap == swap_immediate) {
        // Without vsync support the surface already presents at once.
        SDL_SetWindowSurfaceVSync(w, SDL_WINDOW_SURFACE_VSYNC_DISABLED);
        return true;
    }
    return false;
}

bool surface_present(uint32_t window) {
    SDL_Window* w = window_of(window);
    if (!w)
        return false;
    // SDL replaces the surface when the window resizes. Nothing draws to it yet, so each new one is cleared once.
    SDL_Surface* surface = SDL_GetWindowSurface(w);
    if (!surface)
        return false;
    const SDL_PropertiesID props = SDL_GetWindowProperties(w);
    if (SDL_GetPointerProperty(props, surface_property, nullptr) != surface) {
        SDL_FillSurfaceRect(surface, nullptr, 0);
        SDL_SetPointerProperty(props, surface_property, surface);
    }
    return SDL_UpdateWindowSurface(w);
}

bool surface_release(uint32_t window) {
    SDL_Window* w = window_of(window);
    if (!w)
        return false;
    if (SDL_WindowHasSurface(w)) {
        SDL_ClearProperty(SDL_GetWindowProperties(w), surface_property);
        SDL_DestroyWindowSurface(w);
    }
    // SDL backs the surface with an OpenGL renderer where it can. On Wayland the window keeps that renderer's EGL
    // surface until it is destroyed, and a Vulkan swapchain on the same window can fail with a protocol error that
    // ends the display connection (NVIDIA: a second wp_fifo for the surface).
    const char* driver = SDL_GetCurrentVideoDriver();
    return !(driver && std::strcmp(driver, "wayland") == 0 && (SDL_GetWindowFlags(w) & SDL_WINDOW_OPENGL));
}

// ---- Audio ----------------------------------------------------------------------------------------------------------

namespace {

struct Audio {
    SDL_AudioStream* stream = nullptr;
    uint32_t frame_bytes = 0;
    bool started = false; // SDL's audio subsystem
    bool driver_hint = false;
};

Audio g_audio;

} // namespace

namespace {

// The playback device of that name, else the default.
SDL_AudioDeviceID playback_device(const char* name) {
    if (!name || !*name)
        return SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
    int count = 0;
    SDL_AudioDeviceID* ids = SDL_GetAudioPlaybackDevices(&count);
    SDL_AudioDeviceID found = 0;
    for (int i = 0; ids && i < count && !found; ++i)
        if (const char* n = SDL_GetAudioDeviceName(ids[i]); n && std::strcmp(n, name) == 0)
            found = ids[i];
    SDL_free(ids);
    if (found)
        return found;
    SL_WARN(log_module, "no audio device is named \"%s\", so the default plays", name);
    return SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
}

} // namespace

sl_result audio_open(const char* driver, const char* device_name, uint32_t channels, uint32_t rate, AudioDevice* out) {
    if (g_audio.stream || !channels || !out)
        return SL_ERROR_INVALID_ARGUMENT;
    g_audio.driver_hint = driver && *driver;
    if (g_audio.driver_hint)
        SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, driver, SDL_HINT_OVERRIDE);
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        SL_ERROR(log_module, "cannot start audio: %s", SDL_GetError());
        if (g_audio.driver_hint)
            SDL_ResetHint(SDL_HINT_AUDIO_DRIVER);
        g_audio = Audio{};
        return SL_ERROR_UNSUPPORTED;
    }
    g_audio.started = true;
    const SDL_AudioDeviceID chosen = playback_device(device_name);
    SDL_AudioSpec device{};
    int device_frames = 0;
    if (!SDL_GetAudioDeviceFormat(chosen, &device, &device_frames))
        device = SDL_AudioSpec{SDL_AUDIO_F32, 2, 48000};
    const SDL_AudioSpec spec{SDL_AUDIO_F32, static_cast<int>(channels), rate ? static_cast<int>(rate) : device.freq};
    g_audio.stream = SDL_OpenAudioDeviceStream(chosen, &spec, nullptr, nullptr);
    if (!g_audio.stream || !SDL_ResumeAudioStreamDevice(g_audio.stream)) {
        SL_ERROR(log_module, "cannot open the audio device: %s", SDL_GetError());
        audio_close();
        return SL_ERROR_UNSUPPORTED;
    }
    g_audio.frame_bytes = channels * sizeof(float);
    out->rate = static_cast<uint32_t>(spec.freq);
    // The device's buffer at our rate, rounded up.
    out->buffer_frames = static_cast<uint32_t>((uint64_t{to_u32(device_frames)} * out->rate + to_u32(device.freq) - 1) /
                                               std::max(1u, to_u32(device.freq)));
    SL_INFO(log_module, "audio driver %s, %s, device %d Hz, %d frames a buffer, playing %u Hz",
            SDL_GetCurrentAudioDriver(),
            chosen == SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK ? "the default device" : device_name, device.freq,
            device_frames, out->rate);
    return SL_OK;
}

sl_result audio_device_name(uint32_t index, char* buffer, size_t capacity, size_t* length) {
    if (!g_audio.stream)
        return SL_ERROR_UNSUPPORTED;
    int count = 0;
    SDL_AudioDeviceID* ids = SDL_GetAudioPlaybackDevices(&count);
    if (!ids) {
        SL_WARN(log_module, "cannot list the audio devices: %s", SDL_GetError());
        return SL_ERROR_UNSUPPORTED;
    }
    const char* name = index < to_u32(count) ? SDL_GetAudioDeviceName(ids[index]) : nullptr;
    sl_result result = SL_ERROR_NOT_FOUND;
    if (name) {
        const size_t size = std::strlen(name);
        if (length)
            *length = size;
        result = SL_ERROR_INVALID_ARGUMENT;
        if (buffer && capacity > size) {
            std::memcpy(buffer, name, size + 1);
            result = SL_OK;
        }
    }
    SDL_free(ids);
    return result;
}

void audio_close() {
    if (g_audio.stream)
        SDL_DestroyAudioStream(g_audio.stream);
    if (g_audio.started) {
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        if (SDL_WasInit(0) == 0)
            SDL_Quit();
    }
    if (g_audio.driver_hint)
        SDL_ResetHint(SDL_HINT_AUDIO_DRIVER);
    g_audio = Audio{};
}

bool audio_put(const float* samples, uint32_t frames) {
    return g_audio.stream &&
           SDL_PutAudioStreamData(g_audio.stream, samples, static_cast<int>(frames * g_audio.frame_bytes));
}

uint64_t audio_queued() {
    if (!g_audio.stream)
        return 0;
    const int bytes = SDL_GetAudioStreamQueued(g_audio.stream);
    return bytes > 0 ? static_cast<uint64_t>(bytes) / g_audio.frame_bytes : 0;
}

void audio_set_gain(float gain) {
    if (g_audio.stream)
        SDL_SetAudioStreamGain(g_audio.stream, gain);
}

float audio_gain() { return g_audio.stream ? SDL_GetAudioStreamGain(g_audio.stream) : 0.0f; }

bool decode_png(const void* data, size_t size, uint32_t* width, uint32_t* height, Vector<uint8_t>* rgba) {
    if (!data || !size || !width || !height || !rgba)
        return false;
    SDL_IOStream* io = SDL_IOFromConstMem(data, size);
    if (!io)
        return false;
    SDL_Surface* loaded = SDL_LoadPNG_IO(io, true);
    if (!loaded)
        return false;
    // RGBA32 is R, G, B, A in memory on every host.
    SDL_Surface* converted =
        loaded->format == SDL_PIXELFORMAT_RGBA32 ? loaded : SDL_ConvertSurface(loaded, SDL_PIXELFORMAT_RGBA32);
    bool ok = false;
    if (converted && converted->w > 0 && converted->h > 0) {
        const auto w = static_cast<uint32_t>(converted->w);
        const auto h = static_cast<uint32_t>(converted->h);
        const size_t row = size_t{w} * 4;
        if (rgba->resize(row * h)) {
            const auto* from = static_cast<const uint8_t*>(converted->pixels);
            for (uint32_t y = 0; y < h; ++y)
                std::memcpy(rgba->data() + row * y, from + static_cast<size_t>(converted->pitch) * y, row);
            *width = w;
            *height = h;
            ok = true;
        }
    }
    if (converted && converted != loaded)
        SDL_DestroySurface(converted);
    SDL_DestroySurface(loaded);
    return ok;
}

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
