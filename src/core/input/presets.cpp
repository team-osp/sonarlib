// SPDX-License-Identifier: GPL-3.0-or-later
#include "fs/file_system.hpp"
#include "input/presets.hpp"

#include "input/bindings.hpp"
#include "input/layout.hpp"
#include "input/names.hpp"
#include "input/profile.hpp"

#include <sonar/base/byte_buffer.hpp>
#include <sonar/base/string.hpp>
#include <sonar/base/vector.hpp>
#include <sonar/fs.h>
#include <sonar/log.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace sonar::input {
namespace {

constexpr const char* preset_dir = "config:input_presets";
constexpr const char* preset_ext = ".preset";

constexpr sl_input_source pad_btn(uint16_t code) { return {SL_INPUT_SOURCE_GAMEPAD_BUTTON, 0, code}; }
constexpr sl_input_source pad_axis(uint16_t code) { return {SL_INPUT_SOURCE_GAMEPAD_AXIS, 0, code}; }
constexpr sl_input_source key_src(uint16_t code) { return {SL_INPUT_SOURCE_KEY, 0, code}; }

constexpr sl_input_binding make_bind(uint16_t control, sl_input_source a, sl_input_source b = {}) {
    return {control, 0, {a, b, {}, {}}};
}

constexpr uint16_t gc_btn(int bit) { return SL_INPUT_CONTROL_BUTTON(bit); }

// Modern Xbox / PlayStation layout: South=A (confirm), East=B (cancel), West=X, North=Y, RB/R1=Z, LT/RT=L/R.
constexpr sl_input_binding gc_modern_pad[] = {
    make_bind(gc_btn(SL_INPUT_GC_BIT_A), pad_btn(SL_INPUT_GAMEPAD_SOUTH)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_B), pad_btn(SL_INPUT_GAMEPAD_EAST)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_X), pad_btn(SL_INPUT_GAMEPAD_WEST)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Y), pad_btn(SL_INPUT_GAMEPAD_NORTH)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), pad_btn(SL_INPUT_GAMEPAD_START)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Z), pad_btn(SL_INPUT_GAMEPAD_RIGHT_SHOULDER)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_UP), pad_btn(SL_INPUT_GAMEPAD_DPAD_UP)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_DOWN), pad_btn(SL_INPUT_GAMEPAD_DPAD_DOWN)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_LEFT), pad_btn(SL_INPUT_GAMEPAD_DPAD_LEFT)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_RIGHT), pad_btn(SL_INPUT_GAMEPAD_DPAD_RIGHT)),
    make_bind(SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_MAIN), pad_axis(SL_INPUT_GAMEPAD_LEFT_X),
              pad_axis(SL_INPUT_GAMEPAD_LEFT_Y)),
    make_bind(SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_C), pad_axis(SL_INPUT_GAMEPAD_RIGHT_X),
              pad_axis(SL_INPUT_GAMEPAD_RIGHT_Y)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_L), pad_axis(SL_INPUT_GAMEPAD_LEFT_TRIGGER)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R), pad_axis(SL_INPUT_GAMEPAD_RIGHT_TRIGGER)),
};

// Authentic GameCube positional layout: South=A, West=B, East=X, North=Y.
constexpr sl_input_binding gc_positional_pad[] = {
    make_bind(gc_btn(SL_INPUT_GC_BIT_A), pad_btn(SL_INPUT_GAMEPAD_SOUTH)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_B), pad_btn(SL_INPUT_GAMEPAD_WEST)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_X), pad_btn(SL_INPUT_GAMEPAD_EAST)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Y), pad_btn(SL_INPUT_GAMEPAD_NORTH)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), pad_btn(SL_INPUT_GAMEPAD_START)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Z), pad_btn(SL_INPUT_GAMEPAD_RIGHT_SHOULDER)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_UP), pad_btn(SL_INPUT_GAMEPAD_DPAD_UP)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_DOWN), pad_btn(SL_INPUT_GAMEPAD_DPAD_DOWN)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_LEFT), pad_btn(SL_INPUT_GAMEPAD_DPAD_LEFT)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_RIGHT), pad_btn(SL_INPUT_GAMEPAD_DPAD_RIGHT)),
    make_bind(SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_MAIN), pad_axis(SL_INPUT_GAMEPAD_LEFT_X),
              pad_axis(SL_INPUT_GAMEPAD_LEFT_Y)),
    make_bind(SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_C), pad_axis(SL_INPUT_GAMEPAD_RIGHT_X),
              pad_axis(SL_INPUT_GAMEPAD_RIGHT_Y)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_L), pad_axis(SL_INPUT_GAMEPAD_LEFT_TRIGGER)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R), pad_axis(SL_INPUT_GAMEPAD_RIGHT_TRIGGER)),
};

// Nintendo Switch layout matching printed A/B/X/Y labels: East=A, South=B, North=X, West=Y.
constexpr sl_input_binding gc_switch_pad[] = {
    make_bind(gc_btn(SL_INPUT_GC_BIT_A), pad_btn(SL_INPUT_GAMEPAD_EAST)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_B), pad_btn(SL_INPUT_GAMEPAD_SOUTH)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_X), pad_btn(SL_INPUT_GAMEPAD_NORTH)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Y), pad_btn(SL_INPUT_GAMEPAD_WEST)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), pad_btn(SL_INPUT_GAMEPAD_START)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Z), pad_btn(SL_INPUT_GAMEPAD_RIGHT_SHOULDER)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_UP), pad_btn(SL_INPUT_GAMEPAD_DPAD_UP)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_DOWN), pad_btn(SL_INPUT_GAMEPAD_DPAD_DOWN)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_LEFT), pad_btn(SL_INPUT_GAMEPAD_DPAD_LEFT)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_RIGHT), pad_btn(SL_INPUT_GAMEPAD_DPAD_RIGHT)),
    make_bind(SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_MAIN), pad_axis(SL_INPUT_GAMEPAD_LEFT_X),
              pad_axis(SL_INPUT_GAMEPAD_LEFT_Y)),
    make_bind(SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_C), pad_axis(SL_INPUT_GAMEPAD_RIGHT_X),
              pad_axis(SL_INPUT_GAMEPAD_RIGHT_Y)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_L), pad_axis(SL_INPUT_GAMEPAD_LEFT_TRIGGER)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R), pad_axis(SL_INPUT_GAMEPAD_RIGHT_TRIGGER)),
};

// Ergonomic PC keyboard default: WASD movement, Arrows D-pad, IJKL C-stick, Space=A, Q/Backspace/Esc=B, E=X, F=Y,
// R=Z, Tab=L, LShift=R (palette shift / trigger), Enter=Start.
constexpr sl_input_binding gc_keyboard_standard[] = {
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_UP), key_src(SL_INPUT_KEY_W)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_LEFT), key_src(SL_INPUT_KEY_A)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_DOWN), key_src(SL_INPUT_KEY_S)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_RIGHT), key_src(SL_INPUT_KEY_D)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_UP), key_src(SL_INPUT_KEY_I)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_LEFT), key_src(SL_INPUT_KEY_J)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_DOWN), key_src(SL_INPUT_KEY_K)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_RIGHT), key_src(SL_INPUT_KEY_L)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_A), key_src(SL_INPUT_KEY_SPACE)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_B), key_src(SL_INPUT_KEY_Q)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_B), key_src(SL_INPUT_KEY_BACKSPACE)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_B), key_src(SL_INPUT_KEY_ESCAPE)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_X), key_src(SL_INPUT_KEY_E)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Y), key_src(SL_INPUT_KEY_F)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Z), key_src(SL_INPUT_KEY_R)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), key_src(SL_INPUT_KEY_RETURN)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), key_src(SL_INPUT_KEY_KP_ENTER)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_UP), key_src(SL_INPUT_KEY_UP)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_DOWN), key_src(SL_INPUT_KEY_DOWN)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_LEFT), key_src(SL_INPUT_KEY_LEFT)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_RIGHT), key_src(SL_INPUT_KEY_RIGHT)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_L), key_src(SL_INPUT_KEY_TAB)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R), key_src(SL_INPUT_KEY_LSHIFT)),
};

// Classic sonarlib keyboard layout (preserved as a preset).
constexpr sl_input_binding gc_keyboard_classic[] = {
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_UP), key_src(SL_INPUT_KEY_W)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_LEFT), key_src(SL_INPUT_KEY_A)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_DOWN), key_src(SL_INPUT_KEY_S)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_RIGHT), key_src(SL_INPUT_KEY_D)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_UP), key_src(SL_INPUT_KEY_I)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_LEFT), key_src(SL_INPUT_KEY_J)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_DOWN), key_src(SL_INPUT_KEY_K)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_RIGHT), key_src(SL_INPUT_KEY_L)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_A), key_src(SL_INPUT_KEY_SPACE)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_B), key_src(SL_INPUT_KEY_LSHIFT)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_X), key_src(SL_INPUT_KEY_E)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Y), key_src(SL_INPUT_KEY_Q)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Z), key_src(SL_INPUT_KEY_R)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), key_src(SL_INPUT_KEY_RETURN)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), key_src(SL_INPUT_KEY_KP_ENTER)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_UP), key_src(SL_INPUT_KEY_UP)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_DOWN), key_src(SL_INPUT_KEY_DOWN)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_LEFT), key_src(SL_INPUT_KEY_LEFT)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_RIGHT), key_src(SL_INPUT_KEY_RIGHT)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_L), key_src(SL_INPUT_KEY_1)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R), key_src(SL_INPUT_KEY_3)),
};

// Retro keyboard layout: Arrow keys movement, Z/X/C/V face buttons, A/S triggers, D=Z.
constexpr sl_input_binding gc_keyboard_retro[] = {
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_UP), key_src(SL_INPUT_KEY_UP)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_LEFT), key_src(SL_INPUT_KEY_LEFT)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_DOWN), key_src(SL_INPUT_KEY_DOWN)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_RIGHT), key_src(SL_INPUT_KEY_RIGHT)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_UP), key_src(SL_INPUT_KEY_I)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_LEFT), key_src(SL_INPUT_KEY_J)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_DOWN), key_src(SL_INPUT_KEY_K)),
    make_bind(SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_RIGHT), key_src(SL_INPUT_KEY_L)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_A), key_src(SL_INPUT_KEY_Z)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_B), key_src(SL_INPUT_KEY_X)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_X), key_src(SL_INPUT_KEY_C)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Y), key_src(SL_INPUT_KEY_V)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_Z), key_src(SL_INPUT_KEY_D)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), key_src(SL_INPUT_KEY_RETURN)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_START), key_src(SL_INPUT_KEY_KP_ENTER)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_UP), key_src(SL_INPUT_KEY_W)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_DOWN), key_src(SL_INPUT_KEY_S)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_LEFT), key_src(SL_INPUT_KEY_A)),
    make_bind(gc_btn(SL_INPUT_GC_BIT_RIGHT), key_src(SL_INPUT_KEY_F)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_L), key_src(SL_INPUT_KEY_Q)),
    make_bind(SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R), key_src(SL_INPUT_KEY_E)),
};

struct BuiltinPreset {
    const char* name;
    sl_input_profile profile;
    sl_input_device_kind kind;
    sl_input_controller_type type;
    const sl_input_binding* bindings;
    uint32_t count;
};

constexpr BuiltinPreset builtin_presets[] = {
    {"Modern (Xbox / PS)", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_GAMEPAD, SL_INPUT_CONTROLLER_XBOX, gc_modern_pad,
     static_cast<uint32_t>(std::size(gc_modern_pad))},
    {"GameCube Positional", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_GAMEPAD, SL_INPUT_CONTROLLER_GAMECUBE,
     gc_positional_pad, static_cast<uint32_t>(std::size(gc_positional_pad))},
    {"Nintendo Switch", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_GAMEPAD, SL_INPUT_CONTROLLER_NINTENDO_SWITCH,
     gc_switch_pad, static_cast<uint32_t>(std::size(gc_switch_pad))},
    {"Keyboard Standard", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_KEYBOARD, SL_INPUT_CONTROLLER_UNKNOWN,
     gc_keyboard_standard, static_cast<uint32_t>(std::size(gc_keyboard_standard))},
    {"Keyboard Classic", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_KEYBOARD, SL_INPUT_CONTROLLER_UNKNOWN,
     gc_keyboard_classic, static_cast<uint32_t>(std::size(gc_keyboard_classic))},
    {"Keyboard Arrows + ZXC", SL_INPUT_PROFILE_GAMECUBE, SL_INPUT_DEVICE_KEYBOARD, SL_INPUT_CONTROLLER_UNKNOWN,
     gc_keyboard_retro, static_cast<uint32_t>(std::size(gc_keyboard_retro))},
};

constexpr uint32_t max_registered_presets = 16;
struct RegisteredPreset {
    char name[SL_INPUT_PRESET_NAME_SIZE] = {};
    sl_input_profile profile = SL_INPUT_PROFILE_NONE;
    sl_input_device_kind kind = static_cast<sl_input_device_kind>(0);
    sl_input_binding bindings[SL_INPUT_MAX_BINDINGS] = {};
    uint32_t count = 0;
    bool is_default = false;
};
RegisteredPreset g_registered_presets[max_registered_presets];
uint32_t g_registered_preset_count = 0;

constexpr uint32_t max_custom_control_labels = 64;
struct CustomControlLabel {
    sl_input_profile profile = SL_INPUT_PROFILE_NONE;
    uint16_t control = 0;
    char label[64] = {};
};
CustomControlLabel g_control_labels[max_custom_control_labels];
uint32_t g_control_label_count = 0;

const RegisteredPreset* find_registered(const char* name, sl_input_profile profile) noexcept {
    if (!name)
        return nullptr;
    for (uint32_t i = 0; i < g_registered_preset_count; ++i) {
        const RegisteredPreset& p = g_registered_presets[i];
        if ((profile == SL_INPUT_PROFILE_NONE || p.profile == profile) && std::strcmp(p.name, name) == 0)
            return &p;
    }
    return nullptr;
}

bool has_word_ci(const char* haystack, const char* needle) noexcept {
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

bool valid_preset_name(const char* name) noexcept {
    if (!name || !name[0])
        return false;
    const size_t len = std::strlen(name);
    if (len >= SL_INPUT_PRESET_NAME_SIZE)
        return false;
    bool has_visible = false;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == ' ' ||
                        c == '-' || c == '_' || c == '(' || c == ')' || c == '+';
        if (!ok)
            return false;
        if (c != ' ')
            has_visible = true;
    }
    return has_visible;
}

const BuiltinPreset* find_builtin(const char* name, sl_input_profile profile) noexcept {
    if (!name)
        return nullptr;
    for (const BuiltinPreset& p : builtin_presets)
        if ((profile == SL_INPUT_PROFILE_NONE || p.profile == profile) && std::strcmp(p.name, name) == 0)
            return &p;
    return nullptr;
}

bool preset_path(const char* name, char (&out)[SL_FS_PATH_SIZE]) {
    if (!valid_preset_name(name))
        return false;
    // Encode spaces as '_' in filenames? No, keep a safe filename preserving name cleanly.
    const int n = std::snprintf(out, sizeof out, "%s/%s%s", preset_dir, name, preset_ext);
    return n > 0 && static_cast<size_t>(n) < sizeof out;
}

uint32_t copy_bindings(const sl_input_binding* src, uint32_t src_count, sl_input_binding* out,
                       uint32_t capacity) noexcept {
    for (uint32_t i = 0; out && i < capacity && i < src_count; ++i)
        out[i] = src[i];
    return src_count;
}

} // namespace

sl_input_controller_type infer_controller_type(sl_input_device_kind kind, const char* name) noexcept {
    if (kind != SL_INPUT_DEVICE_GAMEPAD)
        return SL_INPUT_CONTROLLER_UNKNOWN;
    if (!name || !name[0])
        return SL_INPUT_CONTROLLER_GENERIC;
    if (has_word_ci(name, "gamecube") || has_word_ci(name, "wup-028") || has_word_ci(name, "mayflash gc"))
        return SL_INPUT_CONTROLLER_GAMECUBE;
    if (has_word_ci(name, "dualsense") || has_word_ci(name, "dualshock") || has_word_ci(name, "playstation") ||
        has_word_ci(name, "ps3") || has_word_ci(name, "ps4") || has_word_ci(name, "ps5"))
        return SL_INPUT_CONTROLLER_PLAYSTATION;
    if (has_word_ci(name, "switch") || has_word_ci(name, "joy-con") || has_word_ci(name, "nintendo") ||
        has_word_ci(name, "pro controller"))
        return SL_INPUT_CONTROLLER_NINTENDO_SWITCH;
    if (has_word_ci(name, "xbox") || has_word_ci(name, "xinput") || has_word_ci(name, "x-box"))
        return SL_INPUT_CONTROLLER_XBOX;
    return SL_INPUT_CONTROLLER_GENERIC;
}

const char* controller_type_name(sl_input_controller_type type) noexcept {
    switch (type) {
    case SL_INPUT_CONTROLLER_GENERIC: return "Generic";
    case SL_INPUT_CONTROLLER_XBOX: return "Xbox";
    case SL_INPUT_CONTROLLER_PLAYSTATION: return "PlayStation";
    case SL_INPUT_CONTROLLER_NINTENDO_SWITCH: return "Nintendo Switch";
    case SL_INPUT_CONTROLLER_GAMECUBE: return "GameCube";
    case SL_INPUT_CONTROLLER_UNKNOWN:
    default: return "Unknown";
    }
}

const char* button_label(sl_input_controller_type type, sl_input_gamepad_button button) noexcept {
    switch (type) {
    case SL_INPUT_CONTROLLER_PLAYSTATION:
        switch (button) {
        case SL_INPUT_GAMEPAD_SOUTH: return "Cross";
        case SL_INPUT_GAMEPAD_EAST: return "Circle";
        case SL_INPUT_GAMEPAD_WEST: return "Square";
        case SL_INPUT_GAMEPAD_NORTH: return "Triangle";
        case SL_INPUT_GAMEPAD_BACK: return "Create";
        case SL_INPUT_GAMEPAD_GUIDE: return "PS";
        case SL_INPUT_GAMEPAD_START: return "Options";
        case SL_INPUT_GAMEPAD_LEFT_STICK: return "L3";
        case SL_INPUT_GAMEPAD_RIGHT_STICK: return "R3";
        case SL_INPUT_GAMEPAD_LEFT_SHOULDER: return "L1";
        case SL_INPUT_GAMEPAD_RIGHT_SHOULDER: return "R1";
        case SL_INPUT_GAMEPAD_DPAD_UP: return "D-Up";
        case SL_INPUT_GAMEPAD_DPAD_DOWN: return "D-Down";
        case SL_INPUT_GAMEPAD_DPAD_LEFT: return "D-Left";
        case SL_INPUT_GAMEPAD_DPAD_RIGHT: return "D-Right";
        default: break;
        }
        break;
    case SL_INPUT_CONTROLLER_NINTENDO_SWITCH:
        switch (button) {
        case SL_INPUT_GAMEPAD_SOUTH: return "B";
        case SL_INPUT_GAMEPAD_EAST: return "A";
        case SL_INPUT_GAMEPAD_WEST: return "Y";
        case SL_INPUT_GAMEPAD_NORTH: return "X";
        case SL_INPUT_GAMEPAD_BACK: return "-";
        case SL_INPUT_GAMEPAD_GUIDE: return "Home";
        case SL_INPUT_GAMEPAD_START: return "+";
        case SL_INPUT_GAMEPAD_LEFT_STICK: return "LS";
        case SL_INPUT_GAMEPAD_RIGHT_STICK: return "RS";
        case SL_INPUT_GAMEPAD_LEFT_SHOULDER: return "L";
        case SL_INPUT_GAMEPAD_RIGHT_SHOULDER: return "R";
        case SL_INPUT_GAMEPAD_DPAD_UP: return "D-Up";
        case SL_INPUT_GAMEPAD_DPAD_DOWN: return "D-Down";
        case SL_INPUT_GAMEPAD_DPAD_LEFT: return "D-Left";
        case SL_INPUT_GAMEPAD_DPAD_RIGHT: return "D-Right";
        default: break;
        }
        break;
    case SL_INPUT_CONTROLLER_GAMECUBE:
        switch (button) {
        case SL_INPUT_GAMEPAD_SOUTH: return "A";
        case SL_INPUT_GAMEPAD_EAST: return "X";
        case SL_INPUT_GAMEPAD_WEST: return "B";
        case SL_INPUT_GAMEPAD_NORTH: return "Y";
        case SL_INPUT_GAMEPAD_START: return "Start";
        case SL_INPUT_GAMEPAD_RIGHT_SHOULDER: return "Z";
        case SL_INPUT_GAMEPAD_LEFT_SHOULDER: return "L";
        case SL_INPUT_GAMEPAD_DPAD_UP: return "D-Up";
        case SL_INPUT_GAMEPAD_DPAD_DOWN: return "D-Down";
        case SL_INPUT_GAMEPAD_DPAD_LEFT: return "D-Left";
        case SL_INPUT_GAMEPAD_DPAD_RIGHT: return "D-Right";
        default: break;
        }
        break;
    case SL_INPUT_CONTROLLER_XBOX:
    case SL_INPUT_CONTROLLER_GENERIC:
    case SL_INPUT_CONTROLLER_UNKNOWN:
    default:
        switch (button) {
        case SL_INPUT_GAMEPAD_SOUTH: return "A";
        case SL_INPUT_GAMEPAD_EAST: return "B";
        case SL_INPUT_GAMEPAD_WEST: return "X";
        case SL_INPUT_GAMEPAD_NORTH: return "Y";
        case SL_INPUT_GAMEPAD_BACK: return "View";
        case SL_INPUT_GAMEPAD_GUIDE: return "Guide";
        case SL_INPUT_GAMEPAD_START: return "Menu";
        case SL_INPUT_GAMEPAD_LEFT_STICK: return "LS";
        case SL_INPUT_GAMEPAD_RIGHT_STICK: return "RS";
        case SL_INPUT_GAMEPAD_LEFT_SHOULDER: return "LB";
        case SL_INPUT_GAMEPAD_RIGHT_SHOULDER: return "RB";
        case SL_INPUT_GAMEPAD_DPAD_UP: return "D-Up";
        case SL_INPUT_GAMEPAD_DPAD_DOWN: return "D-Down";
        case SL_INPUT_GAMEPAD_DPAD_LEFT: return "D-Left";
        case SL_INPUT_GAMEPAD_DPAD_RIGHT: return "D-Right";
        default: break;
        }
        break;
    }
    const char* raw = gamepad_button_name(static_cast<uint16_t>(button));
    return raw ? raw : "Button";
}

const char* axis_label(sl_input_controller_type type, sl_input_gamepad_axis axis) noexcept {
    switch (axis) {
    case SL_INPUT_GAMEPAD_LEFT_X: return "L-Stick X";
    case SL_INPUT_GAMEPAD_LEFT_Y: return "L-Stick Y";
    case SL_INPUT_GAMEPAD_RIGHT_X: return "R-Stick X";
    case SL_INPUT_GAMEPAD_RIGHT_Y: return "R-Stick Y";
    case SL_INPUT_GAMEPAD_LEFT_TRIGGER:
        return type == SL_INPUT_CONTROLLER_PLAYSTATION       ? "L2"
               : type == SL_INPUT_CONTROLLER_NINTENDO_SWITCH ? "ZL"
               : type == SL_INPUT_CONTROLLER_GAMECUBE        ? "L Trigger"
                                                             : "LT";
    case SL_INPUT_GAMEPAD_RIGHT_TRIGGER:
        return type == SL_INPUT_CONTROLLER_PLAYSTATION       ? "R2"
               : type == SL_INPUT_CONTROLLER_NINTENDO_SWITCH ? "ZR"
               : type == SL_INPUT_CONTROLLER_GAMECUBE        ? "R Trigger"
                                                             : "RT";
    default: {
        const char* raw = gamepad_axis_name(static_cast<uint16_t>(axis));
        return raw ? raw : "Axis";
    }
    }
}

const char* source_label(sl_input_controller_type type, sl_input_source source, char* buffer,
                         size_t capacity) noexcept {
    if (!buffer || capacity == 0)
        return "";
    buffer[0] = '\0';
    switch (source.kind) {
    case SL_INPUT_SOURCE_GAMEPAD_BUTTON:
        std::snprintf(buffer, capacity, "%s", button_label(type, static_cast<sl_input_gamepad_button>(source.code)));
        break;
    case SL_INPUT_SOURCE_GAMEPAD_AXIS: {
        const char* base = axis_label(type, static_cast<sl_input_gamepad_axis>(source.code));
        if (source.direction < 0)
            std::snprintf(buffer, capacity, "-%s", base);
        else
            std::snprintf(buffer, capacity, "%s", base);
        break;
    }
    case SL_INPUT_SOURCE_KEY: {
        const char* raw = key_name(source.code);
        if (!raw) {
            std::snprintf(buffer, capacity, "Key %u", static_cast<unsigned>(source.code));
        } else {
            size_t n = 0;
            bool upper = true;
            for (const char* p = raw; *p && n + 1 < capacity; ++p) {
                char c = *p;
                if (c == '-' || c == '_') {
                    buffer[n++] = ' ';
                    upper = true;
                } else {
                    if (upper && c >= 'a' && c <= 'z')
                        c = static_cast<char>(c - 'a' + 'A');
                    buffer[n++] = c;
                    upper = false;
                }
            }
            buffer[n] = '\0';
        }
        break;
    }
    case SL_INPUT_SOURCE_MOUSE_BUTTON: {
        const char* m = source.code == 1   ? "Mouse Left"
                        : source.code == 2 ? "Mouse Middle"
                        : source.code == 3 ? "Mouse Right"
                                           : nullptr;
        if (m)
            std::snprintf(buffer, capacity, "%s", m);
        else
            std::snprintf(buffer, capacity, "Mouse %u", static_cast<unsigned>(source.code));
        break;
    }
    default: std::snprintf(buffer, capacity, "Unbound"); break;
    }
    return buffer;
}

const char* control_label(sl_input_profile profile, uint16_t control) noexcept {
    for (uint32_t i = 0; i < g_control_label_count; ++i)
        if (g_control_labels[i].profile == profile && g_control_labels[i].control == control &&
            g_control_labels[i].label[0] != '\0')
            return g_control_labels[i].label;
    if (profile == SL_INPUT_PROFILE_GAMECUBE) {
        switch (control) {
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A): return "A";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_B): return "B";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_X): return "X";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_Y): return "Y";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_Z): return "Z";
        case SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_L): return "L Trigger";
        case SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R): return "R Trigger";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_START): return "Start";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_UP): return "D-Pad Up";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_DOWN): return "D-Pad Down";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_LEFT): return "D-Pad Left";
        case SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_RIGHT): return "D-Pad Right";
        case SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_MAIN): return "Stick";
        case SL_INPUT_CONTROL_STICK(SL_INPUT_GC_STICK_C): return "C-Stick";
        case SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_UP): return "Stick Up";
        case SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_DOWN): return "Stick Down";
        case SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_LEFT): return "Stick Left";
        case SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_RIGHT): return "Stick Right";
        case SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_UP): return "C-Stick Up";
        case SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_DOWN): return "C-Stick Down";
        case SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_LEFT): return "C-Stick Left";
        case SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_RIGHT): return "C-Stick Right";
        default: break;
        }
    }
    return "Control";
}

sl_result set_control_label(sl_input_profile profile, uint16_t control, const char* label) {
    if (!find_profile(static_cast<uint32_t>(profile)))
        return SL_ERROR_INVALID_ARGUMENT;
    for (uint32_t i = 0; i < g_control_label_count; ++i) {
        if (g_control_labels[i].profile == profile && g_control_labels[i].control == control) {
            if (!label || !label[0]) {
                for (uint32_t j = i + 1; j < g_control_label_count; ++j)
                    g_control_labels[j - 1] = g_control_labels[j];
                --g_control_label_count;
            } else {
                std::snprintf(g_control_labels[i].label, sizeof g_control_labels[i].label, "%s", label);
            }
            return SL_OK;
        }
    }
    if (!label || !label[0])
        return SL_OK;
    if (g_control_label_count >= max_custom_control_labels)
        return SL_ERROR_OUT_OF_MEMORY;
    CustomControlLabel& dst = g_control_labels[g_control_label_count++];
    dst.profile = profile;
    dst.control = control;
    std::snprintf(dst.label, sizeof dst.label, "%s", label);
    return SL_OK;
}

const sl_input_binding* default_bindings_for_type_span(sl_input_profile profile, sl_input_controller_type type,
                                                       sl_input_device_kind kind, uint32_t& count) noexcept {
    count = 0;
    if (!find_profile(static_cast<uint32_t>(profile)))
        return nullptr;
    const sl_input_device_kind match_kind =
        (kind == SL_INPUT_DEVICE_KEYBOARD || kind == SL_INPUT_DEVICE_MOUSE) ? SL_INPUT_DEVICE_KEYBOARD : kind;
    for (uint32_t i = 0; i < g_registered_preset_count; ++i) {
        const RegisteredPreset& p = g_registered_presets[i];
        if (p.profile == profile && p.is_default && (p.kind == match_kind || p.kind == 0)) {
            count = p.count;
            return p.bindings;
        }
    }
    if (profile != SL_INPUT_PROFILE_GAMECUBE)
        return nullptr;
    if (kind == SL_INPUT_DEVICE_KEYBOARD || kind == SL_INPUT_DEVICE_MOUSE) {
        count = static_cast<uint32_t>(std::size(gc_keyboard_standard));
        return gc_keyboard_standard;
    }
    switch (type) {
    case SL_INPUT_CONTROLLER_GAMECUBE:
    case SL_INPUT_CONTROLLER_PLAYSTATION:
        count = static_cast<uint32_t>(std::size(gc_positional_pad));
        return gc_positional_pad;
    case SL_INPUT_CONTROLLER_NINTENDO_SWITCH:
        count = static_cast<uint32_t>(std::size(gc_switch_pad));
        return gc_switch_pad;
    case SL_INPUT_CONTROLLER_XBOX:
    case SL_INPUT_CONTROLLER_GENERIC:
    case SL_INPUT_CONTROLLER_UNKNOWN:
    default: count = static_cast<uint32_t>(std::size(gc_modern_pad)); return gc_modern_pad;
    }
}

uint32_t default_bindings_for_type(sl_input_profile profile, sl_input_controller_type type, sl_input_device_kind kind,
                                   sl_input_binding* out, uint32_t capacity) noexcept {
    uint32_t count = 0;
    const sl_input_binding* src = default_bindings_for_type_span(profile, type, kind, count);
    return src ? copy_bindings(src, count, out, capacity) : 0;
}

sl_result register_preset(const char* name, sl_input_profile profile, sl_input_device_kind kind,
                          const sl_input_binding* bindings, uint32_t count, bool make_default) {
    const ProfileDesc* desc = find_profile(static_cast<uint32_t>(profile));
    const uint32_t raw_kind = static_cast<uint32_t>(kind);
    if (!desc || !valid_preset_name(name) || find_builtin(name, SL_INPUT_PROFILE_NONE) ||
        raw_kind > SL_INPUT_DEVICE_MOUSE || count > SL_INPUT_MAX_BINDINGS || (count > 0 && !bindings))
        return SL_ERROR_INVALID_ARGUMENT;
    for (uint32_t i = 0; i < count; ++i)
        if (!binding_valid(*desc, bindings[i]))
            return SL_ERROR_INVALID_ARGUMENT;
    uint32_t slot = g_registered_preset_count;
    for (uint32_t i = 0; i < g_registered_preset_count; ++i) {
        if (g_registered_presets[i].profile == profile && std::strcmp(g_registered_presets[i].name, name) == 0) {
            slot = i;
            break;
        }
    }
    if (slot == g_registered_preset_count) {
        if (g_registered_preset_count >= max_registered_presets)
            return SL_ERROR_OUT_OF_MEMORY;
        ++g_registered_preset_count;
    }
    if (make_default) {
        for (uint32_t i = 0; i < g_registered_preset_count; ++i)
            if (g_registered_presets[i].profile == profile && g_registered_presets[i].kind == kind)
                g_registered_presets[i].is_default = false;
    }
    RegisteredPreset& dst = g_registered_presets[slot];
    std::snprintf(dst.name, sizeof dst.name, "%s", name);
    dst.profile = profile;
    dst.kind = kind;
    dst.count = count;
    for (uint32_t i = 0; i < count; ++i)
        dst.bindings[i] = bindings[i];
    if (make_default)
        dst.is_default = true;
    return SL_OK;
}

void reset_registered_presets() noexcept {
    g_registered_preset_count = 0;
    g_control_label_count = 0;
}

uint32_t preset_list(sl_input_profile profile, sl_input_preset_info* out, uint32_t capacity) {
    if (!find_profile(static_cast<uint32_t>(profile)))
        return 0;
    uint32_t total = 0;
    auto push = [&](const sl_input_preset_info& info) {
        if (out && total < capacity)
            out[total] = info;
        ++total;
    };
    for (uint32_t i = 0; i < g_registered_preset_count; ++i) {
        const RegisteredPreset& p = g_registered_presets[i];
        if (p.profile != profile)
            continue;
        sl_input_preset_info info{};
        std::memcpy(info.name, p.name, sizeof info.name);
        info.name[sizeof info.name - 1] = '\0';
        info.profile = p.profile;
        info.device_kind = p.kind;
        info.controller_type = SL_INPUT_CONTROLLER_UNKNOWN;
        info.builtin = 1;
        push(info);
    }
    for (const BuiltinPreset& p : builtin_presets) {
        if (p.profile != profile)
            continue;
        sl_input_preset_info info{};
        std::snprintf(info.name, sizeof info.name, "%.*s", static_cast<int>(sizeof info.name - 1), p.name);
        info.profile = p.profile;
        info.device_kind = p.kind;
        info.controller_type = p.type;
        info.builtin = 1;
        push(info);
    }
    if (!sonar::fs::global_file_system().running())
        return total;

    struct UserCollect {
        Vector<String> names;
        static int on_entry(void* user, const char* entry_name, int is_directory) {
            if (!entry_name || is_directory)
                return 0;
            const std::string_view name(entry_name);
            const size_t ext_len = std::strlen(preset_ext);
            if (name.size() <= ext_len || name.substr(name.size() - ext_len) != preset_ext)
                return 0;
            const std::string_view stem = name.substr(0, name.size() - ext_len);
            if (stem.empty() || stem.size() >= SL_INPUT_PRESET_NAME_SIZE)
                return 0;
            auto* self = static_cast<UserCollect*>(user);
            String s;
            if (s.assign(stem))
                (void)self->names.push_back(std::move(s));
            return 0;
        }
    };
    UserCollect found;
    (void)sl_fs_list(preset_dir, UserCollect::on_entry, &found);
    std::sort(found.names.begin(), found.names.end(),
              [](const String& a, const String& b) { return a.view() < b.view(); });
    for (const String& name : found.names) {
        if (find_builtin(name.c_str(), profile) || find_registered(name.c_str(), profile))
            continue;
        sl_input_preset_info info{};
        std::snprintf(info.name, sizeof info.name, "%.*s", static_cast<int>(sizeof info.name - 1), name.c_str());
        info.profile = profile;
        info.device_kind = static_cast<sl_input_device_kind>(0);
        info.controller_type = SL_INPUT_CONTROLLER_UNKNOWN;
        info.builtin = 0;
        push(info);
    }
    return total;
}

sl_result preset_save(const char* name, sl_input_profile profile, const sl_input_binding* bindings, uint32_t count) {
    const ProfileDesc* desc = find_profile(static_cast<uint32_t>(profile));
    if (!desc || !valid_preset_name(name) || find_builtin(name, SL_INPUT_PROFILE_NONE) ||
        find_registered(name, SL_INPUT_PROFILE_NONE) || count > SL_INPUT_MAX_BINDINGS || (count > 0 && !bindings))
        return SL_ERROR_INVALID_ARGUMENT;
    for (uint32_t i = 0; i < count; ++i)
        if (!binding_valid(*desc, bindings[i]))
            return SL_ERROR_INVALID_ARGUMENT;
    if (!sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_INITIALIZED;
    (void)sl_fs_create_directory(preset_dir);
    char path[SL_FS_PATH_SIZE];
    if (!preset_path(name, path))
        return SL_ERROR_INVALID_ARGUMENT;
    char text[SL_INPUT_BINDINGS_TEXT_SIZE];
    const size_t size = format_bindings(*desc, bindings, count, text, sizeof text);
    if (size >= sizeof text)
        return SL_ERROR_INVALID_ARGUMENT;
    return sl_fs_write_atomic(path, text, size);
}

sl_result preset_load(const char* name, sl_input_profile profile, sl_input_binding* out, uint32_t capacity,
                      uint32_t* count) {
    if (count)
        *count = 0;
    const ProfileDesc* desc = find_profile(static_cast<uint32_t>(profile));
    if (!desc || !name || !name[0] || !count || (capacity > 0 && !out))
        return SL_ERROR_INVALID_ARGUMENT;
    if (const RegisteredPreset* reg = find_registered(name, profile)) {
        if (reg->count > capacity)
            return SL_ERROR_INVALID_ARGUMENT;
        *count = copy_bindings(reg->bindings, reg->count, out, capacity);
        return SL_OK;
    }
    if (const BuiltinPreset* builtin = find_builtin(name, profile)) {
        if (builtin->count > capacity)
            return SL_ERROR_INVALID_ARGUMENT;
        *count = copy_bindings(builtin->bindings, builtin->count, out, capacity);
        return SL_OK;
    }
    if (!valid_preset_name(name))
        return SL_ERROR_NOT_FOUND;
    if (!sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_FOUND;
    char path[SL_FS_PATH_SIZE];
    if (!preset_path(name, path))
        return SL_ERROR_NOT_FOUND;
    sl_file file{0};
    sl_result result = sl_fs_open(path, 0, &file);
    if (result != SL_OK)
        return result;
    uint64_t size64 = 0;
    result = sl_fs_size(file, &size64);
    if (result != SL_OK || size64 > SL_INPUT_BINDINGS_TEXT_SIZE) {
        (void)sl_fs_close(file);
        return result != SL_OK ? result : SL_ERROR_INVALID_ARGUMENT;
    }
    char text[SL_INPUT_BINDINGS_TEXT_SIZE + 1];
    size_t done = 0;
    while (done < size64) {
        size_t got = 0;
        result = sl_fs_read(file, done, text + done, static_cast<size_t>(size64) - done, &got);
        if (result != SL_OK || got == 0) {
            (void)sl_fs_close(file);
            return result != SL_OK ? result : SL_ERROR_IO;
        }
        done += got;
    }
    (void)sl_fs_close(file);
    text[done] = '\0';
    size_t err_at = 0;
    if (parse_bindings(*desc, {text, done}, out, capacity, *count, err_at)) {
        *count = 0;
        return SL_ERROR_INVALID_ARGUMENT;
    }
    return SL_OK;
}

sl_result preset_delete(const char* name) {
    if (!valid_preset_name(name) || find_builtin(name, SL_INPUT_PROFILE_NONE) ||
        find_registered(name, SL_INPUT_PROFILE_NONE))
        return SL_ERROR_INVALID_ARGUMENT;
    if (!sonar::fs::global_file_system().running())
        return SL_ERROR_NOT_INITIALIZED;
    char path[SL_FS_PATH_SIZE];
    if (!preset_path(name, path))
        return SL_ERROR_INVALID_ARGUMENT;
    return sl_fs_remove(path);
}

} // namespace sonar::input
