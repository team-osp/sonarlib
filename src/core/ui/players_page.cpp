// SPDX-License-Identifier: GPL-3.0-or-later
// The Players & Controllers page: seating mode, rumble, player slot assignment (single-player shared + co-op),
// 1-click inline per-device presets with active detection, rumble identify, auto-detected controller family with
// manual override, and collapsible live interactive button/key remapping.
#include "input/input.hpp"
#include "ui/pages.hpp"

#include <sonar/runtime.h>
#include <sonar/settings.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sonar::ui {
namespace {

const char* kind_name(sl_input_device_kind kind) {
    switch (kind) {
    case SL_INPUT_DEVICE_GAMEPAD: return "Controller";
    case SL_INPUT_DEVICE_KEYBOARD: return "Keyboard";
    case SL_INPUT_DEVICE_MOUSE: return "Mouse";
    }
    return "Device";
}

const char* shown_name(const sl_input_device_info& info) { return info.name[0] ? info.name : kind_name(info.kind); }

uint32_t free_port() {
    const uint32_t ports = sl_input_port_count();
    for (uint32_t p = 0; p < ports; ++p)
        if (sl_input_port_device_count(p) == 0)
            return p;
    return SL_INPUT_PORT_NONE;
}

struct ControlRow {
    uint16_t control;
    const char* label;
    bool keyboard_only; // stick directions (shown for keyboard; gamepads show stick axes or directions)
};

constexpr ControlRow gc_controls[] = {
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_A), "A", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_B), "B", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_X), "X", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_Y), "Y", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_Z), "Z", false},
    {SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_L), "L Trigger", false},
    {SL_INPUT_CONTROL_TRIGGER(SL_INPUT_GC_TRIGGER_R), "R Trigger", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_START), "Start", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_UP), "D-Pad Up", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_DOWN), "D-Pad Down", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_LEFT), "D-Pad Left", false},
    {SL_INPUT_CONTROL_BUTTON(SL_INPUT_GC_BIT_RIGHT), "D-Pad Right", false},
    {SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_UP), "Stick Up", true},
    {SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_DOWN), "Stick Down", true},
    {SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_LEFT), "Stick Left", true},
    {SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_MAIN, SL_INPUT_DIR_RIGHT), "Stick Right", true},
    {SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_UP), "C-Stick Up", true},
    {SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_DOWN), "C-Stick Down", true},
    {SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_LEFT), "C-Stick Left", true},
    {SL_INPUT_CONTROL_STICK_DIR(SL_INPUT_GC_STICK_C, SL_INPUT_DIR_RIGHT), "C-Stick Right", true},
};

const char* control_label(uint16_t control) {
    const char* custom = sl_input_control_label(SL_INPUT_PROFILE_GAMECUBE, control);
    if (custom && custom[0] && std::strcmp(custom, "Control") != 0)
        return custom;
    for (const ControlRow& row : gc_controls)
        if (row.control == control)
            return row.label;
    return "Control";
}

bool source_matches_kind(sl_input_device_kind kind, uint8_t src_kind) {
    if (kind == SL_INPUT_DEVICE_GAMEPAD)
        return src_kind == SL_INPUT_SOURCE_GAMEPAD_BUTTON || src_kind == SL_INPUT_SOURCE_GAMEPAD_AXIS;
    if (kind == SL_INPUT_DEVICE_KEYBOARD)
        return src_kind == SL_INPUT_SOURCE_KEY;
    if (kind == SL_INPUT_DEVICE_MOUSE)
        return src_kind == SL_INPUT_SOURCE_MOUSE_BUTTON;
    return false;
}

// Order-independent fingerprint of bindings filtered to `kind` (or all bindings when `filter` is false).
uint64_t hash_bindings(const sl_input_binding* bindings, uint32_t count, sl_input_device_kind kind, bool filter) {
    uint64_t x = 0;
    uint64_t s = 0;
    uint32_t kept = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const sl_input_binding& b = bindings[i];
        if (filter && !source_matches_kind(kind, b.sources[0].kind))
            continue;
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(b.control);
        mix(b.flags);
        for (const sl_input_source& src : b.sources) {
            mix(src.kind);
            if (src.kind != SL_INPUT_SOURCE_NONE) {
                mix(static_cast<uint8_t>(src.direction == 0 ? 1 : src.direction));
                mix(src.code);
            }
        }
        x ^= h;
        s += h;
        ++kept;
    }
    if (kept == 0)
        return 0;
    uint64_t out = (x ^ (s * 0x9e3779b97f4a7c15ull) ^ kept);
    return out != 0 ? out : 1;
}

void format_binding_for_control(const sl_input_device_info& info, const sl_input_binding* bindings, uint32_t count,
                                uint16_t control, char* out, size_t cap) {
    out[0] = '\0';
    size_t len = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (bindings[i].control != control)
            continue;
        if (!source_matches_kind(info.kind, bindings[i].sources[0].kind))
            continue;
        if (len > 0 && len + 3 < cap) {
            std::memcpy(out + len, " / ", 3);
            len += 3;
            out[len] = '\0';
        }
        char part[48];
        for (uint32_t s = 0; s < SL_INPUT_MAX_COMBO && bindings[i].sources[s].kind != SL_INPUT_SOURCE_NONE; ++s) {
            if (s > 0 && len + 1 < cap)
                out[len++] = '+';
            sl_input_source_label(info.controller_type, bindings[i].sources[s], part, sizeof part);
            const size_t plen = std::strlen(part);
            const size_t copy = len + plen < cap ? plen : (cap > len + 1 ? cap - len - 1 : 0);
            if (copy > 0) {
                std::memcpy(out + len, part, copy);
                len += copy;
            }
            out[len] = '\0';
        }
    }
    if (len == 0)
        std::snprintf(out, cap, "Unbound");
}

bool preset_fits_device(const sl_input_preset_info& preset, sl_input_device_kind kind) {
    return preset.device_kind == 0 || preset.device_kind == kind;
}

} // namespace

void PlayersPage::set_notice(const char* text, bool warn) {
    std::snprintf(notice_, sizeof notice_, "%s", text ? text : "");
    notice_warn_ = warn;
}

bool PlayersPage::take_notice(char (&out)[notice_size], bool& warn) {
    if (!notice_[0])
        return false;
    std::memcpy(out, notice_, sizeof out);
    warn = notice_warn_;
    notice_[0] = '\0';
    return true;
}

void PlayersPage::refresh_preset_hashes() {
    sl_input_binding binds[SL_INPUT_MAX_BINDINGS];
    for (uint32_t i = 0; i < preset_count_; ++i) {
        uint32_t count = 0;
        if (sl_input_preset_load(presets_[i].name, SL_INPUT_PROFILE_GAMECUBE, binds, SL_INPUT_MAX_BINDINGS, &count) ==
            SL_OK)
            preset_hashes_[i] = hash_bindings(binds, count, presets_[i].device_kind, presets_[i].device_kind != 0);
        else
            preset_hashes_[i] = 0;
    }
    preset_hashes_dirty_ = false;
}

void PlayersPage::read() {
    device_count_ = 0;
    total_ = sl_input_device_list(devices_, max_players_devices);
    const uint32_t listed = total_ < max_players_devices ? total_ : max_players_devices;
    for (uint32_t i = 0; i < listed; ++i) {
        sl_input_device_info info{};
        info.struct_size = sizeof info;
        if (sl_input_device_get_info(devices_[i], &info) != SL_OK)
            continue;
        devices_[device_count_] = devices_[i];
        infos_[device_count_++] = info;
    }
    sl_input_preset_info next[max_presets]{};
    uint32_t next_count = sl_input_preset_list(SL_INPUT_PROFILE_GAMECUBE, next, max_presets);
    if (next_count > max_presets)
        next_count = max_presets;
    bool changed = preset_hashes_dirty_ || next_count != preset_count_;
    for (uint32_t i = 0; !changed && i < next_count; ++i)
        if (std::strcmp(next[i].name, presets_[i].name) != 0 || next[i].builtin != presets_[i].builtin)
            changed = true;
    if (changed) {
        preset_count_ = next_count;
        for (uint32_t i = 0; i < preset_count_; ++i)
            presets_[i] = next[i];
        refresh_preset_hashes();
    }
}

int PlayersPage::find_selected_device() const {
    if (device_count_ == 0)
        return -1;
    for (uint32_t i = 0; i < device_count_; ++i)
        if (devices_[i].id == selected_id_)
            return static_cast<int>(i);
    // Prefer the first gamepad, otherwise the first device (keyboard).
    for (uint32_t i = 0; i < device_count_; ++i)
        if (infos_[i].kind == SL_INPUT_DEVICE_GAMEPAD)
            return static_cast<int>(i);
    return 0;
}

void PlayersPage::load_effective_bindings(int dev_idx, sl_input_binding* out, uint32_t& count) const {
    count = 0;
    if (dev_idx < 0 || static_cast<uint32_t>(dev_idx) >= device_count_)
        return;
    const uint32_t eff = sonar::input_effective_bindings(devices_[dev_idx], out, SL_INPUT_MAX_BINDINGS);
    if (eff > 0) {
        count = eff < SL_INPUT_MAX_BINDINGS ? eff : SL_INPUT_MAX_BINDINGS;
        return;
    }
    count = sl_input_default_bindings_for_type(SL_INPUT_PROFILE_GAMECUBE, infos_[dev_idx].controller_type,
                                               infos_[dev_idx].kind, out, SL_INPUT_MAX_BINDINGS);
}

const char* PlayersPage::active_preset_name(int dev_idx) const {
    if (dev_idx < 0 || static_cast<uint32_t>(dev_idx) >= device_count_)
        return "Custom";
    sl_input_binding effective[SL_INPUT_MAX_BINDINGS];
    uint32_t count = 0;
    load_effective_bindings(dev_idx, effective, count);
    const uint64_t h = hash_bindings(effective, count, infos_[dev_idx].kind, true);
    if (h == 0)
        return "Custom";
    for (uint32_t i = 0; i < preset_count_; ++i)
        if (preset_fits_device(presets_[i], infos_[dev_idx].kind) && preset_hashes_[i] == h)
            return presets_[i].name;
    return "Custom";
}

void PlayersPage::field(const char* name, const char* text) {
    if (std::strcmp(name, "pl-preset-name") == 0)
        std::snprintf(preset_name_, sizeof preset_name_, "%s", text ? text : "");
}

bool PlayersPage::capture_source(sl_input_source source) {
    if (!capture_active_)
        return false;
    read();
    const int dev_idx = find_selected_device();
    if (dev_idx < 0) {
        capture_active_ = false;
        return false;
    }
    const sl_input_device_info& info = infos_[dev_idx];
    if (!source_matches_kind(info.kind, source.kind)) {
        // Allow keyboard to cancel a gamepad/mouse rebind with Escape; ignore mismatched device events while listening.
        if (source.kind == SL_INPUT_SOURCE_KEY && source.code == SL_INPUT_KEY_ESCAPE) {
            capture_active_ = false;
            capture_append_ = false;
            set_notice("Rebind cancelled");
            return true;
        }
        return false;
    }

    sl_input_binding current[SL_INPUT_MAX_BINDINGS];
    uint32_t current_count = 0;
    load_effective_bindings(dev_idx, current, current_count);

    // Build updated device-specific binding list keeping all other controls intact (and keeping existing keys on the
    // target control when appending via '+').
    sl_input_binding updated[SL_INPUT_MAX_BINDINGS];
    uint32_t n = 0;
    bool already_present = false;
    for (uint32_t i = 0; i < current_count && n < SL_INPUT_MAX_BINDINGS; ++i) {
        if (!source_matches_kind(info.kind, current[i].sources[0].kind))
            continue;
        if (current[i].control == capture_control_) {
            if (!capture_append_)
                continue;
            if (current[i].flags == 0 && current[i].sources[1].kind == SL_INPUT_SOURCE_NONE &&
                current[i].sources[0].kind == source.kind && current[i].sources[0].code == source.code &&
                (current[i].sources[0].direction == 0 ? 1 : current[i].sources[0].direction) ==
                    (source.direction == 0 ? 1 : source.direction))
                already_present = true;
        }
        updated[n++] = current[i];
    }
    if (!already_present && n < SL_INPUT_MAX_BINDINGS) {
        sl_input_binding b{};
        b.control = capture_control_;
        b.sources[0] = source;
        updated[n++] = b;
    }
    const bool appended = capture_append_;
    const sl_result r =
        sl_input_device_set_bindings(devices_[dev_idx], SL_INPUT_PROFILE_GAMECUBE, updated, n, sl_runtime_time_ns());
    capture_active_ = false;
    capture_append_ = false;
    if (r == SL_OK) {
        char lbl[48], msg[notice_size];
        sl_input_source_label(info.controller_type, source, lbl, sizeof lbl);
        std::snprintf(msg, sizeof msg, appended ? "Added %s to %s" : "Bound %s to %s",
                      appended ? lbl : control_label(capture_control_),
                      appended ? control_label(capture_control_) : lbl);
        set_notice(msg);
    } else {
        set_notice("Could not bind that input", true);
    }
    return true;
}

void PlayersPage::write(Markup& m, Snapshot& snapshot, const SettingRules& rules) {
    if (!sl_input_is_initialized()) {
        m.leaf("div", "pl-none", "lines");
        m.raw("<div class=\"line\">Input is not started.</div>");
        return;
    }
    read();
    const uint32_t ports = sl_input_port_count();

    if (capture_active_) {
        const int cap_dev = find_selected_device();
        const bool kb_cap = cap_dev >= 0 && infos_[cap_dev].kind == SL_INPUT_DEVICE_KEYBOARD;
        m.leaf("div", "pl-listening", "banner");
        m.format(kb_cap ? "Listening for <b>%s</b> — press any key (click Cancel to abort)..."
                        : "Listening for <b>%s</b> — press any button or trigger (Esc to cancel)...",
                 control_label(capture_control_));
    }

    // Seating & rumble settings right in the Controllers hub.
    const sl_setting seats_s = sl_settings_find("sonar.input.seats");
    const sl_setting rumble_s = sl_settings_find("sonar.input.rumble");
    if ((seats_s.id && setting_shown(seats_s, rules)) || (rumble_s.id && setting_shown(rumble_s, rules))) {
        m.open("div", "pl-mode", "section");
        m.leaf("h2", nullptr, nullptr);
        m.raw("Mode &amp; rumble");
        m.open("div", nullptr, "rows");
        bool first = true;
        if (seats_s.id && write_setting(m, seats_s, "pl-seats", first, snapshot, rules))
            first = false;
        if (rumble_s.id && write_setting(m, rumble_s, "pl-rumble", first, snapshot, rules))
            first = false;
        m.close();
        m.close();
    }

    // Detect whether multiple independent device groups share a port (for 1-click Split co-op).
    bool can_split_shared = false;
    bool split_is_kb_pad = false;
    if (ports > 1 && free_port() != SL_INPUT_PORT_NONE) {
        for (uint32_t p = 0; p < ports && !can_split_shared; ++p) {
            bool has_kb = false;
            uint32_t pads = 0;
            for (uint32_t i = 0; i < device_count_; ++i) {
                if (infos_[i].port != p)
                    continue;
                if (infos_[i].kind == SL_INPUT_DEVICE_KEYBOARD)
                    has_kb = true;
                else if (infos_[i].kind == SL_INPUT_DEVICE_GAMEPAD)
                    ++pads;
            }
            const uint32_t groups = (has_kb ? 1u : 0u) + pads;
            if (groups >= 2) {
                can_split_shared = true;
                split_is_kb_pad = has_kb && pads > 0;
            }
        }
    }

    // Players overview & quick co-op / swap buttons.
    m.open("div", "pl-players", "section");
    m.leaf("h2", nullptr, nullptr);
    m.raw("Players");
    m.leaf("div", "pl-how", "lines");
    const sl_input_seating seating = sl_input_get_seating();
    m.raw(seating == SL_INPUT_SEATING_SHARED
              ? "<div class=\"line\">Keyboard and Controller 1 share Player 1; extra controllers auto-join. Press "
                "Start or Enter on an unassigned device to join.</div>"
          : seating == SL_INPUT_SEATING_PRESS
              ? "<div class=\"line\">Any button makes player 1; then a controller joins with Start, keyboard "
                "with Enter.</div>"
              : "<div class=\"line\">Each controller takes a player as it is plugged in.</div>");
    m.open("div", "pl-players-box", "box");
    m.open("table", "pl-ports", "t");
    m.leaf("tr", "pl-ports-head", nullptr);
    m.raw("<th>Player</th><th>Devices</th>");
    char id[32], value[80];
    for (uint32_t p = 0; p < ports; ++p) {
        std::snprintf(id, sizeof id, "pl-p%u", p);
        m.leaf("tr", id, nullptr);
        m.format("<td>Player %u</td><td%s>", p + 1, sl_input_port_device_count(p) ? "" : " class=\"dim\"");
        bool any = false;
        for (uint32_t i = 0; i < device_count_; ++i) {
            if (infos_[i].port != p)
                continue;
            if (any)
                m.raw(", ");
            m.text(shown_name(infos_[i]));
            any = true;
        }
        if (!any)
            m.raw("None");
        m.raw("</td>");
    }
    m.close();
    m.close();
    if (ports > 1) {
        m.open("div", "pl-swaps", "btns");
        if (can_split_shared) {
            m.stop("div", "pl-split-kb", "btn small primary", action_stop(StopKind::button, "split-kb", ""));
            m.raw(split_is_kb_pad ? "Split Kb + Pad (P1 / P2)" : "Split Shared Port");
        }
        for (uint32_t p = 0; p + 1 < ports; ++p) {
            std::snprintf(id, sizeof id, "pl-swap%u", p);
            std::snprintf(value, sizeof value, "%u", p);
            m.stop("div", id, "btn small", action_stop(StopKind::button, "swap", value));
            m.format("Swap %u and %u", p + 1, p + 2);
        }
        m.close();
    }
    m.close();

    // Devices with active preset badge, 1-click player slot pills, rumble Identify, and inline 1-click preset pills.
    const int sel_idx = find_selected_device();
    if (sel_idx >= 0)
        selected_id_ = devices_[sel_idx].id;

    m.open("div", "pl-devices", "section");
    m.leaf("h2", nullptr, nullptr);
    m.raw("Controllers &amp; presets");
    if (device_count_ == 0) {
        m.leaf("div", "pl-no-devices", "lines");
        m.raw("<div class=\"line\">No devices connected.</div>");
    } else {
        m.open("div", "pl-devices-box", "box");
        m.open("table", "pl-devs", "t");
        m.leaf("tr", "pl-devs-head", nullptr);
        m.raw("<th>Device</th><th>Player</th><th></th>");
        for (uint32_t i = 0; i < device_count_; ++i) {
            const sl_input_device_info& info = infos_[i];
            const char* name = shown_name(info);
            // Disambiguate identical connected devices (#1, #2, ...) for clarity.
            uint32_t same_total = 0;
            uint32_t same_rank = 0;
            for (uint32_t j = 0; j < device_count_; ++j) {
                if (std::strcmp(shown_name(infos_[j]), name) == 0) {
                    ++same_total;
                    if (j <= i)
                        ++same_rank;
                }
            }
            const char* active_preset = active_preset_name(static_cast<int>(i));

            std::snprintf(id, sizeof id, "pl-d%u", i);
            std::snprintf(value, sizeof value, "%u", i);
            m.stop("tr", id, static_cast<int>(i) == sel_idx ? "pick sel" : "pick",
                   action_stop(StopKind::button, "seat", value));
            m.raw("<td>");
            m.text(name);
            if (same_total > 1)
                m.format(" #%u", same_rank);
            m.raw(" ");
            if (info.kind == SL_INPUT_DEVICE_GAMEPAD) {
                m.raw("<span class=\"tag accent\">");
                m.text(sl_input_controller_type_name(info.controller_type));
                m.raw("</span>");
            } else {
                m.format("<span class=\"dim\">%s</span>", kind_name(info.kind));
            }
            m.raw(" <span class=\"tag\">");
            m.text(active_preset);
            m.raw("</span></td><td><span class=\"btns\">");
            const uint32_t shown_ports = ports < 4 ? ports : 4;
            for (uint32_t p = 0; p < shown_ports; ++p) {
                const bool active = info.port == p;
                m.format("<span class=\"btn small%s\" data-act=\"assign\" data-v=\"%u:%u\">P%u</span>",
                         active ? " active" : "", i, p, p + 1);
            }
            const bool unseated = info.port == SL_INPUT_PORT_NONE;
            m.format("<span class=\"btn small%s\" data-act=\"assign\" data-v=\"%u:off\">Off</span>",
                     unseated ? " active" : "", i);
            m.raw("</span></td><td><span class=\"btns\">");
            if (info.kind == SL_INPUT_DEVICE_GAMEPAD) {
                m.format("<span class=\"btn small\" id=\"pl-id%u\" data-act=\"identify\" data-v=\"%u\">Buzz</span>", i,
                         i);
            }
            m.format("<span class=\"btn small%s\" data-act=\"customize-dev\" data-v=\"%u\">Buttons</span>",
                     (show_customize_ && static_cast<int>(i) == sel_idx) ? " primary" : "", i);
            m.raw("</span></td>");

            // Inline 1-click preset pills (and controller-focusable toggle stop to cycle presets with A/Left/Right).
            if (info.kind == SL_INPUT_DEVICE_GAMEPAD || info.kind == SL_INPUT_DEVICE_KEYBOARD) {
                std::snprintf(id, sizeof id, "pl-dp%u", i);
                std::snprintf(value, sizeof value, "%u", i);
                m.stop("tr", id, "pick", action_stop(StopKind::toggle, "cycle-preset", value));
                m.raw("<td class=\"dim\">Preset</td><td colspan=\"2\"><span class=\"btns\">");
                for (uint32_t p = 0; p < preset_count_; ++p) {
                    const sl_input_preset_info& pr = presets_[p];
                    if (!preset_fits_device(pr, info.kind))
                        continue;
                    const bool is_active = std::strcmp(active_preset, pr.name) == 0;
                    m.format("<span class=\"btn small%s\" data-act=\"dev-preset\" data-v=\"%u:",
                             is_active ? " active" : "", i);
                    m.text(pr.name);
                    m.raw("\">");
                    m.text(pr.name);
                    m.raw("</span>");
                }
                m.raw("</span></td>");
            }
        }
        m.close();
        m.close();
        if (total_ > device_count_) {
            m.leaf("div", "pl-more", "lines");
            m.format("<div class=\"line\">%u more not listed.</div>", total_ - device_count_);
        }
    }
    m.close();

    if (sel_idx < 0)
        return;

    const sl_input_device_info& sel = infos_[sel_idx];

    // Collapsible advanced customization (controller type override, custom preset save/delete, per-button remapping).
    m.open("div", "pl-config", "section");
    m.leaf("h2", nullptr, nullptr);
    m.raw("Customize buttons — ");
    m.text(shown_name(sel));

    m.open("div", "pl-custom-bar", "btns");
    m.stop("div", "pl-toggle-binds", show_customize_ ? "btn small active" : "btn small",
           action_stop(StopKind::button, "toggle-binds", ""));
    m.raw(show_customize_ ? "Hide button remapping" : "Customize buttons...");
    m.stop("div", "pl-reset-binds", "btn small", action_stop(StopKind::button, "reset-binds", ""));
    m.raw("Reset Defaults");
    m.close();

    if (!show_customize_ && !capture_active_) {
        m.close();
        return;
    }

    if (sel.kind == SL_INPUT_DEVICE_GAMEPAD) {
        m.open("div", "pl-type-row", "rows");
        m.leaf("div", "pl-type-ctrl", "row first");
        m.raw("<div class=\"lbl\"><span class=\"name\">Controller type</span><span class=\"note\">Auto: ");
        m.text(sl_input_controller_type_name(sel.detected_type));
        m.raw("</span></div><div class=\"ctl\"><div class=\"btns\">");
        struct TypeOpt {
            sl_input_controller_type type;
            const char* label;
        };
        static constexpr TypeOpt types[] = {
            {SL_INPUT_CONTROLLER_UNKNOWN, "Auto"},   {SL_INPUT_CONTROLLER_XBOX, "Xbox"},
            {SL_INPUT_CONTROLLER_PLAYSTATION, "PS"}, {SL_INPUT_CONTROLLER_NINTENDO_SWITCH, "Switch"},
            {SL_INPUT_CONTROLLER_GAMECUBE, "GC"},    {SL_INPUT_CONTROLLER_GENERIC, "Generic"},
        };
        for (const TypeOpt& t : types) {
            const bool active = (t.type == SL_INPUT_CONTROLLER_UNKNOWN && sel.controller_type == sel.detected_type) ||
                                (t.type != SL_INPUT_CONTROLLER_UNKNOWN && sel.controller_type == t.type);
            m.format("<span class=\"btn small%s\" data-act=\"set-type\" data-v=\"%u\">%s</span>",
                     active ? " active" : "", static_cast<unsigned>(t.type), t.label);
        }
        m.raw("</div></div>");
        m.close();
    }

    // Custom presets save/delete bar.
    m.open("div", "pl-presets-box", "rows");
    bool has_user_presets = false;
    for (uint32_t i = 0; i < preset_count_; ++i)
        if (!presets_[i].builtin)
            has_user_presets = true;
    if (has_user_presets) {
        m.leaf("div", "pl-preset-load", "row first");
        m.raw("<div class=\"lbl\"><span class=\"name\">Saved presets</span></div><div class=\"ctl\"><div "
              "class=\"btns\">");
        for (uint32_t i = 0; i < preset_count_; ++i) {
            const sl_input_preset_info& p = presets_[i];
            if (p.builtin)
                continue;
            m.raw("<span class=\"btn small\" data-act=\"load-preset\" data-v=\"");
            m.text(p.name);
            m.raw("\">");
            m.text(p.name);
            m.raw("</span><span class=\"btn small danger\" data-act=\"del-preset\" data-v=\"");
            m.text(p.name);
            m.raw("\">&#x00D7;</span>");
        }
        m.raw("</div></div>");
    }

    m.stop("div", "pl-preset-save-row", "field-row", action_stop(StopKind::field, "", "pl-preset-in"));
    m.raw("<span class=\"k\">Save preset</span><input type=\"text\" class=\"field\" id=\"pl-preset-in\" "
          "data-field=\"pl-preset-name\" value=\"");
    m.text(preset_name_);
    m.raw("\"/><span class=\"btn small primary\" data-act=\"save-preset\" data-v=\"\">Save</span>");
    m.close();

    // Interactive Button / Key Remapping Table.
    sl_input_binding effective[SL_INPUT_MAX_BINDINGS];
    uint32_t effective_count = 0;
    load_effective_bindings(sel_idx, effective, effective_count);

    m.open("div", "pl-binds-box", "box");
    m.open("table", "pl-binds", "t");
    m.leaf("tr", "pl-binds-head", nullptr);
    m.raw("<th>Control</th><th>Current Binding</th><th></th>");
    char binding_text[96];
    for (uint32_t c = 0; c < std::size(gc_controls); ++c) {
        const ControlRow& row = gc_controls[c];
        if (row.keyboard_only && sel.kind == SL_INPUT_DEVICE_GAMEPAD)
            continue;
        const bool listening = capture_active_ && capture_control_ == row.control;
        format_binding_for_control(sel, effective, effective_count, row.control, binding_text, sizeof binding_text);
        const bool has_bind = std::strcmp(binding_text, "Unbound") != 0;
        std::snprintf(id, sizeof id, "pl-b%u", c);
        std::snprintf(value, sizeof value, "%u", static_cast<unsigned>(row.control));
        m.stop("tr", id, listening ? "pick sel" : "pick", action_stop(StopKind::button, "rebind", value));
        m.raw("<td>");
        m.text(control_label(row.control));
        m.raw("</td><td><span class=\"bind-key");
        if (listening)
            m.raw(" listening");
        m.raw("\">");
        m.text(listening ? (capture_append_ ? "Press additional input..." : "Press input...") : binding_text);
        m.raw("</span></td><td><span class=\"btns\">");
        m.format("<span class=\"btn small\" data-act=\"rebind\" data-v=\"%u\">%s</span>",
                 static_cast<unsigned>(row.control), listening ? "Cancel" : "Bind");
        if (!listening) {
            m.format("<span class=\"btn small\" id=\"pl-add%u\" data-act=\"add-bind\" data-v=\"%u\">+</span>", c,
                     static_cast<unsigned>(row.control));
            if (has_bind) {
                m.format("<span class=\"btn small\" id=\"pl-clr%u\" data-act=\"clear-bind\" data-v=\"%u\">Clear</span>",
                         c, static_cast<unsigned>(row.control));
            }
        }
        m.raw("</span></td>");
    }
    m.close();
    m.close();
    m.close();
}

bool PlayersPage::act(const char* act, const char* value) {
    if (!sl_input_is_initialized())
        return std::strcmp(act, "swap") == 0 || std::strcmp(act, "seat") == 0;
    read();
    const uint64_t now = sl_runtime_time_ns();
    if (std::strcmp(act, "swap") == 0) {
        const uint32_t index = static_cast<uint32_t>(std::strtoul(value ? value : "", nullptr, 10));
        if (sl_input_port_swap(index, index + 1, now) == SL_OK) {
            char msg[notice_size];
            std::snprintf(msg, sizeof msg, "Swapped Player %u and Player %u", index + 1, index + 2);
            set_notice(msg);
        }
        return true;
    }
    if (std::strcmp(act, "split-kb") == 0) {
        const uint32_t ports = sl_input_port_count();
        if (free_port() == SL_INPUT_PORT_NONE) {
            set_notice("No free player slot available", true);
            return true;
        }
        for (uint32_t p = 0; p < ports; ++p) {
            sl_input_device moved{0};
            uint32_t target = SL_INPUT_PORT_NONE;
            if (sl_input_split_shared_port(p, now, &moved, &target) == SL_OK) {
                sl_input_device_info moved_info{};
                moved_info.struct_size = sizeof moved_info;
                if (sl_input_device_get_info(moved, &moved_info) == SL_OK) {
                    if (moved_info.kind == SL_INPUT_DEVICE_GAMEPAD)
                        (void)sl_input_device_pulse_rumble(moved, 0.55f, 160);
                    char msg[notice_size];
                    std::snprintf(msg, sizeof msg, "Co-op split: %s moved to Player %u", shown_name(moved_info),
                                  target + 1);
                    set_notice(msg);
                }
                return true;
            }
        }
        return true;
    }
    if (std::strcmp(act, "seat") == 0) {
        const uint32_t index = static_cast<uint32_t>(std::strtoul(value ? value : "", nullptr, 10));
        if (index >= device_count_)
            return true;
        sl_input_device_info info{};
        info.struct_size = sizeof info;
        if (sl_input_device_get_info(devices_[index], &info) != SL_OK)
            return true;
        char msg[notice_size];
        if (info.port != SL_INPUT_PORT_NONE) {
            if (sl_input_device_set_port(devices_[index], SL_INPUT_PORT_NONE, now) == SL_OK) {
                std::snprintf(msg, sizeof msg, "%s left Player %u", shown_name(info), info.port + 1);
                set_notice(msg);
            }
            return true;
        }
        const uint32_t port = free_port();
        if (port == SL_INPUT_PORT_NONE)
            return true;
        if (sl_input_device_set_port(devices_[index], port, now) == SL_OK) {
            if (info.kind == SL_INPUT_DEVICE_GAMEPAD)
                (void)sl_input_device_pulse_rumble(devices_[index], 0.55f, 160);
            std::snprintf(msg, sizeof msg, "%s joined as Player %u", shown_name(info), port + 1);
            set_notice(msg);
        }
        if (info.kind != SL_INPUT_DEVICE_GAMEPAD)
            for (uint32_t i = 0; i < device_count_; ++i)
                if (i != index && infos_[i].kind != SL_INPUT_DEVICE_GAMEPAD &&
                    sl_input_device_get_port(devices_[i]) == SL_INPUT_PORT_NONE)
                    (void)sl_input_device_set_port(devices_[i], port, now);
        return true;
    }
    if (std::strcmp(act, "assign") == 0 && value) {
        const char* colon = std::strchr(value, ':');
        if (!colon)
            return true;
        const uint32_t index = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
        if (index >= device_count_)
            return true;
        const char* target = colon + 1;
        const uint32_t port = std::strcmp(target, "off") == 0
                                  ? SL_INPUT_PORT_NONE
                                  : static_cast<uint32_t>(std::strtoul(target, nullptr, 10));
        if (sl_input_device_set_port(devices_[index], port, now) == SL_OK) {
            char msg[notice_size];
            if (port == SL_INPUT_PORT_NONE) {
                std::snprintf(msg, sizeof msg, "%s unassigned", shown_name(infos_[index]));
            } else {
                if (infos_[index].kind == SL_INPUT_DEVICE_GAMEPAD)
                    (void)sl_input_device_pulse_rumble(devices_[index], 0.55f, 160);
                std::snprintf(msg, sizeof msg, "%s assigned to Player %u", shown_name(infos_[index]), port + 1);
            }
            set_notice(msg);
        }
        return true;
    }
    if (std::strcmp(act, "identify") == 0) {
        const uint32_t index = static_cast<uint32_t>(std::strtoul(value ? value : "", nullptr, 10));
        if (index >= device_count_)
            return true;
        const sl_input_device_info& info = infos_[index];
        char msg[notice_size];
        if (info.caps & SL_INPUT_DEVICE_CAN_RUMBLE) {
            (void)sl_input_device_pulse_rumble(devices_[index], 0.75f, 240);
            if (info.port != SL_INPUT_PORT_NONE)
                std::snprintf(msg, sizeof msg, "Buzzing %s (Player %u)", shown_name(info), info.port + 1);
            else
                std::snprintf(msg, sizeof msg, "Buzzing %s (Unassigned)", shown_name(info));
            set_notice(msg);
        } else {
            std::snprintf(msg, sizeof msg, "%s does not support rumble", shown_name(info));
            set_notice(msg, true);
        }
        return true;
    }
    if (std::strcmp(act, "dev-preset") == 0 && value) {
        const char* colon = std::strchr(value, ':');
        if (!colon || !colon[1])
            return true;
        const uint32_t index = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
        if (index >= device_count_)
            return true;
        const char* preset_name = colon + 1;
        selected_id_ = devices_[index].id;
        capture_active_ = false;
        const sl_result r = sl_input_device_apply_preset(devices_[index], preset_name, now);
        char msg[notice_size];
        if (r == SL_OK) {
            if (infos_[index].kind == SL_INPUT_DEVICE_GAMEPAD)
                (void)sl_input_device_pulse_rumble(devices_[index], 0.40f, 100);
            std::snprintf(msg, sizeof msg, "%s: %s", shown_name(infos_[index]), preset_name);
        } else {
            std::snprintf(msg, sizeof msg, "Preset failed: %s", sl_result_string(r));
        }
        set_notice(msg, r != SL_OK);
        return true;
    }
    if (std::strcmp(act, "cycle-preset") == 0) {
        const uint32_t index = static_cast<uint32_t>(std::strtoul(value ? value : "", nullptr, 10));
        if (index >= device_count_)
            return true;
        const sl_input_device_info& info = infos_[index];
        uint32_t fit[max_presets];
        uint32_t fit_count = 0;
        for (uint32_t p = 0; p < preset_count_; ++p)
            if (preset_fits_device(presets_[p], info.kind))
                fit[fit_count++] = p;
        if (fit_count == 0)
            return true;
        const char* active = active_preset_name(static_cast<int>(index));
        uint32_t pick = 0;
        for (uint32_t k = 0; k < fit_count; ++k) {
            if (std::strcmp(presets_[fit[k]].name, active) == 0) {
                pick = (k + 1) % fit_count;
                break;
            }
        }
        selected_id_ = devices_[index].id;
        capture_active_ = false;
        const char* next_name = presets_[fit[pick]].name;
        const sl_result r = sl_input_device_apply_preset(devices_[index], next_name, now);
        char msg[notice_size];
        if (r == SL_OK) {
            if (info.kind == SL_INPUT_DEVICE_GAMEPAD)
                (void)sl_input_device_pulse_rumble(devices_[index], 0.40f, 100);
            std::snprintf(msg, sizeof msg, "%s: %s", shown_name(info), next_name);
        } else {
            std::snprintf(msg, sizeof msg, "Preset failed: %s", sl_result_string(r));
        }
        set_notice(msg, r != SL_OK);
        return true;
    }
    if (std::strcmp(act, "customize-dev") == 0) {
        const uint32_t index = static_cast<uint32_t>(std::strtoul(value ? value : "", nullptr, 10));
        if (index < device_count_) {
            const bool same = selected_id_ == devices_[index].id;
            selected_id_ = devices_[index].id;
            show_customize_ = same ? !show_customize_ : true;
            capture_active_ = false;
        }
        return true;
    }
    if (std::strcmp(act, "toggle-binds") == 0) {
        show_customize_ = !show_customize_;
        if (!show_customize_)
            capture_active_ = false;
        return true;
    }
    if (std::strcmp(act, "select-dev") == 0) {
        const uint32_t index = static_cast<uint32_t>(std::strtoul(value ? value : "", nullptr, 10));
        if (index < device_count_) {
            selected_id_ = devices_[index].id;
            capture_active_ = false;
        }
        return true;
    }
    if (std::strcmp(act, "set-type") == 0) {
        const int sel = find_selected_device();
        if (sel >= 0) {
            const auto type = static_cast<sl_input_controller_type>(std::strtoul(value ? value : "0", nullptr, 10));
            if (sl_input_device_set_controller_type(devices_[sel], type) == SL_OK) {
                char msg[notice_size];
                std::snprintf(msg, sizeof msg, "Controller type: %s",
                              type == SL_INPUT_CONTROLLER_UNKNOWN ? "Auto" : sl_input_controller_type_name(type));
                set_notice(msg);
            }
        }
        return true;
    }
    if (std::strcmp(act, "rebind") == 0) {
        const uint16_t ctrl = static_cast<uint16_t>(std::strtoul(value ? value : "0", nullptr, 10));
        if (capture_active_ && capture_control_ == ctrl) {
            capture_active_ = false;
            capture_append_ = false;
        } else {
            show_customize_ = true;
            capture_active_ = true;
            capture_append_ = false;
            capture_control_ = ctrl;
        }
        return true;
    }
    if (std::strcmp(act, "add-bind") == 0) {
        const uint16_t ctrl = static_cast<uint16_t>(std::strtoul(value ? value : "0", nullptr, 10));
        show_customize_ = true;
        capture_active_ = true;
        capture_append_ = true;
        capture_control_ = ctrl;
        return true;
    }
    if (std::strcmp(act, "clear-bind") == 0) {
        const int sel = find_selected_device();
        if (sel >= 0) {
            const uint16_t ctrl = static_cast<uint16_t>(std::strtoul(value ? value : "0", nullptr, 10));
            const sl_input_device_info& info = infos_[sel];
            sl_input_binding current[SL_INPUT_MAX_BINDINGS];
            uint32_t current_count = 0;
            load_effective_bindings(sel, current, current_count);
            sl_input_binding updated[SL_INPUT_MAX_BINDINGS];
            uint32_t n = 0;
            for (uint32_t i = 0; i < current_count && n < SL_INPUT_MAX_BINDINGS; ++i) {
                if (!source_matches_kind(info.kind, current[i].sources[0].kind))
                    continue;
                if (current[i].control == ctrl)
                    continue;
                updated[n++] = current[i];
            }
            capture_active_ = false;
            capture_append_ = false;
            const sl_result r = sl_input_device_set_bindings(devices_[sel], SL_INPUT_PROFILE_GAMECUBE, updated, n, now);
            if (r == SL_OK) {
                char msg[notice_size];
                std::snprintf(msg, sizeof msg, "Cleared %s", control_label(ctrl));
                set_notice(msg);
            } else {
                set_notice("Could not clear binding", true);
            }
        }
        return true;
    }
    if (std::strcmp(act, "load-preset") == 0 && value && value[0]) {
        const int sel = find_selected_device();
        if (sel >= 0) {
            const sl_result r = sl_input_device_apply_preset(devices_[sel], value, now);
            char msg[notice_size];
            if (r == SL_OK)
                std::snprintf(msg, sizeof msg, "Loaded preset: %s", value);
            else
                std::snprintf(msg, sizeof msg, "Preset failed: %s", sl_result_string(r));
            set_notice(msg, r != SL_OK);
        }
        return true;
    }
    if (std::strcmp(act, "save-preset") == 0) {
        const int sel = find_selected_device();
        if (sel < 0 || !preset_name_[0]) {
            set_notice("Enter a preset name first", true);
            return true;
        }
        sl_input_binding binds[SL_INPUT_MAX_BINDINGS];
        uint32_t count = 0;
        load_effective_bindings(sel, binds, count);
        // Save only bindings belonging to this device kind so presets stay clean and portable.
        sl_input_binding filtered[SL_INPUT_MAX_BINDINGS];
        uint32_t n = 0;
        for (uint32_t i = 0; i < count && n < SL_INPUT_MAX_BINDINGS; ++i)
            if (source_matches_kind(infos_[sel].kind, binds[i].sources[0].kind))
                filtered[n++] = binds[i];
        const sl_result r = sl_input_preset_save(preset_name_, SL_INPUT_PROFILE_GAMECUBE, filtered, n);
        if (r == SL_OK)
            preset_hashes_dirty_ = true;
        char msg[notice_size];
        if (r == SL_OK)
            std::snprintf(msg, sizeof msg, "Saved preset: %s", preset_name_);
        else
            std::snprintf(msg, sizeof msg, "Save failed: %s", sl_result_string(r));
        set_notice(msg, r != SL_OK);
        return true;
    }
    if (std::strcmp(act, "del-preset") == 0 && value && value[0]) {
        const sl_result r = sl_input_preset_delete(value);
        if (r == SL_OK)
            preset_hashes_dirty_ = true;
        char msg[notice_size];
        if (r == SL_OK)
            std::snprintf(msg, sizeof msg, "Deleted preset: %s", value);
        else
            std::snprintf(msg, sizeof msg, "Delete failed: %s", sl_result_string(r));
        set_notice(msg, r != SL_OK);
        return true;
    }
    if (std::strcmp(act, "reset-binds") == 0) {
        const int sel = find_selected_device();
        if (sel >= 0) {
            const sl_result r = sl_input_device_reset_bindings(devices_[sel], now);
            set_notice(r == SL_OK ? "Reset bindings to controller defaults" : "Reset failed", r != SL_OK);
        }
        return true;
    }
    return false;
}

} // namespace sonar::ui
